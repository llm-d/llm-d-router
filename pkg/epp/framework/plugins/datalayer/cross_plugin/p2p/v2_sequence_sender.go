/*
Copyright 2026 The llm-d Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package p2p

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"
	"time"

	"google.golang.org/protobuf/encoding/protowire"
	"google.golang.org/protobuf/proto"
	ctrl "sigs.k8s.io/controller-runtime"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/internal/crossreplica"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/p2p/internal/v2pb"
)

const (
	// v2CapUnknown is the zero value for peerLink.v2Cap before HelloAck and
	// after a v2 stream ends.
	v2CapUnknown   int32 = 0
	v2CapSnapshot  int32 = 1
	v2CapSequenced int32 = 2

	// maxLiveFramesPerRepair bounds queued frames sent before one pending repair
	// page so continuous live traffic cannot starve repairs.
	maxLiveFramesPerRepair = 4
)

type failedSnapshot struct {
	err   error
	limit int
}

type sentSequence struct {
	value      fwkdl.SequencedValue
	epoch      uint64
	base       uint64
	tip        uint64
	sentAt     time.Time
	failure    *failedSnapshot
	registered bool
}

type sequencedRead struct {
	endpointID  string
	val         fwkdl.SequencedValue
	base        uint64
	tip         uint64
	epoch       uint64
	sendFrom    uint64
	snapData    []byte
	needMeasure bool
	oversized   bool
	sendSeq     bool
	needSnap    bool
}

// sequencedPeerModes reports which link kinds are connected and the smallest
// snapshot frame limit. Sequenced links always accept maxV2MessageBytes.
func (s *P2PSyncer) sequencedPeerModes() (hasV1, hasV2Snap, hasV2Seq bool, v2SnapLimit int) {
	v2SnapLimit = maxV2MessageBytes
	for _, link := range *s.linkList.Load() {
		q := link.queue.Load()
		if q == nil {
			continue
		}
		if q.protocol == linkProtocolV1 {
			hasV1 = true
			continue
		}
		if q.protocol != linkProtocolV2 {
			continue
		}
		switch link.v2Cap.Load() {
		case v2CapSnapshot:
			hasV2Snap = true
			if peerLimit := int(link.v2MaxFrame.Load()); peerLimit >= minV2FrameBytes {
				v2SnapLimit = min(v2SnapLimit, peerLimit)
			}
		case v2CapSequenced:
			hasV2Seq = true
		}
	}
	return hasV1, hasV2Snap, hasV2Seq, v2SnapLimit
}

func (s *P2PSyncer) enqueueV2WithCap(capMode int32, frame []byte) {
	for _, link := range *s.linkList.Load() {
		if link.v2Cap.Load() != capMode {
			continue
		}
		q := link.queue.Load()
		if q == nil || q.protocol != linkProtocolV2 {
			continue
		}
		s.enqueueFrameToLink(link, q, maxV2QueuedBytes, queuedFrame{data: frame})
	}
}

func snapshotFrameLimit(hasV2Snap bool, v2SnapLimit int) int {
	if hasV2Snap {
		return v2SnapLimit
	}
	return maxMessageBytes
}

func (s *P2PSyncer) snapshotDue(sv *sentValue, prev *sentSequence, now time.Time, limit int) bool {
	if sv == nil {
		return true
	}
	if prev.failure != nil {
		return prev.failure.limit != limit
	}
	return now.Sub(sv.sentAt) >= s.refreshInterval
}

func (s *P2PSyncer) clearSentSnapshotsLocked(key fwkdl.StateKey) {
	if len(s.sent[key]) > 0 {
		for _, ss := range s.seqSent[key] {
			ss.failure = nil
		}
	}
	delete(s.sent, key)
}

func (s *P2PSyncer) setBatchSequencedV2(
	ctx context.Context,
	spec fwkdl.CrossReplicaSpec,
	endpointIDs []string,
	firstVal fwkdl.SequencedValue,
	failures map[string]error,
) map[string]error {
	key := spec.StateKey
	reads := make([]sequencedRead, 0, len(endpointIDs))
	for i, endpointID := range endpointIDs {
		if err := ctx.Err(); err != nil {
			failures[endpointID] = err
			continue
		}
		var seqVal fwkdl.SequencedValue
		if i == 0 {
			seqVal = firstVal
		} else {
			raw := spec.Read(endpointID)
			var ok bool
			seqVal, ok = raw.(fwkdl.SequencedValue)
			if !ok {
				failures[endpointID] = fmt.Errorf("p2p-syncer: expected SequencedValue, got %T", raw)
				continue
			}
		}
		reads = append(reads, sequencedRead{
			endpointID: endpointID,
			val:        seqVal,
			base:       seqVal.SequenceBase(),
			tip:        seqVal.SequenceTip(),
		})
	}
	if len(reads) == 0 {
		return failures
	}

	now := time.Now()
	s.sendMu.Lock()
	seqByEp := s.seqSent[key]
	needRegister := seqByEp == nil
	sentByEp := s.sent[key]
	hasV1, hasV2Snap, hasV2Seq, v2SnapLimit := s.sequencedPeerModes()
	needAnySnap := hasV1 || hasV2Snap
	if !needAnySnap {
		s.clearSentSnapshotsLocked(key)
		sentByEp = nil
	}
	snapLimit := snapshotFrameLimit(hasV2Snap, v2SnapLimit)
	needWork := needRegister
	hasCachedFailure := false
	for i := range reads {
		r := &reads[i]
		prev := seqByEp[r.endpointID]
		r.needMeasure = prev == nil || r.base != prev.base || r.tip != prev.tip
		if r.needMeasure || (!prev.registered && (hasV2Seq || !needAnySnap)) || (hasV2Seq && now.Sub(prev.sentAt) >= s.refreshInterval) {
			needWork = true
		}
		if needAnySnap && !needWork {
			sv := sentByEp[r.endpointID]
			if s.snapshotDue(sv, prev, now, snapLimit) {
				needWork = true
			} else if prev.failure != nil {
				hasCachedFailure = true
			}
		}
	}
	if !needWork {
		if hasCachedFailure {
			for i := range reads {
				ep := reads[i].endpointID
				if prev := seqByEp[ep]; prev != nil && prev.failure != nil {
					failures[ep] = prev.failure.err
				}
			}
		}
		s.sendMu.Unlock()
		return s.markSequencedPartial(key, reads, hasV2Seq, failures)
	}
	s.sendMu.Unlock()

	// Register outside sendMu because recvMu precedes sendMu in lock order.
	if needRegister {
		if err := s.registerSpec(spec, firstVal); err != nil {
			for _, r := range reads {
				failures[r.endpointID] = err
			}
			return failures
		}
	}
	for i := range reads {
		r := &reads[i]
		if !r.needMeasure {
			continue
		}
		if _, ok := sequencedValueBytes(r.val, s.seqLimits.window); !ok {
			r.oversized = true
		}
	}

	// Commit seqSent and cache before enqueueing frames so immediate
	// RepairRequest messages observe the new epoch and value.
	anySeqSend := false
	anySnapSend := false
	s.sendMu.Lock()
	hasV1, hasV2Snap, hasV2Seq, v2SnapLimit = s.sequencedPeerModes()
	needAnySnap = hasV1 || hasV2Snap
	if !needAnySnap {
		// A snapshot peer can disconnect during measurement. Clear cached bytes
		// before committing a newer tip so a reconnect cannot reuse them.
		s.clearSentSnapshotsLocked(key)
	}
	snapLimit = snapshotFrameLimit(hasV2Snap, v2SnapLimit)
	seqByEp = s.seqSent[key]
	sentByEp = s.sent[key]
	for i := range reads {
		r := &reads[i]
		if r.oversized {
			failures[r.endpointID] = fmt.Errorf("p2p-syncer: %w", errSequencedWindowTooLarge)
			deleteMapEntry(s.seqSent, key, r.endpointID)
			deleteMapEntry(s.sent, key, r.endpointID)
			seqByEp = s.seqSent[key]
			sentByEp = s.sent[key]
			continue
		}
		prev := seqByEp[r.endpointID]
		unchanged := prev != nil && r.base == prev.base && r.tip == prev.tip
		switch {
		case prev == nil || r.base < prev.base || r.tip < prev.tip:
			s.seqEpoch++
			r.epoch = s.seqEpoch
			r.sendFrom = r.base
			r.sendSeq = hasV2Seq
		case !unchanged:
			r.epoch = prev.epoch
			r.sendFrom = max(r.base, prev.tip)
			r.sendSeq = hasV2Seq
		default:
			r.epoch = prev.epoch
			r.sendFrom = r.tip
			r.sendSeq = hasV2Seq && now.Sub(prev.sentAt) >= s.refreshInterval
		}
		if unchanged {
			if r.sendSeq {
				prev.sentAt = now
			}
		} else {
			if seqByEp == nil {
				seqByEp = make(map[string]*sentSequence, len(reads))
				s.seqSent[key] = seqByEp
			}
			prev = &sentSequence{
				value:      r.val,
				epoch:      r.epoch,
				base:       r.base,
				tip:        r.tip,
				sentAt:     now,
				registered: prev != nil && prev.registered,
			}
			seqByEp[r.endpointID] = prev
		}
		anySeqSend = anySeqSend || r.sendSeq
		if (hasV2Seq || !needAnySnap) && !prev.registered {
			prev.registered = true
			s.cache.LoadOrStore(s.cacheKey(key, r.endpointID), &aggregateCacheEntry{})
		}
		if needAnySnap {
			sv := sentByEp[r.endpointID]
			switch {
			case !unchanged || s.snapshotDue(sv, prev, now, snapLimit):
				r.needSnap = true
				anySnapSend = true
				if unchanged && sv != nil {
					r.snapData = sv.data
				}
			case prev.failure != nil:
				failures[r.endpointID] = prev.failure.err
			}
		}
	}
	s.sendMu.Unlock()

	queued := 0
	if anySeqSend {
		queued += s.enqueueSequencedPagesV2(key, reads, failures)
	}
	if anySnapSend {
		queued += s.sendSequencedSnapshotsV2(key, reads, hasV1, hasV2Snap, v2SnapLimit, now, failures)
	}

	if v := ctrl.LoggerFrom(ctx).V(logutil.TRACE); v.Enabled() {
		v.Info("p2p-syncer: SetBatch", "key", string(key), "sent", queued, "endpoints", len(endpointIDs))
	}
	return s.markSequencedPartial(key, reads, hasV2Seq, failures)
}

// markSequencedPartial wraps snapshot failures in PartialPublishError for
// endpoints whose sequence state is committed while a sequenced v2 peer is
// connected, so the publisher still imports their fresh peer snapshots.
// Oversized windows and failed sequence sends have no committed state and stay
// raw, as do errors that are already partial. cur.failure keeps the raw error.
func (s *P2PSyncer) markSequencedPartial(key fwkdl.StateKey, reads []sequencedRead, hasV2Seq bool, failures map[string]error) map[string]error {
	if !hasV2Seq || len(failures) == 0 {
		return failures
	}
	s.sendMu.Lock()
	defer s.sendMu.Unlock()
	seqByEp := s.seqSent[key]
	for i := range reads {
		id := reads[i].endpointID
		err, failed := failures[id]
		if !failed || seqByEp[id] == nil {
			continue
		}
		var partial *fwkdl.PartialPublishError
		if errors.As(err, &partial) {
			continue
		}
		failures[id] = &fwkdl.PartialPublishError{Err: err}
	}
	return failures
}

func (s *P2PSyncer) enqueueSequencedPagesV2(key fwkdl.StateKey, reads []sequencedRead, failures map[string]error) int {
	packer := newSequenceFramePacker(string(key), maxV2MessageBytes, func(frame []byte) {
		s.enqueueV2WithCap(v2CapSequenced, frame)
	})
	var seqFailed []string
	queued := 0
	for i := range reads {
		r := &reads[i]
		if !r.sendSeq {
			continue
		}
		if err := packer.addRange(r.endpointID, r.epoch, r.base, r.sendFrom, r.tip, r.val); err != nil {
			failures[r.endpointID] = err
			seqFailed = append(seqFailed, r.endpointID)
			continue
		}
		queued++
	}
	if err := packer.flush(); err != nil {
		for i := range reads {
			r := &reads[i]
			if r.sendSeq {
				failures[r.endpointID] = err
				seqFailed = append(seqFailed, r.endpointID)
			}
		}
	}
	if len(seqFailed) > 0 {
		s.sendMu.Lock()
		for _, endpointID := range seqFailed {
			deleteMapEntry(s.seqSent, key, endpointID)
		}
		s.sendMu.Unlock()
	}
	return queued
}

func (s *P2PSyncer) sendSequencedSnapshotsV2(
	key fwkdl.StateKey,
	reads []sequencedRead,
	hasV1, hasV2Snap bool,
	v2SnapLimit int,
	now time.Time,
	failures map[string]error,
) int {
	snapValues := make(map[string][]byte)
	for i := range reads {
		r := &reads[i]
		if !r.needSnap {
			continue
		}
		data := r.snapData
		if data == nil {
			var err error
			data, err = crossreplica.EncodeValue(r.val)
			if err != nil {
				failures[r.endpointID] = fmt.Errorf("p2p-syncer: encode: %w", err)
				continue
			}
		}
		snapValues[r.endpointID] = data
	}
	var v2Frames, v1Msgs [][]byte
	var recordFailures map[string]error
	if len(snapValues) > 0 {
		v2Frames, v1Msgs, recordFailures = s.encodeSnapshotsV2(key, snapValues, hasV1, hasV2Snap, v2SnapLimit, failures)
	}
	s.sendMu.Lock()
	defer s.sendMu.Unlock()
	stillV1, stillV2Snap, _, _ := s.sequencedPeerModes()
	keep := stillV1 || stillV2Snap
	if !keep {
		s.clearSentSnapshotsLocked(key)
	}
	limit := snapshotFrameLimit(hasV2Snap, v2SnapLimit)
	queued := 0
	for i := range reads {
		r := &reads[i]
		if !r.needSnap {
			continue
		}
		id := r.endpointID
		cur := s.seqSent[key][id]
		if cur == nil || cur.epoch != r.epoch || cur.base != r.base || cur.tip != r.tip {
			continue
		}
		cur.failure = nil
		data, ok := snapValues[id]
		err := recordFailures[id]
		if !ok || (err != nil && !errors.Is(err, errMessageTooLarge)) {
			deleteMapEntry(s.sent, key, id)
			continue
		}
		if keep {
			if s.sent[key] == nil {
				s.sent[key] = make(map[string]*sentValue, len(snapValues))
			}
			if err != nil {
				cur.failure = &failedSnapshot{err: err, limit: limit}
				s.sent[key][id] = &sentValue{sentAt: now}
				continue
			}
			s.sent[key][id] = &sentValue{data: data, sentAt: now}
			queued++
		}
		if err == nil && !cur.registered {
			s.cache.LoadOrStore(s.cacheKey(key, id), &aggregateCacheEntry{})
			cur.registered = true
		}
	}
	// Queued after they are recorded, as in SetBatch.
	for _, frame := range v2Frames {
		s.enqueueV2WithCap(v2CapSnapshot, frame)
	}
	for _, msg := range v1Msgs {
		s.enqueue(msg)
	}
	return queued
}

func deleteMapEntry[V any](m map[fwkdl.StateKey]map[string]V, key fwkdl.StateKey, endpointID string) {
	byEp := m[key]
	if byEp == nil {
		return
	}
	delete(byEp, endpointID)
	if len(byEp) == 0 {
		delete(m, key)
	}
}

type sequenceMarker struct {
	endpointID string
	epoch      uint64
	base       uint64
	tip        uint64
}

func (s *P2PSyncer) enqueueSequenceMarkersTo(link *peerLink, q *linkQueue, limit int) {
	s.sendMu.Lock()
	if len(s.seqSent) == 0 {
		s.sendMu.Unlock()
		return
	}
	byKey := make(map[fwkdl.StateKey][]sequenceMarker, len(s.seqSent))
	for key, byEp := range s.seqSent {
		if len(byEp) == 0 {
			continue
		}
		markers := make([]sequenceMarker, 0, len(byEp))
		for endpointID, ss := range byEp {
			markers = append(markers, sequenceMarker{
				endpointID: endpointID,
				epoch:      ss.epoch,
				base:       ss.base,
				tip:        ss.tip,
			})
		}
		byKey[key] = markers
	}
	s.sendMu.Unlock()

	emit := func(frame []byte) {
		s.enqueueFrameToLink(link, q, maxV2QueuedBytes, queuedFrame{data: frame})
	}
	for key, markers := range byKey {
		packer := newSequenceFramePacker(string(key), limit, emit)
		for _, m := range markers {
			_ = packer.addRange(m.endpointID, m.epoch, m.base, m.tip, m.tip, nil)
		}
		_ = packer.flush()
	}
}

func (s *P2PSyncer) lookupSequencedWindow(key fwkdl.StateKey, endpointID string) (sentSequence, bool) {
	s.sendMu.Lock()
	defer s.sendMu.Unlock()
	ss := s.seqSent[key][endpointID]
	if ss == nil {
		return sentSequence{}, false
	}
	return *ss, true
}

type validRepair struct {
	endpointID string
	epoch      uint64
	from       uint64
}

func (s *P2PSyncer) matchSequencedRepairs(key fwkdl.StateKey, ranges []*v2pb.RepairRange) []validRepair {
	s.sendMu.Lock()
	defer s.sendMu.Unlock()
	byEp := s.seqSent[key]
	if len(byEp) == 0 {
		return nil
	}
	valid := make([]validRepair, 0, len(ranges))
	for _, r := range ranges {
		if r == nil || r.GetEpoch() == 0 {
			continue
		}
		ss := byEp[r.GetEndpointId()]
		if ss == nil || ss.epoch != r.GetEpoch() {
			continue
		}
		from := r.GetFrom()
		if from >= ss.base && from >= ss.tip {
			continue
		}
		valid = append(valid, validRepair{
			endpointID: r.GetEndpointId(),
			epoch:      ss.epoch,
			from:       from,
		})
	}
	return valid
}

func v2StringFieldSize(num protowire.Number, s string) int {
	if len(s) == 0 {
		return 0
	}
	return protowire.SizeTag(num) + protowire.SizeBytes(len(s))
}

func v2Uint64FieldSize(num protowire.Number, v uint64) int {
	if v == 0 {
		return 0
	}
	return protowire.SizeTag(num) + protowire.SizeVarint(v)
}

func v2SequencePageHeaderSize(endpointID string, epoch, base, start uint64) int {
	return v2StringFieldSize(1, endpointID) +
		v2Uint64FieldSize(2, epoch) +
		v2Uint64FieldSize(3, base) +
		v2Uint64FieldSize(4, start)
}

func v2SequencePageEntrySize(pageSize int) int {
	return protowire.SizeTag(2) + protowire.SizeBytes(pageSize)
}

func v2SequenceElemSize(elemLen int) int {
	return protowire.SizeTag(5) + protowire.SizeBytes(elemLen)
}

func v2SequenceFrameSize(batchSize int) int {
	return protowire.SizeTag(4) + protowire.SizeBytes(batchSize)
}

func fitSequenceElements(headerSize, batchSize int, start, end uint64, limit int, v fwkdl.SequencedValue) (next uint64, payloadBytes, entrySize int) {
	pageSize := headerSize
	next = start
	for next < end {
		elemLen := v.ElementSize(next)
		if elemLen < 0 {
			break
		}
		candPageSize := pageSize + v2SequenceElemSize(elemLen)
		candEntrySize := v2SequencePageEntrySize(candPageSize)
		if v2SequenceFrameSize(batchSize+candEntrySize) > limit {
			break
		}
		pageSize = candPageSize
		payloadBytes += elemLen
		entrySize = candEntrySize
		next++
	}
	return next, payloadBytes, entrySize
}

func appendSequenceElements(slab []byte, start, end uint64, payloadBytes int, v fwkdl.SequencedValue) ([]byte, [][]byte) {
	slab = slices.Grow(slab, payloadBytes)
	elems := make([][]byte, 0, end-start)
	for gen := start; gen < end; gen++ {
		offset := len(slab)
		slab = v.AppendElement(slab, gen)
		elems = append(elems, slab[offset:len(slab):len(slab)])
	}
	return slab, elems
}

func marshalSequenceBatch(stateKey string, pages []*v2pb.SequencePage) ([]byte, error) {
	frame, err := proto.Marshal(&v2pb.SyncRequest{
		Body: &v2pb.SyncRequest_Sequence{
			Sequence: &v2pb.SequenceBatch{
				StateKey: stateKey,
				Pages:    pages,
			},
		},
	})
	if err != nil {
		return nil, fmt.Errorf("p2p-syncer: encode v2 message: %w", err)
	}
	return frame, nil
}

type sequenceFramePacker struct {
	stateKey  string
	baseSize  int
	limit     int
	batchSize int
	pages     []*v2pb.SequencePage
	slab      []byte
	emit      func([]byte)
}

func newSequenceFramePacker(stateKey string, limit int, emit func([]byte)) *sequenceFramePacker {
	baseSize := v2StringFieldSize(1, stateKey)
	return &sequenceFramePacker{
		stateKey:  stateKey,
		baseSize:  baseSize,
		limit:     limit,
		batchSize: baseSize,
		emit:      emit,
	}
}

func (p *sequenceFramePacker) addRange(endpointID string, epoch, base, start, end uint64, v fwkdl.SequencedValue) error {
	if start >= end {
		pageSize := v2SequencePageHeaderSize(endpointID, epoch, base, start)
		entrySize := v2SequencePageEntrySize(pageSize)
		if single := v2SequenceFrameSize(p.baseSize + entrySize); single > p.limit {
			return fmt.Errorf("p2p-syncer: %w: %d bytes, limit %d", errMessageTooLarge, single, p.limit)
		}
		if len(p.pages) > 0 && v2SequenceFrameSize(p.batchSize+entrySize) > p.limit {
			if err := p.flush(); err != nil {
				return err
			}
		}
		p.pages = append(p.pages, &v2pb.SequencePage{
			EndpointId: endpointID,
			Epoch:      epoch,
			Base:       base,
			Start:      start,
		})
		p.batchSize += entrySize
		return nil
	}

	for cur := start; cur < end; {
		headerSize := v2SequencePageHeaderSize(endpointID, epoch, base, cur)
		next, payloadBytes, entrySize := fitSequenceElements(headerSize, p.batchSize, cur, end, p.limit, v)
		if next == cur {
			if len(p.pages) > 0 {
				if err := p.flush(); err != nil {
					return err
				}
				continue
			}
			elemLen := max(v.ElementSize(cur), 0)
			single := v2SequenceFrameSize(p.baseSize + v2SequencePageEntrySize(headerSize+v2SequenceElemSize(elemLen)))
			return fmt.Errorf("p2p-syncer: %w: %d bytes, limit %d", errMessageTooLarge, single, p.limit)
		}
		var elems [][]byte
		p.slab, elems = appendSequenceElements(p.slab, cur, next, payloadBytes, v)
		p.pages = append(p.pages, &v2pb.SequencePage{
			EndpointId: endpointID,
			Epoch:      epoch,
			Base:       base,
			Start:      cur,
			Elements:   elems,
		})
		p.batchSize += entrySize
		cur = next
		if cur < end {
			if err := p.flush(); err != nil {
				return err
			}
		}
	}
	return nil
}

func (p *sequenceFramePacker) flush() error {
	if len(p.pages) == 0 {
		return nil
	}
	frame, err := marshalSequenceBatch(p.stateKey, p.pages)
	p.pages = p.pages[:0]
	p.batchSize = p.baseSize
	p.slab = p.slab[:0]
	if err != nil {
		return err
	}
	p.emit(frame)
	return nil
}

func buildRepairFrame(
	key fwkdl.StateKey,
	endpointID string,
	win sentSequence,
	start uint64,
	limit int,
	slab []byte,
) ([]byte, uint64, []byte, error) {
	stateKey := string(key)
	baseSize := v2StringFieldSize(1, stateKey)
	headerSize := v2SequencePageHeaderSize(endpointID, win.epoch, win.base, start)
	if start >= win.tip {
		single := v2SequenceFrameSize(baseSize + v2SequencePageEntrySize(headerSize))
		if single > limit {
			return nil, 0, slab[:0], fmt.Errorf("p2p-syncer: %w: %d bytes, limit %d", errMessageTooLarge, single, limit)
		}
		frame, err := marshalSequenceBatch(stateKey, []*v2pb.SequencePage{{
			EndpointId: endpointID,
			Epoch:      win.epoch,
			Base:       win.base,
			Start:      start,
		}})
		return frame, win.tip, slab[:0], err
	}
	next, payloadBytes, _ := fitSequenceElements(headerSize, baseSize, start, win.tip, limit, win.value)
	if next == start {
		elemLen := max(win.value.ElementSize(start), 0)
		single := v2SequenceFrameSize(baseSize + v2SequencePageEntrySize(headerSize+v2SequenceElemSize(elemLen)))
		return nil, 0, slab[:0], fmt.Errorf("p2p-syncer: %w: %d bytes, limit %d", errMessageTooLarge, single, limit)
	}
	var elems [][]byte
	slab, elems = appendSequenceElements(slab[:0], start, next, payloadBytes, win.value)
	frame, err := marshalSequenceBatch(stateKey, []*v2pb.SequencePage{{
		EndpointId: endpointID,
		Epoch:      win.epoch,
		Base:       win.base,
		Start:      start,
		Elements:   elems,
	}})
	return frame, next, slab[:0], err
}

type repairKey struct {
	stateKey   fwkdl.StateKey
	endpointID string
}

type repairEntry struct {
	epoch         uint64
	next          uint64
	passStartedAt time.Time
	started       bool
	queued        bool
}

// repairTracker holds at most one pending repair range per live published
// window for one outbound v2 stream. It serves windows in arrival order,
// finishing each window up to the tip seen on the first page of its turn
// before yielding, and yields when an accepted retry rewinds or replaces an
// active turn. Never nest mu with P2PSyncer.sendMu.
type repairTracker struct {
	mu        sync.Mutex
	entries   map[repairKey]*repairEntry
	queue     []repairKey
	turnEnd   uint64
	restart   bool
	nextPrune time.Time
	notify    chan struct{}
}

func newRepairTracker() *repairTracker {
	return &repairTracker{
		entries: map[repairKey]*repairEntry{},
		notify:  make(chan struct{}, 1),
	}
}

func (t *repairTracker) signal() {
	select {
	case t.notify <- struct{}{}:
	default:
	}
}

func (t *repairTracker) addBatch(s *P2PSyncer, req *v2pb.RepairRequest, now time.Time) {
	if len(req.GetRanges()) == 0 {
		return
	}
	key := fwkdl.StateKey(req.GetStateKey())
	valid := s.matchSequencedRepairs(key, req.GetRanges())

	t.mu.Lock()
	t.pruneLocked(now, s.refreshInterval)
	accepted := 0
	for _, vr := range valid {
		rk := repairKey{stateKey: key, endpointID: vr.endpointID}
		e := t.entries[rk]
		if e == nil {
			e = &repairEntry{}
			t.entries[rk] = e
		} else if e.epoch == vr.epoch && e.started && vr.from < e.next && now.Sub(e.passStartedAt) < s.refreshInterval {
			continue
		}
		if e.queued && t.queue[0] == rk && t.turnEnd != 0 && (e.epoch != vr.epoch || vr.from < e.next) {
			t.restart = true
		}
		e.epoch, e.next = vr.epoch, vr.from
		e.started, e.passStartedAt = false, time.Time{}
		if !e.queued {
			e.queued = true
			t.queue = append(t.queue, rk)
		}
		accepted++
	}
	t.mu.Unlock()
	if s.metricsEnabled {
		recordRepairRequestOutcome("ignored", len(req.GetRanges())-len(valid))
		recordRepairRequestOutcome("accepted", accepted)
		recordRepairRequestOutcome("suppressed", len(valid)-accepted)
	}
	if accepted > 0 {
		t.signal()
	}
}

// nextFrame builds one page for the window at the front of the queue. Only the
// stream's sender calls it, so the front entry stays in place while mu is free.
func (t *repairTracker) nextFrame(s *P2PSyncer, limit int, slab []byte, now time.Time) ([]byte, []byte, bool, bool) {
	for {
		t.mu.Lock()
		t.pruneLocked(now, s.refreshInterval)
		if len(t.queue) == 0 {
			t.mu.Unlock()
			return nil, slab, false, false
		}
		if t.restart {
			t.yieldLocked()
		}
		rk := t.queue[0]
		e := t.entries[rk]
		epoch, from := e.epoch, e.next
		t.mu.Unlock()

		var frame []byte
		var next uint64
		win, live := s.lookupSequencedWindow(rk.stateKey, rk.endpointID)
		if live && win.epoch == epoch && (from < win.base || from < win.tip) {
			var err error
			if frame, next, slab, err = buildRepairFrame(rk.stateKey, rk.endpointID, win, max(from, win.base), limit, slab); err != nil {
				frame = nil
			}
		}

		t.mu.Lock()
		done := true
		switch {
		case e.epoch != epoch || e.next != from:
			// A newer request replaced this range while the page was built.
			done = false
			frame = nil
			if t.turnEnd != 0 && (e.epoch != epoch || e.next < from) {
				t.yieldLocked()
			}
		case frame == nil:
			delete(t.entries, rk)
		default:
			if !e.started || t.turnEnd == 0 {
				e.started, e.passStartedAt = true, now
			}
			e.next = next
			if t.turnEnd == 0 {
				t.turnEnd = win.tip
			}
			done = next >= win.tip
			if !done && next >= t.turnEnd {
				t.yieldLocked()
			}
		}
		if done {
			t.restart = false
			t.turnEnd = 0
			t.queue[0] = repairKey{}
			t.queue = t.queue[1:]
			if len(t.queue) == 0 {
				t.queue = nil
			}
			e.queued = false
			if frame != nil {
				if expiry := e.passStartedAt.Add(s.refreshInterval); t.nextPrune.IsZero() || expiry.Before(t.nextPrune) {
					t.nextPrune = expiry
				}
			}
		}
		more := len(t.queue) > 0
		t.mu.Unlock()
		if frame != nil {
			return frame, slab, more, true
		}
	}
}

func (t *repairTracker) yieldLocked() {
	t.restart = false
	t.turnEnd = 0
	if len(t.queue) > 1 {
		rk := t.queue[0]
		t.queue[0] = repairKey{}
		t.queue = append(t.queue[1:], rk)
	}
}

func (t *repairTracker) pruneLocked(now time.Time, refreshInterval time.Duration) {
	if t.nextPrune.IsZero() || now.Before(t.nextPrune) {
		return
	}
	t.nextPrune = time.Time{}
	for rk, e := range t.entries {
		if e.queued {
			continue
		}
		expiry := e.passStartedAt.Add(refreshInterval)
		if !now.Before(expiry) {
			delete(t.entries, rk)
		} else if t.nextPrune.IsZero() || expiry.Before(t.nextPrune) {
			t.nextPrune = expiry
		}
	}
}
