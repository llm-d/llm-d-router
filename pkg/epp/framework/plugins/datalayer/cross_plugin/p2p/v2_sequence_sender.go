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
	"sync/atomic"
	"time"
	"unicode/utf8"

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

	// maxLiveFramesPerRepair bounds live bulk frames between repair pages.
	maxLiveFramesPerRepair = 4
)

type failedSnapshot struct {
	err   error
	limit int
}

type sentSequence struct {
	elemSizes  []int
	elemCap    int // Original allocation length across successive trims.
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
	anySeqDelta := false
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
			var sizes []int
			var elemCap int
			if prev != nil && prev.elemSizes != nil && prev.epoch == r.epoch && prev.tip == r.tip && r.base < r.tip {
				sizes, elemCap = trimSizes(prev.elemSizes, prev.elemCap, r.base-prev.base)
			}
			prev = &sentSequence{
				elemSizes:  sizes,
				elemCap:    elemCap,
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
		anySeqDelta = anySeqDelta || (r.sendSeq && r.sendFrom < r.tip)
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
	allSeqIdle := anySeqDelta && s.allSequencedPeersIdle(isPriorityStateKey(key))
	s.sendMu.Unlock()

	queued := 0
	if anySeqSend {
		queued += s.enqueueSequencedPagesV2(key, reads, allSeqIdle, failures)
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

func (s *P2PSyncer) enqueueSequencedPagesV2(key fwkdl.StateKey, reads []sequencedRead, allSeqIdle bool, failures map[string]error) int {
	var seqFailed []*sequencedRead
	n := 0
	for i := range reads {
		if reads[i].sendSeq {
			n++
		}
	}
	backing := make([]transfer, n)
	jobs := make([]*transfer, 0, n)
	for i := range reads {
		r := &reads[i]
		if !r.sendSeq {
			continue
		}
		header := v2SequencePageHeaderSize(r.endpointID, r.epoch, r.base, r.tip)
		fits := func(n int) bool {
			return v2SequenceFrameSize(v2StringFieldSize(string(key))+v2SequencePageEntrySize(header+n)) <= maxV2MessageBytes
		}
		valid := fits(0)
		var sizes []int
		if valid && r.sendFrom < r.tip {
			from := r.base
			if allSeqIdle {
				from = r.sendFrom
			}
			sizes = sequenceElementSizes(r.val, from, r.tip)
			for _, size := range sizes[r.sendFrom-from:] {
				if size == 0 || !fits(size) {
					valid = false
					break
				}
			}
		}
		switch {
		case !valid:
			failures[r.endpointID] = errMessageTooLarge
		case !utf8.ValidString(string(key)) || !utf8.ValidString(r.endpointID):
			_, failures[r.endpointID] = marshalSequenceBatch(string(key), []*v2pb.SequencePage{{EndpointId: r.endpointID}})
		default:
			job := &backing[len(jobs)]
			*job = transfer{
				id: s.cacheKey(key, r.endpointID), kind: transferSequence, priority: isPriorityStateKey(key),
				epoch: r.epoch, base: r.base, from: r.sendFrom, tip: r.tip, elemSizes: sizes,
			}
			if r.sendFrom < r.tip {
				job.val = r.val
			}
			jobs = append(jobs, job)
			continue
		}
		seqFailed = append(seqFailed, r)
	}
	// Delete may have retired this epoch while we measured its elements.
	s.sendMu.Lock()
	defer s.sendMu.Unlock()
	for _, r := range seqFailed {
		if cur := s.seqSent[key][r.endpointID]; cur != nil && cur.epoch == r.epoch {
			deleteMapEntry(s.seqSent, key, r.endpointID)
		}
	}
	jobs = slices.DeleteFunc(jobs, func(j *transfer) bool {
		cur := s.seqSent[key][j.id[1]]
		if cur == nil || cur.epoch != j.epoch {
			// Other entries can keep the publication array reachable.
			j.releaseInputs()
			return true
		}
		// A trim can commit while a delta is being measured.
		if j.from < j.tip && cur.tip == j.tip && cur.base > j.base {
			if cur.base >= j.sizeBase() {
				j.trim(cur)
			} else {
				j.base, j.val = cur.base, cur.value
			}
		}
		if j.elemSizes != nil && cur.base == j.sizeBase() && cur.tip == j.tip && cur.elemSizes == nil {
			cur.elemSizes, cur.elemCap = j.elemSizes, len(j.elemSizes)
		}
		return false
	})
	if len(jobs) > 0 {
		s.scheduleBatch(time.Now(), v2CapSequenced, jobs, s.seqSent[key])
	}
	return len(jobs)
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
	var jobs []*transfer
	var v1Msgs [][]byte
	var recordFailures map[string]error
	if len(snapValues) > 0 {
		jobs, v1Msgs, recordFailures = s.encodeSnapshotsV2(key, snapValues, hasV1, hasV2Snap, v2SnapLimit, failures)
	}
	s.sendMu.Lock()
	defer s.sendMu.Unlock()
	stillV1, stillV2Snap, _, _ := s.sequencedPeerModes()
	keep := stillV1 || stillV2Snap
	stale := false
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
			delete(snapValues, id)
			stale = true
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
	if !keep {
		return 0
	}
	if stale {
		jobs = slices.DeleteFunc(jobs, func(j *transfer) bool {
			_, ok := snapValues[j.id[1]]
			if !ok {
				j.releaseInputs()
			}
			return !ok
		})
		if hasV1 {
			v1Msgs = nil
			if len(snapValues) > 0 {
				_, v1Msgs, _ = s.encodeSnapshotsV2(key, snapValues, hasV1, hasV2Snap, v2SnapLimit, failures)
			}
		}
	}
	s.queueTransfersV2(v2CapSnapshot, jobs)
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

func (s *P2PSyncer) enqueueSequenceMarkersTo(link *peerLink, q *linkQueue) {
	if s.isLeaving() || link.v2Cap.Load() != v2CapSequenced {
		return
	}
	s.sendMu.Lock()
	defer s.sendMu.Unlock()
	s.outbound.mu.Lock()
	defer s.outbound.mu.Unlock()
	for key, byEp := range s.seqSent {
		for id, win := range byEp {
			if s.isLeaving() {
				return
			}
			q.offer(&transfer{
				id: s.cacheKey(key, id), kind: transferSequence, priority: isPriorityStateKey(key),
				epoch: win.epoch, base: win.base, from: win.tip, tip: win.tip,
			}, false)
		}
	}
}

func (s *P2PSyncer) lookupSequencedWindow(key fwkdl.StateKey, endpointID string) (sentSequence, bool) {
	s.sendMu.Lock()
	ss := s.seqSent[key][endpointID]
	if ss == nil {
		s.sendMu.Unlock()
		return sentSequence{}, false
	}
	w := *ss
	s.sendMu.Unlock()
	if w.elemSizes == nil && w.base < w.tip {
		w.elemSizes = sequenceElementSizes(w.value, w.base, w.tip)
		w.elemCap = len(w.elemSizes)
		s.sendMu.Lock()
		// Each window change replaces the entire sentSequence, including its value.
		if cur := s.seqSent[key][endpointID]; cur == ss && len(cur.elemSizes) == 0 {
			cur.elemSizes, cur.elemCap = w.elemSizes, w.elemCap
		}
		s.sendMu.Unlock()
	}
	return w, true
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

func v2StringFieldSize(s string) int {
	if len(s) == 0 {
		return 0
	}
	return protowire.SizeTag(1) + protowire.SizeBytes(len(s))
}

func v2Uint64FieldSize(num protowire.Number, v uint64) int {
	if v == 0 {
		return 0
	}
	return protowire.SizeTag(num) + protowire.SizeVarint(v)
}

func v2SequencePageHeaderSize(endpointID string, epoch, base, start uint64) int {
	return v2StringFieldSize(endpointID) +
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

// Compact geometrically so one-at-a-time trims have linear total copy cost.
func trimSizes(sizes []int, elemCap int, drop uint64) ([]int, int) {
	tail := sizes[drop:]
	if elemCap >= 64 && len(tail)*2 <= elemCap {
		return slices.Clone(tail), len(tail)
	}
	return tail, elemCap
}

func sequenceElementSizes(v fwkdl.SequencedValue, base, tip uint64) []int {
	sizes := make([]int, tip-base)
	for i := range sizes {
		n := v.ElementSize(base + uint64(i))
		if n >= 0 && n <= fwkdl.MaxSequencedElementBytes {
			sizes[i] = v2SequenceElemSize(n)
		}
	}
	return sizes
}

func (j *transfer) sizeBase() uint64 {
	return j.tip - uint64(len(j.elemSizes))
}

// The scratch buffer stores raw payloads without the tag or length prefix.
func (j *transfer) payloadSize(end uint64) int {
	if j.from >= end {
		return 0
	}
	base := j.sizeBase()
	total := 0
	for _, wire := range j.elemSizes[j.from-base : end-base] {
		n := wire - protowire.SizeTag(5)
		width := 1
		for v2SequenceElemSize(n-width) > wire {
			width++
		}
		total += n - width
	}
	return total
}

func (j *transfer) fitSequenceElements(headerSize, batchSize int, end uint64, limit int) (next uint64, payloadBytes, entrySize int) {
	pageSize := headerSize
	next = j.from
	base := j.sizeBase()
	for next < end {
		wire := j.elemSizes[next-base]
		candPageSize := pageSize + wire
		candEntrySize := v2SequencePageEntrySize(candPageSize)
		if wire == 0 || v2SequenceFrameSize(batchSize+candEntrySize) > limit {
			break
		}
		pageSize = candPageSize
		entrySize = candEntrySize
		next++
	}
	return next, j.payloadSize(next), entrySize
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
// active turn. Nested locks follow recvMu -> sendMu -> repairTracker.mu ->
// outbound.mu. Release the tracker lock before looking up a window.
type repairTracker struct {
	mu        sync.Mutex
	entries   map[repairKey]*repairEntry
	queue     []repairKey
	pending   atomic.Bool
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
	accepted, capped := 0, 0
	for _, vr := range valid {
		rk := repairKey{stateKey: key, endpointID: vr.endpointID}
		e := t.entries[rk]
		if e != nil && e.queued && e.epoch == vr.epoch && e.next == vr.from {
			continue
		}
		if (e == nil || !e.queued) && len(t.queue) >= sendQueueLimit {
			capped++
			continue
		}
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
			t.pending.Store(true)
		}
		accepted++
	}
	t.mu.Unlock()
	if s.metricsEnabled {
		recordRepairRequestOutcome("ignored", len(req.GetRanges())-len(valid))
		recordRepairRequestOutcome("accepted", accepted)
		recordRepairRequestOutcome("suppressed", len(valid)-accepted-capped)
		recordRepairRequestOutcome("capped", capped)
	}
	if accepted > 0 {
		t.signal()
	}
}

// Called after releasing outbound.mu. The writer promotes the next range on notify.
func (t *repairTracker) failRange(job *transfer, now time.Time) {
	rk := repairKey{fwkdl.StateKey(job.id[0]), job.id[1]}
	t.mu.Lock()
	t.advanceLocked(rk, job.epoch, job.requested, 0, 0, 0, false, now, 0)
	t.mu.Unlock()
	t.signal()
}

func (t *repairTracker) advanceLocked(rk repairKey, epoch, from, next, target, tip uint64, sent bool, now time.Time, refresh time.Duration) {
	if len(t.queue) > 0 && t.queue[0] == rk {
		e := t.entries[rk]
		done := true
		switch {
		case e.epoch != epoch || e.next != from:
			// A newer request replaced this range while the page was built.
			done = false
			if t.turnEnd != 0 && (e.epoch != epoch || e.next < from) {
				t.yieldLocked()
			}
		case !sent:
			delete(t.entries, rk)
		default:
			if !e.started || t.turnEnd == 0 {
				e.started, e.passStartedAt = true, now
			}
			e.next = next
			if t.turnEnd == 0 {
				t.turnEnd = target
			}
			done = next >= tip
			if !done && next >= t.turnEnd {
				t.yieldLocked()
			}
		}
		if done {
			t.restart = false
			t.turnEnd = 0
			t.queue[0] = repairKey{}
			t.queue = t.queue[1:]
			t.pending.Store(len(t.queue) > 0)
			if len(t.queue) == 0 {
				t.queue = nil
			}
			e.queued = false
			if sent {
				if expiry := e.passStartedAt.Add(refresh); t.nextPrune.IsZero() || expiry.Before(t.nextPrune) {
					t.nextPrune = expiry
				}
			}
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
