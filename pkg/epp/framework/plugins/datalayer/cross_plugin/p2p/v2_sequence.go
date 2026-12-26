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
	"errors"
	"maps"
	"math"
	"slices"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/protobuf/encoding/protowire"
	"google.golang.org/protobuf/proto"
	ctrl "sigs.k8s.io/controller-runtime"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/p2p/internal/v2pb"
)

const (
	// maxSequencedWindowBytes caps one sequenced window, including
	// sequencedElementOverhead per slot (at most 262,144 slots).
	maxSequencedWindowBytes  int64 = 16 << 20
	sequencedElementOverhead int64 = 64
	// maxSequencedPeerBytes prevents one peer from filling the total receive budget.
	// At 502,048 charged bytes per window (32 prompts totaling 500,000 bytes plus
	// 64 bytes per slot), 128 MiB holds 267 windows per peer.
	maxSequencedPeerBytes int64 = 128 << 20
	// maxSequencedTotalBytes caps cumulative sequenced receive storage across peers
	// (2,138 windows at 502,048 bytes each, or 21 peers of 100 endpoints). A rejected
	// epoch clears on a newer epoch or after the key's TTL, when the next marker
	// ahead of the cursor requests repair from base.
	maxSequencedTotalBytes int64 = 1 << 30
)

var errSequencedWindowTooLarge = errors.New("sequenced window exceeds memory limit")

type sequencedLimits struct {
	window int64
	peer   int64
	total  int64
}

func defaultSequencedLimits() sequencedLimits {
	return sequencedLimits{
		window: maxSequencedWindowBytes,
		peer:   maxSequencedPeerBytes,
		total:  maxSequencedTotalBytes,
	}
}

type sequencedState struct {
	gapStartedAt time.Time
	epoch        uint64
	want         uint64
	retryAt      time.Time
	bytes        int64
	// rejected blocks updates at epoch after limit rejection or peer delete until TTL expiry.
	rejected bool
}

func clampV2ClientFrameBytes(raw uint32) int {
	if raw == 0 || raw > uint32(maxV2MessageBytes) {
		return maxV2MessageBytes
	}
	if raw < uint32(minV2FrameBytes) {
		return minV2FrameBytes
	}
	return int(raw)
}

func (s *P2PSyncer) applySequenceBatchV2(
	key fwkdl.StateKey,
	replica, pod string,
	pages []*v2pb.SequencePage,
	streamSeq uint64,
	now time.Time,
) (bool, []*v2pb.RepairRange) {
	s.recvMu.Lock()
	defer s.recvMu.Unlock()
	accepted, active, _ := s.acceptPeerStreamLocked(linkProtocolV2, replica, pod, streamSeq, false, now)
	if !accepted || !active {
		return active, nil
	}
	ks := s.specs[key]
	if ks == nil || len(pages) == 0 {
		return true, nil
	}
	protoVal, ok := ks.prototype.(fwkdl.SequencedValue)
	if !ok {
		return true, nil
	}
	byEndpoint := s.ensureReceivedLocked(key)
	var singleDirty string
	var dirty map[string]struct{}
	var repairs []*v2pb.RepairRange
	for _, page := range pages {
		repair, changed := s.applySequencePageLocked(key, replica, protoVal, byEndpoint, page, now)
		if repair != nil {
			repairs = append(repairs, repair)
		}
		if !changed {
			continue
		}
		ep := page.GetEndpointId()
		switch {
		case dirty != nil:
			dirty[ep] = struct{}{}
		case singleDirty == "" || singleDirty == ep:
			singleDirty = ep
		default:
			dirty = map[string]struct{}{singleDirty: {}, ep: {}}
		}
	}
	if dirty != nil {
		for _, ep := range slices.Sorted(maps.Keys(dirty)) {
			s.refreshAggregateLocked(key, ep)
		}
	} else if singleDirty != "" {
		s.refreshAggregateLocked(key, singleDirty)
	}
	if len(repairs) > 0 {
		repairs = finalizeRepairsLocked(byEndpoint, replica, repairs)
	}
	if s.metricsEnabled {
		for _, r := range repairs {
			seq := byEndpoint[r.GetEndpointId()].byReplica[replica].seq
			kind := "retry"
			if seq.gapStartedAt.IsZero() {
				seq.gapStartedAt = now
				kind = "initial"
			}
			recordRepairRequested(string(key), kind)
		}
	}
	return true, repairs
}

func finalizeRepairsLocked(
	byEndpoint map[string]receivedEndpoint,
	replica string,
	repairs []*v2pb.RepairRange,
) []*v2pb.RepairRange {
	var seen map[string]struct{}
	if len(repairs) > 1 {
		seen = make(map[string]struct{}, len(repairs))
	}
	out := repairs[:0]
	for _, r := range repairs {
		ep := r.GetEndpointId()
		if seen != nil {
			if _, dup := seen[ep]; dup {
				continue
			}
			seen[ep] = struct{}{}
		}
		rv := byEndpoint[ep].byReplica[replica]
		if rv == nil || rv.seq == nil || rv.seq.rejected || rv.value == nil {
			continue
		}
		cur := rv.value.(fwkdl.SequencedValue)
		from := max(cur.SequenceTip(), cur.SequenceBase())
		if rv.seq.want <= from {
			continue
		}
		r.Epoch = rv.seq.epoch
		r.From = from
		out = append(out, r)
	}
	clear(repairs[len(out):])
	return out
}

func (s *P2PSyncer) applySequencePageLocked(
	key fwkdl.StateKey,
	replica string,
	protoVal fwkdl.SequencedValue,
	byEndpoint map[string]receivedEndpoint,
	page *v2pb.SequencePage,
	now time.Time,
) (*v2pb.RepairRange, bool) {
	if page == nil || page.GetEpoch() == 0 || page.GetBase() > page.GetStart() {
		return nil, false
	}
	elems := page.GetElements()
	start := page.GetStart()
	if uint64(len(elems)) > math.MaxUint64-start {
		return nil, false
	}
	end := start + uint64(len(elems))
	endpointID := page.GetEndpointId()
	if _, ok := s.cache.Load(s.cacheKey(key, endpointID)); !ok {
		return nil, false
	}
	byReplica := byEndpoint[endpointID].byReplica
	if s.deferNewEndpointLocked(linkProtocolV2, key, byEndpoint, endpointID) {
		return nil, false
	}
	existing := byReplica[replica]
	epoch := page.GetEpoch()
	base := page.GetBase()
	if existing != nil && existing.seq != nil {
		if epoch < existing.seq.epoch {
			return nil, false
		}
		// Keep receivedAt fixed so the rejected epoch clears after TTL expiry.
		if epoch == existing.seq.epoch && existing.seq.rejected {
			return nil, false
		}
	}

	rv := existing
	replaced := false
	var cur fwkdl.SequencedValue
	if rv == nil || rv.seq == nil || epoch > rv.seq.epoch {
		var err error
		cur, err = protoVal.NewSequence(base, nil)
		if err != nil {
			s.decodeLog.Do(func() {
				ctrl.LoggerFrom(s.ctx).Error(err, "p2p-syncer: create sequenced value failed", "key", string(key))
			})
			return nil, false
		}
		replaced = true
	} else {
		cur = rv.value.(fwkdl.SequencedValue)
	}

	commitReplaced := func() bool {
		if !replaced {
			return false
		}
		hadValue := existing != nil && existing.value != nil
		s.releaseSequencedBytesLocked(replica, existing)
		if byReplica == nil {
			byReplica = make(map[string]*receivedValue)
			byEndpoint[endpointID] = receivedEndpoint{byReplica: byReplica}
		}
		rv = &receivedValue{
			value:      cur,
			receivedAt: now,
			seq:        &sequencedState{epoch: epoch},
		}
		byReplica[replica] = rv
		replaced = false
		return hadValue
	}

	reject := func(reason string) bool {
		wasReplaced := replaced
		changed := commitReplaced()
		dropped := s.rejectSequencedEpochLocked(replica, rv, key, endpointID, reason, now)
		if wasReplaced {
			return changed
		}
		return dropped
	}

	curBase, tip := cur.SequenceBase(), cur.SequenceTip()
	from := max(tip, base)
	if start > from {
		// Gap pages discard their elements without decoding, so a newer epoch
		// header transitions the window to an empty state at base like a marker.
		changed := commitReplaced()
		if base > curBase {
			trimmed, err := cur.Advance(base, nil)
			if err != nil {
				s.decodeLog.Do(func() {
					ctrl.LoggerFrom(s.ctx).Error(err, "p2p-syncer: trim sequenced value failed", "key", string(key))
				})
				return nil, changed
			}
			newBytes, reason := s.measureSequencedLocked(replica, rv.seq.bytes, trimmed)
			if reason != "" {
				return nil, s.rejectSequencedEpochLocked(replica, rv, key, endpointID, reason, now) || changed
			}
			rv.value = trimmed
			s.setSequencedBytesLocked(replica, rv.seq, newBytes)
			changed = true
		}
		open := rv.seq.want > from && !rv.seq.retryAt.IsZero() && now.Sub(rv.seq.retryAt) < s.refreshInterval
		rv.seq.want = max(rv.seq.want, end)
		if !open {
			rv.seq.retryAt = now
			return &v2pb.RepairRange{EndpointId: endpointID, Epoch: epoch, From: from}, changed
		}
		return nil, changed
	}

	if end <= tip && base <= curBase {
		changed := commitReplaced()
		// Ignore duplicate data pages so they cannot renew TTL or stall retries.
		if len(elems) == 0 && start == tip && rv.seq.want <= tip {
			rv.receivedAt = now
		}
		return nil, changed
	}

	var suffix [][]byte
	if from < end {
		suffix = elems[from-start:]
	}
	var freedBytes int64
	if existing != nil && existing.seq != nil {
		freedBytes = existing.seq.bytes
	}
	minBytes, ok := minSequencedBytes(curBase, tip, base, suffix, s.seqLimits.window)
	if !ok {
		return nil, reject(dropSequenceWindow)
	}
	if reason := s.exceededSequencedLimitLocked(replica, freedBytes, minBytes); reason != "" {
		return nil, reject(reason)
	}

	next, err := cur.Advance(base, suffix)
	if err != nil {
		s.decodeLog.Do(func() {
			ctrl.LoggerFrom(s.ctx).Error(err, "p2p-syncer: advance sequenced value failed", "key", string(key))
		})
		return nil, false
	}
	newBytes, reason := s.measureSequencedLocked(replica, freedBytes, next)
	if reason != "" {
		return nil, reject(reason)
	}

	commitReplaced()
	rv.value = next
	s.setSequencedBytesLocked(replica, rv.seq, newBytes)
	newTip := next.SequenceTip()
	if newTip > tip {
		rv.receivedAt = now
		if newTip >= rv.seq.want {
			if !rv.seq.gapStartedAt.IsZero() {
				if d := now.Sub(rv.seq.gapStartedAt); d >= 0 {
					recordRepairDuration(string(key), d)
				}
				rv.seq.gapStartedAt = time.Time{}
			}
			rv.seq.want = 0
			rv.seq.retryAt = time.Time{}
		} else {
			rv.seq.retryAt = now
		}
	} else if end == newTip && rv.seq.want <= newTip {
		rv.receivedAt = now
	}
	return nil, true
}

// minSequencedBytes counts the overhead of retained and new slots plus the
// suffix payloads. The receiver rejects a page before Advance if these charges
// alone exceed a limit. A retraction can clear a retained payload, so
// measureSequencedLocked checks the exact retained size after Advance.
func minSequencedBytes(curBase, tip, base uint64, suffix [][]byte, limit int64) (int64, bool) {
	if limit <= 0 {
		return 0, false
	}
	maxSlots := uint64(limit / sequencedElementOverhead)
	var retained uint64
	if start := max(curBase, base); tip > start {
		retained = tip - start
	}
	if retained > maxSlots || uint64(len(suffix)) > maxSlots-retained {
		return 0, false
	}
	total := int64(retained) * sequencedElementOverhead //#nosec G115 -- retained <= uint64(limit/sequencedElementOverhead)
	for _, elem := range suffix {
		entry := sequencedElementOverhead + int64(len(elem))
		if entry > limit-total {
			return 0, false
		}
		total += entry
	}
	return total, true
}

func sequencedValueBytes(v fwkdl.SequencedValue, limit int64) (int64, bool) {
	base, tip := v.SequenceBase(), v.SequenceTip()
	if tip < base || limit <= 0 {
		return 0, false
	}
	if tip-base > uint64(limit/sequencedElementOverhead) {
		return 0, false
	}
	var total int64
	for gen := base; gen < tip; gen++ {
		elemSize := int64(v.ElementSize(gen))
		if elemSize < 0 {
			return 0, false
		}
		entry := sequencedElementOverhead + elemSize
		if entry > limit-total {
			return 0, false
		}
		total += entry
	}
	return total, true
}

// measureSequencedLocked returns the bytes charged for v, and the drop reason if
// they exceed a limit.
func (s *P2PSyncer) measureSequencedLocked(replica string, freed int64, v fwkdl.SequencedValue) (int64, string) {
	total, ok := sequencedValueBytes(v, s.seqLimits.window)
	if !ok {
		return 0, dropSequenceWindow
	}
	return total, s.exceededSequencedLimitLocked(replica, freed, total)
}

func (s *P2PSyncer) exceededSequencedLimitLocked(replica string, freed, want int64) string {
	if want < 0 || want > s.seqLimits.window {
		return dropSequenceWindow
	}
	peerAfter := s.seqPeerBytes[replica] - freed
	if want > s.seqLimits.peer-peerAfter {
		return dropSequencePeer
	}
	totalAfter := s.seqTotalBytes - freed
	if want > s.seqLimits.total-totalAfter {
		return dropSequenceTotal
	}
	return ""
}

func (s *P2PSyncer) clearSequencedEpochLocked(replica string, rv *receivedValue, now time.Time) bool {
	hadValue := rv.value != nil
	s.releaseSequencedBytesLocked(replica, rv)
	rv.value = nil
	rv.receivedAt = now
	rv.seq.rejected = true
	rv.seq.gapStartedAt = time.Time{}
	rv.seq.want = 0
	rv.seq.retryAt = time.Time{}
	return hadValue
}

func (s *P2PSyncer) rejectSequencedEpochLocked(
	replica string,
	rv *receivedValue,
	key fwkdl.StateKey,
	endpointID string,
	reason string,
	now time.Time,
) bool {
	s.countDrops(linkProtocolV2, reason, 1)
	hadValue := s.clearSequencedEpochLocked(replica, rv, now)
	s.seqLimitLog.Do(func() {
		ctrl.LoggerFrom(s.ctx).Error(errSequencedWindowTooLarge, "p2p-syncer: dropped sequenced window",
			"key", string(key), "endpoint", endpointID, "replica", replica, "epoch", rv.seq.epoch, "reason", reason)
	})
	return hadValue
}

func (s *P2PSyncer) setSequencedBytesLocked(replica string, seq *sequencedState, next int64) {
	delta := next - seq.bytes
	if delta == 0 {
		return
	}
	seq.bytes = next
	s.seqTotalBytes = max(s.seqTotalBytes+delta, 0)
	updated := s.seqPeerBytes[replica] + delta
	if updated <= 0 {
		delete(s.seqPeerBytes, replica)
		return
	}
	s.seqPeerBytes[replica] = updated
}

func (s *P2PSyncer) releaseSequencedBytesLocked(replica string, rv *receivedValue) {
	if rv == nil || rv.seq == nil || rv.seq.bytes == 0 {
		return
	}
	s.setSequencedBytesLocked(replica, rv.seq, 0)
}

func v2RepairBaseSize(stateKey string) int {
	if len(stateKey) == 0 {
		return 0
	}
	return protowire.SizeTag(1) + protowire.SizeBytes(len(stateKey))
}

func v2RepairFrameSize(reqSize int) int {
	return protowire.SizeTag(2) + protowire.SizeBytes(reqSize)
}

func v2RepairRangeSize(r *v2pb.RepairRange) int {
	return protowire.SizeTag(2) + protowire.SizeBytes(proto.Size(r))
}

func sendRepairRequestsV2(
	stream grpc.BidiStreamingServer[v2pb.SyncRequest, v2pb.SyncResponse],
	stateKey string,
	ranges []*v2pb.RepairRange,
	limit int,
) error {
	baseSize := v2RepairBaseSize(stateKey)
	reqSize := baseSize
	batch := make([]*v2pb.RepairRange, 0, len(ranges))

	flush := func() error {
		if len(batch) == 0 {
			return nil
		}
		err := stream.Send(&v2pb.SyncResponse{
			Body: &v2pb.SyncResponse_Repair{
				Repair: &v2pb.RepairRequest{
					StateKey: stateKey,
					Ranges:   batch,
				},
			},
		})
		// Release batch so a retaining stream can inspect Ranges after Send returns.
		batch = nil
		reqSize = baseSize
		return err
	}

	for _, r := range ranges {
		entrySize := v2RepairRangeSize(r)
		if v2RepairFrameSize(baseSize+entrySize) > limit {
			continue
		}
		if len(batch) > 0 && v2RepairFrameSize(reqSize+entrySize) > limit {
			if err := flush(); err != nil {
				return err
			}
		}
		batch = append(batch, r)
		reqSize += entrySize
	}
	return flush()
}
