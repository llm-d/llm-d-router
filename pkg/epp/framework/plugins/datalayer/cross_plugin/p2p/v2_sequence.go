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
	// maxSequencedWindowBytes caps one received sequenced window, including
	// sequencedElementOverhead per slot (at most 262,144 slots).
	maxSequencedWindowBytes  int64 = 16 << 20
	sequencedElementOverhead int64 = 64
	// maxSequencedPeerBytes prevents one peer from filling the total receive budget.
	maxSequencedPeerBytes int64 = 128 << 20
	// maxSequencedTotalBytes caps cumulative sequenced receive storage across peers.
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
	epoch    uint64
	want     uint64
	retryAt  time.Time
	bytes    int64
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
	accepted, active, _ := s.acceptPeerStreamLocked(replica, pod, streamSeq, false, now)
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
	return true, repairs
}

func (s *P2PSyncer) applySequencePageLocked(
	key fwkdl.StateKey,
	replica string,
	protoVal fwkdl.SequencedValue,
	byEndpoint map[string]map[string]*receivedValue,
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
	byReplica := byEndpoint[endpointID]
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
			byEndpoint[endpointID] = byReplica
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

	reject := func() bool {
		wasReplaced := replaced
		changed := commitReplaced()
		dropped := s.rejectSequencedEpochLocked(replica, rv, key, endpointID, now)
		if wasReplaced {
			return changed
		}
		return dropped
	}

	curBase, tip := cur.SequenceBase(), cur.SequenceTip()
	from := max(tip, base)
	if start > from {
		changed := commitReplaced()
		if base > curBase {
			trimmed, err := cur.Advance(base, nil)
			if err != nil {
				s.decodeLog.Do(func() {
					ctrl.LoggerFrom(s.ctx).Error(err, "p2p-syncer: trim sequenced value failed", "key", string(key))
				})
				return nil, changed
			}
			newBytes, ok := s.measureSequencedLocked(replica, rv.seq.bytes, trimmed)
			if !ok {
				return nil, s.rejectSequencedEpochLocked(replica, rv, key, endpointID, now) || changed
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
	curBytes := int64(0)
	if !replaced {
		curBytes = rv.seq.bytes
	}
	estBytes, ok := s.estimateSequencedBytes(cur, curBase, tip, base, curBytes, suffix)
	if !ok || !s.fitsSequencedLimitsLocked(replica, freedBytes, estBytes) {
		return nil, reject()
	}

	next, err := cur.Advance(base, suffix)
	if err != nil {
		s.decodeLog.Do(func() {
			ctrl.LoggerFrom(s.ctx).Error(err, "p2p-syncer: advance sequenced value failed", "key", string(key))
		})
		return nil, false
	}
	newBytes, ok := s.measureSequencedLocked(replica, freedBytes, next)
	if !ok {
		return nil, reject()
	}

	commitReplaced()
	rv.value = next
	s.setSequencedBytesLocked(replica, rv.seq, newBytes)
	newTip := next.SequenceTip()
	if newTip > tip {
		rv.receivedAt = now
		if newTip >= rv.seq.want {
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

func (s *P2PSyncer) estimateSequencedBytes(
	cur fwkdl.SequencedValue,
	curBase, tip, base uint64,
	curBytes int64,
	suffix [][]byte,
) (int64, bool) {
	if s.seqLimits.window <= 0 {
		return 0, false
	}
	var trimmed int64
	if base > curBase {
		trimEnd := min(base, tip)
		for gen := curBase; gen < trimEnd; gen++ {
			trimmed += sequencedElementOverhead + int64(cur.ElementSize(gen))
		}
	}
	total := max(curBytes-trimmed, 0)
	for _, elem := range suffix {
		entry := sequencedElementOverhead + int64(len(elem))
		if entry > s.seqLimits.window-total {
			return 0, false
		}
		total += entry
	}
	return total, true
}

func (s *P2PSyncer) measureSequencedLocked(replica string, freed int64, v fwkdl.SequencedValue) (int64, bool) {
	base, tip := v.SequenceBase(), v.SequenceTip()
	if tip < base || s.seqLimits.window <= 0 {
		return 0, false
	}
	if tip-base > uint64(s.seqLimits.window/sequencedElementOverhead) {
		return 0, false
	}
	var total int64
	for gen := base; gen < tip; gen++ {
		entry := sequencedElementOverhead + int64(v.ElementSize(gen))
		if entry > s.seqLimits.window-total {
			return 0, false
		}
		total += entry
	}
	if !s.fitsSequencedLimitsLocked(replica, freed, total) {
		return 0, false
	}
	return total, true
}

func (s *P2PSyncer) fitsSequencedLimitsLocked(replica string, freed, want int64) bool {
	if want < 0 || want > s.seqLimits.window {
		return false
	}
	peerAfter := s.seqPeerBytes[replica] - freed
	if want > s.seqLimits.peer-peerAfter {
		return false
	}
	totalAfter := s.seqTotalBytes - freed
	return want <= s.seqLimits.total-totalAfter
}

func (s *P2PSyncer) rejectSequencedEpochLocked(
	replica string,
	rv *receivedValue,
	key fwkdl.StateKey,
	endpointID string,
	now time.Time,
) bool {
	hadValue := rv.value != nil
	s.releaseSequencedBytesLocked(replica, rv)
	rv.value = nil
	rv.receivedAt = now
	rv.seq.rejected = true
	rv.seq.want = 0
	rv.seq.retryAt = time.Time{}
	s.seqLimitLog.Do(func() {
		ctrl.LoggerFrom(s.ctx).Error(errSequencedWindowTooLarge, "p2p-syncer: dropped sequenced window",
			"key", string(key), "endpoint", endpointID, "replica", replica, "epoch", rv.seq.epoch)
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
		batch = batch[:0]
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
