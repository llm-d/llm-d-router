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
	"encoding/binary"
	"fmt"
	"maps"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/testing/protocmp"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/internal/crossreplica"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/p2p/internal/v2pb"
)

const testPrefixStateKey = fwkdl.StateKey("prefix")

type prefixHarness struct {
	mu       sync.Mutex
	local    map[string]*attrprefix.PrefixHashSet
	rebuilds atomic.Int64
}

func newPrefixHarness() *prefixHarness {
	return &prefixHarness{local: map[string]*attrprefix.PrefixHashSet{}}
}

func (h *prefixHarness) spec() fwkdl.CrossReplicaSpec {
	return fwkdl.CrossReplicaSpec{
		StateKey: testPrefixStateKey,
		Read: func(endpointID string) fwkdl.Cloneable {
			h.mu.Lock()
			defer h.mu.Unlock()
			if v := h.local[endpointID]; v != nil {
				return v.Clone()
			}
			return &attrprefix.PrefixHashSet{}
		},
		Aggregate: func(values []any) any {
			h.rebuilds.Add(1)
			out := &attrprefix.PrefixHashSet{}
			for _, v := range values {
				set, ok := v.(*attrprefix.PrefixHashSet)
				if !ok || set == nil {
					continue
				}
				out.Prompts = append(out.Prompts, set.Prompts...)
			}
			return out
		},
	}
}

func newSequenceTestSyncer(t testing.TB, ttl, refresh time.Duration) (*P2PSyncer, *prefixHarness) {
	t.Helper()
	ctx, cancel := context.WithCancel(t.Context())
	s := newP2PSyncer(ctx, "p2p", "recv", "127.0.0.1:0", "", ttl, refresh)
	s.acceptAnyAddress = true
	s.protocolVersion = protocolVersionV2
	t.Cleanup(cancel)
	return s, newPrefixHarness()
}

func registerPrefixEndpoints(t testing.TB, s *P2PSyncer, h *prefixHarness, endpoints ...string) {
	t.Helper()
	require.Empty(t, s.SetBatch(t.Context(), h.spec(), endpoints, time.Second))
}

func encodePrompt(hashes ...uint64) []byte {
	out := make([]byte, 8*len(hashes))
	for i, h := range hashes {
		binary.LittleEndian.PutUint64(out[8*i:], h)
	}
	return out
}

func encodeRetract(gen uint64) []byte {
	out := make([]byte, 9)
	out[0] = 0
	binary.LittleEndian.PutUint64(out[1:], gen)
	return out
}

func dialV2Sync(t testing.TB, addr, replicaID string, maxFrame uint32) (grpc.BidiStreamingClient[v2pb.SyncRequest, v2pb.SyncResponse], *v2pb.HelloAck) {
	t.Helper()
	conn, err := grpc.NewClient(addr,
		grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithDefaultCallOptions(
			grpc.MaxCallSendMsgSize(maxV2MessageBytes),
			grpc.MaxCallRecvMsgSize(maxV2MessageBytes),
		),
	)
	require.NoError(t, err)
	t.Cleanup(func() { _ = conn.Close() })

	stream, err := v2pb.NewPeerSyncClient(conn).Sync(t.Context())
	require.NoError(t, err)
	require.NoError(t, stream.Send(&v2pb.SyncRequest{
		Body: &v2pb.SyncRequest_Hello{
			Hello: &v2pb.Hello{
				ReplicaId:     replicaID,
				PodName:       "peer-pod",
				MaxFrameBytes: maxFrame,
				Capabilities:  []v2pb.Capability{v2pb.Capability_CAPABILITY_SNAPSHOTS},
			},
		},
	}))
	resp, err := stream.Recv()
	require.NoError(t, err)
	ack := resp.GetHelloAck()
	require.NotNil(t, ack)
	return stream, ack
}

func storedPrefix(s *P2PSyncer, endpointID, replica string) (*attrprefix.PrefixHashSet, *sequencedState, time.Time, bool) {
	s.recvMu.Lock()
	defer s.recvMu.Unlock()
	rv := s.received[testPrefixStateKey][endpointID][replica]
	if rv == nil {
		return nil, nil, time.Time{}, false
	}
	var set *attrprefix.PrefixHashSet
	if rv.value != nil {
		set = rv.value.(*attrprefix.PrefixHashSet)
	}
	var seqCopy *sequencedState
	if rv.seq != nil {
		cp := *rv.seq
		seqCopy = &cp
	}
	return set, seqCopy, rv.receivedAt, true
}

func TestV2SequenceStreamHandshakeRepairAndSupersede(t *testing.T) {
	s, h := newSequenceTestSyncer(t, time.Second, 100*time.Millisecond)
	require.NoError(t, s.Start(t.Context()))
	registerPrefixEndpoints(t, s, h, testEndpointID)

	stream1, ack := dialV2Sync(t, s.listener.Addr().String(), "peer-1", uint32(maxV2MessageBytes))
	assert.True(t, hasV2Capability(ack.GetCapabilities(), v2pb.Capability_CAPABILITY_SNAPSHOTS))
	assert.True(t, hasV2Capability(ack.GetCapabilities(), v2pb.Capability_CAPABILITY_SEQUENCED))

	// Send a marker ahead of the empty window to trigger a RepairRequest.
	require.NoError(t, stream1.Send(&v2pb.SyncRequest{
		Body: &v2pb.SyncRequest_Sequence{
			Sequence: &v2pb.SequenceBatch{
				StateKey: string(testPrefixStateKey),
				Pages: []*v2pb.SequencePage{{
					EndpointId: testEndpointID,
					Epoch:      1,
					Base:       5,
					Start:      8,
				}},
			},
		},
	}))
	resp, err := stream1.Recv()
	require.NoError(t, err)
	wantRepair := &v2pb.RepairRequest{
		StateKey: string(testPrefixStateKey),
		Ranges: []*v2pb.RepairRange{{
			EndpointId: testEndpointID,
			Epoch:      1,
			From:       5,
		}},
	}
	assert.Empty(t, cmp.Diff(wantRepair, resp.GetRepair(), protocmp.Transform()))

	// Deliver an exact MaxSequencedElementBytes prompt on the wire.
	maxPrompt := make([]byte, fwkdl.MaxSequencedElementBytes)
	binary.LittleEndian.PutUint64(maxPrompt, 42)
	require.NoError(t, stream1.Send(&v2pb.SyncRequest{
		Body: &v2pb.SyncRequest_Sequence{
			Sequence: &v2pb.SequenceBatch{
				StateKey: string(testPrefixStateKey),
				Pages: []*v2pb.SequencePage{{
					EndpointId: testEndpointID,
					Epoch:      2,
					Base:       0,
					Start:      0,
					Elements:   [][]byte{maxPrompt},
				}},
			},
		},
	}))
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		set, _, _, ok := storedPrefix(s, testEndpointID, "peer-1")
		if !assert.True(c, ok) || !assert.NotNil(c, set) {
			return
		}
		if assert.Len(c, set.Prompts, 1) {
			assert.Len(c, set.Prompts[0], fwkdl.MaxSequencedElementBytes/8)
			assert.Equal(c, uint64(42), set.Prompts[0][0])
		}
	}, eventually, tick)

	// A newer stream for the same replica supersedes stream1 with Aborted.
	stream2, _ := dialV2Sync(t, s.listener.Addr().String(), "peer-1", uint32(maxV2MessageBytes))
	require.NoError(t, stream1.Send(&v2pb.SyncRequest{
		Body: &v2pb.SyncRequest_Sequence{
			Sequence: &v2pb.SequenceBatch{
				StateKey: string(testPrefixStateKey),
				Pages: []*v2pb.SequencePage{{
					EndpointId: testEndpointID,
					Epoch:      2,
					Base:       0,
					Start:      1,
					Elements:   [][]byte{encodePrompt(99)},
				}},
			},
		},
	}))
	_, err = stream1.Recv()
	require.Equal(t, codes.Aborted, status.Code(err))

	// stream2 remains active and applies its page.
	require.NoError(t, stream2.Send(&v2pb.SyncRequest{
		Body: &v2pb.SyncRequest_Sequence{
			Sequence: &v2pb.SequenceBatch{
				StateKey: string(testPrefixStateKey),
				Pages: []*v2pb.SequencePage{{
					EndpointId: testEndpointID,
					Epoch:      2,
					Base:       0,
					Start:      1,
					Elements:   [][]byte{encodePrompt(77)},
				}},
			},
		},
	}))
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		set, _, _, ok := storedPrefix(s, testEndpointID, "peer-1")
		if !assert.True(c, ok) || !assert.NotNil(c, set) || !assert.Len(c, set.Prompts, 2) {
			return
		}
		assert.Equal(c, []uint64{77}, set.Prompts[1])
	}, eventually, tick)
}

func TestV2SequenceRepairPackingRespectsClientFrameLimit(t *testing.T) {
	s, h := newSequenceTestSyncer(t, time.Second, 100*time.Millisecond)
	require.NoError(t, s.Start(t.Context()))
	const totalEndpoints = 60
	endpoints := make([]string, totalEndpoints)
	pages := make([]*v2pb.SequencePage, totalEndpoints)
	for i := range totalEndpoints {
		ep := fmt.Sprintf("ns/endpoint-with-long-identifier-%03d", i)
		endpoints[i] = ep
		pages[i] = &v2pb.SequencePage{EndpointId: ep, Epoch: 1, Base: 0, Start: 3}
	}
	registerPrefixEndpoints(t, s, h, endpoints...)

	stream, _ := dialV2Sync(t, s.listener.Addr().String(), "peer-1", uint32(minV2FrameBytes))
	require.NoError(t, stream.Send(&v2pb.SyncRequest{
		Body: &v2pb.SyncRequest_Sequence{
			Sequence: &v2pb.SequenceBatch{StateKey: string(testPrefixStateKey), Pages: pages},
		},
	}))

	var frames int
	seen := map[string]struct{}{}
	for len(seen) < totalEndpoints {
		resp, err := stream.Recv()
		require.NoError(t, err)
		assert.LessOrEqual(t, proto.Size(resp), minV2FrameBytes)
		frames++
		for _, r := range resp.GetRepair().GetRanges() {
			seen[r.GetEndpointId()] = struct{}{}
			assert.Equal(t, uint64(0), r.GetFrom())
		}
	}
	assert.Greater(t, frames, 1)
}

func TestV2SequenceGapTrimAndFastForward(t *testing.T) {
	s, h := newSequenceTestSyncer(t, time.Second, 100*time.Millisecond)
	registerPrefixEndpoints(t, s, h, testEndpointID)
	t0 := time.Unix(100, 0)

	// Start at base > 0 after another endpoint was deleted elsewhere.
	active, repairs := s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", []*v2pb.SequencePage{{
		EndpointId: testEndpointID,
		Epoch:      1,
		Base:       10,
		Start:      10,
		Elements:   [][]byte{encodePrompt(10), encodePrompt(11), encodePrompt(12)},
	}}, 1, t0)
	require.True(t, active)
	assert.Empty(t, repairs)

	// Gap with base advanced from 10 to 12 trims [10,12), rebuilds, and does not renew TTL.
	t1 := t0.Add(50 * time.Millisecond)
	active, repairs = s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", []*v2pb.SequencePage{{
		EndpointId: testEndpointID,
		Epoch:      1,
		Base:       12,
		Start:      14,
		Elements:   [][]byte{encodePrompt(14)},
	}}, 1, t1)
	require.True(t, active)
	want := []*v2pb.RepairRange{{EndpointId: testEndpointID, Epoch: 1, From: 13}}
	assert.Empty(t, cmp.Diff(want, repairs, protocmp.Transform()))
	set, seq, recvAt, ok := storedPrefix(s, testEndpointID, "peer-1")
	require.True(t, ok)
	assert.Equal(t, uint64(12), set.SequenceBase())
	assert.Equal(t, uint64(13), set.SequenceTip())
	assert.Equal(t, [][]uint64{{12}}, set.Prompts)
	assert.Equal(t, uint64(15), seq.want)
	assert.True(t, recvAt.Equal(t0), "gap trim must not renew receivedAt")
	snap, _, hasSnap := s.PeerSnapshot(h.spec(), testEndpointID)
	require.True(t, hasSnap)
	assert.Equal(t, [][]uint64{{12}}, snap.(*attrprefix.PrefixHashSet).Prompts)

	// Cursor behind base with start == base fast-forwards without a repair request.
	t2 := t1.Add(20 * time.Millisecond)
	active, repairs = s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", []*v2pb.SequencePage{{
		EndpointId: testEndpointID,
		Epoch:      1,
		Base:       20,
		Start:      20,
		Elements:   [][]byte{encodePrompt(20)},
	}}, 1, t2)
	require.True(t, active)
	assert.Empty(t, repairs)
	set, seq, recvAt, ok = storedPrefix(s, testEndpointID, "peer-1")
	require.True(t, ok)
	assert.Equal(t, uint64(20), set.SequenceBase())
	assert.Equal(t, uint64(21), set.SequenceTip())
	assert.Equal(t, uint64(0), seq.want)
	assert.True(t, recvAt.Equal(t2))

	// Cursor behind base with a gap trims to empty [30,30) and requests from 30.
	t3 := t2.Add(20 * time.Millisecond)
	active, repairs = s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", []*v2pb.SequencePage{{
		EndpointId: testEndpointID,
		Epoch:      1,
		Base:       30,
		Start:      33,
	}}, 1, t3)
	require.True(t, active)
	assert.Empty(t, cmp.Diff([]*v2pb.RepairRange{{EndpointId: testEndpointID, Epoch: 1, From: 30}}, repairs, protocmp.Transform()))
	set, seq, recvAt, ok = storedPrefix(s, testEndpointID, "peer-1")
	require.True(t, ok)
	assert.Equal(t, uint64(30), set.SequenceBase())
	assert.Equal(t, uint64(30), set.SequenceTip())
	assert.Equal(t, uint64(33), seq.want)
	assert.True(t, recvAt.Equal(t2))
}

func TestV2SequenceRepairTargetTracksExclusiveEnd(t *testing.T) {
	s, h := newSequenceTestSyncer(t, time.Second, 100*time.Millisecond)
	registerPrefixEndpoints(t, s, h, testEndpointID)
	t0 := time.Unix(100, 0)

	s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", []*v2pb.SequencePage{
		{EndpointId: testEndpointID, Epoch: 1, Base: 0, Start: 0, Elements: [][]byte{encodePrompt(0), encodePrompt(1)}},
		{EndpointId: testEndpointID, Epoch: 1, Base: 0, Start: 4, Elements: [][]byte{encodePrompt(4), encodePrompt(5)}},
	}, 1, t0)

	_, seq, _, ok := storedPrefix(s, testEndpointID, "peer-1")
	require.True(t, ok)
	assert.Equal(t, uint64(6), seq.want)

	// Filling [2,4) keeps want at 6 because [4,6) was discarded.
	s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", []*v2pb.SequencePage{
		{EndpointId: testEndpointID, Epoch: 1, Base: 0, Start: 2, Elements: [][]byte{encodePrompt(2), encodePrompt(3)}},
	}, 1, t0.Add(20*time.Millisecond))
	_, seq, _, ok = storedPrefix(s, testEndpointID, "peer-1")
	require.True(t, ok)
	assert.Equal(t, uint64(6), seq.want)

	// Filling [4,6) clears the open repair target.
	s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", []*v2pb.SequencePage{
		{EndpointId: testEndpointID, Epoch: 1, Base: 0, Start: 4, Elements: [][]byte{encodePrompt(4), encodePrompt(5)}},
	}, 1, t0.Add(40*time.Millisecond))
	set, seq, _, ok := storedPrefix(s, testEndpointID, "peer-1")
	require.True(t, ok)
	assert.Equal(t, uint64(6), set.SequenceTip())
	assert.Equal(t, uint64(0), seq.want)
}

func TestV2SequenceDuplicateAndMarkerHandling(t *testing.T) {
	s, h := newSequenceTestSyncer(t, time.Second, 100*time.Millisecond)
	registerPrefixEndpoints(t, s, h, testEndpointID)
	t0 := time.Unix(100, 0)

	s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", []*v2pb.SequencePage{{
		EndpointId: testEndpointID,
		Epoch:      1,
		Base:       0,
		Start:      0,
		Elements:   [][]byte{encodePrompt(1), encodePrompt(2)},
	}}, 1, t0)
	_, verBefore, ok := s.PeerSnapshot(h.spec(), testEndpointID)
	require.True(t, ok)
	rebuildsBefore := h.rebuilds.Load()

	// Matching empty marker refreshes receivedAt without rebuilding or bumping version.
	t1 := t0.Add(40 * time.Millisecond)
	_, repairs := s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", []*v2pb.SequencePage{{
		EndpointId: testEndpointID,
		Epoch:      1,
		Base:       0,
		Start:      2,
	}}, 1, t1)
	assert.Empty(t, repairs)
	_, verAfter, _ := s.PeerSnapshot(h.spec(), testEndpointID)
	assert.Equal(t, verBefore, verAfter)
	assert.Equal(t, rebuildsBefore, h.rebuilds.Load())
	_, _, recvAt, _ := storedPrefix(s, testEndpointID, "peer-1")
	assert.True(t, recvAt.Equal(t1))

	// Stale marker does not refresh receivedAt.
	t2 := t1.Add(40 * time.Millisecond)
	s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", []*v2pb.SequencePage{{
		EndpointId: testEndpointID,
		Epoch:      1,
		Base:       0,
		Start:      1,
	}}, 1, t2)
	_, _, recvAt, _ = storedPrefix(s, testEndpointID, "peer-1")
	assert.True(t, recvAt.Equal(t1))

	// Open a gap, then replay a duplicate data page ending at the cursor before retry deadline.
	tGap := t2.Add(10 * time.Millisecond)
	_, repairs = s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", []*v2pb.SequencePage{{
		EndpointId: testEndpointID,
		Epoch:      1,
		Base:       0,
		Start:      4,
		Elements:   [][]byte{encodePrompt(4)},
	}}, 1, tGap)
	require.Len(t, repairs, 1)

	tDup := tGap.Add(80 * time.Millisecond)
	s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", []*v2pb.SequencePage{{
		EndpointId: testEndpointID,
		Epoch:      1,
		Base:       0,
		Start:      0,
		Elements:   [][]byte{encodePrompt(1), encodePrompt(2)},
	}}, 1, tDup)
	_, seq, recvAt, _ := storedPrefix(s, testEndpointID, "peer-1")
	assert.True(t, recvAt.Equal(t1), "duplicate data page must not renew receivedAt")
	assert.True(t, seq.retryAt.Equal(tGap), "duplicate data page must not reset retryAt")

	// Empty marker at the cursor while a gap is open does not refresh receivedAt.
	s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", []*v2pb.SequencePage{{
		EndpointId: testEndpointID,
		Epoch:      1,
		Base:       0,
		Start:      2,
	}}, 1, tDup)
	_, _, recvAt, _ = storedPrefix(s, testEndpointID, "peer-1")
	assert.True(t, recvAt.Equal(t1))

	// Once refreshInterval passes from tGap, the next marker emits a retry.
	tRetry := tGap.Add(100 * time.Millisecond)
	_, repairs = s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", []*v2pb.SequencePage{{
		EndpointId: testEndpointID,
		Epoch:      1,
		Base:       0,
		Start:      5,
	}}, 1, tRetry)
	assert.Empty(t, cmp.Diff([]*v2pb.RepairRange{{EndpointId: testEndpointID, Epoch: 1, From: 2}}, repairs, protocmp.Transform()))
}

func TestV2SequenceBatchRebuildsOncePerDirtyEndpoint(t *testing.T) {
	s, h := newSequenceTestSyncer(t, time.Second, 100*time.Millisecond)
	registerPrefixEndpoints(t, s, h, "ep-a", "ep-b")
	h.rebuilds.Store(0)

	s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", []*v2pb.SequencePage{
		{EndpointId: "ep-a", Epoch: 1, Base: 0, Start: 0, Elements: [][]byte{encodePrompt(1)}},
		{EndpointId: "ep-a", Epoch: 1, Base: 0, Start: 1, Elements: [][]byte{encodePrompt(2)}},
		{EndpointId: "ep-a", Epoch: 1, Base: 0, Start: 2, Elements: [][]byte{encodePrompt(3)}},
		{EndpointId: "ep-b", Epoch: 1, Base: 0, Start: 0, Elements: [][]byte{encodePrompt(9)}},
	}, 1, time.Unix(100, 0))

	assert.Equal(t, int64(2), h.rebuilds.Load())
}

func TestV2SequenceInvalidPagesAndDecodeErrors(t *testing.T) {
	s, h := newSequenceTestSyncer(t, time.Second, 100*time.Millisecond)
	registerPrefixEndpoints(t, s, h, testEndpointID)
	ls := newLoads()
	require.Empty(t, s.SetBatch(t.Context(), ls.spec(), []string{testEndpointID}, time.Second))
	t0 := time.Unix(100, 0)

	// Seed a valid window first.
	s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", []*v2pb.SequencePage{{
		EndpointId: testEndpointID,
		Epoch:      2,
		Base:       0,
		Start:      0,
		Elements:   [][]byte{encodePrompt(1)},
	}}, 1, t0)
	wantBytes := s.seqTotalBytes

	tests := []struct {
		name string
		key  fwkdl.StateKey
		page *v2pb.SequencePage
	}{
		{name: "nil_page", key: testPrefixStateKey, page: nil},
		{name: "unknown_key", key: "missing", page: &v2pb.SequencePage{EndpointId: testEndpointID, Epoch: 2, Start: 1, Elements: [][]byte{encodePrompt(2)}}},
		{name: "non_sequenced_key", key: testStateKey, page: &v2pb.SequencePage{EndpointId: testEndpointID, Epoch: 1, Start: 0, Elements: [][]byte{encodePrompt(2)}}},
		{name: "unpublished_endpoint", key: testPrefixStateKey, page: &v2pb.SequencePage{EndpointId: "other", Epoch: 2, Start: 0, Elements: [][]byte{encodePrompt(2)}}},
		{name: "zero_epoch", key: testPrefixStateKey, page: &v2pb.SequencePage{EndpointId: testEndpointID, Epoch: 0, Start: 1, Elements: [][]byte{encodePrompt(2)}}},
		{name: "old_epoch", key: testPrefixStateKey, page: &v2pb.SequencePage{EndpointId: testEndpointID, Epoch: 1, Start: 1, Elements: [][]byte{encodePrompt(2)}}},
		{name: "base_after_start", key: testPrefixStateKey, page: &v2pb.SequencePage{EndpointId: testEndpointID, Epoch: 2, Base: 3, Start: 1}},
		{name: "start_len_overflow", key: testPrefixStateKey, page: &v2pb.SequencePage{EndpointId: testEndpointID, Epoch: 2, Base: math.MaxUint64, Start: math.MaxUint64, Elements: [][]byte{encodePrompt(2)}}},
		{name: "decode_error_same_epoch", key: testPrefixStateKey, page: &v2pb.SequencePage{EndpointId: testEndpointID, Epoch: 2, Base: 0, Start: 1, Elements: [][]byte{{1, 2, 3}}}},
		{name: "decode_error_new_epoch", key: testPrefixStateKey, page: &v2pb.SequencePage{EndpointId: testEndpointID, Epoch: 3, Base: 0, Start: 0, Elements: [][]byte{{1, 2, 3}}}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			active, repairs := s.applySequenceBatchV2(tt.key, "peer-1", "pod-1", []*v2pb.SequencePage{tt.page}, 1, t0.Add(time.Millisecond))
			assert.True(t, active)
			assert.Empty(t, repairs)
		})
	}

	set, seq, _, ok := storedPrefix(s, testEndpointID, "peer-1")
	require.True(t, ok)
	assert.Equal(t, uint64(2), seq.epoch)
	assert.Equal(t, uint64(1), set.SequenceTip())
	assert.Equal(t, [][]uint64{{1}}, set.Prompts)

	_, _, hasOtherSnap := s.PeerSnapshot(h.spec(), "other")
	assert.False(t, hasOtherSnap)
	_, _, _, hasOther := storedPrefix(s, "other", "peer-1")
	assert.False(t, hasOther)
	s.recvMu.Lock()
	assert.Equal(t, wantBytes, s.seqTotalBytes)
	assert.Equal(t, wantBytes, s.seqPeerBytes["peer-1"])
	assert.Empty(t, s.received["missing"])
	s.recvMu.Unlock()
}

type retainingRepairStream struct {
	grpc.BidiStreamingServer[v2pb.SyncRequest, v2pb.SyncResponse]
	msgs []*v2pb.SyncResponse
}

func (r *retainingRepairStream) Send(m *v2pb.SyncResponse) error {
	r.msgs = append(r.msgs, m)
	return nil
}

func TestV2SequenceRepairRequestsUseDisjointSlices(t *testing.T) {
	stream := &retainingRepairStream{}
	a := &v2pb.RepairRange{EndpointId: strings.Repeat("a", 600), Epoch: 1}
	b := &v2pb.RepairRange{EndpointId: strings.Repeat("b", 600), Epoch: 1}
	require.NoError(t, sendRepairRequestsV2(stream, string(testPrefixStateKey), []*v2pb.RepairRange{a, b}, minV2FrameBytes))
	require.Len(t, stream.msgs, 2)
	assert.Empty(t, cmp.Diff([]*v2pb.RepairRange{a}, stream.msgs[0].GetRepair().GetRanges(), protocmp.Transform()))
	assert.Empty(t, cmp.Diff([]*v2pb.RepairRange{b}, stream.msgs[1].GetRepair().GetRanges(), protocmp.Transform()))
}

func TestV2SequenceDeleteTombstoneBlocksDelayedEpoch(t *testing.T) {
	s, h := newSequenceTestSyncer(t, 200*time.Millisecond, 50*time.Millisecond)
	registerPrefixEndpoints(t, s, h, testEndpointID)
	t0 := time.Unix(100, 0)

	apply := func(epoch, v uint64, at time.Time) {
		active, _ := s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", []*v2pb.SequencePage{{
			EndpointId: testEndpointID, Epoch: epoch, Elements: [][]byte{encodePrompt(v)},
		}}, 1, at)
		require.True(t, active)
	}
	readPrompts := func() [][]uint64 {
		snap, _, ok := s.PeerSnapshot(h.spec(), testEndpointID)
		require.True(t, ok)
		return snap.(*attrprefix.PrefixHashSet).Prompts
	}

	apply(7, 42, t0)
	require.Equal(t, [][]uint64{{42}}, readPrompts())

	tDel := t0.Add(10 * time.Millisecond)
	require.True(t, s.applySnapshotV2(testPrefixStateKey, "peer-1", "pod-1", nil, []string{testEndpointID}, 1, tDel))
	assert.Empty(t, readPrompts())
	assert.Zero(t, s.seqTotalBytes)

	// Delayed page and duplicate delete must neither restore epoch 7 nor extend tombstone expiry.
	apply(7, 42, tDel.Add(50*time.Millisecond))
	assert.Empty(t, readPrompts())
	require.True(t, s.applySnapshotV2(testPrefixStateKey, "peer-1", "pod-1", nil, []string{testEndpointID}, 1, tDel.Add(150*time.Millisecond)))
	_, seq, recvAt, ok := storedPrefix(s, testEndpointID, "peer-1")
	require.True(t, ok)
	assert.True(t, seq.rejected)
	assert.True(t, recvAt.Equal(tDel))

	// Expiry clears the tombstone without bumping another live peer's aggregate version.
	s.applySequenceBatchV2(testPrefixStateKey, "peer-2", "pod-2", []*v2pb.SequencePage{{
		EndpointId: testEndpointID, Epoch: 1, Elements: [][]byte{encodePrompt(99)},
	}}, 2, tDel.Add(180*time.Millisecond))
	_, verBefore, _ := s.PeerSnapshot(h.spec(), testEndpointID)
	s.expire(tDel.Add(201 * time.Millisecond))
	_, _, _, exists := storedPrefix(s, testEndpointID, "peer-1")
	assert.False(t, exists)
	_, verAfter, _ := s.PeerSnapshot(h.spec(), testEndpointID)
	assert.Equal(t, verBefore, verAfter)

	// A newer epoch immediately supersedes a live delete tombstone.
	apply(7, 42, tDel.Add(210*time.Millisecond))
	require.True(t, s.applySnapshotV2(testPrefixStateKey, "peer-1", "pod-1", nil, []string{testEndpointID}, 1, tDel.Add(220*time.Millisecond)))
	apply(8, 77, tDel.Add(230*time.Millisecond))
	apply(7, 42, tDel.Add(240*time.Millisecond))
	set, seq, _, ok := storedPrefix(s, testEndpointID, "peer-1")
	require.True(t, ok)
	assert.Equal(t, uint64(8), seq.epoch)
	assert.Equal(t, [][]uint64{{77}}, set.Prompts)
}

func applyPrefixPage(t *testing.T, s *P2PSyncer, replica, endpointID string, at time.Time) {
	t.Helper()
	active, _ := s.applySequenceBatchV2(testPrefixStateKey, replica, replica, []*v2pb.SequencePage{{
		EndpointId: endpointID, Epoch: 7, Elements: [][]byte{encodePrompt(42)},
	}}, 1, at)
	require.True(t, active)
}

func receivedPrefixEndpoints(s *P2PSyncer) []string {
	s.recvMu.Lock()
	defer s.recvMu.Unlock()
	return slices.Sorted(maps.Keys(s.received[testPrefixStateKey]))
}

func TestV2SequenceEntryLimitEvictsAndReleasesBytes(t *testing.T) {
	s, h := newSequenceTestSyncer(t, time.Minute, time.Second)
	s.maxEntriesPerKey = 2
	registerPrefixEndpoints(t, s, h, "a", "b", "c")
	t0 := time.Unix(100, 0)

	applyPrefixPage(t, s, "peer-1", "a", t0)
	applyPrefixPage(t, s, "peer-2", "a", t0)
	windowBytes := s.seqPeerBytes["peer-2"]
	require.Positive(t, windowBytes)
	applyPrefixPage(t, s, "peer-1", "b", t0.Add(time.Second))
	applyPrefixPage(t, s, "peer-1", "c", t0.Add(2*time.Second))

	assert.Equal(t, []string{"b", "c"}, receivedPrefixEndpoints(s))
	snap, _, ok := s.PeerSnapshot(h.spec(), "a")
	require.True(t, ok)
	assert.Empty(t, snap.(*attrprefix.PrefixHashSet).Prompts)
	assert.Equal(t, map[string]int64{"peer-1": 2 * windowBytes}, s.seqPeerBytes)
	assert.Equal(t, 2*windowBytes, s.seqTotalBytes)
}

func TestV2SequenceEntryLimitSkipsRepairsForEvictedEndpoints(t *testing.T) {
	s, h := newSequenceTestSyncer(t, time.Minute, time.Second)
	s.maxEntriesPerKey = 2
	registerPrefixEndpoints(t, s, h, "a", "b", "c")

	pages := make([]*v2pb.SequencePage, 0, 3)
	for _, endpointID := range []string{"a", "b", "c"} {
		pages = append(pages, &v2pb.SequencePage{EndpointId: endpointID, Epoch: 7, Start: 1})
	}
	_, repairs := s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", pages, 1, time.Unix(100, 0))

	assert.Equal(t, []string{"b", "c"}, receivedPrefixEndpoints(s))
	repaired := make([]string, 0, len(repairs))
	for _, r := range repairs {
		repaired = append(repaired, r.GetEndpointId())
	}
	assert.Equal(t, []string{"b", "c"}, repaired)
}

// With equal receive times the lowest endpoint ID goes first, so the only page
// of a batch can lose the endpoint it just added. The repair metrics read the
// window of every remaining repair.
func TestV2SequenceEntryLimitSkipsRepairForEvictedSinglePage(t *testing.T) {
	s, h := newSequenceTestSyncer(t, time.Minute, time.Second)
	s.maxEntriesPerKey = 2
	s.metricsEnabled = true
	registerPrefixEndpoints(t, s, h, "a", "b", "c")
	now := time.Unix(100, 0)
	applyPrefixPage(t, s, "peer-1", "b", now)
	applyPrefixPage(t, s, "peer-1", "c", now)

	_, repairs := s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "peer-1", []*v2pb.SequencePage{{
		EndpointId: "a", Epoch: 7, Start: 1,
	}}, 1, now)

	assert.Equal(t, []string{"b", "c"}, receivedPrefixEndpoints(s))
	assert.Empty(t, repairs)
}

func TestV2SequenceEntryLimitKeepsDeletedEpochs(t *testing.T) {
	s, h := newSequenceTestSyncer(t, time.Minute, time.Second)
	s.maxEntriesPerKey = 2
	registerPrefixEndpoints(t, s, h, "a", "b", "c", "d")
	t0 := time.Unix(100, 0)
	at := func(n int) time.Time { return t0.Add(time.Duration(n) * time.Second) }

	applyPrefixPage(t, s, "peer-1", "a", at(0))
	require.True(t, s.applySnapshotV2(testPrefixStateKey, "peer-1", "peer-1", nil, []string{"a"}, 1, at(1)))
	applyPrefixPage(t, s, "peer-1", "b", at(2))
	applyPrefixPage(t, s, "peer-1", "c", at(3))
	assert.Equal(t, []string{"a", "c"}, receivedPrefixEndpoints(s), "live b goes before the older deleted a")

	applyPrefixPage(t, s, "peer-1", "a", at(4))
	snap, _, ok := s.PeerSnapshot(h.spec(), "a")
	require.True(t, ok)
	assert.Empty(t, snap.(*attrprefix.PrefixHashSet).Prompts, "a delayed page restored a deleted epoch")

	// Deleted epochs count toward the limit, and limit 1 protects none of them.
	require.True(t, s.applySnapshotV2(testPrefixStateKey, "peer-1", "peer-1", nil, []string{"c"}, 1, at(5)))
	s.maxEntriesPerKey = 1
	applyPrefixPage(t, s, "peer-1", "d", at(6))
	assert.Equal(t, []string{"d"}, receivedPrefixEndpoints(s))
}

// Only the newest limit/2 deleted epochs go last, so deletes cannot fill the
// limit and push out every new endpoint.
func TestV2SequenceEntryLimitProtectsHalfTheLimitOfDeletedEpochs(t *testing.T) {
	s, h := newSequenceTestSyncer(t, time.Minute, time.Second)
	s.maxEntriesPerKey = 4
	registerPrefixEndpoints(t, s, h, "a", "b", "c", "d", "e", "f", "g")
	t0 := time.Unix(100, 0)
	for i, id := range []string{"a", "b", "c", "d"} {
		at := t0.Add(time.Duration(i) * time.Second)
		applyPrefixPage(t, s, "peer-1", id, at)
		require.True(t, s.applySnapshotV2(testPrefixStateKey, "peer-1", "peer-1", nil, []string{id}, 1, at))
	}
	applyPrefixPage(t, s, "peer-1", "e", t0.Add(10*time.Second))
	applyPrefixPage(t, s, "peer-1", "f", t0.Add(11*time.Second))
	assert.Equal(t, []string{"c", "d", "e", "f"}, receivedPrefixEndpoints(s))
	applyPrefixPage(t, s, "peer-1", "g", t0.Add(12*time.Second))
	assert.Equal(t, []string{"c", "d", "f", "g"}, receivedPrefixEndpoints(s))
}

// The windows of a leaving replica stay as deleted epochs. They count toward
// the limit, but must not push out the endpoints that arrive next.
func TestV2LeavingWindowsYieldAtTheEntryLimit(t *testing.T) {
	s, h := newSequenceTestSyncer(t, time.Minute, time.Second)
	s.maxEntriesPerKey = 4
	registerPrefixEndpoints(t, s, h, "a", "b", "c", "d", "e", "f")
	t0 := time.Unix(100, 0)
	s.recvMu.Lock()
	s.acceptPeerStreamLocked("leaver", "leaver", 1, true, t0)
	s.recvMu.Unlock()
	for _, id := range []string{"a", "b", "c", "d"} {
		applyPrefixPage(t, s, "leaver", id, t0)
	}

	require.NoError(t, s.applyLeavingV2("leaver", 1, t0.Add(time.Second)))
	assert.Zero(t, s.seqTotalBytes)
	assert.Equal(t, []string{"a", "b", "c", "d"}, receivedPrefixEndpoints(s))

	applyPrefixPage(t, s, "stays", "e", t0.Add(2*time.Second))
	applyPrefixPage(t, s, "stays", "f", t0.Add(3*time.Second))
	assert.Equal(t, []string{"c", "d", "e", "f"}, receivedPrefixEndpoints(s))

	applyPrefixPage(t, s, "leaver", "d", t0.Add(4*time.Second))
	for _, id := range []string{"a", "b", "c", "d"} {
		snap, _, ok := s.PeerSnapshot(h.spec(), id)
		require.True(t, ok)
		assert.Empty(t, snap.(*attrprefix.PrefixHashSet).Prompts, "endpoint %s", id)
	}
}

// A deleted epoch goes last only when no other replica holds the endpoint.
func TestV2SequenceEntryLimitProtectsOnlyEndpointsWithoutALiveReplica(t *testing.T) {
	for _, tc := range []struct {
		name     string
		replicas []string
		want     []string
	}{
		{name: "deleted_by_its_only_replica", replicas: []string{"gone"}, want: []string{"a", "c"}},
		{name: "deleted_by_one_of_two_replicas", replicas: []string{"gone", "live"}, want: []string{"b", "c"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, h := newSequenceTestSyncer(t, time.Minute, time.Second)
			s.maxEntriesPerKey = 2
			registerPrefixEndpoints(t, s, h, "a", "b", "c")
			t0 := time.Unix(100, 0)
			for _, replica := range tc.replicas {
				applyPrefixPage(t, s, replica, "a", t0)
			}
			require.True(t, s.applySnapshotV2(testPrefixStateKey, "gone", "gone", nil, []string{"a"}, 1, t0.Add(time.Second)))
			applyPrefixPage(t, s, "live", "b", t0.Add(2*time.Second))
			applyPrefixPage(t, s, "live", "c", t0.Add(3*time.Second))
			assert.Equal(t, tc.want, receivedPrefixEndpoints(s))
		})
	}
}

func TestV2SequenceRetractionAtWindowLimitAccepted(t *testing.T) {
	s, h := newSequenceTestSyncer(t, time.Second, 100*time.Millisecond)
	registerPrefixEndpoints(t, s, h, testEndpointID)
	t0 := time.Unix(100, 0)

	payload := make([]byte, (1<<20)-sequencedElementOverhead)
	for i := range 16 {
		payload[0] = byte(i)
		active, repairs := s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", []*v2pb.SequencePage{{
			EndpointId: testEndpointID, Epoch: 1, Start: uint64(i), Elements: [][]byte{append([]byte(nil), payload...)},
		}}, 1, t0)
		require.True(t, active)
		require.Empty(t, repairs)
	}
	_, seq, _, ok := storedPrefix(s, testEndpointID, "peer-1")
	require.True(t, ok)
	require.Equal(t, maxSequencedWindowBytes, seq.bytes)

	retract := encodeRetract(1)
	active, repairs := s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", []*v2pb.SequencePage{{
		EndpointId: testEndpointID, Epoch: 1, Start: 16, Elements: [][]byte{retract},
	}}, 1, t0.Add(time.Millisecond))
	require.True(t, active)
	require.Empty(t, repairs)

	set, seqAfter, _, ok := storedPrefix(s, testEndpointID, "peer-1")
	require.True(t, ok)
	require.NotNil(t, set)
	assert.False(t, seqAfter.rejected)
	wantBytes := 15*(1<<20) + sequencedElementOverhead + (sequencedElementOverhead + int64(len(retract)))
	assert.Equal(t, wantBytes, seqAfter.bytes)
	assert.Equal(t, wantBytes, s.seqTotalBytes)

	// A non-retraction payload pushing retained bytes past 16 MiB still rejects the epoch.
	s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", []*v2pb.SequencePage{{
		EndpointId: testEndpointID, Epoch: 1, Start: 17, Elements: [][]byte{payload},
	}}, 1, t0.Add(2*time.Millisecond))
	_, seqRejected, _, ok := storedPrefix(s, testEndpointID, "peer-1")
	require.True(t, ok)
	assert.True(t, seqRejected.rejected)
	assert.Zero(t, s.seqTotalBytes)
}

func TestV2SequenceBatchFinalizesRepairs(t *testing.T) {
	tests := []struct {
		name   string
		limit  int64
		pages  []*v2pb.SequencePage
		repair []*v2pb.RepairRange
	}{
		{
			name: "moving_gap",
			pages: []*v2pb.SequencePage{
				{EndpointId: testEndpointID, Epoch: 1, Base: 0, Start: 4},
				{EndpointId: testEndpointID, Epoch: 1, Base: 5, Start: 9},
			},
			repair: []*v2pb.RepairRange{{EndpointId: testEndpointID, Epoch: 1, From: 5}},
		},
		{
			name: "closed_gap",
			pages: []*v2pb.SequencePage{
				{EndpointId: testEndpointID, Epoch: 1, Base: 0, Start: 2},
				{EndpointId: testEndpointID, Epoch: 1, Base: 0, Start: 0, Elements: [][]byte{encodePrompt(11), encodePrompt(12)}},
			},
		},
		{
			name: "partial_fill",
			pages: []*v2pb.SequencePage{
				{EndpointId: testEndpointID, Epoch: 1, Base: 0, Start: 4},
				{EndpointId: testEndpointID, Epoch: 1, Base: 0, Start: 0, Elements: [][]byte{encodePrompt(1), encodePrompt(2)}},
			},
			repair: []*v2pb.RepairRange{{EndpointId: testEndpointID, Epoch: 1, From: 2}},
		},
		{
			name: "superseded_by_newer_epoch",
			pages: []*v2pb.SequencePage{
				{EndpointId: testEndpointID, Epoch: 1, Base: 0, Start: 4},
				{EndpointId: testEndpointID, Epoch: 2, Base: 0, Start: 0, Elements: [][]byte{encodePrompt(9)}},
			},
		},
		{
			name:  "dropped_on_limit_rejection",
			limit: sequencedElementOverhead + 8,
			pages: []*v2pb.SequencePage{
				{EndpointId: testEndpointID, Epoch: 1, Base: 0, Start: 4},
				{EndpointId: testEndpointID, Epoch: 1, Base: 0, Start: 0, Elements: [][]byte{encodePrompt(1), encodePrompt(2)}},
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s, h := newSequenceTestSyncer(t, time.Second, 100*time.Millisecond)
			if tt.limit > 0 {
				s.seqLimits.window = tt.limit
			}
			registerPrefixEndpoints(t, s, h, testEndpointID)
			active, got := s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", tt.pages, 1, time.Unix(10, 0))
			require.True(t, active)
			if len(tt.repair) == 0 {
				assert.Empty(t, got)
				return
			}
			assert.Empty(t, cmp.Diff(tt.repair, got, protocmp.Transform()))
		})
	}
}

func TestV2SequenceNewerEpochGapTransitionsOnHeader(t *testing.T) {
	s, h := newSequenceTestSyncer(t, time.Second, 100*time.Millisecond)
	registerPrefixEndpoints(t, s, h, testEndpointID)
	t0 := time.Unix(100, 0)

	s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", []*v2pb.SequencePage{{
		EndpointId: testEndpointID, Epoch: 7, Base: 0, Start: 0, Elements: [][]byte{encodePrompt(42)},
	}}, 1, t0)

	active, repairs := s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", []*v2pb.SequencePage{{
		EndpointId: testEndpointID, Epoch: 8, Base: 0, Start: 1, Elements: [][]byte{{1, 2, 3}},
	}}, 1, t0.Add(time.Millisecond))
	require.True(t, active)
	assert.Empty(t, cmp.Diff([]*v2pb.RepairRange{{EndpointId: testEndpointID, Epoch: 8, From: 0}}, repairs, protocmp.Transform()))
	set, seq, _, ok := storedPrefix(s, testEndpointID, "peer-1")
	require.True(t, ok)
	assert.Equal(t, uint64(8), seq.epoch)
	assert.Empty(t, set.Prompts)
	snap, _, hasSnap := s.PeerSnapshot(h.spec(), testEndpointID)
	require.True(t, hasSnap)
	assert.Empty(t, snap.(*attrprefix.PrefixHashSet).Prompts)
}

func TestV2SequenceRetractions(t *testing.T) {
	s, h := newSequenceTestSyncer(t, time.Second, 100*time.Millisecond)
	registerPrefixEndpoints(t, s, h, testEndpointID)
	t0 := time.Unix(100, 0)

	s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", []*v2pb.SequencePage{{
		EndpointId: testEndpointID,
		Epoch:      1,
		Base:       0,
		Start:      0,
		Elements:   [][]byte{encodePrompt(1, 2, 3), encodeRetract(0), encodePrompt(4)},
	}}, 1, t0)

	set, seq, _, ok := storedPrefix(s, testEndpointID, "peer-1")
	require.True(t, ok)
	assert.Equal(t, uint64(3), set.SequenceTip())
	assert.Empty(t, set.Prompts[0])
	assert.Nil(t, set.Prompts[1])
	assert.Equal(t, []uint64{4}, set.Prompts[2])
	// Cleared slot 0 (0 B) + retraction slot 1 (9 B) + prompt slot 2 (8 B) + 3*64 overhead.
	assert.Equal(t, 3*sequencedElementOverhead+17, seq.bytes)
}

func TestV2SequenceMemoryLimitsAndRecovery(t *testing.T) {
	s, h := newSequenceTestSyncer(t, 200*time.Millisecond, 50*time.Millisecond)
	// One 8-byte prompt costs sequencedElementOverhead + 8 = 72 bytes.
	elemCost := sequencedElementOverhead + 8
	s.seqLimits = sequencedLimits{
		window: 2 * elemCost,
		peer:   3 * elemCost,
		total:  4 * elemCost,
	}
	registerPrefixEndpoints(t, s, h, "ep-1", "ep-2", "ep-3")
	t0 := time.Unix(100, 0)

	// Per-window limit: 2 elements fit, 3rd rejects epoch 1 and drops window from aggregate.
	s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", []*v2pb.SequencePage{{
		EndpointId: "ep-1", Epoch: 1, Start: 0, Elements: [][]byte{encodePrompt(1), encodePrompt(2)},
	}}, 1, t0)
	s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", []*v2pb.SequencePage{{
		EndpointId: "ep-1", Epoch: 1, Start: 2, Elements: [][]byte{encodePrompt(3)},
	}}, 1, t0.Add(10*time.Millisecond))

	set, seq, recvAt, ok := storedPrefix(s, "ep-1", "peer-1")
	require.True(t, ok)
	assert.Nil(t, set)
	assert.True(t, seq.rejected)
	assert.Zero(t, seq.bytes)
	assert.Zero(t, s.seqTotalBytes)
	assert.Empty(t, s.seqPeerBytes)
	snap, _, hasSnap := s.PeerSnapshot(h.spec(), "ep-1")
	require.True(t, hasSnap)
	assert.Empty(t, snap.(*attrprefix.PrefixHashSet).Prompts)

	// Later epoch-1 traffic is ignored and does not extend rejection expiry.
	s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", []*v2pb.SequencePage{{
		EndpointId: "ep-1", Epoch: 1, Base: 2, Start: 2, Elements: [][]byte{encodePrompt(3)},
	}}, 1, t0.Add(150*time.Millisecond))
	_, seq2, recvAt2, _ := storedPrefix(s, "ep-1", "peer-1")
	assert.True(t, seq2.rejected)
	assert.True(t, recvAt2.Equal(recvAt))

	// Expiry clears the rejected epoch so a smaller epoch-1 window recovers.
	s.expire(recvAt.Add(201 * time.Millisecond))
	_, _, _, exists := storedPrefix(s, "ep-1", "peer-1")
	assert.False(t, exists)
	s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", []*v2pb.SequencePage{{
		EndpointId: "ep-1", Epoch: 1, Base: 2, Start: 2, Elements: [][]byte{encodePrompt(3)},
	}}, 1, recvAt.Add(210*time.Millisecond))
	set, seq, _, ok = storedPrefix(s, "ep-1", "peer-1")
	require.True(t, ok)
	require.NotNil(t, set)
	assert.False(t, seq.rejected)

	// Per-peer limit: peer-1 uses 1 + 2 = 3 slots; ep-3 (4th slot) is rejected.
	t1 := recvAt.Add(220 * time.Millisecond)
	s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", []*v2pb.SequencePage{{
		EndpointId: "ep-2", Epoch: 1, Start: 0, Elements: [][]byte{encodePrompt(10), encodePrompt(11)},
	}}, 1, t1)
	s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", []*v2pb.SequencePage{{
		EndpointId: "ep-3", Epoch: 1, Start: 0, Elements: [][]byte{encodePrompt(20)},
	}}, 1, t1)
	_, seq3, _, ok := storedPrefix(s, "ep-3", "peer-1")
	require.True(t, ok)
	assert.True(t, seq3.rejected)
	assert.Equal(t, 3*elemCost, s.seqPeerBytes["peer-1"])

	// Total limit: peer-2 can take 1 slot (total 4), not 2 slots (total 5).
	// Rejecting a brand-new window must not rebuild ep-1's existing aggregate.
	rebuildsBeforeReject := h.rebuilds.Load()
	s.applySequenceBatchV2(testPrefixStateKey, "peer-2", "pod-2", []*v2pb.SequencePage{{
		EndpointId: "ep-1", Epoch: 1, Start: 0, Elements: [][]byte{encodePrompt(30), encodePrompt(31)},
	}}, 2, t1)
	assert.Equal(t, rebuildsBeforeReject, h.rebuilds.Load())
	_, seqP2, _, ok := storedPrefix(s, "ep-1", "peer-2")
	require.True(t, ok)
	assert.True(t, seqP2.rejected)
	// Newer epoch recovers immediately when it fits within remaining total budget.
	s.applySequenceBatchV2(testPrefixStateKey, "peer-2", "pod-2", []*v2pb.SequencePage{{
		EndpointId: "ep-1", Epoch: 2, Start: 0, Elements: [][]byte{encodePrompt(30)},
	}}, 2, t1)
	assert.Equal(t, 4*elemCost, s.seqTotalBytes)

	// Verify byte release across snapshot overwrite, peer delete, local Delete, and expiry.
	raw, err := crossreplica.EncodeValue(&attrprefix.PrefixHashSet{Prompts: [][]uint64{{99}}})
	require.NoError(t, err)
	s.applySnapshotV2(testPrefixStateKey, "peer-2", "pod-2", []*v2pb.EndpointValue{{EndpointId: "ep-1", Payload: raw}}, nil, 2, t1)
	assert.Equal(t, 3*elemCost, s.seqTotalBytes)
	assert.NotContains(t, s.seqPeerBytes, "peer-2")

	// Upgrading the snapshot entry back to sequenced tracks its bytes again.
	s.applySequenceBatchV2(testPrefixStateKey, "peer-2", "pod-2", []*v2pb.SequencePage{{
		EndpointId: "ep-1", Epoch: 3, Start: 0, Elements: [][]byte{encodePrompt(50)},
	}}, 2, t1)
	assert.Equal(t, 4*elemCost, s.seqTotalBytes)
	assert.Equal(t, elemCost, s.seqPeerBytes["peer-2"])
	s.applySnapshotV2(testPrefixStateKey, "peer-2", "pod-2", nil, []string{"ep-1"}, 2, t1)
	assert.Equal(t, 3*elemCost, s.seqTotalBytes)
	assert.NotContains(t, s.seqPeerBytes, "peer-2")

	s.applySnapshotV2(testPrefixStateKey, "peer-1", "pod-1", nil, []string{"ep-2"}, 1, t1)
	assert.Equal(t, elemCost, s.seqTotalBytes)

	s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", []*v2pb.SequencePage{{
		EndpointId: "ep-2", Epoch: 2, Start: 0, Elements: [][]byte{encodePrompt(40)},
	}}, 1, t1)
	assert.Equal(t, 2*elemCost, s.seqTotalBytes)

	require.NoError(t, s.Delete(t.Context(), testPrefixStateKey, "ep-2"))
	assert.Equal(t, elemCost, s.seqTotalBytes)

	s.expire(t1.Add(300 * time.Millisecond))
	assert.Zero(t, s.seqTotalBytes)
	assert.Empty(t, s.seqPeerBytes)
}

func TestV2SequenceDeterministicFuzz(t *testing.T) {
	const (
		seeds        = 200
		activeTicks  = 150
		drainTicks   = 60
		tickDur      = 20 * time.Millisecond
		refreshDur   = 100 * time.Millisecond
		ttlDur       = 5 * time.Second
		maxPageElems = 6
	)
	for seed := range uint64(seeds) {
		rng := rand.New(rand.NewPCG(seed+1, seed*17+3))
		s, h := newSequenceTestSyncer(t, ttlDur, refreshDur)
		registerPrefixEndpoints(t, s, h, testEndpointID)

		src := &attrprefix.PrefixHashSet{Base: uint64(rng.IntN(5))}
		epoch := uint64(1)
		maxLen := 4 + rng.IntN(20)
		pageSize := 1 + rng.IntN(maxPageElems)
		perTick := 1 + rng.IntN(3)
		loss := 0.25 * rng.Float64()

		var inFlight []*v2pb.SequencePage
		var reqs []*v2pb.RepairRange
		var repairActive bool
		var repairEpoch, repairNext uint64

		makePages := func(from uint64) []*v2pb.SequencePage {
			base, tip := src.SequenceBase(), src.SequenceTip()
			from = max(from, base)
			if from >= tip {
				return []*v2pb.SequencePage{{EndpointId: testEndpointID, Epoch: epoch, Base: base, Start: tip}}
			}
			var out []*v2pb.SequencePage
			for from < tip {
				pg := &v2pb.SequencePage{EndpointId: testEndpointID, Epoch: epoch, Base: base, Start: from}
				for from < tip && len(pg.Elements) < pageSize {
					pg.Elements = append(pg.Elements, src.AppendElement(nil, from))
					from++
				}
				out = append(out, pg)
			}
			return out
		}
		queuePages := func(pages []*v2pb.SequencePage, fault bool) {
			for _, pg := range pages {
				if fault && rng.Float64() < loss {
					continue
				}
				inFlight = append(inFlight, pg)
				if fault && rng.Float64() < 0.2 {
					inFlight = append(inFlight, pg)
				}
			}
		}

		lastSentTip := src.SequenceTip()
		lastSentBase := src.SequenceBase()
		lastSentTick := -100
		startTime := time.Unix(1000, 0)

		for step := range activeTicks + drainTicks {
			now := startTime.Add(time.Duration(step) * tickDur)
			fault := step < activeTicks
			if fault {
				switch x := rng.Float64(); {
				case x < 0.55:
					src.AppendContent([]uint64{rng.Uint64N(30), uint64(step)})
				case x < 0.70 && src.SequenceTip() > src.SequenceBase():
					target := src.SequenceBase() + rng.Uint64N(src.SequenceTip()-src.SequenceBase())
					src.AppendRetract(target)
					src.Prompts[target-src.Base] = []uint64{}
				case x < 0.74:
					// Restart window with a newer epoch.
					epoch++
					src = &attrprefix.PrefixHashSet{Base: src.SequenceTip() + uint64(rng.IntN(3))}
					lastSentBase = src.SequenceBase()
					lastSentTip = src.SequenceTip()
					repairActive = false
				}
				if len(src.Prompts) > maxLen {
					drop := uint64(len(src.Prompts) - maxLen)
					trimmed, err := src.Advance(src.SequenceBase()+drop, nil)
					require.NoError(t, err)
					src = trimmed.(*attrprefix.PrefixHashSet)
				}
			}

			deliver := inFlight
			inFlight = nil
			if fault && len(deliver) > 1 {
				rng.Shuffle(len(deliver), func(i, j int) { deliver[i], deliver[j] = deliver[j], deliver[i] })
			}
			active, outReqs := s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "pod-1", deliver, 1, now)
			require.True(t, active)
			for _, r := range outReqs {
				if fault && rng.Float64() < loss {
					continue
				}
				reqs = append(reqs, r)
			}

			if got, seq, _, ok := storedPrefix(s, testEndpointID, "peer-1"); ok && got != nil &&
				seq.epoch == epoch && got.SequenceBase() == src.SequenceBase() && got.SequenceTip() == src.SequenceTip() {
				require.Equal(t, normalizePrompts(src.Prompts), normalizePrompts(got.Prompts), "seed=%d step=%d", seed, step)
			}

			for _, r := range reqs {
				if r.GetEpoch() != epoch || r.GetFrom() > src.SequenceTip() {
					continue
				}
				repairActive, repairEpoch, repairNext = true, epoch, r.GetFrom()
			}
			reqs = nil

			if src.SequenceTip() > lastSentTip {
				queuePages(makePages(lastSentTip), fault)
				lastSentBase, lastSentTip, lastSentTick = src.SequenceBase(), src.SequenceTip(), step
			} else if src.SequenceBase() > lastSentBase || step-lastSentTick >= int(refreshDur/tickDur) {
				queuePages(makePages(src.SequenceTip()), fault)
				lastSentBase, lastSentTip, lastSentTick = src.SequenceBase(), src.SequenceTip(), step
			}

			for range perTick {
				if !repairActive || repairEpoch != epoch {
					repairActive = false
					break
				}
				repairNext = max(repairNext, src.SequenceBase())
				if repairNext >= src.SequenceTip() {
					repairActive = false
					break
				}
				pg := makePages(repairNext)[0]
				repairNext = pg.GetStart() + uint64(len(pg.GetElements()))
				queuePages([]*v2pb.SequencePage{pg}, fault)
			}
		}

		got, seq, _, ok := storedPrefix(s, testEndpointID, "peer-1")
		require.True(t, ok, "seed=%d missing window after drain", seed)
		require.NotNil(t, got, "seed=%d nil window after drain", seed)
		require.Equal(t, epoch, seq.epoch, "seed=%d epoch mismatch", seed)
		require.Equal(t, src.SequenceBase(), got.SequenceBase(), "seed=%d base mismatch", seed)
		require.Equal(t, src.SequenceTip(), got.SequenceTip(), "seed=%d tip mismatch", seed)
		require.Equal(t, normalizePrompts(src.Prompts), normalizePrompts(got.Prompts), "seed=%d content mismatch", seed)
		require.Equal(t, uint64(0), seq.want, "seed=%d open repair after drain", seed)
	}
}

func normalizePrompts(prompts [][]uint64) [][]uint64 {
	out := make([][]uint64, len(prompts))
	for i, p := range prompts {
		if len(p) > 0 {
			out[i] = slices.Clone(p)
		}
	}
	return out
}
