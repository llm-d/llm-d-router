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

package internal

import (
	"context"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/types"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkfcmocks "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/globalstrict"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/roundrobin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/ordering/fcfs"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

// decodeOnlyRequest is a request whose demand excludes prefill.
type decodeOnlyRequest struct {
	*fwkfcmocks.MockFlowControlRequest
}

func (decodeOnlyRequest) StageDemand() []string { return []string{flowcontrol.SaturationStageDecode} }

func (h *testHarness) newDecodeOnlyItem(id string, key flowcontrol.FlowKey) *FlowItem {
	h.t.Helper()
	req := decodeOnlyRequest{fwkfcmocks.NewMockFlowControlRequest(100, id, key)}
	return NewItem(context.Background(), req, testTTL, h.clock.Now(), h.clock, logr.Discard())
}

// enqueue admits items through the processor, which indexes the ones a lane can reach, and fails the test when
// one is not queued.
func (h *testHarness) enqueue(items ...*FlowItem) {
	h.t.Helper()
	for _, item := range items {
		h.processor.enqueue(item)
		require.Nil(h.t, item.FinalState(), "item %s was not queued", item.OriginalRequest().ID())
	}
}

// stageSaturation makes the harness detector report prefill and decode per stage.
func (h *testHarness) stageSaturation(prefill, decode float64) {
	h.saturationDetector.SaturationFunc = func(ctx context.Context, _ []fwkdl.Endpoint) float64 {
		switch flowcontrol.SaturationStageFromContext(ctx) {
		case flowcontrol.SaturationStagePrefill:
			return prefill
		case flowcontrol.SaturationStageDecode:
			return decode
		}
		return max(prefill, decode)
	}
}

// dispatched reports whether item left flow control dispatched, not finalized some other way.
func dispatched(item *FlowItem) bool {
	state := item.FinalState()
	return state != nil && state.Outcome == types.QueueOutcomeDispatched
}

// Both requests share one flow, the prefill-needing one at its head, as they would under one fairness ID.
func TestProcessor_StageDemand_Dispatch(t *testing.T) {
	t.Parallel()
	both := []string{flowcontrol.SaturationStagePrefill, flowcontrol.SaturationStageDecode}
	for _, tc := range []struct {
		name            string
		prefill, decode float64
		roles           []string
		required        []string
		wantFull        bool
		wantDecodeOnly  bool
	}{
		{name: "nothing_saturated_full_head_first", prefill: 0.2, decode: 0.2, wantFull: true},
		{name: "prefill_saturated_decode_only_passes_full_head", prefill: 1.0, decode: 0.5, wantDecodeOnly: true},
		{name: "prefill_overloaded_decode_only_passes", prefill: 1.7, decode: 0.99, wantDecodeOnly: true},
		{name: "decode_saturated_nothing", prefill: 0.2, decode: 1.0},
		{name: "both_saturated_nothing", prefill: 1.0, decode: 1.0},
		{
			// A pool with no decode endpoint cannot serve a request that needs only decode, so it waits rather than
			// being sent into a schedule that would fail.
			name: "prefill_only_pool_nothing", prefill: 1.0, decode: 0.2,
			roles: []string{bylabel.RolePrefill},
		},
		{
			name: "required_decode_stage_missing_nothing", prefill: 1.0, decode: 0.2,
			roles: []string{bylabel.RolePrefill}, required: both,
		},
		{
			// The pool lost every prefill endpoint: requests that need prefill wait as on an empty pool, and the
			// healthy decode endpoints still serve the ones that need only decode.
			name: "required_prefill_stage_missing_decode_only_passes", decode: 0.5,
			roles: []string{bylabel.RoleDecode}, required: both, wantDecodeOnly: true,
		},
		{
			name: "required_prefill_stage_missing_decode_saturated_nothing", decode: 1.0,
			roles: []string{bylabel.RoleDecode}, required: both,
		},
		{
			name: "interleaved_pool_decode_only_passes", prefill: 1.0, decode: 0.5,
			roles: []string{bylabel.RolePrefill, bylabel.RolePrefillDecode, bylabel.RoleDecode}, wantDecodeOnly: true,
		},
		{
			// An unlabelled pool is one decode stage: its saturation is the pool's, so it gates every request alike.
			name: "unlabelled_pool_saturated_nothing", prefill: 1.0, decode: 1.0, roles: []string{""},
		},
		{
			name: "unlabelled_pool_open_fifo", prefill: 0.5, decode: 0.5, roles: []string{"", ""}, wantFull: true,
		},
		{
			name: "prefill_decode_pool_saturated_nothing", prefill: 1.0, decode: 1.0,
			roles: []string{bylabel.RolePrefillDecode},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			h := newTestHarness(t, testCleanupTick, withRequiredStages(tc.required...))
			roles := tc.roles
			if roles == nil {
				roles = []string{bylabel.RolePrefill, bylabel.RoleDecode}
			}
			h.endpointCandidates.Candidates = roleEndpoints(roles...)
			h.stageSaturation(tc.prefill, tc.decode)

			h.addQueue(testFlow)
			full := h.newTestItem("full", testFlow, testTTL)
			decodeOnly := h.newDecodeOnlyItem("decode-only", testFlow)
			h.enqueue(full, decodeOnly)

			assert.Equal(t, tc.wantFull || tc.wantDecodeOnly, h.processor.dispatchCycle(t.Context()))
			assert.Equal(t, tc.wantFull, dispatched(full), "prefill-needing request")
			assert.Equal(t, tc.wantDecodeOnly, dispatched(decodeOnly), "decode-only request")
		})
	}
}

// While prefill gates the band, the decode-only requests behind a prefill-needing head of the same flow dispatch.
// Once prefill frees, the flow is served in its own order again.
func TestProcessor_StageDemand_HeadOfLine(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t, testCleanupTick)
	h.endpointCandidates.Candidates = roleEndpoints(bylabel.RolePrefill, bylabel.RoleDecode)
	h.stageSaturation(1.0, 0.1)

	h.addQueue(testFlow)
	full := h.newTestItem("full", testFlow, testTTL)
	first := h.newDecodeOnlyItem("decode-only-1", testFlow)
	second := h.newDecodeOnlyItem("decode-only-2", testFlow)
	h.enqueue(full, first, second)

	require.True(t, h.processor.dispatchCycle(t.Context()))
	assert.True(t, dispatched(first))
	assert.False(t, dispatched(second), "the lane keeps the flow's order")
	require.True(t, h.processor.dispatchCycle(t.Context()))
	assert.True(t, dispatched(second))
	assert.False(t, dispatched(full))
	assert.False(t, h.processor.dispatchCycle(t.Context()), "only the prefill-needing request is left")

	h.stageSaturation(0.5, 0.1)
	late := h.newDecodeOnlyItem("decode-only-3", testFlow)
	h.enqueue(late)
	require.True(t, h.processor.dispatchCycle(t.Context()))
	assert.True(t, dispatched(full), "with nothing gated the older prefill-needing request is picked first")
	assert.False(t, dispatched(late))
}

// The lane is chosen by the request's demand, never by its flow key: a flow whose ID looks like a lane holds
// requests that need prefill like any other, and a decode-only request in any flow is reachable.
func TestProcessor_StageDemand_LaneIgnoresFlowID(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t, testCleanupTick)
	h.endpointCandidates.Candidates = roleEndpoints(bylabel.RolePrefill, bylabel.RoleDecode)
	h.stageSaturation(1.0, 0.1)
	lookalike := flowcontrol.FlowKey{ID: testFlow.ID + "#decode-only", Priority: testFlow.Priority}
	h.addQueue(lookalike)
	h.addQueue(testFlow)
	spoofed := h.newTestItem("spoofed", lookalike, testTTL)
	real := h.newDecodeOnlyItem("decode-only", testFlow)
	h.enqueue(spoofed, real)

	require.True(t, h.processor.dispatchCycle(t.Context()))
	assert.True(t, dispatched(real))
	assert.False(t, h.processor.dispatchCycle(t.Context()))
	assert.False(t, dispatched(spoofed), "a flow ID cannot put a request in a lane")
}

// A pool that lost its required prefill stage evicts what needs prefill on the no-endpoint budget, and leaves what
// needs only decode on its own queue-wait budget, since healthy decode endpoints can still serve it.
func TestProcessor_StageDemand_MissingPrefillEviction(t *testing.T) {
	t.Parallel()
	both := []string{flowcontrol.SaturationStagePrefill, flowcontrol.SaturationStageDecode}
	h := newTestHarness(t, testCleanupTick, withRequiredStages(both...))
	h.endpointCandidates.Candidates = roleEndpoints(bylabel.RoleDecode)
	h.stageSaturation(0, 1.0) // Decode is saturated, so nothing dispatches.
	h.addQueue(testFlow)
	full := h.newTestItem("full", testFlow, time.Hour)
	decodeOnly := NewItem(context.Background(), decodeOnlyRequest{fwkfcmocks.NewMockFlowControlRequest(100, "decode-only", testFlow)},
		2*testNoEndpointTTL, h.clock.Now(), h.clock, logr.Discard())
	h.enqueue(full, decodeOnly)
	require.False(t, h.processor.dispatchCycle(t.Context()))

	h.clock.Step(testNoEndpointTTL + time.Second)
	h.processor.sweepFinalizedItems()
	require.NotNil(t, full.FinalState())
	assert.ErrorIs(t, full.FinalState().Err, types.ErrNoEndpoints, "the prefill-needing request waited on the no-endpoint budget")
	assert.Nil(t, decodeOnly.FinalState(), "the decode-only request is not evicted for a stage it does not need")

	h.clock.Step(testNoEndpointTTL)
	h.processor.sweepFinalizedItems()
	require.NotNil(t, decodeOnly.FinalState())
	assert.ErrorIs(t, decodeOnly.FinalState().Err, types.ErrTTLExpired)
	assert.NotErrorIs(t, decodeOnly.FinalState().Err, types.ErrNoEndpoints)
}

// A dispatch past a gated band leaves the band's other requests blocked, so reclamation is still evaluated for them.
func TestProcessor_StageDemand_ReclaimsWhenOnlyTheLaneDispatches(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t, testCleanupTick)
	evictor := &fakeInFlightEvictor{inFlight: 6, evictable: 3, victimPriority: -1, hasVictim: true}
	withReclamation(h, evictor, testReclamationConfig)
	h.endpointCandidates.Candidates = roleEndpoints(bylabel.RolePrefill, bylabel.RoleDecode)
	h.stageSaturation(1.2, 0.1)
	h.addQueue(testFlow)
	full := h.newTestItem("full", testFlow, testTTL)
	decodeOnly := h.newDecodeOnlyItem("decode-only", testFlow)
	h.enqueue(full, decodeOnly)

	require.True(t, h.processor.dispatchCycle(t.Context()))
	assert.True(t, dispatched(decodeOnly))
	assert.NotEmpty(t, evictor.totalEvictCalls(), "the blocked prefill-needing request still drives reclamation")
}

// scopedTracker records how each reservation was taken.
type scopedTracker struct {
	*mockSaturationDetector
	scoped map[string][]string
	whole  []string
}

func (s *scopedTracker) ReserveDispatch(id string) bool {
	s.whole = append(s.whole, id)
	return true
}

func (s *scopedTracker) ReserveDispatchForStages(id string, stages []string) bool {
	s.scoped[id] = stages
	return true
}

func (s *scopedTracker) ReleaseDispatch(string) bool { return true }

// A request that needs only decode reserves decode alone when the detector can scope a reservation.
func TestProcessor_StageDemand_ScopedReservation(t *testing.T) {
	t.Parallel()
	tracker := &scopedTracker{mockSaturationDetector: &mockSaturationDetector{}, scoped: map[string][]string{}}
	h := newTestHarness(t, testCleanupTick, withSaturationDetector(tracker))
	h.endpointCandidates.Candidates = roleEndpoints(bylabel.RolePrefill, bylabel.RoleDecode)
	h.addQueue(testFlow)
	full := h.newTestItem("full", testFlow, testTTL)
	decodeOnly := h.newDecodeOnlyItem("decode-only", testFlow)
	h.enqueue(full, decodeOnly)

	require.True(t, h.processor.dispatchCycle(t.Context()))
	require.True(t, h.processor.dispatchCycle(t.Context()))
	assert.Equal(t, []string{"full"}, tracker.whole)
	assert.Equal(t, map[string][]string{"decode-only": {flowcontrol.SaturationStageDecode}}, tracker.scoped)
}

// An entry leaves the lane index with its item, whichever way the item is dispatched, so the index holds nothing
// for traffic the lane never served.
func TestLaneIndex_UnlinksOnDispatch(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t, testCleanupTick)
	h.endpointCandidates.Candidates = roleEndpoints(bylabel.RolePrefill, bylabel.RoleDecode)
	h.addQueue(testFlow)
	for i := range 200 {
		item := h.newDecodeOnlyItem(fmt.Sprintf("r-%d", i), testFlow)
		h.enqueue(item)
		require.Equal(t, 1, h.processor.lanes.n)
		require.True(t, h.processor.dispatchCycle(t.Context()))
		require.True(t, dispatched(item))
		require.Zero(t, h.processor.lanes.n, "dispatching through the ungated band unlinks the entry")
		require.Nil(t, item.laneFlow)
	}
	assert.Empty(t, h.processor.lanes.bands)
}

// cancel finalizes item as its caller's context ending would, off the Run goroutine's dispatch path.
func cancel(item *FlowItem) {
	item.Finalize(context.Canceled)
}

// The index never needs future traffic to let go of a request: on a real registry with thousands of one-shot flows,
// entries of dispatched requests leave at once, and entries of requests cancelled and swept from their queues on
// another goroutine leave within one sweep interval.
func TestLaneIndex_PrunesOneShotFlowsWithoutTraffic(t *testing.T) {
	t.Parallel()
	r := newPolicyRig(t, globalstrict.GlobalStrictFairnessPolicyType, fcfs.FCFSOrderingPolicyType, nil, 0)
	const n = 5000
	items := make([]*FlowItem, 0, n)
	for i := range n {
		key := flowcontrol.FlowKey{ID: fmt.Sprintf("one-shot-%d", i), Priority: 0}
		item := r.add(fmt.Sprintf("r-%d", i), key, true, time.Hour)
		items = append(items, item)
	}
	require.Equal(t, n, r.p.lanes.n)
	require.Len(t, r.p.lanes.bands[0].flows, n)

	// Half are served as ordinary requests, the rest are cancelled while queued and swept.
	for range n / 2 {
		require.True(t, r.p.dispatchCycle(t.Context()))
	}
	assert.Equal(t, n-n/2, r.p.lanes.n, "dispatched entries leave at once")
	for _, item := range items[n/2:] {
		cancel(item)
	}
	r.p.sweepFinalizedItems()

	r.clock.Step(time.Hour) // The rig's sweep interval: one cycle prunes the whole index.
	assert.False(t, r.p.dispatchCycle(t.Context()))
	assert.Zero(t, r.p.lanes.n)
	assert.Empty(t, r.p.lanes.bands)
	for _, item := range items {
		require.Nil(t, item.laneFlow, "no entry keeps %s reachable", item.OriginalRequest().ID())
	}
}

// A band view counts only live items and leaves out flows with none, without waiting for the prune interval.
func TestLaneIndex_ViewCountsLiveItems(t *testing.T) {
	t.Parallel()
	r := newPolicyRig(t, globalstrict.GlobalStrictFairnessPolicyType, fcfs.FCFSOrderingPolicyType, nil, 0)
	a := flowcontrol.FlowKey{ID: "a", Priority: 0}
	b := flowcontrol.FlowKey{ID: "b", Priority: 0}
	a1, a2 := r.add("a-1", a, true, time.Hour), r.add("a-2", a, true, time.Hour)
	b1 := r.add("b-1", b, true, time.Hour)
	r.add("a-full", a, false, time.Hour)
	cancel(a1)
	cancel(b1)

	band, err := r.reg.PriorityBandAccessor(0)
	require.NoError(t, err)
	view := r.p.lanes.view(band)
	require.NotNil(t, view)
	assert.Equal(t, []flowcontrol.FlowKey{a}, view.FlowKeys())
	q := view.Queue(a.ID)
	require.NotNil(t, q)
	assert.Equal(t, 1, q.Len())
	assert.Equal(t, a2.OriginalRequest().ByteSize(), q.ByteSize())
	assert.Same(t, a2, q.Peek())
	assert.Nil(t, view.Queue(b.ID))
}

// The band views a fairness policy receives are snapshots: inspecting them from other goroutines while the Run
// goroutine keeps enqueuing, dispatching and pruning is race-free, and they keep reporting what they held.
func TestLaneIndex_ViewIsSafeForConcurrentInspection(t *testing.T) {
	t.Parallel()
	r := newPolicyRig(t, roundrobin.RoundRobinFairnessPolicyType, fcfs.FCFSOrderingPolicyType, nil, 0)
	for i := range 16 {
		r.add(fmt.Sprintf("r-%d", i), flowcontrol.FlowKey{ID: fmt.Sprintf("f-%d", i%4), Priority: 0}, true, time.Hour)
	}
	band, err := r.reg.PriorityBandAccessor(0)
	require.NoError(t, err)
	view := r.p.lanes.view(band)
	require.NotNil(t, view)
	wantKeys := view.FlowKeys()
	require.Len(t, wantKeys, 4)

	var wg sync.WaitGroup
	stop := make(chan struct{})
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				select {
				case <-stop:
					return
				default:
				}
				assert.Equal(t, wantKeys, view.FlowKeys())
				view.IterateQueues(func(q flowcontrol.FlowQueueAccessor) bool {
					assert.Equal(t, 4, q.Len())
					assert.Equal(t, uint64(400), q.ByteSize())
					head := q.Peek()
					assert.NotNil(t, head)
					_ = head.OriginalRequest().ID()
					_ = q.OrderingPolicy()
					return true
				})
				assert.NotNil(t, view.Queue("f-2"))
			}
		}()
	}
	r.detector.prefill = 1.0
	for i := range 200 {
		r.add(fmt.Sprintf("late-%d", i), flowcontrol.FlowKey{ID: fmt.Sprintf("f-%d", i%8), Priority: 0}, true, time.Hour)
		r.p.dispatchCycle(t.Context())
		r.clock.Step(time.Minute)
	}
	close(stop)
	wg.Wait()
}

// Reclamation revokes in-flight work only for requests the gate genuinely holds back.
func TestProcessor_StageDemand_ReclaimsOnlyForBlockedDemand(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		name            string
		prefill, decode float64
		roles           []string
		full            bool
		wantReclaim     bool
	}{
		{name: "prefill_blocks_a_request_that_needs_it", prefill: 1.2, decode: 0.1, full: true, wantReclaim: true},
		{name: "decode_only_requests_pass_the_open_decode_stage", prefill: 1.2, decode: 0.1},
		{name: "decode_saturated_blocks_decode_only_requests", prefill: 0.2, decode: 1.2, wantReclaim: true},
		{name: "no_decode_endpoint_reclaim_frees_nothing_for_them", prefill: 1.2, roles: []string{bylabel.RolePrefill}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			h := newTestHarness(t, testCleanupTick)
			evictor := &fakeInFlightEvictor{inFlight: 6, evictable: 3, victimPriority: -1, hasVictim: true}
			withReclamation(h, evictor, testReclamationConfig)
			roles := tc.roles
			if roles == nil {
				roles = []string{bylabel.RolePrefill, bylabel.RoleDecode}
			}
			h.endpointCandidates.Candidates = roleEndpoints(roles...)
			h.stageSaturation(tc.prefill, tc.decode)
			h.addQueue(testFlow)
			var items []*FlowItem
			if tc.full {
				items = append(items, h.newTestItem("full", testFlow, testTTL))
			}
			items = append(items, h.newDecodeOnlyItem("decode-only-1", testFlow), h.newDecodeOnlyItem("decode-only-2", testFlow))
			h.enqueue(items...)

			h.processor.dispatchCycle(t.Context())
			if tc.wantReclaim {
				assert.NotEmpty(t, evictor.totalEvictCalls())
			} else {
				assert.Empty(t, evictor.totalEvictCalls(), "nothing the gate holds back is waiting")
			}
		})
	}
}

func TestNeedsStage(t *testing.T) {
	t.Parallel()
	plain := fwkfcmocks.NewMockFlowControlRequest(1, "plain", testFlow)
	assert.True(t, flowcontrol.NeedsStage(plain, flowcontrol.SaturationStagePrefill))
	assert.False(t, flowcontrol.PrefillFree(plain))
	do := decodeOnlyRequest{plain}
	assert.False(t, flowcontrol.NeedsStage(do, flowcontrol.SaturationStagePrefill))
	assert.True(t, flowcontrol.NeedsStage(do, flowcontrol.SaturationStageDecode))
	assert.True(t, flowcontrol.PrefillFree(do))

	for _, tc := range []struct {
		name        string
		demand      []string
		prefillFree bool
	}{
		{name: "empty", demand: nil},
		{name: "decode", demand: []string{"decode"}, prefillFree: true},
		{name: "both", demand: []string{"prefill", "decode"}},
		{name: "prefill_only", demand: []string{"prefill"}},
		{name: "misspelled", demand: []string{"Decode"}},
		{name: "unknown_with_decode", demand: []string{"decode", "encode"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req := demandRequest{plain, tc.demand}
			assert.Equal(t, tc.prefillFree, flowcontrol.PrefillFree(req))
			assert.Equal(t, tc.prefillFree, laneOf(req) == lanePrefillFree)
		})
	}
}

// demandRequest is a request with an arbitrary stage demand.
type demandRequest struct {
	*fwkfcmocks.MockFlowControlRequest
	demand []string
}

func (r demandRequest) StageDemand() []string { return r.demand }
