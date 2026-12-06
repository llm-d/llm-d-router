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
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/go-logr/logr"
	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/registry"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/types"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkfcmocks "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
)

var (
	fairFlowB = flowcontrol.FlowKey{ID: "flow-b", Priority: testFlow.Priority}
	fairFlowC = flowcontrol.FlowKey{ID: "flow-c", Priority: testFlow.Priority}
)

func fillFlow(t *testing.T, h *testHarness, reg *registry.FlowRegistry, key flowcontrol.FlowKey, n int) []*FlowItem {
	t.Helper()
	items := make([]*FlowItem, n)
	for i := range items {
		items[i] = enqueuePerFlow(t, h, reg, fmt.Sprintf("%s-%d", key.ID, i), key, 1)
		require.Nil(t, items[i].FinalState(), "the band must have room for the setup")
	}
	return items
}

func requireEvicted(t *testing.T, item *FlowItem) {
	t.Helper()
	state := item.FinalState()
	require.NotNil(t, state, "%s must be evicted", item.OriginalRequest().ID())
	require.Equal(t, types.QueueOutcomeEvictedFairAdmission, state.Outcome)
	require.ErrorIs(t, state.Err, types.ErrEvicted)
	require.ErrorIs(t, state.Err, types.ErrFairAdmissionEvicted)
	require.True(t, item.Handle().IsInvalidated(), "an evicted request must leave its queue")
}

func requireQueued(t *testing.T, items ...*FlowItem) {
	t.Helper()
	for _, item := range items {
		require.Nil(t, item.FinalState(), "%s must stay queued", item.OriginalRequest().ID())
		require.False(t, item.Handle().IsInvalidated(), "%s must stay in its queue", item.OriginalRequest().ID())
	}
}

func requireBand(t *testing.T, reg *registry.FlowRegistry, wantLen, wantBytes uint64) {
	t.Helper()
	stats, err := reg.CapacitySnapshot(testFlow.Priority)
	require.NoError(t, err)
	require.Equal(t, wantLen, stats.Band.Len, "band length")
	require.Equal(t, wantBytes, stats.Band.ByteSize, "band bytes")
	require.Equal(t, stats.Band.Len, stats.Global.Len)
	require.Equal(t, stats.Band.ByteSize, stats.Global.ByteSize)
}

// TestFairAdmissionEvictsAtMargin checks that an arrival at a full band evicts the last-added request of a flow that
// holds two more requests than the arrival's flow.
func TestFairAdmissionEvictsAtMargin(t *testing.T) {
	h, reg := perFlowProcessor(t, registry.WithPriorityBand(&registry.PriorityBandConfig{
		Priority: testFlow.Priority, MaxRequests: 4, FairAdmission: true,
	}))
	heavy := fillFlow(t, h, reg, testFlow, 3)
	light := fillFlow(t, h, reg, fairFlowB, 1)
	requireQueued(t, enqueuePerFlow(t, h, reg, "arrival", fairFlowB, 1))
	requireEvicted(t, heavy[2])
	requireQueued(t, heavy[:2]...)
	requireQueued(t, light...)
	requireBand(t, reg, 4, 4)
}

// TestFairAdmissionBelowMargin checks that an arrival at a full band is rejected without an eviction when no other
// flow holds at least two more requests than the arrival's flow, so two flows cannot trade places.
func TestFairAdmissionBelowMargin(t *testing.T) {
	for _, tc := range []struct {
		name         string
		heavy, light int
		arrival      flowcontrol.FlowKey
	}{
		{name: "one_more", heavy: 3, light: 2, arrival: fairFlowB},
		{name: "equal", heavy: 2, light: 2, arrival: fairFlowB},
		{name: "arrival_in_longest_flow", heavy: 3, light: 1, arrival: testFlow},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h, reg := perFlowProcessor(t, registry.WithPriorityBand(&registry.PriorityBandConfig{
				Priority: testFlow.Priority, MaxRequests: uint64(tc.heavy + tc.light), FairAdmission: true,
			}))
			violations := captureInvariantViolations(h)
			heavy := fillFlow(t, h, reg, testFlow, tc.heavy)
			light := fillFlow(t, h, reg, fairFlowB, tc.light)
			requireCapacityRejection(t, enqueuePerFlow(t, h, reg, "arrival", tc.arrival, 1), false)
			requireQueued(t, heavy...)
			requireQueued(t, light...)
			requireBand(t, reg, uint64(tc.heavy+tc.light), uint64(tc.heavy+tc.light))
			require.Empty(t, *violations, "a refusal is not an invariant violation")
		})
	}
}

// TestFairAdmissionStillRejects covers the limits that fair admission does not relieve: the arriving request is
// rejected as without it, and no queued request is touched.
func TestFairAdmissionStillRejects(t *testing.T) {
	for _, tc := range []struct {
		name        string
		band        registry.PriorityBandConfig
		opts        []registry.ConfigOption
		arrivalSize uint64
	}{
		{name: "disabled", band: registry.PriorityBandConfig{MaxRequests: 4}, arrivalSize: 1},
		{name: "band_requests_and_band_bytes", band: registry.PriorityBandConfig{MaxRequests: 4, MaxBytes: 4, FairAdmission: true}, arrivalSize: 1},
		{name: "band_and_global_requests", opts: []registry.ConfigOption{registry.WithMaxRequests(4)}, band: registry.PriorityBandConfig{MaxRequests: 4, FairAdmission: true}, arrivalSize: 1},
		{name: "band_requests_and_global_bytes", opts: []registry.ConfigOption{registry.WithMaxBytes(4)}, band: registry.PriorityBandConfig{MaxRequests: 4, FairAdmission: true}, arrivalSize: 1},
		// The arrival's flow is also at its own byte limit, so one freed band slot would not admit it.
		{name: "band_requests_and_own_flow_limit", band: registry.PriorityBandConfig{MaxRequests: 4, MaxBytesPerFlow: 4, FairAdmission: true}, arrivalSize: 5},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tc.band.Priority = testFlow.Priority
			h, reg := perFlowProcessor(t, append(tc.opts, registry.WithPriorityBand(&tc.band))...)
			heavy := fillFlow(t, h, reg, testFlow, 4)
			requireCapacityRejection(t, enqueuePerFlow(t, h, reg, "arrival", fairFlowB, tc.arrivalSize), false)
			requireQueued(t, heavy...)
			require.Zero(t, h.processor.dropCounts[types.QueueOutcomeEvictedFairAdmission].Load())
		})
	}
}

// TestFairAdmissionNoEndpointsRejects checks that a full fair-admission band rejects an arrival as unavailable while
// the pool has no endpoints, and evicts nothing.
func TestFairAdmissionNoEndpointsRejects(t *testing.T) {
	h, reg := perFlowProcessor(t, registry.WithPriorityBand(&registry.PriorityBandConfig{
		Priority: testFlow.Priority, MaxRequests: 4, FairAdmission: true,
	}))
	heavy := fillFlow(t, h, reg, testFlow, 4)
	h.processor.regime.Store(&regimeSample{empty: true})
	arrival := enqueuePerFlow(t, h, reg, "arrival", fairFlowB, 1)
	require.Equal(t, types.QueueOutcomeRejectedNoEndpoints, arrival.FinalState().Outcome)
	requireQueued(t, heavy...)
	require.Zero(t, h.processor.dropCounts[types.QueueOutcomeEvictedFairAdmission].Load())
}

func TestFairAdmissionFinalizedRequestsDoNotCountTowardMargin(t *testing.T) {
	for _, tc := range []struct {
		name  string
		cause error
	}{
		{name: "cancelled_requests", cause: context.Canceled},
		{name: "controller_deadline", cause: context.DeadlineExceeded},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h, reg := perFlowProcessor(t, registry.WithPriorityBand(&registry.PriorityBandConfig{
				Priority: testFlow.Priority, MaxRequests: 13, FairAdmission: true,
			}))
			a := fillFlow(t, h, reg, testFlow, 10)
			b := fillFlow(t, h, reg, fairFlowB, 3)
			requireQueued(t, enqueuePerFlow(t, h, reg, "c-0", fairFlowC, 1))
			requireEvicted(t, a[9])
			for _, item := range a[:8] {
				item.Finalize(tc.cause)
			}

			arrival := enqueuePerFlow(t, h, reg, "b-3", fairFlowB, 1)

			requireQueued(t, a[8])
			requireQueued(t, b...)
			requireCapacityRejection(t, arrival, false)
			for _, item := range a[:8] {
				require.ErrorIs(t, item.FinalState().Err, tc.cause)
				require.False(t, item.Handle().IsInvalidated(), "the stale drop is already spent")
			}
			require.Equal(t, uint64(1), h.processor.dropCounts[types.QueueOutcomeEvictedFairAdmission].Load())
			requireBand(t, reg, 13, 13)
		})
	}
}

func TestFairAdmissionArrivingFlowUsesLiveMargin(t *testing.T) {
	for _, tc := range []struct {
		name                                                           string
		victim                                                         int
		cancelBeforeCheck, cancelArrivalAtCommit, cancelVictimAtCommit int
	}{
		{name: "cancelled_before_check", victim: 4, cancelBeforeCheck: 2},
		{name: "cancelled_before_commit", victim: 6, cancelArrivalAtCommit: 1, cancelVictimAtCommit: 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h, reg := perFlowProcessor(t, registry.WithPriorityBand(&registry.PriorityBandConfig{
				Priority: testFlow.Priority, MaxRequests: uint64(tc.victim + 3), FairAdmission: true,
			}))
			victim := fillFlow(t, h, reg, testFlow, tc.victim)
			arriving := fillFlow(t, h, reg, fairFlowB, 3)
			for _, item := range arriving[:tc.cancelBeforeCheck] {
				item.Finalize(context.Canceled)
			}
			h.processor.registry = &hookedRegistry{FlowRegistry: reg, beforeEviction: func() {
				for _, item := range arriving[:tc.cancelArrivalAtCommit] {
					item.Finalize(context.Canceled)
				}
				for _, item := range victim[:tc.cancelVictimAtCommit] {
					item.Finalize(context.Canceled)
				}
			}}

			requireQueued(t, enqueuePerFlow(t, h, reg, "arrival", fairFlowB, 1))

			requireEvicted(t, victim[len(victim)-1])
			requireQueued(t, victim[tc.cancelVictimAtCommit:len(victim)-1]...)
			requireQueued(t, arriving[max(tc.cancelBeforeCheck, tc.cancelArrivalAtCommit):]...)
			requireBand(t, reg, uint64(tc.victim+3), uint64(tc.victim+3))
		})
	}
}

func TestFairAdmissionCancellationBeforeAdd(t *testing.T) {
	h, reg := perFlowProcessor(t, registry.WithPriorityBand(&registry.PriorityBandConfig{
		Priority: testFlow.Priority, MaxRequests: 7, FairAdmission: true,
	}))
	victim := fillFlow(t, h, reg, testFlow, 4)
	arriving := fillFlow(t, h, reg, fairFlowB, 1)
	mq, err := reg.ManagedQueue(fairFlowB)
	require.NoError(t, err)
	for range 2 {
		item := newUnqueuedItem(t, h, "cancelled", fairFlowB)
		item.Finalize(context.Canceled)
		require.NoError(t, mq.Add(item), "cancellation can race admission before handle publication")
		require.ErrorIs(t, item.FinalState().Err, context.Canceled)
	}

	requireQueued(t, enqueuePerFlow(t, h, reg, "arrival", fairFlowB, 1))

	requireEvicted(t, victim[3])
	requireQueued(t, victim[:3]...)
	requireQueued(t, arriving...)
	requireBand(t, reg, 7, 7)
}

// hookedRegistry runs beforeEviction just before the eviction commit, standing in for the cleanup sweep or a client
// cancel that lands while Run decides an eviction.
type hookedRegistry struct {
	*registry.FlowRegistry
	beforeEviction func()
}

func (r *hookedRegistry) EvictNewest(arrival contracts.ManagedQueue, margin int, admit func() bool) (flowcontrol.QueueItemAccessor, bool) {
	r.beforeEviction()
	return r.FlowRegistry.EvictNewest(arrival, margin, admit)
}

// raceFixture is a full band of five: the victim flow testFlow holds four requests and fairFlowC one. The arrival, of
// fairFlowB, is refused by the band request limit alone.
type raceFixture struct {
	h       *testHarness
	reg     *registry.FlowRegistry
	r       *hookedRegistry
	victim  []*FlowItem
	arrival *FlowItem
}

func newRaceFixture(t *testing.T) *raceFixture {
	t.Helper()
	h, reg := perFlowProcessor(t, registry.WithPriorityBand(&registry.PriorityBandConfig{
		Priority: testFlow.Priority, MaxRequests: 5, FairAdmission: true,
	}))
	victim := fillFlow(t, h, reg, testFlow, 4)
	fillFlow(t, h, reg, fairFlowC, 1)
	return &raceFixture{h: h, reg: reg, r: &hookedRegistry{FlowRegistry: reg}, victim: victim, arrival: newUnqueuedItem(t, h, "arrival", fairFlowB)}
}

// newUnqueuedItem returns an item that has not passed through Run.
func newUnqueuedItem(t *testing.T, h *testHarness, id string, key flowcontrol.FlowKey) *FlowItem {
	return NewItem(t.Context(), fwkfcmocks.NewMockFlowControlRequest(1, id, key), testTTL, h.clock.Now(), h.clock, logr.Discard())
}

// enqueue hands the arrival to Run's enqueue through the hooked registry.
func (f *raceFixture) enqueue(t *testing.T) {
	t.Helper()
	f.h.processor.registry = f.r
	require.NoError(t, f.reg.WithConnection(fairFlowB, func(contracts.ActiveFlowConnection) error {
		f.h.processor.enqueue(f.arrival)
		return nil
	}))
}

// cancelAndSweep is the race the sweep runs: the client cancels the victim flow's requests at the given positions and
// the cleanup sweep removes them.
func (f *raceFixture) cancelAndSweep(cancel []int) {
	for _, i := range cancel {
		f.victim[i].Finalize(context.Canceled)
	}
	f.h.processor.sweepFinalizedItems()
}

// TestFairAdmissionSweepRacesEviction checks that the arrival takes a slot the cleanup sweep frees just before Run asks
// the registry to evict, that the cancelled victim requests leave with their own outcome, and that no live request is
// evicted.
func TestFairAdmissionSweepRacesEviction(t *testing.T) {
	for _, tc := range []struct {
		name              string
		cancelled, queued []int
	}{
		{name: "sweep_frees_slot", cancelled: []int{0}, queued: []int{1, 2, 3}},
		{name: "sweep_removes_victim", cancelled: []int{3}, queued: []int{0, 1, 2}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := newRaceFixture(t)
			f.r.beforeEviction = func() { f.cancelAndSweep(tc.cancelled) }
			f.enqueue(t)

			requireQueued(t, f.arrival)
			for _, i := range tc.cancelled {
				require.Equal(t, types.QueueOutcomeEvictedContextCancelled, f.victim[i].FinalState().Outcome)
				require.True(t, f.victim[i].Handle().IsInvalidated())
			}
			for _, i := range tc.queued {
				requireQueued(t, f.victim[i])
			}
			require.Zero(t, f.h.processor.dropCounts[types.QueueOutcomeEvictedFairAdmission].Load(), "no live request may be evicted")
			requireBand(t, f.reg, 5, 5)
		})
	}
}

// TestFairAdmissionArrivalCancelledBeforeEviction checks that an arrival finalized just before Run asks the registry to
// evict is not admitted and evicts nothing.
func TestFairAdmissionArrivalCancelledBeforeEviction(t *testing.T) {
	f := newRaceFixture(t)
	f.r.beforeEviction = func() { f.arrival.Finalize(context.Canceled) }
	f.enqueue(t)

	require.Nil(t, f.arrival.Handle(), "the arrival must not be admitted")
	require.ErrorIs(t, f.arrival.FinalState().Err, context.Canceled)
	requireQueued(t, f.victim...)
	require.Zero(t, f.h.processor.dropCounts[types.QueueOutcomeEvictedFairAdmission].Load(), "no live request may be evicted")
}

// TestFairAdmissionAllFinalizedTakeFreedSlot checks that a flow whose requests are all finalized is dropped, not
// evicted from: the arrival takes a freed slot and no live request is evicted.
func TestFairAdmissionAllFinalizedTakeFreedSlot(t *testing.T) {
	h, reg := perFlowProcessor(t, registry.WithPriorityBand(&registry.PriorityBandConfig{
		Priority: testFlow.Priority, MaxRequests: 4, FairAdmission: true,
	}))
	items := fillFlow(t, h, reg, testFlow, 4)
	for _, item := range items {
		item.Finalize(context.Canceled)
	}

	requireQueued(t, enqueuePerFlow(t, h, reg, "arrival", fairFlowB, 1))
	for _, item := range items {
		require.True(t, item.Handle().IsInvalidated())
		require.ErrorIs(t, item.FinalState().Err, context.Canceled)
	}
	requireBand(t, reg, 1, 1)
	require.Equal(t, uint64(4), h.processor.dropCounts[types.QueueOutcomeEvictedContextCancelled].Load())
	require.Zero(t, h.processor.dropCounts[types.QueueOutcomeEvictedFairAdmission].Load())
}

// TestFairAdmissionIgnoresForeignQueueItem checks that a queue item that is not a FlowItem is neither finalized nor
// replaced by the arrival: the arrival is refused as at capacity.
func TestFairAdmissionIgnoresForeignQueueItem(t *testing.T) {
	h, reg := perFlowProcessor(t, registry.WithPriorityBand(&registry.PriorityBandConfig{
		Priority: testFlow.Priority, MaxRequests: 2, FairAdmission: true,
	}))
	violations := captureInvariantViolations(h)
	var newest *fwkfcmocks.MockQueueItemAccessor
	require.NoError(t, reg.WithConnection(testFlow, func(contracts.ActiveFlowConnection) error {
		mq, err := reg.ManagedQueue(testFlow)
		require.NoError(t, err)
		for range 2 {
			newest = fwkfcmocks.NewMockQueueItemAccessor(1, "foreign", testFlow)
			require.NoError(t, mq.Add(newest))
		}
		return nil
	}))

	requireCapacityRejection(t, enqueuePerFlow(t, h, reg, "arrival", fairFlowB, 1), false)
	require.True(t, newest.Handle().IsInvalidated(), "the foreign item left its queue")
	require.Zero(t, h.processor.dropCounts[types.QueueOutcomeEvictedFairAdmission].Load())
	requireBand(t, reg, 1, 1)
	require.Len(t, *violations, 1)
}

// TestFairAdmissionReleasesRequestBodies checks that fair admission releases the request body of each request it drops
// as stale or evicts, so a full band keeps holding one body per queued request across repeated evictions and none once
// the queued requests dispatch.
func TestFairAdmissionReleasesRequestBodies(t *testing.T) {
	h, reg := perFlowProcessor(t, registry.WithPriorityBand(&registry.PriorityBandConfig{
		Priority: testFlow.Priority, MaxRequests: 4, FairAdmission: true,
	}))
	var held atomic.Int32
	ctx := fwkrequest.WithRequestBodyRetention(t.Context(), func() func() {
		held.Add(1)
		return sync.OnceFunc(func() { held.Add(-1) })
	})
	enqueue := func(id string, key flowcontrol.FlowKey) *FlowItem {
		item := NewItem(ctx, fwkfcmocks.NewMockFlowControlRequest(1, id, key), testTTL, h.clock.Now(), h.clock, logr.Discard())
		require.NoError(t, reg.WithConnection(key, func(contracts.ActiveFlowConnection) error {
			h.processor.enqueue(item)
			return nil
		}))
		requireQueued(t, item)
		return item
	}
	dispatch := func(items ...*FlowItem) {
		for _, item := range items {
			dispatched, err := h.processor.dispatchItem(item)
			require.NoError(t, err)
			require.True(t, dispatched)
		}
	}
	heavy := []*FlowItem{enqueue("a-0", testFlow), enqueue("a-1", testFlow), enqueue("a-2", testFlow), enqueue("a-3", testFlow)}

	// The arrival's stale drop removes the cancelled request, which frees a slot without an eviction.
	heavy[3].Finalize(context.Canceled)
	light := enqueue("b-0", fairFlowB)
	require.True(t, heavy[3].Handle().IsInvalidated())
	require.Equal(t, int32(4), held.Load(), "the stale drop must release the cancelled request's body")

	newest := heavy[2]
	for i := range 3 {
		arrival := enqueue(fmt.Sprintf("c-%d", i), fairFlowC)
		requireEvicted(t, newest)
		require.Equal(t, int32(4), held.Load(), "eviction %d must release the evicted request's body", i)
		dispatch(arrival)
		newest = enqueue(fmt.Sprintf("a-refill-%d", i), testFlow)
	}
	dispatch(heavy[0], heavy[1], newest, light)
	require.Zero(t, held.Load(), "every body must be released once the queued requests dispatch")
	requireBand(t, reg, 0, 0)
}

// captureInvariantViolations records the processor's invariant-violation error logs.
func captureInvariantViolations(h *testHarness) *[]string {
	var lines []string
	h.processor.logger = funcr.New(func(_, args string) {
		if strings.Contains(args, "Invariant violation") {
			lines = append(lines, args)
		}
	}, funcr.Options{})
	return &lines
}
