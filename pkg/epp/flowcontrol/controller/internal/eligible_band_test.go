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
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/registry"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/types"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkfcmocks "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/globalstrict"
	programaware "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/program-aware"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/roundrobin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/weightedfairshare"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/ordering/fcfs"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/usagelimits"
)

type dispatchCheck struct {
	allow      bool
	calls      int
	pool       []fwkdl.Endpoint
	snapshot   any
	ceiling    float64
	onReserved func(string)
}

func (c *dispatchCheck) CanDispatch(pool []fwkdl.Endpoint, snapshot any, ceiling float64) bool {
	c.calls++
	c.pool, c.snapshot, c.ceiling = pool, snapshot, ceiling
	return c.allow
}

func (c *dispatchCheck) Reserved(id string) {
	if c.onReserved != nil {
		c.onReserved(id)
	}
}

func fairnessPolicy(t testing.TB, factory plugin.FactoryFunc, params string) flowcontrol.FairnessPolicy {
	t.Helper()
	policy, err := factory("", plugin.StrictDecoder([]byte(params)), nil)
	require.NoError(t, err)
	return policy.(flowcontrol.FairnessPolicy)
}

func newBandHarness(t testing.TB, policy flowcontrol.FairnessPolicy) *testHarness {
	t.Helper()
	h := newTestHarness(t, testCleanupTick)
	ordering, err := fcfs.FCFSOrderingPolicyFactory("", nil, nil)
	require.NoError(t, err)
	cfg, err := registry.NewConfig(registry.PriorityBandPolicyDefaults{
		OrderingPolicy: ordering.(flowcontrol.OrderingPolicy), FairnessPolicy: policy,
	}, registry.WithTemplatePriorityBand(testFlow.Priority))
	require.NoError(t, err)
	h.processor.registry = registry.NewFlowRegistry(cfg, h.logger)
	return h
}

func (h *testHarness) enqueueChecked(id string, key flowcontrol.FlowKey, check contracts.DispatchCheck) *FlowItem {
	h.t.Helper()
	req := fwkfcmocks.NewMockFlowControlRequest(100, id, key)
	req.InferenceRequestV = &fwksched.InferenceRequest{
		FairnessID: key.ID, Objectives: fwksched.RequestObjectives{Priority: key.Priority},
	}
	item := NewItem(contracts.WithDispatchCheck(h.ctx, check), req, testTTL, h.clock.Now(), h.clock, h.logger)
	require.NoError(h.t, h.processor.registry.WithConnection(key, func(contracts.ActiveFlowConnection) error { return nil }))
	h.processor.enqueue(item)
	require.NotNil(h.t, item.Handle())
	return item
}

func TestProcessor_HeldHeadSkippedAcrossFairnessPolicies(t *testing.T) {
	byKey := &fwkfcmocks.MockFairnessPolicy{
		PickFunc: func(_ context.Context, band flowcontrol.PriorityBandAccessor) (flowcontrol.FlowQueueAccessor, error) {
			keys := band.FlowKeys()
			if len(keys) != 1 {
				return nil, fmt.Errorf("expected one eligible flow, got %v", keys)
			}
			return band.Queue(keys[0].ID), nil
		},
	}
	for _, tc := range []struct {
		name   string
		policy flowcontrol.FairnessPolicy
	}{
		{"global_strict", fairnessPolicy(t, globalstrict.GlobalStrictFairnessPolicyFactory, "{}")},
		{"round_robin", fairnessPolicy(t, roundrobin.RoundRobinFairnessPolicyFactory, "{}")},
		{"weighted_fair_share", fairnessPolicy(t, weightedfairshare.WeightedFairShareFairnessPolicyFactory, "{}")},
		{"program_aware_las", fairnessPolicy(t, programaware.ProgramAwarePluginFactory, "{}")},
		{"program_aware_turn_priority", fairnessPolicy(t, programaware.ProgramAwarePluginFactory, `{"strategy":"turn-priority"}`)},
		{"flow_keys_and_queue", byKey},
	} {
		t.Run(tc.name, func(t *testing.T) {
			picks := 0
			h := newBandHarness(t, &fwkfcmocks.MockFairnessPolicy{
				NewStateFunc: tc.policy.NewState,
				PickFunc: func(ctx context.Context, band flowcontrol.PriorityBandAccessor) (flowcontrol.FlowQueueAccessor, error) {
					picks++
					require.Equal(t, testFlow.Priority, band.Priority())
					return tc.policy.Pick(ctx, band)
				},
			})
			held, ready := &dispatchCheck{}, &dispatchCheck{allow: true}
			a := h.enqueueChecked("a", testFlow, held)
			handle := a.Handle()
			h.clock.Step(time.Millisecond)
			b := h.enqueueChecked("b", flowcontrol.FlowKey{ID: "flow-b", Priority: testFlow.Priority}, ready)

			require.True(t, h.processor.dispatchCycle(t.Context()))
			require.Equal(t, 1, picks)
			require.Equal(t, 1, ready.calls)
			require.Nil(t, ready.snapshot)
			require.Equal(t, types.QueueOutcomeDispatched, b.FinalState().Outcome)
			require.Nil(t, a.FinalState())
			queue, err := h.processor.registry.ManagedQueue(testFlow)
			require.NoError(t, err)
			require.Same(t, a, queue.FlowQueueAccessor().Peek())
			require.Same(t, handle, a.Handle())

			held.allow = true
			require.True(t, h.processor.dispatchCycle(t.Context()))
			require.Equal(t, 2, picks)
			require.Equal(t, types.QueueOutcomeDispatched, a.FinalState().Outcome)
			require.False(t, h.processor.hasCheckedItems)
		})
	}
}

// Parallel scans can check the same request concurrently.
type fixedDispatchCheck bool

func (c fixedDispatchCheck) CanDispatch([]fwkdl.Endpoint, any, float64) bool { return bool(c) }
func (fixedDispatchCheck) Reserved(string)                                   {}

func TestProcessor_ConcurrentBandAccessDuringPick(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ready := flowcontrol.FlowKey{ID: "flow-b", Priority: testFlow.Priority}
		policy := &fwkfcmocks.MockFairnessPolicy{}
		policy.PickFunc = func(_ context.Context, band flowcontrol.PriorityBandAccessor) (flowcontrol.FlowQueueAccessor, error) {
			var scans [4]struct {
				held, queue   flowcontrol.FlowQueueAccessor
				keys, visited []flowcontrol.FlowKey
			}
			resume := make(chan struct{})
			for i := range scans {
				go func() {
					scan := &scans[i]
					scan.queue = band.Queue(ready.ID)
					scan.held = band.Queue(testFlow.ID)
					scan.keys = band.FlowKeys()
					band.IterateQueues(func(q flowcontrol.FlowQueueAccessor) bool {
						<-resume
						scan.visited = append(scan.visited, q.FlowKey())
						return true
					})
				}()
			}
			// Keep the first callback active until all the scans overlap.
			synctest.Wait()
			close(resume)
			synctest.Wait()
			for _, scan := range scans {
				require.Nil(t, scan.held)
				require.NotNil(t, scan.queue)
				require.Equal(t, ready, scan.queue.FlowKey())
				require.Equal(t, []flowcontrol.FlowKey{ready}, scan.keys)
				require.Equal(t, scan.keys, scan.visited)
			}
			return scans[0].queue, nil
		}
		h := newBandHarness(t, policy)
		a := h.enqueueChecked("a", testFlow, fixedDispatchCheck(false))
		b := h.enqueueChecked("b", ready, fixedDispatchCheck(true))
		require.True(t, h.processor.dispatchCycle(t.Context()))
		require.Nil(t, a.FinalState())
		require.Equal(t, types.QueueOutcomeDispatched, b.FinalState().Outcome)
	})
}

func TestProcessor_NestedScanPanicReleasesBand(t *testing.T) {
	h := newTestHarness(t, testCleanupTick)
	h.addQueue(testFlow)
	item := h.enqueueChecked("ready", testFlow, &dispatchCheck{allow: true})
	h.fairnessPolicyPick = func(_ context.Context, band flowcontrol.PriorityBandAccessor) (flowcontrol.FlowQueueAccessor, error) {
		band.IterateQueues(func(flowcontrol.FlowQueueAccessor) bool {
			band.IterateQueues(func(flowcontrol.FlowQueueAccessor) bool { panic("nested scan") })
			return true
		})
		return band.Queue(testFlow.ID), nil
	}
	p := h.processor
	require.PanicsWithValue(t, "nested scan", func() { p.dispatchCycle(t.Context()) })
	require.False(t, p.eligibleBand.inUse.Load())
	require.Nil(t, p.eligibleBand.cb)
	require.Nil(t, p.eligibleBand.band)
	require.Nil(t, p.stepPool)
	require.Nil(t, item.FinalState())

	h.fairnessPolicyPick = nil
	require.True(t, p.dispatchCycle(t.Context()))
	require.Equal(t, types.QueueOutcomeDispatched, item.FinalState().Outcome)
}

func TestProcessor_SinglePickGuarantee_NoWFSMinVSDrift(t *testing.T) {
	policy := fairnessPolicy(t, weightedfairshare.WeightedFairShareFairnessPolicyFactory, "{}")
	h := newBandHarness(t, policy)
	check := &dispatchCheck{}
	a := h.enqueueChecked("a", testFlow, check)
	resp := &fwkrh.Response{EndOfStream: true}
	resp.Usage.PromptTokens = 100
	policy.(fwkrh.ResponseBodyProcessor).ResponseBody(t.Context(), a.OriginalRequest().InferenceRequest(), resp, nil)
	for range 3 {
		require.False(t, h.processor.dispatchCycle(t.Context()))
	}
	// If picking the held flow raised the floor, the older request would win the tie.
	h.clock.Step(time.Millisecond)
	c := h.enqueueChecked("c", flowcontrol.FlowKey{ID: "flow-c", Priority: testFlow.Priority}, &dispatchCheck{allow: true})
	check.allow = true
	require.True(t, h.processor.dispatchCycle(t.Context()))
	require.Nil(t, a.FinalState())
	require.Equal(t, types.QueueOutcomeDispatched, c.FinalState().Outcome)
}

func TestProcessor_RoundRobinHeldFlowNoPriorityInversion(t *testing.T) {
	h := newBandHarness(t, fairnessPolicy(t, roundrobin.RoundRobinFairnessPolicyFactory, "{}"))
	a := h.enqueueChecked("a", testFlow, &dispatchCheck{})
	b := h.enqueueChecked("b", flowcontrol.FlowKey{ID: "flow-b", Priority: testFlow.Priority}, nil)
	c := h.enqueueChecked("c", flowcontrol.FlowKey{ID: "flow-c"}, &dispatchCheck{allow: true})
	require.True(t, h.processor.dispatchCycle(t.Context()))
	require.Nil(t, a.FinalState())
	require.Nil(t, c.FinalState())
	require.Equal(t, types.QueueOutcomeDispatched, b.FinalState().Outcome)
}

func TestProcessor_ProgramAwareNoNormalizationOrAttrPollution(t *testing.T) {
	policy := fairnessPolicy(t, programaware.ProgramAwarePluginFactory, "{}")
	h := newBandHarness(t, policy)
	check := &dispatchCheck{}
	a := h.enqueueChecked("a", testFlow, check)
	h.clock.Step(time.Second)
	b := h.enqueueChecked("b", flowcontrol.FlowKey{ID: "flow-b", Priority: testFlow.Priority}, &dispatchCheck{allow: true})

	require.True(t, h.processor.dispatchCycle(t.Context()))
	require.Nil(t, a.FinalState())
	require.Equal(t, types.QueueOutcomeDispatched, b.FinalState().Outcome)
	payload, err := policy.(plugin.StateDumper).DumpState()
	require.NoError(t, err)
	var state struct{ TotalPrograms int }
	require.NoError(t, json.Unmarshal(payload, &state))
	require.Equal(t, 1, state.TotalPrograms)
	keys := policy.(plugin.ProducerPlugin).Produces()
	require.Len(t, keys, 1)
	for key := range keys {
		_, ok := a.OriginalRequest().InferenceRequest().GetAttribute(key)
		require.False(t, ok)
		_, ok = b.OriginalRequest().InferenceRequest().GetAttribute(key)
		require.True(t, ok)
	}
	check.allow = true
	require.True(t, h.processor.dispatchCycle(t.Context()))
	require.Equal(t, types.QueueOutcomeDispatched, a.FinalState().Outcome)
}

func TestProcessor_ZombieHeldHeadClearedImmediately(t *testing.T) {
	h := newBandHarness(t, fairnessPolicy(t, globalstrict.GlobalStrictFairnessPolicyFactory, "{}"))
	held := &dispatchCheck{}
	zombie := h.enqueueChecked("zombie", testFlow, held)
	h.clock.Step(time.Millisecond)
	live := h.enqueueChecked("live", testFlow, &dispatchCheck{allow: true})
	zombie.Finalize(context.Canceled)
	require.Equal(t, dispatchStepProgressed, h.processor.dispatchStep(t.Context(), h.endpointCandidates.Candidates, h.clock.Now()))
	require.Zero(t, held.calls)
	require.Nil(t, live.FinalState())
	require.True(t, h.processor.dispatchCycle(t.Context()))
	require.Equal(t, types.QueueOutcomeDispatched, live.FinalState().Outcome)
}

func TestProcessor_ConcurrentSweepExposingHeldSecondItem(t *testing.T) {
	h := newTestHarness(t, testCleanupTick)
	queue := h.addQueue(testFlow)
	first := h.enqueueChecked("first", testFlow, &dispatchCheck{allow: true})
	second := h.enqueueChecked("second", testFlow, &dispatchCheck{})
	h.fairnessPolicyPick = func(_ context.Context, band flowcontrol.PriorityBandAccessor) (flowcontrol.FlowQueueAccessor, error) {
		var selected flowcontrol.FlowQueueAccessor
		band.IterateQueues(func(q flowcontrol.FlowQueueAccessor) bool {
			selected = q
			return false
		})
		require.Same(t, first, selected.Peek())
		first.Finalize(context.Canceled)
		h.processor.sweepFinalizedItems()
		return selected, nil
	}
	require.Equal(t, dispatchStepProgressed, h.processor.dispatchStep(t.Context(), h.endpointCandidates.Candidates, h.clock.Now()))
	require.Same(t, second, queue.Peek())
	require.Nil(t, second.FinalState())
}

func TestProcessor_HeldItemPreservesTTL(t *testing.T) {
	h := newTestHarness(t, testCleanupTick)
	queue := h.addQueue(testFlow)
	start := h.clock.Now()
	ctx := contracts.WithDispatchCheck(t.Context(), &dispatchCheck{})
	item := NewItem(ctx, fwkfcmocks.NewMockFlowControlRequest(100, "held", testFlow), 300*time.Millisecond, start, h.clock, h.logger)
	h.processor.enqueue(item)
	h.clock.Step(299 * time.Millisecond)
	require.False(t, h.processor.dispatchCycle(t.Context()))
	h.processor.sweepFinalizedItems()
	require.Same(t, item, queue.Peek())
	require.True(t, start.Equal(item.EnqueueTime()))
	require.True(t, h.processor.hasCheckedItems)
	h.clock.Step(time.Millisecond)
	h.processor.sweepFinalizedItems()
	require.Zero(t, queue.Len())
	require.NotNil(t, item.FinalState())
	require.ErrorIs(t, item.FinalState().Err, types.ErrEvicted)
	require.ErrorIs(t, item.FinalState().Err, types.ErrTTLExpired)
	require.False(t, h.processor.dispatchCycle(t.Context()))
	require.False(t, h.processor.hasCheckedItems)
}

func TestProcessor_ReserveDispatchBeforeReservedBeforeFinalize(t *testing.T) {
	h := newTestHarness(t, testCleanupTick)
	h.addQueue(testFlow)
	var events []string
	h.saturationDetector.ReserveDispatchFunc = func(id string) bool {
		events = append(events, "reserve")
		return id != "unreserved"
	}
	h.saturationDetector.ReleaseDispatchFunc = func(id string) bool {
		events = append(events, "release:"+id)
		return true
	}
	check := &dispatchCheck{allow: true}
	item := h.enqueueChecked("winner", testFlow, check)
	check.onReserved = func(id string) {
		require.Nil(t, item.FinalState())
		events = append(events, "reserved:"+id)
	}
	require.True(t, h.processor.dispatchCycle(t.Context()))
	outcome, err := h.waitForFinalization(item)
	require.NoError(t, err)
	require.Equal(t, types.QueueOutcomeDispatched, outcome)
	events = append(events, "finalized")
	require.Equal(t, []string{"reserve", "reserved:winner", "finalized"}, events)

	events = nil
	item = h.enqueueChecked("unreserved", testFlow, check)
	require.True(t, h.processor.dispatchCycle(t.Context()))
	require.Equal(t, []string{"reserve"}, events)

	events = nil
	item = h.enqueueChecked("cancel", testFlow, check)
	check.onReserved = func(id string) {
		events = append(events, "reserved:"+id)
		item.Finalize(context.Canceled)
	}
	require.False(t, h.processor.dispatchCycle(t.Context()))
	require.ErrorIs(t, item.FinalState().Err, context.Canceled)
	require.Equal(t, []string{"reserve", "reserved:cancel", "release:cancel"}, events)
}

type snapshotDetector struct {
	mockSaturationDetector
	calls int
	pool  []fwkdl.Endpoint
}

func (d *snapshotDetector) BuildPoolLoadSnapshot(pool []fwkdl.Endpoint) any {
	d.calls++
	d.pool = pool
	return d
}

func TestProcessor_PoolLoadSnapshotterCalledOncePerStep(t *testing.T) {
	detector := &snapshotDetector{}
	h := newTestHarness(t, testCleanupTick, withSaturationDetector(detector))
	p := h.processor
	p.usageLimitPolicy = usagelimits.NewPolicyFunc("limits", func(_ context.Context, _ float64, _ []int, ceilings []float64) {
		ceilings[0], ceilings[1] = 0.9, 0.5
	})
	var checks [4]dispatchCheck
	for i := range checks {
		key := flowcontrol.FlowKey{ID: fmt.Sprintf("flow-%d", i), Priority: []int{10, 0}[i%2]}
		h.addQueue(key)
		h.enqueueChecked(key.ID, key, &checks[i])
	}
	detector.SaturationFunc = func(context.Context, []fwkdl.Endpoint) float64 { return 1 }
	require.False(t, p.dispatchCycle(t.Context()))
	require.Zero(t, detector.calls)

	detector.SaturationFunc = nil
	p.stepSeq = math.MaxUint64
	for i, seq := range []uint64{2, 4} {
		step := i + 1
		require.False(t, p.dispatchCycle(t.Context()))
		require.Equal(t, step, detector.calls)
		require.Equal(t, seq, p.stepSeq)
		require.Same(t, h.endpointCandidates.Candidates[0], detector.pool[0])
		for i, check := range checks {
			require.Equal(t, step, check.calls)
			require.Same(t, detector, check.snapshot)
			require.Same(t, &detector.pool[0], &check.pool[0])
			require.Equal(t, []float64{0.9, 0.5}[i%2], check.ceiling)
		}
		require.Nil(t, p.stepPool)
		require.Nil(t, p.stepPoolSnap)
		require.Nil(t, p.eligibleBand.band)
		require.Nil(t, p.eligibleBand.cb)
	}
}

func TestProcessor_NonMonotonicCeilingsFilterOpenBand(t *testing.T) {
	detector := &snapshotDetector{}
	h := newTestHarness(t, testCleanupTick, withSaturationDetector(detector))
	h.processor.usageLimitPolicy = usagelimits.NewPolicyFunc("limits", func(_ context.Context, _ float64, _ []int, ceilings []float64) {
		ceilings[0], ceilings[1] = 0, 0.8
	})
	h.addQueue(testFlow)
	aKey := flowcontrol.FlowKey{ID: "flow-a"}
	bKey := flowcontrol.FlowKey{ID: "flow-b"}
	queue := h.addQueue(aKey)
	h.addQueue(bKey)
	held, ready := &dispatchCheck{}, &dispatchCheck{allow: true}
	a := h.enqueueChecked("a", aKey, held)
	b := h.enqueueChecked("b", bKey, ready)

	require.True(t, h.processor.dispatchCycle(t.Context()))
	require.Nil(t, a.FinalState())
	require.Same(t, a, queue.Peek())
	require.Equal(t, types.QueueOutcomeDispatched, b.FinalState().Outcome)
	require.Equal(t, 1, detector.calls)
	require.Equal(t, uint64(1), h.processor.stepSeq)
	for _, check := range []*dispatchCheck{held, ready} {
		require.Equal(t, 1, check.calls)
		require.Same(t, detector, check.snapshot)
		require.Equal(t, 0.8, check.ceiling)
	}
}

type preparingCheck struct {
	dispatchCheck
	prepared int
}

func (c *preparingCheck) Prepare() { c.prepared++ }

func TestProcessor_DispatchPreparerBoundedOnEnqueue(t *testing.T) {
	h := newTestHarness(t, testCleanupTick)
	h.addQueue(testFlow)
	h.endpointCandidates.Candidates = nil
	require.False(t, h.processor.dispatchCycle(t.Context()))
	empty := &preparingCheck{}
	item := h.enqueueChecked("empty", testFlow, empty)
	require.Zero(t, empty.prepared)
	item.Finalize(context.Canceled)
	h.processor.sweepFinalizedItems()
	h.endpointCandidates.Candidates = benchEndpoints(1)
	require.False(t, h.processor.dispatchCycle(t.Context()))

	for i := range maxDispatchesPerTick + 2 {
		check := &preparingCheck{}
		h.enqueueChecked(fmt.Sprintf("req-%d", i), testFlow, check)
		if i < maxDispatchesPerTick {
			require.Equal(t, 1, check.prepared)
		} else {
			require.Zero(t, check.prepared)
		}
	}
}

func TestProcessor_DefaultFastPathZeroCheckOverhead(t *testing.T) {
	detector := &snapshotDetector{}
	h := newTestHarness(t, testCleanupTick, withSaturationDetector(detector))
	queue := h.addQueue(testFlow)
	original, err := h.priorityBandAccessor(testFlow.Priority)
	require.NoError(t, err)
	h.PriorityBandAccessorFunc = func(int) (flowcontrol.PriorityBandAccessor, error) { return original, nil }
	h.fairnessPolicyPick = func(_ context.Context, band flowcontrol.PriorityBandAccessor) (flowcontrol.FlowQueueAccessor, error) {
		require.Same(t, original, band)
		return queue, nil
	}
	item := h.newTestItem("unchecked", testFlow, testTTL)
	h.processor.enqueue(item)
	require.False(t, h.processor.hasCheckedItems)
	require.True(t, h.processor.dispatchCycle(t.Context()))
	require.Zero(t, detector.calls)
	require.Zero(t, h.processor.stepSeq)
}

func roundRobinBand(t testing.TB, flows int) (*Processor, flowcontrol.FairnessPolicy, flowcontrol.PriorityBandAccessor) {
	t.Helper()
	policy := fairnessPolicy(t, roundrobin.RoundRobinFairnessPolicyFactory, "{}")
	h := newBandHarness(t, policy)
	for i := range flows {
		key := flowcontrol.FlowKey{ID: fmt.Sprintf("flow-%d", i), Priority: testFlow.Priority}
		h.enqueueChecked(key.ID, key, &dispatchCheck{allow: i%2 == 0})
	}
	p := h.processor
	band, err := p.registry.PriorityBandAccessor(testFlow.Priority)
	require.NoError(t, err)
	p.eligibleBand.bind(band)
	p.stepCeiling = 1
	return p, policy, band
}

func TestEligibleBandAccessor_DoesNotAllocate(t *testing.T) {
	for _, n := range []int{0, 1, 2, 8, 16, 64} {
		t.Run(fmt.Sprintf("queues_%d", n), func(t *testing.T) {
			p, policy, original := roundRobinBand(t, n)
			band := &p.eligibleBand
			ctx := t.Context()
			visited := 0
			visit := func(flowcontrol.FlowQueueAccessor) bool {
				visited++
				return true
			}
			require.Zero(t, testing.AllocsPerRun(100, func() {
				p.stepSeq++
				visited = 0
				band.IterateQueues(visit)
			}))
			require.Equal(t, (n+1)/2, visited)
			require.Zero(t, testing.AllocsPerRun(100, func() {
				p.stepSeq++
				band.Queue("flow-0")
			}))
			var err error
			var picked flowcontrol.FlowQueueAccessor
			require.Zero(t, testing.AllocsPerRun(100, func() {
				p.stepSeq++
				picked, err = policy.Pick(ctx, band)
			}))
			require.NoError(t, err)
			require.Equal(t, n > 0, picked != nil)

			// Stopping a nested scan must leave the outer scan intact.
			peers := 0
			band.IterateQueues(func(flowcontrol.FlowQueueAccessor) bool {
				band.IterateQueues(func(flowcontrol.FlowQueueAccessor) bool {
					peers++
					return false
				})
				return true
			})
			require.Equal(t, visited, peers)
			require.Nil(t, band.cb)

			raw := original.FlowKeys()
			slices.SortFunc(raw, flowcontrol.FlowKey.Compare)
			before := slices.Clone(raw)
			band.bind(&fwkfcmocks.MockPriorityBandAccessor{
				FlowKeysFunc: func() []flowcontrol.FlowKey { return raw },
				QueueFunc:    original.Queue,
			})
			keys := band.FlowKeys()
			require.NotNil(t, keys)
			require.Len(t, keys, (n+1)/2)
			clear(keys)
			require.Equal(t, before, raw)
		})
	}
}

func BenchmarkProcessor_EligibleBandPick(b *testing.B) {
	for _, flows := range []int{0, 1, 2, 8, 16, 64} {
		p, policy, original := roundRobinBand(b, flows)
		for _, tc := range []struct {
			name string
			band flowcontrol.PriorityBandAccessor
		}{
			{"original", original},
			{"half_held", &p.eligibleBand},
		} {
			b.Run(fmt.Sprintf("%s_flows_%d", tc.name, flows), func(b *testing.B) {
				ctx := b.Context()
				b.ReportAllocs()
				for b.Loop() {
					p.stepSeq++
					q, err := policy.Pick(ctx, tc.band)
					if err != nil || (q == nil) != (flows == 0) {
						b.Fatalf("Pick returned %v, %v", q, err)
					}
				}
			})
		}
	}
}
