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
	"sync"
	"sync/atomic"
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
	retryAfter time.Duration
	calls      int
	pool       []fwkdl.Endpoint
	snapshot   any
	ceiling    float64
	onReserved func(string)
}

func (c *dispatchCheck) CanDispatch(pool []fwkdl.Endpoint, snapshot any, ceiling float64) (bool, time.Duration) {
	c.calls++
	c.pool, c.snapshot, c.ceiling = pool, snapshot, ceiling
	return c.allow, c.retryAfter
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

func newBandHarness(t testing.TB, policy flowcontrol.FairnessPolicy, opts ...harnessOption) *testHarness {
	t.Helper()
	h := newTestHarness(t, testCleanupTick, opts...)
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
			require.False(t, h.processor.hasCheckedItems())
		})
	}
}

type fixedDispatchCheck bool

func (c fixedDispatchCheck) CanDispatch([]fwkdl.Endpoint, any, float64) (bool, time.Duration) {
	return bool(c), 0
}

func (fixedDispatchCheck) Reserved(string) {}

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

func TestProcessor_RetainedWinnerKeepsQueueIdentity(t *testing.T) {
	type cursor struct{ last flowcontrol.FlowQueueAccessor }
	policy := &fwkfcmocks.MockFairnessPolicy{
		NewStateFunc: func(context.Context) any { return &cursor{} },
		PickFunc: func(_ context.Context, band flowcontrol.PriorityBandAccessor) (flowcontrol.FlowQueueAccessor, error) {
			state := band.PolicyState().(*cursor)
			previous := state.last
			var concurrentKey flowcontrol.FlowKey
			var wg sync.WaitGroup
			if previous != nil {
				wg.Go(func() { concurrentKey = previous.FlowKey() })
			}
			band.IterateQueues(func(q flowcontrol.FlowQueueAccessor) bool {
				state.last = q
				return false
			})
			wg.Wait()
			if previous != nil {
				require.Equal(t, testFlow, previous.FlowKey())
				require.Equal(t, testFlow, concurrentKey)
				require.Nil(t, previous.Peek())
				require.Zero(t, previous.Len())
				require.Zero(t, previous.ByteSize())
			}
			return state.last, nil
		},
	}
	h := newBandHarness(t, policy)
	h.enqueueChecked("first", testFlow, fixedDispatchCheck(true))
	require.True(t, h.processor.dispatchCycle(t.Context()))
	other := flowcontrol.FlowKey{ID: "other", Priority: testFlow.Priority}
	second := h.enqueueChecked("second", other, fixedDispatchCheck(true))
	require.True(t, h.processor.dispatchCycle(t.Context()))
	require.Equal(t, types.QueueOutcomeDispatched, second.FinalState().Outcome)
}

func TestEligibleBandAccessor_QueueWrappers(t *testing.T) {
	for _, kind := range []string{"value", "pointer", "mock_item"} {
		t.Run(kind, func(t *testing.T) {
			h := newTestHarness(t, testCleanupTick)
			var item flowcontrol.QueueItemAccessor = h.newTestItem("ready", testFlow, testTTL)
			if kind == "mock_item" {
				item = fwkfcmocks.NewMockQueueItemAccessor(100, "mock", testFlow)
			}
			first := &fwkfcmocks.MockFlowQueueAccessor{PeekV: item, FlowKeyV: testFlow, LenV: 1, ByteSizeV: 100}
			second := &fwkfcmocks.MockFlowQueueAccessor{PeekV: item, FlowKeyV: testFlow, LenV: 2, ByteSizeV: 200}
			var lookup, scan flowcontrol.FlowQueueAccessor = first, second
			if kind == "value" {
				type valueQueue struct {
					flowcontrol.FlowQueueAccessor
					_ []byte
				}
				lookup = valueQueue{FlowQueueAccessor: first}
				// A comparable struct can itself wrap a non-comparable value.
				scan = struct{ flowcontrol.FlowQueueAccessor }{valueQueue{FlowQueueAccessor: second}}
			}
			band := &h.processor.eligibleBand
			band.bind(&fwkfcmocks.MockPriorityBandAccessor{
				QueueFunc:         func(string) flowcontrol.FlowQueueAccessor { return lookup },
				IterateQueuesFunc: func(visit func(flowcontrol.FlowQueueAccessor) bool) { visit(scan) },
				FlowKeysFunc:      func() []flowcontrol.FlowKey { return []flowcontrol.FlowKey{testFlow} },
			})

			saved := band.Queue(testFlow.ID)
			var visited flowcontrol.FlowQueueAccessor
			var wg sync.WaitGroup
			wg.Go(func() {
				band.IterateQueues(func(q flowcontrol.FlowQueueAccessor) bool {
					visited = q
					return false
				})
			})
			repeated := band.Queue(testFlow.ID)
			keys := band.FlowKeys()
			wg.Wait()
			require.Equal(t, []flowcontrol.FlowKey{testFlow}, keys)
			require.Same(t, item, repeated.Peek())
			require.Equal(t, 1, saved.Len())
			require.Equal(t, uint64(100), saved.ByteSize())
			require.Same(t, item, visited.Peek())
			require.Equal(t, 2, visited.Len())
			require.Equal(t, uint64(200), visited.ByteSize())

			first.PeekV = fwkfcmocks.NewMockQueueItemAccessor(100, "replacement", testFlow)
			require.Nil(t, saved.Peek())
			require.Zero(t, saved.Len())
			require.Equal(t, testFlow, saved.FlowKey())
			require.Same(t, item, visited.Peek())
		})
	}
}

type itemView struct{ flowcontrol.QueueItemAccessor }

type itemViewQueue struct {
	flowcontrol.FlowQueueAccessor
	kind   string
	stable *itemView
}

func newItemViewQueue(q flowcontrol.FlowQueueAccessor, kind string) itemViewQueue {
	view := itemViewQueue{FlowQueueAccessor: q, kind: kind}
	if kind == "stable_pointer" {
		view.stable = &itemView{q.Peek()}
	}
	return view
}

func (q itemViewQueue) Peek() flowcontrol.QueueItemAccessor {
	item := q.FlowQueueAccessor.Peek()
	if item == nil || q.kind == "original" {
		return item
	}
	switch q.kind {
	case "comparable":
		return itemView{item}
	case "stable_pointer", "fresh_pointer":
		if q.stable != nil && q.stable.Handle() == item.Handle() {
			return q.stable
		}
		return &itemView{item}
	}
	return struct {
		flowcontrol.QueueItemAccessor
		_ []byte
	}{QueueItemAccessor: item}
}

type itemViewManagedQueue struct {
	contracts.ManagedQueue
	view flowcontrol.FlowQueueAccessor
}

func (q itemViewManagedQueue) FlowQueueAccessor() flowcontrol.FlowQueueAccessor { return q.view }

func TestProcessor_ItemViews(t *testing.T) {
	for _, kind := range []string{"original", "noncomparable", "comparable", "stable_pointer", "fresh_pointer"} {
		t.Run(kind, func(t *testing.T) {
			h := newBandHarness(t, fairnessPolicy(t, globalstrict.GlobalStrictFairnessPolicyFactory, "{}"))
			p := h.processor
			reserved := 0
			check := &dispatchCheck{onReserved: func(string) { reserved++ }}
			item := h.enqueueChecked("request", testFlow, check)
			q := hookTargetQueue(t, p).queue
			q.FlowQueueAccessor = newItemViewQueue(q.FlowQueueAccessor, kind)

			require.False(t, p.dispatchCycle(t.Context()))
			require.Equal(t, 1, check.calls)
			require.Zero(t, reserved)
			require.Nil(t, item.FinalState())

			check.allow = true
			require.True(t, p.dispatchCycle(t.Context()))
			require.Equal(t, 2, check.calls)
			require.Equal(t, 1, reserved)
			require.Equal(t, types.QueueOutcomeDispatched, item.FinalState().Outcome)
			require.False(t, p.hasCheckedItems())
		})
	}
}

func TestProcessor_PointerItemWithHeldPeer(t *testing.T) {
	for _, kind := range []string{"stable_pointer", "fresh_pointer"} {
		t.Run(kind, func(t *testing.T) {
			h := newBandHarness(t, fairnessPolicy(t, globalstrict.GlobalStrictFairnessPolicyFactory, "{}"))
			check := &dispatchCheck{}
			held := h.enqueueChecked("held", flowcontrol.FlowKey{ID: "other", Priority: testFlow.Priority}, check)
			ready := h.enqueueChecked("ready", testFlow, nil)
			q := hookTargetQueue(t, h.processor).queue
			q.FlowQueueAccessor = newItemViewQueue(q.FlowQueueAccessor, kind)

			require.True(t, h.processor.dispatchCycle(t.Context()))
			require.Equal(t, types.QueueOutcomeDispatched, ready.FinalState().Outcome)
			require.Nil(t, held.FinalState())
			require.Equal(t, 1, check.calls)
		})
	}
}

func TestPinnedQueueAccessor_PointerItemViews(t *testing.T) {
	for _, kind := range []string{"stable_pointer", "fresh_pointer"} {
		t.Run(kind, func(t *testing.T) {
			h := newBandHarness(t, fairnessPolicy(t, globalstrict.GlobalStrictFairnessPolicyFactory, "{}"))
			item := h.enqueueChecked("request", testFlow, nil)
			mq, err := h.processor.registry.ManagedQueue(testFlow)
			require.NoError(t, err)
			q := newItemViewQueue(mq.FlowQueueAccessor(), kind)
			pin := &pinnedQueueAccessor{queue: q, item: q.Peek()}
			require.Equal(t, 1, pin.Len())
			require.Equal(t, uint64(100), pin.ByteSize())
			require.Same(t, item.Handle(), pin.Peek().Handle())

			sweepItemConcurrently(h.processor, item)
			require.Nil(t, pin.Peek())
			require.Zero(t, pin.Len())
			require.Zero(t, pin.ByteSize())
		})
	}
}

func TestProcessor_UnresolvedItemView(t *testing.T) {
	for _, mode := range []string{"sweep", "expiry", "shutdown"} {
		t.Run(mode, func(t *testing.T) {
			h := newBandHarness(t, fairnessPolicy(t, globalstrict.GlobalStrictFairnessPolicyFactory, "{}"))
			p := h.processor
			reserved := 0
			check := &dispatchCheck{allow: true, onReserved: func(string) { reserved++ }}
			item := h.enqueueChecked("wrapped", testFlow, check)
			mq, err := p.registry.ManagedQueue(testFlow)
			require.NoError(t, err)
			band := hookTargetQueue(t, p)
			view := newItemViewQueue(mq.FlowQueueAccessor(), "comparable")
			band.queue.FlowQueueAccessor = view
			p.registry = hookedRegistry{FlowRegistry: p.registry, queue: itemViewManagedQueue{mq, view}}

			require.False(t, p.dispatchCycle(t.Context()))
			// A policy can also return a queue outside the filtered band.
			dispatched, err := p.dispatchItem(view.Peek())
			require.NoError(t, err)
			require.False(t, dispatched)
			require.Same(t, item, mq.FlowQueueAccessor().Peek())
			require.Nil(t, item.FinalState())
			require.Zero(t, check.calls)
			require.Zero(t, reserved)

			h.clock.Step(time.Millisecond)
			next := h.enqueueChecked("unchecked", testFlow, nil)
			if mode == "shutdown" {
				p.shutdown()
				require.ErrorIs(t, next.FinalState().Err, types.ErrFlowControllerNotRunning)
			} else {
				if mode == "expiry" {
					h.clock.Step(testTTL - time.Millisecond)
					p.sweepFinalizedItems()
					require.ErrorIs(t, item.FinalState().Err, types.ErrTTLExpired)
				} else {
					sweepItemConcurrently(p, item)
				}
				require.True(t, p.dispatchCycle(t.Context()))
				require.Equal(t, types.QueueOutcomeDispatched, next.FinalState().Outcome)
			}
			require.NotNil(t, item.FinalState())
			require.Zero(t, mq.FlowQueueAccessor().Len())
			require.False(t, p.hasCheckedItems())
			require.Zero(t, reserved)
		})
	}
}

func TestProcessor_CheckedItemFinalizedDuringAdd(t *testing.T) {
	h := newBandHarness(t, fairnessPolicy(t, globalstrict.GlobalStrictFairnessPolicyFactory, "{}"))
	p := h.processor
	ctx := contracts.WithDispatchCheck(h.ctx, fixedDispatchCheck(false))
	item := NewItem(ctx, fwkfcmocks.NewMockFlowControlRequest(100, "canceled", testFlow), testTTL, h.clock.Now(), h.clock, h.logger)
	require.NoError(t, p.registry.WithConnection(testFlow, func(contracts.ActiveFlowConnection) error { return nil }))
	q, err := p.registry.ManagedQueue(testFlow)
	require.NoError(t, err)
	p.registry = hookedRegistry{FlowRegistry: p.registry, queue: afterAddQueue{q, func() { sweepItemConcurrently(p, item) }}}
	p.enqueue(item)
	require.ErrorIs(t, item.FinalState().Err, context.Canceled)
	require.Zero(t, q.FlowQueueAccessor().Len())
	require.False(t, p.hasCheckedItems())
}

func TestProcessor_SweptItemViewCannotApproveReplacement(t *testing.T) {
	h := newBandHarness(t, fairnessPolicy(t, globalstrict.GlobalStrictFairnessPolicyFactory, "{}"))
	p := h.processor
	first := h.enqueueChecked("first", testFlow, fixedDispatchCheck(true))
	q := hookTargetQueue(t, p).queue
	q.FlowQueueAccessor = newItemViewQueue(q.FlowQueueAccessor, "noncomparable")
	stale := q.Peek()
	h.clock.Step(time.Millisecond)
	check := &dispatchCheck{allow: true}
	next := h.enqueueChecked("next", testFlow, check)
	sweepItemConcurrently(p, first)

	p.stepSeq++
	require.False(t, p.allowItem(stale))
	require.Zero(t, check.calls)
	require.True(t, p.dispatchCycle(t.Context()))
	require.Equal(t, 1, check.calls)
	require.Equal(t, types.QueueOutcomeDispatched, next.FinalState().Outcome)
}

func TestProcessor_RemoveReturnsDifferentCheckedItem(t *testing.T) {
	h := newTestHarness(t, testCleanupTick)
	q := h.addQueue(testFlow)
	first := h.enqueueChecked("first", testFlow, nil)
	reserved := 0
	check := &dispatchCheck{onReserved: func(string) { reserved++ }}
	other := h.enqueueChecked("other", testFlow, check)
	q.RemoveFunc = func(handle flowcontrol.QueueItemHandle) (flowcontrol.QueueItemAccessor, error) {
		require.Same(t, first.Handle(), handle)
		q.RemoveFunc = nil
		return q.Remove(other.Handle())
	}

	dispatched, err := h.processor.dispatchItem(first)
	require.False(t, dispatched)
	require.ErrorIs(t, err, types.ErrEvicted)
	require.ErrorIs(t, other.FinalState().Err, types.ErrEvicted)
	require.Same(t, first, q.Peek())
	require.Zero(t, reserved)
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

func TestProcessor_HeldHeadRetryWithoutArrivals(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		h := newTestHarness(t, testCleanupTick)
		h.addQueue(testFlow)
		h.Start()
		h.Go()
		synctest.Wait()
		h.clock.Step(time.Millisecond)
		synctest.Wait()
		check := &dispatchCheck{retryAfter: 4 * time.Millisecond}
		ctx := contracts.WithDispatchCheck(t.Context(), check)
		item := NewItem(ctx, fwkfcmocks.NewMockFlowControlRequest(100, "held", testFlow), testTTL, h.clock.Now(), h.clock, h.logger)
		require.NoError(t, h.processor.Submit(item))
		synctest.Wait()
		require.Equal(t, 1, check.calls)
		check.allow = true
		for range 3 {
			h.clock.Step(time.Millisecond)
			synctest.Wait()
			require.Equal(t, 1, check.calls)
			require.Nil(t, item.FinalState())
		}
		h.clock.Step(time.Millisecond)
		synctest.Wait()
		require.Equal(t, 2, check.calls)
		require.NotNil(t, item.FinalState())
		require.Equal(t, types.QueueOutcomeDispatched, item.FinalState().Outcome)
		require.True(t, item.holdUntil.IsZero())
	})
}

func TestProcessor_HoldExpiresDuringPick(t *testing.T) {
	policy := &fwkfcmocks.MockFairnessPolicy{}
	h := newBandHarness(t, policy)
	check := &dispatchCheck{retryAfter: time.Millisecond}
	item := h.enqueueChecked("held", testFlow, check)
	policy.PickFunc = func(_ context.Context, band flowcontrol.PriorityBandAccessor) (flowcontrol.FlowQueueAccessor, error) {
		return band.Queue(testFlow.ID), nil
	}
	require.False(t, h.processor.dispatchCycle(t.Context()))
	check.allow = true

	pick := policy.PickFunc
	policy.PickFunc = func(_ context.Context, band flowcontrol.PriorityBandAccessor) (flowcontrol.FlowQueueAccessor, error) {
		require.Nil(t, band.Queue(testFlow.ID))
		h.clock.Step(check.retryAfter)
		var other flowcontrol.FlowQueueAccessor
		var wg sync.WaitGroup
		wg.Go(func() { other = band.Queue(testFlow.ID) })
		repeated := band.Queue(testFlow.ID)
		wg.Wait()
		require.Nil(t, other)
		require.Nil(t, repeated)
		return repeated, nil
	}
	require.False(t, h.processor.dispatchCycle(t.Context()))
	require.Equal(t, 1, check.calls)

	policy.PickFunc = pick
	require.True(t, h.processor.dispatchCycle(t.Context()))
	require.Equal(t, 2, check.calls)
	require.Equal(t, types.QueueOutcomeDispatched, item.FinalState().Outcome)
}

func TestProcessor_HeldHeadReplacement(t *testing.T) {
	h := newBandHarness(t, fairnessPolicy(t, globalstrict.GlobalStrictFairnessPolicyFactory, "{}"))
	check := &dispatchCheck{retryAfter: time.Minute}
	held := h.enqueueChecked("held", testFlow, check)
	require.False(t, h.processor.dispatchCycle(t.Context()))
	check.allow = true
	h.clock.Step(time.Millisecond)
	h.enqueueChecked("later", testFlow, fixedDispatchCheck(true))
	require.False(t, h.processor.dispatchCycle(t.Context()))
	require.Equal(t, 1, check.calls)

	req := fwkfcmocks.NewMockFlowControlRequest(100, "resumed", testFlow)
	req.ResumedV = true
	ctx := contracts.WithDispatchCheck(t.Context(), fixedDispatchCheck(true))
	resumed := NewItem(ctx, req, testTTL, h.clock.Now(), h.clock, h.logger)
	h.processor.enqueue(resumed)
	require.True(t, h.processor.dispatchCycle(t.Context()))
	require.Equal(t, types.QueueOutcomeDispatched, resumed.FinalState().Outcome)
	require.Nil(t, held.FinalState())
	require.True(t, h.processor.dispatchCycle(t.Context()))
	require.Equal(t, 2, check.calls)
	require.Equal(t, types.QueueOutcomeDispatched, held.FinalState().Outcome)
}

func TestProcessor_SweptArrivalInvalidatesDisplacedHold(t *testing.T) {
	h := newBandHarness(t, fairnessPolicy(t, globalstrict.GlobalStrictFairnessPolicyFactory, "{}"))
	p := h.processor
	check := &dispatchCheck{retryAfter: time.Hour}
	held := h.enqueueChecked("held", testFlow, check)
	require.False(t, p.dispatchCycle(t.Context()))
	check.allow = true

	q, err := p.registry.ManagedQueue(testFlow)
	require.NoError(t, err)
	h.clock.Step(time.Millisecond)
	req := fwkfcmocks.NewMockFlowControlRequest(100, "resumed", testFlow)
	req.ResumedV = true
	resumed := NewItem(h.ctx, req, testTTL, h.clock.Now(), h.clock, h.logger)
	afterAdd := func() {
		require.Same(t, resumed, q.FlowQueueAccessor().Peek())
		sweepItemConcurrently(p, resumed)
		require.Same(t, held, q.FlowQueueAccessor().Peek())
	}
	p.registry = hookedRegistry{FlowRegistry: p.registry, queue: afterAddQueue{q, afterAdd}}
	p.enqueue(resumed)
	require.ErrorIs(t, resumed.FinalState().Err, context.Canceled)
	require.True(t, p.dispatchCycle(t.Context()))
	require.Equal(t, 2, check.calls)
	require.Equal(t, types.QueueOutcomeDispatched, held.FinalState().Outcome)
}

func TestProcessor_LaterArrivalPreservesHold(t *testing.T) {
	for _, mode := range []string{"live", "cancel", "cancel_and_sweep"} {
		t.Run(mode, func(t *testing.T) {
			h := newBandHarness(t, fairnessPolicy(t, globalstrict.GlobalStrictFairnessPolicyFactory, "{}"))
			p := h.processor
			check := &dispatchCheck{retryAfter: time.Hour}
			held := h.enqueueChecked("held", testFlow, check)
			require.False(t, p.dispatchCycle(t.Context()))
			check.allow = true
			h.clock.Step(time.Millisecond)

			q, err := p.registry.ManagedQueue(testFlow)
			require.NoError(t, err)
			later := h.newTestItem("later", testFlow, testTTL)
			afterAdd := func() {
				require.Same(t, held, q.FlowQueueAccessor().Peek())
				switch mode {
				case "cancel":
					later.Finalize(context.Canceled)
				case "cancel_and_sweep":
					sweepItemConcurrently(p, later)
				}
			}
			p.registry = hookedRegistry{FlowRegistry: p.registry, queue: afterAddQueue{q, afterAdd}}
			p.enqueue(later)
			require.NotNil(t, later.Handle())
			require.Same(t, held, q.FlowQueueAccessor().Peek())
			require.False(t, p.dispatchCycle(t.Context()))
			require.Equal(t, 1, check.calls)
		})
	}
}

func TestManagedQueue_NonComparableItemWrapper(t *testing.T) {
	h := newBandHarness(t, fairnessPolicy(t, globalstrict.GlobalStrictFairnessPolicyFactory, "{}"))
	r := h.processor.registry
	require.NoError(t, r.WithConnection(testFlow, func(contracts.ActiveFlowConnection) error { return nil }))
	q, err := r.ManagedQueue(testFlow)
	require.NoError(t, err)
	type wrappedItem struct {
		*FlowItem
		_ []byte
	}
	first := wrappedItem{FlowItem: h.newTestItem("first", testFlow, testTTL)}
	require.NoError(t, q.Add(first))
	h.clock.Step(time.Millisecond)
	require.NoError(t, q.Add(h.newTestItem("later", testFlow, testTTL)))
	require.Same(t, first.FlowItem, q.FlowQueueAccessor().Peek().(wrappedItem).FlowItem)
}

func TestProcessor_EnqueueLeavesOrderingToQueue(t *testing.T) {
	for _, mode := range []string{"only_against_first", "any_after_add"} {
		t.Run(mode, func(t *testing.T) {
			h := newTestHarness(t, testCleanupTick)
			added := false
			order := &fwkfcmocks.MockOrderingPolicy{
				TypedNameV: plugin.TypedName{Type: "test", Name: "ordering"},
				LessFunc: func(a, b flowcontrol.QueueItemAccessor) bool {
					if mode == "any_after_add" && added {
						panic("comparison after Add")
					}
					if mode == "only_against_first" && a.OriginalRequest().ID() == "fourth" && b.OriginalRequest().ID() == "held" {
						panic("unexpected comparison with held request")
					}
					return a.EnqueueTime().Before(b.EnqueueTime())
				},
			}
			cfg, err := registry.NewConfig(registry.PriorityBandPolicyDefaults{
				OrderingPolicy: order, FairnessPolicy: fairnessPolicy(t, globalstrict.GlobalStrictFairnessPolicyFactory, "{}"),
			}, registry.WithTemplatePriorityBand(testFlow.Priority))
			require.NoError(t, err)
			p := h.processor
			p.registry = registry.NewFlowRegistry(cfg, h.logger)
			held := h.enqueueChecked("held", testFlow, &dispatchCheck{retryAfter: time.Hour})
			require.False(t, p.dispatchCycle(t.Context()))
			// The fourth request compares with the second during heap insertion.
			for _, id := range []string{"second", "third"} {
				h.clock.Step(time.Millisecond)
				h.enqueueChecked(id, testFlow, nil)
			}
			q, err := p.registry.ManagedQueue(testFlow)
			require.NoError(t, err)
			p.registry = hookedRegistry{FlowRegistry: p.registry, queue: afterAddQueue{q, func() { added = true }}}
			h.clock.Step(time.Millisecond)
			require.NotPanics(t, func() { h.enqueueChecked("fourth", testFlow, nil) })
			require.True(t, added)
			require.Same(t, held, q.FlowQueueAccessor().Peek())
		})
	}
}

func TestProcessor_NonPositiveRetryAfter(t *testing.T) {
	for _, tc := range []struct {
		name       string
		retryAfter time.Duration
	}{
		{"zero", 0},
		{"negative", -time.Second},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := newTestHarness(t, testCleanupTick)
			h.addQueue(testFlow)
			check := &dispatchCheck{retryAfter: tc.retryAfter}
			item := h.enqueueChecked("held", testFlow, check)
			require.False(t, h.processor.dispatchCycle(t.Context()))
			check.allow = true
			require.True(t, h.processor.dispatchCycle(t.Context()))
			require.Equal(t, 2, check.calls)
			require.Equal(t, types.QueueOutcomeDispatched, item.FinalState().Outcome)
		})
	}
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
	ctx := contracts.WithDispatchCheck(t.Context(), &dispatchCheck{retryAfter: time.Hour})
	item := NewItem(ctx, fwkfcmocks.NewMockFlowControlRequest(100, "held", testFlow), 300*time.Millisecond, start, h.clock, h.logger)
	h.processor.enqueue(item)
	h.clock.Step(299 * time.Millisecond)
	require.False(t, h.processor.dispatchCycle(t.Context()))
	h.processor.sweepFinalizedItems()
	require.Same(t, item, queue.Peek())
	require.True(t, start.Equal(item.EnqueueTime()))
	require.True(t, h.processor.hasCheckedItems())
	h.clock.Step(time.Millisecond)
	h.processor.sweepFinalizedItems()
	require.Zero(t, queue.Len())
	require.NotNil(t, item.FinalState())
	require.ErrorIs(t, item.FinalState().Err, types.ErrEvicted)
	require.ErrorIs(t, item.FinalState().Err, types.ErrTTLExpired)
	require.False(t, h.processor.dispatchCycle(t.Context()))
	require.False(t, h.processor.hasCheckedItems())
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
	require.Equal(t, []string{"reserve", "reserved:unreserved"}, events)

	events = nil
	item = h.enqueueChecked("cancel", testFlow, check)
	h.saturationDetector.ReserveDispatchFunc = func(string) bool {
		events = append(events, "reserve")
		item.Finalize(context.Canceled)
		return true
	}
	require.False(t, h.processor.dispatchCycle(t.Context()))
	require.ErrorIs(t, item.FinalState().Err, context.Canceled)
	require.Equal(t, []string{"reserve", "release:cancel"}, events)
}

func TestProcessor_ReservedWithoutTracker(t *testing.T) {
	h := newTestHarness(t, testCleanupTick, withSaturationDetector(&fwkfcmocks.MockSaturationDetector{}))
	h.addQueue(testFlow)
	check := &dispatchCheck{allow: true}
	first := h.enqueueChecked("first", testFlow, check)
	second := h.enqueueChecked("second", testFlow, check)
	var reserved []string
	check.onReserved = func(id string) {
		require.Nil(t, first.FinalState())
		reserved = append(reserved, id)
		check.allow = false
	}
	require.True(t, h.processor.dispatchCycle(t.Context()))
	require.Equal(t, []string{"first"}, reserved)
	require.Equal(t, types.QueueOutcomeDispatched, first.FinalState().Outcome)
	require.False(t, h.processor.dispatchCycle(t.Context()))
	require.Nil(t, second.FinalState())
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
	require.False(t, h.processor.hasCheckedItems())
	require.True(t, h.processor.dispatchCycle(t.Context()))
	require.Zero(t, detector.calls)
	require.Zero(t, h.processor.stepSeq)
}

func roundRobinBand(t testing.TB, checks []dispatchCheck) (*Processor, flowcontrol.FairnessPolicy, flowcontrol.PriorityBandAccessor) {
	t.Helper()
	policy := fairnessPolicy(t, roundrobin.RoundRobinFairnessPolicyFactory, "{}")
	h := newBandHarness(t, policy)
	for i := range checks {
		key := flowcontrol.FlowKey{ID: fmt.Sprintf("flow-%d", i), Priority: testFlow.Priority}
		h.enqueueChecked(key.ID, key, &checks[i])
	}
	p := h.processor
	band, err := p.registry.PriorityBandAccessor(testFlow.Priority)
	require.NoError(t, err)
	p.eligibleBand.bind(band)
	p.stepCeiling = 1
	return p, policy, band
}

func halfHeldChecks(n int) []dispatchCheck {
	checks := make([]dispatchCheck, n)
	for i := range checks {
		checks[i].allow = i%2 == 0
	}
	return checks
}

func heldBand(t testing.TB) (*Processor, flowcontrol.FairnessPolicy, []dispatchCheck) {
	t.Helper()
	checks := make([]dispatchCheck, 64)
	for i := range checks {
		checks[i].retryAfter = time.Second
	}
	p, policy, _ := roundRobinBand(t, checks)
	p.stepSeq++
	q, err := policy.Pick(t.Context(), &p.eligibleBand)
	require.NoError(t, err)
	require.Nil(t, q)
	return p, policy, checks
}

func TestEligibleBandAccessor_HeldFlows(t *testing.T) {
	p, policy, checks := heldBand(t)
	ctx := t.Context()
	require.Zero(t, testing.AllocsPerRun(100, func() {
		p.stepSeq++
		if q, err := policy.Pick(ctx, &p.eligibleBand); err != nil || q != nil {
			t.Fatalf("Pick returned %v, %v", q, err)
		}
	}))
	for i := range checks {
		require.Equal(t, 1, checks[i].calls)
	}
}

func BenchmarkProcessor_HeldFlows64(b *testing.B) {
	p, policy, checks := heldBand(b)
	ctx := b.Context()
	b.ReportAllocs()
	for b.Loop() {
		p.stepSeq++
		if q, err := policy.Pick(ctx, &p.eligibleBand); err != nil || q != nil {
			b.Fatalf("Pick returned %v, %v", q, err)
		}
	}
	for i := range checks {
		require.Equal(b, 1, checks[i].calls)
	}
}

func TestEligibleBandAccessor_DoesNotAllocate(t *testing.T) {
	for _, n := range []int{0, 1, 2, 8, 16, 64} {
		t.Run(fmt.Sprintf("queues_%d", n), func(t *testing.T) {
			p, policy, original := roundRobinBand(t, halfHeldChecks(n))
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
		p, policy, original := roundRobinBand(b, halfHeldChecks(flows))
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

type tokenPoolSnapshot struct {
	inFlight int64
	capacity int64
}

type tokenBudgetSnapshotter struct {
	mockSaturationDetector
	inFlight atomic.Int64
	capacity int64
	calls    int
}

func (d *tokenBudgetSnapshotter) Saturation(context.Context, []fwkdl.Endpoint) float64 {
	if d.capacity <= 0 {
		return 1
	}
	return float64(d.inFlight.Load()) / float64(d.capacity)
}

func (d *tokenBudgetSnapshotter) BuildPoolLoadSnapshot([]fwkdl.Endpoint) any {
	d.calls++
	return tokenPoolSnapshot{
		inFlight: d.inFlight.Load(),
		capacity: d.capacity,
	}
}

type tokenBudgetCheck struct {
	cost  int64
	calls int
}

func (c *tokenBudgetCheck) CanDispatch(pool []fwkdl.Endpoint, snapshot any, ceiling float64) (bool, time.Duration) {
	c.calls++
	snap, ok := snapshot.(tokenPoolSnapshot)
	if len(pool) == 0 || !ok || snap.capacity <= 0 {
		return false, 0
	}
	// Admit an oversized request when the pool has no in-flight work.
	if snap.inFlight == 0 {
		return true, 0
	}
	return float64(snap.inFlight+c.cost)/float64(snap.capacity) <= ceiling, 0
}

func (*tokenBudgetCheck) Reserved(string) {}

func TestProcessor_OversizedRequestIdleAdmissionAndBusyPassThrough(t *testing.T) {
	detector := &tokenBudgetSnapshotter{capacity: 20000}
	detector.inFlight.Store(6000)

	h := newBandHarness(t, fairnessPolicy(t, globalstrict.GlobalStrictFairnessPolicyFactory, "{}"), withSaturationDetector(detector))
	h.processor.usageLimitPolicy = usagelimits.NewPolicyFunc("limits", func(_ context.Context, _ float64, _ []int, ceilings []float64) {
		ceilings[0] = 0.5
	})

	flowA := testFlow
	flowB := flowcontrol.FlowKey{ID: "flow-b", Priority: testFlow.Priority}
	checkA := &tokenBudgetCheck{cost: 12000}
	checkB := &tokenBudgetCheck{cost: 1000}

	a := h.enqueueChecked("oversized-a", flowA, checkA)
	handleA := a.Handle()
	enqueueTimeA := a.EnqueueTime()
	h.clock.Step(time.Millisecond)
	b := h.enqueueChecked("fitting-b", flowB, checkB)

	require.True(t, h.processor.dispatchCycle(t.Context()))
	require.NotNil(t, b.FinalState())
	require.Equal(t, types.QueueOutcomeDispatched, b.FinalState().Outcome)
	require.Nil(t, a.FinalState())
	qA, err := h.processor.registry.ManagedQueue(flowA)
	require.NoError(t, err)
	require.Same(t, a, qA.FlowQueueAccessor().Peek())
	require.Same(t, handleA, a.Handle())
	require.True(t, enqueueTimeA.Equal(a.EnqueueTime()))
	require.Equal(t, 1, detector.calls)
	require.Equal(t, 1, checkA.calls)
	require.Equal(t, 1, checkB.calls)

	require.False(t, h.processor.dispatchCycle(t.Context()))
	require.Nil(t, a.FinalState())
	require.True(t, h.processor.hasCheckedItems())
	require.Equal(t, 2, detector.calls)

	detector.inFlight.Store(0)
	require.True(t, h.processor.dispatchCycle(t.Context()))
	require.NotNil(t, a.FinalState())
	require.Equal(t, types.QueueOutcomeDispatched, a.FinalState().Outcome)
	require.False(t, h.processor.hasCheckedItems())
	require.Equal(t, 3, detector.calls)

	checkC := &tokenBudgetCheck{cost: 12000}
	c := h.enqueueChecked("oversized-idle", flowA, checkC)
	require.True(t, h.processor.dispatchCycle(t.Context()))
	require.NotNil(t, c.FinalState())
	require.Equal(t, types.QueueOutcomeDispatched, c.FinalState().Outcome)
	require.False(t, h.processor.hasCheckedItems())
	require.Equal(t, 1, checkC.calls)
}

func TestProcessor_BusyPoolProjectedCostBoundary(t *testing.T) {
	detector := &tokenBudgetSnapshotter{capacity: 20000}
	detector.inFlight.Store(6000)

	h := newBandHarness(t, fairnessPolicy(t, globalstrict.GlobalStrictFairnessPolicyFactory, "{}"), withSaturationDetector(detector))
	h.processor.usageLimitPolicy = usagelimits.NewPolicyFunc("limits", func(_ context.Context, _ float64, _ []int, ceilings []float64) {
		ceilings[0] = 0.5
	})

	flowA := testFlow
	flowB := flowcontrol.FlowKey{ID: "flow-b", Priority: testFlow.Priority}
	checkA := &tokenBudgetCheck{cost: 4001}
	checkB := &tokenBudgetCheck{cost: 4000}

	a := h.enqueueChecked("over-by-one", flowA, checkA)
	h.clock.Step(time.Millisecond)
	b := h.enqueueChecked("at-ceiling", flowB, checkB)

	require.True(t, h.processor.dispatchCycle(t.Context()))
	require.NotNil(t, b.FinalState())
	require.Equal(t, types.QueueOutcomeDispatched, b.FinalState().Outcome)
	require.Nil(t, a.FinalState())
	require.Equal(t, 1, checkA.calls)
	require.Equal(t, 1, checkB.calls)
}

type interceptBand struct {
	flowcontrol.PriorityBandAccessor
	target  flowcontrol.FlowKey
	onQueue func()
}

func (b interceptBand) IterateQueues(cb func(flowcontrol.FlowQueueAccessor) bool) {
	b.PriorityBandAccessor.IterateQueues(func(q flowcontrol.FlowQueueAccessor) bool {
		if q.FlowKey() == b.target {
			b.onQueue()
		}
		return cb(q)
	})
}

func assertEligibleBandReleased(t *testing.T, p *Processor) {
	t.Helper()
	require.False(t, p.stepFiltering)
	require.Nil(t, p.eligibleBand.band)
	require.Nil(t, p.eligibleBand.cb)
	require.False(t, p.eligibleBand.inUse.Load())
	require.Nil(t, p.stepPool)
	require.Nil(t, p.stepPoolSnap)
}

func TestProcessor_SweepBeforePolicyReadDoesNotExposeHeldReplacement(t *testing.T) {
	for _, tc := range []struct {
		name    string
		factory plugin.FactoryFunc
		kind    string
	}{
		{"program_aware", programaware.ProgramAwarePluginFactory, "program"},
		{"weighted_fair_share", weightedfairshare.WeightedFairShareFairnessPolicyFactory, "weighted"},
		{"global_strict", globalstrict.GlobalStrictFairnessPolicyFactory, "strict"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			policy := fairnessPolicy(t, tc.factory, "{}")
			bridge := &fwkfcmocks.MockFairnessPolicy{NewStateFunc: policy.NewState}
			var once sync.Once
			h := newBandHarness(t, bridge, withSaturationDetector(&snapshotDetector{}))
			p := h.processor

			a := h.enqueueChecked("a", testFlow, fixedDispatchCheck(true))
			h.clock.Step(time.Millisecond)
			heldCheck := &dispatchCheck{}
			held := h.enqueueChecked("held", testFlow, heldCheck)

			if tc.kind == "weighted" {
				resp := &fwkrh.Response{EndOfStream: true}
				resp.Usage.PromptTokens = 100
				policy.(fwkrh.ResponseBodyProcessor).ResponseBody(t.Context(), a.OriginalRequest().InferenceRequest(), resp, nil)
			}

			var fitting *FlowItem
			if tc.kind == "strict" {
				h.clock.Step(time.Millisecond)
				fitting = h.enqueueChecked("fitting", flowcontrol.FlowKey{ID: "other", Priority: testFlow.Priority}, fixedDispatchCheck(true))
			}

			bridge.PickFunc = func(ctx context.Context, band flowcontrol.PriorityBandAccessor) (flowcontrol.FlowQueueAccessor, error) {
				return policy.Pick(ctx, interceptBand{
					PriorityBandAccessor: band,
					target:               testFlow,
					onQueue: func() {
						once.Do(func() {
							done := make(chan struct{})
							go func() {
								a.Finalize(context.Canceled)
								p.sweepFinalizedItems()
								close(done)
							}()
							<-done
						})
					},
				})
			}

			outcome := p.dispatchStep(t.Context(), h.endpointCandidates.Candidates, h.clock.Now())
			require.Nil(t, held.FinalState())
			assertEligibleBandReleased(t, p)

			switch tc.kind {
			case "program":
				require.Equal(t, dispatchStepBlocked, outcome)
				for key := range policy.(plugin.ProducerPlugin).Produces() {
					_, exists := held.OriginalRequest().InferenceRequest().GetAttribute(key)
					require.False(t, exists, "held replacement must not receive policy attributes")
				}
			case "weighted":
				require.Equal(t, dispatchStepBlocked, outcome)
				h.clock.Step(time.Millisecond)
				fresh := h.enqueueChecked("fresh", flowcontrol.FlowKey{ID: "other", Priority: testFlow.Priority}, fixedDispatchCheck(true))
				heldCheck.allow = true
				require.True(t, p.dispatchCycle(t.Context()))
				require.NotNil(t, fresh.FinalState())
				require.Equal(t, types.QueueOutcomeDispatched, fresh.FinalState().Outcome)
				require.Nil(t, held.FinalState(), "skipped turn must not raise minVS")
			case "strict":
				require.Equal(t, dispatchStepDispatched, outcome)
				require.NotNil(t, fitting.FinalState())
				require.Equal(t, types.QueueOutcomeDispatched, fitting.FinalState().Outcome)
			}
		})
	}
}

func TestProcessor_PinnedQueueAccessorOnQueueLookup(t *testing.T) {
	h := newBandHarness(t, fairnessPolicy(t, globalstrict.GlobalStrictFairnessPolicyFactory, "{}"))
	p := h.processor
	a := h.enqueueChecked("a", testFlow, fixedDispatchCheck(true))
	h.clock.Step(time.Millisecond)
	held := h.enqueueChecked("held", testFlow, &dispatchCheck{})

	original, err := p.registry.PriorityBandAccessor(testFlow.Priority)
	require.NoError(t, err)
	p.stepSeq = 1
	p.eligibleBand.bind(original)
	defer p.eligibleBand.bind(nil)

	pinned := p.eligibleBand.Queue(testFlow.ID)
	require.NotNil(t, pinned)
	require.Same(t, a, pinned.Peek())
	require.Equal(t, 2, pinned.Len())
	require.Equal(t, uint64(200), pinned.ByteSize())

	a.Finalize(context.Canceled)
	p.sweepFinalizedItems()

	require.Nil(t, pinned.Peek())
	require.Zero(t, pinned.Len())
	require.Zero(t, pinned.ByteSize())
	require.Nil(t, held.FinalState())
}

func TestProcessor_ConcurrentReadersWithSweepAndHeldQueue(t *testing.T) {
	var failedCalls atomic.Int32
	policy := &fwkfcmocks.MockFairnessPolicy{}
	h := newBandHarness(t, policy, withSaturationDetector(&snapshotDetector{}))
	p := h.processor
	check := &dispatchCheck{retryAfter: time.Second}
	held := h.enqueueChecked("held", testFlow, check)
	readyKey := flowcontrol.FlowKey{ID: "ready", Priority: testFlow.Priority}
	ready := h.enqueueChecked("ready", readyKey, fixedDispatchCheck(true))

	policy.PickFunc = func(_ context.Context, band flowcontrol.PriorityBandAccessor) (flowcontrol.FlowQueueAccessor, error) {
		var wg sync.WaitGroup
		start := make(chan struct{})
		for range 4 {
			wg.Go(func() {
				<-start
				var retained []flowcontrol.FlowQueueAccessor
				for range 16 {
					if q := band.Queue(testFlow.ID); q != nil {
						failedCalls.Add(1)
					}
					for _, key := range band.FlowKeys() {
						if key == testFlow {
							failedCalls.Add(1)
						}
					}
					band.IterateQueues(func(q flowcontrol.FlowQueueAccessor) bool {
						if q.FlowKey() == testFlow {
							failedCalls.Add(1)
						}
						retained = append(retained, q)
						return true
					})
				}
				for _, q := range retained {
					_ = q.Peek()
					_ = q.Len()
				}
			})
		}
		wg.Go(func() {
			<-start
			p.sweepFinalizedItems()
		})
		close(start)
		wg.Wait()
		return band.Queue(readyKey.ID), nil
	}

	require.True(t, p.dispatchCycle(t.Context()))
	require.Zero(t, failedCalls.Load())
	require.Equal(t, 1, check.calls)
	require.Nil(t, held.FinalState())
	require.NotNil(t, ready.FinalState())
	require.Equal(t, types.QueueOutcomeDispatched, ready.FinalState().Outcome)
	require.True(t, p.hasCheckedItems())
	assertEligibleBandReleased(t, p)
}

type hookedRegistry struct {
	contracts.FlowRegistry
	band  *hookedBand
	queue contracts.ManagedQueue
}

func (r hookedRegistry) PriorityBandAccessor(priority int) (flowcontrol.PriorityBandAccessor, error) {
	if r.band != nil && priority == testFlow.Priority {
		return r.band, nil
	}
	return r.FlowRegistry.PriorityBandAccessor(priority)
}

func (r hookedRegistry) ManagedQueue(key flowcontrol.FlowKey) (contracts.ManagedQueue, error) {
	if r.queue != nil && key == testFlow {
		return r.queue, nil
	}
	return r.FlowRegistry.ManagedQueue(key)
}

type afterAddQueue struct {
	contracts.ManagedQueue
	afterAdd func()
}

func (q afterAddQueue) Add(item flowcontrol.QueueItemAccessor) error {
	if err := q.ManagedQueue.Add(item); err != nil {
		return err
	}
	q.afterAdd()
	return nil
}

type hookedBand struct {
	flowcontrol.PriorityBandAccessor
	queue *hookedQueue
}

func (b *hookedBand) Queue(id string) flowcontrol.FlowQueueAccessor {
	if id == testFlow.ID {
		return b.queue
	}
	return b.PriorityBandAccessor.Queue(id)
}

func (b *hookedBand) IterateQueues(cb func(flowcontrol.FlowQueueAccessor) bool) {
	b.PriorityBandAccessor.IterateQueues(func(q flowcontrol.FlowQueueAccessor) bool {
		if q.FlowKey() == testFlow {
			return cb(b.queue)
		}
		return cb(q)
	})
}

type hookedQueue struct {
	flowcontrol.FlowQueueAccessor
	onOp func(string)
}

func (q *hookedQueue) Peek() flowcontrol.QueueItemAccessor {
	q.onOp("peek")
	return q.FlowQueueAccessor.Peek()
}

func (q *hookedQueue) Len() int {
	q.onOp("len")
	return q.FlowQueueAccessor.Len()
}

func (q *hookedQueue) ByteSize() uint64 {
	q.onOp("bytes")
	return q.FlowQueueAccessor.ByteSize()
}

func hookTargetQueue(t *testing.T, p *Processor) *hookedBand {
	t.Helper()
	band, err := p.registry.PriorityBandAccessor(testFlow.Priority)
	require.NoError(t, err)
	hooked := &hookedBand{
		PriorityBandAccessor: band,
		queue:                &hookedQueue{FlowQueueAccessor: band.Queue(testFlow.ID), onOp: func(string) {}},
	}
	p.registry = hookedRegistry{FlowRegistry: p.registry, band: hooked}
	return hooked
}

func sweepItemConcurrently(p *Processor, item *FlowItem) {
	done := make(chan struct{})
	go func() {
		item.Finalize(context.Canceled)
		p.sweepFinalizedItems()
		close(done)
	}()
	<-done
}

func TestProcessor_PinnedQueueCountersHideSweptHeadDuringRead(t *testing.T) {
	for _, mode := range []string{"len", "bytes", "las"} {
		t.Run(mode, func(t *testing.T) {
			realPolicy := fairnessPolicy(t, programaware.ProgramAwarePluginFactory, "{}")
			policy := &fwkfcmocks.MockFairnessPolicy{NewStateFunc: realPolicy.NewState}
			h := newBandHarness(t, policy)
			p := h.processor

			a := h.enqueueChecked("a", testFlow, fixedDispatchCheck(true))
			h.clock.Step(time.Millisecond)
			b := h.enqueueChecked("b", testFlow, fixedDispatchCheck(false))
			peer := h.enqueueChecked("ready", flowcontrol.FlowKey{ID: "ready", Priority: testFlow.Priority}, fixedDispatchCheck(true))
			resp := &fwkrh.Response{EndOfStream: true}
			resp.Usage.PromptTokens = 100
			realPolicy.(fwkrh.ResponseBodyProcessor).ResponseBody(t.Context(), peer.OriginalRequest().InferenceRequest(), resp, nil)

			hooked := hookTargetQueue(t, p)
			var count uint64
			hit := false
			policy.PickFunc = func(ctx context.Context, band flowcontrol.PriorityBandAccessor) (flowcontrol.FlowQueueAccessor, error) {
				arm := func() {
					hooked.queue.onOp = func(op string) {
						if !hit && (op == mode || (mode == "las" && op == "len")) {
							hit = true
							sweepItemConcurrently(p, a)
						}
					}
				}
				if mode == "las" {
					return realPolicy.Pick(ctx, interceptBand{PriorityBandAccessor: band, target: testFlow, onQueue: arm})
				}
				q := band.Queue(testFlow.ID)
				require.Equal(t, 2, q.Len())
				require.EqualValues(t, 200, q.ByteSize())
				arm()
				if mode == "len" {
					count = uint64(q.Len())
				} else {
					count = q.ByteSize()
				}
				require.Nil(t, q.Peek())
				require.Zero(t, q.Len())
				require.Zero(t, q.ByteSize())
				return q, nil
			}

			outcome := p.dispatchStep(t.Context(), h.endpointCandidates.Candidates, h.clock.Now())
			require.True(t, hit)
			require.Nil(t, b.FinalState())
			require.Same(t, b, hooked.queue.Peek())
			for key := range realPolicy.(plugin.ProducerPlugin).Produces() {
				_, exists := b.OriginalRequest().InferenceRequest().GetAttribute(key)
				require.False(t, exists)
			}
			assertEligibleBandReleased(t, p)
			if mode == "las" {
				require.Equal(t, dispatchStepDispatched, outcome, "withdrawn flow consumed the fitting peer step")
				require.NotNil(t, peer.FinalState())
				require.Equal(t, types.QueueOutcomeDispatched, peer.FinalState().Outcome)
			} else {
				require.Equal(t, dispatchStepProgressed, outcome)
				require.True(t, count == 0 || (mode == "len" && count == 2) || (mode == "bytes" && count == 200),
					"mode %s returned held-replacement-only count %d", mode, count)
			}
		})
	}
}
