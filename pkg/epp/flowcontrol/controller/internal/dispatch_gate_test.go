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
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts/mocks"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkfcmocks "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

var (
	heldKey = flowcontrol.FlowKey{ID: "tenant/held", Priority: 0}
	openKey = flowcontrol.FlowKey{ID: "tenant", Priority: 0}
)

// twoFlowBand holds a held flow and an open flow, listed in that order.
func twoFlowBand(held, open flowcontrol.QueueItemAccessor) (*fwkfcmocks.MockPriorityBandAccessor, flowcontrol.FlowQueueAccessor) {
	heldQ := &fwkfcmocks.MockFlowQueueAccessor{PeekV: held, FlowKeyV: heldKey, LenV: 1}
	openQ := &fwkfcmocks.MockFlowQueueAccessor{PeekV: open, FlowKeyV: openKey, LenV: 1}
	queues := map[string]flowcontrol.FlowQueueAccessor{heldKey.ID: heldQ, openKey.ID: openQ}
	return &fwkfcmocks.MockPriorityBandAccessor{
		FlowKeysFunc: func() []flowcontrol.FlowKey { return []flowcontrol.FlowKey{heldKey, openKey} },
		QueueFunc:    func(id string) flowcontrol.FlowQueueAccessor { return queues[id] },
		IterateQueuesFunc: func(callback func(flow flowcontrol.FlowQueueAccessor) bool) {
			if callback(heldQ) {
				callback(openQ)
			}
		},
	}, openQ
}

// firstNonEmptyRegistry serves a fairness policy that picks the first non-empty queue.
type firstNonEmptyRegistry struct {
	mocks.MockRegistryDataPlane
}

func (*firstNonEmptyRegistry) FairnessPolicy(int) (flowcontrol.FairnessPolicy, error) {
	return &fwkfcmocks.MockFairnessPolicy{
		PickFunc: func(_ context.Context, band flowcontrol.PriorityBandAccessor) (flowcontrol.FlowQueueAccessor, error) {
			var selected flowcontrol.FlowQueueAccessor
			band.IterateQueues(func(q flowcontrol.FlowQueueAccessor) bool {
				if q.Len() > 0 && q.Peek() != nil {
					selected = q
					return false
				}
				return true
			})
			return selected, nil
		},
	}, nil
}

type itemGate struct {
	allow func(flowcontrol.QueueItemAccessor) bool
}

func (itemGate) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "item-gate", Name: "test"}
}

func (g itemGate) Allow(_ context.Context, item flowcontrol.QueueItemAccessor, _ float64) bool {
	return g.allow(item)
}

func TestGateEligibleBandHidesHeldHeads(t *testing.T) {
	t.Parallel()
	held, open := &fwkfcmocks.MockQueueItemAccessor{}, &fwkfcmocks.MockQueueItemAccessor{}
	base, openQ := twoFlowBand(held, open)
	band := &gateEligibleBand{base: base, allow: func(item flowcontrol.QueueItemAccessor) bool { return item == open }}

	assert.Equal(t, []flowcontrol.FlowKey{openKey}, band.FlowKeys())
	assert.Nil(t, band.Queue(heldKey.ID))
	assert.Same(t, openQ, band.Queue(openKey.ID))
	var seen []flowcontrol.FlowKey
	band.IterateQueues(func(q flowcontrol.FlowQueueAccessor) bool {
		seen = append(seen, q.FlowKey())
		return true
	})
	assert.Equal(t, []flowcontrol.FlowKey{openKey}, seen)
}

func TestSelectForDispatchSkipsHeldFlow(t *testing.T) {
	t.Parallel()
	held, open := &fwkfcmocks.MockQueueItemAccessor{}, &fwkfcmocks.MockQueueItemAccessor{}
	base, _ := twoFlowBand(held, open)
	p := &Processor{registry: &firstNonEmptyRegistry{}}

	got, err := p.selectForDispatch(t.Context(), base, 0.9)
	require.NoError(t, err)
	assert.Same(t, held, got, "without a gate the fairness pick dispatches")

	p.SetDispatchGate(itemGate{allow: func(item flowcontrol.QueueItemAccessor) bool { return item != held }})
	got, err = p.selectForDispatch(t.Context(), base, 0.9)
	require.NoError(t, err)
	assert.Same(t, open, got, "a held head yields the turn to the next flow")
}

func TestSelectForDispatchAllHeldSelectsNothing(t *testing.T) {
	t.Parallel()
	base, _ := twoFlowBand(&fwkfcmocks.MockQueueItemAccessor{}, &fwkfcmocks.MockQueueItemAccessor{})
	p := &Processor{registry: &firstNonEmptyRegistry{}}
	p.SetDispatchGate(itemGate{allow: func(flowcontrol.QueueItemAccessor) bool { return false }})

	got, err := p.selectForDispatch(t.Context(), base, 0.9)
	require.NoError(t, err)
	assert.Nil(t, got)
}
