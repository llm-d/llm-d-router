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

package concurrency

import (
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	inflightloadconstants "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload/constants"
)

type fakeReplicaCounter struct {
	count int
	ok    bool
}

func (c *fakeReplicaCounter) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "fake-syncer", Name: "fake-syncer"}
}
func (c *fakeReplicaCounter) ActiveReplicas() (int, bool) { return c.count, c.ok }

type fakeLocalLoad map[string]int64

func (f fakeLocalLoad) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: inflightloadconstants.InFlightLoadProducerType, Name: inflightloadconstants.InFlightLoadProducerType}
}
func (f fakeLocalLoad) LocalInFlightLoad(endpointID string) (int64, int64) { return f[endpointID], 0 }

func newBudgetDetector(t *testing.T, cfg config, counter *fakeReplicaCounter, local fakeLocalLoad) *detector {
	t.Helper()
	handle := fwkplugin.NewEppHandle(t.Context(), func() []types.NamespacedName { return nil })
	if counter != nil {
		handle.SetCrossReplicaSyncer(counter)
	}
	handle.AddPlugin(inflightloadconstants.InFlightLoadProducerType, local)
	d := newDetector(t.Name(), cfg, logr.Discard())
	d.handle = handle
	return d
}

// TestDetector_DynamicBudget loads the endpoint attribute with 8 requests, the aggregate across
// replicas, and this replica's own counters with 5, against maxConcurrency 10.
func TestDetector_DynamicBudget(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name             string
		dynamicBudget    bool
		counter          *fakeReplicaCounter
		oversubscription float64
		expectedReplicas int
		wantSaturation   float64
		wantKept         int
	}{
		{name: "off_compares_aggregate_with_full_limit", counter: &fakeReplicaCounter{count: 2, ok: true},
			wantSaturation: 0.8, wantKept: 1},
		{name: "on_two_replicas_compares_local_with_share", dynamicBudget: true, counter: &fakeReplicaCounter{count: 2, ok: true},
			wantSaturation: 1.0, wantKept: 0},
		{name: "on_three_replicas_rounds_share_up", dynamicBudget: true, counter: &fakeReplicaCounter{count: 3, ok: true},
			wantSaturation: 5.0 / 4, wantKept: 0},
		{name: "on_oversubscription_scales_share", dynamicBudget: true, counter: &fakeReplicaCounter{count: 2, ok: true},
			oversubscription: 1.5, wantSaturation: 5.0 / 8, wantKept: 1},
		{name: "on_no_count_uses_expected_replicas", dynamicBudget: true, expectedReplicas: 4,
			wantSaturation: 5.0 / 3, wantKept: 0},
		{name: "on_no_count_no_expected_keeps_full_limit", dynamicBudget: true, counter: &fakeReplicaCounter{},
			wantSaturation: 0.5, wantKept: 1},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			cfg := config{
				mode:                   modeRequests,
				maxConcurrency:         10,
				failClosed:             true,
				dynamicBudget:          tc.dynamicBudget,
				budgetOversubscription: 1.0,
				expectedReplicas:       tc.expectedReplicas,
			}
			if tc.oversubscription > 0 {
				cfg.budgetOversubscription = tc.oversubscription
			}
			reg := newLocalRegistry()
			reg.update(fullEndpointName("a"), func(load *attrconcurrency.InFlightLoad) { load.Requests = 8 })
			d := newBudgetDetector(t, cfg, tc.counter, fakeLocalLoad{fullEndpointName("a"): 5})

			require.InDelta(t, tc.wantSaturation, d.Saturation(t.Context(), []datalayer.Endpoint{newFakeEndpoint(reg, "a")}), 1e-6)
			require.Len(t, d.Filter(t.Context(), nil, []fwksched.Endpoint{newStubSchedulingEndpoint(reg, "a")}), tc.wantKept)
		})
	}
}

func TestDetector_DynamicBudgetKeepsLastReplicaCountAndIgnoresPeerDispatches(t *testing.T) {
	t.Parallel()
	counter := &fakeReplicaCounter{count: 2, ok: true}
	cfg := config{mode: modeRequests, maxConcurrency: 10, dynamicBudget: true, budgetOversubscription: 1.0, expectedReplicas: 4}
	d := newBudgetDetector(t, cfg, counter, fakeLocalLoad{fullEndpointName("a"): 4})
	endpoints := []datalayer.Endpoint{newFakeEndpoint(newLocalRegistry(), "a")}
	d.SetPeerDemand(&fakePeers{dispatching: 3, current: true})

	require.InDelta(t, 4.0/5, d.Saturation(t.Context(), endpoints), 1e-6)

	counter.ok = false
	require.Equal(t, 2, d.budgetReplicas(), "a lost count keeps the last observed one, not expectedReplicas")
	require.InDelta(t, 4.0/5, d.Saturation(t.Context(), endpoints), 1e-6)
}
