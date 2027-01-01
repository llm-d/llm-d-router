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
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	inflightloadconstants "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload/constants"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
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
		{name: "on_no_count_no_expected_keeps_aggregate_and_full_limit", dynamicBudget: true, counter: &fakeReplicaCounter{},
			wantSaturation: 0.8, wantKept: 1},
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

// TestDetector_DynamicBudgetEngineAcceptsNothing keeps requests away from a vLLM pod with
// --max-num-queued-reqs 0, which rejects each of them.
func TestDetector_DynamicBudgetEngineAcceptsNothing(t *testing.T) {
	t.Parallel()
	cfg, err := buildConfig(&apiConfig{DynamicBudget: ptr.To(true), ExpectedReplicas: ptr.To(2), FailOpen: ptr.To(false)})
	require.NoError(t, err)
	d := newBudgetDetector(t, *cfg, nil, fakeLocalLoad{})
	none := newLimitedEndpoint("none", ptr.To[int64](0), ptr.To[int64](0))
	some := newLimitedEndpoint("some", ptr.To[int64](1), ptr.To[int64](0))
	for _, endpoint := range []fwksched.Endpoint{none, some} {
		endpoint.Put(attrconcurrency.InFlightLoadDataKey, &attrconcurrency.InFlightLoad{})
	}
	require.Equal(t, []fwksched.Endpoint{some}, d.Filter(t.Context(), nil, []fwksched.Endpoint{none, some}))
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
	replicas, divide := d.budgetDivision()
	require.True(t, divide)
	require.Equal(t, 2, replicas, "a lost count keeps the last observed one, not expectedReplicas")
	require.InDelta(t, 4.0/5, d.Saturation(t.Context(), endpoints), 1e-6)
}

func TestDetector_DynamicBudgetHybridMode(t *testing.T) {
	t.Parallel()

	cfg := config{
		mode:                   modeHybrid,
		maxConcurrency:         10,
		maxTokenConcurrency:    1000,
		failClosed:             true,
		dynamicBudget:          true,
		budgetOversubscription: 1.0,
	}
	reg := newLocalRegistry()
	// Aggregate requests=8 (ignored in favor of local=2 vs share=5 -> 0.4),
	// aggregate tokens=900 vs full token limit=1000 -> 0.9 dominates.
	reg.update(fullEndpointName("a"), func(load *attrconcurrency.InFlightLoad) {
		load.Requests = 8
		load.Tokens = 900
	})
	d := newBudgetDetector(t, cfg, &fakeReplicaCounter{count: 2, ok: true}, fakeLocalLoad{fullEndpointName("a"): 2})

	require.InDelta(t, 0.9, d.Saturation(t.Context(), []datalayer.Endpoint{newFakeEndpoint(reg, "a")}), 1e-6)
	require.Len(t, d.Filter(t.Context(), nil, []fwksched.Endpoint{newStubSchedulingEndpoint(reg, "a")}), 1)

	// Raise local requests to 5 (at share=5): Filter rejects even though tokens (900 < 1000) still fit.
	dAtLimit := newBudgetDetector(t, cfg, &fakeReplicaCounter{count: 2, ok: true}, fakeLocalLoad{fullEndpointName("a"): 5})
	require.InDelta(t, 1.0, dAtLimit.Saturation(t.Context(), []datalayer.Endpoint{newFakeEndpoint(reg, "a")}), 1e-6)
	require.Empty(t, dAtLimit.Filter(t.Context(), nil, []fwksched.Endpoint{newStubSchedulingEndpoint(reg, "a")}))
}

func TestDetector_DynamicBudgetHybridFailOpenPrefersUnderLimit(t *testing.T) {
	t.Parallel()

	cfg := config{
		mode:                   modeHybrid,
		maxConcurrency:         10,
		maxTokenConcurrency:    1000,
		dynamicBudget:          true,
		budgetOversubscription: 1.0,
	}
	reg := newLocalRegistry()
	// Aggregate requests=8 on both; 2 replicas -> share=5.
	// Endpoint a is at its local request share (5); endpoint b is below share (2) and below
	// token capacity (900), though 900+200 exceeds the token limit.
	reg.update(fullEndpointName("a"), func(load *attrconcurrency.InFlightLoad) {
		load.Requests = 8
		load.Tokens = 500
	})
	reg.update(fullEndpointName("b"), func(load *attrconcurrency.InFlightLoad) {
		load.Requests = 8
		load.Tokens = 900
	})

	schedA := newStubSchedulingEndpoint(reg, "a")
	schedA.incomingTokens = 200
	schedB := newStubSchedulingEndpoint(reg, "b")
	schedB.incomingTokens = 200
	candidates := []fwksched.Endpoint{schedA, schedB}

	d := newBudgetDetector(t, cfg, &fakeReplicaCounter{count: 2, ok: true}, fakeLocalLoad{
		fullEndpointName("a"): 5,
		fullEndpointName("b"): 2,
	})
	kept := d.Filter(t.Context(), nil, candidates)
	require.Len(t, kept, 1)
	require.Equal(t, "b", kept[0].GetMetadata().ID.Name)

	// Once b also reaches its local request share, neither is under limit and fail-open returns both.
	dAllFull := newBudgetDetector(t, cfg, &fakeReplicaCounter{count: 2, ok: true}, fakeLocalLoad{
		fullEndpointName("a"): 5,
		fullEndpointName("b"): 5,
	})
	require.Len(t, dAllFull.Filter(t.Context(), nil, candidates), 2)
}

func TestDetector_DynamicBudgetEndpointOverrides(t *testing.T) {
	t.Parallel()

	cfg := config{
		mode:                   modeRequests,
		maxConcurrency:         10,
		failClosed:             true,
		dynamicBudget:          true,
		budgetOversubscription: 1.0,
		endpointOverrides: []endpointOverride{{
			selector:       labels.SelectorFromSet(labels.Set{"gpu": "big"}),
			maxConcurrency: ptr.To[int64](20),
		}},
	}
	reg := newLocalRegistry()
	reg.update(fullEndpointName("big"), func(load *attrconcurrency.InFlightLoad) { load.Requests = 16 })
	d := newBudgetDetector(t, cfg, &fakeReplicaCounter{count: 2, ok: true}, fakeLocalLoad{fullEndpointName("big"): 5})

	ep := newFakeEndpoint(reg, "big")
	ep.GetMetadata().Labels = map[string]string{"gpu": "big"}
	// Overridden maxConcurrency=20 divided by 2 replicas -> share=10; local=5 -> saturation=0.5.
	require.InDelta(t, 0.5, d.Saturation(t.Context(), []datalayer.Endpoint{ep}), 1e-6)

	schedEp := newStubSchedulingEndpoint(reg, "big")
	schedEp.GetMetadata().Labels = map[string]string{"gpu": "big"}
	require.Len(t, d.Filter(t.Context(), nil, []fwksched.Endpoint{schedEp}), 1)
}

type nonCounterSyncer struct{}

func (nonCounterSyncer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "p2p-syncer", Name: "p2p-syncer"}
}

func TestDetector_DynamicBudgetNonReplicaCounterSyncer(t *testing.T) {
	t.Parallel()

	reg := newLocalRegistry()
	reg.update(fullEndpointName("a"), func(load *attrconcurrency.InFlightLoad) { load.Requests = 8 })
	ep := newFakeEndpoint(reg, "a")

	newWithSyncer := func(expected int) *detector {
		handle := fwkplugin.NewEppHandle(t.Context(), func() []types.NamespacedName { return nil })
		handle.SetCrossReplicaSyncer(nonCounterSyncer{})
		handle.AddPlugin(inflightloadconstants.InFlightLoadProducerType, fakeLocalLoad{fullEndpointName("a"): 5})
		d := newDetector(t.Name(), config{
			mode:                   modeRequests,
			maxConcurrency:         10,
			failClosed:             true,
			dynamicBudget:          true,
			budgetOversubscription: 1.0,
			expectedReplicas:       expected,
		}, logr.Discard())
		d.handle = handle
		return d
	}

	// Without expectedReplicas: keeps full limit (10) and aggregate load (8).
	require.InDelta(t, 0.8, newWithSyncer(0).Saturation(t.Context(), []datalayer.Endpoint{ep}), 1e-6)
	// With expectedReplicas=2: divides limit to 5 and uses local load (5).
	require.InDelta(t, 1.0, newWithSyncer(2).Saturation(t.Context(), []datalayer.Endpoint{ep}), 1e-6)
}

func TestDetector_DynamicBudgetMetrics(t *testing.T) {
	t.Parallel()
	eppmetrics.Register()

	const detectorName = "dynamic-budget-metrics-test"
	counter := &fakeReplicaCounter{count: 2, ok: true}
	handle := fwkplugin.NewEppHandle(t.Context(), func() []types.NamespacedName { return nil })
	handle.SetCrossReplicaSyncer(counter)
	handle.AddPlugin(inflightloadconstants.InFlightLoadProducerType, fakeLocalLoad{fullEndpointName("a"): 4})
	d := newDetector(detectorName, config{
		mode:                   modeRequests,
		maxConcurrency:         10,
		failClosed:             true,
		dynamicBudget:          true,
		budgetOversubscription: 1.0,
	}, logr.Discard())
	d.handle = handle

	reg := newLocalRegistry()
	ep := newFakeEndpoint(reg, "a")

	// Evaluate on unpartitioned pool (stage == "").
	d.Saturation(t.Context(), []datalayer.Endpoint{ep})
	require.Equal(t, float64(5), gaugeValue(t, "llm_d_epp_flow_control_effective_request_budget", map[string]string{"detector": detectorName}))
	require.Equal(t, float64(2), gaugeValue(t, "llm_d_epp_flow_control_budget_replicas", map[string]string{"detector": detectorName}))
	require.Equal(t, float64(4), gaugeValue(t, "llm_d_epp_flow_control_local_inflight_requests", map[string]string{"detector": detectorName, "stage": ""}))

	// Empty pool resets local_inflight_requests to 0.
	d.Saturation(t.Context(), nil)
	require.Equal(t, float64(0), gaugeValue(t, "llm_d_epp_flow_control_local_inflight_requests", map[string]string{"detector": detectorName, "stage": ""}))

	// Stage-partitioned evaluation records the stage series, and stage deletion removes it.
	decodeCtx := flowcontrol.WithSaturationStage(t.Context(), flowcontrol.SaturationStageDecode)
	d.Saturation(decodeCtx, []datalayer.Endpoint{ep})
	require.Equal(t, float64(4), gaugeValue(t, "llm_d_epp_flow_control_local_inflight_requests", map[string]string{"detector": detectorName, "stage": flowcontrol.SaturationStageDecode}))

	eppmetrics.DeleteFlowControlLocalInflightRequestsStage(flowcontrol.SaturationStageDecode)
	require.Equal(t, float64(-1), gaugeValue(t, "llm_d_epp_flow_control_local_inflight_requests", map[string]string{"detector": detectorName, "stage": flowcontrol.SaturationStageDecode}))
}

func gaugeValue(t *testing.T, metricName string, wantLabels map[string]string) float64 {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	for _, f := range families {
		if f.GetName() != metricName {
			continue
		}
		for _, m := range f.GetMetric() {
			got := map[string]string{}
			for _, l := range m.GetLabel() {
				got[l.GetName()] = l.GetValue()
			}
			match := true
			for k, v := range wantLabels {
				if got[k] != v {
					match = false
					break
				}
			}
			if match {
				return m.GetGauge().GetValue()
			}
		}
	}
	return -1
}
