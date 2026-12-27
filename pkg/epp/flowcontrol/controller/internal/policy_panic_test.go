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
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/types"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkfcmocks "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/globalstrict"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

type panicDetector struct {
	name             fwkplugin.TypedName
	saturationFn     func(context.Context, []fwkdl.Endpoint) float64
	capacityFn       func([]fwkdl.Endpoint) (map[flowcontrol.CapacitySource]int64, map[flowcontrol.CapacitySource]int64)
	reserveFn        func(string) bool
	releaseFn        func(string) bool
	requiredStages   []string
	boundsSaturation bool
}

func (d *panicDetector) TypedName() fwkplugin.TypedName { return d.name }
func (d *panicDetector) Saturation(ctx context.Context, eps []fwkdl.Endpoint) float64 {
	if d.saturationFn != nil {
		return d.saturationFn(ctx, eps)
	}
	return 0
}
func (d *panicDetector) EndpointCapacity(eps []fwkdl.Endpoint) (map[flowcontrol.CapacitySource]int64, map[flowcontrol.CapacitySource]int64) {
	if d.capacityFn != nil {
		return d.capacityFn(eps)
	}
	return map[flowcontrol.CapacitySource]int64{}, map[flowcontrol.CapacitySource]int64{}
}
func (d *panicDetector) ReserveDispatch(id string) bool {
	if d.reserveFn != nil {
		return d.reserveFn(id)
	}
	return true
}
func (d *panicDetector) ReleaseDispatch(id string) bool {
	if d.releaseFn != nil {
		return d.releaseFn(id)
	}
	return true
}
func (d *panicDetector) ReservationsBoundSaturation() bool { return d.boundsSaturation }
func (d *panicDetector) RequiredStages() []string          { return d.requiredStages }

type panicUsageLimitPolicy struct {
	name    fwkplugin.TypedName
	panicky bool
}

func (p *panicUsageLimitPolicy) TypedName() fwkplugin.TypedName { return p.name }
func (p *panicUsageLimitPolicy) ComputeLimit(_ context.Context, _ float64, _ []int, ceilings []float64) {
	if p.panicky {
		panic("usage limit boom")
	}
	for i := range ceilings {
		ceilings[i] = 1.0
	}
}

type panicBandSelectionPolicy struct {
	name         fwkplugin.TypedName
	panicRank    bool
	panicRecord  bool
	recordCalled bool
}

func (p *panicBandSelectionPolicy) TypedName() fwkplugin.TypedName { return p.name }
func (p *panicBandSelectionPolicy) Rank(_ context.Context, _ flowcontrol.BandSelectionParameters, _ []int) {
	if p.panicRank {
		panic("band rank boom")
	}
}
func (p *panicBandSelectionPolicy) RecordDispatch(_ context.Context, _ int) {
	p.recordCalled = true
	if p.panicRecord {
		panic("band record boom")
	}
}

type dynamicCapacityRegistry struct {
	contracts.FlowRegistry
	calls int
	total uint64
}

func (r *dynamicCapacityRegistry) SetLiveRequestCapacity(total uint64) {
	r.calls++
	r.total = total
}

func gatherPluginPanics(t *testing.T) map[string]float64 {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	got := map[string]float64{}
	for _, f := range families {
		if f.GetName() != "llm_d_epp_plugin_panics_total" {
			continue
		}
		for _, m := range f.GetMetric() {
			labels := map[string]string{}
			for _, l := range m.GetLabel() {
				labels[l.GetName()] = l.GetValue()
			}
			key := labels["extension_point"] + ":" + labels["plugin_type"] + "/" + labels["plugin_name"]
			got[key] = m.GetCounter().GetValue()
		}
	}
	return got
}

func resetPanicMetrics(t *testing.T) {
	t.Helper()
	metrics.Register()
	metrics.Reset()
	t.Cleanup(metrics.Reset)
}

func TestProcessor_DispatchPolicyPanicIsolation(t *testing.T) {
	detName := fwkplugin.TypedName{Type: "sat", Name: "boom"}
	ulName := fwkplugin.TypedName{Type: "limit", Name: "boom"}
	bsName := fwkplugin.TypedName{Type: "band", Name: "boom"}
	key := flowcontrol.FlowKey{ID: "flow-a", Priority: 0}

	t.Run("saturation_stage_panic_blocks_cycle_logs_once_per_episode_and_clears_buffers", func(t *testing.T) {
		resetPanicMetrics(t)
		shouldPanic := true
		det := &panicDetector{
			name: detName,
			saturationFn: func(ctx context.Context, _ []fwkdl.Endpoint) float64 {
				if shouldPanic && flowcontrol.SaturationStageFromContext(ctx) == flowcontrol.SaturationStageDecode {
					panic("decode boom")
				}
				return 0.1
			},
		}
		h := newTestHarness(t, time.Hour, withSaturationDetector(det))
		logs := &strings.Builder{}
		h.processor.logger = logutil.NewTestLoggerWithWriter(logs)
		h.processor.saturationDetector = det
		q := h.addQueue(key)
		require.NoError(t, q.Add(h.newTestItem("req-1", key, time.Minute)))

		pool := []fwkdl.Endpoint{
			fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{Labels: map[string]string{bylabel.RoleLabel: bylabel.RolePrefill}}, nil),
			fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{Labels: map[string]string{bylabel.RoleLabel: bylabel.RoleDecode}}, nil),
		}
		assert.Equal(t, dispatchStepBlocked, h.processor.dispatchStep(t.Context(), pool, h.clock.Now()))
		assert.Equal(t, dispatchStepBlocked, h.processor.dispatchStep(t.Context(), pool, h.clock.Now()))
		assert.True(t, h.processor.queued, "queued stays true so the dispatch timer stays active")
		assert.Equal(t, 1, q.Len(), "request must not be dispatched when detector panics")
		for _, ep := range h.processor.decodeEndpoints {
			assert.Nil(t, ep, "stage buffer must not retain endpoints after panic")
		}
		assert.Equal(t, 1, strings.Count(logs.String(), "Plugin panicked"), "logs once per consecutive panic episode")
		assert.Equal(t, map[string]float64{"SaturationDetector:sat/boom": 2}, gatherPluginPanics(t))

		shouldPanic = false
		assert.Equal(t, dispatchStepDispatched, h.processor.dispatchStep(t.Context(), pool, h.clock.Now()))
		shouldPanic = true
		assert.Equal(t, dispatchStepBlocked, h.processor.dispatchStep(t.Context(), pool, h.clock.Now()))
		assert.Equal(t, 2, strings.Count(logs.String(), "Plugin panicked"), "logs again after a healthy cycle")
	})

	t.Run("saturation_unpartitioned_panic_blocks_cycle", func(t *testing.T) {
		resetPanicMetrics(t)
		det := &panicDetector{
			name:         detName,
			saturationFn: func(context.Context, []fwkdl.Endpoint) float64 { panic("pool boom") },
		}
		h := newTestHarness(t, time.Hour, withSaturationDetector(det))
		h.processor.saturationDetector = det
		q := h.addQueue(key)
		require.NoError(t, q.Add(h.newTestItem("req-1", key, time.Minute)))

		assert.Equal(t, dispatchStepBlocked, h.processor.dispatchStep(t.Context(), nil, h.clock.Now()))
		assert.True(t, h.processor.queued, "queued stays true so the dispatch timer stays active")
		assert.True(t, h.processor.regime.Load().empty, "empty pool updates regime even when Saturation panics")
		assert.Equal(t, 1, q.Len())

		ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{}, nil)
		assert.Equal(t, dispatchStepBlocked, h.processor.dispatchStep(t.Context(), []fwkdl.Endpoint{ep}, h.clock.Now()))
		assert.False(t, h.processor.regime.Load().empty, "repopulated pool clears empty regime even when Saturation panics")
		assert.Equal(t, map[string]float64{"SaturationDetector:sat/boom": 2}, gatherPluginPanics(t))
	})

	t.Run("saturation_missing_required_stage_panic_marks_regime_empty", func(t *testing.T) {
		resetPanicMetrics(t)
		det := &panicDetector{
			name:           detName,
			requiredStages: []string{flowcontrol.SaturationStagePrefill, flowcontrol.SaturationStageDecode},
			saturationFn:   func(context.Context, []fwkdl.Endpoint) float64 { panic("prefill boom") },
		}
		h := newTestHarness(t, time.Hour, withSaturationDetector(det))
		h.processor.saturationDetector = det
		h.processor.requiredStages = det.requiredStages
		pool := []fwkdl.Endpoint{
			fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{Labels: map[string]string{bylabel.RoleLabel: bylabel.RolePrefill}}, nil),
		}

		assert.Equal(t, dispatchStepBlocked, h.processor.dispatchStep(t.Context(), pool, h.clock.Now()))
		assert.True(t, h.processor.regime.Load().empty, "missing required decode stage marks regime empty even when prefill panics")
		assert.Equal(t, map[string]float64{"SaturationDetector:sat/boom": 1}, gatherPluginPanics(t))
	})

	t.Run("endpoint_capacity_panic_preserves_previous_capacity", func(t *testing.T) {
		resetPanicMetrics(t)
		shouldPanic := false
		det := &panicDetector{
			name: detName,
			capacityFn: func([]fwkdl.Endpoint) (map[flowcontrol.CapacitySource]int64, map[flowcontrol.CapacitySource]int64) {
				if shouldPanic {
					panic("cap boom")
				}
				return map[flowcontrol.CapacitySource]int64{flowcontrol.CapacitySourceConfig: 42},
					map[flowcontrol.CapacitySource]int64{}
			},
		}
		h := newTestHarness(t, time.Hour, withSaturationDetector(det))
		logs := &strings.Builder{}
		h.processor.logger = logutil.NewTestLoggerWithWriter(logs)
		h.processor.saturationDetector = det
		dynReg := &dynamicCapacityRegistry{FlowRegistry: h.processor.registry}
		h.processor.registry = dynReg

		h.processor.recordPoolCapacity(nil)
		require.Equal(t, uint64(42), dynReg.total)

		shouldPanic = true
		h.processor.recordPoolCapacity(nil)
		h.processor.recordPoolCapacity(nil)
		assert.Equal(t, 1, dynReg.calls, "must not overwrite capacity after panic")
		assert.Equal(t, uint64(42), dynReg.total)
		assert.Equal(t, 1, strings.Count(logs.String(), "Plugin panicked"), "logs once until a healthy capacity call")

		shouldPanic = false
		h.processor.recordPoolCapacity(nil)
		assert.Equal(t, 2, dynReg.calls)

		shouldPanic = true
		h.processor.recordPoolCapacity(nil)
		assert.Equal(t, 2, strings.Count(logs.String(), "Plugin panicked"), "logs again after a healthy capacity call")
		assert.Equal(t, map[string]float64{"SaturationDetector:sat/boom": 3}, gatherPluginPanics(t))
	})

	t.Run("usage_limit_panic_blocks_cycle", func(t *testing.T) {
		resetPanicMetrics(t)
		h := newTestHarness(t, time.Hour)
		logs := &strings.Builder{}
		h.processor.logger = logutil.NewTestLoggerWithWriter(logs)
		ul := &panicUsageLimitPolicy{name: ulName, panicky: true}
		h.processor.usageLimitPolicy = ul
		q := h.addQueue(key)
		require.NoError(t, q.Add(h.newTestItem("req-1", key, time.Minute)))

		assert.Equal(t, dispatchStepBlocked, h.processor.dispatchStep(t.Context(), h.endpointCandidates.Candidates, h.clock.Now()))
		assert.Equal(t, dispatchStepBlocked, h.processor.dispatchStep(t.Context(), h.endpointCandidates.Candidates, h.clock.Now()))
		assert.Equal(t, 1, q.Len(), "must not fail open with pre-filled 1.0 ceilings")
		assert.Equal(t, 1, strings.Count(logs.String(), "Plugin panicked"), "logs once per consecutive panic episode")
		assert.Equal(t, map[string]float64{"UsageLimitPolicy:limit/boom": 2}, gatherPluginPanics(t))

		ul.panicky = false
		assert.Equal(t, dispatchStepDispatched, h.processor.dispatchStep(t.Context(), h.endpointCandidates.Candidates, h.clock.Now()))

		require.NoError(t, q.Add(h.newTestItem("req-2", key, time.Minute)))
		ul.panicky = true
		assert.Equal(t, dispatchStepBlocked, h.processor.dispatchStep(t.Context(), h.endpointCandidates.Candidates, h.clock.Now()))
		assert.Equal(t, 1, q.Len())
		assert.Equal(t, 2, strings.Count(logs.String(), "Plugin panicked"), "logs again after a healthy cycle")
		assert.Equal(t, map[string]float64{"UsageLimitPolicy:limit/boom": 3}, gatherPluginPanics(t))
	})

	t.Run("band_selection_rank_panic_blocks_cycle_and_record_panic_keeps_dispatch", func(t *testing.T) {
		resetPanicMetrics(t)
		h := newTestHarness(t, time.Hour)
		logs := &strings.Builder{}
		h.processor.logger = logutil.NewTestLoggerWithWriter(logs)
		bs := &panicBandSelectionPolicy{name: bsName, panicRank: true}
		h.processor.bandSelectionPolicy = bs
		q := h.addQueue(key)
		require.NoError(t, q.Add(h.newTestItem("req-1", key, time.Minute)))

		assert.Equal(t, dispatchStepBlocked, h.processor.dispatchStep(t.Context(), h.endpointCandidates.Candidates, h.clock.Now()))
		assert.Equal(t, dispatchStepBlocked, h.processor.dispatchStep(t.Context(), h.endpointCandidates.Candidates, h.clock.Now()))
		assert.Equal(t, 1, q.Len())
		assert.Equal(t, 1, strings.Count(logs.String(), "Plugin panicked"), "logs once per consecutive rank panic episode")

		bs.panicRank = false
		bs.panicRecord = true
		assert.Equal(t, dispatchStepDispatched, h.processor.dispatchStep(t.Context(), h.endpointCandidates.Candidates, h.clock.Now()))
		assert.True(t, bs.recordCalled)
		assert.Equal(t, 0, q.Len())
		assert.Equal(t, 2, strings.Count(logs.String(), "Plugin panicked"))

		require.NoError(t, q.Add(h.newTestItem("req-2", key, time.Minute)))
		assert.Equal(t, dispatchStepDispatched, h.processor.dispatchStep(t.Context(), h.endpointCandidates.Candidates, h.clock.Now()))
		assert.Equal(t, 2, strings.Count(logs.String(), "Plugin panicked"), "logs once until a healthy RecordDispatch call")

		bs.panicRecord = false
		require.NoError(t, q.Add(h.newTestItem("req-3", key, time.Minute)))
		assert.Equal(t, dispatchStepDispatched, h.processor.dispatchStep(t.Context(), h.endpointCandidates.Candidates, h.clock.Now()))

		bs.panicRecord = true
		require.NoError(t, q.Add(h.newTestItem("req-4", key, time.Minute)))
		assert.Equal(t, dispatchStepDispatched, h.processor.dispatchStep(t.Context(), h.endpointCandidates.Candidates, h.clock.Now()))
		assert.Equal(t, 3, strings.Count(logs.String(), "Plugin panicked"), "logs again after a healthy RecordDispatch call")

		require.NoError(t, q.Add(h.newTestItem("req-5", key, time.Minute)))
		bs.panicRank = true
		assert.Equal(t, dispatchStepBlocked, h.processor.dispatchStep(t.Context(), h.endpointCandidates.Candidates, h.clock.Now()))
		assert.Equal(t, 1, q.Len())
		assert.Equal(t, 4, strings.Count(logs.String(), "Plugin panicked"), "logs again after a healthy rank call")
		assert.Equal(t, map[string]float64{"BandSelectionPolicy:band/boom": 6}, gatherPluginPanics(t))
	})

	t.Run("fairness_and_global_strict_ordering_panic_skips_band_and_dispatches_lower_band", func(t *testing.T) {
		resetPanicMetrics(t)
		h := newTestHarness(t, time.Hour)
		logs := &strings.Builder{}
		h.processor.logger = logutil.NewTestLoggerWithWriter(logs)

		shouldPanic := true
		highA := flowcontrol.FlowKey{ID: "a", Priority: 10}
		highB := flowcontrol.FlowKey{ID: "b", Priority: 10}
		lowKey := flowcontrol.FlowKey{ID: "low", Priority: 0}
		panicOrdering := &fwkfcmocks.MockOrderingPolicy{
			TypedNameV: fwkplugin.TypedName{Type: "ord", Name: "boom"},
			LessFunc: func(flowcontrol.QueueItemAccessor, flowcontrol.QueueItemAccessor) bool {
				if shouldPanic {
					panic("less boom")
				}
				return true
			},
		}
		qa := h.addQueue(highA)
		qb := h.addQueue(highB)
		qa.OrderingPolicyFunc = func() flowcontrol.OrderingPolicy { return panicOrdering }
		qb.OrderingPolicyFunc = func() flowcontrol.OrderingPolicy { return panicOrdering }
		require.NoError(t, qa.Add(h.newTestItem("ha", highA, time.Minute)))
		require.NoError(t, qb.Add(h.newTestItem("hb", highB, time.Minute)))
		qLow := h.addQueue(lowKey)
		require.NoError(t, qLow.Add(h.newTestItem("l1", lowKey, time.Minute)))

		gsPlugin, err := globalstrict.GlobalStrictFairnessPolicyFactory(globalstrict.GlobalStrictFairnessPolicyType, nil, nil)
		require.NoError(t, err)
		gs := gsPlugin.(flowcontrol.FairnessPolicy)
		h.FairnessPolicyFunc = func(p int) (flowcontrol.FairnessPolicy, error) {
			if p == 10 {
				return gs, nil
			}
			return h.fairnessPolicy(p)
		}

		assert.Equal(t, dispatchStepDispatched, h.processor.dispatchStep(t.Context(), h.endpointCandidates.Candidates, h.clock.Now()))
		assert.Equal(t, 0, qLow.Len(), "healthy lower band still dispatches")
		assert.Equal(t, 1, qa.Len(), "panicking high band is skipped")
		assert.Equal(t, 1, qb.Len())

		assert.Equal(t, dispatchStepBlocked, h.processor.dispatchStep(t.Context(), h.endpointCandidates.Candidates, h.clock.Now()))
		assert.Equal(t, 1, strings.Count(logs.String(), "Plugin panicked"), "logs once per consecutive panic episode")
		assert.Zero(t, strings.Count(logs.String(), "Failed to select item"), "does not duplicate select error logs")
		assert.Equal(t, map[string]float64{"FairnessPolicy:" + gs.TypedName().Type + "/" + gs.TypedName().Name: 2}, gatherPluginPanics(t))

		shouldPanic = false
		assert.Equal(t, dispatchStepDispatched, h.processor.dispatchStep(t.Context(), h.endpointCandidates.Candidates, h.clock.Now()))
		require.NoError(t, qa.Add(h.newTestItem("ha2", highA, time.Minute)))
		require.NoError(t, qb.Add(h.newTestItem("hb2", highB, time.Minute)))
		shouldPanic = true
		assert.Equal(t, dispatchStepBlocked, h.processor.dispatchStep(t.Context(), h.endpointCandidates.Candidates, h.clock.Now()))
		assert.Equal(t, 2, strings.Count(logs.String(), "Plugin panicked"), "logs again after a healthy pick in the band")
		assert.Equal(t, map[string]float64{"FairnessPolicy:" + gs.TypedName().Type + "/" + gs.TypedName().Name: 3}, gatherPluginPanics(t))
	})

	t.Run("reserve_dispatch_panic_fails_item_and_release_panic_recovers", func(t *testing.T) {
		resetPanicMetrics(t)
		reserved := map[string]bool{}
		var released []string
		det := &panicDetector{
			name: detName,
			reserveFn: func(id string) bool {
				reserved[id] = true
				panic("reserve boom")
			},
			releaseFn: func(id string) bool {
				delete(reserved, id)
				released = append(released, id)
				return true
			},
		}
		h := newTestHarness(t, time.Hour, withSaturationDetector(det))
		h.processor.saturationDetector = det
		q := h.addQueue(key)
		item := h.newTestItem("req-1", key, time.Minute)
		require.NoError(t, q.Add(item))

		dispatched, err := h.processor.dispatchItem(item)
		require.NoError(t, err)
		assert.False(t, dispatched)
		assert.Equal(t, []string{"req-1"}, released, "releases any partial composite reservation")
		assert.Empty(t, reserved)
		assert.Equal(t, uint64(1), h.processor.dropCounts[types.QueueOutcomeEvictedOther].Load())
		require.NotNil(t, item.FinalState())
		assert.Equal(t, types.QueueOutcomeEvictedOther, item.FinalState().Outcome)
		assert.ErrorIs(t, item.FinalState().Err, types.ErrEvicted)
		assert.ErrorContains(t, item.FinalState().Err, "SaturationDetector plugin boom/sat panicked")
		assert.NotContains(t, item.FinalState().Err.Error(), "reserve boom")

		item2 := h.newTestItem("req-2", key, time.Minute)
		det.reserveFn = func(string) bool {
			// Simulate concurrent cancellation before FinalizeWithError(nil).
			item2.FinalizeWithError(types.ErrContextCancelled)
			return true
		}
		det.releaseFn = func(string) bool { panic("release boom") }
		require.NoError(t, q.Add(item2))
		dispatched, err = h.processor.dispatchItem(item2)
		require.NoError(t, err)
		assert.False(t, dispatched)
		assert.Equal(t, map[string]float64{"SaturationDetector:sat/boom": 2}, gatherPluginPanics(t))
	})
}
