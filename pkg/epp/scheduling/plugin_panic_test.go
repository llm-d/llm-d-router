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

package scheduling

import (
	"context"
	"testing"

	"github.com/google/uuid"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/decisionhistory"
)

// TestSchedulePluginPanicFailsTheCycle covers a plugin that panics in each
// scheduling hook: the cycle fails with an internal error that names the
// plugin, the panic is counted, and the next cycle runs normally.
func TestSchedulePluginPanicFailsTheCycle(t *testing.T) {
	tests := []struct{ name, extensionPoint string }{
		{"filter", fwksched.FilterExtensionPoint},
		{"scorer", fwksched.ScorerExtensionPoint},
		{"picker", fwksched.PickerExtensionPoint},
		{"profile_picker", fwksched.ProfilePickerExtensionPoint},
		{"process_profiles_results", fwksched.ProcessProfilesResultsExtensionPoint},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			extensionPoint := tt.extensionPoint
			resetSchedulerMetrics(t)
			plugin := &panicPlugin{panicIn: extensionPoint}
			profile := NewSchedulerProfile().WithFilters(plugin).WithScorers(NewWeightedScorer(plugin, 1)).WithPicker(plugin)
			scheduler := NewSchedulerWithConfig(NewSchedulerConfig(&panicProfileHandler{plugin: plugin},
				map[string]fwksched.SchedulerProfile{"default": profile}))
			req := &fwksched.InferenceRequest{RequestID: uuid.NewString(), TargetModel: "any-model"}

			plugin.armed = true
			result, err := scheduler.Schedule(t.Context(), req, newMetricsTestEndpoints("pod1"))
			assert.Nil(t, result)
			var e errcommon.Error
			require.ErrorAs(t, err, &e)
			assert.Equal(t, errcommon.Internal, e.Code)
			assert.Equal(t, extensionPoint+" plugin boom/panic panicked", e.Msg)
			assert.Equal(t, map[string]float64{"extension_point=" + extensionPoint + ",plugin_name=boom,plugin_type=panic": 1},
				counterSeries(t, "llm_d_epp_plugin_panics_total"))
			assert.Equal(t, map[string]float64{"reason=plugin_panic": 1}, counterSeries(t, failuresMetric))

			plugin.armed = false
			result, err = scheduler.Schedule(t.Context(), req, newMetricsTestEndpoints("pod1"))
			require.NoError(t, err, "the scheduler keeps serving after a recovered panic")
			assert.Equal(t, "pod1", result.ProfileResults["default"].TargetEndpoints[0].GetMetadata().ID.Name)
		})
	}
}

// panicPlugin keeps, scores and picks every endpoint, and panics in the hook
// named by panicIn while armed.
type panicPlugin struct {
	panicIn string
	armed   bool
}

func (p *panicPlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "panic", Name: "boom"}
}

func (p *panicPlugin) hook(extensionPoint string) {
	if p.armed && p.panicIn == extensionPoint {
		panic("boom")
	}
}

func (p *panicPlugin) Category() fwksched.ScorerCategory { return fwksched.Distribution }

func (p *panicPlugin) Filter(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	p.hook(fwksched.FilterExtensionPoint)
	return endpoints
}

func (p *panicPlugin) Score(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	p.hook(fwksched.ScorerExtensionPoint)
	scores := make(map[fwksched.Endpoint]float64, len(endpoints))
	for _, endpoint := range endpoints {
		scores[endpoint] = 1
	}
	return scores
}

func (p *panicPlugin) Pick(_ context.Context, scored []*fwksched.ScoredEndpoint) *fwksched.ProfileRunResult {
	p.hook(fwksched.PickerExtensionPoint)
	return &fwksched.ProfileRunResult{TargetEndpoints: []fwksched.Endpoint{scored[0].Endpoint}}
}

// panicProfileHandler runs every profile once with "default" as the primary
// profile, and panics as its plugin does.
type panicProfileHandler struct {
	plugin *panicPlugin
}

func (h *panicProfileHandler) TypedName() fwkplugin.TypedName { return h.plugin.TypedName() }

func (h *panicProfileHandler) Pick(_ context.Context, _ *fwksched.InferenceRequest, profiles map[string]fwksched.SchedulerProfile,
	profileResults map[string]*fwksched.ProfileRunResult) map[string]fwksched.SchedulerProfile {
	h.plugin.hook(fwksched.ProfilePickerExtensionPoint)
	if len(profileResults) > 0 {
		return nil
	}
	return profiles
}

func (h *panicProfileHandler) ProcessResults(_ context.Context, _ *fwksched.InferenceRequest,
	profileResults map[string]*fwksched.ProfileRunResult) (*fwksched.SchedulingResult, error) {
	h.plugin.hook(fwksched.ProcessProfilesResultsExtensionPoint)
	return &fwksched.SchedulingResult{ProfileResults: profileResults, PrimaryProfileName: "default"}, nil
}

func TestScheduleNonPluginPanicRecordsFailure(t *testing.T) {
	resetSchedulerMetrics(t)
	recorder := decisionhistory.NewRecorder(4, 1)
	scheduler := NewSchedulerWithConfig(NewSchedulerConfig(
		&panicProfileHandler{plugin: &panicPlugin{}},
		map[string]fwksched.SchedulerProfile{"default": panicProfile{}},
	)).WithDecisionRecorder(recorder)
	req := &fwksched.InferenceRequest{RequestID: uuid.NewString(), TargetModel: "any-model"}

	require.PanicsWithValue(t, "unexpected boom", func() {
		_, _ = scheduler.Schedule(t.Context(), req, newMetricsTestEndpoints("pod1"))
	})
	assert.Equal(t,
		map[string]float64{"endpoint_name=,namespace=,port=,status=failure,target_model_name=any-model": 1},
		counterSeries(t, attemptsMetric))
	assert.Equal(t, map[string]float64{"reason=internal_panic": 1}, counterSeries(t, failuresMetric))
	assert.Empty(t, counterSeries(t, "llm_d_epp_plugin_panics_total"))
	decisions := recorder.Snapshot()
	require.Len(t, decisions, 1)
	assert.Empty(t, decisions[0].TargetEndpoint)
	assert.Equal(t, "internal_panic", decisions[0].FailureReason)
}

type panicProfile struct{}

func (panicProfile) Run(context.Context, *fwksched.InferenceRequest, []fwksched.Endpoint) (*fwksched.ProfileRunResult, error) {
	panic("unexpected boom")
}
