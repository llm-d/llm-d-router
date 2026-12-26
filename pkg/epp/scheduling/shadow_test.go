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
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/go-logr/logr"
	"github.com/google/uuid"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel/trace"
	"go.uber.org/zap/zapcore"
	"sigs.k8s.io/controller-runtime/pkg/log"
	"sigs.k8s.io/controller-runtime/pkg/log/zap"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker/maxscore"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/single"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/decisionhistory"
)

type shadowCloneableStr string

func (s shadowCloneableStr) Clone() fwkdl.Cloneable { return s }

// recordingProfileHandler records the profile names visible to Pick and
// ProcessResults and delegates to a primary profile.
type recordingProfileHandler struct {
	primary      string
	pickKeys     []string
	processKeys  []string
	selectTarget string
}

func (h *recordingProfileHandler) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "recording-handler", Name: "recording-handler"}
}

func (h *recordingProfileHandler) Pick(_ context.Context, _ *fwksched.InferenceRequest,
	profiles map[string]fwksched.SchedulerProfile,
	results map[string]*fwksched.ProfileRunResult,
) map[string]fwksched.SchedulerProfile {
	if len(results) > 0 {
		return nil
	}
	for name := range profiles {
		h.pickKeys = append(h.pickKeys, name)
	}
	target := h.selectTarget
	if target == "" {
		target = h.primary
	}
	if p, ok := profiles[target]; ok {
		return map[string]fwksched.SchedulerProfile{target: p}
	}
	return nil
}

func (h *recordingProfileHandler) ProcessResults(_ context.Context, _ *fwksched.InferenceRequest,
	results map[string]*fwksched.ProfileRunResult,
) (*fwksched.SchedulingResult, error) {
	for name := range results {
		h.processKeys = append(h.processKeys, name)
	}
	return &fwksched.SchedulingResult{
		ProfileResults:     results,
		PrimaryProfileName: h.primary,
	}, nil
}

// mutatingShadowPlugin declares Produces() and Consumes() keys, reads the
// consumed key, and attempts to overwrite the produced key on both request and
// endpoints during Filter and Score.
type mutatingShadowPlugin struct {
	typedName   fwkplugin.TypedName
	consumedKey fwkplugin.DataKey
	producedKey fwkplugin.DataKey
	sawReqAttr  bool
	sawEPAttr   bool
	filterCalls atomic.Int64
	scoreCalls  atomic.Int64
}

func (p *mutatingShadowPlugin) TypedName() fwkplugin.TypedName { return p.typedName }
func (p *mutatingShadowPlugin) Category() fwksched.ScorerCategory {
	return fwksched.Balance
}

func (p *mutatingShadowPlugin) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{p.producedKey: nil}
}

func (p *mutatingShadowPlugin) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{
		Optional: map[fwkplugin.DataKey]any{p.consumedKey: nil},
	}
}

func (p *mutatingShadowPlugin) Filter(_ context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	p.filterCalls.Add(1)
	if v, ok := request.GetAttribute(p.consumedKey); ok && v == "primary-consumed" {
		p.sawReqAttr = true
	}
	request.PutAttribute(p.producedKey, "mutated-by-shadow-filter")
	for _, ep := range endpoints {
		if v, ok := ep.Get(p.consumedKey); ok && v == shadowCloneableStr("ep-consumed") {
			p.sawEPAttr = true
		}
		ep.Put(p.producedKey, shadowCloneableStr("mutated-by-shadow-filter"))
	}
	return endpoints
}

func (p *mutatingShadowPlugin) Score(_ context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	p.scoreCalls.Add(1)
	request.PutAttribute(p.producedKey, "mutated-by-shadow-scorer")
	scores := make(map[fwksched.Endpoint]float64, len(endpoints))
	for _, ep := range endpoints {
		ep.Put(p.producedKey, shadowCloneableStr("mutated-by-shadow-scorer"))
		scores[ep] = 0.5
	}
	return scores
}

type fixedScorePlugin struct {
	typedName fwkplugin.TypedName
	byName    map[string]float64
	calls     atomic.Int64
}

func (p *fixedScorePlugin) TypedName() fwkplugin.TypedName    { return p.typedName }
func (p *fixedScorePlugin) Category() fwksched.ScorerCategory { return fwksched.Balance }
func (p *fixedScorePlugin) Score(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	p.calls.Add(1)
	scores := make(map[fwksched.Endpoint]float64, len(endpoints))
	for _, ep := range endpoints {
		scores[ep] = p.byName[ep.GetMetadata().ID.Name]
	}
	return scores
}

func TestScheduleShadowProfilesProductionInvariance(t *testing.T) {
	primaryScorer := &fixedScorePlugin{
		typedName: fwkplugin.TypedName{Type: "fixed", Name: "primary-scorer"},
		byName:    map[string]float64{"pod1": 0.9, "pod2": 0.1},
	}
	divergentScorer := &fixedScorePlugin{
		typedName: fwkplugin.TypedName{Type: "fixed", Name: "shadow-divergent-scorer"},
		byName:    map[string]float64{"pod1": 0.1, "pod2": 0.9},
	}
	drainingFilter := keepFilter("shadow-drain")

	primaryProfile := NewSchedulerProfile().
		WithName("default").
		WithScorers(NewWeightedScorer(primaryScorer, 1)).
		WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))
	divergentShadow := NewSchedulerProfile().
		WithName("candidate-diverge").
		WithScorers(NewWeightedScorer(divergentScorer, 1)).
		WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))
	drainingShadow := NewSchedulerProfile().
		WithName("candidate-drain").
		WithFilters(drainingFilter).
		WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))

	handler := &recordingProfileHandler{primary: "default"}
	cfg := NewSchedulerConfig(handler, map[string]fwksched.SchedulerProfile{"default": primaryProfile}).
		WithShadowProfiles(
			ShadowProfile{Name: "candidate-diverge", TargetProfile: "default", SampleRate: 1.0, Profile: divergentShadow},
			ShadowProfile{Name: "candidate-drain", TargetProfile: "default", SampleRate: 1.0, Profile: drainingShadow},
		)
	scheduler := NewSchedulerWithConfig(cfg)

	req := &fwksched.InferenceRequest{RequestID: uuid.NewString(), TargetModel: "m1"}
	result, err := scheduler.Schedule(logutil.NewTestLoggerIntoContext(t.Context()), req, newMetricsTestEndpoints("pod1", "pod2"))
	require.NoError(t, err)
	require.NotNil(t, result)
	assert.Equal(t, "default", result.PrimaryProfileName)
	assert.Equal(t, "pod1", result.PrimaryEndpoint().GetMetadata().ID.Name)
	assert.Equal(t, []string{"default"}, handler.pickKeys)
	assert.Equal(t, []string{"default"}, handler.processKeys)
	assert.NotContains(t, result.ProfileResults, "candidate-diverge")
	assert.NotContains(t, result.ProfileResults, "candidate-drain")
	assert.Equal(t, int64(1), divergentScorer.calls.Load())
	assert.Equal(t, 1, drainingFilter.FilterCallCount)
}

func TestScheduleShadowProfilesTriggering(t *testing.T) {
	tests := []struct {
		name          string
		shadowName    string
		sampleRate    float64
		headerTrigger string
		headers       map[string]string
		wantShadowRun bool
	}{
		{
			name:          "disabled_zero_sample_rate_no_header",
			shadowName:    "cand",
			sampleRate:    0,
			wantShadowRun: false,
		},
		{
			name:          "sample_rate_one_always_runs",
			shadowName:    "cand",
			sampleRate:    1.0,
			wantShadowRun: true,
		},
		{
			name:          "header_trigger_matches_case_insensitive_name",
			shadowName:    "cand",
			sampleRate:    0,
			headerTrigger: "X-EPP-Shadow-Profile",
			headers:       map[string]string{"x-epp-shadow-profile": "  cand  "},
			wantShadowRun: true,
		},
		{
			name:          "header_trigger_different_value_skips",
			shadowName:    "cand",
			sampleRate:    0,
			headerTrigger: "x-epp-shadow-profile",
			headers:       map[string]string{"x-epp-shadow-profile": "other"},
			wantShadowRun: false,
		},
		{
			name:          "empty_shadow_name_does_not_match_absent_header",
			shadowName:    "",
			sampleRate:    0,
			headerTrigger: "x-epp-shadow-profile",
			wantShadowRun: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			shadowScorer := &fixedScorePlugin{
				typedName: fwkplugin.TypedName{Type: "fixed", Name: "shadow-" + tc.name},
				byName:    map[string]float64{"pod1": 1.0},
			}
			shadowProfile := NewSchedulerProfile().
				WithName(tc.shadowName).
				WithScorers(NewWeightedScorer(shadowScorer, 1)).
				WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))

			primaryProfile := NewSchedulerProfile().
				WithName("default").
				WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))

			cfg := NewSchedulerConfig(
				single.NewSingleProfileHandler(),
				map[string]fwksched.SchedulerProfile{"default": primaryProfile},
			).WithShadowProfiles(ShadowProfile{
				Name:          tc.shadowName,
				TargetProfile: "default",
				SampleRate:    tc.sampleRate,
				HeaderTrigger: tc.headerTrigger,
				Profile:       shadowProfile,
			})
			scheduler := NewSchedulerWithConfig(cfg)

			req := &fwksched.InferenceRequest{
				RequestID:   uuid.NewString(),
				TargetModel: "m1",
				Headers:     tc.headers,
			}
			_, err := scheduler.Schedule(logutil.NewTestLoggerIntoContext(t.Context()), req, newMetricsTestEndpoints("pod1"))
			require.NoError(t, err)

			wantCalls := int64(0)
			if tc.wantShadowRun {
				wantCalls = 1
			}
			assert.Equal(t, wantCalls, shadowScorer.calls.Load())
		})
	}
}

func TestScheduleShadowProfilesTargetNotPickedSkips(t *testing.T) {
	shadowScorer := &fixedScorePlugin{
		typedName: fwkplugin.TypedName{Type: "fixed", Name: "shadow-unpicked"},
		byName:    map[string]float64{"pod1": 1.0},
	}
	shadowProfile := NewSchedulerProfile().
		WithName("cand").
		WithScorers(NewWeightedScorer(shadowScorer, 1)).
		WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))

	handler := &recordingProfileHandler{primary: "decode", selectTarget: "decode"}
	profiles := map[string]fwksched.SchedulerProfile{
		"decode":  NewSchedulerProfile().WithName("decode").WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints)),
		"prefill": NewSchedulerProfile().WithName("prefill").WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints)),
	}
	cfg := NewSchedulerConfig(handler, profiles).WithShadowProfiles(ShadowProfile{
		Name:          "cand",
		TargetProfile: "prefill",
		SampleRate:    1.0,
		Profile:       shadowProfile,
	})
	scheduler := NewSchedulerWithConfig(cfg)

	req := &fwksched.InferenceRequest{RequestID: uuid.NewString(), TargetModel: "m1"}
	_, err := scheduler.Schedule(logutil.NewTestLoggerIntoContext(t.Context()), req, newMetricsTestEndpoints("pod1"))
	require.NoError(t, err)
	assert.Equal(t, int64(0), shadowScorer.calls.Load())
}

func TestScheduleShadowProfilesTargetDrainedStillRuns(t *testing.T) {
	shadowScorer := &fixedScorePlugin{
		typedName: fwkplugin.TypedName{Type: "fixed", Name: "shadow-drained"},
		byName:    map[string]float64{"pod1": 1.0},
	}
	shadowProfile := NewSchedulerProfile().
		WithName("cand").
		WithScorers(NewWeightedScorer(shadowScorer, 1)).
		WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))

	primaryProfile := NewSchedulerProfile().
		WithName("default").
		WithFilters(keepFilter("drain")).
		WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))

	cfg := NewSchedulerConfig(
		single.NewSingleProfileHandler(),
		map[string]fwksched.SchedulerProfile{"default": primaryProfile},
	).WithShadowProfiles(ShadowProfile{
		Name:          "cand",
		TargetProfile: "default",
		SampleRate:    1.0,
		Profile:       shadowProfile,
	})
	scheduler := NewSchedulerWithConfig(cfg)

	req := &fwksched.InferenceRequest{RequestID: uuid.NewString(), TargetModel: "m1"}
	_, err := scheduler.Schedule(logutil.NewTestLoggerIntoContext(t.Context()), req, newMetricsTestEndpoints("pod1"))
	require.Error(t, err)
	assert.Equal(t, int64(1), shadowScorer.calls.Load())
}

func TestScheduleShadowProfilesReadOnlyIsolation(t *testing.T) {
	consumedKey := fwkplugin.NewDataKey("consumed", "shadow-isolation-test")
	producedKey := fwkplugin.NewDataKey("produced", "shadow-isolation-test")
	shadowPlugin := &mutatingShadowPlugin{
		typedName:   fwkplugin.TypedName{Type: "mutating-shadow", Name: "mutating-shadow"},
		consumedKey: consumedKey,
		producedKey: producedKey,
	}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{shadowPlugin})

	primaryProfile := NewSchedulerProfile().
		WithName("default").
		WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))
	shadowProfile := NewSchedulerProfile().
		WithName("cand").
		WithFilters(shadowPlugin).
		WithScorers(NewWeightedScorer(shadowPlugin, 1)).
		WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))

	cfg := NewSchedulerConfig(
		single.NewSingleProfileHandler(),
		map[string]fwksched.SchedulerProfile{"default": primaryProfile},
	).WithShadowProfiles(ShadowProfile{
		Name:          "cand",
		TargetProfile: "default",
		SampleRate:    1.0,
		Profile:       shadowProfile,
	})
	scheduler := NewSchedulerWithConfig(cfg)

	req := &fwksched.InferenceRequest{RequestID: uuid.NewString(), TargetModel: "m1"}
	req.PutAttribute(consumedKey, "primary-consumed")
	req.PutAttribute(producedKey, "primary-value")

	ep := newMetricsTestEndpoints("pod1")[0]
	ep.Put(consumedKey, shadowCloneableStr("ep-consumed"))
	ep.Put(producedKey, shadowCloneableStr("ep-primary-value"))

	_, err := scheduler.Schedule(logutil.NewTestLoggerIntoContext(t.Context()), req, []fwksched.Endpoint{ep})
	require.NoError(t, err)

	assert.Equal(t, int64(1), shadowPlugin.filterCalls.Load())
	assert.Equal(t, int64(1), shadowPlugin.scoreCalls.Load())
	assert.True(t, shadowPlugin.sawReqAttr, "shadow plugin must read declared request attributes")
	assert.True(t, shadowPlugin.sawEPAttr, "shadow plugin must read declared endpoint attributes")

	reqVal, ok := req.GetAttribute(producedKey)
	assert.True(t, ok)
	assert.Equal(t, "primary-value", reqVal, "shadow plugin must not mutate request attributes")

	epVal, ok := ep.Get(producedKey)
	assert.True(t, ok)
	assert.Equal(t, shadowCloneableStr("ep-primary-value"), epVal, "shadow plugin must not mutate endpoint attributes")
}

func TestScheduleShadowProfilesNoPrimaryMetricOrTracePollution(t *testing.T) {
	resetSchedulerMetrics(t)
	recorder := setupSpanRecorder(t)

	primaryFilter := keepFilter("primary-filter", "pod1", "pod2")
	shadowFilter := keepFilter("shadow-filter", "pod1")
	shadowScorer := &fixedScorePlugin{
		typedName: fwkplugin.TypedName{Type: "shadow-scorer-type", Name: "shadow-scorer"},
		byName:    map[string]float64{"pod1": 0.9},
	}

	primaryProfile := NewSchedulerProfile().
		WithName("default").
		WithFilters(primaryFilter).
		WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))
	shadowProfile := NewSchedulerProfile().
		WithName("candidate-shadow").
		WithFilters(shadowFilter).
		WithScorers(NewWeightedScorer(shadowScorer, 1)).
		WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))

	cfg := NewSchedulerConfig(
		single.NewSingleProfileHandler(),
		map[string]fwksched.SchedulerProfile{"default": primaryProfile},
	).WithShadowProfiles(ShadowProfile{
		Name:          "candidate-shadow",
		TargetProfile: "default",
		SampleRate:    1.0,
		Profile:       shadowProfile,
	})
	history := decisionhistory.NewRecorder(4, 5)
	scheduler := NewSchedulerWithConfig(cfg).WithDecisionRecorder(history)

	req := &fwksched.InferenceRequest{RequestID: uuid.NewString(), TargetModel: "m1"}
	_, err := scheduler.Schedule(logutil.NewTestLoggerIntoContext(t.Context()), req, newMetricsTestEndpoints("pod1", "pod2", "pod3"))
	require.NoError(t, err)
	assert.Equal(t, 1, shadowFilter.FilterCallCount)
	assert.Equal(t, int64(1), shadowScorer.calls.Load())

	// Recent decision history records only the primary profile run.
	decisions := history.Snapshot()
	require.Len(t, decisions, 1)
	require.Len(t, decisions[0].Profiles, 1)
	assert.Equal(t, "default", decisions[0].Profiles[0].Profile)
	require.Len(t, decisions[0].Profiles[0].Filters, 1)
	assert.Equal(t, "primary-filter", decisions[0].Profiles[0].Filters[0].Name)
	assert.Empty(t, decisions[0].Profiles[0].Scorers)

	// Only primary filter eliminations are counted.
	assert.Equal(t, map[string]float64{
		"plugin_name=primary-filter,plugin_type=keep,profile=default": 1,
	}, counterSeries(t, filterEliminatedMetric))
	assert.Empty(t, counterSeries(t, failuresMetric))

	// Only primary plugin durations are recorded (shadow filter, scorer, and picker are excluded).
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	foundPluginDuration := false
	var pickerSamples uint64
	for _, family := range families {
		if family.GetName() != "llm_d_epp_plugin_duration_seconds" {
			continue
		}
		foundPluginDuration = true
		for _, m := range family.GetMetric() {
			var pluginName string
			for _, label := range m.GetLabel() {
				if label.GetName() == "plugin_name" {
					pluginName = label.GetValue()
				}
			}
			assert.NotEqual(t, "shadow-filter", pluginName)
			assert.NotEqual(t, "shadow-scorer", pluginName)
			if pluginName == maxscore.MaxScorePickerType {
				pickerSamples += m.GetHistogram().GetSampleCount()
			}
		}
	}
	require.True(t, foundPluginDuration, "expected llm_d_epp_plugin_duration_seconds metric family to be present")
	assert.Equal(t, uint64(1), pickerSamples, "shadow picker must not increment primary plugin_duration_seconds")

	// Shadow execution must not emit primary trace spans.
	ended := recorder.Ended()
	assert.Len(t, findSpans(ended, semconv.LLMDEPPSpanRunSchedulerProfile), 1)
	assert.Len(t, findSpans(ended, semconv.LLMDEPPSpanFilterEndpoints), 1)
	assert.Len(t, findSpans(ended, semconv.LLMDEPPSpanScoring), 1)
	assert.Len(t, findSpans(ended, semconv.LLMDEPPSpanPickEndpoints), 1)
	for _, span := range ended {
		assert.False(t, strings.Contains(span.Name(), "shadow-scorer-type"), "unexpected shadow scorer span %q", span.Name())
		for _, kv := range span.Attributes() {
			assert.NotEqual(t, "candidate-shadow", kv.Value.AsString())
		}
	}

	// Verify runScorer also suppresses primary metrics when tracing is active and recordMetrics is false.
	scopeBuf := datalayer.NewReadOnlyScopeBuffer()
	tracedShadowScorer := &fixedScorePlugin{
		typedName: fwkplugin.TypedName{Type: "traced-shadow-scorer-type", Name: "traced-shadow-scorer"},
		byName:    map[string]float64{"pod1": 0.5},
	}
	runScorer(t.Context(), logr.Discard(), tracing.Tracer(TracerScope), true, &scopeBuf, false,
		NewWeightedScorer(tracedShadowScorer, 1), req, newMetricsTestEndpoints("pod1"))
	families, err = ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	for _, family := range families {
		if family.GetName() != "llm_d_epp_plugin_duration_seconds" {
			continue
		}
		for _, m := range family.GetMetric() {
			for _, label := range m.GetLabel() {
				assert.NotEqual(t, "traced-shadow-scorer", label.GetValue())
			}
		}
	}
}

func TestCompareShadowResult(t *testing.T) {
	t.Parallel()

	eps := newMetricsTestEndpoints("pod1", "pod2")
	pod1, pod2 := eps[0], eps[1]
	var typedNilScored *fwksched.ScoredEndpoint

	tests := []struct {
		name          string
		target        *fwksched.ProfileRunResult
		shadow        *fwksched.ProfileRunResult
		wantOutcome   shadowOutcome
		wantMargin    float64
		wantHasMargin bool
	}{
		{
			name: "agree_top1_unwraps_distinct_scored_endpoint_wrappers",
			target: &fwksched.ProfileRunResult{
				TargetEndpoints: []fwksched.Endpoint{&fwksched.ScoredEndpoint{Endpoint: pod1, Score: 1.0}},
			},
			shadow: &fwksched.ProfileRunResult{
				TargetEndpoints: []fwksched.Endpoint{&fwksched.ScoredEndpoint{Endpoint: pod1, Score: 0.7}},
			},
			wantOutcome: shadowOutcomeAgreeTop1,
		},
		{
			name: "diverge_top1_with_score_margin",
			target: &fwksched.ProfileRunResult{
				TargetEndpoints: []fwksched.Endpoint{&fwksched.ScoredEndpoint{Endpoint: pod1, Score: 0.9}},
			},
			shadow: &fwksched.ProfileRunResult{
				TargetEndpoints: []fwksched.Endpoint{&fwksched.ScoredEndpoint{Endpoint: pod2, Score: 0.85}},
				ScoredCandidates: []fwksched.ScoredEndpoint{
					{Endpoint: pod1, Score: 0.35},
					{Endpoint: pod2, Score: 0.85},
				},
			},
			wantOutcome:   shadowOutcomeDivergeTop1,
			wantMargin:    0.5,
			wantHasMargin: true,
		},
		{
			name: "diverge_top1_primary_filtered_by_shadow_has_no_margin",
			target: &fwksched.ProfileRunResult{
				TargetEndpoints: []fwksched.Endpoint{&fwksched.ScoredEndpoint{Endpoint: pod1, Score: 0.9}},
			},
			shadow: &fwksched.ProfileRunResult{
				TargetEndpoints:  []fwksched.Endpoint{&fwksched.ScoredEndpoint{Endpoint: pod2, Score: 0.85}},
				ScoredCandidates: []fwksched.ScoredEndpoint{{Endpoint: pod2, Score: 0.85}},
			},
			wantOutcome:   shadowOutcomeDivergeTop1,
			wantHasMargin: false,
		},
		{
			name: "shadow_all_filtered",
			target: &fwksched.ProfileRunResult{
				TargetEndpoints: []fwksched.Endpoint{pod1},
			},
			shadow:      nil,
			wantOutcome: shadowOutcomeShadowAllFiltered,
		},
		{
			name:   "target_all_filtered",
			target: nil,
			shadow: &fwksched.ProfileRunResult{
				TargetEndpoints: []fwksched.Endpoint{pod2},
			},
			wantOutcome: shadowOutcomeTargetAllFiltered,
		},
		{
			name:        "both_all_filtered",
			target:      nil,
			shadow:      nil,
			wantOutcome: shadowOutcomeBothAllFiltered,
		},
		{
			name: "typed_nil_scored_endpoint_treated_as_nil",
			target: &fwksched.ProfileRunResult{
				TargetEndpoints: []fwksched.Endpoint{typedNilScored},
			},
			shadow: &fwksched.ProfileRunResult{
				TargetEndpoints: []fwksched.Endpoint{pod2},
			},
			wantOutcome: shadowOutcomeTargetAllFiltered,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			outcome, margin, hasMargin := compareShadowResult(tc.target, tc.shadow)
			assert.Equal(t, tc.wantOutcome, outcome)
			assert.Equal(t, tc.wantHasMargin, hasMargin)
			if tc.wantHasMargin {
				assert.InDelta(t, tc.wantMargin, margin, 1e-9)
			}
		})
	}
}

func TestScheduleShadowProfilesConcurrentRace(t *testing.T) {
	primaryScorer := &fixedScorePlugin{
		typedName: fwkplugin.TypedName{Type: "fixed", Name: "race-primary"},
		byName:    map[string]float64{"pod1": 0.9, "pod2": 0.2},
	}
	sampledScorer := &fixedScorePlugin{
		typedName: fwkplugin.TypedName{Type: "fixed", Name: "race-sampled"},
		byName:    map[string]float64{"pod1": 0.2, "pod2": 0.9},
	}
	alwaysScorer := &fixedScorePlugin{
		typedName: fwkplugin.TypedName{Type: "fixed", Name: "race-always"},
		byName:    map[string]float64{"pod1": 0.4, "pod2": 0.8},
	}

	primaryProfile := NewSchedulerProfile().
		WithName("default").
		WithScorers(NewWeightedScorer(primaryScorer, 1)).
		WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))
	sampledShadow := NewSchedulerProfile().
		WithName("sampled").
		WithScorers(NewWeightedScorer(sampledScorer, 1)).
		WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))
	alwaysShadow := NewSchedulerProfile().
		WithName("always").
		WithScorers(NewWeightedScorer(alwaysScorer, 1)).
		WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))

	cfg := NewSchedulerConfig(
		single.NewSingleProfileHandler(),
		map[string]fwksched.SchedulerProfile{"default": primaryProfile},
	).WithShadowProfiles(
		ShadowProfile{Name: "sampled", TargetProfile: "default", SampleRate: 0.5, Profile: sampledShadow},
		ShadowProfile{Name: "always", TargetProfile: "default", SampleRate: 1.0, Profile: alwaysShadow},
	)
	scheduler := NewSchedulerWithConfig(cfg)

	const goroutines = 8
	const perGoroutine = 50
	verboseCtx := logutil.NewTestLoggerIntoContext(t.Context())
	var wg sync.WaitGroup
	for range goroutines {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range perGoroutine {
				req := &fwksched.InferenceRequest{RequestID: uuid.NewString(), TargetModel: "m1"}
				res, err := scheduler.Schedule(verboseCtx, req, newMetricsTestEndpoints("pod1", "pod2"))
				if err != nil || res == nil || res.PrimaryEndpoint().GetMetadata().ID.Name != "pod1" {
					t.Errorf("unexpected schedule result: res=%v err=%v", res, err)
					return
				}
			}
		}()
	}
	wg.Wait()

	assert.Equal(t, int64(goroutines*perGoroutine), alwaysScorer.calls.Load())
	assert.Greater(t, sampledScorer.calls.Load(), int64(0))
	assert.Less(t, sampledScorer.calls.Load(), int64(goroutines*perGoroutine))
}

func TestScheduleShadowProfilesSkippedWhenVerboseDisabled(t *testing.T) {
	shadowScorer := &fixedScorePlugin{
		typedName: fwkplugin.TypedName{Type: "fixed", Name: "shadow-verbose-gate"},
		byName:    map[string]float64{"pod1": 1.0},
	}
	primaryProfile := NewSchedulerProfile().
		WithName("default").
		WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))
	shadowProfile := NewSchedulerProfile().
		WithName("cand").
		WithScorers(NewWeightedScorer(shadowScorer, 1)).
		WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))

	cfg := NewSchedulerConfig(
		single.NewSingleProfileHandler(),
		map[string]fwksched.SchedulerProfile{"default": primaryProfile},
	).WithShadowProfiles(ShadowProfile{
		Name:          "cand",
		TargetProfile: "default",
		SampleRate:    1.0,
		HeaderTrigger: "x-epp-shadow-profile",
		Profile:       shadowProfile,
	})
	scheduler := NewSchedulerWithConfig(cfg)

	defaultLevelLogger := zap.New(zap.Level(zapcore.Level(-1 * logutil.DEFAULT)))
	tests := []struct {
		name      string
		ctx       context.Context
		wantCalls int64
	}{
		{
			name:      "discard_logger_skips_shadow",
			ctx:       log.IntoContext(t.Context(), logr.Discard()),
			wantCalls: 0,
		},
		{
			name:      "default_verbosity_skips_shadow",
			ctx:       log.IntoContext(t.Context(), defaultLevelLogger),
			wantCalls: 0,
		},
		{
			name:      "verbose_verbosity_runs_shadow",
			ctx:       logutil.NewTestLoggerIntoContext(t.Context()),
			wantCalls: 1,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			before := shadowScorer.calls.Load()
			req := &fwksched.InferenceRequest{
				RequestID:   uuid.NewString(),
				TargetModel: "m1",
				Headers:     map[string]string{"x-epp-shadow-profile": "cand"},
			}
			_, err := scheduler.Schedule(tc.ctx, req, newMetricsTestEndpoints("pod1"))
			require.NoError(t, err)
			assert.Equal(t, tc.wantCalls, shadowScorer.calls.Load()-before)
		})
	}
}

type tracingShadowPlugin struct {
	typedName        fwkplugin.TypedName
	filterSawSampled atomic.Bool
	filterSawValid   atomic.Bool
	scoreSawSampled  atomic.Bool
	scoreSawValid    atomic.Bool
	filterCalls      atomic.Int64
	scoreCalls       atomic.Int64
}

func (p *tracingShadowPlugin) TypedName() fwkplugin.TypedName    { return p.typedName }
func (p *tracingShadowPlugin) Category() fwksched.ScorerCategory { return fwksched.Balance }

func (p *tracingShadowPlugin) Filter(ctx context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	p.filterCalls.Add(1)
	sc := trace.SpanContextFromContext(ctx)
	p.filterSawValid.Store(sc.IsValid())
	p.filterSawSampled.Store(sc.IsSampled())
	_, span := tracing.Tracer("shadow-plugin-test").Start(ctx, "shadow-plugin-filter-span")
	span.End()
	return endpoints
}

func (p *tracingShadowPlugin) Score(ctx context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	p.scoreCalls.Add(1)
	sc := trace.SpanContextFromContext(ctx)
	p.scoreSawValid.Store(sc.IsValid())
	p.scoreSawSampled.Store(sc.IsSampled())
	_, span := tracing.Tracer("shadow-plugin-test").Start(ctx, "shadow-plugin-score-span")
	span.End()
	scores := make(map[fwksched.Endpoint]float64, len(endpoints))
	for _, ep := range endpoints {
		scores[ep] = 1.0
	}
	return scores
}

func TestScheduleShadowProfilesClearsSampledTraceFlag(t *testing.T) {
	recorder := setupSpanRecorder(t)

	plugin := &tracingShadowPlugin{
		typedName: fwkplugin.TypedName{Type: "tracing-shadow", Name: "tracing-shadow"},
	}
	primaryProfile := NewSchedulerProfile().
		WithName("default").
		WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))
	shadowProfile := NewSchedulerProfile().
		WithName("cand").
		WithFilters(plugin).
		WithScorers(NewWeightedScorer(plugin, 1)).
		WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))

	cfg := NewSchedulerConfig(
		single.NewSingleProfileHandler(),
		map[string]fwksched.SchedulerProfile{"default": primaryProfile},
	).WithShadowProfiles(ShadowProfile{
		Name:          "cand",
		TargetProfile: "default",
		SampleRate:    1.0,
		Profile:       shadowProfile,
	})
	scheduler := NewSchedulerWithConfig(cfg)

	parentCtx, parentSpan := tracing.Tracer("test-live").Start(logutil.NewTestLoggerIntoContext(t.Context()), "live-parent-span")
	require.True(t, trace.SpanContextFromContext(parentCtx).IsSampled(), "live parent span must be sampled")

	req := &fwksched.InferenceRequest{RequestID: uuid.NewString(), TargetModel: "m1"}
	_, err := scheduler.Schedule(parentCtx, req, newMetricsTestEndpoints("pod1"))
	parentSpan.End()
	require.NoError(t, err)

	assert.Equal(t, int64(1), plugin.filterCalls.Load())
	assert.Equal(t, int64(1), plugin.scoreCalls.Load())
	assert.True(t, plugin.filterSawValid.Load())
	assert.False(t, plugin.filterSawSampled.Load(), "shadow filter must see an unsampled parent SpanContext")
	assert.True(t, plugin.scoreSawValid.Load())
	assert.False(t, plugin.scoreSawSampled.Load(), "shadow scorer must see an unsampled parent SpanContext")

	ended := recorder.Ended()
	assert.Len(t, findSpans(ended, "live-parent-span"), 1)
	assert.Empty(t, findSpans(ended, "shadow-plugin-filter-span"), "shadow plugin filter span must not attach to live trace")
	assert.Empty(t, findSpans(ended, "shadow-plugin-score-span"), "shadow plugin scorer span must not attach to live trace")
}

func TestSchedulerConfigShadowTriggerHeaders(t *testing.T) {
	t.Parallel()

	var nilCfg *SchedulerConfig
	assert.Nil(t, nilCfg.ShadowTriggerHeaders())

	cfg := NewSchedulerConfig(single.NewSingleProfileHandler(), nil).WithShadowProfiles(
		ShadowProfile{Name: "a", HeaderTrigger: "  X-EPP-Shadow-Profile  "},
		ShadowProfile{Name: "b", HeaderTrigger: "x-epp-shadow-profile"},
		ShadowProfile{Name: "c", HeaderTrigger: "   "},
		ShadowProfile{Name: "d", HeaderTrigger: "X-Other-Trigger"},
	)
	assert.Equal(t, []string{"x-epp-shadow-profile", "x-other-trigger"}, cfg.ShadowTriggerHeaders())
}

type panickingShadowScorer struct {
	typedName fwkplugin.TypedName
}

func (p *panickingShadowScorer) TypedName() fwkplugin.TypedName    { return p.typedName }
func (p *panickingShadowScorer) Category() fwksched.ScorerCategory { return fwksched.Balance }
func (p *panickingShadowScorer) Score(_ context.Context, _ *fwksched.InferenceRequest, _ []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	panic("shadow scorer boom")
}

func TestScheduleShadowProfilesPanicDoesNotFailPrimary(t *testing.T) {
	primaryScorer := &fixedScorePlugin{
		typedName: fwkplugin.TypedName{Type: "fixed", Name: "primary-scorer"},
		byName:    map[string]float64{"pod1": 0.9, "pod2": 0.1},
	}
	primaryProfile := NewSchedulerProfile().
		WithName("default").
		WithScorers(NewWeightedScorer(primaryScorer, 1)).
		WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))
	shadowProfile := NewSchedulerProfile().
		WithName("panicking-shadow").
		WithScorers(NewWeightedScorer(&panickingShadowScorer{
			typedName: fwkplugin.TypedName{Type: "panicking-shadow", Name: "panicking-shadow"},
		}, 1)).
		WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))

	cfg := NewSchedulerConfig(
		single.NewSingleProfileHandler(),
		map[string]fwksched.SchedulerProfile{"default": primaryProfile},
	).WithShadowProfiles(ShadowProfile{
		Name:          "panicking-shadow",
		TargetProfile: "default",
		SampleRate:    1.0,
		Profile:       shadowProfile,
	})
	scheduler := NewSchedulerWithConfig(cfg)

	req := &fwksched.InferenceRequest{RequestID: uuid.NewString(), TargetModel: "m1"}
	result, err := scheduler.Schedule(logutil.NewTestLoggerIntoContext(t.Context()), req, newMetricsTestEndpoints("pod1", "pod2"))
	require.NoError(t, err)
	require.NotNil(t, result)
	assert.Equal(t, "default", result.PrimaryProfileName)
	assert.Equal(t, "pod1", result.PrimaryEndpoint().GetMetadata().ID.Name)
}
