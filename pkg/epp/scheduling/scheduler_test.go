/*
Copyright 2025 The Kubernetes Authors.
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
	"errors"
	"fmt"
	"slices"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"github.com/google/uuid"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker/maxscore"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/single"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/kvcacheutilization"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/loraaffinity"
	schedprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/queuedepth"
)

// Tests the default scheduler configuration and expected behavior.
func TestSchedule(t *testing.T) {
	kvCacheUtilizationScorer := kvcacheutilization.NewKVCacheUtilizationScorer()
	queueingScorer := queuedepth.NewQueueScorer()
	prefixCacheScorer, err := schedprefix.New(context.Background(), schedprefix.PrefixCacheScorerPluginType, "approx-prefix-cache-producer")
	assert.NoError(t, err)
	loraAffinityScorer := loraaffinity.NewLoraAffinityScorer()
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{
		kvCacheUtilizationScorer, queueingScorer, prefixCacheScorer, loraAffinityScorer,
	})

	defaultProfile := NewSchedulerProfile().
		WithScorers(NewWeightedScorer(kvCacheUtilizationScorer, 1),
			NewWeightedScorer(queueingScorer, 1),
			NewWeightedScorer(prefixCacheScorer, 1),
			NewWeightedScorer(loraAffinityScorer, 1),
		).
		WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))

	profileHandler := single.NewSingleProfileHandler()

	schedulerConfig := NewSchedulerConfig(profileHandler, map[string]fwksched.SchedulerProfile{"default": defaultProfile})
	scrapedAt := time.Now()

	tests := []struct {
		name    string
		req     *fwksched.InferenceRequest
		input   []fwksched.Endpoint
		wantRes *fwksched.SchedulingResult
		err     bool
	}{
		{
			name: "no candidate endpoints",
			req: &fwksched.InferenceRequest{
				RequestID:   uuid.NewString(),
				TargetModel: "any-model",
			},
			input:   []fwksched.Endpoint{},
			wantRes: nil,
			err:     true,
		},
		{
			name: "finds optimal endpoint",
			req: &fwksched.InferenceRequest{
				RequestID:   uuid.NewString(),
				TargetModel: "critical",
			},
			// pod2 will be picked because it has relatively low queue size, with the requested
			// model being active, and has low KV cache.
			input: []fwksched.Endpoint{
				fwksched.NewEndpoint(
					&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}},
					scrapedMetrics(&fwkdl.Metrics{
						WaitingQueueSize:    0,
						KVCacheUsagePercent: 0.2,
						MaxActiveModels:     2,
						ActiveModels: map[string]int{
							"foo": 1,
							"bar": 1,
						},
						UpdateTime: scrapedAt,
					}), nil),
				fwksched.NewEndpoint(
					&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod2"}},
					scrapedMetrics(&fwkdl.Metrics{
						WaitingQueueSize:    0,
						KVCacheUsagePercent: 0.2,
						MaxActiveModels:     2,
						ActiveModels: map[string]int{
							"foo":      1,
							"critical": 1,
						},
						UpdateTime: scrapedAt,
					}), nil),
				fwksched.NewEndpoint(
					&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod3"}},
					scrapedMetrics(&fwkdl.Metrics{
						WaitingQueueSize:    10,
						KVCacheUsagePercent: 0.8,
						MaxActiveModels:     2,
						ActiveModels: map[string]int{
							"foo": 1,
						},
						UpdateTime: scrapedAt,
					}), nil),
			},
			wantRes: &fwksched.SchedulingResult{
				ProfileResults: map[string]*fwksched.ProfileRunResult{
					"default": {
						TargetEndpoints: []fwksched.Endpoint{
							&fwksched.ScoredEndpoint{
								Endpoint: fwksched.NewEndpoint(
									&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod2"}},
									scrapedMetrics(&fwkdl.Metrics{
										WaitingQueueSize:    0,
										KVCacheUsagePercent: 0.2,
										MaxActiveModels:     2,
										ActiveModels: map[string]int{
											"foo":      1,
											"critical": 1,
										},
										UpdateTime: scrapedAt,
									}), nil),
								Score: 2.8,
							},
						},
					},
				},
				PrimaryProfileName: "default",
			},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			scheduler := NewSchedulerWithConfig(schedulerConfig)
			got, err := scheduler.Schedule(context.Background(), test.req, test.input)
			if test.err != (err != nil) {
				t.Errorf("Unexpected error, got %v, want %v", err, test.err)
			}

			// ScoredCandidates covers the whole candidate set in unspecified order and
			// is asserted in TestSchedulerProfileScoredCandidates.
			if diff := cmp.Diff(test.wantRes, got, cmp.Comparer(fwksched.ScoredEndpointComparer),
				cmpopts.IgnoreFields(fwksched.ProfileRunResult{}, "ScoredCandidates")); diff != "" {
				t.Errorf("Unexpected output (-want +got): %v", diff)
			}
		})
	}
}

func TestScheduleFilterDrainReturnsTypedError(t *testing.T) {
	drainingFilter := &testPlugin{typedName: fwkplugin.TypedName{Type: "drain-filter", Name: "drain-filter"}} // empty FilterRes drops every endpoint

	profile := NewSchedulerProfile().
		WithFilters(drainingFilter).
		WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))

	schedulerConfig := NewSchedulerConfig(single.NewSingleProfileHandler(), map[string]fwksched.SchedulerProfile{"default": profile})
	scheduler := NewSchedulerWithConfig(schedulerConfig)

	req := &fwksched.InferenceRequest{
		RequestID:   uuid.NewString(),
		TargetModel: "any-model",
	}
	input := []fwksched.Endpoint{
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}}, &fwkdl.Metrics{}, nil),
	}

	result, err := scheduler.Schedule(context.Background(), req, input)
	assert.Nil(t, result)
	assert.Error(t, err)

	var typedErr errcommon.Error
	if !errors.As(err, &typedErr) {
		t.Fatalf("Schedule error is not an errcommon.Error: %v", err)
	}
	assert.Equal(t, errcommon.ServiceUnavailable, typedErr.Code)
	assert.Equal(t, string(errcommon.RequestDroppedReasonNoEndpoints), typedErr.Headers[errcommon.RequestDroppedReasonHeaderKey])
}

// messageCaptureSink records the message of every log call at every verbosity.
type messageCaptureSink struct {
	messages []string
}

func (s *messageCaptureSink) Init(_ logr.RuntimeInfo) {}
func (s *messageCaptureSink) Enabled(_ int) bool      { return true }
func (s *messageCaptureSink) Info(_ int, msg string, _ ...any) {
	s.messages = append(s.messages, msg)
}
func (s *messageCaptureSink) Error(_ error, msg string, _ ...any) {
	s.messages = append(s.messages, msg)
}
func (s *messageCaptureSink) WithValues(_ ...any) logr.LogSink { return s }
func (s *messageCaptureSink) WithName(_ string) logr.LogSink   { return s }

func TestScheduleLogsProcessResultsSuccessOnlyWithoutError(t *testing.T) {
	const successMsg = "Completed running profile handler ProcessResults successfully"

	tests := []struct {
		name       string
		filters    []fwksched.Filter
		wantErr    bool
		wantLogged bool
	}{
		{
			name:       "ProcessResults succeeds",
			wantLogged: true,
		},
		{
			name:    "ProcessResults fails",
			filters: []fwksched.Filter{&testPlugin{typedName: fwkplugin.TypedName{Type: "drain-filter", Name: "drain-filter"}}},
			wantErr: true,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			profile := NewSchedulerProfile().
				WithFilters(test.filters...).
				WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))
			scheduler := NewSchedulerWithConfig(NewSchedulerConfig(single.NewSingleProfileHandler(),
				map[string]fwksched.SchedulerProfile{"default": profile}))

			sink := &messageCaptureSink{}
			ctx := log.IntoContext(context.Background(), logr.New(sink))
			req := &fwksched.InferenceRequest{
				RequestID:   uuid.NewString(),
				TargetModel: "any-model",
			}
			input := []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}}, &fwkdl.Metrics{}, nil),
			}

			_, err := scheduler.Schedule(ctx, req, input)
			assert.Equal(t, test.wantErr, err != nil, "Schedule error: %v", err)
			assert.Equal(t, test.wantLogged, slices.Contains(sink.messages, successMsg),
				"success message logged; captured messages: %q", sink.messages)
		})
	}
}

// A handler that runs a profile literally named prefill without naming it keeps
// prefill attribution.
func TestFillDefaultPrefillProfile(t *testing.T) {
	tests := []struct {
		name   string
		result *fwksched.SchedulingResult
		want   string
	}{
		{
			name:   "unnamed result carrying the default profile",
			result: &fwksched.SchedulingResult{ProfileResults: map[string]*fwksched.ProfileRunResult{"prefill": {}}},
			want:   "prefill",
		},
		{
			name:   "unnamed result without the default profile",
			result: &fwksched.SchedulingResult{ProfileResults: map[string]*fwksched.ProfileRunResult{"decode": {}}},
			want:   "",
		},
		{
			name:   "named result is left alone",
			result: &fwksched.SchedulingResult{PrefillProfileName: "prefill-h200", ProfileResults: map[string]*fwksched.ProfileRunResult{"prefill": {}}},
			want:   "prefill-h200",
		},
		{name: "nil result", result: nil, want: ""},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			fillDefaultPrefillProfile(tc.result)
			if tc.result == nil {
				return
			}
			assert.Equal(t, tc.want, tc.result.PrefillProfileName)
		})
	}
}

// saturationTestFilter is a testPlugin filter that is also a saturation detector.
type saturationTestFilter struct {
	testPlugin
}

func (f *saturationTestFilter) Saturation(context.Context, []fwkdl.Endpoint) float64 { return 1 }

var _ fwkfc.SaturationDetector = &saturationTestFilter{}

// TestScheduleFilterDrainClassification checks that a drain is reported as
// saturation only when the filter that removed the last candidate is a
// saturation detector.
func TestScheduleFilterDrainClassification(t *testing.T) {
	pod1 := k8stypes.NamespacedName{Name: "pod1"}
	keepPod1 := func(name string) *testPlugin {
		return &testPlugin{typedName: fwkplugin.TypedName{Type: name, Name: name}, FilterRes: []k8stypes.NamespacedName{pod1}}
	}
	drain := func(name string) *testPlugin {
		return &testPlugin{typedName: fwkplugin.TypedName{Type: name, Name: name}}
	}
	saturation := func(p *testPlugin) *saturationTestFilter { return &saturationTestFilter{testPlugin: *p} }

	tests := []struct {
		name          string
		filters       []fwksched.Filter
		wantSaturated bool
	}{
		{
			name:          "saturation_filter_drains_the_candidates",
			filters:       []fwksched.Filter{saturation(drain("saturation"))},
			wantSaturated: true,
		},
		{
			name:          "saturation_filter_drains_what_an_earlier_filter_kept",
			filters:       []fwksched.Filter{keepPod1("label"), saturation(drain("saturation"))},
			wantSaturated: true,
		},
		{
			name:    "plain_filter_drains_the_candidates",
			filters: []fwksched.Filter{drain("label")},
		},
		{
			name:          "saturation_filter_drains_before_a_plain_filter",
			filters:       []fwksched.Filter{saturation(drain("saturation")), keepPod1("label")},
			wantSaturated: true,
		},
		{
			name:    "plain_filter_drains_what_a_saturation_filter_kept",
			filters: []fwksched.Filter{saturation(keepPod1("saturation")), drain("label")},
		},
		{
			name:    "plain_filter_drains_before_a_saturation_filter",
			filters: []fwksched.Filter{drain("label"), saturation(keepPod1("saturation"))},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			profile := NewSchedulerProfile().
				WithFilters(tt.filters...).
				WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))
			scheduler := NewSchedulerWithConfig(NewSchedulerConfig(single.NewSingleProfileHandler(),
				map[string]fwksched.SchedulerProfile{"default": profile}))
			input := []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: pod1}, &fwkdl.Metrics{}, nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod2"}}, &fwkdl.Metrics{}, nil),
			}

			result, err := scheduler.Schedule(t.Context(), &fwksched.InferenceRequest{RequestID: uuid.NewString()}, input)
			assert.Nil(t, result)
			var typedErr errcommon.Error
			if !errors.As(err, &typedErr) {
				t.Fatalf("Schedule error is not an errcommon.Error: %v", err)
			}
			if tt.wantSaturated {
				assert.Equal(t, errcommon.ResourceExhausted, typedErr.Code)
				assert.Equal(t, string(errcommon.RequestDroppedReasonSaturated), typedErr.Headers[errcommon.RequestDroppedReasonHeaderKey])
				assert.True(t, isSaturatedError(err))
			} else {
				assert.Equal(t, errcommon.ServiceUnavailable, typedErr.Code)
				assert.Equal(t, string(errcommon.RequestDroppedReasonNoEndpoints), typedErr.Headers[errcommon.RequestDroppedReasonHeaderKey])
				assert.False(t, isSaturatedError(err))
			}
		})
	}
}

// TestScheduleEmptyCandidatesNotSaturated checks that a saturation detector filter
// given no candidates does not turn the empty pool into a saturation rejection.
func TestScheduleEmptyCandidatesNotSaturated(t *testing.T) {
	filter := &saturationTestFilter{testPlugin{typedName: fwkplugin.TypedName{Type: "saturation", Name: "saturation"}}}
	profile := NewSchedulerProfile().
		WithFilters(filter).
		WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))
	scheduler := NewSchedulerWithConfig(NewSchedulerConfig(single.NewSingleProfileHandler(),
		map[string]fwksched.SchedulerProfile{"default": profile}))

	_, err := scheduler.Schedule(t.Context(), &fwksched.InferenceRequest{RequestID: uuid.NewString()}, nil)
	require.Equal(t, 1, filter.FilterCallCount, "the filter runs on the empty candidate list")
	var typedErr errcommon.Error
	require.True(t, errors.As(err, &typedErr), "error is not an errcommon.Error: %v", err)
	assert.Equal(t, errcommon.ServiceUnavailable, typedErr.Code)
	assert.False(t, isSaturatedError(err))
}

// runAllProfilesHandler runs every profile once and fails when any profile failed.
type runAllProfilesHandler struct{}

func (runAllProfilesHandler) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "run-all", Name: "run-all"}
}

func (runAllProfilesHandler) Pick(_ context.Context, _ *fwksched.InferenceRequest, profiles map[string]fwksched.SchedulerProfile,
	results map[string]*fwksched.ProfileRunResult,
) map[string]fwksched.SchedulerProfile {
	if len(results) > 0 {
		return nil
	}
	return profiles
}

func (runAllProfilesHandler) ProcessResults(_ context.Context, _ *fwksched.InferenceRequest,
	results map[string]*fwksched.ProfileRunResult,
) (*fwksched.SchedulingResult, error) {
	for name, result := range results {
		if result == nil {
			return nil, fmt.Errorf("profile %q failed", name)
		}
	}
	return &fwksched.SchedulingResult{ProfileResults: results}, nil
}

// TestScheduleMixedProfileFailuresNotSaturated checks that the request is a
// saturation rejection only when every failed profile was drained by a
// saturation detector filter.
// The saturated profile sorts first, so errors.As would pick it if it were joined.
func TestScheduleMixedProfileFailuresNotSaturated(t *testing.T) {
	pod1 := k8stypes.NamespacedName{Name: "pod1"}
	newProfile := func(filter fwksched.Filter) fwksched.SchedulerProfile {
		return NewSchedulerProfile().WithFilters(filter).WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))
	}
	saturated := &saturationTestFilter{testPlugin{typedName: fwkplugin.TypedName{Type: "saturation", Name: "saturation"}}}
	plain := &testPlugin{typedName: fwkplugin.TypedName{Type: "label", Name: "label"}}
	input := []fwksched.Endpoint{fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: pod1}, &fwkdl.Metrics{}, nil)}

	mixed := NewSchedulerWithConfig(NewSchedulerConfig(runAllProfilesHandler{},
		map[string]fwksched.SchedulerProfile{"a-encode": newProfile(saturated), "b-prefill": newProfile(plain)}))
	_, err := mixed.Schedule(t.Context(), &fwksched.InferenceRequest{RequestID: uuid.NewString()}, input)
	var typedErr errcommon.Error
	require.True(t, errors.As(err, &typedErr), "error is not an errcommon.Error: %v", err)
	assert.Equal(t, errcommon.ServiceUnavailable, typedErr.Code)
	assert.False(t, isSaturatedError(err))

	allSaturated := NewSchedulerWithConfig(NewSchedulerConfig(runAllProfilesHandler{},
		map[string]fwksched.SchedulerProfile{"a-encode": newProfile(saturated), "b-prefill": newProfile(saturated)}))
	_, err = allSaturated.Schedule(t.Context(), &fwksched.InferenceRequest{RequestID: uuid.NewString()}, input)
	require.True(t, errors.As(err, &typedErr), "error is not an errcommon.Error: %v", err)
	assert.Equal(t, errcommon.ResourceExhausted, typedErr.Code)
	assert.True(t, isSaturatedError(err))
}

// failingProfile is a scheduler profile that always fails with err.
type failingProfile struct {
	err error
}

func (p failingProfile) Run(context.Context, *fwksched.InferenceRequest, []fwksched.Endpoint) (*fwksched.ProfileRunResult, error) {
	return nil, p.err
}

// TestScheduleSaturationNeedsCodeAndReason checks that a profile error counts as
// a saturation drain only with both the ResourceExhausted code and the
// rejected-saturated drop reason.
// Profile "a" is always a saturation drain and sorts first, so errors.As would
// pick it if it were joined.
func TestScheduleSaturationNeedsCodeAndReason(t *testing.T) {
	saturatedErr := errcommon.Error{
		Code:    errcommon.ResourceExhausted,
		Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonSaturated)},
	}
	profileAErr := fmt.Errorf("profile a: %w", saturatedErr)
	tests := []struct {
		name          string
		otherErr      error
		wantSaturated bool
	}{
		{
			name:          "saturated",
			otherErr:      saturatedErr,
			wantSaturated: true,
		},
		{
			name:          "wrapped_saturated",
			otherErr:      fmt.Errorf("profile b: %w", saturatedErr),
			wantSaturated: true,
		},
		{
			name: "resource_exhausted_flow_limit",
			otherErr: errcommon.Error{
				Code:    errcommon.ResourceExhausted,
				Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonFlowLimit)},
			},
		},
		{
			name:     "resource_exhausted_without_reason",
			otherErr: errcommon.Error{Code: errcommon.ResourceExhausted},
		},
		{
			name: "service_unavailable_saturated_reason",
			otherErr: errcommon.Error{
				Code:    errcommon.ServiceUnavailable,
				Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonSaturated)},
			},
		},
		{
			name:     "untyped",
			otherErr: errors.New("profile b failed"),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			scheduler := NewSchedulerWithConfig(NewSchedulerConfig(runAllProfilesHandler{},
				map[string]fwksched.SchedulerProfile{"a": failingProfile{err: profileAErr}, "b": failingProfile{err: tt.otherErr}}))

			_, err := scheduler.Schedule(t.Context(), &fwksched.InferenceRequest{RequestID: uuid.NewString()}, nil)
			require.Error(t, err)
			assert.Equal(t, tt.wantSaturated, isSaturatedError(err))
			assert.Equal(t, tt.wantSaturated, errors.Is(err, profileAErr), "the saturated profile error is joined only when every profile is saturated")
		})
	}
}

// scrapedMetrics returns m as a scrape at m.UpdateTime that reported the queue, running requests and KV cache usage.
func scrapedMetrics(m *fwkdl.Metrics) *fwkdl.Metrics {
	samples := fwkdl.NewScalarSampleUpdate(nil, "vllm", m.UpdateTime, 0)
	samples.Observe(fwkdl.ScalarFieldWaitingQueueSize, float64(m.WaitingQueueSize))
	samples.Observe(fwkdl.ScalarFieldRunningRequestsSize, float64(m.RunningRequestsSize))
	samples.Observe(fwkdl.ScalarFieldKVCacheUsagePercent, m.KVCacheUsagePercent)
	m.ScalarSamples = samples.Result()
	return m
}
