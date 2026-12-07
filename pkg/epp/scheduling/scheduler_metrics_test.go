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
	"errors"
	"strings"
	"testing"

	"github.com/google/uuid"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker/maxscore"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/single"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

const (
	filterEliminatedMetric = "llm_d_epp_scheduler_filter_eliminated_total"
	failuresMetric         = "llm_d_epp_scheduler_failures_total"
	attemptsMetric         = "llm_d_epp_scheduler_attempts_total"
	routingDecisionMetric  = "llm_d_epp_routing_decision_total"
)

func TestRunFilterPluginsRecordsEliminatedEndpoints(t *testing.T) {
	tests := []struct {
		name    string
		filters []fwksched.Filter
		want    map[string]float64
	}{
		{
			name: "each filter counts the endpoints it removed",
			filters: []fwksched.Filter{
				keepFilter("keep-3", "pod1", "pod2", "pod3"),
				&filterOnlyPlugin{typedName: fwkplugin.TypedName{Type: "pass", Name: "pass"}},
				keepFilter("keep-1", "pod1"),
			},
			want: map[string]float64{
				"plugin_name=keep-3,plugin_type=keep,profile=decode": 2,
				"plugin_name=keep-1,plugin_type=keep,profile=decode": 2,
			},
		},
		{
			name: "the filter that empties the set is the last one counted",
			filters: []fwksched.Filter{
				keepFilter("keep-3", "pod1", "pod2", "pod3"),
				keepFilter("drain"),
				keepFilter("keep-1", "pod1"),
			},
			want: map[string]float64{
				"plugin_name=keep-3,plugin_type=keep,profile=decode": 2,
				"plugin_name=drain,plugin_type=keep,profile=decode":  3,
			},
		},
		{
			name: "a filter that returns more endpoints than it received is not counted",
			filters: []fwksched.Filter{
				keepFilter("keep-1", "pod1"),
				&fixedFilter{
					typedName: fwkplugin.TypedName{Type: "fixed", Name: "fixed"},
					endpoints: newMetricsTestEndpoints("pod1", "pod2"),
				},
			},
			want: map[string]float64{
				"plugin_name=keep-1,plugin_type=keep,profile=decode": 4,
			},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			resetSchedulerMetrics(t)
			profile := NewSchedulerProfile().
				WithName("decode").
				WithFilters(test.filters...).
				WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))
			req := &fwksched.InferenceRequest{RequestID: uuid.NewString(), TargetModel: "any-model"}

			require.NotPanics(t, func() {
				_, _ = profile.Run(context.Background(), req, newMetricsTestEndpoints("pod1", "pod2", "pod3", "pod4", "pod5"))
			})
			assert.Equal(t, test.want, counterSeries(t, filterEliminatedMetric))
		})
	}
}

func TestRunRecordsRoutingDecision(t *testing.T) {
	prefix := func(scores map[string]float64) *WeightedScorer {
		return NewWeightedScorer(&fixedScoresScorer{typedName: fwkplugin.TypedName{Type: "prefix-cache-scorer", Name: "prefix"}, scores: scores}, 2)
	}
	queue := func(scores map[string]float64) *WeightedScorer {
		return NewWeightedScorer(&fixedScoresScorer{typedName: fwkplugin.TypedName{Type: "queue-scorer", Name: "queue"}, scores: scores}, 1)
	}
	tests := []struct {
		name      string
		scorers   []*WeightedScorer
		endpoints []string
		want      map[string]float64
	}{
		{
			name:      "single_candidate",
			scorers:   []*WeightedScorer{prefix(map[string]float64{"a": 1}), queue(map[string]float64{"a": 1})},
			endpoints: []string{"a"},
			want:      map[string]float64{"decision=single_candidate,plugin_name=,plugin_type=,profile=decode": 1},
		},
		{
			// a = 2*0.9 + 0.2 = 2.0 and b = 2*0.1 + 1.0 = 1.2: prefix adds 1.6 to the lead, queue takes away 0.8.
			name:      "prefix_lead_outweighs_longer_queue",
			scorers:   []*WeightedScorer{prefix(map[string]float64{"a": 0.9, "b": 0.1}), queue(map[string]float64{"a": 0.2, "b": 1.0})},
			endpoints: []string{"a", "b"},
			want:      map[string]float64{"decision=scorer,plugin_name=prefix,plugin_type=prefix-cache-scorer,profile=decode": 1},
		},
		{
			name:      "equal_prefix_queue_decides",
			scorers:   []*WeightedScorer{prefix(map[string]float64{"a": 0.5, "b": 0.5, "c": 0.5}), queue(map[string]float64{"a": 0.3, "b": 0.9, "c": 0.6})},
			endpoints: []string{"a", "b", "c"},
			want:      map[string]float64{"decision=scorer,plugin_name=queue,plugin_type=queue-scorer,profile=decode": 1},
		},
		{
			// a = 2.0, c = 1.6, b = 0.9. Against c the lead comes from prefix; against b it would come from queue.
			name:      "lead_measured_against_runner_up",
			scorers:   []*WeightedScorer{prefix(map[string]float64{"a": 0.5, "b": 0.45, "c": 0.3}), queue(map[string]float64{"a": 1.0, "b": 0.0, "c": 1.0})},
			endpoints: []string{"a", "b", "c"},
			want:      map[string]float64{"decision=scorer,plugin_name=prefix,plugin_type=prefix-cache-scorer,profile=decode": 1},
		},
		{
			name:      "equal_totals",
			scorers:   []*WeightedScorer{prefix(map[string]float64{"a": 0.5, "b": 0.5}), queue(map[string]float64{"a": 0.5, "b": 0.5})},
			endpoints: []string{"a", "b"},
			want:      map[string]float64{"decision=tie,plugin_name=,plugin_type=,profile=decode": 1},
		},
		{
			// Scores are clamped to [0, 1] before weighting: prefix adds 2*(1-0.9) = 0.2, queue adds 1.
			name:      "scores_clamped_before_weighting",
			scorers:   []*WeightedScorer{prefix(map[string]float64{"a": 5, "b": 0.9}), queue(map[string]float64{"a": 1, "b": 0})},
			endpoints: []string{"a", "b"},
			want:      map[string]float64{"decision=scorer,plugin_name=queue,plugin_type=queue-scorer,profile=decode": 1},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			resetSchedulerMetrics(t)
			profile := NewSchedulerProfile().
				WithName("decode").
				WithScorers(test.scorers...).
				WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))
			req := &fwksched.InferenceRequest{RequestID: uuid.NewString(), TargetModel: "any-model"}

			_, err := profile.Run(context.Background(), req, newMetricsTestEndpoints(test.endpoints...))
			require.NoError(t, err)
			assert.Equal(t, test.want, counterSeries(t, routingDecisionMetric))
		})
	}
}

func TestRunRecordsPickerOverride(t *testing.T) {
	resetSchedulerMetrics(t)
	profile := NewSchedulerProfile().
		WithName("decode").
		WithScorers(NewWeightedScorer(&fixedScoresScorer{
			typedName: fwkplugin.TypedName{Type: "queue-scorer", Name: "queue"},
			scores:    map[string]float64{"a": 1, "b": 0},
		}, 1)).
		WithPicker(&testPlugin{TypeRes: "pick-b", PickRes: k8stypes.NamespacedName{Name: "b"}})
	req := &fwksched.InferenceRequest{RequestID: uuid.NewString(), TargetModel: "any-model"}

	_, err := profile.Run(context.Background(), req, newMetricsTestEndpoints("a", "b"))
	require.NoError(t, err)
	assert.Equal(t, map[string]float64{"decision=picker_override,plugin_name=,plugin_type=,profile=decode": 1},
		counterSeries(t, routingDecisionMetric))
}

func TestScheduleRecordsFailureReason(t *testing.T) {
	passProfile := NewSchedulerProfile().
		WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))
	drainProfile := NewSchedulerProfile().
		WithFilters(keepFilter("drain")).
		WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))

	tests := []struct {
		name         string
		handler      fwksched.ProfileHandler
		profiles     map[string]fwksched.SchedulerProfile
		wantErr      bool
		wantFailures map[string]float64
	}{
		{
			name:         "a successful attempt records no failure",
			handler:      single.NewSingleProfileHandler(),
			profiles:     map[string]fwksched.SchedulerProfile{"default": passProfile},
			wantFailures: map[string]float64{},
		},
		{
			name:         "filters remove every candidate",
			handler:      single.NewSingleProfileHandler(),
			profiles:     map[string]fwksched.SchedulerProfile{"default": drainProfile},
			wantErr:      true,
			wantFailures: map[string]float64{"reason=all_filtered": 1},
		},
		{
			name:         "the profile handler picks no profile",
			handler:      &stubProfileHandler{pickNone: true},
			profiles:     map[string]fwksched.SchedulerProfile{"default": passProfile},
			wantErr:      true,
			wantFailures: map[string]float64{"reason=no_profile_selected": 1},
		},
		{
			name:         "the profile handler fails after every profile ran",
			handler:      &stubProfileHandler{primary: "default", processErr: errors.New("handler failure")},
			profiles:     map[string]fwksched.SchedulerProfile{"default": passProfile},
			wantErr:      true,
			wantFailures: map[string]float64{"reason=profile_handler_error": 1},
		},
		{
			name:         "a drained profile the handler does not need records no failure",
			handler:      &stubProfileHandler{primary: "decode"},
			profiles:     map[string]fwksched.SchedulerProfile{"decode": passProfile, "prefill": drainProfile},
			wantFailures: map[string]float64{},
		},
		{
			name:         "an undeclared handler write is a handler error even with a drained profile",
			handler:      &stubProfileHandler{primary: "decode", writeUndeclared: true},
			profiles:     map[string]fwksched.SchedulerProfile{"decode": passProfile, "prefill": drainProfile},
			wantErr:      true,
			wantFailures: map[string]float64{"reason=profile_handler_error": 1},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			resetSchedulerMetrics(t)
			scheduler := NewSchedulerWithConfig(NewSchedulerConfig(test.handler, test.profiles))
			req := &fwksched.InferenceRequest{RequestID: uuid.NewString(), TargetModel: "any-model"}

			_, err := scheduler.Schedule(context.Background(), req, newMetricsTestEndpoints("pod1"))
			assert.Equal(t, test.wantErr, err != nil, "Schedule error: %v", err)

			failures := counterSeries(t, failuresMetric)
			assert.Equal(t, test.wantFailures, failures)
			var failedAttempts, recordedFailures float64
			for labels, value := range counterSeries(t, attemptsMetric) {
				if strings.Contains(labels, "status="+metrics.SchedulerStatusFailure) {
					failedAttempts += value
				}
			}
			for _, value := range failures {
				recordedFailures += value
			}
			assert.InDelta(t, failedAttempts, recordedFailures, 0, "each failed attempt is counted under one reason")
		})
	}
}

func resetSchedulerMetrics(t *testing.T) {
	t.Helper()
	metrics.Register()
	metrics.Reset()
	t.Cleanup(metrics.Reset)
}

// counterSeries returns every series of the named counter, keyed by its label
// pairs in the registry's label-name order.
func counterSeries(t *testing.T, name string) map[string]float64 {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	series := map[string]float64{}
	for _, family := range families {
		if family.GetName() != name {
			continue
		}
		for _, metric := range family.GetMetric() {
			pairs := make([]string, 0, len(metric.GetLabel()))
			for _, label := range metric.GetLabel() {
				pairs = append(pairs, label.GetName()+"="+label.GetValue())
			}
			series[strings.Join(pairs, ",")] = metric.GetCounter().GetValue()
		}
	}
	return series
}

func newMetricsTestEndpoints(names ...string) []fwksched.Endpoint {
	endpoints := make([]fwksched.Endpoint, len(names))
	for i, name := range names {
		endpoints[i] = fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: name}}, &fwkdl.Metrics{}, nil)
	}
	return endpoints
}

// keepFilter keeps the named endpoints; with no names it removes every endpoint.
func keepFilter(name string, keep ...string) *testPlugin {
	filterRes := make([]k8stypes.NamespacedName, len(keep))
	for i, endpoint := range keep {
		filterRes[i] = k8stypes.NamespacedName{Name: endpoint}
	}
	return &testPlugin{typedName: fwkplugin.TypedName{Type: "keep", Name: name}, FilterRes: filterRes}
}

// fixedFilter returns the same endpoints whatever it receives.
type fixedFilter struct {
	typedName fwkplugin.TypedName
	endpoints []fwksched.Endpoint
}

func (f *fixedFilter) TypedName() fwkplugin.TypedName { return f.typedName }

func (f *fixedFilter) Filter(_ context.Context, _ *fwksched.InferenceRequest, _ []fwksched.Endpoint) []fwksched.Endpoint {
	return f.endpoints
}

// stubProfileHandler runs every profile once and reports primary as the
// primary profile.
type stubProfileHandler struct {
	pickNone        bool
	primary         string
	processErr      error
	writeUndeclared bool
}

func (h *stubProfileHandler) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "stub-profile-handler", Name: "stub-profile-handler"}
}

func (h *stubProfileHandler) Pick(_ context.Context, _ *fwksched.InferenceRequest, profiles map[string]fwksched.SchedulerProfile,
	profileResults map[string]*fwksched.ProfileRunResult) map[string]fwksched.SchedulerProfile {
	if h.pickNone || len(profileResults) > 0 {
		return nil
	}
	return profiles
}

func (h *stubProfileHandler) ProcessResults(_ context.Context, request *fwksched.InferenceRequest,
	profileResults map[string]*fwksched.ProfileRunResult) (*fwksched.SchedulingResult, error) {
	if h.processErr != nil {
		return nil, h.processErr
	}
	if profileResults[h.primary] == nil {
		return nil, errors.New("primary profile failed")
	}
	if h.writeUndeclared {
		request.PutAttribute(fwkplugin.NewDataKey("undeclared", "stub-profile-handler"), true)
	}
	return &fwksched.SchedulingResult{ProfileResults: profileResults, PrimaryProfileName: h.primary}, nil
}
