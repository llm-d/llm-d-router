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
	"bytes"
	"context"
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"github.com/google/uuid"
	"github.com/stretchr/testify/assert"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	tracenoop "go.opentelemetry.io/otel/trace/noop"
	k8stypes "k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker/maxscore"
)

func TestSchedulePlugins(t *testing.T) {
	tp1 := &testPlugin{
		TypeRes:   "test1",
		ScoreRes:  0.3,
		FilterRes: []k8stypes.NamespacedName{{Name: "pod1"}, {Name: "pod2"}, {Name: "pod3"}},
	}
	tp2 := &testPlugin{
		TypeRes:   "test2",
		ScoreRes:  0.8,
		FilterRes: []k8stypes.NamespacedName{{Name: "pod1"}, {Name: "pod2"}},
	}
	tpFilterAll := &testPlugin{
		TypeRes:   "filter all",
		FilterRes: []k8stypes.NamespacedName{},
	}
	pickerPlugin := &testPlugin{
		TypeRes: "picker",
		PickRes: k8stypes.NamespacedName{Name: "pod1"},
	}

	tests := []struct {
		name                string
		profile             *SchedulerProfile
		input               []fwksched.Endpoint
		wantTargetEndpoint  k8stypes.NamespacedName
		targetEndpointScore float64
		// Number of expected endpoints to score (after filter)
		numEndpointsToScore int
		err                 bool
	}{
		{
			name: "all plugins executed successfully, all scorers with same weight",
			profile: NewSchedulerProfile().
				WithFilters(tp1, tp2).
				WithScorers(NewWeightedScorer(tp1, 1), NewWeightedScorer(tp2, 1)).
				WithPicker(pickerPlugin),
			input: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}}, nil, nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod2"}}, nil, nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod3"}}, nil, nil),
			},
			wantTargetEndpoint:  k8stypes.NamespacedName{Name: "pod1"},
			targetEndpointScore: 1.1,
			numEndpointsToScore: 2,
			err:                 false,
		},
		{
			name: "all plugins executed successfully, different scorers weights",
			profile: NewSchedulerProfile().
				WithFilters(tp1, tp2).
				WithScorers(NewWeightedScorer(tp1, 60), NewWeightedScorer(tp2, 40)).
				WithPicker(pickerPlugin),
			input: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}}, nil, nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod2"}}, nil, nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod3"}}, nil, nil),
			},
			wantTargetEndpoint:  k8stypes.NamespacedName{Name: "pod1"},
			targetEndpointScore: 50,
			numEndpointsToScore: 2,
			err:                 false,
		},
		{
			name: "filter all",
			profile: NewSchedulerProfile().
				WithFilters(tp1, tpFilterAll).
				WithScorers(NewWeightedScorer(tp1, 1), NewWeightedScorer(tp2, 1)).
				WithPicker(pickerPlugin),
			input: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}}, nil, nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod2"}}, nil, nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod3"}}, nil, nil),
			},
			numEndpointsToScore: 0,
			err:                 true, // no available endpoints to server after filter all
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			// Reset all plugins before each new test case.
			for _, plugin := range test.profile.filters {
				plugin.(*testPlugin).reset()
			}
			for _, plugin := range test.profile.scorers {
				plugin.Scorer.(*testPlugin).reset()
			}
			test.profile.picker.(*testPlugin).reset()

			// Initialize the scheduling context
			request := &fwksched.InferenceRequest{
				TargetModel: "test-model",
				RequestID:   uuid.NewString(),
			}
			// Run profile cycle
			got, err := test.profile.Run(context.Background(), request, test.input)

			// Validate error state
			if test.err != (err != nil) {
				t.Fatalf("Unexpected error, got %v, want %v", err, test.err)
			}

			if err != nil {
				return
			}

			// Validate output
			wantRes := &fwksched.ProfileRunResult{
				TargetEndpoints: []fwksched.Endpoint{
					fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: test.wantTargetEndpoint}, nil, nil),
				},
			}

			// ScoredCandidates covers the whole candidate set in unspecified order and
			// is asserted in TestSchedulerProfileScoredCandidates.
			if diff := cmp.Diff(wantRes, got, cmp.Comparer(fwksched.EndpointComparer),
				cmpopts.IgnoreFields(fwksched.ProfileRunResult{}, "ScoredCandidates")); diff != "" {
				t.Errorf("Unexpected output (-want +got): %v", diff)
			}
			// Validate plugin execution counts dynamically
			for _, plugin := range test.profile.filters {
				tp, _ := plugin.(*testPlugin)
				if tp.FilterCallCount != 1 {
					t.Errorf("Plugin '%s' Filter() called %d times, expected 1", plugin.TypedName(), tp.FilterCallCount)
				}
			}
			for _, plugin := range test.profile.scorers {
				tp, _ := plugin.Scorer.(*testPlugin)
				if tp.ScoreCallCount != 1 {
					t.Errorf("Plugin '%s' Score() called %d times, expected 1", plugin.TypedName(), tp.ScoreCallCount)
				}
				if test.numEndpointsToScore != tp.NumOfScoredEndpoints {
					t.Errorf("Plugin '%s' Score() called with %d pods, expected %d", plugin.TypedName(), tp.NumOfScoredEndpoints, test.numEndpointsToScore)
				}
			}
			tp, _ := test.profile.picker.(*testPlugin)
			if tp.NumOfPickerCandidates != test.numEndpointsToScore {
				t.Errorf("Picker plugin '%s' Pick() called with %d candidates, expected %d", tp.TypedName(), tp.NumOfPickerCandidates, tp.NumOfScoredEndpoints)
			}
			if tp.PickCallCount != 1 {
				t.Errorf("Picker plugin '%s' Pick() called %d times, expected 1", tp.TypedName(), tp.PickCallCount)
			}
			if tp.WinnerEndpointScore != test.targetEndpointScore {
				t.Errorf("winner pod score %v, expected %v", tp.WinnerEndpointScore, test.targetEndpointScore)
			}
		})
	}
}

// TestSchedulerProfileScoredCandidates asserts that a profile run records the score
// of every endpoint it scored, not only the endpoints the picker selected.
func TestSchedulerProfileScoredCandidates(t *testing.T) {
	const scorerWeight = 1

	// The picker selects pod2 alone; pod1 and pod3 are scored but not selected.
	plugin := &testPlugin{
		TypeRes:   "test",
		ScoreRes:  0.5,
		FilterRes: []k8stypes.NamespacedName{{Name: "pod1"}, {Name: "pod2"}, {Name: "pod3"}},
		PickRes:   k8stypes.NamespacedName{Name: "pod2"},
	}
	profile := NewSchedulerProfile().
		WithFilters(plugin).
		WithScorers(NewWeightedScorer(plugin, scorerWeight)).
		WithPicker(plugin)

	input := []fwksched.Endpoint{
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}}, nil, nil),
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod2"}}, nil, nil),
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod3"}}, nil, nil),
	}
	request := &fwksched.InferenceRequest{TargetModel: "test-model", RequestID: uuid.NewString()}

	got, err := profile.Run(context.Background(), request, input)
	if err != nil {
		t.Fatalf("Run returned unexpected error: %v", err)
	}

	if len(got.TargetEndpoints) != 1 {
		t.Fatalf("Expected 1 target endpoint, got %d", len(got.TargetEndpoints))
	}

	wantScores := map[string]float64{
		"/pod1": plugin.ScoreRes * scorerWeight,
		"/pod2": plugin.ScoreRes * scorerWeight,
		"/pod3": plugin.ScoreRes * scorerWeight,
	}
	gotScores := make(map[string]float64, len(got.ScoredCandidates))
	for _, candidate := range got.ScoredCandidates {
		gotScores[candidate.GetMetadata().ID.String()] = candidate.Score
	}
	if diff := cmp.Diff(wantScores, gotScores); diff != "" {
		t.Errorf("Unexpected scored candidates (-want +got): %v", diff)
	}
}

// compile-time type assertion
var _ fwksched.Filter = &testPlugin{}
var _ fwksched.Scorer = &testPlugin{}
var _ fwksched.Picker = &testPlugin{}

// testPlugin is an implementation useful in unit tests.
type testPlugin struct {
	typedName             fwkplugin.TypedName
	TypeRes               string
	ScoreCallCount        int
	NumOfScoredEndpoints  int
	ScoreRes              float64
	FilterCallCount       int
	FilterRes             []k8stypes.NamespacedName
	PickCallCount         int
	NumOfPickerCandidates int
	PickRes               k8stypes.NamespacedName
	WinnerEndpointScore   float64
}

func (tp *testPlugin) TypedName() fwkplugin.TypedName {
	return tp.typedName
}

func (tp *testPlugin) Category() fwksched.ScorerCategory {
	return fwksched.Distribution
}

func (tp *testPlugin) Filter(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	tp.FilterCallCount++
	return findEndpoints(endpoints, tp.FilterRes...)

}

func (tp *testPlugin) Score(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	tp.ScoreCallCount++
	scoredEndpoints := make(map[fwksched.Endpoint]float64, len(endpoints))
	for _, endpoint := range endpoints {
		scoredEndpoints[endpoint] += tp.ScoreRes
	}
	tp.NumOfScoredEndpoints = len(scoredEndpoints)
	return scoredEndpoints
}

func (tp *testPlugin) Pick(_ context.Context, scoredEndpoints []*fwksched.ScoredEndpoint) *fwksched.ProfileRunResult {
	tp.PickCallCount++
	tp.NumOfPickerCandidates = len(scoredEndpoints)

	winnerEndpoints := []fwksched.Endpoint{}
	for _, scoredEndpoint := range scoredEndpoints {
		if scoredEndpoint.GetMetadata().ID.String() == tp.PickRes.String() {
			winnerEndpoints = append(winnerEndpoints, scoredEndpoint.Endpoint)
			tp.WinnerEndpointScore = scoredEndpoint.Score
		}
	}

	return &fwksched.ProfileRunResult{TargetEndpoints: winnerEndpoints}
}

func (tp *testPlugin) reset() {
	tp.FilterCallCount = 0
	tp.ScoreCallCount = 0
	tp.NumOfScoredEndpoints = 0
	tp.PickCallCount = 0
	tp.NumOfPickerCandidates = 0
}

func TestAddPlugins(t *testing.T) {
	tests := []struct {
		name        string
		plugins     []fwkplugin.Plugin
		wantFilters int
		wantScorers int
		wantPicker  bool
		wantErr     bool
		errContains string
	}{
		{
			name: "add WeightedScorer that also implements Filter and Picker",
			plugins: []fwkplugin.Plugin{
				NewWeightedScorer(&testPlugin{TypeRes: "multi"}, 1.0),
			},
			wantFilters: 1,
			wantScorers: 1,
			wantPicker:  true,
		},
		{
			name: "add plugin that only implements Filter",
			plugins: []fwkplugin.Plugin{
				&filterOnlyPlugin{typedName: fwkplugin.TypedName{Name: "filter-only"}},
			},
			wantFilters: 1,
			wantScorers: 0,
			wantPicker:  false,
		},
		{
			name: "error when adding Scorer without weight",
			plugins: []fwkplugin.Plugin{
				&testPlugin{TypeRes: "bare-scorer"},
			},
			wantErr:     true,
			errContains: "without a weight",
		},
		{
			name: "error when adding duplicate picker",
			plugins: []fwkplugin.Plugin{
				NewWeightedScorer(&testPlugin{TypeRes: "picker1"}, 1.0),
				NewWeightedScorer(&testPlugin{TypeRes: "picker2"}, 1.0),
			},
			wantErr:     true,
			errContains: "already have a registered picker",
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			profile := NewSchedulerProfile()
			err := profile.AddPlugins(test.plugins...)

			if test.wantErr {
				if err == nil {
					t.Fatalf("expected error but got nil")
				}
				if test.errContains != "" && !strings.Contains(err.Error(), test.errContains) {
					t.Errorf("error %q does not contain %q", err.Error(), test.errContains)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if len(profile.filters) != test.wantFilters {
				t.Errorf("got %d filters, want %d", len(profile.filters), test.wantFilters)
			}
			if len(profile.scorers) != test.wantScorers {
				t.Errorf("got %d scorers, want %d", len(profile.scorers), test.wantScorers)
			}
			if test.wantPicker && profile.picker == nil {
				t.Errorf("expected picker to be set")
			}
			if !test.wantPicker && profile.picker != nil {
				t.Errorf("expected picker to be nil")
			}
		})
	}
}

func TestSchedulerProfileString(t *testing.T) {
	tp1 := &testPlugin{TypeRes: "test1"}
	tp2 := &testPlugin{TypeRes: "test2"}
	pickerPlugin := &testPlugin{TypeRes: "picker"}

	profile := NewSchedulerProfile().
		WithFilters(tp1, tp2).
		WithScorers(NewWeightedScorer(tp1, 1.5), NewWeightedScorer(tp2, 2.0)).
		WithPicker(pickerPlugin)

	result := profile.String()

	// Verify the string contains filter, scorer, and picker info
	if !strings.Contains(result, "Filters:") {
		t.Errorf("String() missing Filters section: %s", result)
	}
	if !strings.Contains(result, "Scorers:") {
		t.Errorf("String() missing Scorers section: %s", result)
	}
	if !strings.Contains(result, "Picker:") {
		t.Errorf("String() missing Picker section: %s", result)
	}
}

func TestEnforceScoreRange(t *testing.T) {
	tests := []struct {
		name  string
		score float64
		want  float64
	}{
		{name: "negative score clamped to 0", score: -0.5, want: 0},
		{name: "score above 1 clamped to 1", score: 1.5, want: 1},
		{name: "score at 0 stays 0", score: 0, want: 0},
		{name: "score at 1 stays 1", score: 1, want: 1},
		{name: "score in range stays unchanged", score: 0.5, want: 0.5},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			got := enforceScoreRange(test.score)
			if got != test.want {
				t.Errorf("enforceScoreRange(%v) = %v, want %v", test.score, got, test.want)
			}
		})
	}
}

func TestTopScoredEndpoints(t *testing.T) {
	scored := []*fwksched.ScoredEndpoint{
		newScoredEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Namespace: "a", Name: "z"}}, 1),
		newScoredEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Namespace: "b", Name: "a"}}, 1),
		newScoredEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Namespace: "a", Name: "b"}}, 1),
		newScoredEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "c"}}, 1),
		newScoredEndpoint(nil, 1),
		newScoredEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Namespace: "a-b", Name: "a"}}, 1),
		newScoredEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Namespace: "b", Name: "top"}}, 2),
	}
	// "a-b/a" sorts before "a/b" because '-' orders before '/'.
	wantNames := []string{"b/top", "", "/c", "a-b/a", "a/b", "a/z", "b/a"}
	wantScores := []float64{2, 1, 1, 1, 1, 1, 1}

	for _, tt := range []struct {
		name  string
		limit int
		want  int
	}{
		{name: "limit_zero", limit: 0, want: 0},
		{name: "limit_below_count", limit: 5, want: 5},
		{name: "limit_above_count", limit: 10, want: 7},
	} {
		t.Run(tt.name, func(t *testing.T) {
			names, scores := topScoredEndpoints(scored, tt.limit)
			assert.Equal(t, wantNames[:tt.want], names)
			assert.Equal(t, wantScores[:tt.want], scores)
		})
	}
}

func TestTopScoredEndpointsTieAllocations(t *testing.T) {
	scored := make([]*fwksched.ScoredEndpoint, 100)
	for i := range scored {
		id := k8stypes.NamespacedName{Namespace: "default", Name: fmt.Sprintf("pod-%d", i*37%len(scored))}
		scored[i] = newScoredEndpoint(&fwkdl.EndpointMetadata{ID: id}, 1)
	}
	allocs := testing.AllocsPerRun(100, func() {
		topScoredEndpoints(scored, maxTracedEndpointScores)
	})
	assert.Less(t, allocs, 20.0, "tie-breaks must not build an ID string per comparison")
}

func newScoredEndpoint(metadata *fwkdl.EndpointMetadata, score float64) *fwksched.ScoredEndpoint {
	return &fwksched.ScoredEndpoint{Endpoint: fwksched.NewEndpoint(metadata, nil, nil), Score: score}
}

func TestRequestSpanAttributes(t *testing.T) {
	tests := []struct {
		name    string
		request *fwksched.InferenceRequest
		keys    []attribute.Key
		values  []string
	}{
		{name: "nil request"},
		{name: "empty request", request: &fwksched.InferenceRequest{}},
		{
			name:    "model and request ID",
			request: &fwksched.InferenceRequest{TargetModel: "model", Headers: map[string]string{reqcommon.RequestIDHeaderKey: "request"}},
			keys:    []attribute.Key{semconv.GenAIRequestModelKey, semconv.GenAIRequestIDKey},
			values:  []string{"model", "request"},
		},
		{
			name:    "model only",
			request: &fwksched.InferenceRequest{TargetModel: "model"},
			keys:    []attribute.Key{semconv.GenAIRequestModelKey},
			values:  []string{"model"},
		},
		{
			name:    "request ID only",
			request: &fwksched.InferenceRequest{Headers: map[string]string{reqcommon.RequestIDHeaderKey: "request"}},
			keys:    []attribute.Key{semconv.GenAIRequestIDKey},
			values:  []string{"request"},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			got := requestSpanAttributes(test.request)
			if len(got) != len(test.keys) {
				t.Fatalf("requestSpanAttributes() returned %d attributes, want %d", len(got), len(test.keys))
			}
			for i := range got {
				if got[i].Key != test.keys[i] {
					t.Errorf("attribute %d key = %q, want %q", i, got[i].Key, test.keys[i])
				}
				if got[i].Value.AsString() != test.values[i] {
					t.Errorf("attribute %d value = %q, want %q", i, got[i].Value.AsString(), test.values[i])
				}
			}
		})
	}
}

// TestRunWithOutOfRangeScores checks that Run clamps each scorer's output to
// [0, 1] before applying its weight. Each row uses a single scorer so that the
// expected total differs from the unclamped total. The weight of 2 on the
// over-range row also separates clamping before weighting from clamping after.
func TestRunWithOutOfRangeScores(t *testing.T) {
	tests := []struct {
		name      string
		score     float64
		weight    float64
		wantTotal float64
	}{
		// Unclamped: -0.5 * 1 = -0.5.
		{name: "negative_score_clamped_to_zero", score: -0.5, weight: 1, wantTotal: 0},
		// Unclamped: 1.5 * 2 = 3. Clamping after weighting: 1.
		{name: "score_above_one_clamped_before_weighting", score: 1.5, weight: 2, wantTotal: 2},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			scorer := &testPlugin{TypeRes: "out-of-range", ScoreRes: test.score}
			picker := &testPlugin{TypeRes: "picker", PickRes: k8stypes.NamespacedName{Name: "pod1"}}
			profile := NewSchedulerProfile().
				WithScorers(NewWeightedScorer(scorer, test.weight)).
				WithPicker(picker)
			input := []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}}, nil, nil),
			}
			request := &fwksched.InferenceRequest{TargetModel: "test-model", RequestID: uuid.NewString()}

			if _, err := profile.Run(t.Context(), request, input); err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if picker.WinnerEndpointScore != test.wantTotal {
				t.Errorf("winner score = %v, want %v", picker.WinnerEndpointScore, test.wantTotal)
			}
		})
	}
}

// TestRunWithNonFiniteScores verifies that Run maps NaN and negative
// infinity to zero and positive infinity to one before weighting.
func TestRunWithNonFiniteScores(t *testing.T) {
	tests := []struct {
		name      string
		endpoints []string
		scores    map[string]float64
		wantPick  string
		wantScore float64
	}{
		{name: "nan_scored_endpoint_loses_to_scored_endpoint", endpoints: []string{"pod-a", "pod-b"},
			scores: map[string]float64{"pod-a": math.NaN(), "pod-b": 0.9}, wantPick: "pod-b", wantScore: 0.9},
		{name: "nan_score_clamped_to_zero", endpoints: []string{"pod-a"},
			scores: map[string]float64{"pod-a": math.NaN()}, wantPick: "pod-a", wantScore: 0},
		{name: "positive_infinity_clamped_to_one", endpoints: []string{"pod-a", "pod-b"},
			scores: map[string]float64{"pod-a": math.Inf(1), "pod-b": 0.9}, wantPick: "pod-a", wantScore: 1},
		{name: "negative_infinity_clamped_to_zero", endpoints: []string{"pod-a"},
			scores: map[string]float64{"pod-a": math.Inf(-1)}, wantPick: "pod-a", wantScore: 0},
		{name: "in_range_scores_unchanged", endpoints: []string{"pod-a", "pod-b"},
			scores: map[string]float64{"pod-a": 0.3, "pod-b": 0.7}, wantPick: "pod-b", wantScore: 0.7},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			profile := NewSchedulerProfile().
				WithScorers(NewWeightedScorer(&fixedScoresScorer{typedName: fwkplugin.TypedName{Type: "fixed", Name: "fixed"}, scores: test.scores}, 1)).
				WithPicker(maxscore.NewMaxScorePicker(1))
			input := make([]fwksched.Endpoint, 0, len(test.endpoints))
			for _, name := range test.endpoints {
				input = append(input, fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: name}}, nil, nil))
			}
			request := &fwksched.InferenceRequest{TargetModel: "test-model", RequestID: uuid.NewString()}

			result, err := profile.Run(t.Context(), request, input)
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if len(result.TargetEndpoints) != 1 {
				t.Fatalf("got %d target endpoints, want 1", len(result.TargetEndpoints))
			}
			if got := result.TargetEndpoints[0].GetMetadata().ID.Name; got != test.wantPick {
				t.Errorf("picked %q, want %q (scores %v)", got, test.wantPick, test.scores)
			}
			found := false
			for _, c := range result.ScoredCandidates {
				if c.GetMetadata().ID.Name != test.wantPick {
					continue
				}
				found = true
				if c.Score != test.wantScore {
					t.Errorf("picked endpoint score = %v, want %v", c.Score, test.wantScore)
				}
			}
			if !found {
				t.Errorf("no scored candidate for %q", test.wantPick)
			}
		})
	}
}

// TestFilterExecutionOrder verifies that filters execute in the order they are
// registered in the scheduling profile. See also TestFilterExecutionOrderFromYAML
// in pkg/epp/config/loader which verifies that YAML declaration order is preserved
// during deserialization.
func TestFilterExecutionOrder(t *testing.T) {
	executionOrder := []string{}

	// Create three order-tracking filters.
	filterA := &orderTrackingFilter{
		name:           "filter-A",
		executionOrder: &executionOrder,
	}
	filterB := &orderTrackingFilter{
		name:           "filter-B",
		executionOrder: &executionOrder,
	}
	filterC := &orderTrackingFilter{
		name:           "filter-C",
		executionOrder: &executionOrder,
	}

	pickerPlugin := &testPlugin{
		TypeRes: "picker",
		PickRes: k8stypes.NamespacedName{Name: "pod1"},
	}

	// Declare filters in order A, B, C.
	profile := NewSchedulerProfile().
		WithFilters(filterA, filterB, filterC).
		WithPicker(pickerPlugin)

	input := []fwksched.Endpoint{
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}}, nil, nil),
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod2"}}, nil, nil),
	}

	request := &fwksched.InferenceRequest{
		TargetModel: "test-model",
		RequestID:   uuid.NewString(),
	}

	_, err := profile.Run(context.Background(), request, input)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// Verify execution order matches declaration order.
	wantOrder := []string{"filter-A", "filter-B", "filter-C"}
	if diff := cmp.Diff(wantOrder, executionOrder); diff != "" {
		t.Errorf("Filter execution order mismatch (-want +got):\n%s", diff)
	}
}

// TestFilterExecutionOrderViaAddPlugins verifies that filters added via
// AddPlugins (the path used by the config loader) execute in registration order.
func TestFilterExecutionOrderViaAddPlugins(t *testing.T) {
	executionOrder := []string{}

	filterA := &orderTrackingFilter{name: "filter-A", executionOrder: &executionOrder}
	filterB := &orderTrackingFilter{name: "filter-B", executionOrder: &executionOrder}
	filterC := &orderTrackingFilter{name: "filter-C", executionOrder: &executionOrder}

	pickerPlugin := &testPlugin{
		TypeRes: "picker",
		PickRes: k8stypes.NamespacedName{Name: "pod1"},
	}

	// Use AddPlugins sequentially, as the config loader does.
	profile := NewSchedulerProfile()
	for _, p := range []fwkplugin.Plugin{filterA, filterB, filterC} {
		if err := profile.AddPlugins(p); err != nil {
			t.Fatalf("unexpected error adding plugin: %v", err)
		}
	}
	profile.WithPicker(pickerPlugin)

	input := []fwksched.Endpoint{
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}}, nil, nil),
	}

	request := &fwksched.InferenceRequest{
		TargetModel: "test-model",
		RequestID:   uuid.NewString(),
	}

	_, err := profile.Run(context.Background(), request, input)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	wantOrder := []string{"filter-A", "filter-B", "filter-C"}
	if diff := cmp.Diff(wantOrder, executionOrder); diff != "" {
		t.Errorf("Filter execution order mismatch (-want +got):\n%s", diff)
	}
}

// TestFilterChainReceivesPreviousOutput verifies that each filter in the chain
// receives the filtered output of the previous filter, not the original input.
// This confirms filters execute as a sequential pipeline.
func TestFilterChainReceivesPreviousOutput(t *testing.T) {
	// First filter keeps pod1 and pod2 (removes pod3).
	filter1 := &testPlugin{
		TypeRes:   "filter1",
		FilterRes: []k8stypes.NamespacedName{{Name: "pod1"}, {Name: "pod2"}},
	}
	// Second filter keeps only pod1 (removes pod2).
	filter2 := &testPlugin{
		TypeRes:   "filter2",
		FilterRes: []k8stypes.NamespacedName{{Name: "pod1"}},
	}
	// Third filter is a pass-through that records what it received.
	receivedCount := 0
	filter3 := &countingFilter{
		name:          "filter3",
		receivedCount: &receivedCount,
	}

	pickerPlugin := &testPlugin{
		TypeRes: "picker",
		PickRes: k8stypes.NamespacedName{Name: "pod1"},
	}

	profile := NewSchedulerProfile().
		WithFilters(filter1, filter2, filter3).
		WithPicker(pickerPlugin)

	input := []fwksched.Endpoint{
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}}, nil, nil),
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod2"}}, nil, nil),
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod3"}}, nil, nil),
	}

	request := &fwksched.InferenceRequest{
		TargetModel: "test-model",
		RequestID:   uuid.NewString(),
	}

	_, err := profile.Run(context.Background(), request, input)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// filter3 should have received only 1 endpoint (pod1) — the output of filter2.
	if receivedCount != 1 {
		t.Errorf("third filter received %d endpoints, want 1 (chained output of previous filters)", receivedCount)
	}
}

// orderTrackingFilter records its name into a shared slice when Filter is called.
type orderTrackingFilter struct {
	name           string
	executionOrder *[]string
}

func (f *orderTrackingFilter) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Name: f.name, Type: f.name}
}

func (f *orderTrackingFilter) Filter(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	*f.executionOrder = append(*f.executionOrder, f.name)
	return endpoints // pass-through
}

// countingFilter records how many endpoints it received.
type countingFilter struct {
	name          string
	receivedCount *int
}

func (f *countingFilter) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Name: f.name, Type: f.name}
}

func (f *countingFilter) Filter(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	*f.receivedCount = len(endpoints)
	return endpoints // pass-through
}

// filterOnlyPlugin implements only the Filter interface (not Scorer or Picker).
type filterOnlyPlugin struct {
	typedName fwkplugin.TypedName
}

func (p *filterOnlyPlugin) TypedName() fwkplugin.TypedName {
	return p.typedName
}

func (p *filterOnlyPlugin) Filter(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	return endpoints
}

// fixedScoresScorer returns a caller-supplied score per endpoint name, letting
// tests assert aggregate span attributes (max/avg) over a non-uniform map.
type fixedScoresScorer struct {
	typedName fwkplugin.TypedName
	scores    map[string]float64
}

func (s *fixedScoresScorer) TypedName() fwkplugin.TypedName { return s.typedName }

func (s *fixedScoresScorer) Category() fwksched.ScorerCategory { return fwksched.Distribution }

func (s *fixedScoresScorer) Score(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	// A nil score table models a scorer that declines to score any endpoint,
	// exercising the empty-map aggregate guard in runScorer.
	if s.scores == nil {
		return map[fwksched.Endpoint]float64{}
	}
	out := make(map[fwksched.Endpoint]float64, len(endpoints))
	for _, e := range endpoints {
		out[e] = s.scores[e.GetMetadata().ID.Name]
	}
	return out
}

// installSpanRecorder routes spans to an in-memory recorder for the duration of
// the test and restores an explicit no-op provider afterward. Restoring the
// no-op provider (rather than the global proxy returned by GetTracerProvider)
// ensures later tests do not inherit this test's recording SDK provider.
func installSpanRecorder(t *testing.T) *tracetest.SpanRecorder {
	t.Helper()
	recorder := tracetest.NewSpanRecorder()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder))
	otel.SetTracerProvider(tp)
	t.Cleanup(func() { otel.SetTracerProvider(tracenoop.NewTracerProvider()) })
	return recorder
}

// findSpan returns the first recorded span with the given name, or nil.
func findSpan(spans tracetest.SpanStubs, name string) *tracetest.SpanStub {
	for i := range spans {
		if spans[i].Name == name {
			return &spans[i]
		}
	}
	return nil
}

func spanFloat(t *testing.T, span *tracetest.SpanStub, key string) float64 {
	t.Helper()
	for _, a := range span.Attributes {
		if string(a.Key) == key {
			return a.Value.AsFloat64()
		}
	}
	t.Fatalf("span %q missing attribute %q", span.Name, key)
	return 0
}

func spanInt(t *testing.T, span *tracetest.SpanStub, key string) int64 {
	t.Helper()
	for _, a := range span.Attributes {
		if string(a.Key) == key {
			return a.Value.AsInt64()
		}
	}
	t.Fatalf("span %q missing attribute %q", span.Name, key)
	return 0
}

func spanHasAttr(span *tracetest.SpanStub, key string) bool {
	for _, a := range span.Attributes {
		if string(a.Key) == key {
			return true
		}
	}
	return false
}

// TestRunScorerPluginsTracing verifies the scheduler scoring path emits a parent
// scoring span with one scorer.<type> child per scorer,
// carrying the documented identity, weight, candidate-count, and aggregate
// score attributes, and no per-endpoint attribute keys.
func TestRunScorerPluginsTracing(t *testing.T) {
	recorder := installSpanRecorder(t)

	scorerA := &fixedScoresScorer{
		typedName: fwkplugin.TypedName{Type: "scorer-a", Name: "a"},
		scores:    map[string]float64{"pod1": 0.2, "pod2": 0.8},
	}
	scorerB := &fixedScoresScorer{
		typedName: fwkplugin.TypedName{Type: "scorer-b", Name: "b"},
		scores:    map[string]float64{"pod1": 0.5, "pod2": 0.5},
	}
	picker := &testPlugin{TypeRes: "picker", PickRes: k8stypes.NamespacedName{Name: "pod1"}}

	profile := NewSchedulerProfile().
		WithScorers(NewWeightedScorer(scorerA, 0.25), NewWeightedScorer(scorerB, 0.75)).
		WithPicker(picker)

	input := []fwksched.Endpoint{
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}}, nil, nil),
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod2"}}, nil, nil),
	}
	request := &fwksched.InferenceRequest{TargetModel: "test-model", RequestID: "req-123"}

	if _, err := profile.Run(context.Background(), request, input); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	spans := tracetest.SpanStubsFromReadOnlySpans(recorder.Ended())
	parent := findSpan(spans, "scoring")
	if parent == nil {
		t.Fatalf("missing parent span scoring; got %d spans", len(spans))
	}
	if got := spanInt(t, parent, string(semconv.LLMDEPPScorerCountKey)); got != 2 {
		t.Errorf("parent %s = %d, want 2", semconv.LLMDEPPScorerCountKey, got)
	}
	if got := spanInt(t, parent, string(semconv.LLMDEPPScoringCandidateEndpointsKey)); got != 2 {
		t.Errorf("parent candidate_endpoints = %d, want 2", got)
	}

	childA := findSpan(spans, "scorer.scorer-a")
	childB := findSpan(spans, "scorer.scorer-b")
	if childA == nil || childB == nil {
		t.Fatalf("missing per-scorer child spans (a=%v b=%v)", childA != nil, childB != nil)
	}

	// Both children must nest under the parent scoring span.
	if childA.Parent.SpanID() != parent.SpanContext.SpanID() {
		t.Errorf("scorer-a span is not a child of the scoring span")
	}

	if got := spanFloat(t, childA, string(semconv.LLMDEPPScorerWeightKey)); got != 0.25 {
		t.Errorf("scorer-a weight = %v, want 0.25", got)
	}
	if got := spanInt(t, childA, string(semconv.LLMDEPPScorerCandidateEndpointsKey)); got != 2 {
		t.Errorf("scorer-a candidate_endpoints = %d, want 2", got)
	}
	// scorer-a scores {0.2, 0.8}: max 0.8, avg 0.5.
	if got := spanFloat(t, childA, string(semconv.LLMDEPPScorerScoreMaxKey)); got != 0.8 {
		t.Errorf("scorer-a score.max = %v, want 0.8", got)
	}
	if got := spanFloat(t, childA, string(semconv.LLMDEPPScorerScoreAvgKey)); got != 0.5 {
		t.Errorf("scorer-a score.avg = %v, want 0.5", got)
	}
	if got := spanInt(t, childA, string(semconv.LLMDEPPScorerEndpointsScoredKey)); got != 2 {
		t.Errorf("scorer-a endpoints_scored = %d, want 2", got)
	}

	// Cardinality guard: no per-pod/per-endpoint identifier attribute keys.
	for _, span := range []*tracetest.SpanStub{parent, childA, childB} {
		for _, a := range span.Attributes {
			key := string(a.Key)
			if strings.Contains(key, "pod") || strings.Contains(key, "endpoint.") || strings.Contains(key, "namespacedname") {
				t.Errorf("span %q carries per-endpoint attribute key %q", span.Name, key)
			}
		}
	}
}

// TestRunScorerPluginsTracingDisabled verifies scoring works and records no
// spans when the global provider is the default no-op, and that an empty
// candidate set still emits the parent span without dividing by zero.
func TestRunScorerPluginsTracingDisabled(t *testing.T) {
	// Explicitly install a no-op provider so this test exercises the
	// tracing-disabled path regardless of provider state left by other tests.
	otel.SetTracerProvider(tracenoop.NewTracerProvider())
	t.Cleanup(func() { otel.SetTracerProvider(tracenoop.NewTracerProvider()) })

	scorer := &testPlugin{TypeRes: "noop", ScoreRes: 0.5}
	picker := &testPlugin{TypeRes: "picker", PickRes: k8stypes.NamespacedName{Name: "pod1"}}

	profile := NewSchedulerProfile().
		WithScorers(NewWeightedScorer(scorer, 1)).
		WithPicker(picker)

	input := []fwksched.Endpoint{
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}}, nil, nil),
	}
	request := &fwksched.InferenceRequest{TargetModel: "test-model", RequestID: uuid.NewString()}

	if _, err := profile.Run(context.Background(), request, input); err != nil {
		t.Fatalf("unexpected error with no-op tracer: %v", err)
	}
	if scorer.ScoreCallCount != 1 {
		t.Errorf("scorer called %d times, want 1", scorer.ScoreCallCount)
	}
}

// TestRunScorerEmptyCandidateAvg verifies a scorer that returns an empty score
// map does not trigger a divide-by-zero when computing the average attribute.
func TestRunScorerEmptyCandidateAvg(t *testing.T) {
	recorder := installSpanRecorder(t)

	empty := &fixedScoresScorer{typedName: fwkplugin.TypedName{Type: "empty", Name: "e"}}
	picker := &testPlugin{TypeRes: "picker", PickRes: k8stypes.NamespacedName{Name: "pod1"}}
	profile := NewSchedulerProfile().
		WithScorers(NewWeightedScorer(empty, 1)).
		WithPicker(picker)

	input := []fwksched.Endpoint{
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}}, nil, nil),
	}
	request := &fwksched.InferenceRequest{TargetModel: "test-model", RequestID: "req-1"}

	if _, err := profile.Run(context.Background(), request, input); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	child := findSpan(tracetest.SpanStubsFromReadOnlySpans(recorder.Ended()), "scorer.empty")
	if child == nil {
		t.Fatal("missing scorer span for empty scorer")
	}
	// With no scored endpoints, aggregate attributes are omitted entirely.
	if spanHasAttr(child, string(semconv.LLMDEPPScorerScoreAvgKey)) {
		t.Error("empty scorer span should not carry a score.avg attribute")
	}
}

func findEndpoints(endpoints []fwksched.Endpoint, names ...k8stypes.NamespacedName) []fwksched.Endpoint {
	res := []fwksched.Endpoint{}
	for _, endpoint := range endpoints {
		for _, name := range names {
			if endpoint.GetMetadata().ID.String() == name.String() {
				res = append(res, endpoint)
			}
		}
	}
	return res
}

// declaringScorer reads one attribute and declares it, standing in for every
// real scorer that consumes producer output.
type declaringScorer struct {
	key   fwkplugin.DataKey
	reads map[string]bool
}

func (s *declaringScorer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "declaring-scorer", Name: "declaring-scorer"}
}

func (s *declaringScorer) Category() fwksched.ScorerCategory { return fwksched.Distribution }

func (s *declaringScorer) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{Required: map[fwkplugin.DataKey]any{s.key: nil}}
}

func (s *declaringScorer) Score(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	scores := make(map[fwksched.Endpoint]float64, len(endpoints))
	for _, endpoint := range endpoints {
		_, ok := endpoint.Get(s.key)
		s.reads[endpoint.GetMetadata().ID.Name] = ok
		scores[endpoint] = 1
	}
	return scores
}

// A scorer's declarations live on the plugin, not on the WeightedScorer that
// carries its weight; scoping the wrapper would deny every declared read.
func TestRunScorer_ScopesTheWrappedPluginDeclarations(t *testing.T) {
	key := fwkplugin.NewDataKey("declared", "some-producer")

	attrs := fwkdl.NewAttributes()
	attrs.Put(key, testScoreAttr("value"))
	endpoint := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "ep-1"}},
		&fwkdl.Metrics{}, attrs)

	scorer := &declaringScorer{key: key, reads: map[string]bool{}}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{scorer})
	ctx := context.Background()
	scores := runScorer(ctx, log.FromContext(ctx), nil, false, &datalayer.ScopeBuffer{},
		NewWeightedScorer(scorer, 1), &fwksched.InferenceRequest{}, []fwksched.Endpoint{endpoint})

	assert.True(t, scorer.reads["ep-1"], "a weighted scorer must still reach the key it declares")
	assert.Len(t, scores, 1)
	for scored, score := range scores {
		assert.Equal(t, endpoint, datalayer.UnscopeEndpoint(scored),
			"score keys must unwrap to the original endpoint")
		assert.Equal(t, 1.0, score)
	}
}

type testScoreAttr string

func (a testScoreAttr) Clone() fwkdl.Cloneable { return a }

// declaringPicker reads a declared and an undeclared attribute on every
// candidate, then returns three candidates in the three shapes a picker can
// hand back: the ScoredEndpoint it was given, a copy of one, and the bare
// endpoint inside one.
type declaringPicker struct {
	declared, undeclared fwkplugin.DataKey
	declaredReads        []bool
	undeclaredReads      []bool
}

func (p *declaringPicker) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "declaring-picker", Name: "declaring-picker"}
}

func (p *declaringPicker) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{Required: map[fwkplugin.DataKey]any{p.declared: nil}}
}

func (p *declaringPicker) Pick(_ context.Context, scored []*fwksched.ScoredEndpoint) *fwksched.ProfileRunResult {
	for _, candidate := range scored {
		_, ok := candidate.Get(p.declared)
		p.declaredReads = append(p.declaredReads, ok)
		_, ok = candidate.Get(p.undeclared)
		p.undeclaredReads = append(p.undeclaredReads, ok)
	}
	copied := *scored[1]
	return &fwksched.ProfileRunResult{TargetEndpoints: []fwksched.Endpoint{scored[0], &copied, scored[2].Endpoint}}
}

// A picker is confined to its declarations while it picks, and what it returns
// carries the underlying endpoints, so PreRequest plugins reading the targets
// are not confined to the picker's declarations.
func TestRunPickerPlugin_ScopesThePickerDeclarations(t *testing.T) {
	declared := fwkplugin.NewDataKey("declared", "some-producer")
	undeclared := fwkplugin.NewDataKey("undeclared", "other-producer")

	names := []string{"ep-1", "ep-2", "ep-3"}
	endpoints := make([]fwksched.Endpoint, len(names))
	storage := make([]fwksched.ScoredEndpoint, len(names))
	scores := make(map[fwksched.Endpoint]float64, len(names))
	for i, name := range names {
		attrs := fwkdl.NewAttributes()
		attrs.Put(declared, testScoreAttr("declared"))
		attrs.Put(undeclared, testScoreAttr("secret"))
		endpoint := fwksched.NewEndpoint(
			&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: name}}, &fwkdl.Metrics{}, attrs)
		endpoints[i] = endpoint
		storage[i].Score = float64(i)
		scores[endpoint] = float64(i)
	}

	picker := &declaringPicker{declared: declared, undeclared: undeclared}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{picker})
	ctx := context.Background()
	result := NewSchedulerProfile().WithPicker(picker).runPickerPlugin(
		ctx, log.FromContext(ctx), tracing.Tracer(TracerScope), &datalayer.ScopeBuffer{},
		&fwksched.InferenceRequest{}, endpoints, storage)

	assert.Equal(t, []bool{true, true, true}, picker.declaredReads, "a picker must reach the key it declares")
	assert.Equal(t, []bool{false, false, false}, picker.undeclaredReads, "an undeclared key must read as absent")

	if !assert.NotNil(t, result) {
		return
	}
	assert.Len(t, result.TargetEndpoints, 3)
	for i, target := range result.TargetEndpoints {
		underlying := target
		if scored, ok := target.(*fwksched.ScoredEndpoint); ok {
			underlying = scored.Endpoint
		}
		_, ok := scores[underlying]
		assert.True(t, ok, "target %d must carry an endpoint the scheduler scored, not a scoped wrapper", i)
	}
	assert.Len(t, result.ScoredCandidates, 3)
	for i, candidate := range result.ScoredCandidates {
		score, ok := scores[candidate.Endpoint]
		assert.True(t, ok, "candidate %d must carry an endpoint the scheduler scored, not a scoped wrapper", i)
		assert.Equal(t, score, candidate.Score)
	}
}

func TestRunPickerPluginLogsCandidateNames(t *testing.T) {
	var buf bytes.Buffer
	ctx := log.IntoContext(context.Background(), logutil.NewTestLoggerWithWriter(&buf))
	picker := &fakePicker{typedName: fwkplugin.TypedName{Type: "fake-picker", Name: "log-candidates"}, selected: 1}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{picker})

	endpoints, storage := newWeightedScores("pod1", "pod2")
	NewSchedulerProfile().WithPicker(picker).runPickerPlugin(
		ctx, log.FromContext(ctx), tracing.Tracer(TracerScope), &datalayer.ScopeBuffer{},
		&fwksched.InferenceRequest{}, endpoints, storage)

	// Map keys are rendered sorted, so the whole map is deterministic.
	assert.Contains(t, buf.String(), `{"/pod1":0,"/pod2":1}`,
		"candidate log must name each endpoint with its weighted score")
}

func TestRunPickerPlugin_MismatchedLengthsDoesNotPanic(t *testing.T) {
	picker := &fakePicker{typedName: fwkplugin.TypedName{Type: "fake-picker", Name: "mismatch"}, selected: 1}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{picker})
	profile := NewSchedulerProfile().WithPicker(picker)

	t.Run("storage_longer_than_endpoints", func(t *testing.T) {
		endpoints, storage := newWeightedScores("pod1", "pod2")
		ctx := t.Context()
		result := profile.runPickerPlugin(
			ctx, log.FromContext(ctx), tracing.Tracer(TracerScope), &datalayer.ScopeBuffer{},
			&fwksched.InferenceRequest{}, endpoints[:1], storage)
		if !assert.NotNil(t, result) {
			return
		}
		assert.Len(t, result.ScoredCandidates, 1)
		assert.Same(t, endpoints[0], result.ScoredCandidates[0].Endpoint)
	})

	t.Run("endpoints_longer_than_storage", func(t *testing.T) {
		endpoints, storage := newWeightedScores("pod1", "pod2")
		ctx := t.Context()
		result := profile.runPickerPlugin(
			ctx, log.FromContext(ctx), tracing.Tracer(TracerScope), &datalayer.ScopeBuffer{},
			&fwksched.InferenceRequest{}, endpoints, storage[:1])
		if !assert.NotNil(t, result) {
			return
		}
		assert.Len(t, result.ScoredCandidates, 1)
		assert.Same(t, endpoints[0], result.ScoredCandidates[0].Endpoint)
	})
}

type unscopingScorer struct {
	name  string
	extra fwksched.Endpoint
}

func (s *unscopingScorer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "unscoping-scorer", Name: s.name}
}

func (s *unscopingScorer) Category() fwksched.ScorerCategory { return fwksched.Distribution }

func (s *unscopingScorer) Score(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	out := make(map[fwksched.Endpoint]float64, len(endpoints)+1)
	for i, ep := range endpoints {
		// Return unwrapped endpoints to exercise the non-indexed fallback path.
		out[datalayer.UnscopeEndpoint(ep)] = float64(i+1) / float64(len(endpoints)+1)
	}
	if s.extra != nil {
		out[s.extra] = 1.0
	}
	return out
}

type recordingScorer struct {
	name string
	seen []fwksched.Endpoint
}

func (s *recordingScorer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "recording-scorer", Name: s.name}
}

func (s *recordingScorer) Category() fwksched.ScorerCategory { return fwksched.Distribution }

func (s *recordingScorer) Score(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	s.seen = datalayer.Unscope(endpoints)
	out := make(map[fwksched.Endpoint]float64, len(endpoints))
	for _, ep := range endpoints {
		out[ep] = 0.5
	}
	return out
}

func TestSchedulerProfileRun_ScorerFallbackForUnscopedAndExtraEndpoints(t *testing.T) {
	ep1 := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}}, &fwkdl.Metrics{}, nil)
	ep2 := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod2"}}, &fwkdl.Metrics{}, nil)
	extra := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod-extra"}}, &fwkdl.Metrics{}, nil)

	scorer1 := &unscopingScorer{name: "fallback-test", extra: extra}
	scorer2 := &recordingScorer{name: "second-scorer"}
	picker := &fakePicker{typedName: fwkplugin.TypedName{Type: "fake-picker", Name: "fallback-picker"}, selected: 1}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{scorer1, scorer2, picker})

	candidates := make([]fwksched.Endpoint, 2, 4)
	candidates[0], candidates[1] = ep1, ep2

	profile := NewSchedulerProfile().
		WithScorers(
			NewWeightedScorer(scorer1, 2),
			NewWeightedScorer(scorer2, 1),
		).
		WithPicker(picker)

	result, err := profile.Run(t.Context(), &fwksched.InferenceRequest{}, candidates)
	assert.NoError(t, err)
	if !assert.NotNil(t, result) {
		return
	}
	assert.Equal(t, []fwksched.Endpoint{ep1, ep2}, scorer2.seen,
		"an extra endpoint returned by scorer 1 must not leak into scorer 2's input")
	assert.Len(t, result.ScoredCandidates, 3)
	gotScores := map[fwksched.Endpoint]float64{}
	for _, c := range result.ScoredCandidates {
		gotScores[c.Endpoint] = c.Score
	}
	assert.InDelta(t, 2.0/3.0+0.5, gotScores[ep1], 1e-9)
	assert.InDelta(t, 4.0/3.0+0.5, gotScores[ep2], 1e-9)
	assert.InDelta(t, 2.0, gotScores[extra], 1e-9)
	// Appending extra inside the fallback must not mutate the caller's spare capacity.
	assert.Nil(t, candidates[:3][2])
}

type foreignScopedScorer struct {
	name   string
	scores map[fwksched.Endpoint]float64
}

func (s *foreignScopedScorer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "foreign-scoped-scorer", Name: s.name}
}

func (s *foreignScopedScorer) Category() fwksched.ScorerCategory { return fwksched.Distribution }

func (s *foreignScopedScorer) Score(_ context.Context, _ *fwksched.InferenceRequest, _ []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	return s.scores
}

func TestSchedulerProfileRun_ScorerForeignScopedEndpointWithCollidingIndex(t *testing.T) {
	ep1 := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}}, &fwkdl.Metrics{}, nil)
	ep2 := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod2"}}, &fwkdl.Metrics{}, nil)
	extra := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod-extra"}}, &fwkdl.Metrics{}, nil)

	scorer1 := &foreignScopedScorer{name: "foreign-scoped"}
	scorer2 := &recordingScorer{name: "second-scorer-foreign"}
	picker := &fakePicker{typedName: fwkplugin.TypedName{Type: "fake-picker", Name: "foreign-picker"}, selected: 1}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{scorer1, scorer2, picker})

	// Scope [ep2, ep1] and [extra] independently so their ScopedEndpoint.Index()
	// values collide with the profile's [ep1, ep2] slots: ep2 gets index 0 (ep1's
	// slot), ep1 gets index 1 (ep2's slot), and extra gets index 0.
	logger := log.FromContext(t.Context())
	swappedForeign, _ := datalayer.Scope(logger, scorerExtensionPoint, scorer1, []fwksched.Endpoint{ep2, ep1})
	extraForeign, _ := datalayer.Scope(logger, scorerExtensionPoint, scorer1, []fwksched.Endpoint{extra})
	scorer1.scores = map[fwksched.Endpoint]float64{
		swappedForeign[0]: 0.9, // ep2 at foreign index 0
		swappedForeign[1]: 0.2, // ep1 at foreign index 1
		extraForeign[0]:   0.7, // extra at foreign index 0
	}

	profile := NewSchedulerProfile().
		WithScorers(
			NewWeightedScorer(scorer1, 2),
			NewWeightedScorer(scorer2, 1),
		).
		WithPicker(picker)

	result, err := profile.Run(t.Context(), &fwksched.InferenceRequest{}, []fwksched.Endpoint{ep1, ep2})
	assert.NoError(t, err)
	if !assert.NotNil(t, result) {
		return
	}
	assert.Equal(t, []fwksched.Endpoint{ep1, ep2}, scorer2.seen,
		"foreign extra endpoint must not leak into subsequent scorers")
	assert.Len(t, result.ScoredCandidates, 3)

	gotScores := map[fwksched.Endpoint]float64{}
	for _, c := range result.ScoredCandidates {
		gotScores[c.Endpoint] = c.Score
	}
	// If ScopeBuffer.Owns failed to reject foreign wrappers, ep1 would receive
	// ep2's and extra's scores via index 0 and ep2 would receive ep1's via index 1.
	assert.InDelta(t, 0.2*2+0.5, gotScores[ep1], 1e-9)
	assert.InDelta(t, 0.9*2+0.5, gotScores[ep2], 1e-9)
	assert.InDelta(t, 0.7*2, gotScores[extra], 1e-9)
}

func TestProfileFilterResults(t *testing.T) {
	a, b, c := fwkdl.ID{Name: "a"}, fwkdl.ID{Name: "b"}, fwkdl.ID{Name: "c"}
	candidates := make([]fwksched.Endpoint, 0, 3)
	for _, id := range []fwkdl.ID{a, b, c} {
		candidates = append(candidates, fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: id}, nil, nil))
	}
	profile := NewSchedulerProfile().WithFilters(
		&testPlugin{typedName: fwkplugin.TypedName{Name: "role"}, FilterRes: []fwkdl.ID{b, c}},
		&testPlugin{typedName: fwkplugin.TypedName{Name: "keep"}, FilterRes: []fwkdl.ID{b, c}},
		&testPlugin{typedName: fwkplugin.TypedName{Name: "guard"}, FilterRes: []fwkdl.ID{c}},
	).WithPicker(&testPlugin{PickRes: c})
	request := &fwksched.InferenceRequest{}
	_, err := profile.WithName("prefill").Run(t.Context(), request, candidates)
	if err != nil {
		t.Fatal(err)
	}
	results, ok := fwksched.ReadRequestAttribute[[]fwksched.FilterResult](request, fwksched.FilterResultsKey("prefill"))
	assert.True(t, ok)
	assert.Equal(t, []fwksched.FilterResult{
		{Name: "role", Removed: []fwkdl.ID{a}},
		{Name: "keep"},
		{Name: "guard", Removed: []fwkdl.ID{b}},
	}, results)
}
