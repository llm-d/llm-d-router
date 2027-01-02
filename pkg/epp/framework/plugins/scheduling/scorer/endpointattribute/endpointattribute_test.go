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

package endpointattribute

import (
	"context"
	"encoding/json"
	"math"
	"strconv"
	"strings"
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	filterendpointattribute "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/endpointattribute"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker/maxscore"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
)

const testAttributeKey = "custom.queue_depth"

func TestEndpointAttributeScorerFactory(t *testing.T) {
	tests := []struct {
		name       string
		parameters string
		wantErr    string
	}{
		{
			name: "valid lower_is_better with defaulted adaptive range",
			parameters: `{"attributeKey": "custom.queue_depth",
				"algorithm": {"type": "linear_lower_is_better"}}`,
		},
		{
			name: "attributeKey and producer set separately",
			parameters: `{"attributeKey": "GPUUtilization", "producer": "dcgm-extractor",
				"algorithm": {"type": "linear_lower_is_better"}}`,
		},
		{
			// Guards the silent regression: the combined spelling built a key
			// matching nothing, so the scorer returned zero for every endpoint.
			name: "combined AttributeKey/Producer spelling is rejected",
			parameters: `{"attributeKey": "GPUUtilization/dcgm-extractor",
				"algorithm": {"type": "linear_lower_is_better"}}`,
			wantErr: `split it into attributeKey: "GPUUtilization" and producer: "dcgm-extractor"`,
		},
		{
			name: "explicit empty producer allows a slash in the attribute name",
			parameters: `{"attributeKey": "llm-d.ai/multicluster-queue-size", "producer": "",
				"algorithm": {"type": "linear_lower_is_better"}}`,
		},
		{
			name: "valid higher_is_better with explicit adaptive range",
			parameters: `{"attributeKey": "custom.tokens_per_second",
				"algorithm": {"type": "linear_higher_is_better",
					"normalization": {"adaptiveRange": {}}}}`,
		},
		{
			name: "valid fixed range",
			parameters: `{"attributeKey": "custom.kv_cache_utilization",
				"algorithm": {"type": "linear_lower_is_better",
					"normalization": {"fixedRange": {"min": 0, "max": 1}}}}`,
		},
		{
			name:       "missing attributeKey",
			parameters: `{"algorithm": {"type": "linear_lower_is_better"}}`,
			wantErr:    "attributeKey",
		},
		{
			name:       "missing algorithm type",
			parameters: `{"attributeKey": "custom.queue_depth"}`,
			wantErr:    "algorithm.type",
		},
		{
			name: "unsupported algorithm type",
			parameters: `{"attributeKey": "custom.queue_depth",
				"algorithm": {"type": "log_lower_is_better"}}`,
			wantErr: "algorithm.type",
		},
		{
			name: "both normalization strategies set",
			parameters: `{"attributeKey": "custom.queue_depth",
				"algorithm": {"type": "linear_lower_is_better",
					"normalization": {"fixedRange": {"min": 0, "max": 1}, "adaptiveRange": {}}}}`,
			wantErr: "at most one normalization strategy",
		},
		{
			name: "fixed range with min not less than max",
			parameters: `{"attributeKey": "custom.queue_depth",
				"algorithm": {"type": "linear_lower_is_better",
					"normalization": {"fixedRange": {"min": 1, "max": 1}}}}`,
			wantErr: "min < max",
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			decoder := json.NewDecoder(strings.NewReader(test.parameters))
			plugin, err := EndpointAttributeScorerFactory("test-scorer", decoder, nil)
			if test.wantErr != "" {
				require.Error(t, err)
				assert.Contains(t, err.Error(), test.wantErr)
				return
			}
			require.NoError(t, err)
			assert.Equal(t, EndpointAttributeScorerType, plugin.TypedName().Type)
			assert.Equal(t, "test-scorer", plugin.TypedName().Name)
		})
	}
}

func newEndpointWithValue(value float64) fwksched.Endpoint {
	attrs := fwkdl.NewAttributes()
	attrs.Put(attrmetrics.ScalarMetricDataKey(testAttributeKey), attrmetrics.ScalarMetricValue(value))
	return fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, &fwkdl.Metrics{}, attrs)
}

func newEndpointWithoutValue() fwksched.Endpoint {
	return fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, &fwkdl.Metrics{}, nil)
}

func TestEndpointAttributeScorerScoreAdaptiveRange(t *testing.T) {
	tests := []struct {
		name           string
		algorithmType  string
		endpoints      []fwksched.Endpoint
		expectedScores map[int]float64 // endpoint index to expected score
	}{
		{
			name:          "lower_is_better",
			algorithmType: AlgorithmLinearLowerIsBetter,
			endpoints: []fwksched.Endpoint{
				newEndpointWithValue(10),
				newEndpointWithValue(5),
				newEndpointWithValue(0),
			},
			expectedScores: map[int]float64{
				0: 0.0,
				1: 0.5,
				2: 1.0,
			},
		},
		{
			name:          "higher_is_better",
			algorithmType: AlgorithmLinearHigherIsBetter,
			endpoints: []fwksched.Endpoint{
				newEndpointWithValue(10),
				newEndpointWithValue(5),
				newEndpointWithValue(0),
			},
			expectedScores: map[int]float64{
				0: 1.0,
				1: 0.5,
				2: 0.0,
			},
		},
		{
			name:          "equal values get neutral score",
			algorithmType: AlgorithmLinearLowerIsBetter,
			endpoints: []fwksched.Endpoint{
				newEndpointWithValue(7),
				newEndpointWithValue(7),
			},
			expectedScores: map[int]float64{
				0: 1.0,
				1: 1.0,
			},
		},
		{
			name:          "endpoint missing the attribute scores zero",
			algorithmType: AlgorithmLinearLowerIsBetter,
			endpoints: []fwksched.Endpoint{
				newEndpointWithValue(10),
				newEndpointWithoutValue(),
				newEndpointWithValue(0),
			},
			expectedScores: map[int]float64{
				0: 0.0,
				1: 0.0,
				2: 1.0,
			},
		},
		{
			name:          "all endpoints missing the attribute score zero",
			algorithmType: AlgorithmLinearLowerIsBetter,
			endpoints: []fwksched.Endpoint{
				newEndpointWithoutValue(),
				newEndpointWithoutValue(),
			},
			expectedScores: map[int]float64{
				0: 0.0,
				1: 0.0,
			},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			scorer, err := NewEndpointAttributeScorer("test-scorer", parameters{
				AttributeKey: testAttributeKey,
				Algorithm: algorithmParameters{
					Type: test.algorithmType,
				},
			})
			require.NoError(t, err)

			scores := scorer.Score(context.Background(), &fwksched.InferenceRequest{}, test.endpoints)

			for i, endpoint := range test.endpoints {
				assert.InDelta(t, test.expectedScores[i], scores[endpoint], 0.0001,
					"endpoint %d should have score %f", i, test.expectedScores[i])
			}
		})
	}
}

func TestEndpointAttributeScorerScoreFixedRange(t *testing.T) {
	tests := []struct {
		name           string
		algorithmType  string
		min            float64
		max            float64
		endpoints      []fwksched.Endpoint
		expectedScores map[int]float64 // endpoint index to expected score
	}{
		{
			name:          "lower_is_better",
			algorithmType: AlgorithmLinearLowerIsBetter,
			min:           0,
			max:           10,
			endpoints: []fwksched.Endpoint{
				newEndpointWithValue(10),
				newEndpointWithValue(5),
				newEndpointWithValue(0),
			},
			expectedScores: map[int]float64{
				0: 0.0,
				1: 0.5,
				2: 1.0,
			},
		},
		{
			name:          "higher_is_better",
			algorithmType: AlgorithmLinearHigherIsBetter,
			min:           0,
			max:           10,
			endpoints: []fwksched.Endpoint{
				newEndpointWithValue(10),
				newEndpointWithValue(5),
				newEndpointWithValue(0),
			},
			expectedScores: map[int]float64{
				0: 1.0,
				1: 0.5,
				2: 0.0,
			},
		},
		{
			name:          "equal values score by range position, not neutrally",
			algorithmType: AlgorithmLinearLowerIsBetter,
			min:           0,
			max:           10,
			endpoints: []fwksched.Endpoint{
				newEndpointWithValue(7),
				newEndpointWithValue(7),
			},
			expectedScores: map[int]float64{
				0: 0.3,
				1: 0.3,
			},
		},
		{
			name:          "values outside the range are clamped",
			algorithmType: AlgorithmLinearLowerIsBetter,
			min:           0,
			max:           10,
			endpoints: []fwksched.Endpoint{
				newEndpointWithValue(15),
				newEndpointWithValue(-5),
			},
			expectedScores: map[int]float64{
				0: 0.0,
				1: 1.0,
			},
		},
		{
			name:          "endpoint missing the attribute scores zero",
			algorithmType: AlgorithmLinearHigherIsBetter,
			min:           0,
			max:           10,
			endpoints: []fwksched.Endpoint{
				newEndpointWithValue(10),
				newEndpointWithoutValue(),
			},
			expectedScores: map[int]float64{
				0: 1.0,
				1: 0.0,
			},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			scorer, err := NewEndpointAttributeScorer("test-scorer", parameters{
				AttributeKey: testAttributeKey,
				Algorithm: algorithmParameters{
					Type: test.algorithmType,
					Normalization: normalizationParameters{
						FixedRange: &fixedRangeParameters{Min: test.min, Max: test.max},
					},
				},
			})
			require.NoError(t, err)

			scores := scorer.Score(context.Background(), &fwksched.InferenceRequest{}, test.endpoints)

			for i, endpoint := range test.endpoints {
				assert.InDelta(t, test.expectedScores[i], scores[endpoint], 0.0001,
					"endpoint %d should have score %f", i, test.expectedScores[i])
			}
		})
	}
}

func namedEp(name string, val ...float64) fwksched.Endpoint {
	meta := &fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: name}}
	if len(val) == 0 {
		return fwksched.NewEndpoint(meta, &fwkdl.Metrics{}, nil)
	}
	attrs := fwkdl.NewAttributes()
	attrs.Put(attrmetrics.ScalarMetricDataKey(testAttributeKey), attrmetrics.ScalarMetricValue(val[0]))
	return fwksched.NewEndpoint(meta, &fwkdl.Metrics{}, attrs)
}

func newTestPolicyScorer(t *testing.T, name, policy, algType string, fixed *fixedRangeParameters) *EndpointAttributeScorer {
	t.Helper()
	s, err := NewEndpointAttributeScorer(name, parameters{
		AttributeKey: testAttributeKey, MissingScorePolicy: policy,
		Algorithm: algorithmParameters{Type: algType, Normalization: normalizationParameters{FixedRange: fixed}},
	})
	require.NoError(t, err)
	return s
}

type staticTestScorer struct {
	name   string
	scores map[string]float64
}

func (s *staticTestScorer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "static-test-scorer", Name: s.name}
}
func (s *staticTestScorer) Category() fwksched.ScorerCategory { return fwksched.Distribution }
func (s *staticTestScorer) Score(_ context.Context, _ *fwksched.InferenceRequest, eps []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	out := make(map[fwksched.Endpoint]float64, len(eps))
	for _, ep := range eps {
		out[ep] = s.scores[ep.GetMetadata().ID.Name]
	}
	return out
}

type scoredCandidateKey struct {
	name  string
	score float64
}

func assertScoredCandidatesMultiset(t *testing.T, got []fwksched.ScoredEndpoint, want map[scoredCandidateKey]int) {
	t.Helper()
	counts := make(map[scoredCandidateKey]int, len(got))
	for _, c := range got {
		counts[scoredCandidateKey{name: c.GetMetadata().ID.Name, score: c.Score}]++
	}
	assert.Equal(t, want, counts)
}

type (
	unhashableEndpoint struct {
		fwksched.Endpoint
		data []byte
	}
	ifaceUnhashableEndpoint struct {
		fwksched.Endpoint
		meta any
	}
	typedNilUnwrapEndpoint struct {
		fwksched.Endpoint
		unwrapped fwksched.Endpoint
	}
	nestedNaNHolder          struct{ items [1]any }
	embeddedArrayNaNEndpoint struct {
		fwksched.Endpoint
		nestedNaNHolder
	}
)

func (e *typedNilUnwrapEndpoint) Unwrap() fwksched.Endpoint { return e.unwrapped }

func assertObservedMeanPipeline(t *testing.T, name, algType string, fixed *fixedRangeParameters, eps []fwksched.Endpoint, wantDirect []float64, wantSingle, wantCombined map[scoredCandidateKey]int) {
	t.Helper()
	scorer := newTestPolicyScorer(t, name, MissingScorePolicyObservedMean, algType, fixed)
	bonus := &staticTestScorer{name: name + "-bonus", scores: map[string]float64{"pod-a": 0, "pod-b": 0, "pod-missing": 0.4}}
	picker := maxscore.NewMaxScorePicker(1)
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{scorer, bonus, picker})

	var buf datalayer.ScopeBuffer
	scoped, violations := buf.Scope(logr.Discard(), "Score", scorer, eps)
	var direct map[fwksched.Endpoint]float64
	require.NotPanics(t, func() { direct = scorer.Score(t.Context(), &fwksched.InferenceRequest{}, scoped) })
	require.NoError(t, violations.Write())
	require.Len(t, direct, len(wantDirect))
	for i, want := range wantDirect {
		assert.Equal(t, want, direct[scoped[i]], "scoped wrapper index %d", i)
	}

	singleRes, err := scheduling.NewSchedulerProfile().WithName("default").
		WithScorers(scheduling.NewWeightedScorer(scorer, 1)).WithPicker(picker).
		Run(t.Context(), &fwksched.InferenceRequest{RequestID: "req-single"}, eps)
	require.NoError(t, err)
	assertScoredCandidatesMultiset(t, singleRes.ScoredCandidates, wantSingle)

	if wantCombined != nil {
		combRes, combErr := scheduling.NewSchedulerProfile().WithName("default").
			WithScorers(scheduling.NewWeightedScorer(scorer, 1), scheduling.NewWeightedScorer(bonus, 1)).WithPicker(picker).
			Run(t.Context(), &fwksched.InferenceRequest{RequestID: "req-combined"}, eps)
		require.NoError(t, combErr)
		assertScoredCandidatesMultiset(t, combRes.ScoredCandidates, wantCombined)
		require.Len(t, combRes.TargetEndpoints, 1)
		assert.Equal(t, "pod-a", combRes.TargetEndpoints[0].GetMetadata().ID.Name)
	}
}

func TestEndpointAttributeScorerMissingScorePolicyConfig(t *testing.T) {
	rawCfg := func(extra string) json.RawMessage {
		return json.RawMessage(`{"attributeKey":"custom.queue_depth",` + extra + `"algorithm":{"type":"linear_lower_is_better"}}`)
	}
	t.Run("valid", func(t *testing.T) {
		for _, tc := range []struct{ name, extra, want string }{
			{"omitted_defaults_to_zero", "", MissingScorePolicyZero},
			{"empty_string_defaults_to_zero", `"missingScorePolicy":"",`, MissingScorePolicyZero},
			{"explicit_zero", `"missingScorePolicy":"zero",`, MissingScorePolicyZero},
			{"neutral", `"missingScorePolicy":"neutral",`, MissingScorePolicyNeutral},
			{"observed_mean", `"missingScorePolicy":"observed_mean",`, MissingScorePolicyObservedMean},
		} {
			t.Run(tc.name, func(t *testing.T) {
				p, err := EndpointAttributeScorerFactory("test-scorer", fwkplugin.StrictDecoder(rawCfg(tc.extra)), nil)
				require.NoError(t, err)
				s, ok := p.(*EndpointAttributeScorer)
				require.True(t, ok)
				assert.Equal(t, tc.want, s.missingScorePolicy)
			})
		}
	})
	t.Run("invalid", func(t *testing.T) {
		for _, tc := range []struct{ name, extra, wantErr string }{
			{"unknown_value", `"missingScorePolicy":"bogus",`, `endpoint attribute scorer missingScorePolicy must be one of "zero", "neutral", "observed_mean", got "bogus"`},
			{"mixed_case_neutral", `"missingScorePolicy":"Neutral",`, "missingScorePolicy"},
			{"uppercase_zero", `"missingScorePolicy":"ZERO",`, "missingScorePolicy"},
			{"mixed_case_observed_mean", `"missingScorePolicy":"Observed_Mean",`, "missingScorePolicy"},
			{"whitespace_padded_neutral", `"missingScorePolicy":" neutral ",`, "missingScorePolicy"},
			{"leading_space_zero", `"missingScorePolicy":" zero",`, "missingScorePolicy"},
			{"unknown_field_rejected_by_strict_decoder", `"missingScoreMode":"neutral",`, `unknown field "missingScoreMode"`},
		} {
			t.Run(tc.name, func(t *testing.T) {
				_, err := EndpointAttributeScorerFactory("test-scorer", fwkplugin.StrictDecoder(rawCfg(tc.extra)), nil)
				require.Error(t, err)
				assert.Contains(t, err.Error(), tc.wantErr)
			})
		}
	})
	t.Run("non_finite_fixed_range", func(t *testing.T) {
		for _, tc := range []struct {
			name     string
			min, max float64
		}{
			{"min_nan", math.NaN(), 1}, {"max_nan", 0, math.NaN()}, {"both_nan", math.NaN(), math.NaN()},
			{"neg_inf_to_pos_inf", math.Inf(-1), math.Inf(1)}, {"zero_to_pos_inf", 0, math.Inf(1)}, {"neg_inf_to_one", math.Inf(-1), 1},
		} {
			t.Run(tc.name, func(t *testing.T) {
				_, err := NewEndpointAttributeScorer("test-scorer", parameters{
					AttributeKey: testAttributeKey,
					Algorithm:    algorithmParameters{Type: AlgorithmLinearHigherIsBetter, Normalization: normalizationParameters{FixedRange: &fixedRangeParameters{Min: tc.min, Max: tc.max}}},
				})
				require.Error(t, err)
				assert.Contains(t, err.Error(), "finite min < max")
			})
		}
	})
}

func TestEndpointAttributeScorerMissingScorePolicyScoring(t *testing.T) {
	fix01, fix010, fixMax := &fixedRangeParameters{Min: 0, Max: 1}, &fixedRangeParameters{Min: 0, Max: 10}, &fixedRangeParameters{Min: -math.MaxFloat64, Max: math.MaxFloat64}
	hi, lo, v, m := AlgorithmLinearHigherIsBetter, AlgorithmLinearLowerIsBetter, newEndpointWithValue, newEndpointWithoutValue
	nan, posInf, negInf, maxF := math.NaN(), math.Inf(1), math.Inf(-1), math.MaxFloat64
	mixed := func() []fwksched.Endpoint { return []fwksched.Endpoint{m(), v(0), v(0.65), v(0.35)} }
	nfMix := func() []fwksched.Endpoint {
		return []fwksched.Endpoint{v(0), v(2), v(10), v(nan), v(posInf), v(negInf), m()}
	}
	onlyNF := func() []fwksched.Endpoint { return []fwksched.Endpoint{v(nan), v(posInf), v(negInf), m()} }
	extFin := func() []fwksched.Endpoint { return []fwksched.Endpoint{v(-maxF), v(0), v(maxF), m()} }

	for _, tc := range []struct {
		name, policy, algType string
		fixed                 *fixedRangeParameters
		eps                   []fwksched.Endpoint
		want                  []float64
	}{
		{"fixed_mixed_active_zero_higher_zero", MissingScorePolicyZero, hi, fix01, mixed(), []float64{0, 0, 0.65, 0.35}},
		{"fixed_mixed_active_zero_higher_neutral", MissingScorePolicyNeutral, hi, fix01, mixed(), []float64{0.5, 0, 0.65, 0.35}},
		{"fixed_mixed_active_zero_higher_observed_mean", MissingScorePolicyObservedMean, hi, fix01, mixed(), []float64{1.0 / 3.0, 0, 0.65, 0.35}},
		{"fixed_mixed_active_zero_lower_observed_mean", MissingScorePolicyObservedMean, lo, fix01, mixed(), []float64{2.0 / 3.0, 1, 0.35, 0.65}},
		{"fixed_asymmetric_higher_observed_mean", MissingScorePolicyObservedMean, hi, fix010, []fwksched.Endpoint{v(0), v(2), v(10), m()}, []float64{0, 0.2, 1, 0.4}},
		{"fixed_asymmetric_lower_observed_mean", MissingScorePolicyObservedMean, lo, fix010, []fwksched.Endpoint{v(0), v(2), v(10), m()}, []float64{1, 0.8, 0, 0.6}},
		{"fixed_all_missing_zero", MissingScorePolicyZero, hi, fix01, []fwksched.Endpoint{m(), m()}, []float64{0, 0}},
		{"fixed_all_missing_neutral", MissingScorePolicyNeutral, hi, fix01, []fwksched.Endpoint{m(), m()}, []float64{0.5, 0.5}},
		{"fixed_all_missing_observed_mean", MissingScorePolicyObservedMean, hi, fix01, []fwksched.Endpoint{m(), m()}, []float64{0.5, 0.5}},
		{"fixed_single_present_observed_mean", MissingScorePolicyObservedMean, hi, fix01, []fwksched.Endpoint{v(0.65), m()}, []float64{0.65, 0.65}},
		{"fixed_equal_present_lower_observed_mean", MissingScorePolicyObservedMean, lo, fix010, []fwksched.Endpoint{v(7), v(7), m()}, []float64{0.3, 0.3, 0.3}},
		{"fixed_single_active_zero_observed_mean", MissingScorePolicyObservedMean, hi, fix01, []fwksched.Endpoint{v(0), m()}, []float64{0, 0}},
		{"fixed_single_active_zero_neutral", MissingScorePolicyNeutral, hi, fix01, []fwksched.Endpoint{v(0), m()}, []float64{0, 0.5}},
		{"fixed_non_finite_mixed_zero", MissingScorePolicyZero, hi, fix010, nfMix(), []float64{0, 0.2, 1, 0, 0, 0, 0}},
		{"fixed_non_finite_mixed_neutral", MissingScorePolicyNeutral, hi, fix010, nfMix(), []float64{0, 0.2, 1, 0.5, 0.5, 0.5, 0.5}},
		{"fixed_non_finite_mixed_higher_observed_mean", MissingScorePolicyObservedMean, hi, fix010, nfMix(), []float64{0, 0.2, 1, 0.4, 0.4, 0.4, 0.4}},
		{"fixed_non_finite_mixed_lower_observed_mean", MissingScorePolicyObservedMean, lo, fix010, nfMix(), []float64{1, 0.8, 0, 0.6, 0.6, 0.6, 0.6}},
		{"fixed_only_non_finite_observed_mean", MissingScorePolicyObservedMean, hi, fix01, onlyNF(), []float64{0.5, 0.5, 0.5, 0.5}},
		{"fixed_extreme_finite_zero", MissingScorePolicyZero, hi, fixMax, extFin(), []float64{0, 0.5, 1, 0}},
		{"fixed_extreme_finite_observed_mean", MissingScorePolicyObservedMean, hi, fixMax, extFin(), []float64{0, 0.5, 1, 0.5}},
		{"adaptive_mixed_active_zero_higher_observed_mean", MissingScorePolicyObservedMean, hi, nil, mixed(), []float64{(0 + 1 + 0.35/0.65) / 3.0, 0, 1, 0.35 / 0.65}},
		{"adaptive_mixed_active_zero_lower_observed_mean", MissingScorePolicyObservedMean, lo, nil, mixed(), []float64{(1 + 0 + (1 - 0.35/0.65)) / 3.0, 1, 0, 1 - 0.35/0.65}},
		{"adaptive_asymmetric_higher_observed_mean", MissingScorePolicyObservedMean, hi, nil, []fwksched.Endpoint{v(0), v(2), v(10), m()}, []float64{0, 0.2, 1, 0.4}},
		{"adaptive_asymmetric_lower_observed_mean", MissingScorePolicyObservedMean, lo, nil, []fwksched.Endpoint{v(0), v(2), v(10), m()}, []float64{1, 0.8, 0, 0.6}},
		{"adaptive_all_missing_zero", MissingScorePolicyZero, lo, nil, []fwksched.Endpoint{m(), m()}, []float64{0, 0}},
		{"adaptive_all_missing_neutral", MissingScorePolicyNeutral, lo, nil, []fwksched.Endpoint{m(), m()}, []float64{0.5, 0.5}},
		{"adaptive_all_missing_observed_mean", MissingScorePolicyObservedMean, lo, nil, []fwksched.Endpoint{m(), m()}, []float64{0.5, 0.5}},
		{"adaptive_single_present_zero", MissingScorePolicyZero, hi, nil, []fwksched.Endpoint{v(0.65), m()}, []float64{1, 0}},
		{"adaptive_single_present_neutral", MissingScorePolicyNeutral, hi, nil, []fwksched.Endpoint{v(0.65), m()}, []float64{1, 0.5}},
		{"adaptive_single_present_observed_mean", MissingScorePolicyObservedMean, hi, nil, []fwksched.Endpoint{v(0.65), m()}, []float64{1, 1}},
		{"adaptive_equal_present_lower_observed_mean", MissingScorePolicyObservedMean, lo, nil, []fwksched.Endpoint{v(7), v(7), m()}, []float64{1, 1, 1}},
		{"adaptive_non_finite_mixed_zero", MissingScorePolicyZero, hi, nil, nfMix(), []float64{0, 0.2, 1, 0, 0, 0, 0}},
		{"adaptive_non_finite_mixed_neutral", MissingScorePolicyNeutral, hi, nil, nfMix(), []float64{0, 0.2, 1, 0.5, 0.5, 0.5, 0.5}},
		{"adaptive_non_finite_mixed_higher_observed_mean", MissingScorePolicyObservedMean, hi, nil, nfMix(), []float64{0, 0.2, 1, 0.4, 0.4, 0.4, 0.4}},
		{"adaptive_non_finite_mixed_lower_observed_mean", MissingScorePolicyObservedMean, lo, nil, nfMix(), []float64{1, 0.8, 0, 0.6, 0.6, 0.6, 0.6}},
		{"adaptive_only_non_finite_observed_mean", MissingScorePolicyObservedMean, hi, nil, onlyNF(), []float64{0.5, 0.5, 0.5, 0.5}},
		{"adaptive_extreme_finite_zero", MissingScorePolicyZero, hi, nil, extFin(), []float64{0, 0.5, 1, 0}},
		{"adaptive_extreme_finite_observed_mean", MissingScorePolicyObservedMean, hi, nil, extFin(), []float64{0, 0.5, 1, 0.5}},
		{"fixed_nil_endpoints", MissingScorePolicyObservedMean, hi, fix01, nil, nil},
		{"fixed_empty_endpoints", MissingScorePolicyObservedMean, hi, fix01, []fwksched.Endpoint{}, nil},
		{"adaptive_nil_endpoints", MissingScorePolicyObservedMean, hi, nil, nil, nil},
		{"adaptive_empty_endpoints", MissingScorePolicyObservedMean, hi, nil, []fwksched.Endpoint{}, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			scores := newTestPolicyScorer(t, "test-scorer", tc.policy, tc.algType, tc.fixed).Score(t.Context(), &fwksched.InferenceRequest{}, tc.eps)
			require.NotNil(t, scores)
			require.Len(t, scores, len(tc.want))
			for i, ep := range tc.eps {
				assert.False(t, math.IsNaN(scores[ep]) || math.IsInf(scores[ep], 0), "endpoint %d score must be finite", i)
				assert.InDelta(t, tc.want[i], scores[ep], 1e-9, "endpoint %d score mismatch", i)
			}
		})
	}
}

func TestEndpointAttributeScorerObservedMeanPrecisionAndOrder(t *testing.T) {
	v, m := newEndpointWithValue, newEndpointWithoutValue
	t.Run("deterministic_slice_order", func(t *testing.T) {
		small, zero, one := 1e-16, 0.0, 1.0
		fwd, rev := ((small+small)+one)/3.0, ((one+small)+small)/3.0
		require.NotEqual(t, math.Float64bits(fwd), math.Float64bits(rev))
		for _, tc := range []struct {
			name     string
			fixed    *fixedRangeParameters
			eps      []fwksched.Endpoint
			wantBits uint64
		}{
			{"fixed", &fixedRangeParameters{Min: 0, Max: 1}, []fwksched.Endpoint{v(small), v(small), v(1), m()}, math.Float64bits(fwd)},
			{"adaptive", nil, []fwksched.Endpoint{v(0), v(small), v(small), v(1), m()}, math.Float64bits((((zero + small) + small) + one) / 4.0)},
		} {
			t.Run(tc.name, func(t *testing.T) {
				s, missing := newTestPolicyScorer(t, tc.name+"-det", MissingScorePolicyObservedMean, AlgorithmLinearHigherIsBetter, tc.fixed), tc.eps[len(tc.eps)-1]
				for i := range 64 {
					require.Equal(t, tc.wantBits, math.Float64bits(s.Score(t.Context(), &fwksched.InferenceRequest{}, tc.eps)[missing]), "iteration %d", i)
				}
			})
		}
	})
	t.Run("mean_clamped_to_observed_range", func(t *testing.T) {
		s := newTestPolicyScorer(t, "bound-clamp", MissingScorePolicyObservedMean, AlgorithmLinearHigherIsBetter, &fixedRangeParameters{Min: 0, Max: 1})
		for _, tc := range []struct {
			name               string
			rep, outlier, want float64
		}{
			{"above_max_clamped_to_max", 0.7, math.Nextafter(0.7, 0), 0.7},
			{"below_min_clamped_to_min", 0.1, math.Nextafter(0.1, 1), 0.1},
		} {
			t.Run(tc.name, func(t *testing.T) {
				missing := m()
				eps := []fwksched.Endpoint{v(tc.rep), v(tc.rep), v(tc.rep), v(tc.rep), v(tc.rep), v(tc.outlier), missing}
				assert.Equal(t, tc.want, s.Score(t.Context(), &fwksched.InferenceRequest{}, eps)[missing])
			})
		}
	})
	t.Run("adaptive_normalizes_negative_zero", func(t *testing.T) {
		posZeroBits := math.Float64bits(0.0)
		for _, tc := range []struct{ name, policy string }{
			{"omitted", ""}, {"zero", MissingScorePolicyZero}, {"neutral", MissingScorePolicyNeutral}, {"observed_mean", MissingScorePolicyObservedMean},
		} {
			t.Run(tc.name, func(t *testing.T) {
				epPos, epNeg, epOne := v(0), v(math.Copysign(0, -1)), v(1)
				scores := newTestPolicyScorer(t, "neg-zero-"+tc.name, tc.policy, AlgorithmLinearHigherIsBetter, nil).Score(t.Context(), &fwksched.InferenceRequest{}, []fwksched.Endpoint{epPos, epNeg, epOne})
				assert.Equal(t, []uint64{posZeroBits, posZeroBits}, []uint64{math.Float64bits(scores[epPos]), math.Float64bits(scores[epNeg])})
				assert.Equal(t, 1.0, scores[epOne])
			})
		}
	})
}

func TestEndpointAttributeScorerMissingPolicyMaxScorePicker(t *testing.T) {
	fix01 := &fixedRangeParameters{Min: 0, Max: 1}
	pickOne := func(t *testing.T, picker *maxscore.MaxScorePicker, cands []fwksched.Endpoint, scores map[fwksched.Endpoint]float64) string {
		t.Helper()
		scored := make([]*fwksched.ScoredEndpoint, len(cands))
		for i, ep := range cands {
			scored[i] = &fwksched.ScoredEndpoint{Endpoint: ep, Score: scores[ep]}
		}
		res := picker.Pick(t.Context(), scored)
		require.Len(t, res.TargetEndpoints, 1)
		return res.TargetEndpoints[0].GetMetadata().ID.Name
	}

	t.Run("l4_replay_100_ticks", func(t *testing.T) {
		const pattern = "........MM.MMMM.MM.MM.MMMMMM.LL.LL.LL.LL.LL.LL.LL.LL.LL.LL.LL.LLLLLLLL......HH.MMMM.......MM.MM.HH.."
		require.Len(t, pattern, 100)
		rawFilter, err := filterendpointattribute.EndpointAttributeFilterFactory("spec-gate", fwkplugin.StrictDecoder(json.RawMessage(
			`{"attributeKey":"custom.queue_depth","onMissing":"Pass","fallbackOnEmpty":true,"algorithm":{"type":"threshold","threshold":{"operator":"GreaterThanOrEqual","value":0.4}}}`,
		)), nil)
		require.NoError(t, err)
		filter, ok := rawFilter.(fwksched.Filter)
		require.True(t, ok)
		tickVals := map[rune]float64{'H': 0.68, 'M': 0.55, 'L': 0.25}
		for _, tc := range []struct {
			name, policy string
			want         map[string]int
		}{
			{"zero", MissingScorePolicyZero, map[string]int{"spec-live": 4, "spec-peer": 96}},
			{"neutral", MissingScorePolicyNeutral, map[string]int{"spec-live": 4, "spec-peer": 96}},
			{"observed_mean", MissingScorePolicyObservedMean, map[string]int{"spec-live": 16, "spec-peer": 53, "non-spec-control": 31}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				s, picker := newTestPolicyScorer(t, "spec-scorer", tc.policy, AlgorithmLinearHigherIsBetter, fix01), maxscore.NewMaxScorePicker(1)
				peer, control, counts := namedEp("spec-peer", 0.65), namedEp("non-spec-control"), make(map[string]int)
				for _, ch := range pattern {
					live := namedEp("spec-live")
					if val, hasVal := tickVals[ch]; hasVal {
						live = namedEp("spec-live", val)
					}
					kept := filter.Filter(t.Context(), nil, []fwksched.Endpoint{live, peer, control})
					scores := s.Score(t.Context(), &fwksched.InferenceRequest{}, kept)
					if ch == 'L' && tc.policy == MissingScorePolicyObservedMean {
						assert.Equal(t, 0.65, scores[control])
					}
					counts[pickOne(t, picker, kept, scores)]++
				}
				assert.Equal(t, tc.want, counts)
			})
		}
	})
	t.Run("expired_and_active_zero", func(t *testing.T) {
		for _, tc := range []struct {
			name, policy string
			wantExpired  map[string]int
			wantMissing  float64
		}{
			{"zero", MissingScorePolicyZero, map[string]int{"spec-peer": 6}, 0.0},
			{"neutral", MissingScorePolicyNeutral, map[string]int{"spec-expired": 6}, 0.5},
			{"observed_mean", MissingScorePolicyObservedMean, map[string]int{"spec-expired": 3, "spec-peer": 3}, 0.325},
		} {
			t.Run(tc.name, func(t *testing.T) {
				s, picker := newTestPolicyScorer(t, "spec-scorer", tc.policy, AlgorithmLinearHigherIsBetter, fix01), maxscore.NewMaxScorePicker(1)
				expiredPool, counts := []fwksched.Endpoint{namedEp("spec-expired"), namedEp("spec-peer", 0.35)}, make(map[string]int)
				for range 6 {
					counts[pickOne(t, picker, expiredPool, s.Score(t.Context(), &fwksched.InferenceRequest{}, expiredPool))]++
				}
				assert.Equal(t, tc.wantExpired, counts)

				activeZero, peer, missing := namedEp("active-zero", 0), namedEp("spec-peer", 0.65), namedEp("missing")
				zeroPool := []fwksched.Endpoint{activeZero, peer, missing}
				scores := s.Score(t.Context(), &fwksched.InferenceRequest{}, zeroPool)
				assert.InDelta(t, 0.0, scores[activeZero], 1e-9)
				assert.InDelta(t, tc.wantMissing, scores[missing], 1e-9)
				assert.Equal(t, "spec-peer", pickOne(t, maxscore.NewMaxScorePicker(1), zeroPool, scores))
			})
		}
	})
}

func TestEndpointAttributeScorerObservedMeanExactTieRotation(t *testing.T) {
	fix01 := &fixedRangeParameters{Min: 0, Max: 1}
	for _, tc := range []struct {
		name, algType       string
		rawValue, wantScore float64
	}{
		{"higher_08", AlgorithmLinearHigherIsBetter, 0.8, 0.8}, {"higher_07", AlgorithmLinearHigherIsBetter, 0.7, 0.7},
		{"lower_02", AlgorithmLinearLowerIsBetter, 0.2, 0.8}, {"lower_03", AlgorithmLinearLowerIsBetter, 0.3, 0.7},
		{"higher_075", AlgorithmLinearHigherIsBetter, 0.75, 0.75},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, picker := newTestPolicyScorer(t, "tie-"+tc.name, MissingScorePolicyObservedMean, tc.algType, fix01), maxscore.NewMaxScorePicker(1)
			datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{s, picker})
			eps := []fwksched.Endpoint{namedEp("pod-a", tc.rawValue), namedEp("pod-b", tc.rawValue), namedEp("pod-c", tc.rawValue), namedEp("pod-missing")}
			scores := s.Score(t.Context(), &fwksched.InferenceRequest{}, eps)
			require.Len(t, scores, len(eps))
			for _, ep := range eps {
				assert.Equal(t, tc.wantScore, scores[ep])
			}
			profile, counts := scheduling.NewSchedulerProfile().WithName("default").WithScorers(scheduling.NewWeightedScorer(s, 1)).WithPicker(picker), make(map[string]int, len(eps))
			for i := range 12 {
				res, err := profile.Run(t.Context(), &fwksched.InferenceRequest{RequestID: "req-" + strconv.Itoa(i)}, eps)
				require.NoError(t, err)
				require.Len(t, res.TargetEndpoints, 1)
				counts[res.TargetEndpoints[0].GetMetadata().ID.Name]++
			}
			assert.Equal(t, map[string]int{"pod-a": 3, "pod-b": 3, "pod-c": 3, "pod-missing": 3}, counts)
		})
	}
}

func TestEndpointAttributeScorerObservedMeanDeduplication(t *testing.T) {
	fix01 := &fixedRangeParameters{Min: 0, Max: 1}
	wantHi := map[scoredCandidateKey]int{{name: "pod-a", score: 1}: 2, {name: "pod-b", score: 0}: 1, {name: "pod-missing", score: 0.5}: 1}
	wantLo := map[scoredCandidateKey]int{{name: "pod-a", score: 0}: 2, {name: "pod-b", score: 1}: 1, {name: "pod-missing", score: 0.5}: 1}
	wantComb := map[scoredCandidateKey]int{{name: "pod-a", score: 1}: 2, {name: "pod-b", score: 0}: 1, {name: "pod-missing", score: 0.9}: 1}
	epA, epB, epM := namedEp("pod-a", 1), namedEp("pod-b", 0), namedEp("pod-missing")
	valScored := fwksched.ScoredEndpoint{Endpoint: epA, Score: 1}

	for _, tc := range []struct {
		name, algType            string
		fixed                    *fixedRangeParameters
		eps                      []fwksched.Endpoint
		wantDirect               []float64
		wantSingle, wantCombined map[scoredCandidateKey]int
	}{
		{"fixed_higher_repeated", AlgorithmLinearHigherIsBetter, fix01, []fwksched.Endpoint{epA, epA, epB, epM}, []float64{1, 1, 0, 0.5}, wantHi, wantComb},
		{"fixed_lower_repeated", AlgorithmLinearLowerIsBetter, fix01, []fwksched.Endpoint{epA, epA, epB, epM}, []float64{0, 0, 1, 0.5}, wantLo, nil},
		{"adaptive_higher_repeated", AlgorithmLinearHigherIsBetter, nil, []fwksched.Endpoint{epA, epA, epB, epM}, []float64{1, 1, 0, 0.5}, wantHi, wantComb},
		{"adaptive_lower_repeated", AlgorithmLinearLowerIsBetter, nil, []fwksched.Endpoint{epA, epA, epB, epM}, []float64{0, 0, 1, 0.5}, wantLo, nil},
		{"fixed_by_value_scored", AlgorithmLinearHigherIsBetter, fix01, []fwksched.Endpoint{epA, valScored, epB, epM}, []float64{1, 1, 0, 0.5}, wantHi, wantComb},
		{"fixed_by_pointer_scored", AlgorithmLinearHigherIsBetter, fix01, []fwksched.Endpoint{epA, &valScored, epB, epM}, []float64{1, 1, 0, 0.5}, wantHi, wantComb},
		{"adaptive_by_value_scored", AlgorithmLinearHigherIsBetter, nil, []fwksched.Endpoint{epA, valScored, epB, epM}, []float64{1, 1, 0, 0.5}, wantHi, wantComb},
		{"adaptive_by_pointer_scored", AlgorithmLinearHigherIsBetter, nil, []fwksched.Endpoint{epA, &valScored, epB, epM}, []float64{1, 1, 0, 0.5}, wantHi, wantComb},
	} {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, 0.5, newTestPolicyScorer(t, "unscoped-"+tc.name, MissingScorePolicyObservedMean, tc.algType, tc.fixed).Score(t.Context(), &fwksched.InferenceRequest{}, tc.eps)[epM])
			assertObservedMeanPipeline(t, "dedup-"+tc.name, tc.algType, tc.fixed, tc.eps, tc.wantDirect, tc.wantSingle, tc.wantCombined)
		})
	}
}

func TestEndpointAttributeScorerObservedMeanSingleReadDynamicAttribute(t *testing.T) {
	fix01 := &fixedRangeParameters{Min: 0, Max: 1}
	for _, tc := range []struct {
		name   string
		fixed  *fixedRangeParameters
		scoped bool
	}{{"fixed_direct", fix01, false}, {"fixed_scoped", fix01, true}, {"adaptive_direct", nil, false}, {"adaptive_scoped", nil, true}} {
		t.Run(tc.name, func(t *testing.T) {
			calls, attrs := 0, fwkdl.NewAttributes()
			attrs.Put(attrmetrics.ScalarMetricDataKey(testAttributeKey), &fwkdl.DynamicAttribute{Get: func() fwkdl.Cloneable {
				calls++
				if calls == 1 {
					return attrmetrics.ScalarMetricValue(1.0)
				}
				return attrmetrics.ScalarMetricValue(0.0)
			}})
			epA := fwksched.NewEndpointFromSnapshot(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-a"}}, &fwkdl.Metrics{}, attrs)
			epB, epM := namedEp("pod-b", 0), namedEp("pod-missing")
			eps := []fwksched.Endpoint{epA, epA, epB, epM}
			s := newTestPolicyScorer(t, "single-read-"+tc.name, MissingScorePolicyObservedMean, AlgorithmLinearHigherIsBetter, tc.fixed)
			if !tc.scoped {
				scores := s.Score(t.Context(), &fwksched.InferenceRequest{}, eps)
				assert.Equal(t, 1, calls)
				assert.Equal(t, []float64{1, 0, 0.5}, []float64{scores[epA], scores[epB], scores[epM]})
				return
			}
			picker := maxscore.NewMaxScorePicker(1)
			datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{s, picker})
			res, err := scheduling.NewSchedulerProfile().WithName("default").WithScorers(scheduling.NewWeightedScorer(s, 1)).WithPicker(picker).
				Run(t.Context(), &fwksched.InferenceRequest{RequestID: "req-dyn"}, eps)
			require.NoError(t, err)
			assert.Equal(t, 1, calls)
			assertScoredCandidatesMultiset(t, res.ScoredCandidates, map[scoredCandidateKey]int{{name: "pod-a", score: 1}: 2, {name: "pod-b", score: 0}: 1, {name: "pod-missing", score: 0.5}: 1})
			require.Len(t, res.TargetEndpoints, 1)
			assert.Equal(t, "pod-a", res.TargetEndpoints[0].GetMetadata().ID.Name)
		})
	}
}

func TestEndpointAttributeScorerObservedMeanCanonicalUnwrapSafety(t *testing.T) {
	wantSingle := map[scoredCandidateKey]int{{name: "pod-a", score: 1}: 1, {name: "pod-b", score: 0}: 1, {name: "pod-missing", score: 0.5}: 1}
	wantComb := map[scoredCandidateKey]int{{name: "pod-a", score: 1}: 1, {name: "pod-b", score: 0}: 1, {name: "pod-missing", score: 0.9}: 1}
	epA, epB, epM := namedEp("pod-a", 1), namedEp("pod-b", 0), namedEp("pod-missing")
	wrapNil := func(target fwksched.Endpoint) []fwksched.Endpoint {
		return []fwksched.Endpoint{&typedNilUnwrapEndpoint{epA, target}, &typedNilUnwrapEndpoint{epB, target}, &typedNilUnwrapEndpoint{epM, target}}
	}
	wrapScored := func(eps []fwksched.Endpoint) []fwksched.Endpoint {
		return []fwksched.Endpoint{fwksched.ScoredEndpoint{Endpoint: eps[0], Score: 0.5}, fwksched.ScoredEndpoint{Endpoint: eps[1], Score: 0.5}, fwksched.ScoredEndpoint{Endpoint: eps[2], Score: 0.5}}
	}
	selfCyc := &typedNilUnwrapEndpoint{Endpoint: epA}
	selfCyc.unwrapped = selfCyc
	cycA := &typedNilUnwrapEndpoint{Endpoint: epB}
	cycB := &typedNilUnwrapEndpoint{Endpoint: epB, unwrapped: cycA}
	cycA.unwrapped = cycB
	nilScored, nilScoped := wrapNil((*fwksched.ScoredEndpoint)(nil)), wrapNil((*datalayer.ScopedEndpoint)(nil))

	variants := []struct {
		name string
		eps  []fwksched.Endpoint
	}{
		{"slice_field", []fwksched.Endpoint{unhashableEndpoint{epA, []byte{1}}, unhashableEndpoint{epB, []byte{2}}, unhashableEndpoint{epM, []byte{3}}}},
		{"interface_field_with_slice", []fwksched.Endpoint{ifaceUnhashableEndpoint{epA, []byte{1}}, ifaceUnhashableEndpoint{epB, []byte{2}}, ifaceUnhashableEndpoint{epM, []byte{3}}}},
		{"scored_wrapping_slice_field", []fwksched.Endpoint{fwksched.ScoredEndpoint{Endpoint: unhashableEndpoint{epA, []byte{1}}, Score: 1}, unhashableEndpoint{epB, []byte{2}}, unhashableEndpoint{epM, []byte{3}}}},
		{"array_field_with_slice", []fwksched.Endpoint{embeddedArrayNaNEndpoint{epA, nestedNaNHolder{[1]any{[]byte{1}}}}, epB, epM}},
		{"typed_nil_scored_unwrap", nilScored},
		{"scored_wrapping_typed_nil_scored", wrapScored(nilScored)},
		{"typed_nil_scoped_unwrap", nilScoped},
		{"scored_wrapping_typed_nil_scoped", wrapScored(nilScoped)},
		{"interface_field_with_nan", []fwksched.Endpoint{ifaceUnhashableEndpoint{epA, math.NaN()}, epB, epM}},
		{"embedded_struct_nested_array_nan", []fwksched.Endpoint{embeddedArrayNaNEndpoint{epA, nestedNaNHolder{[1]any{math.NaN()}}}, epB, epM}},
		{"cyclic_unwrap_bounded", []fwksched.Endpoint{selfCyc, cycA, epM}},
	}
	for _, mode := range []struct {
		name  string
		fixed *fixedRangeParameters
	}{{"fixed", &fixedRangeParameters{Min: 0, Max: 1}}, {"adaptive", nil}} {
		for _, v := range variants {
			t.Run(mode.name+"_"+v.name, func(t *testing.T) {
				assertObservedMeanPipeline(t, "unwrap-"+mode.name+"-"+v.name, AlgorithmLinearHigherIsBetter, mode.fixed, v.eps, []float64{1, 0, 0.5}, wantSingle, wantComb)
			})
		}
	}
}
