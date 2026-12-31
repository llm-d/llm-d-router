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

package prefixmetrics

import (
	"context"
	"fmt"
	"testing"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	mmobs "github.com/llm-d/llm-d-router/pkg/epp/framework/common/observability/multimodal"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	p2psourceconstants "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/p2psource/constants"
)

// Every producer instance calls Register, so repeated calls must not panic.
func TestRegisterIsIdempotent(t *testing.T) {
	assert.NotPanics(t, func() {
		Register()
		Register()
	})
}

// A zero prediction is a real observation: the router expected no cache hit,
// and the request still contributes its prompt tokens to the denominator.
// Every field lands on its own histogram, and all four carry a sample per
// call under the call's role and modality so their sums stay divisible by
// one another.
func TestRecordPrediction(t *testing.T) {
	resetPredictionMetrics()
	t.Cleanup(resetPredictionMetrics)

	RecordPrediction("test-plugin", "test-type", RoleDecode, mmobs.ModalityNone, Prediction{
		Selected: 512, BestPredicted: 768, BestAvailable: 896, PromptTokens: 1024,
	})
	RecordPrediction("test-plugin", "test-type", RoleDecode, mmobs.ModalityNone, Prediction{
		Selected: 0, BestPredicted: 0, BestAvailable: 0, PromptTokens: 256,
	})
	RecordPrediction("test-plugin", "test-type", RolePrefill, "audio,image", Prediction{
		Selected: 64, BestPredicted: 96, BestAvailable: 112, PromptTokens: 128,
	})

	for _, tc := range []struct {
		name   string
		vec    *prometheus.HistogramVec
		labels []string
		count  uint64
		sum    float64
	}{
		{"decode selected", predictedCachedTokens, []string{RoleDecode, mmobs.ModalityNone}, 2, 512},
		{"decode best predicted", bestPredictedCachedTokens, []string{RoleDecode, mmobs.ModalityNone}, 2, 768},
		{"decode best available", bestAvailableCachedTokens, []string{RoleDecode, mmobs.ModalityNone}, 2, 896},
		{"decode prompt", promptTokens, []string{RoleDecode, mmobs.ModalityNone}, 2, 1280},
		{"prefill selected", predictedCachedTokens, []string{RolePrefill, "audio,image"}, 1, 64},
		{"prefill best predicted", bestPredictedCachedTokens, []string{RolePrefill, "audio,image"}, 1, 96},
		{"prefill best available", bestAvailableCachedTokens, []string{RolePrefill, "audio,image"}, 1, 112},
		{"prefill prompt", promptTokens, []string{RolePrefill, "audio,image"}, 1, 128},
	} {
		t.Run(tc.name, func(t *testing.T) {
			histogram, err := histogramFor(tc.vec, append([]string{"test-plugin", "test-type"}, tc.labels...)...)
			require.NoError(t, err)
			assert.Equal(t, tc.count, histogram.GetSampleCount())
			assert.Equal(t, tc.sum, histogram.GetSampleSum())
		})
	}
}

func resetPredictionMetrics() {
	predictedCachedTokens.Reset()
	bestPredictedCachedTokens.Reset()
	bestAvailableCachedTokens.Reset()
	promptTokens.Reset()
	gpuMissTokens.Reset()
}

// A zero multimodal prediction is a real observation: the router expected no
// multimodal cache hit, and the request still contributes its multimodal
// tokens to the denominator. Both histograms observe the same requests so the
// ratio divides counts taken over the same observations, per role series.
func TestRecordMMPrediction(t *testing.T) {
	mmPredictedCachedTokens.Reset()
	mmPromptTokens.Reset()
	t.Cleanup(func() {
		mmPredictedCachedTokens.Reset()
		mmPromptTokens.Reset()
	})

	RecordMMPrediction("test-plugin", "test-type", RoleDecode, 512, 1024)
	RecordMMPrediction("test-plugin", "test-type", RoleDecode, 0, 256)
	RecordMMPrediction("test-plugin", "test-type", RolePrefill, 64, 128)

	predicted, err := histogramFor(mmPredictedCachedTokens, "test-plugin", "test-type", RoleDecode)
	require.NoError(t, err)
	assert.Equal(t, uint64(2), predicted.GetSampleCount())
	assert.Equal(t, float64(512), predicted.GetSampleSum())

	prompt, err := histogramFor(mmPromptTokens, "test-plugin", "test-type", RoleDecode)
	require.NoError(t, err)
	assert.Equal(t, uint64(2), prompt.GetSampleCount())
	assert.Equal(t, float64(1280), prompt.GetSampleSum())

	predicted, err = histogramFor(mmPredictedCachedTokens, "test-plugin", "test-type", RolePrefill)
	require.NoError(t, err)
	assert.Equal(t, uint64(1), predicted.GetSampleCount())
	assert.Equal(t, float64(64), predicted.GetSampleSum())

	prompt, err = histogramFor(mmPromptTokens, "test-plugin", "test-type", RolePrefill)
	require.NoError(t, err)
	assert.Equal(t, uint64(1), prompt.GetSampleCount())
	assert.Equal(t, float64(128), prompt.GetSampleSum())
}

// A request is observed once, under the comma-joined sorted list of the
// modalities it carries, so summing over modality keeps the all-requests
// ratio exact.
func TestRecordPrediction_ModalitySeries(t *testing.T) {
	predictedCachedTokens.Reset()
	promptTokens.Reset()
	t.Cleanup(func() {
		predictedCachedTokens.Reset()
		promptTokens.Reset()
	})

	RecordPrediction("test-plugin", "test-type", RoleDecode, mmobs.ModalityNone, Prediction{
		Selected: 512, PromptTokens: 1024,
	})
	RecordPrediction("test-plugin", "test-type", RoleDecode, "audio,image", Prediction{
		Selected: 100, PromptTokens: 200,
	})

	predicted, err := histogramFor(predictedCachedTokens, "test-plugin", "test-type", RoleDecode, mmobs.ModalityNone)
	require.NoError(t, err)
	assert.Equal(t, uint64(1), predicted.GetSampleCount())
	assert.Equal(t, float64(512), predicted.GetSampleSum())

	predicted, err = histogramFor(predictedCachedTokens, "test-plugin", "test-type", RoleDecode, "audio,image")
	require.NoError(t, err)
	assert.Equal(t, uint64(1), predicted.GetSampleCount())
	assert.Equal(t, float64(100), predicted.GetSampleSum())

	prompt, err := histogramFor(promptTokens, "test-plugin", "test-type", RoleDecode, "audio,image")
	require.NoError(t, err)
	assert.Equal(t, uint64(1), prompt.GetSampleCount())
	assert.Equal(t, float64(200), prompt.GetSampleSum())
}

// A token-in /generate request keys its multimodal features by whatever the
// client sends, and Summary joins those keys into the modality label. Each new
// key must not mint a new series on every prediction histogram.
func TestRecordPrediction_BoundsClientChosenModality(t *testing.T) {
	resetPredictionMetrics()
	t.Cleanup(resetPredictionMetrics)

	const requests = 200
	for i := range requests {
		request := &fwksched.InferenceRequest{Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{
				MultiModalFeatures: []fwkrequest.MultiModalFeature{
					{Modality: reqcommon.ModalityImage, Hash: "image-hash"},
					{Modality: reqcommon.Modality(fmt.Sprintf("client-modality-%d", i)), Hash: fmt.Sprintf("hash-%d", i)},
				},
			}}},
		}}
		modality, _ := mmobs.Summary(request)
		RecordPrediction("test-plugin", "test-type", RoleDecode, modality, Prediction{Selected: 1, PromptTokens: 2})
	}

	for name, vec := range map[string]*prometheus.HistogramVec{
		"predicted":      predictedCachedTokens,
		"best predicted": bestPredictedCachedTokens,
		"best available": bestAvailableCachedTokens,
		"prompt":         promptTokens,
	} {
		assert.Equal(t, 1, testutil.CollectAndCount(vec), "%s: client-chosen modalities must share one series", name)
	}
	predicted, err := histogramFor(predictedCachedTokens, "test-plugin", "test-type", RoleDecode, "image,other")
	require.NoError(t, err)
	assert.Equal(t, uint64(requests), predicted.GetSampleCount())
}

// Under P/D the sidecar reports the prefill stage's cached tokens, so the
// prediction follows the prefill profile when the request was disaggregated and
// the primary profile otherwise.
func TestPredictionTarget(t *testing.T) {
	decodeProfile := &fwksched.ProfileRunResult{TargetEndpoints: []fwksched.Endpoint{endpointNamed("decode-pod")}}
	prefillProfile := &fwksched.ProfileRunResult{TargetEndpoints: []fwksched.Endpoint{endpointNamed("prefill-pod")}}

	tests := []struct {
		name        string
		result      *fwksched.SchedulingResult
		wantProfile *fwksched.ProfileRunResult
		wantRole    string
	}{
		{
			name:     "nil result",
			result:   nil,
			wantRole: "",
		},
		{
			name: "primary only",
			result: &fwksched.SchedulingResult{
				PrimaryProfileName: "decode",
				ProfileResults: map[string]*fwksched.ProfileRunResult{
					"decode": decodeProfile,
				},
			},
			wantProfile: decodeProfile,
			wantRole:    RoleDecode,
		},
		{
			name: "disaggregated",
			result: &fwksched.SchedulingResult{
				PrimaryProfileName: "decode",
				PrefillProfileName: "prefill",
				ProfileResults: map[string]*fwksched.ProfileRunResult{
					"decode":  decodeProfile,
					"prefill": prefillProfile,
				},
			},
			wantProfile: prefillProfile,
			wantRole:    RolePrefill,
		},
		{
			name: "prefill profile ran without a target",
			result: &fwksched.SchedulingResult{
				PrimaryProfileName: "decode",
				PrefillProfileName: "prefill",
				ProfileResults: map[string]*fwksched.ProfileRunResult{
					"decode":  decodeProfile,
					"prefill": nil,
				},
			},
			wantProfile: decodeProfile,
			wantRole:    RoleDecode,
		},
		{
			name: "no primary target",
			result: &fwksched.SchedulingResult{
				PrimaryProfileName: "decode",
				ProfileResults:     map[string]*fwksched.ProfileRunResult{"decode": {}},
			},
			wantRole: "",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			profile, role := PredictionTarget(tt.result)
			assert.Same(t, tt.wantProfile, profile)
			assert.Equal(t, tt.wantRole, role)
		})
	}
}

func endpointNamed(name string) fwksched.Endpoint {
	return fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: name, Namespace: "default"}},
		fwkdl.NewMetrics(), fwkdl.NewAttributes())
}

func histogramFor(vec *prometheus.HistogramVec, labelValues ...string) (*dto.Histogram, error) {
	observer, err := vec.GetMetricWithLabelValues(labelValues...)
	if err != nil {
		return nil, err
	}
	metric := &dto.Metric{}
	if err := observer.(prometheus.Histogram).Write(metric); err != nil {
		return nil, err
	}
	return metric.GetHistogram(), nil
}

// Every prompt token the chosen endpoint lacks in GPU memory lands on exactly
// one reason, so the reasons sum to the prompt minus the GPU hit.
func TestRecordGPUMiss(t *testing.T) {
	for _, tc := range []struct {
		name string
		miss GPUMiss
		want map[string]float64
	}{
		{
			name: "chosen_endpoint_restores_more_than_the_peers_hold",
			miss: GPUMiss{
				Selected: 100, BestPredicted: 150, BestAvailable: 180,
				SelectedConfirmed: 300, BestAvailableConfirmed: 450, PromptTokens: 500,
			},
			want: map[string]float64{
				GPUMissPlacementLowerTier: 80,
				GPUMissFiltered:           0,
				GPUMissNotPicked:          0,
				GPUMissLowerTier:          120,
				GPUMissPeerLowerTier:      150,
				GPUMissUncached:           50,
			},
		},
		{
			name: "peers_hold_more_than_the_chosen_endpoint_restores",
			miss: GPUMiss{
				Selected: 100, BestPredicted: 150, BestAvailable: 180,
				SelectedConfirmed: 120, BestAvailableConfirmed: 450, PromptTokens: 500,
			},
			want: map[string]float64{
				GPUMissPlacementLowerTier: 20,
				GPUMissFiltered:           30,
				GPUMissNotPicked:          30,
				GPUMissLowerTier:          0,
				GPUMissPeerLowerTier:      270,
				GPUMissUncached:           50,
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			resetPredictionMetrics()
			t.Cleanup(resetPredictionMetrics)

			RecordGPUMiss("test-plugin", "test-type", RolePrefill, tc.miss)

			total := 0.0
			for reason, want := range tc.want {
				got := testutil.ToFloat64(gpuMissTokens.WithLabelValues("test-plugin", "test-type", RolePrefill, reason))
				assert.Equal(t, want, got, reason)
				total += got
			}
			assert.Equal(t, float64(tc.miss.PromptTokens-tc.miss.Selected), total)
		})
	}
}

// A prefix held in GPU memory elsewhere is attributed to placement even when
// the chosen endpoint holds it in a lower tier, so lower_tier never double
// counts it; the part the chosen endpoint restores is placement_lower_tier.
func TestRecordGPUMiss_PlacementBeforeLowerTier(t *testing.T) {
	resetPredictionMetrics()
	t.Cleanup(resetPredictionMetrics)

	RecordGPUMiss("test-plugin", "test-type", RolePrefill, GPUMiss{
		Selected: 100, BestPredicted: 100, BestAvailable: 400,
		SelectedConfirmed: 300, BestAvailableConfirmed: 400, PromptTokens: 500,
	})

	assert.Equal(t, 200.0, testutil.ToFloat64(gpuMissTokens.WithLabelValues("test-plugin", "test-type", RolePrefill, GPUMissPlacementLowerTier)))
	assert.Equal(t, 100.0, testutil.ToFloat64(gpuMissTokens.WithLabelValues("test-plugin", "test-type", RolePrefill, GPUMissFiltered)))
	assert.Equal(t, 100.0, testutil.ToFloat64(gpuMissTokens.WithLabelValues("test-plugin", "test-type", RolePrefill, GPUMissUncached)))
	assert.Equal(t, 3, testutil.CollectAndCount(gpuMissTokens), "reasons with no tokens create no series")
}

// The case in #5421: the chosen endpoint holds 40K prompt tokens in GPU memory
// and 50K more in CPU memory, which a scored peer holds in GPU memory. The
// engine restores the 50K, so they are not counted as recomputed placement.
func TestRecordGPUMiss_RestoreOnChosenEndpoint(t *testing.T) {
	resetPredictionMetrics()
	t.Cleanup(resetPredictionMetrics)

	RecordGPUMiss("test-plugin", "test-type", RolePrefill, GPUMiss{
		Selected: 40_000, BestPredicted: 90_000, BestAvailable: 90_000,
		SelectedConfirmed: 90_000, BestAvailableConfirmed: 90_000, PromptTokens: 100_000,
	})

	reason := func(r string) float64 {
		return testutil.ToFloat64(gpuMissTokens.WithLabelValues("test-plugin", "test-type", RolePrefill, r))
	}
	assert.Zero(t, reason(GPUMissNotPicked))
	assert.Equal(t, 50_000.0, reason(GPUMissPlacementLowerTier))
	assert.Equal(t, 10_000.0, reason(GPUMissUncached))
}

func TestRecordGPUMiss_FullHitRecordsNothing(t *testing.T) {
	resetPredictionMetrics()
	t.Cleanup(resetPredictionMetrics)

	RecordGPUMiss("test-plugin", "test-type", RolePrefill, GPUMiss{
		Selected: 512, BestPredicted: 512, BestAvailable: 512,
		SelectedConfirmed: 512, BestAvailableConfirmed: 512, PromptTokens: 512,
	})

	assert.Equal(t, 0, testutil.CollectAndCount(gpuMissTokens))
}

func TestCacheOutcome(t *testing.T) {
	for _, tt := range []struct {
		name                        string
		prompt, best, chosen, block int
		filter, affinity, decision  string
		lead                        int
		outcome, reason, recovery   string
		parts                       [4]int
	}{
		{"empty", 0, 0, 0, 16, "", "", "", 0, "cold", "none", "none", [4]int{}},
		{"cold", 70, 0, 0, 0, "", "", "no-best-match", 0, "cold", "none", "none", [4]int{0, 0, 0, 70}},
		{"equal", 70, 64, 64, 0, "", "", "self", 0, "best", "none", "none", [4]int{64, 0, 0, 6}},
		{"one_block", 70, 16, 0, 16, "guard", "", "", 0, "best", "none", "none", [4]int{0, 0, 16, 54}},
		{"short_prefix", 9, 8, 0, 16, "", "", "", 0, "best", "none", "none", [4]int{0, 0, 8, 1}},
		{"pulled_within_tolerance", 70, 64, 48, 16, "", "", "pulled", 16, "best", "none", "none", [4]int{48, 16, 0, 6}},
		{"one_token_block", 70, 64, 63, 1, "", "", "", 0, "best", "none", "none", [4]int{63, 0, 1, 6}},
		{"zero_block", 70, 64, 63, 0, "", "", "", 0, "missed_best", "not_picked:other", "none", [4]int{63, 0, 1, 6}},
		{"outside_tolerance", 70, 64, 47, 16, "", "sticky", "", 0, "missed_best", "not_picked:sticky", "none", [4]int{47, 0, 17, 6}},
		{"filter_wins", 70, 64, 16, 16, "guard", "sticky", "pulled", 32, "missed_best", "filtered:guard", "pulled", [4]int{16, 32, 16, 6}},
		{"excess_pull", 70, 64, 16, 16, "", "no_match", "pulled", 80, "missed_best", "not_picked:no_match", "pulled", [4]int{16, 48, 0, 6}},
		{"floor", 70, 64, 16, 16, "", "load_override", "below-floor", 16, "missed_best", "not_picked:load_override", "below_floor", [4]int{16, 0, 48, 6}},
		{"declined", 70, 64, 16, 16, "", "exploration", "declined", 48, "missed_best", "not_picked:other", "declined", [4]int{16, 0, 48, 6}},
		{"no_lead", 70, 64, 16, 16, "", "missing_signal", "no-lead", 0, "missed_best", "not_picked:other", "no_pullable_lead", [4]int{16, 0, 48, 6}},
		{"no_source", 70, 64, 16, 16, "", "", "no-best-match", 0, "missed_best", "not_picked:other", "no_pullable_lead", [4]int{16, 0, 48, 6}},
		{"self", 70, 64, 16, 16, "", "", "self", 0, "missed_best", "not_picked:other", "no_pullable_lead", [4]int{16, 0, 48, 6}},
		{"bounded", 70, 80, 72, 16, "", "", "", 0, "best", "none", "none", [4]int{70, 0, 0, 0}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			outcomeRequests.Reset()
			outcomeTokens.Reset()
			t.Cleanup(outcomeRequests.Reset)
			t.Cleanup(outcomeTokens.Reset)
			o := Outcome{Prediction: Prediction{Selected: tt.chosen, BestAvailable: tt.best, PromptTokens: tt.prompt}, BlockSize: tt.block}
			o.record("test", RolePrefill, tt.filter, tt.affinity, attrprefix.P2PSourceDecision{Outcome: tt.decision, PulledTokens: tt.lead})
			require.Equal(t, 1, testutil.CollectAndCount(outcomeRequests))
			assert.Equal(t, 1.0, testutil.ToFloat64(outcomeRequests.WithLabelValues("test", RolePrefill, tt.outcome, tt.reason, tt.recovery)))
			populated := 0
			for _, n := range tt.parts {
				if n > 0 {
					populated++
				}
			}
			require.Equal(t, populated, testutil.CollectAndCount(outcomeTokens))
			total := 0.0
			for i, part := range []string{"hit", "pulled", "lost", "uncached"} {
				got := testutil.ToFloat64(outcomeTokens.WithLabelValues("test", RolePrefill, tt.outcome, tt.reason, tt.recovery, part))
				assert.Equal(t, float64(tt.parts[i]), got, part)
				total += got
			}
			assert.Equal(t, float64(tt.prompt), total)
		})
	}
}

func TestFilteredBy(t *testing.T) {
	a, b := fwkdl.ID{Name: "a"}, fwkdl.ID{Name: "b"}
	for _, tt := range []struct {
		name                     string
		first, second, surviving int
		want                     string
	}{
		{"single_removal", 64, 0, 16, "role"},
		{"first_keeps_best", 32, 64, 16, "guard"},
		{"last_tied_holder", 64, 64, 16, "guard"},
		{"tie_survives", 64, 32, 64, ""},
		{"best_survives", 16, 32, 64, ""},
		{"no_recorded_removal", 16, 32, 48, ""},
	} {
		t.Run(tt.name, func(t *testing.T) {
			removed := []fwksched.FilterResult{{Name: "role", Removed: []fwkdl.ID{a}}, {Name: "guard", Removed: []fwkdl.ID{b}}}
			o := Outcome{Prediction: Prediction{BestAvailable: 64, BestPredicted: tt.surviving}}
			o.AddHolder(a, tt.first)
			o.AddHolder(b, tt.second)
			assert.Equal(t, tt.want, o.filteredBy(removed))
		})
	}
}

type namedHook plugin.TypedName

func (h namedHook) TypedName() plugin.TypedName { return plugin.TypedName(h) }

func (h namedHook) PreRequest(context.Context, *fwksched.InferenceRequest, *fwksched.SchedulingResult) error {
	return nil
}

// A pull counts for the prefix producer whose matches the P2P producer read: under the
// producer's own key, or under the default key when the producer publishes that as well.
func TestRecordOutcomes_PullMatchKey(t *testing.T) {
	defaultKey := attrprefix.PrefixCacheMatchInfoDataKey
	for _, tt := range []struct {
		name           string
		read, alias    plugin.DataKey
		recovery, part string
	}{
		{"own_key", defaultKey.WithNonEmptyProducerName("precise"), plugin.DataKey{}, "pulled", "pulled"},
		{"aliased_default_key", defaultKey, defaultKey, "pulled", "pulled"},
		{"default_key_without_alias", defaultKey, plugin.DataKey{}, "none", "lost"},
		{"other_key_beside_alias", defaultKey.WithNonEmptyProducerName("other"), defaultKey, "none", "lost"},
		{"empty_key_without_alias", plugin.DataKey{}, plugin.DataKey{}, "none", "lost"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			outcomeRequests.Reset()
			outcomeTokens.Reset()
			t.Cleanup(outcomeRequests.Reset)
			t.Cleanup(outcomeTokens.Reset)

			request := &fwksched.InferenceRequest{}
			request.PutAttribute(OutcomeKey("precise"), Outcome{
				Prediction: Prediction{Selected: 16, BestPredicted: 64, BestAvailable: 64, PromptTokens: 70},
				BlockSize:  16, AliasMatchKey: tt.alias,
			})
			request.PutAttribute(attrprefix.P2PSourceDecisionDataKey.WithNonEmptyProducerName("p2p"), attrprefix.P2PSourceDecision{
				Outcome: p2psourceconstants.OutcomePulled, EndpointRole: RoleDecode, PrefixMatchKey: tt.read, PulledTokens: 48,
			})
			RecordOutcomes(request, &fwksched.SchedulingResult{
				PrimaryProfileName: "decode",
				ProfileResults: map[string]*fwksched.ProfileRunResult{
					"decode": {TargetEndpoints: []fwksched.Endpoint{endpointNamed("decode-pod")}},
				},
			}, []fwkrh.PreRequest{namedHook{Name: "precise"}, namedHook{Type: p2psourceconstants.P2PSourcePluginType, Name: "p2p"}})

			require.Equal(t, 1, testutil.CollectAndCount(outcomeRequests))
			assert.Equal(t, 1.0, testutil.ToFloat64(outcomeRequests.WithLabelValues("precise", RoleDecode, "missed_best", "not_picked:other", tt.recovery)))
			assert.Equal(t, 48.0, testutil.ToFloat64(outcomeTokens.WithLabelValues("precise", RoleDecode, "missed_best", "not_picked:other", tt.recovery, tt.part)))
		})
	}
}
