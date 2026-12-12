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

// Package prefixmetrics holds the metrics the approximate and precise
// prefix-cache producers share, so either deployment reports prefix-cache
// prediction under one set of metric names.
package prefixmetrics

import (
	"sync"

	"github.com/prometheus/client_golang/prometheus"
	compbasemetrics "k8s.io/component-base/metrics"
	"sigs.k8s.io/controller-runtime/pkg/metrics"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	mmobs "github.com/llm-d/llm-d-router/pkg/epp/framework/common/observability/multimodal"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// Values of the endpoint_role label: the stage the endpoint serves for the request.
const (
	RolePrefill = "prefill"
	RoleDecode  = "decode"
)

const modalityLabelHelp = "The modality label holds the request's carried modalities as a comma-joined sorted list (none for text-only, other for anything but image, audio and video); each request is observed once."

var predictedCachedTokens = prometheus.NewHistogramVec(
	prometheus.HistogramOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "prefix_predicted_cached_tokens",
		Help: metricsutil.HelpMsgWithStability(
			"Prompt tokens the producer predicted the scheduler's chosen endpoint holds in its prefix cache, per request. "+modalityLabelHelp,
			compbasemetrics.ALPHA),
		Buckets: metricsutil.TokenCountBuckets,
	},
	[]string{"plugin_name", "plugin_type", "endpoint_role", "modality"},
)

var bestPredictedCachedTokens = prometheus.NewHistogramVec(
	prometheus.HistogramOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "prefix_best_predicted_cached_tokens",
		Help: metricsutil.HelpMsgWithStability(
			"Highest prefix-cache prediction among the endpoints the scheduler selected from, per request. "+modalityLabelHelp,
			compbasemetrics.ALPHA),
		Buckets: metricsutil.TokenCountBuckets,
	},
	[]string{"plugin_name", "plugin_type", "endpoint_role", "modality"},
)

var bestAvailableCachedTokens = prometheus.NewHistogramVec(
	prometheus.HistogramOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "prefix_best_available_cached_tokens",
		Help: metricsutil.HelpMsgWithStability(
			"Highest prefix-cache prediction among the request's candidate endpoints before filtering, per request. "+modalityLabelHelp,
			compbasemetrics.ALPHA),
		Buckets: metricsutil.TokenCountBuckets,
	},
	[]string{"plugin_name", "plugin_type", "endpoint_role", "modality"},
)

var promptTokens = prometheus.NewHistogramVec(
	prometheus.HistogramOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "prefix_prompt_tokens",
		Help: metricsutil.HelpMsgWithStability(
			"Prompt tokens the producer measured its prediction against, per request. "+modalityLabelHelp,
			compbasemetrics.ALPHA),
		Buckets: metricsutil.TokenCountBuckets,
	},
	[]string{"plugin_name", "plugin_type", "endpoint_role", "modality"},
)

// Values of the reason label on llm_d_epp_prefix_gpu_miss_tokens_total: where
// the index holds the prompt tokens the chosen endpoint lacks in GPU memory.
const (
	// GPUMissFiltered tokens were in the GPU memory of an endpoint a filter removed.
	GPUMissFiltered = "filtered"
	// GPUMissNotPicked tokens were in the GPU memory of an endpoint that reached
	// the picker and was not chosen.
	GPUMissNotPicked = "not_picked"
	// GPUMissLowerTier tokens were in no endpoint's GPU memory and in a lower
	// device tier of the chosen endpoint.
	GPUMissLowerTier = "lower_tier"
	// GPUMissPeerLowerTier tokens were in no endpoint's GPU memory and only in a
	// lower device tier of another endpoint.
	GPUMissPeerLowerTier = "peer_lower_tier"
	// GPUMissUncached tokens were confirmed on no endpoint.
	GPUMissUncached = "uncached"
)

var outcomeRequests = prometheus.NewCounterVec(
	prometheus.CounterOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "prefix_cache_outcome_requests_total",
		Help: metricsutil.HelpMsgWithStability(
			"Requests by predicted prefix-cache outcome, reason for missing the best prefix and P2P recovery.",
			compbasemetrics.ALPHA),
	},
	[]string{"plugin_name", "endpoint_role", "outcome", "reason", "recovery"},
)

var outcomeTokens = prometheus.NewCounterVec(
	prometheus.CounterOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "prefix_cache_outcome_tokens_total",
		Help: metricsutil.HelpMsgWithStability(
			"Prompt tokens by prefix-cache outcome and predicted reuse (hit, pulled, lost or uncached).",
			compbasemetrics.ALPHA),
	},
	[]string{"plugin_name", "endpoint_role", "outcome", "reason", "recovery", "part"},
)

var gpuMissTokens = prometheus.NewCounterVec(
	prometheus.CounterOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "prefix_gpu_miss_tokens_total",
		Help: metricsutil.HelpMsgWithStability(
			"Prompt tokens the scheduler's chosen endpoint does not hold in GPU memory, by where the index holds them.",
			compbasemetrics.ALPHA),
	},
	[]string{"plugin_name", "plugin_type", "endpoint_role", "reason"},
)

var mmPredictedCachedTokens = prometheus.NewHistogramVec(
	prometheus.HistogramOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "prefix_mm_predicted_cached_tokens",
		Help: metricsutil.HelpMsgWithStability(
			"Multimodal prompt tokens the producer predicted the scheduler's chosen endpoint holds in its prefix cache, per request.",
			compbasemetrics.ALPHA),
		Buckets: metricsutil.TokenCountBuckets,
	},
	[]string{"plugin_name", "plugin_type", "endpoint_role"},
)

var mmPromptTokens = prometheus.NewHistogramVec(
	prometheus.HistogramOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "prefix_mm_prompt_tokens",
		Help: metricsutil.HelpMsgWithStability(
			"Multimodal prompt tokens the multimodal prediction was measured against, per request.",
			compbasemetrics.ALPHA),
		Buckets: metricsutil.TokenCountBuckets,
	},
	[]string{"plugin_name", "plugin_type", "endpoint_role"},
)

var blockSizeMismatchEndpoints = prometheus.NewGaugeVec(
	prometheus.GaugeOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "prefix_block_size_mismatch_endpoints",
		Help: metricsutil.HelpMsgWithStability(
			"Endpoints whose effective KV block size exceeds the producer's blockSizeTokens, placing the index on the 1:many mapping path.",
			compbasemetrics.ALPHA),
	},
	[]string{"plugin_name", "plugin_type"},
)

var registerOnce sync.Once

// Register makes the shared prefix metrics collectable. Every prefix producer
// instance calls it; the first call registers.
func Register() {
	registerOnce.Do(func() {
		metrics.Registry.MustRegister(predictedCachedTokens, bestPredictedCachedTokens,
			bestAvailableCachedTokens, promptTokens, gpuMissTokens, outcomeRequests, outcomeTokens,
			mmPredictedCachedTokens, mmPromptTokens, blockSizeMismatchEndpoints)
	})
}

// Prediction is one request's prefix-cache prediction in prompt tokens, taken
// over three endpoint sets that narrow into each other: every candidate the
// request could have reached, those that survived filtering and reached the
// picker of the profile PredictionTarget returns, and the one that picker
// chose. Selected <= BestPredicted <= BestAvailable holds by construction.
type Prediction struct {
	// Selected is what the producer expects the chosen endpoint to serve from
	// its prefix cache.
	Selected int
	// BestPredicted is the highest prediction the picker could have chosen.
	// The distance from Selected is what the routing decision left behind.
	BestPredicted int
	// BestAvailable is the highest prediction among the candidate endpoints
	// before filters ran. Scheduling profiles filter by endpoint role, so under
	// disaggregated prefill/decode this spans both roles while the other two
	// fields follow the prefill profile.
	BestAvailable int
	// PromptTokens is the prompt the predictions are measured against.
	PromptTokens int
}

// RecordPrediction records a request's prefix-cache prediction under role and
// modality, with modality bounded by mmobs.MetricLabel. Every field is observed
// in one call so each histogram covers the same requests, which is what lets
// their sums be divided by one another once modality is summed over.
// llm_d_epp_request_input_tokens is not a usable denominator here: it is
// recorded from the model server's response, so it omits requests that fail or
// return no usage, which these metrics still count.
func RecordPrediction(pluginName, pluginType, role, modality string, p Prediction) {
	modality = mmobs.MetricLabel(modality)
	predictedCachedTokens.WithLabelValues(pluginName, pluginType, role, modality).Observe(float64(p.Selected))
	bestPredictedCachedTokens.WithLabelValues(pluginName, pluginType, role, modality).Observe(float64(p.BestPredicted))
	bestAvailableCachedTokens.WithLabelValues(pluginName, pluginType, role, modality).Observe(float64(p.BestAvailable))
	promptTokens.WithLabelValues(pluginName, pluginType, role, modality).Observe(float64(p.PromptTokens))
}

// GPUMiss is one request's prefix position in prompt tokens over the endpoint
// sets of Prediction. Selected, BestPredicted and BestAvailable count the
// contiguous prefix held in GPU memory, and the two Confirmed fields count the
// contiguous prefix the engine confirmed in any device tier.
type GPUMiss struct {
	Selected               int
	BestPredicted          int
	BestAvailable          int
	SelectedConfirmed      int
	BestAvailableConfirmed int
	PromptTokens           int
}

// RecordGPUMiss splits the prompt tokens beyond m.Selected across the reasons,
// so the reasons of one request sum to the prompt minus its GPU hit. Tokens in
// another endpoint's GPU memory count as placement even when the chosen
// endpoint holds them in a lower tier.
func RecordGPUMiss(pluginName, pluginType, role string, m GPUMiss) {
	onChosen := max(m.BestAvailable, m.SelectedConfirmed)
	onAnyEndpoint := max(onChosen, m.BestAvailableConfirmed)
	for _, part := range []struct {
		reason string
		tokens int
	}{
		{GPUMissFiltered, m.BestAvailable - m.BestPredicted},
		{GPUMissNotPicked, m.BestPredicted - m.Selected},
		{GPUMissLowerTier, onChosen - m.BestAvailable},
		{GPUMissPeerLowerTier, onAnyEndpoint - onChosen},
		{GPUMissUncached, m.PromptTokens - onAnyEndpoint},
	} {
		if part.tokens > 0 {
			gpuMissTokens.WithLabelValues(pluginName, pluginType, role, part.reason).Add(float64(part.tokens))
		}
	}
}

// RecordMMPrediction records a request's multimodal prompt tokens alongside
// the subset the producer expects the endpoint chosen by PredictionTarget to
// serve from its prefix cache for multimodal content. Observed only for
// requests whose producer attached multimodal match info, so text-only
// requests never enter these series. The two are observed together so the
// ratio divides counts taken over the same requests.
func RecordMMPrediction(pluginName, pluginType, role string, mmPredictedCached, mmPrompt int) {
	mmPredictedCachedTokens.WithLabelValues(pluginName, pluginType, role).Observe(float64(mmPredictedCached))
	mmPromptTokens.WithLabelValues(pluginName, pluginType, role).Observe(float64(mmPrompt))
}

// SetBlockSizeMismatchEndpoints reports how many endpoints currently have an
// effective KV block size larger than the producer's blockSizeTokens.
func SetBlockSizeMismatchEndpoints(pluginName, pluginType string, count int) {
	blockSizeMismatchEndpoints.WithLabelValues(pluginName, pluginType).Set(float64(count))
}

// PredictionTarget returns the profile result whose first target endpoint the
// request's prefix-cache prediction is recorded for, and the endpoint_role to
// record it under. A request with a target in the result's prefill profile is
// attributed to that profile, because the sidecar's nixlv2 KV connector reports
// the prefiller's cached-token count. The other KV connectors report the
// decoder's count, which this does not match. It returns nil when the primary
// profile selected no endpoint.
func PredictionTarget(result *fwksched.SchedulingResult) (*fwksched.ProfileRunResult, string) {
	if result == nil {
		return nil, ""
	}
	if prefill := result.PrefillProfile(); prefill.FirstEndpoint() != nil {
		return prefill, RolePrefill
	}
	if primary := result.ProfileResults[result.PrimaryProfileName]; primary.FirstEndpoint() != nil {
		return primary, RoleDecode
	}
	return nil, ""
}
