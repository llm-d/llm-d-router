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

package metrics

import (
	"slices"

	"github.com/prometheus/client_golang/prometheus"
	compbasemetrics "k8s.io/component-base/metrics"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	kvcachemetrics "github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
)

// Prometheus names of the two histograms that also have dedicated,
// deprecated configuration fields.
const (
	RequestTPOTHistogramName = LLMDRouterEndpointPickerSubsystem + "_request_streaming_tpot_seconds"
	RequestITLHistogramName  = LLMDRouterEndpointPickerSubsystem + "_request_streaming_itl_seconds"
)

// overridableHistograms maps a full Prometheus metric name to the function
// that replaces the package variable holding that histogram. Registration
// applies these before the collectors reach the registry because a registered
// HistogramVec cannot change its buckets.
//
// Each entry repeats the metric name its constructor passes to
// newEPPHistogramVec, and each constructor serves one entry and one variable
// initializer. One table of name, help, labels, defaults and target would
// remove both, at the cost of moving every histogram's definition out of
// llm_d_router_metrics.go, away from the metrics it sits with.
var overridableHistograms = map[string]func([]float64){
	LLMDRouterEndpointPickerSubsystem + "_request_duration_seconds": func(edges []float64) {
		llmdRequestLatencies = newRequestDurationHistogram(edges)
	},
	LLMDRouterEndpointPickerSubsystem + "_request_size_bytes": func(edges []float64) {
		llmdRequestSizes = newRequestSizeHistogram(edges)
	},
	LLMDRouterEndpointPickerSubsystem + "_response_size_bytes": func(edges []float64) {
		llmdResponseSizes = newResponseSizeHistogram(edges)
	},
	LLMDRouterEndpointPickerSubsystem + "_request_input_tokens": func(edges []float64) {
		llmdInputTokens = newInputTokensHistogram(edges)
	},
	LLMDRouterEndpointPickerSubsystem + "_request_output_tokens": func(edges []float64) {
		llmdOutputTokens = newOutputTokensHistogram(edges)
	},
	LLMDRouterEndpointPickerSubsystem + "_request_cached_tokens": func(edges []float64) {
		llmdPromptCachedTokens = newPromptCachedTokensHistogram(edges)
	},
	LLMDRouterEndpointPickerSubsystem + "_request_ntpot_seconds": func(edges []float64) {
		llmdNormalizedTimePerOutputToken = newNTPOTHistogram(edges)
	},
	LLMDRouterEndpointPickerSubsystem + "_request_ttft_seconds": func(edges []float64) {
		llmdRequestTTFT = newTTFTHistogram(edges)
	},
	RequestTPOTHistogramName: func(edges []float64) {
		llmdRequestTPOT = newRequestTPOTHistogram(edges)
	},
	RequestITLHistogramName: func(edges []float64) {
		llmdInterTokenLatency = newInterTokenLatencyHistogram(edges)
	},
	LLMDRouterEndpointPickerSubsystem + "_plugin_duration_seconds": func(edges []float64) {
		llmdPluginProcessingLatencies = newPluginProcessingHistogram(edges)
	},
	LLMDRouterEndpointPickerSubsystem + "_request_processing_duration_seconds": func(edges []float64) {
		llmdRequestProcessingLatency = newRequestProcessingHistogram(edges)
	},
	LLMDRouterEndpointPickerSubsystem + "_response_processing_duration_seconds": func(edges []float64) {
		llmdResponseProcessingLatency = newResponseProcessingHistogram(edges)
	},
	LLMDRouterEndpointPickerSubsystem + "_flow_control_request_queue_duration_seconds": func(edges []float64) {
		llmdFlowControlRequestQueueDuration = newFlowControlRequestQueueHistogram(edges)
	},
	LLMDRouterEndpointPickerSubsystem + "_flow_control_dispatch_cycle_duration_seconds": func(edges []float64) {
		llmdFlowControlDispatchCycleDuration = newFlowControlDispatchCycleHistogram(edges)
	},
	LLMDRouterEndpointPickerSubsystem + "_flow_control_request_enqueue_duration_seconds": func(edges []float64) {
		llmdFlowControlRequestEnqueueDuration = newFlowControlRequestEnqueueHistogram(edges)
	},
	LLMDRouterEndpointPickerSubsystem + "_flow_control_resumed_request_queue_duration_seconds": func(edges []float64) {
		llmdFlowControlResumedRequestQueueDuration = newFlowControlResumedRequestQueueHistogram(edges)
	},
	LLMDRouterEndpointPickerSubsystem + "_flow_control_revocation_confirmation_seconds": func(edges []float64) {
		llmdFlowControlRevocationConfirmationDuration = newFlowControlRevocationConfirmationHistogram(edges)
	},
	LLMDRouterEndpointPickerSubsystem + "_datalayer_poll_duration_seconds": func(edges []float64) {
		LlmdDataLayerPollDuration = newDataLayerPollHistogram(edges)
	},
	LLMDRouterEndpointPickerSubsystem + "_cross_replica_publish_cycle_duration_seconds": func(edges []float64) {
		LlmdCrossReplicaPublishCycleDuration = newCrossReplicaPublishCycleHistogram(edges)
	},
	LLMDRouterEndpointPickerSubsystem + "_extproc_stream_duration_seconds": func(edges []float64) {
		extProcStreamDuration = newExtProcStreamHistogram(edges)
	},
}

// IsOverridableHistogram reports whether name can appear under
// metrics.histogramBuckets. The KV-cache histograms are rebuilt in their own
// package, which owns their definitions.
func IsOverridableHistogram(name string) bool {
	if _, ok := overridableHistograms[name]; ok {
		return true
	}
	return kvcachemetrics.IsConfigurableHistogram(name)
}

// OverridableHistogramNames returns the supported histogram names in sorted
// order, for validation error messages.
func OverridableHistogramNames() []string {
	names := make([]string, 0, len(overridableHistograms)+len(kvcachemetrics.ConfigurableHistogramNames()))
	for name := range overridableHistograms {
		names = append(names, name)
	}
	names = append(names, kvcachemetrics.ConfigurableHistogramNames()...)
	slices.Sort(names)
	return names
}

// newEPPHistogramVec builds a histogram in the EPP subsystem over the given
// bucket edges. The edges are copied so later mutation of the caller's slice,
// such as a config's backing array, cannot change a registered collector.
func newEPPHistogramVec(name, help string, edges []float64, labels []string) *prometheus.HistogramVec {
	return prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      name,
			Help:      help,
			Buckets:   append([]float64(nil), edges...),
		},
		labels,
	)
}

var (
	defaultResponseSizeBuckets = []float64{
		1, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536,
	}

	defaultOutputTokenBuckets = []float64{
		1, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192,
	}

	defaultNTPOTBuckets = []float64{
		0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0,
	}

	defaultTTFTBuckets = []float64{
		0.005, 0.025, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2, 3, 4, 5, 6,
		8, 10, 15, 20, 30, 45, 60, 120,
	}

	// defaultPluginProcessingBuckets, defaultFlowControlDispatchCycleBuckets
	// and defaultFlowControlRequestEnqueueBuckets hold the same edges today.
	// Three definitions let one histogram's default change without the others.
	defaultPluginProcessingBuckets = []float64{
		0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1,
	}

	defaultRequestProcessingBuckets = []float64{
		0.0005, 0.001, 0.002, 0.005, 0.01, 0.015, 0.025, 0.04, 0.06, 0.1, 0.25, 0.5, 1, 2.5, 5, 10,
	}

	defaultResponseProcessingBuckets = []float64{
		0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5,
	}

	defaultFlowControlDispatchCycleBuckets = []float64{
		0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1,
	}

	defaultFlowControlRequestEnqueueBuckets = []float64{
		0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1,
	}

	defaultFlowControlRevocationConfirmationBuckets = []float64{
		0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10,
	}

	defaultDataLayerPollBuckets = []float64{
		0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5,
	}

	defaultCrossReplicaPublishCycleBuckets = []float64{
		0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1, 2.5,
	}

	defaultExtProcStreamBuckets = []float64{
		0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1, 5, 10, 30, 60, 120, 300, 600,
	}
)

func newRequestDurationHistogram(edges []float64) *prometheus.HistogramVec {
	return newEPPHistogramVec("request_duration_seconds",
		metricsutil.HelpMsgWithStability("End-to-end request latency distribution in seconds.", compbasemetrics.ALPHA),
		edges, requestLabelsWithAPISurface)
}

func newRequestSizeHistogram(edges []float64) *prometheus.HistogramVec {
	return newEPPHistogramVec("request_size_bytes",
		metricsutil.HelpMsgWithStability("Incoming request body size distribution in bytes.", compbasemetrics.ALPHA),
		edges, requestLabelsWithAPISurface)
}

func newResponseSizeHistogram(edges []float64) *prometheus.HistogramVec {
	return newEPPHistogramVec("response_size_bytes",
		metricsutil.HelpMsgWithStability("Outgoing response body size distribution in bytes.", compbasemetrics.ALPHA),
		edges, requestLabelsWithAPISurface)
}

func newInputTokensHistogram(edges []float64) *prometheus.HistogramVec {
	return newEPPHistogramVec("request_input_tokens",
		metricsutil.HelpMsgWithStability("Input token count distribution per request.", compbasemetrics.ALPHA),
		edges, requestLabelsWithAPISurface)
}

func newOutputTokensHistogram(edges []float64) *prometheus.HistogramVec {
	return newEPPHistogramVec("request_output_tokens",
		metricsutil.HelpMsgWithStability("Output token count distribution per request.", compbasemetrics.ALPHA),
		edges, requestLabelsWithAPISurface)
}

func newPromptCachedTokensHistogram(edges []float64) *prometheus.HistogramVec {
	return newEPPHistogramVec("request_cached_tokens",
		metricsutil.HelpMsgWithStability("Distribution of prompt tokens read from cache per request, as reported by the model server in the response.", compbasemetrics.ALPHA),
		edges, requestLabelsWithAPISurface)
}

func newNTPOTHistogram(edges []float64) *prometheus.HistogramVec {
	return newEPPHistogramVec("request_ntpot_seconds",
		metricsutil.HelpMsgWithStability("Normalized time per output token in seconds (end-to-end latency divided by output token count).", compbasemetrics.ALPHA),
		edges, requestLabelsWithAPISurface)
}

func newTTFTHistogram(edges []float64) *prometheus.HistogramVec {
	return newEPPHistogramVec("request_ttft_seconds",
		metricsutil.HelpMsgWithStability("Time to first token in seconds, measured from request received to first response byte. For non-streaming requests, this equals total request duration.", compbasemetrics.ALPHA),
		edges, requestLabelsWithAPISurfaceStreaming)
}

func newPluginProcessingHistogram(edges []float64) *prometheus.HistogramVec {
	return newEPPHistogramVec("plugin_duration_seconds",
		metricsutil.HelpMsgWithStability("Plugin processing latency distribution in seconds for each extension point, plugin type and plugin name.", compbasemetrics.ALPHA),
		edges, []string{"extension_point", "plugin_type", "plugin_name"})
}

func newRequestProcessingHistogram(edges []float64) *prometheus.HistogramVec {
	return newEPPHistogramVec("request_processing_duration_seconds",
		metricsutil.HelpMsgWithStability("EPP request processing latency distribution in seconds, from request receipt until the request body has been handled, including admission control.", compbasemetrics.ALPHA),
		edges, []string{"api_surface"})
}

func newResponseProcessingHistogram(edges []float64) *prometheus.HistogramVec {
	return newEPPHistogramVec("response_processing_duration_seconds",
		metricsutil.HelpMsgWithStability("EPP response processing latency distribution in seconds: the sum of per-chunk handler time for a streamed response, or the interval from response headers to completion for a non-streaming response.", compbasemetrics.ALPHA),
		edges, []string{"api_surface"})
}

func newFlowControlRequestQueueHistogram(edges []float64) *prometheus.HistogramVec {
	return newEPPHistogramVec("flow_control_request_queue_duration_seconds",
		metricsutil.HelpMsgWithStability("Distribution of total time requests spend in the Flow Control layer (from enqueue to final outcome).", compbasemetrics.ALPHA),
		edges, append([]string{"fairness_id", "priority", "outcome", "inference_pool"}, modelLabels...))
}

func newFlowControlDispatchCycleHistogram(edges []float64) *prometheus.HistogramVec {
	return newEPPHistogramVec("flow_control_dispatch_cycle_duration_seconds",
		metricsutil.HelpMsgWithStability("Distribution of time taken for each internal dispatch cycle in the Flow Control layer.", compbasemetrics.ALPHA),
		edges, []string{})
}

func newFlowControlRequestEnqueueHistogram(edges []float64) *prometheus.HistogramVec {
	return newEPPHistogramVec("flow_control_request_enqueue_duration_seconds",
		metricsutil.HelpMsgWithStability("Distribution of time taken to enqueue requests into the Flow Control layer.", compbasemetrics.ALPHA),
		edges, []string{"fairness_id", "priority", "outcome"})
}

func newFlowControlResumedRequestQueueHistogram(edges []float64) *prometheus.HistogramVec {
	return newEPPHistogramVec("flow_control_resumed_request_queue_duration_seconds",
		metricsutil.HelpMsgWithStability("Distribution of total time resumed requests spend in the Flow Control layer (from enqueue to final outcome).", compbasemetrics.ALPHA),
		edges, []string{"priority", "outcome", "inference_pool"})
}

func newFlowControlRevocationConfirmationHistogram(edges []float64) *prometheus.HistogramVec {
	return newEPPHistogramVec("flow_control_revocation_confirmation_seconds",
		metricsutil.HelpMsgWithStability("Time from revocation issue to confirmed stream termination.", compbasemetrics.ALPHA),
		edges, []string{"inference_pool"})
}

func newDataLayerPollHistogram(edges []float64) *prometheus.HistogramVec {
	return newEPPHistogramVec("datalayer_poll_duration_seconds",
		metricsutil.HelpMsgWithStability("Data-source poll duration per source type.", compbasemetrics.ALPHA),
		edges, []string{"source_type"})
}

func newCrossReplicaPublishCycleHistogram(edges []float64) *prometheus.HistogramVec {
	return newEPPHistogramVec("cross_replica_publish_cycle_duration_seconds",
		metricsutil.HelpMsgWithStability("Duration of one cross-replica publish cycle over all registered endpoints.", compbasemetrics.ALPHA),
		edges, []string{})
}

func newExtProcStreamHistogram(edges []float64) prometheus.Histogram {
	return prometheus.NewHistogram(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "extproc_stream_duration_seconds",
			Help:      metricsutil.HelpMsgWithStability("Duration an ext_proc gRPC stream stays open, in seconds.", compbasemetrics.ALPHA),
			Buckets:   append([]float64(nil), edges...),
		},
	)
}
