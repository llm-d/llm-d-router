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
	"github.com/prometheus/client_golang/prometheus"
	compbasemetrics "k8s.io/component-base/metrics"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	"github.com/llm-d/llm-d-router/pkg/common/observability/toolcalling"
)

const (
	// LLMDRouterEndpointPickerSubsystem is the subsystem for llm-d router endpoint picker metrics.
	LLMDRouterEndpointPickerSubsystem = metricsutil.LLMDRouterEndpointPickerSubsystem
)

var (
	modelLabelsWithFairnessPriority      = append(append([]string{}, modelLabels...), "fairness_id", "priority")
	requestLabelsWithAPISurface          = append(append([]string{}, modelLabelsWithFairnessPriority...), "api_surface")
	requestLabelsWithAPISurfaceStreaming = append(append([]string{}, requestLabelsWithAPISurface...), "streaming")
)

// --- llm-d Request Metrics ---
var (
	llmdRequestCounter = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "request_total",
			Help:      metricsutil.HelpMsgWithStability("Total number of processed requests.", compbasemetrics.ALPHA),
		},
		requestLabelsWithAPISurface,
	)

	llmdRequestErrCounter = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "request_error_total",
			Help:      metricsutil.HelpMsgWithStability("Total number of request errors.", compbasemetrics.ALPHA),
		},
		append(append([]string{}, requestLabelsWithAPISurface...), "error_code"),
	)

	llmdFairnessIDResolvedCounter = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "fairness_id_resolved_total",
			Help:      metricsutil.HelpMsgWithStability("Total number of requests by resolved fairness ID and where the ID came from.", compbasemetrics.ALPHA),
		},
		[]string{"fairness_id", "source", "inference_pool"},
	)

	llmdFairnessIDOverflowCounter = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "fairness_id_overflow_total",
			Help:      metricsutil.HelpMsgWithStability("Total number of requests whose fairness ID was folded into the overflow label value because the label cap was full.", compbasemetrics.ALPHA),
		},
		[]string{"source", "inference_pool"},
	)

	llmdRequestOutcomeCounter = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "request_outcome_total",
			Help:      metricsutil.HelpMsgWithStability("Total number of requests by how they ended.", compbasemetrics.ALPHA),
		},
		append(append([]string{}, requestLabelsWithAPISurface...), "outcome", "reason"),
	)

	llmdBodyFieldsSanitizedTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "body_fields_sanitized_total",
			Help:      metricsutil.HelpMsgWithStability("Total number of external text-route requests where client-supplied prompt token, fingerprint, KV transfer, or EC transfer fields were stripped or rejected.", compbasemetrics.ALPHA),
		},
		[]string{"component", "route", "action"},
	)

	llmdTrustedCallerAuthFailuresTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "trusted_caller_auth_failures_total",
			Help:      metricsutil.HelpMsgWithStability("Total number of trusted caller authentication checks (body fields or routing headers) that failed, by check and reason.", compbasemetrics.ALPHA),
		},
		[]string{"check", "reason"},
	)

	llmdRequestLatencies = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "request_duration_seconds",
			Help:      metricsutil.HelpMsgWithStability("End-to-end request latency distribution in seconds.", compbasemetrics.ALPHA),
			Buckets:   metricsutil.GeneralLatencyBuckets,
		},
		requestLabelsWithAPISurface,
	)

	llmdRequestSizes = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "request_size_bytes",
			Help:      metricsutil.HelpMsgWithStability("Incoming request body size distribution in bytes.", compbasemetrics.ALPHA),
			Buckets:   metricsutil.RequestSizeBuckets,
		},
		requestLabelsWithAPISurface,
	)

	llmdRequestBodyBufferedBytes = prometheus.NewGaugeFunc(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "request_body_buffered_bytes",
			Help:      metricsutil.HelpMsgWithStability("Buffered request body bytes currently held by the EPP.", compbasemetrics.ALPHA),
		},
		func() float64 {
			if fn := requestBodyBufferedBytesProvider.Load(); fn != nil {
				return float64((*fn)())
			}
			return 0
		},
	)

	llmdRequestBodyBudgetRejections = prometheus.NewCounter(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "request_body_budget_rejections_total",
			Help:      metricsutil.HelpMsgWithStability("Requests rejected with HTTP 429 because the EPP request-body memory budget was exhausted.", compbasemetrics.ALPHA),
		},
	)

	llmdResponseSizes = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "response_size_bytes",
			Help:      metricsutil.HelpMsgWithStability("Outgoing response body size distribution in bytes.", compbasemetrics.ALPHA),
			Buckets:   []float64{1, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536},
		},
		requestLabelsWithAPISurface,
	)

	llmdInputTokens = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "request_input_tokens",
			Help:      metricsutil.HelpMsgWithStability("Input token count distribution per request.", compbasemetrics.ALPHA),
			Buckets:   metricsutil.TokenCountBuckets,
		},
		requestLabelsWithAPISurface,
	)

	llmdOutputTokens = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "request_output_tokens",
			Help:      metricsutil.HelpMsgWithStability("Output token count distribution per request.", compbasemetrics.ALPHA),
			Buckets:   []float64{1, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192},
		},
		requestLabelsWithAPISurface,
	)

	llmdPromptCachedTokens = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "request_cached_tokens",
			Help:      metricsutil.HelpMsgWithStability("Distribution of prompt tokens read from cache per request, as reported by the model server in the response.", compbasemetrics.ALPHA),
			Buckets:   metricsutil.TokenCountBuckets,
		},
		requestLabelsWithAPISurface,
	)

	llmdRunningRequests = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "request_running",
			Help:      metricsutil.HelpMsgWithStability("Current number of active running requests.", compbasemetrics.ALPHA),
		},
		requestLabelsWithAPISurface,
	)

	llmdNormalizedTimePerOutputToken = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "request_ntpot_seconds",
			Help:      metricsutil.HelpMsgWithStability("Normalized time per output token in seconds (end-to-end latency divided by output token count).", compbasemetrics.ALPHA),
			Buckets: []float64{
				0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0,
			},
		},
		requestLabelsWithAPISurface,
	)

	llmdRequestTTFT = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "request_ttft_seconds",
			Help:      metricsutil.HelpMsgWithStability("Time to first token in seconds, measured from request received to first response byte. For non-streaming requests, this equals total request duration.", compbasemetrics.ALPHA),
			Buckets: []float64{
				0.005, 0.025, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2, 3, 4, 5, 6,
				8, 10, 15, 20, 30, 45, 60, 120,
			},
		},
		requestLabelsWithAPISurfaceStreaming,
	)

	llmdRequestTPOT = newRequestTPOTHistogram(DefaultRequestTPOTBuckets)

	llmdInterTokenLatency = newInterTokenLatencyHistogram(DefaultInterTokenLatencyBuckets)
)

// --- llm-d Inference Pool Metrics ---
var (
	llmdInferencePoolAvgKVCache = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "average_kv_cache_utilization",
			Help:      metricsutil.HelpMsgWithStability("The average kv cache utilization for an inference server pool.", compbasemetrics.ALPHA),
		},
		poolLabels,
	)

	llmdInferencePoolAvgQueueSize = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "average_queue_size",
			Help:      metricsutil.HelpMsgWithStability("The average number of requests pending in the model server queue.", compbasemetrics.ALPHA),
		},
		poolLabels,
	)

	llmdInferencePoolAvgRunningRequests = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "average_running_requests",
			Help:      metricsutil.HelpMsgWithStability("The average number of running requests across model servers in the pool.", compbasemetrics.ALPHA),
		},
		poolLabels,
	)

	llmdInferencePoolStdDevKVCache = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "std_dev_kv_cache_utilization",
			Help:      metricsutil.HelpMsgWithStability("The standard deviation kv cache utilization for an inference server pool.", compbasemetrics.ALPHA),
		},
		poolLabels,
	)

	llmdInferencePoolStdDevQueueSize = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "std_dev_queue_size",
			Help:      metricsutil.HelpMsgWithStability("The standard deviation number of requests pending in the model server queue.", compbasemetrics.ALPHA),
		},
		poolLabels,
	)

	llmdInferencePoolStdDevRunningRequests = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "std_dev_running_requests",
			Help:      metricsutil.HelpMsgWithStability("The standard deviation number of running requests across model servers in the pool.", compbasemetrics.ALPHA),
		},
		poolLabels,
	)

	llmdInferencePoolReadyEndpoints = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "ready_endpoints",
			Help:      metricsutil.HelpMsgWithStability("The number of ready endpoints in the inference server pool.", compbasemetrics.ALPHA),
		},
		poolLabels,
	)
)

// --- llm-d Scheduling Metrics ---
var (
	llmdPluginProcessingLatencies = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "plugin_duration_seconds",
			Help:      metricsutil.HelpMsgWithStability("Plugin processing latency distribution in seconds for each extension point, plugin type and plugin name.", compbasemetrics.ALPHA),
			Buckets: []float64{
				0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1,
			},
		},
		[]string{"extension_point", "plugin_type", "plugin_name"},
	)

	llmdPluginDataScopeViolations = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "plugin_data_scope_violations_total",
			Help: metricsutil.HelpMsgWithStability("Total number of endpoint and per-request attribute accesses "+
				"rejected because the plugin did not declare the DataKey in Produces() or Consumes(), by extension "+
				"point, plugin type, plugin name and access kind (read or write). A non-zero value means a plugin's "+
				"implementation has drifted from its declaration; rejected reads resolve as absent and rejected "+
				"writes are dropped.", compbasemetrics.ALPHA),
		},
		[]string{"extension_point", "plugin_type", "plugin_name", "access"},
	)

	llmdPluginPanics = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "plugin_panics_total",
			Help: metricsutil.HelpMsgWithStability("Total number of plugin panics recovered, by extension point, "+
				"plugin type and plugin name.", compbasemetrics.ALPHA),
		},
		[]string{"extension_point", "plugin_type", "plugin_name"},
	)

	llmdRequestProcessingLatency = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "request_processing_duration_seconds",
			Help:      metricsutil.HelpMsgWithStability("EPP request processing latency distribution in seconds, from request receipt until the request body has been handled, including admission control.", compbasemetrics.ALPHA),
			Buckets: []float64{
				0.0005, 0.001, 0.002, 0.005, 0.01, 0.015, 0.025, 0.04, 0.06, 0.1, 0.25, 0.5, 1, 2.5, 5, 10,
			},
		},
		[]string{"api_surface"},
	)

	llmdResponseProcessingLatency = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "response_processing_duration_seconds",
			Help:      metricsutil.HelpMsgWithStability("EPP response processing latency distribution in seconds: the sum of per-chunk handler time for a streamed response, or the interval from response headers to completion for a non-streaming response.", compbasemetrics.ALPHA),
			Buckets: []float64{
				0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5,
			},
		},
		[]string{"api_surface"},
	)
)

// --- llm-d Info Metrics ---
var llmdInferenceExtensionInfo = prometheus.NewGaugeVec(
	prometheus.GaugeOpts{
		Subsystem: LLMDRouterEndpointPickerSubsystem,
		Name:      "info",
		Help:      metricsutil.HelpMsgWithStability("General information of the current build of Inference Extension.", compbasemetrics.ALPHA),
	},
	[]string{metricsutil.BuildInfoLabelCommit, metricsutil.BuildInfoLabelBuildRef},
)

// --- llm-d Flow Control Metrics ---
var (
	flowControlQueueDurationBuckets = []float64{
		0.0001, 0.0005, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0,
	}

	llmdFlowControlRequestQueueDuration = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_request_queue_duration_seconds",
			Help:      metricsutil.HelpMsgWithStability("Distribution of total time requests spend in the Flow Control layer (from enqueue to final outcome).", compbasemetrics.ALPHA),
			Buckets:   flowControlQueueDurationBuckets,
		},
		append([]string{"fairness_id", "priority", "outcome", "inference_pool"}, modelLabels...),
	)

	llmdFlowControlDispatchCycleDuration = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_dispatch_cycle_duration_seconds",
			Help:      metricsutil.HelpMsgWithStability("Distribution of time taken for each internal dispatch cycle in the Flow Control layer.", compbasemetrics.ALPHA),
			Buckets: []float64{
				0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1,
			},
		},
		[]string{},
	)

	llmdFlowControlRequestEnqueueDuration = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_request_enqueue_duration_seconds",
			Help:      metricsutil.HelpMsgWithStability("Distribution of time taken to enqueue requests into the Flow Control layer.", compbasemetrics.ALPHA),
			Buckets: []float64{
				0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1,
			},
		},
		[]string{"fairness_id", "priority", "outcome"},
	)

	llmdFlowControlQueueSize = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_queue_size",
			Help:      metricsutil.HelpMsgWithStability("Current number of requests actively held in the Flow Control queue.", compbasemetrics.ALPHA),
		},
		append([]string{"fairness_id", "priority", "inference_pool"}, modelLabels...),
	)

	llmdFlowControlReplicasQueueSize = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_replicas_queue_size",
			Help:      metricsutil.HelpMsgWithStability("Requests held in the Flow Control queues of all EPP replicas sharing the cross-replica syncer.", compbasemetrics.ALPHA),
		},
		[]string{"priority", "inference_pool"},
	)

	llmdFlowControlReplicasRecentWait = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_replicas_recent_wait_seconds",
			Help:      metricsutil.HelpMsgWithStability("Mean queue time of the requests that left the Flow Control queues of all EPP replicas sharing the cross-replica syncer in the last 30 seconds, dispatched, expired or cancelled; 0 when none.", compbasemetrics.ALPHA),
		},
		[]string{"priority", "inference_pool"},
	)

	llmdFlowControlReplicasLastDispatch = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_replicas_last_dispatch_timestamp_seconds",
			Help:      metricsutil.HelpMsgWithStability("Unix time at which any EPP replica sharing the cross-replica syncer last dispatched a request of the band; 0 when none did.", compbasemetrics.ALPHA),
		},
		[]string{"priority", "inference_pool"},
	)

	llmdFlowControlQueueBytes = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_queue_bytes",
			Help:      metricsutil.HelpMsgWithStability("Current total size in bytes of requests actively held in the Flow Control queue.", compbasemetrics.ALPHA),
		},
		append([]string{"fairness_id", "priority", "inference_pool"}, modelLabels...),
	)

	llmdFlowControlOldestQueuedRequestAge = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_oldest_queued_request_age_seconds",
			Help: metricsutil.HelpMsgWithStability(
				"Time since the oldest request still held in a priority band's Flow Control queues was enqueued, "+
					"as of the most recent queue scan; 0 when the band holds none.",
				compbasemetrics.ALPHA),
		},
		[]string{"priority", "inference_pool"},
	)

	llmdFlowControlPeerQueuedRequests = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_peer_queued_requests",
			Help: metricsutil.HelpMsgWithStability(
				"Requests queued per priority band on the other EPP replicas of the pool, including requests "+
					"dispatched and not yet on an endpoint, as last read from the cross-replica syncer. Reported only "+
					"when flowControl.crossReplica is set.",
				compbasemetrics.ALPHA),
		},
		[]string{"priority", "inference_pool"},
	)

	llmdFlowControlPoolSaturation = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_pool_saturation",
			Help: metricsutil.HelpMsgWithStability(
				"Pool saturation signal gating Flow Control dispatch. The stage label partitions by pipeline role: "+
					"'prefill' and 'decode' are per-stage signals, 'effective' is max(prefill, decode) and is the "+
					"value used for gating. 1.0 is the gating set point; values above 1.0 indicate the magnitude of "+
					"oversubscription past it. An empty pool reads as 1.0. With the default utilization detector, "+
					"endpoints with missing or stale metrics score as fully saturated "+
					"under stalenessPolicy=saturated; see flow_control_stale_endpoints.",
				compbasemetrics.ALPHA),
		},
		[]string{"inference_pool", "stage"},
	)

	llmdUtilizationDetectorFilterFailOpenTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "utilization_detector_filter_fail_open_total",
			Help: metricsutil.HelpMsgWithStability(
				"Number of Filter calls in which no candidate endpoint passed the utilization detector's limits and "+
					"freshness check, so the filter returned its input unchanged. Includes calls made by a "+
					"prefix-cache-aware admitter that references the detector.",
				compbasemetrics.ALPHA),
		},
		[]string{"detector"},
	)

	llmdConcurrencyDetectorFilterFailOpenTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "concurrency_detector_filter_fail_open_total",
			Help: metricsutil.HelpMsgWithStability(
				"Number of Filter calls in which no candidate endpoint passed the concurrency detector's limits, "+
					"so the filter returned all candidates. Includes calls made by a prefix-cache-aware admitter "+
					"that references the detector.",
				compbasemetrics.ALPHA),
		},
		[]string{"detector"},
	)

	llmdFlowControlStaleEndpoints = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_stale_endpoints",
			Help: metricsutil.HelpMsgWithStability(
				"Number of candidate endpoints whose metrics are missing or older than the staleness threshold, as of "+
					"the most recent saturation evaluation. Recorded by the utilization saturation detector, which scores "+
					"these endpoints according to stalenessPolicy: saturated by default or excluded under ignore. A nonzero "+
					"value during a dispatch stall indicates a metrics collection problem rather than genuine overload. "+
					"Labeled by the pipeline stage ('prefill' or 'decode') whose endpoints were evaluated; the stage "+
					"label is empty when the detector is evaluated without stage partitioning.",
				compbasemetrics.ALPHA),
		},
		[]string{"detector", "stage"},
	)

	llmdFlowControlDetectorSaturation = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_detector_saturation",
			Help: metricsutil.HelpMsgWithStability(
				"Saturation signal reported by an individual saturation detector, labeled by the detector reference "+
					"name and by the pipeline stage ('prefill' or 'decode') whose endpoints were evaluated. Recorded by "+
					"the max composite saturation detector for each of its children in scope on every evaluation, so operators "+
					"can tell which signal (e.g. concurrency vs queue depth) is driving flow_control_pool_saturation "+
					"in each stage. The stage label is empty when the detector is evaluated without stage partitioning.",
				compbasemetrics.ALPHA),
		},
		[]string{"detector", "stage"},
	)

	llmdFlowControlDetectorCapacity = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_detector_capacity",
			Help: metricsutil.HelpMsgWithStability(
				"Aggregate capacity of the endpoints a concurrency-detector evaluated, as of its most recent "+
					"evaluation: the sum of each endpoint's maxConcurrency (unit 'requests') or maxTokenConcurrency "+
					"(unit 'tokens'), with endpointOverrides applied. Only the unit(s) the detector's concurrencyMode "+
					"evaluates are exported. Labeled by the detector plugin name and by the "+
					"pipeline stage ('prefill' or 'decode') whose endpoints were evaluated; the stage label is empty "+
					"when the detector is evaluated without stage partitioning. Defined only when flow control is enabled.",
				compbasemetrics.ALPHA),
		},
		[]string{"detector", "stage", "unit"},
	)

	llmdFlowControlPoolCapacityRequests = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_pool_capacity_requests",
			Help: metricsutil.HelpMsgWithStability(
				"Live intake request capacity of the pool, sampled at startup and on each dispatch tick. Each "+
					"series sums endpoint request capacities by capacity_source. 'override' is a "+
					"matched endpointOverrides entry, 'engine' is the serving engine's own limit (--max-num-seqs), "+
					"'config' is the detector's explicitly configured pool-level value, and 'default' is the "+
					"detector's built-in default. A nonzero 'config' or 'default' series means some endpoints "+
					"resolved without engine data. Defined only when flow control is enabled and the active "+
					"saturation detector reports endpoint capacity.",
				compbasemetrics.ALPHA),
		},
		[]string{"inference_pool", "capacity_source"},
	)

	llmdFlowControlPoolCapacityTokens = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_pool_capacity_tokens",
			Help: metricsutil.HelpMsgWithStability(
				"Live intake token capacity of the pool, sampled at startup and on each dispatch tick. Each "+
					"series sums endpoint token capacities by capacity_source. 'override' is a "+
					"matched endpointOverrides entry, 'config' is the detector's explicitly configured pool-level "+
					"value, and 'default' is the detector's built-in default. The token limit never resolves from "+
					"the engine, so the 'engine' series is always zero. A nonzero 'config' or 'default' series "+
					"means some endpoints resolved without engine data. Defined only when flow control is enabled "+
					"and the active saturation detector reports endpoint capacity.",
				compbasemetrics.ALPHA),
		},
		[]string{"inference_pool", "capacity_source"},
	)

	llmdFlowControlEffectiveRequestBudget = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_effective_request_budget",
			Help: metricsutil.HelpMsgWithStability(
				"Per-endpoint request capacity this EPP replica enforces when a concurrency-detector has "+
					"dynamicBudget enabled: ceil(maxConcurrency / budget_replicas * budgetOversubscription). "+
					"Labeled by the detector plugin name.",
				compbasemetrics.ALPHA),
		},
		[]string{"detector"},
	)

	llmdFlowControlBudgetReplicas = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_budget_replicas",
			Help: metricsutil.HelpMsgWithStability(
				"EPP replica count a concurrency-detector with dynamicBudget enabled divides maxConcurrency by, "+
					"this replica included. Labeled by the detector plugin name.",
				compbasemetrics.ALPHA),
		},
		[]string{"detector"},
	)

	llmdFlowControlLocalInflightRequests = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_local_inflight_requests",
			Help: metricsutil.HelpMsgWithStability(
				"Requests in flight from this EPP replica on the endpoints a concurrency-detector with dynamicBudget "+
					"enabled evaluated, as of its most recent evaluation, excluding peer replicas. Labeled by the "+
					"detector plugin name and by the pipeline stage ('prefill' or 'decode') whose endpoints were "+
					"evaluated; the stage label is empty when the detector is evaluated without stage partitioning.",
				compbasemetrics.ALPHA),
		},
		[]string{"detector", "stage"},
	)

	llmdFlowControlCapacityUtilizationRequests = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_capacity_utilization_requests",
			Help: metricsutil.HelpMsgWithStability(
				"Fraction of a priority band's effective request-count capacity currently occupied, aggregated over "+
					"every flow in the band (0.0-1.0). The denominator falls back to a default when the band does not "+
					"configure one, so every configured band reports a series. The all-bands rollup is a separate "+
					"metric, flow_control_global_capacity_utilization_requests.",
				compbasemetrics.ALPHA),
		},
		[]string{"priority", "inference_pool"},
	)

	llmdFlowControlCapacityUtilizationBytes = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_capacity_utilization_bytes",
			Help: metricsutil.HelpMsgWithStability(
				"Fraction of a priority band's effective byte-size capacity currently occupied, aggregated over every "+
					"flow in the band (0.0-1.0). The denominator falls back to a default when the band does not "+
					"configure one, so every configured band reports a series. The all-bands rollup is a separate "+
					"metric, flow_control_global_capacity_utilization_bytes.",
				compbasemetrics.ALPHA),
		},
		[]string{"priority", "inference_pool"},
	)

	llmdFlowControlGlobalCapacityUtilizationRequests = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_global_capacity_utilization_requests",
			Help: metricsutil.HelpMsgWithStability(
				"Fraction of the global request-count capacity currently occupied across all priority bands (0.0-1.0). "+
					"Global capacity is optional and unset by default; this series is emitted only when it is "+
					"configured. Kept separate from flow_control_capacity_utilization_requests so aggregations over "+
					"the per-band family do not double count the rollup.",
				compbasemetrics.ALPHA),
		},
		[]string{"inference_pool"},
	)

	llmdFlowControlGlobalCapacityUtilizationBytes = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_global_capacity_utilization_bytes",
			Help: metricsutil.HelpMsgWithStability(
				"Fraction of the global byte-size capacity currently occupied across all priority bands (0.0-1.0). "+
					"Global capacity is optional and unset by default; this series is emitted only when it is "+
					"configured. Kept separate from flow_control_capacity_utilization_bytes so aggregations over the "+
					"per-band family do not double count the rollup.",
				compbasemetrics.ALPHA),
		},
		[]string{"inference_pool"},
	)

	llmdFlowControlRequestsTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_requests_total",
			Help:      metricsutil.HelpMsgWithStability("Total number of requests processed by the Flow Control layer.", compbasemetrics.ALPHA),
		},
		[]string{"outcome", "priority", "inference_pool"},
	)

	llmdFlowControlResumedQueueSize = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_resumed_queue_size",
			Help:      metricsutil.HelpMsgWithStability("Current number of resumed requests actively held in the Flow Control queue.", compbasemetrics.ALPHA),
		},
		[]string{"priority", "inference_pool"},
	)

	llmdFlowControlResumedRequestsTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_resumed_requests_total",
			Help:      metricsutil.HelpMsgWithStability("Total number of resumed requests processed by the Flow Control layer.", compbasemetrics.ALPHA),
		},
		[]string{"outcome", "priority", "inference_pool"},
	)

	llmdFlowControlResumedRequestQueueDuration = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_resumed_request_queue_duration_seconds",
			Help:      metricsutil.HelpMsgWithStability("Distribution of total time resumed requests spend in the Flow Control layer (from enqueue to final outcome).", compbasemetrics.ALPHA),
			Buckets:   flowControlQueueDurationBuckets,
		},
		[]string{"priority", "outcome", "inference_pool"},
	)

	llmdFlowControlRevocationsIssuedTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_revocations_issued_total",
			Help:      metricsutil.HelpMsgWithStability("Total number of in-flight eviction revocations issued, labeled by the demand band's priority.", compbasemetrics.ALPHA),
		},
		[]string{"priority", "inference_pool"},
	)

	llmdFlowControlRevocationsTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_revocations_total",
			Help:      metricsutil.HelpMsgWithStability("Total number of in-flight eviction revocations by terminal outcome (confirmed, timed_out). Every issued revocation eventually increments exactly one outcome.", compbasemetrics.ALPHA),
		},
		[]string{"outcome", "inference_pool"},
	)

	llmdFlowControlReclaimTarget = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_reclaim_target",
			Help:      metricsutil.HelpMsgWithStability("Last computed reclamation deficit, in saturation-gauge units.", compbasemetrics.ALPHA),
		},
		[]string{"inference_pool"},
	)

	llmdFlowControlPendingReclaim = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_pending_reclaim",
			Help:      metricsutil.HelpMsgWithStability("Sum of outstanding and cooling pending-reclaim debits, in saturation-gauge units.", compbasemetrics.ALPHA),
		},
		[]string{"inference_pool"},
	)

	llmdFlowControlRevocationConfirmationDuration = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_revocation_confirmation_seconds",
			Help:      metricsutil.HelpMsgWithStability("Time from revocation issue to confirmed stream termination.", compbasemetrics.ALPHA),
			Buckets:   []float64{0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10},
		},
		[]string{"inference_pool"},
	)

	llmdFlowControlRunAheadLimit = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_run_ahead_limit",
			Help:      metricsutil.HelpMsgWithStability("Active adaptive run-ahead limit applied for a pipeline stage.", compbasemetrics.ALPHA),
		},
		[]string{"inference_pool", "stage"},
	)

	llmdFlowControlRunAheadLittlesLawCap = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_run_ahead_littles_law_cap",
			Help:      metricsutil.HelpMsgWithStability("Current Little's Law run-ahead ceiling computed from decode completion rate, prefill duration, and lease TTL.", compbasemetrics.ALPHA),
		},
		[]string{"inference_pool", "stage"},
	)

	llmdFlowControlRunAheadDecodeRate = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_run_ahead_decode_rate_per_second",
			Help:      metricsutil.HelpMsgWithStability("Sliding-window decode completion rate in requests per second used by adaptive run-ahead control.", compbasemetrics.ALPHA),
		},
		[]string{"inference_pool", "stage"},
	)

	llmdFlowControlRunAheadAdjustmentsTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_run_ahead_adjustments_total",
			Help:      metricsutil.HelpMsgWithStability("Total number of adaptive run-ahead limit adjustments by reason.", compbasemetrics.ALPHA),
		},
		[]string{"inference_pool", "stage", "reason"},
	)

	llmdFlowControlRunAheadDegraded = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "flow_control_run_ahead_degraded",
			Help:      metricsutil.HelpMsgWithStability("Whether adaptive run-ahead control is degraded to the static fallback limit (1 while degraded, 0 otherwise).", compbasemetrics.ALPHA),
		},
		[]string{"inference_pool", "stage"},
	)
)

// --- llm-d Inference Model Rewrite Metrics ---
var llmdInferenceModelRewriteDecisionsTotal = prometheus.NewCounterVec(
	prometheus.CounterOpts{
		Subsystem: LLMDRouterEndpointPickerSubsystem,
		Name:      "model_rewrite_decisions_total",
		Help:      metricsutil.HelpMsgWithStability("Total number of inference model rewrite decisions.", compbasemetrics.ALPHA),
	},
	[]string{"model_rewrite_name", "model_name", "target_model"},
)

// --- llm-d Data-layer Metrics ---
var (
	// LlmdDataLayerPollErrorsTotal records data-source poll errors per source type.
	LlmdDataLayerPollErrorsTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "datalayer_poll_errors_total",
			Help:      metricsutil.HelpMsgWithStability("Data-source poll errors per source type.", compbasemetrics.ALPHA),
		},
		[]string{"source_type"},
	)

	// LlmdDataLayerExtractErrorsTotal records extract errors per source/extractor type.
	LlmdDataLayerExtractErrorsTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "datalayer_extract_errors_total",
			Help:      metricsutil.HelpMsgWithStability("Extract errors per source/extractor type.", compbasemetrics.ALPHA),
		},
		[]string{"source_type", "extractor_type"},
	)

	// LlmdDataLayerPollsTotal records data-source polls per source type and outcome.
	LlmdDataLayerPollsTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "datalayer_polls_total",
			Help:      metricsutil.HelpMsgWithStability("Data-source polls per source type and outcome.", compbasemetrics.ALPHA),
		},
		[]string{"source_type", "outcome"},
	)

	// LlmdDataLayerPollDuration records data-source poll duration per source type.
	// The ladder resolves sub-millisecond polls and ends past the 1s per-poll
	// deadline, so a timed-out poll lands in the last finite bucket.
	LlmdDataLayerPollDuration = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "datalayer_poll_duration_seconds",
			Help:      metricsutil.HelpMsgWithStability("Data-source poll duration per source type.", compbasemetrics.ALPHA),
			Buckets:   []float64{0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5},
		},
		[]string{"source_type"},
	)

	// LlmdCrossReplicaPublishesTotal records cross-replica publishes, one per
	// endpoint or flow control state, per state key and outcome.
	LlmdCrossReplicaPublishesTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "cross_replica_publishes_total",
			Help:      metricsutil.HelpMsgWithStability("Per-endpoint or per-flow-control-state cross-replica state publishes per state key and outcome.", compbasemetrics.ALPHA),
		},
		[]string{"state_key", "outcome"},
	)

	// LlmdCrossReplicaLastPublishTimestamp records when a state key last
	// completed a clean publish cycle (every attempted endpoint or flow control state
	// published), so time() minus it bounds how old this replica's shared
	// state can be for its peers.
	LlmdCrossReplicaLastPublishTimestamp = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "cross_replica_last_publish_timestamp_seconds",
			Help:      metricsutil.HelpMsgWithStability("Unix time of the last cross-replica publish cycle in which every attempted endpoint or priority band published, per state key.", compbasemetrics.ALPHA),
		},
		[]string{"state_key"},
	)

	// LlmdCrossReplicaPublishCycleDuration records how long one publish cycle
	// over every registered endpoint takes. The ladder starts below the 200ms
	// default sync interval and ends past it, since a cycle slower than the
	// interval delays the next one.
	LlmdCrossReplicaPublishCycleDuration = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "cross_replica_publish_cycle_duration_seconds",
			Help:      metricsutil.HelpMsgWithStability("Duration of one cross-replica publish cycle over all registered endpoints.", compbasemetrics.ALPHA),
			Buckets:   []float64{0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1, 2.5},
		},
		[]string{},
	)
)

// --- Tool-calling request field integrity metric ---
var llmdToolCallingFieldStatusTotal = prometheus.NewCounterVec(
	prometheus.CounterOpts{
		Subsystem: LLMDRouterEndpointPickerSubsystem,
		Name:      "tool_calling_field_status_total",
		Help:      metricsutil.HelpMsgWithStability("Tool-calling request field outcomes by component, direction, field, and status.", compbasemetrics.ALPHA),
	},
	[]string{
		toolcalling.MetricLabelComponent,
		toolcalling.MetricLabelDirection,
		toolcalling.MetricLabelField,
		toolcalling.MetricLabelStatus,
	},
)

var (
	// DescInferencePoolPerEndpointQueueSize is the standardized exported prometheus descriptor.
	DescInferencePoolPerEndpointQueueSize = prometheus.NewDesc(
		"llm_d_epp_per_endpoint_queue_size",
		metricsutil.HelpMsgWithStability("The total number of requests pending in the model server queue for each underlying endpoint.", compbasemetrics.ALPHA),
		[]string{
			"name",
			"model_server_endpoint",
		}, nil,
	)

	// The NIXL descriptors expose counters the model server reports.
	DescInferencePoolPerEndpointNixlFailedTransfers = prometheus.NewDesc(
		"llm_d_epp_per_endpoint_nixl_failed_transfers_total",
		metricsutil.HelpMsgWithStability("The number of failed NIXL KV cache transfers reported by each underlying endpoint.", compbasemetrics.ALPHA),
		[]string{
			"name",
			"model_server_endpoint",
		}, nil,
	)
	DescInferencePoolPerEndpointNixlFailedNotifications = prometheus.NewDesc(
		"llm_d_epp_per_endpoint_nixl_failed_notifications_total",
		metricsutil.HelpMsgWithStability("The number of failed NIXL KV cache notifications reported by each underlying endpoint.", compbasemetrics.ALPHA),
		[]string{
			"name",
			"model_server_endpoint",
		}, nil,
	)
	DescInferencePoolPerEndpointNixlKVExpiredRequests = prometheus.NewDesc(
		"llm_d_epp_per_endpoint_nixl_kv_expired_requests_total",
		metricsutil.HelpMsgWithStability("The number of requests whose KV cache expired before it was read, reported by each underlying endpoint.", compbasemetrics.ALPHA),
		[]string{
			"name",
			"model_server_endpoint",
		}, nil,
	)
	DescInferencePoolPerEndpointNixlDeclinedReads = prometheus.NewDesc(
		"llm_d_epp_per_endpoint_nixl_declined_reads_total",
		metricsutil.HelpMsgWithStability("The number of NIXL KV cache reads declined by each underlying endpoint.", compbasemetrics.ALPHA),
		[]string{
			"name",
			"model_server_endpoint",
		}, nil,
	)
)
