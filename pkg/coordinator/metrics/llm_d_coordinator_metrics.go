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
)

// Request family. Recorded by the inbound request handler; observes every
// client request the coordinator accepts, including bodies that fail
// pre-parse validation (413, unreadable body, invalid JSON).
var (
	buildInfo = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "info",
			Help:      metricsutil.HelpMsgWithStability("General information of the current build of the coordinator.", compbasemetrics.ALPHA),
		},
		[]string{metricsutil.BuildInfoLabelCommit, metricsutil.BuildInfoLabelBuildRef},
	)

	requestTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "request_total",
			Help:      metricsutil.HelpMsgWithStability("Total number of inbound client requests, including malformed ones.", compbasemetrics.ALPHA),
		},
		modelLabel,
	)

	requestErrorTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "request_error_total",
			Help:      metricsutil.HelpMsgWithStability("Total number of failed client requests.", compbasemetrics.ALPHA),
		},
		withLabel(modelLabel, "error_code"),
	)

	requestDuration = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "request_duration_seconds",
			Help:      metricsutil.HelpMsgWithStability("End-to-end request latency distribution in seconds.", compbasemetrics.ALPHA),
			Buckets:   metricsutil.GeneralLatencyBuckets,
		},
		modelLabel,
	)

	requestTTFT = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "request_ttft_seconds",
			Help:      metricsutil.HelpMsgWithStability("Time to first token in seconds for streamed client requests, measured from request received to the first response body byte written to the client with a 2xx status.", compbasemetrics.ALPHA),
			Buckets:   metricsutil.GeneralLatencyBuckets,
		},
		modelLabel,
	)

	requestNTPOT = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "request_ntpot_seconds",
			Help:      metricsutil.HelpMsgWithStability("Normalized time per output token in seconds for client requests whose response reported an output token count, measured as the end-to-end request latency divided by that count.", compbasemetrics.ALPHA),
			Buckets:   metricsutil.NormalizedLatencyBuckets,
		},
		modelLabel,
	)

	requestSize = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "request_size_bytes",
			Help:      metricsutil.HelpMsgWithStability("Incoming request body size distribution in bytes.", compbasemetrics.ALPHA),
			Buckets:   metricsutil.RequestSizeBuckets,
		},
		modelLabel,
	)

	requestInputTokens = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "request_input_tokens",
			Help:      metricsutil.HelpMsgWithStability("Prompt token count distribution per client request, measured after render.", compbasemetrics.ALPHA),
			Buckets:   metricsutil.TokenCountBuckets,
		},
		modelLabel,
	)

	requestRunning = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "request_running",
			Help:      metricsutil.HelpMsgWithStability("Requests currently being processed by the coordinator.", compbasemetrics.ALPHA),
		},
		modelLabel,
	)

	bodyFieldsSanitizedTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "body_fields_sanitized_total",
			Help:      metricsutil.HelpMsgWithStability("Total number of external text-route requests where client-supplied prompt token, fingerprint, KV transfer, or EC transfer fields were stripped or rejected.", compbasemetrics.ALPHA),
		},
		[]string{"component", "route", "action"},
	)

	callbackUnmatchedTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "callback_unmatched_total",
			Help:      metricsutil.HelpMsgWithStability("Total number of loopback generation callbacks that match no open client request.", compbasemetrics.ALPHA),
		},
		[]string{"reason"},
	)

	renderInflight = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "render_inflight",
			Help:      metricsutil.HelpMsgWithStability("Requests that hold a render slot of the loopback frontend.", compbasemetrics.ALPHA),
		},
		[]string{},
	)
)

// Pipeline step family. Recorded by the pipeline executor around every
// step it runs; captures each stage's total wall time (local work plus all
// backend calls the stage makes) and the failures attributable to it.
var (
	stepDuration = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "step_duration_seconds",
			Help:      metricsutil.HelpMsgWithStability("Per-step wall-time latency distribution in seconds.", compbasemetrics.ALPHA),
			Buckets:   metricsutil.GeneralLatencyBuckets,
		},
		stepLabel,
	)

	stepErrorTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "step_errors_total",
			Help:      metricsutil.HelpMsgWithStability("Total number of pipeline-step failures.", compbasemetrics.ALPHA),
		},
		withLabel(stepLabel, "error_code"),
	)

	stepRerunTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "step_reruns_total",
			Help:      metricsutil.HelpMsgWithStability("Total number of re-runs that a pipeline step requested after a retryable upstream failure.", compbasemetrics.ALPHA),
		},
		stepLabel,
	)

	stepRunning = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "step_running",
			Help:      metricsutil.HelpMsgWithStability("Requests currently executing each pipeline step. For decode this stays high while the response streams.", compbasemetrics.ALPHA),
		},
		stepLabel,
	)
)

// Upstream call family. Recorded once per outbound HTTP call by the step
// that makes it: encode contributes one observation per multimodal entry
// and replace-media-urls one per URL, so this counter exceeds the number of
// step executions by the fan-out factor. Failures roll up into
// step_errors_total, so there is no upstream_request_error_total.
var (
	upstreamRequestTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "upstream_request_total",
			Help:      metricsutil.HelpMsgWithStability("Total number of outbound calls to upstream services, one per call.", compbasemetrics.ALPHA),
		},
		upstreamLabel,
	)

	upstreamRequestDuration = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "upstream_request_duration_seconds",
			Help:      metricsutil.HelpMsgWithStability("Latency distribution of a single outbound call to an upstream service.", compbasemetrics.ALPHA),
			Buckets:   metricsutil.GeneralLatencyBuckets,
		},
		upstreamLabel,
	)
)

// Execution path and conditional-decode probe outcome. execution_path_total
// records which set of disaggregation phases actually ran for each client
// request; conditional_decode_probes_total records how the decode worker
// answered the conditional-decode probe (served the request inline vs
// deferred to the full pipeline). The coordinator sees only the probe
// status, not the reason behind it.
var (
	executionPathTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "execution_path_total",
			Help:      metricsutil.HelpMsgWithStability("Total number of client requests by the set of disaggregation phases actually executed.", compbasemetrics.ALPHA),
		},
		withLabel(modelLabel, "path"),
	)

	conditionalDecodeProbesTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "conditional_decode_probes_total",
			Help:      metricsutil.HelpMsgWithStability("Total number of conditional-decode probes by the answer: served inline (2xx/3xx except 204), deferred (HTTP 204 or 412) to the full pipeline, error (any other 4xx/5xx), or transport_error (no response received).", compbasemetrics.ALPHA),
		},
		[]string{"result"},
	)
)

// Force-stream family. Recorded by the decode and conditional-decode steps when
// force-streaming is enabled: they stream the upstream response and reassemble
// it into one non-streaming reply. The gauge tracks bytes reserved against the
// shared buffer budget by in-flight forced requests, so an operator can see how
// close they run to the limit; the counter records each candidate's outcome, as
// the Help string defines.
var (
	forceStreamBufferedBytes = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "force_stream_buffered_bytes",
			Help:      metricsutil.HelpMsgWithStability("Bytes currently reserved against the force-stream buffer budget by in-flight forced requests, by step; the steps share one budget.", compbasemetrics.ALPHA),
		},
		stepLabel,
	)

	forceStreamTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "force_stream_total",
			Help: metricsutil.HelpMsgWithStability(
				"Total number of force-stream candidate requests by model, step and outcome: "+
					"forced (reassembled from a streamed upstream into one reply and written to the client), "+
					"fallback_budget (budget full), "+
					"fallback_unbounded (the reply estimate exceeds the per-request cap: a declared token limit too large for it, or an n whose per-choice overhead alone exceeds it; an incremental reply that holds one frame reserves that frame instead and is not refused this way), "+
					"fallback_unsupported (declined before any upstream call: the request declares a field the reassembler drops, the engine would not serve it as a stream, "+
					"or, on the decode step, the kv-sglang connector, whose decode server cannot recompute a prompt on fallback), "+
					"fallback_lossy_frame (a streamed frame carried a field the reassembler drops, such as reasoning from a server-side parser, so the request is re-sent after one upstream attempt; "+
					"with a one-shot KV handoff the decode pod recomputes the prompt), "+
					"fallback_oversize (Responses completed frame larger than the reservation plus the request body), "+
					"fallback_unreadable (upstream 200 but a stream it could not parse), "+
					"error_ceiling (buffered reply exceeded its reserved budget, usually a short byte estimate), "+
					"error_upstream (upstream 4xx/5xx, or an error frame streamed after the 200, forwarded to the client), "+
					"error_transport (no upstream response), "+
					"or error_after_commit (an incremental reply failed after it began reaching the client, so the connection was aborted). "+
					"The fallback outcomes and error_ceiling take the non-forced pass-through (with a vLLM gRPC worker, error_ceiling fails the request); when the forced attempt already "+
					"consumed a one-shot KV block handoff, the pass-through drops it and decode recomputes the prompt; "+
					"error_upstream and error_transport are also classified generically by step_errors_total, which counts the abort of an error_after_commit reply as internal. "+
					"A conditional-decode probe the router defers (HTTP 204 or 412) records no outcome; decode records the request's.",
				compbasemetrics.ALPHA),
		},
		forceStreamLabels,
	)
)

// Per-request pipeline amplification, orchestration cost, media processing,
// and outbound response size. Recorded once per client request except
// media_download_duration_seconds, which is one observation per download
// attempt.
var (
	encodeSubrequests = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "encode_subrequests",
			Help:      metricsutil.HelpMsgWithStability("Number of Encode subrequests produced by one client request. Observed once per pipeline execution after fan-out is known; 0 when Encode does not run or is skipped. Unit: subrequests.", compbasemetrics.ALPHA),
			Buckets:   CountBuckets,
		},
		routeLabel,
	)

	orchestrationOverhead = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "orchestration_overhead_seconds",
			Help:      metricsutil.HelpMsgWithStability("Coordinator wall time outside request parsing and pipeline step execution. Observed once per client request as max(0, total-parse-sum(steps)). Unit: seconds.", compbasemetrics.ALPHA),
			Buckets:   metricsutil.GeneralLatencyBuckets,
		},
		routeLabel,
	)

	mediaItems = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "media_items",
			Help:      metricsutil.HelpMsgWithStability("Number of media items of one type found in one client request. Observed once per type after the request's media inventory is known. Unit: items.", compbasemetrics.ALPHA),
			Buckets:   CountBuckets,
		},
		mediaTypeLabel,
	)

	mediaDownloadDuration = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "media_download_duration_seconds",
			Help:      metricsutil.HelpMsgWithStability("Duration of one outbound media download attempt. Observed at the end of each HTTP fetch, including failed and cancelled attempts. Requests rejected before the dial (invalid URL, disallowed scheme, or host not in allowed_domains) and data URIs are not downloads. Unit: seconds.", compbasemetrics.ALPHA),
			Buckets:   metricsutil.GeneralLatencyBuckets,
		},
		resultLabel,
	)

	responseSize = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "response_size_bytes",
			Help:      metricsutil.HelpMsgWithStability("Total bytes written to the client for one request, including partial writes on cancellation or disconnect. Observed once per client request. Unit: bytes.", compbasemetrics.ALPHA),
			Buckets:   metricsutil.ResponseSizeBuckets,
		},
		streamLabel,
	)
)

// Prompt-token parity. Recorded by the decode step, and by conditional-decode
// on a served hit, when the worker's reported prompt token count differs from
// the expected count (the render step's count on HTTP legs, or the client or
// prefill worker's count on gRPC legs). A hit is counted in
// upstream_request_total under upstream="conditional-decode", so the rate's
// denominator is upstream_request_total{upstream="decode"} plus
// conditional_decode_probes_total{result="served"}.
var promptTokenMismatchTotal = prometheus.NewCounterVec(
	prometheus.CounterOpts{
		Subsystem: LLMDRouterCoordinatorSubsystem,
		Name:      "prompt_token_mismatch_total",
		Help:      metricsutil.HelpMsgWithStability("Total number of decode responses, including served conditional-decode hits, whose prompt token count differed from the expected token count.", compbasemetrics.ALPHA),
	},
	parityLabels,
)

// Async traffic mirroring family. Recorded by the async-broker step when
// mirroring_config is enabled.
var (
	mirrorRequestsTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "mirror_requests_total",
			Help:      metricsutil.HelpMsgWithStability("Total number of async-broker mirroring decisions by model, mode, and status (mirrored, enqueue_error, skipped_streaming, skipped_sampling).", compbasemetrics.ALPHA),
		},
		[]string{"model_name", "mode", "status"},
	)

	mirrorResultsStoredTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "mirror_results_stored_total",
			Help:      metricsutil.HelpMsgWithStability("Total number of primary and shadow responses stored into durable evaluation queues by pool and status (success, upstream_error, store_error, skipped_oversize).", compbasemetrics.ALPHA),
		},
		[]string{"pool", "status"},
	)

	mirrorShadowDuration = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "mirror_shadow_duration_seconds",
			Help:      metricsutil.HelpMsgWithStability("End-to-end latency in seconds from shadow request enqueue to durable shadow evaluation storage.", compbasemetrics.ALPHA),
			Buckets:   metricsutil.GeneralLatencyBuckets,
		},
		modelLabel,
	)

	mirrorEvalEvictedTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "mirror_eval_evicted_total",
			Help:      metricsutil.HelpMsgWithStability("Total number of unread evaluation records evicted when an evaluation queue exceeds max_entries, by pool (primary, shadow).", compbasemetrics.ALPHA),
		},
		[]string{"pool"},
	)

	mirrorInflight = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "mirror_inflight",
			Help:      metricsutil.HelpMsgWithStability("Mirrored shadow requests currently queued or in flight for shadow submission.", compbasemetrics.ALPHA),
		},
		[]string{},
	)
)

// EPP split, recorded by the epp-split step.
var (
	eppSplitTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterCoordinatorSubsystem,
			Name:      "epp_split_total",
			Help:      metricsutil.HelpMsgWithStability("Total number of requests the epp-split step sent to each EPP version, by what keyed the pick (route, session, prefix, random, single).", compbasemetrics.ALPHA),
		},
		[]string{"model_name", "version", "source"},
	)
)
