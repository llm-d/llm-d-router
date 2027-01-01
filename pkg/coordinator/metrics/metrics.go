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

// Package metrics exposes the coordinator's Prometheus metric families. All
// metrics live under the llm_d_coordinator subsystem and describe requests the
// coordinator accepts and the pipeline it runs to serve them; see
// docs/metrics.coord.md.
package metrics

import (
	"errors"
	"fmt"

	"github.com/prometheus/client_golang/prometheus"
)

// LLMDRouterCoordinatorSubsystem is the Prometheus subsystem for coordinator
// metrics. Every metric declared in this package uses it.
const LLMDRouterCoordinatorSubsystem = "llm_d_coordinator"

// ModelUnknown is the model_name label value for requests that carried no
// model in the body (empty or absent). It is distinct from the cardinality
// overflow value returned by boundModel once the cap fills.
const ModelUnknown = "unknown"

// Error-code label values for request_error_total and step_errors_total.
// BadRequest is invalid client input. Upstream4xx/Upstream5xx are HTTP
// responses from an upstream worker in those bands. UpstreamTransport is
// a round-trip failure before headers arrive (connection refused, timeout,
// TCP reset); no response was received. Internal is the fallthrough for
// coordinator-owned code paths, never for reachability issues. Overloaded is a
// request that the coordinator rejects at its own limit.
const (
	ErrorCodeBadRequest        = "bad_request"
	ErrorCodeUpstream4xx       = "upstream_4xx"
	ErrorCodeUpstream5xx       = "upstream_5xx"
	ErrorCodeUpstreamTransport = "upstream_transport"
	ErrorCodeInternal          = "internal"
	ErrorCodeOverloaded        = "overloaded"
	// ErrorCodePromptTokenMismatch is recorded on step_errors_total by the
	// decode and conditional-decode steps when prompt_token_parity is "error"
	// and the worker reported a prompt token count different from the expected
	// one.
	ErrorCodePromptTokenMismatch = "prompt_token_mismatch"
)

// Upstream label values for the upstream_request_* metrics. Step names come
// from each step file's own StepName constant (pkg/coordinator/steps/*.go).
const (
	UpstreamAsyncBroker       = "async-broker"
	UpstreamRender            = "render"
	UpstreamReplaceMediaURLs  = "replace-media-urls"
	UpstreamEncode            = "encode"
	UpstreamPrefill           = "prefill"
	UpstreamConditionalDecode = "conditional-decode"
	UpstreamDecode            = "decode"
	UpstreamOmniStage         = "omni-stage"
)

// Result label values for conditional_decode_probes_total. Deferred is a cache
// miss, as the conditional-decode step defines it (pipeline continues). Served
// covers any other 2xx/3xx (the worker answered the request inline). Error
// covers any other 4xx/5xx: the worker's response is still streamed to the
// client, but the outcome is not a hit.
// TransportError covers a round-trip failure before headers arrive
// (connection refused, timeout, TCP reset); no worker response was received
// and the proxy answered the client 502.
const (
	ProbeResultServed         = "served"
	ProbeResultDeferred       = "deferred"
	ProbeResultError          = "error"
	ProbeResultTransportError = "transport_error"
)

// Result label values for force_stream_total, one per candidate outcome. The
// forced outcome is a reassembled reply; the fallback_* outcomes and error_ceiling
// take the non-forced pass-through; error_upstream and error_transport are also
// classified by step_errors_total; error_after_commit is an incremental reply
// whose connection was aborted. The metric's Help string is the canonical
// description of what each value means.
const (
	ForceStreamResultForced              = "forced"
	ForceStreamResultFallbackBudget      = "fallback_budget"
	ForceStreamResultFallbackUnbounded   = "fallback_unbounded"
	ForceStreamResultFallbackUnsupported = "fallback_unsupported"
	ForceStreamResultFallbackLossyFrame  = "fallback_lossy_frame"
	ForceStreamResultFallbackOversize    = "fallback_oversize"
	ForceStreamResultFallbackUnreadable  = "fallback_unreadable"
	ForceStreamResultErrorCeiling        = "error_ceiling"
	ForceStreamResultErrorUpstream       = "error_upstream"
	ForceStreamResultErrorTransport      = "error_transport"
	ForceStreamResultErrorAfterCommit    = "error_after_commit"
)

// Route label values for orchestration_overhead_seconds. These name the
// coordinator's registered inference routes, not the raw URL path.
const (
	RouteChatCompletions = "chat_completions"
	RouteCompletions     = "completions"
	RouteResponses       = "responses"
	RouteMessages        = "messages"
	RouteGenerate        = "generate"
	RouteUnknown         = "unknown"
)

// MediaType label values for media_items. The coordinator currently
// inventories image parts only; any other type is collapsed to other so the
// label set stays bounded.
const (
	MediaTypeImage = "image"
	MediaTypeOther = "other"
)

// Download result label values for media_download_duration_seconds.
const (
	DownloadResultSuccess   = "success"
	DownloadResultError     = "error"
	DownloadResultCancelled = "cancelled"
)

// Reason label values for callback_unmatched_total.
const (
	CallbackUnmatchedMissingID = "missing_id"
	CallbackUnmatchedUnknownID = "unknown_id"
)

// Stream label values for response_size_bytes. Fixed boolean-like strings, not
// the request's raw stream field.
const (
	StreamTrue  = "true"
	StreamFalse = "false"
)

// CountBuckets is a small-integer histogram ladder for per-request counts
// (encode fan-out, media item inventory).
var CountBuckets = []float64{0, 1, 2, 4, 8, 16, 32, 64, 128, 256}

// Label values for the async-broker traffic mirroring metrics.
const (
	MirrorStatusMirrored         = "mirrored"
	MirrorStatusEnqueueError     = "enqueue_error"
	MirrorStatusSkippedStreaming = "skipped_streaming"
	MirrorStatusSkippedSampling  = "skipped_sampling"

	MirrorPoolPrimary = "primary"
	MirrorPoolShadow  = "shadow"

	MirrorStoreSuccess         = "success"
	MirrorStoreUpstreamError   = "upstream_error"
	MirrorStoreError           = "store_error"
	MirrorStoreSkippedOversize = "skipped_oversize"
	// MirrorStoreSkippedIncomplete counts passthrough responses that were cut
	// off, by the upstream or by a client that left, and so are not recorded.
	MirrorStoreSkippedIncomplete = "skipped_incomplete"
)

var (
	modelLabel     = []string{"model_name"}
	stepLabel      = []string{"step"}
	upstreamLabel  = []string{"upstream"}
	routeLabel     = []string{"route"}
	mediaTypeLabel = []string{"media_type"}
	resultLabel    = []string{"result"}
	streamLabel    = []string{"stream"}
	// parityLabels are model_name, the client's api type and whether the
	// decode leg carried the rendered token IDs (so a mismatch means the
	// worker ignored them) or rendered the prompt itself (renderer drift).
	parityLabels = []string{"model_name", "api_type", "ids_forwarded"}
	// forceStreamLabels are model_name, the step that force-streamed the
	// request (decode or conditional-decode), and the request's outcome.
	forceStreamLabels = []string{"model_name", "step", "result"}
)

// withLabel returns a fresh slice of base followed by extra. It allocates a
// new backing array unconditionally, so metric declarations that share a base
// label slice (modelLabel, stepLabel, upstreamLabel) cannot alias each other's
// storage — even if the base slice is later given extra capacity.
func withLabel(base []string, extra string) []string {
	out := make([]string, 0, len(base)+1)
	out = append(out, base...)
	return append(out, extra)
}

// resettableCollector is a prometheus.Collector that supports Reset. All
// vector metrics this package uses (CounterVec, HistogramVec, GaugeVec)
// satisfy it. Adding a collector that does not implement Reset causes a
// compile-time failure in allCollectors, not a silent skip in Reset().
type resettableCollector interface {
	prometheus.Collector
	Reset()
}

// allCollectors returns the ordered list of every metric this package owns.
// Register and Reset both iterate it so the two stay in sync.
func allCollectors() []resettableCollector {
	return []resettableCollector{
		buildInfo,
		requestTotal,
		requestErrorTotal,
		requestDuration,
		requestTTFT,
		requestNTPOT,
		requestSize,
		requestInputTokens,
		requestRunning,
		stepDuration,
		stepErrorTotal,
		stepRerunTotal,
		stepRunning,
		upstreamRequestTotal,
		upstreamRequestDuration,
		executionPathTotal,
		conditionalDecodeProbesTotal,
		forceStreamBufferedBytes,
		forceStreamTotal,
		encodeSubrequests,
		orchestrationOverhead,
		mediaItems,
		mediaDownloadDuration,
		responseSize,
		promptTokenMismatchTotal,
		bodyFieldsSanitizedTotal,
		callbackUnmatchedTotal,
		renderInflight,
		mirrorRequestsTotal,
		mirrorResultsStoredTotal,
		mirrorShadowDuration,
		mirrorEvalEvictedTotal,
		mirrorInflight,
		eppSplitTotal,
	}
}

// Register wires every coordinator metric onto reg. A collector already
// present on reg is treated as success, so calling Register more than once
// (e.g. across tests using a fresh prometheus.NewRegistry() each time) is
// safe.
func Register(reg prometheus.Registerer) error {
	if reg == nil {
		return errors.New("coordinator metrics registerer is required")
	}
	for _, c := range allCollectors() {
		if err := reg.Register(c); err != nil {
			var already prometheus.AlreadyRegisteredError
			if errors.As(err, &already) && already.ExistingCollector == c {
				continue
			}
			return fmt.Errorf("register coordinator metric: %w", err)
		}
	}
	return nil
}

// Reset clears every metric back to its initial state. For integration tests
// only. Every collector in allCollectors implements Reset by construction of
// the resettableCollector interface.
func Reset() {
	for _, c := range allCollectors() {
		c.Reset()
	}
}
