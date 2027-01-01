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
	"context"
	"strconv"
	"time"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
)

// RecordBuildInfo sets the build info gauge for the given commit and build ref.
func RecordBuildInfo(commit, buildRef string) {
	buildInfo.WithLabelValues(commit, buildRef).Set(1)
}

// IncRequestTotal increments request_total for the given model.
func IncRequestTotal(modelName string) {
	requestTotal.WithLabelValues(boundModel(modelName)).Inc()
}

// IncRequestErrorTotal increments request_error_total for the given model
// and error code.
func IncRequestErrorTotal(modelName, errorCode string) {
	requestErrorTotal.WithLabelValues(boundModel(modelName), errorCode).Inc()
}

// IncBodyFieldsSanitized increments body_fields_sanitized_total when ingress
// strips or rejects client-supplied prompt-token, fingerprint, KV-transfer, or
// EC-transfer fields on an external text route.
func IncBodyFieldsSanitized(route, action string) {
	bodyFieldsSanitizedTotal.WithLabelValues(metricsutil.SanitizeComponentCoordinator, boundRoute(route), action).Inc()
}

// IncCallbackUnmatched increments callback_unmatched_total for a
// CallbackUnmatched* reason.
func IncCallbackUnmatched(reason string) {
	callbackUnmatchedTotal.WithLabelValues(reason).Inc()
}

func IncRenderInflight() {
	renderInflight.WithLabelValues().Inc()
}

func DecRenderInflight() {
	renderInflight.WithLabelValues().Dec()
}

// RecordRequestDuration observes an end-to-end request latency.
func RecordRequestDuration(modelName string, d time.Duration) {
	requestDuration.WithLabelValues(boundModel(modelName)).Observe(d.Seconds())
}

// RecordRequestTTFT observes the time to the first response body byte of one
// streamed client request.
func RecordRequestTTFT(modelName string, d time.Duration) {
	requestTTFT.WithLabelValues(boundModel(modelName)).Observe(d.Seconds())
}

// RecordRequestNTPOT observes a request's latency per output token. A count of
// zero or less records nothing: a request that generated no tokens has no
// per-token latency to report.
func RecordRequestNTPOT(modelName string, d time.Duration, outputTokens int) {
	if outputTokens <= 0 {
		return
	}
	requestNTPOT.WithLabelValues(boundModel(modelName)).Observe(d.Seconds() / float64(outputTokens))
}

// RecordRequestSize observes a request body size in bytes.
func RecordRequestSize(modelName string, bytes int) {
	requestSize.WithLabelValues(boundModel(modelName)).Observe(float64(bytes))
}

// IncRequestRunning increments the in-flight gauge for the given model.
func IncRequestRunning(modelName string) {
	requestRunning.WithLabelValues(boundModel(modelName)).Inc()
}

// DecRequestRunning decrements the in-flight gauge for the given model. It
// must be called exactly once per IncRequestRunning to stay balanced.
func DecRequestRunning(modelName string) {
	requestRunning.WithLabelValues(boundModel(modelName)).Dec()
}

// RecordStepDuration observes the wall-time latency of one pipeline step and
// attaches the step's trace as an exemplar, so a point on a step latency graph
// links to the span that produced it.
func RecordStepDuration(ctx context.Context, step string, d time.Duration) {
	metricsutil.ObserveWithTraceExemplar(ctx, stepDuration.WithLabelValues(step), d.Seconds())
}

// IncStepErrorTotal increments step_errors_total for the given step and
// classified error code.
func IncStepErrorTotal(step, errorCode string) {
	stepErrorTotal.WithLabelValues(step, errorCode).Inc()
}

// IncStepRerunTotal increments step_reruns_total for the step that requested
// the re-run.
func IncStepRerunTotal(step string) {
	stepRerunTotal.WithLabelValues(step).Inc()
}

// IncStepRunning increments the per-step in-flight gauge.
func IncStepRunning(step string) {
	stepRunning.WithLabelValues(step).Inc()
}

// DecStepRunning decrements the per-step in-flight gauge. Balance with
// IncStepRunning.
func DecStepRunning(step string) {
	stepRunning.WithLabelValues(step).Dec()
}

// IncUpstreamRequestTotal increments upstream_request_total for one call.
func IncUpstreamRequestTotal(upstream string) {
	upstreamRequestTotal.WithLabelValues(upstream).Inc()
}

// RecordUpstreamRequestDuration observes the latency of one outbound call and
// attaches the calling step's trace as an exemplar, so a point on an upstream
// latency graph links to the span that made the call.
func RecordUpstreamRequestDuration(ctx context.Context, upstream string, d time.Duration) {
	metricsutil.ObserveWithTraceExemplar(ctx, upstreamRequestDuration.WithLabelValues(upstream), d.Seconds())
}

// RecordRequestInputTokens observes the render-derived prompt token count for
// one client request.
func RecordRequestInputTokens(modelName string, tokens int) {
	requestInputTokens.WithLabelValues(boundModel(modelName)).Observe(float64(tokens))
}

// IncExecutionPath increments execution_path_total for the given model and
// path (decode-only, prefill-decode, or encode-prefill-decode). Encode always
// implies prefill, so encode-decode is not a reachable path.
func IncExecutionPath(modelName, path string) {
	executionPathTotal.WithLabelValues(boundModel(modelName), path).Inc()
}

// IncConditionalDecodeProbes increments conditional_decode_probes_total for
// one probe outcome ("served", "deferred", "error", or "transport_error").
func IncConditionalDecodeProbes(result string) {
	conditionalDecodeProbesTotal.WithLabelValues(result).Inc()
}

// AddForceStreamBufferedBytes adds n to the force-stream buffer gauge when a
// forced request of step reserves budget.
func AddForceStreamBufferedBytes(step string, n int64) {
	forceStreamBufferedBytes.WithLabelValues(step).Add(float64(n))
}

// SubForceStreamBufferedBytes subtracts n from the force-stream buffer gauge
// when a forced request of step releases its reservation. Balance with
// AddForceStreamBufferedBytes.
func SubForceStreamBufferedBytes(step string, n int64) {
	forceStreamBufferedBytes.WithLabelValues(step).Sub(float64(n))
}

// IncForceStreamTotal increments force_stream_total for one model's candidate
// outcome in step. The outcome label values are the ForceStreamResult* constants.
func IncForceStreamTotal(modelName, step, result string) {
	forceStreamTotal.WithLabelValues(boundModel(modelName), step, result).Inc()
}

// RecordEncodeSubrequests observes the number of Encode subrequests for one
// client request, including zero when Encode does not run.
func RecordEncodeSubrequests(route string, n int) {
	encodeSubrequests.WithLabelValues(boundRoute(route)).Observe(float64(n))
}

// RecordOrchestrationOverhead observes coordinator wall time outside parse
// and pipeline step execution for one client request. Negative values are
// recorded as zero so clock-resolution jitter cannot emit a negative sample.
func RecordOrchestrationOverhead(route string, d time.Duration) {
	if d < 0 {
		d = 0
	}
	orchestrationOverhead.WithLabelValues(boundRoute(route)).Observe(d.Seconds())
}

// RecordMediaItems observes the number of media items of one type found in
// one client request.
func RecordMediaItems(mediaType string, n int) {
	mediaItems.WithLabelValues(boundMediaType(mediaType)).Observe(float64(n))
}

// RecordMediaDownloadDuration observes the duration of one media download
// attempt.
func RecordMediaDownloadDuration(result string, d time.Duration) {
	mediaDownloadDuration.WithLabelValues(boundDownloadResult(result)).Observe(d.Seconds())
}

// RecordResponseSize observes the number of bytes written to the client for
// one request. stream must be a bounded StreamTrue / StreamFalse value.
func RecordResponseSize(stream bool, bytes int) {
	responseSize.WithLabelValues(streamLabelValue(stream)).Observe(float64(bytes))
}

func streamLabelValue(stream bool) string {
	if stream {
		return StreamTrue
	}
	return StreamFalse
}

// IncPromptTokenMismatch increments prompt_token_mismatch_total for one decode
// or served conditional-decode response whose prompt token count did not equal
// the expected count. idsForwarded reports whether the decode leg carried token
// IDs (rendered IDs on HTTP legs, or client IDs on gRPC legs) or forwarded text.
func IncPromptTokenMismatch(modelName, apiType string, idsForwarded bool) {
	promptTokenMismatchTotal.WithLabelValues(boundModel(modelName), apiType, strconv.FormatBool(idsForwarded)).Inc()
}

// IncMirrorRequests increments mirror_requests_total for one mirroring decision.
func IncMirrorRequests(modelName, mode, status string) {
	mirrorRequestsTotal.WithLabelValues(boundModel(modelName), mode, status).Inc()
}

// IncMirrorResultsStored increments mirror_results_stored_total for one durable evaluation write.
func IncMirrorResultsStored(pool, status string) {
	mirrorResultsStoredTotal.WithLabelValues(pool, status).Inc()
}

// RecordMirrorShadowDuration observes the end-to-end shadow execution and collection latency.
func RecordMirrorShadowDuration(modelName string, d time.Duration) {
	mirrorShadowDuration.WithLabelValues(boundModel(modelName)).Observe(d.Seconds())
}

// AddMirrorEvalEvicted adds evicted unread evaluation records to mirror_eval_evicted_total.
func AddMirrorEvalEvicted(pool string, count int64) {
	if count > 0 {
		mirrorEvalEvictedTotal.WithLabelValues(pool).Add(float64(count))
	}
}

// IncMirrorInflight increments the in-flight mirrored shadow submission gauge.
func IncMirrorInflight() {
	mirrorInflight.WithLabelValues().Inc()
}

// DecMirrorInflight decrements the in-flight mirrored shadow submission gauge.
func DecMirrorInflight() {
	mirrorInflight.WithLabelValues().Dec()
}

// IncEPPSplit increments epp_split_total for the EPP version the epp-split
// step picked and what keyed the pick.
func IncEPPSplit(modelName, version, source string) {
	eppSplitTotal.WithLabelValues(boundModel(modelName), version, source).Inc()
}
