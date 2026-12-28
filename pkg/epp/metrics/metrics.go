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

package metrics

import (
	"context"
	"errors"
	"math"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"sigs.k8s.io/controller-runtime/pkg/log"
	"sigs.k8s.io/controller-runtime/pkg/metrics"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	"github.com/llm-d/llm-d-router/pkg/common/observability/toolcalling"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

var (
	// --- Common Label Sets ---
	modelLabels = []string{"model_name", "target_model_name"}
	poolLabels  = []string{"name"}
)

var registerMetrics sync.Once

var requestBodyBufferedBytesProvider atomic.Pointer[func() int64]

// SetRequestBodyBufferedBytesProvider registers the scrape-time reader for
// llm_d_epp_request_body_buffered_bytes. Passing nil clears the provider.
func SetRequestBodyBufferedBytesProvider(fn func() int64) {
	if fn == nil {
		requestBodyBufferedBytesProvider.Store(nil)
		return
	}
	requestBodyBufferedBytesProvider.Store(&fn)
}

// RecordRequestBodyBudgetRejection counts a rejection at the shared request-body budget.
func RecordRequestBodyBudgetRejection() {
	llmdRequestBodyBudgetRejections.Inc()
}

// RegisterOptions carries the parts of the EPP configuration that change how
// collectors are built rather than how they are observed. The zero value keeps
// every default.
type RegisterOptions struct {
	// RequestTPOTBuckets overrides the bucket edges of
	// request_streaming_tpot_seconds. An empty slice keeps
	// DefaultRequestTPOTBuckets.
	RequestTPOTBuckets []float64

	// RequestITLBuckets overrides the bucket edges of
	// request_streaming_itl_seconds. An empty slice keeps
	// DefaultInterTokenLatencyBuckets.
	RequestITLBuckets []float64
}

// Register all metrics with the default collector configuration.
func Register(customCollectors ...prometheus.Collector) {
	RegisterWithOptions(RegisterOptions{}, customCollectors...)
}

// RegisterWithOptions registers all metrics after rebuilding the streaming
// latency histograms from opts. The rebuild happens before registration
// because a registered HistogramVec has no API to change its buckets, and the
// recording helpers read these package variables on each call, so they observe
// the replacement.
func RegisterWithOptions(opts RegisterOptions, customCollectors ...prometheus.Collector) {
	registerMetrics.Do(func() {
		if len(opts.RequestTPOTBuckets) > 0 {
			llmdRequestTPOT = newRequestTPOTHistogram(opts.RequestTPOTBuckets)
		}
		if len(opts.RequestITLBuckets) > 0 {
			llmdInterTokenLatency = newInterTokenLatencyHistogram(opts.RequestITLBuckets)
		}

		// Register other metrics
		metrics.Registry.MustRegister(llmdRequestCounter)
		metrics.Registry.MustRegister(llmdRequestErrCounter)
		metrics.Registry.MustRegister(llmdFairnessIDResolvedCounter)
		metrics.Registry.MustRegister(llmdFairnessIDOverflowCounter)
		metrics.Registry.MustRegister(llmdRequestOutcomeCounter)
		metrics.Registry.MustRegister(llmdBodyFieldsSanitizedTotal)
		metrics.Registry.MustRegister(llmdTrustedCallerAuthFailuresTotal)
		metrics.Registry.MustRegister(llmdRequestLatencies)
		metrics.Registry.MustRegister(llmdRequestSizes)
		metrics.Registry.MustRegister(llmdRequestBodyBufferedBytes)
		metrics.Registry.MustRegister(llmdRequestBodyBudgetRejections)
		metrics.Registry.MustRegister(llmdResponseSizes)
		metrics.Registry.MustRegister(llmdInputTokens)
		metrics.Registry.MustRegister(llmdOutputTokens)
		metrics.Registry.MustRegister(llmdPromptCachedTokens)
		metrics.Registry.MustRegister(llmdRunningRequests)
		metrics.Registry.MustRegister(llmdNormalizedTimePerOutputToken)
		metrics.Registry.MustRegister(llmdRequestTTFT)
		metrics.Registry.MustRegister(llmdRequestTPOT)
		metrics.Registry.MustRegister(llmdInterTokenLatency)
		metrics.Registry.MustRegister(llmdInferencePoolAvgKVCache)
		metrics.Registry.MustRegister(llmdInferencePoolStdDevKVCache)
		metrics.Registry.MustRegister(llmdInferencePoolAvgQueueSize)
		metrics.Registry.MustRegister(llmdInferencePoolStdDevQueueSize)
		metrics.Registry.MustRegister(llmdInferencePoolAvgRunningRequests)
		metrics.Registry.MustRegister(llmdInferencePoolStdDevRunningRequests)
		metrics.Registry.MustRegister(llmdInferencePoolReadyEndpoints)
		metrics.Registry.MustRegister(llmdSchedulerE2ELatency)
		metrics.Registry.MustRegister(llmdSchedulerAttemptsTotal)
		metrics.Registry.MustRegister(llmdSchedulerFilterEliminatedTotal)
		metrics.Registry.MustRegister(llmdSchedulerFailuresTotal)
		metrics.Registry.MustRegister(llmdPluginProcessingLatencies)
		metrics.Registry.MustRegister(llmdPluginDataScopeViolations)
		metrics.Registry.MustRegister(llmdPluginPanics)
		metrics.Registry.MustRegister(llmdRequestProcessingLatency)
		metrics.Registry.MustRegister(llmdResponseProcessingLatency)
		metrics.Registry.MustRegister(llmdInferenceExtensionInfo)
		metrics.Registry.MustRegister(llmdFlowControlRequestQueueDuration)
		metrics.Registry.MustRegister(llmdFlowControlDispatchCycleDuration)
		metrics.Registry.MustRegister(llmdFlowControlQueueSize)
		metrics.Registry.MustRegister(llmdFlowControlQueueBytes)
		metrics.Registry.MustRegister(llmdFlowControlOldestQueuedRequestAge)
		metrics.Registry.MustRegister(llmdFlowControlReplicasQueueSize)
		metrics.Registry.MustRegister(llmdFlowControlReplicasRecentWait)
		metrics.Registry.MustRegister(llmdFlowControlReplicasLastDispatch)
		metrics.Registry.MustRegister(llmdFlowControlPoolSaturation)
		metrics.Registry.MustRegister(llmdFlowControlPeerQueuedRequests)
		// No deprecated inference_extension twin: new flow control metrics are emitted under the
		// llm_d_epp prefix only.
		metrics.Registry.MustRegister(llmdFlowControlStaleEndpoints)
		metrics.Registry.MustRegister(llmdUtilizationDetectorFilterFailOpenTotal)
		metrics.Registry.MustRegister(llmdConcurrencyDetectorFilterFailOpenTotal)
		metrics.Registry.MustRegister(llmdFlowControlDetectorSaturation)
		metrics.Registry.MustRegister(llmdFlowControlDetectorCapacity)
		metrics.Registry.MustRegister(llmdFlowControlPoolCapacityRequests)
		metrics.Registry.MustRegister(llmdFlowControlPoolCapacityTokens)
		metrics.Registry.MustRegister(llmdFlowControlEffectiveRequestBudget)
		metrics.Registry.MustRegister(llmdFlowControlBudgetReplicas)
		metrics.Registry.MustRegister(llmdFlowControlLocalInflightRequests)
		metrics.Registry.MustRegister(llmdFlowControlCapacityUtilizationRequests)
		metrics.Registry.MustRegister(llmdFlowControlCapacityUtilizationBytes)
		metrics.Registry.MustRegister(llmdFlowControlGlobalCapacityUtilizationRequests)
		metrics.Registry.MustRegister(llmdFlowControlGlobalCapacityUtilizationBytes)
		metrics.Registry.MustRegister(llmdFlowControlRequestEnqueueDuration)
		metrics.Registry.MustRegister(llmdFlowControlRequestsTotal)
		metrics.Registry.MustRegister(llmdFlowControlResumedQueueSize)
		metrics.Registry.MustRegister(llmdFlowControlResumedRequestsTotal)
		metrics.Registry.MustRegister(llmdFlowControlResumedRequestQueueDuration)
		metrics.Registry.MustRegister(llmdFlowControlRevocationsIssuedTotal)
		metrics.Registry.MustRegister(llmdFlowControlRevocationsTotal)
		metrics.Registry.MustRegister(llmdFlowControlReclaimTarget)
		metrics.Registry.MustRegister(llmdFlowControlPendingReclaim)
		metrics.Registry.MustRegister(llmdFlowControlRevocationConfirmationDuration)
		metrics.Registry.MustRegister(llmdFlowControlRunAheadLimit)
		metrics.Registry.MustRegister(llmdFlowControlRunAheadLittlesLawCap)
		metrics.Registry.MustRegister(llmdFlowControlRunAheadDecodeRate)
		metrics.Registry.MustRegister(llmdFlowControlRunAheadAdjustmentsTotal)
		metrics.Registry.MustRegister(llmdFlowControlRunAheadDegraded)
		metrics.Registry.MustRegister(llmdInferenceModelRewriteDecisionsTotal)
		metrics.Registry.MustRegister(LlmdDataLayerPollErrorsTotal)
		metrics.Registry.MustRegister(LlmdDataLayerExtractErrorsTotal)
		metrics.Registry.MustRegister(LlmdDataLayerPollsTotal)
		metrics.Registry.MustRegister(LlmdDataLayerPollDuration)
		metrics.Registry.MustRegister(LlmdCrossReplicaPublishesTotal)
		metrics.Registry.MustRegister(LlmdCrossReplicaLastPublishTimestamp)
		metrics.Registry.MustRegister(LlmdCrossReplicaPublishCycleDuration)
		metrics.Registry.MustRegister(llmdToolCallingFieldStatusTotal)
		metrics.Registry.MustRegister(configReloadTotal)
		metrics.Registry.MustRegister(configActiveGeneration)
		metrics.Registry.MustRegister(configLastReloadSuccess)
		for _, collector := range customCollectors {
			metrics.Registry.MustRegister(collector)
		}
	})
}

// Just for integration test
func Reset() {
	requestCombinations.Lock()
	clear(requestCombinations.seen)
	requestCombinations.Unlock()
	flowSeries.Lock()
	clear(flowSeries.active)
	flowSeries.Unlock()
	// Reset other metrics
	configReloadTotal.Reset()
	configActiveGeneration.Set(0)
	configLastReloadSuccess.Set(0)
	llmdRequestCounter.Reset()
	llmdRequestErrCounter.Reset()
	llmdFairnessIDResolvedCounter.Reset()
	llmdFairnessIDOverflowCounter.Reset()
	llmdRequestOutcomeCounter.Reset()
	llmdBodyFieldsSanitizedTotal.Reset()
	llmdTrustedCallerAuthFailuresTotal.Reset()
	llmdRequestLatencies.Reset()
	llmdRequestSizes.Reset()
	llmdResponseSizes.Reset()
	llmdInputTokens.Reset()
	llmdOutputTokens.Reset()
	llmdPromptCachedTokens.Reset()
	llmdRunningRequests.Reset()
	llmdNormalizedTimePerOutputToken.Reset()
	llmdRequestTTFT.Reset()
	llmdRequestTPOT.Reset()
	llmdInterTokenLatency.Reset()
	llmdInferencePoolAvgKVCache.Reset()
	llmdInferencePoolStdDevKVCache.Reset()
	llmdInferencePoolAvgQueueSize.Reset()
	llmdInferencePoolStdDevQueueSize.Reset()
	llmdInferencePoolAvgRunningRequests.Reset()
	llmdInferencePoolStdDevRunningRequests.Reset()
	llmdInferencePoolReadyEndpoints.Reset()
	llmdSchedulerE2ELatency.Reset()
	llmdSchedulerAttemptsTotal.Reset()
	llmdSchedulerFilterEliminatedTotal.Reset()
	llmdSchedulerFailuresTotal.Reset()
	llmdPluginProcessingLatencies.Reset()
	llmdPluginDataScopeViolations.Reset()
	llmdPluginPanics.Reset()
	llmdRequestProcessingLatency.Reset()
	llmdResponseProcessingLatency.Reset()
	llmdInferenceExtensionInfo.Reset()
	llmdFlowControlRequestQueueDuration.Reset()
	llmdFlowControlQueueSize.Reset()
	llmdFlowControlQueueBytes.Reset()
	llmdFlowControlOldestQueuedRequestAge.Reset()
	flowControlWaits.Lock()
	flowControlWaits.totals = map[string]map[int]FlowControlWaitTotals{}
	flowControlWaits.Unlock()
	llmdFlowControlReplicasQueueSize.Reset()
	llmdFlowControlReplicasRecentWait.Reset()
	llmdFlowControlReplicasLastDispatch.Reset()
	llmdFlowControlPoolSaturation.Reset()
	llmdFlowControlPeerQueuedRequests.Reset()
	llmdFlowControlStaleEndpoints.Reset()
	llmdUtilizationDetectorFilterFailOpenTotal.Reset()
	llmdConcurrencyDetectorFilterFailOpenTotal.Reset()
	llmdFlowControlDetectorSaturation.Reset()
	llmdFlowControlDetectorCapacity.Reset()
	llmdFlowControlPoolCapacityRequests.Reset()
	llmdFlowControlPoolCapacityTokens.Reset()
	llmdFlowControlEffectiveRequestBudget.Reset()
	llmdFlowControlBudgetReplicas.Reset()
	llmdFlowControlLocalInflightRequests.Reset()
	llmdFlowControlCapacityUtilizationRequests.Reset()
	llmdFlowControlCapacityUtilizationBytes.Reset()
	llmdFlowControlGlobalCapacityUtilizationRequests.Reset()
	llmdFlowControlGlobalCapacityUtilizationBytes.Reset()
	llmdFlowControlRequestEnqueueDuration.Reset()
	llmdFlowControlDispatchCycleDuration.Reset()
	llmdFlowControlRequestsTotal.Reset()
	llmdFlowControlResumedQueueSize.Reset()
	llmdFlowControlResumedRequestsTotal.Reset()
	llmdFlowControlResumedRequestQueueDuration.Reset()
	llmdFlowControlRevocationsIssuedTotal.Reset()
	llmdFlowControlRevocationsTotal.Reset()
	llmdFlowControlReclaimTarget.Reset()
	llmdFlowControlPendingReclaim.Reset()
	llmdFlowControlRevocationConfirmationDuration.Reset()
	llmdFlowControlRunAheadLimit.Reset()
	llmdFlowControlRunAheadLittlesLawCap.Reset()
	llmdFlowControlRunAheadDecodeRate.Reset()
	llmdFlowControlRunAheadAdjustmentsTotal.Reset()
	llmdFlowControlRunAheadDegraded.Reset()
	llmdInferenceModelRewriteDecisionsTotal.Reset()
	LlmdDataLayerPollErrorsTotal.Reset()
	LlmdDataLayerExtractErrorsTotal.Reset()
	LlmdDataLayerPollsTotal.Reset()
	LlmdDataLayerPollDuration.Reset()
	LlmdCrossReplicaPublishesTotal.Reset()
	LlmdCrossReplicaLastPublishTimestamp.Reset()
	LlmdCrossReplicaPublishCycleDuration.Reset()
	llmdToolCallingFieldStatusTotal.Reset()
}

// RecordRequestCounter records the number of requests.
func RecordRequestCounter(modelName, targetModelName string, apiSurface reqcommon.APISurface, fairnessID string, priority int) {
	modelName, targetModelName, fairnessID = boundRequestLabels(modelName, targetModelName, fairnessID)
	prioStr := strconv.Itoa(priority)
	llmdRequestCounter.WithLabelValues(modelName, targetModelName, fairnessID, prioStr, apiSurface.String()).Inc()
}

// RecordRequestErrCounter records the number of error requests. The request's
// trace is attached as an exemplar, so an error-rate spike links to a failing
// request.
func RecordRequestErrCounter(ctx context.Context, modelName, targetModelName string, apiSurface reqcommon.APISurface, fairnessID, priority string, code string) {
	modelName, targetModelName, fairnessID = boundRequestLabels(modelName, targetModelName, fairnessID)
	if code != "" {
		metricsutil.AddWithTraceExemplar(ctx,
			llmdRequestErrCounter.WithLabelValues(modelName, targetModelName, fairnessID, priority, apiSurface.String(), code),
			1)
	}
}

// InitFairnessIDResolutionMetrics creates the overflow series at 0 for every source, so a
// rate or increase over the first overflow is not lost. The ratio rule in
// docs/rules/fairness-id-rules.yaml also reads each replica's inference_pool from these series.
func InitFairnessIDResolutionMetrics(inferencePool string) {
	for _, source := range []string{
		tracing.AttributionSourceHeader,
		tracing.AttributionSourceAgentIdentity,
		tracing.AttributionSourceDerivedRoot,
		tracing.AttributionSourceTenantKey,
		tracing.AttributionSourceDefault,
	} {
		llmdFairnessIDOverflowCounter.WithLabelValues(source, inferencePool)
	}
}

// RecordFairnessIDResolution counts a request under its bounded fairness ID and source, and
// counts an overflow when the label cap folded the ID.
func RecordFairnessIDResolution(inferencePool, fairnessID, source string) {
	fairnessID, overflow := metricsutil.BoundFairnessIDWithOverflow(fairnessID)
	llmdFairnessIDResolvedCounter.WithLabelValues(fairnessID, source, inferencePool).Inc()
	if overflow {
		llmdFairnessIDOverflowCounter.WithLabelValues(source, inferencePool).Inc()
	}
}

// RecordRequestOutcome records how a request ended.
func RecordRequestOutcome(modelName, targetModelName string, apiSurface reqcommon.APISurface, fairnessID, priority, outcome, reason string) {
	modelName, targetModelName, fairnessID = boundRequestLabels(modelName, targetModelName, fairnessID)
	llmdRequestOutcomeCounter.WithLabelValues(modelName, targetModelName, fairnessID, priority, apiSurface.String(), outcome, reason).Inc()
}

// RecordBodyFieldsSanitized increments body_fields_sanitized_total when EPP
// strips or rejects forbidden client-supplied fields on an external text route.
func RecordBodyFieldsSanitized(route, action string) {
	llmdBodyFieldsSanitizedTotal.WithLabelValues(metricsutil.SanitizeComponentEPP, route, action).Inc()
}

// Bounded reason label values for trusted_caller_auth_failures_total.
const (
	TrustedCallerAuthFailureMissing   = "missing"
	TrustedCallerAuthFailureMalformed = "malformed"
	TrustedCallerAuthFailureExpired   = "expired"
	TrustedCallerAuthFailureInvalid   = "invalid"
	TrustedCallerAuthFailureUnknown   = "unknown"
)

// Bounded check label values for trusted_caller_auth_failures_total.
const (
	// TrustedCallerAuthCheckBodyFields identifies x-llm-d-trusted-caller-auth
	// verification of router-owned body fields.
	TrustedCallerAuthCheckBodyFields = "body_fields"
	// TrustedCallerAuthCheckRoutingHeaders identifies
	// x-llm-d-trusted-routing-auth verification of protected routing headers.
	TrustedCallerAuthCheckRoutingHeaders = "routing_headers"
	// TrustedCallerAuthCheckUnknown bounds unrecognized check values.
	TrustedCallerAuthCheckUnknown = "unknown"
)

// RecordTrustedCallerAuthFailure increments trusted_caller_auth_failures_total
// when a trusted caller authentication check (router-owned body fields or
// protected routing headers) fails. Unrecognized checks map to
// TrustedCallerAuthCheckUnknown and unrecognized reasons map to
// TrustedCallerAuthFailureUnknown to bound series cardinality.
func RecordTrustedCallerAuthFailure(check, reason string) {
	switch check {
	case TrustedCallerAuthCheckBodyFields, TrustedCallerAuthCheckRoutingHeaders:
	default:
		check = TrustedCallerAuthCheckUnknown
	}
	switch reason {
	case TrustedCallerAuthFailureMissing,
		TrustedCallerAuthFailureMalformed,
		TrustedCallerAuthFailureExpired,
		TrustedCallerAuthFailureInvalid:
	default:
		reason = TrustedCallerAuthFailureUnknown
	}
	llmdTrustedCallerAuthFailuresTotal.WithLabelValues(check, reason).Inc()
}

// RecordRequestSizes records the request sizes.
func RecordRequestSizes(modelName, targetModelName string, apiSurface reqcommon.APISurface, fairnessID, priority string, reqSize int) {
	modelName, targetModelName, fairnessID = boundRequestLabels(modelName, targetModelName, fairnessID)
	llmdRequestSizes.WithLabelValues(modelName, targetModelName, fairnessID, priority, apiSurface.String()).Observe(float64(reqSize))
}

// RecordRequestLatencies records duration of request.
func RecordRequestLatencies(ctx context.Context, modelName, targetModelName string, apiSurface reqcommon.APISurface, fairnessID, priority string, received time.Time, complete time.Time) bool {
	modelName, targetModelName, fairnessID = boundRequestLabels(modelName, targetModelName, fairnessID)
	if !complete.After(received) {
		log.FromContext(ctx).V(logutil.DEFAULT).Error(nil, "Request latency values are invalid",
			"modelName", modelName, "targetModelName", targetModelName, "completeTime", complete, "receivedTime", received)
		return false
	}
	elapsedSeconds := complete.Sub(received).Seconds()
	metricsutil.ObserveWithTraceExemplar(ctx,
		llmdRequestLatencies.WithLabelValues(modelName, targetModelName, fairnessID, priority, apiSurface.String()),
		elapsedSeconds)
	return true
}

// RecordResponseSizes records the response sizes.
func RecordResponseSizes(modelName, targetModelName string, apiSurface reqcommon.APISurface, fairnessID, priority string, size int) {
	modelName, targetModelName, fairnessID = boundRequestLabels(modelName, targetModelName, fairnessID)
	llmdResponseSizes.WithLabelValues(modelName, targetModelName, fairnessID, priority, apiSurface.String()).Observe(float64(size))
}

// RecordInputTokens records input tokens count.
func RecordInputTokens(modelName, targetModelName string, apiSurface reqcommon.APISurface, fairnessID, priority string, size int) {
	modelName, targetModelName, fairnessID = boundRequestLabels(modelName, targetModelName, fairnessID)
	if size > 0 {
		llmdInputTokens.WithLabelValues(modelName, targetModelName, fairnessID, priority, apiSurface.String()).Observe(float64(size))
	}
}

// RecordOutputTokens records output tokens count.
func RecordOutputTokens(modelName, targetModelName string, apiSurface reqcommon.APISurface, fairnessID, priority string, size int) {
	modelName, targetModelName, fairnessID = boundRequestLabels(modelName, targetModelName, fairnessID)
	if size > 0 {
		llmdOutputTokens.WithLabelValues(modelName, targetModelName, fairnessID, priority, apiSurface.String()).Observe(float64(size))
	}
}

// RecordPromptCachedTokens records prompt cached tokens count.
func RecordPromptCachedTokens(modelName, targetModelName string, apiSurface reqcommon.APISurface, fairnessID, priority string, size int) {
	modelName, targetModelName, fairnessID = boundRequestLabels(modelName, targetModelName, fairnessID)
	llmdPromptCachedTokens.WithLabelValues(modelName, targetModelName, fairnessID, priority, apiSurface.String()).Observe(float64(size))
}

// RecordNormalizedTimePerOutputToken (NTPOT) records the normalized time per output token.
func RecordNormalizedTimePerOutputToken(ctx context.Context, modelName, targetModelName string, apiSurface reqcommon.APISurface, fairnessID, priority string, received time.Time, complete time.Time, outputTokenCount int) bool {
	modelName, targetModelName, fairnessID = boundRequestLabels(modelName, targetModelName, fairnessID)
	if outputTokenCount <= 0 {
		return false
	}

	if !complete.After(received) {
		log.FromContext(ctx).Error(nil, "Request latency values are invalid for NTPOT calculation",
			"modelName", modelName, "targetModelName", targetModelName, "completeTime", complete, "receivedTime", received)
		return false
	}

	elapsedSeconds := complete.Sub(received).Seconds()
	secondsPerToken := elapsedSeconds / float64(outputTokenCount)

	metricsutil.ObserveWithTraceExemplar(ctx, llmdNormalizedTimePerOutputToken.WithLabelValues(modelName, targetModelName, fairnessID, priority, apiSurface.String()), secondsPerToken)
	return true
}

// RecordRequestTTFT records the time to first token.
func RecordRequestTTFT(ctx context.Context, modelName, targetModelName string, apiSurface reqcommon.APISurface, fairnessID, priority string, streaming bool, received time.Time, firstToken time.Time) bool {
	modelName, targetModelName, fairnessID = boundRequestLabels(modelName, targetModelName, fairnessID)
	if firstToken.IsZero() {
		return false
	}
	if !firstToken.After(received) {
		log.FromContext(ctx).Error(nil, "Request latency values are invalid for TTFT calculation",
			"modelName", modelName, "targetModelName", targetModelName, "firstTokenTime", firstToken, "receivedTime", received)
		return false
	}

	streamingLabel := "false"
	if streaming {
		streamingLabel = "true"
	}
	ttftSeconds := firstToken.Sub(received).Seconds()
	metricsutil.ObserveWithTraceExemplar(ctx, llmdRequestTTFT.WithLabelValues(modelName, targetModelName, fairnessID, priority, apiSurface.String(), streamingLabel), ttftSeconds)
	return true
}

// RecordRequestTPOT records the average time per output token. TPOT is only
// derivable for streaming responses: a non-streaming response arrives as a
// single body chunk, so the first-token and completion timestamps coincide and
// no inter-token timing exists. Such requests are skipped silently instead of
// being logged as invalid (they would otherwise emit an error-level line per
// request on non-streaming workloads).
func RecordRequestTPOT(ctx context.Context, modelName, targetModelName string, apiSurface reqcommon.APISurface, fairnessID, priority string, streaming bool, received time.Time, firstToken time.Time, complete time.Time, outputTokenCount int) bool {
	if !streaming {
		return false
	}
	modelName, targetModelName, fairnessID = boundRequestLabels(modelName, targetModelName, fairnessID)
	if firstToken.IsZero() || outputTokenCount <= 1 {
		return false
	}
	if !firstToken.After(received) || !complete.After(firstToken) {
		log.FromContext(ctx).Error(nil, "Request latency values are invalid for TPOT calculation",
			"modelName", modelName, "targetModelName", targetModelName,
			"receivedTime", received, "firstTokenTime", firstToken, "completeTime", complete)
		return false
	}

	e2eSeconds := complete.Sub(received).Seconds()
	ttftSeconds := firstToken.Sub(received).Seconds()
	tpotSeconds := (e2eSeconds - ttftSeconds) / float64(outputTokenCount-1)
	metricsutil.ObserveWithTraceExemplar(ctx, llmdRequestTPOT.WithLabelValues(modelName, targetModelName, fairnessID, priority, apiSurface.String()), tpotSeconds)
	return true
}

// InterTokenLatencyObserver returns the histogram observer for a streaming
// request's inter-token latency with bounded model and fairness labels.
// Retain the returned observer only for a single request so Reset can clear
// the collector between runs.
func InterTokenLatencyObserver(modelName, targetModelName string, apiSurface reqcommon.APISurface, fairnessID, priority string) prometheus.Observer {
	modelName, targetModelName, fairnessID = boundRequestLabels(modelName, targetModelName, fairnessID)
	return llmdInterTokenLatency.WithLabelValues(modelName, targetModelName, fairnessID, priority, apiSurface.String())
}

// ObserveInterTokenLatency records one inter-token latency sample on observer
// with trace exemplar attachment when sampled.
func ObserveInterTokenLatency(ctx context.Context, observer prometheus.Observer, itlSeconds float64) bool {
	if !(itlSeconds >= 0) || math.IsInf(itlSeconds, 1) {
		log.FromContext(ctx).Error(nil, "Inter-token latency value must be non-negative",
			"itlSeconds", itlSeconds)
		return false
	}
	if observer == nil {
		return false
	}
	metricsutil.ObserveWithTraceExemplar(ctx, observer, itlSeconds)
	return true
}

// RecordInterTokenLatency records the time between consecutive response body chunks for streaming requests.
func RecordInterTokenLatency(ctx context.Context, modelName, targetModelName string, apiSurface reqcommon.APISurface, fairnessID, priority string, itlSeconds float64) bool {
	if !(itlSeconds >= 0) || math.IsInf(itlSeconds, 1) {
		modelName, targetModelName = boundModels(modelName, targetModelName)
		log.FromContext(ctx).Error(nil, "Inter-token latency value must be non-negative",
			"modelName", modelName, "targetModelName", targetModelName, "itlSeconds", itlSeconds)
		return false
	}
	return ObserveInterTokenLatency(ctx, InterTokenLatencyObserver(modelName, targetModelName, apiSurface, fairnessID, priority), itlSeconds)
}

// TrackRunningRequest returns the incremented gauge, or nil for requests
// without a model. Retain the gauge across model rewrite configuration changes.
func TrackRunningRequest(modelName, targetModelName string, apiSurface reqcommon.APISurface, fairnessID, priority string) prometheus.Gauge {
	gauge := runningRequestGauge(modelName, targetModelName, apiSurface, fairnessID, priority)
	if gauge != nil {
		gauge.Inc()
	}
	return gauge
}

// IncRunningRequests increases the current running requests.
func IncRunningRequests(modelName, targetModelName string, apiSurface reqcommon.APISurface, fairnessID, priority string) {
	TrackRunningRequest(modelName, targetModelName, apiSurface, fairnessID, priority)
}

// DecRunningRequests decreases the current running requests.
func DecRunningRequests(modelName, targetModelName string, apiSurface reqcommon.APISurface, fairnessID, priority string) {
	if gauge := runningRequestGauge(modelName, targetModelName, apiSurface, fairnessID, priority); gauge != nil {
		gauge.Dec()
	}
}

func runningRequestGauge(modelName, targetModelName string, apiSurface reqcommon.APISurface, fairnessID, priority string) prometheus.Gauge {
	if modelName == "" {
		return nil
	}
	modelName, targetModelName, fairnessID = boundRequestLabels(modelName, targetModelName, fairnessID)
	return llmdRunningRequests.WithLabelValues(modelName, targetModelName, fairnessID, priority, apiSurface.String())
}

func RecordInferencePoolAvgKVCache(name string, utilization float64) {
	llmdInferencePoolAvgKVCache.WithLabelValues(name).Set(utilization)
}

func RecordInferencePoolAvgQueueSize(name string, queueSize float64) {
	llmdInferencePoolAvgQueueSize.WithLabelValues(name).Set(queueSize)
}

func RecordInferencePoolAvgRunningRequests(name string, runningRequests float64) {
	llmdInferencePoolAvgRunningRequests.WithLabelValues(name).Set(runningRequests)
}

func RecordInferencePoolStdDevKVCache(name string, utilization float64) {
	llmdInferencePoolStdDevKVCache.WithLabelValues(name).Set(utilization)
}

func RecordInferencePoolStdDevQueueSize(name string, queueSize float64) {
	llmdInferencePoolStdDevQueueSize.WithLabelValues(name).Set(queueSize)
}

func RecordInferencePoolStdDevRunningRequests(name string, runningRequests float64) {
	llmdInferencePoolStdDevRunningRequests.WithLabelValues(name).Set(runningRequests)
}

func RecordInferencePoolReadyPods(name string, runningPods float64) {
	llmdInferencePoolReadyEndpoints.WithLabelValues(name).Set(runningPods)
}

// RecordSchedulerE2ELatency records the end-to-end scheduling latency.
func RecordSchedulerE2ELatency(ctx context.Context, duration time.Duration) {
	metricsutil.ObserveWithTraceExemplar(ctx, llmdSchedulerE2ELatency.WithLabelValues(), duration.Seconds())
}

// RecordRequestProcessingLatency records the EPP request processing latency,
// measured from request receipt until the request body has been handled.
func RecordRequestProcessingLatency(apiSurface reqcommon.APISurface, duration time.Duration) {
	llmdRequestProcessingLatency.WithLabelValues(apiSurface.String()).Observe(duration.Seconds())
}

// RecordResponseProcessingLatency records the EPP response processing latency
// for a single request.
func RecordResponseProcessingLatency(apiSurface reqcommon.APISurface, duration time.Duration) {
	llmdResponseProcessingLatency.WithLabelValues(apiSurface.String()).Observe(duration.Seconds())
}

// RecordSchedulerAttempt records a scheduling attempt with status and endpoint information.
func RecordSchedulerAttempt(err error, targetModelName string, result *fwksched.SchedulingResult) {
	targetModelName = boundModel(targetModelName)
	if err != nil {
		llmdSchedulerAttemptsTotal.WithLabelValues(SchedulerStatusFailure, targetModelName, "", "", "").Inc()
		return
	}

	if result != nil {
		// Collect endpoint information for successful scheduling attempts
		primaryResults := result.ProfileResults[result.PrimaryProfileName]
		if primaryResults != nil {
			// prepareRequest (in director.go) selects the first endpoint. Do the same here.
			if len(primaryResults.TargetEndpoints) > 0 {
				metadata := primaryResults.TargetEndpoints[0].GetMetadata()
				if metadata != nil {
					llmdSchedulerAttemptsTotal.WithLabelValues(SchedulerStatusSuccess, targetModelName, metadata.Name, metadata.ID.Namespace, metadata.Port).Inc()
					return
				}
			}
		}
	}

	llmdSchedulerAttemptsTotal.WithLabelValues(SchedulerStatusSuccess, targetModelName, "", "", "").Inc()
}

// DeleteSchedulerAttemptsEndpoint removes the scheduler attempt series of every target model
// for an endpoint that left the pool. All-empty labels are skipped: failures and endpoint-less
// successes are recorded with them.
func DeleteSchedulerAttemptsEndpoint(endpointName, namespace, port string) {
	if endpointName == "" && namespace == "" && port == "" {
		return
	}
	llmdSchedulerAttemptsTotal.DeletePartialMatch(prometheus.Labels{
		"endpoint_name": endpointName,
		"namespace":     namespace,
		"port":          port,
	})
}

const (
	SchedulerStatusSuccess = "success"
	SchedulerStatusFailure = "failure"
)

// RecordSchedulerFilterEliminated records the number of candidate endpoints a
// filter removed in a scheduler profile run.
func RecordSchedulerFilterEliminated(profile, pluginType, pluginName string, count int) {
	llmdSchedulerFilterEliminatedTotal.WithLabelValues(profile, pluginType, pluginName).Add(float64(count))
}

// Reasons for RecordSchedulerFailure.
const (
	SchedulerFailureReasonAllFiltered         = "all_filtered"
	SchedulerFailureReasonNoProfileSelected   = "no_profile_selected"
	SchedulerFailureReasonProfileHandlerError = "profile_handler_error"
	SchedulerFailureReasonPluginPanic         = "plugin_panic"
)

// RecordSchedulerFailure records a failed scheduling attempt with its reason.
func RecordSchedulerFailure(reason string) {
	llmdSchedulerFailuresTotal.WithLabelValues(reason).Inc()
}

// PluginProcessingLatencyObserver returns the histogram observer for a plugin
// at an extension point. Retain the returned observer only for a single
// request so Reset can clear the collector between runs.
func PluginProcessingLatencyObserver(extensionPoint, pluginType, pluginName string) prometheus.Observer {
	return llmdPluginProcessingLatencies.WithLabelValues(extensionPoint, pluginType, pluginName)
}

// RecordPluginProcessingLatency records the processing latency for a plugin.
func RecordPluginProcessingLatency(extensionPoint, pluginType, pluginName string, duration time.Duration) {
	PluginProcessingLatencyObserver(extensionPoint, pluginType, pluginName).Observe(duration.Seconds())
}

// Access kinds for RecordPluginDataScopeViolation.
const (
	DataScopeAccessRead  = "read"
	DataScopeAccessWrite = "write"
)

// RecordPluginDataScopeViolation records an endpoint attribute access rejected
// because the plugin did not declare the DataKey.
func RecordPluginDataScopeViolation(extensionPoint, pluginType, pluginName, access string) {
	llmdPluginDataScopeViolations.WithLabelValues(extensionPoint, pluginType, pluginName, access).Inc()
}

// RecordPluginPanic records a recovered panic of a plugin at an extension point.
func RecordPluginPanic(extensionPoint, pluginType, pluginName string) {
	llmdPluginPanics.WithLabelValues(extensionPoint, pluginType, pluginName).Inc()
}

func RecordInferenceExtensionInfo(commitSha, buildRef string) {
	llmdInferenceExtensionInfo.WithLabelValues(commitSha, buildRef).Set(1)
}

// RecordFlowControlRequestQueueDuration records the duration a request spent in the Flow Control layer.
func RecordFlowControlRequestQueueDuration(
	ctx context.Context,
	fairnessID, priority, outcome,
	inferencePool,
	modelName, targetModelName string,
	duration time.Duration,
) {
	modelName, targetModelName, fairnessID = boundRequestLabels(modelName, targetModelName, fairnessID)
	flowSeries.RLock()
	metricsutil.ObserveWithTraceExemplar(ctx, llmdFlowControlRequestQueueDuration.WithLabelValues(
		fairnessID, priority, outcome,
		inferencePool,
		modelName, targetModelName,
	), duration.Seconds())
	flowSeries.RUnlock()
	addFlowControlWait(priority, outcome, duration)
}

// FlowControlWaitTotals are the total queue time and count of finalized requests, and for the
// Dispatched outcome, when the last one was recorded.
type FlowControlWaitTotals struct {
	Sum   float64
	Count uint64
	Last  time.Time
}

// flowControlWaits accumulates FlowControlWaitTotals per outcome and priority as requests are recorded.
var flowControlWaits = struct {
	sync.Mutex
	totals map[string]map[int]FlowControlWaitTotals
}{totals: map[string]map[int]FlowControlWaitTotals{}}

func addFlowControlWait(priority, outcome string, duration time.Duration) {
	p, err := strconv.Atoi(priority)
	if err != nil {
		return
	}
	// Only a dispatch's time is read, and outside the lock it does not lengthen the critical section.
	var now time.Time
	if outcome == "Dispatched" {
		now = time.Now()
	}
	flowControlWaits.Lock()
	defer flowControlWaits.Unlock()
	byPriority := flowControlWaits.totals[outcome]
	if byPriority == nil {
		byPriority = map[int]FlowControlWaitTotals{}
		flowControlWaits.totals[outcome] = byPriority
	}
	t := byPriority[p]
	t.Sum += duration.Seconds()
	t.Count++
	if !now.IsZero() {
		t.Last = now
	}
	byPriority[p] = t
}

// FlowControlWaitTotalsByPriority returns, per priority, the queue time and count of the requests with
// outcome this process recorded since it started.
func FlowControlWaitTotalsByPriority(outcome string) map[int]FlowControlWaitTotals {
	flowControlWaits.Lock()
	defer flowControlWaits.Unlock()
	totals := make(map[int]FlowControlWaitTotals, len(flowControlWaits.totals[outcome]))
	for p, t := range flowControlWaits.totals[outcome] {
		totals[p] = t
	}
	return totals
}

// RecordFlowControlReplicas sets the flow control state of one band summed over the EPP replicas.
func RecordFlowControlReplicas(priority, inferencePool string, held, recentWait, lastDispatch float64) {
	llmdFlowControlReplicasQueueSize.WithLabelValues(priority, inferencePool).Set(held)
	llmdFlowControlReplicasRecentWait.WithLabelValues(priority, inferencePool).Set(recentWait)
	llmdFlowControlReplicasLastDispatch.WithLabelValues(priority, inferencePool).Set(lastDispatch)
}

// DeleteFlowControlReplicas removes the replicas gauges of a band that no longer exists.
func DeleteFlowControlReplicas(priority, inferencePool string) {
	llmdFlowControlReplicasQueueSize.DeleteLabelValues(priority, inferencePool)
	llmdFlowControlReplicasRecentWait.DeleteLabelValues(priority, inferencePool)
	llmdFlowControlReplicasLastDispatch.DeleteLabelValues(priority, inferencePool)
}

// RecordFlowControlDispatchCycleDuration records the duration of a dispatch cycle in the Flow Control layer.
func RecordFlowControlDispatchCycleDuration(duration time.Duration) {
	llmdFlowControlDispatchCycleDuration.WithLabelValues().Observe(duration.Seconds())
}

// RecordFlowControlRequestEnqueueDuration records the duration a request was in the enqueuing process in the Flow Control layer.
func RecordFlowControlRequestEnqueueDuration(
	fairnessID string, priority string, outcome string,
	duration time.Duration,
) {
	fairnessID = metricsutil.BoundFairnessID(fairnessID)
	flowSeries.RLock()
	defer flowSeries.RUnlock()
	llmdFlowControlRequestEnqueueDuration.WithLabelValues(
		fairnessID, priority, outcome,
	).Observe(duration.Seconds())
}

// Flow GC runs asynchronously after the flow lease has been released.
// Keep a count of queued requests in case the flow is revived before pruning.
type flowSeriesKey struct {
	fairnessID, priority string
}

var flowSeries = struct {
	sync.RWMutex
	active map[flowSeriesKey]*atomic.Int64
}{active: make(map[flowSeriesKey]*atomic.Int64)}

func retainFlowSeries(key flowSeriesKey) *atomic.Int64 {
	flowSeries.RLock()
	active := flowSeries.active[key]
	if active != nil {
		active.Add(1)
		flowSeries.RUnlock()
		return active
	}
	flowSeries.RUnlock()
	flowSeries.Lock()
	defer flowSeries.Unlock()
	active = flowSeries.active[key]
	if active == nil {
		active = new(atomic.Int64)
		flowSeries.active[key] = active
	}
	active.Add(1)
	return active
}

// FlowControlQueueHandle holds the exact gauges incremented at enqueue time.
type FlowControlQueueHandle struct {
	size, bytes prometheus.Gauge
	byteCount   float64
	active      *atomic.Int64
}

// Stop releases a queued request. Call once after TrackFlowControlQueue.
func (h FlowControlQueueHandle) Stop() {
	h.bytes.Sub(h.byteCount)
	h.size.Dec()
	h.active.Add(-1)
}

// TrackFlowControlQueue accounts for a request until it leaves the queue.
func TrackFlowControlQueue(fairnessID, priority, inferencePool, modelName, targetModelName string, bytes uint64) FlowControlQueueHandle {
	modelName, targetModelName, fairnessID = boundRequestLabels(modelName, targetModelName, fairnessID)
	active := retainFlowSeries(flowSeriesKey{fairnessID, priority})
	size := llmdFlowControlQueueSize.WithLabelValues(fairnessID, priority, inferencePool, modelName, targetModelName)
	queuedBytes := llmdFlowControlQueueBytes.WithLabelValues(fairnessID, priority, inferencePool, modelName, targetModelName)
	size.Inc()
	queuedBytes.Add(float64(bytes))
	return FlowControlQueueHandle{size: size, bytes: queuedBytes, byteCount: float64(bytes), active: active}
}

// IncFlowControlQueueSize increments the Flow Control queue size gauge.
func IncFlowControlQueueSize(fairnessID, priority, inferencePool, modelName, targetModelName string) {
	modelName, targetModelName, fairnessID = boundRequestLabels(modelName, targetModelName, fairnessID)
	llmdFlowControlQueueSize.WithLabelValues(fairnessID, priority, inferencePool, modelName, targetModelName).Inc()
}

// DecFlowControlQueueSize decrements the Flow Control queue size gauge.
func DecFlowControlQueueSize(fairnessID, priority, inferencePool, modelName, targetModelName string) {
	modelName, targetModelName, fairnessID = boundRequestLabels(modelName, targetModelName, fairnessID)
	llmdFlowControlQueueSize.WithLabelValues(fairnessID, priority, inferencePool, modelName, targetModelName).Dec()
}

// AddFlowControlQueueBytes increments the Flow Control queue bytes gauge.
func AddFlowControlQueueBytes(fairnessID, priority, inferencePool, modelName, targetModelName string, bytes uint64) {
	modelName, targetModelName, fairnessID = boundRequestLabels(modelName, targetModelName, fairnessID)
	llmdFlowControlQueueBytes.WithLabelValues(fairnessID, priority, inferencePool, modelName, targetModelName).Add(float64(bytes))
}

// SubFlowControlQueueBytes decrements the Flow Control queue bytes gauge.
func SubFlowControlQueueBytes(fairnessID, priority, inferencePool, modelName, targetModelName string, bytes uint64) {
	modelName, targetModelName, fairnessID = boundRequestLabels(modelName, targetModelName, fairnessID)
	llmdFlowControlQueueBytes.WithLabelValues(fairnessID, priority, inferencePool, modelName, targetModelName).Sub(float64(bytes))
}

// RecordFlowControlOldestQueuedRequestAge sets how long the oldest request still queued in a priority band has
// waited; 0 when the band holds none.
func RecordFlowControlOldestQueuedRequestAge(priority, inferencePool string, age time.Duration) {
	llmdFlowControlOldestQueuedRequestAge.WithLabelValues(priority, inferencePool).Set(age.Seconds())
}

// DeleteFlowControlOldestQueuedRequestAge removes the gauge of a band that no longer exists.
func DeleteFlowControlOldestQueuedRequestAge(priority, inferencePool string) {
	llmdFlowControlOldestQueuedRequestAge.DeleteLabelValues(priority, inferencePool)
}

// RecordFlowControlPoolSaturation records the current saturation level for an inference pool
// partitioned by pipeline stage ("prefill", "decode", or "effective").
func RecordFlowControlPoolSaturation(inferencePool, stage string, saturation float64) {
	llmdFlowControlPoolSaturation.WithLabelValues(inferencePool, stage).Set(saturation)
}

// RecordFlowControlPeerQueuedRequests records the requests queued in a priority band on peer replicas.
func RecordFlowControlPeerQueuedRequests(priority, inferencePool string, queued float64) {
	llmdFlowControlPeerQueuedRequests.WithLabelValues(priority, inferencePool).Set(queued)
}

// DeleteFlowControlPoolSaturation removes the saturation gauge series for a pool/stage pair.
func DeleteFlowControlPoolSaturation(inferencePool, stage string) {
	llmdFlowControlPoolSaturation.DeleteLabelValues(inferencePool, stage)
}

// RecordFlowControlStaleEndpoints records how many candidate endpoints the given saturation
// detector scored as fully saturated because their metrics were missing or stale, for the
// given pipeline stage (empty when unpartitioned).
func RecordFlowControlStaleEndpoints(detector, stage string, count int) {
	llmdFlowControlStaleEndpoints.WithLabelValues(detector, stage).Set(float64(count))
}

// RecordUtilizationDetectorFilterFailOpen counts a utilization detector Filter call that returned
// its input unchanged because no candidate endpoint passed.
func RecordUtilizationDetectorFilterFailOpen(detector string) {
	llmdUtilizationDetectorFilterFailOpenTotal.WithLabelValues(detector).Inc()
}

// RecordConcurrencyDetectorFilterFailOpen counts a concurrency detector Filter call that returned
// all candidates because none passed.
func RecordConcurrencyDetectorFilterFailOpen(detector string) {
	llmdConcurrencyDetectorFilterFailOpenTotal.WithLabelValues(detector).Inc()
}

// DeleteFlowControlStaleEndpointsStage removes the stale-endpoints gauge series of every
// detector for a pipeline stage.
func DeleteFlowControlStaleEndpointsStage(stage string) {
	llmdFlowControlStaleEndpoints.DeletePartialMatch(prometheus.Labels{"stage": stage})
}

// RecordFlowControlDetectorSaturation records the saturation signal reported by a single
// saturation detector instance for a pipeline stage, as of the most recent evaluation.
func RecordFlowControlDetectorSaturation(detector, stage string, saturation float64) {
	llmdFlowControlDetectorSaturation.WithLabelValues(detector, stage).Set(saturation)
}

// DeleteFlowControlDetectorSaturationStage removes the per-detector saturation series of every
// detector for a pipeline stage.
func DeleteFlowControlDetectorSaturationStage(stage string) {
	llmdFlowControlDetectorSaturation.DeletePartialMatch(prometheus.Labels{"stage": stage})
}

// RecordFlowControlDetectorCapacity records the aggregate capacity, in the given unit, of the
// endpoints a concurrency detector evaluated for a pipeline stage.
func RecordFlowControlDetectorCapacity(detector, stage, unit string, capacity int64) {
	llmdFlowControlDetectorCapacity.WithLabelValues(detector, stage, unit).Set(float64(capacity))
}

// DeleteFlowControlDetectorCapacityStage removes the per-detector capacity series of every
// detector for a pipeline stage.
func DeleteFlowControlDetectorCapacityStage(stage string) {
	llmdFlowControlDetectorCapacity.DeletePartialMatch(prometheus.Labels{"stage": stage})
}

// RecordFlowControlPoolCapacityRequests sets the pool's live intake request capacity, summed
// over the endpoints whose resolved capacity came from the given source.
func RecordFlowControlPoolCapacityRequests(inferencePool, source string, capacity int64) {
	llmdFlowControlPoolCapacityRequests.WithLabelValues(inferencePool, source).Set(float64(capacity))
}

// RecordFlowControlPoolCapacityTokens sets the pool's live intake token capacity, summed over
// the endpoints whose resolved capacity came from the given source.
func RecordFlowControlPoolCapacityTokens(inferencePool, source string, capacity int64) {
	llmdFlowControlPoolCapacityTokens.WithLabelValues(inferencePool, source).Set(float64(capacity))
}

// RecordFlowControlRequestBudget records the per-endpoint request capacity a concurrency detector
// enforces after dividing maxConcurrency across replicas, and the replica count it divided by.
func RecordFlowControlRequestBudget(detector string, budget int64, replicas int) {
	llmdFlowControlEffectiveRequestBudget.WithLabelValues(detector).Set(float64(budget))
	llmdFlowControlBudgetReplicas.WithLabelValues(detector).Set(float64(replicas))
}

// RecordFlowControlLocalInflightRequests records the requests this replica has in flight on the
// endpoints a concurrency detector evaluated for a pipeline stage.
func RecordFlowControlLocalInflightRequests(detector, stage string, requests int64) {
	llmdFlowControlLocalInflightRequests.WithLabelValues(detector, stage).Set(float64(requests))
}

// DeleteFlowControlLocalInflightRequestsStage removes the local in-flight request series of every
// detector for a pipeline stage.
func DeleteFlowControlLocalInflightRequestsStage(stage string) {
	llmdFlowControlLocalInflightRequests.DeletePartialMatch(prometheus.Labels{"stage": stage})
}

// RecordFlowControlCapacityUtilizationRequests sets the request-count capacity utilization ratio
// (occupancy/effective capacity, 0.0-1.0) for a single priority band. The band denominator falls back to a default
// when unconfigured, so every configured band reports a series.
func RecordFlowControlCapacityUtilizationRequests(priority, inferencePool string, ratio float64) {
	llmdFlowControlCapacityUtilizationRequests.WithLabelValues(priority, inferencePool).Set(ratio)
}

// RecordFlowControlCapacityUtilizationBytes sets the byte-size capacity utilization ratio (occupancy/effective
// capacity, 0.0-1.0) for a single priority band. The band denominator falls back to a default when unconfigured, so
// every configured band reports a series.
func RecordFlowControlCapacityUtilizationBytes(priority, inferencePool string, ratio float64) {
	llmdFlowControlCapacityUtilizationBytes.WithLabelValues(priority, inferencePool).Set(ratio)
}

// RecordFlowControlGlobalCapacityUtilizationRequests sets the all-bands request-count capacity utilization ratio
// (occupancy/global capacity, 0.0-1.0). Global capacity is optional, so callers only invoke this when one is
// configured; otherwise no series is emitted rather than a misleading 0.
func RecordFlowControlGlobalCapacityUtilizationRequests(inferencePool string, ratio float64) {
	llmdFlowControlGlobalCapacityUtilizationRequests.WithLabelValues(inferencePool).Set(ratio)
}

// DeleteFlowControlGlobalCapacityUtilizationRequests removes the all-bands request-count
// capacity utilization series of a pool, for when no global request capacity applies.
func DeleteFlowControlGlobalCapacityUtilizationRequests(inferencePool string) {
	llmdFlowControlGlobalCapacityUtilizationRequests.DeleteLabelValues(inferencePool)
}

// RecordFlowControlGlobalCapacityUtilizationBytes sets the all-bands byte-size capacity utilization ratio
// (occupancy/global capacity, 0.0-1.0). Global capacity is optional, so callers only invoke this when one is
// configured; otherwise no series is emitted rather than a misleading 0.
func RecordFlowControlGlobalCapacityUtilizationBytes(inferencePool string, ratio float64) {
	llmdFlowControlGlobalCapacityUtilizationBytes.WithLabelValues(inferencePool).Set(ratio)
}

// DeleteFlowControlGlobalCapacityUtilizationBytes removes the all-bands byte-size capacity
// utilization series of a pool, for when no global byte capacity applies.
func DeleteFlowControlGlobalCapacityUtilizationBytes(inferencePool string) {
	llmdFlowControlGlobalCapacityUtilizationBytes.DeleteLabelValues(inferencePool)
}

// IncFlowControlRequestsTotal increments the total request counter for a given outcome.
func IncFlowControlRequestsTotal(outcome, priority, inferencePool string) {
	llmdFlowControlRequestsTotal.WithLabelValues(outcome, priority, inferencePool).Inc()
}

// IncFlowControlResumedQueueSize increments the resumed Flow Control queue size gauge.
func IncFlowControlResumedQueueSize(priority, inferencePool string) {
	llmdFlowControlResumedQueueSize.WithLabelValues(priority, inferencePool).Inc()
}

// DecFlowControlResumedQueueSize decrements the resumed Flow Control queue size gauge.
func DecFlowControlResumedQueueSize(priority, inferencePool string) {
	llmdFlowControlResumedQueueSize.WithLabelValues(priority, inferencePool).Dec()
}

// IncFlowControlResumedRequestsTotal increments the resumed request counter for a given outcome.
func IncFlowControlResumedRequestsTotal(outcome, priority, inferencePool string) {
	llmdFlowControlResumedRequestsTotal.WithLabelValues(outcome, priority, inferencePool).Inc()
}

// RecordFlowControlResumedRequestQueueDuration records the queue residency duration of a resumed request.
func RecordFlowControlResumedRequestQueueDuration(
	ctx context.Context,
	priority, outcome, inferencePool string,
	duration time.Duration,
) {
	metricsutil.ObserveWithTraceExemplar(
		ctx,
		llmdFlowControlResumedRequestQueueDuration.WithLabelValues(priority, outcome, inferencePool),
		duration.Seconds(),
	)
}

// Terminal revocation outcomes for the flow control revocations counter. Every issued revocation
// eventually increments exactly one outcome.
const (
	RevocationOutcomeConfirmed = "confirmed"
	RevocationOutcomeTimedOut  = "timed_out"
)

// RecordFlowControlRevocationsIssued counts revocations at issue time, labeled by the demand
// band's priority.
func RecordFlowControlRevocationsIssued(inferencePool, priority string, n int) {
	llmdFlowControlRevocationsIssuedTotal.WithLabelValues(priority, inferencePool).Add(float64(n))
}

// RecordFlowControlRevocations increments the revocation counter for a terminal outcome.
func RecordFlowControlRevocations(inferencePool, outcome string, n int) {
	llmdFlowControlRevocationsTotal.WithLabelValues(outcome, inferencePool).Add(float64(n))
}

// RecordFlowControlReclaimTarget records the last computed reclamation deficit.
func RecordFlowControlReclaimTarget(inferencePool string, target float64) {
	llmdFlowControlReclaimTarget.WithLabelValues(inferencePool).Set(target)
}

// RecordFlowControlPendingReclaim records the capacity debited for unconfirmed revocations.
func RecordFlowControlPendingReclaim(inferencePool string, pending float64) {
	llmdFlowControlPendingReclaim.WithLabelValues(inferencePool).Set(pending)
}

// RecordFlowControlRevocationConfirmationDuration records issue-to-confirmation latency.
func RecordFlowControlRevocationConfirmationDuration(inferencePool string, duration time.Duration) {
	llmdFlowControlRevocationConfirmationDuration.WithLabelValues(inferencePool).Observe(duration.Seconds())
}

// RecordFlowControlRunAheadState updates the adaptive run-ahead gauges for an inference pool and stage.
func RecordFlowControlRunAheadState(inferencePool, stage string, limit, littlesLawCap int64, decodeRate float64, degraded bool) {
	llmdFlowControlRunAheadLimit.WithLabelValues(inferencePool, stage).Set(float64(limit))
	llmdFlowControlRunAheadLittlesLawCap.WithLabelValues(inferencePool, stage).Set(float64(littlesLawCap))
	if !math.IsNaN(decodeRate) && !math.IsInf(decodeRate, 0) && decodeRate >= 0 {
		llmdFlowControlRunAheadDecodeRate.WithLabelValues(inferencePool, stage).Set(decodeRate)
	}
	var degradedVal float64
	if degraded {
		degradedVal = 1
	}
	llmdFlowControlRunAheadDegraded.WithLabelValues(inferencePool, stage).Set(degradedVal)
}

// IncFlowControlRunAheadAdjustment increments the adaptive run-ahead adjustment counter for a pool, stage, and reason.
func IncFlowControlRunAheadAdjustment(inferencePool, stage, reason string) {
	llmdFlowControlRunAheadAdjustmentsTotal.WithLabelValues(inferencePool, stage, reason).Inc()
}

// DeleteFlowControlRunAheadSeries removes all adaptive run-ahead metric series for a pool and stage.
func DeleteFlowControlRunAheadSeries(inferencePool, stage string) {
	llmdFlowControlRunAheadLimit.DeleteLabelValues(inferencePool, stage)
	llmdFlowControlRunAheadLittlesLawCap.DeleteLabelValues(inferencePool, stage)
	llmdFlowControlRunAheadDecodeRate.DeleteLabelValues(inferencePool, stage)
	llmdFlowControlRunAheadDegraded.DeleteLabelValues(inferencePool, stage)
	llmdFlowControlRunAheadAdjustmentsTotal.DeletePartialMatch(prometheus.Labels{
		"inference_pool": inferencePool,
		"stage":          stage,
	})
}

// DeleteFlowControlFlowSeries prunes idle metrics when the registry collects a flow.
func DeleteFlowControlFlowSeries(fairnessID, priority string) {
	// The overflow value aggregates every capped-out fairness ID, so a flow whose client-chosen ID
	// equals it must not delete the shared series. Any other ID the cap did not admit was recorded
	// under the overflow value and has no series to scan for.
	if fairnessID == metricsutil.OverflowValue || !metricsutil.FairnessIDAdmitted(fairnessID) {
		return
	}
	flowSeries.Lock()
	defer flowSeries.Unlock()
	key := flowSeriesKey{fairnessID, priority}
	if active := flowSeries.active[key]; active != nil && active.Load() > 0 {
		return
	}
	delete(flowSeries.active, key)
	labels := prometheus.Labels{"fairness_id": fairnessID, "priority": priority}
	llmdFlowControlRequestQueueDuration.DeletePartialMatch(labels)
	llmdFlowControlRequestEnqueueDuration.DeletePartialMatch(labels)
	llmdFlowControlQueueSize.DeletePartialMatch(labels)
	llmdFlowControlQueueBytes.DeletePartialMatch(labels)
}

// RecordInferenceModelRewriteDecision records the routing decision for InferenceModelRewrite.
// The rewrite name and target come from configuration; only the source model name is
// request-derived and needs bounding (a generic rule matches arbitrary model names).
func RecordInferenceModelRewriteDecision(modelRewriteName, modelName, targetModel string) {
	modelName = boundModel(modelName)
	llmdInferenceModelRewriteDecisionsTotal.WithLabelValues(modelRewriteName, modelName, targetModel).Inc()
}

// RecordDataLayerPollError increments the poll error counter for a source type.
func RecordDataLayerPollError(sourceType string) {
	LlmdDataLayerPollErrorsTotal.WithLabelValues(sourceType).Inc()
}

// RecordDataLayerExtractError increments the extract error counter for a source/extractor type.
func RecordDataLayerExtractError(sourceType, extractorType string) {
	LlmdDataLayerExtractErrorsTotal.WithLabelValues(sourceType, extractorType).Inc()
}

// Outcome label values of LlmdDataLayerPollsTotal.
const (
	// DataLayerPollOutcomeSuccess: Dispatch returned nil before its deadline.
	DataLayerPollOutcomeSuccess = "success"
	// DataLayerPollOutcomeError: Dispatch returned an error before its deadline.
	DataLayerPollOutcomeError = "error"
	// DataLayerPollOutcomeTimeout: the poll deadline expired, whatever Dispatch returned.
	DataLayerPollOutcomeTimeout = "timeout"
)

// InitDataLayerPollMetrics creates the three outcome series and the duration
// histogram for a source type at zero, so the first non-success poll is an
// increment on an existing series instead of the birth of a new one, which
// rate() and increase() would not see. Safe to call repeatedly.
func InitDataLayerPollMetrics(sourceType string) {
	for _, outcome := range []string{DataLayerPollOutcomeSuccess, DataLayerPollOutcomeError, DataLayerPollOutcomeTimeout} {
		LlmdDataLayerPollsTotal.WithLabelValues(sourceType, outcome)
	}
	LlmdDataLayerPollDuration.WithLabelValues(sourceType)
}

// RecordDataLayerPoll counts one poll under its outcome and observes its
// duration for a source type.
func RecordDataLayerPoll(sourceType, outcome string, duration time.Duration) {
	LlmdDataLayerPollsTotal.WithLabelValues(sourceType, outcome).Inc()
	LlmdDataLayerPollDuration.WithLabelValues(sourceType).Observe(duration.Seconds())
}

// Outcome label values of LlmdCrossReplicaPublishesTotal.
const (
	// CrossReplicaPublishOutcomeSuccess: the syncer accepted the endpoint's value.
	CrossReplicaPublishOutcomeSuccess = "success"
	// CrossReplicaPublishOutcomeError: the syncer returned an error other than
	// an expired deadline for the endpoint.
	CrossReplicaPublishOutcomeError = "error"
	// CrossReplicaPublishOutcomeTimeout: the publish deadline expired before
	// the syncer accepted the endpoint's value, including an endpoint left
	// unattempted because the deadline ran out. A slow syncer shows here; a
	// syncer that refuses writes shows under error.
	CrossReplicaPublishOutcomeTimeout = "timeout"
)

// IsCrossReplicaPublishTimeout reports whether a publish error counts under
// CrossReplicaPublishOutcomeTimeout: either a context deadline or a network
// timeout from the syncer's client.
func IsCrossReplicaPublishTimeout(err error) bool {
	if errors.Is(err, context.DeadlineExceeded) {
		return true
	}
	var timeout interface{ Timeout() bool }
	return errors.As(err, &timeout) && timeout.Timeout()
}

// InitCrossReplicaPublishMetrics creates every outcome series for a state key at
// zero, so the first failed publish is an increment on an existing series that
// rate() and increase() can see, and exposes the cycle-duration histogram with
// zero observations. It does not create the last-publish timestamp series:
// before the first successful publish that series must be absent, not 0.
// Safe to call repeatedly.
func InitCrossReplicaPublishMetrics(stateKey string) {
	for _, outcome := range []string{CrossReplicaPublishOutcomeSuccess, CrossReplicaPublishOutcomeError, CrossReplicaPublishOutcomeTimeout} {
		LlmdCrossReplicaPublishesTotal.WithLabelValues(stateKey, outcome)
	}
	LlmdCrossReplicaPublishCycleDuration.WithLabelValues()
}

// RecordCrossReplicaCycleOutcome records one publish cycle for a state key: it
// counts the endpoints published, failed with an error, and timed out, and
// stamps the last-publish time only when the cycle was clean, that is, it
// published at least one endpoint and none errored or timed out. A partial
// failure therefore stops the clock just like an outage, so a staleness alert
// also catches an endpoint that never publishes.
func RecordCrossReplicaCycleOutcome(stateKey string, succeeded, errored, timedOut int, now time.Time) {
	for outcome, n := range map[string]int{
		CrossReplicaPublishOutcomeSuccess: succeeded,
		CrossReplicaPublishOutcomeError:   errored,
		CrossReplicaPublishOutcomeTimeout: timedOut,
	} {
		if n > 0 {
			LlmdCrossReplicaPublishesTotal.WithLabelValues(stateKey, outcome).Add(float64(n))
		}
	}
	if succeeded > 0 && errored == 0 && timedOut == 0 {
		LlmdCrossReplicaLastPublishTimestamp.WithLabelValues(stateKey).Set(float64(now.UnixNano()) / float64(time.Second))
	}
}

// RecordCrossReplicaPublishCycle observes the duration of one publish cycle.
func RecordCrossReplicaPublishCycle(duration time.Duration) {
	LlmdCrossReplicaPublishCycleDuration.WithLabelValues().Observe(duration.Seconds())
}

// RecordToolCallingFieldStatuses records outcomes only for fields present on at
// least one side of the comparison.
func RecordToolCallingFieldStatuses(component, direction string, statuses []toolcalling.FieldStatus) {
	for _, fieldStatus := range statuses {
		if !fieldStatus.Observed {
			continue
		}
		llmdToolCallingFieldStatusTotal.WithLabelValues(
			component,
			direction,
			string(fieldStatus.Field),
			string(fieldStatus.Status),
		).Inc()
	}
}
