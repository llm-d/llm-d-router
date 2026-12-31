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

// Package requestcontrol contains helpers to decouple latency-predictor logic.
package predictedlatency

import (
	"context"
	"fmt"
	"math"
	"time"

	latencypredictor "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/predictedlatency/latencypredictorclient"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

type endpointPredictionResult struct {
	Endpoint         fwksched.Endpoint
	TTFT             float64
	TPOT             float64
	TTFTValid        bool
	TPOTValid        bool
	IsValid          bool
	Error            error
	Headroom         float64 // Headroom for the pod, if applicable
	TTFTHeadroom     float64 // TTFT headroom for the pod
	PrefixCacheScore float64 // Prefix cache score for the pod
}

// generatePredictions creates prediction results for all candidate pods
func (pl *PredictedLatency) generatePredictions(ctx context.Context, request *fwksched.InferenceRequest, predictedLatencyCtx *predictedLatencyCtx, candidateEndpoints []fwksched.Endpoint) ([]endpointPredictionResult, error) {
	logger := log.FromContext(ctx)
	predictions := make([]endpointPredictionResult, 0, len(candidateEndpoints))

	// Prepare inputs for bulk prediction
	metricsStates := make([]*fwkdl.Metrics, len(candidateEndpoints))
	targetEndpointsMetadatas := make([]*fwkdl.EndpointMetadata, len(candidateEndpoints))
	inputTokenLengths := make([]int, len(candidateEndpoints))
	generatedTokenCounts := make([]int, len(candidateEndpoints))
	prefixCacheScores := make([]float64, len(candidateEndpoints))
	prefillTokensInFlights := make([]int64, len(candidateEndpoints))
	numRequestRunnings := make([]int, len(candidateEndpoints))
	encoderInputSizes := make([]int, len(candidateEndpoints))
	encoderMatchedSizes := make([]int, len(candidateEndpoints))

	for i, endpoint := range candidateEndpoints {
		logger.V(logutil.TRACE).Info("Candidate pod for scheduling", "endpoint", endpoint.GetMetadata().String(), "metrics", endpoint.GetMetrics().String())

		// Get prefix cache score for the pod
		prefixCacheScore := predictedLatencyCtx.prefixCacheScoresForEndpoints[endpoint.GetMetadata().ID.String()]

		logger.V(logutil.DEBUG).Info("Prefix cache score for pod", "pod", endpoint.GetMetadata().String(), "prefixCacheScore", prefixCacheScore)

		metricsStates[i] = endpoint.GetMetrics()
		targetEndpointsMetadatas[i] = endpoint.GetMetadata()
		inputTokenLengths[i] = predictedLatencyCtx.inputTokenCount
		generatedTokenCounts[i] = 1
		prefixCacheScores[i] = prefixCacheScore
		encoderInputSizes[i] = predictedLatencyCtx.encoderInputSize
		encoderMatchedSizes[i] = predictedLatencyCtx.encoderMatchedSizeForEndpoints[endpoint.GetMetadata().ID.String()]

		// Reuse the in-flight load captured for this endpoint earlier in Produce,
		// so the prediction features are identical to the dispatch-time training
		// features and neither depends on PreRequest hook ordering.
		snapshot, ok := predictedLatencyCtx.inFlightLoadForEndpoints[endpoint.GetMetadata().ID.String()]
		if !ok {
			snapshot = pl.readInFlightLoad(endpoint)
		}
		prefillTokensInFlights[i] = snapshot.tokens
		numRequestRunnings[i] = snapshot.requests
	}

	// Bulk predict
	bulkPredictions, err := bulkPredictWithMetrics(ctx, pl.typedName.Name, pl.typedName.Type, predictedLatencyCtx, pl.latencypredictor, metricsStates, pl.config.EndpointRoleLabel, targetEndpointsMetadatas, inputTokenLengths, generatedTokenCounts, prefixCacheScores, prefillTokensInFlights, numRequestRunnings, encoderInputSizes, encoderMatchedSizes)
	if err != nil {
		logger.V(logutil.DEBUG).Info("Bulk prediction failed", "error", err)
		return nil, err
	}
	if len(bulkPredictions) != len(candidateEndpoints) {
		return nil, fmt.Errorf("%w: got %d, want %d", latencypredictor.ErrResponseLengthMismatch, len(bulkPredictions), len(candidateEndpoints))
	}

	// The clock is read once, after the predictions return: the prediction call counts
	// against the TTFT SLO, and every endpoint is charged the same elapsed time.
	predictedLatencyCtx.elapsedMs = msSinceReceived(request, time.Now())

	// Process results
	for i, endpoint := range candidateEndpoints {
		prediction := bulkPredictions[i]
		predResult := endpointPredictionResult{Endpoint: endpoint}

		predResult.PrefixCacheScore = prefixCacheScores[i]
		predResult.TTFT = prediction.TTFT
		predResult.TPOT = prediction.TPOT

		podMinTPOTSLO := pl.getEndpointMinTPOTSLO(endpoint)
		predResult.TTFTValid, predResult.TPOTValid, predResult.IsValid, predResult.Headroom, predResult.TTFTHeadroom = pl.validatePrediction(prediction, predictedLatencyCtx, podMinTPOTSLO)

		// Neutralize TPOT when it's not meaningful:
		// - Non-streaming mode: TPOT is never trained (no per-token observations)
		// - Disaggregated prefill: prefill-only pods (prefill, encode-prefill) don't generate tokens
		// Setting TPOTValid=true and Headroom=0 prevents untrained TPOT
		// predictions from polluting scoring, tier classification, or admission.
		if !pl.config.StreamingMode || hasPrefillRole(pl.config.EndpointRoleLabel, endpoint) {
			predResult.TPOTValid = true
			predResult.Headroom = 0
			predResult.IsValid = predResult.TTFTValid
		} else if predictedLatencyCtx.avgTPOTSLO > 0 && predictedLatencyCtx.ttftSLO <= 0 &&
			servesDecode(pl.config.EndpointRoleLabel, endpoint) {
			// The request states only a TPOT SLO, and this endpoint generates the
			// tokens: TTFT sets no bound here. An endpoint that does not serve decode
			// keeps TTFT headroom = 0 - predicted, as for a request without SLOs.
			predResult.TTFTValid = true
			predResult.TTFTHeadroom = 0
			predResult.IsValid = predResult.TPOTValid
		}

		logger.V(logutil.DEBUG).Info("Prediction for scheduling",
			"endpoint", endpoint.GetMetadata().String(),
			"prefixCacheScore", predResult.PrefixCacheScore,
			"TTFT", prediction.TTFT,
			"TPOT", prediction.TPOT,
			"buffer", pl.config.SLOBufferFactor,
			"podMinTPOTSLO", podMinTPOTSLO,
			"ttftSLO", predictedLatencyCtx.ttftSLO,
			"requestTPOTSLO", predictedLatencyCtx.avgTPOTSLO,
			"tpotHeadroom", predResult.Headroom,
			"ttftHeadroom", predResult.TTFTHeadroom,
			"tpotValid", predResult.TPOTValid,
			"ttftValid", predResult.TTFTValid,
		)

		predictions = append(predictions, predResult)
	}

	return predictions, nil
}

// updateRequestContextWithPredictions updates the request context with prediction data
func (pl *PredictedLatency) updateRequestContextWithPredictions(predictedLatencyCtx *predictedLatencyCtx, predictions []endpointPredictionResult) {
	predMap := make(map[string]endpointPredictionResult, len(predictions))
	for _, pred := range predictions {
		if pred.Endpoint != nil && pred.Endpoint.GetMetadata() != nil {
			name := pred.Endpoint.GetMetadata().ID.String()
			pred.Endpoint = nil
			predMap[name] = pred
		}
	}
	predictedLatencyCtx.predictionsForScheduling = predMap
}

// scrapedEndpointsOnly returns the endpoints whose metrics have been scraped.
// A prediction for a never-scraped endpoint would be computed from zero-value
// metrics, so such endpoints are not sent to the predictor.
func scrapedEndpointsOnly(endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	scraped := make([]fwksched.Endpoint, 0, len(endpoints))
	for _, endpoint := range endpoints {
		if endpoint.GetMetrics().Updated() {
			scraped = append(scraped, endpoint)
		}
	}
	return scraped
}

func (pl *PredictedLatency) validatePrediction(
	pred *latencypredictor.PredictionResponse,
	predictedLatencyCtx *predictedLatencyCtx,
	podMinTPOTSLO float64,
) (ttftOk, tpotOk, isValid bool, headroom float64, ttftHeadroom float64) {

	ttftHeadroom = predictedLatencyCtx.ttftSLO - predictedLatencyCtx.elapsedMs - pred.TTFT
	ttftOk = ttftHeadroom > 0

	tpotOk = true
	headroom = 0.0

	if pl.config.StreamingMode {
		bufferedTPOT := predictedLatencyCtx.avgTPOTSLO * pl.config.SLOBufferFactor
		if predictedLatencyCtx.ttftSLO > 0 && predictedLatencyCtx.avgTPOTSLO <= 0 {
			// The request states only a TTFT SLO: TPOT is bound by nothing but the
			// TPOT SLOs of the requests running on the endpoint.
			bufferedTPOT = math.Inf(1)
		}
		// a podMinTPOTSLO of 0 means no either no requests, or no TPOT SLOs specified on running requests
		if podMinTPOTSLO > 0 {
			if podMinTPOTSLO < predictedLatencyCtx.avgTPOTSLO {
				log.FromContext(context.Background()).V(logutil.DEBUG).Info("Endpoint min TPOT SLO is less than the req SLO, adjusting", "podMinTPOTSLO", podMinTPOTSLO, "bufferedTPOT", predictedLatencyCtx.avgTPOTSLO)
			}
			bufferedTPOT = min(bufferedTPOT, podMinTPOTSLO*pl.config.SLOBufferFactor)
		}

		if !math.IsInf(bufferedTPOT, 1) {
			tpotOk = pred.TPOT < bufferedTPOT
			headroom = bufferedTPOT - pred.TPOT
		}
	}

	isValid = ttftOk && tpotOk

	return ttftOk, tpotOk, isValid, headroom, ttftHeadroom
}

// servesDecode reports whether the endpoint generates tokens, as decode-filter decides
// it: the endpoint has no role label, or a role label with a decode role.
func servesDecode(roleLabel string, endpoint fwksched.Endpoint) bool {
	if roleLabel == "" {
		return true
	}
	role, labeled := endpoint.GetMetadata().Labels[roleLabel]
	if !labeled {
		return true
	}
	switch role {
	case bylabel.RoleDecode, bylabel.RolePrefillDecode, bylabel.RoleEncodePrefillDecode:
		return true
	}
	return false
}

// hasPrefillRole returns true if the endpoint has a prefill-only role label
// ("prefill" or "encode-prefill"). Combined roles that also serve decode
// return false so their TPOT predictions stay active.
func hasPrefillRole(roleLabel string, endpoint fwksched.Endpoint) bool {
	if roleLabel == "" {
		return false
	}
	labels := endpoint.GetMetadata().Labels
	if labels == nil {
		return false
	}
	switch labels[roleLabel] {
	case bylabel.RolePrefill, bylabel.RoleEncodePrefill:
		return true
	}
	return false
}
