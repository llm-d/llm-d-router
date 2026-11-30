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

package predictedlatency

import (
	"context"
	"math"

	"github.com/go-logr/logr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrlatency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/latency"
	attrmm "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/multimodal"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
)

var _ fwkrh.DataProducer = &PredictedLatency{}

// Produce prepares the SLO context for the request, including
// parsing SLO headers, gathering prefix cache scores, and generating predictions.
func (pl *PredictedLatency) Produce(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) error {
	logger := log.FromContext(ctx)
	debugLogger := logger.V(logutil.DEBUG)
	debugEnabled := debugLogger.Enabled()
	predictedLatencyCtx := pl.getOrMakePredictedLatencyContextForRequest(request)

	pl.parseSLOHeaders(ctx, request, predictedLatencyCtx)
	var prefixCacheScore float64
	for _, endpoint := range endpoints {
		meta := endpoint.GetMetadata()

		if prefixCacheInfoRaw, ok := endpoint.Get(pl.prefixMatchDataKey); ok {
			prefixCacheInfo := prefixCacheInfoRaw.(*attrprefix.PrefixCacheMatchInfo)
			prefixCacheScore = float64(prefixCacheInfo.MatchBlocks()) / float64(prefixCacheInfo.TotalBlocks())
			if !math.IsNaN(prefixCacheScore) {
				if debugEnabled {
					debugLogger.Info("Found prefix cache score in pod attribute", "pod", meta.ID.Name, "score", prefixCacheScore)
				}
			} else {
				prefixCacheScore = 0.0
				if debugEnabled {
					debugLogger.Info("Prefix cache score is NaN, defaulting to 0", "pod", meta.ID.Name)
				}
			}
		} else {
			if debugEnabled {
				debugLogger.Info("No prefix cache score found in pod attribute, defaulting to 0", "pod", meta.ID.Name)
			}
			prefixCacheScore = 0.0
		}
		predictedLatencyCtx.prefixCacheScoresForEndpoints[meta.ID.Name] = prefixCacheScore

		if pl.config.UseEncoderCacheFeatures {
			pl.captureEncoderCacheSizes(debugLogger, debugEnabled, predictedLatencyCtx, endpoint)
		}

		// Capture the in-flight load here, in the DAG-ordered Produce hook, and
		// reuse it for both the prediction features and the dispatch-time training
		// features. Re-reading the live attribute in PreRequest would make the
		// value depend on undefined PreRequest hook ordering.
		predictedLatencyCtx.inFlightLoadForEndpoints[meta.ID] = pl.readInFlightLoad(endpoint)
	}
	if !pl.config.PredictInProduce {
		if debugEnabled {
			debugLogger.Info("PredictInProduce disabled, skipping predictions")
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		pl.setPredictedLatencyContextForRequest(request, predictedLatencyCtx)
		return nil
	}

	// Never-scraped endpoints are not sent to the predictor. When none is
	// scraped, the predictor is not called and no prediction is stored.
	var predictions []endpointPredictionResult
	var err error
	if scrapedEndpoints := scrapedEndpointsOnly(endpoints); len(scrapedEndpoints) > 0 {
		predictions, err = pl.generatePredictions(ctx, request, predictedLatencyCtx, scrapedEndpoints)
	}
	if err == nil {
		pl.updateRequestContextWithPredictions(predictedLatencyCtx, predictions)

		// Store predictions in endpoint attributes
		for _, pred := range predictions {
			if pred.Endpoint != nil {
				latencyInfo := attrlatency.NewLatencyPredictionInfo(
					pred.TTFTValid,
					pred.TPOTValid,
					pred.TTFTHeadroom,
					pred.Headroom, // Maps to TPOTHeadroom
					pred.TTFT,
					pred.TPOT,
					pl.getEndpointRunningRequestCount(pred.Endpoint),
				)
				pred.Endpoint.Put(pl.latencyPredictionInfoDataKey, latencyInfo)
				if debugEnabled {
					debugLogger.Info("Stored latency prediction in endpoint",
						"pod", pred.Endpoint.GetMetadata().ID.Name,
						"ttft", pred.TTFT,
						"tpot", pred.TPOT,
						"ttftValid", pred.TTFTValid,
						"tpotValid", pred.TPOTValid,
						"ttftHeadroom", pred.TTFTHeadroom,
						"tpotHeadroom", pred.Headroom)
				}
			}
		}
	} else if reason := classifyPredictionError(err); reason != "" {
		llmdRequestPredictionFailures.WithLabelValues(pl.typedName.Name, pl.typedName.Type, reason).Inc()
		pl.failureLog.Do(func() {
			logger.Error(err, "Latency prediction failed", "reason", reason, "endpoints", len(endpoints))
		})
	}

	// Don't publish the SLO context after the director's Produce window has closed.
	// If we did, PreRequest has already run (and skipped incrementing counters because the
	// context wasn't yet present), but ResponseBody would later find the context and issue
	// an orphan decrement — drifting prefillTokensInFlight negative under sustained load.
	if err := ctx.Err(); err != nil {
		return err
	}
	pl.setPredictedLatencyContextForRequest(request, predictedLatencyCtx)
	return nil
}

// captureEncoderCacheSizes stores the request's total multimodal encoder item
// size and the endpoint's matched portion in the request context. The match
// data is attached by the multimodal encoder-cache producer, which the DAG
// orders before this plugin; absence means a text-only request and leaves the
// sizes at 0.
func (pl *PredictedLatency) captureEncoderCacheSizes(debugLogger logr.Logger, debugEnabled bool, predictedLatencyCtx *predictedLatencyCtx, endpoint fwksched.Endpoint) {
	raw, ok := endpoint.Get(pl.encoderCacheDataKey)
	if !ok {
		return
	}
	matchInfo, ok := raw.(*attrmm.EncoderCacheMatchInfo)
	if !ok || matchInfo == nil {
		return
	}
	inputSize := sumItemSizes(matchInfo.RequestItems())
	matchedSize := sumItemSizes(matchInfo.MatchedItems())
	// The predictor rejects matched > input, so clamp inconsistent match data
	// rather than dropping the whole prediction or training entry.
	if matchedSize > inputSize {
		if debugEnabled {
			debugLogger.Info("Encoder cache matched size exceeds input size, clamping",
				"pod", endpoint.GetMetadata().String(),
				"encoderInputSize", inputSize,
				"encoderMatchedSize", matchedSize)
		}
		matchedSize = inputSize
	}
	predictedLatencyCtx.encoderInputSize = inputSize
	predictedLatencyCtx.encoderMatchedSizeForEndpoints[endpoint.GetMetadata().ID.Name] = matchedSize
	if debugEnabled {
		debugLogger.Info("Encoder cache sizes for pod",
			"pod", endpoint.GetMetadata().String(),
			"encoderInputSize", inputSize,
			"encoderMatchedSize", matchedSize)
	}
}

func sumItemSizes(items []attrmm.MatchItem) int {
	total := 0
	for _, item := range items {
		total += item.Size
	}
	return total
}

func (pl *PredictedLatency) Produces() map[plugin.DataKey]any {
	return map[plugin.DataKey]any{
		pl.latencyPredictionInfoDataKey: attrlatency.LatencyPredictionInfo{},
	}
}

func (pl *PredictedLatency) Consumes() plugin.DataDependencies {
	required := map[plugin.DataKey]any{
		pl.prefixMatchDataKey:                attrprefix.PrefixCacheMatchInfo{},
		pl.inFlightLoadDataKey:               attrconcurrency.InFlightLoad{},
		tokenproducer.TokenizedPromptDataKey: fwkrequest.TokenizedRequest{},
	}
	// Required (not Optional) because only Required dependencies create DAG
	// ordering edges; the encoder-cache producer must run before this plugin.
	if pl.config.UseEncoderCacheFeatures {
		required[pl.encoderCacheDataKey] = attrmm.EncoderCacheMatchInfo{}
	}
	return plugin.DataDependencies{Required: required}
}
