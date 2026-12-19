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

package tokenload

import (
	"context"
	"encoding/json"
	"fmt"
	"math"

	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
)

const (
	TokenLoadScorerType        = "token-load-scorer"
	tokenQueueThresholdDefault = 4194304 // 128 requests @ 32K per request

	// ScoreByTokens scores endpoints by in-flight plus uncached request tokens
	// (the default).
	ScoreByTokens = "tokens"
	// ScoreByEstimatedTTFT scores endpoints by the inflight-load-producer's
	// EstimatedTTFT attribute (enabled via ttftEstimator.publishEstimatedTTFT).
	ScoreByEstimatedTTFT = "estimatedTTFT"
	// queueThresholdSecondsDefault normalizes estimatedTTFT scores; endpoints
	// at or past this threshold score 0.
	queueThresholdSecondsDefault = 60.0
)

// Config holds the configuration for the TokenLoadScorer.
type Config struct {
	// QueueThresholdTokens defines the maximum number of in-flight tokens used for scoring normalization.
	// Defaults to 4194304 if unset.
	QueueThresholdTokens     int64  `json:"queueThresholdTokens"`
	InFlightLoadProducerName string `json:"inFlightLoadProducerName,omitempty"`
	// ScoreBy selects the scoring signal: "tokens" (default) or "estimatedTTFT",
	// which requires ttftEstimator.publishEstimatedTTFT on inflight-load-producer
	// and scores 1 - min(EstimatedTTFT, queueThresholdSeconds) / queueThresholdSeconds.
	ScoreBy string `json:"scoreBy,omitempty"`
	// QueueThresholdSeconds normalizes estimatedTTFT scores. Defaults to 60
	// when unset (0); negative, NaN, or infinite values are rejected.
	QueueThresholdSeconds float64 `json:"queueThresholdSeconds,omitempty"`
}

// compile-time type assertion
var _ fwksched.Scorer = &TokenLoadScorer{}

type TokenLoadScorer struct {
	typedName                    fwkplugin.TypedName
	queueThresholdTokens         float64
	inFlightLoadDataKey          fwkplugin.DataKey
	uncachedRequestTokensDataKey fwkplugin.DataKey
	scoreByEstimatedTTFT         bool
	queueThresholdSeconds        float64
	estimatedTTFTDataKey         fwkplugin.DataKey
}

func TokenLoadScorerFactory(name string, params *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	cfg := Config{
		QueueThresholdTokens: tokenQueueThresholdDefault,
	}
	if params != nil {
		if err := params.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("failed to unmarshal token load scorer config: %w", err)
		}
	}
	if cfg.QueueThresholdTokens <= 0 {
		cfg.QueueThresholdTokens = tokenQueueThresholdDefault
	}
	switch cfg.ScoreBy {
	case "", ScoreByTokens, ScoreByEstimatedTTFT:
	default:
		return nil, fmt.Errorf("token load scorer: scoreBy must be %q or %q, got %q", ScoreByTokens, ScoreByEstimatedTTFT, cfg.ScoreBy)
	}
	if math.IsNaN(cfg.QueueThresholdSeconds) || math.IsInf(cfg.QueueThresholdSeconds, 0) || cfg.QueueThresholdSeconds < 0 {
		return nil, fmt.Errorf("token load scorer: queueThresholdSeconds must be finite and >= 0, got %v", cfg.QueueThresholdSeconds)
	}
	if cfg.QueueThresholdSeconds == 0 {
		cfg.QueueThresholdSeconds = queueThresholdSecondsDefault
	}

	return &TokenLoadScorer{
		typedName:                    fwkplugin.TypedName{Type: TokenLoadScorerType, Name: name},
		queueThresholdTokens:         float64(cfg.QueueThresholdTokens),
		inFlightLoadDataKey:          attrconcurrency.InFlightLoadDataKey.WithNonEmptyProducerName(cfg.InFlightLoadProducerName),
		uncachedRequestTokensDataKey: attrconcurrency.UncachedRequestTokensDataKey.WithNonEmptyProducerName(cfg.InFlightLoadProducerName),
		scoreByEstimatedTTFT:         cfg.ScoreBy == ScoreByEstimatedTTFT,
		queueThresholdSeconds:        cfg.QueueThresholdSeconds,
		estimatedTTFTDataKey:         attrconcurrency.EstimatedTTFTDataKey.WithNonEmptyProducerName(cfg.InFlightLoadProducerName),
	}, nil
}

func (s *TokenLoadScorer) TypedName() fwkplugin.TypedName {
	return s.typedName
}

func (s *TokenLoadScorer) Category() fwksched.ScorerCategory {
	return fwksched.Distribution
}

func (s *TokenLoadScorer) Consumes() fwkplugin.DataDependencies {
	if s.scoreByEstimatedTTFT {
		return fwkplugin.DataDependencies{
			Required: map[fwkplugin.DataKey]any{
				s.estimatedTTFTDataKey: attrconcurrency.EstimatedTTFT{},
			},
		}
	}
	return fwkplugin.DataDependencies{
		Required: map[fwkplugin.DataKey]any{
			s.inFlightLoadDataKey:          attrconcurrency.InFlightLoad{},
			s.uncachedRequestTokensDataKey: attrconcurrency.UncachedRequestTokens{},
		},
	}
}

func (s *TokenLoadScorer) Score(ctx context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	if s.scoreByEstimatedTTFT {
		return s.scoreEstimatedTTFT(ctx, endpoints)
	}
	scores := make(map[fwksched.Endpoint]float64, len(endpoints))
	logger := log.FromContext(ctx)

	debugLogger := logger.V(logutil.DEBUG)
	debugEnabled := debugLogger.Enabled()

	for _, endpoint := range endpoints {
		tokenLoad := 0.0

		// Read both accumulated in-flight load and the projected impact of the
		// request being scored, which are now carried on separate attributes.
		var tokens int64
		if val, ok := endpoint.Get(s.inFlightLoadDataKey); ok {
			if load, ok := val.(*attrconcurrency.InFlightLoad); ok && load != nil {
				tokens += load.Tokens
			}
		}
		if val, ok := endpoint.Get(s.uncachedRequestTokensDataKey); ok {
			if uncached, ok := val.(*attrconcurrency.UncachedRequestTokens); ok && uncached != nil {
				tokens += uncached.Tokens
			}
		}
		tokenLoad = float64(tokens)

		score := 0.0
		if tokenLoad <= 0 {
			score = 1.0
		} else {
			if tokenLoad > s.queueThresholdTokens {
				tokenLoad = s.queueThresholdTokens
			}
			score = 1.0 - (tokenLoad / s.queueThresholdTokens)
		}
		scores[endpoint] = score
		if debugEnabled {
			endpointID := ""
			if md := endpoint.GetMetadata(); md != nil {
				endpointID = md.ID.String()
			}
			debugLogger.Info("TokenLoadScorer scoring", "endpoint", endpointID, "tokenLoad", tokenLoad, "score", score)
		}
	}

	return scores
}

// scoreEstimatedTTFT scores each endpoint 1 - min(EstimatedTTFT, threshold) /
// threshold so the endpoint with the lowest expected TTFT scores highest.
// Endpoints missing the attribute or reporting NaN score 0.
func (s *TokenLoadScorer) scoreEstimatedTTFT(ctx context.Context, endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	scores := make(map[fwksched.Endpoint]float64, len(endpoints))
	debugLogger := log.FromContext(ctx).V(logutil.DEBUG)
	debugEnabled := debugLogger.Enabled()
	for _, endpoint := range endpoints {
		score := 0.0
		seconds := math.NaN()
		if val, ok := endpoint.Get(s.estimatedTTFTDataKey); ok {
			if est, ok := val.(*attrconcurrency.EstimatedTTFT); ok && est != nil && !math.IsNaN(est.Seconds) {
				seconds = math.Max(est.Seconds, 0)
				score = 1.0 - math.Min(seconds, s.queueThresholdSeconds)/s.queueThresholdSeconds
			}
		}
		scores[endpoint] = score
		if debugEnabled {
			endpointID := ""
			if md := endpoint.GetMetadata(); md != nil {
				endpointID = md.ID.String()
			}
			debugLogger.Info("TokenLoadScorer scoring", "endpoint", endpointID, "estimatedTTFTSeconds", seconds, "score", score)
		}
	}
	return scores
}
