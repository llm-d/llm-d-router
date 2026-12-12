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
	"errors"
	"fmt"
	"math"
	"strings"
	"time"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
)

const (
	TokenLoadScorerType        = "token-load-scorer"
	tokenQueueThresholdDefault = 4194304 // 128 requests @ 32K per request
	// Matches the default EPP metrics staleness window so brief scrape jitter
	// keeps using the sample while missed polls revert to InFlightLoad.Tokens.
	defaultEngineLoadMaxAge = 2 * time.Second
)

// Config holds the configuration for the TokenLoadScorer.
type Config struct {
	// QueueThresholdTokens defines the maximum number of in-flight tokens used for scoring normalization.
	// Defaults to 4194304 if unset.
	QueueThresholdTokens     int64  `json:"queueThresholdTokens"`
	InFlightLoadProducerName string `json:"inFlightLoadProducerName,omitempty"`
	// EngineLoadAttributeKey names a core-metrics-extractor custom scalar metric
	// carrying engine-reported token load. When set and fresh within
	// EngineLoadMaxAge, it replaces the InFlightLoad.Tokens base term; absent,
	// stale, or non-finite samples fall back to InFlightLoad.Tokens.
	EngineLoadAttributeKey string `json:"engineLoadAttributeKey,omitempty"`
	// EngineLoadMaxAge is the maximum sample age for EngineLoadAttributeKey
	// (e.g. "2s"). Defaults to 2s when EngineLoadAttributeKey is set.
	EngineLoadMaxAge *metav1.Duration `json:"engineLoadMaxAge,omitempty"`
}

// compile-time type assertions
var (
	_ fwksched.Scorer          = &TokenLoadScorer{}
	_ fwkplugin.ConsumerPlugin = &TokenLoadScorer{}
)

type TokenLoadScorer struct {
	typedName                    fwkplugin.TypedName
	queueThresholdTokens         float64
	inFlightLoadDataKey          fwkplugin.DataKey
	uncachedRequestTokensDataKey fwkplugin.DataKey
	engineLoadAttributeKey       string
	engineLoadMaxAge             time.Duration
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

	if cfg.EngineLoadAttributeKey != "" {
		trimmed := strings.TrimSpace(cfg.EngineLoadAttributeKey)
		if trimmed == "" {
			return nil, errors.New("engineLoadAttributeKey must not be blank")
		}
		if trimmed != cfg.EngineLoadAttributeKey {
			return nil, fmt.Errorf("engineLoadAttributeKey %q must not contain leading or trailing whitespace", cfg.EngineLoadAttributeKey)
		}
		if attrmetrics.IsReservedAttributeKey(cfg.EngineLoadAttributeKey) {
			return nil, fmt.Errorf("engineLoadAttributeKey %q uses a prefix reserved for scalar sample keys", cfg.EngineLoadAttributeKey)
		}
	}

	var maxAge time.Duration
	if cfg.EngineLoadMaxAge != nil {
		if cfg.EngineLoadAttributeKey == "" {
			return nil, fmt.Errorf("engineLoadMaxAge (%s) requires engineLoadAttributeKey to be set", cfg.EngineLoadMaxAge.Duration)
		}
		if cfg.EngineLoadMaxAge.Duration <= 0 {
			return nil, fmt.Errorf("engineLoadMaxAge must be positive, got %s", cfg.EngineLoadMaxAge.Duration)
		}
		maxAge = cfg.EngineLoadMaxAge.Duration
	} else if cfg.EngineLoadAttributeKey != "" {
		maxAge = defaultEngineLoadMaxAge
	}

	return &TokenLoadScorer{
		typedName:                    fwkplugin.TypedName{Type: TokenLoadScorerType, Name: name},
		queueThresholdTokens:         float64(cfg.QueueThresholdTokens),
		inFlightLoadDataKey:          attrconcurrency.InFlightLoadDataKey.WithNonEmptyProducerName(cfg.InFlightLoadProducerName),
		uncachedRequestTokensDataKey: attrconcurrency.UncachedRequestTokensDataKey.WithNonEmptyProducerName(cfg.InFlightLoadProducerName),
		engineLoadAttributeKey:       cfg.EngineLoadAttributeKey,
		engineLoadMaxAge:             maxAge,
	}, nil
}

func (s *TokenLoadScorer) TypedName() fwkplugin.TypedName {
	return s.typedName
}

func (s *TokenLoadScorer) Category() fwksched.ScorerCategory {
	return fwksched.Distribution
}

func (s *TokenLoadScorer) Consumes() fwkplugin.DataDependencies {
	deps := fwkplugin.DataDependencies{
		Required: map[fwkplugin.DataKey]any{
			s.inFlightLoadDataKey:          attrconcurrency.InFlightLoad{},
			s.uncachedRequestTokensDataKey: attrconcurrency.UncachedRequestTokens{},
		},
	}
	if s.engineLoadAttributeKey != "" {
		deps.Optional = map[fwkplugin.DataKey]any{
			attrmetrics.CustomScalarSampleDataKey(s.engineLoadAttributeKey): fwkdl.ScalarSample{},
		}
	}
	return deps
}

func (s *TokenLoadScorer) Score(ctx context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	scores := make(map[fwksched.Endpoint]float64, len(endpoints))
	logger := log.FromContext(ctx)

	debugLogger := logger.V(logutil.DEBUG)
	debugEnabled := debugLogger.Enabled()

	for _, endpoint := range endpoints {
		var baseTokens float64
		usedEngineLoad := false
		if s.engineLoadAttributeKey != "" {
			if sample, ok := endpoint.GetMetrics().CustomScalarSample(s.engineLoadAttributeKey); ok &&
				sample.FreshWithin(s.engineLoadMaxAge) &&
				!math.IsNaN(sample.Value) && !math.IsInf(sample.Value, 0) {
				baseTokens = max(sample.Value, 0)
				usedEngineLoad = true
			}
		}
		if !usedEngineLoad {
			if val, ok := endpoint.Get(s.inFlightLoadDataKey); ok {
				if load, ok := val.(*attrconcurrency.InFlightLoad); ok && load != nil {
					baseTokens = float64(load.Tokens)
				}
			}
		}

		var uncachedTokens float64
		if val, ok := endpoint.Get(s.uncachedRequestTokensDataKey); ok {
			if uncached, ok := val.(*attrconcurrency.UncachedRequestTokens); ok && uncached != nil {
				uncachedTokens = float64(uncached.Tokens)
			}
		}
		tokenLoad := baseTokens + uncachedTokens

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
			debugLogger.Info("TokenLoadScorer scoring",
				"endpoint", endpointID,
				"tokenLoad", tokenLoad,
				"usedEngineLoad", usedEngineLoad,
				"score", score,
			)
		}
	}

	return scores
}
