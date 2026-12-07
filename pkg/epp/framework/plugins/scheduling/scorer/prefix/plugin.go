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

package prefix

import (
	"context"
	"encoding/json"
	"fmt"
	"math"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	mmobs "github.com/llm-d/llm-d-router/pkg/epp/framework/common/observability/multimodal"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
)

// Config defines the configuration for the prefix cache scorer plugin.
type Config struct {
	// The name of the data producer that produces PrefixCacheMatchInfo.
	PrefixMatchInfoProducerName string `json:"prefixMatchInfoProducerName,omitempty"`
	// The weight assigned to match length, between 0.0 and 1.0.
	MatchLengthWeight float64 `json:"matchLengthWeight,omitempty"`
	// Normalization factor for match length in terms of tokens.
	// Used only when MatchLengthWeight > 0.
	MatchLengthScaleTokens int `json:"matchLengthScaleTokens,omitempty"`
}

// Plugin implements the prefix cache aware scoring logic.
type Plugin struct {
	typedName              plugin.TypedName
	prefixMatchDataKey     plugin.DataKey
	matchLengthWeight      float64
	matchLengthScaleTokens int
}

// compile-time type assertions
var (
	_ fwksched.Scorer = &Plugin{}
)

const (
	// Type is the unique identifier for the prefix cache scorer plugin.
	PrefixCacheScorerPluginType = "prefix-cache-scorer"
	// The default weight of the absolute match length in the score.
	// Set to 0 so by default only the match ratio is considered.
	defaultMatchLengthWeight = 0.0
	// Default number of tokens used as a scaling factor.
	defaultMatchLengthScaleTokens = 8192
)

// PrefixCachePluginFactory defines the factory function for the Prefix plugin.
func PrefixCachePluginFactory(name string, decoder *json.Decoder, handle plugin.Handle) (plugin.Plugin, error) {
	cfg := Config{
		MatchLengthWeight:      defaultMatchLengthWeight,
		MatchLengthScaleTokens: defaultMatchLengthScaleTokens,
	}
	if decoder != nil {
		if err := decoder.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("failed to decode prefix cache scorer parameters: %w", err)
		}
	}

	p, err := New(handle.Context(), name, cfg.PrefixMatchInfoProducerName)
	if err != nil {
		return nil, err
	}

	if cfg.MatchLengthWeight < 0.0 || cfg.MatchLengthWeight > 1.0 {
		return nil, fmt.Errorf("matchLengthWeight must be between 0.0 and 1.0, got %f", cfg.MatchLengthWeight)
	}
	p.matchLengthWeight = cfg.MatchLengthWeight

	if p.matchLengthWeight > 0.0 && cfg.MatchLengthScaleTokens <= 0 {
		return nil, fmt.Errorf("matchLengthScaleTokens must be greater than 0 when matchLengthWeight is greater than 0, got %d", cfg.MatchLengthScaleTokens)
	}
	p.matchLengthScaleTokens = cfg.MatchLengthScaleTokens

	return p, nil
}

// New initializes a new prefix Plugin.
func New(_ context.Context, name string, producerName string) (*Plugin, error) {
	return &Plugin{
		typedName: plugin.TypedName{
			Type: PrefixCacheScorerPluginType,
			Name: name,
		},
		prefixMatchDataKey: attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(producerName),
	}, nil
}

// TypedName returns the type and name of this plugin instance.
func (p *Plugin) TypedName() plugin.TypedName {
	return p.typedName
}

// Category returns the preference the scorer applies (Affinity).
func (p *Plugin) Category() fwksched.ScorerCategory {
	return fwksched.Affinity
}

// Produces returns the data produced by the plugin.
func (p *Plugin) Produces() map[plugin.DataKey]any {
	return map[plugin.DataKey]any{}
}

// Consumes returns the data consumed by the plugin.
func (p *Plugin) Consumes() plugin.DataDependencies {
	return plugin.DataDependencies{
		Required: map[plugin.DataKey]any{p.prefixMatchDataKey: attrprefix.PrefixCacheMatchInfo{}},
	}
}

// Score returns the scoring result for the given list of pods based on prefix cache match info.
func (p *Plugin) Score(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	scores := make(map[fwksched.Endpoint]float64, len(endpoints))
	missingMatchInfo := 0
	zeroTotalBlocks := 0
	mmTracked := false
	mmHit := false

	for _, endpoint := range endpoints {
		// Default to score 0 if PrefixCacheMatchInfo is missing or invalid.
		scores[endpoint] = 0.0
		info, ok := peekAttribute(endpoint, p.prefixMatchDataKey)
		if !ok {
			missingMatchInfo++
			continue
		}

		prefixMatchInfo, ok := info.(*attrprefix.PrefixCacheMatchInfo)
		if !ok {
			log.FromContext(ctx).V(logutil.DEFAULT).Error(nil, "PrefixCacheMatchInfo has unexpected type, assigning score 0", "endpoint", endpoint)
			continue
		}

		if mm := prefixMatchInfo.MM(); mm != nil {
			mmTracked = true
			if mm.MatchBlocks > 0 {
				mmHit = true
			}
		}

		matchBlocks := prefixMatchInfo.MatchBlocks()
		totalBlocks := prefixMatchInfo.TotalBlocks()
		if totalBlocks == 0 {
			zeroTotalBlocks++
			continue
		}

		matchRatioScore := float64(matchBlocks) / float64(totalBlocks)
		blockSize := prefixMatchInfo.BlockSizeTokens()
		matchLengthScore := 0.0
		// Calculate matchLengthScore when match length is considered
		if p.matchLengthWeight > 0.0 && blockSize > 0 {
			// (matchBlocks * blockSize / matchLengthScaleTokens) ^ 2
			normalizedMatchLength := math.Min(1.0, float64(matchBlocks)*float64(blockSize)/float64(p.matchLengthScaleTokens))
			matchLengthScore = normalizedMatchLength * normalizedMatchLength
		}
		scores[endpoint] += p.matchLengthWeight*matchLengthScore + (1.0-p.matchLengthWeight)*matchRatioScore
	}
	if missingMatchInfo > 0 {
		log.FromContext(ctx).V(logutil.DEFAULT).Info("PrefixCacheMatchInfo not found for endpoints, assigning score 0",
			"count", missingMatchInfo, "key", p.prefixMatchDataKey.String())
	}
	if zeroTotalBlocks > 0 {
		// Expected when the prompt is shorter than one block or was not tokenized.
		log.FromContext(ctx).V(logutil.DEBUG).Info("totalBlocks is set to 0 for endpoints, assigning score 0", "count", zeroTotalBlocks)
	}

	span := trace.SpanFromContext(ctx)
	if span.IsRecording() {
		span.SetAttributes(mmobs.SpanAttributes(request)...)
		if mmTracked {
			span.SetAttributes(attribute.Bool("mm.hit", mmHit))
		}
	}

	return scores
}

// peekAttribute reads key without cloning when endpoint supports Peek.
// Callers must not mutate the returned value.
func peekAttribute(endpoint fwksched.Endpoint, key plugin.DataKey) (fwkdl.Cloneable, bool) {
	type peeker interface {
		Peek(plugin.DataKey) (fwkdl.Cloneable, bool)
	}
	if p, ok := endpoint.(peeker); ok {
		return p.Peek(key)
	}
	return endpoint.Get(key)
}
