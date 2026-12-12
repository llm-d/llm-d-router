/*
Copyright 2025 The llm-d Authors.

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

package kvcache

import (
	"context"
	"fmt"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/trace"
	"k8s.io/apimachinery/pkg/util/sets"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

// Config holds the configuration for the Indexer module.
// The configuration cover the different components found in the Indexer
// module.
type Config struct {
	KVBlockIndexConfig *kvblock.IndexConfig    `json:"kvBlockIndexConfig"`
	BackendConfigs     []*KVCacheBackendConfig `json:"kvCacheBackendConfigs"`
}

// NewDefaultConfig returns a default configuration for the Indexer module.
func NewDefaultConfig() (*Config, error) {
	return &Config{
		KVBlockIndexConfig: kvblock.DefaultIndexConfig(),
		BackendConfigs:     DefaultKVCacheBackendConfig(),
	}, nil
}

// Indexer is a concrete implementation of the KVCacheIndex interface.
type Indexer struct {
	config *Config

	tokenProcessor kvblock.TokenProcessor // turns tokens to kv block keys
	kvBlockIndex   kvblock.Index          // looks up pods for block keys
	keyWalker      kvblock.KeyWalker      // kvBlockIndex's walk capability; nil without one
	tierScoring    tierScoring            // device tier weights for the prefix matcher
	cacheFormats   *kvblock.CacheFormatCatalog
	speculative    *SpeculativeIndex // hints the matcher scores as speculative entries; nil without any
	// recordHits enables the contiguous-chain hit metrics, under the same
	// option that instruments the index.
	recordHits bool
	// eventFreshness is written by the KV event pipeline and read by scoring.
	// Nil leaves the freshness attributes off the scoring span.
	eventFreshness *EventFreshness
}

// NewKVCacheIndexer creates a KVCacheIndex given a Config. Callers tokenize
// externally and use the tokens-in API (Indexer.ScoreTokens).
func NewKVCacheIndexer(ctx context.Context, config *Config, tokenProcessor kvblock.TokenProcessor) (*Indexer, error) {
	if config == nil {
		return nil, fmt.Errorf("config cannot be nil")
	}
	if tokenProcessor == nil {
		return nil, fmt.Errorf("tokenProcessor cannot be nil")
	}

	kvBlockIndex, err := kvblock.NewIndex(ctx, config.KVBlockIndexConfig)
	if err != nil {
		return nil, fmt.Errorf("failed to create RedisKVBlockIndexer: %w", err)
	}

	// Wrap index with tracing instrumentation.
	// When tracing is not configured, the tracer is a no-op implementation.
	kvBlockIndex = kvblock.NewTracedIndex(kvBlockIndex)

	// A nil index config selects kvblock's defaults, metrics off included.
	recordHits := config.KVBlockIndexConfig != nil && config.KVBlockIndexConfig.EnableMetrics
	indexer := newIndexer(tokenProcessor, kvBlockIndex, config.BackendConfigs, recordHits)
	indexer.config = config
	return indexer, nil
}

// newIndexer wires an Indexer over kvBlockIndex, keeping its walk capability
// when it has one.
func newIndexer(tokenProcessor kvblock.TokenProcessor, kvBlockIndex kvblock.Index,
	backends []*KVCacheBackendConfig, recordHits bool,
) *Indexer {
	keyWalker, _ := kvBlockIndex.(kvblock.KeyWalker)
	return &Indexer{
		tokenProcessor: tokenProcessor,
		kvBlockIndex:   kvBlockIndex,
		keyWalker:      keyWalker,
		tierScoring:    tierScoringFromBackends(backends),
		recordHits:     recordHits,
		eventFreshness: NewEventFreshness(0),
	}
}

// Run starts the indexer. Blocks until ctx is cancelled.
func (k *Indexer) Run(ctx context.Context) {
	<-ctx.Done()
}

// EventFreshness returns the tracker the KV event pipeline records applied
// batches in. The pipeline is constructed after the indexer, so it takes the
// tracker from here.
func (k *Indexer) EventFreshness() *EventFreshness {
	return k.eventFreshness
}

// KVBlockIndex returns the kvblock.Index used by the Indexer.
func (k *Indexer) KVBlockIndex() kvblock.Index {
	return k.kvBlockIndex
}

// SetCacheFormats connects event metadata before request processing starts.
func (k *Indexer) SetCacheFormats(formats *kvblock.CacheFormatCatalog) {
	k.cacheFormats = formats
}

// SetSpeculativeIndex connects the hints MatchBlockKeys scores next to the
// index, before request processing starts.
func (k *Indexer) SetSpeculativeIndex(speculative *SpeculativeIndex) {
	k.speculative = speculative
}

// CacheFormat returns the learned pod format, or the canonical plain format.
func (k *Indexer) CacheFormat(podID string) kvblock.CacheFormat {
	if format, ok := k.cacheFormats.Get(podID); ok {
		if !format.Bigram {
			format.BlockSize = k.tokenProcessor.BlockSize()
		}
		return format
	}
	return kvblock.CacheFormat{BlockSize: k.tokenProcessor.BlockSize()}
}

// ComputeBlockKeysForFormat hashes a prompt using the pod's cache format.
func (k *Indexer) ComputeBlockKeysForFormat(ctx context.Context, tokens []uint32, modelName string,
	extraFeatures []*kvblock.BlockExtraFeatures, format kvblock.CacheFormat,
) ([]kvblock.BlockHash, error) {
	if !format.Bigram {
		return k.ComputeBlockKeysFromTokens(ctx, tokens, modelName, extraFeatures)
	}
	keys, err := k.tokenProcessor.TokensToBigramKVBlockKeys(
		kvblock.EmptyBlockHash, tokens, format.BlockSize, modelName, extraFeatures)
	if err != nil {
		return nil, fmt.Errorf("blockKey conversion failed: %w", err)
	}
	return keys, nil
}

// ComputeBlockKeysFromTokens computes the KV-block keys for a pre-tokenized
// prompt. Callers tokenize and truncate externally. extraFeatures provides
// per-block multimodal data that taints the hash; nil means text-only.
func (k *Indexer) ComputeBlockKeysFromTokens(ctx context.Context, tokens []uint32, modelName string,
	extraFeatures []*kvblock.BlockExtraFeatures,
) ([]kvblock.BlockHash, error) {
	traceLogger := log.FromContext(ctx).V(logging.TRACE).WithName("kvcache.ComputeBlockKeysFromTokens")

	blockKeys, err := k.tokenProcessor.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, modelName, extraFeatures)
	if err != nil {
		traceLogger.Error(err, "blockKey conversion failed")
		return nil, fmt.Errorf("blockKey conversion failed: %w", err)
	}
	if len(blockKeys) == 0 {
		traceLogger.Info("no block keys found")
		return nil, nil
	}
	traceLogger.Info("computed block keys", "tokens", tokens, "block-keys", blockKeys)

	return blockKeys, nil
}

// ScoreTokens computes pod scores for the given tokens and model: the
// weighted prefix match (PodMatch.WeightedScore) of each pod holding the
// first block key.
//
// extraFeatures provides per-block multimodal data that taints the hash;
// nil means text-only. podIdentifiers limits scoring to the given pod addresses.
// If empty, all pods are considered.
func (k *Indexer) ScoreTokens(
	ctx context.Context,
	tokens []uint32,
	modelName string,
	podIdentifiers []string,
	extraFeatures []*kvblock.BlockExtraFeatures,
) (map[string]float64, error) {
	// Read freshness before the span opens: OTel takes links at span creation,
	// so a link to the event processing that filled the index for these pods
	// cannot be added once scoring is under way.
	freshness := k.eventFreshness.Observe(podIdentifiers)

	tracer := tracing.Tracer(TracerScope)
	ctx, span := tracer.Start(ctx, "score_tokens",
		trace.WithSpanKind(trace.SpanKindInternal),
		trace.WithLinks(freshness.Links...),
	)
	defer span.End()

	// Correlate the log lines below (block keys, pod scores) when the indexer is
	// driven directly. Reached through an EPP request the context is already
	// correlated at the entry point and this is a no-op.
	ctx = tracing.LoggerWithSpanContext(ctx, span)
	traceLogger := log.FromContext(ctx).V(logging.TRACE).WithName("kvcache.ScoreTokens")

	blockKeys, err := k.tokenProcessor.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, modelName, extraFeatures)
	if err != nil {
		return nil, fmt.Errorf("blockKey conversion failed: %w", err)
	}

	attrs := []attribute.KeyValue{
		semconv.GenAIRequestModel(modelName),
		semconv.LLMDKVCachePodCount(len(podIdentifiers)),
		semconv.LLMDKVCacheTokenCount(len(tokens)),
		semconv.LLMDKVCacheBlockKeysCount(len(blockKeys)),
	}
	// A pod that has never applied an event has no age to report, so the
	// attribute is absent rather than zero, which would read as a fresh index.
	if freshness.Known > 0 {
		attrs = append(attrs, semconv.LLMDKVCacheIndexFreshnessMaxAgeSeconds(freshness.MaxAge.Seconds()))
	}
	span.SetAttributes(attrs...)

	if len(blockKeys) == 0 {
		traceLogger.Info("no block keys found, returning empty scores")
		//nolint:nilnil // no need to return an error
		return nil, nil
	}
	traceLogger.Info("found tokens", "tokens", tokens, "block-keys", blockKeys)

	matches, err := k.MatchBlockKeys(ctx, blockKeys, sets.New(podIdentifiers...))
	if err != nil {
		span.SetStatus(codes.Error, err.Error())
		return nil, fmt.Errorf("failed to match block keys: %w", err)
	}
	traceLogger.Info("matched block keys", "block-keys", blockKeys, "matches", matches)

	podScores := make(map[string]float64, len(matches))
	for pod, m := range matches {
		podScores[pod] = m.WeightedScore
	}
	// Block-level hit telemetry: the longest contiguous prefix one candidate
	// holds, which is as far as a walk reads.
	blocksFound := maxMatchedBlocks(matches)
	span.SetAttributes(
		semconv.LLMDKVCacheBlockHitRatio(float64(blocksFound)/float64(len(blockKeys))),
		semconv.LLMDKVCacheBlocksFound(blocksFound),
	)
	// The top-scoring pod is the one whose staleness explains where the
	// request goes, and it is only known once the pods are scored.
	if top, ok := topScoringPod(podScores); ok {
		if age, known := k.eventFreshness.AgeFor(top); known {
			span.SetAttributes(semconv.LLMDKVCacheIndexFreshnessTopPodAgeSeconds(age.Seconds()))
		}
	}

	return podScores, nil
}

// topScoringPod returns the highest scoring pod, breaking a tie on the pod
// identifier so one trace does not attribute staleness to a pod that map
// iteration happened to reach first.
func topScoringPod(podScores map[string]float64) (string, bool) {
	best, bestScore := "", 0.0
	for pod, score := range podScores {
		if best == "" || score > bestScore || (score == bestScore && pod < best) {
			best, bestScore = pod, score
		}
	}
	return best, best != ""
}
