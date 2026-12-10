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

package preciseprefixcache

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"sort"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
	"github.com/llm-d/llm-d-router/pkg/kvevents/engineadapter"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/trace"
	"k8s.io/apimachinery/pkg/labels"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	srckvevents "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/kvevents"
	rhplugins "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixmetrics"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
)

// PluginType is the registered type name of the precise-prefix-cache-producer.
const PluginType = "precise-prefix-cache-producer"

// PluginConfig configures the precise-prefix-cache-producer.
type PluginConfig struct {
	PublishBlockKeys bool `json:"publishBlockKeys,omitempty"`
	// KVEventsSourceRef names the kv-events-source whose decoded batches this
	// producer indexes in place of its own subscriptions. kvEventsConfig is
	// rejected alongside it: the source owns the transport.
	KVEventsSourceRef    string                        `json:"kvEventsSourceRef,omitempty" pluginRef:""`
	TokenProcessorConfig *kvblock.TokenProcessorConfig `json:"tokenProcessorConfig"`
	IndexerConfig        *kvcache.Config               `json:"indexerConfig"`
	KVEventsConfig       *kvevents.Config              `json:"kvEventsConfig"`
	// SpeculativeIndexing hints the request's blocks as held by the selected
	// endpoint(s) immediately after a routing decision, so the next
	// same-prefix request matches them without waiting for engine
	// confirmation.
	SpeculativeIndexing bool `json:"speculativeIndexing"`
	// SpeculativeTTL is how long a speculative hint lives. Go duration
	// string; defaults to defaultSpeculativeTTL when empty.
	SpeculativeTTL string `json:"speculativeTTL"`
	// SpeculativeLifecycleRelease immediately releases speculative hints when a
	// request is abandoned, fails with HTTP 4xx/5xx or non-zero gRPC status, or
	// aborts before the first token, while preserving speculativeTTL on natural
	// completion and mid-decode aborts.
	SpeculativeLifecycleRelease bool `json:"speculativeLifecycleRelease,omitempty"`
	// SeedDecodeWhenDisaggregated also seeds a disaggregated request's decode
	// endpoint. Off by default: the decoder holds no KV until the P/D transfer
	// lands, so a same-prefix request inside the TTL would see a full hit there
	// and be sent decode-only.
	SeedDecodeWhenDisaggregated bool `json:"seedDecodeWhenDisaggregated,omitempty"`
}

var (
	_ fwkrh.DataProducer          = &Producer{}
	_ fwkrh.RequestAbandoned      = &Producer{}
	_ fwkrh.ResponseBodyProcessor = &speculativeLifecycleReleaser{}
	_ plugin.StateDumper          = &Producer{}
)

// subscriberManager is the subset of kvevents.SubscriberManager the producer
// relies on, narrowed so tests can substitute a fake.
type subscriberManager interface {
	EnsureSubscriber(
		ctx context.Context,
		podIdentifier, sourceEndpoint, endpoint, snapshotEndpoint, topicFilter string,
		remoteSocket bool,
	) error
	RemoveSubscriber(ctx context.Context, podIdentifier string) bool
	GetActiveSubscribers() ([]string, []string)
	Shutdown(ctx context.Context)
}

// Producer is a DataProducer plugin that maintains a KV-block prefix-cache
// index by subscribing to engine KV-events and writes per-endpoint
// PrefixCacheMatchInfo for each request. Operators pair it with the
// generic prefix-cache-scorer (set prefixMatchInfoProducerName to this
// producer's instance name) to route requests by precise cache locality.
//
// Speculative-indexing logic lives in prerequest.go; per-pod ZMQ subscriber
// lifecycle in extractor.go.
type Producer struct {
	typedName      plugin.TypedName
	kvCacheIndexer kvCacheIndexer

	subscribersManager subscriberManager
	kvEventsConfig     *kvevents.Config
	podSelector        labels.Selector // nil matches every endpoint.

	dk plugin.DataKey

	pluginState *plugin.PluginState

	// speculative holds the routing-decision hints the indexer matches next
	// to the KV-block index; nil when speculativeIndexing is disabled.
	speculative                 *kvcache.SpeculativeIndex
	speculativeLifecycleRelease bool
	seedDecode                  bool

	blockSizeTokens  int
	publishBlockKeys bool

	// Plugin-lifetime, not request-scoped: SubscriberManager binds each
	// subscriber's goroutine to the ctx passed at registration.
	subscriberCtx context.Context
	// sharedEvents is the index consumer bound to the kv-events-source named
	// by kvEventsSourceRef; nil when the producer subscribes on its own.
	sharedEvents *kvevents.Pool
}

// ConfigParser decodes the plugin parameters over their defaults. The loader
// uses it to order this producer after the plugin kvEventsSourceRef names.
func ConfigParser(rawParameters *json.Decoder, _ plugin.Handle) (any, error) {
	indexerConfig, err := kvcache.NewDefaultConfig()
	if err != nil {
		return nil, fmt.Errorf("failed to initialize indexer config: %w", err)
	}

	parameters := PluginConfig{
		IndexerConfig:  indexerConfig,
		KVEventsConfig: kvevents.DefaultConfig(),
	}
	if rawParameters == nil {
		return parameters, nil
	}

	var raw json.RawMessage
	if err := rawParameters.Decode(&raw); err != nil {
		return nil, fmt.Errorf("failed to parse %s plugin config: %w", PluginType, err)
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&parameters); err != nil {
		return nil, fmt.Errorf("failed to parse %s plugin config: %w", PluginType, err)
	}
	if parameters.IndexerConfig == nil {
		return nil, errors.New("indexerConfig is required")
	}
	if parameters.KVEventsSourceRef != "" {
		var fields struct {
			KVEventsConfig json.RawMessage `json:"kvEventsConfig"`
		}
		if err := json.Unmarshal(raw, &fields); err != nil {
			return nil, fmt.Errorf("failed to parse %s plugin config: %w", PluginType, err)
		}
		if len(fields.KVEventsConfig) > 0 {
			return nil, fmt.Errorf("kvEventsConfig and kvEventsSourceRef are mutually exclusive: %s %q owns the subscriptions",
				srckvevents.PluginType, parameters.KVEventsSourceRef)
		}
	}
	return parameters, nil
}

// PluginFactory parses the raw plugin configuration and returns a configured
// Producer. With kvEventsSourceRef the producer's index consumes the named
// source's decoded batches and opens no subscribers of its own.
func PluginFactory(name string, rawParameters *json.Decoder, handle plugin.Handle) (plugin.Plugin, error) {
	parsed, err := ConfigParser(rawParameters, handle)
	if err != nil {
		return nil, err
	}
	parameters := parsed.(PluginConfig)

	var source *srckvevents.Source
	if parameters.KVEventsSourceRef != "" {
		if source, err = plugin.PluginByType[*srckvevents.Source](handle, parameters.KVEventsSourceRef); err != nil {
			return nil, fmt.Errorf("failed to create %s plugin: kvEventsSourceRef: %w", PluginType, err)
		}
	}

	p, err := New(handle.Context(), name, parameters)
	if err != nil {
		return nil, fmt.Errorf("failed to create %s plugin: %w", PluginType, err)
	}
	if source != nil {
		if err := source.AddConsumer(p.TypedName(), p.sharedEvents); err != nil {
			return nil, fmt.Errorf("failed to create %s plugin: %w", PluginType, err)
		}
	}
	if p.speculative != nil && p.speculativeLifecycleRelease {
		return &speculativeLifecycleReleaser{Producer: p}, nil
	}
	return p, nil
}

// New constructs a precise-prefix-cache-producer. The instance name becomes
// the producer name on PrefixCacheMatchInfoDataKey, which downstream
// consumers must match (see prefix-cache-scorer's prefixMatchInfoProducerName).
// The kvcache indexer, KV-events pool, and any local ZMQ subscriber start
// in background goroutines bound to ctx. Callers that want the conditional
// ResponseBodyProcessor hook for SpeculativeLifecycleRelease should construct
// the plugin via PluginFactory.
func New(ctx context.Context, name string, config PluginConfig) (*Producer, error) {
	if config.TokenProcessorConfig == nil {
		config.TokenProcessorConfig = kvblock.DefaultTokenProcessorConfig()
	}
	if config.KVEventsConfig == nil {
		config.KVEventsConfig = kvevents.DefaultConfig()
	}

	var podSelector labels.Selector
	if kc := config.KVEventsConfig; kc.DiscoverPods && kc.PodDiscoveryConfig != nil && kc.PodDiscoveryConfig.PodLabelSelector != "" {
		sel, err := labels.Parse(kc.PodDiscoveryConfig.PodLabelSelector)
		if err != nil {
			return nil, fmt.Errorf("invalid kvEventsConfig.podDiscoveryConfig.podLabelSelector %q: %w",
				kc.PodDiscoveryConfig.PodLabelSelector, err)
		}
		podSelector = sel
	}

	tokenProcessor, err := kvblock.NewChunkedTokenDatabase(config.TokenProcessorConfig)
	if err != nil {
		return nil, fmt.Errorf("failed to create token processor: %w", err)
	}

	indexer, err := kvcache.NewKVCacheIndexer(ctx, config.IndexerConfig, tokenProcessor)
	if err != nil {
		return nil, fmt.Errorf("failed to create kvcache.Indexer: %w", err)
	}
	go indexer.Run(ctx)

	shared := config.KVEventsSourceRef != ""
	var sharedEvents *kvevents.Pool
	var subscribersManager *kvevents.SubscriberManager
	if shared {
		sharedEvents = kvevents.NewIndexConsumer(indexer.KVBlockIndex(), tokenProcessor)
		indexer.SetCacheFormats(sharedEvents.CacheFormats())
	} else {
		adapter, err := engineadapter.NewAdapter(config.KVEventsConfig.EngineType)
		if err != nil {
			return nil, fmt.Errorf("failed to create KV-events engine adapter: %w", err)
		}
		pool, err := kvevents.NewPool(config.KVEventsConfig, indexer.KVBlockIndex(), tokenProcessor, adapter)
		if err != nil {
			return nil, fmt.Errorf("failed to create KV-events pool: %w", err)
		}
		indexer.SetCacheFormats(pool.CacheFormats())
		pool.Start(ctx)

		subscribersManager = kvevents.NewSubscriberManager(pool)
		if pd := config.KVEventsConfig.PodDiscoveryConfig; pd != nil {
			//nolint:staticcheck // SA1019: reading the deprecated field to warn that it is ignored.
			if port := pd.ReplaySocketPort; port > 0 {
				log.FromContext(ctx).Info("kvEventsConfig.podDiscoveryConfig.replaySocketPort is deprecated and ignored: "+
					"without snapshotSocketPort a sequence gap or engine restart is not recovered and the pod is indexed from live events only",
					"replaySocketPort", port)
			}
		}
		if config.KVEventsConfig.ZMQEndpoint != "" {
			log.FromContext(ctx).Info("kvEventsConfig.zmqEndpoint is deprecated: the bound socket takes the pod identity from the topic; "+
				"drop zmqEndpoint and have each engine bind its own PUB socket, which the EPP subscribes to by default",
				"zmqEndpoint", config.KVEventsConfig.ZMQEndpoint,
				"allowUntrustedPublishers", config.KVEventsConfig.AllowUntrustedPublishers)
			if err := subscribersManager.EnsureSubscriber(ctx, "local-subscriber", "",
				config.KVEventsConfig.ZMQEndpoint, "", config.KVEventsConfig.TopicFilter, false); err != nil {
				return nil, fmt.Errorf("failed to create local subscriber for global socket mode: %w", err)
			}
		}
	}

	var speculative *kvcache.SpeculativeIndex
	if config.SpeculativeIndexing {
		ttl, err := parseSpeculativeTTL(config.SpeculativeTTL)
		if err != nil {
			return nil, err
		}
		speculative = kvcache.NewSpeculativeIndex(ttl)
		indexer.SetSpeculativeIndex(speculative)
		go speculative.Run(ctx)
	}

	prefixmetrics.Register()

	producer := &Producer{
		typedName:                   plugin.TypedName{Type: PluginType, Name: name},
		kvCacheIndexer:              indexer,
		sharedEvents:                sharedEvents,
		kvEventsConfig:              config.KVEventsConfig,
		podSelector:                 podSelector,
		dk:                          attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(name),
		pluginState:                 plugin.NewPluginState(ctx),
		speculative:                 speculative,
		speculativeLifecycleRelease: config.SpeculativeLifecycleRelease,
		seedDecode:                  config.SeedDecodeWhenDisaggregated,
		blockSizeTokens:             tokenProcessor.BlockSize(),
		publishBlockKeys:            config.PublishBlockKeys,
		subscriberCtx:               ctx,
	}
	if subscribersManager != nil {
		producer.subscribersManager = subscribersManager
	}
	return producer, nil
}

// TypedName returns the plugin's registered type and name.
func (p *Producer) TypedName() plugin.TypedName {
	return p.typedName
}

// maxDumpSubscribers caps the subscriber list in the debug dump. The list is
// partial when TotalSubscribers exceeds it.
const maxDumpSubscribers = 100

// precisePrefixState is the snapshot returned by DumpState. The KV-block index
// and the speculative hints are keyed by prompt-derived block hashes and are
// not enumerable, so only the count of hinted block keys is reported; the
// active subscriber pod identities are enumerated (sorted and capped) for
// debugging.
type precisePrefixState struct {
	Subscribers         []string `json:"subscribers"`
	TotalSubscribers    int      `json:"totalSubscribers"`
	MaxSubscribers      int      `json:"maxSubscribers"`
	SpeculativeIndexing bool     `json:"speculativeIndexing"`
	SpeculativeBlocks   int      `json:"speculativeBlocks"`
	BlockSizeTokens     int      `json:"blockSizeTokens"`
}

// DumpState reports the producer's bounded operational state: the active
// KV-event subscriber pod identities (sorted and capped), whether speculative
// indexing is on and how many block keys it hints, and the block size in
// tokens.
func (p *Producer) DumpState() (json.RawMessage, error) {
	subscribers := []string{}
	var totalSubscribers int
	if p.subscribersManager != nil {
		ids, _ := p.subscribersManager.GetActiveSubscribers()
		totalSubscribers = len(ids)
		subscribers = sortedCapped(ids, maxDumpSubscribers)
	}
	var speculativeBlocks int
	if p.speculative != nil {
		speculativeBlocks = p.speculative.Len()
	}
	return json.Marshal(precisePrefixState{
		Subscribers:         subscribers,
		TotalSubscribers:    totalSubscribers,
		MaxSubscribers:      maxDumpSubscribers,
		SpeculativeIndexing: p.speculative != nil,
		SpeculativeBlocks:   speculativeBlocks,
		BlockSizeTokens:     p.blockSizeTokens,
	})
}

// sortedCapped returns a sorted copy of in (never nil, so empty lists serialize
// as [] not null), truncated to limit entries.
func sortedCapped(in []string, limit int) []string {
	out := append([]string{}, in...)
	sort.Strings(out)
	if len(out) > limit {
		out = out[:limit]
	}
	return out
}

// Produces declares the PrefixCacheMatchInfoDataKey published per endpoint,
// name-bound to this producer instance.
func (p *Producer) Produces() map[plugin.DataKey]any {
	return map[plugin.DataKey]any{p.dk: attrprefix.PrefixCacheMatchInfo{}}
}

// Consumes declares the TokenizedRequest dependency from token-producer so
// the data-layer DAG orders tokenization before this producer runs, and uses
// Level-2 attribute matching to require exact engine token IDs (accepting
// exact renderers and the passthrough backend, while rejecting the estimate
// backend's byte-packed pseudo-tokens at startup).
func (p *Producer) Consumes() plugin.DataDependencies {
	return plugin.DataDependencies{
		Required: map[plugin.DataKey]any{
			tokenproducer.TokenizedPromptDataKey: plugin.ConsumedData{
				Type: fwkrequest.TokenizedRequest{},
				Matches: plugin.MatchKeyValues(map[string]string{
					tokenproducer.AttrExactTokens: tokenproducer.ExactTokensTrue,
				}),
			},
		},
	}
}

// Produce hashes the request's TokenizedRequest into KV-block keys, matches
// them against the per-endpoint KV-block index and the speculative hints, and
// writes PrefixCacheMatchInfo to each candidate endpoint. No-op when the
// request carries no tokens. With speculativeIndexing enabled, the computed
// block keys are stashed for PreRequest to hint after a routing decision is
// made.
func (p *Producer) Produce(ctx context.Context,
	request *scheduling.InferenceRequest, endpoints []scheduling.Endpoint,
) error {
	ctx, span := tracing.Tracer(rhplugins.TracerScope).Start(ctx, "produce_precise_prefix_cache",
		trace.WithSpanKind(trace.SpanKindInternal),
	)
	defer span.End()

	span.SetAttributes(semconv.LLMDEPPProducerCandidateEndpoints(len(endpoints)))
	if request != nil {
		if request.TargetModel != "" {
			span.SetAttributes(semconv.GenAIRequestModel(request.TargetModel))
		}
		if clientRequestID := request.Headers[reqcommon.RequestIDHeaderKey]; clientRequestID != "" {
			span.SetAttributes(semconv.GenAIRequestID(clientRequestID))
		}
	}

	if request == nil || request.Body == nil || request.Body.TokenizedRequest == nil ||
		len(request.Body.TokenizedRequest.Prompts) == 0 {
		span.SetAttributes(semconv.LLMDEPPProducerResult("skipped_no_tokens"))
		return nil
	}

	maskMM := hasLabeledMMFeatures(request)
	groups := make(map[kvblock.CacheFormat][]endpointWithPodID)
	for _, endpoint := range endpoints {
		if err := ctx.Err(); err != nil {
			return err
		}
		if md := endpoint.GetMetadata(); md != nil {
			podID := p.indexPodIdentifier(md)
			format := p.kvCacheIndexer.CacheFormat(podID)
			if !maskMM {
				format.MaskMMTokens = false
			}
			groups[format] = append(groups[format], endpointWithPodID{endpoint: endpoint, podID: podID})
		}
	}
	if len(groups) == 0 {
		// Compute default-format keys even when no endpoint has metadata.
		groups[kvblock.CacheFormat{BlockSize: p.blockSizeTokens}] = nil
	}
	keysByFormat := make(map[kvblock.CacheFormat][][]kvblock.BlockHash, len(groups))
	var results []endpointResult
	for format, group := range groups {
		perPromptKeys, perPromptMMContent, perPromptServable, err := computeBlockKeys(ctx, p.kvCacheIndexer, request, format)
		if err != nil {
			span.SetStatus(codes.Error, err.Error())
			return fmt.Errorf("failed to compute block keys: %w", err)
		}
		if len(perPromptKeys) == 0 {
			continue
		}
		keysByFormat[format] = perPromptKeys
		groupResults, err := p.matchEndpointBlockKeys(ctx, span, request, group,
			perPromptKeys, perPromptMMContent, perPromptServable, format)
		if err != nil {
			return err
		}
		results = append(results, groupResults...)
	}
	if len(keysByFormat) == 0 {
		span.SetAttributes(semconv.LLMDEPPProducerResult("skipped_no_tokens"))
		return nil
	}
	if err := p.publishEndpointResults(ctx, results); err != nil {
		return err
	}

	state := &bestAvailableState{
		predictedCachedTokens: make(map[datalayer.ID]int, len(results)),
		gpuCachedTokens:       make(map[datalayer.ID]int, len(results)),
	}
	totalBlocks, maxMatch, maxMMMatch := 0, 0, 0
	mmTracked := false
	for _, result := range results {
		predicted := predictedCachedTokens(result.info)
		state.predictedCachedTokens[result.endpoint.GetMetadata().ID] = predicted
		state.cachedTokens = max(state.cachedTokens, predicted)
		gpu := gpuCachedTokens(result.info)
		state.gpuCachedTokens[result.endpoint.GetMetadata().ID] = gpu
		state.maxGPUCachedTokens = max(state.maxGPUCachedTokens, gpu)
		state.maxConfirmedTokens = max(state.maxConfirmedTokens, confirmedCachedTokens(result.info))
		blockSize := result.info.BlockSizeTokens()
		totalBlocks = max(totalBlocks, result.info.TotalBlocks()*blockSize/p.blockSizeTokens)
		maxMatch = max(maxMatch, result.info.MatchBlocks()*blockSize/p.blockSizeTokens)
		if mm := result.info.MM(); mm != nil {
			mmTracked = true
			maxMMMatch = max(maxMMMatch, mm.MatchBlocks*blockSize/p.blockSizeTokens)
		}
	}
	p.pluginState.Write(request.RequestID, bestAvailableStateKey, state)
	if p.speculative != nil {
		p.pluginState.Write(request.RequestID, blockKeysStateKey,
			&blockKeysState{perFormatKeys: keysByFormat, maskMM: maskMM})
	}
	span.SetAttributes(
		semconv.LLMDEPPProducerTotalBlocks(totalBlocks),
		semconv.LLMDEPPProducerMaxMatchBlocks(maxMatch),
	)
	if mmTracked && span.IsRecording() {
		span.SetAttributes(
			mmMatchedBlocksKey.Int(maxMMMatch),
			mmTotalBlocksKey.Int(totalMMBlocks(request, p.blockSizeTokens)),
		)
	}
	return nil
}

// matchEndpointBlockKeys matches one format's prompts against its endpoints.
func (p *Producer) matchEndpointBlockKeys(ctx context.Context, span trace.Span,
	request *scheduling.InferenceRequest, endpoints []endpointWithPodID,
	perPromptKeys [][]kvblock.BlockHash, perPromptMMContent []*mmPromptContent,
	perPromptServable []int, format kvblock.CacheFormat,
) ([]endpointResult, error) {
	blockSizeTokens := format.BlockSize
	logger := log.FromContext(ctx).WithName(p.typedName.String())
	endpointSet := extractEndpointSet(endpoints)

	// A multi-prompt request scores as the sum of its prompts' matches. The
	// first prompt's result is the aggregate, so single-prompt requests copy
	// nothing. MM block indices and feature spans are prompt-relative while
	// the pod match aggregates across prompts, so each prompt's content is
	// counted against that prompt's match length and the counts summed per
	// pod.
	var matches map[string]kvcache.PodMatch
	var mmMatches map[string]int
	var mmTokens map[string]int
	mmTracked := false
	totalBlocks := 0
	for i, blockKeys := range perPromptKeys {
		// Match only the blocks the engine can serve; the total still counts
		// every block of the prompt.
		totalBlocks += len(blockKeys)
		promptMatches := map[string]kvcache.PodMatch{}
		if servable := blockKeys[:perPromptServable[i]]; len(servable) > 0 {
			var err error
			promptMatches, err = p.kvCacheIndexer.MatchBlockKeys(ctx, servable, endpointSet)
			if err != nil {
				span.SetStatus(codes.Error, err.Error())
				return nil, fmt.Errorf("failed to match block keys: %w", err)
			}
		}
		if mm := perPromptMMContent[i]; mm != nil {
			mmTracked = true
			if mmMatches == nil {
				mmMatches = map[string]int{}
				mmTokens = map[string]int{}
			}
			for pod, m := range promptMatches {
				mmMatches[pod] += countMMMatchedBlocks(mm.blockIndices, m.MatchedBlocks)
				mmTokens[pod] += countMMMatchedTokens(mm.features, m.MatchedBlocks, blockSizeTokens)
			}
		}
		if matches == nil {
			matches = promptMatches
			continue
		}
		for pod, m := range promptMatches {
			matches[pod] = addPodMatch(matches[pod], m)
		}
	}

	scale, reportedBlockSize := 1, blockSizeTokens
	if format.Bigram {
		// The denominator includes pages that cannot match without lookahead.
		scale, reportedBlockSize = blockSizeTokens, 1
		totalBlocks = 0
		for _, prompt := range request.Body.TokenizedRequest.Prompts {
			totalBlocks += len(prompt.TokenIDs) / blockSizeTokens * scale
		}
	}

	// weightedScoreRoundOff absorbs float error in the summed tier weights
	// before flooring: ten cpu-tier blocks at 0.8 sum to 7.999999999999999.
	// It covers at least 278,000 blocks at any one default tier weight.
	const weightedScoreRoundOff = 1e-6

	results := make([]endpointResult, 0, len(endpoints))
	for _, candidate := range endpoints {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		ep := candidate.endpoint
		md := ep.GetMetadata()
		if md == nil {
			continue
		}
		podKey := candidate.podID
		match := matches[podKey]
		tiers := match.BlocksByTier
		if tiers == nil {
			tiers = map[string]int{} // no match: consumers still read a map
		} else if scale != 1 {
			tiers = maps.Clone(tiers)
			for tier, count := range tiers {
				tiers[tier] = count * scale
			}
		}
		// Token units preserve weighted scores and exact cached-token counts.
		matchLen := int(match.WeightedScore*float64(scale) + weightedScoreRoundOff)
		info := attrprefix.NewPrefixCacheMatchInfo(matchLen, totalBlocks, reportedBlockSize).
			WithCachedBlockCount(match.MatchedBlocks * scale).
			WithConfirmedCachedBlockCount(match.ConfirmedBlocks * scale).
			WithCachedBlocksByTier(tiers)
		if p.publishBlockKeys {
			blocks := &attrprefix.PromptBlocks{BlockSizeTokens: blockSizeTokens}
			tp := request.Body.TokenizedRequest
			switch {
			case format.Bigram || tp.LegacyTranslated || len(tp.Prompts) != 1 ||
				len(tp.Prompts[0].MultiModalFeatures) != 0:
				blocks.Reason = "unsupported_prompt_format"
			case match.MatchedBlocks != match.ConfirmedBlocks || tiers[kvcache.GPUTier] != match.MatchedBlocks:
				blocks.Reason = "non_gpu_or_speculative_cache"
			default:
				blocks.Keys = perPromptKeys[0]
				blocks.InputTokens = len(tp.Prompts[0].TokenIDs)
				blocks.CachedGPUBlocks = match.MatchedBlocks
			}
			info.WithPromptBlocks(blocks)
		}
		if mmTracked {
			info.WithMM(attrprefix.MMMatchInfo{
				MatchBlocks: mmMatches[podKey] * scale,
				MatchTokens: mmTokens[podKey],
			})
		}
		results = append(results, endpointResult{endpoint: ep, info: info})
	}
	if v := logger.V(logging.TRACE); v.Enabled() {
		v.Info("Produce completed", "blockKeys", totalBlocks/scale, "matches", matches)
	}
	return results, nil
}

// addPodMatch sums b into a. A zero a (a pod first seen in a later prompt)
// takes b as is.
func addPodMatch(a, b kvcache.PodMatch) kvcache.PodMatch {
	if a.BlocksByTier == nil {
		return b
	}
	a.WeightedScore += b.WeightedScore
	a.MatchedBlocks += b.MatchedBlocks
	a.ConfirmedBlocks += b.ConfirmedBlocks
	for tier, count := range b.BlocksByTier {
		a.BlocksByTier[tier] += count
	}
	return a
}

type endpointWithPodID struct {
	endpoint scheduling.Endpoint
	podID    string
}

type endpointResult struct {
	endpoint scheduling.Endpoint
	info     *attrprefix.PrefixCacheMatchInfo
}

func (p *Producer) publishEndpointResults(ctx context.Context, results []endpointResult) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	slot := datalayer.NewSlot[*attrprefix.PrefixCacheMatchInfo](p.dk)
	for _, result := range results {
		slot.Put(result.endpoint, result.info)
	}
	return nil
}
