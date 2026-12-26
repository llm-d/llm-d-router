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
	"strings"
	"sync"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
	"github.com/llm-d/llm-d-router/pkg/kvevents/engineadapter"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/trace"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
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
	_ fwkrh.DataProducer                = &Producer{}
	_ fwkrh.RequestAbandoned            = &Producer{}
	_ fwkrh.ResponseBodyProcessor       = &speculativeLifecycleReleaser{}
	_ fwkrh.ResponseBodyEndOfStreamOnly = &speculativeLifecycleReleaser{}
	_ plugin.StateDumper                = &Producer{}
	_ attrprefix.PrefixCachePeeker      = (*Producer)(nil)
)

// subscriberManager is the subset of kvevents.SubscriberManager the producer
// relies on, narrowed so tests can substitute a fake.
type subscriberManager interface {
	srckvevents.SubscriberLookup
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
// producer's instance name, or omit it when no other plugin produces
// PrefixCacheMatchInfo) to route requests by precise cache locality.
//
// Speculative-indexing logic lives in prerequest.go; per-pod ZMQ subscriber
// lifecycle in extractor.go.
type Producer struct {
	typedName      plugin.TypedName
	kvCacheIndexer kvCacheIndexer

	subscribersManager subscriberManager
	kvEventsConfig     *kvevents.Config
	podSelector        labels.Selector // nil matches every endpoint.

	dk             plugin.DataKey
	promptHashesDK plugin.DataKey
	// aliasSlot publishes the match info under a default key as well. Nil unless
	// EnableDefaultKeyAlias set a key.
	aliasSlot *datalayer.Slot[*attrprefix.PrefixCacheMatchInfo]
	// aliasPromptHashes publishes the prompt block hashes under
	// PromptBlockHashesDataKey as well.
	aliasPromptHashes bool

	pluginState       *plugin.PluginState
	endpointToPodIDMu sync.RWMutex
	endpointToPodID   map[types.NamespacedName]string // endpoint ID -> KV-index podIdentifier

	// speculative holds the routing-decision hints the indexer matches next
	// to the KV-block index; nil when speculativeIndexing is disabled.
	speculative                 *kvcache.SpeculativeIndex
	speculativeLifecycleRelease bool
	seedDecode                  bool

	blockSizeTokens int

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
	// encoding/json decodes array element i into the existing pointer at
	// index i, so a configured list decoded over the defaults would keep the
	// fields its entries omit from the default tier at the same position.
	indexerConfig.BackendConfigs = nil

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
	if parameters.IndexerConfig.BackendConfigs == nil {
		parameters.IndexerConfig.BackendConfigs = kvcache.DefaultKVCacheBackendConfig()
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
// consumers must match (see prefix-cache-scorer's prefixMatchInfoProducerName)
// unless EnableDefaultKeyAlias adds the key they read by default.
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
		sharedEvents.SetEventFreshness(indexer.EventFreshness())
	} else {
		if kc := config.KVEventsConfig; kc.IndexSlidingWindowGroups && kc.WindowIndexConfig == nil &&
			config.IndexerConfig.KVBlockIndexConfig != nil {
			kc.WindowIndexConfig = config.IndexerConfig.KVBlockIndexConfig.InMemoryConfig
		}

		adapter, err := engineadapter.NewAdapter(config.KVEventsConfig.EngineType)
		if err != nil {
			return nil, fmt.Errorf("failed to create KV-events engine adapter: %w", err)
		}
		pool, err := kvevents.NewPool(config.KVEventsConfig, indexer.KVBlockIndex(), tokenProcessor, adapter)
		if err != nil {
			return nil, fmt.Errorf("failed to create KV-events pool: %w", err)
		}
		indexer.SetCacheFormats(pool.CacheFormats())
		pool.SetEventFreshness(indexer.EventFreshness())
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
		promptHashesDK:              attrprefix.PromptBlockHashesDataKey.WithNonEmptyProducerName(name),
		pluginState:                 plugin.NewPluginState(ctx),
		speculative:                 speculative,
		speculativeLifecycleRelease: config.SpeculativeLifecycleRelease,
		seedDecode:                  config.SeedDecodeWhenDisaggregated,
		blockSizeTokens:             tokenProcessor.BlockSize(),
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

// Produces declares the endpoint matches and the prompt block hashes, under
// their default keys as well once EnableDefaultKeyAlias was called, and the
// request's prefix prediction.
func (p *Producer) Produces() map[plugin.DataKey]any {
	produced := map[plugin.DataKey]any{
		p.dk:             attrprefix.PrefixCacheMatchInfo{},
		p.promptHashesDK: attrprefix.PromptBlockHashes{},
		prefixmetrics.OutcomeKey(p.typedName.Name): prefixmetrics.Outcome{},
	}
	if p.aliasSlot != nil {
		produced[p.aliasSlot.DataKey()] = attrprefix.PrefixCacheMatchInfo{}
	}
	if p.aliasPromptHashes {
		produced[attrprefix.PromptBlockHashesDataKey] = attrprefix.PromptBlockHashes{}
	}
	return produced
}

// EnableDefaultKeyAlias makes the producer publish its match info under
// defaultKey as well, and its prompt block hashes under
// PromptBlockHashesDataKey. The empty key turns the match info alias off. The
// hashes alias stays: it costs one request attribute rather than one write per
// endpoint, and its readers need not read the default match info key. The
// engine calls it at startup, before the first request.
func (p *Producer) EnableDefaultKeyAlias(defaultKey plugin.DataKey) {
	if defaultKey == (plugin.DataKey{}) {
		p.aliasSlot = nil
		return
	}
	p.aliasSlot = datalayer.NewSlot[*attrprefix.PrefixCacheMatchInfo](defaultKey)
	p.aliasPromptHashes = true
}

// PeekPrefixMatch returns the contiguous leading block count in hashes cached
// on endpointID and the endpoint's block size in tokens, without updating eviction
// recency or recording hot-path lookup metrics. Returns ok=false when the
// underlying KV index backend does not support non-promoting peek (and no
// speculative hit matches).
func (p *Producer) PeekPrefixMatch(hashes []uint64, endpointID string) (matchedBlocks int, blockSize int, ok bool) {
	blockSize = p.blockSizeTokens
	if p.kvCacheIndexer == nil {
		return 0, blockSize, false
	}
	if len(hashes) == 0 || endpointID == "" {
		return 0, blockSize, true
	}
	podID := p.lookupPodID(endpointID)
	if format := p.kvCacheIndexer.CacheFormat(podID); format.BlockSize > 0 {
		blockSize = format.BlockSize
	}
	blockKeys := make([]kvblock.BlockHash, len(hashes))
	for i, h := range hashes {
		blockKeys[i] = kvblock.BlockHash(h)
	}
	matched, supported := kvblock.PeekPrefix(p.kvCacheIndexer.KVBlockIndex(), blockKeys, podID)
	specMatched := 0
	if p.speculative != nil {
		if hints := p.speculative.Match(blockKeys, sets.New(podID)); hints[podID] > 0 {
			specMatched = hints[podID]
		}
	}
	if !supported && specMatched == 0 {
		return 0, blockSize, false
	}
	if specMatched > matched {
		matched = specMatched
	}
	return matched, blockSize, true
}

func (p *Producer) recordEndpointPodID(id types.NamespacedName, podID string) {
	if id.Name == "" || podID == "" {
		return
	}
	p.endpointToPodIDMu.RLock()
	existing, ok := p.endpointToPodID[id]
	p.endpointToPodIDMu.RUnlock()
	if ok && existing == podID {
		return
	}
	p.endpointToPodIDMu.Lock()
	if p.endpointToPodID == nil {
		p.endpointToPodID = make(map[types.NamespacedName]string)
	}
	p.endpointToPodID[id] = podID
	p.endpointToPodIDMu.Unlock()
}

func (p *Producer) deleteEndpointPodID(id types.NamespacedName) {
	p.endpointToPodIDMu.Lock()
	delete(p.endpointToPodID, id)
	p.endpointToPodIDMu.Unlock()
}

func (p *Producer) lookupPodID(endpointID string) string {
	var key types.NamespacedName
	if ns, name, hasSlash := strings.Cut(endpointID, string(types.Separator)); hasSlash {
		key = types.NamespacedName{Namespace: ns, Name: name}
	} else {
		key = types.NamespacedName{Name: endpointID}
	}
	p.endpointToPodIDMu.RLock()
	podID, ok := p.endpointToPodID[key]
	p.endpointToPodIDMu.RUnlock()
	if ok {
		return podID
	}
	return endpointID
}

func (p *Producer) publishPromptBlockHashes(request *scheduling.InferenceRequest, blockSize int, keys []kvblock.BlockHash) {
	if request == nil || len(keys) == 0 {
		return
	}
	raw := make([]uint64, len(keys))
	for i, k := range keys {
		raw[i] = uint64(k)
	}
	hashes := attrprefix.PromptBlockHashes{
		ProducerName:    p.typedName.Name,
		BlockSizeTokens: blockSize,
		Hashes:          raw,
	}
	request.PutAttribute(p.promptHashesDK, hashes)
	if p.aliasPromptHashes {
		request.PutAttribute(attrprefix.PromptBlockHashesDataKey, hashes)
	}
}

// preferCacheFormat orders formats by every CacheFormat field, so two distinct
// formats never tie.
func preferCacheFormat(a, b kvblock.CacheFormat) bool {
	if a.BlockSize != b.BlockSize {
		return a.BlockSize < b.BlockSize
	}
	if a.Bigram != b.Bigram {
		return !a.Bigram && b.Bigram
	}
	if a.MaskMMTokens != b.MaskMMTokens {
		return b.MaskMMTokens
	}
	return !a.LookaheadHashed && b.LookaheadHashed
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

// internalSpanOpts is hoisted to avoid allocating a variadic option slice on
// every Produce and PreRequest call.
var internalSpanOpts = []trace.SpanStartOption{trace.WithSpanKind(trace.SpanKindInternal)}

// emptyTierMap is a read-only sentinel passed to WithCachedBlocksByTier on a
// miss so consumers observe a non-nil empty tier map without allocating per
// endpoint. WithCachedBlocksByTier stores empty tier data inline and never
// retains or mutates this map.
var emptyTierMap = map[string]int{}

// Produce hashes the request's TokenizedRequest into KV-block keys, matches
// them against the per-endpoint KV-block index and the speculative hints, and
// writes PrefixCacheMatchInfo to each candidate endpoint. No-op when the
// request carries no tokens. With speculativeIndexing enabled, the computed
// block keys are stashed for PreRequest to hint after a routing decision is
// made.
func (p *Producer) Produce(ctx context.Context,
	request *scheduling.InferenceRequest, endpoints []scheduling.Endpoint,
) error {
	ctx, span := tracing.Tracer(rhplugins.TracerScope).Start(ctx, "produce_precise_prefix_cache", internalSpanOpts...)
	defer span.End()

	if span.IsRecording() {
		span.SetAttributes(semconv.LLMDEPPProducerCandidateEndpoints(len(endpoints)))
		if request != nil {
			if request.TargetModel != "" {
				span.SetAttributes(semconv.GenAIRequestModel(request.TargetModel))
			}
			if clientRequestID := request.Headers[reqcommon.RequestIDHeaderKey]; clientRequestID != "" {
				span.SetAttributes(semconv.GenAIRequestID(clientRequestID))
			}
		}
	}

	if request == nil || request.Body == nil || request.Body.TokenizedRequest == nil ||
		len(request.Body.TokenizedRequest.Prompts) == 0 {
		if span.IsRecording() {
			span.SetAttributes(semconv.LLMDEPPProducerResult("skipped_no_tokens"))
		}
		return nil
	}

	maskMM := hasLabeledMMFeatures(request)
	// Fast path: all candidate endpoints share one CacheFormat. Split into a
	// format map only when a second distinct format is seen.
	all := make([]endpointWithPodID, 0, len(endpoints))
	firstFormat := kvblock.CacheFormat{BlockSize: p.blockSizeTokens}
	var multiGroups map[kvblock.CacheFormat][]endpointWithPodID
	for _, endpoint := range endpoints {
		if err := ctx.Err(); err != nil {
			return err
		}
		if md := endpoint.GetMetadata(); md != nil {
			podID := p.indexPodIdentifier(md)
			p.recordEndpointPodID(md.ID, podID)
			format := p.kvCacheIndexer.CacheFormat(podID)
			if !maskMM {
				format.MaskMMTokens = false
			}
			item := endpointWithPodID{endpoint: endpoint, podID: podID}
			if multiGroups != nil {
				multiGroups[format] = append(multiGroups[format], item)
				continue
			}
			if len(all) == 0 {
				firstFormat = format
			} else if format != firstFormat {
				multiGroups = make(map[kvblock.CacheFormat][]endpointWithPodID, 2)
				multiGroups[firstFormat] = all
				multiGroups[format] = []endpointWithPodID{item}
				all = nil
				continue
			}
			all = append(all, item)
		}
	}

	var keysByFormat map[kvblock.CacheFormat][][]kvblock.BlockHash
	if multiGroups == nil {
		perPromptKeys, perPromptMMContent, perPromptServable, err := computeBlockKeys(ctx, p.kvCacheIndexer, request, firstFormat)
		if err != nil {
			span.SetStatus(codes.Error, err.Error())
			return fmt.Errorf("failed to compute block keys: %w", err)
		}
		if len(perPromptKeys) == 0 {
			if span.IsRecording() {
				span.SetAttributes(semconv.LLMDEPPProducerResult("skipped_no_tokens"))
			}
			return nil
		}
		if p.speculative != nil {
			keysByFormat = map[kvblock.CacheFormat][][]kvblock.BlockHash{firstFormat: perPromptKeys}
		}
		p.publishPromptBlockHashes(request, firstFormat.BlockSize, perPromptKeys[0])
		state, totalBlocks, maxMatch, maxMMMatch, mmTracked, err := p.matchAndPublishFormat(ctx, span, request, all,
			perPromptKeys, perPromptMMContent, perPromptServable, firstFormat)
		if err != nil {
			return err
		}
		p.finishProduce(request, span, state, keysByFormat, maskMM, totalBlocks, maxMatch, maxMMMatch, mmTracked)
		return nil
	}

	if p.speculative != nil {
		keysByFormat = make(map[kvblock.CacheFormat][][]kvblock.BlockHash, len(multiGroups))
	}
	hasKeys := false
	var (
		publishFormat kvblock.CacheFormat
		publishHashes []kvblock.BlockHash
		publishCount  int
	)
	results := make([]endpointResult, 0, len(endpoints))
	for format, group := range multiGroups {
		perPromptKeys, perPromptMMContent, perPromptServable, err := computeBlockKeys(ctx, p.kvCacheIndexer, request, format)
		if err != nil {
			span.SetStatus(codes.Error, err.Error())
			return fmt.Errorf("failed to compute block keys: %w", err)
		}
		if len(perPromptKeys) == 0 {
			continue
		}
		if len(publishHashes) == 0 ||
			len(group) > publishCount ||
			(len(group) == publishCount && preferCacheFormat(format, publishFormat)) {
			publishFormat = format
			publishHashes = perPromptKeys[0]
			publishCount = len(group)
		}
		hasKeys = true
		if keysByFormat != nil {
			keysByFormat[format] = perPromptKeys
		}
		groupResults, err := p.matchEndpointBlockKeys(ctx, span, request, group,
			perPromptKeys, perPromptMMContent, perPromptServable, format)
		if err != nil {
			return err
		}
		results = append(results, groupResults...)
	}
	if len(publishHashes) > 0 {
		p.publishPromptBlockHashes(request, publishFormat.BlockSize, publishHashes)
	}
	if !hasKeys {
		if span.IsRecording() {
			span.SetAttributes(semconv.LLMDEPPProducerResult("skipped_no_tokens"))
		}
		return nil
	}
	if err := p.publishEndpointResults(ctx, results); err != nil {
		return err
	}

	state := &bestAvailableState{}
	totalBlocks, maxMatch, maxMMMatch := 0, 0, 0
	mmTracked := false
	for _, result := range results {
		p.accumulateResult(state, result.endpoint.GetMetadata().ID, result.info, len(results),
			&totalBlocks, &maxMatch, &maxMMMatch, &mmTracked)
	}
	p.finishProduce(request, span, state, keysByFormat, maskMM, totalBlocks, maxMatch, maxMMMatch, mmTracked)
	return nil
}

func (p *Producer) finishProduce(request *scheduling.InferenceRequest, span trace.Span,
	state *bestAvailableState, keysByFormat map[kvblock.CacheFormat][][]kvblock.BlockHash,
	maskMM bool, totalBlocks, maxMatch, maxMMMatch int, mmTracked bool,
) {
	p.pluginState.Write(request.RequestID, bestAvailableStateKey, state)
	if p.speculative != nil {
		p.pluginState.Write(request.RequestID, blockKeysStateKey,
			&blockKeysState{perFormatKeys: keysByFormat, maskMM: maskMM})
	}
	if span.IsRecording() {
		span.SetAttributes(
			semconv.LLMDEPPProducerTotalBlocks(totalBlocks),
			semconv.LLMDEPPProducerMaxMatchBlocks(maxMatch),
		)
		if mmTracked {
			span.SetAttributes(
				mmMatchedBlocksKey.Int(maxMMMatch),
				mmTotalBlocksKey.Int(totalMMBlocks(request, p.blockSizeTokens)),
			)
		}
	}
}

func (p *Producer) accumulateResult(state *bestAvailableState, id datalayer.ID, info *attrprefix.PrefixCacheMatchInfo,
	capacityHint int, totalBlocks, maxMatch, maxMMMatch *int, mmTracked *bool,
) {
	predicted := predictedCachedTokens(info)
	gpu := gpuCachedTokens(info)
	if predicted > 0 || gpu > 0 {
		if state.predictions == nil {
			state.predictions = make(map[datalayer.ID]endpointPrediction, capacityHint)
		}
		state.predictions[id] = endpointPrediction{predicted: predicted, gpu: gpu}
	}
	state.cachedTokens = max(state.cachedTokens, predicted)
	state.maxGPUCachedTokens = max(state.maxGPUCachedTokens, gpu)
	state.maxConfirmedTokens = max(state.maxConfirmedTokens, confirmedCachedTokens(info))
	blockSize := info.BlockSizeTokens()
	*totalBlocks = max(*totalBlocks, info.TotalBlocks()*blockSize/p.blockSizeTokens)
	*maxMatch = max(*maxMatch, info.MatchBlocks()*blockSize/p.blockSizeTokens)
	if mm := info.MM(); mm != nil {
		*mmTracked = true
		*maxMMMatch = max(*maxMMMatch, mm.MatchBlocks*blockSize/p.blockSizeTokens)
	}
}

// formatMatchAggregate holds the per-format prompt-match aggregates shared by
// the single-format publish path and matchEndpointBlockKeys.
type formatMatchAggregate struct {
	matches           map[string]kvcache.PodMatch
	mmMatches         map[string]int
	mmTokens          map[string]int
	mmTracked         bool
	totalBlocks       int
	scale             int
	reportedBlockSize int
}

func (p *Producer) matchFormatPrompts(ctx context.Context, span trace.Span,
	request *scheduling.InferenceRequest, endpoints []endpointWithPodID,
	perPromptKeys [][]kvblock.BlockHash, perPromptMMContent []*mmPromptContent,
	perPromptServable []int, format kvblock.CacheFormat,
) (formatMatchAggregate, error) {
	blockSizeTokens := format.BlockSize
	endpointSet := extractEndpointSet(endpoints)

	// A multi-prompt request scores as the sum of its prompts' matches. The
	// first prompt's result is the aggregate, so single-prompt requests copy
	// nothing. MM block indices and feature spans are prompt-relative while
	// the pod match aggregates across prompts, so each prompt's content is
	// counted against that prompt's match length and the counts summed per
	// pod.
	var agg formatMatchAggregate
	for i, blockKeys := range perPromptKeys {
		// Match only the blocks the engine can serve; the total still counts
		// every block of the prompt.
		agg.totalBlocks += len(blockKeys)
		var promptMatches map[string]kvcache.PodMatch
		if servable := blockKeys[:perPromptServable[i]]; len(servable) > 0 {
			var err error
			promptMatches, err = p.kvCacheIndexer.MatchBlockKeys(ctx, servable, endpointSet)
			if err != nil {
				span.SetStatus(codes.Error, err.Error())
				return agg, fmt.Errorf("failed to match block keys: %w", err)
			}
		}
		if mm := perPromptMMContent[i]; mm != nil {
			agg.mmTracked = true
			if agg.mmMatches == nil {
				agg.mmMatches = make(map[string]int, len(promptMatches))
				agg.mmTokens = make(map[string]int, len(promptMatches))
			}
			for pod, m := range promptMatches {
				agg.mmMatches[pod] += countMMMatchedBlocks(mm.blockIndices, m.MatchedBlocks)
				agg.mmTokens[pod] += countMMMatchedTokens(mm.features, m.MatchedBlocks, blockSizeTokens)
			}
		}
		if agg.matches == nil {
			agg.matches = promptMatches
			continue
		}
		for pod, m := range promptMatches {
			agg.matches[pod] = addPodMatch(agg.matches[pod], m)
		}
	}

	agg.scale, agg.reportedBlockSize = 1, blockSizeTokens
	if format.Bigram {
		// The denominator includes pages that cannot match without lookahead.
		agg.scale, agg.reportedBlockSize = blockSizeTokens, 1
		agg.totalBlocks = 0
		for _, prompt := range request.Body.TokenizedRequest.Prompts {
			agg.totalBlocks += len(prompt.TokenIDs) / blockSizeTokens * agg.scale
		}
	}
	return agg, nil
}

// weightedScoreRoundOff absorbs float error in the summed tier weights
// before flooring: ten cpu-tier blocks at 0.8 sum to 7.999999999999999.
// It covers at least 278,000 blocks at any one default tier weight.
const weightedScoreRoundOff = 1e-6

func populateMatchInfo(info *attrprefix.PrefixCacheMatchInfo, podKey string, agg *formatMatchAggregate) {
	match := agg.matches[podKey]
	tiers := match.BlocksByTier
	if tiers == nil {
		tiers = emptyTierMap
	} else if agg.scale != 1 {
		tiers = maps.Clone(tiers)
		for tier, count := range tiers {
			tiers[tier] = count * agg.scale
		}
	}
	// Token units preserve weighted scores and exact cached-token counts.
	matchLen := int(match.WeightedScore*float64(agg.scale) + weightedScoreRoundOff)
	info.Reset(matchLen, agg.totalBlocks, agg.reportedBlockSize).
		WithCachedBlockCount(match.MatchedBlocks * agg.scale).
		WithConfirmedCachedBlockCount(match.ConfirmedBlocks * agg.scale).
		WithCachedBlocksByTier(tiers)
	if agg.mmTracked {
		info.WithMM(attrprefix.MMMatchInfo{
			MatchBlocks: agg.mmMatches[podKey] * agg.scale,
			MatchTokens: agg.mmTokens[podKey],
		})
	}
}

func (p *Producer) matchAndPublishFormat(ctx context.Context, span trace.Span,
	request *scheduling.InferenceRequest, endpoints []endpointWithPodID,
	perPromptKeys [][]kvblock.BlockHash, perPromptMMContent []*mmPromptContent,
	perPromptServable []int, format kvblock.CacheFormat,
) (*bestAvailableState, int, int, int, bool, error) {
	agg, err := p.matchFormatPrompts(ctx, span, request, endpoints,
		perPromptKeys, perPromptMMContent, perPromptServable, format)
	if err != nil {
		return nil, 0, 0, 0, false, err
	}
	if err := ctx.Err(); err != nil {
		return nil, 0, 0, 0, false, err
	}

	state := &bestAvailableState{}
	capacityHint := min(len(agg.matches), len(endpoints))
	totalBlocks, maxMatch, maxMMMatch := 0, 0, 0
	mmTracked := false
	var scratch attrprefix.PrefixCacheMatchInfo
	slot := datalayer.NewSlot[*attrprefix.PrefixCacheMatchInfo](p.dk)
	for _, candidate := range endpoints {
		ep := candidate.endpoint
		md := ep.GetMetadata()
		if md == nil {
			continue
		}
		populateMatchInfo(&scratch, candidate.podID, &agg)
		slot.Put(ep, &scratch)
		if p.aliasSlot != nil {
			p.aliasSlot.Put(ep, &scratch)
		}
		p.accumulateResult(state, md.ID, &scratch, capacityHint,
			&totalBlocks, &maxMatch, &maxMMMatch, &mmTracked)
	}
	if v := log.FromContext(ctx).V(logging.TRACE); v.Enabled() {
		v.WithName(p.typedName.String()).Info("Produce completed", "blockKeys", agg.totalBlocks/agg.scale, "matches", agg.matches)
	}
	return state, totalBlocks, maxMatch, maxMMMatch, mmTracked, nil
}

// matchEndpointBlockKeys matches one format's prompts against its endpoints.
func (p *Producer) matchEndpointBlockKeys(ctx context.Context, span trace.Span,
	request *scheduling.InferenceRequest, endpoints []endpointWithPodID,
	perPromptKeys [][]kvblock.BlockHash, perPromptMMContent []*mmPromptContent,
	perPromptServable []int, format kvblock.CacheFormat,
) ([]endpointResult, error) {
	agg, err := p.matchFormatPrompts(ctx, span, request, endpoints,
		perPromptKeys, perPromptMMContent, perPromptServable, format)
	if err != nil {
		return nil, err
	}

	results := make([]endpointResult, 0, len(endpoints))
	for _, candidate := range endpoints {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		ep := candidate.endpoint
		if ep.GetMetadata() == nil {
			continue
		}
		info := &attrprefix.PrefixCacheMatchInfo{}
		populateMatchInfo(info, candidate.podID, &agg)
		results = append(results, endpointResult{endpoint: ep, info: info})
	}
	if v := log.FromContext(ctx).V(logging.TRACE); v.Enabled() {
		v.WithName(p.typedName.String()).Info("Produce completed", "blockKeys", agg.totalBlocks/agg.scale, "matches", agg.matches)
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
		if p.aliasSlot != nil {
			p.aliasSlot.Put(result.endpoint, result.info)
		}
	}
	return nil
}
