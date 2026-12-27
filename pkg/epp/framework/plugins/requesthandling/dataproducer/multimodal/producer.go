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

// Package multimodal provides a data producer for multimodal encoder-cache
// affinity. It extracts request media identifiers once, matches them against
// recent pod placements, and stores reusable match data on endpoints.
package multimodal

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"sync"
	"time"

	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	mmobs "github.com/llm-d/llm-d-router/pkg/epp/framework/common/observability/multimodal"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrmm "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/multimodal"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	k8stypes "k8s.io/apimachinery/pkg/types"
)

const (
	// ProducerType is the type name used to register the multimodal data producer.
	ProducerType = "mm-embeddings-cache-producer"

	podCleanupInterval = 2 * time.Minute

	// defaultCacheSizeInMB is 4 GiB (4096 MiB).
	defaultCacheSizeInMB = 4096

	// bytesPerImage is the assumed memory per tracked image.
	bytesPerImage = 2 * 1024 * 1024

	// experimentalDefaultEncodeProfile is the hardcoded scheduling profile that
	// selects encode-stage endpoints. In E/PD disaggregation the encode and
	// decode stages run as separate profiles; this matches the
	// disagg-profile-handler default. Hardcoded until plugins can identify
	// profile roles canonically (see https://github.com/llm-d/llm-d-router/issues/1091).
	experimentalDefaultEncodeProfile = "encode"
)

var (
	// ProducedKey is the data key emitted by this producer.
	ProducedKey = attrmm.EncoderCacheMatchInfoKey

	_ fwkrh.DataProducer          = &Producer{}
	_ fwkrh.PreRequest            = &Producer{}
	_ fwkrh.ResponseBodyProcessor = &Producer{}
	_ fwkdl.EndpointExtractor     = &Producer{}
	_ fwkdl.Registrant            = &Producer{}
	_ plugin.ConsumerPlugin       = &Producer{}
	_ plugin.StateDumper          = &Producer{}
)

// Parameters configures the multimodal encoder-cache data producer.
type Parameters struct {
	// CacheSizeInMBPerServer is the per-endpoint LRU memory budget in mebibytes (MiB).
	CacheSizeInMBPerServer int `json:"cacheSizeInMBPerServer"`
	// CacheSizeInEmbeddingsPerServer is the per-endpoint encoder-cache capacity
	// measured in encoder output embeddings, matching vLLM's encoder cache unit.
	CacheSizeInEmbeddingsPerServer int `json:"cacheSizeInEmbeddingsPerServer"`
}

// lruCapacityFromCacheSizeMB converts a MiB budget to a maximum LRU entry count.
func lruCapacityFromCacheSizeMB(mb int) int {
	if mb <= 0 {
		mb = defaultCacheSizeInMB
	}
	n := (int64(mb) * 1024 * 1024) / bytesPerImage
	if n < 1 {
		return 1
	}
	if n > int64(^uint(0)>>1) {
		return int(^uint(0) >> 1)
	}
	return int(n)
}

// Factory creates a multimodal encoder-cache data producer.
func Factory(name string, rawParameters *json.Decoder, handle plugin.Handle) (plugin.Plugin, error) {
	parameters := Parameters{}
	if rawParameters != nil {
		if err := rawParameters.Decode(&parameters); err != nil {
			return nil, fmt.Errorf("failed to parse the parameters of the '%s' plugin - %w", ProducerType, err)
		}
	}

	return New(handle.Context(), name, &parameters, handle.PodList)
}

// Producer tracks multimodal content hashes and the pods that likely hold their
// encoder-cache entries. Each pod has its own capacity and request references,
// so allocation and eviction are scoped per endpoint rather than global.
type Producer struct {
	typedName   plugin.TypedName
	dk          plugin.DataKey
	caches      map[string]*podCache
	cacheSize   int
	useItemSize bool
	pluginState *plugin.PluginState
	podList     func() []k8stypes.NamespacedName
	mutex       sync.RWMutex
}

type requestState struct {
	items []attrmm.MatchItem
}

func (s *requestState) Clone() plugin.StateData {
	if s == nil {
		return nil
	}
	return &requestState{items: attrmm.CloneMatchItems(s.items)}
}

// New creates a Producer.
func New(ctx context.Context, name string, params *Parameters, podList func() []k8stypes.NamespacedName) (*Producer, error) {
	cacheSizeMB := 0
	cacheSizeEmbeddings := 0
	if params != nil {
		cacheSizeMB = params.CacheSizeInMBPerServer
		cacheSizeEmbeddings = params.CacheSizeInEmbeddingsPerServer
	}
	if cacheSizeMB > 0 && cacheSizeEmbeddings > 0 {
		return nil, errors.New("cacheSizeInMBPerServer and cacheSizeInEmbeddingsPerServer cannot both be set")
	}
	cacheSize := cacheSizeEmbeddings
	useItemSize := cacheSizeEmbeddings > 0
	if !useItemSize {
		cacheSize = lruCapacityFromCacheSizeMB(cacheSizeMB)
	}

	registerEncoderCacheMetrics()

	p := &Producer{
		typedName:   plugin.TypedName{Type: ProducerType, Name: name},
		dk:          attrmm.EncoderCacheMatchInfoKey.WithNonEmptyProducerName(name),
		caches:      make(map[string]*podCache),
		cacheSize:   cacheSize,
		useItemSize: useItemSize,
		pluginState: plugin.NewPluginState(ctx),
		podList:     podList,
	}
	if podList != nil {
		go p.cleanupLoop(ctx)
	}
	return p, nil
}

// getOrCreatePodCache returns the encoder cache for the given pod, creating one if absent.
// Must be called with p.mutex held for write.
func (p *Producer) getOrCreatePodCache(pod string) *podCache {
	if c, ok := p.caches[pod]; ok {
		return c
	}
	c := newPodCache(p.cacheSize)
	p.caches[pod] = c
	return c
}

func (p *Producer) cleanupLoop(ctx context.Context) {
	ticker := time.NewTicker(podCleanupInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			p.removeStalePods()
		}
	}
}

// TypedName returns the plugin type/name.
func (p *Producer) TypedName() plugin.TypedName {
	return p.typedName
}

const maxDebugDumpPods = 100

// encoderCacheState is the snapshot returned by DumpState: the known pods from
// the datalayer and per-pod cached-item counts. The multimodal content hashes
// (the cache keys) are not exposed. Both lists are capped at MaxPods (PodList by
// name, Pods by item count) and a list is partial when its matching total
// exceeds MaxPods. PodList is sampled just before the per-pod view rather than
// atomically with it, so the snapshot is best-effort: the two need not be
// perfectly consistent, and a freshly tracked pod can appear in Pods but not yet
// in PodList.
type encoderCacheState struct {
	PodList        []string       `json:"podList"`
	TotalKnownPods int            `json:"totalKnownPods"`
	Pods           []podItemCount `json:"pods"`
	TotalPods      int            `json:"totalPods"`
	MaxPods        int            `json:"maxPods"`
}

type podItemCount struct {
	Pod   string `json:"pod"`
	Items int    `json:"items"`
}

// DumpState reports the known pods from the datalayer and how many encoder-cache
// items are tracked per pod, ordered by count (most first) and capped to
// maxDebugDumpPods so the payload stays bounded. Pod identities and counts are
// exposed; the content hashes (cache keys) are not.
func (p *Producer) DumpState() (json.RawMessage, error) {
	// podList() is the datalayer accessor; call it outside the cache lock, as
	// removeStalePods does.
	podList := []string{}
	var totalKnownPods int
	if p.podList != nil {
		known := p.podList()
		totalKnownPods = len(known)
		podList = make([]string, 0, len(known))
		for _, nn := range known {
			podList = append(podList, nn.String())
		}
		sort.Strings(podList)
		if len(podList) > maxDebugDumpPods {
			podList = podList[:maxDebugDumpPods]
		}
	}

	p.mutex.RLock()
	state := encoderCacheState{
		PodList:        podList,
		TotalKnownPods: totalKnownPods,
		MaxPods:        maxDebugDumpPods,
		TotalPods:      len(p.caches),
	}
	pods := make([]podItemCount, 0, len(p.caches))
	for pod, cache := range p.caches {
		pods = append(pods, podItemCount{Pod: pod, Items: cache.len()})
	}
	p.mutex.RUnlock()

	sort.SliceStable(pods, func(a, b int) bool {
		if pods[a].Items != pods[b].Items {
			return pods[a].Items > pods[b].Items
		}
		return pods[a].Pod < pods[b].Pod
	})
	if len(pods) > maxDebugDumpPods {
		pods = pods[:maxDebugDumpPods]
	}
	state.Pods = pods
	return json.Marshal(state)
}

// Produces returns the data keys this plugin produces.
func (p *Producer) Produces() map[plugin.DataKey]any {
	return map[plugin.DataKey]any{p.dk: attrmm.EncoderCacheMatchInfo{}}
}

// Consumes declares TokenizedRequest as an optional dependency. When
// token-producer is configured, the data-layer DAG orders it before this
// producer; when it is absent, no producer is auto-created and unit-weight
// fallback extraction is used.
func (p *Producer) Consumes() plugin.DataDependencies {
	return plugin.DataDependencies{
		Optional: map[plugin.DataKey]any{tokenproducer.TokenizedPromptDataKey: fwkrequest.TokenizedRequest{}},
	}
}

// PluginState returns request-scoped state shared between producer extension points.
func (p *Producer) PluginState() *plugin.PluginState {
	return p.pluginState
}

// Produce attaches multimodal encoder-cache match data to endpoints.
func (p *Producer) Produce(ctx context.Context, request *scheduling.InferenceRequest, endpoints []scheduling.Endpoint) error {
	logger := log.FromContext(ctx).V(logging.DEBUG)
	requestItems := ExtractMMItems(request)
	if len(requestItems) == 0 {
		logger.Info("No multimodal content found, skipping encoder-cache match data")
		return nil
	}

	p.recordItemLookups(requestItems)

	if request != nil && request.RequestID != "" {
		p.pluginState.Write(request.RequestID, plugin.StateKey(ProducerType), &requestState{items: requestItems})
	}
	slot := fwkdl.NewSlot[*attrmm.EncoderCacheMatchInfo](p.dk)
	for _, endpoint := range endpoints {
		metadata := endpoint.GetMetadata()
		if metadata == nil {
			continue
		}
		matchedItems := p.matchedItemsForPod(metadata.ID.String(), requestItems)
		p.recordHitRatio(len(matchedItems), len(requestItems))
		slot.Put(endpoint, attrmm.NewEncoderCacheMatchInfo(
			matchedItems,
			requestItems,
		))
	}

	return nil
}

// ExtractMMItems returns deterministic, unique multimodal encoder-cache items
// for a request. Tokenized multimodal features are preferred because they carry
// placeholder lengths; if unavailable, typed structured media blocks or generate
// feature hashes are used with unit weight.
func ExtractMMItems(request *scheduling.InferenceRequest) []attrmm.MatchItem {
	return extractMMItems(request)
}

func extractMMItems(request *scheduling.InferenceRequest) []attrmm.MatchItem {
	if request == nil || request.Body == nil {
		return nil
	}

	if request.Body.TokenizedRequest != nil {
		var features []fwkrequest.MultiModalFeature
		for _, prompt := range request.Body.TokenizedRequest.Prompts {
			features = append(features, prompt.MultiModalFeatures...)
		}
		if len(features) > 0 {
			return itemsFromTokenizedFeatures(features)
		}
	}

	if g := request.Body.Generate; g != nil && g.Features != nil && len(g.Features.MMHashes) > 0 {
		return itemsFromGenerateFeatures(g.Features.MMHashes)
	}

	if request.Body.ChatCompletions != nil {
		return itemsFromChat(request.Body.ChatCompletions)
	}

	if request.Body.Embeddings != nil {
		return itemsFromEmbeddings(request.Body.Embeddings)
	}

	return nil
}

func itemsFromGenerateFeatures(mmHashes map[string][]string) []attrmm.MatchItem {
	collector := newItemCollector()
	modalities := make([]string, 0, len(mmHashes))
	for modality := range mmHashes {
		modalities = append(modalities, modality)
	}
	sort.Strings(modalities)
	for _, modality := range modalities {
		hashes := mmHashes[modality]
		for _, hash := range hashes {
			collector.add(hash, modality, 1)
		}
	}
	return collector.items
}

func itemsFromTokenizedFeatures(features []fwkrequest.MultiModalFeature) []attrmm.MatchItem {
	collector := newItemCollector()
	for _, feature := range features {
		weight := feature.Length
		if weight < 1 {
			weight = 1
		}
		collector.add(feature.Hash, string(feature.Modality), weight)
	}
	return collector.items
}

func itemsFromChat(request *fwkrequest.ChatCompletionsRequest) []attrmm.MatchItem {
	collector := newItemCollector()
	for _, message := range request.Messages() {
		for _, block := range message.Content.Structured {
			addBlockItem(collector, block)
		}
	}
	return collector.items
}

func itemsFromEmbeddings(request *fwkrequest.EmbeddingsRequest) []attrmm.MatchItem {
	collector := newItemCollector()
	for _, conversation := range request.Messages {
		for _, message := range conversation {
			for _, block := range message.Content.Structured {
				addBlockItem(collector, block)
			}
		}
	}
	return collector.items
}

func addBlockItem(collector *itemCollector, block fwkrequest.ContentBlock) {
	switch {
	case block.ImageURL.URL != "":
		collector.add(contentHash("image_url", block.ImageURL.URL), string(reqcommon.ModalityImage), 1)
	case block.VideoURL.URL != "":
		collector.add(contentHash("video_url", block.VideoURL.URL), string(reqcommon.ModalityVideo), 1)
	case block.AudioURL.URL != "":
		collector.add(contentHash("audio_url", block.AudioURL.URL), string(reqcommon.ModalityAudio), 1)
	case block.InputAudio.Data != "":
		collector.add(contentHash("input_audio", block.InputAudio.Format, ":", block.InputAudio.Data), string(reqcommon.ModalityAudio), 1)
	}
}

// contentHash returns the hex SHA-256 of kind, a NUL byte and the concatenated
// parts. Parts go through a fixed buffer because converting inline media to
// []byte copies the whole payload.
func contentHash(kind string, parts ...string) string {
	h := sha256.New()
	_, _ = h.Write([]byte(kind + "\x00"))
	var buf [4096]byte
	for _, part := range parts {
		for len(part) > 0 {
			n := copy(buf[:], part)
			_, _ = h.Write(buf[:n])
			part = part[n:]
		}
	}
	return hex.EncodeToString(h.Sum(nil))
}

type itemCollector struct {
	items []attrmm.MatchItem
	seen  map[string]struct{}
}

func newItemCollector() *itemCollector {
	return &itemCollector{seen: make(map[string]struct{})}
}

func (c *itemCollector) add(hash, modality string, size int) {
	if hash == "" {
		return
	}
	if _, exists := c.seen[hash]; exists {
		return
	}
	c.seen[hash] = struct{}{}
	c.items = append(c.items, attrmm.MatchItem{Hash: hash, Size: size, Modality: modality})
}

func itemSlice(itemsByHash map[string]attrmm.MatchItem) []attrmm.MatchItem {
	if len(itemsByHash) == 0 {
		return nil
	}
	items := make([]attrmm.MatchItem, 0, len(itemsByHash))
	for _, item := range itemsByHash {
		items = append(items, item)
	}
	return items
}

// recordItemLookups increments the queries counter for each item and, for every
// endpoint whose cache contains the hash, increments that endpoint's hits counter.
// The modality label goes through mmobs.MetricLabel because a token-in request
// names its own modalities.
func (p *Producer) recordItemLookups(items []attrmm.MatchItem) {
	p.mutex.RLock()
	defer p.mutex.RUnlock()
	pluginType, pluginName := p.typedName.Type, p.typedName.Name
	for _, item := range items {
		modality := mmobs.MetricLabel(item.Modality)
		encoderCacheQueriesTotal.WithLabelValues(pluginType, pluginName, modality).Inc()
		for pod, podCache := range p.caches {
			if podCache.contains(item.Hash) {
				encoderCacheHitsTotal.WithLabelValues(pluginType, pluginName, pod, modality).Inc()
			}
		}
	}
}

// recordHitRatio observes the fraction of a request's multimodal items that
// matched a single endpoint's cache. A zero total is not a meaningful ratio and
// is not observed.
func (p *Producer) recordHitRatio(matchedItems, totalItems int) {
	if totalItems == 0 {
		return
	}
	ratio := float64(matchedItems) / float64(totalItems)
	encoderCacheHitRatio.WithLabelValues(p.typedName.Type, p.typedName.Name).Observe(ratio)
}

func (p *Producer) matchedItemsForPod(pod string, requestItems []attrmm.MatchItem) []attrmm.MatchItem {
	p.mutex.RLock()
	defer p.mutex.RUnlock()
	podCache, ok := p.caches[pod]
	if !ok {
		return nil
	}
	matchedItemsByHash := map[string]attrmm.MatchItem{}
	for _, item := range requestItems {
		if podCache.contains(item.Hash) {
			matchedItemsByHash[item.Hash] = item
		}
	}
	return itemSlice(matchedItemsByHash)
}

func (p *Producer) removeStalePods() {
	if p.podList == nil {
		return
	}
	podList := p.podList()
	if len(podList) == 0 {
		return
	}
	validPods := make(map[string]struct{}, len(podList))
	for _, pod := range podList {
		validPods[pod.String()] = struct{}{}
	}

	var removed []string
	p.mutex.Lock()
	for pod := range p.caches {
		if _, ok := validPods[pod]; !ok {
			delete(p.caches, pod)
			removed = append(removed, pod)
		}
	}
	p.mutex.Unlock()
	for _, pod := range removed {
		p.deletePodMetrics(pod)
	}
}

// RegisterDependencies subscribes the producer to endpoint lifecycle events so
// deleted endpoints are removed without waiting for the periodic sweep. The
// source is auto-created when the config omits it.
func (p *Producer) RegisterDependencies(r fwkdl.Registrar) error {
	return r.Register(fwkdl.PendingRegistration{
		Owner:      p.TypedName(),
		SourceType: sourcenotifications.EndpointNotificationSourceType,
		Extractor:  p,
		DefaultSource: sourcenotifications.NewEndpointDataSource(
			sourcenotifications.EndpointNotificationSourceType,
			sourcenotifications.EndpointNotificationSourceType,
		),
	})
}

// Extract removes deleted endpoints from the best-effort multimodal
// cache-affinity state.
func (p *Producer) Extract(ctx context.Context, event fwkdl.EndpointEvent) error {
	if event.Type != fwkdl.EventDelete || event.Endpoint == nil {
		return nil
	}
	metadata := event.Endpoint.GetMetadata()
	if metadata == nil || metadata.ID.Name == "" {
		return nil
	}
	p.removePod(metadata.ID.String())
	log.FromContext(ctx).V(logging.DEBUG).Info("Removed stale pod from multimodal encoder-cache state",
		"pod", metadata.ID.String())
	return nil
}

func (p *Producer) removePod(pod string) {
	p.mutex.Lock()
	delete(p.caches, pod)
	p.mutex.Unlock()
	p.deletePodMetrics(pod)
}
