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
	"context"
	"encoding/json"
	"fmt"
	"testing"
	"time"

	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
	"github.com/llm-d/llm-d-router/pkg/kvevents/engineadapter"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/vmihailenco/msgpack/v5"
	"go.opentelemetry.io/otel/trace"
	k8stypes "k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/sglanghttp"
	prefixscorer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/prefix"
	"github.com/llm-d/llm-d-router/test/utils"
)

type fakeKVCacheIndexer struct {
	computeFromTokens func(ctx context.Context, tokens []uint32, model string, extra []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error)
	matchBlockKeys    func(ctx context.Context, keys []kvblock.BlockHash, podFilter sets.Set[string]) (map[string]kvcache.PodMatch, error)
	index             kvblock.Index
	cacheFormat       func(string) kvblock.CacheFormat
}

func (f *fakeKVCacheIndexer) ComputeBlockKeysFromTokens(ctx context.Context, tokens []uint32, model string, extra []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
	if f.computeFromTokens != nil {
		return f.computeFromTokens(ctx, tokens, model, extra)
	}
	return []kvblock.BlockHash{}, nil
}

func (f *fakeKVCacheIndexer) KVBlockIndex() kvblock.Index { return f.index }

func (f *fakeKVCacheIndexer) CacheFormat(pod string) kvblock.CacheFormat {
	if f.cacheFormat != nil {
		return f.cacheFormat(pod)
	}
	return kvblock.CacheFormat{BlockSize: testBlockSize}
}

func (f *fakeKVCacheIndexer) ComputeBlockKeysForFormat(ctx context.Context, tokens []uint32, model string,
	extra []*kvblock.BlockExtraFeatures, _ kvblock.CacheFormat,
) ([]kvblock.BlockHash, error) {
	return f.ComputeBlockKeysFromTokens(ctx, tokens, model, extra)
}

func (f *fakeKVCacheIndexer) MatchBlockKeys(ctx context.Context, keys []kvblock.BlockHash, podFilter sets.Set[string]) (map[string]kvcache.PodMatch, error) {
	if f.matchBlockKeys != nil {
		return f.matchBlockKeys(ctx, keys, podFilter)
	}
	return map[string]kvcache.PodMatch{}, nil
}

func (f *fakeKVCacheIndexer) MatchBlockKeysWithSharedCPU(context.Context, []kvblock.BlockHash, int, sets.Set[string], map[string]kvcache.SharedCPUReader) (map[string]kvcache.PodMatch, error) {
	panic("unexpected shared CPU lookup")
}

type fakeKVBlockIndex struct {
	addFn   func(ctx context.Context, prevKeys, keys []kvblock.BlockHash, entries []kvblock.PodEntry) error
	evictFn func(ctx context.Context, keyType kvblock.KeyType, keys []kvblock.BlockHash, entries []kvblock.PodEntry) error
	clearFn func(ctx context.Context, podIdentifier string) error
}

func (f *fakeKVBlockIndex) Lookup(_ context.Context, _ []kvblock.BlockHash, _ sets.Set[string]) (map[kvblock.BlockHash][]kvblock.PodEntry, error) {
	return map[kvblock.BlockHash][]kvblock.PodEntry{}, nil
}

func (f *fakeKVBlockIndex) Add(ctx context.Context, prevKeys, keys []kvblock.BlockHash, entries []kvblock.PodEntry, _ ...kvblock.EngineGeometry) error {
	if f.addFn != nil {
		return f.addFn(ctx, prevKeys, keys, entries)
	}
	return nil
}

func (f *fakeKVBlockIndex) Evict(ctx context.Context, keyType kvblock.KeyType, keys []kvblock.BlockHash, entries []kvblock.PodEntry) error {
	if f.evictFn != nil {
		return f.evictFn(ctx, keyType, keys, entries)
	}
	return nil
}

func (f *fakeKVBlockIndex) GetRequestKey(_ context.Context, _ kvblock.BlockHash) (kvblock.BlockHash, error) {
	return kvblock.EmptyBlockHash, nil
}

func (f *fakeKVBlockIndex) GetRequestKeys(_ context.Context, _ []kvblock.BlockHash) ([][]kvblock.BlockHash, error) {
	return nil, nil
}

func (f *fakeKVBlockIndex) Clear(ctx context.Context, podIdentifier string, _ ...string) error {
	if f.clearFn != nil {
		return f.clearFn(ctx, podIdentifier)
	}
	return nil
}

var testEndpoints = []scheduling.Endpoint{
	scheduling.NewEndpoint(
		&fwkdl.EndpointMetadata{
			ID:      k8stypes.NamespacedName{Name: "pod-a"},
			Address: "10.0.0.1",
			Port:    "8080",
		}, nil, nil),
	scheduling.NewEndpoint(
		&fwkdl.EndpointMetadata{
			ID:      k8stypes.NamespacedName{Name: "pod-b"},
			Address: "10.0.0.2",
			Port:    "8080",
		}, nil, nil),
}

const testBlockSize = 16

func freshEndpoints() []scheduling.Endpoint {
	return []scheduling.Endpoint{
		scheduling.NewEndpoint(
			&fwkdl.EndpointMetadata{
				ID:      k8stypes.NamespacedName{Name: "pod-a"},
				Address: "10.0.0.1",
				Port:    "8080",
			}, nil, nil),
		scheduling.NewEndpoint(
			&fwkdl.EndpointMetadata{
				ID:      k8stypes.NamespacedName{Name: "pod-b"},
				Address: "10.0.0.2",
				Port:    "8080",
			}, nil, nil),
	}
}

type cancelOnMetadataEndpoint struct {
	scheduling.Endpoint
	cancel   context.CancelFunc
	calls    int
	cancelOn int
}

func (e *cancelOnMetadataEndpoint) GetMetadata() *fwkdl.EndpointMetadata {
	e.calls++
	if e.calls == e.cancelOn {
		e.cancel()
	}
	return e.Endpoint.GetMetadata()
}

func newProducerWithIndexer(ctx context.Context, idx kvCacheIndexer) *Producer {
	return &Producer{
		typedName:       plugin.TypedName{Type: PluginType, Name: "test"},
		kvCacheIndexer:  idx,
		kvEventsConfig:  &kvevents.Config{},
		dk:              attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName("test"),
		pluginState:     plugin.NewPluginState(ctx),
		blockSizeTokens: testBlockSize,
	}
}

func TestMatchEndpointBlockKeys_ReusesPodID(t *testing.T) {
	for _, bigram := range []bool{false, true} {
		t.Run(fmt.Sprintf("bigram=%t", bigram), func(t *testing.T) {
			ctx := utils.NewTestContext(t)
			const podID = "grouped-pod:8080"
			endpoint := freshEndpoints()[0]
			idx := &fakeKVCacheIndexer{
				matchBlockKeys: func(_ context.Context, keys []kvblock.BlockHash, filter sets.Set[string]) (map[string]kvcache.PodMatch, error) {
					require.Equal(t, []kvblock.BlockHash{1, 2}, keys)
					require.Equal(t, sets.New(podID), filter)
					return map[string]kvcache.PodMatch{
						podID: {WeightedScore: 1.6, MatchedBlocks: 2, ConfirmedBlocks: 2, BlocksByTier: map[string]int{"cpu": 2}},
					}, nil
				},
			}
			p := newProducerWithIndexer(ctx, idx)
			results, err := p.matchEndpointBlockKeys(ctx, trace.SpanFromContext(ctx),
				tokenizedRequest("reuse-pod-id", 12),
				[]endpointWithPodID{{endpoint: endpoint, podID: podID}},
				[][]kvblock.BlockHash{{1, 2}}, []*mmPromptContent{nil}, []int{2},
				kvblock.CacheFormat{Bigram: bigram, BlockSize: 4})
			require.NoError(t, err)
			require.Len(t, results, 1)
			require.Same(t, endpoint, results[0].endpoint)
			info := results[0].info
			weighted, cached, total, blockSize := 1, 2, 2, 4
			if bigram {
				weighted, cached, total, blockSize = 6, 8, 12, 1
			}
			assert.Equal(t, weighted, info.MatchBlocks())
			assert.Equal(t, cached, info.CachedBlockCount())
			assert.Equal(t, cached, info.ConfirmedCachedBlockCount())
			assert.Equal(t, map[string]int{"cpu": cached}, info.CachedBlocksByTier())
			assert.Equal(t, total, info.TotalBlocks())
			assert.Equal(t, blockSize, info.BlockSizeTokens())
		})
	}
}

func TestProduce_CacheFormatLookupOncePerEndpoint(t *testing.T) {
	ctx := utils.NewTestContext(t)
	endpoints := freshEndpoints()
	lookups := map[string]int{}
	idx := &fakeKVCacheIndexer{
		cacheFormat: func(pod string) kvblock.CacheFormat {
			lookups[pod]++
			return kvblock.CacheFormat{BlockSize: testBlockSize}
		},
		computeFromTokens: func(_ context.Context, _ []uint32, _ string, _ []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
			return []kvblock.BlockHash{1}, nil
		},
		matchBlockKeys: func(_ context.Context, _ []kvblock.BlockHash, filter sets.Set[string]) (map[string]kvcache.PodMatch, error) {
			require.Equal(t, sets.New("10.0.0.1:8080", "10.0.0.2:8080"), filter)
			return map[string]kvcache.PodMatch{}, nil
		},
	}
	p := newProducerWithIndexer(ctx, idx)
	require.NoError(t, p.Produce(ctx, tokenizedRequest("catalog-lookups", testBlockSize+1), endpoints))
	assert.Equal(t, map[string]int{"10.0.0.1:8080": 1, "10.0.0.2:8080": 1}, lookups)
}

func TestProduce_EndpointsWithoutMetadata(t *testing.T) {
	for name, endpoints := range map[string][]scheduling.Endpoint{
		"empty": nil,
		"missing metadata": {
			scheduling.NewEndpoint(nil, nil, nil),
			scheduling.NewEndpoint(nil, nil, nil),
		},
	} {
		t.Run(name, func(t *testing.T) {
			ctx := utils.NewTestContext(t)
			computed, matched := false, false
			idx := &fakeKVCacheIndexer{
				cacheFormat: func(_ string) kvblock.CacheFormat {
					t.Fatal("endpoints without metadata must not look up cache formats")
					return kvblock.CacheFormat{}
				},
				computeFromTokens: func(_ context.Context, _ []uint32, _ string, _ []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
					computed = true
					return []kvblock.BlockHash{1}, nil
				},
				matchBlockKeys: func(_ context.Context, _ []kvblock.BlockHash, filter sets.Set[string]) (map[string]kvcache.PodMatch, error) {
					matched = true
					require.Empty(t, filter)
					return map[string]kvcache.PodMatch{}, nil
				},
			}
			p := newProducerWithIndexer(ctx, idx)
			require.NoError(t, p.Produce(ctx, tokenizedRequest("no-metadata", testBlockSize+1), endpoints))
			assert.True(t, computed)
			assert.True(t, matched)
			for _, endpoint := range endpoints {
				_, published := endpoint.Get(p.dk)
				assert.False(t, published)
			}
		})
	}
}

func TestProduce_BigramLookahead(t *testing.T) {
	ctx := utils.NewTestContext(t)
	processor, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{BlockSizeTokens: 2})
	require.NoError(t, err)
	config, err := kvcache.NewDefaultConfig()
	require.NoError(t, err)
	indexer, err := kvcache.NewKVCacheIndexer(ctx, config, processor)
	require.NoError(t, err)
	pool, err := kvevents.NewPool(kvevents.DefaultConfig(), indexer.KVBlockIndex(), processor, engineadapter.NewSGLangAdapter())
	require.NoError(t, err)
	indexer.SetCacheFormats(pool.CacheFormats())
	pool.Start(ctx)
	defer pool.Shutdown(ctx)
	endpoints := freshEndpoints()
	for i, lookahead := range []uint32{33, 44} {
		payload, err := msgpack.Marshal([]any{0.0, []any{[]any{"BlockStored", []uint64{uint64(100 + i)}, nil,
			[][]uint32{{11, 22}, {22, lookahead}}, 2, nil, "GPU"}}, nil})
		require.NoError(t, err)
		pool.AddTask(&kvevents.RawMessage{
			Topic: "kv@" + endpoints[i].GetMetadata().Address + ":8080@test-model", Payload: payload,
		})
	}
	require.Eventually(t, func() bool {
		_, okA := pool.CacheFormats().Get("10.0.0.1:8080")
		_, okB := pool.CacheFormats().Get("10.0.0.2:8080")
		return okA && okB
	}, time.Second, time.Millisecond)
	p := newProducerWithIndexer(ctx, indexer)
	p.blockSizeTokens = 2
	request := &scheduling.InferenceRequest{
		RequestID: "bigram-lookahead", TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{TokenizedRequest: &fwkrequest.TokenizedRequest{
			Prompts: []fwkrequest.PromptTokens{{TokenIDs: []uint32{11, 22, 44, 55}}},
		}},
	}
	require.NoError(t, p.Produce(ctx, request, endpoints))
	for i, endpoint := range endpoints {
		value, ok := endpoint.Get(p.dk)
		require.True(t, ok)
		info, ok := value.(*attrprefix.PrefixCacheMatchInfo)
		require.True(t, ok)
		require.Equal(t, 2*i, info.CachedBlockCount())
		require.Equal(t, 1, info.BlockSizeTokens())
	}
	scorer, err := prefixscorer.New(ctx, "test-scorer", p.TypedName().Name)
	require.NoError(t, err)
	scores := scorer.Score(ctx, request, endpoints)
	require.Equal(t, 0.0, scores[endpoints[0]])
	require.Equal(t, 0.5, scores[endpoints[1]])
}

func TestProduce_SGLangAndVLLMMultimodalCoexistence(t *testing.T) {
	ctx := utils.NewTestContext(t)
	const (
		blockSize          = 4
		placeholder uint32 = 151655
		sentinel62  uint64 = 1_000_000 + (0x1234_5678_9abc << 12)
	)
	processor, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{BlockSizeTokens: blockSize})
	require.NoError(t, err)
	config, err := kvcache.NewDefaultConfig()
	require.NoError(t, err)
	indexer, err := kvcache.NewKVCacheIndexer(ctx, config, processor)
	require.NoError(t, err)
	consumer := kvevents.NewIndexConsumer(indexer.KVBlockIndex(), processor)
	indexer.SetCacheFormats(consumer.CacheFormats())

	endpoints := freshEndpoints()
	sglangPod := endpoints[0].GetMetadata().Address + ":8080"
	vllmPod := endpoints[1].GetMetadata().Address + ":8080"
	scopedSalt := kvblock.ComposeSGLangMMCacheSalt("tenant-a", []string{"img-1"})

	// SGLang pod emits 62-bit pad sentinels + mm_routing_spans + scoped request_cache_salt.
	sglangPayload, err := msgpack.Marshal([]any{1.0, []any{map[string]any{
		"type":               "BlockStored",
		"block_hashes":       []uint64{100, 101},
		"token_ids":          []any{uint64(1), uint64(2), sentinel62, sentinel62, uint64(5), uint64(6), uint64(7), uint64(8)},
		"block_size":         blockSize,
		"medium":             "GPU",
		"cache_salt":         "sglang-mm-v1:aaaa",
		"request_cache_salt": scopedSalt,
		"mm_routing_spans":   []any{[]any{[]any{2, 2, "img-1"}}, nil},
	}}, nil})
	require.NoError(t, err)
	pod, model, sglangBatch, err := engineadapter.NewSGLangAdapter().ParseMessage(&kvevents.RawMessage{
		Topic: "kv@" + sglangPod + "@test-model", Payload: sglangPayload,
	})
	require.NoError(t, err)
	require.NoError(t, consumer.ProcessEvents(ctx, kvevents.EventSource{Endpoint: pod, ModelName: model}, sglangBatch))

	// vLLM pod emits real placeholder token IDs + 2-tuple extra_keys + bare salt string.
	vllmPayload, err := msgpack.Marshal([]any{1.0, []any{map[string]any{
		"type":         "BlockStored",
		"block_hashes": []uint64{200, 201},
		"token_ids":    []uint32{1, 2, placeholder, placeholder, 5, 6, 7, 8},
		"block_size":   blockSize,
		"medium":       "GPU",
		"extra_keys":   []any{[]any{[]any{"img-1", 2}, scopedSalt}, nil},
	}}, nil})
	require.NoError(t, err)
	pod, model, vllmBatch, err := engineadapter.NewVLLMAdapter().ParseMessage(&kvevents.RawMessage{
		Topic: "kv@" + vllmPod + "@test-model", Payload: vllmPayload,
	})
	require.NoError(t, err)
	require.NoError(t, consumer.ProcessEvents(ctx, kvevents.EventSource{Endpoint: pod, ModelName: model}, vllmBatch))

	p := newProducerWithIndexer(ctx, indexer)
	p.blockSizeTokens = blockSize
	// Include one trailing token past the second block boundary so both full
	// cached blocks are servable (the engine recomputes the last prompt token).
	reqTokens := []uint32{1, 2, placeholder, placeholder, 5, 6, 7, 8, 9}
	request := &scheduling.InferenceRequest{
		RequestID: "sglang-vllm-mm", TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{TokenizedRequest: &fwkrequest.TokenizedRequest{
			CacheSalt: scopedSalt,
			Prompts: []fwkrequest.PromptTokens{{
				TokenIDs: reqTokens,
				MultiModalFeatures: []fwkrequest.MultiModalFeature{
					{Modality: reqcommon.ModalityImage, Hash: "img-1", Offset: 2, Length: 2},
				},
			}},
		}},
	}
	require.NoError(t, p.Produce(ctx, request, endpoints))

	// Caller's tokens stay intact and both SGLang and vLLM pods hit all 2 blocks.
	assert.Equal(t, []uint32{1, 2, placeholder, placeholder, 5, 6, 7, 8, 9}, reqTokens)
	for _, ep := range endpoints {
		value, ok := ep.Get(p.dk)
		require.True(t, ok)
		info, ok := value.(*attrprefix.PrefixCacheMatchInfo)
		require.True(t, ok)
		assert.Equal(t, 2, info.CachedBlockCount(), "pod %s", ep.GetMetadata().Address)
	}
}

func TestProduce_TextOnlyCoalescesMaskMMTokensFormats(t *testing.T) {
	ctx := utils.NewTestContext(t)
	endpoints := freshEndpoints()
	maskedPod := endpoints[0].GetMetadata().Address + ":8080"

	computeCalls := 0
	matchCalls := 0
	fakeIdx := &fakeKVCacheIndexer{
		cacheFormat: func(pod string) kvblock.CacheFormat {
			return kvblock.CacheFormat{
				BlockSize:    testBlockSize,
				MaskMMTokens: pod == maskedPod,
			}
		},
		computeFromTokens: func(_ context.Context, _ []uint32, _ string, _ []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
			computeCalls++
			return []kvblock.BlockHash{0x11, 0x22}, nil
		},
		matchBlockKeys: func(_ context.Context, _ []kvblock.BlockHash, _ sets.Set[string]) (map[string]kvcache.PodMatch, error) {
			matchCalls++
			return map[string]kvcache.PodMatch{}, nil
		},
	}

	p := newProducerWithIndexer(ctx, fakeIdx)
	p.speculative = kvcache.NewSpeculativeIndex(time.Minute)
	req := &scheduling.InferenceRequest{
		RequestID:   "text-only-mixed-mask",
		TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{
				Prompts: []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, testBlockSize*2)}},
			},
		},
	}
	require.NoError(t, p.Produce(ctx, req, endpoints))
	assert.Equal(t, 1, computeCalls, "text-only request must hash once across masked and unmasked pods")
	assert.Equal(t, 1, matchCalls, "text-only request must walk the index once across masked and unmasked pods")

	// PreRequest must still find the coalesced keys for the MaskMMTokens=true pod.
	res := &scheduling.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*scheduling.ProfileRunResult{
			"default": {TargetEndpoints: []scheduling.Endpoint{endpoints[0]}},
		},
	}
	require.NoError(t, p.PreRequest(ctx, req, res))
	assert.Equal(t, map[string]int{maskedPod: 2}, p.speculative.Match([]kvblock.BlockHash{0x11, 0x22}, nil))
}

func TestProduce_SGLangHTTPParserFullPipelineParity(t *testing.T) {
	ctx := utils.NewTestContext(t)
	const (
		blockSize          = 16
		placeholder uint32 = 151655
		sentinel62  uint64 = 1_000_000 + (0x1234_5678_9abc << 12)
		modelName          = "qwen-vl"
	)

	processor, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{BlockSizeTokens: blockSize})
	require.NoError(t, err)
	config, err := kvcache.NewDefaultConfig()
	require.NoError(t, err)
	indexer, err := kvcache.NewKVCacheIndexer(ctx, config, processor)
	require.NoError(t, err)
	consumer := kvevents.NewIndexConsumer(indexer.KVBlockIndex(), processor)
	indexer.SetCacheFormats(consumer.CacheFormats())

	endpoints := freshEndpoints()[:1]
	podID := endpoints[0].GetMetadata().Address + ":8080"

	// Include one trailing token past block 1 so both cached blocks are servable.
	reqTokens := make([]uint32, 33)
	evTokens := make([]any, 32)
	for i := range 32 {
		reqTokens[i] = uint32(500 + i) //nolint:gosec // small fixed bound
		evTokens[i] = uint64(reqTokens[i])
	}
	reqTokens[32] = 999
	for i := 4; i < 12; i++ {
		reqTokens[i] = placeholder
		evTokens[i] = sentinel62 + uint64(i%4) //nolint:gosec // small fixed bound
	}
	scopedSalt := kvblock.ComposeSGLangMMCacheSalt("tenant-a", []string{"img-1"})

	// Ingest the SGLang BlockStored event with 62-bit pad sentinels.
	evPayload, err := msgpack.Marshal([]any{1.0, []any{map[string]any{
		"type":               "BlockStored",
		"block_hashes":       []uint64{900, 901},
		"token_ids":          evTokens,
		"block_size":         blockSize,
		"medium":             "GPU",
		"cache_salt":         "sglang-mm-v1:aaaa",
		"request_cache_salt": scopedSalt,
		"mm_routing_spans":   []any{[]any{[]any{4, 8, "img-1"}}, nil},
	}}, nil})
	require.NoError(t, err)
	pod, model, batch, err := engineadapter.NewSGLangAdapter().ParseMessage(&kvevents.RawMessage{
		Topic: "kv@" + podID + "@" + modelName, Payload: evPayload,
	})
	require.NoError(t, err)
	require.NoError(t, consumer.ProcessEvents(ctx, kvevents.EventSource{Endpoint: pod, ModelName: model}, batch))

	// Parse the /generate request through sglanghttp and materialize
	// TokenizedRequest through the tokenizer producer, then score via Produce.
	rawReq, err := json.Marshal(map[string]any{
		"model":             modelName,
		"input_ids":         reqTokens,
		"image_data":        "a.png",
		"cache_salt":        scopedSalt,
		"mm_routing_labels": []string{"img-1"},
		"mm_placeholders":   []map[string]int{{"offset": 4, "length": 8}},
	})
	require.NoError(t, err)
	parsed, err := sglanghttp.NewSGLangHTTPParser().ParseRequest(ctx, rawReq, map[string]string{":path": "/generate"})
	require.NoError(t, err)

	tpRaw, err := tokenproducer.PluginFactory("token-producer",
		plugin.StrictDecoder(json.RawMessage(`{"backend":"estimate"}`)), utils.NewTestHandle(ctx))
	require.NoError(t, err)
	tpPlugin, ok := tpRaw.(fwkrh.DataProducer)
	require.True(t, ok)
	req := &scheduling.InferenceRequest{
		RequestID:   "sglang-http-full-pipeline",
		TargetModel: modelName,
		Body:        parsed.Body,
	}
	require.NoError(t, tpPlugin.Produce(ctx, req, endpoints))

	p := newProducerWithIndexer(ctx, indexer)
	p.blockSizeTokens = blockSize
	require.NoError(t, p.Produce(ctx, req, endpoints))

	value, ok := endpoints[0].Get(p.dk)
	require.True(t, ok)
	info, ok := value.(*attrprefix.PrefixCacheMatchInfo)
	require.True(t, ok)
	assert.Equal(t, 2, info.CachedBlockCount())
}

func TestProduce_MixedCacheFormats(t *testing.T) {
	ctx := utils.NewTestContext(t)
	processor, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{BlockSizeTokens: 2})
	require.NoError(t, err)
	config, err := kvcache.NewDefaultConfig()
	require.NoError(t, err)
	indexer, err := kvcache.NewKVCacheIndexer(ctx, config, processor)
	require.NoError(t, err)
	catalog := kvblock.NewCacheFormatCatalog()
	indexer.SetCacheFormats(catalog)
	endpoints := append(freshEndpoints(), scheduling.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "plain"}, Address: "10.0.0.3", Port: "8080"}, nil, nil))
	formats := []kvblock.CacheFormat{{Bigram: true, BlockSize: 1}, {Bigram: true, BlockSize: 4}, {BlockSize: 2}}
	tokens := []uint32{11, 22, 33, 44, 55, 66, 77, 88, 99}
	for i, format := range formats {
		podID := endpoints[i].GetMetadata().Address + ":8080"
		catalog.Learn(podID, format)
		keys, err := indexer.ComputeBlockKeysForFormat(ctx, tokens, "test-model", nil, format)
		require.NoError(t, err)
		tier := "gpu"
		if i == 1 {
			tier = "cpu"
		}
		require.NoError(t, indexer.KVBlockIndex().Add(ctx, nil, keys, []kvblock.PodEntry{
			{PodIdentifier: podID, DeviceTier: tier},
		}))
	}
	p := newProducerWithIndexer(ctx, indexer)
	p.blockSizeTokens = 2
	p.speculative = kvcache.NewSpeculativeIndex(time.Minute)
	request := &scheduling.InferenceRequest{
		RequestID: "mixed-formats", TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{TokenizedRequest: &fwkrequest.TokenizedRequest{
			Prompts: []fwkrequest.PromptTokens{{TokenIDs: tokens[:8]}},
		}},
	}
	require.NoError(t, p.Produce(ctx, request, endpoints))
	// The plain endpoint holds all 4 blocks of the 8-token prompt, but the
	// last one ends on the last prompt token, which the engine recomputes. The
	// page-size-1 bigram endpoint holds 7 keys, and its engine caps the match at
	// 7 raw tokens, so 6 of them can be served.
	for i, want := range []struct{ cached, total, blockSize, weighted int }{{6, 8, 1, 6}, {4, 8, 1, 3}, {3, 4, 2, 3}} {
		value, ok := endpoints[i].Get(p.dk)
		require.True(t, ok)
		info, ok := value.(*attrprefix.PrefixCacheMatchInfo)
		require.True(t, ok)
		require.Equal(t, want.cached, info.CachedBlockCount())
		require.Equal(t, want.cached, info.ConfirmedCachedBlockCount())
		require.Equal(t, want.total, info.TotalBlocks())
		require.Equal(t, want.blockSize, info.BlockSizeTokens())
		require.Equal(t, want.weighted, info.MatchBlocks())
		if i == 1 {
			require.Equal(t, map[string]int{"cpu": 4}, info.CachedBlocksByTier())
		}
	}
	scorer, err := prefixscorer.New(ctx, "test-scorer", p.TypedName().Name)
	require.NoError(t, err)
	scores := scorer.Score(ctx, request, endpoints)
	for i, want := range []float64{6.0 / 8, 3.0 / 8, 3.0 / 4} {
		require.Equal(t, want, scores[endpoints[i]])
	}
	require.NoError(t, p.PreRequest(ctx, request, &scheduling.SchedulingResult{
		PrimaryProfileName: "decode",
		PrefillProfileName: "prefill",
		ProfileResults: map[string]*scheduling.ProfileRunResult{
			"decode":  {TargetEndpoints: []scheduling.Endpoint{endpoints[1]}},
			"prefill": {TargetEndpoints: []scheduling.Endpoint{endpoints[2]}},
		},
	}))
	// Only the prefill endpoint is hinted, with the keys of its own format.
	prefillKeys, err := indexer.ComputeBlockKeysForFormat(ctx, tokens[:8], "test-model", nil, formats[2])
	require.NoError(t, err)
	require.Equal(t, map[string]int{"10.0.0.3:8080": 4}, p.speculative.Match(prefillKeys, nil))
	require.Equal(t, 4, p.speculative.Len())
}

// vLLM caps a prefix hit at prompt_len - 1 tokens, so a prompt that ends on a
// block boundary is never served its last block from cache, even when the
// endpoint holds it. One more token makes every whole block servable.
func TestProduce_LastPromptBlockIsNotCredited(t *testing.T) {
	const blockSize = 4
	tokens := []uint32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17}
	for _, tt := range []struct {
		name                string
		promptTokens        int
		wantCached, wantAll int
	}{
		{name: "prompt ends on a block boundary", promptTokens: 16, wantCached: 3, wantAll: 4},
		{name: "prompt ends past a block boundary", promptTokens: 17, wantCached: 4, wantAll: 4},
	} {
		t.Run(tt.name, func(t *testing.T) {
			ctx := utils.NewTestContext(t)
			processor, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{BlockSizeTokens: blockSize})
			require.NoError(t, err)
			config, err := kvcache.NewDefaultConfig()
			require.NoError(t, err)
			indexer, err := kvcache.NewKVCacheIndexer(ctx, config, processor)
			require.NoError(t, err)
			endpoints := freshEndpoints()
			format := kvblock.CacheFormat{BlockSize: blockSize}
			keys, err := indexer.ComputeBlockKeysForFormat(ctx, tokens[:16], "test-model", nil, format)
			require.NoError(t, err)
			require.Len(t, keys, 4)
			require.NoError(t, indexer.KVBlockIndex().Add(ctx, nil, keys, []kvblock.PodEntry{
				{PodIdentifier: "10.0.0.1:8080", DeviceTier: "gpu"},
			}))

			p := newProducerWithIndexer(ctx, indexer)
			p.blockSizeTokens = blockSize
			request := &scheduling.InferenceRequest{
				RequestID: "last-block", TargetModel: "test-model",
				Body: &fwkrequest.InferenceRequestBody{TokenizedRequest: &fwkrequest.TokenizedRequest{
					Prompts: []fwkrequest.PromptTokens{{TokenIDs: tokens[:tt.promptTokens]}},
				}},
			}
			require.NoError(t, p.Produce(ctx, request, endpoints))

			value, ok := endpoints[0].Get(p.dk)
			require.True(t, ok)
			info, ok := value.(*attrprefix.PrefixCacheMatchInfo)
			require.True(t, ok)
			assert.Equal(t, tt.wantCached, info.CachedBlockCount())
			assert.Equal(t, tt.wantCached, info.MatchBlocks())
			assert.Equal(t, tt.wantAll, info.TotalBlocks())
		})
	}
}

// The cap applies per prompt: two prompts that both end on a block boundary
// each lose their own last block, and the matcher is only handed the rest.
func TestProduce_LastBlockIsCappedPerPrompt(t *testing.T) {
	ctx := utils.NewTestContext(t)
	const addr = "10.0.0.1:8080"

	var matched []int
	idx := &fakeKVCacheIndexer{
		computeFromTokens: func(_ context.Context, tokens []uint32, _ string, _ []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
			return make([]kvblock.BlockHash, len(tokens)/testBlockSize), nil
		},
		// Matches every key it is given, so the result shows what was passed.
		matchBlockKeys: func(_ context.Context, keys []kvblock.BlockHash, _ sets.Set[string]) (map[string]kvcache.PodMatch, error) {
			matched = append(matched, len(keys))
			return map[string]kvcache.PodMatch{
				addr: {WeightedScore: float64(len(keys)), MatchedBlocks: len(keys), BlocksByTier: map[string]int{"gpu": len(keys)}},
			}, nil
		},
	}
	p := newProducerWithIndexer(ctx, idx)
	endpoints := freshEndpoints()
	request := &scheduling.InferenceRequest{
		RequestID: "per-prompt", TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{TokenizedRequest: &fwkrequest.TokenizedRequest{
			Prompts: []fwkrequest.PromptTokens{
				{TokenIDs: make([]uint32, 4*testBlockSize)},
				{TokenIDs: make([]uint32, 2*testBlockSize)},
			},
		}},
	}

	require.NoError(t, p.Produce(ctx, request, endpoints))

	assert.Equal(t, []int{3, 1}, matched, "each prompt is matched without its own last block")
	value, ok := endpoints[0].Get(p.dk)
	require.True(t, ok)
	info, ok := value.(*attrprefix.PrefixCacheMatchInfo)
	require.True(t, ok)
	assert.Equal(t, 4, info.CachedBlockCount())
	assert.Equal(t, 6, info.TotalBlocks())
}

// A multimodal feature that sits in the last block of a prompt ending on a
// block boundary is not credited, because that block is recomputed; one in an
// earlier block still is.
func TestProduce_MMInLastBlockIsNotCredited(t *testing.T) {
	for _, tt := range []struct {
		name       string
		offset     int
		wantBlocks int
		wantTokens int
	}{
		{name: "feature in the last block", offset: 3 * testBlockSize, wantBlocks: 0, wantTokens: 0},
		{name: "feature in an earlier block", offset: testBlockSize, wantBlocks: 1, wantTokens: testBlockSize},
	} {
		t.Run(tt.name, func(t *testing.T) {
			ctx := utils.NewTestContext(t)
			const addr = "10.0.0.1:8080"
			tokens := make([]uint32, 4*testBlockSize)
			idx := &fakeKVCacheIndexer{
				computeFromTokens: func(_ context.Context, _ []uint32, _ string, _ []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
					return make([]kvblock.BlockHash, 4), nil
				},
				matchBlockKeys: func(_ context.Context, keys []kvblock.BlockHash, _ sets.Set[string]) (map[string]kvcache.PodMatch, error) {
					return map[string]kvcache.PodMatch{
						addr: {WeightedScore: float64(len(keys)), MatchedBlocks: len(keys), BlocksByTier: map[string]int{"gpu": len(keys)}},
					}, nil
				},
			}
			p := newProducerWithIndexer(ctx, idx)
			endpoints := freshEndpoints()
			request := &scheduling.InferenceRequest{
				RequestID: "mm-last-block", TargetModel: "test-model",
				Body: &fwkrequest.InferenceRequestBody{TokenizedRequest: &fwkrequest.TokenizedRequest{
					Prompts: []fwkrequest.PromptTokens{{
						TokenIDs: tokens,
						MultiModalFeatures: []fwkrequest.MultiModalFeature{
							{Modality: reqcommon.ModalityImage, Hash: "img", Offset: tt.offset, Length: testBlockSize},
						},
					}},
				}},
			}

			require.NoError(t, p.Produce(ctx, request, endpoints))

			value, ok := endpoints[0].Get(p.dk)
			require.True(t, ok)
			info, ok := value.(*attrprefix.PrefixCacheMatchInfo)
			require.True(t, ok)
			assert.Equal(t, 3, info.CachedBlockCount())
			require.NotNil(t, info.MM())
			assert.Equal(t, tt.wantBlocks, info.MM().MatchBlocks)
			assert.Equal(t, tt.wantTokens, info.MM().MatchTokens)
		})
	}
}

// Tokens present → Produce hashes and writes per-endpoint match info.
func TestProduce_UsesTokenizedRequest(t *testing.T) {
	ctx := utils.NewTestContext(t)

	tokens := []uint32{10, 20, 30, 40, 50}
	wantKey := kvblock.BlockHash(0xCAFE)

	var capturedTokens []uint32

	idx := &fakeKVCacheIndexer{
		computeFromTokens: func(_ context.Context, ts []uint32, _ string, _ []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
			capturedTokens = ts
			return []kvblock.BlockHash{wantKey}, nil
		},
		matchBlockKeys: func(_ context.Context, _ []kvblock.BlockHash, _ sets.Set[string]) (map[string]kvcache.PodMatch, error) {
			return map[string]kvcache.PodMatch{
				"10.0.0.1:8080": {WeightedScore: 1.0, MatchedBlocks: 1, BlocksByTier: map[string]int{"gpu": 1}},
			}, nil
		},
	}

	p := newProducerWithIndexer(ctx, idx)

	req := &scheduling.InferenceRequest{
		RequestID:   "req-1",
		TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: tokens}}},
		},
	}

	require.NoError(t, p.Produce(ctx, req, testEndpoints))
	require.Equal(t, tokens, capturedTokens)

	raw, ok := testEndpoints[0].Get(attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName("test"))
	require.True(t, ok)
	info, ok := raw.(*attrprefix.PrefixCacheMatchInfo)
	require.True(t, ok)
	assert.Equal(t, 1, info.MatchBlocks())
	assert.Equal(t, 1, info.TotalBlocks())
	assert.Equal(t, 16, info.BlockSizeTokens())
	assert.Nil(t, info.MM(), "text-only request must leave MM untracked")

	raw2, ok := testEndpoints[1].Get(attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName("test"))
	require.True(t, ok)
	info2 := raw2.(*attrprefix.PrefixCacheMatchInfo)
	assert.Equal(t, 0, info2.MatchBlocks())
	assert.Equal(t, 1, info2.TotalBlocks())
	assert.Nil(t, info2.MM(), "text-only request must leave MM untracked")
}

func TestProduce_CancellationPublishesNoEndpointResults(t *testing.T) {
	baseCtx := utils.NewTestContext(t)
	ctx, cancel := context.WithCancel(baseCtx)
	defer cancel()

	const key = kvblock.BlockHash(0xCAFE)
	idx := &fakeKVCacheIndexer{
		computeFromTokens: func(_ context.Context, _ []uint32, _ string, _ []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
			return []kvblock.BlockHash{key}, nil
		},
		matchBlockKeys: func(_ context.Context, _ []kvblock.BlockHash, _ sets.Set[string]) (map[string]kvcache.PodMatch, error) {
			return map[string]kvcache.PodMatch{
				"10.0.0.1:8080": {WeightedScore: 1, MatchedBlocks: 1, BlocksByTier: map[string]int{"gpu": 1}},
			}, nil
		},
	}
	p := newProducerWithIndexer(baseCtx, idx)
	endpoints := freshEndpoints()
	endpoints[1] = &cancelOnMetadataEndpoint{
		Endpoint: endpoints[1], cancel: cancel, cancelOn: 2,
	}
	req := &scheduling.InferenceRequest{
		RequestID:   "req-cancel-publish",
		TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, testBlockSize)}}},
		},
	}

	err := p.Produce(ctx, req, endpoints)
	require.ErrorIs(t, err, context.Canceled)
	for _, ep := range endpoints {
		_, published := ep.Get(p.dk)
		assert.False(t, published, "canceled production must not publish a partial result")
	}
}

// The matcher is scoped to the candidate endpoints.
func TestProduce_FiltersMatchToCandidateEndpoints(t *testing.T) {
	ctx := utils.NewTestContext(t)
	var gotFilter sets.Set[string]
	idx := &fakeKVCacheIndexer{
		computeFromTokens: func(_ context.Context, _ []uint32, _ string, _ []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
			return []kvblock.BlockHash{0xCAFE}, nil
		},
		matchBlockKeys: func(_ context.Context, _ []kvblock.BlockHash, podFilter sets.Set[string]) (map[string]kvcache.PodMatch, error) {
			gotFilter = podFilter
			return map[string]kvcache.PodMatch{}, nil
		},
	}
	p := newProducerWithIndexer(ctx, idx)
	req := &scheduling.InferenceRequest{
		RequestID:   "req-filter",
		TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, testBlockSize+1)}}},
		},
	}

	require.NoError(t, p.Produce(ctx, req, freshEndpoints()))
	assert.Equal(t, sets.New("10.0.0.1:8080", "10.0.0.2:8080"), gotFilter)
}

// A matcher error aborts production before anything is published.
func TestProduce_MatchErrorPublishesNothing(t *testing.T) {
	ctx := utils.NewTestContext(t)
	idx := &fakeKVCacheIndexer{
		computeFromTokens: func(_ context.Context, _ []uint32, _ string, _ []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
			return []kvblock.BlockHash{0xCAFE}, nil
		},
		matchBlockKeys: func(_ context.Context, _ []kvblock.BlockHash, _ sets.Set[string]) (map[string]kvcache.PodMatch, error) {
			return nil, assert.AnError
		},
	}
	p := newProducerWithIndexer(ctx, idx)
	endpoints := freshEndpoints()
	req := &scheduling.InferenceRequest{
		RequestID:   "req-match-error",
		TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, testBlockSize+1)}}},
		},
	}

	require.ErrorIs(t, p.Produce(ctx, req, endpoints), assert.AnError)
	for _, ep := range endpoints {
		_, published := ep.Get(p.dk)
		assert.False(t, published)
	}
}

// The matcher's speculative tier name is the attribute key consumers read.
func TestSpeculativeTierKeyMatchesMatcher(t *testing.T) {
	assert.Equal(t, attrprefix.SpeculativeTierKey, kvcache.SpeculativeTier)
}

// No tokens → no-op (no prompt-string fallback).
func TestProduce_NoTokens_NoOp(t *testing.T) {
	ctx := utils.NewTestContext(t)
	idx := &fakeKVCacheIndexer{
		computeFromTokens: func(_ context.Context, _ []uint32, _ string, _ []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
			t.Fatalf("ComputeBlockKeysFromTokens must not be called when no tokens")
			return nil, nil
		},
		index: &fakeKVBlockIndex{},
	}
	p := newProducerWithIndexer(ctx, idx)

	req := &scheduling.InferenceRequest{
		RequestID:   "req-2",
		TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{
			Completions: &fwkrequest.CompletionsRequest{Prompt: fwkrequest.Prompt{Raw: "no tokens here"}},
		},
	}
	require.NoError(t, p.Produce(ctx, req, testEndpoints))
}

// Empty TokenIDs → no-op.
func TestProduce_EmptyTokenizedRequest_NoOp(t *testing.T) {
	ctx := utils.NewTestContext(t)
	idx := &fakeKVCacheIndexer{
		computeFromTokens: func(_ context.Context, _ []uint32, _ string, _ []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
			t.Fatalf("ComputeBlockKeysFromTokens must not be called for empty TokenIDs")
			return nil, nil
		},
		index: &fakeKVBlockIndex{},
	}
	p := newProducerWithIndexer(ctx, idx)

	req := &scheduling.InferenceRequest{
		RequestID:   "req-3",
		TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{
			Completions:      &fwkrequest.CompletionsRequest{Prompt: fwkrequest.Prompt{Raw: "p"}},
			TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: []uint32{}}}},
		},
	}
	require.NoError(t, p.Produce(ctx, req, testEndpoints))
}

func TestProduce_MultiPromptEmptyBlockKeys_NoOp(t *testing.T) {
	ctx := utils.NewTestContext(t)
	endpoints := freshEndpoints()

	promptA := []uint32{1, 2, 3, 4, 5, 6, 7, 8}
	promptB := []uint32{9, 10, 11, 12, 13, 14, 15, 16}

	var computeCalls [][]uint32
	idx := &fakeKVCacheIndexer{
		cacheFormat: func(pod string) kvblock.CacheFormat {
			return kvblock.CacheFormat{Bigram: pod == "10.0.0.1:8080", BlockSize: testBlockSize}
		},
		computeFromTokens: func(_ context.Context, ts []uint32, _ string, _ []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
			computeCalls = append(computeCalls, append([]uint32{}, ts...))
			if len(ts) >= testBlockSize {
				return []kvblock.BlockHash{0xABCD}, nil
			}
			return nil, nil
		},
		matchBlockKeys: func(_ context.Context, _ []kvblock.BlockHash, _ sets.Set[string]) (map[string]kvcache.PodMatch, error) {
			t.Fatalf("MatchBlockKeys must not be called when no prompt produces block keys")
			return nil, assert.AnError
		},
	}

	p := newProducerWithIndexer(ctx, idx)
	req := &scheduling.InferenceRequest{
		RequestID:   "req-multi-empty",
		TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{
				Prompts: []fwkrequest.PromptTokens{{TokenIDs: promptA}, {TokenIDs: promptB}},
			},
		},
	}

	require.NoError(t, p.Produce(ctx, req, endpoints))
	require.Equal(t, [][]uint32{promptA, promptB, promptA, promptB}, computeCalls)
	for _, endpoint := range endpoints {
		_, published := endpoint.Get(p.dk)
		require.False(t, published)
	}
}

func TestProduce_MultiPromptSkipsEmptyPromptKeys(t *testing.T) {
	ctx := utils.NewTestContext(t)
	endpoints := freshEndpoints()

	shortPrompt := []uint32{1, 2, 3, 4, 5, 6, 7, 8}
	fullPrompt := []uint32{20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36}
	wantKey := kvblock.BlockHash(0xCAFE)

	var computeCalls [][]uint32
	var matchCalls [][]kvblock.BlockHash
	idx := &fakeKVCacheIndexer{
		computeFromTokens: func(_ context.Context, ts []uint32, _ string, _ []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
			computeCalls = append(computeCalls, append([]uint32{}, ts...))
			switch {
			case len(ts) == len(shortPrompt):
				return nil, nil
			case len(ts) == len(fullPrompt):
				return []kvblock.BlockHash{wantKey}, nil
			default:
				t.Fatalf("unexpected flat token lookup with %d tokens", len(ts))
				return nil, nil
			}
		},
		matchBlockKeys: func(_ context.Context, keys []kvblock.BlockHash, _ sets.Set[string]) (map[string]kvcache.PodMatch, error) {
			require.NotEmpty(t, keys)
			matchCalls = append(matchCalls, append([]kvblock.BlockHash{}, keys...))
			return map[string]kvcache.PodMatch{
				"10.0.0.1:8080": {WeightedScore: 1.0, MatchedBlocks: 1, BlocksByTier: map[string]int{"gpu": 1}},
			}, nil
		},
	}

	p := newProducerWithIndexer(ctx, idx)
	req := &scheduling.InferenceRequest{
		RequestID:   "req-multi-mixed",
		TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{
				Prompts: []fwkrequest.PromptTokens{{TokenIDs: shortPrompt}, {TokenIDs: fullPrompt}},
			},
		},
	}

	require.NoError(t, p.Produce(ctx, req, endpoints))
	require.Equal(t, [][]uint32{shortPrompt, fullPrompt}, computeCalls)
	require.Equal(t, [][]kvblock.BlockHash{{wantKey}}, matchCalls)

	raw, ok := endpoints[0].Get(attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName("test"))
	require.True(t, ok)
	info, ok := raw.(*attrprefix.PrefixCacheMatchInfo)
	require.True(t, ok)
	assert.Equal(t, 1, info.MatchBlocks())
	assert.Equal(t, 1, info.TotalBlocks())

	raw, ok = endpoints[1].Get(attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName("test"))
	require.True(t, ok)
	info, ok = raw.(*attrprefix.PrefixCacheMatchInfo)
	require.True(t, ok)
	assert.Equal(t, 0, info.MatchBlocks())
	assert.Equal(t, 1, info.TotalBlocks())
}

// Per-tier contiguous counts are attached per endpoint and summed across
// prompts; endpoints without tier data get a non-nil empty map.
func TestProduce_WritesCachedBlocksByTier(t *testing.T) {
	ctx := utils.NewTestContext(t)
	endpoints := freshEndpoints()

	promptA := []uint32{1, 2, 3, 4, 5, 6, 7, 8}
	promptB := []uint32{20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36}
	keysA := []kvblock.BlockHash{0xA1, 0xA2}
	keysB := []kvblock.BlockHash{0xB1}

	const addr = "10.0.0.1:8080"

	idx := &fakeKVCacheIndexer{
		computeFromTokens: func(_ context.Context, ts []uint32, _ string, _ []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
			if len(ts) == len(promptA) {
				return keysA, nil
			}
			return keysB, nil
		},
		matchBlockKeys: func(_ context.Context, keys []kvblock.BlockHash, _ sets.Set[string]) (map[string]kvcache.PodMatch, error) {
			if keys[0] == keysA[0] {
				// Prompt A: block 0 confirmed on gpu+cpu, block 1 speculative only.
				return map[string]kvcache.PodMatch{
					addr: {WeightedScore: 2, MatchedBlocks: 2, ConfirmedBlocks: 1, BlocksByTier: map[string]int{"gpu": 1, "cpu": 1}},
				}, nil
			}
			// Prompt B: single block confirmed on gpu+cpu.
			return map[string]kvcache.PodMatch{
				addr: {WeightedScore: 1, MatchedBlocks: 1, ConfirmedBlocks: 1, BlocksByTier: map[string]int{"gpu": 1, "cpu": 1}},
			}, nil
		},
	}

	p := newProducerWithIndexer(ctx, idx)
	req := &scheduling.InferenceRequest{
		RequestID:   "req-by-tier",
		TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{
				Prompts: []fwkrequest.PromptTokens{
					{TokenIDs: promptA},
					{TokenIDs: promptB},
				},
			},
		},
	}

	require.NoError(t, p.Produce(ctx, req, endpoints))

	raw, ok := endpoints[0].Get(attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName("test"))
	require.True(t, ok)
	info, ok := raw.(*attrprefix.PrefixCacheMatchInfo)
	require.True(t, ok)
	assert.Equal(t, 3, info.MatchBlocks())
	assert.Equal(t, 3, info.CachedBlockCount())
	assert.Equal(t, 2, info.ConfirmedCachedBlockCount())
	// Each confirmed tier covers one block from each prompt.
	assert.Equal(t, map[string]int{"gpu": 2, "cpu": 2}, info.CachedBlocksByTier())

	raw, ok = endpoints[1].Get(attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName("test"))
	require.True(t, ok)
	info, ok = raw.(*attrprefix.PrefixCacheMatchInfo)
	require.True(t, ok)
	assert.Equal(t, 0, info.CachedBlockCount())
	assert.Equal(t, 0, info.ConfirmedCachedBlockCount())
	assert.NotNil(t, info.CachedBlocksByTier())
	assert.Empty(t, info.CachedBlocksByTier())
}

func TestProduce_MatchBlocksToleratesWeightedScoreRoundOff(t *testing.T) {
	sum := func(weight float64, blocks int) float64 {
		s := 0.0
		for range blocks {
			s += weight
		}
		return s
	}
	tests := []struct {
		name  string
		score float64
		want  int
	}{
		{name: "ten cpu blocks", score: sum(0.8, 10), want: 8},
		{name: "long prompt of cpu blocks", score: sum(0.8, 13425), want: 10740},
		{name: "fractional score floors", score: 2.4, want: 2},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := utils.NewTestContext(t)
			endpoints := freshEndpoints()

			idx := &fakeKVCacheIndexer{
				computeFromTokens: func(context.Context, []uint32, string, []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
					return []kvblock.BlockHash{0xA1}, nil
				},
				matchBlockKeys: func(context.Context, []kvblock.BlockHash, sets.Set[string]) (map[string]kvcache.PodMatch, error) {
					return map[string]kvcache.PodMatch{
						"10.0.0.1:8080": {WeightedScore: tt.score, BlocksByTier: map[string]int{"cpu": 1}},
					}, nil
				},
			}

			p := newProducerWithIndexer(ctx, idx)
			req := &scheduling.InferenceRequest{
				RequestID:   "req-round-off",
				TargetModel: "test-model",
				Body: &fwkrequest.InferenceRequestBody{
					TokenizedRequest: &fwkrequest.TokenizedRequest{
						Prompts: []fwkrequest.PromptTokens{{TokenIDs: []uint32{1, 2, 3, 4}}},
					},
				},
			}

			require.NoError(t, p.Produce(ctx, req, endpoints))

			raw, ok := endpoints[0].Get(attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName("test"))
			require.True(t, ok)
			info, ok := raw.(*attrprefix.PrefixCacheMatchInfo)
			require.True(t, ok)
			assert.Equal(t, tt.want, info.MatchBlocks())
		})
	}
}

// MM match uses cachedBlocks (literal), not matchLen (tier-weighted score).
func TestProduce_MMMatchUsesCachedBlocksNotWeightedScore(t *testing.T) {
	ctx := utils.NewTestContext(t)

	tokens := make([]uint32, 4*testBlockSize)
	for i := range tokens {
		tokens[i] = uint32(i)
	}
	keys := []kvblock.BlockHash{0xAA, 0xBB, 0xCC, 0xDD}
	const addr = "10.0.0.1:8080"

	idx := &fakeKVCacheIndexer{
		computeFromTokens: func(_ context.Context, _ []uint32, _ string, _ []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
			return keys, nil
		},
		// Weighted score 3.2 gives matchLen=3, while all 4 blocks are cached.
		matchBlockKeys: func(_ context.Context, _ []kvblock.BlockHash, _ sets.Set[string]) (map[string]kvcache.PodMatch, error) {
			return map[string]kvcache.PodMatch{
				addr: {WeightedScore: 3.2, MatchedBlocks: 4, BlocksByTier: map[string]int{"cpu": 4}},
			}, nil
		},
	}

	p := newProducerWithIndexer(ctx, idx)
	endpoints := freshEndpoints()

	// MM at block index 3: caught by cachedBlocks=4, missed by matchLen=3.
	req := &scheduling.InferenceRequest{
		RequestID:   "req-mm-weighted",
		TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{
				Prompts: []fwkrequest.PromptTokens{{
					TokenIDs: tokens,
					MultiModalFeatures: []fwkrequest.MultiModalFeature{
						{Modality: reqcommon.ModalityImage, Hash: "img", Offset: 48, Length: 16},
					},
				}},
			},
		},
	}

	require.NoError(t, p.Produce(ctx, req, endpoints))

	raw, ok := endpoints[0].Get(attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName("test"))
	require.True(t, ok)
	info, ok := raw.(*attrprefix.PrefixCacheMatchInfo)
	require.True(t, ok)

	assert.Equal(t, 3, info.MatchBlocks())
	assert.Equal(t, 4, info.CachedBlockCount())
	require.NotNil(t, info.MM())
	assert.Equal(t, 1, info.MM().MatchBlocks, "must use cachedBlocks, not matchLen")
	assert.Equal(t, 16, info.MM().MatchTokens, "the feature sits inside the 4-block matched prefix")
}

// The MM token count is per feature: with two images and only the first
// matched, the matched MM blocks cover blocks holding text at the first
// image's edges, and only the image's own tokens count. Block-granular
// counting would report 2 blocks (32 tokens) against a 40-token MM total.
func TestProduce_MMMatchTokensCountPerFeature(t *testing.T) {
	ctx := utils.NewTestContext(t)

	tokens := make([]uint32, 4*testBlockSize)
	for i := range tokens {
		tokens[i] = uint32(i)
	}
	keys := []kvblock.BlockHash{0xAA, 0xBB, 0xCC, 0xDD}
	const addr = "10.0.0.1:8080"

	idx := &fakeKVCacheIndexer{
		computeFromTokens: func(_ context.Context, _ []uint32, _ string, _ []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
			return keys, nil
		},
		matchBlockKeys: func(_ context.Context, _ []kvblock.BlockHash, _ sets.Set[string]) (map[string]kvcache.PodMatch, error) {
			return map[string]kvcache.PodMatch{
				addr: {WeightedScore: 2, MatchedBlocks: 2, BlocksByTier: map[string]int{"gpu": 2}},
			}, nil
		},
	}

	p := newProducerWithIndexer(ctx, idx)
	endpoints := freshEndpoints()

	// Image A spans tokens [2,22) (blocks 0-1), image B spans [32,52)
	// (blocks 2-3). The 2-block matched prefix covers image A fully and
	// reaches image B's start.
	req := &scheduling.InferenceRequest{
		RequestID:   "req-mm-tokens",
		TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{
				Prompts: []fwkrequest.PromptTokens{{
					TokenIDs: tokens,
					MultiModalFeatures: []fwkrequest.MultiModalFeature{
						{Modality: reqcommon.ModalityImage, Hash: "img-a", Offset: 2, Length: 20},
						{Modality: reqcommon.ModalityImage, Hash: "img-b", Offset: 32, Length: 20},
					},
				}},
			},
		},
	}

	require.NoError(t, p.Produce(ctx, req, endpoints))

	raw, ok := endpoints[0].Get(attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName("test"))
	require.True(t, ok)
	info, ok := raw.(*attrprefix.PrefixCacheMatchInfo)
	require.True(t, ok)

	require.NotNil(t, info.MM())
	assert.Equal(t, 2, info.MM().MatchBlocks)
	assert.Equal(t, 20, info.MM().MatchTokens, "image A's 20 tokens count, image B starts at the match edge and counts none")
}

// MM matched blocks are attributed per prompt against that prompt's own
// matched-block count, then summed across prompts. A text-only prompt
// contributes to the aggregate match but not the MM sum; endpoints without a
// match still get MM tracking with a zero count.
func TestProduce_MultiPromptMMAttributionSumsPerPrompt(t *testing.T) {
	ctx := utils.NewTestContext(t)
	endpoints := freshEndpoints()

	promptA := make([]uint32, 4*testBlockSize)
	promptB := make([]uint32, 4*testBlockSize)
	promptC := make([]uint32, 2*testBlockSize)
	for i := range promptA {
		promptA[i] = uint32(i)
	}
	for i := range promptB {
		promptB[i] = uint32(100 + i)
	}
	for i := range promptC {
		promptC[i] = uint32(200 + i)
	}
	keysA := []kvblock.BlockHash{0xA1, 0xA2, 0xA3, 0xA4}
	keysB := []kvblock.BlockHash{0xB1, 0xB2, 0xB3, 0xB4}
	keysC := []kvblock.BlockHash{0xC1, 0xC2}
	const addr = "10.0.0.1:8080"

	// Keyed off the per-prompt MM hash in the extra features: prompt order
	// does not matter, and each prompt's features must reach the block-hash
	// input.
	idx := &fakeKVCacheIndexer{
		computeFromTokens: func(_ context.Context, _ []uint32, _ string, extra []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
			for _, f := range extra {
				if f == nil {
					continue
				}
				for _, h := range f.MMHashes {
					switch h.Hash {
					case "img-a":
						return keysA, nil
					case "img-b":
						return keysB, nil
					}
				}
			}
			return keysC, nil
		},
		matchBlockKeys: func(_ context.Context, keys []kvblock.BlockHash, _ sets.Set[string]) (map[string]kvcache.PodMatch, error) {
			switch keys[0] {
			case keysA[0]:
				// Prompt A: 2 of 4 blocks matched, so its MM block 0 is a hit.
				return map[string]kvcache.PodMatch{
					addr: {WeightedScore: 2, MatchedBlocks: 2, BlocksByTier: map[string]int{"gpu": 2}},
				}, nil
			case keysB[0]:
				// Prompt B: 1 of 4 blocks matched, so its MM block 2 is a miss.
				return map[string]kvcache.PodMatch{
					addr: {WeightedScore: 1, MatchedBlocks: 1, BlocksByTier: map[string]int{"gpu": 1}},
				}, nil
			default:
				// Prompt C: text-only, both of its blocks matched.
				return map[string]kvcache.PodMatch{
					addr: {WeightedScore: 2, MatchedBlocks: 2, BlocksByTier: map[string]int{"gpu": 2}},
				}, nil
			}
		},
	}

	p := newProducerWithIndexer(ctx, idx)
	req := &scheduling.InferenceRequest{
		RequestID:   "req-mm-multi",
		TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{
				Prompts: []fwkrequest.PromptTokens{
					{TokenIDs: promptA, MultiModalFeatures: []fwkrequest.MultiModalFeature{{Modality: reqcommon.ModalityImage, Hash: "img-a", Offset: 0, Length: 16}}},
					{TokenIDs: promptB, MultiModalFeatures: []fwkrequest.MultiModalFeature{{Modality: reqcommon.ModalityImage, Hash: "img-b", Offset: 32, Length: 16}}},
					{TokenIDs: promptC},
				},
			},
		},
	}

	require.NoError(t, p.Produce(ctx, req, endpoints))

	raw, ok := endpoints[0].Get(attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName("test"))
	require.True(t, ok)
	info, ok := raw.(*attrprefix.PrefixCacheMatchInfo)
	require.True(t, ok)

	assert.Equal(t, 5, info.MatchBlocks())
	assert.Equal(t, 5, info.CachedBlockCount())
	assert.Equal(t, 10, info.TotalBlocks())
	require.NotNil(t, info.MM(), "a request with MM content on a subset of prompts must be tracked")
	assert.Equal(t, 1, info.MM().MatchBlocks, "prompt A's MM block matched, prompt B's MM block missed, the text prompt carries none")
	assert.Equal(t, 16, info.MM().MatchTokens, "prompt A's feature sits inside its 2-block match, prompt B's starts past its 1-block match")

	raw, ok = endpoints[1].Get(attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName("test"))
	require.True(t, ok)
	info, ok = raw.(*attrprefix.PrefixCacheMatchInfo)
	require.True(t, ok)
	require.NotNil(t, info.MM(), "MM tracking attaches present-but-zero on a miss")
	assert.Equal(t, 0, info.MM().MatchBlocks)
	assert.Equal(t, 0, info.MM().MatchTokens)
}

// MM match tokens sum across prompts against each prompt's own matched-block
// count, so every prompt with a matched feature contributes to the per-pod
// total. An overwrite instead of a sum keeps only the last prompt's count.
func TestProduce_MultiPromptMMTokensSumPerPrompt(t *testing.T) {
	ctx := utils.NewTestContext(t)
	endpoints := freshEndpoints()

	promptA := make([]uint32, 4*testBlockSize)
	promptB := make([]uint32, 4*testBlockSize)
	for i := range promptA {
		promptA[i] = uint32(i)
	}
	for i := range promptB {
		promptB[i] = uint32(100 + i)
	}
	keysA := []kvblock.BlockHash{0xA1, 0xA2, 0xA3, 0xA4}
	keysB := []kvblock.BlockHash{0xB1, 0xB2, 0xB3, 0xB4}
	const addr = "10.0.0.1:8080"

	idx := &fakeKVCacheIndexer{
		computeFromTokens: func(_ context.Context, _ []uint32, _ string, extra []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
			for _, f := range extra {
				if f == nil {
					continue
				}
				for _, h := range f.MMHashes {
					switch h.Hash {
					case "img-a":
						return keysA, nil
					case "img-b":
						return keysB, nil
					}
				}
			}
			return nil, nil
		},
		matchBlockKeys: func(_ context.Context, keys []kvblock.BlockHash, _ sets.Set[string]) (map[string]kvcache.PodMatch, error) {
			switch keys[0] {
			case keysA[0]:
				// Prompt A: 2 of 4 blocks matched, its block-0 image is a hit.
				return map[string]kvcache.PodMatch{
					addr: {WeightedScore: 2, MatchedBlocks: 2, BlocksByTier: map[string]int{"gpu": 2}},
				}, nil
			default:
				// Prompt B: 1 of 4 blocks matched, its block-0 image is a hit.
				return map[string]kvcache.PodMatch{
					addr: {WeightedScore: 1, MatchedBlocks: 1, BlocksByTier: map[string]int{"gpu": 1}},
				}, nil
			}
		},
	}

	p := newProducerWithIndexer(ctx, idx)
	req := &scheduling.InferenceRequest{
		RequestID:   "req-mm-tokens-sum",
		TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{
				Prompts: []fwkrequest.PromptTokens{
					{TokenIDs: promptA, MultiModalFeatures: []fwkrequest.MultiModalFeature{{Modality: reqcommon.ModalityImage, Hash: "img-a", Offset: 0, Length: 16}}},
					{TokenIDs: promptB, MultiModalFeatures: []fwkrequest.MultiModalFeature{{Modality: reqcommon.ModalityImage, Hash: "img-b", Offset: 0, Length: 16}}},
				},
			},
		},
	}

	require.NoError(t, p.Produce(ctx, req, endpoints))

	raw, ok := endpoints[0].Get(attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName("test"))
	require.True(t, ok)
	info, ok := raw.(*attrprefix.PrefixCacheMatchInfo)
	require.True(t, ok)

	require.NotNil(t, info.MM())
	assert.Equal(t, 2, info.MM().MatchBlocks, "each prompt's block-0 image matched")
	assert.Equal(t, 32, info.MM().MatchTokens, "each prompt's 16-token image counts against its own match length")
}

// Multimodal features flow through to ComputeBlockKeysFromTokens.
func TestProduce_PassesMMExtraFeatures(t *testing.T) {
	ctx := utils.NewTestContext(t)

	tokens := make([]uint32, 16)
	for i := range tokens {
		tokens[i] = uint32(i)
	}
	var captured []*kvblock.BlockExtraFeatures

	idx := &fakeKVCacheIndexer{
		computeFromTokens: func(_ context.Context, _ []uint32, _ string, extra []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
			captured = extra
			return []kvblock.BlockHash{0xAA}, nil
		},
	}

	p := newProducerWithIndexer(ctx, idx)

	req := &scheduling.InferenceRequest{
		RequestID:   "req-mm",
		TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{
				Prompts: []fwkrequest.PromptTokens{{
					TokenIDs:           tokens,
					MultiModalFeatures: []fwkrequest.MultiModalFeature{{Modality: reqcommon.ModalityImage, Hash: "abc", Offset: 2, Length: 4}},
				}},
			},
		},
	}

	require.NoError(t, p.Produce(ctx, req, testEndpoints))
	require.NotNil(t, captured)
}

// Cache salt is set on the first block's extra features, isolating salted
// prompts. Mirrors engine-side ingestion, which keeps vLLM's block-0 cache_salt
// apart from the MM hashes.
func TestProduce_SetsCacheSalt(t *testing.T) {
	ctx := utils.NewTestContext(t)

	tokens := make([]uint32, 16)
	for i := range tokens {
		tokens[i] = uint32(i)
	}

	tests := []struct {
		name   string
		mm     []fwkrequest.MultiModalFeature
		wantMM []kvblock.MMHash
	}{
		{
			name: "salt only",
		},
		{
			name:   "salt alongside mm hash",
			mm:     []fwkrequest.MultiModalFeature{{Modality: reqcommon.ModalityImage, Hash: "abc", Offset: 2, Length: 4}},
			wantMM: []kvblock.MMHash{{Hash: "abc"}},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var captured []*kvblock.BlockExtraFeatures
			idx := &fakeKVCacheIndexer{
				computeFromTokens: func(_ context.Context, _ []uint32, _ string, extra []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
					captured = extra
					return []kvblock.BlockHash{0xAA}, nil
				},
				index: &fakeKVBlockIndex{},
			}
			p := newProducerWithIndexer(ctx, idx)

			req := &scheduling.InferenceRequest{
				RequestID:   "req-salt",
				TargetModel: "test-model",
				Body: &fwkrequest.InferenceRequestBody{
					TokenizedRequest: &fwkrequest.TokenizedRequest{
						Prompts:   []fwkrequest.PromptTokens{{TokenIDs: tokens, MultiModalFeatures: tc.mm}},
						CacheSalt: "s3cr3t",
					},
				},
			}

			require.NoError(t, p.Produce(ctx, req, testEndpoints))
			require.Len(t, captured, 1)
			require.NotNil(t, captured[0])
			require.Equal(t, tc.wantMM, captured[0].MMHashes)
			require.Equal(t, "s3cr3t", captured[0].CacheSalt)
		})
	}
}

// No salt → extra features stay untouched (nil for a text-only prompt).
func TestProduce_NoCacheSalt_NoExtraFeatures(t *testing.T) {
	ctx := utils.NewTestContext(t)

	tokens := make([]uint32, 16)
	for i := range tokens {
		tokens[i] = uint32(i)
	}
	captured := []*kvblock.BlockExtraFeatures{{}} // sentinel; expect overwrite to nil
	idx := &fakeKVCacheIndexer{
		computeFromTokens: func(_ context.Context, _ []uint32, _ string, extra []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
			captured = extra
			return []kvblock.BlockHash{0xAA}, nil
		},
		index: &fakeKVBlockIndex{},
	}
	p := newProducerWithIndexer(ctx, idx)

	req := &scheduling.InferenceRequest{
		RequestID:   "req-nosalt",
		TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: tokens}}},
		},
	}

	require.NoError(t, p.Produce(ctx, req, testEndpoints))
	require.Nil(t, captured)
}

// nil request / empty body → don't touch the indexer.
func TestProduce_NoOpPaths(t *testing.T) {
	ctx := utils.NewTestContext(t)
	idx := &fakeKVCacheIndexer{
		computeFromTokens: func(_ context.Context, _ []uint32, _ string, _ []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
			t.Fatalf("ComputeBlockKeysFromTokens must not be called")
			return nil, nil
		},
		index: &fakeKVBlockIndex{},
	}
	p := newProducerWithIndexer(ctx, idx)

	require.NoError(t, p.Produce(ctx, &scheduling.InferenceRequest{RequestID: "x"}, testEndpoints))
	require.NoError(t, p.Produce(ctx, &scheduling.InferenceRequest{RequestID: "x", Body: &fwkrequest.InferenceRequestBody{}}, testEndpoints))
}

// The indexer has no tokenization pool, so a config still carrying one is
// rejected by strict decoding rather than silently ignored.
func TestPluginFactory_RejectsTokenizersPoolConfig(t *testing.T) {
	handle := plugin.NewEppHandle(utils.NewTestContext(t), nil)
	raw := json.RawMessage(`{"indexerConfig":{"tokenizersPoolConfig":{"modelName":"x"}}}`)

	_, err := PluginFactory("test", plugin.StrictDecoder(raw), handle)
	require.Error(t, err)
	require.Contains(t, err.Error(), `unknown field "tokenizersPoolConfig"`)
}

// TestTokenProducerDependencyValidation is the regression test for #1471: the
// precise-prefix-cache producer hashes engine-aligned token IDs into KV-block
// keys that must match the model server's prefix cache. The token-producer's
// estimate backend emits non-engine pseudo-tokens, so a precise config that
// resolves its TokenizedPrompt via the estimate backend would silently corrupt
// lookups. Level-2 attribute validation in datalayer.BuildRegistry and
// Registry.ValidateConsumer rejects an estimate-backed or missing token-producer
// at startup, independent of factory instantiation order.
type stubTokenProducer struct {
	typedName plugin.TypedName
	attrs     map[string]string
}

func (s *stubTokenProducer) TypedName() plugin.TypedName { return s.typedName }

func (s *stubTokenProducer) Produces() map[plugin.DataKey]any {
	return map[plugin.DataKey]any{
		tokenproducer.TokenizedPromptDataKey: plugin.ProducedData{
			Type:       fwkrequest.TokenizedRequest{},
			Attributes: s.attrs,
		},
	}
}

func TestTokenProducerDependencyValidation(t *testing.T) {
	newHandle := func(t *testing.T) plugin.Handle {
		return plugin.NewEppHandle(utils.NewTestContext(t), nil)
	}
	addPrecise := func(t *testing.T, handle plugin.Handle) {
		p, err := PluginFactory("precise", nil, handle)
		require.NoError(t, err)
		t.Cleanup(func() {
			p.(*Producer).subscribersManager.Shutdown(context.WithoutCancel(handle.Context()))
		})
		handle.AddPlugin(p.TypedName().Name, p)
	}
	addTokenProducer := func(t *testing.T, handle plugin.Handle, raw string) {
		tp, err := tokenproducer.PluginFactory("token-producer", plugin.StrictDecoder(json.RawMessage(raw)), handle)
		require.NoError(t, err)
		handle.AddPlugin("token-producer", tp)
	}
	validateHandle := func(handle plugin.Handle) error {
		plugins := handle.GetAllPlugins()
		reg, err := fwkdl.BuildRegistry(plugins)
		if err != nil {
			return err
		}
		for _, p := range plugins {
			if c, ok := p.(plugin.ConsumerPlugin); ok {
				if err := reg.ValidateConsumer(c); err != nil {
					return err
				}
			}
		}
		return nil
	}

	t.Run("no precise producer: nothing to validate", func(t *testing.T) {
		handle := newHandle(t)
		require.NoError(t, validateHandle(handle))
	})

	t.Run("precise with render-backed token-producer: ok", func(t *testing.T) {
		handle := newHandle(t)
		addTokenProducer(t, handle, `{"modelName":"test-model"}`)
		addPrecise(t, handle)
		require.NoError(t, validateHandle(handle))
	})

	t.Run("precise with passthrough token-producer: ok", func(t *testing.T) {
		handle := newHandle(t)
		addTokenProducer(t, handle, `{"backend":"passthrough"}`)
		addPrecise(t, handle)
		require.NoError(t, validateHandle(handle))
	})

	t.Run("precise with non-vllm exact_tokens producer (e.g. sglang renderer): ok", func(t *testing.T) {
		handle := newHandle(t)
		handle.AddPlugin("token-producer", &stubTokenProducer{
			typedName: plugin.TypedName{Type: tokenproducer.PluginType, Name: "token-producer"},
			attrs: map[string]string{
				tokenproducer.AttrBackend:     "sglang",
				tokenproducer.AttrExactTokens: tokenproducer.ExactTokensTrue,
			},
		})
		addPrecise(t, handle)
		require.NoError(t, validateHandle(handle))
	})

	t.Run("precise with producer missing exact_tokens attribute: rejected", func(t *testing.T) {
		handle := newHandle(t)
		handle.AddPlugin("token-producer", &stubTokenProducer{
			typedName: plugin.TypedName{Type: tokenproducer.PluginType, Name: "token-producer"},
			attrs: map[string]string{
				tokenproducer.AttrBackend: "sglang",
			},
		})
		addPrecise(t, handle)
		err := validateHandle(handle)
		require.Error(t, err)
		require.Contains(t, err.Error(), `producer does not declare required attribute "exact_tokens"="true"`)
	})

	t.Run("precise with estimate-backed token-producer: rejected", func(t *testing.T) {
		handle := newHandle(t)
		// Empty config selects the zero-config estimate default.
		addTokenProducer(t, handle, `{}`)
		addPrecise(t, handle)
		err := validateHandle(handle)
		require.Error(t, err)
		require.Contains(t, err.Error(), `producer attribute "exact_tokens"="false" does not match required "true"`)
	})

	t.Run("precise with no token-producer at all: rejected", func(t *testing.T) {
		handle := newHandle(t)
		addPrecise(t, handle)
		err := validateHandle(handle)
		require.Error(t, err)
		require.Contains(t, err.Error(), "not produced by any registered plugin")
	})

	t.Run("precise with custom-named render producer and estimate default: rejected", func(t *testing.T) {
		handle := newHandle(t)
		addTokenProducer(t, handle, `{}`)
		customTP, err := tokenproducer.PluginFactory("render-tp", plugin.StrictDecoder(json.RawMessage(`{"modelName":"test-model"}`)), handle)
		require.NoError(t, err)
		handle.AddPlugin("render-tp", customTP)
		addPrecise(t, handle)
		err = validateHandle(handle)
		require.Error(t, err)
		require.Contains(t, err.Error(), `producer attribute "exact_tokens"="false" does not match required "true"`)
	})
}

// A null kvEventsConfig resets the seeded defaults to a nil pointer; the
// producer falls back to the kvevents defaults instead of dereferencing nil.
func TestPluginFactory_NullKVEventsConfigUsesDefaults(t *testing.T) {
	ctx := utils.NewTestContext(t)
	handle := plugin.NewEppHandle(ctx, nil)
	raw := json.RawMessage(`{"kvEventsConfig":null}`)

	result, err := PluginFactory("test", plugin.StrictDecoder(raw), handle)
	require.NoError(t, err)
	p := result.(*Producer)
	defer p.subscribersManager.Shutdown(ctx)

	require.Equal(t, kvevents.DefaultConfig(), p.kvEventsConfig)
}

// A config that still sets the deprecated replaySocketPort loads.
func TestPluginFactory_AcceptsDeprecatedReplaySocketPort(t *testing.T) {
	ctx := utils.NewTestContext(t)
	handle := plugin.NewEppHandle(ctx, nil)
	raw := json.RawMessage(`{"kvEventsConfig":{"discoverPods":true,"podDiscoveryConfig":{"socketPort":5557,"replaySocketPort":5558}}}`)

	result, err := PluginFactory("test", plugin.StrictDecoder(raw), handle)
	require.NoError(t, err)
	p := result.(*Producer)
	defer p.subscribersManager.Shutdown(ctx)
}

// A non-positive kvEventsConfig.concurrency fails plugin creation with a
// config error naming the field.
func TestPluginFactory_RejectsNonPositiveKVEventsConcurrency(t *testing.T) {
	for _, raw := range []json.RawMessage{
		json.RawMessage(`{"kvEventsConfig":{"concurrency":0}}`),
		json.RawMessage(`{"kvEventsConfig":{"concurrency":-1}}`),
	} {
		handle := plugin.NewEppHandle(utils.NewTestContext(t), nil)

		_, err := PluginFactory("test", plugin.StrictDecoder(raw), handle)
		require.Error(t, err)
		require.Contains(t, err.Error(), "concurrency")
	}
}

// Strict decoding rejects a non-loopback global ZMQ socket unless the config
// sets kvEventsConfig.allowUntrustedPublishers.
func TestPluginFactory_GlobalZMQEndpointGuard(t *testing.T) {
	ctx, cancel := context.WithCancel(utils.NewTestContext(t))
	t.Cleanup(cancel)
	handle := plugin.NewEppHandle(ctx, nil)

	_, err := PluginFactory("test", plugin.StrictDecoder(json.RawMessage(
		`{"kvEventsConfig":{"zmqEndpoint":"tcp://0.0.0.0:5557"}}`,
	)), handle)
	require.ErrorContains(t, err, "allowUntrustedPublishers")

	result, err := PluginFactory("test", plugin.StrictDecoder(json.RawMessage(
		`{"kvEventsConfig":{"zmqEndpoint":"tcp://0.0.0.0:0","allowUntrustedPublishers":true}}`,
	)), handle)
	require.NoError(t, err)
	p := result.(*Producer)
	defer p.subscribersManager.Shutdown(ctx)

	require.Equal(t, "tcp://0.0.0.0:0", p.kvEventsConfig.ZMQEndpoint)
	require.True(t, p.kvEventsConfig.AllowUntrustedPublishers)
}

// A configured kvCacheBackendConfigs list replaces the defaults: an entry
// without a weight scores 0 whatever default sits at the same index.
func TestConfigParser_KVCacheBackendConfigsReplaceDefaults(t *testing.T) {
	tests := []struct {
		name string
		raw  string
		want []*kvcache.KVCacheBackendConfig
	}{
		{
			name: "entry_without_weight_after_gpu",
			raw:  `{"indexerConfig":{"kvCacheBackendConfigs":[{"name":"gpu","weight":1.0},{"name":"storage","tailOnly":true}]}}`,
			want: []*kvcache.KVCacheBackendConfig{
				{Name: "gpu", Weight: 1.0},
				{Name: "storage", TailOnly: true},
			},
		},
		{
			name: "single_entry_without_weight",
			raw:  `{"indexerConfig":{"kvCacheBackendConfigs":[{"name":"cpu_pinned"}]}}`,
			want: []*kvcache.KVCacheBackendConfig{
				{Name: "cpu_pinned"},
			},
		},
		{
			name: "field_absent_keeps_defaults",
			raw:  `{"indexerConfig":{"kvBlockIndexConfig":{"enableMetrics":true}}}`,
			want: kvcache.DefaultKVCacheBackendConfig(),
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := ConfigParser(plugin.StrictDecoder(json.RawMessage(tt.raw)), nil)
			require.NoError(t, err)
			assert.Equal(t, tt.want, got.(PluginConfig).IndexerConfig.BackendConfigs)
		})
	}
}

// Key built from string literals so an upstream rename trips the test.
func TestProduces_DeclaresPrefixCacheMatchInfo(t *testing.T) {
	p := &Producer{
		typedName: plugin.TypedName{Type: PluginType, Name: "x"},
		dk:        attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName("x"),
	}
	expected := plugin.NewDataKey("PrefixCacheMatchInfoDataKey", "approx-prefix-cache-producer").
		WithNonEmptyProducerName("x")
	_, ok := p.Produces()[expected]
	require.True(t, ok)
}

// With a default key alias, every endpoint carries the match info under both keys,
// whether the endpoints share one cache format or not.
func TestProduce_DefaultKeyAlias(t *testing.T) {
	defaultKey := attrprefix.PrefixCacheMatchInfoDataKey
	for name, second := range map[string]kvblock.CacheFormat{
		"one cache format":  {BlockSize: testBlockSize},
		"two cache formats": {BlockSize: testBlockSize, Bigram: true},
	} {
		t.Run(name, func(t *testing.T) {
			ctx := utils.NewTestContext(t)
			p := newProducerWithIndexer(ctx, &fakeKVCacheIndexer{
				cacheFormat: func(podID string) kvblock.CacheFormat {
					if podID == "10.0.0.2:8080" {
						return second
					}
					return kvblock.CacheFormat{BlockSize: testBlockSize}
				},
				computeFromTokens: func(_ context.Context, _ []uint32, _ string, _ []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
					return []kvblock.BlockHash{1, 2}, nil
				},
				matchBlockKeys: func(_ context.Context, _ []kvblock.BlockHash, _ sets.Set[string]) (map[string]kvcache.PodMatch, error) {
					return map[string]kvcache.PodMatch{
						"10.0.0.1:8080": {WeightedScore: 1, MatchedBlocks: 1, BlocksByTier: map[string]int{"gpu": 1}},
					}, nil
				},
			})
			p.EnableDefaultKeyAlias(defaultKey)
			require.Contains(t, p.Produces(), p.dk)
			require.Contains(t, p.Produces(), defaultKey)

			endpoints := freshEndpoints()
			require.NoError(t, p.Produce(ctx, tokenizedRequest("alias", 2*testBlockSize+1), endpoints))
			for _, endpoint := range endpoints {
				own, ok := endpoint.Get(p.dk)
				require.True(t, ok)
				alias, ok := endpoint.Get(defaultKey)
				require.True(t, ok)
				require.Equal(t, own, alias)
			}

			p.EnableDefaultKeyAlias(plugin.DataKey{})
			require.NotContains(t, p.Produces(), defaultKey)
			endpoints = freshEndpoints()
			require.NoError(t, p.Produce(ctx, tokenizedRequest("no-alias", 2*testBlockSize+1), endpoints))
			for _, endpoint := range endpoints {
				_, ok := endpoint.Get(p.dk)
				require.True(t, ok)
				_, ok = endpoint.Get(defaultKey)
				require.False(t, ok)
			}
		})
	}
}

func TestConsumes_DeclaresTokenizedRequest(t *testing.T) {
	p := &Producer{typedName: plugin.TypedName{Type: PluginType, Name: "x"}}
	expected := plugin.NewDataKey("TokenizedPrompt", "token-producer")
	_, ok := p.Consumes().Required[expected]
	require.True(t, ok)
}

// New() must resolve blockSize via tokenProcessor.BlockSize(). Both the
// canonical blockSizeTokens field and the deprecated blockSize field flow
// to the per-endpoint MatchInfo; the latter via kvblock's promotion rule.
func TestNew_BlockSizeFlowsViaTokenProcessor(t *testing.T) {
	cases := []struct {
		name string
		cfg  *kvblock.TokenProcessorConfig
		want int
	}{
		//nolint:staticcheck // SA1019: exercising backward-compat path on purpose.
		{name: "blockSize only (deprecated)", cfg: &kvblock.TokenProcessorConfig{BlockSize: 64}, want: 64},
		{name: "blockSizeTokens only", cfg: &kvblock.TokenProcessorConfig{BlockSizeTokens: 64}, want: 64},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			// Cancel on test exit so the indexer.Run + kvevents pool workers
			// New() launches don't outlive the subtest.
			ctx, cancel := context.WithCancel(utils.NewTestContext(t))
			t.Cleanup(cancel)

			idxCfg, err := kvcache.NewDefaultConfig()
			require.NoError(t, err)
			cfg := PluginConfig{
				TokenProcessorConfig: tc.cfg,
				IndexerConfig:        idxCfg,
				KVEventsConfig:       kvevents.DefaultConfig(),
			}
			name := "t-" + tc.name
			p, err := New(ctx, name, cfg)
			require.NoError(t, err)

			tokens := make([]uint32, 64)
			for i := range tokens {
				tokens[i] = uint32(i + 1)
			}
			endpoint := scheduling.NewEndpoint(&fwkdl.EndpointMetadata{
				ID:      k8stypes.NamespacedName{Name: "pod-x"},
				Address: "10.0.0.9",
				Port:    "8080",
			}, nil, nil)
			req := &scheduling.InferenceRequest{
				RequestID:   "r",
				TargetModel: "m",
				Body: &fwkrequest.InferenceRequestBody{
					TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: tokens}}},
				},
			}
			require.NoError(t, p.Produce(ctx, req, []scheduling.Endpoint{endpoint}))

			raw, ok := endpoint.Get(attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(name))
			require.True(t, ok)
			info, ok := raw.(*attrprefix.PrefixCacheMatchInfo)
			require.True(t, ok, "expected *PrefixCacheMatchInfo, got %T", raw)
			assert.Equal(t, tc.want, info.BlockSizeTokens())
			assert.Equal(t, 1, info.TotalBlocks())
		})
	}
}

func TestNewRejectsUnsupportedKVEventEngineType(t *testing.T) {
	ctx, cancel := context.WithCancel(utils.NewTestContext(t))
	t.Cleanup(cancel)

	idxCfg, err := kvcache.NewDefaultConfig()
	require.NoError(t, err)
	kvEventsCfg := kvevents.DefaultConfig()
	kvEventsCfg.EngineType = "unsupported"

	_, err = New(ctx, "unsupported-engine", PluginConfig{
		IndexerConfig:  idxCfg,
		KVEventsConfig: kvEventsCfg,
	})
	require.ErrorContains(t, err, `unsupported engine type: "unsupported"`)
}

func TestNewAcceptsRegisteredKVEventEngineType(t *testing.T) {
	built := 0
	engineadapter.Register("test-own-format", func() kvevents.EngineAdapter {
		built++
		return engineadapter.NewVLLMAdapter()
	})
	ctx, cancel := context.WithCancel(utils.NewTestContext(t))
	t.Cleanup(cancel)

	idxCfg, err := kvcache.NewDefaultConfig()
	require.NoError(t, err)
	kvEventsCfg := kvevents.DefaultConfig()
	kvEventsCfg.EngineType = "test-own-format"

	_, err = New(ctx, "own-format-engine", PluginConfig{
		IndexerConfig:  idxCfg,
		KVEventsConfig: kvEventsCfg,
	})
	require.NoError(t, err)
	assert.Equal(t, 1, built, "New builds the pool's adapter from the registry")
}

func TestNewWindowIndexDefaultsToPrefixIndexSize(t *testing.T) {
	ctx, cancel := context.WithCancel(utils.NewTestContext(t))
	t.Cleanup(cancel)

	idxCfg, err := kvcache.NewDefaultConfig()
	require.NoError(t, err)
	idxCfg.KVBlockIndexConfig.InMemoryConfig.Size = 1000
	kvEventsCfg := kvevents.DefaultConfig()
	kvEventsCfg.IndexSlidingWindowGroups = true

	p, err := New(ctx, "window-index", PluginConfig{
		IndexerConfig:  idxCfg,
		KVEventsConfig: kvEventsCfg,
	})
	require.NoError(t, err)
	assert.Equal(t, idxCfg.KVBlockIndexConfig.InMemoryConfig, p.kvEventsConfig.WindowIndexConfig)
}

type fakeSubscriberManager struct {
	ids               []string
	sourceEndpoints   []string
	endpoints         []string
	snapshotEndpoints []string
}

func (*fakeSubscriberManager) StartLookup(ctx context.Context, _ string) context.Context {
	return ctx
}

func (f *fakeSubscriberManager) FinishLookup(
	ctx, lookupCtx context.Context,
	id, source, endpoint, snapshot, topic string,
	publishes bool,
) error {
	if lookupCtx.Err() != nil {
		return nil
	}
	if !publishes {
		f.RemoveSubscriber(ctx, id)
		return nil
	}
	return f.EnsureSubscriber(ctx, id, source, endpoint, snapshot, topic, true)
}

func (f *fakeSubscriberManager) EnsureSubscriber(
	_ context.Context,
	id, sourceEndpoint, endpoint, snapshotEndpoint, _ string,
	_ bool,
) error {
	f.ids = append(f.ids, id)
	f.snapshotEndpoints = append(f.snapshotEndpoints, snapshotEndpoint)
	f.sourceEndpoints = append(f.sourceEndpoints, sourceEndpoint)
	f.endpoints = append(f.endpoints, endpoint)
	return nil
}
func (f *fakeSubscriberManager) RemoveSubscriber(_ context.Context, _ string) bool { return false }
func (f *fakeSubscriberManager) GetActiveSubscribers() ([]string, []string) {
	return f.ids, f.endpoints
}
func (f *fakeSubscriberManager) Shutdown(_ context.Context) {}

func TestDumpState(t *testing.T) {
	speculative := kvcache.NewSpeculativeIndex(time.Minute)
	speculative.Add([]kvblock.BlockHash{1, 2}, "10.0.0.1:8080")

	p := &Producer{
		typedName:          plugin.TypedName{Type: PluginType, Name: "x"},
		subscribersManager: &fakeSubscriberManager{ids: []string{"ns/pod-b", "ns/pod-a"}},
		speculative:        speculative,
		blockSizeTokens:    64,
	}

	payload, err := p.DumpState()
	require.NoError(t, err)
	// Subscriber pod identities are enumerated for debugging.
	assert.Contains(t, string(payload), "ns/pod-a")

	var state precisePrefixState
	require.NoError(t, json.Unmarshal(payload, &state))
	assert.Equal(t, precisePrefixState{
		Subscribers:         []string{"ns/pod-a", "ns/pod-b"},
		TotalSubscribers:    2,
		MaxSubscribers:      maxDumpSubscribers,
		SpeculativeIndexing: true,
		SpeculativeBlocks:   2,
		BlockSizeTokens:     64,
	}, state)
}

func TestDumpStateEmpty(t *testing.T) {
	p := &Producer{}

	payload, err := p.DumpState()
	require.NoError(t, err)
	assert.True(t, json.Valid(payload))
	// The empty list serializes as [] not null, matching the documented response shape.
	assert.Contains(t, string(payload), `"subscribers":[]`)

	var state precisePrefixState
	require.NoError(t, json.Unmarshal(payload, &state))
	assert.Equal(t, precisePrefixState{
		Subscribers:    []string{},
		MaxSubscribers: maxDumpSubscribers,
	}, state)
}

func TestDumpStateCaps(t *testing.T) {
	ids := make([]string, 0, maxDumpSubscribers+5)
	for i := 0; i < maxDumpSubscribers+5; i++ {
		ids = append(ids, fmt.Sprintf("ns/pod-%03d", i))
	}

	p := &Producer{
		subscribersManager: &fakeSubscriberManager{ids: ids},
	}

	payload, err := p.DumpState()
	require.NoError(t, err)

	var state precisePrefixState
	require.NoError(t, json.Unmarshal(payload, &state))
	// The list is capped, but the total reports the full count so a consumer can
	// tell the dump is partial from totalSubscribers > maxSubscribers.
	assert.Len(t, state.Subscribers, maxDumpSubscribers)
	assert.Equal(t, maxDumpSubscribers+5, state.TotalSubscribers)
}

func rankEndpoints() []scheduling.Endpoint {
	endpoints := make([]scheduling.Endpoint, 0, 2)
	for rank := range 2 {
		endpoints = append(endpoints, scheduling.NewEndpoint(
			&fwkdl.EndpointMetadata{
				ID:           k8stypes.NamespacedName{Name: fmt.Sprintf("pod-a-rank-%d", rank)},
				Address:      "10.0.0.1",
				Port:         "8000",
				RankIndex:    rank,
				RankByHeader: true,
			}, nil, nil))
	}
	return endpoints
}

// With pod discovery each rank publishes on its own subscriber, so rank
// endpoints sharing a pod's address and port read their own rank's matches.
func TestProduce_RankEndpointsMatchTheirOwnRank(t *testing.T) {
	ctx := utils.NewTestContext(t)
	endpoints := rankEndpoints()
	var gotFilter sets.Set[string]
	idx := &fakeKVCacheIndexer{
		computeFromTokens: func(_ context.Context, _ []uint32, _ string, _ []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
			return []kvblock.BlockHash{0xCAFE}, nil
		},
		matchBlockKeys: func(_ context.Context, _ []kvblock.BlockHash, podFilter sets.Set[string]) (map[string]kvcache.PodMatch, error) {
			gotFilter = podFilter
			return map[string]kvcache.PodMatch{
				"10.0.0.1:8000/rank-1": {WeightedScore: 1, MatchedBlocks: 1, ConfirmedBlocks: 1, BlocksByTier: map[string]int{"gpu": 1}},
			}, nil
		},
	}
	p := newProducerWithIndexer(ctx, idx)
	p.kvEventsConfig = &kvevents.Config{DiscoverPods: true, PodDiscoveryConfig: kvevents.DefaultPodReconcilerConfig()}
	req := &scheduling.InferenceRequest{
		RequestID:   "req-rank",
		TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, testBlockSize+1)}}},
		},
	}

	require.NoError(t, p.Produce(ctx, req, endpoints))
	assert.Equal(t, sets.New("10.0.0.1:8000/rank-0", "10.0.0.1:8000/rank-1"), gotFilter)

	matchBlocks := func(ep scheduling.Endpoint) int {
		raw, ok := ep.Get(attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName("test"))
		require.True(t, ok)
		info, ok := raw.(*attrprefix.PrefixCacheMatchInfo)
		require.True(t, ok)
		return info.MatchBlocks()
	}
	assert.Equal(t, 0, matchBlocks(endpoints[0]))
	assert.Equal(t, 1, matchBlocks(endpoints[1]))
}

// Without pod discovery the index identifies a pod by the event topic, which
// carries no rank, so rank endpoints keep the plain address and port.
func TestProduce_RankEndpointsWithoutPodDiscoveryUseAddressAndPort(t *testing.T) {
	ctx := utils.NewTestContext(t)
	var gotFilter sets.Set[string]
	idx := &fakeKVCacheIndexer{
		computeFromTokens: func(_ context.Context, _ []uint32, _ string, _ []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
			return []kvblock.BlockHash{0xCAFE}, nil
		},
		matchBlockKeys: func(_ context.Context, _ []kvblock.BlockHash, podFilter sets.Set[string]) (map[string]kvcache.PodMatch, error) {
			gotFilter = podFilter
			return map[string]kvcache.PodMatch{}, nil
		},
	}
	p := newProducerWithIndexer(ctx, idx)
	req := &scheduling.InferenceRequest{
		RequestID:   "req-rank-no-discovery",
		TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, testBlockSize+1)}}},
		},
	}

	require.NoError(t, p.Produce(ctx, req, rankEndpoints()))
	assert.Equal(t, sets.New("10.0.0.1:8000"), gotFilter)

	// Global bound zmqEndpoint leaves DiscoverPods=true in DefaultConfig, yet still
	// identifies pods from the event topic (plain address:port).
	p.kvEventsConfig = &kvevents.Config{DiscoverPods: true, ZMQEndpoint: "tcp://127.0.0.1:5557"}
	require.NoError(t, p.Produce(ctx, req, rankEndpoints()))
	assert.Equal(t, sets.New("10.0.0.1:8000"), gotFilter)

	// A bound kv-events-source (sharedEvents != nil) subscribes per rank endpoint,
	// whatever the plugin's own kvEventsConfig says.
	p.kvEventsConfig = &kvevents.Config{DiscoverPods: false}
	p.sharedEvents = &kvevents.Pool{}
	require.NoError(t, p.Produce(ctx, req, rankEndpoints()))
	assert.Equal(t, sets.New("10.0.0.1:8000/rank-0", "10.0.0.1:8000/rank-1"), gotFilter)
}

func TestPluginFactory_SpeculativeLifecycleReleaseResponseBodyProcessor(t *testing.T) {
	for _, tc := range []struct {
		name                      string
		raw                       string
		wantResponseBodyProcessor bool
	}{
		{name: "default_disabled", raw: `{}`, wantResponseBodyProcessor: false},
		{name: "speculative_only", raw: `{"speculativeIndexing":true}`, wantResponseBodyProcessor: false},
		{name: "lifecycle_without_speculative", raw: `{"speculativeLifecycleRelease":true}`, wantResponseBodyProcessor: false},
		{name: "both_enabled", raw: `{"speculativeIndexing":true,"speculativeLifecycleRelease":true}`, wantResponseBodyProcessor: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(utils.NewTestContext(t))
			t.Cleanup(cancel)
			handle := plugin.NewEppHandle(ctx, nil)

			result, err := PluginFactory("test", plugin.StrictDecoder(json.RawMessage(tc.raw)), handle)
			require.NoError(t, err)
			switch v := result.(type) {
			case *Producer:
				t.Cleanup(func() { v.subscribersManager.Shutdown(context.WithoutCancel(ctx)) })
			case *speculativeLifecycleReleaser:
				t.Cleanup(func() { v.subscribersManager.Shutdown(context.WithoutCancel(ctx)) })
			}

			_, isRespBody := result.(fwkrh.ResponseBodyProcessor)
			assert.Equal(t, tc.wantResponseBodyProcessor, isRespBody)
			_, isDataProducer := result.(fwkrh.DataProducer)
			assert.True(t, isDataProducer)
			_, isPreRequest := result.(fwkrh.PreRequest)
			assert.True(t, isPreRequest)
			_, isAbandoned := result.(fwkrh.RequestAbandoned)
			assert.True(t, isAbandoned)
			_, isDumper := result.(plugin.StateDumper)
			assert.True(t, isDumper)
			_, isExtractor := result.(fwkdl.EndpointExtractor)
			assert.True(t, isExtractor)
			_, isRegistrant := result.(fwkdl.Registrant)
			assert.True(t, isRegistrant)
			_, isProducerPlugin := result.(plugin.ProducerPlugin)
			assert.True(t, isProducerPlugin)
			_, isConsumerPlugin := result.(plugin.ConsumerPlugin)
			assert.True(t, isConsumerPlugin)
		})
	}
}

func TestTrimPodMatch(t *testing.T) {
	tests := []struct {
		name string
		in   kvcache.PodMatch
		keep int
		want kvcache.PodMatch
	}{
		{
			name: "one_tier_the_score_follows_the_blocks_kept",
			in:   kvcache.PodMatch{WeightedScore: 150, MatchedBlocks: 150, ConfirmedBlocks: 150, BlocksByTier: map[string]int{"gpu": 150}},
			keep: 100,
			want: kvcache.PodMatch{WeightedScore: 100, MatchedBlocks: 100, ConfirmedBlocks: 100, BlocksByTier: map[string]int{"gpu": 100}},
		},
		{
			name: "tiers_of_different_weights_the_score_is_scaled_by_the_share_kept",
			in:   kvcache.PodMatch{WeightedScore: 140, MatchedBlocks: 150, ConfirmedBlocks: 150, BlocksByTier: map[string]int{"gpu": 100}},
			keep: 100,
			want: kvcache.PodMatch{WeightedScore: 140.0 * 100 / 150, MatchedBlocks: 100, ConfirmedBlocks: 100, BlocksByTier: map[string]int{"gpu": 100}},
		},
		{
			name: "chains_shorter_than_keep_stay_as_they_are",
			in:   kvcache.PodMatch{WeightedScore: 150, MatchedBlocks: 150, ConfirmedBlocks: 60, BlocksByTier: map[string]int{"gpu": 60}},
			keep: 100,
			want: kvcache.PodMatch{WeightedScore: 100, MatchedBlocks: 100, ConfirmedBlocks: 60, BlocksByTier: map[string]int{"gpu": 60}},
		},
		{
			name: "keep_at_the_match_length_changes_nothing",
			in:   kvcache.PodMatch{WeightedScore: 150, MatchedBlocks: 150, ConfirmedBlocks: 150, BlocksByTier: map[string]int{"gpu": 150}},
			keep: 150,
			want: kvcache.PodMatch{WeightedScore: 150, MatchedBlocks: 150, ConfirmedBlocks: 150, BlocksByTier: map[string]int{"gpu": 150}},
		},
		{
			name: "keep_zero_leaves_an_empty_match",
			in:   kvcache.PodMatch{WeightedScore: 50, MatchedBlocks: 50, ConfirmedBlocks: 50, BlocksByTier: map[string]int{"gpu": 50}},
			keep: 0,
			want: kvcache.PodMatch{WeightedScore: 0, MatchedBlocks: 0, ConfirmedBlocks: 0, BlocksByTier: map[string]int{"gpu": 0}},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := trimPodMatch(tt.in, tt.keep)
			assert.InDelta(t, tt.want.WeightedScore, got.WeightedScore, 1e-9)
			assert.Equal(t, tt.want.MatchedBlocks, got.MatchedBlocks)
			assert.Equal(t, tt.want.ConfirmedBlocks, got.ConfirmedBlocks)
			assert.Equal(t, tt.want.BlocksByTier, got.BlocksByTier)
		})
	}
}

// With eagleTrailingBlockDrop the producer cuts an endpoint's match by one
// engine block, as vLLM up to 0.34 does on a prefix hit with EAGLE or MTP.
func TestProduce_EagleTrailingBlockDrop(t *testing.T) {
	const addr = "10.0.0.1:8080"
	const engineBlock = 4 * testBlockSize // 4 keys per engine block

	for _, tt := range []struct {
		name        string
		drop        bool
		engineBlock int
		matched     int
		want        int
	}{
		{"option_off_keeps_the_whole_match", false, engineBlock, 8, 8},
		{"two_engine_blocks_keep_one", true, engineBlock, 8, 4},
		{"a_single_engine_block_is_dropped", true, engineBlock, 4, 0},
		{"an_endpoint_without_a_block_size_is_left_alone", true, 0, 8, 8},
	} {
		t.Run(tt.name, func(t *testing.T) {
			ctx := utils.NewTestContext(t)
			idx := &fakeKVCacheIndexer{
				computeFromTokens: func(_ context.Context, tokens []uint32, _ string, _ []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
					return make([]kvblock.BlockHash, len(tokens)/testBlockSize), nil
				},
				matchBlockKeys: func(_ context.Context, _ []kvblock.BlockHash, _ sets.Set[string]) (map[string]kvcache.PodMatch, error) {
					return map[string]kvcache.PodMatch{
						addr: {WeightedScore: float64(tt.matched), MatchedBlocks: tt.matched, ConfirmedBlocks: tt.matched, BlocksByTier: map[string]int{"gpu": tt.matched}},
					}, nil
				},
			}
			p := newProducerWithIndexer(ctx, idx)
			p.eagleTrailingBlockDrop = tt.drop
			endpoints := []scheduling.Endpoint{
				endpointWithMetrics("pod-a", "10.0.0.1", &fwkdl.Metrics{CacheBlockSize: tt.engineBlock}),
			}
			request := &scheduling.InferenceRequest{
				RequestID: "drop", TargetModel: "test-model",
				Body: &fwkrequest.InferenceRequestBody{TokenizedRequest: &fwkrequest.TokenizedRequest{
					Prompts: []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, 12*testBlockSize+1)}},
				}},
			}

			require.NoError(t, p.Produce(ctx, request, endpoints))

			value, ok := endpoints[0].Get(p.dk)
			require.True(t, ok)
			info, ok := value.(*attrprefix.PrefixCacheMatchInfo)
			require.True(t, ok)
			assert.Equal(t, tt.want, info.CachedBlockCount())
			assert.Equal(t, tt.want, info.MatchBlocks())
			assert.Equal(t, tt.want, info.ConfirmedCachedBlockCount())
		})
	}
}

// Without pod discovery the ranks behind one port share one index entry, so
// the trailing engine block must come off it once, not once per rank.
func TestProduce_EagleTrailingBlockDrop_SharedPodID(t *testing.T) {
	const addr = "10.0.0.1:8080"
	const engineBlock = 4 * testBlockSize // 4 keys per engine block

	for _, tt := range []struct {
		name             string
		rankEngineBlocks []int
	}{
		{"both_ranks_report_a_block_size", []int{engineBlock, engineBlock}},
		{"first_rank_reports_no_block_size", []int{0, engineBlock}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			ctx := utils.NewTestContext(t)
			idx := &fakeKVCacheIndexer{
				computeFromTokens: func(_ context.Context, tokens []uint32, _ string, _ []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
					return make([]kvblock.BlockHash, len(tokens)/testBlockSize), nil
				},
				matchBlockKeys: func(_ context.Context, _ []kvblock.BlockHash, _ sets.Set[string]) (map[string]kvcache.PodMatch, error) {
					return map[string]kvcache.PodMatch{
						addr: {WeightedScore: 12, MatchedBlocks: 12, ConfirmedBlocks: 12, BlocksByTier: map[string]int{"gpu": 12}},
					}, nil
				},
			}
			p := newProducerWithIndexer(ctx, idx)
			p.eagleTrailingBlockDrop = true
			var endpoints []scheduling.Endpoint
			for rank, size := range tt.rankEngineBlocks {
				endpoints = append(endpoints, endpointWithMetrics(fmt.Sprintf("pod-a-rank-%d", rank), "10.0.0.1", &fwkdl.Metrics{CacheBlockSize: size}))
			}
			request := &scheduling.InferenceRequest{
				RequestID: "drop-shared", TargetModel: "test-model",
				Body: &fwkrequest.InferenceRequestBody{TokenizedRequest: &fwkrequest.TokenizedRequest{
					Prompts: []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, 12*testBlockSize+1)}},
				}},
			}

			require.NoError(t, p.Produce(ctx, request, endpoints))

			for _, endpoint := range endpoints {
				value, ok := endpoint.Get(p.dk)
				require.True(t, ok)
				info, ok := value.(*attrprefix.PrefixCacheMatchInfo)
				require.True(t, ok)
				assert.Equal(t, 8, info.CachedBlockCount())
			}
		})
	}
}
