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
	"reflect"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

func TestPrecisePrefixProducer_PeekPrefixMatch_DoesNotPromoteLRU(t *testing.T) {
	t.Parallel()

	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)

	cfg := PluginConfig{
		TokenProcessorConfig: &kvblock.TokenProcessorConfig{BlockSizeTokens: 16},
		IndexerConfig: &kvcache.Config{
			KVBlockIndexConfig: &kvblock.IndexConfig{
				InMemoryConfig: &kvblock.InMemoryIndexConfig{Size: 3, PodCacheSize: 4},
			},
			BackendConfigs: kvcache.DefaultKVCacheBackendConfig(),
		},
	}
	p, err := New(ctx, "precise-peek", cfg)
	require.NoError(t, err)

	ep := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{
			ID:      types.NamespacedName{Namespace: "default", Name: "pod-a"},
			Address: "10.0.0.1",
			Port:    "8000",
		},
		fwkdl.NewMetrics(),
		fwkdl.NewAttributes(),
	)

	tokens := make([]uint32, 48) // 3 blocks of 16
	for i := range tokens {
		tokens[i] = uint32(i + 100)
	}
	req := &fwksched.InferenceRequest{
		RequestID:   "req-precise-1",
		TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{
				Prompts: []fwkrequest.PromptTokens{{TokenIDs: tokens}},
			},
		},
	}

	require.NoError(t, p.Produce(ctx, req, []fwksched.Endpoint{ep}))

	published, ok := attrprefix.ReadPromptBlockHashes(req, attrprefix.PromptBlockHashesDataKey.WithNonEmptyProducerName("precise-peek"))
	require.True(t, ok)
	assert.Equal(t, "precise-peek", published.ProducerName)
	assert.Equal(t, 16, published.BlockSizeTokens)
	require.Len(t, published.Hashes, 3)

	// Populate the underlying kvblock.Index with those 3 keys for pod-a. Add
	// inserts a chain tail-first, so each key gets its own Add to make key 0
	// the oldest.
	podID := p.indexPodIdentifier(ep.GetMetadata())
	for _, h := range published.Hashes {
		require.NoError(t, p.kvCacheIndexer.KVBlockIndex().Add(ctx, nil, []kvblock.BlockHash{kvblock.BlockHash(h)}, []kvblock.PodEntry{{
			PodIdentifier: podID,
			DeviceTier:    kvcache.GPUTier,
		}}))
	}

	// Peek by NamespacedName endpointID must find all 3 blocks without promoting key 0.
	matched, blockSize, ok := p.PeekPrefixMatch(published.Hashes, "default/pod-a")
	require.True(t, ok)
	assert.Equal(t, 3, matched)
	assert.Equal(t, 16, blockSize)

	// Inserting a 4th key at index capacity 3 evicts key 0 (oldest), proving PeekPrefixMatch did not promote it.
	require.NoError(t, p.kvCacheIndexer.KVBlockIndex().Add(ctx, nil, []kvblock.BlockHash{999999}, []kvblock.PodEntry{{
		PodIdentifier: podID,
		DeviceTier:    kvcache.GPUTier,
	}}))
	matched, _, ok = p.PeekPrefixMatch(published.Hashes, "default/pod-a")
	require.True(t, ok)
	assert.Equal(t, 0, matched, "first block must have remained LRU and been evicted")
}

func TestPrecisePrefixProducer_PeekPrefixMatch_UnsupportedIndexBackendReturnsNotOK(t *testing.T) {
	t.Parallel()

	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)

	cfg := PluginConfig{
		TokenProcessorConfig: &kvblock.TokenProcessorConfig{BlockSizeTokens: 16},
		IndexerConfig: &kvcache.Config{
			KVBlockIndexConfig: &kvblock.IndexConfig{
				CostAwareMemoryConfig: kvblock.DefaultCostAwareMemoryIndexConfig(),
			},
			BackendConfigs: kvcache.DefaultKVCacheBackendConfig(),
		},
	}
	p, err := New(ctx, "precise-unsupported", cfg)
	require.NoError(t, err)

	ep := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{
			ID:      types.NamespacedName{Namespace: "default", Name: "pod-a"},
			Address: "10.0.0.1",
			Port:    "8000",
		},
		fwkdl.NewMetrics(),
		fwkdl.NewAttributes(),
	)

	tokens := make([]uint32, 32)
	for i := range tokens {
		tokens[i] = uint32(i + 1)
	}
	req := &fwksched.InferenceRequest{
		RequestID:   "req-cost-aware",
		TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{
				Prompts: []fwkrequest.PromptTokens{{TokenIDs: tokens}},
			},
		},
	}
	require.NoError(t, p.Produce(ctx, req, []fwksched.Endpoint{ep}))

	published, ok := attrprefix.ReadPromptBlockHashes(req, attrprefix.PromptBlockHashesDataKey.WithNonEmptyProducerName("precise-unsupported"))
	require.True(t, ok)
	require.Len(t, published.Hashes, 2)

	// Populate the CostAwareMemoryIndex so the blocks truly exist in the index,
	// then verify PeekPrefixMatch reports ok=false rather than a false 0-token hit.
	podID := p.indexPodIdentifier(ep.GetMetadata())
	keys := []kvblock.BlockHash{
		kvblock.BlockHash(published.Hashes[0]),
		kvblock.BlockHash(published.Hashes[1]),
	}
	require.NoError(t, p.kvCacheIndexer.KVBlockIndex().Add(ctx, nil, keys, []kvblock.PodEntry{{
		PodIdentifier: podID,
		DeviceTier:    kvcache.GPUTier,
	}}))

	matched, blockSize, supported := p.PeekPrefixMatch(published.Hashes, "default/pod-a")
	assert.False(t, supported, "CostAwareMemoryIndex does not implement KeyPeeker and must signal unsupported")
	assert.Zero(t, matched)
	assert.Equal(t, 16, blockSize)
}

func TestProduce_DefaultKeyAliasPublishesPromptBlockHashes(t *testing.T) {
	t.Parallel()

	p := newProducerWithIndexer(t.Context(), &fakeKVCacheIndexer{
		computeFromTokens: func(_ context.Context, _ []uint32, _ string, _ []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
			return []kvblock.BlockHash{1, 2}, nil
		},
		matchBlockKeys: func(_ context.Context, _ []kvblock.BlockHash, _ sets.Set[string]) (map[string]kvcache.PodMatch, error) {
			return map[string]kvcache.PodMatch{}, nil
		},
	})

	require.NotContains(t, p.Produces(), attrprefix.PromptBlockHashesDataKey)
	req := tokenizedRequest("no-alias", 2*testBlockSize)
	require.NoError(t, p.Produce(t.Context(), req, freshEndpoints()))
	_, ok := attrprefix.ReadPromptBlockHashes(req, attrprefix.PromptBlockHashesDataKey)
	assert.False(t, ok)

	// The engine turns the match info alias off when no plugin reads it. The
	// hashes stay readable under their default key.
	p.EnableDefaultKeyAlias(attrprefix.PrefixCacheMatchInfoDataKey)
	p.EnableDefaultKeyAlias(plugin.DataKey{})
	require.NotContains(t, p.Produces(), attrprefix.PrefixCacheMatchInfoDataKey)
	require.Contains(t, p.Produces(), attrprefix.PromptBlockHashesDataKey)
	req = tokenizedRequest("alias", 2*testBlockSize)
	require.NoError(t, p.Produce(t.Context(), req, freshEndpoints()))
	own, ok := attrprefix.ReadPromptBlockHashes(req, p.promptHashesDK)
	require.True(t, ok)
	alias, ok := attrprefix.ReadPromptBlockHashes(req, attrprefix.PromptBlockHashesDataKey)
	require.True(t, ok)
	assert.Equal(t, []uint64{1, 2}, alias.Hashes)
	assert.Equal(t, own, alias)
}

// Lookahead and plain bigram pages of one block size hash an image that starts
// at a block boundary differently, so a tie between the two formats has to
// resolve to one of them on every request.
func TestProduce_TiedCacheFormatsPublishStablePromptBlockHashes(t *testing.T) {
	t.Parallel()

	p := newProducerWithIndexer(t.Context(), &fakeKVCacheIndexer{
		cacheFormat: func(podID string) kvblock.CacheFormat {
			return kvblock.CacheFormat{Bigram: true, BlockSize: testBlockSize, LookaheadHashed: podID == "10.0.0.1:8080"}
		},
		computeFromTokens: func(_ context.Context, _ []uint32, _ string, extra []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
			if extra[0] != nil {
				return []kvblock.BlockHash{1, 2}, nil
			}
			return []kvblock.BlockHash{3, 2}, nil
		},
	})

	// Map iteration order varies between calls, so an unresolved tie shows up
	// as a different result on one of them.
	for range 64 {
		req := tokenizedRequest("tied-formats", 2*testBlockSize+1)
		req.Body.TokenizedRequest.Prompts[0].MultiModalFeatures = []fwkrequest.MultiModalFeature{
			{Modality: reqcommon.ModalityImage, Hash: "img", Offset: testBlockSize, Length: testBlockSize},
		}
		require.NoError(t, p.Produce(t.Context(), req, freshEndpoints()))
		published, ok := attrprefix.ReadPromptBlockHashes(req, p.promptHashesDK)
		require.True(t, ok)
		require.Equal(t, []uint64{3, 2}, published.Hashes)
	}
}

func TestPreferCacheFormat_ComparesEveryField(t *testing.T) {
	t.Parallel()

	for field := range reflect.TypeFor[kvblock.CacheFormat]().Fields() {
		var base, changed kvblock.CacheFormat
		value := reflect.ValueOf(&changed).Elem().FieldByIndex(field.Index)
		switch value.Kind() {
		case reflect.Bool:
			value.SetBool(true)
		case reflect.Int:
			value.SetInt(1)
		default:
			t.Fatalf("set a non-zero %s for field %s", value.Kind(), field.Name)
		}
		assert.NotEqual(t, preferCacheFormat(base, changed), preferCacheFormat(changed, base), field.Name)
	}
}
