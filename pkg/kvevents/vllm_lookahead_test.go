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

package kvevents_test

import (
	"context"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/vmihailenco/msgpack/v5"

	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
	"github.com/llm-d/llm-d-router/pkg/kvevents/engineadapter"
)

// The tests in this file feed the vLLM adapter the events vLLM publishes with
// EAGLE or MTP speculative decoding and prefix caching on. vLLM then hashes
// each block over its tokens and the next token, and reports that token per
// block in lookahead_token_ids.

const (
	lookaheadModel     = "m"
	lookaheadPod       = "pod"
	lookaheadBlockSize = 4
)

type lookaheadHarness struct {
	pool    *kvevents.Pool
	indexer *kvcache.Indexer
	tp      kvblock.TokenProcessor
}

func newLookaheadHarness(t *testing.T, ctx context.Context) *lookaheadHarness {
	t.Helper()
	return newLookaheadHarnessWithCanonicalBlock(t, ctx, lookaheadBlockSize)
}

func newLookaheadHarnessWithCanonicalBlock(t *testing.T, ctx context.Context, canonicalBlockSize int) *lookaheadHarness {
	t.Helper()

	tp, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{
		BlockSizeTokens: canonicalBlockSize,
		HashSeed:        "test",
	})
	require.NoError(t, err)
	cfg, err := kvcache.NewDefaultConfig()
	require.NoError(t, err)
	indexer, err := kvcache.NewKVCacheIndexer(ctx, cfg, tp)
	require.NoError(t, err)
	poolConfig := kvevents.DefaultConfig()
	poolConfig.Concurrency = 1
	pool, err := kvevents.NewPool(poolConfig, indexer.KVBlockIndex(), tp, engineadapter.NewVLLMAdapter())
	require.NoError(t, err)
	indexer.SetCacheFormats(pool.CacheFormats())
	t.Cleanup(func() { pool.Shutdown(ctx) })
	return &lookaheadHarness{pool: pool, indexer: indexer, tp: tp}
}

func (h *lookaheadHarness) publish(t *testing.T, ctx context.Context, events ...map[string]any) {
	t.Helper()

	payload, err := msgpack.Marshal([]any{1234567890.0, events, nil})
	require.NoError(t, err)
	h.pool.ProcessRawMessageForTest(ctx, &kvevents.RawMessage{
		Topic:   "kv@" + lookaheadPod + "@" + lookaheadModel,
		Payload: payload,
	})
}

// matchedBlocks returns how many leading keys of keys the pod holds.
func (h *lookaheadHarness) matchedBlocks(t *testing.T, ctx context.Context, keys []kvblock.BlockHash) int {
	t.Helper()

	matches, err := h.indexer.MatchBlockKeys(ctx, keys, nil)
	require.NoError(t, err)
	return matches[lookaheadPod].MatchedBlocks
}

// requestKeys hashes a prompt the way the precise prefix scorer does for the
// pod's learned cache format.
func (h *lookaheadHarness) requestKeys(t *testing.T, ctx context.Context, tokens []uint32,
	features []*kvblock.BlockExtraFeatures,
) []kvblock.BlockHash {
	t.Helper()

	keys, err := h.indexer.ComputeBlockKeysForFormat(ctx, tokens, lookaheadModel, features,
		h.indexer.CacheFormat(lookaheadPod))
	require.NoError(t, err)
	return keys
}

func lookaheadStored(hashes []uint64, parent any, tokens []uint32, lookahead [][]uint32) map[string]any {
	return map[string]any{
		"type":                "BlockStored",
		"block_hashes":        hashes,
		"parent_block_hash":   parent,
		"token_ids":           tokens,
		"block_size":          lookaheadBlockSize,
		"lora_id":             nil,
		"medium":              "GPU",
		"lora_name":           nil,
		"lookahead_token_ids": lookahead,
	}
}

func seqTokens(from, to uint32) []uint32 {
	out := make([]uint32, 0, to-from+1)
	for i := from; i <= to; i++ {
		out = append(out, i)
	}
	return out
}

// Two requests share tokens 1..8 and differ in token 9. vLLM caches block 1
// twice, under engine hashes 201 and 301, because the hashes cover token 9.
// Removing one of them leaves the other cached, so the pod still serves block
// 1 to a request that continues with that token.
func TestVLLMLookaheadSameTokensDifferentNextToken(t *testing.T) {
	ctx := context.Background()
	h := newLookaheadHarness(t, ctx)

	h.publish(t, ctx,
		lookaheadStored([]uint64{100, 201}, nil, seqTokens(1, 8), [][]uint32{{5}, {50}}),
		lookaheadStored([]uint64{301}, uint64(100), seqTokens(5, 8), [][]uint32{{60}}),
		map[string]any{"type": "BlockRemoved", "block_hashes": []uint64{201}, "medium": "GPU"},
	)

	format, ok := h.pool.CacheFormats().Get(lookaheadPod)
	require.True(t, ok)
	require.Equal(t, kvblock.CacheFormat{Bigram: true, BlockSize: lookaheadBlockSize, LookaheadHashed: true}, format)

	kept := h.requestKeys(t, ctx, append(seqTokens(1, 8), 60), nil)
	require.Len(t, kept, 2)
	require.Equal(t, 2, h.matchedBlocks(t, ctx, kept), "the pod still caches block 1 under engine hash 301")

	removed := h.requestKeys(t, ctx, append(seqTokens(1, 8), 50), nil)
	require.Len(t, removed, 2)
	require.Equal(t, 1, h.matchedBlocks(t, ctx, removed), "block 1 under engine hash 201 was removed")
}

// A request continuing with a token the pod never cached after block 1 is
// served block 0 only, since vLLM's block 1 hash covers the next token.
func TestVLLMLookaheadDoesNotCreditADifferentNextToken(t *testing.T) {
	ctx := context.Background()
	h := newLookaheadHarness(t, ctx)

	h.publish(t, ctx, lookaheadStored([]uint64{100, 201}, nil, seqTokens(1, 8), [][]uint32{{5}, {50}}))

	keys := h.requestKeys(t, ctx, append(seqTokens(1, 8), 70), nil)
	require.Len(t, keys, 2)
	require.Equal(t, 1, h.matchedBlocks(t, ctx, keys))
}

// lookaheadImageFeatures returns the request-side features of
// lookaheadImagePrompt, whose image placeholder covers tokens [4, 8), for the
// lookahead window vLLM hashes.
func lookaheadImageFeatures(image string, numTokens int) []*kvblock.BlockExtraFeatures {
	return kvblock.ComputeBlockExtraFeaturesWithLookahead(
		map[string][]string{"image": {image}},
		map[string][]kvblock.PlaceholderRange{"image": {{Offset: 4, Length: 4}}},
		lookaheadBlockSize, numTokens-1, 1)
}

// lookaheadImageStored is a vLLM event for four text tokens followed by an
// image over four placeholder tokens. vLLM hashes block 0 over tokens 0..4, so
// it lists the image on block 0 at offset block_size and on block 1 at 0.
func lookaheadImageStored(hashes []uint64, image string) map[string]any {
	tokens := append(seqTokens(1, 4), 99, 99, 99, 99)
	stored := lookaheadStored(hashes, nil, tokens, [][]uint32{{99}, {10}})
	stored["extra_keys"] = []any{
		[]any{[]any{image, lookaheadBlockSize}},
		[]any{[]any{image, 0}},
	}
	return stored
}

// lookaheadImagePrompt is the request matching lookaheadImageStored.
func lookaheadImagePrompt() []uint32 {
	return append(seqTokens(1, 4), 99, 99, 99, 99, 10)
}

// An image that starts at a block boundary is in vLLM's hash of the block
// before it, so a request with the same image matches both blocks and one
// that changes only the image matches none.
func TestVLLMLookaheadMMItemAtBlockBoundary(t *testing.T) {
	ctx := context.Background()
	h := newLookaheadHarness(t, ctx)

	h.publish(t, ctx, lookaheadImageStored([]uint64{100, 101}, "img"))

	tokens := lookaheadImagePrompt()
	keys := h.requestKeys(t, ctx, tokens, lookaheadImageFeatures("img", len(tokens)))
	require.Len(t, keys, 2)
	require.Equal(t, 2, h.matchedBlocks(t, ctx, keys))

	other := h.requestKeys(t, ctx, tokens, lookaheadImageFeatures("other-img", len(tokens)))
	require.Len(t, other, 2)
	require.Zero(t, h.matchedBlocks(t, ctx, other),
		"vLLM's block 0 hash covers the image, so changing only the image misses block 0 too")
}

// Two prompts that differ only in an image starting at a block boundary have
// different block 0 hashes in vLLM. Removing the first prompt's blocks must
// leave the second prompt's blocks cached.
func TestVLLMLookaheadBoundaryImagesDoNotShareABlock(t *testing.T) {
	ctx := context.Background()
	h := newLookaheadHarness(t, ctx)

	h.publish(t, ctx,
		lookaheadImageStored([]uint64{100, 101}, "img-a"),
		lookaheadImageStored([]uint64{200, 201}, "img-b"),
		map[string]any{"type": "BlockRemoved", "block_hashes": []uint64{100, 101}, "medium": "GPU"},
	)

	tokens := lookaheadImagePrompt()
	first := h.requestKeys(t, ctx, tokens, lookaheadImageFeatures("img-a", len(tokens)))
	require.Zero(t, h.matchedBlocks(t, ctx, first), "the first image's blocks were removed")
	second := h.requestKeys(t, ctx, tokens, lookaheadImageFeatures("img-b", len(tokens)))
	require.Len(t, second, 2)
	require.Equal(t, 2, h.matchedBlocks(t, ctx, second), "the second image's blocks are still cached")
}

// Lookahead over more than one token is skipped: plain keys would alias
// blocks that differ in their lookahead tokens.
func TestVLLMUnsupportedLookaheadIsNotIndexed(t *testing.T) {
	ctx := context.Background()
	h := newLookaheadHarness(t, ctx)

	h.publish(t, ctx, lookaheadStored([]uint64{100, 201}, nil, seqTokens(1, 8), [][]uint32{{5, 6}, {50, 51}}))

	_, ok := h.pool.CacheFormats().Get(lookaheadPod)
	require.False(t, ok)
	plain, err := h.tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, seqTokens(1, 8), lookaheadModel, nil)
	require.NoError(t, err)
	require.Zero(t, h.matchedBlocks(t, ctx, plain))
}

// Without lookahead_token_ids, vLLM events keep plain keys.
func TestVLLMWithoutLookaheadKeepsPlainKeys(t *testing.T) {
	ctx := context.Background()
	h := newLookaheadHarness(t, ctx)

	h.publish(t, ctx, lookaheadStored([]uint64{100, 201}, nil, seqTokens(1, 8), nil))

	format, ok := h.pool.CacheFormats().Get(lookaheadPod)
	require.True(t, ok)
	require.False(t, format.Bigram)
	plain, err := h.tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, seqTokens(1, 8), lookaheadModel, nil)
	require.NoError(t, err)
	require.Equal(t, 2, h.matchedBlocks(t, ctx, plain))
}

// vLLM sends group_idx on every store. A lookahead block smaller than the
// canonical block is still a whole bigram page, so its store is indexed and
// its children resolve their parent.
func TestVLLMLookaheadGroupStoreSmallerThanCanonicalBlock(t *testing.T) {
	ctx := context.Background()
	h := newLookaheadHarnessWithCanonicalBlock(t, ctx, 4*lookaheadBlockSize)

	parent := lookaheadStored([]uint64{100}, nil, seqTokens(1, 4), [][]uint32{{5}})
	child := lookaheadStored([]uint64{101}, uint64(100), seqTokens(5, 8), [][]uint32{{9}})
	for _, event := range []map[string]any{parent, child} {
		event["group_idx"] = 0
		event["kv_cache_spec_kind"] = "full_attention"
	}
	h.publish(t, ctx, parent, child)

	require.True(t, h.indexer.CacheFormat(lookaheadPod).LookaheadHashed)
	keys := h.requestKeys(t, ctx, seqTokens(1, 9), nil)
	require.Len(t, keys, 2)
	require.Equal(t, 2, h.matchedBlocks(t, ctx, keys))
}

// LMCache's connectors publish stores without lookahead_token_ids. One of them
// on a pod whose engine hashes lookahead tokens leaves the pod's format alone,
// so the engine's own blocks keep matching.
func TestVLLMLookaheadFormatSurvivesPlainStore(t *testing.T) {
	ctx := context.Background()
	h := newLookaheadHarness(t, ctx)

	h.publish(t, ctx, lookaheadStored([]uint64{100, 101}, nil, seqTokens(1, 8), [][]uint32{{5}, {9}}))
	for i, medium := range []string{"CPU", "GPU"} {
		plain := lookaheadStored([]uint64{uint64(900 + i)}, nil, seqTokens(201, 204), nil)
		delete(plain, "lookahead_token_ids")
		plain["medium"] = medium
		h.publish(t, ctx, plain)
	}

	require.True(t, h.indexer.CacheFormat(lookaheadPod).LookaheadHashed)
	keys := h.requestKeys(t, ctx, seqTokens(1, 9), nil)
	require.Len(t, keys, 2)
	require.Equal(t, 2, h.matchedBlocks(t, ctx, keys))
}
