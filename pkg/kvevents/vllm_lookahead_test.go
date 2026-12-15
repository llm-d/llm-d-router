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

	tp, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{
		BlockSizeTokens: lookaheadBlockSize,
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

// With lookahead, vLLM lists an image whose placeholder starts right at a
// block boundary on the block before it too, at offset block_size. The request
// side taints a page with the items over its own positions, so both blocks
// still match.
func TestVLLMLookaheadMMItemAtBlockBoundary(t *testing.T) {
	ctx := context.Background()
	h := newLookaheadHarness(t, ctx)

	stored := lookaheadStored([]uint64{100, 101}, nil, seqTokens(1, 8), [][]uint32{{5}, {9}})
	stored["extra_keys"] = []any{
		[]any{[]any{"img", lookaheadBlockSize}},
		[]any{[]any{"img", 0}},
	}
	h.publish(t, ctx, stored)

	tokens := seqTokens(1, 9)
	features := kvblock.ComputeBlockExtraFeatures(
		map[string][]string{"image": {"img"}},
		map[string][]kvblock.PlaceholderRange{"image": {{Offset: 4, Length: 4}}},
		lookaheadBlockSize, len(tokens)-1)
	keys := h.requestKeys(t, ctx, tokens, features)
	require.Len(t, keys, 2)
	require.Equal(t, 2, h.matchedBlocks(t, ctx, keys))

	other := kvblock.ComputeBlockExtraFeatures(
		map[string][]string{"image": {"other-img"}},
		map[string][]kvblock.PlaceholderRange{"image": {{Offset: 4, Length: 4}}},
		lookaheadBlockSize, len(tokens)-1)
	require.Equal(t, 1, h.matchedBlocks(t, ctx, h.requestKeys(t, ctx, tokens, other)),
		"a different image matches only the text block before it")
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
