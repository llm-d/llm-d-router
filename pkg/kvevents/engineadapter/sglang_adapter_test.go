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

package engineadapter //nolint:testpackage // Tests access unexported functions

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/vmihailenco/msgpack/v5"
	"k8s.io/utils/ptr"
)

// TestSGLangShardingKey tests the sharding key extraction.
func TestSGLangShardingKey(t *testing.T) {
	adapter := NewSGLangAdapter()
	assert.Equal(t, "pod-123", adapter.ShardingKey(&kvevents.RawMessage{Topic: "kv@pod-123@llama-2-7b"}))
	assert.Equal(t, "fallback", adapter.ShardingKey(&kvevents.RawMessage{Topic: "fallback"}))
}

func TestSGLangParseMessage_TokenIDs(t *testing.T) {
	for name, tc := range map[string]struct {
		tokens        any
		want          []uint32
		wantErr       string
		testMap       bool
		wantLookahead *uint32
	}{
		"plain":   {tokens: []uint32{11, 22}, want: []uint32{11, 22}},
		"bigrams": {tokens: [][]uint32{{11, 22}, {22, 33}}, want: []uint32{11, 22}, testMap: true, wantLookahead: ptr.To(uint32(33))},
		"empty":   {tokens: []uint32{}, want: []uint32{}},
		"clamped plain": {
			tokens: []any{int64(-1), uint64(math.MaxUint32) + 1},
			want:   []uint32{0, math.MaxUint32},
		},
		"clamped bigrams": {
			tokens:        [][]any{{int64(-1), uint64(math.MaxUint32) + 1}, {uint64(math.MaxUint32) + 1, int64(-1)}},
			want:          []uint32{0, math.MaxUint32},
			wantLookahead: ptr.To(uint32(0)),
		},
		"nil":        {tokens: nil, wantErr: "token_ids is not an array"},
		"non-array":  {tokens: "invalid", wantErr: "token_ids is not an array"},
		"short pair": {tokens: [][]uint32{{1}}, wantErr: "token_ids[0]"},
		"long pair":  {tokens: [][]uint32{{1, 2, 3}}, wantErr: "token_ids[0]"},
		"non-integer second": {
			tokens: [][]any{{1, "invalid"}}, wantErr: "token_ids[0]: unsupported numeric type",
		},
		"plain then pair":       {tokens: []any{1, []uint32{2, 3}}, wantErr: "token_ids[1]"},
		"pair then plain":       {tokens: []any{[]uint32{1, 2}, 3}, wantErr: "token_ids[1]"},
		"non-overlapping pairs": {tokens: [][]uint32{{1, 2}, {3, 4}}, wantErr: "does not overlap"},
	} {
		encodings := []string{"array"}
		if tc.testMap {
			encodings = append(encodings, "map")
		}
		for _, encoding := range encodings {
			t.Run(name+"/"+encoding, func(t *testing.T) {
				var event any = []any{eventTagBlockStored, []uint64{100}, nil, tc.tokens, 2, nil, "GPU"}
				if encoding == "map" {
					event = map[string]any{
						"type": eventTagBlockStored, "block_hashes": []uint64{100},
						"token_ids": tc.tokens, "block_size": 2, "medium": "GPU",
					}
				}
				payload, err := msgpack.Marshal([]any{0.0, []any{event}, nil})
				require.NoError(t, err)
				_, _, batch, err := NewSGLangAdapter().ParseMessage(&kvevents.RawMessage{Payload: payload})
				if tc.wantErr != "" {
					require.ErrorContains(t, err, tc.wantErr)
					return
				}
				require.NoError(t, err)
				require.Len(t, batch.Events, 1)
				stored, ok := batch.Events[0].(*kvevents.BlockStoredEvent)
				require.True(t, ok)
				require.Equal(t, tc.want, stored.Tokens)
				require.Equal(t, tc.wantLookahead, stored.LookaheadToken)
				require.Equal(t, 2, stored.BlockSize)
			})
		}
	}
}

func TestDecodeSGLangTokenIDs_PairWireEncoding(t *testing.T) {
	for name, payload := range map[string][]byte{
		"array16 pair": {0x91, 0xdc, 0, 2, 11, 22},
		"array32 pair": {0x91, 0xdd, 0, 0, 0, 2, 11, 22},
	} {
		t.Run(name, func(t *testing.T) {
			tokens, lookahead, err := decodeSGLangTokenIDs(msgpack.NewDecoder(bytes.NewReader(payload)))
			require.NoError(t, err)
			require.Equal(t, []uint32{11}, tokens)
			require.NotNil(t, lookahead)
			require.Equal(t, uint32(22), *lookahead)
		})
	}
}

func TestSGLangBigramEventsMatchRequestKeys(t *testing.T) {
	server := miniredis.RunT(t)
	for name, config := range map[string]*kvblock.IndexConfig{
		"memory":     kvblock.DefaultIndexConfig(),
		"cost-aware": {CostAwareMemoryConfig: &kvblock.CostAwareMemoryIndexConfig{Size: "16MiB", NumCounters: 1000}},
		"redis":      {RedisConfig: &kvblock.RedisIndexConfig{Address: server.Addr()}},
	} {
		t.Run(name, func(t *testing.T) {
			testSGLangBigramEventIndex(t, config)
		})
	}
}

func testSGLangBigramEventIndex(t *testing.T, indexConfig *kvblock.IndexConfig) {
	t.Helper()
	ctx := context.Background()
	processor, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{BlockSizeTokens: 1})
	require.NoError(t, err)
	config, err := kvcache.NewDefaultConfig()
	require.NoError(t, err)
	config.KVBlockIndexConfig = indexConfig
	indexer, err := kvcache.NewKVCacheIndexer(ctx, config, processor)
	require.NoError(t, err)
	index := indexer.KVBlockIndex()
	poolConfig := kvevents.DefaultConfig()
	poolConfig.Concurrency = 1
	pool, err := kvevents.NewPool(poolConfig, index, processor, NewSGLangAdapter())
	require.NoError(t, err)
	indexer.SetCacheFormats(pool.CacheFormats())
	pool.Start(ctx)
	defer pool.Shutdown(ctx)

	for _, event := range []any{
		[]any{eventTagBlockStored, []uint64{100}, nil, [][]uint32{{11, 22}, {22, 33}}, 2, nil, "GPU"},
		[]any{eventTagBlockStored, []uint64{101}, uint64(100), [][]uint32{{33, 44}, {44, 55}}, 2, nil, "GPU"},
	} {
		payload, err := msgpack.Marshal([]any{0.0, []any{event}, nil})
		require.NoError(t, err)
		pool.AddTask(&kvevents.RawMessage{Topic: "kv@pod-1@test-model", Payload: payload})
	}

	requestKeys, err := indexer.ComputeBlockKeysForFormat(ctx, []uint32{11, 22, 33, 44, 55}, "test-model", nil,
		kvblock.CacheFormat{Bigram: true, BlockSize: 2})
	require.NoError(t, err)
	require.Len(t, requestKeys, 2)
	// Wait on the request-key lookup, not on the engine-key mapping. The Redis
	// index writes both in one non-transactional pipeline, so another
	// connection can see the engine-key mapping before the pod entry.
	var matches map[kvblock.BlockHash][]kvblock.PodEntry
	require.Eventually(t, func() bool {
		var err error
		matches, err = index.Lookup(ctx, requestKeys, nil)
		return err == nil && len(matches[requestKeys[1]]) == 1
	}, time.Second, time.Millisecond)
	for _, key := range requestKeys {
		require.Len(t, matches[key], 1)
		require.Equal(t, "pod-1", matches[key][0].PodIdentifier)
	}

	payload, err := msgpack.Marshal([]any{0.0, []any{[]any{
		eventTagBlockStored, []uint64{102}, nil, [][]uint32{{11, 22}, {22, 44}}, 2, nil, "GPU",
	}}, nil})
	require.NoError(t, err)
	pool.AddTask(&kvevents.RawMessage{Topic: "kv@pod-2@test-model", Payload: payload})
	require.Eventually(t, func() bool {
		_, ok := pool.CacheFormats().Get("pod-2")
		return ok
	}, time.Second, time.Millisecond)
	format := indexer.CacheFormat("pod-2")
	keys, err := indexer.ComputeBlockKeysForFormat(ctx, []uint32{11, 22, 44}, "test-model", nil, format)
	require.NoError(t, err)
	podMatches, err := indexer.MatchBlockKeys(ctx, keys, nil)
	require.NoError(t, err)
	require.Len(t, podMatches, 1)
	require.Equal(t, 1, podMatches["pod-2"].MatchedBlocks)
	keys, err = indexer.ComputeBlockKeysForFormat(ctx, []uint32{11, 22}, "test-model", nil, format)
	require.NoError(t, err)
	podMatches, err = indexer.MatchBlockKeys(ctx, keys, nil)
	require.NoError(t, err)
	require.Empty(t, podMatches)

	payload, err = msgpack.Marshal([]any{0.0, []any{[]any{eventTagBlockRemoved, []uint64{101}, "GPU"}}, nil})
	require.NoError(t, err)
	pool.AddTask(&kvevents.RawMessage{Topic: "kv@pod-1@test-model", Payload: payload})
	require.Eventually(t, func() bool {
		matches, err := index.Lookup(ctx, requestKeys, nil)
		return err == nil && len(matches[requestKeys[0]]) == 1 && len(matches[requestKeys[1]]) == 0
	}, time.Second, time.Millisecond)
	payload, err = msgpack.Marshal([]any{0.0, []any{[]any{"AllBlocksCleared"}}, nil})
	require.NoError(t, err)
	pool.AddTask(&kvevents.RawMessage{Topic: "kv@pod-1@test-model", Payload: payload})
	require.Eventually(t, func() bool {
		matches, err := index.Lookup(ctx, requestKeys, nil)
		return err == nil && len(matches) == 0
	}, time.Second, time.Millisecond)
}

// TestSGLangSingleTokenPageChainMatchesRequestKeys replays a conversation as
// SGLang publishes it with page_size 1: one map-encoded BlockStored per radix
// node, one signed hash per token, each node chaining from the last page of the
// node before it. Node boundaries fall mid canonical block.
func TestSGLangSingleTokenPageChainMatchesRequestKeys(t *testing.T) {
	server := miniredis.RunT(t)
	for name, config := range map[string]*kvblock.IndexConfig{
		"memory":     kvblock.DefaultIndexConfig(),
		"cost-aware": {CostAwareMemoryConfig: &kvblock.CostAwareMemoryIndexConfig{Size: "16MiB", NumCounters: 1000}},
		"redis":      {RedisConfig: &kvblock.RedisIndexConfig{Address: server.Addr()}},
	} {
		t.Run(name, func(t *testing.T) {
			testSGLangSingleTokenPageChain(t, config)
		})
	}
}

// newSGLangPool starts a single-worker pool with the SGLang adapter, so
// messages are applied in the order they are queued.
func newSGLangPool(
	t *testing.T, canonical int, indexConfig *kvblock.IndexConfig,
) (*kvevents.Pool, kvblock.Index, kvblock.TokenProcessor) {
	t.Helper()
	ctx := context.Background()
	processor, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{BlockSizeTokens: canonical})
	require.NoError(t, err)
	config, err := kvcache.NewDefaultConfig()
	require.NoError(t, err)
	config.KVBlockIndexConfig = indexConfig
	indexer, err := kvcache.NewKVCacheIndexer(ctx, config, processor)
	require.NoError(t, err)
	poolConfig := kvevents.DefaultConfig()
	poolConfig.Concurrency = 1
	pool, err := kvevents.NewPool(poolConfig, indexer.KVBlockIndex(), processor, NewSGLangAdapter())
	require.NoError(t, err)
	pool.Start(ctx)
	t.Cleanup(func() { pool.Shutdown(ctx) })
	return pool, indexer.KVBlockIndex(), processor
}

func testSGLangSingleTokenPageChain(t *testing.T, indexConfig *kvblock.IndexConfig) {
	t.Helper()
	ctx := context.Background()
	pool, index, processor := newSGLangPool(t, 16, indexConfig)

	conversation := make([]uint32, 300)
	for i := range conversation {
		conversation[i] = uint32(i + 1) //#nosec G115 -- test data
	}
	// SGLang publishes hashes as signed 64-bit integers.
	pageHash := func(position int) int64 { return int64(position) - 150 }
	publish := func(event map[string]any) {
		payload, err := msgpack.Marshal([]any{0.0, []any{event}, 0})
		require.NoError(t, err)
		pool.AddTask(&kvevents.RawMessage{Topic: "kv@pod-1@test-model", Payload: payload})
	}
	pageHashes := func(start, end int) []any {
		hashes := make([]any, 0, end-start)
		for position := start; position < end; position++ {
			hashes = append(hashes, pageHash(position))
		}
		return hashes
	}
	store := func(start, end int) {
		event := map[string]any{
			"type":         "BlockStored",
			"block_hashes": pageHashes(start, end),
			"token_ids":    conversation[start:end],
			"block_size":   1,
			"medium":       "GPU",
		}
		if start > 0 {
			event["parent_block_hash"] = pageHash(start - 1)
		}
		publish(event)
	}
	indexedPrefix := func() int {
		requestKeys, err := processor.TokensToKVBlockKeys(kvblock.EmptyBlockHash, conversation, "test-model", nil)
		require.NoError(t, err)
		matches, err := index.Lookup(ctx, requestKeys, nil)
		if err != nil {
			return -1
		}
		for i, key := range requestKeys {
			if len(matches[key]) == 0 {
				return i
			}
		}
		return len(requestKeys)
	}

	// Turn 1 prompt, turn 1 output, turn 2.
	store(0, 100)
	store(100, 180)
	store(180, 300)
	require.Eventually(t, func() bool { return indexedPrefix() == 18 }, time.Second, time.Millisecond)

	// Evicting the last node takes the block it completed over tokens 176..179.
	publish(map[string]any{"type": "BlockRemoved", "block_hashes": pageHashes(180, 300), "medium": "GPU"})
	require.Eventually(t, func() bool { return indexedPrefix() == 11 }, time.Second, time.Millisecond)
}

// TestSGLangRecordedSingleTokenPageSession replays KV events recorded from an
// SGLang server with page_size 1 serving Qwen/Qwen2.5-1.5B-Instruct: a
// four-turn chat, two branches off earlier turns and a chat whose prompts start
// shorter than three canonical blocks. The recording interleaves the published
// payloads with the requests, each carrying its prompt tokens and the
// cached_tokens the engine reported for it. Before each request the index must
// hold the same number of leading canonical blocks for the pod.
func TestSGLangRecordedSingleTokenPageSession(t *testing.T) {
	const model = "Qwen/Qwen2.5-1.5B-Instruct"
	raw, err := os.ReadFile("testdata/sglang_page_size_1_session.json")
	require.NoError(t, err)
	var recording []struct {
		Pod            string   `json:"pod"`
		Payload        []byte   `json:"payload"`
		Request        string   `json:"request"`
		PromptTokenIDs []uint32 `json:"prompt_token_ids"`
		CachedTokens   int      `json:"cached_tokens"`
	}
	require.NoError(t, json.Unmarshal(raw, &recording))

	for _, canonical := range []int{16, 64} {
		t.Run(fmt.Sprintf("canonical-%d", canonical), func(t *testing.T) {
			ctx := context.Background()
			pool, index, processor := newSGLangPool(t, canonical, kvblock.DefaultIndexConfig())
			indexedPrefix := func(pod string, tokens []uint32) int {
				requestKeys, err := processor.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, model, nil)
				require.NoError(t, err)
				if len(requestKeys) == 0 {
					return 0
				}
				matches, err := index.Lookup(ctx, requestKeys, nil)
				if err != nil {
					return 0
				}
				for i, key := range requestKeys {
					if !slices.ContainsFunc(matches[key], func(entry kvblock.PodEntry) bool {
						return entry.PodIdentifier == pod
					}) {
						return i
					}
				}
				return len(requestKeys)
			}
			// processed waits for the worker to reach a marker store queued
			// behind every recorded payload.
			markers := 0
			processed := func() {
				markers++
				tokens := make([]uint32, canonical)
				tokens[0] = uint32(markers) //#nosec G115 -- test data
				payload, err := msgpack.Marshal([]any{0.0, []any{map[string]any{
					"type": "BlockStored", "block_hashes": []any{int64(markers)}, "token_ids": tokens,
					"block_size": canonical, "medium": "GPU",
				}}, 0})
				require.NoError(t, err)
				pool.AddTask(&kvevents.RawMessage{Topic: "kv@marker@" + model, Payload: payload})
				require.Eventually(t, func() bool { return indexedPrefix("marker", tokens) == 1 },
					10*time.Second, time.Millisecond)
			}

			for _, entry := range recording {
				if entry.Request == "" {
					pool.AddTask(&kvevents.RawMessage{Topic: "kv@" + entry.Pod + "@" + model, Payload: entry.Payload})
					continue
				}
				processed()
				assert.Equal(t, entry.CachedTokens/canonical, indexedPrefix(entry.Pod, entry.PromptTokenIDs),
					"%s: %d prompt tokens, engine cached %d", entry.Request, len(entry.PromptTokenIDs), entry.CachedTokens)
			}
		})
	}
}

// TestSGLangParseMessage_Valid tests full message parsing through the SGLang adapter.
func TestSGLangParseMessage_Valid(t *testing.T) {
	adapter := NewSGLangAdapter()

	// SGLang format: 7 fields (no lora_name, no extra_keys)
	blockStoredEvent := []any{
		"BlockStored",
		[]any{uint64(100), uint64(101)},
		uint64(99),
		[]uint32{1, 2, 3},
		16,
		nil,
		"GPU",
	}

	batch := []any{
		1234567890.0,
		[]any{blockStoredEvent},
		3,
	}
	payload, err := msgpack.Marshal(batch)
	require.NoError(t, err)

	msg := &kvevents.RawMessage{
		Topic:    "kv@pod-1@llama-2-7b",
		Sequence: 42,
		Payload:  payload,
	}

	podID, modelName, eventBatch, err := adapter.ParseMessage(msg)
	require.NoError(t, err)
	assert.Equal(t, "pod-1", podID)
	assert.Equal(t, "llama-2-7b", modelName)
	require.NotNil(t, eventBatch.DataParallelRank)
	assert.Equal(t, 3, *eventBatch.DataParallelRank)
	assert.Len(t, eventBatch.Events, 1)

	blockStored, ok := eventBatch.Events[0].(*kvevents.BlockStoredEvent)
	require.True(t, ok)
	assert.Equal(t, []uint64{100, 101}, blockStored.BlockHashes)
	assert.Equal(t, uint64(99), blockStored.ParentHash)
}

// TestSGLangParseMessage_ModelOnlyTopic tests a per-pod subscription whose
// topic names the model alone.
func TestSGLangParseMessage_ModelOnlyTopic(t *testing.T) {
	payload, err := msgpack.Marshal([]any{
		1234567890.0,
		[]any{[]any{"BlockStored", []any{uint64(100)}, uint64(99), []uint32{1, 2, 3}, 16, nil, "GPU"}},
		0,
	})
	require.NoError(t, err)

	podID, modelName, _, err := NewSGLangAdapter().ParseMessage(&kvevents.RawMessage{
		Topic:          "kv@llama-2-7b",
		SourceEndpoint: "10.0.0.5:5556",
		Payload:        payload,
	})
	require.NoError(t, err)
	assert.Equal(t, "10.0.0.5:5556", podID)
	assert.Equal(t, "llama-2-7b", modelName)
}

// TestSGLangParseMessage_InvalidPayload tests error handling for invalid msgpack data.
func TestSGLangParseMessage_InvalidPayload(t *testing.T) {
	adapter := NewSGLangAdapter()

	msg := &kvevents.RawMessage{
		Topic:   "kv@pod-1@model",
		Payload: []byte{0xFF, 0xFF, 0xFF},
	}

	_, _, _, err := adapter.ParseMessage(msg)
	assert.Error(t, err)
}

// TestSGLangBlockStored_FullFields tests decoding with all 9 fields (same as vLLM).
func TestSGLangBlockStored_FullFields(t *testing.T) {
	event := []any{
		"BlockStored",
		[]any{uint64(100), uint64(101)},
		uint64(99),
		[]uint32{1, 2, 3},
		16,
		nil,
		"gpu",
		nil,
		nil,
	}

	rawBytes, err := msgpack.Marshal(event)
	require.NoError(t, err)

	result, err := decodeSGLangEvent(rawBytes)
	require.NoError(t, err)
	require.NotNil(t, result)

	blockStored, ok := result.(*kvevents.BlockStoredEvent)
	require.True(t, ok)
	assert.Equal(t, []uint64{100, 101}, blockStored.BlockHashes)
	assert.Equal(t, uint64(99), blockStored.ParentHash)
	assert.Equal(t, []uint32{1, 2, 3}, blockStored.Tokens)
	assert.Equal(t, 16, blockStored.BlockSize)
	assert.Equal(t, "gpu", blockStored.DeviceTier)
	assert.Nil(t, blockStored.LoraID)
	assert.Nil(t, blockStored.LoraName)
	assert.Nil(t, blockStored.ExtraKeys)
}

// TestSGLangBlockStored_WithLoraName tests decoding a 9-field array event carrying lora_name
// after cache_salt and session_id (sgl-project/sglang#42455).
func TestSGLangBlockStored_WithLoraName(t *testing.T) {
	event := []any{
		"BlockStored",
		[]any{uint64(100), uint64(101)},
		uint64(99),
		[]uint32{1, 2, 3},
		16,
		nil,
		"gpu",
		"salt-1",
		"session-1",
		"sql-lora",
	}

	rawBytes, err := msgpack.Marshal(event)
	require.NoError(t, err)

	result, err := decodeSGLangEvent(rawBytes)
	require.NoError(t, err)
	require.NotNil(t, result)

	blockStored, ok := result.(*kvevents.BlockStoredEvent)
	require.True(t, ok)
	assert.Equal(t, []uint64{100, 101}, blockStored.BlockHashes)
	assert.Equal(t, uint64(99), blockStored.ParentHash)
	assert.Equal(t, []uint32{1, 2, 3}, blockStored.Tokens)
	assert.Equal(t, 16, blockStored.BlockSize)
	assert.Equal(t, "gpu", blockStored.DeviceTier)
	assert.Nil(t, blockStored.LoraID)
	require.NotNil(t, blockStored.LoraName)
	assert.Equal(t, "sql-lora", *blockStored.LoraName)
	assert.Nil(t, blockStored.ExtraKeys)
	require.NotNil(t, blockStored.SessionID)
	assert.Equal(t, "session-1", *blockStored.SessionID)
}

// TestSGLangBlockStoredNegativeHashPreservesBits verifies the signed hash
// representation emitted by SGLang survives adapter conversion.
func TestSGLangBlockStoredNegativeHashPreservesBits(t *testing.T) {
	hash := int64(-987654321987654321)
	parentHash := int64(-1234567890123456789)

	// MessagePack: ["BlockStored", [-987654321987654321],
	// -1234567890123456789, [1], 1, nil, "GPU"].
	rawEvent := []byte{
		0x97, // array of 7
		0xab, 'B', 'l', 'o', 'c', 'k', 'S', 't', 'o', 'r', 'e', 'd',
		0x91, 0xd3, 0xf2, 0x4b, 0x25, 0xa0, 0x81, 0x0b, 0xed, 0x4f,
		0xd3, 0xee, 0xdd, 0xef, 0x0b, 0x82, 0x16, 0x7e, 0xeb,
		0x91, 0x01,
		0x01,
		0xc0,
		0xa3, 'G', 'P', 'U',
	}

	event, err := decodeSGLangEvent(rawEvent)
	require.NoError(t, err)

	blockStored, ok := event.(*kvevents.BlockStoredEvent)
	require.True(t, ok)
	assert.Equal(t, []uint64{uint64(hash)}, blockStored.BlockHashes) // #nosec G115 -- preserve signed hash bit pattern in test expectation
	assert.Equal(t, uint64(parentHash), blockStored.ParentHash)      // #nosec G115 -- preserve signed hash bit pattern in test expectation
}

// TestSGLangBlockStored_7Fields tests decoding with 7 fields (no lora_name, no extra_keys).
func TestSGLangBlockStored_7Fields(t *testing.T) {
	event := []any{
		"BlockStored",
		[]any{uint64(300), uint64(301)},
		uint64(299),
		[]uint32{7, 8, 9},
		64,
		nil,   // lora_id
		"GPU", // medium
	}

	rawBytes, err := msgpack.Marshal(event)
	require.NoError(t, err)

	result, err := decodeSGLangEvent(rawBytes)
	require.NoError(t, err, "SGLang 7-field format should decode successfully")
	require.NotNil(t, result)

	blockStored, ok := result.(*kvevents.BlockStoredEvent)
	require.True(t, ok)
	assert.Equal(t, []uint64{300, 301}, blockStored.BlockHashes)
	assert.Equal(t, uint64(299), blockStored.ParentHash)
	assert.Equal(t, []uint32{7, 8, 9}, blockStored.Tokens)
	assert.Equal(t, "GPU", blockStored.DeviceTier)
	assert.Nil(t, blockStored.LoraID)
	assert.Nil(t, blockStored.LoraName, "SGLang does not send lora_name")
	assert.Nil(t, blockStored.ExtraKeys, "SGLang does not send extra_keys")
}

// TestSGLangBlockStored_MinimalFields tests decoding with only the minimum required fields.
func TestSGLangBlockStored_MinimalFields(t *testing.T) {
	// 7 fields (the current minimum): tag + block_hashes + parent + tokens +
	// block_size + lora_id + medium, with lora_id and medium set to nil.
	event := []any{
		"BlockStored",
		[]any{uint64(400)},
		uint64(399),
		[]uint32{10, 11},
		128,
		nil,
		nil,
	}

	rawBytes, err := msgpack.Marshal(event)
	require.NoError(t, err)

	result, err := decodeSGLangEvent(rawBytes)
	require.NoError(t, err, "minimal 7-field BlockStored should decode successfully")
	require.NotNil(t, result)

	blockStored, ok := result.(*kvevents.BlockStoredEvent)
	require.True(t, ok)
	assert.Equal(t, []uint64{400}, blockStored.BlockHashes)
	assert.Equal(t, uint64(399), blockStored.ParentHash)
	assert.Equal(t, []uint32{10, 11}, blockStored.Tokens)
	assert.Equal(t, 128, blockStored.BlockSize)
	assert.Equal(t, "", blockStored.DeviceTier, "medium should default to empty")
	assert.Nil(t, blockStored.LoraID)
	assert.Nil(t, blockStored.LoraName)
	assert.Nil(t, blockStored.ExtraKeys)
}

// TestSGLangBlockStored_TooFewFields tests that fewer than minimum fields returns an error.
func TestSGLangBlockStored_TooFewFields(t *testing.T) {
	event := []any{
		"BlockStored",
		[]any{uint64(500)},
		uint64(499),
		[]uint32{1},
	}

	rawBytes, err := msgpack.Marshal(event)
	require.NoError(t, err)

	_, err = decodeSGLangEvent(rawBytes)
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "need at least")
}

// TestSGLangBlockRemoved_FullFields tests decoding with all 3 fields.
func TestSGLangBlockRemoved_FullFields(t *testing.T) {
	medium := "cpu"
	event := []any{
		"BlockRemoved",
		[]any{uint64(200), uint64(201), uint64(202)},
		&medium,
	}

	rawBytes, err := msgpack.Marshal(event)
	require.NoError(t, err)

	result, err := decodeSGLangEvent(rawBytes)
	require.NoError(t, err)
	require.NotNil(t, result)

	blockRemoved, ok := result.(*kvevents.BlockRemovedEvent)
	require.True(t, ok)
	assert.Equal(t, []uint64{200, 201, 202}, blockRemoved.BlockHashes)
	assert.Equal(t, "cpu", blockRemoved.DeviceTier)
}

// TestSGLangBlockRemoved_NilMedium tests decoding with medium set to nil.
func TestSGLangBlockRemoved_NilMedium(t *testing.T) {
	event := []any{
		"BlockRemoved",
		[]any{uint64(500), uint64(501)},
		nil,
	}

	rawBytes, err := msgpack.Marshal(event)
	require.NoError(t, err)

	result, err := decodeSGLangEvent(rawBytes)
	require.NoError(t, err, "SGLang BlockRemoved with nil medium should decode successfully")
	require.NotNil(t, result)

	blockRemoved, ok := result.(*kvevents.BlockRemovedEvent)
	require.True(t, ok)
	assert.Equal(t, []uint64{500, 501}, blockRemoved.BlockHashes)
	assert.Equal(t, "", blockRemoved.DeviceTier, "medium should default to empty")
}

// TestSGLangAllBlocksCleared tests decoding a valid AllBlocksCleared event.
func TestSGLangAllBlocksCleared(t *testing.T) {
	event := []any{"AllBlocksCleared"}

	rawBytes, err := msgpack.Marshal(event)
	require.NoError(t, err)

	result, err := decodeSGLangEvent(rawBytes)
	require.NoError(t, err)
	require.NotNil(t, result)

	_, ok := result.(*kvevents.AllBlocksClearedEvent)
	require.True(t, ok, "expected AllBlocksClearedEvent")
}

// TestSGLangParseMessage_MapEncodedBlockStored verifies the map encoding emitted
// by SGLang since sgl-project/sglang#37482 dropped msgspec array_like=True:
// events arrive as field-name maps with the tag under "type". The event has a
// parent, so its salt is already carried by the parent's request key and no
// extra keys are emitted.
func TestSGLangParseMessage_MapEncodedBlockStored(t *testing.T) {
	adapter := NewSGLangAdapter()

	blockStoredEvent := map[string]any{
		"type":              "BlockStored",
		"block_hashes":      []any{uint64(100), uint64(101)},
		"parent_block_hash": uint64(99),
		"token_ids":         []uint32{1, 2, 3},
		"block_size":        16,
		"lora_id":           nil,
		"medium":            "GPU",
		"cache_salt":        "some-salt",
		"session_id":        "some-session",
	}
	payload, err := msgpack.Marshal([]any{1234567890.0, []any{blockStoredEvent}, 3})
	require.NoError(t, err)

	podID, modelName, eventBatch, err := adapter.ParseMessage(&kvevents.RawMessage{
		Topic:   "kv@pod-1@llama-2-7b",
		Payload: payload,
	})
	require.NoError(t, err)
	assert.Equal(t, "pod-1", podID)
	assert.Equal(t, "llama-2-7b", modelName)
	require.Len(t, eventBatch.Events, 1)

	blockStored, ok := eventBatch.Events[0].(*kvevents.BlockStoredEvent)
	require.True(t, ok)
	assert.Equal(t, []uint64{100, 101}, blockStored.BlockHashes)
	assert.Equal(t, uint64(99), blockStored.ParentHash)
	assert.Equal(t, []uint32{1, 2, 3}, blockStored.Tokens)
	assert.Equal(t, 16, blockStored.BlockSize)
	assert.Equal(t, "GPU", blockStored.DeviceTier)
	assert.Nil(t, blockStored.LoraID)
	assert.Nil(t, blockStored.ExtraKeys)
	require.NotNil(t, blockStored.SessionID)
	assert.Equal(t, "some-session", *blockStored.SessionID)
}

// TestSGLangParseMessage_MapEncodedBlockStored_WithLoraName verifies map-encoded
// BlockStored carrying lora_name decodes LoraName.
func TestSGLangParseMessage_MapEncodedBlockStored_WithLoraName(t *testing.T) {
	adapter := NewSGLangAdapter()

	blockStoredEvent := map[string]any{
		"type":              "BlockStored",
		"block_hashes":      []any{uint64(100), uint64(101)},
		"parent_block_hash": uint64(99),
		"token_ids":         []uint32{1, 2, 3},
		"block_size":        16,
		"lora_id":           nil,
		"medium":            "GPU",
		"cache_salt":        "some-salt",
		"session_id":        "some-session",
		"lora_name":         "sql-lora",
	}
	payload, err := msgpack.Marshal([]any{1234567890.0, []any{blockStoredEvent}, 3})
	require.NoError(t, err)

	_, _, eventBatch, err := adapter.ParseMessage(&kvevents.RawMessage{
		Topic:   "kv@pod-1@llama-2-7b",
		Payload: payload,
	})
	require.NoError(t, err)
	require.Len(t, eventBatch.Events, 1)

	blockStored, ok := eventBatch.Events[0].(*kvevents.BlockStoredEvent)
	require.True(t, ok)
	assert.Nil(t, blockStored.LoraID)
	require.NotNil(t, blockStored.LoraName)
	assert.Equal(t, "sql-lora", *blockStored.LoraName)
}

// TestSGLangParseMessage_MapEncodedBlockStored_CacheSaltAtRoot verifies that a
// salted event starting at the sequence root carries the salt in the first
// block's extra keys, matching vLLM's extra_keys layout and the request-side
// fold in preciseprefixcache.
func TestSGLangParseMessage_MapEncodedBlockStored_CacheSaltAtRoot(t *testing.T) {
	adapter := NewSGLangAdapter()

	blockStoredEvent := map[string]any{
		"type":         "BlockStored",
		"block_hashes": []any{uint64(100), uint64(101)},
		"token_ids":    []uint32{1, 2, 3, 4},
		"block_size":   2,
		"medium":       "GPU",
		"cache_salt":   "tenant-a",
	}
	payload, err := msgpack.Marshal([]any{1234567890.0, []any{blockStoredEvent}, nil})
	require.NoError(t, err)

	_, _, eventBatch, err := adapter.ParseMessage(&kvevents.RawMessage{
		Topic:   "kv@pod-1@m",
		Payload: payload,
	})
	require.NoError(t, err)
	require.Len(t, eventBatch.Events, 1)

	blockStored, ok := eventBatch.Events[0].(*kvevents.BlockStoredEvent)
	require.True(t, ok)
	assert.Equal(t, uint64(0), blockStored.ParentHash)
	assert.Equal(t, [][]any{{kvblock.CacheSaltKey("tenant-a")}, nil}, blockStored.ExtraKeys)
}

// TestSGLangBlockStored_PositionalSaltMetadataIgnored verifies that a positional
// event carrying the {"cache_salt": ...} metadata slot (sgl-project/sglang#30827,
// before #37482) still decodes, without reading its salt.
func TestSGLangBlockStored_PositionalSaltMetadataIgnored(t *testing.T) {
	adapter := NewSGLangAdapter()

	event := []any{
		"BlockStored", []any{uint64(1)}, nil, []uint32{1, 2}, 2, nil, "GPU",
		map[string]any{"cache_salt": "tenant-a"},
	}
	payload, err := msgpack.Marshal([]any{0.0, []any{event}, nil})
	require.NoError(t, err)

	_, _, eventBatch, err := adapter.ParseMessage(&kvevents.RawMessage{
		Topic:   "kv@pod-1@m",
		Payload: payload,
	})
	require.NoError(t, err)
	require.Len(t, eventBatch.Events, 1)

	blockStored, ok := eventBatch.Events[0].(*kvevents.BlockStoredEvent)
	require.True(t, ok)
	assert.Equal(t, []uint64{1}, blockStored.BlockHashes)
	assert.Nil(t, blockStored.ExtraKeys)
}

// TestSGLangParseMessage_MapEncodedBlockStored_RealCaptureTwoBlocks replays a
// map-encoded BlockStored event captured from a live engine: two dense
// 64-token blocks with no parent hash and no LoRA.
func TestSGLangParseMessage_MapEncodedBlockStored_RealCaptureTwoBlocks(t *testing.T) {
	adapter := NewSGLangAdapter()

	// Captured payload; the leading 8-byte ZMQ sequence frame is not part of
	// RawMessage.Payload and has already been stripped.
	payload, err := os.ReadFile("testdata/sglang_encoded_kvevent")
	require.NoError(t, err)

	podID, modelName, eventBatch, err := adapter.ParseMessage(&kvevents.RawMessage{
		Topic:   "kv@10.128.6.102:8000@Qwen/Qwen2.5-0.5B-Instruct",
		Payload: payload,
	})

	require.NoError(t, err)
	assert.Equal(t, "10.128.6.102:8000", podID)
	assert.Equal(t, "Qwen/Qwen2.5-0.5B-Instruct", modelName)
	require.Len(t, eventBatch.Events, 1)
	require.NotNil(t, eventBatch.DataParallelRank)
	assert.Equal(t, 0, *eventBatch.DataParallelRank)

	blockStored, ok := eventBatch.Events[0].(*kvevents.BlockStoredEvent)
	require.True(t, ok)
	assert.Equal(t, []uint64{16196034758909408104, 9213906022183458822}, blockStored.BlockHashes)
	assert.Equal(t, uint64(0), blockStored.ParentHash)
	rawTokens, err := os.ReadFile("testdata/sglang_encoded_kvevent_tokens")
	require.NoError(t, err)
	var wantTokens []uint32
	for s := range strings.SplitSeq(strings.TrimSpace(string(rawTokens)), ",") {
		n, err := strconv.ParseUint(s, 10, 32)
		require.NoError(t, err)
		wantTokens = append(wantTokens, uint32(n))
	}
	assert.Equal(t, wantTokens, blockStored.Tokens)
	assert.Equal(t, 64, blockStored.BlockSize)
	assert.Equal(t, "GPU", blockStored.DeviceTier)
	assert.Nil(t, blockStored.LoraID)
	assert.Nil(t, blockStored.ExtraKeys)
}

// TestSGLangParseMessage_MapEncodedBlockRemovedAndCleared covers the remaining
// map-encoded event kinds, mixed with an array-encoded event in one batch.
func TestSGLangParseMessage_MapEncodedBlockRemovedAndCleared(t *testing.T) {
	adapter := NewSGLangAdapter()

	removed := map[string]any{
		"type":         "BlockRemoved",
		"block_hashes": []any{uint64(100)},
		"medium":       "CPU",
	}
	cleared := map[string]any{"type": "AllBlocksCleared"}
	arrayStored := []any{
		"BlockStored", []any{uint64(7)}, nil, []uint32{9}, 1, nil, "GPU",
	}
	payload, err := msgpack.Marshal([]any{1234567890.0, []any{removed, cleared, arrayStored}, nil})
	require.NoError(t, err)

	_, _, eventBatch, err := adapter.ParseMessage(&kvevents.RawMessage{
		Topic:   "kv@pod-1@m",
		Payload: payload,
	})
	require.NoError(t, err)
	require.Len(t, eventBatch.Events, 3)

	blockRemoved, ok := eventBatch.Events[0].(*kvevents.BlockRemovedEvent)
	require.True(t, ok)
	assert.Equal(t, []uint64{100}, blockRemoved.BlockHashes)
	assert.Equal(t, "CPU", blockRemoved.DeviceTier)

	_, ok = eventBatch.Events[1].(*kvevents.AllBlocksClearedEvent)
	require.True(t, ok)

	_, ok = eventBatch.Events[2].(*kvevents.BlockStoredEvent)
	require.True(t, ok)
}

// TestSGLangMapEncodedErrors pins the error behavior for malformed
// map-encoded events: each failure mode reports a distinct, actionable error.
func TestSGLangMapEncodedErrors(t *testing.T) {
	adapter := NewSGLangAdapter()

	for name, tc := range map[string]struct {
		event   any
		wantErr string
	}{
		"unknown tag": {
			event:   map[string]any{"type": "SomethingNew"},
			wantErr: "unknown event tag: SomethingNew",
		},
		"missing tag": {
			event:   map[string]any{"block_hashes": []any{uint64(1)}},
			wantErr: `missing the "type" tag`,
		},
		"non-string tag": {
			event:   map[string]any{"type": 7},
			wantErr: "is not a string",
		},
		"non-string cache_salt": {
			event: map[string]any{
				"type":         "BlockStored",
				"block_hashes": []any{uint64(1)},
				"token_ids":    []uint32{1},
				"block_size":   1,
				"cache_salt":   7,
			},
			wantErr: "cache_salt is not a string",
		},
	} {
		t.Run(name, func(t *testing.T) {
			payload, err := msgpack.Marshal([]any{0.0, []any{tc.event}, nil})
			require.NoError(t, err, name)
			_, _, _, err = adapter.ParseMessage(&kvevents.RawMessage{
				Topic:   "kv@pod-1@m",
				Payload: payload,
			})
			require.ErrorContains(t, err, tc.wantErr, name)
		})
	}
}

// TestSGLangUnknownTag tests error handling for unknown event tags.
func TestSGLangUnknownTag(t *testing.T) {
	event := []any{"UnknownEventType", "some", "data"}

	rawBytes, err := msgpack.Marshal(event)
	require.NoError(t, err)

	result, err := decodeSGLangEvent(rawBytes)
	assert.Error(t, err)
	assert.Nil(t, result)
	assert.Contains(t, err.Error(), "unknown event tag")
}

func TestSGLangParseMessage_BoundedUnknownField(t *testing.T) {
	var nested any = nil
	for range maxDecodeDepth + 1 {
		nested = []any{nested}
	}
	payload, err := msgpack.Marshal([]any{0.0, []any{map[string]any{
		"type":       eventTagAllBlocksCleared,
		"cache_salt": nested,
	}}, nil})
	require.NoError(t, err)
	_, _, _, err = NewSGLangAdapter().ParseMessage(&kvevents.RawMessage{Payload: payload})
	require.ErrorContains(t, err, "depth")
}

func BenchmarkParseSGLangMessage_RealCapture(b *testing.B) {
	payload, err := os.ReadFile("testdata/sglang_encoded_kvevent")
	require.NoError(b, err)
	adapter := NewSGLangAdapter()
	message := &kvevents.RawMessage{Topic: "kv@pod@model", Payload: payload}
	b.ReportAllocs()
	b.SetBytes(int64(len(payload)))
	b.ResetTimer()
	for range b.N {
		if _, _, _, err := adapter.ParseMessage(message); err != nil {
			b.Fatal(err)
		}
	}
}

func decodeSGLangEvent(payload []byte) (kvevents.GenericEvent, error) {
	return decodeTypedEventFromDecoder(msgpack.NewDecoder(bytes.NewReader(payload)), &sglangWireSchema)
}

func TestSGLangParseMessage_EngineSchema(t *testing.T) {
	stored := []any{eventTagBlockStored, []uint64{1}, nil, []uint32{2}, 1, nil, "GPU"}
	for name, event := range map[string]any{
		"array trailing fields": append(stored, nil, "session", nil, "unused", -1),
		"map engine fields": map[string]any{
			"type": eventTagBlockStored, "block_hashes": []uint64{1},
			"token_ids": []uint32{2}, "block_size": 1, "medium": "GPU",
			"extra_keys": "unused", "group_idx": -1,
			"session_id": "session",
		},
	} {
		t.Run(name, func(t *testing.T) {
			payload, err := msgpack.Marshal([]any{1.0, []any{event}, nil, "publisher"})
			require.NoError(t, err)
			_, _, batch, err := NewSGLangAdapter().ParseMessage(&kvevents.RawMessage{Payload: payload})
			require.NoError(t, err)
			session := "session"
			require.Equal(t, []kvevents.GenericEvent{&kvevents.BlockStoredEvent{
				SessionID:   &session,
				BlockHashes: []uint64{1}, Tokens: []uint32{2}, BlockSize: 1, DeviceTier: "GPU",
			}}, batch.Events)
		})
	}
}

func TestEngineSchemas_BlockRemoved(t *testing.T) {
	t.Parallel()

	for engine, adapter := range map[string]kvevents.EngineAdapter{
		"SGLang": NewSGLangAdapter(),
		"vLLM":   NewVLLMAdapter(),
	} {
		t.Run(engine, func(t *testing.T) {
			t.Parallel()
			for _, encoding := range []string{"array", "map tag first", "map tag last"} {
				t.Run(encoding, func(t *testing.T) {
					t.Parallel()
					var buffer bytes.Buffer
					encoder := msgpack.NewEncoder(&buffer)
					require.NoError(t, encoder.EncodeArrayLen(3))
					require.NoError(t, encoder.EncodeFloat64(1))
					require.NoError(t, encoder.EncodeArrayLen(1))
					if encoding == "array" {
						require.NoError(t, encoder.Encode([]any{eventTagBlockRemoved, []uint64{1}, "GPU", 7}))
					} else {
						require.NoError(t, encoder.EncodeMapLen(4))
						names := []string{"type", "block_hashes", "medium", "group_idx"}
						if encoding == "map tag last" {
							names = []string{"block_hashes", "medium", "group_idx", "type"}
						}
						values := map[string]any{"type": eventTagBlockRemoved, "block_hashes": []uint64{1}, "medium": "GPU", "group_idx": 7}
						for _, name := range names {
							require.NoError(t, encoder.EncodeString(name))
							require.NoError(t, encoder.Encode(values[name]))
						}
					}
					require.NoError(t, encoder.EncodeNil())
					_, _, batch, err := adapter.ParseMessage(&kvevents.RawMessage{Payload: buffer.Bytes()})
					require.NoError(t, err)
					require.Len(t, batch.Events, 1)
					group := 7
					var groupIdx *int
					if engine == "vLLM" {
						groupIdx = &group
					}
					require.Equal(t, &kvevents.BlockRemovedEvent{
						BlockHashes: []uint64{1}, DeviceTier: "GPU", GroupIdx: groupIdx,
					}, batch.Events[0])
				})
			}
		})
	}
}

func TestSGLangParseMessage_InvalidFields(t *testing.T) {
	for name, event := range map[string]any{
		"stored omitted medium":  []any{eventTagBlockStored, []uint64{1}, nil, []uint32{2}, 1, nil},
		"removed omitted medium": []any{eventTagBlockRemoved, []uint64{1}},
		"invalid hash":           []any{eventTagBlockRemoved, []any{true}, nil},
		"invalid tokens":         map[string]any{"type": eventTagBlockStored, "block_hashes": []uint64{1}, "token_ids": "bad", "block_size": 1},
		"missing block size":     map[string]any{"type": eventTagBlockStored, "block_hashes": []uint64{1}, "token_ids": []uint32{2}},
	} {
		t.Run(name, func(t *testing.T) {
			payload, err := msgpack.Marshal([]any{0.0, []any{event}, nil})
			require.NoError(t, err)
			_, _, _, err = NewSGLangAdapter().ParseMessage(&kvevents.RawMessage{Payload: payload})
			require.Error(t, err)
		})
	}
	payload, err := msgpack.Marshal([]any{0.0, []any{}})
	require.NoError(t, err)
	_, _, _, err = NewSGLangAdapter().ParseMessage(&kvevents.RawMessage{Payload: payload})
	require.Error(t, err)
}

func TestSGLangParseMessage_MapTagOrder(t *testing.T) {
	for _, tagFirst := range []bool{true, false} {
		var buffer bytes.Buffer
		encoder := msgpack.NewEncoder(&buffer)
		require.NoError(t, encoder.EncodeArrayLen(3))
		require.NoError(t, encoder.EncodeFloat64(1))
		require.NoError(t, encoder.EncodeArrayLen(1))
		require.NoError(t, encoder.EncodeMapLen(5))
		names := []string{"block_hashes", "token_ids", "block_size", "extra_keys", "type"}
		if tagFirst {
			names = []string{"type", "block_hashes", "token_ids", "block_size", "extra_keys"}
		}
		values := map[string]any{"type": eventTagBlockStored, "block_hashes": []uint64{1}, "token_ids": []uint32{2}, "block_size": 1, "extra_keys": 42}
		for _, name := range names {
			require.NoError(t, encoder.EncodeString(name))
			require.NoError(t, encoder.Encode(values[name]))
		}
		require.NoError(t, encoder.EncodeNil())
		_, _, batch, err := NewSGLangAdapter().ParseMessage(&kvevents.RawMessage{Payload: buffer.Bytes()})
		require.NoError(t, err)
		require.Equal(t, []kvevents.GenericEvent{&kvevents.BlockStoredEvent{
			BlockHashes: []uint64{1}, Tokens: []uint32{2}, BlockSize: 1,
		}}, batch.Events)
	}
}

func TestSGLangCacheSaltMapFieldOrder(t *testing.T) {
	for _, tagFirst := range []bool{true, false} {
		var buffer bytes.Buffer
		encoder := msgpack.NewEncoder(&buffer)
		require.NoError(t, encoder.EncodeMapLen(5))
		if tagFirst {
			require.NoError(t, encoder.EncodeString("type"))
			require.NoError(t, encoder.EncodeString(eventTagBlockStored))
		}
		for _, field := range []struct {
			name  string
			value any
		}{
			{"cache_salt", "tenant-a"},
			{"block_hashes", []uint64{1, 2}},
			{"token_ids", []uint32{1, 2}},
			{"block_size", 1},
		} {
			require.NoError(t, encoder.EncodeString(field.name))
			require.NoError(t, encoder.Encode(field.value))
		}
		if !tagFirst {
			require.NoError(t, encoder.EncodeString("type"))
			require.NoError(t, encoder.EncodeString(eventTagBlockStored))
		}
		event, err := decodeSGLangEvent(buffer.Bytes())
		require.NoError(t, err)
		stored, ok := event.(*kvevents.BlockStoredEvent)
		require.True(t, ok)
		require.Equal(t, [][]any{{kvblock.CacheSaltKey("tenant-a")}, nil}, stored.ExtraKeys)
	}
}

func TestSGLangCacheSalt_EndToEndIndexParity(t *testing.T) {
	t.Parallel()

	const (
		canonicalBlockSize = 16
		podID              = "pod-a"
	)

	tokens := make([]uint32, 64)
	for i := range tokens {
		tokens[i] = uint32(100 + i) //nolint:gosec // small fixed loop bound
	}

	ingest := func(t *testing.T, idx kvblock.Index, tp kvblock.TokenProcessor, event map[string]any) {
		t.Helper()
		payload, err := msgpack.Marshal([]any{1.0, []any{event}, nil})
		require.NoError(t, err)
		pod, model, batch, err := NewSGLangAdapter().ParseMessage(&kvevents.RawMessage{
			Topic:   "kv@" + podID + "@base-model",
			Payload: payload,
		})
		require.NoError(t, err)
		consumer := kvevents.NewIndexConsumer(idx, tp)
		require.NoError(t, consumer.ProcessEvents(t.Context(), kvevents.EventSource{
			Endpoint:  pod,
			ModelName: model,
		}, batch))
	}

	countMatched := func(t *testing.T, idx kvblock.Index, keys []kvblock.BlockHash) int {
		t.Helper()
		found, err := idx.Lookup(t.Context(), keys, nil)
		require.NoError(t, err)
		matched := 0
		for _, k := range keys {
			if len(found[k]) == 0 {
				break
			}
			matched++
		}
		return matched
	}

	t.Run("one_to_many_salted_text_only", func(t *testing.T) {
		t.Parallel()
		idx, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
		require.NoError(t, err)
		tp, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{
			BlockSizeTokens: canonicalBlockSize,
			HashSeed:        "test",
		})
		require.NoError(t, err)

		ingest(t, idx, tp, map[string]any{
			"type":         eventTagBlockStored,
			"block_hashes": []uint64{3000},
			"token_ids":    tokens,
			"block_size":   64,
			"cache_salt":   "tenant-a",
		})

		saltedKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "base-model",
			[]*kvblock.BlockExtraFeatures{{CacheSalt: "tenant-a"}, nil, nil, nil})
		require.NoError(t, err)
		assert.Equal(t, 4, countMatched(t, idx, saltedKeys))

		wrongSaltKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "base-model",
			[]*kvblock.BlockExtraFeatures{{CacheSalt: "tenant-b"}, nil, nil, nil})
		require.NoError(t, err)
		assert.Equal(t, 0, countMatched(t, idx, wrongSaltKeys))
	})

	t.Run("salt_equals_lora_name", func(t *testing.T) {
		t.Parallel()
		idx, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
		require.NoError(t, err)
		tp, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{
			BlockSizeTokens: canonicalBlockSize,
			HashSeed:        "test",
		})
		require.NoError(t, err)

		ingest(t, idx, tp, map[string]any{
			"type":         eventTagBlockStored,
			"block_hashes": []uint64{4000, 4001, 4002, 4003},
			"token_ids":    tokens,
			"block_size":   16,
			"lora_name":    "adapter-x",
			"cache_salt":   "adapter-x",
		})

		saltedKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "adapter-x",
			[]*kvblock.BlockExtraFeatures{{CacheSalt: "adapter-x"}, nil, nil, nil})
		require.NoError(t, err)
		assert.Equal(t, 4, countMatched(t, idx, saltedKeys))

		unsaltedKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "adapter-x", nil)
		require.NoError(t, err)
		assert.Equal(t, 0, countMatched(t, idx, unsaltedKeys))
	})
}
