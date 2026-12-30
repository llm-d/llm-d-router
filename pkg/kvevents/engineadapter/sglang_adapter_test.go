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

// TestSGLangParseMessage_OwnerTopicSuffix: SGLang appends "/owner/<sha256 hexdigest>"
// to the KV-event topic (config.topic in python/sglang/srt/managers/scheduler_components/kv_events_publisher.py).
func TestSGLangParseMessage_OwnerTopicSuffix(t *testing.T) {
	const hex64 = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
	payload, err := msgpack.Marshal([]any{
		1234567890.0,
		[]any{[]any{"BlockStored", []any{uint64(100)}, uint64(99), []uint32{1, 2, 3}, 16, nil, "GPU"}},
		0,
	})
	require.NoError(t, err)

	tests := []struct {
		name      string
		topic     string
		endpoint  string
		wantPod   string
		wantModel string
	}{
		{"pod_and_model_topic_strips_suffix", "kv@pod-1@Qwen/Qwen3-8B/owner/" + hex64, "", "pod-1", "Qwen/Qwen3-8B"},
		{"model_only_topic_strips_suffix", "kv@Qwen/Qwen3-8B/owner/" + hex64, "10.0.0.5:5557", "10.0.0.5:5557", "Qwen/Qwen3-8B"},
		{"model_only_topic_without_endpoint_unchanged", "kv@Qwen/Qwen3-8B/owner/" + hex64, "", "kv@Qwen/Qwen3-8B/owner/" + hex64, ""},
		{"plain_topic_unchanged", "kv@pod-1@Qwen/Qwen3-8B", "", "pod-1", "Qwen/Qwen3-8B"},
		{"uppercase_hex_unchanged", "kv@pod-1@m/owner/" + strings.ToUpper(hex64), "", "pod-1", "m/owner/" + strings.ToUpper(hex64)},
		{"hex_63_chars_unchanged", "kv@pod-1@m/owner/" + hex64[:63], "", "pod-1", "m/owner/" + hex64[:63]},
		{"hex_65_chars_unchanged", "kv@pod-1@m/owner/" + hex64 + "0", "", "pod-1", "m/owner/" + hex64 + "0"},
		{"non_hex_chars_unchanged", "kv@pod-1@m/owner/" + strings.Repeat("g", 64), "", "pod-1", "m/owner/" + strings.Repeat("g", 64)},
		{"suffix_only_model_without_slash_unchanged", "kv@pod-1@owner/" + hex64, "", "pod-1", "owner/" + hex64},
		{"suffix_only_model_never_strips_to_empty", "kv@pod-1@/owner/" + hex64, "", "pod-1", "/owner/" + hex64},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			podID, modelName, _, err := NewSGLangAdapter().ParseMessage(&kvevents.RawMessage{
				Topic:          tc.topic,
				SourceEndpoint: tc.endpoint,
				Payload:        payload,
			})
			require.NoError(t, err)
			assert.Equal(t, tc.wantPod, podID)
			assert.Equal(t, tc.wantModel, modelName)
		})
	}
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

// The positional metadata slot in SGLang v0.5.18 and v0.5.19 carries cache_salt.
func TestSGLangBlockStored_PositionalSaltMetadata(t *testing.T) {
	adapter := NewSGLangAdapter()
	parse := func(t *testing.T, metadata map[string]any) (kvevents.EventBatch, error) {
		t.Helper()
		event := []any{eventTagBlockStored, []uint64{1}, nil, []uint32{1, 2}, 2, nil, "GPU", metadata}
		payload, err := msgpack.Marshal([]any{0.0, []any{event}, nil})
		require.NoError(t, err)
		_, _, batch, err := adapter.ParseMessage(&kvevents.RawMessage{Topic: "kv@pod-1@m", Payload: payload})
		return batch, err
	}

	var nested any = true
	for range maxDecodeDepth - 2 {
		nested = []any{nested}
	}
	for _, tc := range []struct {
		name     string
		metadata map[string]any
		wantKeys [][]any
	}{
		{"salt_with_unknown_field", map[string]any{"cache_salt": "tenant-a", "unknown": nested}, [][]any{{kvblock.CacheSaltKey("tenant-a")}}},
		{"nil_salt", map[string]any{"cache_salt": nil}, nil},
		{"missing_salt", map[string]any{"other": 1}, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			batch, err := parse(t, tc.metadata)
			require.NoError(t, err)
			require.Len(t, batch.Events, 1)
			stored, ok := batch.Events[0].(*kvevents.BlockStoredEvent)
			require.True(t, ok)
			assert.Equal(t, []uint64{1}, stored.BlockHashes)
			assert.Equal(t, tc.wantKeys, stored.ExtraKeys)
		})
	}

	t.Run("non_string_salt", func(t *testing.T) {
		_, err := parse(t, map[string]any{"cache_salt": 7})
		require.ErrorContains(t, err, "cache_salt is not a string")
	})
	t.Run("unknown_field_exceeds_depth", func(t *testing.T) {
		_, err := parse(t, map[string]any{"unknown": []any{nested}})
		require.ErrorContains(t, err, "maximum nesting depth")
	})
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
		"map_valued_cache_salt": {
			event: map[string]any{
				"type":         eventTagBlockStored,
				"block_hashes": []uint64{1},
				"token_ids":    []uint32{1},
				"block_size":   1,
				"cache_salt":   map[string]string{"cache_salt": "tenant-a"},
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
	return decodeTypedEventFromDecoder(msgpack.NewDecoder(bytes.NewReader(payload)), &sglangWireSchema, nil)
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
				SessionID:    &session,
				BlockHashes:  []uint64{1},
				Tokens:       []uint32{2},
				BlockSize:    1,
				DeviceTier:   "GPU",
				MaskMMTokens: true,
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
			BlockHashes: []uint64{1}, Tokens: []uint32{2}, BlockSize: 1, MaskMMTokens: true,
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

	ingest := func(t *testing.T, idx kvblock.Index, tp kvblock.TokenProcessor, event any) {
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

	metadata := map[string]string{"cache_salt": "tenant-a"}
	for name, stores := range map[string][][]any{
		"positional_metadata_salt": {
			{eventTagBlockStored, []uint64{3100}, nil, tokens, len(tokens), nil, "GPU", metadata},
		},
		"positional_root_and_child": {
			{eventTagBlockStored, []uint64{3100}, nil, tokens[:32], 32, nil, "GPU", metadata},
			{eventTagBlockStored, []uint64{3101}, uint64(3100), tokens[32:], 32, nil, "GPU", metadata},
		},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			idx, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
			require.NoError(t, err)
			tp, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{
				BlockSizeTokens: canonicalBlockSize,
				HashSeed:        "test",
			})
			require.NoError(t, err)

			for _, store := range stores {
				ingest(t, idx, tp, store)
			}

			for _, salt := range []string{"tenant-a", "tenant-b", ""} {
				features := []*kvblock.BlockExtraFeatures{{CacheSalt: salt}, nil, nil, nil}
				keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "base-model", features)
				require.NoError(t, err)
				require.Len(t, keys, 4)
				want := 0
				if salt == "tenant-a" {
					want = len(keys)
				}
				assert.Equal(t, want, countMatched(t, idx, keys), "salt %q", salt)
			}
		})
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

func TestSGLangParseMessage_MMRoutingSpans(t *testing.T) {
	t.Parallel()

	const (
		sentinel62A uint64 = 1_000_000 + (0x1234_5678_9abc << 12)
		sentinel62B uint64 = 1_000_000 + (0xdead_beef_cafe << 12)
		// Sentinel above MM_PAD_SHIFT_VALUE that still fits in uint32 (2^-30 case).
		sentinelLow uint64 = 1_000_042
	)
	scopedSalt := kvblock.ComposeSGLangMMCacheSalt("tenant-a", []string{"img-a", "img-b"})

	t.Run("spans_and_canonical_token_masking", func(t *testing.T) {
		t.Parallel()
		event := map[string]any{
			"type":               eventTagBlockStored,
			"block_hashes":       []uint64{10, 11},
			"token_ids":          []any{uint64(1), uint64(2), sentinel62A, sentinelLow, sentinel62A, sentinel62B, uint64(7), uint64(8)},
			"block_size":         4,
			"medium":             "GPU",
			"cache_salt":         "sglang-mm-v1:aaaa",
			"request_cache_salt": scopedSalt,
			"mm_routing_spans": []any{
				[]any{[]any{2, 2, "img-a"}},
				[]any{[]any{0, 1, "img-a"}, []any{1, 1, "img-b"}},
			},
		}
		payload, err := msgpack.Marshal([]any{1.0, []any{event}, nil})
		require.NoError(t, err)
		_, _, batch, err := NewSGLangAdapter().ParseMessage(&kvevents.RawMessage{Payload: payload})
		require.NoError(t, err)
		require.Len(t, batch.Events, 1)
		stored, ok := batch.Events[0].(*kvevents.BlockStoredEvent)
		require.True(t, ok)
		assert.True(t, stored.MaskMMTokens)
		assert.Equal(t, []uint32{
			1, 2, kvblock.CanonicalMMToken, kvblock.CanonicalMMToken,
			kvblock.CanonicalMMToken, kvblock.CanonicalMMToken, 7, 8,
		}, stored.Tokens)
		assert.Equal(t, [][]any{
			{[]any{"img-a", 2, 2}, kvblock.CacheSaltKey(scopedSalt)},
			{[]any{"img-a", -1, 1}, []any{"img-b", 1, 1}},
		}, stored.ExtraKeys)
	})

	t.Run("different_labels_at_block_boundary_start_new_item", func(t *testing.T) {
		t.Parallel()
		// Block 0 ends with img-a reaching block end (2+2 == 4). Block 1 starts
		// at 0 with img-b, so block 1 must emit offset 0 (not -1).
		event := map[string]any{
			"type":         eventTagBlockStored,
			"block_hashes": []uint64{20, 21},
			"token_ids":    []any{uint64(1), uint64(2), sentinel62A, sentinel62A, sentinel62B, sentinel62B, uint64(7), uint64(8)},
			"block_size":   4,
			"mm_routing_spans": []any{
				[]any{[]any{2, 2, "img-a"}},
				[]any{[]any{0, 2, "img-b"}},
			},
		}
		payload, err := msgpack.Marshal([]any{1.0, []any{event}, nil})
		require.NoError(t, err)
		_, _, batch, err := NewSGLangAdapter().ParseMessage(&kvevents.RawMessage{Payload: payload})
		require.NoError(t, err)
		stored := batch.Events[0].(*kvevents.BlockStoredEvent)
		assert.Equal(t, [][]any{
			{[]any{"img-a", 2, 2}},
			{[]any{"img-b", 0, 2}},
		}, stored.ExtraKeys)
	})

	t.Run("same_label_not_reaching_block_end_is_new_item", func(t *testing.T) {
		t.Parallel()
		event := map[string]any{
			"type":         eventTagBlockStored,
			"block_hashes": []uint64{30, 31},
			"token_ids":    []any{sentinel62A, sentinel62A, uint64(3), uint64(4), sentinel62A, sentinel62A, uint64(7), uint64(8)},
			"block_size":   4,
			"mm_routing_spans": []any{
				[]any{[]any{0, 2, "img-a"}},
				[]any{[]any{0, 2, "img-a"}},
			},
		}
		payload, err := msgpack.Marshal([]any{1.0, []any{event}, nil})
		require.NoError(t, err)
		_, _, batch, err := NewSGLangAdapter().ParseMessage(&kvevents.RawMessage{Payload: payload})
		require.NoError(t, err)
		stored := batch.Events[0].(*kvevents.BlockStoredEvent)
		assert.Equal(t, [][]any{
			{[]any{"img-a", 0, 2}},
			{[]any{"img-a", 0, 2}},
		}, stored.ExtraKeys)
	})

	t.Run("child_event_offset_zero_marks_continuation_and_omits_salt", func(t *testing.T) {
		t.Parallel()
		event := map[string]any{
			"type":               eventTagBlockStored,
			"block_hashes":       []uint64{41},
			"parent_block_hash":  uint64(40),
			"token_ids":          []any{sentinel62A, sentinel62A, uint64(3), uint64(4)},
			"block_size":         4,
			"cache_salt":         "sglang-mm-v1:aaaa",
			"request_cache_salt": scopedSalt,
			"mm_routing_spans":   []any{[]any{[]any{0, 2, "img-a"}}},
		}
		payload, err := msgpack.Marshal([]any{1.0, []any{event}, nil})
		require.NoError(t, err)
		_, _, batch, err := NewSGLangAdapter().ParseMessage(&kvevents.RawMessage{Payload: payload})
		require.NoError(t, err)
		stored := batch.Events[0].(*kvevents.BlockStoredEvent)
		assert.Equal(t, [][]any{{[]any{"img-a", -1, 2}}}, stored.ExtraKeys)
	})

	t.Run("invalid_mm_routing_spans_and_request_cache_salt", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name    string
			event   map[string]any
			wantErr string
		}{
			{
				name: "spans_not_array",
				event: map[string]any{
					"type": eventTagBlockStored, "block_hashes": []uint64{1}, "token_ids": []uint32{1, 2}, "block_size": 2,
					"mm_routing_spans": "bad",
				},
				wantErr: "mm_routing_spans is not an array",
			},
			{
				name: "block_entry_not_array",
				event: map[string]any{
					"type": eventTagBlockStored, "block_hashes": []uint64{1}, "token_ids": []uint32{1, 2}, "block_size": 2,
					"mm_routing_spans": []any{"bad"},
				},
				wantErr: "mm_routing_spans[0] is not an array",
			},
			{
				name: "wrong_tuple_length",
				event: map[string]any{
					"type": eventTagBlockStored, "block_hashes": []uint64{1}, "token_ids": []uint32{1, 2}, "block_size": 2,
					"mm_routing_spans": []any{[]any{[]any{0, 2}}},
				},
				wantErr: "expected 3-element tuple",
			},
			{
				name: "negative_start",
				event: map[string]any{
					"type": eventTagBlockStored, "block_hashes": []uint64{1}, "token_ids": []uint32{1, 2}, "block_size": 2,
					"mm_routing_spans": []any{[]any{[]any{-1, 2, "img"}}},
				},
				wantErr: "start must be non-negative",
			},
			{
				name: "zero_length",
				event: map[string]any{
					"type": eventTagBlockStored, "block_hashes": []uint64{1}, "token_ids": []uint32{1, 2}, "block_size": 2,
					"mm_routing_spans": []any{[]any{[]any{0, 0, "img"}}},
				},
				wantErr: "length must be positive",
			},
			{
				name: "non_string_label",
				event: map[string]any{
					"type": eventTagBlockStored, "block_hashes": []uint64{1}, "token_ids": []uint32{1, 2}, "block_size": 2,
					"mm_routing_spans": []any{[]any{[]any{0, 2, 123}}},
				},
				wantErr: "label is not a string",
			},
			{
				name: "non_string_request_cache_salt",
				event: map[string]any{
					"type": eventTagBlockStored, "block_hashes": []uint64{1}, "token_ids": []uint32{1, 2}, "block_size": 2,
					"request_cache_salt": 42,
				},
				wantErr: "request_cache_salt is not a string",
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				payload, err := msgpack.Marshal([]any{1.0, []any{tc.event}, nil})
				require.NoError(t, err)
				_, _, _, err = NewSGLangAdapter().ParseMessage(&kvevents.RawMessage{Payload: payload})
				require.ErrorContains(t, err, tc.wantErr)
			})
		}
	})
}

func TestSGLangParseMessage_RequestCacheSaltScoping(t *testing.T) {
	t.Parallel()

	scopedSalt := kvblock.ComposeSGLangMMCacheSalt("tenant-a", []string{"img-1"})
	for _, tc := range []struct {
		name      string
		cacheSalt any
		reqSalt   any
		hasReq    bool
		wantSalt  string
	}{
		{
			name:      "plain_text_salted",
			cacheSalt: "tenant-a",
			reqSalt:   "tenant-a",
			hasReq:    true,
			wantSalt:  "tenant-a",
		},
		{
			name:      "reserved_prefix_user_salt_unwrapped",
			cacheSalt: "sglang-mm-page-v1:user:sglang-mm-v1:custom",
			reqSalt:   "sglang-mm-v1:custom",
			hasReq:    true,
			wantSalt:  "sglang-mm-v1:custom",
		},
		{
			name:      "multimodal_with_scoped_salt_uses_request_salt",
			cacheSalt: "sglang-mm-v1:engine-digest",
			reqSalt:   scopedSalt,
			hasReq:    true,
			wantSalt:  scopedSalt,
		},
		{
			name:      "multimodal_with_nil_request_salt_fails_closed",
			cacheSalt: "sglang-mm-v1:engine-digest",
			reqSalt:   nil,
			hasReq:    true,
			wantSalt:  "sglang-mm-v1:engine-digest",
		},
		{
			name:      "multimodal_with_unscoped_tenant_salt_fails_closed",
			cacheSalt: "sglang-mm-v1:engine-digest",
			reqSalt:   "tenant-a",
			hasReq:    true,
			wantSalt:  "sglang-mm-v1:engine-digest",
		},
		{
			name:      "multimodal_without_request_salt_field_fails_closed",
			cacheSalt: "sglang-mm-v1:engine-digest",
			hasReq:    false,
			wantSalt:  "sglang-mm-v1:engine-digest",
		},
		{
			name:      "multimodal_with_malformed_scoped_prefix_fails_closed",
			cacheSalt: "sglang-mm-v1:engine-digest",
			reqSalt:   "llm-d-mm-v1:short",
			hasReq:    true,
			wantSalt:  "sglang-mm-v1:engine-digest",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			event := map[string]any{
				"type":         eventTagBlockStored,
				"block_hashes": []uint64{100},
				"token_ids":    []uint32{1, 2, 3, 4},
				"block_size":   4,
				"cache_salt":   tc.cacheSalt,
			}
			if tc.hasReq {
				event["request_cache_salt"] = tc.reqSalt
			}
			payload, err := msgpack.Marshal([]any{1.0, []any{event}, nil})
			require.NoError(t, err)
			_, _, batch, err := NewSGLangAdapter().ParseMessage(&kvevents.RawMessage{Payload: payload})
			require.NoError(t, err)
			stored := batch.Events[0].(*kvevents.BlockStoredEvent)
			require.Equal(t, [][]any{{kvblock.CacheSaltKey(tc.wantSalt)}}, stored.ExtraKeys)
		})
	}
}

func TestSGLangParseMessage_MultimodalSpanNormalizationAndPreservation(t *testing.T) {
	t.Parallel()

	const (
		sentinel62  uint64 = 1_000_000 + (0x1234_5678_9abc << 12)
		sentinelLow uint64 = 1_000_042
	)
	scopedSalt := kvblock.ComposeSGLangMMCacheSalt("", []string{"img-1"})

	t.Run("unlabeled_multimodal_event_preserves_all_blocks_and_tokens", func(t *testing.T) {
		t.Parallel()
		event := map[string]any{
			"type":               eventTagBlockStored,
			"block_hashes":       []uint64{10, 11, 12},
			"token_ids":          []any{uint64(1), uint64(2), uint64(3), uint64(4), sentinel62, sentinel62, uint64(7), uint64(8), uint64(9), uint64(10), uint64(11), uint64(12)},
			"block_size":         4,
			"cache_salt":         "sglang-mm-v1:aaaa",
			"request_cache_salt": scopedSalt,
		}
		payload, err := msgpack.Marshal([]any{1.0, []any{event}, nil})
		require.NoError(t, err)
		_, _, batch, err := NewSGLangAdapter().ParseMessage(&kvevents.RawMessage{Payload: payload})
		require.NoError(t, err)
		stored := batch.Events[0].(*kvevents.BlockStoredEvent)
		assert.Equal(t, []uint64{10, 11, 12}, stored.BlockHashes)
		assert.Equal(t, []uint32{1, 2, 3, 4, kvblock.CanonicalMMToken, kvblock.CanonicalMMToken, 7, 8, 9, 10, 11, 12}, stored.Tokens)
		assert.Equal(t, [][]any{{kvblock.CacheSaltKey(scopedSalt)}, nil, nil}, stored.ExtraKeys)
		assert.True(t, stored.MaskMMTokens)
	})

	t.Run("empty_label_span_dropped_without_truncating_or_masking", func(t *testing.T) {
		t.Parallel()
		event := map[string]any{
			"type":         eventTagBlockStored,
			"block_hashes": []uint64{10, 11},
			"token_ids":    []any{uint64(1), sentinel62, uint64(3), uint64(4), uint64(5), sentinelLow, uint64(7), uint64(8)},
			"block_size":   4,
			"mm_routing_spans": []any{
				[]any{[]any{1, 1, "img-1"}},
				[]any{[]any{1, 1, ""}},
			},
		}
		payload, err := msgpack.Marshal([]any{1.0, []any{event}, nil})
		require.NoError(t, err)
		_, _, batch, err := NewSGLangAdapter().ParseMessage(&kvevents.RawMessage{Payload: payload})
		require.NoError(t, err)
		stored := batch.Events[0].(*kvevents.BlockStoredEvent)
		assert.Equal(t, []uint64{10, 11}, stored.BlockHashes)
		assert.Equal(t, []uint32{1, kvblock.CanonicalMMToken, 3, 4, 5, uint32(sentinelLow), 7, 8}, stored.Tokens)
		assert.Equal(t, [][]any{{[]any{"img-1", 1, 1}}, nil}, stored.ExtraKeys)
	})

	t.Run("bigram_event_keeps_blocks_and_disables_mm_masking", func(t *testing.T) {
		t.Parallel()
		event := map[string]any{
			"type":         eventTagBlockStored,
			"block_hashes": []uint64{10, 11},
			"token_ids": [][]any{
				{uint64(1), uint64(2)},
				{uint64(2), sentinel62},
				{sentinel62, uint64(5)},
				{uint64(5), uint64(6)},
			},
			"block_size": 2,
			"cache_salt": "sglang-mm-v1:aaaa",
		}
		payload, err := msgpack.Marshal([]any{1.0, []any{event}, nil})
		require.NoError(t, err)
		_, _, batch, err := NewSGLangAdapter().ParseMessage(&kvevents.RawMessage{Payload: payload})
		require.NoError(t, err)
		stored := batch.Events[0].(*kvevents.BlockStoredEvent)
		assert.Equal(t, []uint64{10, 11}, stored.BlockHashes)
		assert.Equal(t, []uint32{1, 2, kvblock.CanonicalMMToken, 5}, stored.Tokens)
		require.NotNil(t, stored.LookaheadToken)
		assert.Equal(t, uint32(6), *stored.LookaheadToken)
		assert.False(t, stored.MaskMMTokens)
	})

	t.Run("span_count_mismatch_ignores_spans_without_panicking", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name  string
			spans []any
		}{
			{
				name: "more_span_blocks_than_hashes",
				spans: []any{
					[]any{[]any{0, 2, "img-1"}},
					[]any{[]any{0, 2, "img-1"}},
				},
			},
			{
				name:  "fewer_span_blocks_than_hashes",
				spans: []any{},
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				event := map[string]any{
					"type":             eventTagBlockStored,
					"block_hashes":     []uint64{10},
					"token_ids":        []uint32{1, 2, 3, 4},
					"block_size":       4,
					"mm_routing_spans": tc.spans,
				}
				payload, err := msgpack.Marshal([]any{1.0, []any{event}, nil})
				require.NoError(t, err)
				_, _, batch, err := NewSGLangAdapter().ParseMessage(&kvevents.RawMessage{Payload: payload})
				require.NoError(t, err)
				stored := batch.Events[0].(*kvevents.BlockStoredEvent)
				assert.Equal(t, []uint32{1, 2, 3, 4}, stored.Tokens)
				assert.Nil(t, stored.ExtraKeys)
			})
		}
	})

	t.Run("out_of_range_and_overflowing_spans_are_normalized_once", func(t *testing.T) {
		t.Parallel()
		event := map[string]any{
			"type":         eventTagBlockStored,
			"block_hashes": []uint64{10, 11},
			"token_ids":    []uint32{1, 2, 3, 4, 5, 6, 7, 8},
			"block_size":   4,
			"mm_routing_spans": []any{
				// start=2, length=10 clamps to length=2 (reaches block boundary);
				// start=4 is out of range and dropped.
				[]any{[]any{2, 10, "img-1"}, []any{4, 1, "img-dropped"}},
				// Continues from the clamped span above.
				[]any{[]any{0, 2, "img-1"}},
			},
		}
		payload, err := msgpack.Marshal([]any{1.0, []any{event}, nil})
		require.NoError(t, err)
		_, _, batch, err := NewSGLangAdapter().ParseMessage(&kvevents.RawMessage{Payload: payload})
		require.NoError(t, err)
		stored := batch.Events[0].(*kvevents.BlockStoredEvent)
		assert.Equal(t, []uint32{1, 2, kvblock.CanonicalMMToken, kvblock.CanonicalMMToken, kvblock.CanonicalMMToken, kvblock.CanonicalMMToken, 7, 8}, stored.Tokens)
		assert.Equal(t, [][]any{
			{[]any{"img-1", 2, 2}},
			{[]any{"img-1", -1, 2}},
		}, stored.ExtraKeys)
	})

	t.Run("long_str16_label_reused_across_spans", func(t *testing.T) {
		t.Parallel()
		longLabel := strings.Repeat("x", 300)
		event := map[string]any{
			"type":         eventTagBlockStored,
			"block_hashes": []uint64{10, 11},
			"token_ids":    []uint32{1, 2},
			"block_size":   1,
			"mm_routing_spans": []any{
				[]any{[]any{0, 1, longLabel}},
				[]any{[]any{0, 1, longLabel}},
			},
		}
		payload, err := msgpack.Marshal([]any{1.0, []any{event}, nil})
		require.NoError(t, err)
		_, _, batch, err := NewSGLangAdapter().ParseMessage(&kvevents.RawMessage{Payload: payload})
		require.NoError(t, err)
		stored := batch.Events[0].(*kvevents.BlockStoredEvent)
		assert.Equal(t, [][]any{
			{[]any{longLabel, 0, 1}},
			{[]any{longLabel, -1, 1}},
		}, stored.ExtraKeys)
	})
}

func TestSGLangMultimodal_EndToEndIndexParity(t *testing.T) {
	t.Parallel()

	const (
		canonicalBlockSize        = 16
		podID                     = "pod-a"
		modelName                 = "qwen-vl"
		placeholderTokenID uint32 = 151655
	)

	// Mimic SGLang's 4 repeating 62-bit pad sentinels per image plus a low
	// sentinel fitting within uint32.
	makeSentinels := func(seed uint64, n int) []any {
		out := make([]any, n)
		for i := range n {
			if i == 1 {
				out[i] = uint64(1_000_042)
				continue
			}
			out[i] = uint64(1_000_000) + ((seed + uint64(i%4)) << 20) //nolint:gosec // small loop index
		}
		return out
	}

	ingest := func(t *testing.T, consumer *kvevents.Pool, events ...map[string]any) {
		t.Helper()
		rawEvents := make([]any, len(events))
		for i, ev := range events {
			rawEvents[i] = ev
		}
		payload, err := msgpack.Marshal([]any{1.0, rawEvents, nil})
		require.NoError(t, err)
		pod, model, batch, err := NewSGLangAdapter().ParseMessage(&kvevents.RawMessage{
			Topic:   "kv@" + podID + "@" + modelName,
			Payload: payload,
		})
		require.NoError(t, err)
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

	requestKeys := func(
		t *testing.T,
		tp kvblock.TokenProcessor,
		tokens []uint32,
		salt string,
		labels []string,
		ranges []kvblock.PlaceholderRange,
	) []kvblock.BlockHash {
		t.Helper()
		masked := slices.Clone(tokens)
		for i, r := range ranges {
			if labels[i] == "" {
				continue
			}
			for p := r.Offset; p < r.Offset+r.Length; p++ {
				masked[p] = kvblock.CanonicalMMToken
			}
		}
		var extras []*kvblock.BlockExtraFeatures
		if len(labels) > 0 {
			extras = kvblock.ComputeBlockExtraFeatures(
				map[string][]string{"image": labels},
				map[string][]kvblock.PlaceholderRange{"image": ranges},
				canonicalBlockSize, len(masked),
			)
		}
		if salt != "" {
			if extras == nil {
				extras = make([]*kvblock.BlockExtraFeatures, len(masked)/canonicalBlockSize)
			}
			if extras[0] == nil {
				extras[0] = &kvblock.BlockExtraFeatures{}
			}
			extras[0].CacheSalt = salt
		}
		keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, masked, modelName, extras)
		require.NoError(t, err)
		return keys
	}

	t.Run("page_size_1_leading_text_root_and_mm_child", func(t *testing.T) {
		t.Parallel()
		idx, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
		require.NoError(t, err)
		tp, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{
			BlockSizeTokens: canonicalBlockSize,
			HashSeed:        "test",
		})
		require.NoError(t, err)
		consumer := kvevents.NewIndexConsumer(idx, tp)

		// 64 tokens: leading text [0..20), image [20..36), trailing text [36..64).
		reqTokens := make([]uint32, 64)
		for i := range reqTokens {
			reqTokens[i] = uint32(100 + i) //nolint:gosec // small fixed bound
		}
		for i := 20; i < 36; i++ {
			reqTokens[i] = placeholderTokenID
		}
		sentinels := makeSentinels(0x1111, 16)
		scopedSalt := kvblock.ComposeSGLangMMCacheSalt("tenant-a", []string{"img-a"})

		// Event 1: root leading text [0..20) at page_size=1.
		ev1Hashes := make([]uint64, 20)
		ev1Tokens := make([]any, 20)
		ev1Spans := make([]any, 20)
		for i := range 20 {
			ev1Hashes[i] = uint64(1000 + i) //nolint:gosec // small fixed bound
			ev1Tokens[i] = uint64(reqTokens[i])
		}
		// Event 2: child [20..64) carrying image [20..36) + trailing text [36..64).
		ev2Hashes := make([]uint64, 44)
		ev2Tokens := make([]any, 44)
		ev2Spans := make([]any, 44)
		for i := range 44 {
			ev2Hashes[i] = uint64(1020 + i) //nolint:gosec // small fixed bound
			if i < 16 {
				ev2Tokens[i] = sentinels[i]
				ev2Spans[i] = []any{[]any{0, 1, "img-a"}}
			} else {
				ev2Tokens[i] = uint64(reqTokens[20+i])
			}
		}

		ingest(t, consumer,
			map[string]any{
				"type":               eventTagBlockStored,
				"block_hashes":       ev1Hashes,
				"token_ids":          ev1Tokens,
				"block_size":         1,
				"cache_salt":         "sglang-mm-v1:1111",
				"request_cache_salt": scopedSalt,
				"mm_routing_spans":   ev1Spans,
			},
			map[string]any{
				"type":               eventTagBlockStored,
				"block_hashes":       ev2Hashes,
				"parent_block_hash":  ev1Hashes[len(ev1Hashes)-1],
				"token_ids":          ev2Tokens,
				"block_size":         1,
				"cache_salt":         "sglang-mm-v1:1111",
				"request_cache_salt": scopedSalt,
				"mm_routing_spans":   ev2Spans,
			},
		)

		format, ok := consumer.CacheFormats().Get(podID)
		require.True(t, ok)
		assert.True(t, format.MaskMMTokens)

		matchKeys := requestKeys(t, tp, reqTokens, scopedSalt, []string{"img-a"}, []kvblock.PlaceholderRange{{Offset: 20, Length: 16}})
		assert.Equal(t, 4, countMatched(t, idx, matchKeys))

		otherSalt := kvblock.ComposeSGLangMMCacheSalt("tenant-a", []string{"img-b"})
		otherKeys := requestKeys(t, tp, reqTokens, otherSalt, []string{"img-b"}, []kvblock.PlaceholderRange{{Offset: 20, Length: 16}})
		assert.Equal(t, 0, countMatched(t, idx, otherKeys))
	})

	t.Run("page_size_4_repeated_same_image_across_child_boundary", func(t *testing.T) {
		t.Parallel()
		idx, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
		require.NoError(t, err)
		tp, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{
			BlockSizeTokens: canonicalBlockSize,
			HashSeed:        "test",
		})
		require.NoError(t, err)
		consumer := kvevents.NewIndexConsumer(idx, tp)

		// 16 tokens: [img-a(0..2), text(2..4)] in Event 1, [img-a(4..6), text(6..16)] in Event 2.
		reqTokens := make([]uint32, 16)
		for i := range reqTokens {
			reqTokens[i] = uint32(200 + i) //nolint:gosec // small fixed bound
		}
		reqTokens[0], reqTokens[1] = placeholderTokenID, placeholderTokenID
		reqTokens[4], reqTokens[5] = placeholderTokenID, placeholderTokenID
		sentinels := makeSentinels(0x2222, 2)
		scopedSalt := kvblock.ComposeSGLangMMCacheSalt("", []string{"img-a", "img-a"})

		ev1Tokens := []any{sentinels[0], sentinels[1], uint64(reqTokens[2]), uint64(reqTokens[3])}
		ev2Tokens := make([]any, 12)
		ev2Tokens[0], ev2Tokens[1] = sentinels[0], sentinels[1]
		for i := 2; i < 12; i++ {
			ev2Tokens[i] = uint64(reqTokens[4+i])
		}

		ingest(t, consumer,
			map[string]any{
				"type":               eventTagBlockStored,
				"block_hashes":       []uint64{2000},
				"token_ids":          ev1Tokens,
				"block_size":         4,
				"cache_salt":         "sglang-mm-v1:2222",
				"request_cache_salt": scopedSalt,
				"mm_routing_spans":   []any{[]any{[]any{0, 2, "img-a"}}},
			},
			map[string]any{
				"type":               eventTagBlockStored,
				"block_hashes":       []uint64{2001, 2002, 2003},
				"parent_block_hash":  uint64(2000),
				"token_ids":          ev2Tokens,
				"block_size":         4,
				"cache_salt":         "sglang-mm-v1:2222",
				"request_cache_salt": scopedSalt,
				"mm_routing_spans":   []any{[]any{[]any{0, 2, "img-a"}}, nil, nil},
			},
		)

		matchKeys := requestKeys(t, tp, reqTokens, scopedSalt,
			[]string{"img-a", "img-a"},
			[]kvblock.PlaceholderRange{{Offset: 0, Length: 2}, {Offset: 4, Length: 2}},
		)
		assert.Equal(t, 1, countMatched(t, idx, matchKeys))
	})

	t.Run("page_size_64_image_followed_by_text_in_one_engine_block", func(t *testing.T) {
		t.Parallel()
		idx, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
		require.NoError(t, err)
		tp, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{
			BlockSizeTokens: canonicalBlockSize,
			HashSeed:        "test",
		})
		require.NoError(t, err)
		consumer := kvevents.NewIndexConsumer(idx, tp)

		// 64 tokens in one engine block: text [0..16), img-a [16..32), text [32..64).
		reqTokens := make([]uint32, 64)
		evTokens := make([]any, 64)
		sentinels := makeSentinels(0x3333, 16)
		for i := range 64 {
			reqTokens[i] = uint32(300 + i) //nolint:gosec // small fixed bound
			evTokens[i] = uint64(reqTokens[i])
		}
		for i := 16; i < 32; i++ {
			reqTokens[i] = placeholderTokenID
			evTokens[i] = sentinels[i-16]
		}
		scopedSalt := kvblock.ComposeSGLangMMCacheSalt("tenant-a", []string{"img-a"})

		ingest(t, consumer, map[string]any{
			"type":               eventTagBlockStored,
			"block_hashes":       []uint64{3000},
			"token_ids":          evTokens,
			"block_size":         64,
			"cache_salt":         "sglang-mm-v1:3333",
			"request_cache_salt": scopedSalt,
			"mm_routing_spans":   []any{[]any{[]any{16, 16, "img-a"}}},
		})

		matchKeys := requestKeys(t, tp, reqTokens, scopedSalt, []string{"img-a"}, []kvblock.PlaceholderRange{{Offset: 16, Length: 16}})
		assert.Equal(t, 4, countMatched(t, idx, matchKeys))
	})

	t.Run("page_size_not_aligned_with_block_size", func(t *testing.T) {
		t.Parallel()
		// Each image starts inside a page that straddles a canonical boundary, unless noted.
		cases := []struct {
			name      string
			pageSize  int
			imgStart  int
			numTokens int
		}{
			{"page_20_partial_tail", 20, 17, 40},
			{"page_24_single_page", 24, 16, 24},
			{"page_3", 3, 17, 0},
			{"page_5", 5, 17, 0},
			{"page_6", 6, 17, 0},
			{"page_12", 12, 33, 0},
			{"page_24", 24, 22, 0},
			{"page_5_image_not_in_straddling_page", 5, 20, 0},
			{"page_4", 4, 17, 0},
			{"page_8", 8, 17, 0},
			{"page_48", 48, 22, 0},
		}
		const imgLen = 8
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				idx, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
				require.NoError(t, err)
				tp, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{
					BlockSizeTokens: canonicalBlockSize,
					HashSeed:        "test",
				})
				require.NoError(t, err)
				consumer := kvevents.NewIndexConsumer(idx, tp)

				numTokens := (48 + tc.pageSize - 1) / tc.pageSize * tc.pageSize
				if tc.numTokens > 0 {
					numTokens = tc.numTokens
				}
				reqTokens := make([]uint32, numTokens)
				evTokens := make([]any, numTokens)
				for i := range numTokens {
					reqTokens[i] = uint32(500 + i) //nolint:gosec // small fixed bound
					evTokens[i] = uint64(reqTokens[i])
				}
				sentinels := makeSentinels(0x5555, imgLen)
				for i := range imgLen {
					reqTokens[tc.imgStart+i] = placeholderTokenID
					evTokens[tc.imgStart+i] = sentinels[i]
				}
				numPages := numTokens / tc.pageSize
				hashes := make([]uint64, numPages)
				spans := make([]any, numPages)
				for p := range numPages {
					hashes[p] = uint64(5000 + p) //nolint:gosec // small fixed bound
					pageStart := p * tc.pageSize
					start := max(tc.imgStart, pageStart)
					end := min(tc.imgStart+imgLen, pageStart+tc.pageSize)
					if start < end {
						spans[p] = []any{[]any{start - pageStart, end - start, "img-a"}}
					}
				}
				scopedSalt := kvblock.ComposeSGLangMMCacheSalt("tenant-a", []string{"img-a"})

				ingest(t, consumer, map[string]any{
					"type":               eventTagBlockStored,
					"block_hashes":       hashes,
					"token_ids":          evTokens,
					"block_size":         tc.pageSize,
					"cache_salt":         "sglang-mm-v1:5555",
					"request_cache_salt": scopedSalt,
					"mm_routing_spans":   spans,
				})

				matchKeys := requestKeys(t, tp, reqTokens, scopedSalt, []string{"img-a"},
					[]kvblock.PlaceholderRange{{Offset: tc.imgStart, Length: imgLen}})
				assert.Equal(t, numTokens/canonicalBlockSize, countMatched(t, idx, matchKeys))
			})
		}
	})

	t.Run("leading_text_eviction_isolation", func(t *testing.T) {
		t.Parallel()
		idx, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
		require.NoError(t, err)
		tp, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{
			BlockSizeTokens: canonicalBlockSize,
			HashSeed:        "test",
		})
		require.NoError(t, err)
		consumer := kvevents.NewIndexConsumer(idx, tp)

		textTokens := make([]uint32, 64)
		textWire := make([]any, 64)
		for i := range 64 {
			textTokens[i] = uint32(400 + i) //nolint:gosec // small fixed bound
			textWire[i] = uint64(textTokens[i])
		}
		// Store a live unsalted text-only prompt.
		ingest(t, consumer, map[string]any{
			"type":               eventTagBlockStored,
			"block_hashes":       []uint64{4000, 4001, 4002, 4003},
			"token_ids":          textWire,
			"block_size":         16,
			"request_cache_salt": nil,
		})
		textKeys := requestKeys(t, tp, textTokens, "", nil, nil)
		require.Equal(t, 4, countMatched(t, idx, textKeys))

		// Store two multimodal prompts sharing the first 32 leading text tokens:
		// one unscoped (request_cache_salt: nil) and one scoped.
		mmWire := make([]any, 64)
		copy(mmWire[:32], textWire[:32])
		copy(mmWire[32:48], makeSentinels(0x4444, 16))
		copy(mmWire[48:], textWire[48:])
		scopedSalt := kvblock.ComposeSGLangMMCacheSalt("", []string{"img-a"})

		ingest(t, consumer,
			map[string]any{
				"type":               eventTagBlockStored,
				"block_hashes":       []uint64{4100, 4101, 4102, 4103},
				"token_ids":          mmWire,
				"block_size":         16,
				"cache_salt":         "sglang-mm-v1:unscoped",
				"request_cache_salt": nil,
				"mm_routing_spans":   []any{nil, nil, []any{[]any{0, 16, "img-a"}}, nil},
			},
			map[string]any{
				"type":               eventTagBlockStored,
				"block_hashes":       []uint64{4200, 4201, 4202, 4203},
				"token_ids":          mmWire,
				"block_size":         16,
				"cache_salt":         "sglang-mm-v1:scoped",
				"request_cache_salt": scopedSalt,
				"mm_routing_spans":   []any{nil, nil, []any{[]any{0, 16, "img-a"}}, nil},
			},
		)

		// Evict both multimodal branches. The live text-only branch must remain
		// intact (no eviction aliasing).
		ingest(t, consumer, map[string]any{
			"type":         eventTagBlockRemoved,
			"block_hashes": []uint64{4100, 4101, 4102, 4103, 4200, 4201, 4202, 4203},
			"medium":       "GPU",
		})
		assert.Equal(t, 4, countMatched(t, idx, textKeys))
	})
}

func BenchmarkSGLangParseMessage_LabeledMultimodalPageSize1(b *testing.B) {
	const numTokens = 1024
	const sentinelBase uint64 = 1_000_000 + (0x1234_5678_9abc << 12)
	label := strings.Repeat("a", 64)

	hashes := make([]uint64, numTokens)
	tokens := make([]any, numTokens)
	spans := make([]any, numTokens)
	for i := range numTokens {
		hashes[i] = uint64(i + 1) //nolint:gosec // small fixed bound
		tokens[i] = sentinelBase + uint64(i%4)
		spans[i] = []any{[]any{0, 1, label}}
	}
	// Encode keys in SGLang's msgspec.Struct wire order ("type" first).
	var buf bytes.Buffer
	enc := msgpack.NewEncoder(&buf)
	require.NoError(b, enc.EncodeArrayLen(3))
	require.NoError(b, enc.EncodeFloat64(1.0))
	require.NoError(b, enc.EncodeArrayLen(1))
	fields := []struct {
		name string
		val  any
	}{
		{"type", eventTagBlockStored},
		{"block_hashes", hashes},
		{"token_ids", tokens},
		{"block_size", 1},
		{"medium", "GPU"},
		{"cache_salt", "sglang-mm-v1:" + label},
		{"request_cache_salt", kvblock.ComposeSGLangMMCacheSalt("tenant-a", []string{label})},
		{"mm_routing_spans", spans},
	}
	require.NoError(b, enc.EncodeMapLen(len(fields)))
	for _, f := range fields {
		require.NoError(b, enc.EncodeString(f.name))
		require.NoError(b, enc.Encode(f.val))
	}
	require.NoError(b, enc.EncodeNil())
	payload := buf.Bytes()

	adapter := NewSGLangAdapter()
	msg := &kvevents.RawMessage{Topic: "kv@pod-a@qwen-vl", Payload: payload}

	b.Run("decode_only", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(int64(len(payload)))
		for b.Loop() {
			if _, _, _, err := adapter.ParseMessage(msg); err != nil {
				b.Fatal(err)
			}
		}
	})

	b.Run("decode_and_index", func(b *testing.B) {
		ctx := b.Context()
		idx, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
		require.NoError(b, err)
		tp, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{
			BlockSizeTokens: 16,
			HashSeed:        "bench",
		})
		require.NoError(b, err)
		consumer := kvevents.NewIndexConsumer(idx, tp)

		b.ReportAllocs()
		b.SetBytes(int64(len(payload)))
		for b.Loop() {
			pod, model, batch, err := adapter.ParseMessage(msg)
			if err != nil {
				b.Fatal(err)
			}
			if err := consumer.ProcessEvents(ctx, kvevents.EventSource{Endpoint: pod, ModelName: model}, batch); err != nil {
				b.Fatal(err)
			}
		}
	})
}
