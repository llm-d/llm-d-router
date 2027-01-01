// Copyright 2026 The llm-d Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package kvevents_test

import (
	"context"
	"slices"
	"testing"

	"github.com/alicebob/miniredis/v2"
	"github.com/stretchr/testify/require"
	"github.com/vmihailenco/msgpack/v5"

	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
	"github.com/llm-d/llm-d-router/pkg/kvevents/engineadapter"
)

// collisionHash is the engine block hash every pod in these tests reports.
const collisionHash = uint64(0xB10C)

// mergedStoreCap mirrors kvblock's cap on the earlier stores a mapping keeps.
const mergedStoreCap = 10

// wideBlock is an engine block size spanning 4 request keys of 16 tokens.
const wideBlock = 64

func collisionTokens(start, n int) []uint32 {
	t := make([]uint32, n)
	for i := range t {
		t[i] = uint32(start + i)
	}
	return t
}

func collisionStored(tok []uint32) map[string]any {
	return map[string]any{
		"type": "BlockStored", "block_hashes": []uint64{collisionHash}, "parent_block_hash": nil,
		"token_ids": tok, "block_size": len(tok), "lora_id": nil, "medium": "GPU", "lora_name": nil,
		"group_idx": 0, "kv_cache_spec_kind": "full_attention",
	}
}

var collisionRemoved = map[string]any{
	"type": "BlockRemoved", "block_hashes": []uint64{collisionHash}, "medium": "GPU", "group_idx": 0,
}

type podStore struct {
	pod string
	tok []uint32
}

type podScore struct {
	pod   string
	tok   []uint32
	score float64
}

// TestRemovalReachesPodEntryAfterEngineHashCollision sends vLLM events through
// the Pool as in pull mode (the topic has no pod; SourceEndpoint is the pod) and
// scores through the indexer. Every pod reports the same engine block hash,
// some for other tokens. Each pod's removal must drop its own entry and keep
// the others.
func TestRemovalReachesPodEntryAfterEngineHashCollision(t *testing.T) {
	tokB := collisionTokens(100, 16)
	tokA := collisionTokens(9000, 16)
	wideTokB := collisionTokens(100, wideBlock)
	podAStores := func(first []uint32, n int) []podStore {
		stores := []podStore{{"pod-b", first}}
		for i := range n {
			stores = append(stores, podStore{"pod-a", collisionTokens(20000+len(first)*i, len(first))})
		}
		return stores
	}
	atCap := podAStores(tokB, mergedStoreCap)
	overCap := podAStores(tokB, mergedStoreCap+1)
	atCapResent := append(slices.Clone(atCap), atCap[len(atCap)-1])
	wideThreeLater := podAStores(wideTokB, 3)
	wideAtCap := podAStores(wideTokB, mergedStoreCap)
	wideOverCap := podAStores(wideTokB, mergedStoreCap+1)
	sameOverCap := []podStore{{"pod-b", tokB}}
	for range mergedStoreCap + 1 {
		sameOverCap = append(sameOverCap, podStore{"pod-a", tokA})
	}
	wideTokA := [][]uint32{collisionTokens(9000, wideBlock), collisionTokens(9500, wideBlock)}
	wideAlternating := []podStore{{"pod-b", wideTokB}}
	for i := range 2 * (mergedStoreCap + 1) {
		wideAlternating = append(wideAlternating, podStore{"pod-a", wideTokA[i%2]})
	}

	backends := []struct {
		name string
		cfg  func(*testing.T) *kvblock.IndexConfig
		// memory reports an in-memory backend: it caps the request keys a
		// mapping keeps from earlier stores and resolves an engine key to the
		// latest store's request keys only.
		memory bool
	}{
		{"in_memory", func(*testing.T) *kvblock.IndexConfig { return kvblock.DefaultIndexConfig() }, true},
		{"cost_aware", func(*testing.T) *kvblock.IndexConfig {
			return &kvblock.IndexConfig{CostAwareMemoryConfig: kvblock.DefaultCostAwareMemoryIndexConfig()}
		}, true},
		{"redis", func(t *testing.T) *kvblock.IndexConfig {
			return &kvblock.IndexConfig{RedisConfig: &kvblock.RedisIndexConfig{Address: miniredis.RunT(t).Addr()}}
		}, false},
	}

	cases := []struct {
		name       string
		memoryOnly bool
		redisOnly  bool
		stores     []podStore
		removes    []string
		want       []podScore
		// wantMapped lists, in order, the tokens whose request keys the engine
		// key resolves to after the removals. Nil skips the check.
		wantMapped [][]uint32
	}{
		{
			name:    "pod_b_removal_without_other_store",
			stores:  []podStore{{"pod-b", tokB}},
			removes: []string{"pod-b"},
			want:    []podScore{{"pod-b", tokB, 0}},
		},
		{
			name:   "pod_b_keeps_entry_after_pod_a_stores_other_tokens",
			stores: []podStore{{"pod-b", tokB}, {"pod-a", tokA}},
			want:   []podScore{{"pod-b", tokB, 1}, {"pod-a", tokA, 1}},
		},
		{
			name:    "same_tokens_pod_b_removal_keeps_pod_a",
			stores:  []podStore{{"pod-b", tokB}, {"pod-a", tokB}},
			removes: []string{"pod-b"},
			want:    []podScore{{"pod-b", tokB, 0}, {"pod-a", tokB, 1}},
		},
		{
			name:    "other_tokens_pod_b_removal_reaches_its_entry",
			stores:  []podStore{{"pod-b", tokB}, {"pod-a", tokA}},
			removes: []string{"pod-b"},
			want:    []podScore{{"pod-b", tokB, 0}, {"pod-a", tokA, 1}},
		},
		{
			name:    "other_tokens_pod_a_removal_keeps_pod_b",
			stores:  []podStore{{"pod-b", tokB}, {"pod-a", tokA}},
			removes: []string{"pod-a"},
			want:    []podScore{{"pod-a", tokA, 0}, {"pod-b", tokB, 1}},
		},
		{
			name:    "other_tokens_pod_b_removal_after_pod_a_removal",
			stores:  []podStore{{"pod-b", tokB}, {"pod-a", tokA}},
			removes: []string{"pod-a", "pod-b"},
			want:    []podScore{{"pod-a", tokA, 0}, {"pod-b", tokB, 0}},
		},
		{
			name:       "collision_resolves_to_latest_store_keys",
			memoryOnly: true,
			stores:     []podStore{{"pod-b", tokB}, {"pod-a", tokA}},
			wantMapped: [][]uint32{tokA},
		},
		{
			name:    "pod_b_removal_reaches_entry_after_cap_later_stores",
			stores:  atCap,
			removes: []string{"pod-b"},
			want:    []podScore{{"pod-b", tokB, 0}},
		},
		{
			// A resent latest store must not use up a place under the cap.
			name:    "pod_b_removal_reaches_entry_after_cap_later_stores_and_a_resend",
			stores:  atCapResent,
			removes: []string{"pod-b"},
			want:    []podScore{{"pod-b", tokB, 0}},
		},
		{
			// The known limit: the store the cap dropped keeps scoring.
			name:       "cap_drops_oldest_store_first",
			memoryOnly: true,
			stores:     overCap,
			removes:    []string{"pod-b"},
			want:       []podScore{{"pod-b", tokB, 1}},
		},
		{
			name:      "uncapped_pod_b_removal_reaches_entry_after_over_cap_later_stores",
			redisOnly: true,
			stores:    overCap,
			removes:   []string{"pod-b"},
			want:      []podScore{{"pod-b", tokB, 0}},
		},
		{
			name:    "pod_b_removal_reaches_entry_after_pod_a_restores_same_tokens_over_cap",
			stores:  sameOverCap,
			removes: []string{"pod-b"},
			want:    []podScore{{"pod-b", tokB, 0}, {"pod-a", tokA, 1}},
		},
		{
			// A resent store must not count twice against the cap.
			name:    "wide_store_pod_b_removal_reaches_entry_after_pod_a_alternates_two_stores_over_cap",
			stores:  wideAlternating,
			removes: []string{"pod-b"},
			want: []podScore{
				{"pod-b", wideTokB, 0},
				{"pod-a", wideTokA[0], wideBlock / 16},
				{"pod-a", wideTokA[1], wideBlock / 16},
			},
		},
		{
			name:    "wide_store_pod_b_removal_reaches_entry_after_three_later_stores",
			stores:  wideThreeLater,
			removes: []string{"pod-b"},
			want:    []podScore{{"pod-b", wideTokB, 0}},
		},
		{
			name:    "wide_store_pod_b_removal_reaches_entry_after_cap_later_stores",
			stores:  wideAtCap,
			removes: []string{"pod-b"},
			want:    []podScore{{"pod-b", wideTokB, 0}},
		},
		{
			name:       "wide_store_cap_drops_oldest_store_first",
			memoryOnly: true,
			stores:     wideOverCap,
			removes:    []string{"pod-b"},
			want:       []podScore{{"pod-b", wideTokB, wideBlock / 16}},
		},
		{
			name:      "wide_store_uncapped_pod_b_removal_reaches_entry_after_over_cap_later_stores",
			redisOnly: true,
			stores:    wideOverCap,
			removes:   []string{"pod-b"},
			want:      []podScore{{"pod-b", wideTokB, 0}},
		},
	}

	for _, b := range backends {
		for _, c := range cases {
			if c.memoryOnly && !b.memory || c.redisOnly && b.memory {
				continue
			}
			t.Run(b.name+"_"+c.name, func(t *testing.T) {
				ctx := t.Context()
				tp, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{BlockSizeTokens: 16, HashSeed: "test"})
				require.NoError(t, err)
				cfg, err := kvcache.NewDefaultConfig()
				require.NoError(t, err)
				cfg.KVBlockIndexConfig = b.cfg(t)
				indexer, err := kvcache.NewKVCacheIndexer(ctx, cfg, tp)
				require.NoError(t, err)
				poolCfg := kvevents.DefaultConfig()
				poolCfg.Concurrency = 1
				pool, err := kvevents.NewPool(poolCfg, indexer.KVBlockIndex(), tp, engineadapter.NewVLLMAdapter())
				require.NoError(t, err)
				t.Cleanup(func() { pool.Shutdown(context.WithoutCancel(ctx)) })

				send := func(pod string, ev map[string]any) {
					payload, err := msgpack.Marshal([]any{1234567890.0, []map[string]any{ev}, nil})
					require.NoError(t, err)
					pool.ProcessRawMessageForTest(ctx, &kvevents.RawMessage{Topic: "kv@test-model", SourceEndpoint: pod, Payload: payload})
				}
				keysOf := func(tok []uint32) []kvblock.BlockHash {
					keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tok, "test-model", nil)
					require.NoError(t, err)
					return keys
				}

				for _, s := range c.stores {
					send(s.pod, collisionStored(s.tok))
				}
				for _, pod := range c.removes {
					send(pod, collisionRemoved)
				}
				for _, w := range c.want {
					matches, err := indexer.MatchBlockKeys(ctx, keysOf(w.tok), nil)
					require.NoError(t, err)
					require.Equal(t, w.score, matches[w.pod].WeightedScore, "score of %s", w.pod)
				}
				if c.wantMapped != nil {
					want := make([]kvblock.BlockHash, 0, len(c.wantMapped))
					for _, tok := range c.wantMapped {
						want = append(want, keysOf(tok)[0])
					}
					ek := kvevents.ModelEngineKey("test-model", collisionHash)
					groups, err := indexer.KVBlockIndex().GetRequestKeys(ctx, []kvblock.BlockHash{ek})
					require.NoError(t, err)
					require.Equal(t, want, groups[0])
				}
			})
		}
	}
}

// TestRemovalAfterDifferentEventShapes has two pods cache the same tokens in 4
// engine blocks of 528 and report the same engine hashes over 64-token request
// keys. pod-a stores them in one event; pod-b stores them in one event or one
// block per event. pod-a's removal of its 4 blocks must drop all its entries and
// none of pod-b's.
func TestRemovalAfterDifferentEventShapes(t *testing.T) {
	const engineBlock, blocks = 528, 4
	tokens := collisionTokens(1, engineBlock*blocks)

	backends := []struct {
		name string
		cfg  func(*testing.T) *kvblock.IndexConfig
	}{
		{"in_memory", func(*testing.T) *kvblock.IndexConfig { return kvblock.DefaultIndexConfig() }},
		{"cost_aware", func(*testing.T) *kvblock.IndexConfig {
			return &kvblock.IndexConfig{CostAwareMemoryConfig: kvblock.DefaultCostAwareMemoryIndexConfig()}
		}},
		{"redis", func(t *testing.T) *kvblock.IndexConfig {
			return &kvblock.IndexConfig{RedisConfig: &kvblock.RedisIndexConfig{Address: miniredis.RunT(t).Addr()}}
		}},
	}

	cases := []struct {
		name string
		// podBEvents lists the [first, last) engine blocks of each pod-b event.
		podBEvents [][2]int
	}{
		{"pod_b_one_event", [][2]int{{0, blocks}}},
		{"pod_b_one_block_per_event", [][2]int{{0, 1}, {1, 2}, {2, 3}, {3, 4}}},
	}

	for _, b := range backends {
		for _, c := range cases {
			t.Run(b.name+"_"+c.name, func(t *testing.T) {
				ctx := t.Context()
				tp, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{BlockSizeTokens: 64, HashSeed: "test"})
				require.NoError(t, err)
				idx, err := kvblock.NewIndex(ctx, b.cfg(t))
				require.NoError(t, err)
				poolCfg := kvevents.DefaultConfig()
				poolCfg.Concurrency = 1
				pool, err := kvevents.NewPool(poolCfg, idx, tp, engineadapter.NewVLLMAdapter())
				require.NoError(t, err)
				t.Cleanup(func() { pool.Shutdown(context.WithoutCancel(ctx)) })

				send := func(pod string, ev map[string]any) {
					payload, err := msgpack.Marshal([]any{1234567890.0, []map[string]any{ev}, nil})
					require.NoError(t, err)
					pool.ProcessRawMessageForTest(ctx, &kvevents.RawMessage{Topic: "kv@test-model", SourceEndpoint: pod, Payload: payload})
				}
				store := func(pod string, first, last int) {
					hashes := make([]uint64, 0, last-first)
					for i := first; i < last; i++ {
						hashes = append(hashes, uint64(i+1))
					}
					var parent any
					if first > 0 {
						parent = uint64(first)
					}
					send(pod, map[string]any{
						"type": "BlockStored", "block_hashes": hashes, "parent_block_hash": parent,
						"token_ids": tokens[first*engineBlock : last*engineBlock], "block_size": engineBlock,
						"lora_id": nil, "medium": "GPU", "lora_name": nil, "group_idx": 0, "kv_cache_spec_kind": "full_attention",
					})
				}

				store("pod-a", 0, blocks)
				for _, ev := range c.podBEvents {
					store("pod-b", ev[0], ev[1])
				}

				keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "test-model", nil)
				require.NoError(t, err)
				keysOf := func(pod string) []kvblock.BlockHash {
					var held []kvblock.BlockHash
					for _, k := range keys {
						hits, err := idx.Lookup(ctx, []kvblock.BlockHash{k}, nil)
						require.NoError(t, err)
						if slices.ContainsFunc(hits[k], func(e kvblock.PodEntry) bool { return e.PodIdentifier == pod }) {
							held = append(held, k)
						}
					}
					return held
				}
				podBKeys := keysOf("pod-b")
				require.Len(t, keysOf("pod-a"), len(keys))
				require.NotEmpty(t, podBKeys)

				send("pod-a", map[string]any{
					"type": "BlockRemoved", "block_hashes": []uint64{1, 2, 3, 4}, "medium": "GPU", "group_idx": 0,
				})
				require.Empty(t, keysOf("pod-a"))
				require.Equal(t, podBKeys, keysOf("pod-b"))
			})
		}
	}
}
