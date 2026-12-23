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
	"testing"

	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/util/sets"

	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
)

func TestWindowMatch(t *testing.T) {
	ctx := t.Context()
	const size = 128
	tp, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{BlockSizeTokens: size, HashSeed: "test"})
	require.NoError(t, err)
	cfg, err := kvcache.NewDefaultConfig()
	require.NoError(t, err)
	cfg.BackendConfigs = []*kvcache.KVCacheBackendConfig{{Name: kvcache.GPUTier, Weight: 1}, {Name: "cpu", Weight: 0.7}}
	idx, err := kvcache.NewKVCacheIndexer(ctx, cfg, tp)
	require.NoError(t, err)
	ec := kvevents.DefaultConfig()
	ec.IndexSlidingWindowGroups = true
	pool, err := kvevents.NewPool(ec, idx.KVBlockIndex(), tp, nil)
	require.NoError(t, err)
	require.NoError(t, idx.SetWindowIndex(pool.WindowIndex(), pool.WindowLayout, 4))
	src := kvevents.EventSource{Endpoint: "pod-a", ModelName: "test-model"}
	tokens := make([]uint32, 8192)
	hashes := make([]uint64, len(tokens)/size)
	for i := range hashes {
		hashes[i] = uint64(i + 100)
	}
	keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, src.ModelName, nil)
	require.NoError(t, err)
	emit := func(events ...kvevents.GenericEvent) {
		t.Helper()
		require.NoError(t, pool.ProcessEvents(ctx, src, kvevents.EventBatch{Events: events}))
	}
	match := func(n int) kvcache.PodMatch {
		t.Helper()
		m, err := idx.MatchBlockKeys(ctx, keys[:n], sets.New(src.Endpoint))
		require.NoError(t, err)
		return m[src.Endpoint]
	}
	full, second, swa, conv := 0, 1, 2, 3
	window, short := 1024, 4
	dense := func(group int) *kvevents.BlockStoredEvent {
		return &kvevents.BlockStoredEvent{GroupIdx: &group, BlockSize: size, Tokens: tokens, BlockHashes: hashes, KVCacheSpecKind: kvevents.KVCacheSpecKindFullAttention}
	}
	state := func(h []uint64) *kvevents.BlockStoredEvent {
		return &kvevents.BlockStoredEvent{GroupIdx: &conv, BlockSize: short, Tokens: tokens, BlockHashes: h, KVCacheSpecKind: kvevents.KVCacheSpecKindSlidingWindow, KVCacheSpecSlidingWindowSize: &short}
	}
	sliding := func(h []uint64) *kvevents.BlockStoredEvent {
		return &kvevents.BlockStoredEvent{GroupIdx: &swa, BlockSize: size, Tokens: tokens, BlockHashes: h,
			KVCacheSpecKind: kvevents.KVCacheSpecKindSlidingWindow, KVCacheSpecSlidingWindowSize: &window}
	}
	t.Run("snapshot_before_geometry", func(t *testing.T) {
		old := src
		defer func() { src = old }()
		src.Endpoint = "snapshot"
		sw, tail := sliding(hashes[24:]), state([]uint64{hashes[31], hashes[63]})
		sw.BlockSize, tail.BlockSize = 0, 0
		sw.Tokens, tail.Tokens = nil, nil
		emit(dense(full), dense(second), sw, tail)
		require.Zero(t, match(64).MatchedBlocks)
		emit(&kvevents.BlockRemovedEvent{GroupIdx: &conv, BlockHashes: hashes[63:]})
		emit(sliding(hashes[:1]), state(hashes[:1]))
		require.Equal(t, 32, match(64).MatchedBlocks, "retain the surviving checkpoint only")
	})
	for _, tc := range []struct {
		name string
		// firstBlockSize is the block size of the first window store. 0 is a
		// placeholder, which adds the group before its block size is known.
		firstBlockSize int
	}{
		{name: "cpu_chunks_before_gpu_stores", firstBlockSize: size},
		{name: "cpu_placeholder_before_cpu_chunk", firstBlockSize: 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			old := src
			defer func() { src = old }()
			src.Endpoint = tc.name
			cpu := func(ev *kvevents.BlockStoredEvent) *kvevents.BlockStoredEvent {
				ev.DeviceTier = "CPU"
				if ev.KVCacheSpecKind == kvevents.KVCacheSpecKindSlidingWindow {
					ev.Tokens = nil
				}
				return ev
			}
			// vLLM stores four blocks per CPU chunk here. A window chunk lists its
			// blocks at the engine block size and carries no tokens.
			first := cpu(sliding(hashes[60:]))
			first.BlockSize = tc.firstBlockSize
			emit(cpu(dense(full)), cpu(dense(second)), cpu(state(hashes[63:])), first)
			require.Zero(t, match(64).MatchedBlocks, "half of the window")
			emit(cpu(sliding(hashes[56:60])))
			require.Equal(t, 64, match(64).MatchedBlocks)
		})
	}
	emit(sliding(hashes[56:]), dense(full), dense(second))
	require.Zero(t, match(64).ConfirmedBlocks, "missing group metadata")
	emit(state(hashes[63:]))
	require.Equal(t, 64, match(64).ConfirmedBlocks)
	require.Zero(t, match(32).MatchedBlocks, "branch before first checkpoint")
	emit(sliding(hashes[:32]), state(hashes[:32]))
	require.Equal(t, 32, match(32).ConfirmedBlocks)
	emit(&kvevents.BlockRemovedEvent{GroupIdx: &swa, BlockHashes: hashes[24:32]})
	require.Equal(t, 24, match(32).ConfirmedBlocks, "window eviction")
	require.Equal(t, 64, match(64).ConfirmedBlocks, "window gap before complete tail")
	emit(&kvevents.BlockRemovedEvent{GroupIdx: &conv, BlockHashes: hashes[63:]})
	require.Equal(t, 24, match(64).ConfirmedBlocks, "short convolution eviction")
	emit(&kvevents.BlockRemovedEvent{GroupIdx: &second, BlockHashes: hashes[16:17]})
	require.Equal(t, 16, match(64).ConfirmedBlocks, "one full group has a hole")
	for _, g := range []int{full, second, swa, conv} {
		emit(&kvevents.BlockStoredEvent{GroupIdx: &g, BlockHashes: hashes[16:32], DeviceTier: "CPU"})
	}
	got := match(64)
	require.Equal(t, 32, got.MatchedBlocks)
	require.Equal(t, 32, got.ConfirmedBlocks)
	require.Equal(t, map[string]int{kvcache.GPUTier: 16}, got.BlocksByTier)
	require.InDelta(t, 16+16*0.7, got.WeightedScore, 1e-8)
	emit(&kvevents.BlockRemovedEvent{GroupIdx: &conv, BlockHashes: hashes[31:32], DeviceTier: "CPU"})
	require.Equal(t, 31, match(64).MatchedBlocks)
	require.NoError(t, pool.Reset(ctx, src))
	require.Zero(t, match(64).MatchedBlocks)

	// A draft window ends at the prompt end. An uncached suffix can
	// supply its entire history, even after the cached tail is evicted.
	emit(dense(full), dense(second), sliding(hashes[24:32]), state(hashes[31:32]))
	emit(&kvevents.BlockRemovedEvent{GroupIdx: &swa, BlockHashes: hashes[31:32]})
	require.Zero(t, match(40).MatchedBlocks)
	require.NoError(t, idx.SetDraftWindowGroup(swa))
	require.Zero(t, match(39).MatchedBlocks)
	require.Equal(t, 32, match(40).MatchedBlocks)
}
