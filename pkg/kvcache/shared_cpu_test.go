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

package kvcache_test

import (
	"fmt"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/util/sets"

	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

func TestSharedCPUChunkBoundaries(t *testing.T) {
	// Each key represents 16 tokens. Both readers start at token 272.
	keys := make([]kvblock.BlockHash, 48)
	for i := range keys {
		keys[i] = kvblock.BlockHash(i + 1)
	}
	candidates := sets.New("offload", "mp")
	readers := map[string]kvcache.SharedCPUReader{
		"offload": {Pool: "pool", BlocksPerChunk: 16, MinLoadBlocks: 16},
		"mp":      {Pool: "pool", BlocksPerChunk: 16, MinLoadBlocks: 1},
	}
	for _, tt := range []struct {
		name              string
		start, end, limit int
		offload, mp       int
	}{
		{"sub_chunk_load", 16, 32, 48, 17, 32},
		{"two_chunks", 16, 48, 48, 48, 48},
		{"missing_overlap", 17, 48, 48, 17, 17},
		{"missing_last_block", 16, 47, 48, 17, 32},
		{"servable_limit_inside_chunk", 16, 48, 31, 17, 17},
	} {
		t.Run(tt.name, func(t *testing.T) {
			backends := kvcache.DefaultKVCacheBackendConfig()
			walked, idx := newMatcher(t, backends)
			require.NoError(t, idx.Add(t.Context(), nil, keys[:17], []kvblock.PodEntry{
				{PodIdentifier: "offload", DeviceTier: kvcache.GPUTier},
				{PodIdentifier: "mp", DeviceTier: kvcache.GPUTier},
			}))
			require.NoError(t, idx.Add(t.Context(), nil, keys[tt.start:tt.end], []kvblock.PodEntry{{PodIdentifier: "pool", DeviceTier: kvcache.CPUTier}}))
			want := map[string]kvcache.PodMatch{}
			for pod, n := range map[string]int{"offload": tt.offload, "mp": tt.mp} {
				want[pod] = kvcache.PodMatch{MatchedBlocks: n, ConfirmedBlocks: n, WeightedScore: 17 + 0.8*float64(n-17), BlocksByTier: map[string]int{kvcache.GPUTier: 17}}
			}
			for _, matcher := range []*kvcache.Indexer{walked, newMaterializedMatcher(idx, backends)} {
				got, err := matcher.MatchBlockKeysWithSharedCPU(t.Context(), keys[:tt.limit], candidates, readers)
				require.NoError(t, err)
				assertPodMatches(t, want, got)
			}
		})
	}
}

func TestSharedCPUReaders(t *testing.T) {
	keys := []kvblock.BlockHash{1, 2, 3, 4}
	candidates := sets.New("a", "b", "c")
	pool := kvblock.PodEntry{PodIdentifier: "pool", DeviceTier: kvcache.CPUTier}
	gpu := kvblock.PodEntry{PodIdentifier: "a", DeviceTier: kvcache.GPUTier}
	private := kvblock.PodEntry{PodIdentifier: "c", DeviceTier: kvcache.CPUTier}
	reader := kvcache.SharedCPUReader{Pool: "pool", BlocksPerChunk: 2, MinLoadBlocks: 1}
	readers := map[string]kvcache.SharedCPUReader{"a": reader, "b": reader, "excluded": reader}
	backends := kvcache.DefaultKVCacheBackendConfig()
	walked, idx := newMatcher(t, backends)
	populateIndex(t, idx, map[kvblock.BlockHash][]kvblock.PodEntry{
		1: {pool, gpu, private}, 2: {gpu, pool}, 3: {pool}, 4: {pool, gpu},
	})
	for _, matcher := range []*kvcache.Indexer{walked, newMaterializedMatcher(idx, backends)} {
		got, err := matcher.MatchBlockKeysWithSharedCPU(t.Context(), keys, candidates, readers)
		require.NoError(t, err)
		assertPodMatches(t, map[string]kvcache.PodMatch{
			"a": {MatchedBlocks: 4, ConfirmedBlocks: 4, WeightedScore: 3.6, BlocksByTier: map[string]int{kvcache.GPUTier: 2, kvcache.NodeCPUTier: 4}},
			"b": {MatchedBlocks: 4, ConfirmedBlocks: 4, WeightedScore: 3.2, BlocksByTier: map[string]int{kvcache.NodeCPUTier: 4}},
			"c": {MatchedBlocks: 1, ConfirmedBlocks: 1, WeightedScore: 0.8, BlocksByTier: map[string]int{kvcache.CPUTier: 1}},
		}, got)
		require.Equal(t, sets.New("a", "b", "c"), candidates)
		got, err = matcher.MatchBlockKeysWithSharedCPU(t.Context(), keys, candidates, map[string]kvcache.SharedCPUReader{"b": reader})
		require.NoError(t, err)
		require.Equal(t, 2, got["a"].ConfirmedBlocks)
		require.Equal(t, 4, got["b"].ConfirmedBlocks)
	}
}

func TestSharedCPURequiresConfirmedStart(t *testing.T) {
	keys := []kvblock.BlockHash{1, 2, 3}
	hints := kvcache.NewSpeculativeIndex(time.Minute)
	hints.Add(keys[:1], "a")
	walked, materialized, idx := hintMatcher(t, kvcache.DefaultKVCacheBackendConfig(), hints)
	populateIndex(t, idx, map[kvblock.BlockHash][]kvblock.PodEntry{
		1: {{PodIdentifier: "pool", DeviceTier: kvcache.CPUTier, Speculative: true}, {PodIdentifier: "pool", DeviceTier: kvcache.GPUTier}},
		2: {{PodIdentifier: "pool", DeviceTier: kvcache.CPUTier}},
		3: {{PodIdentifier: "pool", DeviceTier: kvcache.CPUTier}},
	})
	readers := map[string]kvcache.SharedCPUReader{"a": {Pool: "pool", BlocksPerChunk: 1, MinLoadBlocks: 1}}
	for _, matcher := range []*kvcache.Indexer{walked, materialized} {
		got, err := matcher.MatchBlockKeysWithSharedCPU(t.Context(), keys, sets.New("a"), readers)
		require.NoError(t, err)
		assertPodMatches(t, map[string]kvcache.PodMatch{
			"a": {MatchedBlocks: 1, WeightedScore: 1, BlocksByTier: map[string]int{kvcache.SpeculativeTier: 1}},
		}, got)
	}
}

func TestSharedCPUGroupIsolation(t *testing.T) {
	keys := []kvblock.BlockHash{1, 2}
	backends := kvcache.DefaultKVCacheBackendConfig()
	walked, idx := newMatcher(t, backends)
	populateIndex(t, idx, map[kvblock.BlockHash][]kvblock.PodEntry{
		1: {{PodIdentifier: "pool", DeviceTier: kvcache.CPUTier, HasGroup: true}},
		2: {{PodIdentifier: "pool", DeviceTier: kvcache.CPUTier, HasGroup: true, GroupIdx: 1}},
	})
	readers := map[string]kvcache.SharedCPUReader{"a": {Pool: "pool", BlocksPerChunk: 1, MinLoadBlocks: 1}}
	for _, matcher := range []*kvcache.Indexer{walked, newMaterializedMatcher(idx, backends)} {
		got, err := matcher.MatchBlockKeysWithSharedCPU(t.Context(), keys, sets.New("a"), readers)
		require.NoError(t, err)
		require.Equal(t, 1, got["a"].ConfirmedBlocks)
	}
}

func TestSharedCPUTierPrefixCountsCompleteChunks(t *testing.T) {
	keys := []kvblock.BlockHash{1, 2, 3, 4}
	backends := kvcache.DefaultKVCacheBackendConfig()
	walked, idx := newMatcher(t, backends)
	require.NoError(t, idx.Add(t.Context(), nil, keys[:3], []kvblock.PodEntry{{PodIdentifier: "a", DeviceTier: kvcache.GPUTier}}))
	require.NoError(t, idx.Add(t.Context(), nil, keys, []kvblock.PodEntry{{PodIdentifier: "pool", DeviceTier: kvcache.CPUTier}}))
	readers := map[string]kvcache.SharedCPUReader{"a": {Pool: "pool", BlocksPerChunk: 2, MinLoadBlocks: 2}}
	for _, matcher := range []*kvcache.Indexer{walked, newMaterializedMatcher(idx, backends)} {
		got, err := matcher.MatchBlockKeysWithSharedCPU(t.Context(), keys, sets.New("a"), readers)
		require.NoError(t, err)
		assertPodMatches(t, map[string]kvcache.PodMatch{
			"a": {MatchedBlocks: 3, ConfirmedBlocks: 3, WeightedScore: 3, BlocksByTier: map[string]int{kvcache.GPUTier: 3, kvcache.NodeCPUTier: 2}},
		}, got)
	}
}

func TestSharedCPUTailOnly(t *testing.T) {
	keys := []kvblock.BlockHash{1, 2, 3, 4}
	backends := []*kvcache.KVCacheBackendConfig{{Name: kvcache.GPUTier, Weight: 1}, {Name: kvcache.NodeCPUTier, Weight: 0.25, TailOnly: true}}
	walked, idx := newMatcher(t, backends)
	require.NoError(t, idx.Add(t.Context(), nil, keys[:2], []kvblock.PodEntry{{PodIdentifier: "a", DeviceTier: kvcache.GPUTier}}))
	require.NoError(t, idx.Add(t.Context(), nil, keys, []kvblock.PodEntry{{PodIdentifier: "pool", DeviceTier: kvcache.CPUTier}}))
	reader := kvcache.SharedCPUReader{Pool: "pool", BlocksPerChunk: 2, MinLoadBlocks: 1}
	readers := map[string]kvcache.SharedCPUReader{"b": reader, "c": {Pool: "other", BlocksPerChunk: 2, MinLoadBlocks: 1}}
	for _, matcher := range []*kvcache.Indexer{walked, newMaterializedMatcher(idx, backends)} {
		got, err := matcher.MatchBlockKeysWithSharedCPU(t.Context(), keys, sets.New("a", "b", "c"), readers)
		require.NoError(t, err)
		assertPodMatches(t, map[string]kvcache.PodMatch{
			"a": {MatchedBlocks: 2, ConfirmedBlocks: 2, WeightedScore: 2, BlocksByTier: map[string]int{kvcache.GPUTier: 2}},
			"b": {MatchedBlocks: 4, ConfirmedBlocks: 4, WeightedScore: 0.5, BlocksByTier: map[string]int{kvcache.NodeCPUTier: 4}},
		}, got)
	}
}

func BenchmarkMatchBlockKeysWithSharedCPU(b *testing.B) {
	for _, n := range []int{8, 96} {
		b.Run(fmt.Sprintf("pods=%d", n), func(b *testing.B) {
			ctx := benchContext()
			idx, keys := benchIndex(b, n)
			pool := kvblock.PodEntry{PodIdentifier: "pool", DeviceTier: kvcache.CPUTier}
			require.NoError(b, idx.Add(ctx, nil, keys, []kvblock.PodEntry{pool}))
			indexer := benchMatcher(b, idx)
			candidates := sets.New[string]()
			readers := map[string]kvcache.SharedCPUReader{}
			for i := range n {
				pod := fmt.Sprintf("10.0.0.%d:8000", i)
				candidates.Insert(pod)
				readers[pod] = kvcache.SharedCPUReader{Pool: "pool", BlocksPerChunk: 2, MinLoadBlocks: 1}
			}
			b.ReportAllocs()
			for b.Loop() {
				got, err := indexer.MatchBlockKeysWithSharedCPU(ctx, keys, candidates, readers)
				if err != nil {
					b.Fatal(err)
				}
				requireMatches(b, got, n)
			}
		})
	}
}
