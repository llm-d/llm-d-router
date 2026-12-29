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
	"math/rand"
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
		name                         string
		start, end, prompt, servable int
		offload, mp                  int
	}{
		{"sub_chunk_load", 16, 32, 48, 48, 17, 32},
		{"two_chunks", 16, 48, 48, 48, 48, 48},
		{"missing_overlap", 17, 48, 48, 48, 17, 17},
		{"missing_last_block", 16, 47, 48, 48, 17, 32},
		{"servable_limit_inside_chunk", 16, 48, 31, 31, 17, 17},
		{"prompt_of_512_tokens", 16, 32, 32, 31, 17, 31},
		{"prompt_of_768_tokens", 16, 48, 48, 47, 47, 47},
		{"boundary_missing_last_block", 16, 31, 32, 31, 17, 17},
	} {
		t.Run(tt.name, func(t *testing.T) {
			backends := kvcache.DefaultKVCacheBackendConfig()
			walked, idx := newMatcher(t, backends)
			require.NoError(t, idx.Add(t.Context(), nil, keys[:17], []kvblock.PodEntry{
				{PodIdentifier: "offload", DeviceTier: kvcache.GPUTier},
				{PodIdentifier: "mp", DeviceTier: kvcache.GPUTier},
			}))
			require.NoError(t, idx.Add(t.Context(), nil, keys[tt.start:tt.end], []kvblock.PodEntry{{PodIdentifier: "pool", DeviceTier: kvcache.NodeCPUTier}}))
			want := map[string]kvcache.PodMatch{}
			for pod, n := range map[string]int{"offload": tt.offload, "mp": tt.mp} {
				want[pod] = kvcache.PodMatch{MatchedBlocks: n, ConfirmedBlocks: n, WeightedScore: 17 + 0.8*float64(n-17), BlocksByTier: map[string]int{kvcache.GPUTier: 17}}
			}
			for _, matcher := range []*kvcache.Indexer{walked, newMaterializedMatcher(idx, backends)} {
				got, err := matcher.MatchBlockKeysWithSharedCPU(t.Context(), keys[:tt.prompt], tt.servable, candidates, readers)
				require.NoError(t, err)
				assertPodMatches(t, want, got)
			}
		})
	}
}

func TestSharedCPUReaders(t *testing.T) {
	keys := []kvblock.BlockHash{1, 2, 3, 4}
	candidates := sets.New("a", "b", "c")
	pool := kvblock.PodEntry{PodIdentifier: "pool", DeviceTier: kvcache.NodeCPUTier}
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
		got, err := matcher.MatchBlockKeysWithSharedCPU(t.Context(), keys, len(keys), candidates, readers)
		require.NoError(t, err)
		assertPodMatches(t, map[string]kvcache.PodMatch{
			"a": {MatchedBlocks: 4, ConfirmedBlocks: 4, WeightedScore: 3.6, BlocksByTier: map[string]int{kvcache.GPUTier: 2, kvcache.NodeCPUTier: 4}},
			"b": {MatchedBlocks: 4, ConfirmedBlocks: 4, WeightedScore: 3.2, BlocksByTier: map[string]int{kvcache.NodeCPUTier: 4}},
			"c": {MatchedBlocks: 1, ConfirmedBlocks: 1, WeightedScore: 0.8, BlocksByTier: map[string]int{kvcache.CPUTier: 1}},
		}, got)
		require.Equal(t, sets.New("a", "b", "c"), candidates)
		got, err = matcher.MatchBlockKeysWithSharedCPU(t.Context(), keys, len(keys), candidates, map[string]kvcache.SharedCPUReader{"b": reader})
		require.NoError(t, err)
		require.Equal(t, 2, got["a"].ConfirmedBlocks)
		require.Equal(t, 4, got["b"].ConfirmedBlocks)
	}
}

func TestSharedCPUDisjointPoolRuns(t *testing.T) {
	ctx := t.Context()
	keys := []kvblock.BlockHash{1, 2, 3, 4, 5, 6, 7, 8}
	cfg := kvcache.DefaultKVCacheBackendConfig()
	walk, idx := newMatcher(t, cfg)
	// Index ordinals can exceed the number of candidates and pools.
	for i := range 16 {
		other := kvblock.PodEntry{PodIdentifier: fmt.Sprintf("other-%d", i), DeviceTier: fmt.Sprintf("tier-%d", i)}
		require.NoError(t, idx.Add(ctx, nil, keys[:1], []kvblock.PodEntry{other}))
	}
	gpu := kvblock.PodEntry{PodIdentifier: "warm", DeviceTier: kvcache.GPUTier}
	pool := kvblock.PodEntry{PodIdentifier: "pool", DeviceTier: kvcache.NodeCPUTier}
	require.NoError(t, idx.Add(ctx, nil, keys[:4], []kvblock.PodEntry{gpu}))
	require.NoError(t, idx.Add(ctx, nil, keys[:2], []kvblock.PodEntry{pool}))
	require.NoError(t, idx.Add(ctx, nil, keys[4:], []kvblock.PodEntry{pool}))
	reader := kvcache.SharedCPUReader{Pool: "pool", BlocksPerChunk: 2, MinLoadBlocks: 2}
	readers := map[string]kvcache.SharedCPUReader{"warm": reader, "cold": reader}
	for _, m := range []*kvcache.Indexer{walk, newMaterializedMatcher(idx, cfg)} {
		got, err := m.MatchBlockKeysWithSharedCPU(ctx, keys, len(keys), sets.New("warm", "cold"), readers)
		require.NoError(t, err)
		assertPodMatches(t, map[string]kvcache.PodMatch{
			"warm": {MatchedBlocks: 8, ConfirmedBlocks: 8, WeightedScore: 7.2, BlocksByTier: map[string]int{kvcache.GPUTier: 4, kvcache.NodeCPUTier: 2}},
			"cold": {MatchedBlocks: 2, ConfirmedBlocks: 2, WeightedScore: 1.6, BlocksByTier: map[string]int{kvcache.NodeCPUTier: 2}},
		}, got)
	}
}

func TestSharedCPUServableLimit(t *testing.T) {
	keys := []kvblock.BlockHash{1, 2, 3, 4}
	hints := kvcache.NewSpeculativeIndex(time.Minute)
	hints.Add(keys, "hint")
	walked, materialized, idx := hintMatcher(t, kvcache.DefaultKVCacheBackendConfig(), hints)
	require.NoError(t, idx.Add(t.Context(), nil, keys, []kvblock.PodEntry{
		{PodIdentifier: "pool", DeviceTier: kvcache.NodeCPUTier},
		{PodIdentifier: "private", DeviceTier: kvcache.CPUTier},
		{PodIdentifier: "gpu", DeviceTier: kvcache.GPUTier},
	}))
	candidates := sets.New("reader", "private", "gpu", "hint")
	reader := kvcache.SharedCPUReader{Pool: "pool", BlocksPerChunk: 2, MinLoadBlocks: 2}
	readers := map[string]kvcache.SharedCPUReader{"reader": reader, "gpu": reader}
	for _, matcher := range []*kvcache.Indexer{walked, materialized} {
		got, err := matcher.MatchBlockKeysWithSharedCPU(t.Context(), keys, 3, candidates, readers)
		require.NoError(t, err)
		assertPodMatches(t, map[string]kvcache.PodMatch{
			"reader":  {MatchedBlocks: 3, ConfirmedBlocks: 3, WeightedScore: 2.4, BlocksByTier: map[string]int{kvcache.NodeCPUTier: 3}},
			"private": {MatchedBlocks: 3, ConfirmedBlocks: 3, WeightedScore: 2.4, BlocksByTier: map[string]int{kvcache.CPUTier: 3}},
			"gpu":     {MatchedBlocks: 3, ConfirmedBlocks: 3, WeightedScore: 3, BlocksByTier: map[string]int{kvcache.GPUTier: 3, kvcache.NodeCPUTier: 3}},
			"hint":    {MatchedBlocks: 3, WeightedScore: 3, BlocksByTier: map[string]int{kvcache.SpeculativeTier: 3}},
		}, got)
	}
}

func TestSharedCPURequiresConfirmedStart(t *testing.T) {
	keys := []kvblock.BlockHash{1, 2, 3}
	hints := kvcache.NewSpeculativeIndex(time.Minute)
	hints.Add(keys[:1], "a")
	walked, materialized, idx := hintMatcher(t, kvcache.DefaultKVCacheBackendConfig(), hints)
	populateIndex(t, idx, map[kvblock.BlockHash][]kvblock.PodEntry{
		1: {{PodIdentifier: "pool", DeviceTier: kvcache.NodeCPUTier, Speculative: true}, {PodIdentifier: "pool", DeviceTier: kvcache.GPUTier}},
		2: {{PodIdentifier: "pool", DeviceTier: kvcache.NodeCPUTier}},
		3: {{PodIdentifier: "pool", DeviceTier: kvcache.NodeCPUTier}},
	})
	readers := map[string]kvcache.SharedCPUReader{"a": {Pool: "pool", BlocksPerChunk: 1, MinLoadBlocks: 1}}
	for _, matcher := range []*kvcache.Indexer{walked, materialized} {
		got, err := matcher.MatchBlockKeysWithSharedCPU(t.Context(), keys, len(keys), sets.New("a"), readers)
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
		1: {{PodIdentifier: "pool", DeviceTier: kvcache.NodeCPUTier, HasGroup: true}},
		2: {{PodIdentifier: "pool", DeviceTier: kvcache.NodeCPUTier, HasGroup: true, GroupIdx: 1}},
	})
	readers := map[string]kvcache.SharedCPUReader{"a": {Pool: "pool", BlocksPerChunk: 1, MinLoadBlocks: 1}}
	for _, matcher := range []*kvcache.Indexer{walked, newMaterializedMatcher(idx, backends)} {
		got, err := matcher.MatchBlockKeysWithSharedCPU(t.Context(), keys, len(keys), sets.New("a"), readers)
		require.NoError(t, err)
		require.Equal(t, 1, got["a"].ConfirmedBlocks)
	}
}

func TestSharedCPUTierPrefixCountsCompleteChunks(t *testing.T) {
	keys := []kvblock.BlockHash{1, 2, 3, 4}
	backends := kvcache.DefaultKVCacheBackendConfig()
	walked, idx := newMatcher(t, backends)
	require.NoError(t, idx.Add(t.Context(), nil, keys[:3], []kvblock.PodEntry{{PodIdentifier: "a", DeviceTier: kvcache.GPUTier}}))
	require.NoError(t, idx.Add(t.Context(), nil, keys, []kvblock.PodEntry{{PodIdentifier: "pool", DeviceTier: kvcache.NodeCPUTier}}))
	readers := map[string]kvcache.SharedCPUReader{"a": {Pool: "pool", BlocksPerChunk: 2, MinLoadBlocks: 2}}
	for _, matcher := range []*kvcache.Indexer{walked, newMaterializedMatcher(idx, backends)} {
		got, err := matcher.MatchBlockKeysWithSharedCPU(t.Context(), keys, len(keys), sets.New("a"), readers)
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
	require.NoError(t, idx.Add(t.Context(), nil, keys, []kvblock.PodEntry{{PodIdentifier: "pool", DeviceTier: kvcache.NodeCPUTier}}))
	reader := kvcache.SharedCPUReader{Pool: "pool", BlocksPerChunk: 2, MinLoadBlocks: 1}
	readers := map[string]kvcache.SharedCPUReader{"b": reader, "c": {Pool: "other", BlocksPerChunk: 2, MinLoadBlocks: 1}}
	for _, matcher := range []*kvcache.Indexer{walked, newMaterializedMatcher(idx, backends)} {
		got, err := matcher.MatchBlockKeysWithSharedCPU(t.Context(), keys, len(keys), sets.New("a", "b", "c"), readers)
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
			pool := kvblock.PodEntry{PodIdentifier: "pool", DeviceTier: kvcache.NodeCPUTier}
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
				got, err := indexer.MatchBlockKeysWithSharedCPU(ctx, keys, len(keys), candidates, readers)
				if err != nil {
					b.Fatal(err)
				}
				requireMatches(b, got, n)
			}
		})
	}
}

// Each pool holds the whole 128K-token prompt. A change in GPU coverage
// makes the matcher reconsider which tier each endpoint can use.
func BenchmarkSharedCPUVariedPrefixes(b *testing.B) {
	const pods, perNode, nKeys, chunk = 500, 8, 8192, 16
	ctx := benchContext()
	keys := make([]kvblock.BlockHash, nKeys)
	for i := range keys {
		keys[i] = kvblock.BlockHash(i + 1)
	}
	for _, lengths := range []int{8, pods} {
		b.Run(fmt.Sprintf("lengths=%d", lengths), func(b *testing.B) {
			idx, err := kvblock.NewInMemoryIndex(&kvblock.InMemoryIndexConfig{Size: 1 << 16, PodCacheSize: 1024})
			require.NoError(b, err)
			candidates := sets.New[string]()
			readers := make(map[string]kvcache.SharedCPUReader, pods)
			step := nKeys / lengths / chunk * chunk
			for p := range pods {
				pod := fmt.Sprintf("10.0.%d.%d:8000", p/256, p%256)
				pool := fmt.Sprintf("node-%d", p/perNode)
				candidates.Insert(pod)
				readers[pod] = kvcache.SharedCPUReader{Pool: pool, BlocksPerChunk: chunk, MinLoadBlocks: chunk}
				prefix := step * (1 + p%lengths)
				require.NoError(b, idx.Add(ctx, nil, keys[:prefix], []kvblock.PodEntry{{PodIdentifier: pod, DeviceTier: kvcache.GPUTier}}))
				if p%perNode == 0 {
					require.NoError(b, idx.Add(ctx, nil, keys, []kvblock.PodEntry{{PodIdentifier: pool, DeviceTier: kvcache.NodeCPUTier}}))
				}
			}
			indexer := benchMatcher(b, idx)
			b.Run("private", func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					m, err := indexer.MatchBlockKeys(ctx, keys, candidates)
					if err != nil || len(m) != pods {
						b.Fatalf("matched %d pods, want %d: %v", len(m), pods, err)
					}
				}
			})
			b.Run("shared", func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					m, err := indexer.MatchBlockKeysWithSharedCPU(ctx, keys, len(keys), candidates, readers)
					if err != nil || len(m) != pods {
						b.Fatalf("matched %d pods, want %d: %v", len(m), pods, err)
					}
				}
			})
		})
	}
}

// With no usable pool inventory, attaching a reader must preserve every
// private score, including hints and tail-only tiers.
func TestSharedCPUPrivateParity(t *testing.T) {
	rng := rand.New(rand.NewSource(42)) //nolint:gosec // deterministic test inputs
	ctx := t.Context()
	tiers := []string{kvcache.GPUTier, kvcache.CPUTier, "storage"}
	candidates := sets.New("reader", "private")
	readers := map[string]kvcache.SharedCPUReader{"reader": {Pool: "pool", BlocksPerChunk: 4, MinLoadBlocks: 1}}
	keys := make([]kvblock.BlockHash, 24)
	for i := range keys {
		keys[i] = kvblock.BlockHash(i + 1)
	}
	for trial := range 128 {
		backends := kvcache.DefaultKVCacheBackendConfig()
		backends[1].TailOnly = trial%2 == 0
		hints := kvcache.NewSpeculativeIndex(time.Minute)
		walk, lookup, index := hintMatcher(t, backends, hints)
		for _, pod := range []string{"reader", "private", "outside"} {
			for _, tier := range tiers {
				start := 0
				if rng.Intn(3) == 0 {
					start = rng.Intn(len(keys))
				}
				end := start + 1 + rng.Intn(len(keys)-start)
				e := kvblock.PodEntry{PodIdentifier: pod, DeviceTier: tier, Speculative: rng.Intn(5) == 0}
				require.NoError(t, index.Add(ctx, nil, keys[start:end], []kvblock.PodEntry{e}))
			}
			if rng.Intn(2) == 0 {
				hints.Add(keys[:1+rng.Intn(len(keys))], pod)
			}
		}
		n := len(keys) - rng.Intn(2)
		for _, m := range []*kvcache.Indexer{walk, lookup} {
			want, err := m.MatchBlockKeys(ctx, keys[:n], candidates)
			require.NoError(t, err)
			got, err := m.MatchBlockKeysWithSharedCPU(ctx, keys, n, candidates, readers)
			require.NoError(t, err)
			assertPodMatches(t, want, got)
		}
	}
}

func TestSharedCPUIndependentPaths(t *testing.T) {
	keys := []kvblock.BlockHash{1, 2, 3, 4, 5, 6, 7, 8}
	candidates := sets.New("reader")
	readers := map[string]kvcache.SharedCPUReader{"reader": {Pool: "pool", BlocksPerChunk: 2, MinLoadBlocks: 2}}
	for _, tt := range []struct {
		name                                      string
		cpuStart, cpuEnd, gpuStart, poolEnd, want int
	}{
		{"longer_private", 0, 5, 5, 4, 7},
		{"private_tie", 0, 5, 5, 8, 7},
		{"unreachable_private_suffix", 2, 4, 7, 2, 2},
		{"shared_extends_further", 0, 2, 7, 6, 6},
	} {
		t.Run(tt.name, func(t *testing.T) {
			cfg := kvcache.DefaultKVCacheBackendConfig()
			walk, index := newMatcher(t, cfg)
			ctx := t.Context()
			require.NoError(t, index.Add(ctx, nil, keys[tt.cpuStart:tt.cpuEnd], []kvblock.PodEntry{{PodIdentifier: "reader", DeviceTier: kvcache.CPUTier}}))
			if tt.gpuStart < 7 {
				require.NoError(t, index.Add(ctx, nil, keys[tt.gpuStart:7], []kvblock.PodEntry{{PodIdentifier: "reader", DeviceTier: kvcache.GPUTier}}))
			}
			require.NoError(t, index.Add(ctx, nil, keys[:tt.poolEnd], []kvblock.PodEntry{{PodIdentifier: "pool", DeviceTier: kvcache.NodeCPUTier}}))
			for _, m := range []*kvcache.Indexer{walk, newMaterializedMatcher(index, cfg)} {
				private, err := m.MatchBlockKeys(ctx, keys[:7], candidates)
				require.NoError(t, err)
				got, err := m.MatchBlockKeysWithSharedCPU(ctx, keys, 7, candidates, readers)
				require.NoError(t, err)
				match := got["reader"]
				require.Equal(t, tt.want, match.ConfirmedBlocks)
				require.Equal(t, tt.want, match.MatchedBlocks)
				require.Equal(t, private["reader"].BlocksByTier[kvcache.CPUTier], match.BlocksByTier[kvcache.CPUTier])
				if tt.want == private["reader"].ConfirmedBlocks {
					require.InDelta(t, private["reader"].WeightedScore, match.WeightedScore, 1e-6)
				}
			}
		})
	}
}
