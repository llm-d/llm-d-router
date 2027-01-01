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
	"maps"
	"math/rand"
	"slices"
	"testing"

	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/util/sets"

	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

// tierBlocks tells for each tier of an owner which blocks of the prompt it
// holds. Speculative entries stand under kvcache.SpeculativeTier.
type tierBlocks map[string][]bool

// randomRuns alternates between held and missing runs of up to maxRun blocks.
func randomRuns(rng *rand.Rand, n, maxRun int, startHeld bool) []bool {
	blocks := make([]bool, n)
	held := startHeld || rng.Intn(3) > 0
	for i := 0; i < n; held = !held {
		for end := min(n, i+1+rng.Intn(maxRun)); i < end; i++ {
			blocks[i] = held
		}
	}
	return blocks
}

// heldFrom counts the blocks in a row from start that at least one tier holds.
func heldFrom(start, n int, tiers ...[]bool) int {
	end := start
	for end < n && slices.ContainsFunc(tiers, func(blocks []bool) bool { return blocks != nil && blocks[end] }) {
		end++
	}
	return end - start
}

// sharedLoadEnd computes from the blocks alone where a reader's load ends, or
// 0 if the reader does not load. A load starts at the chunk that the GPU prefix
// ends in and takes complete chunks. It has to bring MinLoadBlocks beyond that
// prefix, and more of the servable prompt than the reader's own CPU tier does.
func sharedLoadEnd(own, pool tierBlocks, reader kvcache.SharedCPUReader, n, servable int) int {
	gpu := heldFrom(0, n, own[kvcache.GPUTier])
	start := gpu / reader.BlocksPerChunk * reader.BlocksPerChunk
	end := (start + heldFrom(start, n, pool[kvcache.NodeCPUTier])) / reader.BlocksPerChunk * reader.BlocksPerChunk
	if end-gpu < reader.MinLoadBlocks || min(end, servable) <= heldFrom(0, n, own[kvcache.GPUTier], own[kvcache.CPUTier]) {
		return 0
	}
	return end
}

// afterLoad returns the blocks that a reader can use once its load has landed:
// the GPU prefix, the loaded blocks and what its own CPU tier holds before the
// end of the load.
func afterLoad(own tierBlocks, n, end int) tierBlocks {
	gpu := heldFrom(0, n, own[kvcache.GPUTier])
	next := tierBlocks{
		kvcache.GPUTier:         make([]bool, n),
		kvcache.CPUTier:         make([]bool, n),
		kvcache.NodeCPUTier:     make([]bool, n),
		kvcache.SpeculativeTier: own[kvcache.SpeculativeTier],
	}
	for i := range end {
		next[kvcache.GPUTier][i] = i < gpu
		next[kvcache.NodeCPUTier][i] = i >= gpu
		next[kvcache.CPUTier][i] = own[kvcache.CPUTier] != nil && own[kvcache.CPUTier][i]
	}
	return next
}

// addTierBlocks indexes every held block of every owner.
func addTierBlocks(t *testing.T, idx kvblock.Index, keys []kvblock.BlockHash, owners map[string]tierBlocks) {
	t.Helper()
	for _, owner := range slices.Sorted(maps.Keys(owners)) {
		for _, tier := range slices.Sorted(maps.Keys(owners[owner])) {
			entry := kvblock.PodEntry{PodIdentifier: owner, DeviceTier: tier}
			if tier == kvcache.SpeculativeTier {
				entry = kvblock.PodEntry{PodIdentifier: owner, Speculative: true}
			}
			for i, held := range owners[owner][tier] {
				if held {
					require.NoError(t, idx.Add(t.Context(), nil, keys[i:i+1], []kvblock.PodEntry{entry}))
				}
			}
		}
	}
}

// A reader that loads from its pool must match like a pod that holds the loaded
// blocks itself. Random layouts compare the two on both read paths: GPU runs
// with gaps, private CPU blocks, speculative entries, tail-only tiers, and pools
// with holes.
func TestSharedCPUMatchesLoadedBlocks(t *testing.T) {
	rng := rand.New(rand.NewSource(5624)) //nolint:gosec // deterministic test inputs
	loads := 0
	for trial := range 2000 {
		n := 1 + rng.Intn(40)
		servable := n - rng.Intn(min(n, 3))
		keys := make([]kvblock.BlockHash, n)
		for i := range keys {
			keys[i] = kvblock.BlockHash(i + 1)
		}

		owners := map[string]tierBlocks{}
		for i := range 1 + rng.Intn(2) {
			owners[fmt.Sprintf("pool-%d", i)] = tierBlocks{kvcache.NodeCPUTier: randomRuns(rng, n, 30, rng.Intn(4) > 0)}
		}
		candidates, readers := sets.New[string](), map[string]kvcache.SharedCPUReader{}
		for i := range 1 + rng.Intn(4) {
			pod := fmt.Sprintf("pod-%d", i)
			candidates.Insert(pod)
			owners[pod] = tierBlocks{kvcache.GPUTier: randomRuns(rng, n, 15, rng.Intn(4) > 0)}
			if rng.Intn(3) == 0 {
				owners[pod][kvcache.CPUTier] = randomRuns(rng, n, 15, rng.Intn(2) == 0)
			}
			if rng.Intn(4) == 0 {
				owners[pod][kvcache.SpeculativeTier] = randomRuns(rng, n, 15, rng.Intn(2) == 0)
			}
			if rng.Intn(5) > 0 {
				// Every third pool does not exist.
				readers[pod] = kvcache.SharedCPUReader{
					Pool:           fmt.Sprintf("pool-%d", rng.Intn(3)),
					BlocksPerChunk: 1 + rng.Intn(8),
					MinLoadBlocks:  1 + rng.Intn(8),
				}
			}
		}

		loaded, loadEnds := maps.Clone(owners), map[string]int{}
		for pod, reader := range readers {
			if end := sharedLoadEnd(owners[pod], owners[reader.Pool], reader, n, servable); end > 0 {
				loaded[pod] = afterLoad(owners[pod], n, end)
				loadEnds[pod] = min(end, servable)
				loads++
			}
		}

		backends := kvcache.DefaultKVCacheBackendConfig()
		for _, backend := range backends {
			backend.TailOnly = trial%2 == 1 && backend.Name != kvcache.GPUTier
		}
		private, loadedIndex := newMatcher(t, backends)
		addTierBlocks(t, loadedIndex, keys, loaded)
		want, err := private.MatchBlockKeys(t.Context(), keys[:servable], candidates)
		require.NoError(t, err)
		for pod, end := range loadEnds {
			// The match reports the end of the load, including the GPU prefix.
			want[pod].BlocksByTier[kvcache.NodeCPUTier] = end
		}

		walked, index := newMatcher(t, backends)
		addTierBlocks(t, index, keys, owners)
		for _, matcher := range []*kvcache.Indexer{walked, newMaterializedMatcher(index, backends)} {
			got, err := matcher.MatchBlockKeysWithSharedCPU(t.Context(), keys, servable, candidates, readers)
			require.NoError(t, err)
			assertPodMatches(t, want, got)
			require.False(t, t.Failed(), "trial %d: servable %d of %d, readers %+v, blocks %v", trial, servable, n, readers, owners)
		}
	}
	require.NotZero(t, loads)
}
