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

package kvblock_test

import (
	"fmt"
	"math/rand"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	. "github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

func newSmallIndex(t *testing.T, size, podCacheSize int) *InMemoryIndex {
	t.Helper()
	index, err := NewInMemoryIndex(&InMemoryIndexConfig{Size: size, PodCacheSize: podCacheSize})
	require.NoError(t, err)
	return index
}

func onTier(pod, tier string) []PodEntry {
	return []PodEntry{{PodIdentifier: pod, DeviceTier: tier}}
}

func add(t *testing.T, index *InMemoryIndex, engineKeys, requestKeys []BlockHash, entries []PodEntry, geometry ...EngineGeometry) {
	t.Helper()
	require.NoError(t, index.Add(t.Context(), engineKeys, requestKeys, entries, geometry...))
}

func evict(t *testing.T, index *InMemoryIndex, engineKey BlockHash, entries []PodEntry) {
	t.Helper()
	require.NoError(t, index.Evict(t.Context(), EngineKey, []BlockHash{engineKey}, entries))
}

func holders(t *testing.T, index *InMemoryIndex, requestKey BlockHash) []PodEntry {
	t.Helper()
	hits, err := index.Lookup(t.Context(), []BlockHash{requestKey}, nil)
	require.NoError(t, err)
	return hits[requestKey]
}

// The case of #3503: a lookup keeps the request key of the first block in a full
// index, and its engine key was the oldest.
func TestInMemoryIndexRemovalResolvesAfterALookupKeptTheKey(t *testing.T) {
	index, pod := newSmallIndex(t, 2, 2), onTier("pod-a", "gpu")
	add(t, index, []BlockHash{101}, []BlockHash{201}, pod)
	add(t, index, []BlockHash{102}, []BlockHash{202}, pod)
	require.Equal(t, pod, holders(t, index, 201))
	add(t, index, []BlockHash{103}, []BlockHash{203}, pod)

	evict(t, index, 101, pod)
	assert.Empty(t, holders(t, index, 201))
}

// pod-0 keeps a block while engines that hash it differently come and go in an index
// for one key.
func TestInMemoryIndexRemovalResolvesWhileOtherEnginesComeAndGo(t *testing.T) {
	remove := func(t *testing.T, index *InMemoryIndex, engineKey BlockHash, pod []PodEntry) {
		t.Helper()
		evict(t, index, engineKey, pod)
	}
	leave := func(t *testing.T, index *InMemoryIndex, _ BlockHash, pod []PodEntry) {
		t.Helper()
		require.NoError(t, index.Clear(t.Context(), pod[0].PodIdentifier))
	}
	for _, tc := range []struct {
		name string
		// together is the number of pods that store the block under one engine key
		// before the first of them leaves.
		together int
		end      func(t *testing.T, index *InMemoryIndex, engineKey BlockHash, pod []PodEntry)
	}{
		{name: "one_removes_the_block", together: 1, end: remove},
		{name: "one_leaves", together: 1, end: leave},
		{name: "two_remove_the_block", together: 2, end: remove},
		{name: "two_leave", together: 2, end: leave},
	} {
		t.Run(tc.name, func(t *testing.T) {
			index, pod0 := newSmallIndex(t, 1, 3), onTier("pod-0", "gpu")
			add(t, index, []BlockHash{101}, []BlockHash{201}, pod0)
			for round := range 8 {
				engineKey := BlockHash(102 + round)
				for i := range tc.together {
					add(t, index, []BlockHash{engineKey}, []BlockHash{201}, onTier(fmt.Sprint("pod-", 1+i), "gpu"))
				}
				for i := range tc.together {
					tc.end(t, index, engineKey, onTier(fmt.Sprint("pod-", 1+i), "gpu"))
				}
			}
			require.Equal(t, pod0, holders(t, index, 201))
			require.LessOrEqual(t, index.Stats().EngineMappings, 1)

			evict(t, index, 101, pod0)
			assert.Empty(t, holders(t, index, 201))
		})
	}
}

// A store from an offload tier can arrive without tokens. The index then gets the
// request keys only, and the engine still removes the block by its engine key.
func TestInMemoryIndexRemovalResolvesForAnOffloadedBlock(t *testing.T) {
	aGPU, aCPU, bGPU, bCPU := onTier("pod-a", "gpu"), onTier("pod-a", "cpu"), onTier("pod-b", "gpu"), onTier("pod-b", "cpu")
	block := []BlockHash{201}
	for _, tc := range []struct {
		name string
		// store leaves only offloaded in the index, which is stored under engine key 101.
		store     func(t *testing.T, index *InMemoryIndex)
		offloaded []PodEntry
	}{
		{name: "same_pod", offloaded: aCPU, store: func(t *testing.T, index *InMemoryIndex) {
			add(t, index, []BlockHash{101}, block, aGPU)
			add(t, index, []BlockHash{101}, block, aCPU)
			evict(t, index, 101, aGPU)
		}},
		{name: "same_pod_after_a_reset", offloaded: aCPU, store: func(t *testing.T, index *InMemoryIndex) {
			add(t, index, []BlockHash{101}, block, aGPU)
			require.NoError(t, index.Clear(t.Context(), "pod-a"))
			add(t, index, []BlockHash{101}, block, aCPU)
		}},
		{name: "other_pod_with_the_same_hashes", offloaded: bCPU, store: func(t *testing.T, index *InMemoryIndex) {
			add(t, index, []BlockHash{101}, block, aGPU)
			add(t, index, []BlockHash{101}, block, bCPU)
			evict(t, index, 101, aGPU)
		}},
		{name: "other_pod_with_other_hashes", offloaded: aCPU, store: func(t *testing.T, index *InMemoryIndex) {
			add(t, index, []BlockHash{101}, block, aGPU)
			add(t, index, []BlockHash{102}, block, bGPU)
			evict(t, index, 101, aGPU)
			add(t, index, []BlockHash{101}, block, aCPU)
			evict(t, index, 102, bGPU)
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			index := newSmallIndex(t, 2, 4)
			tc.store(t, index)
			// Engines that hash the block differently come and go.
			for engineKey := BlockHash(103); engineKey < 107; engineKey++ {
				add(t, index, []BlockHash{engineKey}, block, onTier("pod-c", "gpu"))
				evict(t, index, engineKey, onTier("pod-c", "gpu"))
			}
			require.Equal(t, tc.offloaded, holders(t, index, 201))

			evict(t, index, 101, tc.offloaded)
			assert.Empty(t, holders(t, index, 201))
		})
	}
}

// Every engine block of a canonical block can be the one that the engine removes
// first, also one that ends inside the canonical block.
func TestInMemoryIndexRemovalResolvesForEveryEngineBlock(t *testing.T) {
	for _, tc := range []struct {
		name                    string
		engineKeys, requestKeys []BlockHash
		geometry                []EngineGeometry
	}{
		{name: "smaller_engine_blocks", engineKeys: []BlockHash{101, 102, 103, 104}, requestKeys: []BlockHash{201}},
		{
			name: "engine_blocks_across_canonical_ones", engineKeys: []BlockHash{101, 102, 103, 104, 105, 106, 107, 108},
			requestKeys: []BlockHash{201, 202, 203}, geometry: []EngineGeometry{{BlockSize: 24, CanonicalBlockSize: 64}},
		},
		{name: "larger_engine_blocks", engineKeys: []BlockHash{101}, requestKeys: []BlockHash{201, 202, 203, 204}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			podA, podB := onTier("pod-a", "gpu"), onTier("pod-b", "gpu")
			for _, first := range tc.engineKeys {
				index := newSmallIndex(t, len(tc.requestKeys), 2)
				add(t, index, tc.engineKeys, tc.requestKeys, podA, tc.geometry...)
				other := make([]BlockHash, len(tc.engineKeys))
				for i := range other {
					other[i] = tc.engineKeys[i] + 1000
				}
				add(t, index, other, tc.requestKeys, podB, tc.geometry...)
				require.NoError(t, index.Evict(t.Context(), EngineKey, other, podB))

				groups, err := index.GetRequestKeys(t.Context(), []BlockHash{first})
				require.NoError(t, err)
				require.NotEmpty(t, groups[0], "engine key %s", first)
				evict(t, index, first, podA)
				for _, requestKey := range groups[0] {
					assert.Empty(t, holders(t, index, requestKey), "engine key %s", first)
				}
			}
		})
	}
}

// The index keeps an engine key for each pod entry, and gives up the others beyond
// its size.
func TestInMemoryIndexEngineKeysFollowTheEntries(t *testing.T) {
	const size = 2
	four := func(first BlockHash) []BlockHash { return []BlockHash{first, first + 1, first + 2, first + 3} }
	podA, podB, podC := onTier("pod-a", "gpu"), onTier("pod-b", "gpu"), onTier("pod-c", "gpu")
	index := newSmallIndex(t, size, 2)

	add(t, index, four(100), []BlockHash{201}, podA)
	add(t, index, four(110), []BlockHash{202}, podA)
	add(t, index, four(120), []BlockHash{202}, podB)
	assert.Equal(t, 12, index.Stats().EngineMappings)

	// A request key holds two pods, so pod-c replaces pod-a on 202.
	add(t, index, four(130), []BlockHash{202}, podC)
	assert.Equal(t, 12, index.Stats().EngineMappings)

	// The index holds two request keys, so 203 replaces 201.
	add(t, index, four(140), []BlockHash{203}, podA)
	assert.Equal(t, 12, index.Stats().EngineMappings)

	for _, pod := range []string{"pod-a", "pod-b", "pod-c"} {
		require.NoError(t, index.Clear(t.Context(), pod))
	}
	assert.LessOrEqual(t, index.Stats().EngineMappings, size)
}

// Pods store, look up, offload and remove random blocks in an index that is too small
// for them. Whatever happened before, a removal by engine key reaches the pod's entry.
func TestInMemoryIndexRemovalResolvesAfterRandomUse(t *testing.T) {
	const size, pods, blocks, steps = 16, 3, 60, 250
	for _, tc := range []struct {
		name string
		// engine and request are the numbers of keys in one store.
		engine, request int
		// ownHashes gives each start of a pod its own engine keys.
		ownHashes bool
	}{
		{name: "same_hashes", engine: 1, request: 1},
		{name: "own_hashes", engine: 1, request: 1, ownHashes: true},
		{name: "smaller_engine_blocks", engine: 4, request: 1, ownHashes: true},
		{name: "larger_engine_blocks", engine: 1, request: 4, ownHashes: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			index, rng := newSmallIndex(t, size, 2*pods), rand.New(rand.NewSource(1))
			var starts [pods]int
			// stored holds the tiers on which an engine holds a block.
			stored := map[[2]int]map[string]bool{}
			for step := range steps {
				pod, block := rng.Intn(pods), rng.Intn(blocks)
				if rng.Intn(3) == 0 {
					block = rng.Intn(4) // Lookups keep these in the index.
				}
				id, held := [2]int{pod, block}, fmt.Sprint("pod-", pod)
				var engineKeys, requestKeys []BlockHash
				for i := range tc.engine {
					key := 1_000_000 + block*tc.engine + i
					if tc.ownHashes {
						key += (1 + pod + pods*starts[pod]) * 1_000_000
					}
					engineKeys = append(engineKeys, BlockHash(key))
				}
				for i := range tc.request {
					requestKeys = append(requestKeys, BlockHash(1+block*tc.request+i))
				}
				switch action := rng.Intn(20); {
				case action == 0:
					require.NoError(t, index.Clear(t.Context(), held))
					for b := range blocks {
						delete(stored, [2]int{pod, b})
					}
					starts[pod]++
				case action < 8:
					add(t, index, engineKeys, requestKeys, onTier(held, "gpu"))
					if stored[id] == nil {
						stored[id] = map[string]bool{}
					}
					stored[id]["gpu"] = true
				case action < 11 && stored[id] != nil:
					// The event pool pairs each request key with the engine key that completes its block.
					var completing []BlockHash
					for i := range tc.request {
						completing = append(completing, engineKeys[max((i+1)*tc.engine/tc.request-1, 0)])
					}
					add(t, index, completing, requestKeys, onTier(held, "cpu"))
					stored[id]["cpu"] = true
				case action < 14:
					holders(t, index, requestKeys[0])
				default:
					for tier := range stored[id] {
						entry := onTier(held, tier)
						require.NoError(t, index.Evict(t.Context(), EngineKey, engineKeys, entry))
						delete(stored[id], tier)
						for _, requestKey := range requestKeys {
							require.NotContains(t, holders(t, index, requestKey), entry[0], "step %d: block %d", step, block)
						}
						break
					}
				}
			}
		})
	}
}

// Pods that store and remove the same blocks at the same time leave an empty index.
func TestInMemoryIndexConcurrentRemovalsLeaveNoEntry(t *testing.T) {
	const pods, blocks, rounds = 4, 16, 12
	index := newSmallIndex(t, blocks, 2*pods)
	var wg sync.WaitGroup
	for pod := range pods {
		wg.Add(1)
		go func() {
			defer wg.Done()
			gpu, cpu := onTier(fmt.Sprint("pod-", pod), "gpu"), onTier(fmt.Sprint("pod-", pod), "cpu")
			for round := range rounds {
				var engineKeys, requestKeys []BlockHash
				for block := range blocks {
					// Every second pod has its own hashes, new ones in each round.
					seed := pod % 2 * (1 + pod + pods*round)
					engineKeys = append(engineKeys, BlockHash(1_000_000*(1+seed)+block))
					requestKeys = append(requestKeys, BlockHash(1+block))
				}
				assert.NoError(t, index.Add(t.Context(), engineKeys, requestKeys, gpu))
				assert.NoError(t, index.Add(t.Context(), engineKeys, requestKeys, cpu))
				assert.NoError(t, index.Evict(t.Context(), EngineKey, engineKeys, gpu))
				if round%4 == 3 {
					assert.NoError(t, index.Clear(t.Context(), cpu[0].PodIdentifier))
				} else {
					assert.NoError(t, index.Evict(t.Context(), EngineKey, engineKeys, cpu))
				}
			}
		}()
	}
	wg.Wait()
	assert.Zero(t, index.Stats().ResidentKeys)
	assert.LessOrEqual(t, index.Stats().EngineMappings, blocks)
}

// An Add without engine keys refreshes an entry and leaves it under the engine key it
// was stored under, also when the key's other entries are under another one.
func TestInMemoryIndexRefreshKeepsTheEngineKey(t *testing.T) {
	index, podA, podB := newSmallIndex(t, 2, 4), onTier("pod-a", "gpu"), onTier("pod-b", "gpu")
	add(t, index, []BlockHash{101}, []BlockHash{201}, podA)
	add(t, index, []BlockHash{102}, []BlockHash{201}, podB)
	add(t, index, nil, []BlockHash{201}, podA)
	require.Equal(t, []PodEntry{podB[0], podA[0]}, holders(t, index, 201))

	// The table is full, so it forgets an engine key as soon as no entry is under it.
	add(t, index, []BlockHash{103}, []BlockHash{202}, podA)
	evict(t, index, 101, podA)
	assert.Equal(t, podB, holders(t, index, 201))
}

// The request keys that GetRequestKeys returns stay as they are after the index forgets
// the engine key and stores others.
func TestInMemoryIndexRequestKeysOutliveTheEngineKey(t *testing.T) {
	index, pod := newSmallIndex(t, 1, 2), onTier("pod-a", "gpu")
	add(t, index, []BlockHash{101}, []BlockHash{201}, pod)
	kept, err := index.GetRequestKeys(t.Context(), []BlockHash{101})
	require.NoError(t, err)
	for i := range BlockHash(4) {
		add(t, index, []BlockHash{102 + i}, []BlockHash{202 + i}, pod)
	}
	assert.Equal(t, [][]BlockHash{{201}}, kept)
}

// A full table forgets the engine keys that no entry is stored under in the order in
// which they lost their last entry.
func TestInMemoryIndexForgetsIdleEngineKeysInOrder(t *testing.T) {
	pod := onTier("pod-a", "gpu")
	for _, tc := range []struct {
		name string
		drop func(t *testing.T, index *InMemoryIndex)
		// want is the order of the engine keys.
		want []BlockHash
	}{
		{name: "removals", want: []BlockHash{103, 102, 104}, drop: func(t *testing.T, index *InMemoryIndex) {
			t.Helper()
			require.NoError(t, index.Evict(t.Context(), RequestKey, []BlockHash{203, 202, 204}, pod))
		}},
		// A clear goes from the oldest key to the newest one. Key 204 was added last
		// and can take the storage of key 201.
		{name: "clear", want: []BlockHash{102, 103, 104}, drop: func(t *testing.T, index *InMemoryIndex) {
			t.Helper()
			require.NoError(t, index.Clear(t.Context(), "pod-a"))
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			index := newSmallIndex(t, 4, 4)
			for key := BlockHash(1); key <= 3; key++ {
				add(t, index, []BlockHash{100 + key}, []BlockHash{200 + key}, pod)
			}
			evict(t, index, 101, pod)
			add(t, index, []BlockHash{104}, []BlockHash{204}, pod)
			tc.drop(t, index)

			// One key is new in each round, and the table holds four.
			known := append([]BlockHash{101}, tc.want...)
			for round := range known {
				add(t, index, []BlockHash{BlockHash(110 + round)}, []BlockHash{BlockHash(210 + round)}, pod)
				for i, engineKey := range known {
					_, err := index.GetRequestKey(t.Context(), engineKey)
					assert.Equal(t, i > round, err == nil, "engine key %d in round %d", engineKey, round)
				}
			}
		})
	}
}
