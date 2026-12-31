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

package kvblock

import (
	"context"
	"fmt"
	"math/rand/v2"
	"slices"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestInMemoryIndexEvictKeepsEntryAddedConcurrently races, for each public
// eviction entrypoint, the removal of a key's only entry against an Add that
// stores another entry on the key. The added entry must stay, although the
// removal empties the key when it runs first.
func TestInMemoryIndexEvictKeepsEntryAddedConcurrently(t *testing.T) {
	const (
		engineKey  BlockHash = 101
		requestKey BlockHash = 1
		trials               = 2000
	)
	podA := PodEntry{PodIdentifier: "10.0.0.1:8000", DeviceTier: "gpu"}
	podB := PodEntry{PodIdentifier: "10.0.0.2:8000", DeviceTier: "gpu"}

	tests := []struct {
		name  string
		evict func(context.Context, *InMemoryIndex) error
	}{
		{
			name: "Evict by request key",
			evict: func(ctx context.Context, idx *InMemoryIndex) error {
				return idx.Evict(ctx, RequestKey, []BlockHash{requestKey}, []PodEntry{podA})
			},
		},
		{
			name: "Evict by engine key",
			evict: func(ctx context.Context, idx *InMemoryIndex) error {
				return idx.Evict(ctx, EngineKey, []BlockHash{engineKey}, []PodEntry{podA})
			},
		},
		{
			name: "Clear",
			evict: func(ctx context.Context, idx *InMemoryIndex) error {
				return idx.Clear(ctx, podA.PodIdentifier)
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := t.Context()
			for range trials {
				idx, err := NewInMemoryIndex(nil)
				require.NoError(t, err)
				require.NoError(t, idx.Add(ctx, []BlockHash{engineKey}, []BlockHash{requestKey}, []PodEntry{podA}))

				start, evicted := make(chan struct{}), make(chan error, 1)
				go func() {
					<-start
					evicted <- tt.evict(ctx, idx)
				}()
				close(start)
				require.NoError(t, idx.Add(ctx, nil, []BlockHash{requestKey}, []PodEntry{podB}))
				require.NoError(t, <-evicted)

				got, err := idx.Lookup(ctx, []BlockHash{requestKey}, nil)
				require.NoError(t, err)
				require.Equal(t, []PodEntry{podB}, got[requestKey])
			}
		})
	}
}

// TestInMemoryIndexEngineEvictKeepsMappingAddedConcurrently races one pod's
// engine-key eviction of a block against another pod's store of the same
// block. The surviving entry must stay reachable through its engine key, or
// later removals and child stores for that engine key cannot resolve it.
func TestInMemoryIndexEngineEvictKeepsMappingAddedConcurrently(t *testing.T) {
	ctx := t.Context()
	const (
		engineKey  BlockHash = 9001
		requestKey BlockHash = 1
		trials               = 20000
	)
	podA := PodEntry{PodIdentifier: "10.0.0.1:8000", DeviceTier: "gpu"}
	podB := PodEntry{PodIdentifier: "10.0.0.2:8000", DeviceTier: "gpu"}

	for i := range trials {
		idx, err := NewInMemoryIndex(nil)
		require.NoError(t, err)
		require.NoError(t, idx.Add(ctx, []BlockHash{engineKey}, []BlockHash{requestKey}, []PodEntry{podA}))

		var wg sync.WaitGroup
		start := make(chan struct{})
		wg.Add(2)
		go func() {
			defer wg.Done()
			<-start
			_ = idx.Evict(ctx, EngineKey, []BlockHash{engineKey}, []PodEntry{podA})
		}()
		go func() {
			defer wg.Done()
			<-start
			_ = idx.Add(ctx, []BlockHash{engineKey}, []BlockHash{requestKey}, []PodEntry{podB})
		}()
		close(start)
		wg.Wait()

		got, err := idx.GetRequestKey(ctx, engineKey)
		require.NoError(t, err, "trial %d: engine key mapping removed while pod B's entry remains", i)
		require.Equal(t, requestKey, got, "trial %d", i)
	}
}

// TestInMemoryIndexConcurrentWritersMatchSequentialModel runs one writer per
// pod entry, each issuing random stores and removals over a small shared key
// space. A writer's ops are sequential, as a kvevents shard's are per pod, so
// the final state of its entry on a key is fixed by its own last op on that
// key however the writers interleave. The test checks every entry against
// that, and that every key held through an engine key still resolves.
func TestInMemoryIndexConcurrentWritersMatchSequentialModel(t *testing.T) {
	const (
		pods   = 4
		keys   = 3
		ops    = 40
		rounds = 1000
	)
	engineKey := func(k int) BlockHash { return BlockHash(1000 + k) }
	requestKey := func(k int) BlockHash { return BlockHash(1 + k) }

	type writer struct {
		entry PodEntry
		// engine writers store and remove by engine key like kvevents;
		// the others write speculative entries like PreRequest.
		engine bool
		// clear lets the writer clear its pod, which also removes the pod's
		// speculative entries, so it is only set when no speculative writer runs.
		clear bool
		// clearTiers limits that clear to the writer's own tier when another
		// writer holds the pod's entries on a second tier.
		clearTiers []string
		present    [keys]bool
	}

	tests := []struct {
		name        string
		speculative bool
		twoTiers    bool
	}{
		{name: "engine and speculative writers", speculative: true},
		{name: "engine writers with clear"},
		{name: "engine_writers_on_two_tiers_with_tier_clear", twoTiers: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			for r := range rounds {
				idx, err := NewInMemoryIndex(nil)
				require.NoError(t, err)

				var writers []*writer
				for p := range pods {
					id := fmt.Sprintf("10.0.0.%d:8000", p+1)
					if tc.twoTiers {
						for _, tier := range []string{"gpu", "cpu"} {
							writers = append(writers, &writer{
								entry: PodEntry{PodIdentifier: id, DeviceTier: tier}, engine: true, clear: true, clearTiers: []string{tier},
							})
						}
						continue
					}
					writers = append(writers, &writer{
						entry: PodEntry{PodIdentifier: id, DeviceTier: "gpu"}, engine: true, clear: !tc.speculative,
					})
					if tc.speculative {
						writers = append(writers, &writer{entry: PodEntry{PodIdentifier: id, Speculative: true}})
					}
				}

				var wg sync.WaitGroup
				start := make(chan struct{})
				for i, w := range writers {
					wg.Add(1)
					go func() {
						defer wg.Done()
						rng := rand.New(rand.NewPCG(uint64(r), uint64(i))) //#nosec G404 -- test data
						entries := []PodEntry{w.entry}
						<-start
						for range ops {
							k := rng.IntN(keys)
							switch op := rng.IntN(4); {
							case op == 0 && w.engine:
								_ = idx.Add(ctx, []BlockHash{engineKey(k)}, []BlockHash{requestKey(k)}, entries)
								w.present[k] = true
							case op == 0:
								_ = idx.Add(ctx, nil, []BlockHash{requestKey(k)}, entries)
								w.present[k] = true
							case op == 1 && w.engine:
								_ = idx.Evict(ctx, EngineKey, []BlockHash{engineKey(k)}, entries)
								w.present[k] = false
							case op == 3 && w.clear:
								_ = idx.Clear(ctx, w.entry.PodIdentifier, w.clearTiers...)
								w.present = [keys]bool{}
							default:
								_ = idx.Evict(ctx, RequestKey, []BlockHash{requestKey(k)}, entries)
								w.present[k] = false
							}
						}
					}()
				}
				close(start)
				wg.Wait()
				requireConsistent(t, idx)

				for k := range keys {
					// Lookup stops at the first missing key, so each key is looked up on its own.
					got, err := idx.Lookup(ctx, []BlockHash{requestKey(k)}, nil)
					require.NoError(t, err)
					heldByEngineWriter := false
					for _, w := range writers {
						require.Equal(t, w.present[k], slices.Contains(got[requestKey(k)], w.entry),
							"round %d: entry %v on key %d", r, w.entry, requestKey(k))
						heldByEngineWriter = heldByEngineWriter || (w.engine && w.present[k])
					}
					if heldByEngineWriter {
						_, err := idx.GetRequestKey(ctx, engineKey(k))
						require.NoError(t, err, "round %d: engine key %d does not resolve", r, engineKey(k))
					}
				}
			}
		})
	}
}

// One Add keeps every key it inserts, even when the eviction hand sits just
// behind the head, so a lookup right after it finds the whole chain.
func TestInMemoryIndexAddKeepsItsOwnChain(t *testing.T) {
	ctx := context.Background()
	idx, err := NewInMemoryIndex(&InMemoryIndexConfig{Size: 4, PodCacheSize: 4})
	require.NoError(t, err)
	entries := []PodEntry{{PodIdentifier: "pod-a", DeviceTier: "gpu"}}
	for k := BlockHash(1); k <= 4; k++ {
		require.NoError(t, idx.Add(ctx, nil, []BlockHash{k}, entries))
	}
	for _, k := range []BlockHash{1, 2, 4} {
		_, err := idx.Lookup(ctx, []BlockHash{k}, nil)
		require.NoError(t, err)
	}
	require.NoError(t, idx.Add(ctx, nil, []BlockHash{5, 6}, entries))
	found, err := idx.Lookup(ctx, []BlockHash{5, 6}, nil)
	require.NoError(t, err)
	assert.Len(t, found, 2)
}

// One Add can evict a key that it has inserted, with the only use of a set of entries.
func TestInMemoryIndexAddEvictsItsOwnKey(t *testing.T) {
	idx, err := NewInMemoryIndex(&InMemoryIndexConfig{Size: 1, PodCacheSize: 4})
	require.NoError(t, err)
	entries := []PodEntry{{PodIdentifier: "pod-a", DeviceTier: "gpu"}}
	require.NoError(t, idx.Add(t.Context(), []BlockHash{11, 12, 13}, []BlockHash{1, 2, 3}, entries))
	requireConsistent(t, idx)
	assert.Equal(t, []BlockHash{1}, keysOf(idx.data), "the first key of a chain is added last")
	assert.Equal(t, 1, idx.engineMappings.len())
}

// Clear reads the index in batches of slots.
func TestInMemoryIndexClearReachesEveryBatch(t *testing.T) {
	const keys = 2*holdingBatch + 1
	idx, err := NewInMemoryIndex(&InMemoryIndexConfig{Size: keys, PodCacheSize: 4})
	require.NoError(t, err)
	podA, podB := PodEntry{PodIdentifier: "pod-a", DeviceTier: "gpu"}, PodEntry{PodIdentifier: "pod-b", DeviceTier: "gpu"}
	requestKeys := make([]BlockHash, keys)
	for i := range requestKeys {
		requestKeys[i] = BlockHash(i + 1)
	}
	require.NoError(t, idx.Add(t.Context(), nil, requestKeys, []PodEntry{podA, podB}))
	require.NoError(t, idx.Clear(t.Context(), "pod-a"))
	requireConsistent(t, idx)

	found, err := idx.Lookup(t.Context(), requestKeys, nil)
	require.NoError(t, err)
	require.Len(t, found, keys)
	for key, entries := range found {
		require.Equal(t, []PodEntry{podB}, entries, "key %d", key)
	}
}

// requireConsistent checks the links and counts between the index's structures: a wrong
// one shows in an answer only once a slot is reused or a set or mapping is dropped.
func requireConsistent(t *testing.T, idx *InMemoryIndex) {
	t.Helper()
	idx.mu.Lock()
	defer idx.mu.Unlock()

	// The key list, and what its nodes hold.
	keysOfSet := map[*entrySet]int{}
	entriesOf := map[uint32]int{}
	nodes, mixed := 0, 0
	for slot, prev := idx.data.tail, uint32(0); slot != 0; slot, prev = idx.data.nodes.at(slot).prev, slot {
		n := idx.data.nodes.at(slot)
		nodes++
		require.Equal(t, slot, idx.data.slots[n.key])
		require.Equal(t, prev, n.next)
		require.True(t, prev == 0 || idx.data.nodes.at(prev).seq() < n.seq())
		set := n.set.Load()
		require.NotEmpty(t, set.list())
		keysOfSet[set]++
		if n.mapping != mixedMappings {
			entriesOf[n.mapping] += len(set.entries)
			continue
		}
		mixed++
		require.Len(t, idx.mixed[slot], len(set.entries))
		for _, mapping := range idx.mixed[slot] {
			entriesOf[mapping]++
		}
	}
	require.Len(t, idx.data.slots, nodes)
	require.Len(t, idx.mixed, mixed)
	require.Equal(t, int(idx.data.nodes.used), nodes+len(idx.data.nodes.free))

	// The sets.
	slots := 0
	for set, keys := range keysOfSet {
		require.Equal(t, keys, set.keys)
		require.Same(t, set, idx.sets.of(set.entries), "a set is found by its entries")
		slots += len(set.entries)
	}
	require.EqualValues(t, len(keysOfSet), idx.sets.count.Load())
	require.EqualValues(t, slots, idx.sets.slots.Load())

	// The mappings.
	table := idx.engineMappings
	engineKeys := map[uint32]int{}
	for engineKey, ref := range table.byEngineKey {
		m := table.mappings.at(ref >> 1)
		engineKeys[ref>>1]++
		if m.hasKeys() {
			require.Contains(t, table.keys.at(m.keys).engine, engineKey)
		} else {
			require.Equal(t, engineKey, m.engineKey)
		}
	}
	idle, multiple := 0, 0
	for slot := table.oldest; slot != 0; slot = table.mappings.at(slot).next {
		idle++
		require.EqualValues(t, mappingIdle, table.mappings.at(slot).entries)
		require.NotZero(t, engineKeys[slot])
	}
	live := 0
	for slot := uint32(1); slot <= table.mappings.used; slot++ {
		m := table.mappings.at(slot)
		if m.entries == mappingFree {
			require.Contains(t, table.mappings.free, slot)
			continue
		}
		live++
		if m.hasKeys() {
			multiple++
			require.Len(t, table.keys.at(m.keys).engine, engineKeys[slot])
		}
		if m.entries == mappingIdle {
			idle--
			require.Zero(t, entriesOf[slot])
		} else {
			require.Positive(t, m.entries, "a mapping without entries is idle or free")
			require.EqualValues(t, entriesOf[slot], m.entries)
		}
	}
	require.Zero(t, idle)
	require.Empty(t, table.unsettled)
	require.Equal(t, int(table.mappings.used), live+len(table.mappings.free))
	require.Equal(t, int(table.keys.used), multiple+len(table.keys.free))
}

// TestInMemoryIndexStaysConsistent checks the index's structures through random reads
// and writes that evict for capacity, drop entries over the per-key cap, and map engine
// keys to request keys one to one, many to one, and one to many.
func TestInMemoryIndexStaysConsistent(t *testing.T) {
	const keys, ops = 40, 200
	for seed := range uint64(60) {
		rng := rand.New(rand.NewPCG(seed, 0)) //#nosec G404 -- test data
		idx, err := NewInMemoryIndex(&InMemoryIndexConfig{Size: 1 + rng.IntN(keys), PodCacheSize: 1 + rng.IntN(5)})
		require.NoError(t, err)
		span := func(from, n int) []BlockHash {
			out := make([]BlockHash, n)
			for i := range out {
				out[i] = BlockHash(from + i)
			}
			return out
		}
		for op := range ops {
			pod := rng.IntN(4)
			entries := []PodEntry{{PodIdentifier: fmt.Sprintf("10.0.0.%d:8000", pod), DeviceTier: []string{"gpu", "cpu"}[rng.IntN(2)]}}
			if rng.IntN(5) == 0 {
				entries = append(entries, PodEntry{PodIdentifier: entries[0].PodIdentifier, Speculative: true})
			}
			// Half the pods hash the blocks to engine keys of their own.
			engine := 1000 * (1 + pod/2)
			start, n := rng.IntN(keys/2), 1+rng.IntN(keys/2)
			switch rng.IntN(11) {
			case 10:
				_, err := idx.Lookup(t.Context(), span(start, n), nil)
				require.NoError(t, err)
			case 0:
				require.NoError(t, idx.Add(t.Context(), nil, span(start, n), entries))
			case 1, 2, 3:
				require.NoError(t, idx.Add(t.Context(), span(engine+start, n), span(start, n), entries))
			case 4:
				require.NoError(t, idx.Add(t.Context(), span(engine+100+2*start, 2*n), span(start, n), entries))
			case 5:
				require.NoError(t, idx.Add(t.Context(), span(engine+200+start, (n+1)/2), span(start, n), entries))
			case 6:
				require.NoError(t, idx.Evict(t.Context(), RequestKey, span(start, n), entries))
			case 7, 8:
				require.NoError(t, idx.Evict(t.Context(), EngineKey, span(engine+100*rng.IntN(3)+start, n), entries))
			default:
				require.NoError(t, idx.Clear(t.Context(), entries[0].PodIdentifier, []string{"gpu"}[:rng.IntN(2)]...))
			}
			if op%16 == 0 {
				requireConsistent(t, idx)
			}
		}
	}
}
