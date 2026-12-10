/*
Copyright 2025 The llm-d Authors.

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
	"context"
	"fmt"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"golang.org/x/sync/errgroup"
	"k8s.io/apimachinery/pkg/util/sets"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	. "github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

// testCommonIndexBehavior runs a comprehensive test suite for any Index implementation.
// indexFactory should return a fresh index instance for each test to ensure test isolation.
func testCommonIndexBehavior(t *testing.T, indexFactory func(testing.TB) Index) {
	t.Helper()
	logger := logging.NewTestLogger().V(logging.DEBUG)
	ctx := log.IntoContext(t.Context(), logger)

	t.Run("BasicAddAndLookup", func(t *testing.T) {
		index := indexFactory(t)
		testBasicAddAndLookup(t, ctx, index)
	})

	t.Run("DuplicatePodHandling", func(t *testing.T) {
		index := indexFactory(t)
		testDuplicatePodHandling(t, ctx, index)
	})

	t.Run("FilteredLookup", func(t *testing.T) {
		index := indexFactory(t)
		testFilteredLookup(t, ctx, index)
	})

	t.Run("EarlyStopOnMiss", func(t *testing.T) {
		index := indexFactory(t)
		testEarlyStopOnMiss(t, ctx, index)
	})

	t.Run("EarlyStopOnFilteredEmpty", func(t *testing.T) {
		index := indexFactory(t)
		testEarlyStopOnFilteredEmpty(t, ctx, index)
	})

	t.Run("EvictBasic", func(t *testing.T) {
		index := indexFactory(t)
		testEvictBasic(t, ctx, index)
	})

	t.Run("ConcurrentOperations", func(t *testing.T) {
		index := indexFactory(t)
		testConcurrentOperations(t, ctx, index)
	})

	t.Run("AddWithNilEngineKeys", func(t *testing.T) {
		index := indexFactory(t)
		testAddWithNilEngineKeys(t, ctx, index)
	})

	t.Run("StressConcurrentAddOverlappingKeys", func(t *testing.T) {
		index := indexFactory(t)
		testStressConcurrentAddOverlappingKeys(t, ctx, index)
	})

	t.Run("StressConcurrentAddEvictInterleaved", func(t *testing.T) {
		index := indexFactory(t)
		testStressConcurrentAddEvictInterleaved(t, ctx, index)
	})

	t.Run("StressConcurrentAddLookup", func(t *testing.T) {
		index := indexFactory(t)
		testStressConcurrentAddLookup(t, ctx, index)
	})

	t.Run("StressConcurrentEvictDuringLookup", func(t *testing.T) {
		index := indexFactory(t)
		testStressConcurrentEvictDuringLookup(t, ctx, index)
	})

	t.Run("StressHighCardinality", func(t *testing.T) {
		index := indexFactory(t)
		testStressHighCardinality(t, ctx, index)
	})

	t.Run("AddMappingOneToOne", func(t *testing.T) {
		index := indexFactory(t)
		testAddMappingOneToOne(t, ctx, index)
	})

	t.Run("AddMappingManyToOne", func(t *testing.T) {
		index := indexFactory(t)
		testAddMappingManyToOne(t, ctx, index)
	})

	t.Run("AddMappingOneToMany", func(t *testing.T) {
		index := indexFactory(t)
		testAddMappingOneToMany(t, ctx, index)
	})

	t.Run("MisalignedMarkAcrossStoreShapes", func(t *testing.T) {
		index := indexFactory(t)
		testMisalignedMarkAcrossStoreShapes(t, ctx, index)
	})

	t.Run("MisalignedEvictionAcrossStoreShapes", func(t *testing.T) {
		index := indexFactory(t)
		testMisalignedEvictionAcrossStoreShapes(t, ctx, index)
	})

	t.Run("get_request_keys", func(t *testing.T) {
		index := indexFactory(t)
		testGetRequestKeys(t, ctx, index)
	})

	t.Run("EvictOneToOne", func(t *testing.T) {
		index := indexFactory(t)
		testEvictOneToOne(t, ctx, index)
	})

	t.Run("EvictRequestKeys", func(t *testing.T) {
		index := indexFactory(t)
		testEvictRequestKeys(t, ctx, index)
	})

	t.Run("EvictEngineKeysOneToOne", func(t *testing.T) {
		index := indexFactory(t)
		testEvictEngineKeysOneToOne(t, ctx, index)
	})

	t.Run("EvictEngineKeysManyToOne", func(t *testing.T) {
		index := indexFactory(t)
		testEvictEngineKeysManyToOne(t, ctx, index)
	})

	t.Run("EvictEmptyInput", func(t *testing.T) {
		index := indexFactory(t)
		testEvictEmptyInput(t, ctx, index)
	})

	t.Run("EvictPreservesEngineMappingForOtherTiers", func(t *testing.T) {
		index := indexFactory(t)
		testEvictPreservesEngineMappingForOtherTiers(t, ctx, index)
	})

	t.Run("GroupedEntriesCoexist", func(t *testing.T) {
		index := indexFactory(t)
		testGroupedEntriesCoexist(t, ctx, index)
	})

	t.Run("GroupedEvictRemovesOneGroup", func(t *testing.T) {
		index := indexFactory(t)
		testGroupedEvictRemovesOneGroup(t, ctx, index)
	})

	t.Run("GroupedEvictRemovesLastGroup", func(t *testing.T) {
		index := indexFactory(t)
		testGroupedEvictRemovesLastGroup(t, ctx, index)
	})

	t.Run("LookupPreservesGroupIdentity", func(t *testing.T) {
		index := indexFactory(t)
		testLookupPreservesGroupIdentity(t, ctx, index)
	})

	t.Run("ClearBasic", func(t *testing.T) {
		index := indexFactory(t)
		testClearBasic(t, ctx, index)
	})

	t.Run("ClearIsolatesOtherPods", func(t *testing.T) {
		index := indexFactory(t)
		testClearIsolatesOtherPods(t, ctx, index)
	})

	t.Run("ClearAllTiers", func(t *testing.T) {
		index := indexFactory(t)
		testClearAllTiers(t, ctx, index)
	})

	t.Run("ClearThenReAdd", func(t *testing.T) {
		index := indexFactory(t)
		testClearThenReAdd(t, ctx, index)
	})

	t.Run("clear_named_tiers", func(t *testing.T) {
		index := indexFactory(t)
		testClearNamedTiers(t, ctx, index)
	})
}

// testClearBasic verifies Clear makes all of a pod's entries invisible to Lookup.
func testClearBasic(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	pod := PodEntry{PodIdentifier: "pod-clear", DeviceTier: "gpu"}
	key := BlockHash(0xC1EA0001)

	require.NoError(t, index.Add(ctx, nil, []BlockHash{key}, []PodEntry{pod}))

	hits, err := index.Lookup(ctx, []BlockHash{key}, sets.Set[string]{})
	require.NoError(t, err)
	assert.Len(t, hits[key], 1, "pod should be visible before Clear")

	require.NoError(t, index.Clear(ctx, pod.PodIdentifier))

	hits, err = index.Lookup(ctx, []BlockHash{key}, sets.Set[string]{})
	require.NoError(t, err)
	assert.Empty(t, hits[key], "pod must not be visible after Clear")
}

// testClearIsolatesOtherPods verifies Clear for one pod leaves another pod intact.
func testClearIsolatesOtherPods(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	podA := PodEntry{PodIdentifier: "pod-A", DeviceTier: "gpu"}
	podB := PodEntry{PodIdentifier: "pod-B", DeviceTier: "gpu"}
	key := BlockHash(0xC1EA0002)

	require.NoError(t, index.Add(ctx, nil, []BlockHash{key}, []PodEntry{podA, podB}))
	require.NoError(t, index.Clear(ctx, podA.PodIdentifier))

	hits, err := index.Lookup(ctx, []BlockHash{key}, sets.Set[string]{})
	require.NoError(t, err)
	assert.Len(t, hits[key], 1, "podB must survive clearing podA")
	assert.Equal(t, podB, hits[key][0])
}

// testClearAllTiers verifies Clear is pod-wide: it removes the pod across every
// device tier and entry variant (including HMA-grouped entries), while leaving
// a different pod on the same tier intact.
func testClearAllTiers(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	gpu := PodEntry{PodIdentifier: "pod-tiers", DeviceTier: "gpu"}
	cpu := PodEntry{PodIdentifier: "pod-tiers", DeviceTier: "cpu"}
	grouped := PodEntry{PodIdentifier: "pod-tiers", DeviceTier: "gpu", HasGroup: true, GroupIdx: 1}
	other := PodEntry{PodIdentifier: "pod-other", DeviceTier: "gpu"}
	key := BlockHash(0xC1EA0003)

	require.NoError(t, index.Add(ctx, nil, []BlockHash{key}, []PodEntry{gpu, cpu, grouped, other}))

	require.NoError(t, index.Clear(ctx, "pod-tiers"))

	hits, err := index.Lookup(ctx, []BlockHash{key}, sets.Set[string]{})
	require.NoError(t, err)
	assert.Len(t, hits[key], 1, "all tiers and group variants of pod-tiers must be cleared; pod-other survives")
	assert.Equal(t, other, hits[key][0])
}

// testClearNamedTiers verifies Clear with tiers removes the pod's entries on
// those tiers, grouped or not, and keeps its other tiers and the other pods.
func testClearNamedTiers(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	gpu := PodEntry{PodIdentifier: "pod-tiers", DeviceTier: "gpu"}
	grouped := PodEntry{PodIdentifier: "pod-tiers", DeviceTier: "gpu", HasGroup: true, GroupIdx: 1}
	cpu := PodEntry{PodIdentifier: "pod-tiers", DeviceTier: "cpu"}
	storage := PodEntry{PodIdentifier: "pod-tiers", DeviceTier: "shared_storage"}
	other := PodEntry{PodIdentifier: "pod-other", DeviceTier: "gpu"}
	const mixed, gpuOnly = BlockHash(0xC1EA0005), BlockHash(0xC1EA0006)

	require.NoError(t, index.Add(ctx, []BlockHash{0xE1}, []BlockHash{mixed}, []PodEntry{gpu, grouped, cpu, storage, other}))
	require.NoError(t, index.Add(ctx, []BlockHash{0xE2}, []BlockHash{gpuOnly}, []PodEntry{gpu}))

	steps := []struct {
		name  string
		tiers []string
		want  []PodEntry
	}{
		{"tier the pod does not hold", []string{"object_store"}, []PodEntry{gpu, grouped, cpu, storage, other}},
		{"one tier", []string{"gpu"}, []PodEntry{cpu, storage, other}},
		{"two tiers", []string{"cpu", "shared_storage"}, []PodEntry{other}},
	}
	for _, step := range steps {
		require.NoError(t, index.Clear(ctx, "pod-tiers", step.tiers...), step.name)
		hits, err := index.Lookup(ctx, []BlockHash{mixed}, sets.Set[string]{})
		require.NoError(t, err, step.name)
		assert.ElementsMatch(t, step.want, hits[mixed], step.name)
	}

	hits, err := index.Lookup(ctx, []BlockHash{gpuOnly}, sets.Set[string]{})
	require.NoError(t, err)
	assert.Empty(t, hits[gpuOnly], "a key held only on a cleared tier must miss")
}

// testClearThenReAdd verifies a pod re-added after Clear is visible again.
func testClearThenReAdd(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	pod := PodEntry{PodIdentifier: "pod-readd", DeviceTier: "gpu"}
	key := BlockHash(0xC1EA0004)

	require.NoError(t, index.Add(ctx, nil, []BlockHash{key}, []PodEntry{pod}))
	require.NoError(t, index.Clear(ctx, pod.PodIdentifier))

	hits, err := index.Lookup(ctx, []BlockHash{key}, sets.Set[string]{})
	require.NoError(t, err)
	assert.Empty(t, hits[key], "pod must be invisible right after Clear")

	require.NoError(t, index.Add(ctx, nil, []BlockHash{key}, []PodEntry{pod}))
	hits, err = index.Lookup(ctx, []BlockHash{key}, sets.Set[string]{})
	require.NoError(t, err)
	assert.Len(t, hits[key], 1, "re-added pod must be visible after Clear")
}

// testBasicAddAndLookup tests basic Add and Lookup functionality.
func testBasicAddAndLookup(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	engineKey := BlockHash(55269488)
	requestKey := BlockHash(10633516)
	entries := []PodEntry{
		{PodIdentifier: "pod1", DeviceTier: "gpu"},
		{PodIdentifier: "pod2", DeviceTier: "gpu"},
	}

	// Add entries
	err := index.Add(ctx, []BlockHash{engineKey}, []BlockHash{requestKey}, entries)
	require.NoError(t, err)

	// Lookup all entries
	podsPerKey, err := index.Lookup(ctx, []BlockHash{requestKey}, sets.Set[string]{})
	require.NoError(t, err)
	assert.Len(t, podsPerKey, 1)
	assert.Contains(t, podsPerKey, requestKey)
	assert.ElementsMatch(t, podsPerKey[requestKey], []PodEntry{
		{PodIdentifier: "pod1", DeviceTier: "gpu"},
		{PodIdentifier: "pod2", DeviceTier: "gpu"},
	})
}

// testDuplicatePodHandling tests behavior when adding duplicate pod identifiers.
// The current implementation allows duplicate pod identifiers with different device tiers,
// treating them as separate entries in the index.
func testDuplicatePodHandling(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	engineKey := BlockHash(91642125)
	requestKey := BlockHash(61519471)

	// First batch of entries
	entries1 := []PodEntry{
		{PodIdentifier: "pod1", DeviceTier: "gpu"},
		{PodIdentifier: "pod2", DeviceTier: "gpu"},
	}

	err := index.Add(ctx, []BlockHash{engineKey}, []BlockHash{requestKey}, entries1)
	require.NoError(t, err)

	// Second batch with one duplicate pod but different tier
	entries2 := []PodEntry{
		{PodIdentifier: "pod1", DeviceTier: "gpu"}, // Same pod, same tier
		{PodIdentifier: "pod2", DeviceTier: "cpu"}, // Same pod, different tier
		{PodIdentifier: "pod3", DeviceTier: "gpu"},
	}

	err = index.Add(ctx, []BlockHash{engineKey}, []BlockHash{requestKey}, entries2)
	require.NoError(t, err)

	// Lookup and verify the behavior with duplicates
	// Note: The index currently preserves duplicate pod identifiers as separate entries
	podsPerKey, err := index.Lookup(ctx, []BlockHash{requestKey}, sets.Set[string]{})
	require.NoError(t, err)
	assert.Len(t, podsPerKey, 1)
	assert.Contains(t, podsPerKey, requestKey)

	// Should contain all pod entries, including duplicates with different tiers
	// Expected: pod1(gpu), pod2(gpu), pod2(cpu), pod3(gpu)
	expected := []PodEntry{
		{PodIdentifier: "pod1", DeviceTier: "gpu"},
		{PodIdentifier: "pod2", DeviceTier: "gpu"},
		{PodIdentifier: "pod2", DeviceTier: "cpu"},
		{PodIdentifier: "pod3", DeviceTier: "gpu"},
	}
	assert.ElementsMatch(t, podsPerKey[requestKey], expected)
}

// testFilteredLookup tests lookup with pod identifier filtering.
// This verifies that the index can filter results based on specific pod identifiers.
func testFilteredLookup(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	engineKey := BlockHash(93788608)
	requestKey := BlockHash(55204205)
	entries := []PodEntry{
		{PodIdentifier: "pod1", DeviceTier: "gpu"},
		{PodIdentifier: "pod2", DeviceTier: "gpu"},
		{PodIdentifier: "pod3", DeviceTier: "gpu"},
	}

	err := index.Add(ctx, []BlockHash{engineKey}, []BlockHash{requestKey}, entries)
	require.NoError(t, err)

	// Lookup with filter - should only return pod1
	filterSet := sets.New("pod1")
	podsPerKey, err := index.Lookup(ctx, []BlockHash{requestKey}, filterSet)
	require.NoError(t, err)
	assert.Len(t, podsPerKey, 1)
	assert.Contains(t, podsPerKey, requestKey)
	assert.Equal(t, []PodEntry{{PodIdentifier: "pod1", DeviceTier: "gpu"}}, podsPerKey[requestKey])

	// Lookup with multiple filters
	filterSet = sets.New("pod1", "pod3")
	podsPerKey, err = index.Lookup(ctx, []BlockHash{requestKey}, filterSet)
	require.NoError(t, err)
	assert.Len(t, podsPerKey, 1)
	assert.ElementsMatch(t, podsPerKey[requestKey], []PodEntry{
		{PodIdentifier: "pod1", DeviceTier: "gpu"},
		{PodIdentifier: "pod3", DeviceTier: "gpu"},
	})

	// Lookup with non-existent pod filter should return empty result
	filterSet = sets.New("pod999")
	podsPerKey, err = index.Lookup(ctx, []BlockHash{requestKey}, filterSet)
	require.NoError(t, err)
	assert.Len(t, podsPerKey, 0) // No matching pods found
}

// testEarlyStopOnMiss verifies that Lookup stops traversing keys at the first miss
// in requestKeys and does not return subsequent matching keys.
func testEarlyStopOnMiss(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	k0 := BlockHash(8001)
	k1 := BlockHash(8002)
	k2 := BlockHash(8003)
	pod := []PodEntry{{PodIdentifier: "pod-early-stop", DeviceTier: "gpu"}}

	require.NoError(t, index.Add(ctx, nil, []BlockHash{k0, k2}, pod))

	// k1 is missing; lookup along [k0, k1, k2] must stop at k1 and not return k2.
	result, err := index.Lookup(ctx, []BlockHash{k0, k1, k2}, nil)
	require.NoError(t, err)
	assert.Len(t, result, 1)
	assert.Contains(t, result, k0)
	assert.NotContains(t, result, k2)

	// First key is missing; lookup must return empty map.
	result, err = index.Lookup(ctx, []BlockHash{k1, k0}, nil)
	require.NoError(t, err)
	assert.Empty(t, result)
}

// testEarlyStopOnFilteredEmpty verifies that Lookup stops traversing keys when
// a key has no pods matching the podIdentifierSet filter, even if subsequent
// keys have matches.
func testEarlyStopOnFilteredEmpty(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	k0 := BlockHash(8101)
	k1 := BlockHash(8102)
	k2 := BlockHash(8103)
	podA := []PodEntry{{PodIdentifier: "pod-A", DeviceTier: "gpu"}}
	podB := []PodEntry{{PodIdentifier: "pod-B", DeviceTier: "gpu"}}

	require.NoError(t, index.Add(ctx, nil, []BlockHash{k0, k2}, podA))
	require.NoError(t, index.Add(ctx, nil, []BlockHash{k1}, podB))

	// Filter for pod-A only: k0 matches, k1 has only pod-B (0 matches), so lookup stops.
	filter := sets.New("pod-A")
	result, err := index.Lookup(ctx, []BlockHash{k0, k1, k2}, filter)
	require.NoError(t, err)
	assert.Len(t, result, 1)
	assert.Contains(t, result, k0)
	assert.NotContains(t, result, k2)

	// First key has no matching pods for filter; lookup must return empty map.
	result, err = index.Lookup(ctx, []BlockHash{k1, k0}, filter)
	require.NoError(t, err)
	assert.Empty(t, result)
}

// testEvictBasic tests basic eviction functionality.
// Verifies that specific pod entries can be removed from the index.
func testEvictBasic(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	engineKey := BlockHash(17434655)
	requestKey := BlockHash(59244875)
	entries := []PodEntry{
		{PodIdentifier: "pod1", DeviceTier: "gpu"},
		{PodIdentifier: "pod2", DeviceTier: "gpu"},
		{PodIdentifier: "pod3", DeviceTier: "gpu"},
	}

	// Add entries
	err := index.Add(ctx, []BlockHash{engineKey}, []BlockHash{requestKey}, entries)
	require.NoError(t, err)

	// Evict specific pod entries (note: eviction is based on pod identifier only)
	evictEntries := []PodEntry{
		{PodIdentifier: "pod1", DeviceTier: "gpu"},
		{PodIdentifier: "pod3", DeviceTier: "cpu"}, // Device tier may differ from stored entry
	}

	err = index.Evict(ctx, EngineKey, []BlockHash{engineKey}, evictEntries)
	require.NoError(t, err)

	// Verify that pod1 was evicted but pod2 and pod3 remain
	// Note: pod3 remains because eviction only matched pod identifier, not device tier
	podsPerKey, err := index.Lookup(ctx, []BlockHash{requestKey}, sets.Set[string]{})
	require.NoError(t, err)
	assert.Len(t, podsPerKey, 1)
	assert.Contains(t, podsPerKey, requestKey)
	expected := []PodEntry{
		{PodIdentifier: "pod2", DeviceTier: "gpu"},
		{PodIdentifier: "pod3", DeviceTier: "gpu"},
	}
	assert.ElementsMatch(t, expected, podsPerKey[requestKey])
}

// testConcurrentOperations tests thread safety with concurrent operations.
func testConcurrentOperations(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	engineKey := BlockHash(38894120)
	requestKey := BlockHash(72568158)

	var wg sync.WaitGroup
	errChan := make(chan error, 1000)

	// Run 100 goroutines doing concurrent operations
	for goroutineID := 0; goroutineID < 100; goroutineID++ {
		wg.Add(1)
		go func(id int) {
			time.Sleep(time.Millisecond * time.Duration(id%10)) // Stagger start times
			defer wg.Done()
			for operationIndex := 0; operationIndex < 10; operationIndex++ {
				switch operationIndex % 3 {
				case 0: // Add
					entries := []PodEntry{{PodIdentifier: fmt.Sprintf("pod-%d-%d", id, operationIndex), DeviceTier: "gpu"}}
					if err := index.Add(ctx, []BlockHash{engineKey}, []BlockHash{requestKey}, entries); err != nil {
						errChan <- err
					}
				case 1: // Lookup
					_, err := index.Lookup(ctx, []BlockHash{requestKey}, sets.Set[string]{})
					if err != nil {
						errChan <- err
					}
				case 2: // Evict
					entries := []PodEntry{{PodIdentifier: fmt.Sprintf("pod-%d-%d", id, operationIndex-2), DeviceTier: "gpu"}}
					if err := index.Evict(ctx, EngineKey, []BlockHash{engineKey}, entries); err != nil {
						errChan <- err
					}
				}
			}
		}(goroutineID)
	}

	wg.Wait()
	close(errChan)

	// Check for errors
	for err := range errChan {
		require.NoError(t, err)
	}

	// Verify index still works
	_, err := index.Lookup(ctx, []BlockHash{requestKey}, sets.Set[string]{})
	require.NoError(t, err)
}

// testStressConcurrentAddOverlappingKeys runs N goroutines all adding to the
// same set of keys, verifying no panics, errors, or corrupted state.
func testStressConcurrentAddOverlappingKeys(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	const numGoroutines = 100
	const numKeys = 10

	requestKeys := make([]BlockHash, numKeys)
	engineKeys := make([]BlockHash, numKeys)
	for i := range numKeys {
		requestKeys[i] = BlockHash(uint64(8000000) + uint64(i)) //#nosec G115 -- test data, i is small
		engineKeys[i] = BlockHash(uint64(9000000) + uint64(i))  //#nosec G115 -- test data, i is small
	}

	var wg sync.WaitGroup
	errChan := make(chan error, numGoroutines*numKeys)

	for g := range numGoroutines {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for k := range numKeys {
				entry := PodEntry{PodIdentifier: fmt.Sprintf("pod-%d", id), DeviceTier: "gpu"}
				if err := index.Add(ctx, []BlockHash{engineKeys[k]}, []BlockHash{requestKeys[k]}, []PodEntry{entry}); err != nil {
					errChan <- fmt.Errorf("goroutine %d key %d: Add failed: %w", id, k, err)
				}
			}
		}(g)
	}

	wg.Wait()
	close(errChan)
	for err := range errChan {
		require.NoError(t, err)
	}

	podsPerKey, err := index.Lookup(ctx, requestKeys, sets.Set[string]{})
	require.NoError(t, err)
	for _, rk := range requestKeys {
		assert.NotEmpty(t, podsPerKey[rk], "key %v should have entries after concurrent adds", rk)
	}
}

// testStressConcurrentAddEvictInterleaved runs Add and Evict for the same keys
// simultaneously, verifying no deadlocks or panics.
func testStressConcurrentAddEvictInterleaved(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	const numGoroutines = 50
	const numIterations = 20

	engineKey := BlockHash(7100000)
	requestKey := BlockHash(7200000)

	// Seed the index so evictions have something to remove.
	seed := PodEntry{PodIdentifier: "seed-pod", DeviceTier: "gpu"}
	require.NoError(t, index.Add(ctx, []BlockHash{engineKey}, []BlockHash{requestKey}, []PodEntry{seed}))

	var wg sync.WaitGroup
	errChan := make(chan error, numGoroutines*numIterations*2)

	for goroutine := range numGoroutines {
		wg.Add(2)

		// Adder
		go func(id int) {
			defer wg.Done()
			for i := range numIterations {
				entry := PodEntry{PodIdentifier: fmt.Sprintf("add-%d-%d", id, i), DeviceTier: "gpu"}
				if err := index.Add(ctx, []BlockHash{engineKey}, []BlockHash{requestKey}, []PodEntry{entry}); err != nil {
					errChan <- err
				}
			}
		}(goroutine)

		// Evicter
		go func(id int) {
			defer wg.Done()
			for i := range numIterations {
				entry := PodEntry{PodIdentifier: fmt.Sprintf("add-%d-%d", id, i), DeviceTier: "gpu"}
				if err := index.Evict(ctx, EngineKey, []BlockHash{engineKey}, []PodEntry{entry}); err != nil {
					errChan <- err
				}
			}
		}(goroutine)
	}

	wg.Wait()
	close(errChan)
	for err := range errChan {
		require.NoError(t, err)
	}

	// Index should still be queryable (no deadlock, no corruption).
	_, err := index.Lookup(ctx, []BlockHash{requestKey}, sets.Set[string]{})
	require.NoError(t, err)
}

// testStressConcurrentAddLookup runs Add and Lookup in parallel, ensuring
// lookups never panic or return errors regardless of concurrent mutations.
func testStressConcurrentAddLookup(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	const numWriters = 50
	const numReaders = 50
	const numIterations = 20

	requestKeys := make([]BlockHash, 5)
	engineKeys := make([]BlockHash, 5)
	for i := range 5 {
		requestKeys[i] = BlockHash(uint64(6100000) + uint64(i)) //#nosec G115 -- test data, i is small
		engineKeys[i] = BlockHash(uint64(6200000) + uint64(i))  //#nosec G115 -- test data, i is small
	}

	var wg sync.WaitGroup
	errChan := make(chan error, (numWriters+numReaders)*numIterations)

	// Writers
	for g := range numWriters {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := range numIterations {
				k := i % len(requestKeys)
				entry := PodEntry{PodIdentifier: fmt.Sprintf("w-%d-%d", id, i), DeviceTier: "gpu"}
				if err := index.Add(ctx, []BlockHash{engineKeys[k]}, []BlockHash{requestKeys[k]}, []PodEntry{entry}); err != nil {
					errChan <- err
				}
			}
		}(g)
	}

	// Readers
	for range numReaders {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range numIterations {
				_, err := index.Lookup(ctx, requestKeys, sets.Set[string]{})
				if err != nil {
					errChan <- err
				}
			}
		}()
	}

	wg.Wait()
	close(errChan)
	for err := range errChan {
		require.NoError(t, err)
	}
}

// testStressConcurrentEvictDuringLookup populates the index then runs Evict
// and Lookup concurrently, verifying graceful handling.
func testStressConcurrentEvictDuringLookup(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	const numKeys = 20
	const numGoroutines = 50

	requestKeys := make([]BlockHash, numKeys)
	engineKeys := make([]BlockHash, numKeys)
	for i := range numKeys {
		requestKeys[i] = BlockHash(uint64(5100000) + uint64(i)) //#nosec G115 -- test data, i is small
		engineKeys[i] = BlockHash(uint64(5200000) + uint64(i))  //#nosec G115 -- test data, i is small
		entries := []PodEntry{
			{PodIdentifier: fmt.Sprintf("pod-a-%d", i), DeviceTier: "gpu"},
			{PodIdentifier: fmt.Sprintf("pod-b-%d", i), DeviceTier: "gpu"},
		}
		require.NoError(t, index.Add(ctx, []BlockHash{engineKeys[i]}, []BlockHash{requestKeys[i]}, entries))
	}

	var wg sync.WaitGroup
	errChan := make(chan error, numGoroutines*numKeys*2)

	// Evicters — remove one pod per key
	for range numGoroutines / 2 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for k := range numKeys {
				entry := PodEntry{PodIdentifier: fmt.Sprintf("pod-a-%d", k), DeviceTier: "gpu"}
				if err := index.Evict(ctx, EngineKey, []BlockHash{engineKeys[k]}, []PodEntry{entry}); err != nil {
					errChan <- err
				}
			}
		}()
	}

	// Readers — lookup all keys simultaneously
	for range numGoroutines / 2 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range numKeys {
				_, err := index.Lookup(ctx, requestKeys, sets.Set[string]{})
				if err != nil {
					errChan <- err
				}
			}
		}()
	}

	wg.Wait()
	close(errChan)
	for err := range errChan {
		require.NoError(t, err)
	}

	// Final lookup must succeed (no deadlock, no corruption).
	_, err := index.Lookup(ctx, requestKeys, sets.Set[string]{})
	require.NoError(t, err)
}

// testStressHighCardinality runs a small high cardinality workload that is cheap
// enough for -race on every backend.
func testStressHighCardinality(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	requestKeys, err := runHighCardinalityWorkload(ctx, index, 100, 24)
	require.NoError(t, err)

	podsPerKey, err := index.Lookup(ctx, requestKeys[:10], sets.Set[string]{})
	require.NoError(t, err)
	assert.NotNil(t, podsPerKey)
}

// runHighCardinalityWorkload performs concurrent Add, Lookup and Evict calls,
// numKeys per goroutine, and returns the request keys it used. Goroutines share
// pod names so that Evict removes entries other goroutines added.
func runHighCardinalityWorkload(ctx context.Context, index Index, numKeys, numGoroutines int) ([]BlockHash, error) {
	const numPods = 4

	requestKeys := make([]BlockHash, numKeys)
	engineKeys := make([]BlockHash, numKeys)
	for i := range numKeys {
		requestKeys[i] = BlockHash(uint64(1000000) + uint64(i)) //#nosec G115 -- test data, i is small
		engineKeys[i] = BlockHash(uint64(2000000) + uint64(i))  //#nosec G115 -- test data, i is small
	}

	var g errgroup.Group

	for id := range numGoroutines {
		g.Go(func() error {
			entry := PodEntry{PodIdentifier: fmt.Sprintf("hc-%d", id%numPods), DeviceTier: "gpu"}
			for i := range numKeys {
				k := (id*7 + i) % numKeys // spread access across keys
				var err error
				switch i % 3 {
				case 0:
					err = index.Add(ctx, []BlockHash{engineKeys[k]}, []BlockHash{requestKeys[k]}, []PodEntry{entry})
				case 1:
					_, err = index.Lookup(ctx, []BlockHash{requestKeys[k]}, sets.Set[string]{})
				case 2:
					err = index.Evict(ctx, EngineKey, []BlockHash{engineKeys[k]}, []PodEntry{entry})
				}
				if err != nil {
					return err
				}
			}
			return nil
		})
	}

	if err := g.Wait(); err != nil {
		return nil, err
	}
	return requestKeys, nil
}

// testAddMappingOneToOne verifies 1:1 mapping when len(engineKeys) == len(requestKeys).
// Each engine key maps to exactly one request key.
func testAddMappingOneToOne(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	engineKeys := []BlockHash{100, 200, 300, 400}
	requestKeys := []BlockHash{1000, 2000, 3000, 4000}
	pod := []PodEntry{{PodIdentifier: "pod-1to1", DeviceTier: "gpu"}}

	err := index.Add(ctx, engineKeys, requestKeys, pod)
	require.NoError(t, err)

	// Each engine key should resolve to its corresponding request key
	for i, ek := range engineKeys {
		rk, err := index.GetRequestKey(ctx, ek)
		require.NoError(t, err)
		assert.Equal(t, requestKeys[i], rk, "engine key %d should map to request key %d", ek, requestKeys[i])
	}

	// All request keys should have the pod
	result, err := index.Lookup(ctx, requestKeys, nil)
	require.NoError(t, err)
	for _, rk := range requestKeys {
		require.Len(t, result[rk], 1)
		assert.Equal(t, "pod-1to1", result[rk][0].PodIdentifier)
	}
}

// testAddMappingManyToOne verifies many:1 mapping when len(engineKeys) > len(requestKeys).
// Multiple engine keys map to the same request key.
func testAddMappingManyToOne(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	// 4 engine keys, 1 request key -> each engine key maps to R0
	engineKeys := []BlockHash{10, 11, 12, 13}
	requestKeys := []BlockHash{9000}
	pod := []PodEntry{{PodIdentifier: "pod-many1", DeviceTier: "gpu"}}

	err := index.Add(ctx, engineKeys, requestKeys, pod)
	require.NoError(t, err)

	// Only the last engine key ends the canonical block; the others end inside it.
	for _, ek := range engineKeys[:3] {
		_, err := index.GetRequestKey(ctx, ek)
		assert.Error(t, err, "engine key %d ends inside the canonical block", ek)
	}
	rk, err := index.GetRequestKey(ctx, engineKeys[3])
	require.NoError(t, err)
	assert.Equal(t, requestKeys[0], rk)

	// The request key should have the pod
	result, err := index.Lookup(ctx, requestKeys, nil)
	require.NoError(t, err)
	require.Len(t, result[requestKeys[0]], 1)
	assert.Equal(t, "pod-many1", result[requestKeys[0]][0].PodIdentifier)

	// Evicting an engine key that ends inside the canonical block still removes
	// pods from R0.
	err = index.Evict(ctx, EngineKey, []BlockHash{engineKeys[0]}, pod)
	require.NoError(t, err)

	result, err = index.Lookup(ctx, requestKeys, nil)
	require.NoError(t, err)
	assert.Empty(t, result[requestKeys[0]], "R0 should be empty after eviction")
}

// testAddMappingOneToMany verifies 1:many mapping when len(requestKeys) > len(engineKeys).
// One engine key maps to multiple request keys.
func testAddMappingOneToMany(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	// 1 engine key, 4 request keys -> E0 maps to [R0, R1, R2, R3]
	engineKeys := []BlockHash{500}
	requestKeys := []BlockHash{5000, 5001, 5002, 5003}
	pod := []PodEntry{{PodIdentifier: "pod-1many", DeviceTier: "gpu"}}

	err := index.Add(ctx, engineKeys, requestKeys, pod)
	require.NoError(t, err)

	// Engine key should resolve to the last request key
	rk, err := index.GetRequestKey(ctx, engineKeys[0])
	require.NoError(t, err)
	assert.Equal(t, requestKeys[len(requestKeys)-1], rk,
		"engine key should resolve to last mapped request key")

	// All 4 request keys should have the pod
	result, err := index.Lookup(ctx, requestKeys, nil)
	require.NoError(t, err)
	for _, rk := range requestKeys {
		require.Len(t, result[rk], 1, "request key %d should have one pod", rk)
		assert.Equal(t, "pod-1many", result[rk][0].PodIdentifier)
	}

	// Evicting E0 should remove pods from all 4 request keys
	err = index.Evict(ctx, EngineKey, []BlockHash{engineKeys[0]}, pod)
	require.NoError(t, err)

	result, err = index.Lookup(ctx, requestKeys, nil)
	require.NoError(t, err)
	for _, rk := range requestKeys {
		assert.Empty(t, result[rk], "request key %d should be empty after eviction", rk)
	}
}

// testMisalignedMarkAcrossStoreShapes stores an engine block that ends inside a
// canonical block in two event shapes: as the first of four 528-token blocks
// over 64-token canonical blocks, and alone. The block ends at token 528 in
// both, so GetRequestKey must refuse it after either store.
func testMisalignedMarkAcrossStoreShapes(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	geometry := EngineGeometry{BlockSize: 528, CanonicalBlockSize: 64}
	engineKeys := []BlockHash{20, 21, 22, 23}
	requestKeys := make([]BlockHash, 4*528/64)
	for i := range requestKeys {
		requestKeys[i] = BlockHash(9000 + i)
	}
	pod := []PodEntry{{PodIdentifier: "pod-misaligned", DeviceTier: "gpu"}}

	require.NoError(t, index.Add(ctx, engineKeys, requestKeys, pod, geometry))
	_, err := index.GetRequestKey(ctx, engineKeys[0])
	require.Error(t, err, "the first block ends at token 528, inside a canonical block")

	require.NoError(t, index.Add(ctx, engineKeys[:1], requestKeys[:528/64], pod, geometry))
	rk, err := index.GetRequestKey(ctx, engineKeys[0])
	assert.Error(t, err, "the shorter store must not unmark the block, got request key %d", rk)

	// The fourth block ends at token 2112, a canonical boundary.
	rk, err = index.GetRequestKey(ctx, engineKeys[3])
	require.NoError(t, err)
	assert.Equal(t, requestKeys[len(requestKeys)-1], rk)

	// The mark is not a request key: eviction resolves the block without it.
	groups, err := index.GetRequestKeys(ctx, engineKeys[:1])
	require.NoError(t, err)
	require.Len(t, groups, 1)
	assert.NotContains(t, groups[0], EmptyBlockHash)
	assert.Subset(t, groups[0], requestKeys[:528/64])
}

// testMisalignedEvictionAcrossStoreShapes has two pods hold the same four
// 528-token engine blocks, which share their engine hashes. One pod stores them
// in one event, the other stores the first block alone. When the first pod
// evicts all four blocks, it must hold none of the 33 request keys: canonical
// block 8 (tokens 512 to 575) straddles the first two engine blocks and must map
// to the same one in both store shapes, or it outlives the eviction.
func testMisalignedEvictionAcrossStoreShapes(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	geometry := EngineGeometry{BlockSize: 528, CanonicalBlockSize: 64}
	engineKeys := []BlockHash{40, 41, 42, 43}
	requestKeys := make([]BlockHash, 4*528/64)
	for i := range requestKeys {
		requestKeys[i] = BlockHash(9100 + i)
	}
	podA := []PodEntry{{PodIdentifier: "pod-shape-a", DeviceTier: "gpu"}}
	podB := []PodEntry{{PodIdentifier: "pod-shape-b", DeviceTier: "gpu"}}

	require.NoError(t, index.Add(ctx, engineKeys, requestKeys, podA, geometry))
	require.NoError(t, index.Add(ctx, engineKeys[:1], requestKeys[:528/64], podB, geometry))
	require.NoError(t, index.Evict(ctx, EngineKey, engineKeys, podA))

	holds := func(pod string) []int {
		var held []int
		for i, rk := range requestKeys {
			result, err := index.Lookup(ctx, []BlockHash{rk}, nil)
			require.NoError(t, err)
			if slices.ContainsFunc(result[rk], func(e PodEntry) bool { return e.PodIdentifier == pod }) {
				held = append(held, i)
			}
		}
		return held
	}
	assert.Empty(t, holds(podA[0].PodIdentifier), "pod A evicted every block")
	assert.Equal(t, []int{0, 1, 2, 3, 4, 5, 6, 7}, holds(podB[0].PodIdentifier), "pod B keeps its first block")
}

// testGetRequestKeys verifies the batch lookup returns every request key an
// engine key maps to, in the order of the engine keys given. An engine key that
// ends inside a canonical block yields the request key of that block, and an
// unmapped engine key yields none.
func testGetRequestKeys(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	pod := []PodEntry{{PodIdentifier: "pod-batch", DeviceTier: "gpu"}}
	require.NoError(t, index.Add(ctx, []BlockHash{100, 200}, []BlockHash{1000, 2000}, pod))
	require.NoError(t, index.Add(ctx, []BlockHash{10, 11, 12, 13}, []BlockHash{9000}, pod))
	require.NoError(t, index.Add(ctx, []BlockHash{500}, []BlockHash{5000, 5001}, pod))

	got, err := index.GetRequestKeys(ctx, []BlockHash{200, 10, 13, 999, 500, 100})
	require.NoError(t, err)
	require.Len(t, got, 6)
	assert.Equal(t, []BlockHash{2000}, got[0])
	assert.Equal(t, []BlockHash{9000}, got[1], "engine key inside the canonical block")
	assert.Equal(t, []BlockHash{9000}, got[2], "engine key ending the canonical block")
	assert.Empty(t, got[3], "unmapped engine key")
	assert.Equal(t, []BlockHash{5000, 5001}, got[4])
	assert.Equal(t, []BlockHash{1000}, got[5])

	got, err = index.GetRequestKeys(ctx, nil)
	require.NoError(t, err)
	assert.Empty(t, got)
}

// testEvictOneToOne verifies that evicting an engine key in 1:1 mode removes
// pods from the corresponding request key while leaving others intact.
func testEvictOneToOne(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	engineKeys := []BlockHash{700, 701, 702}
	requestKeys := []BlockHash{7000, 7001, 7002}
	pod := []PodEntry{{PodIdentifier: "pod-evict", DeviceTier: "gpu"}}

	err := index.Add(ctx, engineKeys, requestKeys, pod)
	require.NoError(t, err)

	// Evict middle engine key
	err = index.Evict(ctx, EngineKey, []BlockHash{engineKeys[1]}, pod)
	require.NoError(t, err)

	// Look up each key individually to avoid prefix-chain early-stop semantics
	r0, err := index.Lookup(ctx, []BlockHash{requestKeys[0]}, nil)
	require.NoError(t, err)
	assert.Len(t, r0[requestKeys[0]], 1, "R0 should still have pod")

	r1, err := index.Lookup(ctx, []BlockHash{requestKeys[1]}, nil)
	require.NoError(t, err)
	assert.Empty(t, r1[requestKeys[1]], "R1 should be empty after eviction")

	r2, err := index.Lookup(ctx, []BlockHash{requestKeys[2]}, nil)
	require.NoError(t, err)
	assert.Len(t, r2[requestKeys[2]], 1, "R2 should still have pod")
}

// testEvictRequestKeys verifies a multi-key RequestKey eviction: seeded
// keys lose the evicted pod, a key whose pod survives stays, and a key that was
// never added is a no-op.
func testEvictRequestKeys(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	pod := PodEntry{PodIdentifier: "pod-batch", DeviceTier: "gpu"}
	keeper := PodEntry{PodIdentifier: "pod-keep", DeviceTier: "gpu"}
	k1 := BlockHash(0xBACC0001)
	k2 := BlockHash(0xBACC0002)
	k3 := BlockHash(0xBACC0003)

	require.NoError(t, index.Add(ctx, nil, []BlockHash{k1}, []PodEntry{pod}))
	require.NoError(t, index.Add(ctx, nil, []BlockHash{k2}, []PodEntry{pod}))
	require.NoError(t, index.Add(ctx, nil, []BlockHash{k3}, []PodEntry{pod, keeper}))

	missing := BlockHash(0xBACC0004)
	require.NoError(t, index.Evict(ctx, RequestKey, []BlockHash{k1, k2, k3, missing}, []PodEntry{pod}))

	for _, k := range []BlockHash{k1, k2} {
		result, err := index.Lookup(ctx, []BlockHash{k}, nil)
		require.NoError(t, err)
		assert.Empty(t, result[k], "key %d should be empty after eviction", k)
	}

	result, err := index.Lookup(ctx, []BlockHash{k3}, nil)
	require.NoError(t, err)
	assert.Equal(t, []PodEntry{keeper}, result[k3], "k3 must keep the surviving pod")
}

// testEvictEngineKeysOneToOne verifies a multi-key engine-key eviction under 1:1
// mapping: every request key is emptied and every engine mapping is removed.
func testEvictEngineKeysOneToOne(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	engineKeys := []BlockHash{101, 102, 103}
	requestKeys := []BlockHash{201, 202, 203}
	pod := []PodEntry{{PodIdentifier: "pod-batch-1to1", DeviceTier: "gpu"}}

	require.NoError(t, index.Add(ctx, engineKeys, requestKeys, pod))
	require.NoError(t, index.Evict(ctx, EngineKey, engineKeys, pod))

	for i := range requestKeys {
		result, err := index.Lookup(ctx, []BlockHash{requestKeys[i]}, nil)
		require.NoError(t, err)
		assert.Empty(t, result[requestKeys[i]], "request key %d should be empty", requestKeys[i])

		_, err = index.GetRequestKey(ctx, engineKeys[i])
		assert.Error(t, err, "engine mapping for %d should be removed", engineKeys[i])
	}
}

// testEvictEngineKeysManyToOne verifies a multi-key engine-key eviction under
// many:1 mapping: evicted engine keys lose their mappings and the shared request
// key is emptied, while mappings of non-evicted engine keys are untouched.
func testEvictEngineKeysManyToOne(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	// 4 engine keys, 1 request key -> each engine key maps to R0.
	engineKeys := []BlockHash{110, 111, 112, 113}
	requestKeys := []BlockHash{210}
	pod := []PodEntry{{PodIdentifier: "pod-batch-many1", DeviceTier: "gpu"}}

	require.NoError(t, index.Add(ctx, engineKeys, requestKeys, pod))
	require.NoError(t, index.Evict(ctx, EngineKey, engineKeys[:2], pod))

	result, err := index.Lookup(ctx, requestKeys, nil)
	require.NoError(t, err)
	assert.Empty(t, result[requestKeys[0]], "R0 should be empty after batch eviction")

	for _, ek := range engineKeys[:2] {
		_, err := index.GetRequestKey(ctx, ek)
		assert.Error(t, err, "evicted engine key %d should not resolve", ek)
	}
	_, err = index.GetRequestKey(ctx, engineKeys[2])
	assert.Error(t, err, "an engine key ending inside the canonical block names no request key")
	rk, err := index.GetRequestKey(ctx, engineKeys[3])
	require.NoError(t, err, "non-evicted engine key mapping must be untouched")
	assert.Equal(t, requestKeys[0], rk)
}

// testEvictEmptyInput verifies the error contract shared with Add:
// empty keys or entries are rejected.
func testEvictEmptyInput(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	err := index.Evict(ctx, RequestKey, nil, []PodEntry{{PodIdentifier: "pod", DeviceTier: "gpu"}})
	assert.Error(t, err, "empty keys must be rejected")

	err = index.Evict(ctx, RequestKey, []BlockHash{1}, nil)
	assert.Error(t, err, "empty entries must be rejected")
}

// testAddWithNilEngineKeys tests that Add() with nil engineKeys only creates
// requestKey -> PodEntry mappings without engineKey -> requestKey mappings.
// All Index implementations must handle nil engineKeys without panicking.
func testAddWithNilEngineKeys(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	requestKey := BlockHash(55555555)
	pod := PodEntry{PodIdentifier: "10.0.0.3:8080", DeviceTier: "cpu"}

	// Add with nil engineKeys should not panic or error
	err := index.Add(ctx, nil, []BlockHash{requestKey}, []PodEntry{pod})
	require.NoError(t, err)

	// Lookup by requestKey should find the entry
	podsPerKey, err := index.Lookup(ctx, []BlockHash{requestKey}, sets.Set[string]{})
	require.NoError(t, err)
	assert.Len(t, podsPerKey[requestKey], 1)
	assert.Contains(t, podsPerKey[requestKey], pod)

	// GetRequestKey should NOT find a mapping (no engineKey was stored)
	_, err = index.GetRequestKey(ctx, requestKey)
	assert.Error(t, err, "GetRequestKey should fail since no engineKey mapping was created")
}

// testEvictPreservesEngineMappingForOtherTiers verifies that evicting one device
// tier's entries preserves the engine→request mapping when another tier still has
// entries for the same request keys.
func testEvictPreservesEngineMappingForOtherTiers(t *testing.T, ctx context.Context, index Index) {
	t.Helper()

	engineKey := BlockHash(88001)
	requestKey := BlockHash(99001)
	gpuEntry := []PodEntry{{PodIdentifier: "pod-a", DeviceTier: "gpu"}}
	cpuEntry := []PodEntry{{PodIdentifier: "pod-a", DeviceTier: "cpu"}}

	// Add GPU entry with engine→request mapping.
	err := index.Add(ctx, []BlockHash{engineKey}, []BlockHash{requestKey}, gpuEntry)
	require.NoError(t, err)

	// Add CPU entry without engine mapping (simulates offloading path: engineKeys=nil).
	err = index.Add(ctx, nil, []BlockHash{requestKey}, cpuEntry)
	require.NoError(t, err)

	// Both tiers present.
	result, err := index.Lookup(ctx, []BlockHash{requestKey}, nil)
	require.NoError(t, err)
	require.Len(t, result[requestKey], 2)

	// Evict GPU tier via engine key.
	err = index.Evict(ctx, EngineKey, []BlockHash{engineKey}, gpuEntry)
	require.NoError(t, err)

	// CPU entry must survive.
	result, err = index.Lookup(ctx, []BlockHash{requestKey}, nil)
	require.NoError(t, err)
	require.Len(t, result[requestKey], 1, "cpu entry should survive gpu eviction")
	assert.Equal(t, "cpu", result[requestKey][0].DeviceTier)

	// Engine→request mapping must still resolve (needed for CPU eviction).
	rk, err := index.GetRequestKey(ctx, engineKey)
	require.NoError(t, err, "engine→request mapping should be preserved")
	assert.Equal(t, requestKey, rk)

	// Evict CPU tier via engine key.
	err = index.Evict(ctx, EngineKey, []BlockHash{engineKey}, cpuEntry)
	require.NoError(t, err)

	// Everything cleaned up.
	result, err = index.Lookup(ctx, []BlockHash{requestKey}, nil)
	require.NoError(t, err)
	assert.Empty(t, result[requestKey], "no entries should remain")

	// Engine→request mapping should be gone.
	_, err = index.GetRequestKey(ctx, engineKey)
	assert.Error(t, err, "engine→request mapping should be removed after full eviction")
}

func testGroupedEntriesCoexist(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	engineKey := BlockHash(11111111)
	requestKey := BlockHash(22222222)

	pod0 := PodEntry{PodIdentifier: "pod-a", DeviceTier: "gpu", HasGroup: true, GroupIdx: 0}
	err := index.Add(ctx, []BlockHash{engineKey}, []BlockHash{requestKey}, []PodEntry{pod0})
	require.NoError(t, err)

	pod1 := PodEntry{PodIdentifier: "pod-a", DeviceTier: "gpu", HasGroup: true, GroupIdx: 1}
	err = index.Add(ctx, []BlockHash{engineKey}, []BlockHash{requestKey}, []PodEntry{pod1})
	require.NoError(t, err)

	podsPerKey, err := index.Lookup(ctx, []BlockHash{requestKey}, nil)
	require.NoError(t, err)
	assert.ElementsMatch(t, []PodEntry{pod0, pod1}, podsPerKey[requestKey])
}

func testGroupedEvictRemovesOneGroup(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	engineKey := BlockHash(33333333)
	requestKey := BlockHash(44444444)

	podG0 := PodEntry{PodIdentifier: "pod-b", DeviceTier: "gpu", HasGroup: true, GroupIdx: 0}
	podG1 := PodEntry{PodIdentifier: "pod-b", DeviceTier: "gpu", HasGroup: true, GroupIdx: 1}
	err := index.Add(ctx, []BlockHash{engineKey}, []BlockHash{requestKey}, []PodEntry{podG0, podG1})
	require.NoError(t, err)

	err = index.Evict(ctx, EngineKey, []BlockHash{engineKey}, []PodEntry{podG1})
	require.NoError(t, err)

	podsPerKey, err := index.Lookup(ctx, []BlockHash{requestKey}, nil)
	require.NoError(t, err)
	assert.ElementsMatch(t, []PodEntry{podG0}, podsPerKey[requestKey])
}

func testGroupedEvictRemovesLastGroup(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	engineKey := BlockHash(66666666)
	requestKey := BlockHash(77777777)

	podG0 := PodEntry{PodIdentifier: "pod-d", DeviceTier: "gpu", HasGroup: true, GroupIdx: 0}
	err := index.Add(ctx, []BlockHash{engineKey}, []BlockHash{requestKey}, []PodEntry{podG0})
	require.NoError(t, err)

	err = index.Evict(ctx, EngineKey, []BlockHash{engineKey}, []PodEntry{podG0})
	require.NoError(t, err)

	podsPerKey, err := index.Lookup(ctx, []BlockHash{requestKey}, nil)
	require.NoError(t, err)
	assert.Empty(t, podsPerKey[requestKey], "entry should be gone after last group evicted")
}

func testLookupPreservesGroupIdentity(t *testing.T, ctx context.Context, index Index) {
	t.Helper()
	requestKey := BlockHash(88888888)
	pod := PodEntry{PodIdentifier: "pod-e", DeviceTier: "gpu", HasGroup: true, GroupIdx: 2}
	err := index.Add(ctx, nil, []BlockHash{requestKey}, []PodEntry{pod})
	require.NoError(t, err)

	podsPerKey, err := index.Lookup(ctx, []BlockHash{requestKey}, nil)
	require.NoError(t, err)
	require.Len(t, podsPerKey[requestKey], 1)
	assert.Equal(t, pod, podsPerKey[requestKey][0])
}
