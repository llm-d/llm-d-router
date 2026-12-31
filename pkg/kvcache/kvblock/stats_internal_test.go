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
	"fmt"
	"math/rand"
	"sync"
	"testing"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
)

func newStatsTestIndex(t *testing.T, size, podCacheSize int) *InMemoryIndex {
	t.Helper()
	idx, err := NewInMemoryIndex(&InMemoryIndexConfig{Size: size, PodCacheSize: podCacheSize})
	require.NoError(t, err)
	return idx
}

// evictions reads a cause counter. The counters are process-global, so the
// tests assert deltas around the calls under test, never absolute values.
func evictions(cause string) float64 {
	return testutil.ToFloat64(metrics.IndexEvictions.WithLabelValues(cause))
}

// entryCount returns the number of pod entries across the resident keys.
func entryCount(idx *InMemoryIndex) int {
	count := 0
	for slot := idx.data.tail; slot != 0; slot = idx.data.nodes.at(slot).prev {
		count += len(idx.data.nodes.at(slot).set.Load().list())
	}
	return count
}

// clearDurationCount reads IndexClearDuration's sample count.
func clearDurationCount(t *testing.T) uint64 {
	t.Helper()
	var m dto.Metric
	require.NoError(t, metrics.IndexClearDuration.(prometheus.Metric).Write(&m))
	return m.GetHistogram().GetSampleCount()
}

// TestInMemoryStatsLifecycle asserts the Stats snapshot and the residency,
// eviction, truncation, and clear metrics across Add, Evict, Clear, per-key
// truncation, and main-store capacity eviction.
func TestInMemoryStatsLifecycle(t *testing.T) {
	ctx := t.Context()
	podA := PodEntry{PodIdentifier: "10.0.0.1:8000", DeviceTier: "gpu"}
	podB := PodEntry{PodIdentifier: "10.0.0.2:8000", DeviceTier: "gpu"}
	podC := PodEntry{PodIdentifier: "10.0.0.3:8000", DeviceTier: "gpu"}

	t.Run("Add and Evict track keys, entries, and mappings", func(t *testing.T) {
		idx := newStatsTestIndex(t, 100, 10)
		require.NoError(t, idx.Add(ctx, []BlockHash{10}, []BlockHash{1, 2}, []PodEntry{podA, podB}))

		stats := idx.Stats()
		require.Equal(t, 2, stats.ResidentKeys)
		require.Equal(t, 4, entryCount(idx))
		require.Equal(t, int64(2), idx.sets.slots.Load(), "the keys share one set")
		require.Equal(t, 1, stats.EngineMappings)
		require.Equal(t, int64(0), stats.TruncatedEntries)

		emptyBefore := evictions("empty")
		require.NoError(t, idx.Evict(ctx, RequestKey, []BlockHash{1}, []PodEntry{podA, podB}))
		stats = idx.Stats()
		require.Equal(t, 1, stats.ResidentKeys)
		require.Equal(t, 2, entryCount(idx))
		require.Equal(t, int64(2), idx.sets.slots.Load())
		// Emptying key 1 removed the key; the engine mapping stays behind
		// and self-heals.
		require.Equal(t, 1, stats.EngineMappings)
		require.Equal(t, emptyBefore+1, evictions("empty"))
	})

	t.Run("per-key cap truncation counts dropped pods", func(t *testing.T) {
		idx := newStatsTestIndex(t, 100, 2)
		truncatedBefore := testutil.ToFloat64(metrics.IndexTruncatedEntries)
		require.NoError(t, idx.Add(ctx, []BlockHash{10}, []BlockHash{1}, []PodEntry{podA, podB}))
		require.NoError(t, idx.Add(ctx, []BlockHash{10}, []BlockHash{1}, []PodEntry{podC}))

		stats := idx.Stats()
		require.Equal(t, 1, stats.ResidentKeys)
		require.Equal(t, 2, entryCount(idx))
		require.Equal(t, int64(2), idx.sets.slots.Load())
		require.Equal(t, int64(1), stats.TruncatedEntries)
		require.Equal(t, truncatedBefore+1, testutil.ToFloat64(metrics.IndexTruncatedEntries))
	})

	t.Run("Clear removes matching entries and observes duration", func(t *testing.T) {
		idx := newStatsTestIndex(t, 100, 10)
		require.NoError(t, idx.Add(ctx, []BlockHash{10}, []BlockHash{1}, []PodEntry{podA, podB}))

		clearDur := clearDurationCount(t)
		clearBefore := evictions("clear")
		emptyBefore := evictions("empty")
		require.NoError(t, idx.Clear(ctx, podA.PodIdentifier))

		stats := idx.Stats()
		require.Equal(t, 1, stats.ResidentKeys)
		require.Equal(t, 1, entryCount(idx))
		require.Equal(t, int64(1), idx.sets.slots.Load())
		require.Equal(t, clearDur+1, clearDurationCount(t))
		// podB remains, so the key survives and nothing is counted yet.
		require.Equal(t, clearBefore, evictions("clear"))

		// Clearing the last pod empties the key. The engine mapping is
		// intentionally left behind: it is idle and goes when the table is full.
		require.NoError(t, idx.Clear(ctx, podB.PodIdentifier))
		stats = idx.Stats()
		require.Equal(t, 0, stats.ResidentKeys)
		require.Equal(t, 0, entryCount(idx))
		require.Equal(t, int64(0), idx.sets.slots.Load())
		require.Equal(t, 1, stats.EngineMappings)
		require.Equal(t, clearBefore+1, evictions("clear"))
		require.Equal(t, emptyBefore, evictions("empty"))
	})

	t.Run("clear_of_one_tier_keeps_the_others_accounted", func(t *testing.T) {
		idx := newStatsTestIndex(t, 100, 10)
		podACPU := PodEntry{PodIdentifier: podA.PodIdentifier, DeviceTier: "cpu"}
		require.NoError(t, idx.Add(ctx, []BlockHash{10}, []BlockHash{1}, []PodEntry{podA, podACPU}))
		require.NoError(t, idx.Add(ctx, []BlockHash{11}, []BlockHash{2}, []PodEntry{podA}))

		clearBefore := evictions("clear")
		require.NoError(t, idx.Clear(ctx, podA.PodIdentifier, "gpu"))

		// Key 2 was held on the cleared tier alone, so it leaves the index.
		stats := idx.Stats()
		require.Equal(t, 1, stats.ResidentKeys)
		require.Equal(t, 1, entryCount(idx))
		require.Equal(t, clearBefore+1, evictions("clear"))
		require.Equal(t, float64(1), testutil.ToFloat64(metrics.IndexResidentKeys))
		require.Equal(t, float64(stats.ResidentBytes), testutil.ToFloat64(metrics.IndexResidentBytes))

		require.NoError(t, idx.Clear(ctx, podA.PodIdentifier, "cpu"))
		require.Equal(t, 0, idx.Stats().ResidentKeys)
		require.Equal(t, 0, entryCount(idx))
		require.Equal(t, int64(0), idx.sets.slots.Load())
		require.Equal(t, clearBefore+2, evictions("clear"))
	})

	t.Run("main-store capacity eviction counts and decrements", func(t *testing.T) {
		idx := newStatsTestIndex(t, 2, 10)
		require.NoError(t, idx.Add(ctx, []BlockHash{10}, []BlockHash{1}, []PodEntry{podA}))
		require.NoError(t, idx.Add(ctx, []BlockHash{11}, []BlockHash{2}, []PodEntry{podB}))

		capacityBefore := evictions("capacity")
		require.NoError(t, idx.Add(ctx, []BlockHash{12}, []BlockHash{3}, []PodEntry{podC}))

		stats := idx.Stats()
		require.Equal(t, 2, stats.ResidentKeys)
		require.Equal(t, 2, entryCount(idx))
		require.Equal(t, int64(2), idx.sets.slots.Load())
		require.Equal(t, capacityBefore+1, evictions("capacity"))
	})

	t.Run("gauges track residency", func(t *testing.T) {
		idx := newStatsTestIndex(t, 100, 10)
		require.NoError(t, idx.Add(ctx, []BlockHash{10}, []BlockHash{1}, []PodEntry{podA, podB}))

		stats := idx.Stats()
		require.Equal(t, float64(1), testutil.ToFloat64(metrics.IndexResidentKeys))
		require.Equal(t, float64(stats.ResidentBytes), testutil.ToFloat64(metrics.IndexResidentBytes))
	})
}

// TestInMemoryStatsNoDrift runs concurrent Adds, Evicts, and Clears over an
// index whose store holds half the key set, so capacity evictions race the
// deliberate removal paths, then empties it: the set counters must return to
// zero, so each removal path releases a key's entries once.
func TestInMemoryStatsNoDrift(t *testing.T) {
	ctx := t.Context()
	const (
		numKeys  = 16
		numPods  = 4
		workers  = 8
		overview = 200
	)
	pods := make([]PodEntry, numPods)
	for i := range pods {
		pods[i] = PodEntry{PodIdentifier: fmt.Sprintf("10.0.0.%d:8000", i+1), DeviceTier: "gpu"}
	}
	allPods := make([]PodEntry, 0, numPods*2)
	for _, p := range pods {
		allPods = append(allPods, p, p) // duplicates exercise the refresh path
	}
	keys := make([]BlockHash, numKeys)
	for i := range keys {
		keys[i] = BlockHash(i + 1)
	}

	idx := newStatsTestIndex(t, numKeys/2, numPods)
	capacityBefore := evictions("capacity")
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			rng := rand.New(rand.NewSource(int64(w + 1)))
			for i := 0; i < overview; i++ {
				key := keys[rng.Intn(numKeys)]
				pod := pods[rng.Intn(numPods)]
				switch i % 4 {
				case 0, 1:
					engineKey := BlockHash(100 + rng.Intn(4))
					_ = idx.Add(ctx, []BlockHash{engineKey}, []BlockHash{key}, []PodEntry{pod})
				case 2:
					_ = idx.Evict(ctx, RequestKey, []BlockHash{key}, allPods)
				case 3:
					_ = idx.Clear(ctx, pod.PodIdentifier)
				}
			}
		}(w)
	}
	wg.Wait()
	// The store ran over capacity, so the eviction callback fired during the
	// run; without that the drain path it exercises stays unreached.
	require.Greater(t, evictions("capacity"), capacityBefore)

	requireConsistent(t, idx)

	// Empty every key; whatever remains must account to zero.
	for _, key := range keys {
		require.NoError(t, idx.Evict(ctx, RequestKey, []BlockHash{key}, allPods))
	}
	require.Equal(t, 0, entryCount(idx))
	require.Equal(t, int64(0), idx.sets.slots.Load())
	require.Equal(t, int64(0), idx.sets.count.Load())
}
