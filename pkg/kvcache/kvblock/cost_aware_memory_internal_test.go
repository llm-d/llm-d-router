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

package kvblock

import (
	"fmt"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/dgraph-io/ristretto/v2"
	"github.com/dgraph-io/ristretto/v2/z"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
)

// TestCostAwareKeyIndexBoundedUnderEviction verifies keyIndex does not grow with
// every key ever added. keyIndex exists only so Clear can enumerate keys (ristretto
// has no iteration); without pruning it would defeat the cost cache's memory bound.
// The OnEvict/OnReject callback prunes keyIndex whenever ristretto drops an entry,
// so after adding N keys to a cache sized for ~2, keyIndex tracks the live set, not N.
func TestCostAwareKeyIndexBoundedUnderEviction(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(t.Context())

	// Size the cache to hold only a couple of single-entry keys.
	probe := &CostPodCache{}
	probe.Add(PodEntry{PodIdentifier: "pod", DeviceTier: "gpu"})
	oneKeyCost := probe.CalculateByteSize(BlockHash(1).String())

	cfg := DefaultCostAwareMemoryIndexConfig()
	cfg.Size = fmt.Sprintf("%d", 2*oneKeyCost) // room for ~2 keys
	cfg.NumCounters = 10_000

	index, err := NewCostAwareMemoryIndex(cfg)
	require.NoError(t, err)

	const n = 1000
	for i := uint64(0); i < n; i++ {
		key := BlockHash(i + 1)
		require.NoError(t, index.Add(ctx,
			[]BlockHash{key}, []BlockHash{key},
			[]PodEntry{{PodIdentifier: "pod", DeviceTier: "gpu"}}))
	}

	index.keyIndexMu.Lock()
	got := len(index.keyIndex)
	index.keyIndexMu.Unlock()

	t.Logf("keyIndex size after %d adds into a ~2-key cache: %d", n, got)
	// Must stay near the live cost-cache set, not grow with every Add.
	assert.Less(t, got, n/10, "keyIndex should be pruned on eviction/rejection, not retain every key")
}

// TestCostAwareKeyIndexNoLeakOnRejectedAdds verifies that keys rejected, evicted,
// or dropped by Ristretto do not remain leaked in keyIndex after Add completes.
func TestCostAwareKeyIndexNoLeakOnRejectedAdds(t *testing.T) {
	ctx := t.Context()

	t.Run("rejected_keys_do_not_leak", func(t *testing.T) {
		// A 1-byte MaxCost guarantees every inserted entry exceeds MaxCost and is rejected.
		cfg := DefaultCostAwareMemoryIndexConfig()
		cfg.Size = "1"
		cfg.NumCounters = 10_000

		index, err := NewCostAwareMemoryIndex(cfg)
		require.NoError(t, err)

		const batchSize = 512
		const batches = 8
		for b := range batches {
			keys := make([]BlockHash, batchSize)
			for i := range batchSize {
				keys[i] = BlockHash(uint64(b*batchSize+i) + 1) //#nosec G115 -- bounded test index
			}
			require.NoError(t, index.Add(ctx, nil, keys, []PodEntry{{PodIdentifier: "pod", DeviceTier: "gpu"}}))
		}

		index.keyIndexMu.Lock()
		leaked := len(index.keyIndex)
		index.keyIndexMu.Unlock()

		assert.Zero(t, leaked, "rejected keys must not leak into keyIndex")
	})

	t.Run("evicted_keys_do_not_leak", func(t *testing.T) {
		probe := &CostPodCache{}
		probe.Add(PodEntry{PodIdentifier: "pod", DeviceTier: "gpu"})
		oneKeyCost := probe.CalculateByteSize(BlockHash(1).String())

		cfg := DefaultCostAwareMemoryIndexConfig()
		cfg.Size = fmt.Sprintf("%d", 4*oneKeyCost)
		cfg.NumCounters = 10_000

		index, err := NewCostAwareMemoryIndex(cfg)
		require.NoError(t, err)

		const batchSize = 256
		const batches = 8
		for b := range batches {
			keys := make([]BlockHash, batchSize)
			for i := range batchSize {
				keys[i] = BlockHash(uint64(b*batchSize+i) + 1) //#nosec G115 -- bounded test index
			}
			require.NoError(t, index.Add(ctx, nil, keys, []PodEntry{{PodIdentifier: "pod", DeviceTier: "gpu"}}))
		}

		stale := 0
		for _, k := range index.snapshotKeyIndex() {
			if _, ok := index.data.Get(k); !ok {
				stale++
			}
		}
		assert.Zero(t, stale, "every key remaining in keyIndex must still be live in Ristretto")
	})

	t.Run("dropped_set_rolls_back_key_index", func(t *testing.T) {
		cfg := DefaultCostAwareMemoryIndexConfig()
		cfg.Size = "1MiB"
		cfg.NumCounters = 10_000

		index, err := NewCostAwareMemoryIndex(cfg)
		require.NoError(t, err)

		// Closing the underlying cache makes Set deterministically return false without
		// invoking OnReject/OnEvict, matching the setBuf-full drop path.
		index.data.Close()

		require.NoError(t, index.Add(ctx, nil, []BlockHash{BlockHash(1)}, []PodEntry{{PodIdentifier: "pod", DeviceTier: "gpu"}}))

		index.keyIndexMu.Lock()
		leaked := len(index.keyIndex)
		index.keyIndexMu.Unlock()

		assert.Zero(t, leaked, "dropped Set must roll back keyIndex registration")
	})

	t.Run("evicted_then_readmitted_key_remains_clearable", func(t *testing.T) {
		keyA := BlockHash(1)
		keyB := BlockHash(2)
		keyBStr := keyB.String()
		pods := []PodEntry{{PodIdentifier: "pod", DeviceTier: "gpu"}}

		probe := &CostPodCache{}
		probe.Add(pods[0])
		oneKeyCost := probe.CalculateByteSize(keyBStr)
		require.Equal(t, oneKeyCost, probe.CalculateByteSize(keyA.String()))

		index, err := NewCostAwareMemoryIndex(&CostAwareMemoryIndexConfig{
			Size:        fmt.Sprintf("%d", oneKeyCost),
			NumCounters: 10_000,
		})
		require.NoError(t, err)
		index.data.Close()

		const blockerKey = "__blocker__"
		blockerEntered := make(chan struct{})
		allowDrain := make(chan struct{})
		var unblockOnce sync.Once
		unblock := func() { unblockOnce.Do(func() { close(allowDrain) }) }

		var armed atomic.Bool
		var keyBHashCalls atomic.Int32
		var evictedB atomic.Int32

		cache, err := ristretto.NewCache(&ristretto.Config[string, *CostPodCache]{
			NumCounters:        10_000,
			MaxCost:            oneKeyCost,
			BufferItems:        defaultBufferItems,
			IgnoreInternalCost: true,
			OnEvict: func(item *ristretto.Item[*CostPodCache]) {
				if item != nil && item.Value != nil && item.Value.key == keyBStr {
					evictedB.Add(1)
				}
				index.onCostCacheRemoval(item)
			},
			OnReject: func(item *ristretto.Item[*CostPodCache]) {
				if item != nil && item.Value != nil && item.Value.key == blockerKey {
					close(blockerEntered)
					<-allowDrain
					return
				}
				index.onCostCacheRemoval(item)
			},
			KeyToHash: func(key string) (uint64, uint64) {
				if armed.Load() && key == keyBStr && keyBHashCalls.Add(1) == 2 {
					// Runs inside Set(B) right after Get(B) observed found == true:
					// drain A's write so A evicts B and removes B from keyIndex
					// before Set(B) re-admits B.
					unblock()
					index.data.Wait()
				}
				return z.KeyToHash(key)
			},
		})
		require.NoError(t, err)
		index.data = cache
		t.Cleanup(func() {
			unblock()
			index.data.Close()
		})

		// Seed B into the 1-key cache.
		require.NoError(t, index.Add(ctx, nil, []BlockHash{keyB}, pods))
		hits, err := index.Lookup(ctx, []BlockHash{keyB}, nil)
		require.NoError(t, err)
		require.Equal(t, pods, hits[keyB])

		// Hold Ristretto's processing goroutine so A's write stays buffered until
		// Get(B) has observed found == true.
		require.True(t, index.data.Set(blockerKey, &CostPodCache{key: blockerKey}, oneKeyCost+1))
		<-blockerEntered

		armed.Store(true)
		err = index.Add(ctx, nil, []BlockHash{keyA, keyB}, pods)
		armed.Store(false)
		require.NoError(t, err)
		require.GreaterOrEqual(t, evictedB.Load(), int32(1), "expected A to evict B between Get(B) and Set(B)")

		// B was re-admitted by Set(B) and must remain clearable.
		hits, err = index.Lookup(ctx, []BlockHash{keyB}, nil)
		require.NoError(t, err)
		require.Equal(t, pods, hits[keyB])

		require.NoError(t, index.Clear(ctx, "pod"))
		hits, err = index.Lookup(ctx, []BlockHash{keyB}, nil)
		require.NoError(t, err)
		assert.Empty(t, hits[keyB], "Clear must remove pod from re-admitted key B")
		assert.Empty(t, index.snapshotKeyIndex(), "keyIndex must be empty after Clear")
	})

	t.Run("duplicate_key_in_batch_remains_clearable", func(t *testing.T) {
		keyK := BlockHash(42)
		keyKStr := keyK.String()
		sentinel := BlockHash(43)
		sentinelStr := sentinel.String()
		pods := []PodEntry{{PodIdentifier: "pod", DeviceTier: "gpu"}}

		const maxCost int64 = 1 << 20
		index, err := NewCostAwareMemoryIndex(&CostAwareMemoryIndexConfig{
			Size:        "1MiB",
			NumCounters: 10_000,
		})
		require.NoError(t, err)
		index.data.Close()

		const blockerKey = "__blocker__"
		blockerEntered := make(chan struct{})
		allowDrain := make(chan struct{})
		var unblockOnce sync.Once
		unblock := func() { unblockOnce.Do(func() { close(allowDrain) }) }

		var rejectedK atomic.Int32
		cache, err := ristretto.NewCache(&ristretto.Config[string, *CostPodCache]{
			NumCounters: 10_000,
			MaxCost:     maxCost,
			BufferItems: defaultBufferItems,
			OnEvict:     index.onCostCacheRemoval,
			OnReject: func(item *ristretto.Item[*CostPodCache]) {
				if item != nil && item.Value != nil {
					switch item.Value.key {
					case blockerKey:
						close(blockerEntered)
						<-allowDrain
						return
					case keyKStr:
						rejectedK.Add(1)
					}
				}
				index.onCostCacheRemoval(item)
			},
			KeyToHash: func(key string) (uint64, uint64) {
				if key == sentinelStr {
					// Both Set(K) items are now buffered as itemNew; let Ristretto
					// drain them so the second item triggers OnReject(K) while the
					// first remains live in the cache.
					unblock()
				}
				return z.KeyToHash(key)
			},
		})
		require.NoError(t, err)
		index.data = cache
		t.Cleanup(func() {
			unblock()
			index.data.Close()
		})

		require.True(t, index.data.Set(blockerKey, &CostPodCache{key: blockerKey}, maxCost+1))
		<-blockerEntered

		require.NoError(t, index.Add(ctx, nil, []BlockHash{keyK, keyK, sentinel}, pods))
		require.Equal(t, int32(1), rejectedK.Load(), "expected duplicate buffered Set(K) to fire OnReject")

		hits, err := index.Lookup(ctx, []BlockHash{keyK}, nil)
		require.NoError(t, err)
		require.Equal(t, pods, hits[keyK])

		require.NoError(t, index.Clear(ctx, "pod"))
		hits, err = index.Lookup(ctx, []BlockHash{keyK}, nil)
		require.NoError(t, err)
		assert.Empty(t, hits[keyK], "Clear must remove pod from duplicate-added key K")
		assert.Empty(t, index.snapshotKeyIndex(), "keyIndex must be empty after Clear")

		// Also verify a plain duplicate batch [K, K] without hooks.
		plainIndex, err := NewCostAwareMemoryIndex(&CostAwareMemoryIndexConfig{
			Size:        "1MiB",
			NumCounters: 10_000,
		})
		require.NoError(t, err)
		t.Cleanup(func() { plainIndex.data.Close() })

		require.NoError(t, plainIndex.Add(ctx, nil, []BlockHash{keyK, keyK}, pods))
		require.NoError(t, plainIndex.Clear(ctx, "pod"))
		hits, err = plainIndex.Lookup(ctx, []BlockHash{keyK}, nil)
		require.NoError(t, err)
		assert.Empty(t, hits[keyK], "Clear must remove pod after plain duplicate batch [K, K]")
		assert.Empty(t, plainIndex.snapshotKeyIndex(), "keyIndex must be empty after Clear")
	})
}
