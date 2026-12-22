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
	"testing"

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
}
