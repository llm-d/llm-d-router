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

package kvevents //nolint:testpackage // tests use unexported processEventBatch

import (
	"context"
	"strconv"
	"testing"

	"github.com/alicebob/miniredis/v2"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
)

const (
	windowTestPod   = "pod-hybrid"
	windowTestModel = "test-model"
)

// newWindowTestPool is newTestPool with IndexSlidingWindowGroups set.
func newWindowTestPool(t *testing.T) (*Pool, kvblock.Index, kvblock.TokenProcessor) {
	t.Helper()
	idx, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
	require.NoError(t, err)
	tp, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{BlockSizeTokens: 16, HashSeed: "test"})
	require.NoError(t, err)
	cfg := DefaultConfig()
	cfg.IndexSlidingWindowGroups = true
	pool, err := NewPool(cfg, idx, tp, nil)
	require.NoError(t, err)
	require.NotNil(t, pool.WindowIndex())
	return pool, idx, tp
}

// groupStore is one HMA group's store of 16-token blocks.
func groupStore(group int, kind KVCacheSpecKind, window *int, tokens []uint32, engineKeys []uint64, parent uint64) *BlockStoredEvent {
	return &BlockStoredEvent{
		BlockHashes: engineKeys, Tokens: tokens, ParentHash: parent, BlockSize: 16,
		GroupIdx: &group, KVCacheSpecKind: kind, KVCacheSpecSlidingWindowSize: window,
	}
}

func process(ctx context.Context, pool *Pool, events ...GenericEvent) {
	pool.processEventBatch(ctx, &EventBatch{Events: events}, windowTestPod, windowTestModel)
}

// requireGroups checks that every key holds exactly the pod's entries for the
// given groups in index.
func requireGroups(ctx context.Context, t *testing.T, index kvblock.Index, keys []kvblock.BlockHash, want ...kvblock.GroupID) {
	t.Helper()
	for _, key := range keys {
		result, err := index.Lookup(ctx, []kvblock.BlockHash{key}, nil)
		require.NoError(t, err)
		var got []kvblock.GroupID
		for _, entry := range result[key] {
			require.True(t, entry.HasGroup)
			require.Equal(t, windowTestPod, entry.PodIdentifier)
			got = append(got, entry.GroupIdx)
		}
		require.ElementsMatch(t, want, got, "key %v", key)
	}
}

func TestWindowIndex_OffByDefault(t *testing.T) {
	pool, _, _ := newTestPool(t, 16)
	assert.Nil(t, pool.WindowIndex())
}

// A hybrid pod's sliding-window group goes to the window index; the prefix
// index holds the full-attention group only, as with the option off.
func TestWindowIndex_SlidingWindowStoreAndRemove(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tp := newWindowTestPool(t)
	window := 128
	tokens := makeTokens(64)
	engineKeys := makeEngineKeys(4, 3000)

	process(ctx, pool,
		groupStore(0, KVCacheSpecKindFullAttention, nil, tokens, engineKeys, 0),
		groupStore(1, KVCacheSpecKindSlidingWindow, &window, tokens, engineKeys, 0))

	keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, windowTestModel, nil)
	require.NoError(t, err)
	require.Len(t, keys, 4)
	requireGroups(ctx, t, idx, keys, 0)
	requireGroups(ctx, t, pool.WindowIndex(), keys, 1)

	group := 1
	process(ctx, pool, &BlockRemovedEvent{BlockHashes: engineKeys, GroupIdx: &group})
	requireGroups(ctx, t, idx, keys, 0)
	requireGroups(ctx, t, pool.WindowIndex(), keys)
}

// A sliding-window store without a known window size is skipped.
func TestWindowIndex_UnknownWindowSkipped(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, _, tp := newWindowTestPool(t)
	tokens := makeTokens(64)
	metric := metrics.KVEventStoresSkipped.WithLabelValues(string(KVCacheSpecKindSlidingWindow), "unknown_sliding_window")
	before := counterValue(t, metric)

	process(ctx, pool, groupStore(1, KVCacheSpecKindSlidingWindow, nil, tokens, makeEngineKeys(4, 3100), 0))

	assert.Equal(t, 1.0, counterValue(t, metric)-before)
	keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, windowTestModel, nil)
	require.NoError(t, err)
	requireGroups(ctx, t, pool.WindowIndex(), keys)
}

// Clearing a pod clears its window index entries too.
func TestWindowIndex_ClearedWithPod(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, _, tp := newWindowTestPool(t)
	window := 128
	tokens := makeTokens(64)
	engineKeys := makeEngineKeys(4, 3300)

	process(ctx, pool,
		groupStore(0, KVCacheSpecKindFullAttention, nil, tokens, engineKeys, 0),
		groupStore(1, KVCacheSpecKindSlidingWindow, &window, tokens, engineKeys, 0))
	keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, windowTestModel, nil)
	require.NoError(t, err)
	requireGroups(ctx, t, pool.WindowIndex(), keys, 1)

	process(ctx, pool, &AllBlocksClearedEvent{})
	requireGroups(ctx, t, pool.WindowIndex(), keys)
}

// A store that leaves out the window size keeps the size already learned for
// its group: the group's removals still evict from the window index, and the
// store itself is indexed there.
func TestWindowIndex_StoreWithoutWindowSize(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tp := newWindowTestPool(t)
	window := 128
	tokens := makeTokens(128)
	first, second := makeEngineKeys(4, 3400), makeEngineKeys(4, 3404)

	process(ctx, pool,
		groupStore(0, KVCacheSpecKindFullAttention, nil, tokens[:64], first, 0),
		groupStore(1, KVCacheSpecKindSlidingWindow, &window, tokens[:64], first, 0))
	firstKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens[:64], windowTestModel, nil)
	require.NoError(t, err)
	requireGroups(ctx, t, pool.WindowIndex(), firstKeys, 1)

	group := 1
	process(ctx, pool,
		groupStore(0, KVCacheSpecKindFullAttention, nil, tokens[64:], second, first[3]),
		groupStore(1, KVCacheSpecKindSlidingWindow, nil, tokens[64:], second, first[3]),
		&BlockRemovedEvent{BlockHashes: first, GroupIdx: &group})

	secondKeys, err := tp.TokensToKVBlockKeys(firstKeys[3], tokens[64:], windowTestModel, nil)
	require.NoError(t, err)
	requireGroups(ctx, t, pool.WindowIndex(), firstKeys)
	requireGroups(ctx, t, pool.WindowIndex(), secondKeys, 1)
	requireGroups(ctx, t, idx, append(firstKeys, secondKeys...), 0)
}

// Removals of a sliding-window group go to the window index by the group's
// kind, even when the catalog has no window size for it.
func TestWindowIndex_RemovalRoutedByKind(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, _, tp := newWindowTestPool(t)
	window := 128
	tokens := makeTokens(64)
	engineKeys := makeEngineKeys(4, 3500)

	process(ctx, pool,
		groupStore(0, KVCacheSpecKindFullAttention, nil, tokens, engineKeys, 0),
		groupStore(1, KVCacheSpecKindSlidingWindow, &window, tokens, engineKeys, 0))
	keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, windowTestModel, nil)
	require.NoError(t, err)
	requireGroups(ctx, t, pool.WindowIndex(), keys, 1)

	pool.GroupCatalog().Learn(windowTestPod, 1, kvblock.GroupMetadata{
		Kind: string(KVCacheSpecKindSlidingWindow), BlockSize: 16,
	})
	group := 1
	process(ctx, pool, &BlockRemovedEvent{BlockHashes: engineKeys, GroupIdx: &group})
	requireGroups(ctx, t, pool.WindowIndex(), keys)
}

// vLLM publishes a step's sliding-window store before its full-attention
// store, and the sliding-window store holds only the blocks inside the window:
// for a new prompt, one hash over the whole span with no parent; after a NIXL
// transfer or a CPU restore, the last block alone.
func TestWindowIndex_StoreBeforeFullAttention(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	window := 16
	tokens := makeTokens(64)
	engineKeys := makeEngineKeys(4, 3600)
	for _, tc := range []struct {
		name   string
		tokens []uint32
		parent uint64
	}{
		{"new prompt", tokens, 0},
		{"last block", tokens[48:], engineKeys[2]},
		{"last block without parent hash", tokens[48:], 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			pool, idx, tp := newWindowTestPool(t)
			process(ctx, pool,
				groupStore(0, KVCacheSpecKindSlidingWindow, &window, tc.tokens, engineKeys[3:], tc.parent),
				groupStore(1, KVCacheSpecKindFullAttention, nil, tokens, engineKeys, 0))

			keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, windowTestModel, nil)
			require.NoError(t, err)
			requireGroups(ctx, t, idx, keys, 1)
			requireGroups(ctx, t, pool.WindowIndex(), keys[:3])
			requireGroups(ctx, t, pool.WindowIndex(), keys[3:], 0)
		})
	}
}

// The residency gauges are unlabeled and describe the prefix index: a window
// index add, the last write of this batch, leaves them alone.
func TestWindowIndex_LeavesResidencyGauges(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, _ := newWindowTestPool(t)
	window := 16
	tokens := makeTokens(64)
	engineKeys := makeEngineKeys(4, 4300)

	process(ctx, pool,
		groupStore(0, KVCacheSpecKindSlidingWindow, &window, tokens, engineKeys[3:], 0),
		groupStore(1, KVCacheSpecKindFullAttention, nil, tokens, engineKeys, 0))

	prefix, ok := idx.(*kvblock.InMemoryIndex)
	require.True(t, ok)
	stats := prefix.Stats()
	require.Equal(t, 4, stats.ResidentKeys)
	assert.Equal(t, float64(stats.ResidentKeys), testutil.ToFloat64(metrics.IndexResidentKeys))
	assert.Equal(t, float64(stats.ResidentBytes), testutil.ToFloat64(metrics.IndexResidentBytes))
}

// A sliding-window removal later in the batch applies after the store.
func TestWindowIndex_RemovalLaterInBatch(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, _, tp := newWindowTestPool(t)
	window := 16
	tokens := makeTokens(64)
	engineKeys := makeEngineKeys(4, 3700)
	group := 0

	process(ctx, pool,
		groupStore(0, KVCacheSpecKindSlidingWindow, &window, tokens[48:], engineKeys[3:], engineKeys[2]),
		groupStore(1, KVCacheSpecKindFullAttention, nil, tokens, engineKeys, 0),
		&BlockRemovedEvent{BlockHashes: engineKeys[3:], GroupIdx: &group})

	keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, windowTestModel, nil)
	require.NoError(t, err)
	requireGroups(ctx, t, pool.WindowIndex(), keys)
}

// An AllBlocksCleared later in the batch drops the sliding-window store before
// it.
func TestWindowIndex_ClearLaterInBatch(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tp := newWindowTestPool(t)
	window := 16
	tokens := makeTokens(64)
	engineKeys := makeEngineKeys(4, 3800)

	process(ctx, pool,
		groupStore(0, KVCacheSpecKindSlidingWindow, &window, tokens[48:], engineKeys[3:], engineKeys[2]),
		&AllBlocksClearedEvent{},
		groupStore(1, KVCacheSpecKindFullAttention, nil, tokens, engineKeys, 0))

	keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, windowTestModel, nil)
	require.NoError(t, err)
	requireGroups(ctx, t, idx, keys, 1)
	requireGroups(ctx, t, pool.WindowIndex(), keys)
}

// A clear that names a tier drops the pod's window entries on that tier alone.
// Within a batch, it drops only that tier's sliding-window stores before it.
func TestWindowIndex_ClearedTier(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	window := 128
	tokens := makeTokens(64)
	engineKeys := makeEngineKeys(4, 4400)
	group := 1
	full := groupStore(0, KVCacheSpecKindFullAttention, nil, tokens, engineKeys, 0)
	onGPU := groupStore(1, KVCacheSpecKindSlidingWindow, &window, tokens, engineKeys, 0)
	onCPU := &BlockStoredEvent{
		BlockHashes: engineKeys, GroupIdx: &group, KVCacheSpecKind: KVCacheSpecKindSlidingWindow, DeviceTier: "CPU",
	}
	clearCPU := &AllBlocksClearedEvent{DeviceTier: "CPU"}
	for _, tc := range []struct {
		name    string
		batches [][]GenericEvent
	}{
		{"stores in an earlier batch", [][]GenericEvent{{full, onGPU, onCPU}, {clearCPU}}},
		{"stores in the same batch", [][]GenericEvent{{full, onGPU, onCPU, clearCPU}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			pool, idx, tp := newWindowTestPool(t)
			for _, events := range tc.batches {
				process(ctx, pool, events...)
			}

			keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, windowTestModel, nil)
			require.NoError(t, err)
			require.Len(t, keys, 4)
			requireGroups(ctx, t, idx, keys, 0)
			for _, key := range keys {
				result, err := pool.WindowIndex().Lookup(ctx, []kvblock.BlockHash{key}, nil)
				require.NoError(t, err)
				require.Equal(t, []kvblock.PodEntry{
					{PodIdentifier: windowTestPod, DeviceTier: "gpu", HasGroup: true, GroupIdx: 1},
				}, result[key], "key %v", key)
			}
		})
	}
}

// vLLM stores one block for each Mamba state it saves, and the event spans the
// tokens computed since the group's last store. The entry goes to the block the
// state ends at, the only position of the span that a request can resume from.
func TestWindowIndex_MambaStoreAndRemove(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tp := newWindowTestPool(t)
	tokens := makeTokens(64)
	engineKeys := makeEngineKeys(4, 5100)
	group := 1
	entry := func(tier string) kvblock.PodEntry {
		return kvblock.PodEntry{PodIdentifier: windowTestPod, DeviceTier: tier, HasGroup: true, GroupIdx: 1}
	}

	process(ctx, pool,
		groupStore(1, KVCacheSpecKindMamba, nil, tokens, engineKeys[3:], 0),
		groupStore(0, KVCacheSpecKindFullAttention, nil, tokens, engineKeys, 0),
		&BlockStoredEvent{BlockHashes: engineKeys[3:], GroupIdx: &group, KVCacheSpecKind: KVCacheSpecKindMamba, DeviceTier: "CPU"})

	keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, windowTestModel, nil)
	require.NoError(t, err)
	require.Len(t, keys, 4)
	requireGroups(ctx, t, idx, keys, 0)
	requireGroups(ctx, t, pool.WindowIndex(), keys[:3])
	result, err := pool.WindowIndex().Lookup(ctx, keys[3:], nil)
	require.NoError(t, err)
	require.ElementsMatch(t, []kvblock.PodEntry{entry("gpu"), entry("cpu")}, result[keys[3]])

	process(ctx, pool, &BlockRemovedEvent{BlockHashes: engineKeys[3:], GroupIdx: &group})
	requireGroups(ctx, t, idx, keys, 0)
	result, err = pool.WindowIndex().Lookup(ctx, keys[3:], nil)
	require.NoError(t, err)
	require.Equal(t, []kvblock.PodEntry{entry("cpu")}, result[keys[3]])
}

// A store whose blocks the prefix index does not map is skipped.
func TestWindowIndex_UnresolvedStoreSkipped(t *testing.T) {
	window := 16
	for _, tc := range []struct {
		kind   KVCacheSpecKind
		window *int
	}{
		{KVCacheSpecKindSlidingWindow, &window},
		{KVCacheSpecKindMamba, nil},
	} {
		t.Run(string(tc.kind), func(t *testing.T) {
			ctx := logging.NewTestLoggerIntoContext(context.Background())
			pool, _, tp := newWindowTestPool(t)
			tokens := makeTokens(64)
			engineKeys := makeEngineKeys(4, 3900)
			metric := metrics.KVEventStoresSkipped.WithLabelValues(string(tc.kind), "unresolved_window_blocks")
			before := counterValue(t, metric)

			process(ctx, pool, groupStore(0, tc.kind, tc.window, tokens[48:], engineKeys[3:], engineKeys[2]))

			assert.Equal(t, 1.0, counterValue(t, metric)-before)
			keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, windowTestModel, nil)
			require.NoError(t, err)
			requireGroups(ctx, t, pool.WindowIndex(), keys)
		})
	}
}

func TestWindowIndex_ConfiguredSize(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	idx, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
	require.NoError(t, err)
	tp, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{BlockSizeTokens: 16, HashSeed: "test"})
	require.NoError(t, err)
	cfg := DefaultConfig()
	cfg.IndexSlidingWindowGroups = true
	cfg.WindowIndexConfig = &kvblock.InMemoryIndexConfig{Size: 2}
	pool, err := NewPool(cfg, idx, tp, nil)
	require.NoError(t, err)
	window := 128
	tokens := makeTokens(64)
	engineKeys := makeEngineKeys(4, 4000)

	process(ctx, pool,
		groupStore(0, KVCacheSpecKindFullAttention, nil, tokens, engineKeys, 0),
		groupStore(1, KVCacheSpecKindSlidingWindow, &window, tokens, engineKeys, 0))

	keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, windowTestModel, nil)
	require.NoError(t, err)
	requireGroups(ctx, t, idx, keys, 0)
	kept := 0
	for _, key := range keys {
		result, err := pool.WindowIndex().Lookup(ctx, []kvblock.BlockHash{key}, nil)
		require.NoError(t, err)
		for _, entry := range result[key] {
			require.Equal(t, kvblock.GroupID(1), entry.GroupIdx)
			kept++
		}
	}
	require.Equal(t, 2, kept, "keys in a window index of size 2")
}

// A CPU-tier copy of a sliding-window store comes as a placeholder with
// block_size 0 and no tokens. It takes the group's GPU block size, so it is
// indexed for the CPU tier next to the GPU store.
func TestWindowIndex_CPUTierPlaceholderStore(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, _, tp := newWindowTestPool(t)
	window := 128
	tokens := makeTokens(64)
	engineKeys := makeEngineKeys(4, 4100)
	group := 1

	process(ctx, pool,
		groupStore(0, KVCacheSpecKindFullAttention, nil, tokens, engineKeys, 0),
		groupStore(1, KVCacheSpecKindSlidingWindow, &window, tokens, engineKeys, 0))
	process(ctx, pool, &BlockStoredEvent{
		BlockHashes: engineKeys, GroupIdx: &group, KVCacheSpecKind: KVCacheSpecKindSlidingWindow, DeviceTier: "CPU",
	})

	keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, windowTestModel, nil)
	require.NoError(t, err)
	require.Len(t, keys, 4)
	for _, key := range keys {
		result, err := pool.WindowIndex().Lookup(ctx, []kvblock.BlockHash{key}, nil)
		require.NoError(t, err)
		var tiers []string
		for _, entry := range result[key] {
			require.Equal(t, kvblock.GroupID(1), entry.GroupIdx)
			tiers = append(tiers, entry.DeviceTier)
		}
		require.ElementsMatch(t, []string{"gpu", "cpu"}, tiers, "key %v", key)
	}
}

// With engine blocks larger than the canonical block, an engine block resolves
// to only the last canonical block it covers, so its sliding-window stores are
// skipped, CPU-tier placeholders included.
func TestWindowIndex_LargerEngineBlockSkipped(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tp := newWindowTestPool(t)
	window := 128
	tokens := makeTokens(64)
	engineKeys := makeEngineKeys(2, 4200)
	fullGroup, windowGroup := 0, 1
	metric := metrics.KVEventStoresSkipped.WithLabelValues(
		string(KVCacheSpecKindSlidingWindow), "engine_block_larger_than_canonical")
	before := counterValue(t, metric)

	process(ctx, pool,
		&BlockStoredEvent{
			BlockHashes: engineKeys, Tokens: tokens, BlockSize: 32,
			GroupIdx: &fullGroup, KVCacheSpecKind: KVCacheSpecKindFullAttention,
		},
		&BlockStoredEvent{
			BlockHashes: engineKeys, Tokens: tokens, BlockSize: 32,
			GroupIdx: &windowGroup, KVCacheSpecKind: KVCacheSpecKindSlidingWindow, KVCacheSpecSlidingWindowSize: &window,
		})
	process(ctx, pool, &BlockStoredEvent{
		BlockHashes: engineKeys, GroupIdx: &windowGroup, KVCacheSpecKind: KVCacheSpecKindSlidingWindow, DeviceTier: "CPU",
	})

	assert.Equal(t, 2.0, counterValue(t, metric)-before)
	keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, windowTestModel, nil)
	require.NoError(t, err)
	require.Len(t, keys, 4)
	requireGroups(ctx, t, idx, keys, 0)
	requireGroups(ctx, t, pool.WindowIndex(), keys)
}

func TestWindowIndex_BatchOrdering(t *testing.T) {
	tokens := makeTokens(32)
	hashes := []uint64{1, 2}
	window := 32
	full := groupStore(0, KVCacheSpecKindFullAttention, nil, tokens, hashes, 0)
	first := groupStore(0, KVCacheSpecKindFullAttention, nil, tokens[:16], hashes[:1], 0)
	last := groupStore(0, KVCacheSpecKindFullAttention, nil, tokens[16:], hashes[1:], 1)
	sliding := groupStore(1, KVCacheSpecKindSlidingWindow, &window, tokens, hashes, 0)
	single := groupStore(1, KVCacheSpecKindSlidingWindow, &window, tokens[:16], hashes[:1], 0)
	mamba := groupStore(2, KVCacheSpecKindMamba, nil, tokens, hashes[1:], 0)
	cpu := groupStore(1, KVCacheSpecKindSlidingWindow, &window, tokens[:16], hashes[:1], 0)
	cpu.DeviceTier = "CPU"
	remove := &BlockRemovedEvent{GroupIdx: single.GroupIdx, BlockHashes: hashes[:1], DeviceTier: "GPU"}
	removeFirst := &BlockRemovedEvent{GroupIdx: first.GroupIdx, BlockHashes: hashes[:1]}
	removeLast := &BlockRemovedEvent{GroupIdx: single.GroupIdx, BlockHashes: hashes[1:]}
	clearGPU := &AllBlocksClearedEvent{DeviceTier: "GPU"}
	gpu := kvblock.PodEntry{PodIdentifier: windowTestPod, DeviceTier: "gpu", HasGroup: true, GroupIdx: 1}
	offload := kvblock.PodEntry{PodIdentifier: windowTestPod, DeviceTier: "cpu", HasGroup: true, GroupIdx: 1}
	state := kvblock.PodEntry{PodIdentifier: windowTestPod, DeviceTier: "gpu", HasGroup: true, GroupIdx: 2}
	for _, tc := range []struct {
		name                string
		events              []GenericEvent
		wantA, wantB        *kvblock.PodEntry
		skipped, suppressed float64
	}{
		{"mamba_unrelated", []GenericEvent{mamba, &BlockRemovedEvent{GroupIdx: mamba.GroupIdx, BlockHashes: hashes[:1]}, full}, nil, &state, 0, 0},
		{"sliding_unrelated", []GenericEvent{single, removeLast, full}, &gpu, nil, 0, 0},
		{"remove", []GenericEvent{single, remove, full}, nil, nil, 0, 0},
		{"restore", []GenericEvent{single, remove, single, full}, &gpu, nil, 0, 0},
		{"duplicate", []GenericEvent{single, single, remove, full}, &gpu, nil, 0, 0},
		{"mapped_duplicate", []GenericEvent{full, single, single, remove}, &gpu, nil, 0, 1},
		{"resident_duplicate", []GenericEvent{first, single, removeFirst, single, remove, first}, &gpu, nil, 0, 1},
		{"repeated_remove", []GenericEvent{single, single, &BlockRemovedEvent{GroupIdx: single.GroupIdx, BlockHashes: []uint64{1, 1}}, full}, nil, nil, 0, 0},
		{"prefix_before_mapping", []GenericEvent{first, mamba, &BlockRemovedEvent{GroupIdx: first.GroupIdx, BlockHashes: hashes[1:]}, last}, nil, &state, 0, 0},
		{"partial_unresolved", []GenericEvent{first, sliding, removeFirst, &BlockRemovedEvent{GroupIdx: first.GroupIdx, BlockHashes: hashes[1:]}}, &gpu, nil, 0, 0},
		{"partial", []GenericEvent{sliding, remove, full}, nil, &gpu, 0, 0},
		{"other_group", []GenericEvent{mamba, sliding, removeLast, full}, &gpu, &state, 0, 0},
		{"other_tier", []GenericEvent{cpu, single, remove, full}, &offload, nil, 0, 0},
		{"prefix_remove", []GenericEvent{first, single, removeFirst}, &gpu, nil, 0, 0},
		{"prefix_mixed", []GenericEvent{first, single, mamba, removeFirst, full}, &gpu, &state, 0, 0},
		{"prefix_partial", []GenericEvent{first, sliding, removeFirst}, &gpu, nil, 0, 0},
		{"prefix_unmapped", []GenericEvent{first, sliding, removeFirst, first, last}, &gpu, &gpu, 0, 0},
		{"unresolved", []GenericEvent{sliding, remove}, nil, nil, 1, 0},
		{"clear_pod", []GenericEvent{single, cpu, &AllBlocksClearedEvent{}, full}, nil, nil, 0, 0},
		{"clear_tier", []GenericEvent{single, cpu, clearGPU, full}, &offload, nil, 0, 0},
		{"clear_resident", []GenericEvent{first, single, removeFirst, clearGPU, full}, nil, nil, 0, 0},
		{"clear_all_resident", []GenericEvent{first, single, removeFirst, &AllBlocksClearedEvent{}, full}, nil, nil, 0, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := logging.NewTestLoggerIntoContext(t.Context())
			pool, _, tp := newWindowTestPool(t)
			skipped := func(kind KVCacheSpecKind) float64 {
				return counterValue(t, metrics.KVEventStoresSkipped.WithLabelValues(string(kind), "unresolved_window_blocks"))
			}
			beforeSliding, beforeMamba := skipped(KVCacheSpecKindSlidingWindow), skipped(KVCacheSpecKindMamba)
			var removed int
			for _, event := range tc.events {
				if ev, ok := event.(*BlockRemovedEvent); ok {
					removed += len(ev.BlockHashes)
				}
			}
			beforeForwarded := counterValue(t, metrics.DedupRemovedHashesForwarded)
			beforeSuppressed := counterValue(t, metrics.DedupRemovedHashesSuppressed)
			process(ctx, pool, tc.events...)
			assert.Equal(t, float64(removed)-tc.suppressed, counterValue(t, metrics.DedupRemovedHashesForwarded)-beforeForwarded)
			assert.Equal(t, tc.suppressed, counterValue(t, metrics.DedupRemovedHashesSuppressed)-beforeSuppressed)
			assert.Equal(t, tc.skipped, skipped(KVCacheSpecKindSlidingWindow)-beforeSliding)
			assert.Zero(t, skipped(KVCacheSpecKindMamba)-beforeMamba)
			require.Equal(t, []uint64{1, 2}, hashes)
			keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, windowTestModel, nil)
			require.NoError(t, err)
			for i, want := range []*kvblock.PodEntry{tc.wantA, tc.wantB} {
				got, err := pool.WindowIndex().Lookup(ctx, keys[i:i+1], nil)
				require.NoError(t, err)
				var entries []kvblock.PodEntry
				if want != nil {
					entries = append(entries, *want)
				}
				assert.Equal(t, entries, got[keys[i]], "hash %d", hashes[i])
				for _, entry := range []kvblock.PodEntry{gpu, offload, state} {
					scope := podScope{deviceTier: entry.DeviceTier, groupIdx: int(entry.GroupIdx), dataParallelRank: noDataParallelRank}
					refs := pool.dedup.refs[windowTestPod][scope][hashes[i]]
					expected := 0
					if want != nil && *want == entry {
						expected = 1
					}
					assert.Equal(t, expected, refs, "hash %d scope %v", hashes[i], scope)
				}
			}
		})
	}
}

func TestWindowIndex_ResidentRemoval(t *testing.T) {
	tokens, hashes := makeTokens(16), []uint64{1}
	window := 16
	full := groupStore(0, KVCacheSpecKindFullAttention, nil, tokens, hashes, 0)
	single := groupStore(1, KVCacheSpecKindSlidingWindow, &window, tokens, hashes, 0)
	removeFirst := &BlockRemovedEvent{GroupIdx: full.GroupIdx, BlockHashes: hashes}
	remove := &BlockRemovedEvent{GroupIdx: single.GroupIdx, BlockHashes: hashes}
	cpu := &BlockStoredEvent{GroupIdx: single.GroupIdx, DeviceTier: "CPU", BlockHashes: hashes}
	removeCPU := &BlockRemovedEvent{GroupIdx: single.GroupIdx, DeviceTier: "CPU", BlockHashes: hashes}
	for _, tc := range []struct {
		name                  string
		events                []GenericEvent
		addErr                error
		missingMapping        bool
		lookups, wantRefs     int
		forwarded, suppressed float64
	}{
		{"one_remove", []GenericEvent{single, remove}, nil, false, 1, 1, 0, 1},
		{"two_removes", []GenericEvent{single, remove, remove}, nil, false, 1, 0, 1, 1},
		{"failed_add", []GenericEvent{single, remove}, context.Canceled, false, 1, 0, 1, 0},
		{"restored_prefix", []GenericEvent{full, single, remove}, nil, false, 0, 1, 0, 1},
		{"untracked_tier", []GenericEvent{cpu, cpu, removeCPU}, nil, false, 0, 1, 1, 0},
		{"other_tier_remove", []GenericEvent{single, removeCPU}, nil, false, 0, 1, 1, 0},
		{"missing_window_mapping", []GenericEvent{single, remove}, nil, true, 1, 0, 1, 0},
		{"last_reference", []GenericEvent{remove}, nil, false, 0, 0, 1, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := logging.NewTestLoggerIntoContext(t.Context())
			pool, idx, tp := newWindowTestPool(t)
			keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, windowTestModel, nil)
			require.NoError(t, err)
			process(ctx, pool, full, single)
			process(ctx, pool, removeFirst)
			_, err = idx.GetRequestKey(ctx, ModelEngineKey(windowTestModel, hashes[0]))
			require.Error(t, err)
			requireGroups(ctx, t, idx, keys)
			requireGroups(ctx, t, pool.WindowIndex(), keys, 1)
			scope := podScope{deviceTier: "gpu", groupIdx: 1, dataParallelRank: noDataParallelRank}
			require.Equal(t, 1, pool.dedup.refs[windowTestPod][scope][1])
			forwarded := counterValue(t, metrics.DedupRemovedHashesForwarded)
			suppressed := counterValue(t, metrics.DedupRemovedHashesSuppressed)
			if tc.missingMapping {
				engineKeys := []kvblock.BlockHash{ModelEngineKey(windowTestModel, hashes[0])}
				entries := []kvblock.PodEntry{{PodIdentifier: windowTestPod, DeviceTier: "gpu", HasGroup: true, GroupIdx: 1}}
				require.NoError(t, pool.WindowIndex().Evict(ctx, kvblock.EngineKey, engineKeys, entries))
			}
			recording := &recordingIndex{Index: pool.WindowIndex()}
			pool.windowIndex = &failingAddIndex{Index: recording, err: tc.addErr}
			process(ctx, pool, tc.events...)
			assert.Equal(t, tc.lookups, recording.getRequestKeyCalls)
			got, err := pool.WindowIndex().Lookup(ctx, keys, nil)
			require.NoError(t, err)
			assert.Len(t, got[keys[0]], tc.wantRefs)
			assert.Equal(t, tc.wantRefs, pool.dedup.refs[windowTestPod][scope][1])
			assert.Equal(t, tc.forwarded, counterValue(t, metrics.DedupRemovedHashesForwarded)-forwarded)
			assert.Equal(t, tc.suppressed, counterValue(t, metrics.DedupRemovedHashesSuppressed)-suppressed)
		})
	}
}

func TestWindowIndex_ClearPrefixTier(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(t.Context())
	pool, _, tp := newWindowTestPool(t)
	idx, err := kvblock.NewRedisIndex(&kvblock.RedisIndexConfig{Address: miniredis.RunT(t).Addr()})
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, idx.(*kvblock.RedisIndex).RedisClient.Close()) })
	pool.index = idx
	tokens := makeTokens(16)
	hashes := []uint64{1}
	store := groupStore(1, KVCacheSpecKindMamba, nil, tokens, hashes, 0)
	store.DeviceTier = "CPU"
	process(ctx, pool, groupStore(0, KVCacheSpecKindFullAttention, nil, tokens, hashes, 0),
		store, &AllBlocksClearedEvent{DeviceTier: "gpu"})
	keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, windowTestModel, nil)
	require.NoError(t, err)
	requireGroups(ctx, t, idx, keys)
	requireGroups(ctx, t, pool.WindowIndex(), keys, 1)
}

func TestWindowIndex_AlternatingDisjointRemovals(t *testing.T) {
	for _, n := range []int{64, 128} {
		t.Run(strconv.Itoa(n), func(t *testing.T) {
			ctx := logging.NewTestLoggerIntoContext(t.Context())
			pool, _, tp := newWindowTestPool(t)
			tokens, hashes := makeTokens(16*n), makeEngineKeys(n, 1)
			events := make([]GenericEvent, 0, 2*n+1)
			var q windowStoreQueue
			for i := range n {
				store := groupStore(1, KVCacheSpecKindMamba, nil, tokens[16*i:16*(i+1)], hashes[i:i+1], 0)
				remove := &BlockRemovedEvent{GroupIdx: store.GroupIdx, BlockHashes: []uint64{uint64(n + i + 1)}}
				q.add(windowStore{hashes: store.BlockHashes})
				require.Len(t, q.pending, i+1)
				require.Nil(t, q.removals(remove.BlockHashes))
				events = append(events, store, remove)
			}
			events = append(events, groupStore(0, KVCacheSpecKindFullAttention, nil, tokens, hashes, 0))
			skipped := metrics.KVEventStoresSkipped.WithLabelValues(string(KVCacheSpecKindMamba), "unresolved_window_blocks")
			before := counterValue(t, skipped)
			process(ctx, pool, events...)
			assert.Equal(t, before, counterValue(t, skipped))
			keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, windowTestModel, nil)
			require.NoError(t, err)
			require.Len(t, keys, n)
			requireGroups(ctx, t, pool.WindowIndex(), keys, 1)
		})
	}
}

func TestWindowStoreQueueCounts(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(t.Context())
	pool, _, _ := newWindowTestPool(t)
	group := 1
	gpu := blockScope{deviceTier: "gpu", groupIdx: group}
	cpu := blockScope{deviceTier: "cpu", groupIdx: group}
	var q windowStoreQueue
	q.add(windowStore{scope: gpu, hashes: []uint64{1, 1, 2}})
	q.add(windowStore{scope: cpu, hashes: []uint64{1, 3}})
	require.Equal(t, map[uint64]int{1: 3, 2: 1, 3: 1}, q.pending)
	require.Equal(t, map[uint64]int{1: 2}, q.removals([]uint64{4, 1, 1}))
	pool.addWindowStores(ctx, &q, 0, &BlockRemovedEvent{GroupIdx: &group, BlockHashes: []uint64{1, 2}})
	require.Equal(t, map[uint64]int{1: 2, 3: 1}, q.pending)
	q.clear("cpu")
	require.Equal(t, map[uint64]int{1: 1}, q.pending)
	require.Len(t, q.stores, 1)
	pool.addWindowStores(ctx, &q, 0, &BlockRemovedEvent{GroupIdx: &group, BlockHashes: []uint64{1}})
	require.Empty(t, q.pending)
	require.Empty(t, q.stores)
	q.add(windowStore{scope: gpu, hashes: []uint64{4}})
	q.clear("")
	require.Empty(t, q.pending)
	require.Empty(t, q.stores)
}

func TestWindowIndex_DeferredReadFailure(t *testing.T) {
	group := 1
	prefix := &BlockRemovedEvent{BlockHashes: []uint64{1}}
	partial := &BlockRemovedEvent{GroupIdx: &group, BlockHashes: []uint64{1}}
	both := &BlockRemovedEvent{GroupIdx: &group, BlockHashes: []uint64{1, 2}}
	for _, tc := range []struct {
		name             string
		remove           *BlockRemovedEvent
		recoverMapping   bool
		pending          int
		immediate, total float64
	}{
		{"deferred_miss", prefix, false, 2, 0, 1},
		{"partial_cancellation", partial, false, 1, 0, 1},
		{"full_cancellation", both, false, 0, 1, 1},
		{"partial_recovery", prefix, true, 2, 0, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := logging.NewTestLoggerIntoContext(t.Context())
			pool, _, _ := newWindowTestPool(t)
			server := miniredis.RunT(t)
			idx, err := kvblock.NewRedisIndex(&kvblock.RedisIndexConfig{Address: server.Addr()})
			require.NoError(t, err)
			t.Cleanup(func() { require.NoError(t, idx.(*kvblock.RedisIndex).RedisClient.Close()) })
			pool.index = idx
			kind := KVCacheSpecKindSlidingWindow
			failed := metrics.KVEventStoresSkipped.WithLabelValues(string(kind), reasonIndexReadFailed)
			missed := metrics.KVEventStoresSkipped.WithLabelValues(string(kind), "unresolved_window_blocks")
			beforeFailed, beforeMissed := counterValue(t, failed), counterValue(t, missed)
			var q windowStoreQueue
			scope := blockScope{podIdentifier: windowTestPod, deviceTier: "gpu", groupIdx: group}
			entries := []kvblock.PodEntry{{PodIdentifier: windowTestPod, DeviceTier: "gpu", HasGroup: true, GroupIdx: 1}}
			q.add(windowStore{kind: kind, scope: scope, hashes: []uint64{1, 2}, entries: entries})
			server.SetError("ERR unavailable")
			pool.addWindowStores(ctx, &q, 0, tc.remove)
			require.Len(t, q.pending, tc.pending)
			require.Equal(t, tc.immediate, counterValue(t, failed)-beforeFailed)
			server.SetError("")
			if tc.recoverMapping {
				require.NoError(t, idx.Add(ctx, []kvblock.BlockHash{namespacedEngineKey(0, 2)}, []kvblock.BlockHash{22}, entries))
			}
			pool.addWindowStores(ctx, &q, 0, nil)
			require.Empty(t, q.pending)
			assert.Equal(t, tc.total, counterValue(t, failed)-beforeFailed)
			assert.Equal(t, beforeMissed, counterValue(t, missed))
		})
	}
}
