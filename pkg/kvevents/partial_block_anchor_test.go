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

package kvevents

import (
	"context"
	"fmt"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
)

const anchorTestModel = "test-model"

// trunkHashBase is the hash base of the chain every test conversation starts on.
const trunkHashBase = 1000

// radixNodeStore builds the BlockStored event a radix-tree engine emits for a
// node covering tokens[start:end): one hash per page, the parent being the
// trunk page that precedes start. A page hash is hashBase plus the page's
// position, so pages shared by two branches carry the same hash.
func radixNodeStore(tokens []uint32, start, end, pageSize int, hashBase uint64) *BlockStoredEvent {
	pages := (end - start) / pageSize
	hashes := make([]uint64, pages)
	for i := range hashes {
		hashes[i] = hashBase + uint64(start/pageSize+i) //#nosec G115 -- test data
	}
	var parent uint64
	if start > 0 {
		parent = trunkHashBase + uint64(start/pageSize-1) //#nosec G115 -- test data
	}
	return &BlockStoredEvent{
		BlockHashes: hashes,
		Tokens:      tokens[start : start+pages*pageSize],
		ParentHash:  parent,
		BlockSize:   pageSize,
	}
}

// radixNodeRemove builds the BlockRemoved event for the single-token pages of
// the trunk node covering [start, end).
func radixNodeRemove(start, end int) *BlockRemovedEvent {
	hashes := make([]uint64, end-start)
	for i := range hashes {
		hashes[i] = trunkHashBase + uint64(start+i) //#nosec G115 -- test data
	}
	return &BlockRemovedEvent{BlockHashes: hashes}
}

// indexedPrefixBlocks returns how many leading canonical blocks of tokens the
// index holds, and how many canonical blocks tokens span.
func indexedPrefixBlocks(t *testing.T, idx kvblock.Index, tp kvblock.TokenProcessor,
	tokens []uint32, features []*kvblock.BlockExtraFeatures,
) (indexed, total int) {
	t.Helper()
	keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, anchorTestModel, features)
	require.NoError(t, err)
	result, err := idx.Lookup(context.Background(), keys, nil)
	require.NoError(t, err)
	for _, key := range keys {
		if len(result[key]) == 0 {
			break
		}
		indexed++
	}
	return indexed, len(keys)
}

func processStores(t *testing.T, pool *Pool, events ...GenericEvent) {
	t.Helper()
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool.processEventBatch(ctx, &EventBatch{Events: events}, "pod-a", anchorTestModel)
}

const (
	misalignedEngineBlockSize = 528
	misalignedEngineHashBase  = uint64(7000)
)

func misalignedEngineKeys() []uint64 {
	return []uint64{
		misalignedEngineHashBase,
		misalignedEngineHashBase + 1,
		misalignedEngineHashBase + 2,
		misalignedEngineHashBase + 3,
	}
}

func storeMisalignedBlocks(
	t *testing.T, pool *Pool, pod string, tokens []uint32, from, to int, oneEvent bool,
) {
	t.Helper()
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	hashes := misalignedEngineKeys()
	if oneEvent {
		parent := uint64(0)
		if from > 0 {
			parent = hashes[from-1]
		}
		pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{&BlockStoredEvent{
			BlockHashes: hashes[from:to],
			Tokens:      tokens[from*misalignedEngineBlockSize : to*misalignedEngineBlockSize],
			ParentHash:  parent,
			BlockSize:   misalignedEngineBlockSize,
		}}}, pod, anchorTestModel)
		return
	}
	for i := from; i < to; i++ {
		parent := uint64(0)
		if i > 0 {
			parent = hashes[i-1]
		}
		pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{&BlockStoredEvent{
			BlockHashes: []uint64{hashes[i]},
			Tokens:      tokens[i*misalignedEngineBlockSize : (i+1)*misalignedEngineBlockSize],
			ParentHash:  parent,
			BlockSize:   misalignedEngineBlockSize,
		}}}, pod, anchorTestModel)
	}
}

func assertMisalignedPrefix(t *testing.T, idx kvblock.Index, tp kvblock.TokenProcessor,
	tokens []uint32, pod string,
) []kvblock.BlockHash {
	t.Helper()
	requestKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, anchorTestModel, nil)
	require.NoError(t, err)
	require.Len(t, requestKeys, len(tokens)/64)

	hits, err := idx.Lookup(context.Background(), requestKeys, nil)
	require.NoError(t, err)
	for _, key := range requestKeys {
		require.Contains(t, hits[key], kvblock.PodEntry{PodIdentifier: pod, DeviceTier: defaultEventSourceDeviceTier})
	}
	return requestKeys
}

func TestMisalignedLargeEngineBlocksRestoreAllCanonicalMatches(t *testing.T) {
	pool, idx, tp := newTestPool(t, 64)
	tokens := makeTokens(misalignedEngineBlockSize * 4)
	storeMisalignedBlocks(t, pool, "pod-a", tokens, 0, 4, false)

	requestKeys := assertMisalignedPrefix(t, idx, tp, tokens, "pod-a")
	stats := idx.(*kvblock.InMemoryIndex).Stats()
	require.Equal(t, 33, stats.ResidentKeys)
	require.Equal(t, 4, stats.EngineMappings)

	engineKeys := misalignedEngineKeys()
	namespaced := make([]kvblock.BlockHash, len(engineKeys))
	for i, key := range engineKeys {
		namespaced[i] = ModelEngineKey(anchorTestModel, key)
	}
	groups, err := idx.GetRequestKeys(context.Background(), namespaced)
	require.NoError(t, err)
	wantRanges := [][]kvblock.BlockHash{
		requestKeys[:8], requestKeys[8:16], requestKeys[16:24], requestKeys[24:],
	}
	require.Len(t, groups, 4)
	for i := range groups {
		assert.Equal(t, wantRanges[i], groups[i], "engine key range %d", i)
	}
}

func TestMisalignedLargeEngineBlocksOneEventHasSameRanges(t *testing.T) {
	pool, idx, tp := newTestPool(t, 64)
	tokens := makeTokens(misalignedEngineBlockSize * 4)
	storeMisalignedBlocks(t, pool, "pod-a", tokens, 0, 4, true)

	requestKeys := assertMisalignedPrefix(t, idx, tp, tokens, "pod-a")
	stats := idx.(*kvblock.InMemoryIndex).Stats()
	require.Equal(t, 33, stats.ResidentKeys)
	require.Equal(t, 4, stats.EngineMappings)

	namespaced := make([]kvblock.BlockHash, 4)
	for i, key := range misalignedEngineKeys() {
		namespaced[i] = ModelEngineKey(anchorTestModel, key)
	}
	groups, err := idx.GetRequestKeys(context.Background(), namespaced)
	require.NoError(t, err)
	wantRanges := [][]kvblock.BlockHash{
		requestKeys[:8], requestKeys[8:16], requestKeys[16:24], requestKeys[24:],
	}
	for i := range groups {
		assert.Equal(t, wantRanges[i], groups[i], "engine key range %d", i)
	}
}

func TestMisalignedDifferentEventShapesPreserveOtherPodAfterRemoval(t *testing.T) {
	pool, idx, tp := newTestPool(t, 64)
	tokens := makeTokens(misalignedEngineBlockSize * 4)
	storeMisalignedBlocks(t, pool, "pod-a", tokens, 0, 4, true)
	storeMisalignedBlocks(t, pool, "pod-b", tokens, 0, 4, false)

	requestKeys := assertMisalignedPrefix(t, idx, tp, tokens, "pod-a")
	assertMisalignedPrefix(t, idx, tp, tokens, "pod-b")
	pool.processEventBatch(logging.NewTestLoggerIntoContext(context.Background()),
		&EventBatch{Events: []GenericEvent{&BlockRemovedEvent{BlockHashes: misalignedEngineKeys()}}},
		"pod-a", anchorTestModel)

	hits, err := idx.Lookup(context.Background(), requestKeys, nil)
	require.NoError(t, err)
	podBHits := 0
	for _, key := range requestKeys {
		var hasA, hasB bool
		for _, entry := range hits[key] {
			hasA = hasA || entry.PodIdentifier == "pod-a"
			hasB = hasB || entry.PodIdentifier == "pod-b"
		}
		assert.False(t, hasA, "removed pod A still has request key %s", key)
		if hasB {
			podBHits++
		}
	}
	assert.Equal(t, 33, podBHits)
	assert.False(t, pool.anchors.hasPod("pod-a"))
	assert.True(t, pool.anchors.hasPod("pod-b"))
	stats := idx.(*kvblock.InMemoryIndex).Stats()
	assert.Equal(t, 33, stats.ResidentKeys)
}

func TestMisalignedParentRemovalEvictsDependentRequestKey(t *testing.T) {
	pool, idx, tp := newTestPool(t, 64)
	tokens := makeTokens(misalignedEngineBlockSize * 2)
	storeMisalignedBlocks(t, pool, "pod-a", tokens, 0, 1, false)
	storeMisalignedBlocks(t, pool, "pod-a", tokens, 1, 2, false)
	storeMisalignedBlocks(t, pool, "pod-b", tokens, 0, 2, true)

	requestKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, anchorTestModel, nil)
	require.NoError(t, err)
	require.Len(t, requestKeys, 16)
	pool.processEventBatch(logging.NewTestLoggerIntoContext(context.Background()),
		&EventBatch{Events: []GenericEvent{&BlockRemovedEvent{
			BlockHashes: []uint64{misalignedEngineHashBase},
		}}}, "pod-a", anchorTestModel)

	for i, key := range requestKeys {
		hits, err := idx.Lookup(context.Background(), []kvblock.BlockHash{key}, nil)
		require.NoError(t, err)
		var hasA, hasB bool
		for _, entry := range hits[key] {
			hasA = hasA || entry.PodIdentifier == "pod-a"
			hasB = hasB || entry.PodIdentifier == "pod-b"
		}
		assert.True(t, hasB, "pod B lost request key %d", i)
		if i <= 8 {
			assert.False(t, hasA, "dependent or parent request key %d remained for pod A", i)
		} else {
			assert.True(t, hasA, "unrelated request key %d was evicted for pod A", i)
		}
	}
	assert.Empty(t, pool.anchors.pods["pod-a"].dependents)
}

func TestMisalignedParentResolutionIsSafe(t *testing.T) {
	t.Run("missing interior anchor is skipped", func(t *testing.T) {
		first, idx, tp := newTestPool(t, 64)
		tokens := makeTokens(misalignedEngineBlockSize * 2)
		storeMisalignedBlocks(t, first, "pod-a", tokens, 0, 1, false)

		restarted, err := NewPool(DefaultConfig(), idx, tp, nil)
		require.NoError(t, err)
		skipped := metrics.KVEventStoresSkipped.WithLabelValues(
			cacheKindLabel(""), reasonUnresolvedMisalignedParent)
		before := counterValue(t, skipped)
		storeMisalignedBlocks(t, restarted, "pod-a", tokens, 1, 2, false)
		assert.Equal(t, 1.0, counterValue(t, skipped)-before)

		child := ModelEngineKey(anchorTestModel, misalignedEngineHashBase+1)
		groups, err := idx.GetRequestKeys(context.Background(), []kvblock.BlockHash{child})
		require.NoError(t, err)
		assert.Empty(t, groups[0])
	})

	t.Run("missing boundary anchor resumes from index", func(t *testing.T) {
		first, idx, tp := newTestPool(t, 64)
		tokens := makeTokens(misalignedEngineBlockSize * 5)
		storeMisalignedBlocks(t, first, "pod-a", tokens, 0, 4, true)

		restarted, err := NewPool(DefaultConfig(), idx, tp, nil)
		require.NoError(t, err)
		lastHash := misalignedEngineHashBase + 3
		restarted.processEventBatch(logging.NewTestLoggerIntoContext(context.Background()),
			&EventBatch{Events: []GenericEvent{&BlockStoredEvent{
				BlockHashes: []uint64{misalignedEngineHashBase + 4},
				Tokens:      tokens[4*misalignedEngineBlockSize:],
				ParentHash:  lastHash,
				BlockSize:   misalignedEngineBlockSize,
			}}}, "pod-a", anchorTestModel)

		requestKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, anchorTestModel, nil)
		require.NoError(t, err)
		require.Len(t, requestKeys, 41)
		hits, err := idx.Lookup(context.Background(), requestKeys, nil)
		require.NoError(t, err)
		for _, key := range requestKeys {
			require.True(t, slices.ContainsFunc(hits[key], func(entry kvblock.PodEntry) bool {
				return entry.PodIdentifier == "pod-a"
			}), "request key %s", key)
		}
	})

	t.Run("parent block size mismatch is skipped", func(t *testing.T) {
		pool, idx, _ := newTestPool(t, 64)
		tokens := makeTokens(misalignedEngineBlockSize + 520)
		storeMisalignedBlocks(t, pool, "pod-a", tokens, 0, 1, false)

		skipped := metrics.KVEventStoresSkipped.WithLabelValues(
			cacheKindLabel(""), reasonUnresolvedMisalignedParent)
		before := counterValue(t, skipped)
		pool.processEventBatch(logging.NewTestLoggerIntoContext(context.Background()),
			&EventBatch{Events: []GenericEvent{&BlockStoredEvent{
				BlockHashes: []uint64{misalignedEngineHashBase + 10},
				Tokens:      tokens[misalignedEngineBlockSize:],
				ParentHash:  misalignedEngineHashBase,
				BlockSize:   520,
			}}}, "pod-a", anchorTestModel)
		assert.Equal(t, 1.0, counterValue(t, skipped)-before)

		child := ModelEngineKey(anchorTestModel, misalignedEngineHashBase+10)
		groups, err := idx.GetRequestKeys(context.Background(), []kvblock.BlockHash{child})
		require.NoError(t, err)
		assert.Empty(t, groups[0])
	})
}

func TestMisalignedLargeEngineBlocksCanonical16Control(t *testing.T) {
	pool, idx, tp := newTestPool(t, 16)
	tokens := makeTokens(misalignedEngineBlockSize * 4)
	storeMisalignedBlocks(t, pool, "pod-a", tokens, 0, 4, false)

	requestKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, anchorTestModel, nil)
	require.NoError(t, err)
	require.Len(t, requestKeys, 132)
	hits, err := idx.Lookup(context.Background(), requestKeys, nil)
	require.NoError(t, err)
	for _, key := range requestKeys {
		require.True(t, slices.ContainsFunc(hits[key], func(entry kvblock.PodEntry) bool {
			return entry.PodIdentifier == "pod-a"
		}), "request key %s", key)
	}
}

func TestMisalignedChildResumesFromEarlierBlockInEvent(t *testing.T) {
	pool, idx, tp := newTestPool(t, 64)
	tokens := makeTokens(misalignedEngineBlockSize * 3)
	storeMisalignedBlocks(t, pool, "pod-a", tokens, 0, 2, true)
	storeMisalignedBlocks(t, pool, "pod-a", tokens, 2, 3, false)

	requestKeys := assertMisalignedPrefix(t, idx, tp, tokens, "pod-a")
	require.Len(t, requestKeys, 24)
	stats := idx.(*kvblock.InMemoryIndex).Stats()
	assert.Equal(t, 24, stats.ResidentKeys)
	assert.Equal(t, 3, stats.EngineMappings)
}

func TestSubCanonicalStores_MultiTurnChain(t *testing.T) {
	tests := []struct {
		name      string
		canonical int
		pageSize  int
		bounds    []int // node boundaries, in tokens
		want      int   // canonical blocks indexed
	}{
		{name: "page 1 under canonical 16", canonical: 16, pageSize: 1, bounds: []int{0, 100, 180, 300}, want: 18},
		{name: "page 1 under canonical 64", canonical: 64, pageSize: 1, bounds: []int{0, 100, 180, 300}, want: 4},
		{name: "page 16 under canonical 64", canonical: 64, pageSize: 16, bounds: []int{0, 96, 176, 288}, want: 4},
		{name: "nodes shorter than a canonical block", canonical: 16, pageSize: 1, bounds: []int{0, 5, 10, 15, 20, 25, 30, 35, 40}, want: 2},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			pool, idx, tp := newTestPool(t, tt.canonical)
			conversation := makeTokens(tt.bounds[len(tt.bounds)-1])
			for i := 0; i+1 < len(tt.bounds); i++ {
				processStores(t, pool, radixNodeStore(conversation, tt.bounds[i], tt.bounds[i+1], tt.pageSize, trunkHashBase))
			}
			indexed, total := indexedPrefixBlocks(t, idx, tp, conversation, nil)
			assert.Equal(t, tt.want, total)
			assert.Equal(t, tt.want, indexed)
		})
	}
}

// A request that shares a prefix ending mid canonical block splits the radix
// node there. The new branch chains from the shared tokens of that block.
func TestSubCanonicalStores_BranchAtMidBlock(t *testing.T) {
	const canonical = 16
	pool, idx, tp := newTestPool(t, canonical)
	first := makeTokens(120)
	second := makeTokens(120)
	for i := 50; i < len(second); i++ {
		second[i] += 10000
	}
	processStores(t, pool,
		radixNodeStore(first, 0, 120, 1, trunkHashBase),
		radixNodeStore(second, 50, 120, 1, 5000),
	)

	for name, tokens := range map[string][]uint32{"first": first, "second": second} {
		indexed, total := indexedPrefixBlocks(t, idx, tp, tokens, nil)
		assert.Equal(t, total, indexed, "%s branch", name)
	}

	secondKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, second, anchorTestModel, nil)
	require.NoError(t, err)
	// The page that ends a canonical block names that block's request key.
	for pos := 63; pos < len(secondKeys)*canonical; pos += canonical {
		requestKey, err := idx.GetRequestKey(context.Background(), ModelEngineKey(anchorTestModel, 5000+uint64(pos))) //#nosec G115 -- test data
		require.NoError(t, err, "page %d", pos)
		assert.Equal(t, secondKeys[pos/canonical], requestKey, "page %d", pos)
	}
}

// A cache salt arrives on the first page of a root store. It taints the first
// canonical block even when a later store completes that block.
func TestSubCanonicalStores_SaltedRootShorterThanBlock(t *testing.T) {
	const canonical = 16
	pool, idx, tp := newTestPool(t, canonical)
	conversation := makeTokens(40)
	root := radixNodeStore(conversation, 0, 10, 1, trunkHashBase)
	root.ExtraKeys = make([][]any, len(root.BlockHashes))
	root.ExtraKeys[0] = []any{"salt-a"}
	processStores(t, pool, root, radixNodeStore(conversation, 10, 40, 1, trunkHashBase))

	salted := []*kvblock.BlockExtraFeatures{{MMHashes: []kvblock.MMHash{{Hash: "salt-a"}}}, nil}
	indexed, total := indexedPrefixBlocks(t, idx, tp, conversation, salted)
	assert.Equal(t, 2, total)
	assert.Equal(t, 2, indexed)

	indexed, _ = indexedPrefixBlocks(t, idx, tp, conversation, nil)
	assert.Zero(t, indexed, "an unsalted request matched a salted chain")
}

func TestSubCanonicalStores_Removal(t *testing.T) {
	const canonical = 16
	conversation := makeTokens(300)
	stores := func() []GenericEvent {
		return []GenericEvent{
			radixNodeStore(conversation, 0, 100, 1, trunkHashBase),
			radixNodeStore(conversation, 100, 180, 1, trunkHashBase),
			radixNodeStore(conversation, 180, 300, 1, trunkHashBase),
		}
	}

	t.Run("removing a leaf evicts the block it completed", func(t *testing.T) {
		pool, idx, tp := newTestPool(t, canonical)
		processStores(t, pool, stores()...)
		processStores(t, pool, radixNodeRemove(180, 300))
		// The leaf starts at 180; the block holding tokens 176..191 goes with it.
		indexed, _ := indexedPrefixBlocks(t, idx, tp, conversation, nil)
		assert.Equal(t, 11, indexed)

		processStores(t, pool, radixNodeStore(conversation, 180, 300, 1, trunkHashBase))
		indexed, _ = indexedPrefixBlocks(t, idx, tp, conversation, nil)
		assert.Equal(t, 18, indexed, "a re-stored leaf chains from its parent again")
	})

	t.Run("a duplicate store needs a matching number of removes", func(t *testing.T) {
		pool, idx, tp := newTestPool(t, canonical)
		processStores(t, pool, stores()...)
		processStores(t, pool, radixNodeStore(conversation, 180, 300, 1, trunkHashBase))
		processStores(t, pool, radixNodeRemove(180, 300))
		indexed, _ := indexedPrefixBlocks(t, idx, tp, conversation, nil)
		assert.Equal(t, 18, indexed)
		processStores(t, pool, radixNodeRemove(180, 300))
		indexed, _ = indexedPrefixBlocks(t, idx, tp, conversation, nil)
		assert.Equal(t, 11, indexed)
	})

	t.Run("a child of a removed page is skipped", func(t *testing.T) {
		pool, idx, tp := newTestPool(t, canonical)
		skipped := metrics.KVEventStoresSkipped.WithLabelValues(cacheKindLabel(""), "unresolved_sub_canonical_parent")
		before := counterValue(t, skipped)
		processStores(t, pool, stores()[0], radixNodeRemove(0, 100), stores()[1])
		assert.Equal(t, 1.0, counterValue(t, skipped)-before)
		indexed, _ := indexedPrefixBlocks(t, idx, tp, conversation, nil)
		assert.Zero(t, indexed)
	})

	t.Run("a cleared pod forgets its chains", func(t *testing.T) {
		pool, idx, tp := newTestPool(t, canonical)
		skipped := metrics.KVEventStoresSkipped.WithLabelValues(cacheKindLabel(""), "unresolved_sub_canonical_parent")
		before := counterValue(t, skipped)
		processStores(t, pool, stores()[0], &AllBlocksClearedEvent{}, stores()[1])
		assert.Equal(t, 1.0, counterValue(t, skipped)-before)
		indexed, _ := indexedPrefixBlocks(t, idx, tp, conversation, nil)
		assert.Zero(t, indexed)
	})
}

// Extra features on engine blocks that end up in a residual taint the canonical
// block a later store completes, alongside that store's own features.
func TestSubCanonicalStores_FeaturesAcrossStores(t *testing.T) {
	const canonical = 16
	pool, idx, tp := newTestPool(t, canonical)
	conversation := makeTokens(40)
	root := radixNodeStore(conversation, 0, 20, 1, trunkHashBase)
	root.ExtraKeys = make([][]any, len(root.BlockHashes))
	root.ExtraKeys[18] = []any{"image-1"}
	child := radixNodeStore(conversation, 20, 40, 1, trunkHashBase)
	child.ExtraKeys = make([][]any, len(child.BlockHashes))
	child.ExtraKeys[5] = []any{"image-2"}
	processStores(t, pool, root, child)

	features := []*kvblock.BlockExtraFeatures{nil, {MMHashes: []kvblock.MMHash{{Hash: "image-1"}, {Hash: "image-2"}}}}
	indexed, total := indexedPrefixBlocks(t, idx, tp, conversation, features)
	assert.Equal(t, 2, total)
	assert.Equal(t, 2, indexed)
}

// An engine may remove a block before the blocks that follow it on the chain.
// The canonical block a later store completed over that block goes with it.
func TestSubCanonicalStores_AncestorRemovedFirst(t *testing.T) {
	const canonical = 16
	pool, idx, tp := newTestPool(t, canonical)
	first := makeTokens(180)
	second := makeTokens(180)
	for i := 100; i < len(second); i++ {
		second[i] += 10000
	}
	processStores(t, pool,
		radixNodeStore(first, 0, 100, 1, trunkHashBase),
		radixNodeStore(first, 100, 180, 1, trunkHashBase),
		radixNodeStore(second, 100, 180, 1, 5000),
	)
	for name, tokens := range map[string][]uint32{"first": first, "second": second} {
		indexed, total := indexedPrefixBlocks(t, idx, tp, tokens, nil)
		require.Equal(t, total, indexed, "%s branch", name)
	}

	// Token 98 sits in the block holding tokens 96..111 of both branches.
	processStores(t, pool, radixNodeRemove(98, 99))
	for name, tokens := range map[string][]uint32{"first": first, "second": second} {
		indexed, _ := indexedPrefixBlocks(t, idx, tp, tokens, nil)
		assert.Equal(t, 6, indexed, "%s branch", name)
	}
}

// Removing a store drops what it registered on the blocks it chained from.
func TestSubCanonicalStores_RemovedChildLeavesNoDependents(t *testing.T) {
	pool, _, _ := newTestPool(t, 16)
	conversation := makeTokens(180)
	processStores(t, pool,
		radixNodeStore(conversation, 0, 100, 1, trunkHashBase),
		radixNodeStore(conversation, 100, 180, 1, trunkHashBase),
	)
	// The child completes the block holding tokens 96..111 over tokens 96..99.
	require.Len(t, pool.anchors.pods["pod-a"].dependents, 4)

	processStores(t, pool, radixNodeRemove(100, 180))
	assert.Empty(t, pool.anchors.pods["pod-a"].dependents)
}

// A block removed from one device tier and still held on another keeps its
// anchor, so a later store can chain from it.
func TestSubCanonicalStores_BlockHeldOnAnotherTier(t *testing.T) {
	const canonical = 16
	pool, idx, tp := newTestPool(t, canonical)
	conversation := makeTokens(300)
	offloaded := radixNodeStore(conversation, 100, 180, 1, trunkHashBase)
	offloaded.DeviceTier = "CPU_PINNED"
	processStores(t, pool,
		radixNodeStore(conversation, 0, 100, 1, trunkHashBase),
		radixNodeStore(conversation, 100, 180, 1, trunkHashBase),
		offloaded,
		radixNodeRemove(100, 180),
		radixNodeStore(conversation, 180, 300, 1, trunkHashBase),
	)
	indexed, total := indexedPrefixBlocks(t, idx, tp, conversation, nil)
	assert.Equal(t, total, indexed)
}

// A device-tier update announces blocks without tokens. It holds their anchors
// the same way a store with tokens does.
func TestSubCanonicalStores_BlockHeldByDeviceTierUpdate(t *testing.T) {
	pool, idx, tp := newTestPool(t, 16)
	conversation := makeTokens(180)
	root := radixNodeStore(conversation, 0, 100, 1, trunkHashBase)
	offloaded := &BlockStoredEvent{BlockHashes: root.BlockHashes, BlockSize: 1, DeviceTier: "CPU"}
	offloadRemoved := radixNodeRemove(0, 100)
	offloadRemoved.DeviceTier = "CPU"
	processStores(t, pool,
		root,
		offloaded,
		offloadRemoved,
		radixNodeStore(conversation, 100, 180, 1, trunkHashBase),
	)
	indexed, total := indexedPrefixBlocks(t, idx, tp, conversation, nil)
	assert.Equal(t, total, indexed)
}

// A device-tier update that precedes the store anchoring its blocks, as on a
// pool that starts on an index another pool filled, releases no anchor when its
// tier removes the blocks: the tier that anchored them still holds them.
func TestSubCanonicalStores_DeviceTierUpdateBeforeTheAnchor(t *testing.T) {
	first, idx, tp := newTestPool(t, 16)
	conversation := makeTokens(180)
	root := radixNodeStore(conversation, 0, 100, 1, trunkHashBase)
	processStores(t, first, root)

	restarted, err := NewPool(DefaultConfig(), idx, tp, nil)
	require.NoError(t, err)
	offloadRemoved := radixNodeRemove(0, 100)
	offloadRemoved.DeviceTier = "CPU"
	processStores(t, restarted,
		&BlockStoredEvent{BlockHashes: root.BlockHashes, BlockSize: 1, DeviceTier: "CPU"},
		root,
		offloadRemoved,
		radixNodeStore(conversation, 100, 180, 1, trunkHashBase),
	)
	indexed, total := indexedPrefixBlocks(t, idx, tp, conversation, nil)
	assert.Equal(t, total, indexed)
}

// The lock-free pod count follows the pods that hold anchors, so hasPod and
// hasAny answer for a pod whatever the other pods do.
func TestPartialBlockAnchors_PodCountFollowsThePods(t *testing.T) {
	anchors := newPartialBlockAnchors()
	key := namespacedEngineKey(1, 7)
	assert.False(t, anchors.hasPod("pod-a"))
	assert.False(t, anchors.hasAny("pod-a", []kvblock.BlockHash{key}))

	node := &anchorNode{tokens: []uint32{1}, blockSize: 1, pageHashes: []uint64{7}}
	anchors.record("pod-a", 1, []kvblock.BlockHash{key}, node, 16)
	anchors.record("pod-a", 1, []kvblock.BlockHash{key}, node, 16)
	anchors.record("pod-b", 1, []kvblock.BlockHash{key}, node, 16)
	assert.True(t, anchors.hasPod("pod-a"))
	assert.True(t, anchors.hasAny("pod-a", []kvblock.BlockHash{8, key}))
	assert.False(t, anchors.hasAny("pod-a", []kvblock.BlockHash{8}))
	assert.EqualValues(t, 2, anchors.podCount.Load())

	anchors.clear("pod-a")
	anchors.clear("pod-a")
	assert.False(t, anchors.hasPod("pod-a"))
	assert.True(t, anchors.hasPod("pod-b"))
	assert.EqualValues(t, 1, anchors.podCount.Load())

	anchors.remove("pod-b", 1, []uint64{7}, nil)
	assert.False(t, anchors.hasPod("pod-b"))
	assert.Zero(t, anchors.podCount.Load())
}

// A token-less device-tier update holds the anchors of its blocks even when
// none of them names a request key, such as the trailing pages of a node.
func TestSubCanonicalStores_UnresolvedDeviceTierUpdateHoldsAnchor(t *testing.T) {
	pool, idx, tp := newTestPool(t, 16)
	conversation := makeTokens(180)
	root := radixNodeStore(conversation, 0, 100, 1, trunkHashBase)
	trailing := root.BlockHashes[96:]
	child := radixNodeStore(conversation, 100, 180, 1, trunkHashBase)
	child.DeviceTier = "CPU"
	processStores(t, pool,
		root,
		&BlockStoredEvent{BlockHashes: trailing, BlockSize: 1, DeviceTier: "CPU"},
		&BlockRemovedEvent{BlockHashes: trailing},
		child,
	)
	indexed, total := indexedPrefixBlocks(t, idx, tp, conversation, nil)
	assert.Equal(t, total, indexed)
}

// A pool that starts on an index another pool filled has no anchors. A child
// of a page that ends a canonical block resumes from that block's request key.
func TestSubCanonicalStores_ParentResolvedFromIndex(t *testing.T) {
	first, idx, tp := newTestPool(t, 16)
	conversation := makeTokens(100)
	processStores(t, first, radixNodeStore(conversation, 0, 48, 1, trunkHashBase))

	restarted, err := NewPool(DefaultConfig(), idx, tp, nil)
	require.NoError(t, err)
	processStores(t, restarted,
		radixNodeStore(conversation, 48, 90, 1, trunkHashBase),
		radixNodeStore(conversation, 90, 100, 1, trunkHashBase),
	)
	indexed, total := indexedPrefixBlocks(t, idx, tp, conversation, nil)
	assert.Equal(t, 6, total)
	assert.Equal(t, total, indexed)
}

// A pool that starts on an index another pool filled has no anchor for a page
// that ends inside a canonical block, and the index maps no request key to it.
// A child of that page is skipped and the blocks already indexed stay.
func TestSubCanonicalStores_InteriorParentAfterRestart(t *testing.T) {
	first, idx, tp := newTestPool(t, 16)
	conversation := makeTokens(100)
	processStores(t, first, radixNodeStore(conversation, 0, 40, 1, trunkHashBase))

	restarted, err := NewPool(DefaultConfig(), idx, tp, nil)
	require.NoError(t, err)
	skipped := metrics.KVEventStoresSkipped.WithLabelValues(cacheKindLabel(""), "unresolved_sub_canonical_parent")
	before := counterValue(t, skipped)
	child := radixNodeStore(conversation, 40, 100, 1, trunkHashBase)
	processStores(t, restarted, child)

	assert.Equal(t, 1.0, counterValue(t, skipped)-before)
	_, found := restarted.anchors.lookup("pod-a", ModelEngineKey(anchorTestModel, child.BlockHashes[0]))
	assert.False(t, found, "a skipped store leaves no anchor")
	indexed, total := indexedPrefixBlocks(t, idx, tp, conversation, nil)
	assert.Equal(t, 6, total)
	assert.Equal(t, 2, indexed)
}

// A remove on a device tier that never announced the block releases nothing.
func TestSubCanonicalStores_RemoveWithoutStoreKeepsAnchor(t *testing.T) {
	pool, idx, tp := newTestPool(t, 16)
	conversation := makeTokens(180)
	unmatched := radixNodeRemove(0, 100)
	unmatched.DeviceTier = "CPU"
	processStores(t, pool,
		radixNodeStore(conversation, 0, 100, 1, trunkHashBase),
		unmatched,
		radixNodeStore(conversation, 100, 180, 1, trunkHashBase),
	)
	indexed, total := indexedPrefixBlocks(t, idx, tp, conversation, nil)
	assert.Equal(t, total, indexed)
}

// An engine that stores one block per event while it decodes, with blocks
// smaller than the canonical block, completes a canonical block every few
// events. Each store chains from the block before it, which ends mid canonical
// block for all but the last of them.
func TestSubCanonicalStores_OneBlockPerStore(t *testing.T) {
	const (
		canonical = 64
		blockSize = 16
		prompt    = 80
	)
	pool, idx, tp := newTestPool(t, canonical)
	conversation := makeTokens(256)
	processStores(t, pool, radixNodeStore(conversation, 0, prompt, blockSize, trunkHashBase))
	for end := prompt + blockSize; end <= len(conversation); end += blockSize {
		processStores(t, pool, radixNodeStore(conversation, end-blockSize, end, blockSize, trunkHashBase))
		indexed, _ := indexedPrefixBlocks(t, idx, tp, conversation[:end], nil)
		assert.Equal(t, end/canonical, indexed, "after %d tokens", end)
	}
}

func TestSubCanonicalStores_GroupTagged(t *testing.T) {
	tests := []struct {
		name  string
		group int
		ends  []int
	}{
		{name: "one_page_per_store", ends: []int{16, 32, 48, 64}},
		{name: "short_root_and_tail", group: 2, ends: []int{48, 64}},
		{name: "short_root_and_full_child", group: 5, ends: []int{16, 80}},
		{name: "decode_after_prefill", group: 2, ends: []int{80, 96, 112, 128}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			pool, idx, tp := newTestPool(t, 64)
			tokens := makeTokens(tt.ends[len(tt.ends)-1])
			start := 0
			for _, end := range tt.ends {
				ev := radixNodeStore(tokens, start, end, 16, trunkHashBase)
				ev.GroupIdx = &tt.group
				ev.KVCacheSpecKind = KVCacheSpecKindFullAttention
				processStores(t, pool, ev)
				indexed, _ := indexedPrefixBlocks(t, idx, tp, tokens, nil)
				require.Equal(t, end/64, indexed, "after %d tokens", end)
				start = end
			}
			keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, anchorTestModel, nil)
			require.NoError(t, err)
			result, err := idx.Lookup(t.Context(), keys, nil)
			require.NoError(t, err)
			for _, key := range keys {
				require.Len(t, result[key], 1)
				assert.True(t, result[key][0].HasGroup)
				assert.Equal(t, kvblock.GroupID(tt.group), result[key][0].GroupIdx)
			}
			processStores(t, pool, &BlockRemovedEvent{GroupIdx: &tt.group, BlockHashes: []uint64{trunkHashBase}})
			indexed, _ := indexedPrefixBlocks(t, idx, tp, tokens, nil)
			assert.Zero(t, indexed)
		})
	}
}

// The anchor is shared across groups. Only the group holding all four pages
// can publish a complete block, even if both groups still hold the parent.
func TestSubCanonicalStores_GroupRemovalBeforeCompletion(t *testing.T) {
	pool, idx, tp := newTestPool(t, 64)
	tokens := makeTokens(64)
	first, second := 0, 1
	for _, group := range []*int{&first, &second} {
		root := radixNodeStore(tokens, 0, 48, 16, trunkHashBase)
		root.GroupIdx, root.KVCacheSpecKind = group, KVCacheSpecKindFullAttention
		processStores(t, pool, root)
	}
	processStores(t, pool, &BlockRemovedEvent{GroupIdx: &first, BlockHashes: []uint64{trunkHashBase}})
	for _, group := range []*int{&first, &second} {
		child := radixNodeStore(tokens, 48, 64, 16, trunkHashBase)
		child.GroupIdx = group
		processStores(t, pool, child)
	}
	keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, anchorTestModel, nil)
	require.NoError(t, err)
	result, err := idx.Lookup(t.Context(), keys, nil)
	require.NoError(t, err)
	require.Len(t, result[keys[0]], 1)
	assert.Equal(t, kvblock.GroupID(second), result[keys[0]][0].GroupIdx)
}

func TestSubCanonicalStores_GroupMetadata(t *testing.T) {
	pool, idx, tp := newTestPool(t, 64)
	recording := &recordingIndex{Index: idx}
	pool.index = recording
	group := 2
	tokens := makeTokens(64)
	root := radixNodeStore(tokens, 0, 48, 16, trunkHashBase)
	root.GroupIdx, root.KVCacheSpecKind = &group, KVCacheSpecKindMlaAttention
	processStores(t, pool, root)
	meta, ok := pool.GroupCatalog().Get("pod-a", kvblock.GroupID(group))
	require.True(t, ok)
	assert.Zero(t, meta.BlockSize)

	unrelated := radixNodeStore(tokens, 48, 64, 16, 9000)
	unrelated.GroupIdx, unrelated.ParentHash = &group, 9999
	processStores(t, pool, unrelated)
	assert.Zero(t, recording.getRequestKeyCalls)

	// An unresolved store with an inferred kind cannot establish the page size.
	missing := radixNodeStore(makeTokens(128), 64, 128, 32, 9100)
	missing.GroupIdx, missing.ParentHash = &group, 9999
	processStores(t, pool, missing)
	meta, ok = pool.GroupCatalog().Get("pod-a", kvblock.GroupID(group))
	require.True(t, ok)
	assert.Zero(t, meta.BlockSize)

	child := radixNodeStore(tokens, 48, 64, 16, trunkHashBase)
	child.GroupIdx = &group
	processStores(t, pool, child)
	assert.Empty(t, child.KVCacheSpecKind)
	meta, ok = pool.GroupCatalog().Get("pod-a", kvblock.GroupID(group))
	require.True(t, ok)
	assert.Equal(t, 16, meta.BlockSize)

	conflict := radixNodeStore(tokens, 0, 4, 4, 9000)
	conflict.GroupIdx = &group
	processStores(t, pool, conflict)
	_, anchored := pool.anchors.lookup("pod-a", ModelEngineKey(anchorTestModel, 9000))
	assert.False(t, anchored)

	cpu := *child
	cpu.DeviceTier = "CPU"
	processStores(t, pool, &cpu)
	keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, anchorTestModel, nil)
	require.NoError(t, err)
	assert.Equal(t, map[string]bool{defaultEventSourceDeviceTier: true}, entryTiers(t, idx, keys[0]))
}

func TestSubCanonicalStores_RemovedGroupRoot(t *testing.T) {
	pool, _, _ := newTestPool(t, 64)
	group := 2
	root := radixNodeStore(makeTokens(16), 0, 16, 16, trunkHashBase)
	root.GroupIdx, root.KVCacheSpecKind = &group, KVCacheSpecKindFullAttention
	processStores(t, pool, root, &BlockRemovedEvent{BlockHashes: root.BlockHashes, GroupIdx: &group})
	_, found := pool.anchors.lookup("pod-a", ModelEngineKey(anchorTestModel, trunkHashBase))
	assert.False(t, found)

	full := radixNodeStore(makeTokens(64), 0, 64, 64, 9200)
	full.GroupIdx = &group
	processStores(t, pool, full)
	meta, ok := pool.GroupCatalog().Get("pod-a", kvblock.GroupID(group))
	require.True(t, ok)
	assert.Equal(t, 64, meta.BlockSize)
}

// After a restart only the index can supply a parent at a block boundary.
func TestSubCanonicalStores_ConfirmedGroupParentFromIndex(t *testing.T) {
	pool, idx, tp := newTestPool(t, 64)
	tokens := makeTokens(128)
	group := 0
	root := radixNodeStore(tokens, 0, 64, 16, trunkHashBase)
	root.GroupIdx, root.KVCacheSpecKind = &group, KVCacheSpecKindFullAttention
	processStores(t, pool, root)
	meta, found := pool.GroupCatalog().Get("pod-a", kvblock.GroupID(group))
	require.True(t, found)

	recording := &recordingIndex{Index: idx}
	restarted := NewIndexConsumer(recording, tp)
	restarted.GroupCatalog().Learn("pod-a", kvblock.GroupID(group), meta)
	child := radixNodeStore(tokens, 64, 80, 16, trunkHashBase)
	tail := radixNodeStore(tokens, 80, 128, 16, trunkHashBase)
	child.GroupIdx, tail.GroupIdx = &group, &group
	processStores(t, restarted, child, tail)
	assert.Equal(t, 1, recording.getRequestKeyCalls)
	indexed, _ := indexedPrefixBlocks(t, idx, tp, tokens, nil)
	assert.Equal(t, 2, indexed)
}

func TestSubCanonicalStores_RejectedGroupRoot(t *testing.T) {
	pool, _, _ := newTestPool(t, 64)
	group, adapter := 2, 3
	root := radixNodeStore(makeTokens(16), 0, 16, 16, trunkHashBase)
	root.GroupIdx, root.KVCacheSpecKind = &group, KVCacheSpecKindFullAttention
	root.LoraID = &adapter
	processStores(t, pool, root)
	_, found := pool.GroupCatalog().Get("pod-a", kvblock.GroupID(group))
	assert.False(t, found)
}

// A block held on two device tiers is removed from each in turn. The canonical
// block a later store completed over it leaves the tier that held it.
func TestSubCanonicalStores_AncestorRemovedPerTier(t *testing.T) {
	pool, idx, tp := newTestPool(t, 16)
	conversation := makeTokens(180)
	offloaded := radixNodeStore(conversation, 0, 100, 1, trunkHashBase)
	offloaded.DeviceTier = "CPU"
	processStores(t, pool,
		radixNodeStore(conversation, 0, 100, 1, trunkHashBase),
		offloaded,
		radixNodeStore(conversation, 100, 180, 1, trunkHashBase),
	)
	indexed, total := indexedPrefixBlocks(t, idx, tp, conversation, nil)
	require.Equal(t, total, indexed)

	// Token 98 sits in the block holding tokens 96..111, indexed on GPU only.
	offloadRemoved := radixNodeRemove(98, 99)
	offloadRemoved.DeviceTier = "CPU"
	processStores(t, pool, offloadRemoved)
	indexed, _ = indexedPrefixBlocks(t, idx, tp, conversation, nil)
	assert.Equal(t, total, indexed)

	processStores(t, pool, radixNodeRemove(98, 99))
	indexed, _ = indexedPrefixBlocks(t, idx, tp, conversation, nil)
	assert.Equal(t, 6, indexed)
}

// A block removed and stored again belongs to a later event than its
// neighbors. Removing it still evicts the canonical block completed over it.
func TestSubCanonicalStores_AncestorRemovedAfterRestore(t *testing.T) {
	pool, idx, tp := newTestPool(t, 16)
	conversation := makeTokens(36)
	second := &BlockRemovedEvent{BlockHashes: []uint64{trunkHashBase + 1}}
	processStores(t, pool,
		radixNodeStore(conversation, 0, 12, 4, trunkHashBase),
		second,
		radixNodeStore(conversation, 4, 12, 4, trunkHashBase),
		radixNodeStore(conversation, 12, 36, 4, trunkHashBase),
	)
	indexed, total := indexedPrefixBlocks(t, idx, tp, conversation, nil)
	require.Equal(t, 2, total)
	require.Equal(t, total, indexed)

	processStores(t, pool, second)
	indexed, _ = indexedPrefixBlocks(t, idx, tp, conversation, nil)
	assert.Zero(t, indexed)
}

// A store chains only from a block of its own block size.
func TestSubCanonicalStores_ParentOfAnotherBlockSize(t *testing.T) {
	pool, idx, tp := newTestPool(t, 16)
	conversation := makeTokens(40)
	skipped := metrics.KVEventStoresSkipped.WithLabelValues(cacheKindLabel(""), "unresolved_sub_canonical_parent")
	before := counterValue(t, skipped)
	child := radixNodeStore(conversation, 20, 40, 4, 5000)
	child.ParentHash = trunkHashBase + 19
	processStores(t, pool, radixNodeStore(conversation, 0, 20, 1, trunkHashBase), child)
	assert.Equal(t, 1.0, counterValue(t, skipped)-before)
	indexed, _ := indexedPrefixBlocks(t, idx, tp, conversation, nil)
	assert.Equal(t, 1, indexed)
}

// A subscriber reset clears the pod's anchors with its index entries.
func TestSubCanonicalStores_SubscriberReset(t *testing.T) {
	pool, _, _ := newTestPool(t, 16)
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	processStores(t, pool, radixNodeStore(makeTokens(100), 0, 100, 1, trunkHashBase))
	_, found := pool.anchors.lookup("pod-a", ModelEngineKey(anchorTestModel, trunkHashBase+99))
	require.True(t, found)

	pool.processRawMessage(ctx, &RawMessage{SourceEndpoint: "pod-a", reset: true})
	_, found = pool.anchors.lookup("pod-a", ModelEngineKey(anchorTestModel, trunkHashBase+99))
	assert.False(t, found)
}

// A pod that recomputes from an engine block inside a canonical block keys the
// new blocks from that canonical block's start, so a second pod continuing
// from the canonical boundary keeps its keys.
func TestSubCanonicalStores_RecomputeFromInteriorParent(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tp := newTestPool(t, 64)
	tokens := makeTokens(128)
	store := func(pod string, ev GenericEvent) {
		pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{ev}}, pod, anchorTestModel)
	}
	store("pod-a", &BlockStoredEvent{BlockHashes: makeEngineKeys(4, 100), Tokens: tokens[:64], BlockSize: 16})
	store("pod-b", &BlockStoredEvent{BlockHashes: makeEngineKeys(4, 100), Tokens: tokens[:64], BlockSize: 16})
	store("pod-a", &BlockRemovedEvent{BlockHashes: []uint64{103}})
	store("pod-a", &BlockStoredEvent{BlockHashes: makeEngineKeys(5, 103), Tokens: tokens[48:], ParentHash: 102, BlockSize: 16})
	store("pod-b", &BlockStoredEvent{BlockHashes: makeEngineKeys(4, 104), Tokens: tokens[64:], ParentHash: 103, BlockSize: 16})

	keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, anchorTestModel, nil)
	require.NoError(t, err)
	require.Len(t, keys, 2)
	for i, key := range keys {
		result, err := idx.Lookup(ctx, []kvblock.BlockHash{key}, nil)
		require.NoError(t, err)
		pods := make([]string, 0, len(result[key]))
		for _, entry := range result[key] {
			pods = append(pods, entry.PodIdentifier)
		}
		assert.ElementsMatch(t, []string{"pod-a", "pod-b"}, pods, "canonical block %d", i)
	}
}

// An index consumer chains sub-canonical stores like a subscribing pool, and
// a stream reset drops its anchors.
func TestSubCanonicalStores_IndexConsumer(t *testing.T) {
	const canonical = 16
	_, idx, tp := newTestPool(t, canonical)
	consumer := NewIndexConsumer(idx, tp)
	source := EventSource{Endpoint: "pod-a", ModelName: anchorTestModel}
	conversation := makeTokens(300)
	for _, bounds := range [][2]int{{0, 100}, {100, 180}, {180, 300}} {
		require.NoError(t, consumer.ProcessEvents(t.Context(), source, EventBatch{Events: []GenericEvent{
			radixNodeStore(conversation, bounds[0], bounds[1], 1, trunkHashBase),
		}}))
	}
	indexed, total := indexedPrefixBlocks(t, idx, tp, conversation, nil)
	assert.Equal(t, total, indexed)

	require.NoError(t, consumer.Reset(t.Context(), source))
	_, found := consumer.anchors.lookup("pod-a", ModelEngineKey(anchorTestModel, trunkHashBase+299))
	assert.False(t, found)
}

// chainNode is one stored event of a randomized hash chain: it continues from
// engine block parentBlock of parent, or starts a chain when parent is nil.
type chainNode struct {
	parent      *chainNode
	parentBlock int
	tokens      []uint32
	hashes      []uint64
}

// path returns the tokens and engine hashes from the chain's start to the end
// of n.
func (n *chainNode) path(pageSize int) ([]uint32, []uint64) {
	if n.parent == nil {
		return n.tokens, n.hashes
	}
	tokens, hashes := n.parent.path(pageSize)
	blocks := len(hashes) - len(n.parent.hashes) + n.parentBlock + 1
	return slices.Concat(tokens[:blocks*pageSize], n.tokens), slices.Concat(hashes[:blocks], n.hashes)
}

// Random stores and removes on two device tiers, with duplicate stores,
// partial removes, removes that match no store and stores repeated after a
// remove. A tier holds a canonical block in the index only while the engine
// holds every engine block of it on that tier, and always does when none of
// them was removed from the tier.
func TestSubCanonicalStores_RandomizedTiers(t *testing.T) {
	const canonical = 16
	tiers := []string{"gpu", "cpu"}
	for _, pageSize := range []int{1, 2, 4, 8} {
		t.Run(fmt.Sprintf("page-%d", pageSize), func(t *testing.T) {
			rng := rand.New(rand.NewPCG(uint64(pageSize), 7)) //#nosec G404,G115 -- test data
			for sequence := range 150 {
				pool, idx, tp := newTestPool(t, canonical)
				ctx := context.Background()
				var nodes []*chainNode
				var nextToken uint32
				var nextHash uint64
				var opsLog []string
				held := map[string]map[uint64]int{"gpu": {}, "cpu": {}}
				removed := map[string]map[uint64]bool{"gpu": {}, "cpu": {}}
				heldOn := func(tier string, hashes []uint64) bool {
					return !slices.ContainsFunc(hashes, func(h uint64) bool { return held[tier][h] == 0 })
				}

				for step := range 60 {
					tier := tiers[rng.IntN(len(tiers))]
					var node *chainNode
					if len(nodes) < 8 && (len(nodes) == 0 || rng.IntN(4) == 0) {
						node = &chainNode{}
						if len(nodes) > 0 && rng.IntN(5) > 0 {
							node.parent = nodes[rng.IntN(len(nodes))]
							node.parentBlock = rng.IntN(len(node.parent.hashes))
						}
						for range 1 + rng.IntN(3*canonical/pageSize) {
							nextHash++
							node.hashes = append(node.hashes, nextHash)
							for range pageSize {
								nextToken++
								node.tokens = append(node.tokens, nextToken)
							}
						}
						nodes = append(nodes, node)
					} else {
						node = nodes[rng.IntN(len(nodes))]
					}

					if rng.IntN(2) == 0 {
						// An engine stores a node on a tier that holds the blocks before it.
						_, pathHashes := node.path(pageSize)
						if !heldOn(tier, pathHashes[:len(pathHashes)-len(node.hashes)]) {
							continue
						}
						ev := &BlockStoredEvent{
							BlockHashes: node.hashes, Tokens: node.tokens, BlockSize: pageSize, DeviceTier: tier,
						}
						if node.parent != nil {
							ev.ParentHash = node.parent.hashes[node.parentBlock]
						}
						pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{ev}}, "pod-a", anchorTestModel)
						opsLog = append(opsLog, fmt.Sprintf("store %s node=%d parent=%d hashes=%v", tier, slices.Index(nodes, node), ev.ParentHash, node.hashes))
						for _, h := range node.hashes {
							held[tier][h]++
						}
					} else {
						from := rng.IntN(len(node.hashes))
						hashes := node.hashes[from : from+1+rng.IntN(len(node.hashes)-from)]
						pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
							&BlockRemovedEvent{BlockHashes: hashes, DeviceTier: tier},
						}}, "pod-a", anchorTestModel)
						opsLog = append(opsLog, fmt.Sprintf("remove %s %v", tier, hashes))
						for _, h := range hashes {
							if held[tier][h] > 0 {
								held[tier][h]--
								removed[tier][h] = removed[tier][h] || held[tier][h] == 0
							}
						}
					}

					for nodeIndex, n := range nodes {
						tokens, hashes := n.path(pageSize)
						keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, anchorTestModel, nil)
						require.NoError(t, err)
						for block, key := range keys {
							entries, err := idx.Lookup(ctx, []kvblock.BlockHash{key}, nil)
							require.NoError(t, err)
							engineBlocks := hashes[block*canonical/pageSize : (block+1)*canonical/pageSize]
							for _, tier := range tiers {
								indexed := slices.ContainsFunc(entries[key], func(e kvblock.PodEntry) bool {
									return e.DeviceTier == tier
								})
								wholeBlockHeld := heldOn(tier, engineBlocks)
								neverRemoved := !slices.ContainsFunc(engineBlocks, func(h uint64) bool { return removed[tier][h] })
								if indexed && !wholeBlockHeld {
									t.Fatalf("sequence %d step %d: node %d block %d is indexed on %s without its engine blocks %v\n%s",
										sequence, step, nodeIndex, block, tier, engineBlocks, strings.Join(opsLog, "\n"))
								}
								if !indexed && wholeBlockHeld && neverRemoved {
									t.Fatalf("sequence %d step %d: node %d block %d is held on %s and not indexed (blocks %v)\n%s",
										sequence, step, nodeIndex, block, tier, engineBlocks, strings.Join(opsLog, "\n"))
								}
							}
						}
					}
				}
			}
		})
	}
}
