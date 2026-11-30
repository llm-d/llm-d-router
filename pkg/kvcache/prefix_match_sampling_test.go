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
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

// newSampledMatcher builds a walked matcher over an in-memory index whose
// Add and the matcher's query filter apply the same sampling modulus.
func newSampledMatcher(t *testing.T, modulus int) (*kvcache.Indexer, kvblock.Index) {
	t.Helper()
	idx, err := kvblock.NewInMemoryIndex(&kvblock.InMemoryIndexConfig{
		Size:          1 << 12,
		PodCacheSize:  256,
		SampleModulus: modulus,
	})
	require.NoError(t, err)
	return kvcache.NewSampledIndexerForTest(&mockTokenProcessor{}, idx, kvcache.DefaultKVCacheBackendConfig(), modulus), idx
}

func TestMatchBlockKeysSampled(t *testing.T) {
	podA, podB, podC := "pod-a", "pod-b", "pod-c"
	// Modulus 4 keeps keys whose low two bits are zero. Of the query keys
	// below the index holds and the match probes 4 (position 0), 8 (position
	// 3), and 12 (position 4).
	keys := []kvblock.BlockHash{4, 5, 6, 8, 12}
	entries := map[kvblock.BlockHash][]kvblock.PodEntry{
		4: {{PodIdentifier: podA, DeviceTier: "gpu"}, {PodIdentifier: podB, DeviceTier: "gpu"}, {PodIdentifier: podC, DeviceTier: "gpu"}},
		// 5 and 6 are unsampled: no entry stored, invisible to the match.
		6:  {{PodIdentifier: podA, DeviceTier: "gpu"}},
		8:  {{PodIdentifier: podA, DeviceTier: "gpu"}, {PodIdentifier: podB, DeviceTier: "gpu"}},
		12: {{PodIdentifier: podB, DeviceTier: "gpu"}},
	}

	ctx := logging.NewTestLoggerIntoContext(t.Context())
	walked, idx := newSampledMatcher(t, 4)
	populateIndex(t, idx, entries)

	want := map[string]kvcache.PodMatch{
		// Holds 4 and 8: matched runs to position 3, so 4 blocks. The
		// unsampled key 6 in between adds nothing.
		podA: {WeightedScore: 4.0, MatchedBlocks: 4, ConfirmedBlocks: 4, BlocksByTier: map[string]int{"gpu": 4}},
		// Holds 4, 8, and 12: matched runs to position 4, so 5 blocks.
		podB: {WeightedScore: 5.0, MatchedBlocks: 5, ConfirmedBlocks: 5, BlocksByTier: map[string]int{"gpu": 5}},
		// Holds only 4.
		podC: {WeightedScore: 1.0, MatchedBlocks: 1, ConfirmedBlocks: 1, BlocksByTier: map[string]int{"gpu": 1}},
	}

	got, err := walked.MatchBlockKeys(ctx, keys, nil)
	require.NoError(t, err)
	assertPodMatches(t, want, got)

	got, err = kvcache.NewSampledIndexerForTest(&mockTokenProcessor{}, nonWalkerIndex{idx},
		kvcache.DefaultKVCacheBackendConfig(), 4).MatchBlockKeys(ctx, keys, nil)
	require.NoError(t, err)
	assertPodMatches(t, want, got)
}

func TestMatchBlockKeysSampledNoSampledKeyInQuery(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(t.Context())
	walked, _ := newSampledMatcher(t, 4)

	got, err := walked.MatchBlockKeys(ctx, []kvblock.BlockHash{5, 6, 7}, nil)
	require.NoError(t, err)
	assert.Empty(t, got)
}

// TestMatchBlockKeysSampledFromConfig runs the modulus through
// NewKVCacheIndexer's configuration path, as a deployment sets it.
func TestMatchBlockKeysSampledFromConfig(t *testing.T) {
	config, err := kvcache.NewDefaultConfig()
	require.NoError(t, err)
	config.KVBlockIndexConfig = &kvblock.IndexConfig{
		InMemoryConfig: &kvblock.InMemoryIndexConfig{
			Size:          1 << 12,
			PodCacheSize:  256,
			SampleModulus: 4,
		},
	}
	indexer, err := kvcache.NewKVCacheIndexer(t.Context(), config, &mockTokenProcessor{})
	require.NoError(t, err)

	ctx := logging.NewTestLoggerIntoContext(t.Context())
	populateIndex(t, indexer.KVBlockIndex(), map[kvblock.BlockHash][]kvblock.PodEntry{
		4: {{PodIdentifier: "pod-a", DeviceTier: "gpu"}},
		8: {{PodIdentifier: "pod-a", DeviceTier: "gpu"}},
	})

	got, err := indexer.MatchBlockKeys(ctx, []kvblock.BlockHash{4, 5, 8}, nil)
	require.NoError(t, err)
	assertPodMatches(t, map[string]kvcache.PodMatch{
		"pod-a": {WeightedScore: 3.0, MatchedBlocks: 3, ConfirmedBlocks: 3, BlocksByTier: map[string]int{"gpu": 3}},
	}, got)
}

func TestSampledKey(t *testing.T) {
	assert.True(t, kvblock.SampledKey(8, 4))
	assert.False(t, kvblock.SampledKey(6, 4))
	// Modulus 0 and 1 keep every key.
	assert.True(t, kvblock.SampledKey(6, 0))
	assert.True(t, kvblock.SampledKey(6, 1))
}

// A run of consecutive sampled keys holding identical entries advances the
// chain counts by the position distance it covers, and a match whose first
// sampled key sits past the head of the query starts from that key's
// position. Both paths run on both matchers.
func TestMatchBlockKeysSampledRunSpanAndHeadShift(t *testing.T) {
	podA, podB := "pod-a", "pod-b"
	runBoth := func(t *testing.T, modulus int,
		entries map[kvblock.BlockHash][]kvblock.PodEntry,
		query []kvblock.BlockHash,
		want map[string]kvcache.PodMatch,
	) {
		t.Helper()
		ctx := logging.NewTestLoggerIntoContext(t.Context())
		walked, idx := newSampledMatcher(t, modulus)
		populateIndex(t, idx, entries)
		got, err := walked.MatchBlockKeys(ctx, query, nil)
		require.NoError(t, err)
		assertPodMatches(t, want, got)

		got, err = kvcache.NewSampledIndexerForTest(&mockTokenProcessor{}, nonWalkerIndex{idx},
			kvcache.DefaultKVCacheBackendConfig(), modulus).MatchBlockKeys(ctx, query, nil)
		require.NoError(t, err)
		assertPodMatches(t, want, got)
	}

	// Modulus 4 samples 4 (position 0), 8 (position 2), and 12 (position 3).
	// Keys 4 and 8 hold identical entries, so their run spans the unsampled
	// key 5: a pod holding both covers 3 blocks, a pod also holding 12
	// covers 4.
	t.Run("run spanning a gap", func(t *testing.T) {
		runBoth(t, 4,
			map[kvblock.BlockHash][]kvblock.PodEntry{
				4:  {{PodIdentifier: podA, DeviceTier: "gpu"}, {PodIdentifier: podB, DeviceTier: "gpu"}},
				8:  {{PodIdentifier: podA, DeviceTier: "gpu"}, {PodIdentifier: podB, DeviceTier: "gpu"}},
				12: {{PodIdentifier: podB, DeviceTier: "gpu"}},
			},
			[]kvblock.BlockHash{4, 5, 8, 12},
			map[string]kvcache.PodMatch{
				podA: {WeightedScore: 3.0, MatchedBlocks: 3, ConfirmedBlocks: 3, BlocksByTier: map[string]int{"gpu": 3}},
				podB: {WeightedScore: 4.0, MatchedBlocks: 4, ConfirmedBlocks: 4, BlocksByTier: map[string]int{"gpu": 4}},
			})
	})

	// The first sampled key 8 sits at position 2 of the query: the match
	// anchors there and credits 4 blocks, the two it cannot verify at the
	// head plus the two held.
	t.Run("first sampled key past the head", func(t *testing.T) {
		runBoth(t, 4,
			map[kvblock.BlockHash][]kvblock.PodEntry{
				8:  {{PodIdentifier: podA, DeviceTier: "gpu"}},
				12: {{PodIdentifier: podA, DeviceTier: "gpu"}},
			},
			[]kvblock.BlockHash{5, 6, 8, 12},
			map[string]kvcache.PodMatch{
				podA: {WeightedScore: 4.0, MatchedBlocks: 4, ConfirmedBlocks: 4, BlocksByTier: map[string]int{"gpu": 4}},
			})
	})
}
