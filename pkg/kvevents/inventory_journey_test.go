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

package kvevents_test

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// A and B publish identical hashes. An eviction is local to one pod and tier.
// A later hit must not bridge a gap unless another tier on that pod fills it.
// Check the score used for routing as well as the inventory. A tier switch
// can change the score without changing the length of the prefix.
func TestRouterJourneyInventory(t *testing.T) {
	ctx := t.Context()
	h := newKVCRHarness(t, ctx)
	ids := kvcrHashes(4, 100)
	tokens := kvcrTokens(64)
	store := func(pod, tier string) { h.publish(t, ctx, pod, kvcrBlockStored(ids, nil, tokens, 16, tier, "")) }
	drop := func(pod, tier string, i int) { h.publish(t, ctx, pod, kvcrBlockRemoved(ids[i:i+1], tier, "")) }
	query := kvcrTokens(65)
	check := func(name string, count int, weight float64) {
		t.Helper()
		m := h.matches(t, ctx, query)
		require.Equal(t, count, m["a"].ConfirmedBlocks, name)
		require.Equal(t, count, m["a"].MatchedBlocks, name)
		require.Equal(t, 4, m["b"].ConfirmedBlocks, name)
		scores, err := h.indexer.ScoreTokens(ctx, query, kvcrModel, []string{"a", "b", "cold"}, nil)
		require.NoError(t, err)
		require.InDelta(t, weight, scores["a"], 1e-9, name)
		require.InDelta(t, 4.0, scores["b"], 1e-9, name)
		require.NotContains(t, scores, "cold")
	}
	store("a", "GPU")
	store("b", "GPU")
	check("both warm", 4, 4)
	drop("a", "GPU", 1)
	check("hole in A", 1, 1)
	store("a", "CPU")
	check("CPU bridges the hole", 4, 3.8)
	drop("a", "CPU", 1)
	check("hole in both tiers", 1, 1)
	drop("a", "GPU", 0)
	check("only CPU holds first block", 1, 0.8)
	drop("a", "CPU", 0)
	check("missing first block", 0, 0)
	store("a", "GPU")
	check("restored", 4, 4)
	for _, c := range []struct {
		name, model string
		pods        []string
		want        map[string]float64
	}{
		{"different_model", "other-model", []string{"a", "b"}, map[string]float64{}},
		{"candidate_subset", kvcrModel, []string{"b", "cold"}, map[string]float64{"b": 4}},
		{"cold_only", kvcrModel, []string{"cold"}, map[string]float64{}},
	} {
		t.Run(c.name, func(t *testing.T) {
			scores, err := h.indexer.ScoreTokens(ctx, query, c.model, c.pods, nil)
			require.NoError(t, err)
			require.Equal(t, c.want, scores)
		})
	}
}

// Recover only whole consecutive chunks. The reference walks the original
// worker chunks. It never sees the router's keys, boundaries or match result.
func checkWorkerChunks(t *testing.T, tier string, chunk int, shared int) {
	t.Helper()
	ctx := t.Context()
	h := newKVCRHarness(t, ctx)
	original := kvcrTokens(128)
	query := kvcrTokens(129)
	query[shared] = 999
	ids := kvcrHashes(len(original)/chunk, 600)
	h.publish(t, ctx, "warm", kvcrBlockStored(ids, nil, original, chunk, tier, ""))
	retrieved := 0
	for block := range slices.Chunk(original, chunk) {
		if !slices.Equal(block, query[retrieved:retrieved+len(block)]) {
			break
		}
		retrieved += len(block)
	}
	weight := 1.0
	key := "gpu"
	if tier == "CPU" {
		weight = 0.8
		key = "cpu"
	}
	want := retrieved / kvcrBlockSize
	m := h.matches(t, ctx, query)["warm"]
	scores, err := h.indexer.ScoreTokens(ctx, query, kvcrModel, []string{"warm"}, nil)
	require.NoError(t, err)
	t.Logf("shared=%d recoverable=%d credited=%d score=%g", shared, retrieved, m.ConfirmedBlocks*kvcrBlockSize, scores["warm"])
	assert.Equal(t, retrieved, m.ConfirmedBlocks*kvcrBlockSize, "recoverable tokens")
	assert.Equal(t, want, m.BlocksByTier[key])
	assert.InDelta(t, float64(want)*weight, scores["warm"], 1e-9)
	h.publish(t, ctx, "warm", kvcrBlockRemoved(ids, tier, ""))
	require.Empty(t, h.matches(t, ctx, kvcrTokens(129)))
}

func TestRouterJourneyWorkerChunks(t *testing.T) {
	boundaries := []int{0, 15, 16, 31, 48, 63, 64, 65, 79, 80, 127, 128}
	for _, config := range []struct {
		tier   string
		chunk  int
		shared []int
	}{
		{"GPU", 16, boundaries},
		{"CPU", 16, boundaries},
		// Matching sub-blocks inside a partial CPU chunk remain open in #2889.
		{"CPU", 64, []int{0, 15, 64, 65, 79, 128}},
	} {
		for _, n := range config.shared {
			t.Run(fmt.Sprintf("%s_%d_%d", strings.ToLower(config.tier), config.chunk, n), func(t *testing.T) {
				checkWorkerChunks(t, config.tier, config.chunk, n)
			})
		}
	}
}

// Removing a CPU chunk must remove every matching sub-block. Keep only
// the first sub-block of chunk two on GPU to expose stale suffixes hidden by a prefix miss.
func TestRouterJourneyChunkEviction(t *testing.T) {
	ctx := t.Context()
	h := newKVCRHarness(t, ctx)
	ids := kvcrHashes(2, 810)
	tokens := kvcrTokens(128)
	check := func(want int) {
		t.Helper()
		got := h.matches(t, ctx, kvcrTokens(129))["warm"]
		require.Equal(t, want, got.ConfirmedBlocks*kvcrBlockSize, "credited tokens")
	}
	gpu := kvcrHashes(8, 940)
	h.publish(t, ctx, "warm", kvcrBlockStored(gpu, nil, tokens, 16, "GPU", ""))
	check(128)
	h.publish(t, ctx, "warm", kvcrBlockStored(ids, nil, tokens, 64, "CPU", ""))
	h.publish(t, ctx, "warm", kvcrBlockRemoved(gpu[5:], "GPU", ""))
	check(128)
	h.publish(t, ctx, "warm", kvcrBlockRemoved(ids[1:], "CPU", ""))
	check(80)
	h.publish(t, ctx, "warm", kvcrBlockRemoved(gpu[:5], "GPU", ""))
	check(64)
}
