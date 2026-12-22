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
	"context"
	"fmt"
	"math/rand"
	"slices"
	"testing"

	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/util/sets"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
)

// nonWalkerIndex hides the walk capability of the index it wraps, so the
// matcher takes the materialized Lookup path.
type nonWalkerIndex struct{ kvblock.Index }

// newMatcher builds an Indexer over an in-memory index whose per-key pod
// cache is large enough that no fixture entry is evicted. The matcher walks
// the index; newMaterializedMatcher over the same index takes the fallback.
func newMatcher(t *testing.T, backends []*kvcache.KVCacheBackendConfig) (*kvcache.Indexer, kvblock.Index) {
	t.Helper()
	idx, err := kvblock.NewInMemoryIndex(&kvblock.InMemoryIndexConfig{Size: 1 << 12, PodCacheSize: 256})
	require.NoError(t, err)
	return kvcache.NewIndexerForTest(&mockTokenProcessor{}, idx, backends), idx
}

func newMaterializedMatcher(idx kvblock.Index, backends []*kvcache.KVCacheBackendConfig) *kvcache.Indexer {
	return kvcache.NewIndexerForTest(&mockTokenProcessor{}, nonWalkerIndex{idx}, backends)
}

func assertPodMatches(t *testing.T, want, got map[string]kvcache.PodMatch) {
	t.Helper()
	require.Len(t, got, len(want))
	for pod, w := range want {
		g, ok := got[pod]
		require.True(t, ok, "missing pod %q", pod)
		assert.InDelta(t, w.WeightedScore, g.WeightedScore, 0.0001, "pod %q weighted score", pod)
		assert.Equal(t, w.MatchedBlocks, g.MatchedBlocks, "pod %q matched blocks", pod)
		assert.Equal(t, w.ConfirmedBlocks, g.ConfirmedBlocks, "pod %q confirmed blocks", pod)
		assert.Equal(t, w.BlocksByTier, g.BlocksByTier, "pod %q blocks by tier", pod)
	}
}

func TestMatchBlockKeys(t *testing.T) {
	podA, podB := "pod-a", "pod-b"
	keys := []kvblock.BlockHash{10, 20, 30}

	tests := []struct {
		name        string
		entries     map[kvblock.BlockHash][]kvblock.PodEntry
		requestKeys []kvblock.BlockHash
		podFilter   sets.Set[string]
		want        map[string]kvcache.PodMatch
	}{
		{
			name: "weighted chains and per-tier counts",
			entries: map[kvblock.BlockHash][]kvblock.PodEntry{
				10: {
					{PodIdentifier: podA, DeviceTier: "gpu"},
					{PodIdentifier: podA, DeviceTier: "cpu"},
					{PodIdentifier: podB, DeviceTier: "gpu"},
				},
				20: {
					{PodIdentifier: podA, DeviceTier: "gpu"},
					{PodIdentifier: podB, DeviceTier: "cpu"},
				},
				30: {
					{PodIdentifier: podA, DeviceTier: "cpu"},
				},
			},
			requestKeys: keys,
			want: map[string]kvcache.PodMatch{
				// Per block the highest tier weight counts: gpu, gpu, cpu.
				// gpu chain breaks at key 30, cpu chain at key 20.
				podA: {WeightedScore: 2.8, MatchedBlocks: 3, ConfirmedBlocks: 3, BlocksByTier: map[string]int{"gpu": 2, "cpu": 1}},
				// gpu@10 then cpu@20: the any-tier chain spans both keys,
				// no tier survives past its own break.
				podB: {WeightedScore: 1.8, MatchedBlocks: 2, ConfirmedBlocks: 2, BlocksByTier: map[string]int{"gpu": 1}},
			},
		},
		{
			name: "chain breaks at missing key",
			entries: map[kvblock.BlockHash][]kvblock.PodEntry{
				10: {{PodIdentifier: podA, DeviceTier: "gpu"}},
				30: {{PodIdentifier: podA, DeviceTier: "gpu"}},
			},
			requestKeys: keys,
			want: map[string]kvcache.PodMatch{
				podA: {WeightedScore: 1.0, MatchedBlocks: 1, ConfirmedBlocks: 1, BlocksByTier: map[string]int{"gpu": 1}},
			},
		},
		{
			name: "missing first key yields no matches",
			entries: map[kvblock.BlockHash][]kvblock.PodEntry{
				20: {{PodIdentifier: podA, DeviceTier: "gpu"}},
			},
			requestKeys: keys,
			want:        map[string]kvcache.PodMatch{},
		},
		{
			name: "pod filter excludes other pods",
			entries: map[kvblock.BlockHash][]kvblock.PodEntry{
				10: {
					{PodIdentifier: podA, DeviceTier: "gpu"},
					{PodIdentifier: podB, DeviceTier: "gpu"},
				},
				20: {
					{PodIdentifier: podA, DeviceTier: "gpu"},
					{PodIdentifier: podB, DeviceTier: "gpu"},
				},
			},
			requestKeys: []kvblock.BlockHash{10, 20},
			podFilter:   sets.New(podB),
			want: map[string]kvcache.PodMatch{
				podB: {WeightedScore: 2.0, MatchedBlocks: 2, ConfirmedBlocks: 2, BlocksByTier: map[string]int{"gpu": 2}},
			},
		},
		{
			name: "unconfigured tier weighs zero",
			entries: map[kvblock.BlockHash][]kvblock.PodEntry{
				10: {{PodIdentifier: podA, DeviceTier: "tier-z"}},
			},
			requestKeys: []kvblock.BlockHash{10},
			want: map[string]kvcache.PodMatch{
				podA: {WeightedScore: 0.0, MatchedBlocks: 1, ConfirmedBlocks: 1, BlocksByTier: map[string]int{"tier-z": 1}},
			},
		},
		{
			name: "speculative entries count under the speculative tier",
			entries: map[kvblock.BlockHash][]kvblock.PodEntry{
				10: {{PodIdentifier: podA, Speculative: true}},
			},
			requestKeys: []kvblock.BlockHash{10},
			want: map[string]kvcache.PodMatch{
				podA: {WeightedScore: 1.0, MatchedBlocks: 1, BlocksByTier: map[string]int{kvcache.SpeculativeTier: 1}},
			},
		},
		{
			name: "confirmed chain survives tier changes",
			entries: map[kvblock.BlockHash][]kvblock.PodEntry{
				10: {{PodIdentifier: podA, DeviceTier: "gpu"}},
				20: {{PodIdentifier: podA, DeviceTier: "cpu"}},
				30: {{PodIdentifier: podA, DeviceTier: "gpu"}, {PodIdentifier: podA, DeviceTier: "cpu"}},
			},
			requestKeys: keys,
			want: map[string]kvcache.PodMatch{
				podA: {WeightedScore: 2.8, MatchedBlocks: 3, ConfirmedBlocks: 3, BlocksByTier: map[string]int{"gpu": 1}},
			},
		},
		{
			name: "speculative-only key ends the confirmed chain",
			entries: map[kvblock.BlockHash][]kvblock.PodEntry{
				10: {{PodIdentifier: podA, DeviceTier: "gpu"}, {PodIdentifier: podA, Speculative: true}},
				20: {{PodIdentifier: podA, Speculative: true}},
				30: {{PodIdentifier: podA, DeviceTier: "cpu"}},
			},
			requestKeys: keys,
			want: map[string]kvcache.PodMatch{
				podA: {WeightedScore: 2.8, MatchedBlocks: 3, ConfirmedBlocks: 1, BlocksByTier: map[string]int{"gpu": 1, kvcache.SpeculativeTier: 2}},
			},
		},
		{
			name: "repeated runs flush across tier transitions and dead candidates",
			entries: map[kvblock.BlockHash][]kvblock.PodEntry{
				10: {{PodIdentifier: podA, DeviceTier: "gpu"}, {PodIdentifier: podA, DeviceTier: "cpu"}, {PodIdentifier: podB, DeviceTier: "gpu"}},
				20: {{PodIdentifier: podA, DeviceTier: "gpu"}, {PodIdentifier: podA, DeviceTier: "cpu"}, {PodIdentifier: podB, DeviceTier: "gpu"}},
				30: {{PodIdentifier: podA, DeviceTier: "gpu"}, {PodIdentifier: podA, DeviceTier: "cpu"}, {PodIdentifier: podB, DeviceTier: "gpu"}},
				40: {{PodIdentifier: podA, DeviceTier: "cpu"}},
				50: {{PodIdentifier: podA, DeviceTier: "cpu"}, {PodIdentifier: podB, DeviceTier: "gpu"}},
				60: {{PodIdentifier: podA, DeviceTier: "cpu"}, {PodIdentifier: podB, DeviceTier: "gpu"}},
				70: {{PodIdentifier: podA, DeviceTier: "cpu"}, {PodIdentifier: podB, DeviceTier: "gpu"}},
			},
			requestKeys: []kvblock.BlockHash{10, 20, 30, 40, 50, 60, 70},
			want: map[string]kvcache.PodMatch{
				podA: {WeightedScore: 6.2, MatchedBlocks: 7, ConfirmedBlocks: 7, BlocksByTier: map[string]int{"gpu": 3, "cpu": 7}},
				podB: {WeightedScore: 3.0, MatchedBlocks: 3, ConfirmedBlocks: 3, BlocksByTier: map[string]int{"gpu": 3}},
			},
		},
		{
			name: "three tiers per pod spill past inline tier buffer across runs",
			entries: map[kvblock.BlockHash][]kvblock.PodEntry{
				10: {{PodIdentifier: podA, DeviceTier: "gpu"}, {PodIdentifier: podA, DeviceTier: "cpu"}, {PodIdentifier: podA, DeviceTier: "storage"}},
				20: {{PodIdentifier: podA, DeviceTier: "gpu"}, {PodIdentifier: podA, DeviceTier: "cpu"}, {PodIdentifier: podA, DeviceTier: "storage"}},
				30: {{PodIdentifier: podA, DeviceTier: "gpu"}, {PodIdentifier: podA, DeviceTier: "cpu"}, {PodIdentifier: podA, DeviceTier: "storage"}},
				40: {{PodIdentifier: podA, DeviceTier: "cpu"}, {PodIdentifier: podA, DeviceTier: "storage"}},
				50: {{PodIdentifier: podA, DeviceTier: "cpu"}, {PodIdentifier: podA, DeviceTier: "storage"}},
			},
			requestKeys: []kvblock.BlockHash{10, 20, 30, 40, 50},
			want: map[string]kvcache.PodMatch{
				podA: {WeightedScore: 4.6, MatchedBlocks: 5, ConfirmedBlocks: 5, BlocksByTier: map[string]int{"gpu": 3, "cpu": 5, "storage": 5}},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := logging.NewTestLoggerIntoContext(t.Context())
			walked, idx := newMatcher(t, kvcache.DefaultKVCacheBackendConfig())
			populateIndex(t, idx, tt.entries)

			got, err := walked.MatchBlockKeys(ctx, tt.requestKeys, tt.podFilter)
			require.NoError(t, err)
			assertPodMatches(t, tt.want, got)

			got, err = newMaterializedMatcher(idx, kvcache.DefaultKVCacheBackendConfig()).MatchBlockKeys(ctx, tt.requestKeys, tt.podFilter)
			require.NoError(t, err)
			assertPodMatches(t, tt.want, got)
		})
	}
}

func TestMatchBlockKeysEmptyKeys(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(t.Context())
	indexer, _ := newMatcher(t, kvcache.DefaultKVCacheBackendConfig())

	got, err := indexer.MatchBlockKeys(ctx, nil, nil)
	require.NoError(t, err)
	require.NotNil(t, got)
	assert.Empty(t, got)
}

func TestMatchBlockKeysCancelled(t *testing.T) {
	ctx, cancel := context.WithCancel(logging.NewTestLoggerIntoContext(t.Context()))
	walked, idx := newMatcher(t, kvcache.DefaultKVCacheBackendConfig())
	populateIndex(t, idx, map[kvblock.BlockHash][]kvblock.PodEntry{
		10: {{PodIdentifier: "pod-a", DeviceTier: "gpu"}},
	})
	cancel()

	for name, indexer := range map[string]*kvcache.Indexer{
		"walked":       walked,
		"materialized": newMaterializedMatcher(idx, kvcache.DefaultKVCacheBackendConfig()),
	} {
		t.Run(name, func(t *testing.T) {
			_, err := indexer.MatchBlockKeys(ctx, []kvblock.BlockHash{10}, nil)
			require.ErrorIs(t, err, context.Canceled)
		})
	}
}

func counterValue(t *testing.T, counter interface{ Write(*dto.Metric) error }) float64 {
	t.Helper()
	var m dto.Metric
	require.NoError(t, counter.Write(&m))
	return m.GetCounter().GetValue()
}

// Both feeders record the longest contiguous chain of the match as the hit
// metrics, once per call.
func TestMatchBlockKeysRecordsHitMetrics(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(t.Context())
	walked, idx := newMatcher(t, kvcache.DefaultKVCacheBackendConfig())
	populateIndex(t, idx, map[kvblock.BlockHash][]kvblock.PodEntry{
		10: {{PodIdentifier: "pod-a", DeviceTier: "gpu"}, {PodIdentifier: "pod-b", DeviceTier: "gpu"}},
		20: {{PodIdentifier: "pod-a", DeviceTier: "gpu"}},
	})

	for name, indexer := range map[string]*kvcache.Indexer{
		"walked":       walked,
		"materialized": newMaterializedMatcher(idx, kvcache.DefaultKVCacheBackendConfig()),
	} {
		t.Run(name, func(t *testing.T) {
			hits, longest := counterValue(t, metrics.LookupHits), counterValue(t, metrics.MaxPodHitCount)

			_, err := indexer.MatchBlockKeys(ctx, []kvblock.BlockHash{10, 20, 30}, nil)
			require.NoError(t, err)

			assert.InDelta(t, 2, counterValue(t, metrics.LookupHits)-hits, 0)
			assert.InDelta(t, 2, counterValue(t, metrics.MaxPodHitCount)-longest, 0)
		})
	}
}

// Without EnableMetrics the matcher leaves the hit counters alone, like the
// uninstrumented index leaves the request counters.
func TestMatchBlockKeysWithoutMetricsRecordsNothing(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(t.Context())
	idx, err := kvblock.NewInMemoryIndex(&kvblock.InMemoryIndexConfig{Size: 1 << 12, PodCacheSize: 256})
	require.NoError(t, err)
	populateIndex(t, idx, map[kvblock.BlockHash][]kvblock.PodEntry{
		10: {{PodIdentifier: "pod-a", DeviceTier: "gpu"}},
	})
	indexer := kvcache.NewIndexerForTestWithoutMetrics(&mockTokenProcessor{}, idx, kvcache.DefaultKVCacheBackendConfig())

	hits, longest := counterValue(t, metrics.LookupHits), counterValue(t, metrics.MaxPodHitCount)
	matches, err := indexer.MatchBlockKeys(ctx, []kvblock.BlockHash{10}, nil)
	require.NoError(t, err)
	require.Len(t, matches, 1)

	assert.InDelta(t, hits, counterValue(t, metrics.LookupHits), 0)
	assert.InDelta(t, longest, counterValue(t, metrics.MaxPodHitCount), 0)
}

// A device tier reported under the speculative tier's name and speculative
// entries form one chain, as the per-tier counters always treated them.
func TestMatchBlockKeysDeviceTierNamedSpeculative(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(t.Context())
	indexer, idx := newMatcher(t, kvcache.DefaultKVCacheBackendConfig())
	populateIndex(t, idx, map[kvblock.BlockHash][]kvblock.PodEntry{
		10: {{PodIdentifier: "pod-a", DeviceTier: kvcache.SpeculativeTier}},
		20: {{PodIdentifier: "pod-a", Speculative: true}},
		30: {{PodIdentifier: "pod-a", DeviceTier: kvcache.SpeculativeTier}},
	})

	got, err := indexer.MatchBlockKeys(ctx, []kvblock.BlockHash{10, 20, 30}, nil)
	require.NoError(t, err)
	assertPodMatches(t, map[string]kvcache.PodMatch{
		"pod-a": {WeightedScore: 3.0, MatchedBlocks: 3, ConfirmedBlocks: 0, BlocksByTier: map[string]int{kvcache.SpeculativeTier: 3}},
	}, got)
}

// A speculative entry whose empty device tier shares ordinal zero with the
// first-seen confirmed tier must still end the confirmed chain when a run
// switches from confirmed to speculative entries.
func TestMatchBlockKeysSpeculativeVsOrdinalZeroRun(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(t.Context())
	walked, idx := newMatcher(t, kvcache.DefaultKVCacheBackendConfig())
	require.NoError(t, idx.Add(ctx, nil, []kvblock.BlockHash{10, 20}, []kvblock.PodEntry{{PodIdentifier: "pod-a", DeviceTier: "gpu"}}))
	require.NoError(t, idx.Add(ctx, nil, []kvblock.BlockHash{30, 40}, []kvblock.PodEntry{{PodIdentifier: "pod-a", Speculative: true}}))

	want := map[string]kvcache.PodMatch{
		"pod-a": {WeightedScore: 4.0, MatchedBlocks: 4, ConfirmedBlocks: 2, BlocksByTier: map[string]int{"gpu": 2}},
	}
	for name, indexer := range map[string]*kvcache.Indexer{
		"walked":       walked,
		"materialized": newMaterializedMatcher(idx, kvcache.DefaultKVCacheBackendConfig()),
	} {
		t.Run(name, func(t *testing.T) {
			got, err := indexer.MatchBlockKeys(ctx, []kvblock.BlockHash{10, 20, 30, 40}, nil)
			require.NoError(t, err)
			assertPodMatches(t, want, got)
		})
	}
}

type orderedLookupIndex struct {
	kvblock.Index
	entries map[kvblock.BlockHash][]kvblock.PodEntry
}

func (o orderedLookupIndex) Lookup(_ context.Context, _ []kvblock.BlockHash, _ sets.Set[string]) (map[kvblock.BlockHash][]kvblock.PodEntry, error) {
	return o.entries, nil
}

// Materialized prefix reuse preserves cached ordinals on the matching prefix
// and re-resolves ordinals from the first entry that diverges by pod, tier, or
// speculative flag.
func TestMatchBlockKeysMaterializedPrefixOrdinalReuse(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(t.Context())
	_, baseIdx := newMatcher(t, kvcache.DefaultKVCacheBackendConfig())
	entries := map[kvblock.BlockHash][]kvblock.PodEntry{
		10: {
			{PodIdentifier: "pod-a", DeviceTier: "gpu"},
			{PodIdentifier: "pod-b", DeviceTier: "gpu"},
			{PodIdentifier: "pod-c", DeviceTier: "cpu"},
		},
		20: {
			{PodIdentifier: "pod-a", DeviceTier: "gpu"},
			{PodIdentifier: "pod-b", DeviceTier: "gpu"},
			{PodIdentifier: "pod-c", DeviceTier: "cpu"},
		},
		30: {
			{PodIdentifier: "pod-a", DeviceTier: "gpu"},
			{PodIdentifier: "pod-c", DeviceTier: "cpu"},
		},
		40: {
			{PodIdentifier: "pod-a", DeviceTier: "gpu"},
			{PodIdentifier: "pod-c", Speculative: true},
		},
		50: {
			{PodIdentifier: "pod-a", DeviceTier: "cpu"},
		},
	}
	indexer := kvcache.NewIndexerForTest(&mockTokenProcessor{}, orderedLookupIndex{Index: baseIdx, entries: entries}, kvcache.DefaultKVCacheBackendConfig())

	got, err := indexer.MatchBlockKeys(ctx, []kvblock.BlockHash{10, 20, 30, 40, 50}, nil)
	require.NoError(t, err)
	assertPodMatches(t, map[string]kvcache.PodMatch{
		"pod-a": {WeightedScore: 4.8, MatchedBlocks: 5, ConfirmedBlocks: 5, BlocksByTier: map[string]int{"gpu": 4}},
		"pod-b": {WeightedScore: 2.0, MatchedBlocks: 2, ConfirmedBlocks: 2, BlocksByTier: map[string]int{"gpu": 2}},
		"pod-c": {WeightedScore: 3.4, MatchedBlocks: 4, ConfirmedBlocks: 3, BlocksByTier: map[string]int{"cpu": 3}},
	}, got)
}

// Reusing pooled materialized scratch across calls with disjoint pods, tiers,
// and backend weights must not leak ordinals or weights between calls.
func TestMatchBlockKeysMaterializedPooledScratchIsolation(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(t.Context())

	_, idxA := newMatcher(t, nil)
	populateIndex(t, idxA, map[kvblock.BlockHash][]kvblock.PodEntry{
		10: {{PodIdentifier: "alpha-1", DeviceTier: "tier-x"}, {PodIdentifier: "alpha-2", DeviceTier: "tier-y"}},
		20: {{PodIdentifier: "alpha-1", DeviceTier: "tier-x"}},
	})
	matcherA := newMaterializedMatcher(idxA, []*kvcache.KVCacheBackendConfig{
		{Name: "tier-x", Weight: 0.7},
		{Name: "tier-y", Weight: 0.3},
	})

	_, idxB := newMatcher(t, nil)
	populateIndex(t, idxB, map[kvblock.BlockHash][]kvblock.PodEntry{
		10: {{PodIdentifier: "beta-1", DeviceTier: "tier-y"}},
		20: {{PodIdentifier: "beta-1", DeviceTier: "tier-y"}},
	})
	matcherB := newMaterializedMatcher(idxB, []*kvcache.KVCacheBackendConfig{
		{Name: "tier-y", Weight: 0.9},
	})

	for range 5 {
		gotA, err := matcherA.MatchBlockKeys(ctx, []kvblock.BlockHash{10, 20}, nil)
		require.NoError(t, err)
		assertPodMatches(t, map[string]kvcache.PodMatch{
			"alpha-1": {WeightedScore: 1.4, MatchedBlocks: 2, ConfirmedBlocks: 2, BlocksByTier: map[string]int{"tier-x": 2}},
			"alpha-2": {WeightedScore: 0.3, MatchedBlocks: 1, ConfirmedBlocks: 1, BlocksByTier: map[string]int{"tier-y": 1}},
		}, gotA)

		gotB, err := matcherB.MatchBlockKeys(ctx, []kvblock.BlockHash{10, 20}, nil)
		require.NoError(t, err)
		assertPodMatches(t, map[string]kvcache.PodMatch{
			"beta-1": {WeightedScore: 1.8, MatchedBlocks: 2, ConfirmedBlocks: 2, BlocksByTier: map[string]int{"tier-y": 2}},
		}, gotB)
	}
}

func TestMatchBlockKeysConfiguredTierWeights(t *testing.T) {
	tests := []struct {
		name     string
		backends []*kvcache.KVCacheBackendConfig
		entry    kvblock.PodEntry
		want     float64
	}{
		{
			name:     "default backends score SGLang's cpu_pinned host tier at 0.8",
			backends: kvcache.DefaultKVCacheBackendConfig(),
			entry:    kvblock.PodEntry{PodIdentifier: "pod-a", DeviceTier: "cpu_pinned"},
			want:     0.8,
		},
		{
			name:     "default backends score storage at 0.6",
			backends: kvcache.DefaultKVCacheBackendConfig(),
			entry:    kvblock.PodEntry{PodIdentifier: "pod-a", DeviceTier: "storage"},
			want:     0.6,
		},
		{
			name:     "default backends score shared_storage at 0.4",
			backends: kvcache.DefaultKVCacheBackendConfig(),
			entry:    kvblock.PodEntry{PodIdentifier: "pod-a", DeviceTier: "shared_storage"},
			want:     0.4,
		},
		{
			name:     "default backends score object_store at 0.2",
			backends: kvcache.DefaultKVCacheBackendConfig(),
			entry:    kvblock.PodEntry{PodIdentifier: "pod-a", DeviceTier: "object_store"},
			want:     0.2,
		},
		{
			name:     "default backends score SGLang's disk tier at 0.6",
			backends: kvcache.DefaultKVCacheBackendConfig(),
			entry:    kvblock.PodEntry{PodIdentifier: "pod-a", DeviceTier: "disk"},
			want:     0.6,
		},
		{
			name:     "default backends score SGLang's external storage tier at 0.4",
			backends: kvcache.DefaultKVCacheBackendConfig(),
			entry:    kvblock.PodEntry{PodIdentifier: "pod-a", DeviceTier: "external"},
			want:     0.4,
		},
		{
			name:     "backend names match entry tiers case-insensitively",
			backends: []*kvcache.KVCacheBackendConfig{{Name: "SHARED_STORAGE", Weight: 0.9}},
			entry:    kvblock.PodEntry{PodIdentifier: "pod-a", DeviceTier: "shared_storage"},
			want:     0.9,
		},
		{
			name:     "configured speculative weight overrides the speculative default",
			backends: []*kvcache.KVCacheBackendConfig{{Name: kvcache.SpeculativeTier, Weight: 0.5}},
			entry:    kvblock.PodEntry{PodIdentifier: "pod-a", Speculative: true},
			want:     0.5,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := logging.NewTestLoggerIntoContext(t.Context())
			indexer, idx := newMatcher(t, tt.backends)
			populateIndex(t, idx, map[kvblock.BlockHash][]kvblock.PodEntry{10: {tt.entry}})

			got, err := indexer.MatchBlockKeys(ctx, []kvblock.BlockHash{10}, nil)
			require.NoError(t, err)
			tier := tt.entry.DeviceTier
			confirmed := 1
			if tt.entry.Speculative {
				tier = kvcache.SpeculativeTier
				confirmed = 0
			}
			assertPodMatches(t, map[string]kvcache.PodMatch{
				"pod-a": {WeightedScore: tt.want, MatchedBlocks: 1, ConfirmedBlocks: confirmed, BlocksByTier: map[string]int{tier: 1}},
			}, got)
		})
	}
}

// lateCancelContext reports cancellation from its second poll after enable is
// called. The matcher polls once at its first checkpoint and once at
// completion, so the cancellation lands between them, as one arriving
// mid-walk would.
type lateCancelContext struct {
	context.Context
	enabled bool
	polls   int
}

func (c *lateCancelContext) enable() { c.enabled = true }

func (c *lateCancelContext) Err() error {
	if !c.enabled {
		return c.Context.Err()
	}
	c.polls++
	if c.polls > 1 {
		return context.Canceled
	}
	return nil
}

// enablingIndex enables the request context once the index has been read, so the
// matcher folds the materialized entries under a context about to be
// cancelled.
type enablingIndex struct {
	kvblock.Index
	ctx *lateCancelContext
}

func (a enablingIndex) Lookup(ctx context.Context, keys []kvblock.BlockHash, podFilter sets.Set[string]) (map[kvblock.BlockHash][]kvblock.PodEntry, error) {
	result, err := a.Index.Lookup(ctx, keys, podFilter)
	a.ctx.enable()
	return result, err
}

// A request cancelled between the matcher's checkpoints, after its keys were
// read, reports the cancellation rather than a match.
func TestMatchBlockKeysCancelledBetweenCheckpoints(t *testing.T) {
	ctx := &lateCancelContext{Context: logging.NewTestLoggerIntoContext(t.Context())}
	idx, err := kvblock.NewInMemoryIndex(&kvblock.InMemoryIndexConfig{Size: 1 << 12, PodCacheSize: 256})
	require.NoError(t, err)
	populateIndex(t, idx, map[kvblock.BlockHash][]kvblock.PodEntry{
		10: {{PodIdentifier: "pod-a", DeviceTier: "gpu"}},
		20: {{PodIdentifier: "pod-a", DeviceTier: "gpu"}},
	})
	indexer := kvcache.NewIndexerForTest(&mockTokenProcessor{}, enablingIndex{Index: idx, ctx: ctx}, kvcache.DefaultKVCacheBackendConfig())

	_, err = indexer.MatchBlockKeys(ctx, []kvblock.BlockHash{10, 20}, nil)
	require.ErrorIs(t, err, context.Canceled)
}

// Pod churn (index ordinals assigned to pods since cleared) must change
// neither the result nor its size.
func TestMatchBlockKeysAfterPodChurn(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(t.Context())
	indexer, idx := newMatcher(t, kvcache.DefaultKVCacheBackendConfig())

	keys := []kvblock.BlockHash{10, 20}
	require.NoError(t, idx.Add(ctx, nil, keys, []kvblock.PodEntry{{PodIdentifier: "pod-live", DeviceTier: "gpu"}}))

	churnKey := []kvblock.BlockHash{999}
	for i := 0; i < 2000; i++ {
		pod := fmt.Sprintf("10.9.%d.%d:8000", i/256, i%256)
		require.NoError(t, idx.Add(ctx, nil, churnKey, []kvblock.PodEntry{{PodIdentifier: pod, DeviceTier: "gpu"}}))
		require.NoError(t, idx.Clear(ctx, pod))
	}

	got, err := indexer.MatchBlockKeys(ctx, keys, nil)
	require.NoError(t, err)
	assertPodMatches(t, map[string]kvcache.PodMatch{
		"pod-live": {WeightedScore: 2.0, MatchedBlocks: 2, ConfirmedBlocks: 2, BlocksByTier: map[string]int{"gpu": 2}},
	}, got)
}

// Tier count is unbounded: every tier keeps its own chain and its configured
// weight, however many the index has seen.
func TestMatchBlockKeysManyTiers(t *testing.T) {
	const numTiers = 65
	ctx := logging.NewTestLoggerIntoContext(t.Context())
	indexer, idx := newMatcher(t, []*kvcache.KVCacheBackendConfig{{Name: "tier-64", Weight: 5.0}})

	entries := make([]kvblock.PodEntry, numTiers)
	wantByTier := make(map[string]int, numTiers)
	for i := range entries {
		tier := fmt.Sprintf("tier-%d", i)
		entries[i] = kvblock.PodEntry{PodIdentifier: "pod-a", DeviceTier: tier}
		wantByTier[tier] = 2
	}
	require.NoError(t, idx.Add(ctx, nil, []kvblock.BlockHash{1, 2}, entries))

	got, err := indexer.MatchBlockKeys(ctx, []kvblock.BlockHash{1, 2, 3}, nil)
	require.NoError(t, err)
	assertPodMatches(t, map[string]kvcache.PodMatch{
		"pod-a": {WeightedScore: 10.0, MatchedBlocks: 2, ConfirmedBlocks: 2, BlocksByTier: wantByTier},
	}, got)
}

// Both feeders reproduce the three algorithms the matcher replaces (the
// longest-prefix scorer and the producer's contiguous block counters, kept
// below as oracles) on random fixtures: filters, gaps, duplicate pod entries
// at a key (tiers and rank groups), unconfigured tiers, and speculative
// entries.
func TestMatchBlockKeysMatchesLegacyAlgorithms(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(t.Context())
	rng := rand.New(rand.NewSource(1)) //#nosec G404 -- fixed-seed deterministic test fixture
	tiers := []string{"gpu", "cpu", "disk", kvcache.SpeculativeTier}
	backends := []*kvcache.KVCacheBackendConfig{{Name: "gpu", Weight: 1.0}, {Name: "cpu", Weight: 0.8}}
	weights := map[string]float64{"gpu": 1.0, "cpu": 0.8}

	for iter := 0; iter < 500; iter++ {
		numKeys, numPods := 1+rng.Intn(12), 1+rng.Intn(5)
		keys := make([]kvblock.BlockHash, numKeys)
		for i := range keys {
			keys[i] = kvblock.BlockHash(i + 1)
		}
		fixture := make(map[kvblock.BlockHash][]kvblock.PodEntry, numKeys)
		for _, key := range keys {
			for p := 0; p < numPods; p++ {
				if rng.Float64() >= 0.7 {
					continue
				}
				for n := 1 + rng.Intn(3); n > 0; n-- {
					entry := kvblock.PodEntry{PodIdentifier: fmt.Sprintf("pod-%d", p), DeviceTier: tiers[rng.Intn(len(tiers))]}
					if rng.Intn(2) == 0 {
						entry.HasGroup, entry.GroupIdx = true, kvblock.GroupID(rng.Intn(3))
					}
					if rng.Float64() < 0.15 {
						entry.Speculative = true
						entry.DeviceTier = ""
					}
					fixture[key] = append(fixture[key], entry)
				}
			}
		}
		filter := sets.New[string]()
		if rng.Intn(2) == 0 {
			for p := 0; p < numPods; p++ {
				if rng.Intn(2) == 0 {
					filter.Insert(fmt.Sprintf("pod-%d", p))
				}
			}
		}

		walked, idx := newMatcher(t, backends)
		populateIndex(t, idx, fixture)

		gotWalked, err := walked.MatchBlockKeys(ctx, keys, filter)
		require.NoError(t, err)
		gotMaterialized, err := newMaterializedMatcher(idx, backends).MatchBlockKeys(ctx, keys, filter)
		require.NoError(t, err)
		keyToPods, err := idx.Lookup(ctx, keys, filter)
		require.NoError(t, err)

		want := map[string]kvcache.PodMatch{}
		for pod, score := range legacyLongestPrefixScore(keys, keyToPods, weights) {
			want[pod] = kvcache.PodMatch{
				WeightedScore:   score,
				MatchedBlocks:   legacyMatchedBlockCount(keys, keyToPods, pod),
				ConfirmedBlocks: legacyMatchedConfirmedBlockCount(keys, keyToPods, pod),
				BlocksByTier:    legacyMatchedBlockCountByTier(keys, keyToPods, pod),
			}
		}
		assertPodMatches(t, want, gotWalked)
		assertPodMatches(t, want, gotMaterialized)
	}
}

// Index runs, consecutive keys that hold the same entries, are what the
// matcher folds without a full pass. The legacy algorithms decide the
// expected result on fixtures built from runs, including runs separated by an
// empty key, keys whose entries match the previous key's only up to order,
// and pods holding several tiers or ranks at one key.
func TestMatchBlockKeysMatchesLegacyAlgorithmsOnRuns(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(t.Context())
	rng := rand.New(rand.NewSource(2)) //#nosec G404 -- fixed-seed deterministic test fixture
	tiers := []string{"gpu", "cpu", "disk", kvcache.SpeculativeTier}
	backends := []*kvcache.KVCacheBackendConfig{{Name: "gpu", Weight: 1.0}, {Name: "cpu", Weight: 0.8}}
	weights := map[string]float64{"gpu": 1.0, "cpu": 0.8}

	for iter := 0; iter < 300; iter++ {
		numKeys, numPods := 1+rng.Intn(60), 1+rng.Intn(5)
		keys := make([]kvblock.BlockHash, numKeys)
		for i := range keys {
			keys[i] = kvblock.BlockHash(i + 1)
		}
		fixture := make(map[kvblock.BlockHash][]kvblock.PodEntry, numKeys)
		var prev []kvblock.PodEntry
		for start := 0; start < numKeys; {
			end := min(numKeys, start+1+rng.Intn(15))
			var run []kvblock.PodEntry
			switch {
			case len(prev) > 0 && rng.Intn(4) == 0:
				// The previous run with one entry's speculative flag flipped.
				run = slices.Clone(prev)
				i := rng.Intn(len(run))
				run[i].Speculative = !run[i].Speculative
			case rng.Intn(8) != 0: // otherwise an empty run, a gap
				for p := 0; p < numPods; p++ {
					if rng.Float64() >= 0.6 {
						continue
					}
					entry := kvblock.PodEntry{PodIdentifier: fmt.Sprintf("pod-%d", p), DeviceTier: tiers[rng.Intn(len(tiers))]}
					if rng.Intn(3) == 0 {
						entry.HasGroup, entry.GroupIdx = true, kvblock.GroupID(rng.Intn(2))
					}
					if rng.Float64() < 0.15 {
						entry.Speculative = true
						if rng.Intn(2) == 0 {
							entry.DeviceTier = "" // otherwise it shares a tier with confirmed entries
						}
					}
					run = append(run, entry)
					if rng.Intn(4) == 0 {
						// A second tier or a second rank of the same pod.
						extra := entry
						if rng.Intn(2) == 0 {
							extra.DeviceTier = tiers[rng.Intn(len(tiers))]
						} else {
							extra.HasGroup, extra.GroupIdx = true, kvblock.GroupID(2)
						}
						run = append(run, extra)
					}
				}
			}
			prev = run
			for i := start; i < end && len(run) > 0; i++ {
				entries := slices.Clone(run)
				if rng.Intn(10) == 0 {
					rng.Shuffle(len(entries), func(a, b int) { entries[a], entries[b] = entries[b], entries[a] })
				}
				fixture[keys[i]] = entries
			}
			start = end
		}

		walked, idx := newMatcher(t, backends)
		populateIndex(t, idx, fixture)

		gotWalked, err := walked.MatchBlockKeys(ctx, keys, nil)
		require.NoError(t, err)
		gotMaterialized, err := newMaterializedMatcher(idx, backends).MatchBlockKeys(ctx, keys, nil)
		require.NoError(t, err)
		keyToPods, err := idx.Lookup(ctx, keys, nil)
		require.NoError(t, err)

		want := map[string]kvcache.PodMatch{}
		for pod, score := range legacyLongestPrefixScore(keys, keyToPods, weights) {
			want[pod] = kvcache.PodMatch{
				WeightedScore:   score,
				MatchedBlocks:   legacyMatchedBlockCount(keys, keyToPods, pod),
				ConfirmedBlocks: legacyMatchedConfirmedBlockCount(keys, keyToPods, pod),
				BlocksByTier:    legacyMatchedBlockCountByTier(keys, keyToPods, pod),
			}
		}
		assertPodMatches(t, want, gotWalked)
		assertPodMatches(t, want, gotMaterialized)
	}
}

// legacyLongestPrefixScore is the map-based longest-prefix scorer the matcher
// replaced.
func legacyLongestPrefixScore(keys []kvblock.BlockHash, keyToPods map[kvblock.BlockHash][]kvblock.PodEntry,
	weights map[string]float64,
) map[string]float64 {
	maxWeights := func(entries []kvblock.PodEntry) map[string]float64 {
		out := map[string]float64{}
		for _, e := range entries {
			tier, w := e.DeviceTier, 0.0
			if e.Speculative || e.DeviceTier == kvcache.SpeculativeTier {
				tier, w = kvcache.SpeculativeTier, 1.0
			}
			if cw, ok := weights[tier]; ok {
				w = cw
			}
			if cur, ok := out[e.PodIdentifier]; !ok || w > cur {
				out[e.PodIdentifier] = w
			}
		}
		return out
	}
	scores := map[string]float64{}
	if len(keys) == 0 {
		return scores
	}
	active := map[string]struct{}{}
	for pod, w := range maxWeights(keyToPods[keys[0]]) {
		active[pod] = struct{}{}
		scores[pod] = w
	}
	for i := 1; i < len(keys) && len(active) > 0; i++ {
		cur := maxWeights(keyToPods[keys[i]])
		for pod := range active {
			if w, ok := cur[pod]; ok {
				scores[pod] += w
			} else {
				delete(active, pod)
			}
		}
	}
	return scores
}

// legacyMatchedBlockCount is the producer's contiguous block counter the
// matcher replaced.
func legacyMatchedBlockCount(keys []kvblock.BlockHash, keyToPods map[kvblock.BlockHash][]kvblock.PodEntry, podID string) int {
	count := 0
	for _, key := range keys {
		if !slices.ContainsFunc(keyToPods[key], func(e kvblock.PodEntry) bool { return e.PodIdentifier == podID }) {
			break
		}
		count++
	}
	return count
}

// legacyMatchedConfirmedBlockCount is the producer's contiguous
// non-speculative block counter the matcher replaced. An entry whose device
// tier is named SpeculativeTier is speculative, as in the per-tier counter.
func legacyMatchedConfirmedBlockCount(keys []kvblock.BlockHash, keyToPods map[kvblock.BlockHash][]kvblock.PodEntry, podID string) int {
	count := 0
	for _, key := range keys {
		if !slices.ContainsFunc(keyToPods[key], func(e kvblock.PodEntry) bool {
			return e.PodIdentifier == podID && !e.Speculative && e.DeviceTier != kvcache.SpeculativeTier
		}) {
			break
		}
		count++
	}
	return count
}

// legacyMatchedBlockCountByTier is the producer's per-tier contiguous block
// counter the matcher replaced.
func legacyMatchedBlockCountByTier(keys []kvblock.BlockHash, keyToPods map[kvblock.BlockHash][]kvblock.PodEntry, podID string) map[string]int {
	counts := map[string]int{}
	var alive sets.Set[string]
	for _, key := range keys {
		tiersAtKey := sets.New[string]()
		for _, e := range keyToPods[key] {
			if e.PodIdentifier != podID {
				continue
			}
			if e.Speculative {
				tiersAtKey.Insert(kvcache.SpeculativeTier)
			} else {
				tiersAtKey.Insert(e.DeviceTier)
			}
		}
		if alive == nil {
			alive = tiersAtKey
		} else {
			alive = alive.Intersection(tiersAtKey)
		}
		if alive.Len() == 0 {
			break
		}
		for tier := range alive {
			counts[tier]++
		}
	}
	return counts
}

// tailOnlyBackends scores storage as a tail-only tier: its blocks count only
// past the longest chain any candidate holds in a primary tier.
func tailOnlyBackends() []*kvcache.KVCacheBackendConfig {
	return []*kvcache.KVCacheBackendConfig{
		{Name: "gpu", Weight: 1.0},
		{Name: "cpu", Weight: 0.8},
		{Name: "storage", Weight: 0.6, TailOnly: true},
	}
}

func TestMatchBlockKeysTailOnlyTier(t *testing.T) {
	gpu := func(pod string) kvblock.PodEntry { return kvblock.PodEntry{PodIdentifier: pod, DeviceTier: "gpu"} }
	cpu := func(pod string) kvblock.PodEntry { return kvblock.PodEntry{PodIdentifier: pod, DeviceTier: "cpu"} }
	storage := func(pod string) kvblock.PodEntry { return kvblock.PodEntry{PodIdentifier: pod, DeviceTier: "storage"} }
	disk := func(pod string) kvblock.PodEntry { return kvblock.PodEntry{PodIdentifier: pod, DeviceTier: "disk"} }
	keys := []kvblock.BlockHash{1, 2, 3, 4}

	tests := []struct {
		name    string
		fixture map[kvblock.BlockHash][]kvblock.PodEntry
		want    map[string]kvcache.PodMatch
	}{
		{
			name: "a primary chain covering the request leaves storage unscored",
			fixture: map[kvblock.BlockHash][]kvblock.PodEntry{
				1: {gpu("a"), storage("b")}, 2: {gpu("a"), storage("b")},
				3: {gpu("a"), storage("b")}, 4: {gpu("a"), storage("b")},
			},
			want: map[string]kvcache.PodMatch{
				"a": {WeightedScore: 4.0, MatchedBlocks: 4, ConfirmedBlocks: 4, BlocksByTier: map[string]int{"gpu": 4}},
				"b": {WeightedScore: 0, MatchedBlocks: 4, ConfirmedBlocks: 4, BlocksByTier: map[string]int{"storage": 4}},
			},
		},
		{
			name: "storage scores in full when no candidate holds a primary tier",
			fixture: map[kvblock.BlockHash][]kvblock.PodEntry{
				1: {storage("a")}, 2: {storage("a")}, 3: {storage("a")}, 4: {storage("a")},
			},
			want: map[string]kvcache.PodMatch{
				"a": {WeightedScore: 2.4, MatchedBlocks: 4, ConfirmedBlocks: 4, BlocksByTier: map[string]int{"storage": 4}},
			},
		},
		{
			name: "storage scores only past the longest primary chain",
			fixture: map[kvblock.BlockHash][]kvblock.PodEntry{
				1: {gpu("a"), storage("b")}, 2: {cpu("a"), storage("b")},
				3: {storage("b")}, 4: {storage("b")},
			},
			want: map[string]kvcache.PodMatch{
				"a": {WeightedScore: 1.8, MatchedBlocks: 2, ConfirmedBlocks: 2, BlocksByTier: map[string]int{"gpu": 1}},
				"b": {WeightedScore: 1.2, MatchedBlocks: 4, ConfirmedBlocks: 4, BlocksByTier: map[string]int{"storage": 4}},
			},
		},
		{
			name: "a pod's own primary chain is scored before its storage tail",
			fixture: map[kvblock.BlockHash][]kvblock.PodEntry{
				1: {gpu("a"), storage("a"), gpu("b")}, 2: {gpu("a"), storage("a"), gpu("b")},
				3: {storage("a"), gpu("b")}, 4: {storage("a")},
			},
			want: map[string]kvcache.PodMatch{
				"a": {WeightedScore: 2.6, MatchedBlocks: 4, ConfirmedBlocks: 4, BlocksByTier: map[string]int{"gpu": 2, "storage": 4}},
				"b": {WeightedScore: 3.0, MatchedBlocks: 3, ConfirmedBlocks: 3, BlocksByTier: map[string]int{"gpu": 3}},
			},
		},
		{
			name: "an unconfigured tier does not extend the primary chain",
			fixture: map[kvblock.BlockHash][]kvblock.PodEntry{
				1: {disk("a"), storage("b")}, 2: {disk("a"), storage("b")},
			},
			want: map[string]kvcache.PodMatch{
				"a": {WeightedScore: 0, MatchedBlocks: 2, ConfirmedBlocks: 2, BlocksByTier: map[string]int{"disk": 2}},
				"b": {WeightedScore: 1.2, MatchedBlocks: 2, ConfirmedBlocks: 2, BlocksByTier: map[string]int{"storage": 2}},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := logging.NewTestLoggerIntoContext(t.Context())
			walked, idx := newMatcher(t, tailOnlyBackends())
			populateIndex(t, idx, tt.fixture)

			got, err := walked.MatchBlockKeys(ctx, keys, nil)
			require.NoError(t, err)
			assertPodMatches(t, tt.want, got)

			got, err = newMaterializedMatcher(idx, tailOnlyBackends()).MatchBlockKeys(ctx, keys, nil)
			require.NoError(t, err)
			assertPodMatches(t, tt.want, got)
		})
	}
}

func TestMatchBlockKeysTailOnlyTierMatchesReference(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(t.Context())
	rng := rand.New(rand.NewSource(7)) //#nosec G404 -- fixed-seed deterministic test fixture
	tiers := []string{"gpu", "cpu", "storage", "disk"}
	backends := tailOnlyBackends()

	for iter := 0; iter < 500; iter++ {
		numKeys, numPods := 1+rng.Intn(12), 1+rng.Intn(5)
		keys := make([]kvblock.BlockHash, numKeys)
		for i := range keys {
			keys[i] = kvblock.BlockHash(i + 1)
		}
		fixture := make(map[kvblock.BlockHash][]kvblock.PodEntry, numKeys)
		for _, key := range keys {
			for p := 0; p < numPods; p++ {
				if rng.Float64() >= 0.8 {
					continue
				}
				for n := 1 + rng.Intn(3); n > 0; n-- {
					entry := kvblock.PodEntry{PodIdentifier: fmt.Sprintf("pod-%d", p), DeviceTier: tiers[rng.Intn(len(tiers))]}
					if rng.Float64() < 0.1 {
						entry.Speculative, entry.DeviceTier = true, ""
					}
					fixture[key] = append(fixture[key], entry)
				}
			}
		}

		walked, idx := newMatcher(t, backends)
		populateIndex(t, idx, fixture)
		keyToPods, err := idx.Lookup(ctx, keys, nil)
		require.NoError(t, err)
		want := referenceTailOnlyScores(keys, keyToPods)

		for _, matcher := range []*kvcache.Indexer{walked, newMaterializedMatcher(idx, backends)} {
			got, err := matcher.MatchBlockKeys(ctx, keys, nil)
			require.NoError(t, err)
			require.Len(t, got, len(want), "iteration %d", iter)
			for pod, score := range want {
				assert.InDelta(t, score, got[pod].WeightedScore, 0.0001, "iteration %d pod %q", iter, pod)
			}
		}
	}
}

// referenceTailOnlyScores scores tailOnlyBackends directly from the
// definition: M is the longest chain, from the first key, that any candidate
// holds in a primary tier; a block scores its best primary weight when the
// pod holds one there, and its storage weight only at positions from M on.
func referenceTailOnlyScores(keys []kvblock.BlockHash, keyToPods map[kvblock.BlockHash][]kvblock.PodEntry) map[string]float64 {
	primary := map[string]float64{"gpu": 1.0, "cpu": 0.8, kvcache.SpeculativeTier: 1.0}
	const storageWeight = 0.6
	type held struct {
		any, storage bool
		primary      float64
		hasPrimary   bool
	}
	at := func(key kvblock.BlockHash, pod string) held {
		var h held
		for _, e := range keyToPods[key] {
			if e.PodIdentifier != pod {
				continue
			}
			h.any = true
			tier := e.DeviceTier
			if e.Speculative || tier == kvcache.SpeculativeTier {
				tier = kvcache.SpeculativeTier
			}
			if w, ok := primary[tier]; ok {
				h.hasPrimary = true
				h.primary = max(h.primary, w)
			}
			if tier == "storage" {
				h.storage = true
			}
		}
		return h
	}

	candidates := sets.New[string]()
	for _, e := range keyToPods[keys[0]] {
		candidates.Insert(e.PodIdentifier)
	}
	longestPrimary := 0
	for pod := range candidates {
		n := 0
		for n < len(keys) && at(keys[n], pod).hasPrimary {
			n++
		}
		longestPrimary = max(longestPrimary, n)
	}

	scores := map[string]float64{}
	for pod := range candidates {
		score := 0.0
		for pos := 0; pos < len(keys); pos++ {
			h := at(keys[pos], pod)
			if !h.any {
				break
			}
			switch {
			case h.hasPrimary:
				score += h.primary
			case h.storage && pos >= longestPrimary:
				score += storageWeight
			}
		}
		scores[pod] = score
	}
	return scores
}

// TestMatchBlockKeysRetrievalSpanCPUOnly covers issue #2889: a single
// engine-retrievable 64-token CPU block mapped onto four canonical keys must
// not credit partial matches. Expected CPU hits for shared prefixes of
// 16/32/48/64 tokens (1/2/3/4 keys) are 0, 0, 0, 4.
func TestMatchBlockKeysRetrievalSpanCPUOnly(t *testing.T) {
	ctx := context.Background()
	pod := "pod-cpu"
	keys := []kvblock.BlockHash{10, 20, 30, 40}
	span := 4
	cpu := kvblock.PodEntry{PodIdentifier: pod, DeviceTier: "cpu", RetrievalSpan: span}

	indexer, idx := newMatcher(t, kvcache.DefaultKVCacheBackendConfig())
	require.NoError(t, idx.Add(ctx, []kvblock.BlockHash{1}, keys, []kvblock.PodEntry{
		{PodIdentifier: pod, DeviceTier: "cpu"},
	}))

	// Index.Add must stamp RetrievalSpan from the 1:many mapping.
	looked, err := idx.Lookup(ctx, keys[:1], nil)
	require.NoError(t, err)
	require.Len(t, looked[keys[0]], 1)
	assert.Equal(t, span, looked[keys[0]][0].RetrievalSpan)

	for _, n := range []int{1, 2, 3, 4} {
		got, err := indexer.MatchBlockKeys(ctx, keys[:n], nil)
		require.NoError(t, err, "prefix len %d", n)
		if n < span {
			assertPodMatches(t, map[string]kvcache.PodMatch{
				pod: {WeightedScore: 0, MatchedBlocks: 0, ConfirmedBlocks: 0, BlocksByTier: map[string]int{"cpu": 0}},
			}, normalizeZeroTier(got, "cpu"))
			continue
		}
		assertPodMatches(t, map[string]kvcache.PodMatch{
			pod: {WeightedScore: 0.8 * float64(span), MatchedBlocks: span, ConfirmedBlocks: span, BlocksByTier: map[string]int{"cpu": span}},
		}, got)
	}

	// Direct Add with an explicit span (materialized path) must agree.
	matIdx, err := kvblock.NewInMemoryIndex(&kvblock.InMemoryIndexConfig{Size: 1 << 12, PodCacheSize: 256})
	require.NoError(t, err)
	for i, key := range keys {
		cpu.RetrievalOffset = i
		require.NoError(t, matIdx.Add(ctx, nil, []kvblock.BlockHash{key}, []kvblock.PodEntry{cpu}))
	}
	got, err := newMaterializedMatcher(matIdx, kvcache.DefaultKVCacheBackendConfig()).MatchBlockKeys(ctx, keys[:2], nil)
	require.NoError(t, err)
	assertPodMatches(t, map[string]kvcache.PodMatch{
		pod: {WeightedScore: 0, MatchedBlocks: 0, ConfirmedBlocks: 0, BlocksByTier: map[string]int{"cpu": 0}},
	}, normalizeZeroTier(got, "cpu"))
}

// TestMatchBlockKeysRetrievalSpanGPURetainedWhenCPUPartial ensures independent
// GPU blocks still score when a covering CPU chunk is only partially matched.
func TestMatchBlockKeysRetrievalSpanGPURetainedWhenCPUPartial(t *testing.T) {
	ctx := context.Background()
	pod := "pod-mixed"
	keys := []kvblock.BlockHash{10, 20, 30, 40}

	indexer, idx := newMatcher(t, kvcache.DefaultKVCacheBackendConfig())
	for i, key := range keys {
		require.NoError(t, idx.Add(ctx, nil, []kvblock.BlockHash{key}, []kvblock.PodEntry{
			{PodIdentifier: pod, DeviceTier: "gpu"},
			{PodIdentifier: pod, DeviceTier: "cpu", RetrievalSpan: 4, RetrievalOffset: i},
		}))
	}

	got, err := indexer.MatchBlockKeys(ctx, keys[:2], nil)
	require.NoError(t, err)
	assertPodMatches(t, map[string]kvcache.PodMatch{
		pod: {
			WeightedScore:   2.0, // gpu weight 1.0 per key
			MatchedBlocks:   2,
			ConfirmedBlocks: 2,
			BlocksByTier:    map[string]int{"gpu": 2, "cpu": 0},
		},
	}, normalizeZeroTier(got, "cpu"))

	got, err = indexer.MatchBlockKeys(ctx, keys, nil)
	require.NoError(t, err)
	assertPodMatches(t, map[string]kvcache.PodMatch{
		pod: {
			WeightedScore:   4.0,
			MatchedBlocks:   4,
			ConfirmedBlocks: 4,
			BlocksByTier:    map[string]int{"gpu": 4, "cpu": 4},
		},
	}, got)
}

// TestMatchBlockKeysRetrievalSpanMidUnitSpan1HoldKeepsUncredited covers the
// case where a span-1 hold (e.g. speculative) appears while a multi-canonical
// CPU unit is still in progress: earlier deferred keys must remain credit-able
// when the unit completes.
func TestMatchBlockKeysRetrievalSpanMidUnitSpan1HoldKeepsUncredited(t *testing.T) {
	ctx := context.Background()
	pod := "pod-cpu-spec"
	keys := []kvblock.BlockHash{10, 20, 30, 40}

	indexer, idx := newMatcher(t, kvcache.DefaultKVCacheBackendConfig())
	for i, key := range keys {
		entries := []kvblock.PodEntry{{PodIdentifier: pod, DeviceTier: "cpu", RetrievalSpan: 4, RetrievalOffset: i}}
		if i == 2 {
			// Intermediate span-1 speculative hold must not wipe deferred CPU weights.
			entries = append(entries, kvblock.PodEntry{PodIdentifier: pod, DeviceTier: kvcache.SpeculativeTier})
		}
		require.NoError(t, idx.Add(ctx, nil, []kvblock.BlockHash{key}, entries))
	}

	got, err := indexer.MatchBlockKeys(ctx, keys, nil)
	require.NoError(t, err)
	assertPodMatches(t, map[string]kvcache.PodMatch{
		pod: {
			// Key 2 credits speculative weight 1.0 immediately; keys 0/1/3 flush
			// at 0.8 each when the CPU unit completes (key 2 is not double-counted).
			WeightedScore:   1.0 + 0.8*3,
			MatchedBlocks:   4,
			ConfirmedBlocks: 4, // cpu present on every key keeps the confirmed chain
			// Speculative appears mid-chain, so BlocksByTier omits it (tiers must
			// start on the first key); score/matched still credit the span-1 hold.
			BlocksByTier: map[string]int{"cpu": 4},
		},
	}, got)
}

// TestMatchBlockKeysRetrievalSpanSpeculativeBreakKeepsConfirmed covers a
// completed multi-canonical unit that must not resurrect ConfirmedBlocks when
// every key in the unit was speculative (confirmedAlive never becomes true).
func TestMatchBlockKeysRetrievalSpanSpeculativeBreakKeepsConfirmed(t *testing.T) {
	ctx := context.Background()
	pod := "pod-spec-unit"
	keys := []kvblock.BlockHash{10, 20, 30, 40}

	indexer, idx := newMatcher(t, kvcache.DefaultKVCacheBackendConfig())
	for i, key := range keys {
		// Speculative:true routes under SpeculativeTier (no confirmedSeen) while
		// RetrievalSpan still forms one multi-canonical unit.
		require.NoError(t, idx.Add(ctx, nil, []kvblock.BlockHash{key}, []kvblock.PodEntry{
			{PodIdentifier: pod, DeviceTier: "cpu", Speculative: true, RetrievalSpan: 4, RetrievalOffset: i},
		}))
	}

	got, err := indexer.MatchBlockKeys(ctx, keys, nil)
	require.NoError(t, err)
	assertPodMatches(t, map[string]kvcache.PodMatch{
		pod: {
			WeightedScore:   1.0 * 4,
			MatchedBlocks:   4,
			ConfirmedBlocks: 0, // must not jump to matched on unit completion
			BlocksByTier:    map[string]int{kvcache.SpeculativeTier: 4},
		},
	}, got)
}

// TestMatchBlockKeysRetrievalSpanStartsAfterFirstKey covers a multi-span tier
// that is absent from the first key. The unit still scores when it completes.
// BlocksByTier keeps only the tier that was present on the first key.
func TestMatchBlockKeysRetrievalSpanStartsAfterFirstKey(t *testing.T) {
	ctx := context.Background()
	pod := "pod-gpu-then-cpu"
	keys := []kvblock.BlockHash{10, 20, 30, 40, 50}

	indexer, idx := newMatcher(t, kvcache.DefaultKVCacheBackendConfig())
	require.NoError(t, idx.Add(ctx, nil, []kvblock.BlockHash{keys[0]}, []kvblock.PodEntry{
		{PodIdentifier: pod, DeviceTier: "gpu"},
	}))
	for i, key := range keys[1:] {
		require.NoError(t, idx.Add(ctx, nil, []kvblock.BlockHash{key}, []kvblock.PodEntry{
			{PodIdentifier: pod, DeviceTier: "cpu", RetrievalSpan: 4, RetrievalOffset: i},
		}))
	}

	got, err := indexer.MatchBlockKeys(ctx, keys[:3], nil)
	require.NoError(t, err)
	assertPodMatches(t, map[string]kvcache.PodMatch{
		pod: {WeightedScore: 1.0, MatchedBlocks: 1, ConfirmedBlocks: 1, BlocksByTier: map[string]int{"gpu": 1}},
	}, got)

	got, err = indexer.MatchBlockKeys(ctx, keys, nil)
	require.NoError(t, err)
	assertPodMatches(t, map[string]kvcache.PodMatch{
		pod: {
			WeightedScore:   1.0 + 0.8*4,
			MatchedBlocks:   5,
			ConfirmedBlocks: 5,
			BlocksByTier:    map[string]int{"gpu": 1},
		},
	}, got)
}

// TestMatchBlockKeysRetrievalSpanResumesAfterGap covers a tier that completes
// once, misses a key, then completes a later unit. The later unit scores.
// BlocksByTier stays at the first contiguous run.
func TestMatchBlockKeysRetrievalSpanResumesAfterGap(t *testing.T) {
	ctx := context.Background()
	pod := "pod-cpu-gap"
	keys := []kvblock.BlockHash{10, 20, 30, 40, 50, 60, 70, 80, 90}

	indexer, idx := newMatcher(t, kvcache.DefaultKVCacheBackendConfig())
	for i, key := range keys {
		entry := kvblock.PodEntry{PodIdentifier: pod, DeviceTier: "cpu", RetrievalSpan: 4, RetrievalOffset: i % 4}
		if i >= 5 {
			entry.RetrievalOffset = (i - 5) % 4
		}
		if i == 4 {
			entry = kvblock.PodEntry{PodIdentifier: pod, DeviceTier: "gpu"}
		}
		require.NoError(t, idx.Add(ctx, nil, []kvblock.BlockHash{key}, []kvblock.PodEntry{entry}))
	}

	got, err := indexer.MatchBlockKeys(ctx, keys, nil)
	require.NoError(t, err)
	assertPodMatches(t, map[string]kvcache.PodMatch{
		pod: {
			WeightedScore:   0.8*4 + 1.0 + 0.8*4,
			MatchedBlocks:   9,
			ConfirmedBlocks: 9,
			BlocksByTier:    map[string]int{"cpu": 4},
		},
	}, got)
}

// TestMatchBlockKeysRetrievalSpanDropsAbortedUnit covers an aborted multi-span
// unit whose weight must not be credited when a later unit of the same tier
// completes. The gap key is span-1, which is where the old pending check
// could not see past a non-empty uncredited slice.
func TestMatchBlockKeysRetrievalSpanDropsAbortedUnit(t *testing.T) {
	ctx := context.Background()
	pod := "pod-abort-span1"
	keys := []kvblock.BlockHash{10, 20, 30, 40, 50, 60}

	indexer, idx := newMatcher(t, kvcache.DefaultKVCacheBackendConfig())
	for i, key := range keys {
		entry := kvblock.PodEntry{PodIdentifier: pod, DeviceTier: "cpu", RetrievalSpan: 4, RetrievalOffset: i % 4}
		if i == 1 {
			entry = kvblock.PodEntry{PodIdentifier: pod, DeviceTier: "gpu"}
		}
		require.NoError(t, idx.Add(ctx, nil, []kvblock.BlockHash{key}, []kvblock.PodEntry{entry}))
	}

	got, err := indexer.MatchBlockKeys(ctx, keys, nil)
	require.NoError(t, err)
	// Key 0 is an unfinished CPU unit, so the prefix stops there even though
	// key 1 is an independent GPU hit. Later CPU keys are offsets 2,3,0,1 and
	// do not form one original unit.
	assertPodMatches(t, map[string]kvcache.PodMatch{
		pod: {
			WeightedScore:   0,
			MatchedBlocks:   0,
			ConfirmedBlocks: 0,
			BlocksByTier:    map[string]int{"cpu": 0},
		},
	}, normalizeZeroTier(got, "cpu"))
}

// TestMatchBlockKeysRetrievalSpanDropsAbortedUnitOnMultiGap is the same abort
// when the gap key itself belongs to a different multi-span unit, so the
// clear cannot hide in the span-1 branch.
func TestMatchBlockKeysRetrievalSpanDropsAbortedUnitOnMultiGap(t *testing.T) {
	ctx := context.Background()
	pod := "pod-abort-multi"
	keys := []kvblock.BlockHash{10, 20, 30, 40, 50}

	indexer, idx := newMatcher(t, kvcache.DefaultKVCacheBackendConfig())
	require.NoError(t, idx.Add(ctx, nil, []kvblock.BlockHash{keys[0]}, []kvblock.PodEntry{
		{PodIdentifier: pod, DeviceTier: "cpu", RetrievalSpan: 4, RetrievalOffset: 0},
	}))
	for i, key := range keys[1:] {
		require.NoError(t, idx.Add(ctx, nil, []kvblock.BlockHash{key}, []kvblock.PodEntry{
			{PodIdentifier: pod, DeviceTier: "gpu", RetrievalSpan: 4, RetrievalOffset: i + 1},
		}))
	}

	got, err := indexer.MatchBlockKeys(ctx, keys, nil)
	require.NoError(t, err)
	// GPU offsets start at 1, so the original GPU unit never completes and
	// the unfinished CPU key keeps the matched prefix at zero.
	assertPodMatches(t, map[string]kvcache.PodMatch{
		pod: {
			WeightedScore:   0,
			MatchedBlocks:   0,
			ConfirmedBlocks: 0,
			BlocksByTier:    map[string]int{"cpu": 0},
		},
	}, normalizeZeroTier(got, "cpu"))
}

// TestMatchBlockKeysRetrievalSpanShorterUnitCompletesFirst credits keys as soon
// as one of the overlapping units finishes, and does not credit them again
// when the longer unit finishes.
func TestMatchBlockKeysRetrievalSpanShorterUnitCompletesFirst(t *testing.T) {
	ctx := context.Background()
	pod := "pod-overlap"
	keys := []kvblock.BlockHash{10, 20, 30, 40}

	indexer, idx := newMatcher(t, kvcache.DefaultKVCacheBackendConfig())
	for i, key := range keys {
		entries := []kvblock.PodEntry{{PodIdentifier: pod, DeviceTier: "gpu", RetrievalSpan: 4, RetrievalOffset: i}}
		if i < 2 {
			entries = append(entries, kvblock.PodEntry{PodIdentifier: pod, DeviceTier: "cpu", RetrievalSpan: 2, RetrievalOffset: i})
		}
		require.NoError(t, idx.Add(ctx, nil, []kvblock.BlockHash{key}, entries))
	}

	got, err := indexer.MatchBlockKeys(ctx, keys[:2], nil)
	require.NoError(t, err)
	assertPodMatches(t, map[string]kvcache.PodMatch{
		pod: {
			WeightedScore:   1.6, // cpu 0.8; the unfinished gpu unit does not score
			MatchedBlocks:   2,
			ConfirmedBlocks: 2,
			BlocksByTier:    map[string]int{"gpu": 0, "cpu": 2},
		},
	}, normalizeZeroTier(got, "gpu"))

	got, err = indexer.MatchBlockKeys(ctx, keys, nil)
	require.NoError(t, err)
	assertPodMatches(t, map[string]kvcache.PodMatch{
		pod: {
			WeightedScore:   4.0,
			MatchedBlocks:   4,
			ConfirmedBlocks: 4,
			BlocksByTier:    map[string]int{"gpu": 4, "cpu": 2},
		},
	}, got)
}

// TestMatchBlockKeysRetrievalSpanTailOnly covers a storage tier whose
// retrieval span is greater than one. Another pod's primary chain must keep
// that storage unscored, the same rule as span-1 tail-only tiers. Storage
// alone still scores, and only once its unit completes.
func TestMatchBlockKeysRetrievalSpanTailOnly(t *testing.T) {
	ctx := context.Background()
	keys := []kvblock.BlockHash{10, 20, 30, 40}
	gpu := kvblock.PodEntry{PodIdentifier: "gpu-pod", DeviceTier: "gpu"}
	storage := kvblock.PodEntry{PodIdentifier: "disk-pod", DeviceTier: "storage", RetrievalSpan: 4}

	indexer, idx := newMatcher(t, tailOnlyBackends())
	for i, key := range keys {
		storage.RetrievalOffset = i
		require.NoError(t, idx.Add(ctx, nil, []kvblock.BlockHash{key}, []kvblock.PodEntry{gpu, storage}))
	}

	got, err := indexer.MatchBlockKeys(ctx, keys[:2], nil)
	require.NoError(t, err)
	assertPodMatches(t, map[string]kvcache.PodMatch{
		"gpu-pod":  {WeightedScore: 2.0, MatchedBlocks: 2, ConfirmedBlocks: 2, BlocksByTier: map[string]int{"gpu": 2}},
		"disk-pod": {WeightedScore: 0, MatchedBlocks: 0, ConfirmedBlocks: 0, BlocksByTier: map[string]int{"storage": 0}},
	}, got)

	got, err = indexer.MatchBlockKeys(ctx, keys, nil)
	require.NoError(t, err)
	assertPodMatches(t, map[string]kvcache.PodMatch{
		"gpu-pod":  {WeightedScore: 4.0, MatchedBlocks: 4, ConfirmedBlocks: 4, BlocksByTier: map[string]int{"gpu": 4}},
		"disk-pod": {WeightedScore: 0, MatchedBlocks: 4, ConfirmedBlocks: 4, BlocksByTier: map[string]int{"storage": 4}},
	}, got)

	storageOnly, storageIdx := newMatcher(t, tailOnlyBackends())
	for i, key := range keys {
		storage.RetrievalOffset = i
		require.NoError(t, storageIdx.Add(ctx, nil, []kvblock.BlockHash{key}, []kvblock.PodEntry{storage}))
	}
	got, err = storageOnly.MatchBlockKeys(ctx, keys[:3], nil)
	require.NoError(t, err)
	assertPodMatches(t, map[string]kvcache.PodMatch{
		"disk-pod": {WeightedScore: 0, MatchedBlocks: 0, ConfirmedBlocks: 0, BlocksByTier: map[string]int{"storage": 0}},
	}, got)
	got, err = storageOnly.MatchBlockKeys(ctx, keys, nil)
	require.NoError(t, err)
	assertPodMatches(t, map[string]kvcache.PodMatch{
		"disk-pod": {WeightedScore: 2.4, MatchedBlocks: 4, ConfirmedBlocks: 4, BlocksByTier: map[string]int{"storage": 4}},
	}, got)
}

// normalizeZeroTier ensures a missing tier is present as 0 so assertPodMatches
// can compare partial-credit cases where the matcher omits empty tiers.
// TestMatchBlockKeysUnfinishedPrimaryLetsStorageScore covers an unfinished
// GPU unit. The GPU pod cannot serve the prefix, so an independent storage
// pod must still score.
func TestMatchBlockKeysUnfinishedPrimaryLetsStorageScore(t *testing.T) {
	ctx := context.Background()
	keys := []kvblock.BlockHash{10, 20, 30, 40}
	indexer, idx := newMatcher(t, tailOnlyBackends())
	for i, key := range keys {
		require.NoError(t, idx.Add(ctx, nil, []kvblock.BlockHash{key}, []kvblock.PodEntry{
			{PodIdentifier: "gpu-pod", DeviceTier: "gpu", RetrievalSpan: 4, RetrievalOffset: i},
			{PodIdentifier: "disk-pod", DeviceTier: "storage"},
		}))
	}

	got, err := indexer.MatchBlockKeys(ctx, keys[:2], nil)
	require.NoError(t, err)
	assertPodMatches(t, map[string]kvcache.PodMatch{
		"gpu-pod":  {WeightedScore: 0, MatchedBlocks: 0, ConfirmedBlocks: 0, BlocksByTier: map[string]int{"gpu": 0}},
		"disk-pod": {WeightedScore: 1.2, MatchedBlocks: 2, ConfirmedBlocks: 2, BlocksByTier: map[string]int{"storage": 2}},
	}, got)
}

// TestMatchBlockKeysStorageUnitKeepsPerKeyTailOnly scores a completed storage
// unit with the tail-only eligibility of each key, not the eligibility of the
// completion key.
func TestMatchBlockKeysStorageUnitKeepsPerKeyTailOnly(t *testing.T) {
	ctx := context.Background()
	keys := []kvblock.BlockHash{10, 20, 30, 40}
	indexer, idx := newMatcher(t, tailOnlyBackends())
	for i, key := range keys {
		entries := []kvblock.PodEntry{{PodIdentifier: "disk-pod", DeviceTier: "storage", RetrievalSpan: 4, RetrievalOffset: i}}
		if i < 2 {
			entries = append(entries, kvblock.PodEntry{PodIdentifier: "gpu-pod", DeviceTier: "gpu"})
		}
		require.NoError(t, idx.Add(ctx, nil, []kvblock.BlockHash{key}, entries))
	}

	got, err := indexer.MatchBlockKeys(ctx, keys, nil)
	require.NoError(t, err)
	assertPodMatches(t, map[string]kvcache.PodMatch{
		"gpu-pod":  {WeightedScore: 2, MatchedBlocks: 2, ConfirmedBlocks: 2, BlocksByTier: map[string]int{"gpu": 2}},
		"disk-pod": {WeightedScore: 1.2, MatchedBlocks: 4, ConfirmedBlocks: 4, BlocksByTier: map[string]int{"storage": 4}},
	}, got)
}

// TestMatchBlockKeysRetrievalUnitDoesNotJoinFragments rejects a unit assembled
// from the tail of one retrieval unit and the head of the next.
func TestMatchBlockKeysRetrievalUnitDoesNotJoinFragments(t *testing.T) {
	ctx := context.Background()
	pod := "pod-frag"
	keys := []kvblock.BlockHash{10, 20, 30, 40, 50, 60, 70, 80}
	indexer, idx := newMatcher(t, kvcache.DefaultKVCacheBackendConfig())
	for i, key := range keys {
		entries := []kvblock.PodEntry{{PodIdentifier: pod, DeviceTier: "cpu", RetrievalSpan: 4, RetrievalOffset: i % 4}}
		if i == 0 {
			entries = []kvblock.PodEntry{{PodIdentifier: pod, DeviceTier: "gpu"}}
		}
		require.NoError(t, idx.Add(ctx, nil, []kvblock.BlockHash{key}, entries))
	}

	got, err := indexer.MatchBlockKeys(ctx, keys, nil)
	require.NoError(t, err)
	assertPodMatches(t, map[string]kvcache.PodMatch{
		pod: {WeightedScore: 1, MatchedBlocks: 1, ConfirmedBlocks: 1, BlocksByTier: map[string]int{"gpu": 1, "cpu": 0}},
	}, normalizeZeroTier(got, "cpu"))
}

// TestMatchBlockKeysHintDoesNotConfirmUnfinishedUnit keeps speculative coverage
// out of ConfirmedBlocks while a CPU unit is unfinished.
func TestMatchBlockKeysHintDoesNotConfirmUnfinishedUnit(t *testing.T) {
	ctx := context.Background()
	pod := "pod-hint"
	keys := []kvblock.BlockHash{10, 20}
	indexer, idx := newMatcher(t, kvcache.DefaultKVCacheBackendConfig())
	for i, key := range keys {
		require.NoError(t, idx.Add(ctx, nil, []kvblock.BlockHash{key}, []kvblock.PodEntry{
			{PodIdentifier: pod, DeviceTier: "cpu", RetrievalSpan: 4, RetrievalOffset: i},
			{PodIdentifier: pod, DeviceTier: "cpu", Speculative: true},
		}))
	}

	got, err := indexer.MatchBlockKeys(ctx, keys, nil)
	require.NoError(t, err)
	assertPodMatches(t, map[string]kvcache.PodMatch{
		pod: {WeightedScore: 2, MatchedBlocks: 2, ConfirmedBlocks: 0, BlocksByTier: map[string]int{"cpu": 0, kvcache.SpeculativeTier: 2}},
	}, normalizeZeroTier(got, "cpu"))
}

// TestMatchBlockKeysMatchedPrefixStopsAtGap keeps MatchedBlocks a prefix
// length when a later key is reusable and an earlier key is not.
func TestMatchBlockKeysMatchedPrefixStopsAtGap(t *testing.T) {
	ctx := context.Background()
	pod := "pod-gap"
	keys := []kvblock.BlockHash{10, 20}
	indexer, idx := newMatcher(t, kvcache.DefaultKVCacheBackendConfig())
	require.NoError(t, idx.Add(ctx, nil, []kvblock.BlockHash{keys[0]}, []kvblock.PodEntry{
		{PodIdentifier: pod, DeviceTier: "cpu", RetrievalSpan: 4, RetrievalOffset: 0},
	}))
	require.NoError(t, idx.Add(ctx, nil, []kvblock.BlockHash{keys[1]}, []kvblock.PodEntry{
		{PodIdentifier: pod, DeviceTier: "gpu"},
	}))

	got, err := indexer.MatchBlockKeys(ctx, keys, nil)
	require.NoError(t, err)
	assertPodMatches(t, map[string]kvcache.PodMatch{
		pod: {WeightedScore: 0, MatchedBlocks: 0, ConfirmedBlocks: 0, BlocksByTier: map[string]int{"gpu": 0, "cpu": 0}},
	}, normalizeZeroTier(got, "gpu", "cpu"))
}

// TestMatchBlockKeysMixedSpanGroupsAreOrderIndependent keeps a span-1 group
// even when a span-4 group of the same pod and tier is listed first.
func TestMatchBlockKeysMixedSpanGroupsAreOrderIndependent(t *testing.T) {
	ctx := context.Background()
	pod := "pod-mixed-span"
	key := kvblock.BlockHash(10)
	span4 := kvblock.PodEntry{PodIdentifier: pod, DeviceTier: "gpu", RetrievalSpan: 4, HasGroup: true, GroupIdx: 0}
	span1 := kvblock.PodEntry{PodIdentifier: pod, DeviceTier: "gpu", HasGroup: true, GroupIdx: 1}

	for _, entries := range [][]kvblock.PodEntry{{span4, span1}, {span1, span4}} {
		indexer, idx := newMatcher(t, kvcache.DefaultKVCacheBackendConfig())
		require.NoError(t, idx.Add(ctx, nil, []kvblock.BlockHash{key}, entries))
		got, err := indexer.MatchBlockKeys(ctx, []kvblock.BlockHash{key}, nil)
		require.NoError(t, err)
		assertPodMatches(t, map[string]kvcache.PodMatch{
			pod: {WeightedScore: 1, MatchedBlocks: 1, ConfirmedBlocks: 1, BlocksByTier: map[string]int{"gpu": 1}},
		}, got)
	}
}

func normalizeZeroTier(got map[string]kvcache.PodMatch, tiers ...string) map[string]kvcache.PodMatch {
	out := make(map[string]kvcache.PodMatch, len(got))
	for pod, m := range got {
		byTier := m.BlocksByTier
		if byTier == nil {
			byTier = map[string]int{}
		} else {
			cp := make(map[string]int, len(byTier)+len(tiers))
			for k, v := range byTier {
				cp[k] = v
			}
			byTier = cp
		}
		for _, tier := range tiers {
			if _, ok := byTier[tier]; !ok {
				byTier[tier] = 0
			}
		}
		m.BlocksByTier = byTier
		out[pod] = m
	}
	return out
}
