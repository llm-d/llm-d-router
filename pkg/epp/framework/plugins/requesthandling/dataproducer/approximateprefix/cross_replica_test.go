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

package approximateprefix

import (
	"bytes"
	"context"
	"encoding/gob"
	"testing"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
)

// stubSyncerPlugin satisfies plugin.Plugin so tests can mark a CrossReplicaSyncer
// as configured without exercising Redis.
type stubSyncerPlugin struct{}

func (stubSyncerPlugin) TypedName() plugin.TypedName {
	return plugin.TypedName{Type: "test-syncer", Name: "test"}
}

func testHandleWithSyncer() plugin.Handle {
	h := plugin.NewEppHandle(context.Background(), nil, plugin.WithMetricsRecorder(prometheus.NewRegistry()))
	h.SetCrossReplicaSyncer(stubSyncerPlugin{})
	return h
}

func TestRecentWindowCapAndSlide(t *testing.T) {
	w := newRecentWindow(3)
	w.record("ep", []blockHash{1, 2, 3, 4, 5})
	require.Equal(t, [][]blockHash{{1, 2, 3}}, w.snapshot("ep"), "oversized prompt head-capped")

	w.record("ep", []blockHash{6, 7})
	require.Equal(t, [][]blockHash{{6, 7}}, w.snapshot("ep"), "oldest whole prompt dropped to fit cap")
	require.Equal(t, [][]blockHash{{6, 7}}, w.snapshot("ep"), "snapshot must not clear")

	w.forget("ep")
	require.Nil(t, w.snapshot("ep"))
}

func TestRecentWindowKeepsPromptBoundaries(t *testing.T) {
	w := newRecentWindow(5)
	w.record("ep", []blockHash{1, 2})
	w.record("ep", []blockHash{3, 4})
	require.Equal(t, [][]blockHash{{1, 2}, {3, 4}}, w.snapshot("ep"))

	w.record("ep", []blockHash{5, 6})
	require.Equal(t, [][]blockHash{{3, 4}, {5, 6}}, w.snapshot("ep"),
		"drop oldest prompt when total exceeds max")
}

func TestRecentWindowRemovePrompt(t *testing.T) {
	w := newRecentWindow(10)
	w.record("ep", []blockHash{1, 2})
	w.record("ep", []blockHash{3, 4})
	w.removePrompt("ep", []blockHash{3, 4})
	require.Equal(t, [][]blockHash{{1, 2}}, w.snapshot("ep"), "removed prompt leaves the window")

	// A recording head-capped to the window's max is matched by its full hashes.
	capped := newRecentWindow(3)
	capped.record("ep", []blockHash{1, 2, 3, 4, 5})
	require.Equal(t, [][]blockHash{{1, 2, 3}}, capped.snapshot("ep"))
	capped.removePrompt("ep", []blockHash{1, 2, 3, 4, 5})
	require.Nil(t, capped.snapshot("ep"), "capped recording removed by full hashes")

	// Removing an unknown prompt, or from an unknown endpoint, is a no-op.
	w.removePrompt("ep", []blockHash{99})
	w.removePrompt("other", []blockHash{1, 2})
	require.Equal(t, [][]blockHash{{1, 2}}, w.snapshot("ep"))
}

// windowSlots returns the content slots of "ep", including empty withdrawn
// prompts, and the generation of the first element.
func windowSlots(w *recentWindow) ([][]blockHash, uint64) {
	w.mu.Lock()
	defer w.mu.Unlock()
	buf := w.pending["ep"]
	if buf == nil {
		return nil, 0
	}
	var prompts [][]blockHash
	for _, slot := range buf.slots[buf.start:] {
		if slot.drop {
			continue
		}
		if len(slot.hashes) == 0 {
			prompts = append(prompts, nil)
			continue
		}
		prompts = append(prompts, uint64sToBlockHashes(slot.hashes))
	}
	return prompts, buf.base
}

func TestRecentWindowGenerationAdvancesWithTrimmedPrompts(t *testing.T) {
	w := newRecentWindow(4)
	w.record("ep", []blockHash{1, 2})
	w.record("ep", []blockHash{3})
	prompts, base := windowSlots(w)
	require.Equal(t, [][]blockHash{{1, 2}, {3}}, prompts)
	require.Zero(t, base)

	w.record("ep", []blockHash{4, 5, 6})
	prompts, base = windowSlots(w)
	require.Equal(t, [][]blockHash{{3}, {4, 5, 6}}, prompts)
	require.Equal(t, uint64(1), base, "generation 1 still names prompt {3}")

	prevTip := w.sequenced("ep").SequenceTip()
	w.forget("ep")
	_, base = windowSlots(w)
	require.Zero(t, base)
	require.Zero(t, w.sequenced("ep").SequenceBase())

	w.record("ep", []blockHash{7})
	_, base = windowSlots(w)
	require.Equal(t, prevTip, base, "recreated endpoint advances past forgotten tip")
}

func TestRecentWindowRemovePromptKeepsLaterGenerations(t *testing.T) {
	w := newRecentWindow(10)
	w.record("ep", []blockHash{1, 2})
	w.record("ep", []blockHash{3, 4})
	w.record("ep", []blockHash{5, 6})
	w.removePrompt("ep", []blockHash{3, 4})
	prompts, base := windowSlots(w)
	require.Equal(t, [][]blockHash{{1, 2}, nil, {5, 6}}, prompts)
	require.Zero(t, base, "a withdrawn slot that is not oldest keeps its generation")
	require.Equal(t, [][]blockHash{{1, 2}, {5, 6}}, w.snapshot("ep"))
	set := w.sequenced("ep")
	require.Equal(t, uint64(4), set.SequenceTip())
	require.Equal(t, 9, set.ElementSize(3))
}

func TestRecentWindowRemoveOldestDropsLeadingSlot(t *testing.T) {
	w := newRecentWindow(10)
	w.record("ep", []blockHash{1, 2})
	w.record("ep", []blockHash{3, 4})
	w.record("ep", []blockHash{5, 6})
	w.removePrompt("ep", []blockHash{1, 2})
	prompts, base := windowSlots(w)
	require.Equal(t, [][]blockHash{{3, 4}, {5, 6}}, prompts)
	require.Equal(t, uint64(1), base, "generation 1 still names prompt {3, 4}")
	set := w.sequenced("ep")
	require.Equal(t, uint64(3), set.SequenceTip(), "dropping leading slot omits redundant retraction")
}

func TestRecentWindowWithdrawalsStayWithinCap(t *testing.T) {
	const maxSlots = 4
	w := newRecentWindow(maxSlots)
	w.record("ep", []blockHash{1})
	var tip uint64
	for i := range 30 {
		h := []blockHash{blockHash(100 + i)}
		w.record("ep", h)
		w.removePrompt("ep", h)
		win := w.pending["ep"]
		require.LessOrEqual(t, len(win.slots)-win.start, maxSlots)
		set := w.sequenced("ep")
		require.GreaterOrEqual(t, set.SequenceTip(), tip)
		tip = set.SequenceTip()
		require.LessOrEqual(t, int(set.SequenceTip()-set.SequenceBase()), maxSlots)
	}
}

func TestCrossReplicaMergeLetsPeerMatch(t *testing.T) {
	syncOn := true
	cfg := defaultConfig
	cfg.SyncCrossReplicaState = &syncOn
	cfg.AutoTune = false
	cfg.BlockSizeTokens = 64
	cfg.MaxSyncedTokens = 64 * 64 // 64 hashes at BlockSizeTokens=64
	cfg.LRUCapacityPerServer = 100

	ctx := context.Background()
	producerA, err := newDataProducer(ctx, ApproxPrefixCachePluginType, cfg, testHandleWithSyncer())
	require.NoError(t, err)
	producerB, err := newDataProducer(ctx, ApproxPrefixCachePluginType, cfg, testHandleWithSyncer())
	require.NoError(t, err)

	podID := k8stypes.NamespacedName{Namespace: "ns", Name: "decode-0"}
	endpointID := podID.String()
	pod := server{ServerID: ServerID(podID), NumOfGPUBlocks: 100}
	hashes := []blockHash{101, 102, 103}

	producerA.indexerInst.Add(hashes, pod)
	producerA.recent.record(endpointID, hashes)

	specA := producerA.CrossReplicaState()
	require.False(t, specA.SyncDisabled)
	localA := specA.Read(endpointID)
	agg := specA.Aggregate([]any{localA})
	set, ok := agg.(*attrprefix.PrefixHashSet)
	require.True(t, ok)
	require.Equal(t, [][]uint64{{101, 102, 103}}, set.Prompts)

	ep := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: podID},
		fwkdl.NewMetrics(),
		fwkdl.NewAttributes(),
	)
	// Mimic redis-syncer Get: Aggregate(live local, peer aggregate).
	ep.Put(producerB.syncHashDK, &fwkdl.DynamicAttribute{
		Get: func() fwkdl.Cloneable {
			return producerB.CrossReplicaState().Aggregate([]any{
				producerB.CrossReplicaState().Read(endpointID),
				set,
			}).(fwkdl.Cloneable)
		},
	})

	candidates := []ServerID{ServerID(podID)}
	require.Equal(t, []int{0}, producerB.indexerInst.MatchLongestPrefix(hashes, candidates))
	require.NoError(t, producerB.mergeRemoteHashes(t.Context(), []fwksched.Endpoint{ep}))
	require.Equal(t, []int{3}, producerB.indexerInst.MatchLongestPrefix(hashes, candidates))

	// Merged hashes must not enter B's recent window (no echo).
	require.Nil(t, producerB.recent.snapshot(endpointID))
}

func TestMergeRemoteHashesPreservesPromptBoundaries(t *testing.T) {
	syncOn := true
	cfg := defaultConfig
	cfg.SyncCrossReplicaState = &syncOn
	cfg.AutoTune = false
	cfg.BlockSizeTokens = 64
	cfg.LRUCapacityPerServer = 2

	producer, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandleWithSyncer())
	require.NoError(t, err)

	podID := k8stypes.NamespacedName{Namespace: "ns", Name: "decode-0"}
	ep := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: podID},
		fwkdl.NewMetrics(),
		fwkdl.NewAttributes(),
	)
	// Two prompts of two hashes each. A flat Add would insert oldest-first at
	// the end and keep only the old pair under capacity 2; per-prompt Add keeps
	// the newest prompt.
	ep.Put(producer.syncHashDK, &attrprefix.PrefixHashSet{
		Prompts: [][]uint64{{1, 2}, {3, 4}},
	})

	require.NoError(t, producer.mergeRemoteHashes(t.Context(), []fwksched.Endpoint{ep}))
	candidates := []ServerID{ServerID(podID)}
	require.Equal(t, []int{0}, producer.indexerInst.MatchLongestPrefix([]blockHash{1, 2}, candidates),
		"older prompt should be evicted under tight LRU")
	require.Equal(t, []int{2}, producer.indexerInst.MatchLongestPrefix([]blockHash{3, 4}, candidates),
		"newest prompt must survive when merged with prompt boundaries")
}

func TestMergeRemoteHashesAddsPeerPromptsOnce(t *testing.T) {
	syncOn := true
	cfg := defaultConfig
	cfg.SyncCrossReplicaState = &syncOn
	cfg.AutoTune = false
	cfg.BlockSizeTokens = 64
	cfg.LRUCapacityPerServer = 2

	producer, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandleWithSyncer())
	require.NoError(t, err)

	podID := k8stypes.NamespacedName{Namespace: "ns", Name: "decode-0"}
	ep := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: podID},
		fwkdl.NewMetrics(),
		fwkdl.NewAttributes(),
	)
	ep.Put(producer.syncHashDK, &attrprefix.PrefixHashSet{
		Prompts: [][]uint64{{1, 2}, {3, 4}},
	})
	candidates := []ServerID{ServerID(podID)}

	require.NoError(t, producer.mergeRemoteHashes(t.Context(), []fwksched.Endpoint{ep}))
	require.Equal(t, []int{2}, producer.indexerInst.MatchLongestPrefix([]blockHash{3, 4}, candidates))

	// Seed a local prompt that a re-Add of the peer window would evict under
	// capacity 2. A second merge must not LRU-touch the peer prompts.
	producer.indexerInst.Add([]blockHash{9, 10}, server{ServerID: ServerID(podID), NumOfGPUBlocks: 2})
	require.Equal(t, []int{2}, producer.indexerInst.MatchLongestPrefix([]blockHash{9, 10}, candidates))

	require.NoError(t, producer.mergeRemoteHashes(t.Context(), []fwksched.Endpoint{ep}))
	require.Equal(t, []int{2}, producer.indexerInst.MatchLongestPrefix([]blockHash{9, 10}, candidates),
		"re-merge must not re-Add peer prompts and evict newer local entries")
}

func TestMergeRemoteHashesPrunesRememberedPeerKeys(t *testing.T) {
	syncOn := true
	cfg := defaultConfig
	cfg.SyncCrossReplicaState = &syncOn
	cfg.AutoTune = false
	cfg.BlockSizeTokens = 64
	cfg.LRUCapacityPerServer = 2

	producer, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandleWithSyncer())
	require.NoError(t, err)

	podID := k8stypes.NamespacedName{Namespace: "ns", Name: "decode-0"}
	ep := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: podID},
		fwkdl.NewMetrics(),
		fwkdl.NewAttributes(),
	)
	candidates := []ServerID{ServerID(podID)}
	endpointID := podID.String()

	ep.Put(producer.syncHashDK, &attrprefix.PrefixHashSet{
		Prompts: [][]uint64{{1, 2}, {3, 4}},
	})
	require.NoError(t, producer.mergeRemoteHashes(t.Context(), []fwksched.Endpoint{ep}))
	require.Equal(t, 2, peerMergedSize(t, producer, endpointID))
	require.Equal(t, []int{0}, producer.indexerInst.MatchLongestPrefix([]blockHash{1, 2}, candidates),
		"setup: older peer prompt already LRU-evicted under capacity 2")

	// Peer window slides to only {3,4}. Remembered keys must shrink so {1,2}
	// can be treated as novel if it returns.
	ep.Put(producer.syncHashDK, &attrprefix.PrefixHashSet{
		Prompts: [][]uint64{{3, 4}},
	})
	require.NoError(t, producer.mergeRemoteHashes(t.Context(), []fwksched.Endpoint{ep}))
	require.Equal(t, 1, peerMergedSize(t, producer, endpointID),
		"remembered peer keys must prune to the active sync window")

	ep.Put(producer.syncHashDK, &attrprefix.PrefixHashSet{
		Prompts: [][]uint64{{1, 2}},
	})
	require.NoError(t, producer.mergeRemoteHashes(t.Context(), []fwksched.Endpoint{ep}))
	require.Equal(t, 1, peerMergedSize(t, producer, endpointID))
	require.Equal(t, []int{2}, producer.indexerInst.MatchLongestPrefix([]blockHash{1, 2}, candidates),
		"prompt that left and re-entered the peer window must be re-indexed")
}

func peerMergedSize(t *testing.T, producer *dataProducer, endpointID string) int {
	t.Helper()
	v, ok := producer.peerMerged.Load(endpointID)
	require.True(t, ok, "expected peerMerged entry for %s", endpointID)
	s := v.(*mergedKeySet)
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.keys)
}

func TestMergeRemoteHashesSkipsUnchangedDigest(t *testing.T) {
	syncOn := true
	cfg := defaultConfig
	cfg.SyncCrossReplicaState = &syncOn
	cfg.AutoTune = false
	cfg.BlockSizeTokens = 64
	cfg.LRUCapacityPerServer = 100

	producer, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandleWithSyncer())
	require.NoError(t, err)

	podID := k8stypes.NamespacedName{Namespace: "ns", Name: "decode-0"}
	ep := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: podID},
		fwkdl.NewMetrics(),
		fwkdl.NewAttributes(),
	)
	endpointID := podID.String()
	prompts := [][]uint64{{1, 2, 3}, {4, 5}}
	ep.Put(producer.syncHashDK, &attrprefix.PrefixHashSet{Prompts: prompts})

	require.NoError(t, producer.mergeRemoteHashes(t.Context(), []fwksched.Endpoint{ep}))
	require.True(t, producer.peerMergedDigestMatches(endpointID, (&attrprefix.PrefixHashSet{Prompts: prompts}).ContentDigest()))

	// Same content, new slice: digest match must skip without clearing keys.
	ep.Put(producer.syncHashDK, &attrprefix.PrefixHashSet{
		Prompts: [][]uint64{{1, 2, 3}, {4, 5}},
	})
	require.NoError(t, producer.mergeRemoteHashes(t.Context(), []fwksched.Endpoint{ep}))
	require.Equal(t, 2, peerMergedSize(t, producer, endpointID))

	ep.Put(producer.syncHashDK, &attrprefix.PrefixHashSet{
		Prompts: [][]uint64{{1, 2, 3}, {4, 5}, {6}},
	})
	require.NoError(t, producer.mergeRemoteHashes(t.Context(), []fwksched.Endpoint{ep}))
	require.Equal(t, 3, peerMergedSize(t, producer, endpointID),
		"content change must invalidate digest and merge the novel prompt")
}

func TestMergeRemoteHashesNoopWithoutSyncer(t *testing.T) {
	syncOn := true
	cfg := defaultConfig
	cfg.SyncCrossReplicaState = &syncOn
	cfg.AutoTune = false
	cfg.BlockSizeTokens = 64
	cfg.LRUCapacityPerServer = 100

	producer, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())
	require.NoError(t, err)
	require.False(t, producer.syncerActive())

	podID := k8stypes.NamespacedName{Namespace: "ns", Name: "decode-0"}
	ep := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: podID},
		fwkdl.NewMetrics(),
		fwkdl.NewAttributes(),
	)
	ep.Put(producer.syncHashDK, &attrprefix.PrefixHashSet{
		Prompts: [][]uint64{{1, 2, 3}},
	})
	require.NoError(t, producer.mergeRemoteHashes(t.Context(), []fwksched.Endpoint{ep}))
	require.Equal(t, []int{0}, producer.indexerInst.MatchLongestPrefix([]blockHash{1, 2, 3}, []ServerID{ServerID(podID)}),
		"merge must not run when no CrossReplicaSyncer is configured")
}

func TestCrossReplicaAggregate(t *testing.T) {
	for _, tc := range []struct {
		name     string
		budget   int
		replicas [][][]uint64
		want     [][]uint64
	}{
		{
			name:   "empty",
			budget: 1,
		},
		{
			name:     "one_hash_across_three_replicas",
			budget:   1,
			replicas: [][][]uint64{{{1}}, {{2}}, {{3}}},
			want:     [][]uint64{{1}},
		},
		{
			name:   "newest_first_round_robin_oldest_first_import",
			budget: 5,
			replicas: [][][]uint64{
				{{1}, {2}, {3}},
				{{4}, {5}, {6}},
				{{7}, {8}, {9}},
			},
			want: [][]uint64{{5}, {2}, {9}, {6}, {3}},
		},
		{
			name:   "oversized_prompt_stops_only_its_replica",
			budget: 4,
			replicas: [][][]uint64{
				{{1}, {2, 3}, {4}},
				{{5}, {6, 7}},
			},
			want: [][]uint64{{5}, {6, 7}, {4}},
		},
		{
			name:   "duplicate_consumes_no_budget",
			budget: 5,
			replicas: [][][]uint64{
				{{1}, {2, 3}},
				{{4, 5}, {2, 3}},
			},
			want: [][]uint64{{4, 5}, {1}, {2, 3}},
		},
		{
			name:   "distinct_prompts_with_same_final_hash",
			budget: 10,
			replicas: [][][]uint64{
				{{9}, {3, 1}, {2, 1}, {1}},
				{{4, 3, 1}, {3, 1}, {2, 1}, {1}},
			},
			want: [][]uint64{{4, 3, 1}, {9}, {3, 1}, {2, 1}, {1}},
		},
		{
			name:     "same_length_and_final_hash_different_middle",
			budget:   6,
			replicas: [][][]uint64{{{1, 2, 9}}, {{1, 3, 9}}},
			want:     [][]uint64{{1, 3, 9}, {1, 2, 9}},
		},
		{
			name:     "overlapping_prompts_fit",
			budget:   6,
			replicas: [][][]uint64{nil, {{1, 2, 3}}, {{3, 4}}},
			want:     [][]uint64{{3, 4}, {1, 2, 3}},
		},
		{
			name:     "empty_prompt_does_not_cost_a_turn",
			budget:   1,
			replicas: [][][]uint64{{{1}, nil}, {{2}}},
			want:     [][]uint64{{1}},
		},
		{
			name:   "oversized_duplicate_stops_before_older_prompts",
			budget: 3,
			replicas: [][][]uint64{
				{{1, 2}},
				{{3}, {1, 2}},
			},
			want: [][]uint64{{1, 2}},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := defaultConfig
			cfg.AutoTune = false
			cfg.BlockSizeTokens = 128
			cfg.MaxSyncedTokens = tc.budget * cfg.BlockSizeTokens
			producer, err := newDataProducer(t.Context(), ApproxPrefixCachePluginType, cfg, testHandleWithSyncer())
			require.NoError(t, err)
			values := make([]any, len(tc.replicas))
			for i, prompts := range tc.replicas {
				values[i] = &attrprefix.PrefixHashSet{Prompts: prompts}
			}
			got := producer.CrossReplicaState().Aggregate(values).(*attrprefix.PrefixHashSet)
			require.Equal(t, tc.want, got.Prompts)
		})
	}
}

func TestCrossReplicaAggregateAllocations(t *testing.T) {
	producer, err := newDataProducer(t.Context(), ApproxPrefixCachePluginType, defaultConfig, testHandleWithSyncer())
	require.NoError(t, err)
	spec := producer.CrossReplicaState()
	prompts := make([][]uint64, 256)
	for i := range prompts {
		prompts[i] = []uint64{1, uint64(i)}
	}
	values := []any{&attrprefix.PrefixHashSet{Prompts: prompts}}

	var got *attrprefix.PrefixHashSet
	allocs := testing.AllocsPerRun(10, func() {
		got = spec.Aggregate(values).(*attrprefix.PrefixHashSet)
	})
	require.Equal(t, prompts, got.Prompts)
	// Allow map and slice growth, but catch a second allocation per prompt.
	require.Less(t, allocs, 384.0)
}

func TestCrossReplicaAggregateLocalAndPeers(t *testing.T) {
	cfg := defaultConfig
	cfg.AutoTune = false
	cfg.BlockSizeTokens = 64
	cfg.MaxSyncedTokens = 3 * cfg.BlockSizeTokens
	producer, err := newDataProducer(t.Context(), ApproxPrefixCachePluginType, cfg, testHandleWithSyncer())
	require.NoError(t, err)

	spec := producer.CrossReplicaState()
	producer.recent.record("ns/decode-0", []blockHash{9, 8})
	local := spec.Read("ns/decode-0")
	onlyLocal := spec.Aggregate([]any{nil, (*attrprefix.PrefixHashSet)(nil), local}).(*attrprefix.PrefixHashSet)
	require.Equal(t, [][]uint64{{9, 8}}, onlyLocal.Prompts)
	onlyLocal.Prompts[0][0] = 0

	peers := spec.Aggregate([]any{
		&attrprefix.PrefixHashSet{Prompts: [][]uint64{{1}, {2}}},
		&attrprefix.PrefixHashSet{Prompts: [][]uint64{{3}}},
	}).(*attrprefix.PrefixHashSet)
	got := spec.Aggregate([]any{local, peers}).(*attrprefix.PrefixHashSet)
	require.Equal(t, [][]uint64{{2}, {9, 8}}, got.Prompts)
	got.Prompts[0][0] = 0
	require.Equal(t, [][]uint64{{1}, {3}, {2}}, peers.Prompts)
}

func TestReplicationAggregateCodecEquivalence(t *testing.T) {
	const endpoint = "ep"
	cfg := defaultConfig
	cfg.AutoTune = false
	cfg.BlockSizeTokens = defaultBlockSizeTokens
	cfg.MaxSyncedTokens = 16 * cfg.BlockSizeTokens
	producer, err := newDataProducer(t.Context(), ApproxPrefixCachePluginType, cfg, testHandleWithSyncer())
	require.NoError(t, err)
	spec := producer.CrossReplicaState()
	peer := newRecentWindow(16)
	producer.recent.record(endpoint, []blockHash{1, 2})
	producer.recent.record(endpoint, []blockHash{7, 8})
	peer.record(endpoint, []blockHash{1, 2})
	peer.record(endpoint, []blockHash{3, 4})
	peer.record(endpoint, []blockHash{5, 6})
	incremental := advancePeer(t, nil, peer.sequenced(endpoint))

	peer.removePrompt(endpoint, []blockHash{3, 4})
	peer.record(endpoint, []blockHash{9, 10})
	published := peer.sequenced(endpoint)
	incremental = advancePeer(t, incremental, published)

	var wire bytes.Buffer
	require.NoError(t, gob.NewEncoder(&wire).Encode(published))
	var full attrprefix.PrefixHashSet
	require.NoError(t, gob.NewDecoder(&wire).Decode(&full))

	local := spec.Read(endpoint)
	gotFull := spec.Aggregate([]any{local, &full}).(*attrprefix.PrefixHashSet)
	gotIncremental := spec.Aggregate([]any{local, incremental}).(*attrprefix.PrefixHashSet)
	want := [][]uint64{{5, 6}, {1, 2}, {9, 10}, {7, 8}}
	require.Equal(t, want, gotFull.Prompts)
	require.Equal(t, want, gotIncremental.Prompts)
}

func TestCrossReplicaDeclaresSyncHashKey(t *testing.T) {
	syncOn := true
	cfg := defaultConfig
	cfg.SyncCrossReplicaState = &syncOn
	cfg.AutoTune = false
	producer, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())
	require.NoError(t, err)

	_, ok := producer.Produces()[producer.syncHashDK]
	require.True(t, ok, "Produces must declare PrefixHashSet so Put is allowed")
	_, ok = producer.Consumes().Optional[producer.syncHashDK]
	require.True(t, ok, "Consumes must declare PrefixHashSet so mergeRemoteHashes Get is allowed")

	syncOff := false
	cfg.SyncCrossReplicaState = &syncOff
	localOnly, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())
	require.NoError(t, err)
	_, ok = localOnly.Produces()[localOnly.syncHashDK]
	require.False(t, ok)
	require.Nil(t, localOnly.Consumes().Optional)
}

func TestMergeRemoteHashesSkipsLocalOnlyWindow(t *testing.T) {
	syncOn := true
	cfg := defaultConfig
	cfg.SyncCrossReplicaState = &syncOn
	cfg.AutoTune = false
	cfg.BlockSizeTokens = 64
	cfg.LRUCapacityPerServer = 100
	producer, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandleWithSyncer())
	require.NoError(t, err)

	podID := k8stypes.NamespacedName{Namespace: "ns", Name: "decode-0"}
	endpointID := podID.String()
	hashes := []blockHash{201, 202, 203}
	producer.recent.record(endpointID, hashes)

	ep := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: podID},
		fwkdl.NewMetrics(),
		fwkdl.NewAttributes(),
	)
	// Syncer-less Extract shape: attribute is local Read only.
	ep.Put(producer.syncHashDK, &fwkdl.DynamicAttribute{
		Get: func() fwkdl.Cloneable {
			return producer.CrossReplicaState().Read(endpointID)
		},
	})

	require.NoError(t, producer.mergeRemoteHashes(t.Context(), []fwksched.Endpoint{ep}))
	require.Equal(t, []int{0}, producer.indexerInst.MatchLongestPrefix(hashes, []ServerID{ServerID(podID)}),
		"local-only attribute must not populate the indexer")
}

func TestExtractIgnoresStaleDelete(t *testing.T) {
	syncOn := true
	cfg := defaultConfig
	cfg.SyncCrossReplicaState = &syncOn
	cfg.AutoTune = false
	producer, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandleWithSyncer())
	require.NoError(t, err)

	podID := k8stypes.NamespacedName{Namespace: "ns", Name: "decode-0"}
	endpointID := podID.String()
	live := fwkdl.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: podID},
		fwkdl.NewMetrics(),
	)
	require.NoError(t, producer.Extract(context.Background(), fwkdl.EndpointEvent{
		Type:     fwkdl.EventAddOrUpdate,
		Endpoint: live,
	}))
	producer.recent.record(endpointID, []blockHash{1, 2, 3})

	stale := fwkdl.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: podID},
		fwkdl.NewMetrics(),
	)
	require.NoError(t, producer.Extract(context.Background(), fwkdl.EndpointEvent{
		Type:     fwkdl.EventDelete,
		Endpoint: stale,
	}))
	require.Equal(t, [][]blockHash{{1, 2, 3}}, producer.recent.snapshot(endpointID),
		"stale delete for a replaced endpoint must not clear the live recent window")

	require.NoError(t, producer.Extract(context.Background(), fwkdl.EndpointEvent{
		Type:     fwkdl.EventDelete,
		Endpoint: live,
	}))
	require.Nil(t, producer.recent.snapshot(endpointID))
}

func TestExtractDeleteDropsIndexerEntries(t *testing.T) {
	cfg := defaultConfig
	cfg.AutoTune = false
	producer, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())
	require.NoError(t, err)

	podID := k8stypes.NamespacedName{Namespace: "ns", Name: "decode-0"}
	serverID := ServerID(podID)
	hashes := []blockHash{1, 2, 3}
	live := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: podID}, fwkdl.NewMetrics())
	require.NoError(t, producer.Extract(context.Background(), fwkdl.EndpointEvent{
		Type:     fwkdl.EventAddOrUpdate,
		Endpoint: live,
	}))
	producer.indexerInst.Add(hashes, server{ServerID: serverID})

	stale := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: podID}, fwkdl.NewMetrics())
	require.NoError(t, producer.Extract(context.Background(), fwkdl.EndpointEvent{
		Type:     fwkdl.EventDelete,
		Endpoint: stale,
	}))
	require.Equal(t, []int{3}, producer.indexerInst.MatchLongestPrefix(hashes, []ServerID{serverID}),
		"stale delete for a replaced endpoint must not drop the live endpoint's entries")

	require.NoError(t, producer.Extract(context.Background(), fwkdl.EndpointEvent{
		Type:     fwkdl.EventDelete,
		Endpoint: live,
	}))
	require.NotContains(t, producer.indexerInst.Pods(), serverID)

	returning := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: podID}, fwkdl.NewMetrics())
	require.NoError(t, producer.Extract(context.Background(), fwkdl.EndpointEvent{
		Type:     fwkdl.EventAddOrUpdate,
		Endpoint: returning,
	}))
	require.Equal(t, []int{0}, producer.indexerInst.MatchLongestPrefix(hashes, []ServerID{serverID}),
		"an endpoint that returns under the same name must start without the deleted endpoint's entries")
}
