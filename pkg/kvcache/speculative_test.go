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
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/util/sets"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

const (
	hintPodA = "10.0.0.1:8080"
	hintPodB = "10.0.0.2:8080"
)

// Chains follow the matcher's rules: candidates are the pods hinted for the
// first key, and a chain ends at the first key its pod is not hinted for.
func TestSpeculativeIndexMatchChains(t *testing.T) {
	s := kvcache.NewSpeculativeIndex(time.Minute)
	s.Add([]kvblock.BlockHash{1, 2, 3}, hintPodA)
	s.Add([]kvblock.BlockHash{1, 2}, hintPodB)
	s.Add([]kvblock.BlockHash{9}, hintPodA)

	assert.Equal(t, map[string]int{hintPodA: 3, hintPodB: 2}, s.Match([]kvblock.BlockHash{1, 2, 3, 4}, nil))
	assert.Equal(t, map[string]int{hintPodA: 2, hintPodB: 1}, s.Match([]kvblock.BlockHash{2, 3}, nil))
	assert.Equal(t, map[string]int{hintPodA: 1}, s.Match([]kvblock.BlockHash{9, 5}, nil))
	assert.Nil(t, s.Match([]kvblock.BlockHash{5, 1}, nil))
	assert.Nil(t, s.Match(nil, nil))
	assert.Equal(t, 4, s.Len())
}

func TestSpeculativeIndexMatchPodFilter(t *testing.T) {
	s := kvcache.NewSpeculativeIndex(time.Minute)
	keys := []kvblock.BlockHash{1, 2, 3}
	s.Add(keys, hintPodA)
	s.Add(keys, hintPodB)

	assert.Equal(t, map[string]int{hintPodB: 3}, s.Match(keys, sets.New(hintPodB)))
	assert.Nil(t, s.Match(keys, sets.New("10.0.0.3:8080")))
}

// Hints expire per pod: a pod hinted later outlives one hinted earlier for
// the same blocks, and a renewed hint lives a full TTL from the renewal.
// Rotations drop a hint only after it has expired.
func TestSpeculativeIndexExpiry(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := kvcache.NewSpeculativeIndex(2 * time.Second)
		go s.Run(t.Context()) // rotates at 2s, 4s, 6s
		keys := []kvblock.BlockHash{1, 2}
		s.Add(keys, hintPodA) // expires at 2s
		time.Sleep(time.Second)
		s.Add(keys, hintPodB)     // expires at 3s
		s.Add(keys[:1], hintPodA) // renewed, expires at 3s

		time.Sleep(1500 * time.Millisecond) // 2.5s
		assert.Equal(t, map[string]int{hintPodA: 1, hintPodB: 2}, s.Match(keys, nil))

		s.Add(keys[:1], hintPodB) // expires at 4.5s
		time.Sleep(time.Second)   // 3.5s
		assert.Equal(t, map[string]int{hintPodB: 1}, s.Match(keys, nil))
		time.Sleep(900 * time.Millisecond) // 4.4s, past the rotation at 4s
		assert.Equal(t, map[string]int{hintPodB: 1}, s.Match(keys, nil))

		time.Sleep(200 * time.Millisecond) // 4.6s
		assert.Nil(t, s.Match(keys, nil))

		time.Sleep(2 * time.Second) // 6.6s, past the rotation at 6s
		synctest.Wait()
		assert.Equal(t, 0, s.Len())
	})
}

// A non-positive TTL records no hints and leaves Run waiting on its context.
func TestSpeculativeIndexNonPositiveTTL(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := kvcache.NewSpeculativeIndex(0)
		go s.Run(t.Context())
		keys := []kvblock.BlockHash{1, 2}
		s.Add(keys, hintPodA)

		synctest.Wait() // returns once Run is blocked
		assert.Nil(t, s.Match(keys, nil))
		assert.Equal(t, 0, s.Len())
	})
}

// Add, Match and the rotation run concurrently. Run with -race.
func TestSpeculativeIndexConcurrentUse(t *testing.T) {
	s := kvcache.NewSpeculativeIndex(time.Minute)
	keys := []kvblock.BlockHash{1, 2, 3, 4}
	const pods = 8
	var wg sync.WaitGroup
	for i := range pods {
		wg.Go(func() {
			pod := fmt.Sprintf("10.0.0.%d:8080", i)
			for range 50 {
				s.Add(keys, pod)
				s.Match(keys, nil)
				s.Rotate()
			}
			s.Add(keys, pod)
		})
	}
	wg.Wait()

	// A hint added before another worker's last two rotations is dropped, so
	// only the pods hinted since then remain. Each is hinted for every key.
	got := s.Match(keys, nil)
	require.NotEmpty(t, got)
	for pod, n := range got {
		assert.Equal(t, len(keys), n, pod)
	}
}

// hintMatcher builds a walking matcher and a materializing one over the same
// index, both reading speculative.
func hintMatcher(t *testing.T, backends []*kvcache.KVCacheBackendConfig, speculative *kvcache.SpeculativeIndex,
) (walked, materialized *kvcache.Indexer, idx kvblock.Index) {
	t.Helper()
	walked, idx = newMatcher(t, backends)
	walked.SetSpeculativeIndex(speculative)
	materialized = newMaterializedMatcher(idx, backends)
	materialized.SetSpeculativeIndex(speculative)
	return walked, materialized, idx
}

func TestMatchBlockKeysSpeculativeHints(t *testing.T) {
	const podA, podB, podC = "pod-a", "pod-b", "pod-c"
	gpu := func(pod string) kvblock.PodEntry { return kvblock.PodEntry{PodIdentifier: pod, DeviceTier: "gpu"} }
	cpu := func(pod string) kvblock.PodEntry { return kvblock.PodEntry{PodIdentifier: pod, DeviceTier: "cpu"} }
	storage := func(pod string) kvblock.PodEntry {
		return kvblock.PodEntry{PodIdentifier: pod, DeviceTier: "storage"}
	}
	halfSpeculative := append(kvcache.DefaultKVCacheBackendConfig(),
		&kvcache.KVCacheBackendConfig{Name: kvcache.SpeculativeTier, Weight: 0.5})
	keys := []kvblock.BlockHash{10, 20, 30, 40, 50, 60}

	tests := []struct {
		name     string
		backends []*kvcache.KVCacheBackendConfig
		index    map[kvblock.BlockHash][]kvblock.PodEntry
		hints    map[string]int // pod -> leading keys hinted
		filter   sets.Set[string]
		want     map[string]kvcache.PodMatch
	}{
		{
			name:     "a hint alone matches a prefix the index does not hold",
			backends: kvcache.DefaultKVCacheBackendConfig(),
			hints:    map[string]int{podA: 4},
			want: map[string]kvcache.PodMatch{
				podA: {WeightedScore: 4, MatchedBlocks: 4, BlocksByTier: map[string]int{kvcache.SpeculativeTier: 4}},
			},
		},
		{
			name:     "a hint extends a confirmed chain and ends the confirmed count",
			backends: kvcache.DefaultKVCacheBackendConfig(),
			index:    map[kvblock.BlockHash][]kvblock.PodEntry{10: {gpu(podA), gpu(podB)}, 20: {gpu(podA), gpu(podB)}},
			hints:    map[string]int{podA: 5},
			want: map[string]kvcache.PodMatch{
				podA: {WeightedScore: 5, MatchedBlocks: 5, ConfirmedBlocks: 2,
					BlocksByTier: map[string]int{"gpu": 2, kvcache.SpeculativeTier: 5}},
				podB: {WeightedScore: 2, MatchedBlocks: 2, ConfirmedBlocks: 2, BlocksByTier: map[string]int{"gpu": 2}},
			},
		},
		{
			name:     "a hinted block scores the higher of its confirmed and speculative weights",
			backends: kvcache.DefaultKVCacheBackendConfig(),
			index: map[kvblock.BlockHash][]kvblock.PodEntry{
				10: {cpu(podA)}, 20: {cpu(podA)}, 30: {cpu(podA)}, 40: {cpu(podA)},
			},
			hints: map[string]int{podA: 2},
			want: map[string]kvcache.PodMatch{
				// Two blocks at the speculative 1.0, two at cpu's 0.8.
				podA: {WeightedScore: 3.6, MatchedBlocks: 4, ConfirmedBlocks: 4,
					BlocksByTier: map[string]int{"cpu": 4, kvcache.SpeculativeTier: 2}},
			},
		},
		{
			name:     "a hint ending inside a run of identical keys closes its tier chain there",
			backends: halfSpeculative,
			index: map[kvblock.BlockHash][]kvblock.PodEntry{
				10: {gpu(podA), gpu(podB)}, 20: {gpu(podA), gpu(podB)}, 30: {gpu(podA), gpu(podB)},
				40: {gpu(podA), gpu(podB)}, 50: {gpu(podA), gpu(podB)}, 60: {gpu(podA), gpu(podB)},
			},
			hints: map[string]int{podA: 3},
			want: map[string]kvcache.PodMatch{
				podA: {WeightedScore: 6, MatchedBlocks: 6, ConfirmedBlocks: 6,
					BlocksByTier: map[string]int{"gpu": 6, kvcache.SpeculativeTier: 3}},
				podB: {WeightedScore: 6, MatchedBlocks: 6, ConfirmedBlocks: 6, BlocksByTier: map[string]int{"gpu": 6}},
			},
		},
		{
			name:     "a hint keeps a tail-only tier from scoring under it",
			backends: tailOnlyBackends(),
			index: map[kvblock.BlockHash][]kvblock.PodEntry{
				10: {storage(podA), storage(podB)}, 20: {storage(podA), storage(podB)},
				30: {storage(podA), storage(podB)}, 40: {storage(podA), storage(podB)},
				50: {storage(podA), storage(podB)}, 60: {storage(podA), storage(podB)},
			},
			hints: map[string]int{podA: 4},
			want: map[string]kvcache.PodMatch{
				// Storage scores only past pod-a's hinted chain.
				podA: {WeightedScore: 4 + 2*0.6, MatchedBlocks: 6, ConfirmedBlocks: 6,
					BlocksByTier: map[string]int{"storage": 6, kvcache.SpeculativeTier: 4}},
				podB: {WeightedScore: 2 * 0.6, MatchedBlocks: 6, ConfirmedBlocks: 6,
					BlocksByTier: map[string]int{"storage": 6}},
			},
		},
		{
			name:     "entries past the first key join a pod hinted there without one",
			backends: halfSpeculative,
			index: map[kvblock.BlockHash][]kvblock.PodEntry{
				10: {gpu(podB)}, 20: {gpu(podA), gpu(podB)}, 30: {gpu(podA)}, 40: {gpu(podA)},
			},
			hints: map[string]int{podA: 2},
			want: map[string]kvcache.PodMatch{
				// pod-a: 0.5 at the hinted first key, then gpu's 1.0 for three.
				podA: {WeightedScore: 3.5, MatchedBlocks: 4, BlocksByTier: map[string]int{kvcache.SpeculativeTier: 2}},
				podB: {WeightedScore: 2, MatchedBlocks: 2, ConfirmedBlocks: 2, BlocksByTier: map[string]int{"gpu": 2}},
			},
		},
		{
			name:     "a hint carries a filtered chain over a key only excluded pods hold",
			backends: kvcache.DefaultKVCacheBackendConfig(),
			index: map[kvblock.BlockHash][]kvblock.PodEntry{
				10: {gpu(podA)}, 20: {gpu(podB)}, 30: {gpu(podA)}, 40: {gpu(podA)},
			},
			hints:  map[string]int{podA: 2},
			filter: sets.New(podA),
			want: map[string]kvcache.PodMatch{
				podA: {WeightedScore: 4, MatchedBlocks: 4, ConfirmedBlocks: 1,
					BlocksByTier: map[string]int{"gpu": 1, kvcache.SpeculativeTier: 2}},
			},
		},
		{
			name:     "the pod filter drops a hinted pod",
			backends: kvcache.DefaultKVCacheBackendConfig(),
			index:    map[kvblock.BlockHash][]kvblock.PodEntry{10: {gpu(podB)}},
			hints:    map[string]int{podA: 3, podC: 2},
			filter:   sets.New(podB, podC),
			want: map[string]kvcache.PodMatch{
				podB: {WeightedScore: 1, MatchedBlocks: 1, ConfirmedBlocks: 1, BlocksByTier: map[string]int{"gpu": 1}},
				podC: {WeightedScore: 2, MatchedBlocks: 2, BlocksByTier: map[string]int{kvcache.SpeculativeTier: 2}},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := logging.NewTestLoggerIntoContext(t.Context())
			speculative := kvcache.NewSpeculativeIndex(time.Minute)
			for pod, length := range tt.hints {
				speculative.Add(keys[:length], pod)
			}
			walked, materialized, idx := hintMatcher(t, tt.backends, speculative)
			populateIndex(t, idx, tt.index)

			got, err := walked.MatchBlockKeys(ctx, keys, tt.filter)
			require.NoError(t, err)
			assertPodMatches(t, tt.want, got)

			got, err = materialized.MatchBlockKeys(ctx, keys, tt.filter)
			require.NoError(t, err)
			assertPodMatches(t, tt.want, got)
		})
	}
}

// A key scores its own tiers when it has the same entries as the last key before a
// gap that only a hint covers. The materialized lookup ends at the gap.
func TestMatchBlockKeysPastAHintedGap(t *testing.T) {
	keys := []kvblock.BlockHash{10, 20, 30}
	speculative := kvcache.NewSpeculativeIndex(time.Minute)
	speculative.Add(keys, "pod-a")
	backends := append(kvcache.DefaultKVCacheBackendConfig(),
		&kvcache.KVCacheBackendConfig{Name: kvcache.SpeculativeTier, Weight: 0.5})
	walked, _, idx := hintMatcher(t, backends, speculative)
	gpu := []kvblock.PodEntry{{PodIdentifier: "pod-a", DeviceTier: "gpu"}}
	populateIndex(t, idx, map[kvblock.BlockHash][]kvblock.PodEntry{10: gpu, 30: gpu})

	got, err := walked.MatchBlockKeys(t.Context(), keys, nil)
	require.NoError(t, err)
	assertPodMatches(t, map[string]kvcache.PodMatch{
		"pod-a": {WeightedScore: 2.5, MatchedBlocks: 3, ConfirmedBlocks: 1,
			BlocksByTier: map[string]int{"gpu": 1, kvcache.SpeculativeTier: 3}},
	}, got)
}

// A hint is held outside the index, so a key at its pod cap with confirmed
// entries only still matches a hinted pod the key does not hold. A
// speculative index row for that pod is dropped at the cap.
func TestMatchBlockKeysHintAtFullKey(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(t.Context())
	keys := []kvblock.BlockHash{10}
	confirmed := []kvblock.PodEntry{
		{PodIdentifier: "pod-a", DeviceTier: "gpu"},
		{PodIdentifier: "pod-b", DeviceTier: "gpu"},
	}
	newFullIndex := func() kvblock.Index {
		idx, err := kvblock.NewInMemoryIndex(&kvblock.InMemoryIndexConfig{Size: 16, PodCacheSize: len(confirmed)})
		require.NoError(t, err)
		require.NoError(t, idx.Add(ctx, keys, keys, confirmed))
		return idx
	}

	rows := newFullIndex()
	require.NoError(t, rows.Add(ctx, nil, keys, []kvblock.PodEntry{{PodIdentifier: "pod-c", Speculative: true}}))
	got, err := kvcache.NewIndexerForTest(&mockTokenProcessor{}, rows, kvcache.DefaultKVCacheBackendConfig()).
		MatchBlockKeys(ctx, keys, nil)
	require.NoError(t, err)
	assert.NotContains(t, got, "pod-c")

	speculative := kvcache.NewSpeculativeIndex(time.Minute)
	speculative.Add(keys, "pod-c")
	hinted := kvcache.NewIndexerForTest(&mockTokenProcessor{}, newFullIndex(), kvcache.DefaultKVCacheBackendConfig())
	hinted.SetSpeculativeIndex(speculative)
	got, err = hinted.MatchBlockKeys(ctx, keys, nil)
	require.NoError(t, err)
	assertPodMatches(t, map[string]kvcache.PodMatch{
		"pod-a": {WeightedScore: 1, MatchedBlocks: 1, ConfirmedBlocks: 1, BlocksByTier: map[string]int{"gpu": 1}},
		"pod-b": {WeightedScore: 1, MatchedBlocks: 1, ConfirmedBlocks: 1, BlocksByTier: map[string]int{"gpu": 1}},
		"pod-c": {WeightedScore: 1, MatchedBlocks: 1, BlocksByTier: map[string]int{kvcache.SpeculativeTier: 1}},
	}, got)
}

// A hint scores as the speculative index row it stands in for. On random
// fixtures, an index holding confirmed entries plus speculative rows and an
// index holding the same confirmed entries with the rows recorded as hints
// produce the same matches: under plain weights, a tail-only tier, and a
// configured speculative weight, with gaps, pod filters, and pods holding
// several tiers or ranks at a key.
//
// The materializing feeder is compared on the entries Lookup returns for the
// confirmed fixture, since Lookup stops at the first key the index lacks. The
// lookup is unfiltered when a hint passes the filter, as in the matcher.
func TestSpeculativeHintsMatchIndexRows(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(t.Context())
	tiers := []string{"gpu", "cpu", "storage", "disk"}
	configs := map[string][]*kvcache.KVCacheBackendConfig{
		"plain weights":      {{Name: "gpu", Weight: 1.0}, {Name: "cpu", Weight: 0.8}, {Name: "storage", Weight: 0.6}},
		"tail-only storage":  tailOnlyBackends(),
		"speculative at 0.5": append(tailOnlyBackends(), &kvcache.KVCacheBackendConfig{Name: kvcache.SpeculativeTier, Weight: 0.5}),
	}

	for name, backends := range configs {
		t.Run(name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(7)) //#nosec G404 -- fixed-seed deterministic test fixture
			for iter := 0; iter < 400; iter++ {
				numKeys, numPods := 1+rng.Intn(16), 1+rng.Intn(5)
				keys := make([]kvblock.BlockHash, numKeys)
				for i := range keys {
					keys[i] = kvblock.BlockHash(i + 1)
				}
				pod := func(p int) string { return fmt.Sprintf("pod-%d", p) }

				// Half the fixtures repeat one key's entries along a stretch,
				// the shape the matcher folds as a run.
				runs := rng.Intn(2) == 0
				confirmed := make(map[kvblock.BlockHash][]kvblock.PodEntry, numKeys)
				var previous []kvblock.PodEntry
				for _, key := range keys {
					if runs && len(previous) > 0 && rng.Float64() < 0.7 {
						confirmed[key] = previous
						continue
					}
					var entries []kvblock.PodEntry
					for p := 0; p < numPods; p++ {
						if rng.Float64() >= 0.75 {
							continue
						}
						for n := 1 + rng.Intn(2); n > 0; n-- {
							entry := kvblock.PodEntry{PodIdentifier: pod(p), DeviceTier: tiers[rng.Intn(len(tiers))]}
							if rng.Intn(3) == 0 {
								entry.HasGroup, entry.GroupIdx = true, kvblock.GroupID(rng.Intn(3))
							}
							entries = append(entries, entry)
						}
					}
					previous = entries
					if len(entries) > 0 {
						confirmed[key] = entries
					}
				}
				hints := map[string]int{}
				for p := 0; p < numPods; p++ {
					if rng.Intn(2) == 0 {
						hints[pod(p)] = 1 + rng.Intn(numKeys)
					}
				}
				filter := sets.New[string]()
				if rng.Intn(2) == 0 {
					for p := 0; p < numPods; p++ {
						if rng.Intn(2) == 0 {
							filter.Insert(pod(p))
						}
					}
				}

				withRows := func(fixture map[kvblock.BlockHash][]kvblock.PodEntry) map[kvblock.BlockHash][]kvblock.PodEntry {
					out := make(map[kvblock.BlockHash][]kvblock.PodEntry, numKeys)
					for key, entries := range fixture {
						out[key] = append([]kvblock.PodEntry(nil), entries...)
					}
					for p, length := range hints {
						for _, key := range keys[:length] {
							out[key] = append(out[key], kvblock.PodEntry{PodIdentifier: p, Speculative: true})
						}
					}
					return out
				}
				matchRows := func(fixture map[kvblock.BlockHash][]kvblock.PodEntry) map[string]kvcache.PodMatch {
					matcher, idx := newMatcher(t, backends)
					populateIndex(t, idx, withRows(fixture))
					want, err := matcher.MatchBlockKeys(ctx, keys, filter)
					require.NoError(t, err)
					return want
				}

				speculative := kvcache.NewSpeculativeIndex(time.Minute)
				for p, length := range hints {
					speculative.Add(keys[:length], p)
				}
				walked, materialized, idx := hintMatcher(t, backends, speculative)
				populateIndex(t, idx, confirmed)

				got, err := walked.MatchBlockKeys(ctx, keys, filter)
				require.NoError(t, err)
				assertPodMatches(t, matchRows(confirmed), got)

				lookupFilter := filter
				for p := range hints {
					if filter.Len() == 0 || filter.Has(p) {
						lookupFilter = nil
						break
					}
				}
				looked, err := idx.Lookup(ctx, keys, lookupFilter)
				require.NoError(t, err)
				got, err = materialized.MatchBlockKeys(ctx, keys, filter)
				require.NoError(t, err)
				assertPodMatches(t, matchRows(looked), got)
			}
		})
	}
}

func TestSpeculativeIndexRelease_RemovesSingleRequestAndIsIdempotent(t *testing.T) {
	s := kvcache.NewSpeculativeIndex(time.Minute)
	keys := []kvblock.BlockHash{1, 2, 3}
	s.AddForRequest("req-1", keys, hintPodA)
	assert.Equal(t, map[string]int{hintPodA: 3}, s.Match(keys, nil))
	assert.Equal(t, 3, s.Len())

	s.Release("req-1")
	assert.Nil(t, s.Match(keys, nil))

	// Second release and unknown/empty IDs are no-ops.
	s.Release("req-1")
	s.Release("unknown")
	s.Release("")
	assert.Nil(t, s.Match(keys, nil))

	// Released hints remain counted in Len until two rotations drop the generation.
	s.Rotate()
	s.Rotate()
	assert.Equal(t, 0, s.Len())
}

func TestSpeculativeIndexRelease_SharedPrefixRefcountingAndAsymmetricLengths(t *testing.T) {
	s := kvcache.NewSpeculativeIndex(time.Minute)
	keys := []kvblock.BlockHash{1, 2, 3, 4}

	// req-long holds [1,2,3,4], req-short holds [1,2].
	s.AddForRequest("req-long", keys, hintPodA)
	s.AddForRequest("req-short", keys[:2], hintPodA)
	assert.Equal(t, map[string]int{hintPodA: 4}, s.Match(keys, nil))

	// Releasing req-long withdraws [3,4] while preserving [1,2] for req-short.
	s.Release("req-long")
	assert.Equal(t, map[string]int{hintPodA: 2}, s.Match(keys, nil))

	// Releasing req-short clears the remaining shared prefix.
	s.Release("req-short")
	assert.Nil(t, s.Match(keys, nil))

	s.Rotate()
	s.Rotate()
	assert.Equal(t, 0, s.Len())
}

func TestSpeculativeIndexRelease_AcrossGenerationRotation(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer func() {
			cancel()
			synctest.Wait()
		}()

		const ttl = 200 * time.Millisecond
		s := kvcache.NewSpeculativeIndex(ttl)
		go s.Run(ctx)

		keys := []kvblock.BlockHash{10, 20, 30}
		// Seed req-A late in generation 0 so it is still live after the first rotation.
		time.Sleep(150 * time.Millisecond)
		s.AddForRequest("req-A", keys, hintPodA) // expires at 350ms

		// Wait for generation 0 -> previous at 200ms.
		time.Sleep(70 * time.Millisecond) // 220ms
		synctest.Wait()
		assert.Equal(t, map[string]int{hintPodA: 3}, s.Match(keys, nil))

		// Seed req-B in generation 1 (current) on the same keys.
		s.AddForRequest("req-B", keys[:2], hintPodA) // expires at 420ms

		// Releasing req-A removes its generation-0 hints; req-B stays live in generation 1.
		s.Release("req-A")
		assert.Equal(t, map[string]int{hintPodA: 2}, s.Match(keys, nil))

		// Releasing req-B removes generation-1 hints immediately.
		s.Release("req-B")
		assert.Nil(t, s.Match(keys, nil))
	})
}

func TestSpeculativeIndexRelease_MultiPodAndUntrackedCoexistence(t *testing.T) {
	s := kvcache.NewSpeculativeIndex(time.Minute)
	keys := []kvblock.BlockHash{1, 2}

	s.Add(keys[:1], hintPodA)
	s.AddForRequest("req-multi", keys, hintPodA)
	s.AddForRequest("req-multi", keys, hintPodB)
	assert.Equal(t, map[string]int{hintPodA: 2, hintPodB: 2}, s.Match(keys, nil))

	s.Release("req-multi")
	// Untracked Add on hintPodA key[0] survives; hintPodB is completely withdrawn.
	assert.Equal(t, map[string]int{hintPodA: 1}, s.Match(keys, nil))
}

func TestSpeculativeIndexRelease_ConcurrentAddReleaseMatchRun(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer func() {
			cancel()
			synctest.Wait()
		}()

		s := kvcache.NewSpeculativeIndex(50 * time.Millisecond)
		go s.Run(ctx)

		keys := []kvblock.BlockHash{1, 2, 3, 4}
		var wg sync.WaitGroup
		for g := range 8 {
			wg.Add(1)
			go func(id int) {
				defer wg.Done()
				for i := range 20 {
					reqID := fmt.Sprintf("req-%d-%d", id, i)
					s.AddForRequest(reqID, keys, hintPodA)
					_ = s.Match(keys, nil)
					if i%2 == 0 {
						s.Release(reqID)
					} else {
						s.Release("unknown-req")
					}
					time.Sleep(5 * time.Millisecond)
				}
			}(g)
		}
		wg.Wait()
	})
}

func TestRedisSpeculativeRowDoesNotOutliveTTL(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(t.Context())
	server := miniredis.RunT(t)
	idx, err := kvblock.NewRedisIndex(&kvblock.RedisIndexConfig{Address: server.Addr()})
	require.NoError(t, err)

	keys := []kvblock.BlockHash{1, 2, 3, 4}
	const orphanField = `{"PodIdentifier":"10.0.0.1:8080","DeviceTier":"","Speculative":true,"HasGroup":false,"GroupIdx":0}`
	for _, k := range keys {
		server.HSet(k.String(), orphanField, "")
	}
	cpuPod := kvblock.PodEntry{PodIdentifier: hintPodB, DeviceTier: "cpu"}
	require.NoError(t, idx.Add(ctx, nil, keys, []kvblock.PodEntry{cpuPod}))

	s := kvcache.NewSpeculativeIndex(20 * time.Millisecond)
	go s.Run(ctx)
	m := kvcache.NewIndexerForTest(&mockTokenProcessor{}, idx, kvcache.DefaultKVCacheBackendConfig())
	m.SetSpeculativeIndex(s)

	// Re-routing the prefix gives hintPodA a live in-process hint; once that
	// hint expires, the orphaned Redis row must not score or outrank cpuPod.
	s.Add(keys, hintPodA)

	want := kvcache.PodMatch{
		WeightedScore:   3.2,
		MatchedBlocks:   4,
		ConfirmedBlocks: 4,
		BlocksByTier:    map[string]int{"cpu": 4},
	}
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		got, err := m.MatchBlockKeys(ctx, keys, nil)
		if !assert.NoError(c, err) {
			return
		}
		if !assert.Len(c, got, 1) {
			return
		}
		match, ok := got[hintPodB]
		if !assert.True(c, ok) {
			return
		}
		assert.InDelta(c, want.WeightedScore, match.WeightedScore, 1e-9)
		assert.Equal(c, want.MatchedBlocks, match.MatchedBlocks)
		assert.Equal(c, want.ConfirmedBlocks, match.ConfirmedBlocks)
		assert.Equal(c, want.BlocksByTier, match.BlocksByTier)
	}, time.Second, 5*time.Millisecond)
}

func TestSpeculativeIndexRelease_ExpiredPriorLeaseDoesNotBlockAbort(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer func() {
			cancel()
			synctest.Wait()
		}()

		const ttl = 200 * time.Millisecond
		s := kvcache.NewSpeculativeIndex(ttl)
		go s.Run(ctx)

		keys := []kvblock.BlockHash{101, 102, 103, 104, 105, 106, 107, 108}

		// t=10ms: req-A adds keys (expires at 210ms) and completes naturally without Release.
		time.Sleep(10 * time.Millisecond)
		s.AddForRequest("req-A", keys, hintPodA)

		// t=150ms: req-B renews the same keys in the same generation (expires at 350ms).
		time.Sleep(140 * time.Millisecond)
		s.AddForRequest("req-B", keys, hintPodA)

		// t=200ms: Run rotates generation 0 -> previous.
		time.Sleep(50 * time.Millisecond)
		synctest.Wait()

		// t=220ms: req-A is already expired (210ms < 220ms), and req-B aborts.
		time.Sleep(20 * time.Millisecond)
		before := s.Match(keys, nil)
		s.Release("req-B")
		after220 := s.Match(keys, nil)

		time.Sleep(120 * time.Millisecond) // t=340ms, still before 350ms
		after340 := s.Match(keys, nil)

		time.Sleep(20 * time.Millisecond) // t=360ms, past 350ms
		after360 := s.Match(keys, nil)

		assert.Equal(t, len(keys), before[hintPodA])
		assert.Zero(t, after220[hintPodA])
		assert.Zero(t, after340[hintPodA])
		assert.Zero(t, after360[hintPodA])
	})
}

func TestSpeculativeIndexRelease_ExpiredHintInCurrentBeforeRotate(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const ttl = 200 * time.Millisecond
		s := kvcache.NewSpeculativeIndex(ttl)
		keys := []kvblock.BlockHash{1, 2, 3, 4}

		// t=0: untracked Add and req-A both expire at 200ms without rotate() running.
		s.Add(keys[:2], hintPodA)
		s.AddForRequest("req-A", keys, hintPodA)

		// t=220ms: prior entries in current are expired; req-B renews.
		time.Sleep(220 * time.Millisecond)
		s.AddForRequest("req-B", keys, hintPodA)
		assert.Equal(t, map[string]int{hintPodA: 4}, s.Match(keys, nil))

		// Releasing req-B must immediately withdraw all 4 blocks.
		s.Release("req-B")
		assert.Nil(t, s.Match(keys, nil))
	})
}

func TestSpeculativeIndexRelease_AbortDoesNotExtendEarlierTTL(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const ttl = 200 * time.Millisecond
		s := kvcache.NewSpeculativeIndex(ttl)
		keys := []kvblock.BlockHash{1, 2, 3, 4}

		// t=0: req-A holds [1..4] until 200ms.
		s.AddForRequest("req-A", keys, hintPodA)
		// t=150ms: req-B renews [1..2] until 350ms, then aborts at 160ms.
		time.Sleep(150 * time.Millisecond)
		s.AddForRequest("req-B", keys[:2], hintPodA)
		time.Sleep(10 * time.Millisecond)
		s.Release("req-B")

		// At t=160ms, req-A is still live across all 4 blocks.
		assert.Equal(t, map[string]int{hintPodA: 4}, s.Match(keys, nil))

		// At t=210ms, req-A has expired and must not be extended to 350ms by aborted req-B.
		time.Sleep(50 * time.Millisecond)
		assert.Nil(t, s.Match(keys, nil))
	})
}

func TestSpeculativeIndexRelease_DuplicateKeysInSingleCallPreservesFallback(t *testing.T) {
	s := kvcache.NewSpeculativeIndex(time.Minute)
	keys := []kvblock.BlockHash{1, 2, 3}

	s.AddForRequest("req-A", keys, hintPodA)
	s.AddForRequest("req-B", []kvblock.BlockHash{1, 1}, hintPodA)
	s.Release("req-B")

	// req-A's fallback lease on key 1 must survive req-B's duplicate key and release.
	assert.Equal(t, map[string]int{hintPodA: 3}, s.Match(keys, nil))
}

func TestSpeculativeIndexRelease_CompactionPreservesLiveFallback(t *testing.T) {
	s := kvcache.NewSpeculativeIndex(time.Minute)
	keys := []kvblock.BlockHash{1, 2, 3}

	s.AddForRequest("req-A", keys, hintPodA)
	s.AddForRequest("req-B", keys, hintPodA)
	s.Release("req-B")
	// Adding req-C compacts released req-B out of the chain while keeping live req-A.
	s.AddForRequest("req-C", keys, hintPodA)
	s.Release("req-C")

	assert.Equal(t, map[string]int{hintPodA: 3}, s.Match(keys, nil))
	s.Release("req-A")
	assert.Nil(t, s.Match(keys, nil))
}

func TestSpeculativeIndexRelease_UntrackedAddOverwritesTracked(t *testing.T) {
	s := kvcache.NewSpeculativeIndex(time.Minute)
	keys := []kvblock.BlockHash{1, 2, 3}

	s.AddForRequest("req-A", keys, hintPodA)
	s.Add(keys, hintPodA)
	s.Release("req-A")

	assert.Equal(t, map[string]int{hintPodA: 3}, s.Match(keys, nil))
}

func TestSpeculativeIndexRelease_ReusedRequestIDAfterRelease(t *testing.T) {
	s := kvcache.NewSpeculativeIndex(time.Minute)
	keys := []kvblock.BlockHash{1, 2, 3}

	s.AddForRequest("req-reuse", keys, hintPodA)
	s.Release("req-reuse")
	assert.Nil(t, s.Match(keys, nil))

	s.AddForRequest("req-reuse", keys, hintPodA)
	assert.Equal(t, map[string]int{hintPodA: 3}, s.Match(keys, nil))

	s.Release("req-reuse")
	assert.Nil(t, s.Match(keys, nil))
}

func TestSpeculativeIndexRelease_ConcurrentMatchAndReleaseMultiLeaseChain(t *testing.T) {
	const numLeases = 64
	const numReaders = 8
	s := kvcache.NewSpeculativeIndex(time.Minute)
	keys := make([]kvblock.BlockHash, 16)
	for i := range keys {
		keys[i] = kvblock.BlockHash(i + 1)
	}

	// Seed a multi-lease chain on the same prefix, keeping lease 0 live at the tail.
	for i := range numLeases {
		s.AddForRequest(fmt.Sprintf("chain-req-%d", i), keys, hintPodA)
	}

	var wg sync.WaitGroup
	start := make(chan struct{})
	for range numReaders {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			for range 200 {
				got := s.Match(keys, nil)
				assert.Equal(t, map[string]int{hintPodA: len(keys)}, got)
			}
		}()
	}

	wg.Add(1)
	go func() {
		defer wg.Done()
		<-start
		for i := numLeases - 1; i >= 1; i-- {
			s.Release(fmt.Sprintf("chain-req-%d", i))
		}
	}()

	close(start)
	wg.Wait()

	// Tail lease 0 must still be live after concurrent path compression.
	assert.Equal(t, map[string]int{hintPodA: len(keys)}, s.Match(keys, nil))
	s.Release("chain-req-0")
	assert.Nil(t, s.Match(keys, nil))
}
