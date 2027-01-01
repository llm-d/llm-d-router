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

package kvblock_test

import (
	"context"
	"fmt"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	. "github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

// createInMemoryIndexForTesting creates a new InMemoryIndex for testing.
func createInMemoryIndexForTesting(t testing.TB) Index {
	t.Helper()
	cfg := DefaultInMemoryIndexConfig()
	// Set PodCacheSize to 500 to accommodate testConcurrentOperations
	// (100 goroutines * 4 pods each = 400 max concurrent pods)
	cfg.PodCacheSize = 500
	index, err := NewInMemoryIndex(cfg)
	require.NoError(t, err)
	return index
}

func TestInMemoryIndexBehavior(t *testing.T) {
	testCommonIndexBehavior(t, createInMemoryIndexForTesting)
}

func TestInMemoryIndexSize(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(t.Context())

	// Test with small size to verify eviction
	cfg := &InMemoryIndexConfig{
		Size:         2, // Only 2 keys max
		PodCacheSize: 1, // Pod cache size doesn't matter for this test
	}

	index, err := NewInMemoryIndex(cfg)
	require.NoError(t, err)

	// Add first key
	engineKey1 := BlockHash(72735753)
	requestKey1 := BlockHash(79215516)
	err = index.Add(ctx, []BlockHash{engineKey1}, []BlockHash{requestKey1}, []PodEntry{{PodIdentifier: "pod1", DeviceTier: "gpu"}})
	require.NoError(t, err)

	// Add second key
	engineKey2 := BlockHash(41341092)
	requestKey2 := BlockHash(12871930)
	err = index.Add(ctx, []BlockHash{engineKey2}, []BlockHash{requestKey2}, []PodEntry{{PodIdentifier: "pod2", DeviceTier: "gpu"}})
	require.NoError(t, err)

	// Add third key - should evict the first one due to LRU
	engineKey3 := BlockHash(34012886)
	requestKey3 := BlockHash(69914638)
	err = index.Add(ctx, []BlockHash{engineKey3}, []BlockHash{requestKey3}, []PodEntry{{PodIdentifier: "pod3", DeviceTier: "cpu"}})
	require.NoError(t, err)

	// Verify requestKey1 was evicted
	evicted, err := index.Lookup(ctx, []BlockHash{requestKey1}, nil)
	require.NoError(t, err)
	assert.Empty(t, evicted)

	// Lookup should return the remaining keys
	podsPerKey, err := index.Lookup(ctx, []BlockHash{requestKey2, requestKey3}, nil)
	require.NoError(t, err)

	assert.Len(t, podsPerKey, 2) // Only key2 and key3 should be present
	assert.Len(t, podsPerKey[requestKey2], 1)
	assert.Len(t, podsPerKey[requestKey3], 1)
	assert.Contains(t, podsPerKey[requestKey2], PodEntry{PodIdentifier: "pod2", DeviceTier: "gpu"})
	assert.Contains(t, podsPerKey[requestKey3], PodEntry{PodIdentifier: "pod3", DeviceTier: "cpu"})
}

func TestInMemoryIndexEvictsChainFromTail(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(t.Context())
	index, err := NewInMemoryIndex(&InMemoryIndexConfig{Size: 6, PodCacheSize: 1})
	require.NoError(t, err)

	first := []BlockHash{11, 12, 13, 14}
	second := []BlockHash{21, 22, 23, 24}
	require.NoError(t, index.Add(ctx, nil, first, []PodEntry{{PodIdentifier: "pod1", DeviceTier: "gpu"}}))
	// The second chain needs two slots, which come from the first chain.
	require.NoError(t, index.Add(ctx, nil, second, []PodEntry{{PodIdentifier: "pod2", DeviceTier: "gpu"}}))

	podsPerKey, err := index.Lookup(ctx, first, nil)
	require.NoError(t, err)
	assert.Len(t, podsPerKey, 2, "the first chain keeps its first two keys")
	assert.Contains(t, podsPerKey, first[0])
	assert.Contains(t, podsPerKey, first[1])

	podsPerKey, err = index.Lookup(ctx, second, nil)
	require.NoError(t, err)
	assert.Len(t, podsPerKey, len(second))
}

func TestInMemoryIndexTailEvictionKeepsEngineMappings(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(t.Context())
	index, err := NewInMemoryIndex(&InMemoryIndexConfig{Size: 6, PodCacheSize: 1})
	require.NoError(t, err)

	pod1 := []PodEntry{{PodIdentifier: "pod1", DeviceTier: "gpu"}}
	first := []BlockHash{11, 12, 13, 14}
	require.NoError(t, index.Add(ctx, []BlockHash{111, 112, 113, 114}, first, pod1))
	require.NoError(t, index.Add(ctx, []BlockHash{121, 122, 123, 124}, []BlockHash{21, 22, 23, 24},
		[]PodEntry{{PodIdentifier: "pod2", DeviceTier: "gpu"}}))

	// The engine removes the blocks of the first chain's retained keys: their
	// engine keys must still resolve.
	require.NoError(t, index.Evict(ctx, EngineKey, []BlockHash{111, 112}, pod1))
	podsPerKey, err := index.Lookup(ctx, first, nil)
	require.NoError(t, err)
	assert.Empty(t, podsPerKey)
}

// Two engine keys of one canonical block with different histories both keep their
// mapping when the table holds more engine keys than Size.
func TestInMemoryIndexOverflowKeepsSiblingEngineKey(t *testing.T) {
	ctx := t.Context()
	index, err := NewInMemoryIndex(&InMemoryIndexConfig{Size: 4})
	require.NoError(t, err)
	podB := []PodEntry{{PodIdentifier: "b", DeviceTier: "gpu"}}

	require.NoError(t, index.Add(ctx, []BlockHash{1, 2}, []BlockHash{10}, []PodEntry{{PodIdentifier: "a", DeviceTier: "gpu"}}))
	require.NoError(t, index.Add(ctx, []BlockHash{1, 3}, []BlockHash{20}, podB))
	require.NoError(t, index.Add(ctx, []BlockHash{4, 5}, []BlockHash{30}, []PodEntry{{PodIdentifier: "c", DeviceTier: "gpu"}}))
	require.NoError(t, index.Evict(ctx, EngineKey, []BlockHash{3}, podB))

	hits, err := index.Lookup(ctx, []BlockHash{20}, nil)
	require.NoError(t, err)
	assert.Empty(t, hits[20])
}

func TestInMemoryIndexAddKeepsResidentPrefixEntries(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(t.Context())
	index, err := NewInMemoryIndex(&InMemoryIndexConfig{Size: 2, PodCacheSize: 2})
	require.NoError(t, err)

	podA := PodEntry{PodIdentifier: "pod-a", DeviceTier: "gpu"}
	podB := PodEntry{PodIdentifier: "pod-b", DeviceTier: "gpu"}
	require.NoError(t, index.Add(ctx, nil, []BlockHash{1}, []PodEntry{podA}))
	require.NoError(t, index.Add(ctx, nil, []BlockHash{9}, []PodEntry{{PodIdentifier: "pod-x", DeviceTier: "gpu"}}))
	// Key 2 takes the slot of key 9, not of key 1, which this chain shares.
	require.NoError(t, index.Add(ctx, nil, []BlockHash{1, 2}, []PodEntry{podB}))

	podsPerKey, err := index.Lookup(ctx, []BlockHash{1, 2}, nil)
	require.NoError(t, err)
	assert.Contains(t, podsPerKey[1], podA, "pod-a's entry on the shared key survives")
	assert.Contains(t, podsPerKey[1], podB)
	assert.Contains(t, podsPerKey[2], podB)
}

func TestInMemoryIndexAddLooksUpAgainAfterEviction(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(t.Context())
	index, err := NewInMemoryIndex(&InMemoryIndexConfig{Size: 2, PodCacheSize: 2})
	require.NoError(t, err)

	podB := PodEntry{PodIdentifier: "pod-b", DeviceTier: "gpu"}
	require.NoError(t, index.Add(ctx, nil, []BlockHash{1}, []PodEntry{{PodIdentifier: "pod-a", DeviceTier: "gpu"}}))
	// The chain is longer than the index, so inserting key 2 evicts key 1
	// although it was peeked as present: key 1 must be inserted again, not
	// written to the cache the eviction dropped.
	require.NoError(t, index.Add(ctx, nil, []BlockHash{1, 2, 3}, []PodEntry{podB}))

	podsPerKey, err := index.Lookup(ctx, []BlockHash{1}, nil)
	require.NoError(t, err)
	assert.Equal(t, []PodEntry{podB}, podsPerKey[1])
}

func TestInMemoryIndexPodCacheSize(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(t.Context())

	// Test with small limits to verify enforcement
	cfg := &InMemoryIndexConfig{
		Size:         1, // Only 1 key max
		PodCacheSize: 2, // Only 2 pods per key
	}

	index, err := NewInMemoryIndex(cfg)
	require.NoError(t, err)

	// Test PodCacheSize limit: add more pods than the limit for one key
	engineKey := BlockHash(28409753)
	requestKey := BlockHash(51374550)
	pods := []PodEntry{
		{PodIdentifier: "pod1", DeviceTier: "gpu"},
		{PodIdentifier: "pod2", DeviceTier: "gpu"},
		{PodIdentifier: "pod3", DeviceTier: "cpu"}, // This should evict pod1 due to LRU
	}

	err = index.Add(ctx, []BlockHash{engineKey}, []BlockHash{requestKey}, pods)
	require.NoError(t, err)

	// Lookup should only return 2 pods (pod2 and pod3), pod1 should be evicted
	podsPerKey, err := index.Lookup(ctx, []BlockHash{requestKey}, nil)
	require.NoError(t, err)
	assert.Len(t, podsPerKey, 1)
	assert.Len(t, podsPerKey[requestKey], 2, "Should only have 2 pods due to PodCacheSize limit")
	assert.Contains(t, podsPerKey[requestKey], PodEntry{PodIdentifier: "pod2", DeviceTier: "gpu"})
	assert.Contains(t, podsPerKey[requestKey], PodEntry{PodIdentifier: "pod3", DeviceTier: "cpu"})
}

func TestInMemoryIndexDefaultPodCacheSize(t *testing.T) {
	ctx := t.Context()
	index, err := NewInMemoryIndex(&InMemoryIndexConfig{Size: 1})
	require.NoError(t, err)
	capacity := DefaultInMemoryIndexConfig().PodCacheSize
	entries := make([]PodEntry, capacity+1)
	for i := range entries {
		entries[i] = PodEntry{PodIdentifier: fmt.Sprintf("pod-%d", i), DeviceTier: "gpu"}
	}
	keys := []BlockHash{1}
	require.NoError(t, index.Add(ctx, nil, keys, entries))

	found, err := index.Lookup(ctx, keys, nil)
	require.NoError(t, err)
	assert.ElementsMatch(t, entries[1:], found[keys[0]])
}

// TestInMemoryIndexPodCacheOverflow checks which entry a request key at
// PodCacheSize gives up for a new one. initial fills the key, least recent
// first.
func TestInMemoryIndexPodCacheOverflow(t *testing.T) {
	confirmed := func(pod string) PodEntry { return PodEntry{PodIdentifier: pod, DeviceTier: "gpu"} }
	speculative := func(pod string) PodEntry { return PodEntry{PodIdentifier: pod, Speculative: true} }

	tests := []struct {
		name    string
		initial []PodEntry
		add     PodEntry
		want    []PodEntry
	}{
		{
			name:    "confirmed_add_evicts_oldest_speculative",
			initial: []PodEntry{confirmed("pod1"), speculative("pod2"), speculative("pod3")},
			add:     confirmed("pod4"),
			want:    []PodEntry{confirmed("pod1"), speculative("pod3"), confirmed("pod4")},
		},
		{
			name:    "speculative_add_evicts_oldest_speculative",
			initial: []PodEntry{confirmed("pod1"), speculative("pod2"), confirmed("pod3")},
			add:     speculative("pod4"),
			want:    []PodEntry{confirmed("pod1"), confirmed("pod3"), speculative("pod4")},
		},
		{
			name:    "speculative_add_dropped_when_all_confirmed",
			initial: []PodEntry{confirmed("pod1"), confirmed("pod2"), confirmed("pod3")},
			add:     speculative("pod4"),
			want:    []PodEntry{confirmed("pod1"), confirmed("pod2"), confirmed("pod3")},
		},
		{
			name:    "confirmed_add_evicts_least_recent_confirmed",
			initial: []PodEntry{confirmed("pod1"), confirmed("pod2"), confirmed("pod3")},
			add:     confirmed("pod4"),
			want:    []PodEntry{confirmed("pod2"), confirmed("pod3"), confirmed("pod4")},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			index, err := NewInMemoryIndex(&InMemoryIndexConfig{Size: 1, PodCacheSize: len(tc.initial)})
			require.NoError(t, err)
			keys := []BlockHash{1}
			require.NoError(t, index.Add(ctx, nil, keys, tc.initial))
			require.NoError(t, index.Add(ctx, nil, keys, []PodEntry{tc.add}))

			found, err := index.Lookup(ctx, keys, nil)
			require.NoError(t, err)
			assert.ElementsMatch(t, tc.want, found[keys[0]])
		})
	}
}

// TestInMemoryIndexSpeculativeLeasesKeepConfirmedEntries fills a request key
// with confirmed entries, then adds and releases a speculative entry per pod,
// as routed requests and their lease expiries do. An engine announces a cached
// block once, so a confirmed entry dropped here is not indexed again.
func TestInMemoryIndexSpeculativeLeasesKeepConfirmedEntries(t *testing.T) {
	ctx := t.Context()
	index, err := NewInMemoryIndex(nil)
	require.NoError(t, err)
	capacity := DefaultInMemoryIndexConfig().PodCacheSize
	confirmed := make([]PodEntry, capacity)
	speculative := make([]PodEntry, capacity)
	for i := range confirmed {
		pod := fmt.Sprintf("10.0.0.%d:8000", i)
		confirmed[i] = PodEntry{PodIdentifier: pod, DeviceTier: "gpu"}
		speculative[i] = PodEntry{PodIdentifier: pod, Speculative: true}
	}
	keys := []BlockHash{1}
	require.NoError(t, index.Add(ctx, nil, keys, confirmed))

	for i := range speculative {
		require.NoError(t, index.Add(ctx, nil, keys, speculative[i:i+1]))
	}
	for i := range speculative {
		require.NoError(t, index.Evict(ctx, RequestKey, keys, speculative[i:i+1]))
	}

	found, err := index.Lookup(ctx, keys, nil)
	require.NoError(t, err)
	assert.ElementsMatch(t, confirmed, found[keys[0]])
}

func TestInMemoryIndexClearIgnoresCancellation(t *testing.T) {
	ctx := t.Context()
	const numKeys = 600
	index, err := NewInMemoryIndex(&InMemoryIndexConfig{Size: numKeys, PodCacheSize: 3})
	require.NoError(t, err)
	keys := make([]BlockHash, numKeys)
	for i := range keys {
		keys[i] = BlockHash(i + 1)
	}
	retained := PodEntry{PodIdentifier: "pod-b", DeviceTier: "gpu"}
	require.NoError(t, index.Add(ctx, nil, keys, []PodEntry{
		{PodIdentifier: "pod-a", DeviceTier: "gpu"},
		{PodIdentifier: "pod-a", DeviceTier: "cpu"},
		retained,
	}))
	cancelled, cancel := context.WithCancel(ctx)
	cancel()

	require.NoError(t, index.Clear(cancelled, "pod-a"))
	found, err := index.Lookup(ctx, keys, nil)
	require.NoError(t, err)
	require.Len(t, found, numKeys)
	for _, key := range keys {
		assert.Equal(t, []PodEntry{retained}, found[key], "key %v", key)
	}
}

func TestInMemoryIndexClearOfUnseenPodKeepsEntries(t *testing.T) {
	ctx := t.Context()
	index, err := NewInMemoryIndex(DefaultInMemoryIndexConfig())
	require.NoError(t, err)
	keys := []BlockHash{1, 2, 3}
	entries := []PodEntry{{PodIdentifier: "pod-a", DeviceTier: "gpu"}}
	require.NoError(t, index.Add(ctx, nil, keys, entries))

	require.NoError(t, index.Clear(ctx, "pod-b"))
	found, err := index.Lookup(ctx, keys, nil)
	require.NoError(t, err)
	for _, key := range keys {
		assert.Equal(t, entries, found[key], "key %v", key)
	}

	require.NoError(t, index.Clear(ctx, "pod-a"))
	found, err = index.Lookup(ctx, keys, nil)
	require.NoError(t, err)
	assert.Empty(t, found)
}

// cancelAfterFirstErrCheck reports no error on its first Err call and
// context.Canceled afterwards, so a lookup sees the cancellation only after
// its first cancellation checkpoint.
type cancelAfterFirstErrCheck struct {
	context.Context
	calls atomic.Int32
}

func (c *cancelAfterFirstErrCheck) Err() error {
	if c.calls.Add(1) == 1 {
		return nil
	}
	return context.Canceled
}

// A lookup cancelled between a checkpoint and a missing key reports the
// cancellation instead of the partial prefix read before the miss.
func TestInMemoryIndexLookupCancelledBeforeMiss(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(t.Context())
	index := createInMemoryIndexForTesting(t)
	require.NoError(t, index.Add(ctx, nil, []BlockHash{1}, []PodEntry{{PodIdentifier: "pod-a", DeviceTier: "gpu"}}))

	found, err := index.Lookup(&cancelAfterFirstErrCheck{Context: ctx}, []BlockHash{1, 2}, nil)
	require.ErrorIs(t, err, context.Canceled)
	assert.Nil(t, found)
}

// TestSpeculativeAnnotation tests that speculative and confirmed PodEntries
// are treated as separate entries due to the Speculative field, and that
// evicting one does not affect the other.
func TestSpeculativeAnnotation(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(t.Context())
	index := createInMemoryIndexForTesting(t)

	requestKey := BlockHash(22222222)

	t.Run("SpeculativeAddWithNilEngineKeys", func(t *testing.T) {
		// Add a speculative entry with nil engineKeys (no engineKey mapping)
		speculativePod := PodEntry{PodIdentifier: "10.0.0.1:8080", Speculative: true}
		err := index.Add(ctx, nil, []BlockHash{requestKey}, []PodEntry{speculativePod})
		require.NoError(t, err)

		// Lookup should return the speculative pod
		podsPerKey, err := index.Lookup(ctx, []BlockHash{requestKey}, nil)
		require.NoError(t, err)
		assert.Len(t, podsPerKey[requestKey], 1)
		assert.Contains(t, podsPerKey[requestKey], speculativePod)
	})

	t.Run("SpeculativeAndConfirmedCoexist", func(t *testing.T) {
		// Add a confirmed entry for the same pod (with engineKey mapping, same requestKey)
		confirmedEngineKey := BlockHash(33333333)
		confirmedPod := PodEntry{PodIdentifier: "10.0.0.1:8080"}
		err := index.Add(ctx, []BlockHash{confirmedEngineKey}, []BlockHash{requestKey}, []PodEntry{confirmedPod})
		require.NoError(t, err)

		// Both speculative and confirmed should coexist
		podsPerKey, err := index.Lookup(ctx, []BlockHash{requestKey}, nil)
		require.NoError(t, err)
		assert.Len(t, podsPerKey[requestKey], 2)
		assert.Contains(t, podsPerKey[requestKey],
			PodEntry{PodIdentifier: "10.0.0.1:8080", Speculative: true})
		assert.Contains(t, podsPerKey[requestKey], PodEntry{PodIdentifier: "10.0.0.1:8080"})
	})

	t.Run("SpeculativeEvictPreservesConfirmed", func(t *testing.T) {
		// Evict the speculative entry using requestKey directly (no engineKey mapping exists).
		speculativePod := PodEntry{PodIdentifier: "10.0.0.1:8080", Speculative: true}
		err := index.Evict(ctx, RequestKey, []BlockHash{requestKey}, []PodEntry{speculativePod})
		require.NoError(t, err)

		// Confirmed entry should remain
		podsPerKey, err := index.Lookup(ctx, []BlockHash{requestKey}, nil)
		require.NoError(t, err)
		assert.Len(t, podsPerKey[requestKey], 1)
		assert.Contains(t, podsPerKey[requestKey], PodEntry{PodIdentifier: "10.0.0.1:8080"})
		// Speculative should be gone
		assert.NotContains(t, podsPerKey[requestKey],
			PodEntry{PodIdentifier: "10.0.0.1:8080", Speculative: true})
	})
}

// TestSpeculativeEvictThenEmpty tests that when only a speculative entry exists
// (added with nil engineKeys) and is evicted, the key is cleaned up properly.
func TestSpeculativeEvictThenEmpty(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(t.Context())
	index := createInMemoryIndexForTesting(t)

	requestKey := BlockHash(44444444)
	speculativePod := PodEntry{PodIdentifier: "10.0.0.2:8080", Speculative: true}

	// Add speculative entry with nil engineKeys (no engineKey mapping)
	err := index.Add(ctx, nil, []BlockHash{requestKey}, []PodEntry{speculativePod})
	require.NoError(t, err)

	// Verify it exists
	podsPerKey, err := index.Lookup(ctx, []BlockHash{requestKey}, nil)
	require.NoError(t, err)
	assert.Len(t, podsPerKey[requestKey], 1)

	// Evict speculative entry using requestKey directly
	err = index.Evict(ctx, RequestKey, []BlockHash{requestKey}, []PodEntry{speculativePod})
	require.NoError(t, err)

	// Lookup should return empty
	podsPerKey, err = index.Lookup(ctx, []BlockHash{requestKey}, nil)
	require.NoError(t, err)
	assert.Empty(t, podsPerKey[requestKey])
}

// TestAddWithNilEngineKeys tests that Add() with nil engineKeys only creates
// requestKey -> PodEntry mappings without engineKey -> requestKey mappings.
func TestAddWithNilEngineKeys(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(t.Context())
	index := createInMemoryIndexForTesting(t)

	requestKey := BlockHash(55555555)
	pod := PodEntry{PodIdentifier: "10.0.0.3:8080", Speculative: true}

	// Add with nil engineKeys
	err := index.Add(ctx, nil, []BlockHash{requestKey}, []PodEntry{pod})
	require.NoError(t, err)

	// Lookup by requestKey should work
	podsPerKey, err := index.Lookup(ctx, []BlockHash{requestKey}, nil)
	require.NoError(t, err)
	assert.Len(t, podsPerKey[requestKey], 1)
	assert.Contains(t, podsPerKey[requestKey], pod)

	// GetRequestKey should NOT find a mapping (no engineKey was stored)
	_, err = index.GetRequestKey(ctx, requestKey)
	assert.Error(t, err, "GetRequestKey should fail since no engineKey mapping was created")
}

func TestInMemoryIndexRecencyPromotion(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(t.Context())

	requestKey1 := BlockHash(79215516)
	requestKey2 := BlockHash(12871930)
	requestKey3 := BlockHash(69914638)
	engineKey1 := BlockHash(72735753)
	engineKey2 := BlockHash(41341092)
	engineKey3 := BlockHash(34012886)

	tests := []struct {
		name       string
		engineKeys bool
		touch      func(t *testing.T, index Index)
		wantKey1   bool
		wantKey2   bool
	}{
		{
			name:       "request-key evict does not promote recency",
			engineKeys: false,
			touch: func(t *testing.T, index Index) {
				require.NoError(t, index.Evict(ctx, RequestKey,
					[]BlockHash{requestKey1}, []PodEntry{{PodIdentifier: "pod2", DeviceTier: "gpu"}}))
			},
			wantKey1: false,
			wantKey2: true,
		},
		{
			name:       "engine-key evict does not promote recency",
			engineKeys: true,
			touch: func(t *testing.T, index Index) {
				require.NoError(t, index.Evict(ctx, EngineKey,
					[]BlockHash{engineKey1}, []PodEntry{{PodIdentifier: "pod2", DeviceTier: "gpu"}}))
			},
			wantKey1: false,
			wantKey2: true,
		},
		{
			name:       "lookup still promotes recency",
			engineKeys: false,
			touch: func(t *testing.T, index Index) {
				podsPerKey, err := index.Lookup(ctx, []BlockHash{requestKey1}, nil)
				require.NoError(t, err)
				assert.Contains(t, podsPerKey, requestKey1)
			},
			wantKey1: true,
			wantKey2: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg := &InMemoryIndexConfig{
				Size:         2,
				PodCacheSize: 2,
			}
			index, err := NewInMemoryIndex(cfg)
			require.NoError(t, err)

			add := func(engineKey BlockHash, requestKey BlockHash, entries []PodEntry) {
				engineKeys := []BlockHash(nil)
				if tc.engineKeys {
					engineKeys = []BlockHash{engineKey}
				}
				require.NoError(t, index.Add(ctx, engineKeys, []BlockHash{requestKey}, entries))
			}

			add(engineKey1, requestKey1, []PodEntry{
				{PodIdentifier: "pod1", DeviceTier: "gpu"},
				{PodIdentifier: "pod2", DeviceTier: "gpu"},
			})
			add(engineKey2, requestKey2, []PodEntry{
				{PodIdentifier: "pod3", DeviceTier: "gpu"},
			})

			tc.touch(t, index)

			add(engineKey3, requestKey3, []PodEntry{
				{PodIdentifier: "pod4", DeviceTier: "gpu"},
			})

			// A lookup stops at the first missing key, so each key is looked
			// up on its own.
			present := func(key BlockHash) bool {
				podsPerKey, err := index.Lookup(ctx, []BlockHash{key}, nil)
				require.NoError(t, err)
				_, ok := podsPerKey[key]
				return ok
			}
			assert.Equal(t, tc.wantKey1, present(requestKey1), "requestKey1")
			assert.Equal(t, tc.wantKey2, present(requestKey2), "requestKey2")
			assert.True(t, present(requestKey3), "requestKey3")

			if tc.engineKeys {
				_, err := index.GetRequestKey(ctx, engineKey1)
				assert.Error(t, err, "engineKey1's mapping should have been evicted as the oldest, not promoted by the evict")
				_, err = index.GetRequestKey(ctx, engineKey2)
				assert.NoError(t, err, "engineKey2's mapping should remain")
			}
		})
	}
}
