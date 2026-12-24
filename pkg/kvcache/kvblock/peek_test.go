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

package kvblock

import (
	"context"
	"fmt"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestInMemoryIndex_PeekPrefix_DoesNotMarkVisited(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	idx, err := NewInMemoryIndex(&InMemoryIndexConfig{Size: 3, PodCacheSize: 4})
	require.NoError(t, err)

	pod := PodEntry{PodIdentifier: "10.0.0.1:8000", DeviceTier: "gpu"}
	// Add inserts a chain tail-first, so each key gets its own Add to make
	// insertion order 1 (oldest), 2, 3 (newest).
	for _, k := range []BlockHash{1, 2, 3} {
		require.NoError(t, idx.Add(ctx, nil, []BlockHash{k}, []PodEntry{pod}))
	}

	// Peeking [1, 2] must return 2 without marking 1 or 2 visited.
	assert.Equal(t, 2, idx.PeekPrefix([]BlockHash{1, 2}, "10.0.0.1:8000"))
	assert.Equal(t, 0, idx.PeekPrefix([]BlockHash{1, 2}, "10.0.0.2:8000"))

	// Adding key 4 at capacity 3 must evict key 1, which a visited mark would spare.
	require.NoError(t, idx.Add(ctx, nil, []BlockHash{4}, []PodEntry{pod}))
	assert.Equal(t, 0, idx.PeekPrefix([]BlockHash{1}, "10.0.0.1:8000"),
		"key 1 must stay unvisited after PeekPrefix and be evicted first")
	assert.Equal(t, 2, idx.PeekPrefix([]BlockHash{2, 3}, "10.0.0.1:8000"))
	assert.Equal(t, 1, idx.PeekPrefix([]BlockHash{4}, "10.0.0.1:8000"))
}

func TestPeekPrefix_UnwrapsInstrumentedAndTraced(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	base, err := NewInMemoryIndex(&InMemoryIndexConfig{Size: 3, PodCacheSize: 4})
	require.NoError(t, err)
	wrapped := NewTracedIndex(NewInstrumentedIndex(base))

	pod := PodEntry{PodIdentifier: "10.0.0.1:8000", DeviceTier: "gpu"}
	for _, k := range []BlockHash{10, 20, 30} {
		require.NoError(t, wrapped.Add(ctx, nil, []BlockHash{k}, []PodEntry{pod}))
	}

	matched, supported := PeekPrefix(wrapped, []BlockHash{10, 20, 99}, "10.0.0.1:8000")
	require.True(t, supported)
	assert.Equal(t, 2, matched)

	// Adding key 40 evicts key 10, proving wrapped PeekPrefix did not mark it visited.
	require.NoError(t, wrapped.Add(ctx, nil, []BlockHash{40}, []PodEntry{pod}))
	matched, supported = PeekPrefix(wrapped, []BlockHash{10}, "10.0.0.1:8000")
	require.True(t, supported)
	assert.Equal(t, 0, matched)
}

// Under -race, this fails if PeekPrefix reads index state that a writer mutates
// in place.
func TestInMemoryIndex_PeekPrefix_ConcurrentWithWrites(t *testing.T) {
	t.Parallel()

	ctx := t.Context()
	idx, err := NewInMemoryIndex(&InMemoryIndexConfig{Size: 64, PodCacheSize: 4})
	require.NoError(t, err)

	const iterations = 500
	keys := []BlockHash{1, 2, 3, 4}
	pods := []PodEntry{
		{PodIdentifier: "10.0.0.1:8000", DeviceTier: "gpu"},
		{PodIdentifier: "10.0.0.2:8000", DeviceTier: "gpu"},
	}
	require.NoError(t, idx.Add(ctx, nil, keys, pods))

	var wg sync.WaitGroup
	run := func(op func() error) {
		wg.Go(func() {
			for range iterations {
				if err := op(); err != nil {
					t.Error(err)
					return
				}
			}
		})
	}
	for _, pod := range pods {
		run(func() error { return idx.Add(ctx, nil, keys, []PodEntry{pod}) })
		run(func() error { return idx.Evict(ctx, RequestKey, keys, []PodEntry{pod}) })
		run(func() error { return idx.Clear(ctx, pod.PodIdentifier) })
		run(func() error {
			if got := idx.PeekPrefix(keys, pod.PodIdentifier); got < 0 || got > len(keys) {
				return fmt.Errorf("PeekPrefix returned %d blocks for %d keys", got, len(keys))
			}
			return nil
		})
	}
	wg.Wait()

	require.NoError(t, idx.Add(ctx, nil, keys, pods))
	for _, pod := range pods {
		assert.Equal(t, len(keys), idx.PeekPrefix(keys, pod.PodIdentifier))
	}
}
