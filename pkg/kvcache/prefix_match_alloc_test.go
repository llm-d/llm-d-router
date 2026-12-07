//go:build !race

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

package kvcache

import (
	"context"
	"fmt"
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/util/sets"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

// fixedLookupIndex returns a fixed Lookup result and ignores the pod filter,
// so an allocation measurement isolates the accumulator from Lookup's own
// filter handling.
type fixedLookupIndex struct {
	kvblock.Index
	keyToPods map[kvblock.BlockHash][]kvblock.PodEntry
}

func (f fixedLookupIndex) Lookup(context.Context, []kvblock.BlockHash,
	sets.Set[string],
) (map[kvblock.BlockHash][]kvblock.PodEntry, error) {
	return f.keyToPods, nil
}

// A non-empty pod filter must not cost allocations on a warm matcher: the
// accumulator retains the inverted filter and tier weight storage across
// walks, so the filtered path allocates exactly as much as the unfiltered
// one. The filter names every pod, keeping the result size equal.
//
// Allocation counts are not meaningful under the race detector, which is why
// this test is excluded from that build.
func TestMatchBlockKeysFilterAddsNoAllocations(t *testing.T) {
	ctx := log.IntoContext(context.Background(), logr.Discard())
	index, err := kvblock.NewInMemoryIndex(&kvblock.InMemoryIndexConfig{Size: 128, PodCacheSize: 128})
	require.NoError(t, err)
	keys := []kvblock.BlockHash{10, 20}
	filter := sets.New[string]()
	for i := 0; i < 8; i++ {
		pod := fmt.Sprintf("pod-%d", i)
		filter.Insert(pod)
		entry := []kvblock.PodEntry{{PodIdentifier: pod, DeviceTier: "gpu"}}
		require.NoError(t, index.Add(ctx, nil, keys, entry))
	}

	keyToPods := make(map[kvblock.BlockHash][]kvblock.PodEntry, len(keys))
	for _, key := range keys {
		entries, err := index.Lookup(ctx, []kvblock.BlockHash{key}, nil)
		require.NoError(t, err)
		keyToPods[key] = entries[key]
	}

	walk := newIndexer(nil, index, DefaultKVCacheBackendConfig(), true)
	materialized := newIndexer(nil, fixedLookupIndex{keyToPods: keyToPods}, DefaultKVCacheBackendConfig(), true)

	allocs := func(idx *Indexer, podFilter sets.Set[string]) float64 {
		return testing.AllocsPerRun(20, func() {
			if _, err := idx.MatchBlockKeys(ctx, keys, podFilter); err != nil {
				t.Fatal(err)
			}
		})
	}
	// Warm the accumulator pool and each path's lazy request state.
	_, err = walk.MatchBlockKeys(ctx, keys, filter)
	require.NoError(t, err)
	_, err = materialized.MatchBlockKeys(ctx, keys, filter)
	require.NoError(t, err)

	assert.Equal(t, allocs(walk, nil), allocs(walk, filter),
		"a pod filter must add no allocation on the walk path")
	assert.Equal(t, allocs(materialized, nil), allocs(materialized, filter),
		"a pod filter must add no allocation on the materialized path")
}
