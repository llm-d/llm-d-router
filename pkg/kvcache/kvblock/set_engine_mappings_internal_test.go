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
	"math/rand"
	"slices"
	"testing"

	"github.com/stretchr/testify/require"
)

// distinctKeys returns n keys never before returned by this call's generator.
func distinctKeys(rng *rand.Rand, n int) []BlockHash {
	seen := make(map[BlockHash]struct{}, n)
	keys := make([]BlockHash, 0, n)
	for len(keys) < n {
		key := BlockHash(rng.Uint64())
		if _, ok := seen[key]; ok {
			continue
		}
		seen[key] = struct{}{}
		keys = append(keys, key)
	}
	return keys
}

// storedMapping returns what the index keeps for an engine key, in the form of
// engineToRequestMapping.
func storedMapping(idx *InMemoryIndex, engineKey BlockHash) ([]BlockHash, bool) {
	ref := idx.engineMappings.resolve(engineKey)
	if ref.mapping == nil {
		return nil, false
	}
	if ref.interior {
		return append(slices.Clone(ref.requestKeys()), EmptyBlockHash), true
	}
	return ref.requestKeys(), true
}

// TestSetEngineMappingsMatchesMapBuild requires setEngineMappings to store
// exactly what engineToRequestMapping builds, over randomized geometries,
// key-count ratios, and boundary placements. Engine keys are distinct per
// call or repeated for each of their request keys, as setEngineMappings
// documents.
func TestSetEngineMappingsMatchesMapBuild(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	for iter := 0; iter < 500; iter++ {
		e := 1 + rng.Intn(48)
		r := 1 + rng.Intn(48)
		engineKeys := distinctKeys(rng, e)
		requestKeys := distinctKeys(rng, r)
		if e < r && rng.Intn(2) == 0 {
			repeated := make([]BlockHash, r)
			for i := range repeated {
				repeated[i] = engineKeys[i*e/r]
			}
			engineKeys = repeated
		}

		var geometry []EngineGeometry
		if rng.Intn(2) == 0 {
			cbs := 2 + rng.Intn(64)
			geometry = []EngineGeometry{{
				BlockSize:          1 + rng.Intn(cbs-1),
				CanonicalBlockSize: cbs,
			}}
		}

		want := engineToRequestMapping(engineKeys, requestKeys, geometry...)

		idx, err := NewInMemoryIndex(&InMemoryIndexConfig{Size: 4096, PodCacheSize: 4})
		require.NoError(t, err)
		idx.setEngineMappings(nil, engineKeys, requestKeys, geometry...)

		require.Equal(t, len(want), idx.engineMappings.len(),
			"iter %d: e=%d r=%d", iter, e, r)
		for ek, wantRks := range want {
			gotRks, ok := storedMapping(idx, ek)
			require.True(t, ok, "iter %d: engine key %s missing", iter, ek)
			require.Equal(t, wantRks, gotRks, "iter %d: engine key %s", iter, ek)
		}
	}

	// A present-but-invalid geometry must match the map build too:
	// endsCanonicalBlock falls back to its count-ratio test and the
	// boundary correction does not apply.
	for _, sizes := range []EngineGeometry{
		{BlockSize: 16, CanonicalBlockSize: 16}, // not smaller than canonical
		{BlockSize: 0, CanonicalBlockSize: 16},  // zero engine block
	} {
		for _, count := range [][2]int{{8, 2}, {5, 3}, {3, 7}} {
			engineKeys := distinctKeys(rng, count[0])
			requestKeys := distinctKeys(rng, count[1])
			want := engineToRequestMapping(engineKeys, requestKeys, sizes)
			idx, err := NewInMemoryIndex(&InMemoryIndexConfig{Size: 4096, PodCacheSize: 4})
			require.NoError(t, err)
			idx.setEngineMappings(nil, engineKeys, requestKeys, sizes)
			for ek, wantRks := range want {
				gotRks, ok := storedMapping(idx, ek)
				require.True(t, ok)
				require.Equal(t, wantRks, gotRks, "invalid geometry %v e=%d r=%d",
					sizes, count[0], count[1])
			}
		}
	}
}

// TestSetEngineMappingsIndependentOfCallerBuffer requires the stored mappings
// to survive the caller rewriting the requestKeys it passed: the walk clones
// once per call rather than retaining subslices of the caller's array.
func TestSetEngineMappingsIndependentOfCallerBuffer(t *testing.T) {
	engineKeys := []BlockHash{101, 102, 103}
	requestKeys := []BlockHash{1, 2, 3}
	want := engineToRequestMapping(engineKeys, requestKeys)

	idx, err := NewInMemoryIndex(&InMemoryIndexConfig{Size: 64, PodCacheSize: 4})
	require.NoError(t, err)
	idx.setEngineMappings(nil, engineKeys, requestKeys)
	for i := range requestKeys {
		requestKeys[i] = BlockHash(1000 + i)
	}

	for ek, wantRks := range want {
		gotRks, ok := storedMapping(idx, ek)
		require.True(t, ok, "engine key %s missing", ek)
		require.Equal(t, wantRks, gotRks, "caller buffer rewrite reached a stored mapping")
	}
}

// TestSetEngineMappingsRunsDoNotShareCapacity requires each stored run to be
// capped at its length, so an append on a run returned to a caller allocates
// instead of writing the next engine key's run.
func TestSetEngineMappingsRunsDoNotShareCapacity(t *testing.T) {
	engineKeys := []BlockHash{101, 102}
	requestKeys := []BlockHash{1, 2, 3, 4, 5, 6, 7, 8}

	idx, err := NewInMemoryIndex(&InMemoryIndexConfig{Size: 64, PodCacheSize: 4})
	require.NoError(t, err)
	idx.setEngineMappings(nil, engineKeys, requestKeys)

	first, ok := storedMapping(idx, engineKeys[0])
	require.True(t, ok, "engine key %s missing", engineKeys[0])
	_ = append(first, 999)

	second, ok := storedMapping(idx, engineKeys[1])
	require.True(t, ok, "engine key %s missing", engineKeys[1])
	require.Equal(t, []BlockHash{5, 6, 7, 8}, second,
		"append on the first run reached the second engine key's run")
}

// TestSetEngineMappingsMergedRunHasNoSpareCapacity requires a mapping merged
// from two stores to be capped at its length too, so appends by two callers
// holding the same run do not write into each other.
func TestSetEngineMappingsMergedRunHasNoSpareCapacity(t *testing.T) {
	for _, tc := range []struct {
		name          string
		first, second []BlockHash
	}{
		{"one_request_key_per_store", []BlockHash{1}, []BlockHash{2}},
		{"three_request_keys_per_store", []BlockHash{1, 2, 3}, []BlockHash{4, 5, 6}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			idx, err := NewInMemoryIndex(&InMemoryIndexConfig{Size: 64, PodCacheSize: 4})
			require.NoError(t, err)
			idx.setEngineMappings(nil, []BlockHash{101}, tc.first)
			idx.setEngineMappings(nil, []BlockHash{101}, tc.second)

			groups, err := idx.GetRequestKeys(t.Context(), []BlockHash{101})
			require.NoError(t, err)
			require.Equal(t, tc.second, groups[0])
			require.Equal(t, len(groups[0]), cap(groups[0]), "an append would write into the stored run's spare capacity")
		})
	}
}
