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

// TestSetEngineMappingsMatchesMapBuild requires setEngineMappings to store
// exactly what engineToRequestMapping builds, over randomized geometries,
// key-count ratios, and boundary placements. Engine keys are distinct per
// call, matching the per-event invariant setEngineMappings documents.
func TestSetEngineMappingsMatchesMapBuild(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	for iter := 0; iter < 500; iter++ {
		e := 1 + rng.Intn(48)
		r := 1 + rng.Intn(48)
		engineKeys := distinctKeys(rng, e)

		var geometry []EngineGeometry
		if rng.Intn(2) == 0 {
			cbs := 2 + rng.Intn(64)
			blockSize := cbs + rng.Intn(2*cbs)
			offset := rng.Intn(cbs)
			r = (offset + e*blockSize) / cbs
			geometry = []EngineGeometry{{
				BlockSize:          blockSize,
				CanonicalBlockSize: cbs,
				TokenOffset:        offset,
			}}
		}
		requestKeys := distinctKeys(rng, r)

		want, err := engineToRequestMapping(engineKeys, requestKeys, geometry...)
		require.NoError(t, err)

		idx, err := NewInMemoryIndex(&InMemoryIndexConfig{Size: 4096, PodCacheSize: 4})
		require.NoError(t, err)
		require.NoError(t, idx.setEngineMappings(engineKeys, requestKeys, geometry...))

		require.Equal(t, len(want), idx.engineToRequestKeys.Len(),
			"iter %d: e=%d r=%d", iter, e, r)
		for ek, wantRks := range want {
			gotRks, ok := idx.engineToRequestKeys.Peek(ek)
			require.True(t, ok, "iter %d: engine key %s missing", iter, ek)
			require.Equal(t, wantRks, gotRks, "iter %d: engine key %s", iter, ek)
		}
	}

	for _, tt := range []struct {
		geometry EngineGeometry
		engine   int
		request  int
	}{
		{geometry: EngineGeometry{BlockSize: 16, CanonicalBlockSize: 64}, engine: 4, request: 1},
		{geometry: EngineGeometry{BlockSize: 24, CanonicalBlockSize: 64}, engine: 8, request: 3},
		{geometry: EngineGeometry{BlockSize: 128, CanonicalBlockSize: 64}, engine: 2, request: 4},
		{geometry: EngineGeometry{BlockSize: 528, CanonicalBlockSize: 64}, engine: 4, request: 33},
		{geometry: EngineGeometry{BlockSize: 528, CanonicalBlockSize: 64, TokenOffset: 16}, engine: 1, request: 8},
		{geometry: EngineGeometry{BlockSize: 528, CanonicalBlockSize: 64, TokenOffset: 48}, engine: 1, request: 9},
	} {
		engineKeys := distinctKeys(rng, tt.engine)
		requestKeys := distinctKeys(rng, tt.request)
		want, err := engineToRequestMapping(engineKeys, requestKeys, tt.geometry)
		require.NoError(t, err)
		idx, err := NewInMemoryIndex(&InMemoryIndexConfig{Size: 4096, PodCacheSize: 4})
		require.NoError(t, err)
		require.NoError(t, idx.setEngineMappings(engineKeys, requestKeys, tt.geometry))
		for ek, wantRks := range want {
			gotRks, ok := idx.engineToRequestKeys.Peek(ek)
			require.True(t, ok)
			require.Equal(t, wantRks, gotRks, "geometry %v engine key %s", tt.geometry, ek)
		}
	}

	geometry := EngineGeometry{BlockSize: 528, CanonicalBlockSize: 64, TokenOffset: 16}
	engineKeys := distinctKeys(rng, 1)
	requestKeys := distinctKeys(rng, 8)
	want, err := engineToRequestMapping(engineKeys, requestKeys, geometry)
	require.NoError(t, err)
	idx, err := NewInMemoryIndex(&InMemoryIndexConfig{Size: 4096, PodCacheSize: 4})
	require.NoError(t, err)
	require.NoError(t, idx.setEngineMappings(engineKeys, requestKeys, geometry))
	for ek, wantRks := range want {
		gotRks, ok := idx.engineToRequestKeys.Peek(ek)
		require.True(t, ok)
		require.Equal(t, wantRks, gotRks)
	}

	_, err = engineToRequestMapping(engineKeys, requestKeys[:7], geometry)
	require.Error(t, err, "inconsistent token geometry must not fall back to ratio mapping")
}

// TestSetEngineMappingsIndependentOfCallerBuffer requires the stored mappings
// to survive the caller rewriting the requestKeys it passed: the walk clones
// once per call rather than retaining subslices of the caller's array.
func TestSetEngineMappingsIndependentOfCallerBuffer(t *testing.T) {
	engineKeys := []BlockHash{101, 102, 103}
	requestKeys := []BlockHash{1, 2, 3}
	want, err := engineToRequestMapping(engineKeys, requestKeys)
	require.NoError(t, err)

	idx, err := NewInMemoryIndex(&InMemoryIndexConfig{Size: 64, PodCacheSize: 4})
	require.NoError(t, err)
	require.NoError(t, idx.setEngineMappings(engineKeys, requestKeys))
	for i := range requestKeys {
		requestKeys[i] = BlockHash(1000 + i)
	}

	for ek, wantRks := range want {
		gotRks, ok := idx.engineToRequestKeys.Peek(ek)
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
	require.NoError(t, idx.setEngineMappings(engineKeys, requestKeys))

	first, ok := idx.engineToRequestKeys.Peek(engineKeys[0])
	require.True(t, ok, "engine key %s missing", engineKeys[0])
	_ = append(first, 999)

	second, ok := idx.engineToRequestKeys.Peek(engineKeys[1])
	require.True(t, ok, "engine key %s missing", engineKeys[1])
	require.Equal(t, []BlockHash{5, 6, 7, 8}, second,
		"append on the first run reached the second engine key's run")
}
