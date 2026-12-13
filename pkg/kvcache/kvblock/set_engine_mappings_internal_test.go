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
		requestKeys := distinctKeys(rng, r)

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
		idx.setEngineMappings(engineKeys, requestKeys, geometry...)

		require.Equal(t, len(want), idx.engineToRequestKeys.Len(),
			"iter %d: e=%d r=%d", iter, e, r)
		for ek, wantRks := range want {
			gotRks, ok := idx.engineToRequestKeys.Peek(ek)
			require.True(t, ok, "iter %d: engine key %s missing", iter, ek)
			require.Equal(t, wantRks, gotRks, "iter %d: engine key %s", iter, ek)
		}
	}
}
