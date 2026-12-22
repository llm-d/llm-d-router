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
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestEngineToRequestMapping_OneToOne(t *testing.T) {
	engineKeys := []BlockHash{100, 200, 300, 400}
	requestKeys := []BlockHash{1000, 2000, 3000, 4000}

	mappings, err := engineToRequestMapping(engineKeys, requestKeys)
	require.NoError(t, err)

	require.Len(t, mappings, 4)
	for i, ek := range engineKeys {
		rks, ok := mappings[ek]
		require.True(t, ok, "engine key %d should be present", ek)
		assert.Equal(t, []BlockHash{requestKeys[i]}, rks)
	}
}

func TestEngineToRequestMapping_ManyToOne(t *testing.T) {
	engineKeys := []BlockHash{10, 11, 12, 13}
	requestKeys := []BlockHash{9000}

	mappings, err := engineToRequestMapping(engineKeys, requestKeys)
	require.NoError(t, err)

	require.Len(t, mappings, 4)
	// Only the last engine key ends the canonical block; the others end inside it.
	for _, ek := range engineKeys[:3] {
		rks, ok := mappings[ek]
		require.True(t, ok, "engine key %d should be present", ek)
		assert.Equal(t, []BlockHash{9000, EmptyBlockHash}, rks,
			"engine key %d ends inside the canonical block", ek)
	}
	assert.Equal(t, []BlockHash{9000}, mappings[engineKeys[3]])
}

func TestEngineToRequestMapping_NonDividing(t *testing.T) {
	// 8 engine blocks of 24 tokens over 3 canonical blocks of 64: only block 7
	// ends a canonical block at token 192. Blocks 2 and 5 end at tokens 72 and
	// 144, inside canonical blocks 1 and 2.
	engineKeys := []BlockHash{10, 11, 12, 13, 14, 15, 16, 17}
	requestKeys := []BlockHash{9000, 9001, 9002}

	mappings, err := engineToRequestMapping(engineKeys, requestKeys)
	require.NoError(t, err)

	require.Len(t, mappings, 8)
	want := [][]BlockHash{
		{9000, EmptyBlockHash}, {9000, EmptyBlockHash}, {9000, EmptyBlockHash},
		{9001, EmptyBlockHash}, {9001, EmptyBlockHash}, {9001, EmptyBlockHash},
		{9002, EmptyBlockHash}, {9002},
	}
	for i, ek := range engineKeys {
		assert.Equal(t, want[i], mappings[ek], "engine block %d", i)
	}
}

func TestEngineToRequestMapping_StraddlingStore(t *testing.T) {
	// A sub-canonical store that stops short of a canonical block boundary keeps
	// an engine block that straddles one, so the key counts no longer say where a
	// canonical block ends; the block sizes do.
	geometry := EngineGeometry{BlockSize: 24, CanonicalBlockSize: 64}

	threeBlocks := []BlockHash{10, 11, 12}
	mappings, err := engineToRequestMapping(threeBlocks, []BlockHash{9000}, geometry)
	require.NoError(t, err)
	require.Len(t, mappings, 3)
	for i, ek := range threeBlocks {
		assert.Equal(t, []BlockHash{9000, EmptyBlockHash}, mappings[ek],
			"engine block %d ends at token %d, inside canonical block 0", i, (i+1)*24)
	}

	sixBlocks := []BlockHash{20, 21, 22, 23, 24, 25}
	requestKeys := []BlockHash{9000, 9001}
	mappings, err = engineToRequestMapping(sixBlocks, requestKeys, geometry)
	require.NoError(t, err)
	require.Len(t, mappings, 6)
	for i, ek := range sixBlocks {
		assert.Equal(t, []BlockHash{requestKeys[i/3], EmptyBlockHash}, mappings[ek],
			"engine block %d ends at token %d, inside a canonical block", i, (i+1)*24)
	}
}

func TestEngineToRequestMapping_OneToMany(t *testing.T) {
	engineKeys := []BlockHash{100}
	requestKeys := []BlockHash{1000, 2000, 3000, 4000}

	mappings, err := engineToRequestMapping(engineKeys, requestKeys)
	require.NoError(t, err)

	require.Len(t, mappings, 1)
	rks := mappings[BlockHash(100)]
	assert.Equal(t, []BlockHash{1000, 2000, 3000, 4000}, rks,
		"single engine key should map to all request keys in order")
}

func TestEngineToRequestMapping_EmptySlices(t *testing.T) {
	mappings, err := engineToRequestMapping(nil, nil)
	require.NoError(t, err)
	assert.Empty(t, mappings)

	mappings, err = engineToRequestMapping([]BlockHash{}, []BlockHash{1})
	require.NoError(t, err)
	assert.Empty(t, mappings)

	mappings, err = engineToRequestMapping([]BlockHash{1}, []BlockHash{})
	require.NoError(t, err)
	assert.Empty(t, mappings)
}

func TestEngineToRequestMapping_ScoreOrder(t *testing.T) {
	engineKeys := []BlockHash{100}
	requestKeys := []BlockHash{1000, 2000, 3000}

	mappings, err := engineToRequestMapping(engineKeys, requestKeys)
	require.NoError(t, err)

	rks := mappings[BlockHash(100)]
	require.Len(t, rks, 3)
	for j, rk := range rks {
		assert.Equal(t, requestKeys[j], rk,
			"relative index %d should correspond to requestKeys[%d]", j, j)
	}
}

func TestEngineToRequestMapping_StraddlingTail(t *testing.T) {
	// 10 engine blocks of 48 tokens leave 7 request keys, so the last kept block
	// stops at token 480 while the canonical chain ends at 448. Blocks 3 and 7 end
	// at tokens 192 and 384, on canonical boundaries, and the count ratio puts
	// block 7 on request key 4 instead of 5.
	geometry := EngineGeometry{BlockSize: 48, CanonicalBlockSize: 64}
	engineKeys := []BlockHash{10, 11, 12, 13, 14, 15, 16, 17, 18, 19}
	requestKeys := []BlockHash{9000, 9001, 9002, 9003, 9004, 9005, 9006}

	mappings, err := engineToRequestMapping(engineKeys, requestKeys, geometry)
	require.NoError(t, err)

	want := [][]BlockHash{
		{9000, EmptyBlockHash}, {9000, EmptyBlockHash}, {9001, EmptyBlockHash},
		{9002},
		{9002, EmptyBlockHash}, {9003, EmptyBlockHash}, {9004, EmptyBlockHash},
		{9005},
		{9005, EmptyBlockHash}, {9006, EmptyBlockHash},
	}
	require.Len(t, mappings, len(engineKeys))
	for i, ek := range engineKeys {
		assert.Equal(t, want[i], mappings[ek], "engine block %d", i)
	}
}

func TestEngineToRequestMapping_LargeMisaligned(t *testing.T) {
	engineKeys := []BlockHash{101, 102, 103, 104}
	requestKeys := make([]BlockHash, 33)
	for i := range requestKeys {
		requestKeys[i] = BlockHash(9000 + i)
	}

	mappings, err := engineToRequestMapping(engineKeys, requestKeys,
		EngineGeometry{BlockSize: 528, CanonicalBlockSize: 64})
	require.NoError(t, err)
	want := [][]BlockHash{
		append(slices.Clone(requestKeys[:8]), EmptyBlockHash),
		append(slices.Clone(requestKeys[8:16]), EmptyBlockHash),
		append(slices.Clone(requestKeys[16:24]), EmptyBlockHash),
		slices.Clone(requestKeys[24:]),
	}
	for i, engineKey := range engineKeys {
		assert.Equal(t, want[i], mappings[engineKey], "engine key %d", i)
	}

	tests := []struct {
		offset int
		from   int
		to     int
		mark   bool
	}{
		{offset: 0, from: 0, to: 8, mark: true},
		{offset: 16, from: 8, to: 16, mark: true},
		{offset: 32, from: 16, to: 24, mark: true},
		{offset: 48, from: 24, to: 33},
	}
	for i, tt := range tests {
		got, err := engineToRequestMapping(
			[]BlockHash{engineKeys[i]}, requestKeys[tt.from:tt.to],
			EngineGeometry{BlockSize: 528, CanonicalBlockSize: 64, TokenOffset: tt.offset})
		require.NoError(t, err)
		wantRange := slices.Clone(requestKeys[tt.from:tt.to])
		if tt.mark {
			wantRange = append(wantRange, EmptyBlockHash)
		}
		assert.Equal(t, wantRange, got[engineKeys[i]], "separate event %d", i)
		assert.Equal(t, mappings[engineKeys[i]], got[engineKeys[i]],
			"mapping must not depend on event batching")
	}
}

func TestEngineToRequestMapping_RejectsInconsistentGeometry(t *testing.T) {
	_, err := engineToRequestMapping(
		[]BlockHash{1}, []BlockHash{10, 11},
		EngineGeometry{BlockSize: 528, CanonicalBlockSize: 64, TokenOffset: 16})
	require.Error(t, err)

	_, err = engineToRequestMapping(
		[]BlockHash{1}, []BlockHash{10},
		EngineGeometry{BlockSize: 528, CanonicalBlockSize: 64, TokenOffset: 64})
	require.Error(t, err)
}

func TestEngineToRequestMapping_LargeAlignedGeometry(t *testing.T) {
	engineKeys := []BlockHash{11, 12}
	requestKeys := []BlockHash{21, 22, 23, 24}
	mappings, err := engineToRequestMapping(engineKeys, requestKeys,
		EngineGeometry{BlockSize: 128, CanonicalBlockSize: 64})
	require.NoError(t, err)
	assert.Equal(t, requestKeys[:2], mappings[engineKeys[0]])
	assert.Equal(t, requestKeys[2:], mappings[engineKeys[1]])
}
