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

	mappings := engineToRequestMapping(engineKeys, requestKeys)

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

	mappings := engineToRequestMapping(engineKeys, requestKeys)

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

	mappings := engineToRequestMapping(engineKeys, requestKeys)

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
	mappings := engineToRequestMapping(threeBlocks, []BlockHash{9000}, geometry)
	require.Len(t, mappings, 3)
	for i, ek := range threeBlocks {
		assert.Equal(t, []BlockHash{9000, EmptyBlockHash}, mappings[ek],
			"engine block %d ends at token %d, inside canonical block 0", i, (i+1)*24)
	}

	sixBlocks := []BlockHash{20, 21, 22, 23, 24, 25}
	requestKeys := []BlockHash{9000, 9001}
	mappings = engineToRequestMapping(sixBlocks, requestKeys, geometry)
	require.Len(t, mappings, 6)
	for i, ek := range sixBlocks {
		assert.Equal(t, []BlockHash{requestKeys[i/3], EmptyBlockHash}, mappings[ek],
			"engine block %d ends at token %d, inside a canonical block", i, (i+1)*24)
	}
}

func TestEngineToRequestMapping_MisalignedStore(t *testing.T) {
	// An engine block of 528 tokens ends inside a canonical block of 64 unless
	// it is the fourth of its store: 528, 1056 and 1584 are not multiples of 64,
	// 2112 is. A child chained on one of the first three would be hashed from
	// the last canonical boundary instead of the engine block's end.
	geometry := EngineGeometry{BlockSize: 528, CanonicalBlockSize: 64}
	requestKeys := make([]BlockHash, 33)
	for i := range requestKeys {
		requestKeys[i] = BlockHash(9000 + i)
	}

	oneBlock := engineToRequestMapping([]BlockHash{10}, requestKeys[:8], geometry)
	assert.Equal(t, append(slices.Clone(requestKeys[:8]), EmptyBlockHash), oneBlock[BlockHash(10)],
		"the block ends at token 528, inside canonical block 8")

	fourBlocks := []BlockHash{20, 21, 22, 23}
	mappings := engineToRequestMapping(fourBlocks, requestKeys, geometry)
	require.Len(t, mappings, 4)
	for i, ek := range fourBlocks[:3] {
		rks := mappings[ek]
		assert.Equal(t, EmptyBlockHash, rks[len(rks)-1], "engine block %d ends at token %d", i, (i+1)*528)
	}
	assert.Equal(t, requestKeys[24:], mappings[BlockHash(23)], "the fourth block ends at token 2112, a canonical boundary")
	// Each block takes the canonical blocks whose last token it holds, whatever
	// the store size: the first block gets the same eight request keys here as
	// alone, and canonical block 8 (tokens 512 to 575) goes to the second.
	assert.Equal(t, oneBlock[BlockHash(10)], append(slices.Clone(requestKeys[:8]), EmptyBlockHash))
	assert.Equal(t, append(slices.Clone(requestKeys[:8]), EmptyBlockHash), mappings[BlockHash(20)])
	assert.Equal(t, append(slices.Clone(requestKeys[8:16]), EmptyBlockHash), mappings[BlockHash(21)])
	assert.Equal(t, append(slices.Clone(requestKeys[16:24]), EmptyBlockHash), mappings[BlockHash(22)])

	// Sizes that divide leave every block on a boundary.
	even := engineToRequestMapping([]BlockHash{30, 31}, requestKeys[:4], EngineGeometry{BlockSize: 128, CanonicalBlockSize: 64})
	assert.Equal(t, requestKeys[:2], even[BlockHash(30)])
	assert.Equal(t, requestKeys[2:4], even[BlockHash(31)])
}

func TestEngineToRequestMapping_OneToMany(t *testing.T) {
	engineKeys := []BlockHash{100}
	requestKeys := []BlockHash{1000, 2000, 3000, 4000}

	mappings := engineToRequestMapping(engineKeys, requestKeys)

	require.Len(t, mappings, 1)
	rks := mappings[BlockHash(100)]
	assert.Equal(t, []BlockHash{1000, 2000, 3000, 4000}, rks,
		"single engine key should map to all request keys in order")
}

func TestEngineToRequestMapping_EmptySlices(t *testing.T) {
	mappings := engineToRequestMapping(nil, nil)
	assert.Empty(t, mappings)

	mappings = engineToRequestMapping([]BlockHash{}, []BlockHash{1})
	assert.Empty(t, mappings)

	mappings = engineToRequestMapping([]BlockHash{1}, []BlockHash{})
	assert.Empty(t, mappings)
}

func TestEngineToRequestMapping_ScoreOrder(t *testing.T) {
	engineKeys := []BlockHash{100}
	requestKeys := []BlockHash{1000, 2000, 3000}

	mappings := engineToRequestMapping(engineKeys, requestKeys)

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

	mappings := engineToRequestMapping(engineKeys, requestKeys, geometry)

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
