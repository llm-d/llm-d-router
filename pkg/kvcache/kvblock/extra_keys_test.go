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

package kvblock_test

import (
	"math"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

// ---------------------------------------------------------------------------
// ParseRawExtraKeys
// ---------------------------------------------------------------------------

func TestParseRawExtraKeys_Nil(t *testing.T) {
	result, err := kvblock.ParseRawExtraKeys(nil, "")
	require.NoError(t, err)
	assert.Nil(t, result)
}

func TestParseRawExtraKeys_NilInnerEntries(t *testing.T) {
	raw := [][]any{nil, nil, nil}
	result, err := kvblock.ParseRawExtraKeys(raw, "")
	require.NoError(t, err)
	require.Len(t, result, 3)
	for _, r := range result {
		assert.Nil(t, r)
	}
}

func TestParseRawExtraKeys_BareStringIdentifiers(t *testing.T) {
	// vLLM v0.18.0+ sends bare identifier strings per block.
	raw := [][]any{
		{"hash_A"},           // one MM entry
		{"hash_A"},           // continuation block
		nil,                  // text block
		{"hash_B"},           // different image
		{"hash_B", "hash_C"}, // two overlapping images
	}

	result, err := kvblock.ParseRawExtraKeys(raw, "")
	require.NoError(t, err)
	require.Len(t, result, 5)

	require.NotNil(t, result[0])
	assert.Equal(t, "hash_A", result[0].MMHashes[0].Hash)

	require.NotNil(t, result[1])
	assert.Equal(t, "hash_A", result[1].MMHashes[0].Hash)

	assert.Nil(t, result[2])

	require.NotNil(t, result[3])
	assert.Equal(t, "hash_B", result[3].MMHashes[0].Hash)

	require.NotNil(t, result[4])
	require.Len(t, result[4].MMHashes, 2)
	assert.Equal(t, "hash_B", result[4].MMHashes[0].Hash)
	assert.Equal(t, "hash_C", result[4].MMHashes[1].Hash)
}

func TestParseRawExtraKeys_LegacyTuples(t *testing.T) {
	// Legacy format: [hash, offset] tuples.
	raw := [][]any{
		{[]any{"hash_A", int64(15)}},
		{[]any{"hash_A", int64(-1)}},
		nil,
		{[]any{"hash_B", int64(2)}},
		{[]any{"hash_B", int64(-14)}, []any{"hash_C", int64(5)}},
	}

	result, err := kvblock.ParseRawExtraKeys(raw, "")
	require.NoError(t, err)
	require.Len(t, result, 5)

	require.NotNil(t, result[0])
	assert.Equal(t, "hash_A", result[0].MMHashes[0].Hash)

	require.NotNil(t, result[1])
	assert.Equal(t, "hash_A", result[1].MMHashes[0].Hash)

	assert.Nil(t, result[2])

	require.NotNil(t, result[3])
	assert.Equal(t, "hash_B", result[3].MMHashes[0].Hash)

	require.NotNil(t, result[4])
	require.Len(t, result[4].MMHashes, 2)
	assert.Equal(t, "hash_B", result[4].MMHashes[0].Hash)
	assert.Equal(t, "hash_C", result[4].MMHashes[1].Hash)
}

func TestParseRawExtraKeys_FirstContinuation(t *testing.T) {
	for _, tt := range []struct {
		name     string
		keys     []any
		loraName string
		want     kvblock.MMContinuation
	}{
		{"bare identifier", []any{"img"}, "", kvblock.MMContinuationUnknown},
		{"non-negative offset", []any{[]any{"img", int64(0)}}, "", kvblock.MMContinuationNew},
		{"negative offset", []any{[]any{"img", int64(-6)}}, "", kvblock.MMContinuationContinues},
		{"int8 negative (msgpack fixint)", []any{[]any{"img", int8(-6)}}, "", kvblock.MMContinuationContinues},
		{"int16 negative", []any{[]any{"img", int16(-200)}}, "", kvblock.MMContinuationContinues},
		{"uint8 positive", []any{[]any{"img", uint8(200)}}, "", kvblock.MMContinuationNew},
		{"only the first entry counts", []any{[]any{"a", int64(-6)}, []any{"b", int64(4)}}, "", kvblock.MMContinuationContinues},
		{"after the LoRA name", []any{"adapter-1", []any{"img", int64(-6)}}, "adapter-1", kvblock.MMContinuationContinues},
		{"skipped pair does not count", []any{[]any{int64(7), int64(3)}, []any{"img", int64(-6)}}, "", kvblock.MMContinuationContinues},
	} {
		t.Run(tt.name, func(t *testing.T) {
			result, err := kvblock.ParseRawExtraKeys([][]any{tt.keys}, tt.loraName)
			require.NoError(t, err)
			require.NotNil(t, result[0])
			assert.Equal(t, tt.want, result[0].FirstContinuation)
		})
	}
}

func TestParseRawExtraKeys_MMOffsets(t *testing.T) {
	for _, tt := range []struct {
		name string
		keys []any
		want []int
	}{
		{"tuples", []any{[]any{"a", int64(-6)}, []any{"b", int8(4)}}, []int{-6, 4}},
		{"salt is not an item", []any{[]any{"img", int64(4)}, "salt"}, []int{4}},
		{"unsigned offset", []any{[]any{"img", uint16(300)}}, []int{300}},
		{"bare identifiers", []any{"a", "b"}, nil},
		{"tuple without an offset", []any{[]any{"img"}}, nil},
	} {
		t.Run(tt.name, func(t *testing.T) {
			result, err := kvblock.ParseRawExtraKeys([][]any{tt.keys}, "")
			require.NoError(t, err)
			require.NotNil(t, result[0])
			assert.Equal(t, tt.want, result[0].MMOffsets)
		})
	}
}

func TestParseRawExtraKeys_MMLengths(t *testing.T) {
	t.Parallel()

	for _, tt := range []struct {
		name        string
		keys        []any
		wantOffsets []int
		wantLengths []int
		wantSalt    string
	}{
		{
			name:        "three_element_tuples",
			keys:        []any{[]any{"a", int64(-4), int64(8)}, []any{"b", int8(10), uint8(6)}},
			wantOffsets: []int{-4, 10},
			wantLengths: []int{8, 6},
		},
		{
			name:        "two_element_tuples_have_nil_lengths",
			keys:        []any{[]any{"a", int64(4)}},
			wantOffsets: []int{4},
			wantLengths: nil,
		},
		{
			name:        "mixed_three_then_two_drops_lengths",
			keys:        []any{[]any{"a", int64(0), int64(4)}, []any{"b", int64(6)}},
			wantOffsets: []int{0, 6},
			wantLengths: nil,
		},
		{
			name:        "mixed_two_then_three_drops_lengths",
			keys:        []any{[]any{"a", int64(0)}, []any{"b", int64(6), int64(4)}},
			wantOffsets: []int{0, 6},
			wantLengths: nil,
		},
		{
			name:        "zero_length_drops_lengths",
			keys:        []any{[]any{"a", int64(0), int64(0)}},
			wantOffsets: []int{0},
			wantLengths: nil,
		},
		{
			name:        "negative_length_drops_lengths",
			keys:        []any{[]any{"a", int64(0), int64(-2)}},
			wantOffsets: []int{0},
			wantLengths: nil,
		},
		{
			name:        "non_integer_length_drops_lengths",
			keys:        []any{[]any{"a", int64(0), "bad"}},
			wantOffsets: []int{0},
			wantLengths: nil,
		},
		{
			name:        "three_element_tuple_with_typed_cache_salt",
			keys:        []any{[]any{"img", int64(4), int64(8)}, kvblock.CacheSaltKey("tenant-a")},
			wantOffsets: []int{4},
			wantLengths: []int{8},
			wantSalt:    "tenant-a",
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			result, err := kvblock.ParseRawExtraKeys([][]any{tt.keys}, "")
			require.NoError(t, err)
			require.NotNil(t, result[0])
			assert.Equal(t, tt.wantOffsets, result[0].MMOffsets)
			assert.Equal(t, tt.wantLengths, result[0].MMLengths)
			assert.Equal(t, tt.wantSalt, result[0].CacheSalt)
		})
	}
}

func TestComposeAndValidateSGLangMMCacheSalt(t *testing.T) {
	t.Parallel()

	assert.Empty(t, kvblock.ComposeSGLangMMCacheSalt("tenant-a", nil))
	assert.Empty(t, kvblock.ComposeSGLangMMCacheSalt("tenant-a", []string{}))
	assert.Empty(t, kvblock.ComposeSGLangMMCacheSalt("tenant-a", []string{""}))
	assert.Empty(t, kvblock.ComposeSGLangMMCacheSalt("tenant-a", []string{"img-1", ""}))

	const scopedPrefix = "llm-d-mm-v1:"
	s1 := kvblock.ComposeSGLangMMCacheSalt("", []string{"img-1"})
	s2 := kvblock.ComposeSGLangMMCacheSalt("tenant-a", []string{"img-1"})
	s3 := kvblock.ComposeSGLangMMCacheSalt("tenant-a", []string{"img-2"})
	assert.True(t, strings.HasPrefix(s1, scopedPrefix))
	assert.True(t, kvblock.IsScopedSGLangMMCacheSalt(s1))
	assert.True(t, kvblock.IsScopedSGLangMMCacheSalt(s2))
	assert.Equal(t, s2, kvblock.ComposeSGLangMMCacheSalt("tenant-a", []string{"img-1"}))
	assert.NotEqual(t, s1, s2)
	assert.NotEqual(t, s2, s3)

	// Length-prefixed framing prevents boundary collisions across salt and labels.
	// The first pair produces identical unprefixed-salt bytes:
	// u64le(2) || u64le(9) || "a" || u64le(1) || u64le(1) || "b".
	assert.NotEqual(t,
		kvblock.ComposeSGLangMMCacheSalt("", []string{"a\x01\x00\x00\x00\x00\x00\x00\x00", "b"}),
		kvblock.ComposeSGLangMMCacheSalt("\x02\x00\x00\x00\x00\x00\x00\x00\x09\x00\x00\x00\x00\x00\x00\x00a", []string{"b"}),
	)
	assert.NotEqual(t,
		kvblock.ComposeSGLangMMCacheSalt("", []string{"ab", "c"}),
		kvblock.ComposeSGLangMMCacheSalt("", []string{"a", "bc"}),
	)
	assert.NotEqual(t,
		kvblock.ComposeSGLangMMCacheSalt("", []string{"a", "b"}),
		kvblock.ComposeSGLangMMCacheSalt("", []string{"b", "a"}),
	)

	for _, tt := range []struct {
		name string
		salt string
		want bool
	}{
		{name: "valid_composed", salt: s1, want: true},
		{name: "empty", salt: "", want: false},
		{name: "plain_tenant_salt", salt: "tenant-a", want: false},
		{name: "sglang_engine_salt", salt: "sglang-mm-v1:" + strings.Repeat("a", 64), want: false},
		{name: "short_digest", salt: scopedPrefix + strings.Repeat("a", 63), want: false},
		{name: "long_digest", salt: scopedPrefix + strings.Repeat("a", 65), want: false},
		{name: "uppercase_hex_rejected", salt: scopedPrefix + strings.Repeat("A", 64), want: false},
		{name: "non_hex_rejected", salt: scopedPrefix + strings.Repeat("g", 64), want: false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			assert.Equal(t, tt.want, kvblock.IsScopedSGLangMMCacheSalt(tt.salt))
		})
	}
}

func TestParseRawExtraKeys_CacheSalt(t *testing.T) {
	features := func(salt string, hashes ...string) *kvblock.BlockExtraFeatures {
		f := &kvblock.BlockExtraFeatures{CacheSalt: salt}
		for _, h := range hashes {
			f.MMHashes = append(f.MMHashes, kvblock.MMHash{Hash: h})
		}
		return f
	}
	for _, tt := range []struct {
		name     string
		raw      [][]any
		loraName string
		want     []*kvblock.BlockExtraFeatures
	}{
		{
			name: "salt after an item",
			raw:  [][]any{{[]any{"img", int64(4)}, "salt"}, {[]any{"img", int64(-12)}}},
			want: []*kvblock.BlockExtraFeatures{features("salt", "img"), features("", "img")},
		},
		{
			name: "salt alone in block 0, item in a later block",
			raw:  [][]any{{"salt"}, {[]any{"img", int64(4)}}, nil},
			want: []*kvblock.BlockExtraFeatures{features("salt"), features("", "img"), nil},
		},
		{
			name:     "LoRA name, item and salt in block 0",
			raw:      [][]any{{"adapter", []any{"img", int64(4)}, "salt"}},
			loraName: "adapter",
			want:     []*kvblock.BlockExtraFeatures{features("salt", "img")},
		},
		{
			name: "salt without items stays an MM hash",
			raw:  [][]any{{"salt"}, nil},
			want: []*kvblock.BlockExtraFeatures{features("", "salt"), nil},
		},
		{
			name: "bare identifiers stay MM hashes",
			raw:  [][]any{{"img", "salt"}, {"img"}},
			want: []*kvblock.BlockExtraFeatures{features("", "img", "salt"), features("", "img")},
		},
		{
			name: "typed_cache_salt_key_without_tuples",
			raw:  [][]any{{kvblock.CacheSaltKey("salt")}, nil},
			want: []*kvblock.BlockExtraFeatures{features("salt"), nil},
		},
		{
			name:     "typed_cache_salt_key_matching_lora_name",
			raw:      [][]any{{kvblock.CacheSaltKey("adapter")}, nil},
			loraName: "adapter",
			want:     []*kvblock.BlockExtraFeatures{features("adapter"), nil},
		},
		{
			name: "typed_cache_salt_key_with_items",
			raw:  [][]any{{[]any{"img", int64(4)}, kvblock.CacheSaltKey("salt")}},
			want: []*kvblock.BlockExtraFeatures{features("salt", "img")},
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			result, err := kvblock.ParseRawExtraKeys(tt.raw, tt.loraName)
			require.NoError(t, err)
			require.Len(t, result, len(tt.want))
			for i, want := range tt.want {
				if want == nil {
					assert.Nil(t, result[i], "block %d", i)
					continue
				}
				require.NotNil(t, result[i], "block %d", i)
				assert.Equal(t, want.MMHashes, result[i].MMHashes, "block %d", i)
				assert.Equal(t, want.CacheSalt, result[i].CacheSalt, "block %d", i)
			}
		})
	}
}

func TestParseRawExtraKeys_SkipsUnknownEntryTypes(t *testing.T) {
	// Non-string, non-tuple entries (e.g. numeric LoRA ids) should be skipped.
	raw := [][]any{
		{int64(42), "valid_hash"},
	}

	result, err := kvblock.ParseRawExtraKeys(raw, "")
	require.NoError(t, err)
	require.NotNil(t, result[0])
	require.Len(t, result[0].MMHashes, 1)
	assert.Equal(t, "valid_hash", result[0].MMHashes[0].Hash)
}

func TestParseRawExtraKeys_LoRAName(t *testing.T) {
	for _, tt := range []struct {
		name     string
		raw      [][]any
		loraName string
		want     [][]string
	}{
		{
			name:     "adapter-only block has no features",
			raw:      [][]any{{"adapter-1"}, {"adapter-1"}},
			loraName: "adapter-1",
			want:     [][]string{nil, nil},
		},
		{
			name:     "entries after the adapter are kept",
			raw:      [][]any{{"adapter-1", "img-1", "salt-1"}, {"adapter-1", "img-1"}},
			loraName: "adapter-1",
			want:     [][]string{{"img-1", "salt-1"}, {"img-1"}},
		},
		{
			name:     "adapter name outside the first position is kept",
			raw:      [][]any{{"img-1", "adapter-1"}},
			loraName: "adapter-1",
			want:     [][]string{{"img-1", "adapter-1"}},
		},
		{
			name:     "no adapter strips nothing",
			raw:      [][]any{{"adapter-1"}},
			loraName: "",
			want:     [][]string{{"adapter-1"}},
		},
		{
			name:     "another adapter's name is kept",
			raw:      [][]any{{"adapter-2", "img-1"}},
			loraName: "adapter-1",
			want:     [][]string{{"adapter-2", "img-1"}},
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			result, err := kvblock.ParseRawExtraKeys(tt.raw, tt.loraName)
			require.NoError(t, err)
			require.Len(t, result, len(tt.want))
			for i, want := range tt.want {
				if want == nil {
					assert.Nil(t, result[i], "block %d", i)
					continue
				}
				require.NotNil(t, result[i], "block %d", i)
				got := make([]string, len(result[i].MMHashes))
				for j, h := range result[i].MMHashes {
					got[j] = h.Hash
				}
				assert.Equal(t, want, got, "block %d", i)
			}
		})
	}
}

// ---------------------------------------------------------------------------
// ComputeBlockExtraFeatures
// ---------------------------------------------------------------------------

func TestComputeBlockExtraFeatures_NoOverlap(t *testing.T) {
	result := kvblock.ComputeBlockExtraFeatures(nil, nil, 16, 64)
	assert.Nil(t, result)
}

func TestComputeBlockExtraFeatures_SingleImage(t *testing.T) {
	// Image occupies tokens 0..47 (3 full blocks of size 16).
	mmHashes := map[string][]string{"image": {"hash_A"}}
	mmPlaceholders := map[string][]kvblock.PlaceholderRange{
		"image": {{Offset: 0, Length: 48}},
	}

	result := kvblock.ComputeBlockExtraFeatures(mmHashes, mmPlaceholders, 16, 64)
	require.Len(t, result, 4) // 64/16 = 4 blocks

	// Blocks 0-2 should have the image identifier.
	require.NotNil(t, result[0])
	assert.Equal(t, "hash_A", result[0].MMHashes[0].Hash)

	require.NotNil(t, result[1])
	assert.Equal(t, "hash_A", result[1].MMHashes[0].Hash)

	require.NotNil(t, result[2])
	assert.Equal(t, "hash_A", result[2].MMHashes[0].Hash)

	// Block 3 has no image overlap.
	assert.Nil(t, result[3])
}

func TestComputeBlockExtraFeatures_TextOnlyBlocksBetweenImages(t *testing.T) {
	// Two images with a gap: image 1 tokens [0, 32), text tokens [32, 48), image 2 tokens [48, 80).
	mmHashes := map[string][]string{"image": {"hashA", "hashB"}}
	mmPlaceholders := map[string][]kvblock.PlaceholderRange{
		"image": {{Offset: 0, Length: 32}, {Offset: 48, Length: 32}},
	}

	result := kvblock.ComputeBlockExtraFeatures(mmHashes, mmPlaceholders, 16, 80)
	require.Len(t, result, 5) // 80/16 = 5 blocks

	// Blocks 0,1: image A
	require.NotNil(t, result[0])
	assert.Equal(t, "hashA", result[0].MMHashes[0].Hash)
	require.NotNil(t, result[1])
	assert.Equal(t, "hashA", result[1].MMHashes[0].Hash)

	// Block 2: text only [32, 48) — no overlap with either image.
	assert.Nil(t, result[2])

	// Blocks 3,4: image B
	require.NotNil(t, result[3])
	assert.Equal(t, "hashB", result[3].MMHashes[0].Hash)
	require.NotNil(t, result[4])
	assert.Equal(t, "hashB", result[4].MMHashes[0].Hash)
}

// ---------------------------------------------------------------------------
// MM features affect block hashes — distinguishability
// ---------------------------------------------------------------------------

func TestMMFeatures_DifferentImagesProduceDifferentHashes(t *testing.T) {
	config := &kvblock.TokenProcessorConfig{BlockSizeTokens: 16, HashSeed: "test"}
	processor, err := kvblock.NewChunkedTokenDatabase(config)
	require.NoError(t, err)

	tokens := make([]uint32, 16) // one block
	for i := range tokens {
		tokens[i] = uint32(i + 1) //#nosec G115 -- test data, i < 64
	}

	// Same tokens, different image hashes → different block hashes.
	featA := []*kvblock.BlockExtraFeatures{
		{MMHashes: []kvblock.MMHash{{Hash: "image_hash_A"}}},
	}
	featB := []*kvblock.BlockExtraFeatures{
		{MMHashes: []kvblock.MMHash{{Hash: "image_hash_B"}}},
	}

	keysA, err := processor.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "model", featA)
	require.NoError(t, err)
	keysB, err := processor.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "model", featB)
	require.NoError(t, err)

	assert.NotEqual(t, keysA[0], keysB[0],
		"blocks with different image hashes must produce different block keys")
}

func TestMMFeatures_CacheSaltHashesAfterMMHashes(t *testing.T) {
	config := &kvblock.TokenProcessorConfig{BlockSizeTokens: 16, HashSeed: "test"}
	processor, err := kvblock.NewChunkedTokenDatabase(config)
	require.NoError(t, err)

	tokens := make([]uint32, 32)
	for i := range tokens {
		tokens[i] = uint32(i + 1) //#nosec G115 -- test data, i < 64
	}
	img := kvblock.MMHash{Hash: "img"}
	salt := kvblock.MMHash{Hash: "salt"}
	keys := func(features ...*kvblock.BlockExtraFeatures) []kvblock.BlockHash {
		t.Helper()
		k, err := processor.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "model", features)
		require.NoError(t, err)
		return k
	}

	saltField := keys(&kvblock.BlockExtraFeatures{MMHashes: []kvblock.MMHash{img}, CacheSalt: "salt"}, nil)
	assert.Equal(t, keys(&kvblock.BlockExtraFeatures{MMHashes: []kvblock.MMHash{img, salt}}, nil), saltField,
		"the salt field must hash as an extra key after the MM hashes")
	assert.NotEqual(t, keys(&kvblock.BlockExtraFeatures{MMHashes: []kvblock.MMHash{salt, img}}, nil)[0], saltField[0])
	assert.Equal(t,
		keys(&kvblock.BlockExtraFeatures{MMHashes: []kvblock.MMHash{salt}}, nil),
		keys(&kvblock.BlockExtraFeatures{CacheSalt: "salt"}, nil))
}

func TestMMFeatures_NilFeaturesSameAsTextOnly(t *testing.T) {
	config := &kvblock.TokenProcessorConfig{BlockSizeTokens: 16, HashSeed: "test"}
	processor, err := kvblock.NewChunkedTokenDatabase(config)
	require.NoError(t, err)

	tokens := make([]uint32, 16)
	for i := range tokens {
		tokens[i] = uint32(i + 1) //#nosec G115 -- test data, i < 64
	}

	// nil extraFeatures = text-only
	keysNil, err := processor.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "model", nil)
	require.NoError(t, err)

	// Explicit nil entry per block = also text-only
	keysExplicitNil, err := processor.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "model",
		[]*kvblock.BlockExtraFeatures{nil})
	require.NoError(t, err)

	assert.Equal(t, keysNil[0], keysExplicitNil[0],
		"nil extraFeatures and explicit nil-per-block must produce the same hash")
}

func TestMMFeatures_OnlyAffectOverlappingBlocks(t *testing.T) {
	config := &kvblock.TokenProcessorConfig{BlockSizeTokens: 16, HashSeed: "test"}
	processor, err := kvblock.NewChunkedTokenDatabase(config)
	require.NoError(t, err)

	// 4 blocks of tokens
	tokens := make([]uint32, 64)
	for i := range tokens {
		tokens[i] = uint32(i + 1) //#nosec G115 -- test data, i < 64
	}

	// Text-only baseline
	keysTextOnly, err := processor.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "model", nil)
	require.NoError(t, err)
	require.Len(t, keysTextOnly, 4)

	// Image only in block 2 (index 2)
	features := []*kvblock.BlockExtraFeatures{
		nil, // block 0: text
		nil, // block 1: text
		{MMHashes: []kvblock.MMHash{{Hash: "image_X"}}}, // block 2: image
		nil, // block 3: text
	}
	keysWithImage, err := processor.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "model", features)
	require.NoError(t, err)
	require.Len(t, keysWithImage, 4)

	// Blocks 0 and 1 should be identical (prefix chain before image block).
	assert.Equal(t, keysTextOnly[0], keysWithImage[0], "block 0 should be unaffected by image in block 2")
	assert.Equal(t, keysTextOnly[1], keysWithImage[1], "block 1 should be unaffected by image in block 2")

	// Block 2 should differ (image taints the hash).
	assert.NotEqual(t, keysTextOnly[2], keysWithImage[2], "block 2 should be affected by image")

	// Block 3 should also differ because the prefix chain changed at block 2.
	assert.NotEqual(t, keysTextOnly[3], keysWithImage[3],
		"block 3 hash should change because it chains from the tainted block 2")
}

func TestMMFeatures_MismatchedLengthReturnsError(t *testing.T) {
	config := &kvblock.TokenProcessorConfig{BlockSizeTokens: 16, HashSeed: "test"}
	processor, err := kvblock.NewChunkedTokenDatabase(config)
	require.NoError(t, err)

	tokens := make([]uint32, 32)                   // 2 chunks
	features := []*kvblock.BlockExtraFeatures{nil} // 1 entry — mismatch

	_, err = processor.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "model", features)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "does not match token chunk count")
}

// ---------------------------------------------------------------------------
// ParseRawExtraKeys ↔ ComputeBlockExtraFeatures consistency
// ---------------------------------------------------------------------------

func TestParseAndComputeProduceSameFeatures(t *testing.T) {
	// Simulate: vLLM sends bare identifiers for 3 blocks where an image
	// overlaps blocks 0-2. ComputeBlockExtraFeatures should produce
	// identical MMHash values.
	raw := [][]any{
		{"img_hash"}, // block 0
		{"img_hash"}, // block 1
		{"img_hash"}, // block 2
		nil,          // block 3: text only
	}

	parsed, err := kvblock.ParseRawExtraKeys(raw, "")
	require.NoError(t, err)

	mmHashes := map[string][]string{"image": {"img_hash"}}
	mmPlaceholders := map[string][]kvblock.PlaceholderRange{
		"image": {{Offset: 0, Length: 48}}, // spans blocks 0-2 at blockSize=16
	}
	computed := kvblock.ComputeBlockExtraFeatures(mmHashes, mmPlaceholders, 16, 64)

	require.Len(t, parsed, 4)
	require.Len(t, computed, 4)

	for i := 0; i < 4; i++ {
		if parsed[i] == nil {
			assert.Nil(t, computed[i], "block %d: both should be nil", i)
		} else {
			require.NotNil(t, computed[i], "block %d: both should be non-nil", i)
			assert.Equal(t, parsed[i].MMHashes, computed[i].MMHashes,
				"block %d: parsed and computed MMHashes must match", i)
		}
	}
}

// With lookahead, an item that starts at a block boundary also taints the
// block before it; without lookahead (plain and SGLang bigram pages) it does not.
func TestComputeBlockExtraFeaturesWithLookahead_BoundaryItem(t *testing.T) {
	hashes := map[string][]string{"image": {"img"}}
	ranges := map[string][]kvblock.PlaceholderRange{"image": {{Offset: 4, Length: 4}}}

	plain := kvblock.ComputeBlockExtraFeaturesWithLookahead(hashes, ranges, 4, 12, 0)
	assert.Equal(t, kvblock.ComputeBlockExtraFeatures(hashes, ranges, 4, 12), plain)
	assert.Len(t, plain, 3)
	assert.Nil(t, plain[0])
	assert.Equal(t, []kvblock.MMHash{{Hash: "img"}}, plain[1].MMHashes)
	assert.Nil(t, plain[2])

	lookahead := kvblock.ComputeBlockExtraFeaturesWithLookahead(hashes, ranges, 4, 12, 1)
	assert.Len(t, lookahead, 3)
	assert.Equal(t, []kvblock.MMHash{{Hash: "img"}}, lookahead[0].MMHashes, "block 0 is hashed over token 4")
	assert.Equal(t, []kvblock.MMHash{{Hash: "img"}}, lookahead[1].MMHashes)
	assert.Nil(t, lookahead[2], "the image ends at 8, so block 2's window [8, 13) does not overlap it")

	// An item that starts one token past the window is not listed.
	late := kvblock.ComputeBlockExtraFeaturesWithLookahead(hashes,
		map[string][]kvblock.PlaceholderRange{"image": {{Offset: 5, Length: 3}}}, 4, 12, 1)
	assert.Nil(t, late[0])
	assert.Equal(t, []kvblock.MMHash{{Hash: "img"}}, late[1].MMHashes)
}

func TestComputeBlockExtraFeatures_OverflowAndInvalidSpans(t *testing.T) {
	t.Parallel()
	mm := func(h string) *kvblock.BlockExtraFeatures {
		return &kvblock.BlockExtraFeatures{MMHashes: []kvblock.MMHash{{Hash: h}}}
	}
	for _, tc := range []struct {
		name      string
		hashes    []string
		ranges    []kvblock.PlaceholderRange
		bs, n, la int
		want      []*kvblock.BlockExtraFeatures
	}{
		{"overflow_taints_blocks", []string{"a"}, []kvblock.PlaceholderRange{{Offset: 1, Length: math.MaxInt}}, 16, 32, 0, []*kvblock.BlockExtraFeatures{mm("a"), mm("a")}},
		{"overflow_distinct_hash", []string{"b"}, []kvblock.PlaceholderRange{{Offset: 1, Length: math.MaxInt}}, 16, 32, 0, []*kvblock.BlockExtraFeatures{mm("b"), mm("b")}},
		{"repeated_image_gap", []string{"a", "a"}, []kvblock.PlaceholderRange{{Offset: 0, Length: 16}, {Offset: 32, Length: math.MaxInt}}, 16, 64, 0, []*kvblock.BlockExtraFeatures{mm("a"), nil, mm("a"), mm("a")}},
		{"invalid_spans_skipped", []string{"n", "m", "z", "nl"}, []kvblock.PlaceholderRange{{Offset: -2, Length: 6}, {Offset: math.MinInt, Length: math.MaxInt}, {Offset: 2, Length: 0}, {Offset: 2, Length: -1}}, 4, 16, 0, nil},
		{"lookahead_partial_final", []string{"b", "o"}, []kvblock.PlaceholderRange{{Offset: 4, Length: 2}, {Offset: 12, Length: math.MaxInt}}, 4, 23, 1, []*kvblock.BlockExtraFeatures{mm("b"), mm("b"), mm("o"), mm("o"), mm("o")}},
		{"huge_lookahead_saturates", []string{"l"}, []kvblock.PlaceholderRange{{Offset: 100, Length: 2}}, 4, 12, math.MaxInt, []*kvblock.BlockExtraFeatures{mm("l"), mm("l"), mm("l")}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := kvblock.ComputeBlockExtraFeaturesWithLookahead(map[string][]string{"image": tc.hashes}, map[string][]kvblock.PlaceholderRange{"image": tc.ranges}, tc.bs, tc.n, tc.la)
			assert.Equal(t, tc.want, got)
		})
	}
}
