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

package preciseprefixcache

import (
	"context"
	"math"
	"testing"

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/test/utils"
)

// computeBlockKeys returns one MM content value per returned prompt, aligned
// positionally with the keys; prompts with no keys are skipped from both
// slices.
func TestComputeBlockKeys_PerPromptMMContent(t *testing.T) {
	ctx := utils.NewTestContext(t)

	twoBlocks := make([]uint32, 2*testBlockSize)
	for i := range twoBlocks {
		twoBlocks[i] = uint32(i)
	}
	short := []uint32{1, 2, 3}

	idx := &fakeKVCacheIndexer{
		computeFromTokens: func(_ context.Context, ts []uint32, _ string, _ []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
			if len(ts) < testBlockSize {
				return nil, nil
			}
			return []kvblock.BlockHash{0xA1, 0xA2}, nil
		},
	}

	img := fwkrequest.MultiModalFeature{Modality: reqcommon.ModalityImage, Hash: "a", Offset: 0, Length: 16}
	audio := fwkrequest.MultiModalFeature{Modality: reqcommon.ModalityAudio, Hash: "b", Offset: 16, Length: 16}

	req := &scheduling.InferenceRequest{
		TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{
				Prompts: []fwkrequest.PromptTokens{
					{TokenIDs: twoBlocks, MultiModalFeatures: []fwkrequest.MultiModalFeature{img}},
					{TokenIDs: short},
					{TokenIDs: twoBlocks},
					{TokenIDs: twoBlocks, MultiModalFeatures: []fwkrequest.MultiModalFeature{audio}},
				},
			},
		},
	}

	keys, mmContent, servable, err := computeBlockKeys(ctx, idx, req, kvblock.CacheFormat{BlockSize: testBlockSize})
	require.NoError(t, err)
	require.Len(t, keys, 3, "the short prompt yields no keys and is skipped")
	assert.Equal(t, []int{1, 1, 1}, servable,
		"a prompt that ends on a block boundary cannot be served its last block")
	assert.Equal(t, []*mmPromptContent{
		{blockIndices: []int{0}, features: []fwkrequest.MultiModalFeature{img}},
		nil,
		{blockIndices: []int{1}, features: []fwkrequest.MultiModalFeature{audio}},
	}, mmContent)
}

func TestMultimodalBlockIndices(t *testing.T) {
	tests := []struct {
		name            string
		features        []fwkrequest.MultiModalFeature
		blockSizeTokens int
		numTokens       int
		want            []int
	}{
		{
			name:            "empty features",
			features:        nil,
			blockSizeTokens: 16,
			want:            nil,
		},
		{
			name:            "zero block size",
			features:        []fwkrequest.MultiModalFeature{{Offset: 0, Length: 16}},
			blockSizeTokens: 0,
			want:            nil,
		},
		{
			name: "single feature spanning one block",
			features: []fwkrequest.MultiModalFeature{
				{Offset: 0, Length: 16},
			},
			blockSizeTokens: 16,
			want:            []int{0},
		},
		{
			name: "single feature spanning multiple blocks",
			features: []fwkrequest.MultiModalFeature{
				{Offset: 8, Length: 40},
			},
			blockSizeTokens: 16,
			want:            []int{0, 1, 2},
		},
		{
			name: "multiple features deduplicated and sorted",
			features: []fwkrequest.MultiModalFeature{
				{Offset: 32, Length: 16},
				{Offset: 0, Length: 16},
				{Offset: 16, Length: 16},
			},
			blockSizeTokens: 16,
			want:            []int{0, 1, 2},
		},
		{
			name: "zero-length feature skipped",
			features: []fwkrequest.MultiModalFeature{
				{Offset: 0, Length: 0},
				{Offset: 16, Length: 16},
			},
			blockSizeTokens: 16,
			want:            []int{1},
		},
		{
			name:            "span clamped to prompt length",
			features:        []fwkrequest.MultiModalFeature{{Offset: 8, Length: math.MaxUint32}},
			blockSizeTokens: 16,
			numTokens:       40,
			want:            []int{0, 1, 2},
		},
		{
			name:            "feature starting at or past prompt end skipped",
			features:        []fwkrequest.MultiModalFeature{{Offset: 40, Length: 16}, {Offset: math.MaxUint32, Length: math.MaxUint32}},
			blockSizeTokens: 16,
			numTokens:       40,
			want:            nil,
		},
		{
			name:            "negative offset skipped",
			features:        []fwkrequest.MultiModalFeature{{Offset: -16, Length: 32}},
			blockSizeTokens: 16,
			numTokens:       40,
			want:            nil,
		},
		{name: "overflow_span_large_block_size", features: []fwkrequest.MultiModalFeature{{Offset: 1, Length: math.MaxInt}}, blockSizeTokens: math.MaxInt / 4, numTokens: 32, want: []int{0}},
		{name: "offset_two_overflow_large_block_size", features: []fwkrequest.MultiModalFeature{{Offset: 2, Length: math.MaxInt}}, blockSizeTokens: math.MaxInt / 4, numTokens: 32, want: []int{0}},
		{name: "overflow_span_clamps_to_prompt", features: []fwkrequest.MultiModalFeature{{Offset: 2, Length: math.MaxInt}}, blockSizeTokens: 16, numTokens: 32, want: []int{0, 1}},
		{name: "max_int_offset_and_negative_length_skipped", features: []fwkrequest.MultiModalFeature{{Offset: math.MaxInt, Length: 1}, {Offset: 4, Length: -2}}, blockSizeTokens: 16, numTokens: 32, want: nil},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			numTokens := tt.numTokens
			if numTokens == 0 {
				numTokens = 1 << 20
			}
			got := multimodalBlockIndices(tt.features, tt.blockSizeTokens, numTokens)
			assert.Equal(t, tt.want, got)
		})
	}
	assert.Nil(t, multimodalBlockIndices([]fwkrequest.MultiModalFeature{{Offset: 0, Length: 4}}, 16, 0))
}

func TestCountMMMatchedTokens(t *testing.T) {
	tests := []struct {
		name            string
		features        []fwkrequest.MultiModalFeature
		matchLen        int
		blockSizeTokens int
		want            int
	}{
		{name: "no features", features: nil, matchLen: 5, blockSizeTokens: 16, want: 0},
		{name: "no match", features: []fwkrequest.MultiModalFeature{{Offset: 0, Length: 16}}, matchLen: 0, blockSizeTokens: 16, want: 0},
		{
			name:            "fully matched feature",
			features:        []fwkrequest.MultiModalFeature{{Offset: 0, Length: 256}},
			matchLen:        4,
			blockSizeTokens: 64,
			want:            256,
		},
		{
			name:            "feature ending mid-block counts only its tokens",
			features:        []fwkrequest.MultiModalFeature{{Offset: 8, Length: 256}},
			matchLen:        5,
			blockSizeTokens: 64,
			want:            256,
		},
		{
			name:            "feature starting beyond the match counts nothing",
			features:        []fwkrequest.MultiModalFeature{{Offset: 320, Length: 256}},
			matchLen:        5,
			blockSizeTokens: 64,
			want:            0,
		},
		{
			// A feature starting past the match edge must not subtract from
			// another feature's count: its overlap clamps at zero.
			name: "feature past the match edge adds nothing",
			features: []fwkrequest.MultiModalFeature{
				{Offset: 0, Length: 256},
				{Offset: 400, Length: 256},
			},
			matchLen:        5,
			blockSizeTokens: 64,
			want:            256,
		},
		{
			name:            "partially matched feature counts the overlap",
			features:        []fwkrequest.MultiModalFeature{{Offset: 100, Length: 50}},
			matchLen:        2,
			blockSizeTokens: 64,
			want:            28,
		},
		{
			// Two 256-token images at block 64 with only the first cached:
			// the matched MM blocks cover 5 blocks (320 tokens), but the
			// first image holds 256 and the second starts at the match edge.
			name: "two images, only the first matched",
			features: []fwkrequest.MultiModalFeature{
				{Offset: 8, Length: 256},
				{Offset: 320, Length: 256},
			},
			matchLen:        5,
			blockSizeTokens: 64,
			want:            256,
		},
		{
			name: "zero-length feature skipped",
			features: []fwkrequest.MultiModalFeature{
				{Offset: 0, Length: 0},
				{Offset: 16, Length: 16},
			},
			matchLen:        4,
			blockSizeTokens: 16,
			want:            16,
		},
		{name: "negative_and_min_int_offset_skipped", features: []fwkrequest.MultiModalFeature{{Offset: -10, Length: 50}, {Offset: math.MinInt, Length: math.MaxInt}}, matchLen: 2, blockSizeTokens: 16, want: 0},
		{name: "negative_length_skipped", features: []fwkrequest.MultiModalFeature{{Offset: 0, Length: -5}}, matchLen: 2, blockSizeTokens: 16, want: 0},
		{name: "overflow_length_clamps_to_prefix", features: []fwkrequest.MultiModalFeature{{Offset: 1, Length: math.MaxInt}}, matchLen: 2, blockSizeTokens: 16, want: 31},
		{name: "zero_block_size", features: []fwkrequest.MultiModalFeature{{Offset: 0, Length: 16}}, matchLen: 2, blockSizeTokens: 0, want: 0},
		{name: "negative_block_size", features: []fwkrequest.MultiModalFeature{{Offset: 0, Length: 16}}, matchLen: 2, blockSizeTokens: -1, want: 0},
		{name: "huge_block_size_saturates_prefix", features: []fwkrequest.MultiModalFeature{{Offset: 1, Length: 20}}, matchLen: 5, blockSizeTokens: math.MaxInt / 4, want: 20},
		{name: "saturates_sum_at_max_int", features: []fwkrequest.MultiModalFeature{{Offset: 0, Length: math.MaxInt}, {Offset: 1, Length: math.MaxInt - 1}}, matchLen: 5, blockSizeTokens: math.MaxInt / 4, want: math.MaxInt},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := countMMMatchedTokens(tt.features, tt.matchLen, tt.blockSizeTokens)
			assert.Equal(t, tt.want, got)
		})
	}
}
func TestCountMMMatchedBlocks(t *testing.T) {
	tests := []struct {
		name          string
		mmBlockIdx    []int
		matchLen      int
		wantMMMatched int
	}{
		{name: "no mm indices", mmBlockIdx: nil, matchLen: 5, wantMMMatched: 0},
		{name: "no match", mmBlockIdx: []int{0, 1, 2}, matchLen: 0, wantMMMatched: 0},
		{name: "all mm indices matched", mmBlockIdx: []int{0, 1, 2}, matchLen: 3, wantMMMatched: 3},
		{name: "partial mm match", mmBlockIdx: []int{0, 5, 10}, matchLen: 6, wantMMMatched: 2},
		{name: "match boundary excludes index equal to matchLen", mmBlockIdx: []int{0, 3, 5}, matchLen: 3, wantMMMatched: 1},
		{name: "no mm in matched range", mmBlockIdx: []int{10, 20}, matchLen: 5, wantMMMatched: 0},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := countMMMatchedBlocks(tt.mmBlockIdx, tt.matchLen)
			assert.Equal(t, tt.wantMMMatched, got)
		})
	}
}

func TestServableBlockKeys(t *testing.T) {
	tests := []struct {
		name      string
		numKeys   int
		numTokens int
		format    kvblock.CacheFormat
		want      int
	}{
		{"ends on a block boundary", 4, 64, kvblock.CacheFormat{BlockSize: 16}, 3},
		{"one token past a boundary", 4, 65, kvblock.CacheFormat{BlockSize: 16}, 4},
		{"partial last block", 4, 70, kvblock.CacheFormat{BlockSize: 16}, 4},
		{"single whole block", 1, 16, kvblock.CacheFormat{BlockSize: 16}, 0},
		{"no keys", 0, 8, kvblock.CacheFormat{BlockSize: 16}, 0},
		{"bigram: 65 tokens give 4 keys, the match is capped at 63 raw tokens", 4, 65, kvblock.CacheFormat{BlockSize: 16, Bigram: true}, 3},
		{"bigram: 66 tokens keep all 4 keys", 4, 66, kvblock.CacheFormat{BlockSize: 16, Bigram: true}, 4},
		{"bigram: 64 tokens give 3 keys and all stay", 3, 64, kvblock.CacheFormat{BlockSize: 16, Bigram: true}, 3},
		{"bigram at page size 1 loses the last key of every full hit", 7, 8, kvblock.CacheFormat{BlockSize: 1, Bigram: true}, 6},
		{"vllm lookahead: 65 tokens keep all 4 keys, the match is capped at 64 raw tokens", 4, 65, kvblock.CacheFormat{BlockSize: 16, Bigram: true, LookaheadHashed: true}, 4},
		{"vllm lookahead: 64 tokens give 3 keys and all stay", 3, 64, kvblock.CacheFormat{BlockSize: 16, Bigram: true, LookaheadHashed: true}, 3},
		{"vllm lookahead at page size 1 keeps every key", 7, 8, kvblock.CacheFormat{BlockSize: 1, Bigram: true, LookaheadHashed: true}, 7},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, servableBlockKeys(tt.numKeys, tt.numTokens, tt.format))
		})
	}
}

func TestComputeBlockKeysForTokens_MaskMMTokens(t *testing.T) {
	t.Parallel()

	const placeholder uint32 = 151655
	baseTokens := []uint32{1, 2, placeholder, placeholder, 5, 6, placeholder, placeholder}
	features := []fwkrequest.MultiModalFeature{
		{Modality: reqcommon.ModalityImage, Hash: "img-a", Offset: 2, Length: 2},
		{Modality: reqcommon.ModalityImage, Hash: "", Offset: 6, Length: 2},
		{Modality: reqcommon.ModalityImage, Hash: "img-overflow", Offset: 7, Length: math.MaxInt},
		{Modality: reqcommon.ModalityImage, Hash: "img-neg", Offset: -4, Length: 2},
		{Modality: reqcommon.ModalityImage, Hash: "img-neg-overlap", Offset: -2, Length: 6},
		{Modality: reqcommon.ModalityImage, Hash: "img-zero", Offset: 0, Length: 0},
	}

	t.Run("masked_format_replaces_labeled_spans_without_mutating_caller_tokens", func(t *testing.T) {
		t.Parallel()
		callerTokens := append([]uint32(nil), baseTokens...)
		var seenTokens []uint32
		idx := &fakeKVCacheIndexer{
			computeFromTokens: func(_ context.Context, ts []uint32, _ string, _ []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
				seenTokens = append([]uint32(nil), ts...)
				return []kvblock.BlockHash{0x1}, nil
			},
		}

		_, _, err := computeBlockKeysForTokens(t.Context(), idx, callerTokens, features, "", "m", kvblock.CacheFormat{
			BlockSize:    4,
			MaskMMTokens: true,
		})
		require.NoError(t, err)
		assert.Equal(t, baseTokens, callerTokens, "caller token slice must not be mutated")
		assert.Equal(t, []uint32{
			1, 2, kvblock.CanonicalMMToken, kvblock.CanonicalMMToken,
			5, 6, placeholder, kvblock.CanonicalMMToken,
		}, seenTokens)
	})

	t.Run("unmasked_format_keeps_placeholder_tokens_for_vllm", func(t *testing.T) {
		t.Parallel()
		var seenTokens []uint32
		idx := &fakeKVCacheIndexer{
			computeFromTokens: func(_ context.Context, ts []uint32, _ string, _ []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
				seenTokens = append([]uint32(nil), ts...)
				return []kvblock.BlockHash{0x1}, nil
			},
		}

		_, _, err := computeBlockKeysForTokens(t.Context(), idx, baseTokens, features[:1], "", "m", kvblock.CacheFormat{
			BlockSize:    4,
			MaskMMTokens: false,
		})
		require.NoError(t, err)
		assert.Equal(t, baseTokens, seenTokens)
	})

	t.Run("invalid_spans_unmasked_and_unlabeled", func(t *testing.T) {
		for _, f := range []fwkrequest.MultiModalFeature{{Modality: reqcommon.ModalityImage, Hash: "neg", Offset: -2, Length: 6}, {Modality: reqcommon.ModalityImage, Hash: "end", Offset: len(baseTokens), Length: 2}} {
			feats := []fwkrequest.MultiModalFeature{f}
			assert.Equal(t, baseTokens, maskLabeledMMTokens(baseTokens, feats))
			assert.False(t, hasLabeledMMFeatures(&scheduling.InferenceRequest{Body: &fwkrequest.InferenceRequestBody{TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: baseTokens, MultiModalFeatures: feats}}}}}))
		}
	})
}

// vLLM lookahead pages are hashed over the token after the block, so an image
// starting at a block boundary taints the block before it. SGLang bigram pages
// keep the per-block window.
func TestComputeBlockKeysForTokens_LookaheadMMWindow(t *testing.T) {
	t.Parallel()

	tokens := []uint32{1, 2, 3, 4, 99, 99, 99, 99, 10}
	features := []fwkrequest.MultiModalFeature{
		{Modality: reqcommon.ModalityImage, Hash: "img", Offset: 4, Length: 4},
	}
	tests := []struct {
		name   string
		format kvblock.CacheFormat
		block0 bool
	}{
		{name: "vllm_lookahead", format: kvblock.CacheFormat{Bigram: true, BlockSize: 4, LookaheadHashed: true}, block0: true},
		{name: "sglang_bigram", format: kvblock.CacheFormat{Bigram: true, BlockSize: 4}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			var seen []*kvblock.BlockExtraFeatures
			idx := &fakeKVCacheIndexer{
				computeFromTokens: func(_ context.Context, _ []uint32, _ string, extra []*kvblock.BlockExtraFeatures) ([]kvblock.BlockHash, error) {
					seen = extra
					return []kvblock.BlockHash{0x1}, nil
				},
			}

			_, _, err := computeBlockKeysForTokens(t.Context(), idx, tokens, features, "", "m", tt.format)
			require.NoError(t, err)
			require.Len(t, seen, 2)
			if tt.block0 {
				require.NotNil(t, seen[0])
				assert.Equal(t, []kvblock.MMHash{{Hash: "img"}}, seen[0].MMHashes)
			} else {
				assert.Nil(t, seen[0])
			}
			require.NotNil(t, seen[1])
			assert.Equal(t, []kvblock.MMHash{{Hash: "img"}}, seen[1].MMHashes)
		})
	}
}
