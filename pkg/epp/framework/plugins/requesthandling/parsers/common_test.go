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

package parsers

import (
	"context"
	"math"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/tokenization"
)

func TestNewUsage(t *testing.T) {
	require.Equal(t, &fwkrequest.Usage{
		PromptTokens:       7,
		CompletionTokens:   3,
		TotalTokens:        10,
		PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 0},
	}, NewUsage(7, 3, 0))

	cached := 4
	require.Equal(t, &fwkrequest.Usage{
		PromptTokens:       7,
		CompletionTokens:   3,
		TotalTokens:        10,
		PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 4},
	}, NewUsageOptionalCached(7, 3, &cached))

	require.Equal(t, &fwkrequest.Usage{
		PromptTokens:     7,
		CompletionTokens: 3,
		TotalTokens:      10,
	}, NewUsageOptionalCached(7, 3, nil))
}

func TestParseUnaryFrame(t *testing.T) {
	frame, err := grpcframe.FramePayload([]byte("abc"))
	require.NoError(t, err)
	payload, err := ParseUnaryFrame(frame)
	require.NoError(t, err)
	require.Equal(t, "abc", string(payload))

	_, err = ParseUnaryFrame(append(frame, 0xde, 0xad))
	require.ErrorIs(t, err, grpcframe.ErrMalformed)
	require.ErrorContains(t, err, "2 bytes after the frame")

	_, err = ParseUnaryFrame([]byte{1, 0, 0, 0, 0})
	require.ErrorIs(t, err, grpcframe.ErrCompressed)
	_, err = ParseUnaryFrame([]byte{0, 0, 0, 0, 9, 'a'})
	require.Error(t, err)
}

func TestClampToInt(t *testing.T) {
	require.Equal(t, 0, ClampToInt(uint32(0)))
	require.Equal(t, math.MaxUint32, ClampToInt(uint32(math.MaxUint32)))
	require.Equal(t, 1<<40, ClampToInt(uint64(1<<40)))
	require.Equal(t, math.MaxInt, ClampToInt(uint64(math.MaxUint64)))
}

func TestApplyMMFeaturesHeader(t *testing.T) {
	ctx := context.Background()
	img := string(reqcommon.ModalityImage)
	aud := string(reqcommon.ModalityAudio)
	vid := string(reqcommon.ModalityVideo)

	t.Run("populates_from_header_when_body_is_nil", func(t *testing.T) {
		hdr, err := reqcommon.EncodeMMHashes([]reqcommon.MMHashEntry{
			{Modality: reqcommon.ModalityImage, Hash: "h1", HasPlaceholder: true, Offset: 2, Length: 16},
			{Modality: reqcommon.ModalityAudio, Hash: "a1"},
		})
		require.NoError(t, err)

		got := ApplyMMFeaturesHeader(ctx, nil, map[string]string{reqcommon.MMHashesHeaderKey: hdr})
		require.Equal(t, &tokenization.MultiModalFeatures{
			MMHashes: map[string][]string{
				img: {"h1"},
				aud: {"a1"},
			},
			MMPlaceholders: map[string][]kvblock.PlaceholderRange{
				img: {{Offset: 2, Length: 16}},
			},
		}, got)
	})

	t.Run("keeps_body_when_body_already_has_aligned_spans", func(t *testing.T) {
		body := &tokenization.MultiModalFeatures{
			MMHashes: map[string][]string{img: {"body-hash"}},
			MMPlaceholders: map[string][]kvblock.PlaceholderRange{
				img: {{Offset: 4, Length: 12}},
			},
		}
		got := ApplyMMFeaturesHeader(ctx, body, map[string]string{
			reqcommon.MMHashesHeaderKey: "image:header-hash@0:99,audio:extra@100:8",
		})
		require.Same(t, body, got)
		require.Equal(t, []string{"body-hash"}, got.MMHashes[img])
		require.Equal(t, []kvblock.PlaceholderRange{{Offset: 4, Length: 12}}, got.MMPlaceholders[img])
		require.NotContains(t, got.MMHashes, aud)
	})

	t.Run("supplements_missing_body_spans_only_for_matching_modalities", func(t *testing.T) {
		body := &tokenization.MultiModalFeatures{
			MMHashes: map[string][]string{
				img: {"h1", "h2"},
				vid: {"v1"},
			},
		}
		hdr, err := reqcommon.EncodeMMHashes([]reqcommon.MMHashEntry{
			{Modality: reqcommon.ModalityImage, Hash: "h1", HasPlaceholder: true, Offset: 1, Length: 8},
			{Modality: reqcommon.ModalityImage, Hash: "h2", HasPlaceholder: true, Offset: 12, Length: 8},
			{Modality: reqcommon.ModalityVideo, Hash: "v-mismatch", HasPlaceholder: true, Offset: 24, Length: 8},
			{Modality: reqcommon.ModalityAudio, Hash: "a-extra", HasPlaceholder: true, Offset: 36, Length: 4},
		})
		require.NoError(t, err)

		got := ApplyMMFeaturesHeader(ctx, body, map[string]string{reqcommon.MMHashesHeaderKey: hdr})
		require.Equal(t, &tokenization.MultiModalFeatures{
			MMHashes: map[string][]string{
				img: {"h1", "h2"},
				vid: {"v1"},
			},
			MMPlaceholders: map[string][]kvblock.PlaceholderRange{
				img: {{Offset: 1, Length: 8}, {Offset: 12, Length: 8}},
			},
		}, got)
	})

	t.Run("drops_placeholders_for_mixed_span_and_spanless_modality", func(t *testing.T) {
		hdr, err := reqcommon.EncodeMMHashes([]reqcommon.MMHashEntry{
			{Modality: reqcommon.ModalityImage, Hash: "h1", HasPlaceholder: true, Offset: 0, Length: 8},
			{Modality: reqcommon.ModalityImage, Hash: "h2"},
		})
		require.NoError(t, err)

		got := ApplyMMFeaturesHeader(ctx, nil, map[string]string{reqcommon.MMHashesHeaderKey: hdr})
		require.Equal(t, &tokenization.MultiModalFeatures{
			MMHashes: map[string][]string{img: {"h1", "h2"}},
		}, got)
	})

	t.Run("ignores_malformed_and_oversized_header", func(t *testing.T) {
		oversized := "image:" + strings.Repeat("a", reqcommon.MaxMMHashesHeaderBytes+1)
		for _, bad := range []string{"", "not-valid", "image:h1@bad:span", oversized} {
			require.Nil(t, ApplyMMFeaturesHeader(ctx, nil, map[string]string{reqcommon.MMHashesHeaderKey: bad}))
		}
	})
}

func TestApplyFlatMMFeaturesHeader(t *testing.T) {
	ctx := context.Background()
	img := string(reqcommon.ModalityImage)
	aud := string(reqcommon.ModalityAudio)

	t.Run("populates_from_header_when_body_is_nil", func(t *testing.T) {
		hdr, err := reqcommon.EncodeMMHashes([]reqcommon.MMHashEntry{
			{Modality: reqcommon.ModalityImage, Hash: "h1", HasPlaceholder: true, Offset: 2, Length: 16},
		})
		require.NoError(t, err)

		got := ApplyFlatMMFeaturesHeader(ctx, nil, nil, map[string]string{reqcommon.MMHashesHeaderKey: hdr})
		require.Equal(t, &tokenization.MultiModalFeatures{
			MMHashes:       map[string][]string{img: {"h1"}},
			MMPlaceholders: map[string][]kvblock.PlaceholderRange{img: {{Offset: 2, Length: 16}}},
		}, got)
	})

	t.Run("enriches_body_hashes_when_header_matches_in_order_with_spans", func(t *testing.T) {
		body := &tokenization.MultiModalFeatures{
			MMHashes: map[string][]string{img: {"h1", "h2"}},
		}
		hdr, err := reqcommon.EncodeMMHashes([]reqcommon.MMHashEntry{
			{Modality: reqcommon.ModalityImage, Hash: "h1", HasPlaceholder: true, Offset: 4, Length: 16},
			{Modality: reqcommon.ModalityAudio, Hash: "h2", HasPlaceholder: true, Offset: 24, Length: 8},
		})
		require.NoError(t, err)

		got := ApplyFlatMMFeaturesHeader(ctx, body, []string{"h1", "h2"}, map[string]string{reqcommon.MMHashesHeaderKey: hdr})
		require.Equal(t, &tokenization.MultiModalFeatures{
			MMHashes: map[string][]string{
				img: {"h1"},
				aud: {"h2"},
			},
			MMPlaceholders: map[string][]kvblock.PlaceholderRange{
				img: {{Offset: 4, Length: 16}},
				aud: {{Offset: 24, Length: 8}},
			},
		}, got)
	})

	t.Run("keeps_body_when_header_hashes_differ_or_lack_spans", func(t *testing.T) {
		body := &tokenization.MultiModalFeatures{
			MMHashes: map[string][]string{img: {"h1", "h2"}},
		}
		mismatch := ApplyFlatMMFeaturesHeader(ctx, body, []string{"h1", "h2"}, map[string]string{
			reqcommon.MMHashesHeaderKey: "image:h1@0:4,image:other@4:4",
		})
		require.Same(t, body, mismatch)

		reordered := ApplyFlatMMFeaturesHeader(ctx, body, []string{"h1", "h2"}, map[string]string{
			reqcommon.MMHashesHeaderKey: "image:h2@0:4,image:h1@4:4",
		})
		require.Same(t, body, reordered)

		noSpans := ApplyFlatMMFeaturesHeader(ctx, body, []string{"h1", "h2"}, map[string]string{
			reqcommon.MMHashesHeaderKey: "image:h1,audio:h2",
		})
		require.Same(t, body, noSpans)

		partialSpans := ApplyFlatMMFeaturesHeader(ctx, body, []string{"h1", "h2"}, map[string]string{
			reqcommon.MMHashesHeaderKey: "image:h1@0:4,image:h2",
		})
		require.Same(t, body, partialSpans)

		partialCrossModality := ApplyFlatMMFeaturesHeader(ctx, body, []string{"h1", "h2"}, map[string]string{
			reqcommon.MMHashesHeaderKey: "image:h1@0:4,audio:h2",
		})
		require.Same(t, body, partialCrossModality)
	})

	t.Run("ignores_malformed_and_oversized_header", func(t *testing.T) {
		body := &tokenization.MultiModalFeatures{
			MMHashes: map[string][]string{img: {"h1"}},
		}
		oversized := "image:" + strings.Repeat("a", reqcommon.MaxMMHashesHeaderBytes+1)
		for _, bad := range []string{"malformed", oversized} {
			require.Same(t, body, ApplyFlatMMFeaturesHeader(ctx, body, []string{"h1"}, map[string]string{
				reqcommon.MMHashesHeaderKey: bad,
			}))
		}
	})
}
