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

package tokenizer

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"fmt"
	"hash/crc32"
	"strings"
	"testing"

	"github.com/cespare/xxhash/v2"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
)

// pngHeaderBase64 returns a 33-byte PNG (signature and IHDR chunk, no image
// data) declaring width x height, base64-encoded. image.DecodeConfig accepts
// it, so the estimator reads the declared size without decoding any pixels.
func pngHeaderBase64(width, height uint32) string {
	var b bytes.Buffer
	b.WriteString("\x89PNG\r\n\x1a\n")
	chunk := make([]byte, 4+13)
	copy(chunk, "IHDR")
	binary.BigEndian.PutUint32(chunk[4:], width)
	binary.BigEndian.PutUint32(chunk[8:], height)
	chunk[12], chunk[13] = 8, 2 // 8-bit truecolor
	_ = binary.Write(&b, binary.BigEndian, uint32(13))
	b.Write(chunk)
	_ = binary.Write(&b, binary.BigEndian, crc32.ChecksumIEEE(chunk))
	return base64.StdEncoding.EncodeToString(b.Bytes())
}

// hugePNG declares 2^30 x 2^29 pixels, about 5.6e14 placeholder tokens under
// the default dynamic image estimator.
var hugePNG = pngHeaderBase64(1<<30, 1<<29)

func chatBody(blocks ...fwkrequest.ContentBlock) *fwkrequest.InferenceRequestBody {
	return &fwkrequest.InferenceRequestBody{ChatCompletions: &fwkrequest.ChatCompletionsRequest{
		Messages: []fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Structured: blocks}}},
	}}
}

func hugeImageBlock() fwkrequest.ContentBlock {
	return fwkrequest.ContentBlock{Type: "image_url", ImageURL: fwkrequest.ImageBlock{URL: "data:image/png;base64," + hugePNG}}
}

// mmPlaceholders returns the placeholder tokens across every multimodal feature.
func mmPlaceholders(features []fwkrequest.MultiModalFeature) int {
	sum := 0
	for _, f := range features {
		sum += f.Length
	}
	return sum
}

// TestEstimateBackend_CapsClientDeclaredPlaceholders checks that a placeholder
// count derived from a client-declared size or duration fills at most the
// request's multimodal budget, on every API and modality.
func TestEstimateBackend_CapsClientDeclaredPlaceholders(t *testing.T) {
	hugePNGBytes, err := base64.StdEncoding.DecodeString(hugePNG)
	require.NoError(t, err)
	tests := []struct {
		name string
		ctx  context.Context
		body *fwkrequest.InferenceRequestBody
	}{
		{
			name: "chat image header declares a huge size",
			ctx:  t.Context(),
			body: chatBody(fwkrequest.ContentBlock{Type: "text", Text: "describe"}, hugeImageBlock()),
		},
		{
			name: "anthropic base64 image declares a huge size",
			ctx:  t.Context(),
			body: &fwkrequest.InferenceRequestBody{Messages: &fwkrequest.MessagesRequest{
				Messages: []fwkrequest.AnthropicMessage{{Role: "user", Content: fwkrequest.AnthropicContent{
					Structured: []fwkrequest.AnthropicContentBlock{{Type: "image", Source: imageSource(fwkrequest.AnthropicImageSource{
						Type: "base64", MediaType: "image/png", Data: hugePNG,
					})}},
				}}},
			}},
		},
		{
			name: "responses image declares a huge size",
			ctx:  t.Context(),
			body: &fwkrequest.InferenceRequestBody{Responses: &fwkrequest.ResponsesRequest{
				Input: []any{map[string]any{
					"role":    "user",
					"content": []any{map[string]any{"type": "input_image", "image_url": "data:image/png;base64," + hugePNG}},
				}},
			}},
		},
		{
			name: "images edits fake png declares a huge size",
			ctx:  t.Context(),
			body: &fwkrequest.InferenceRequestBody{Images: &fwkrequest.ImagesGenerationsRequest{
				Prompt: "add a hat",
				InputImages: []fwkrequest.UploadedMedia{{
					ContentType: "image/png", SizeBytes: int64(len(hugePNGBytes)),
					Head: hugePNGBytes, Hash: xxhash.Sum64(hugePNGBytes),
				}},
			}},
		},
		{
			name: "video duration header is huge",
			ctx:  videoCtx(videoMetadata{duration: 1e9}),
			body: chatBody(fwkrequest.ContentBlock{Type: "video_url", VideoURL: fwkrequest.VideoBlock{URL: "https://example.com/v.mp4"}}),
		},
		{
			name: "video resolution header is huge",
			ctx:  videoCtx(videoMetadata{width: 1 << 30, height: 1 << 30}),
			body: chatBody(fwkrequest.ContentBlock{Type: "video_url", VideoURL: fwkrequest.VideoBlock{URL: "https://example.com/v.mp4"}}),
		},
		{
			name: "video duration header overflows int",
			ctx:  videoCtx(videoMetadata{duration: 1e20}),
			body: chatBody(fwkrequest.ContentBlock{Type: "video_url", VideoURL: fwkrequest.VideoBlock{URL: "https://example.com/v.mp4"}}),
		},
		{
			name: "video duration and resolution headers overflow",
			ctx:  videoCtx(videoMetadata{duration: 1e9, width: 1 << 30, height: 1 << 30}),
			body: chatBody(fwkrequest.ContentBlock{Type: "video_url", VideoURL: fwkrequest.VideoBlock{URL: "https://example.com/v.mp4"}}),
		},
		{
			name: "video resolution header overflows int",
			ctx:  videoCtx(videoMetadata{width: 4000000000, height: 4000000000}),
			body: chatBody(fwkrequest.ContentBlock{Type: "video_url", VideoURL: fwkrequest.VideoBlock{URL: "https://example.com/v.mp4"}}),
		},
		{
			name: "audio duration header is huge",
			ctx:  withMMMetadata(t.Context(), mmMetadata{audio: audioMetadata{duration: 1e6}}),
			body: chatBody(fwkrequest.ContentBlock{Type: "audio_url", AudioURL: fwkrequest.AudioURLBlock{URL: "https://example.com/a.wav"}}),
		},
		{
			name: "audio duration header overflows int",
			ctx:  withMMMetadata(t.Context(), mmMetadata{audio: audioMetadata{duration: 1e20}}),
			body: chatBody(fwkrequest.ContentBlock{Type: "audio_url", AudioURL: fwkrequest.AudioURLBlock{URL: "https://example.com/a.wav"}}),
		},
		{
			name: "transcription audio duration header is huge",
			ctx:  withMMMetadata(t.Context(), mmMetadata{audio: audioMetadata{duration: 1e12}}),
			body: transcriptionsBody("", fwkrequest.UploadedMedia{ContentType: "audio/wav", SizeBytes: 32000, Hash: 1}),
		},
		{
			name: "transcription bytes-per-second header is tiny",
			ctx:  withMMMetadata(t.Context(), mmMetadata{audio: audioMetadata{bytesPerSecond: 1}}),
			body: transcriptionsBody("", fwkrequest.UploadedMedia{ContentType: "audio/mpeg", SizeBytes: 1e9, Hash: 1}),
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tp, err := estimateBackend{}.produce(tc.ctx, tc.body)
			require.NoError(t, err)
			require.Len(t, tp.Prompts, 1)
			require.Len(t, tp.Prompts[0].MultiModalFeatures, 1)
			f := tp.Prompts[0].MultiModalFeatures[0]
			assert.Equal(t, defaultMaxMultimodalTokens, f.Length, "placeholders must fill exactly the multimodal budget")
			assert.Equal(t, f.Offset+defaultMaxMultimodalTokens, tp.TokenCount())
		})
	}
}

// TestEstimateBackend_CapsMultiAssetRequests checks that piling up assets, with
// or without headers, cannot multiply the per-request budget: assets past it
// keep one placeholder each.
func TestEstimateBackend_CapsMultiAssetRequests(t *testing.T) {
	tests := []struct {
		name string
		ctx  context.Context
		n    int
	}{
		{name: "videos with a duration header", ctx: videoCtx(videoMetadata{duration: 1e5}), n: 86},
		{name: "plain videos without headers", ctx: t.Context(), n: 467},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			blocks := make([]fwkrequest.ContentBlock, tc.n)
			for i := range blocks {
				blocks[i] = fwkrequest.ContentBlock{Type: "video_url", VideoURL: fwkrequest.VideoBlock{URL: fmt.Sprintf("https://example.com/v%d.mp4", i)}}
			}
			tp, err := estimateBackend{}.produce(tc.ctx, chatBody(blocks...))
			require.NoError(t, err)
			require.Len(t, tp.Prompts, 1)
			features := tp.Prompts[0].MultiModalFeatures
			require.Len(t, features, tc.n)
			sum := mmPlaceholders(features)
			assert.GreaterOrEqual(t, sum, defaultMaxMultimodalTokens)
			assert.LessOrEqual(t, sum, defaultMaxMultimodalTokens+tc.n-1, "assets past the budget keep one placeholder each")
			assert.Equal(t, 1, features[tc.n-1].Length, "the last asset keeps one placeholder past the budget")
		})
	}
}

// TestEstimateBackend_PlaceholderBudgetSpansAssets checks that the budget is
// per request, not per asset: once one asset exhausts it, later assets keep a
// single placeholder each, so many oversized assets cannot multiply the cap.
func TestEstimateBackend_PlaceholderBudgetSpansAssets(t *testing.T) {
	tp, err := estimateBackend{}.produce(t.Context(),
		chatBody(hugeImageBlock(), hugeImageBlock(), hugeImageBlock()))
	require.NoError(t, err)
	features := tp.Prompts[0].MultiModalFeatures
	require.Len(t, features, 3)
	assert.Equal(t, defaultMaxMultimodalTokens, features[0].Length)
	assert.Equal(t, 1, features[1].Length, "assets past the budget keep one placeholder")
	assert.Equal(t, 1, features[2].Length, "assets past the budget keep one placeholder")
	assert.Equal(t, reqcommon.ModalityImage, features[1].Modality)
	assert.Equal(t, features[0].Offset+defaultMaxMultimodalTokens+2, tp.TokenCount())
}

// TestEstimateBackend_LongTextKeepsImagePlaceholders checks that the multimodal
// budget is independent of the text stream: a long history does not shrink the
// placeholders of a normal image.
func TestEstimateBackend_LongTextKeepsImagePlaceholders(t *testing.T) {
	text := strings.Repeat("a", (defaultMaxMultimodalTokens+1)*fwkrequest.BytesPerToken)
	tp, err := estimateBackend{}.produce(t.Context(), chatBody(
		fwkrequest.ContentBlock{Type: "text", Text: text},
		fwkrequest.ContentBlock{Type: "image_url", ImageURL: fwkrequest.ImageBlock{URL: "https://example.com/i.png"}},
	))
	require.NoError(t, err)
	features := tp.Prompts[0].MultiModalFeatures
	require.Len(t, features, 1)
	assert.Equal(t, imageTokens(defaultImageWidth, defaultImageHeight), features[0].Length)
	assert.Greater(t, features[0].Offset, defaultMaxMultimodalTokens, "the image sits after the text")
}

// TestEstimateBackend_DefaultVideoNotTruncatedByBudget checks that a video
// within the budget keeps its full estimate: 60s at the built-in 2 fps and
// 640x360 is 27000 placeholders, below the default 32768.
func TestEstimateBackend_DefaultVideoNotTruncatedByBudget(t *testing.T) {
	tp, err := estimateBackend{}.produce(videoCtx(videoMetadata{duration: 60}), chatVideoBody("https://example.com/clip.mp4"))
	require.NoError(t, err)
	features := tp.Prompts[0].MultiModalFeatures
	require.Len(t, features, 1)
	assert.Equal(t, 60*defaultVideoSampleFPS*imageTokens(defaultVideoWidth, defaultVideoHeight), features[0].Length)
}

// TestEstimateBackend_ConfiguredMultimodalBudget checks that a configured
// budget replaces the default.
func TestEstimateBackend_ConfiguredMultimodalBudget(t *testing.T) {
	tests := []struct {
		name   string
		budget int
	}{
		{name: "above_the_default", budget: 2 * defaultMaxMultimodalTokens},
		{name: "below_the_default", budget: defaultMaxMultimodalTokens / 2},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			b := estimateBackend{maxMMTokens: tc.budget}
			tp, err := b.produce(t.Context(), chatBody(hugeImageBlock()))
			require.NoError(t, err)
			f := tp.Prompts[0].MultiModalFeatures[0]
			assert.Equal(t, tc.budget, f.Length)
			assert.Equal(t, f.Offset+tc.budget, tp.TokenCount())
		})
	}
}

// TestEstimateBackend_MultimodalBudgetAtPromptCeiling checks that a budget set
// to the prompt ceiling cannot lift the request past maxEstimatedPromptTokens.
func TestEstimateBackend_MultimodalBudgetAtPromptCeiling(t *testing.T) {
	b := estimateBackend{maxMMTokens: maxEstimatedPromptTokens}
	tp, err := b.produce(t.Context(), chatBody(hugeImageBlock()))
	require.NoError(t, err)
	f := tp.Prompts[0].MultiModalFeatures[0]
	assert.Equal(t, maxEstimatedPromptTokens-f.Offset, f.Length)
	assert.Equal(t, maxEstimatedPromptTokens, tp.TokenCount())
}

func TestAppendMMAsset_ClampsCount(t *testing.T) {
	tests := []struct {
		name   string
		prefix int // tokens already in the stream
		count  int
		want   int
	}{
		{name: "within budget is unchanged", count: 225, want: 225},
		{name: "over budget is clamped", count: maxEstimatedPromptTokens + 1, want: maxEstimatedPromptTokens},
		{name: "clamped to what remains", prefix: 10, count: maxEstimatedPromptTokens, want: maxEstimatedPromptTokens - 10},
		{name: "exhausted budget keeps one", prefix: maxEstimatedPromptTokens, count: 5, want: 1},
		{name: "non-positive count keeps one", count: -7, want: 1},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var p tokenPacker
			p.AppendToken(0, tc.prefix)
			features := appendMMAsset(&p, nil, reqcommon.ModalityImage, "x", tc.count)
			require.Len(t, features, 1)
			assert.Equal(t, tc.want, features[0].Length)
			assert.Equal(t, tc.prefix, features[0].Offset)
			assert.Len(t, p.Finish(), tc.prefix+tc.want)
		})
	}
}
