/*
Copyright 2025 The Kubernetes Authors.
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

package request

import (
	"encoding/json"
	"math"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/utils/ptr"

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/tokenization"
)

func TestTokenizedRequestTokenCounts(t *testing.T) {
	nilRequest := (*TokenizedRequest)(nil)
	assert.Equal(t, 0, nilRequest.TokenCount())
	assert.Equal(t, 0, nilRequest.MaxPromptTokenCount())

	tp := NewTokenizedRequest([][]uint32{{1, 2, 3}, {4}, {5, 6, 7, 8}})
	assert.Equal(t, 8, tp.TokenCount())
	assert.Equal(t, 4, tp.MaxPromptTokenCount())
}

func TestPrompt_UnmarshalJSON(t *testing.T) {
	tests := []struct {
		name    string
		input   string
		want    Prompt
		wantErr bool
	}{
		{
			name:  "string prompt",
			input: `"hello world"`,
			want:  Prompt{Raw: "hello world"},
		},
		{
			name:  "array of strings prompt",
			input: `["hello","world"]`,
			want:  Prompt{Strings: []string{"hello", "world"}},
		},
		{
			name:  "single-element array prompt",
			input: `["hello world"]`,
			want:  Prompt{Strings: []string{"hello world"}},
		},
		{
			name:  "array of integers prompt",
			input: `[1,2,3]`,
			want:  Prompt{TokenIDs: [][]uint32{{1, 2, 3}}},
		},
		{
			name:    "array of floats prompt is rejected",
			input:   `[1.5,2.7]`,
			wantErr: true,
		},
		{
			name:  "whole decimal token IDs",
			input: `[1.0]`,
			want:  Prompt{TokenIDs: [][]uint32{{1}}},
		},
		{
			name:  "array of arrays of integers prompt",
			input: `[[1,2],[3,4]]`,
			want:  Prompt{TokenIDs: [][]uint32{{1, 2}, {3, 4}}},
		},
		{
			name:  "single sub-array of integers prompt",
			input: `[[10,20,30]]`,
			want:  Prompt{TokenIDs: [][]uint32{{10, 20, 30}}},
		},
		{
			name:    "empty sub-array in nested prompt",
			input:   `[[1,2],[]]`,
			wantErr: true,
		},
		{
			name:    "mixed types in nested array prompt",
			input:   `[[1,2],"hello"]`,
			wantErr: true,
		},
		{
			name:    "float in sub-array prompt",
			input:   `[[1,2.5]]`,
			wantErr: true,
		},
		{
			name:    "non-numeric in sub-array prompt",
			input:   `[[1,"a"]]`,
			wantErr: true,
		},
		{
			name:    "triple nesting prompt",
			input:   `[[[1,2]]]`,
			wantErr: true,
		},

		{
			name:    "integer prompt is rejected",
			input:   `123`,
			wantErr: true,
		},
		{
			name:    "object prompt is rejected",
			input:   `{"key":"value"}`,
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var p Prompt
			err := p.UnmarshalJSON([]byte(tt.input))
			if tt.wantErr {
				assert.Error(t, err)
				assert.Equal(t, Prompt{}, p)
			} else {
				assert.NoError(t, err)
				assert.Equal(t, tt.want, p)
			}
		})
	}
}

func TestContent_UnmarshalJSON(t *testing.T) {
	tests := []struct {
		name    string
		input   string
		want    Content
		wantErr bool
	}{
		{
			name:  "string content",
			input: `"hello world"`,
			want:  Content{Raw: "hello world"},
		},
		{
			name:  "string content with escapes",
			input: `"line one\n\"quoted\"\u0041"`,
			want:  Content{Raw: "line one\n\"quoted\"A"},
		},
		{
			name:  "empty string content",
			input: `""`,
			want:  Content{},
		},
		{
			name:  "null content",
			input: `null`,
			want:  Content{},
		},
		{
			name:  "content blocks",
			input: `[{"type":"text","text":"describe"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]`,
			want: Content{Structured: []ContentBlock{
				{Type: "text", Text: "describe"},
				{Type: "image_url", ImageURL: ImageBlock{URL: "data:image/png;base64,AAAA"}},
			}},
		},
		{
			name:  "untyped media parts take their type from the media field",
			input: `[{"image_url":"https://example.com/a.jpg"},{"image_url":{"url":"https://example.com/b.jpg"}},{"audio_url":"https://example.com/c.wav"},{"video_url":{"url":"https://example.com/d.mp4"}},{"input_audio":{"data":"AAAA","format":"wav"}}]`,
			want: Content{Structured: []ContentBlock{
				{Type: "image_url", ImageURL: ImageBlock{URL: "https://example.com/a.jpg"}},
				{Type: "image_url", ImageURL: ImageBlock{URL: "https://example.com/b.jpg"}},
				{Type: "audio_url", AudioURL: AudioURLBlock{URL: "https://example.com/c.wav"}},
				{Type: "video_url", VideoURL: VideoBlock{URL: "https://example.com/d.mp4"}},
				{Type: "input_audio", InputAudio: AudioBlock{Data: "AAAA", Format: "wav"}},
			}},
		},
		{
			name:  "case_variant_type_key_is_not_the_part_type",
			input: `[{"type":"text","text":"hi","Type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]`,
			want: Content{Structured: []ContentBlock{
				{Type: "text", Text: "hi", ImageURL: ImageBlock{URL: "data:image/png;base64,AAAA"}},
			}},
		},
		{
			name:  "case_variant_type_key_alone_leaves_the_part_untyped",
			input: `[{"Type":"image_url","Text":"hi"}]`,
			want:  Content{Structured: []ContentBlock{{}}},
		},
		{
			name:  "case_variant_media_keys_are_not_media",
			input: `[{"type":"text","text":"hi","Image_URL":{"url":"https://example.com/a.jpg"},"Audio_url":"https://example.com/b.wav","INPUT_AUDIO":{"data":"AAAA"},"Video_URL":"https://example.com/c.mp4"}]`,
			want:  Content{Structured: []ContentBlock{{Type: "text", Text: "hi"}}},
		},
		{
			name:  "case_variant_nested_media_keys_are_not_read",
			input: `[{"image_url":{"URL":"https://example.com/a.jpg"}},{"type":"input_audio","input_audio":{"Data":"AAAA","Format":"wav"}}]`,
			want: Content{Structured: []ContentBlock{
				{},
				{Type: "input_audio"},
			}},
		},
		{
			name:  "duplicate_keys_keep_the_last_value",
			input: `[{"type":"image_url","type":"text","text":"a","text":"b"}]`,
			want:  Content{Structured: []ContentBlock{{Type: "text", Text: "b"}}},
		},
		{
			name:  "invalid_utf8_in_text_is_replaced",
			input: "[{\"type\":\"text\",\"text\":\"a\xffb\"}]",
			want:  Content{Structured: []ContentBlock{{Type: "text", Text: "a\uFFFDb"}}},
		},
		{
			name:    "content block with mistyped media URL is rejected",
			input:   `[{"image_url":1}]`,
			wantErr: true,
		},
		{
			name:  "empty content blocks",
			input: `[]`,
			want:  Content{Structured: []ContentBlock{}},
		},
		{
			name:    "content block with mistyped field is rejected",
			input:   `[{"type":1}]`,
			wantErr: true,
		},
		{
			name:    "array of strings is rejected",
			input:   `["hello"]`,
			wantErr: true,
		},
		{
			name:    "object content is rejected",
			input:   `{"type":"text"}`,
			wantErr: true,
		},
		{
			name:    "number content is rejected",
			input:   `123`,
			wantErr: true,
		},
		{
			name:    "boolean content is rejected",
			input:   `true`,
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var c Content
			err := c.UnmarshalJSON([]byte(tt.input))
			if tt.wantErr {
				assert.Error(t, err)
				assert.Equal(t, Content{}, c)
			} else {
				assert.NoError(t, err)
				assert.Equal(t, tt.want, c)
			}
		})
	}
}

func TestAnthropicContent_UnmarshalJSON(t *testing.T) {
	tests := []struct {
		name    string
		input   string
		want    AnthropicContent
		wantErr string
	}{
		{
			name:  "string content",
			input: `"hello world"`,
			want:  AnthropicContent{Raw: "hello world"},
		},
		{
			name:  "text block",
			input: `[{"type":"text","text":"hi"}]`,
			want:  AnthropicContent{Structured: []AnthropicContentBlock{{Type: "text", Text: "hi"}}},
		},
		{
			name:  "image block with object source",
			input: `[{"type":"image","source":{"type":"url","url":"https://example.com/a.png"}}]`,
			want: AnthropicContent{Structured: []AnthropicContentBlock{{
				Type:   "image",
				Source: json.RawMessage(`{"type":"url","url":"https://example.com/a.png"}`),
			}}},
		},
		{
			name:  "document block with object source",
			input: `[{"type":"document","title":"t","source":{"type":"text","media_type":"text/plain","data":"x"}}]`,
			want: AnthropicContent{Structured: []AnthropicContentBlock{{
				Type:   "document",
				Source: json.RawMessage(`{"type":"text","media_type":"text/plain","data":"x"}`),
			}}},
		},
		{
			name: "search_result block with string source",
			input: `[{"type":"search_result","source":"https://example.com/notes","title":"Notes",` +
				`"content":[{"type":"text","text":"code word"}]},{"type":"text","text":"reply"}]`,
			want: AnthropicContent{Structured: []AnthropicContentBlock{
				{
					Type:    "search_result",
					Source:  json.RawMessage(`"https://example.com/notes"`),
					Content: json.RawMessage(`[{"type":"text","text":"code word"}]`),
				},
				{Type: "text", Text: "reply"},
			}},
		},
		{
			name: "search_result block inside tool_result",
			input: `[{"type":"tool_result","tool_use_id":"toolu_01","content":[` +
				`{"type":"search_result","source":"https://example.com/report","title":"Report",` +
				`"content":[{"type":"text","text":"sunny"}]}]}]`,
			want: AnthropicContent{Structured: []AnthropicContentBlock{{
				Type:      "tool_result",
				ToolUseID: "toolu_01",
				Content: json.RawMessage(`[{"type":"search_result","source":"https://example.com/report","title":"Report",` +
					`"content":[{"type":"text","text":"sunny"}]}]`),
			}}},
		},
		{
			name: "web_search_tool_result with error object content",
			input: `[{"type":"web_search_tool_result","tool_use_id":"srvtoolu_01",` +
				`"content":{"type":"web_search_tool_result_error","error_code":"max_uses_exceeded"}}]`,
			want: AnthropicContent{Structured: []AnthropicContentBlock{{
				Type:      "web_search_tool_result",
				ToolUseID: "srvtoolu_01",
				Content:   json.RawMessage(`{"type":"web_search_tool_result_error","error_code":"max_uses_exceeded"}`),
			}}},
		},
		{
			name: "bash_code_execution_tool_result with object content",
			input: `[{"type":"bash_code_execution_tool_result","tool_use_id":"srvtoolu_02",` +
				`"content":{"type":"bash_code_execution_result","stdout":"1\n","stderr":"","return_code":0,"content":[]}}]`,
			want: AnthropicContent{Structured: []AnthropicContentBlock{{
				Type:      "bash_code_execution_tool_result",
				ToolUseID: "srvtoolu_02",
				Content:   json.RawMessage(`{"type":"bash_code_execution_result","stdout":"1\n","stderr":"","return_code":0,"content":[]}`),
			}}},
		},
		{
			name:    "number content",
			input:   `42`,
			wantErr: "anthropic content: must be a string or an array of content blocks",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var c AnthropicContent
			err := json.Unmarshal([]byte(tt.input), &c)
			if tt.wantErr != "" {
				assert.EqualError(t, err, tt.wantErr)
				return
			}
			require.NoError(t, err)
			assert.Equal(t, tt.want, c)
		})
	}
}

// A malformed block inside an array must surface its own decode error, once.
// A tool_result keeps its content raw, so a malformed block below it decodes
// and is reported as empty content by ToolResultContent instead.
func TestAnthropicContent_UnmarshalJSONMalformedBlock(t *testing.T) {
	tests := []struct {
		name  string
		input string
	}{
		{name: "top level", input: `[{"type":"text","text":5}]`},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var c AnthropicContent
			err := json.Unmarshal([]byte(tt.input), &c)

			var typeErr *json.UnmarshalTypeError
			require.ErrorAs(t, err, &typeErr)
			assert.Equal(t, "number", typeErr.Value)
			assert.NotContains(t, err.Error(), "must be a string or an array")
		})
	}

	t.Run("inside tool_result", func(t *testing.T) {
		var c AnthropicContent
		require.NoError(t, json.Unmarshal([]byte(`[{"type":"tool_result","tool_use_id":"toolu_01","content":[{"type":"text","text":5}]}]`), &c))
		require.Len(t, c.Structured, 1)
		assert.Equal(t, `[{"type":"text","text":5}]`, string(c.Structured[0].Content))
		assert.Equal(t, AnthropicContent{}, c.Structured[0].ToolResultContent())
	})
}

func TestAnthropicContent_UnmarshalJSONPreservesReceiverBehavior(t *testing.T) {
	stale := AnthropicContent{
		Raw: "stale",
		Structured: []AnthropicContentBlock{{
			Type:   "image",
			Name:   "stale",
			Source: json.RawMessage(`{"type":"url","url":"https://example.com/a.png"}`),
		}},
	}
	clone := func() AnthropicContent {
		c := stale
		c.Structured = append([]AnthropicContentBlock(nil), stale.Structured...)
		return c
	}

	c := clone()
	require.NoError(t, json.Unmarshal([]byte(`[{"type":"text","text":"a"}]`), &c))
	assert.Equal(t, AnthropicContent{Raw: "stale", Structured: []AnthropicContentBlock{{Type: "text", Text: "a"}}}, c,
		"decoded blocks must not inherit fields from the receiver's old blocks")

	c = clone()
	require.NoError(t, json.Unmarshal([]byte(`"hello"`), &c))
	assert.Equal(t, AnthropicContent{Raw: "hello", Structured: stale.Structured}, c)

	c = clone()
	require.Error(t, json.Unmarshal([]byte(`[{"type":"image"},{"type":"text","text":5}]`), &c))
	assert.Equal(t, stale, c, "a failed decode must leave the receiver unchanged")

	c = clone()
	require.Error(t, json.Unmarshal([]byte(`42`), &c))
	assert.Equal(t, stale, c, "a failed decode must leave the receiver unchanged")
}

func TestAnthropicContentBlock_ImageSource(t *testing.T) {
	tests := []struct {
		name  string
		block AnthropicContentBlock
		want  *AnthropicImageSource
	}{
		{
			name:  "image with base64 source",
			block: AnthropicContentBlock{Type: "image", Source: json.RawMessage(`{"type":"base64","media_type":"image/png","data":"AAAA"}`)},
			want:  &AnthropicImageSource{Type: "base64", MediaType: "image/png", Data: "AAAA"},
		},
		{
			name:  "image with url source",
			block: AnthropicContentBlock{Type: "image", Source: json.RawMessage(`{"type":"url","url":"https://example.com/a.png"}`)},
			want:  &AnthropicImageSource{Type: "url", URL: "https://example.com/a.png"},
		},
		{
			name:  "image without source",
			block: AnthropicContentBlock{Type: "image"},
		},
		{
			name:  "image with null source",
			block: AnthropicContentBlock{Type: "image", Source: json.RawMessage(`null`)},
		},
		{
			name:  "image with string source",
			block: AnthropicContentBlock{Type: "image", Source: json.RawMessage(`"https://example.com/a.png"`)},
		},
		{
			name:  "image with malformed source object",
			block: AnthropicContentBlock{Type: "image", Source: json.RawMessage(`{"type":5}`)},
		},
		{
			name:  "search_result is not an image",
			block: AnthropicContentBlock{Type: "search_result", Source: json.RawMessage(`"https://example.com/notes"`)},
		},
		{
			name:  "document is not an image",
			block: AnthropicContentBlock{Type: "document", Source: json.RawMessage(`{"type":"url","url":"https://example.com/a.pdf"}`)},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, tt.block.ImageSource())
		})
	}
}

func TestAnthropicContentBlock_ToolResultContent(t *testing.T) {
	tests := []struct {
		name  string
		block AnthropicContentBlock
		want  AnthropicContent
	}{
		{
			name:  "tool_result with string content",
			block: AnthropicContentBlock{Type: "tool_result", Content: json.RawMessage(`"Sunny, 22C"`)},
			want:  AnthropicContent{Raw: "Sunny, 22C"},
		},
		{
			name:  "tool_result with block array content",
			block: AnthropicContentBlock{Type: "tool_result", Content: json.RawMessage(`[{"type":"text","text":"sunny"}]`)},
			want:  AnthropicContent{Structured: []AnthropicContentBlock{{Type: "text", Text: "sunny"}}},
		},
		{
			name:  "tool_result without content",
			block: AnthropicContentBlock{Type: "tool_result"},
		},
		{
			name:  "tool_result with null content",
			block: AnthropicContentBlock{Type: "tool_result", Content: json.RawMessage(`null`)},
		},
		{
			name:  "tool_result with object content",
			block: AnthropicContentBlock{Type: "tool_result", Content: json.RawMessage(`{"type":"text","text":"sunny"}`)},
		},
		{
			name:  "web_search_tool_result is not a tool_result",
			block: AnthropicContentBlock{Type: "web_search_tool_result", Content: json.RawMessage(`[{"type":"web_search_result","url":"https://example.com"}]`)},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, tt.block.ToolResultContent())
		})
	}
}

func TestPrompt_UnmarshalJSONClearsStaleFields(t *testing.T) {
	stale := Prompt{
		Raw:      "stale",
		Strings:  []string{"stale"},
		TokenIDs: [][]uint32{{99}},
	}

	p := stale
	require.NoError(t, p.UnmarshalJSON([]byte(`[1,2,3]`)))
	assert.Equal(t, Prompt{TokenIDs: [][]uint32{{1, 2, 3}}}, p)

	p = stale
	require.NoError(t, p.UnmarshalJSON([]byte(`[1e0]`)))
	assert.Equal(t, Prompt{TokenIDs: [][]uint32{{1}}}, p)

	p = stale
	require.NoError(t, p.UnmarshalJSON([]byte(`"hello"`)))
	assert.Equal(t, Prompt{Raw: "hello"}, p)

	p = stale
	require.NoError(t, p.UnmarshalJSON([]byte(`null`)))
	assert.Equal(t, Prompt{}, p)
}

func TestEmbeddingsInput_UnmarshalJSON(t *testing.T) {
	tests := []struct {
		name    string
		input   string
		want    EmbeddingsInput
		wantErr bool
	}{
		{
			name:  "string input",
			input: `"hello world"`,
			want:  EmbeddingsInput{Raw: "hello world"},
		},
		{
			name:  "array of strings input",
			input: `["hello","world"]`,
			want:  EmbeddingsInput{Strings: []string{"hello", "world"}},
		},
		{
			name:  "array of integers input",
			input: `[1,2,3]`,
			want:  EmbeddingsInput{TokenIDs: [][]uint32{{1, 2, 3}}},
		},
		{
			name:    "array of floats input is rejected",
			input:   `[1.5,2.7]`,
			wantErr: true,
		},
		{
			name:  "exponent token IDs",
			input: `[1e0]`,
			want:  EmbeddingsInput{TokenIDs: [][]uint32{{1}}},
		},
		{
			name:  "array of arrays of integers input",
			input: `[[1,2],[3,4]]`,
			want:  EmbeddingsInput{TokenIDs: [][]uint32{{1, 2}, {3, 4}}},
		},

		{
			name:    "integer input is rejected",
			input:   `123`,
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var e EmbeddingsInput
			err := e.UnmarshalJSON([]byte(tt.input))
			if tt.wantErr {
				assert.Error(t, err)
			} else {
				assert.NoError(t, err)
				assert.Equal(t, tt.want, e)
			}
		})
	}
}

func TestEmbeddingsInput_UnmarshalJSONClearsStaleFields(t *testing.T) {
	stale := EmbeddingsInput{
		Raw:      "stale",
		Strings:  []string{"stale"},
		TokenIDs: [][]uint32{{99}},
	}

	e := stale
	require.NoError(t, e.UnmarshalJSON([]byte(`[1,2,3]`)))
	assert.Equal(t, EmbeddingsInput{TokenIDs: [][]uint32{{1, 2, 3}}}, e)

	e = stale
	require.NoError(t, e.UnmarshalJSON([]byte(`[1e0]`)))
	assert.Equal(t, EmbeddingsInput{TokenIDs: [][]uint32{{1}}}, e)

	e = stale
	require.NoError(t, e.UnmarshalJSON([]byte(`"hello"`)))
	assert.Equal(t, EmbeddingsInput{Raw: "hello"}, e)
}

func TestEmbeddingsRequest_UnmarshalJSON(t *testing.T) {
	image := Message{Role: "user", Content: Content{Structured: []ContentBlock{
		{Type: "image_url", ImageURL: ImageBlock{URL: "https://example.com/page.png"}},
	}}}
	query := Message{Role: "query", Content: Content{Raw: "what is shown"}}
	const imageJSON = `{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/page.png"}}]}`
	const queryJSON = `{"role":"query","content":"what is shown"}`

	tests := []struct {
		name string
		body string
		want EmbeddingsRequest
	}{
		{
			name: "string_input",
			body: `{"input":"hello","cache_salt":"salt"}`,
			want: EmbeddingsRequest{Input: EmbeddingsInput{Raw: "hello"}, CacheSalt: "salt"},
		},
		{
			name: "token_id_input",
			body: `{"input":[[1,2],[3]]}`,
			want: EmbeddingsRequest{Input: EmbeddingsInput{TokenIDs: [][]uint32{{1, 2}, {3}}}},
		},
		{
			name: "messages_conversation",
			body: `{"messages":[` + imageJSON + `,` + queryJSON + `],"cache_salt":"salt"}`,
			want: EmbeddingsRequest{Messages: EmbeddingsMessages{{image, query}}, CacheSalt: "salt"},
		},
		{
			name: "messages_batch",
			body: `{"messages":[[` + imageJSON + `],[` + queryJSON + `]]}`,
			want: EmbeddingsRequest{Messages: EmbeddingsMessages{{image}, {query}}},
		},
		{
			name: "conversation_as_input",
			body: `{"input":[` + imageJSON + `,` + queryJSON + `]}`,
			want: EmbeddingsRequest{Messages: EmbeddingsMessages{{image, query}}},
		},
		{
			name: "batch_as_input",
			body: `{"input":[[` + imageJSON + `],[` + queryJSON + `]]}`,
			want: EmbeddingsRequest{Messages: EmbeddingsMessages{{image}, {query}}},
		},
		{
			name: "messages_take_precedence_over_input",
			body: `{"input":{"ignored":true},"messages":[` + queryJSON + `]}`,
			want: EmbeddingsRequest{Messages: EmbeddingsMessages{{query}}},
		},
		{
			name: "null_messages_with_input",
			body: `{"messages":null,"input":"hello"}`,
			want: EmbeddingsRequest{Input: EmbeddingsInput{Raw: "hello"}},
		},
		{
			name: "no_input",
			body: `{"model":"m"}`,
			want: EmbeddingsRequest{},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var got EmbeddingsRequest
			require.NoError(t, json.Unmarshal([]byte(tt.body), &got))
			assert.Equal(t, tt.want, got)
		})
	}
}

func TestEmbeddingsRequest_UnmarshalJSONErrors(t *testing.T) {
	tests := []struct {
		name string
		body string
	}{
		{name: "messages_not_an_array", body: `{"messages":"hello"}`},
		{name: "batch_with_empty_conversation", body: `{"messages":[[{"role":"user","content":"a"}],[]]}`},
		{name: "messages_with_invalid_content", body: `{"messages":[{"role":"user","content":5}]}`},
		{name: "input_objects_without_role", body: `{"input":[{"text":"a","image":"https://example.com/a.png"}]}`},
		{name: "input_mixing_messages_and_strings", body: `{"input":[{"role":"user","content":"a"},"b"]}`},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var got EmbeddingsRequest
			assert.Error(t, json.Unmarshal([]byte(tt.body), &got))
		})
	}
}

func TestEmbeddingsRequest_IsEmpty(t *testing.T) {
	assert.True(t, EmbeddingsRequest{CacheSalt: "salt"}.IsEmpty())
	assert.True(t, EmbeddingsRequest{Messages: EmbeddingsMessages{}}.IsEmpty())
	assert.False(t, EmbeddingsRequest{Input: EmbeddingsInput{Raw: "a"}}.IsEmpty())
	assert.False(t, EmbeddingsRequest{Messages: EmbeddingsMessages{{{Role: "user"}}}}.IsEmpty())
}

func TestEmbeddingsRequest_String(t *testing.T) {
	assert.Equal(t, nilStr, (*EmbeddingsRequest)(nil).String())
	assert.Equal(t, "{InputType: request.EmbeddingsInput}", (&EmbeddingsRequest{Input: EmbeddingsInput{Raw: "hello"}}).String())
	assert.Equal(t, "{ConversationsCount: 1}", (&EmbeddingsRequest{Messages: EmbeddingsMessages{{{Role: "user"}}}}).String())
	assert.Equal(t, "{ConversationsCount: 2}", (&EmbeddingsRequest{Messages: EmbeddingsMessages{{{Role: "user"}}, {{Role: "query"}}}}).String())
}

func TestPrompt_PlainText(t *testing.T) {
	tests := []struct {
		name string
		p    Prompt
		want string
	}{
		{name: "raw string", p: Prompt{Raw: "hello"}, want: "hello"},
		{name: "strings joined", p: Prompt{Strings: []string{"a", "b", "c"}}, want: "a b c"},
		{name: "single string in array", p: Prompt{Strings: []string{"hello"}}, want: "hello"},
		{name: "zero value", p: Prompt{}, want: ""},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, tt.p.PlainText())
		})
	}
}

func TestPrompt_IsEmpty(t *testing.T) {
	assert.True(t, Prompt{}.IsEmpty())
	assert.True(t, Prompt{Strings: []string{}}.IsEmpty())
	assert.False(t, Prompt{Raw: "x"}.IsEmpty())
	assert.False(t, Prompt{Strings: []string{"x"}}.IsEmpty())
	assert.False(t, Prompt{TokenIDs: [][]uint32{{1, 2}}}.IsEmpty())
}

func TestPrompt_MarshalJSON(t *testing.T) {
	raw, _ := Prompt{Raw: "hello"}.MarshalJSON()
	assert.Equal(t, `"hello"`, string(raw))

	arr, _ := Prompt{Strings: []string{"a", "b"}}.MarshalJSON()
	assert.Equal(t, `["a","b"]`, string(arr))

	nested, _ := Prompt{TokenIDs: [][]uint32{{1, 2}, {3, 4}}}.MarshalJSON()
	assert.Equal(t, `[[1,2],[3,4]]`, string(nested))

	empty, _ := Prompt{}.MarshalJSON()
	assert.Equal(t, `""`, string(empty))
}

func TestTextToSpeechRequest_String(t *testing.T) {
	assert.Equal(t, "{InputLength: 5, InstructionsLength: 0, RefTextLength: 0, Voice: , Language: , TaskType: }", (&TextToSpeechRequest{Input: "hello"}).String())
	assert.Equal(t, "{InputLength: 5, InstructionsLength: 8, RefTextLength: 0, Voice: , Language: , TaskType: }", (&TextToSpeechRequest{Input: "hello", Instructions: "cheerful"}).String())
	assert.Equal(t, "{InputLength: 5, InstructionsLength: 0, RefTextLength: 11, Voice: ryan, Language: en, TaskType: CustomVoice}", (&TextToSpeechRequest{Input: "hello", RefText: "hello there", Voice: "ryan", Language: "en", TaskType: "CustomVoice"}).String())
	assert.Equal(t, nilStr, (*TextToSpeechRequest)(nil).String())
}

func TestAudioGenerateRequest_String(t *testing.T) {
	assert.Equal(t, "{InputLength: 5, NegativePromptLength: 0}", (&AudioGenerateRequest{Input: "hello"}).String())
	assert.Equal(t, "{InputLength: 5, NegativePromptLength: 6}", (&AudioGenerateRequest{Input: "hello", NegativePrompt: "silent"}).String())
	assert.Equal(t, nilStr, (*AudioGenerateRequest)(nil).String())
}

func TestVideoGenerationRequest_String(t *testing.T) {
	assert.Equal(t,
		"{PromptLength: 5, Size: 1280x720, Width: <nil>, Height: <nil>, NumFrames: 33, FPS: 12.5, Steps: <nil>, N: 1}",
		(&VideoGenerationRequest{Prompt: "a cat", Size: "1280x720", NumFrames: ptr.To[int64](33), FPS: ptr.To(12.5), NumOutputsPerPrompt: ptr.To[int64](1)}).String())
	assert.Equal(t, nilStr, (*VideoGenerationRequest)(nil).String())
}

// TestUnmarshalJSONInvalidTokenIDErrors pins that an array which opens with a
// number and holds an invalid element is rejected with the error the []any
// fallback produces, without that decode, and that payloads the scanner does
// not own keep the fallback's errors: the json syntax error for a bare token,
// and the type error for a non-number element.
func TestUnmarshalJSONInvalidTokenIDErrors(t *testing.T) {
	owners := map[string]struct {
		prefix string
		decode func(data []byte) error
	}{
		"prompt": {"prompt: ", func(data []byte) error {
			var p Prompt
			return p.UnmarshalJSON(data)
		}},
		"embeddings input": {"embeddings input: ", func(data []byte) error {
			var e EmbeddingsInput
			return e.UnmarshalJSON(data)
		}},
		"generate request": {"token_ids: ", func(data []byte) error {
			var g GenerateRequest
			return g.UnmarshalJSON([]byte(`{"token_ids":` + string(data) + `}`))
		}},
	}
	tests := []struct {
		name     string
		input    string
		wantErr  string
		prefixed bool
	}{
		{"fraction", `[1,2.5,3]`, "token id at index 1: expected non-negative integer, got 2.5", true},
		{"negative", `[-1]`, "token id at index 0: expected non-negative integer, got -1", true},
		{"above uint32", `[4294967296]`, "token id at index 0 is above the uint32 range: 4294967296", true},
		{"negative zero is zero", `[-0.0]`, "", false},
		{"json error for a bare token", `[1,NaN]`, "invalid character 'N' looking for beginning of value", false},
		{"fallback error for a string element", `[1,"a, b"]`, "token id at index 1: expected number, got string", true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			for owner, o := range owners {
				t.Run(owner, func(t *testing.T) {
					err := o.decode([]byte(tt.input))
					if tt.wantErr == "" {
						require.NoError(t, err)
						return
					}
					require.Error(t, err)
					if tt.prefixed {
						assert.Contains(t, err.Error(), o.prefix+tt.wantErr)
					} else {
						assert.Contains(t, err.Error(), tt.wantErr)
					}
				})
			}
		})
	}
}

func TestGenerateRequest_UnmarshalJSON(t *testing.T) {
	tests := []struct {
		name        string
		input       string
		want        []uint32
		wantErr     bool
		errContains string
	}{
		{
			name:  "valid token ids",
			input: `{"token_ids":[1,2,3]}`,
			want:  []uint32{1, 2, 3},
		},
		{
			name:  "valid token ids with whitespace",
			input: "{\n\t\"token_ids\": [ 1,\r\n2, 3 ]\n}",
			want:  []uint32{1, 2, 3},
		},
		{
			name:  "max uint32 boundary accepted",
			input: `{"token_ids":[4294967295]}`,
			want:  []uint32{4294967295},
		},
		{
			name:  "whole decimal accepted",
			input: `{"token_ids":[1.0]}`,
			want:  []uint32{1},
		},
		{
			name:  "whole exponent accepted",
			input: `{"token_ids":[1e0]}`,
			want:  []uint32{1},
		},
		{
			name:  "negative zero accepted",
			input: `{"token_ids":[-0]}`,
			want:  []uint32{0},
		},
		{
			name:        "negative token id rejected",
			input:       `{"token_ids":[1,2,-1]}`,
			wantErr:     true,
			errContains: "token_ids: token id at index 2",
		},
		{
			name:        "non-integer token id rejected",
			input:       `{"token_ids":[1,2.5,3]}`,
			wantErr:     true,
			errContains: "token_ids: token id at index 1",
		},
		{
			name:        "value above MaxUint32 rejected",
			input:       `{"token_ids":[4294967296]}`,
			wantErr:     true,
			errContains: "token_ids: token id at index 0",
		},
		{
			name:        "NaN token id rejected",
			input:       `{"token_ids":[1,NaN]}`,
			wantErr:     true,
			errContains: "invalid character",
		},
		{
			name:        "malformed json rejected",
			input:       `{"token_ids":[`,
			wantErr:     true,
			errContains: "unexpected end of JSON",
		},
		{
			name:        "invalid cache salt preserves error field",
			input:       `{"token_ids":[1,2,3],"cache_salt":1}`,
			wantErr:     true,
			errContains: "Go struct field .cache_salt",
		},
		{
			name:        "invalid placeholder preserves error field",
			input:       `{"token_ids":[1,2,3],"features":{"mm_placeholders":{"image":[{"offset":"x","length":1}]}}}`,
			wantErr:     true,
			errContains: "Go struct field .features.mm_placeholders.image.0.offset",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var g GenerateRequest
			err := g.UnmarshalJSON([]byte(tt.input))
			if tt.wantErr {
				require.Error(t, err)
				if tt.errContains != "" {
					assert.Contains(t, err.Error(), tt.errContains)
				}
				return
			}
			require.NoError(t, err)
			assert.Equal(t, tt.want, g.TokenIDs)
		})
	}
}

func TestGenerateRequest_UnmarshalJSONPreservesReceiverBehavior(t *testing.T) {
	g := GenerateRequest{
		TokenIDs:  []uint32{99},
		CacheSalt: "stale",
		Features: &tokenization.MultiModalFeatures{
			MMHashes: map[string][]string{"image": {"stale"}},
		},
	}

	err := g.UnmarshalJSON([]byte(`{"token_ids":[1,2.5,3],"cache_salt":"updated"}`))
	require.EqualError(t, err, "token_ids: token id at index 1: expected non-negative integer, got 2.5")
	// A failed decode leaves the receiver's token IDs untouched; only the
	// fields decoded before the failure are set.
	assert.Equal(t, []uint32{99}, g.TokenIDs)
	assert.Equal(t, "updated", g.CacheSalt)
	assert.Equal(t, []string{"stale"}, g.Features.MMHashes["image"])

	err = g.UnmarshalJSON([]byte(`{"token_ids":["1"],"cache_salt":"fallback","features":{"mm_placeholders":{"image":[{"offset":-1,"length":1}]}}}`))
	require.EqualError(t, err, "token_ids: token id at index 0: expected number, got string")
	assert.Equal(t, []uint32{99}, g.TokenIDs)
	assert.Equal(t, "fallback", g.CacheSalt)
	assert.Equal(t, []string{"stale"}, g.Features.MMHashes["image"])

	require.NoError(t, g.UnmarshalJSON([]byte(`{}`)))
	assert.NotNil(t, g.TokenIDs)
	assert.Empty(t, g.TokenIDs)
	assert.Empty(t, g.CacheSalt)
	assert.Equal(t, []string{"stale"}, g.Features.MMHashes["image"])
}

func TestGenerateRequest_UnmarshalJSONCanonicalPreservesAbsentFeatures(t *testing.T) {
	g := GenerateRequest{
		TokenIDs:  []uint32{99},
		CacheSalt: "stale",
		Features: &tokenization.MultiModalFeatures{
			MMHashes: map[string][]string{"image": {"stale"}},
		},
	}

	require.NoError(t, g.UnmarshalJSON([]byte(`{"token_ids":[1,2,3],"cache_salt":"updated"}`)))
	assert.Equal(t, []uint32{1, 2, 3}, g.TokenIDs)
	assert.Equal(t, "updated", g.CacheSalt)
	assert.Equal(t, []string{"stale"}, g.Features.MMHashes["image"])
}

func TestGenerateRequest_PlaceholderRangeBounds(t *testing.T) {
	maxS, overMax := strconv.Itoa(math.MaxInt), strconv.FormatUint(uint64(math.MaxInt)+1, 10)
	const boundsErr = "mm_placeholders entries must have non-negative offset, positive length, and representable end"
	prior := &tokenization.MultiModalFeatures{MMHashes: map[string][]string{"image": {"prior"}}, MMPlaceholders: map[string][]kvblock.PlaceholderRange{"image": {{Offset: 0, Length: 1}}}}
	for _, r := range []struct{ name, toks string }{{"canonical", `"token_ids":[1,2,3],`}, {"decimal", `"token_ids":[1.0,2.0,3.0],`}, {"fallback_empty", `"token_ids":[],`}, {"fallback_absent", ``}} {
		for _, tc := range []struct{ name, ph, err string }{
			{"negative_offset", `[{"offset":-1,"length":2}]`, boundsErr},
			{"invalid_second_entry", `[{"offset":0,"length":2},{"offset":1,"length":` + maxS + `}]`, boundsErr},
			{"offset_above_max_int", `[{"offset":` + overMax + `,"length":1}]`, "cannot unmarshal number"},
		} {
			t.Run("reject_"+r.name+"_"+tc.name, func(t *testing.T) {
				g := GenerateRequest{TokenIDs: []uint32{99}, CacheSalt: "prior", Features: prior}
				body := `{` + r.toks + `"cache_salt":"changed","features":{"mm_hashes":{"image":["h1"]},"mm_placeholders":{"image":` + tc.ph + `}}}`
				require.ErrorContains(t, g.UnmarshalJSON([]byte(body)), tc.err)
				assert.Equal(t, GenerateRequest{TokenIDs: []uint32{99}, CacheSalt: "prior", Features: prior}, g)
			})
		}
		var g GenerateRequest
		require.NoError(t, g.UnmarshalJSON([]byte(`{`+r.toks+`"features":{"mm_hashes":{"image":["h1"]},"mm_placeholders":{"image":[]}}}`)))
		require.NotNil(t, g.Features)
		assert.Equal(t, []kvblock.PlaceholderRange{}, g.Features.MMPlaceholders["image"])
	}
	got, ok := GenerateRequestFromEnvelope([]uint32{1, 2, 3}, map[string]any{"features": json.RawMessage(`{"mm_placeholders":{"image":[{"offset":1,"length":` + maxS + `}]}}`)})
	assert.False(t, ok)
	assert.Nil(t, got)
}

func TestCompletionsRequestEchoDisabled(t *testing.T) {
	for raw, want := range map[string]bool{
		`{"prompt":"p"}`:              true,
		`{"prompt":"p","echo":false}`: true,
		`{"prompt":"p","echo":null}`:  true,
		`{"prompt":"p","echo":true}`:  false,
		`{"prompt":"p","echo":"yes"}`: false,
	} {
		var r CompletionsRequest
		require.NoError(t, json.Unmarshal([]byte(raw), &r), raw)
		assert.Equal(t, want, r.EchoDisabled(), raw)
	}
}

func TestPayloadMap_MarshalSplicesRawFields(t *testing.T) {
	rawMessages := json.RawMessage(`[{"z":"<b>a&b</b>","a":9007199254740993}]`)
	payload := PayloadMap{
		"messages":   rawMessages,
		"model":      "rewritten-model",
		"stream":     true,
		"max_tokens": json.Number("128"),
	}

	got, err := payload.Marshal()
	require.NoError(t, err)
	assert.Equal(t,
		`{"max_tokens":128,"messages":[{"z":"<b>a&b</b>","a":9007199254740993}],"model":"rewritten-model","stream":true}`,
		string(got),
	)

	largePayload := PayloadMap{
		"messages":   json.RawMessage(`[{"role":"user","content":"` + strings.Repeat("x", 64<<10) + `"}]`),
		"model":      "rewritten-model",
		"stream":     true,
		"max_tokens": json.Number("128"),
	}
	allocs := testing.AllocsPerRun(50, func() {
		out, mErr := largePayload.Marshal()
		if mErr != nil || len(out) == 0 {
			t.Fatalf("Marshal failed: len=%d err=%v", len(out), mErr)
		}
	})
	assert.Equal(t, 1.0, allocs, "PayloadMap.Marshal must allocate once for raw and scalar fields")
}

func TestPayloadMap_MarshalEdgeCases(t *testing.T) {
	got, err := PayloadMap(nil).Marshal()
	require.NoError(t, err)
	assert.Equal(t, "null", string(got))

	got, err = PayloadMap{}.Marshal()
	require.NoError(t, err)
	assert.Equal(t, "{}", string(got))

	got, err = PayloadMap{"a": json.RawMessage(nil)}.Marshal()
	require.NoError(t, err)
	assert.Equal(t, `{"a":null}`, string(got))

	_, err = PayloadMap{"a": json.RawMessage("")}.Marshal()
	require.Error(t, err)
}

func TestResponsesRequestRawInputConcurrentRead(t *testing.T) {
	r := (&ResponsesRequest{}).WithRawInput(json.RawMessage(`[{"role":"user","n":1}]`))
	want := []any{map[string]any{"role": "user", "n": 1.0}}
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			if diff := cmp.Diff(want, r.Input()); diff != "" {
				t.Errorf("Input() mismatch (-want +got):\n%s", diff)
			}
		})
	}
	wg.Wait()
}

func TestChatCompletionsRequestLazyMessagesConcurrentRead(t *testing.T) {
	loads := 0
	r := (&ChatCompletionsRequest{}).WithLazyMessages(func() []Message {
		loads++
		return []Message{{Role: "user"}}
	})
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			if diff := cmp.Diff([]Message{{Role: "user"}}, r.Messages()); diff != "" {
				t.Errorf("Messages() mismatch (-want +got):\n%s", diff)
			}
		})
	}
	wg.Wait()
	if loads != 1 {
		t.Errorf("load ran %d times, want 1", loads)
	}
}

func TestMessagesRequestRawFieldsConcurrentRead(t *testing.T) {
	r := (&MessagesRequest{}).
		WithRawMessages(json.RawMessage(`[{"role":"user","content":"hi"}]`)).
		WithRawSystem(json.RawMessage(`[{"type":"text","text":"s"}]`)).
		WithRawTools(json.RawMessage(`[{"name":"n"}]`))
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			if diff := cmp.Diff([]AnthropicMessage{{Role: "user", Content: AnthropicContent{Raw: "hi"}}}, r.Messages()); diff != "" {
				t.Errorf("Messages() mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(AnthropicContent{Structured: []AnthropicContentBlock{{Type: "text", Text: "s"}}}, r.System()); diff != "" {
				t.Errorf("System() mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff([]AnthropicTool{{Name: "n"}}, r.Tools()); diff != "" {
				t.Errorf("Tools() mismatch (-want +got):\n%s", diff)
			}
		})
	}
	wg.Wait()
}

func TestLazyValuesReplacedBySetters(t *testing.T) {
	chat := (&ChatCompletionsRequest{}).WithLazyMessages(func() []Message { return []Message{{Role: "lazy"}} })
	if diff := cmp.Diff([]Message{{Role: "set"}}, chat.WithMessages([]Message{{Role: "set"}}).Messages()); diff != "" {
		t.Errorf("Messages() mismatch (-want +got):\n%s", diff)
	}
	responses := (&ResponsesRequest{}).WithRawInput(json.RawMessage(`"lazy"`))
	if diff := cmp.Diff("set", responses.WithInput("set").Input()); diff != "" {
		t.Errorf("Input() mismatch (-want +got):\n%s", diff)
	}
	messages := (&MessagesRequest{}).WithRawMessages(json.RawMessage(`[{"role":"lazy"}]`)).
		WithRawSystem(json.RawMessage(`"lazy"`)).WithRawTools(json.RawMessage(`[{"name":"lazy"}]`)).
		WithMessages([]AnthropicMessage{{Role: "set"}}).WithSystem(AnthropicContent{Raw: "set"}).WithTools([]AnthropicTool{{Name: "set"}})
	if diff := cmp.Diff([]AnthropicMessage{{Role: "set"}}, messages.Messages()); diff != "" {
		t.Errorf("Messages() mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(AnthropicContent{Raw: "set"}, messages.System()); diff != "" {
		t.Errorf("System() mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]AnthropicTool{{Name: "set"}}, messages.Tools()); diff != "" {
		t.Errorf("Tools() mismatch (-want +got):\n%s", diff)
	}
	if raw := messages.RawTools(); raw != nil {
		t.Errorf("RawTools() = %s after WithTools, want nil", raw)
	}
}

func TestResponsesRequestHasTools(t *testing.T) {
	for _, tt := range []struct {
		name  string
		tools string
		want  bool
	}{
		{name: "absent", tools: "", want: false},
		{name: "null", tools: `null`, want: false},
		{name: "empty_array", tools: `[]`, want: false},
		{name: "empty_array_with_whitespace", tools: " [ \n ] ", want: false},
		{name: "one_tool", tools: `[{"type":"function"}]`, want: true},
		{name: "one_tool_with_whitespace", tools: ` [ {"type":"web_search"} ] `, want: true},
		{name: "object", tools: `{"type":"function"}`, want: false},
		{name: "string", tools: `"tools"`, want: false},
		{name: "number", tools: `123`, want: false},
		{name: "truncated_array", tools: `[ab`, want: false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r := &ResponsesRequest{Tools: json.RawMessage(tt.tools)}
			assert.Equal(t, tt.want, r.HasTools())
		})
	}
	var nilRequest *ResponsesRequest
	assert.False(t, nilRequest.HasTools())
}

func TestTokenizedRequestEffectivePromptTokenScale(t *testing.T) {
	var nilTP *TokenizedRequest
	assert.Equal(t, 1.0, nilTP.EffectivePromptTokenScale())

	for _, tc := range []struct {
		name  string
		scale float64
		want  float64
	}{
		{name: "zero_defaults_to_one", scale: 0, want: 1.0},
		{name: "negative_defaults_to_one", scale: -1.5, want: 1.0},
		{name: "nan_defaults_to_one", scale: math.NaN(), want: 1.0},
		{name: "pos_inf_defaults_to_one", scale: math.Inf(1), want: 1.0},
		{name: "neg_inf_defaults_to_one", scale: math.Inf(-1), want: 1.0},
		{name: "positive_preserved", scale: 2.25, want: 2.25},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tp := &TokenizedRequest{PromptTokenScale: tc.scale}
			assert.Equal(t, tc.want, tp.EffectivePromptTokenScale())
		})
	}
}

func TestNonEmptyJSON_UnmarshalJSON(t *testing.T) {
	for _, tc := range []struct {
		name string
		raw  string
		want bool
	}{
		{name: "null", raw: `null`, want: false},
		{name: "padded_null", raw: `  null  `, want: false},
		{name: "empty_string", raw: `""`, want: false},
		{name: "non_empty_string", raw: `"step"`, want: true},
		{name: "object", raw: `{"a":1}`, want: true},
		{name: "array", raw: `[1]`, want: true},
		{name: "number", raw: `0`, want: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			n := !NonEmptyJSON(tc.want)
			require.NoError(t, json.Unmarshal([]byte(tc.raw), &n))
			assert.Equal(t, tc.want, bool(n))
		})
	}
}
