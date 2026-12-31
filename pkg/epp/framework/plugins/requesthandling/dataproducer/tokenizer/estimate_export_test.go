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
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

func estimatePromptCases() []struct {
	name    string
	request func() *scheduling.InferenceRequest
} {
	return []struct {
		name    string
		request func() *scheduling.InferenceRequest
	}{
		{name: "chat_text", request: func() *scheduling.InferenceRequest {
			return &scheduling.InferenceRequest{Body: &fwkrequest.InferenceRequestBody{ChatCompletions: &fwkrequest.ChatCompletionsRequest{
				Messages:  []fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Raw: strings.Repeat("abcdefg", 300)}}},
				CacheSalt: "tenant",
			}}}
		}},
		{name: "chat_video_header", request: func() *scheduling.InferenceRequest {
			return &scheduling.InferenceRequest{
				Headers: map[string]string{metadata.VideoDurationHeaderKey: "30"},
				Body:    chatVideoBody("https://example.com/clip.mp4"),
			}
		}},
		{name: "multi_string_completions", request: func() *scheduling.InferenceRequest {
			return &scheduling.InferenceRequest{Body: &fwkrequest.InferenceRequestBody{Completions: &fwkrequest.CompletionsRequest{
				Prompt: fwkrequest.Prompt{Strings: []string{strings.Repeat("x", 900), "short", strings.Repeat("y", 50)}},
			}}}
		}},
		{name: "completions_token_ids", request: func() *scheduling.InferenceRequest {
			return &scheduling.InferenceRequest{Body: &fwkrequest.InferenceRequestBody{Completions: &fwkrequest.CompletionsRequest{
				Prompt: fwkrequest.Prompt{TokenIDs: [][]uint32{make([]uint32, 300)}},
			}}}
		}},
		{name: "pre_tokenized", request: func() *scheduling.InferenceRequest {
			return &scheduling.InferenceRequest{Body: &fwkrequest.InferenceRequestBody{
				TokenizedRequest: fwkrequest.NewTokenizedRequest([][]uint32{make([]uint32, 300)}),
				ChatCompletions:  &fwkrequest.ChatCompletionsRequest{CacheSalt: "tenant"},
			}}
		}},
	}
}

func TestEstimatePromptMatchesProduce(t *testing.T) {
	p, err := NewPlugin(t.Context(), PluginType, &tokenizerPluginConfig{})
	require.NoError(t, err)
	for _, tc := range estimatePromptCases() {
		t.Run(tc.name, func(t *testing.T) {
			produced := tc.request()
			require.NoError(t, p.Produce(t.Context(), produced, nil))
			want := produced.Body.TokenizedRequest
			require.NotNil(t, want)

			got, counts, err := p.EstimatePrompt(t.Context(), tc.request(), 0)
			require.NoError(t, err)
			assert.Equal(t, want, got)
			require.Len(t, counts, len(want.Prompts))
			for i, prompt := range want.Prompts {
				assert.Equal(t, len(prompt.TokenIDs), counts[i])
			}
		})
	}
}

func TestEstimatePromptCapKeepsLeadingTokens(t *testing.T) {
	const maxTokens = 64
	p, err := NewPlugin(t.Context(), PluginType, &tokenizerPluginConfig{})
	require.NoError(t, err)
	for _, tc := range estimatePromptCases() {
		t.Run(tc.name, func(t *testing.T) {
			produced := tc.request()
			require.NoError(t, p.Produce(t.Context(), produced, nil))
			want := produced.Body.TokenizedRequest

			got, counts, err := p.EstimatePrompt(t.Context(), tc.request(), maxTokens)
			require.NoError(t, err)
			require.Len(t, got.Prompts, len(want.Prompts))
			assert.Equal(t, want.CacheSalt, got.CacheSalt)
			for i, prompt := range want.Prompts {
				keep := min(len(prompt.TokenIDs), maxTokens)
				assert.Equal(t, prompt.TokenIDs[:keep], got.Prompts[i].TokenIDs)
				assert.Equal(t, prompt.MultiModalFeatures, got.Prompts[i].MultiModalFeatures)
				assert.Equal(t, len(prompt.TokenIDs), counts[i])
			}
		})
	}
}

func TestEstimatePromptDoesNotMutateRequest(t *testing.T) {
	p, err := NewPlugin(t.Context(), PluginType, &tokenizerPluginConfig{})
	require.NoError(t, err)
	tokenized := fwkrequest.NewTokenizedRequest([][]uint32{make([]uint32, 300)})
	req := &scheduling.InferenceRequest{Body: &fwkrequest.InferenceRequestBody{
		TokenizedRequest: tokenized,
		ChatCompletions:  &fwkrequest.ChatCompletionsRequest{CacheSalt: "tenant"},
	}}
	got, _, err := p.EstimatePrompt(t.Context(), req, 64)
	require.NoError(t, err)
	assert.Equal(t, "tenant", got.CacheSalt)
	assert.Empty(t, tokenized.CacheSalt)
	assert.Len(t, tokenized.Prompts[0].TokenIDs, 300)

	chat := &scheduling.InferenceRequest{Body: &fwkrequest.InferenceRequestBody{ChatCompletions: &fwkrequest.ChatCompletionsRequest{
		Messages: []fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Raw: "hello"}}},
	}}}
	_, _, err = p.EstimatePrompt(t.Context(), chat, 0)
	require.NoError(t, err)
	assert.Nil(t, chat.Body.TokenizedRequest)
}

func TestEstimatePromptSkipsRenderRequest(t *testing.T) {
	p, err := NewPlugin(t.Context(), PluginType, &tokenizerPluginConfig{})
	require.NoError(t, err)
	req := &scheduling.InferenceRequest{Body: &fwkrequest.InferenceRequestBody{
		RenderRequest:   true,
		ChatCompletions: &fwkrequest.ChatCompletionsRequest{Messages: []fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Raw: "hello"}}}},
	}}
	got, counts, err := p.EstimatePrompt(t.Context(), req, 0)
	require.NoError(t, err)
	assert.Nil(t, got)
	assert.Nil(t, counts)
}

func TestEstimatePromptRejectsNonEstimateBackend(t *testing.T) {
	p, err := NewPlugin(t.Context(), PluginType, &tokenizerPluginConfig{Backend: BackendPassthrough})
	require.NoError(t, err)
	_, _, err = p.EstimatePrompt(t.Context(), &scheduling.InferenceRequest{Body: chatVideoBody("https://example.com/clip.mp4")}, 0)
	assert.Error(t, err)
}

// A capped packer must keep the leading tokens of the uncapped stream and
// report the same offsets and length, wherever the cap falls.
func TestTokenPackerLimit(t *testing.T) {
	write := func(p *tokenPacker) []int {
		var offsets []int
		p.WriteString("abc")
		p.WriteString("defghijk")
		offsets = append(offsets, p.Align())
		p.AppendToken(7, 5)
		p.WriteBytes([]byte("lmnopqrstu"))
		p.WriteString("v")
		offsets = append(offsets, p.Align())
		p.AppendToken(9, 2)
		p.WriteString("wxyz01")
		return append(offsets, p.Align())
	}

	var full tokenPacker
	wantOffsets := write(&full)
	want := full.Finish()

	for limit := 1; limit <= len(want)+1; limit++ {
		p := tokenPacker{limit: limit}
		assert.Equal(t, wantOffsets, write(&p), "limit %d", limit)
		assert.Equal(t, want[:min(limit, len(want))], p.Finish(), "limit %d", limit)
	}
}
