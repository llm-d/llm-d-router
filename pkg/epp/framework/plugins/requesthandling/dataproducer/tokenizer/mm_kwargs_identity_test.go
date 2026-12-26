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
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/anthropic"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
)

// estimateMediaPrompt goes through the real parser, which decides whether the
// kwargs reach the backend.
func estimateMediaPrompt(t *testing.T, parser fwkrh.Parser, path, body string) fwkrequest.PromptTokens {
	t.Helper()
	parsed, err := parser.ParseRequest(t.Context(), []byte(body), map[string]string{":path": path})
	require.NoError(t, err)
	got, err := estimateBackend{}.produce(t.Context(), parsed.Body)
	require.NoError(t, err)
	require.Len(t, got.Prompts, 1)
	require.Len(t, got.Prompts[0].MultiModalFeatures, 1)
	return got.Prompts[0]
}

func TestEstimateMediaHashIncludesPreprocessingKwargs(t *testing.T) {
	const (
		chat      = `{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"describe this picture"},{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]}]`
		responses = `{"model":"m","input":[{"role":"user","content":[{"type":"input_text","text":"describe this picture"},{"type":"input_image","image_url":"https://example.com/a.png"}]}]`
	)
	tests := []struct{ name, path, body string }{
		{name: "chat_completions", path: "/v1/chat/completions", body: chat},
		{name: "responses", path: "/v1/responses", body: responses},
		{
			name: "responses_tool_output",
			path: "/v1/responses",
			body: `{"model":"m","input":[{"type":"function_call","name":"fetch","call_id":"c1","arguments":"{}"},` +
				`{"type":"function_call_output","call_id":"c1","output":[{"type":"input_image","image_url":"https://example.com/a.png"}]}]`,
		},
		{name: "chat_embeddings", path: "/v1/embeddings", body: chat},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			parser := openai.NewOpenAIParser()
			plain := estimateMediaPrompt(t, parser, tc.path, tc.body+`}`)
			resized := estimateMediaPrompt(t, parser, tc.path, tc.body+`,"mm_processor_kwargs":{"min_pixels":3136,"max_pixels":3136}}`)
			reordered := estimateMediaPrompt(t, parser, tc.path, tc.body+`,"mm_processor_kwargs":{ "max_pixels":3136, "min_pixels":3136 }}`)
			mediaIO := estimateMediaPrompt(t, parser, tc.path, tc.body+`,"media_io_kwargs":{"image":{"mode":"RGB"}}}`)
			empty := estimateMediaPrompt(t, parser, tc.path, tc.body+`,"mm_processor_kwargs":{},"media_io_kwargs":null}`)
			offset := plain.MultiModalFeatures[0].Offset

			assert.NotEqual(t, plain.MultiModalFeatures[0].Hash, resized.MultiModalFeatures[0].Hash)
			assert.NotEqual(t, plain.TokenIDs[offset], resized.TokenIDs[offset])
			assert.Equal(t, plain.TokenIDs[:offset], resized.TokenIDs[:offset])
			assert.NotEqual(t, plain.MultiModalFeatures[0].Hash, mediaIO.MultiModalFeatures[0].Hash)
			assert.Equal(t, resized, reordered)
			assert.Equal(t, plain, empty)
		})
	}
}

func TestEstimateMessagesIgnoresPreprocessingKwargs(t *testing.T) {
	const body = `{"model":"m","max_tokens":1,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":"https://example.com/a.png"}}]}]`
	parser := anthropic.NewAnthropicParser()

	plain := estimateMediaPrompt(t, parser, "/v1/messages", body+`}`)
	withKwargs := estimateMediaPrompt(t, parser, "/v1/messages", body+`,"mm_processor_kwargs":{"max_pixels":3136}}`)

	assert.Equal(t, plain, withKwargs)
}
