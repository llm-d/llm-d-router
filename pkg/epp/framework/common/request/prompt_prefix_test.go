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

package request

import (
	"bytes"
	"testing"

	"github.com/llm-d/llm-d-router/pkg/kvcache/tokenization"
)

func promptPrefix(t *testing.T, body *InferenceRequestBody, tokens, chars int) (string, bool) {
	t.Helper()
	var buf bytes.Buffer
	ok := body.WritePromptPrefix(&buf, tokens, chars)
	return buf.String(), ok
}

func textCompletions(prompt Prompt) *InferenceRequestBody {
	return &InferenceRequestBody{Completions: &CompletionsRequest{Prompt: prompt}}
}

func TestWritePromptPrefixKeysTheStartOfASinglePrompt(t *testing.T) {
	for name, test := range map[string]struct {
		body   *InferenceRequestBody
		tokens int
		chars  int
		want   string
	}{
		"text_prompt_is_cut_at_chars": {
			body: textCompletions(Prompt{Raw: "system prompt, then the question"}), chars: 13,
			want: "\x00s" + "system prompt",
		},
		"shorter_text_prompt_is_written_in_full": {
			body: textCompletions(Prompt{Raw: "short"}), chars: 100,
			want: "\x00s" + "short",
		},
		"one_string_list_is_a_single_text_prompt": {
			body: textCompletions(Prompt{Strings: []string{"only prompt"}}), chars: 4,
			want: "\x00s" + "only",
		},
		"chars_counts_code_points_not_bytes": {
			body: textCompletions(Prompt{Raw: "héllo wörld"}), chars: 7,
			want: "\x00s" + "héllo w",
		},
		"token_prompt_is_cut_at_tokens": {
			body: textCompletions(Prompt{TokenIDs: [][]uint32{{1, 2, 3}}}), tokens: 2,
			want: "\x00t" + "\x01\x00\x00\x00\x02\x00\x00\x00",
		},
		"generate_token_ids": {
			body: &InferenceRequestBody{Generate: &GenerateRequest{TokenIDs: []uint32{7}, CacheSalt: "salt"}}, tokens: 4,
			want: "salt\x00t" + "\x07\x00\x00\x00",
		},
		"generate_text": {
			body: &InferenceRequestBody{Generate: &GenerateRequest{Text: "abcdef"}}, chars: 3,
			want: "\x00s" + "abc",
		},
	} {
		t.Run(name, func(t *testing.T) {
			got, ok := promptPrefix(t, test.body, test.tokens, test.chars)
			if !ok {
				t.Fatal("want a prompt prefix")
			}
			if got != test.want {
				t.Fatalf("prefix = %q, want %q", got, test.want)
			}
		})
	}
}

func TestWritePromptPrefixSeparatesSaltsAndPromptKinds(t *testing.T) {
	withSalt := func(salt string) *InferenceRequestBody {
		return &InferenceRequestBody{Completions: &CompletionsRequest{Prompt: Prompt{Raw: "same prompt"}, CacheSalt: salt}}
	}
	a, _ := promptPrefix(t, withSalt("tenant-a"), 0, 100)
	b, _ := promptPrefix(t, withSalt("tenant-b"), 0, 100)
	if a == b {
		t.Fatal("different cache salts must give different prefixes")
	}

	// Four bytes of text equal to the little-endian bytes of token 1 must not collide.
	text, _ := promptPrefix(t, textCompletions(Prompt{Raw: "\x01\x00\x00\x00"}), 0, 100)
	tokens, _ := promptPrefix(t, textCompletions(Prompt{TokenIDs: [][]uint32{{1}}}), 100, 0)
	if text == tokens {
		t.Fatal("a text prompt and a token prompt must not give the same prefix")
	}
}

func TestWritePromptPrefixLeavesUnkeyedRequestsAlone(t *testing.T) {
	for name, test := range map[string]struct {
		body   *InferenceRequestBody
		tokens int
		chars  int
	}{
		"nil_body":                    {body: nil, tokens: 10, chars: 10},
		"chat_completions":            {body: &InferenceRequestBody{ChatCompletions: &ChatCompletionsRequest{}}, tokens: 10, chars: 10},
		"multi_prompt_strings":        {body: textCompletions(Prompt{Strings: []string{"a", "b"}}), tokens: 10, chars: 10},
		"multi_prompt_token_ids":      {body: textCompletions(Prompt{TokenIDs: [][]uint32{{1}, {2}}}), tokens: 10, chars: 10},
		"empty_prompt":                {body: textCompletions(Prompt{}), tokens: 10, chars: 10},
		"prompt_embeddings":           {body: &InferenceRequestBody{Completions: &CompletionsRequest{Prompt: Prompt{Raw: "x"}, HasPromptEmbeds: true}}, tokens: 10, chars: 10},
		"generate_with_features":      {body: &InferenceRequestBody{Generate: &GenerateRequest{TokenIDs: []uint32{1}, Features: &tokenization.MultiModalFeatures{}}}, tokens: 10, chars: 10},
		"text_prompt_with_no_chars":   {body: textCompletions(Prompt{Raw: "text"}), tokens: 10},
		"token_prompt_with_no_tokens": {body: textCompletions(Prompt{TokenIDs: [][]uint32{{1}}}), chars: 10},
	} {
		t.Run(name, func(t *testing.T) {
			if _, ok := promptPrefix(t, test.body, test.tokens, test.chars); ok {
				t.Fatal("want no prompt prefix")
			}
		})
	}
}
