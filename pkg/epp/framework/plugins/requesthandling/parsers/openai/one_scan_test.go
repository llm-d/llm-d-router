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

package openai

import (
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

// typedDecodeBody returns body with a repeated key, which the one-scan decode
// leaves to the typed decode.
func typedDecodeBody(body string) string {
	repeated := strings.TrimSuffix(body, "}") + `,"zz":1,"zz":1}`
	return strings.Replace(repeated, "{,", "{", 1)
}

// The one-scan decode of an accepted body gives what the typed decode gives.
func TestParseRequest_OneScanMatchesTypedDecode(t *testing.T) {
	parser := NewOpenAIParser()
	for _, tc := range []struct{ name, path, body string }{
		{"completions_text", reqcommon.PathCompletions, `{"prompt":"text"}`},
		{"completions_empty_prompt_with_embeds", reqcommon.PathCompletions, `{"prompt":"","prompt_embeds":["e"]}`},
		{"completions_escapes_and_unicode", reqcommon.PathCompletions, `{"prompt":"a\"b\\n\u00e9\ud83d\ude00\ud800 é😀"}`},
		{"completions_text_array", reqcommon.PathCompletions, `{"prompt":["a","b"],"cache_salt":"s","echo":true}`},
		{"completions_token_ids", reqcommon.PathCompletions, `{"prompt":[1,2,3],"echo":false}`},
		{"completions_token_id_arrays", reqcommon.PathCompletions, `{"prompt":[[1,2],[3]],"stream":true}`},
		{"completions_other_number_forms", reqcommon.PathCompletions, `{"prompt":[1.0,2e0]}`},
		{"completions_case_variant_next_to_prompt", reqcommon.PathCompletions, `{"prompt":"text","Prompt":"other"}`},
		{"completions_null_fields", reqcommon.PathCompletions, `{"prompt":"text","cache_salt":null,"echo":null}`},
		{"completions_echo_string", reqcommon.PathCompletions, `{"prompt":"text","echo":"true"}`},
		{"completions_echo_number", reqcommon.PathCompletions, `{"prompt":"text","echo":1}`},
		{"completions_echo_array", reqcommon.PathCompletions, `{"prompt":"text","echo":[true]}`},
		{"completions_other_fields", reqcommon.PathCompletions, `{"prompt":"text","model":7,"max_tokens":3}`},
		{"embeddings_text", reqcommon.PathEmbeddings, `{"input":"text","cache_salt":"s"}`},
		{"embeddings_escapes_and_unicode", reqcommon.PathEmbeddings, `{"input":"a\"b\\n\u00e9\ud83d\ude00\ud800 é😀"}`},
		{"embeddings_text_array", reqcommon.PathEmbeddings, `{"input":["a","b"]}`},
		{"embeddings_token_ids", reqcommon.PathEmbeddings, `{"input":[1,2,3]}`},
		{"embeddings_token_id_arrays", reqcommon.PathEmbeddings, `{"input":[[1,2],[3]]}`},
		{"embeddings_conversation_as_input", reqcommon.PathEmbeddings, `{"input":[{"role":"user","content":"hi"}]}`},
		{"embeddings_conversations_as_input", reqcommon.PathEmbeddings, `{"input":[[{"role":"user","content":"hi"}],[{"role":"user","content":[{"type":"text","text":"x"}]}]]}`},
		{"embeddings_messages_win_over_input", reqcommon.PathEmbeddings, `{"messages":[{"role":"user","content":"hi"}],"input":"text"}`},
		{"embeddings_empty_messages", reqcommon.PathEmbeddings, `{"messages":[],"input":"text"}`},
		{"embeddings_null_messages", reqcommon.PathEmbeddings, `{"messages":null,"input":[1,2]}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			headers := map[string]string{":path": tc.path}
			got, err := parser.ParseRequest(t.Context(), []byte(tc.body), headers)
			if err != nil {
				t.Fatalf("ParseRequest() error = %v", err)
			}
			want, err := parser.ParseRequest(t.Context(), []byte(typedDecodeBody(tc.body)), headers)
			if err != nil {
				t.Fatalf("typed decode error = %v", err)
			}
			wantPayload, _ := want.Body.Payload.AsMap()
			delete(wantPayload, "zz")
			want.Body.RawBody = got.Body.RawBody
			if diff := cmp.Diff(want.Body, got.Body); diff != "" {
				t.Errorf("ParseRequest() mismatch (-typed +got):\n%s", diff)
			}
		})
	}
}

// Both decodes reject a body with the same error.
func TestParseRequest_OneScanKeepsErrors(t *testing.T) {
	const (
		noPrompt = "error extracting request body: invalid completions request: must have prompt field"
		noInput  = "error extracting request body: invalid embeddings request: must have input or messages field"
	)
	parser := NewOpenAIParser()
	for _, tc := range []struct{ name, path, body, wantErr string }{
		{"completions_negative_token_id", reqcommon.PathCompletions, `{"prompt":[-1]}`, noPrompt},
		{"completions_fractional_token_id", reqcommon.PathCompletions, `{"prompt":[1.5]}`, noPrompt},
		{"completions_mixed_array", reqcommon.PathCompletions, `{"prompt":[1,"a"]}`, noPrompt},
		{"completions_empty_array", reqcommon.PathCompletions, `{"prompt":[]}`, noPrompt},
		{"completions_null_prompt", reqcommon.PathCompletions, `{"prompt":null}`, noPrompt},
		{"completions_number_prompt", reqcommon.PathCompletions, `{"prompt":5}`, noPrompt},
		{"completions_object_prompt", reqcommon.PathCompletions, `{"prompt":{"a":1}}`, noPrompt},
		{"completions_case_variant_only", reqcommon.PathCompletions, `{"Prompt":"text"}`, noPrompt},
		{"completions_cache_salt_number", reqcommon.PathCompletions, `{"prompt":"text","cache_salt":5}`, "error extracting request body: invalid completions request: cache_salt: cannot unmarshal number into string"},
		{"completions_cache_salt_array", reqcommon.PathCompletions, `{"prompt":"text","cache_salt":["s"]}`, "error extracting request body: invalid completions request: cache_salt: cannot unmarshal array into string"},
		{"embeddings_empty_text", reqcommon.PathEmbeddings, `{"input":""}`, noInput},
		{"embeddings_fractional_token_id", reqcommon.PathEmbeddings, `{"input":[1.5]}`, noInput},
		{"embeddings_mixed_array", reqcommon.PathEmbeddings, `{"input":[1,"a"]}`, noInput},
		{"embeddings_empty_array", reqcommon.PathEmbeddings, `{"input":[]}`, noInput},
		{"embeddings_null_input", reqcommon.PathEmbeddings, `{"input":null}`, noInput},
		{"embeddings_number_input", reqcommon.PathEmbeddings, `{"input":5}`, noInput},
		{"embeddings_object_input", reqcommon.PathEmbeddings, `{"input":{"a":1}}`, noInput},
		{"embeddings_case_variant_only", reqcommon.PathEmbeddings, `{"Input":"text"}`, noInput},
		{"embeddings_nested_empty_messages", reqcommon.PathEmbeddings, `{"messages":[[]]}`, noInput},
		{"embeddings_messages_string", reqcommon.PathEmbeddings, `{"messages":"m","input":"text"}`, noInput},
		{"embeddings_messages_object", reqcommon.PathEmbeddings, `{"messages":{"role":"user"}}`, noInput},
		{"embeddings_role_number", reqcommon.PathEmbeddings, `{"messages":[{"role":5}],"input":"text"}`, "error extracting request body: invalid embeddings request: 0.role: cannot unmarshal number into string"},
		{"embeddings_cache_salt_number", reqcommon.PathEmbeddings, `{"input":"text","cache_salt":5}`, "error extracting request body: invalid embeddings request: cache_salt: cannot unmarshal number into string"},
		{"embeddings_cache_salt_array", reqcommon.PathEmbeddings, `{"input":"text","cache_salt":["s"]}`, "error extracting request body: invalid embeddings request: cache_salt: cannot unmarshal array into string"},
		{"embeddings_no_fields", reqcommon.PathEmbeddings, `{}`, noInput},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for _, body := range []string{tc.body, typedDecodeBody(tc.body)} {
				_, err := parser.ParseRequest(t.Context(), []byte(body), map[string]string{":path": tc.path})
				if err == nil || err.Error() != tc.wantErr {
					t.Errorf("ParseRequest(%s) error = %v, want %s", body, err, tc.wantErr)
				}
			}
		})
	}
}
