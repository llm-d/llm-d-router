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

/*
Copyright 2025 The llm-d Authors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0
*/

package openai

import (
	"testing"
)

// Regression test for #981: extractUsage must not panic when an upstream
// response uses non-conforming types for usage fields. Before the fix,
// each vector below crashed the goroutine processing the response via an
// unchecked type assertion.
func TestExtractUsage_MalformedFields_NoPanic(t *testing.T) {
	cases := []struct {
		name string
		body string
	}{
		{
			name: "usage_field_is_string",
			body: `{"object":"chat.completion","usage":"oops"}`,
		},
		{
			name: "prompt_tokens_details_is_number",
			body: `{"object":"chat.completion","usage":{"prompt_tokens_details":0,"prompt_tokens":7}}`,
		},
		{
			name: "prompt_tokens_is_string",
			body: `{"object":"chat.completion","usage":{"prompt_tokens":"1024"}}`,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			defer func() {
				if r := recover(); r != nil {
					t.Fatalf("extractUsage panicked on %q: %v", tc.body, r)
				}
			}()
			_, _ = extractUsage([]byte(tc.body))
		})
	}
}

// Some non-conforming providers emit numeric usage fields as JSON strings;
// usage.Count coerces these rather than panicking.
func TestExtractUsage_StringCoercion(t *testing.T) {
	body := `{"object":"chat.completion","usage":{"prompt_tokens":"1024","completion_tokens":"7","total_tokens":"1031"}}`
	u, err := extractUsage([]byte(body))
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if u == nil {
		t.Fatal("usage is nil")
	}
	if u.PromptTokens != 1024 {
		t.Errorf("PromptTokens = %d, want 1024", u.PromptTokens)
	}
	if u.CompletionTokens != 7 {
		t.Errorf("CompletionTokens = %d, want 7", u.CompletionTokens)
	}
	if u.TotalTokens != 1031 {
		t.Errorf("TotalTokens = %d, want 1031", u.TotalTokens)
	}
}

// The details object's cached count takes the same string form.
func TestExtractUsage_StringCachedTokens(t *testing.T) {
	body := `{"object":"chat.completion","usage":{"prompt_tokens":1024,"prompt_tokens_details":{"cached_tokens":"512"}}}`
	u, err := extractUsage([]byte(body))
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if u == nil || u.PromptTokenDetails == nil {
		t.Fatal("usage or prompt token details is nil")
	}
	if u.PromptTokenDetails.CachedTokens != 512 {
		t.Errorf("CachedTokens = %d, want 512", u.PromptTokenDetails.CachedTokens)
	}
}

// A chat completion stream chunk reports usage in the same string form a
// non-streaming response does; both paths read it through usage.Count.
func TestExtractUsageStreaming_StringCoercion(t *testing.T) {
	body := "data: {\"id\":\"1\",\"choices\":[],\"usage\":{\"prompt_tokens\":\"1024\",\"completion_tokens\":\"7\",\"total_tokens\":\"1031\"}}\n\n"
	u := extractUsageStreaming([]byte(body))
	if u == nil {
		t.Fatal("usage is nil")
	}
	if u.PromptTokens != 1024 {
		t.Errorf("PromptTokens = %d, want 1024", u.PromptTokens)
	}
	if u.CompletionTokens != 7 {
		t.Errorf("CompletionTokens = %d, want 7", u.CompletionTokens)
	}
	if u.TotalTokens != 1031 {
		t.Errorf("TotalTokens = %d, want 1031", u.TotalTokens)
	}
}

// The SSE spec allows "data:" with no space after the colon; a stream chunk
// in that form reads the same as the spaced wire form.
func TestExtractUsageStreaming_NoSpaceDataLine(t *testing.T) {
	body := "data:{\"id\":\"1\",\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"total_tokens\":9}}\n\n"
	u := extractUsageStreaming([]byte(body))
	if u == nil {
		t.Fatal("usage is nil")
	}
	if u.PromptTokens != 7 {
		t.Errorf("PromptTokens = %d, want 7", u.PromptTokens)
	}
	if u.TotalTokens != 9 {
		t.Errorf("TotalTokens = %d, want 9", u.TotalTokens)
	}
}
