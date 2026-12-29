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
	"encoding/json"
	"strconv"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
)

// Regression test for #981: extractResponse must not panic when an upstream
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
					t.Fatalf("extractResponse panicked on %q: %v", tc.body, r)
				}
			}()
			_, _ = extractResponse([]byte(tc.body))
		})
	}
}

// Some non-conforming providers emit numeric usage fields as JSON strings;
// usage.Count coerces these rather than panicking.
func TestExtractUsage_StringCoercion(t *testing.T) {
	body := `{"object":"chat.completion","usage":{"prompt_tokens":"1024","completion_tokens":"7","total_tokens":"1031"}}`
	resp, err := extractResponse([]byte(body))
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if resp == nil || resp.Usage == nil {
		t.Fatal("usage is nil")
	}
	u := resp.Usage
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
	resp, err := extractResponse([]byte(body))
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if resp.Usage == nil || resp.Usage.PromptTokenDetails == nil {
		t.Fatal("usage or prompt token details is nil")
	}
	if resp.Usage.PromptTokenDetails.CachedTokens != 512 {
		t.Errorf("CachedTokens = %d, want 512", resp.Usage.PromptTokenDetails.CachedTokens)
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

func TestExtractUsageStreaming_UsageObjectGuard(t *testing.T) {
	tests := []struct {
		name  string
		chunk string
		want  *request.Usage
	}{
		{
			name:  "vllm_usage_null",
			chunk: "data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}],\"usage\":null}\n\n",
		},
		{
			name:  "python_spaced_usage_null",
			chunk: "data: {\"id\": \"chatcmpl-1\", \"choices\": [{\"delta\": {\"content\": \"hi\"}}], \"usage\": null}\n\n",
		},
		{
			name:  "whitespace_usage_null",
			chunk: "data: {\"id\":\"chatcmpl-1\",\"usage\" :\t null}\n\n",
		},
		{
			name:  "responses_created_null_usage",
			chunk: "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"usage\":null}}\n\n",
		},
		{
			name:  "responses_in_progress_null_usage",
			chunk: "event: response.in_progress\ndata: {\"type\":\"response.in_progress\",\"response\":{\"id\":\"resp_1\",\"usage\":null}}\n\n",
		},
		{
			name:  "escaped_json_in_content",
			chunk: "data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"delta\":{\"content\":\"\\\"usage\\\":{\\\"prompt_tokens\\\":1}\"}}]}\n\n",
		},
		{
			name:  "speech_audio_done_null_usage",
			chunk: "event: speech.audio.done\ndata: {\"type\":\"speech.audio.done\",\"usage\":null}\n\n",
		},
		{
			name:  "speech_audio_done_null_with_nested_object",
			chunk: "event: speech.audio.done\ndata: {\"type\":\"speech.audio.done\",\"usage\":null,\"meta\":{\"usage\":{\"prompt_tokens\":1}}}\n\n",
		},
		{
			name:  "spaced_usage_object",
			chunk: "data: {\"id\": \"chatcmpl-1\", \"choices\": [], \"usage\" : { \"prompt_tokens\": 7, \"completion_tokens\": 10, \"total_tokens\": 17 }}\n\n",
			want:  &request.Usage{PromptTokens: 7, CompletionTokens: 10, TotalTokens: 17},
		},
		{
			name:  "multi_key_null_then_real_usage",
			chunk: "data: {\"meta\":{\"usage\":null},\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":10,\"total_tokens\":17}}\n\n",
			want:  &request.Usage{PromptTokens: 7, CompletionTokens: 10, TotalTokens: 17},
		},
		{
			name:  "top_level_null_then_responses_completed",
			chunk: "event: response.completed\ndata: {\"usage\":null,\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":31,\"output_tokens\":3,\"total_tokens\":34}}}\n\n",
			want:  &request.Usage{PromptTokens: 31, CompletionTokens: 3, TotalTokens: 34},
		},
		{
			name: "multi_line_null_then_real_usage",
			chunk: "data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}],\"usage\":null}\n\n" +
				"data: {\"id\":\"chatcmpl-1\",\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":10,\"total_tokens\":17}}\n\n",
			want: &request.Usage{PromptTokens: 7, CompletionTokens: 10, TotalTokens: 17},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := extractUsageStreaming([]byte(tc.chunk))
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("extractUsageStreaming() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestExtractUsageStreaming_RawUsage(t *testing.T) {
	tests := []struct {
		name string
		raw  json.RawMessage
		want *request.Usage
	}{
		{name: "nil_raw", raw: nil},
		{name: "empty_raw", raw: json.RawMessage{}},
		{name: "null_raw", raw: json.RawMessage("null")},
		{name: "empty_object", raw: json.RawMessage("{}"), want: &request.Usage{}},
		{name: "string_value", raw: json.RawMessage(`"oops"`)},
		{name: "number_value", raw: json.RawMessage("123")},
		{name: "array_value", raw: json.RawMessage("[]")},
		{name: "invalid_json", raw: json.RawMessage("{bad")},
		{
			name: "string_coerced_counts",
			raw:  json.RawMessage(`{"input_tokens":"1024","output_tokens":"7","total_tokens":"1031"}`),
			want: &request.Usage{PromptTokens: 1024, CompletionTokens: 7, TotalTokens: 1031},
		},
		{
			name: "malformed_input_tokens_details",
			raw:  json.RawMessage(`{"input_tokens_details":0,"input_tokens":7}`),
			want: &request.Usage{PromptTokens: 7},
		},
		{
			name: "cached_tokens",
			raw:  json.RawMessage(`{"input_tokens":31,"output_tokens":3,"total_tokens":34,"input_tokens_details":{"cached_tokens":16}}`),
			want: &request.Usage{
				PromptTokens:       31,
				CompletionTokens:   3,
				TotalTokens:        34,
				PromptTokenDetails: &request.PromptTokenDetails{CachedTokens: 16},
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := extractUsageStreaming([]byte(`data: {"usage":` + string(tc.raw) + `}`))
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("extractUsageStreaming() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestExtractUsageStreaming_NullUsageZeroAllocs(t *testing.T) {
	cases := []struct {
		name  string
		chunk []byte
	}{
		{
			name:  "vllm_usage_null",
			chunk: []byte("data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"delta\":{\"content\":\"hello\"}}],\"usage\":null}\n\n"),
		},
		{
			name:  "python_spaced_usage_null",
			chunk: []byte("data: {\"id\": \"chatcmpl-1\", \"choices\": [{\"delta\": {\"content\": \"hello\"}}], \"usage\": null}\n\n"),
		},
		{
			name:  "responses_early_null_usage",
			chunk: []byte("event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"usage\":null}}\n\n"),
		},
		{
			name:  "plain_content_usage",
			chunk: []byte("data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"delta\":{\"content\":\"usage\"}}]}\n\n"),
		},
		{
			name:  "escaped_json_in_content",
			chunk: []byte("data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"delta\":{\"content\":\"\\\"usage\\\":{\\\"prompt_tokens\\\":1}\"}}]}\n\n"),
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			allocs := testing.AllocsPerRun(100, func() {
				if u := extractUsageStreaming(tc.chunk); u != nil {
					t.Fatalf("unexpected usage: %+v", u)
				}
			})
			if allocs != 0 {
				t.Errorf("extractUsageStreaming allocated %.1f times per call, want 0", allocs)
			}
		})
	}

	t.Run("parse_stream_response_matches_without_usage", func(t *testing.T) {
		parser := NewOpenAIParser()
		withoutUsage := []byte(`data: {"id":"chatcmpl-1","choices":[{"delta":{"content":"hello"}}]}`)
		withNullUsage := []byte(`data: {"id":"chatcmpl-1","choices":[{"delta":{"content":"hello"}}],"usage":null}`)

		baseAllocs := testing.AllocsPerRun(100, func() {
			if _, err := parser.parseStreamResponse(withoutUsage); err != nil {
				t.Fatal(err)
			}
		})
		nullAllocs := testing.AllocsPerRun(100, func() {
			if _, err := parser.parseStreamResponse(withNullUsage); err != nil {
				t.Fatal(err)
			}
		})
		if nullAllocs != baseAllocs {
			t.Errorf("parseStreamResponse on usage:null allocated %.1f times, want %.1f (same as without_usage)", nullAllocs, baseAllocs)
		}
	})
}

func TestExtractUsageStreaming_UsageAllocs(t *testing.T) {
	body := []byte("data: {\"usage\":{\"input_tokens\":512,\"output_tokens\":128,\"total_tokens\":640,\"input_tokens_details\":{\"cached_tokens\":256}}}\n\n")

	const maxUsageAllocs = 8 // the map decode allocated over 15
	allocs := testing.AllocsPerRun(100, func() {
		if u := extractUsageStreaming(body); u == nil || u.PromptTokens != 512 {
			t.Fatalf("unexpected usage: %+v", u)
		}
	})
	if allocs > maxUsageAllocs {
		t.Errorf("extractUsageStreaming allocated %.1f times, ceiling %d", allocs, maxUsageAllocs)
	}
}

const streamingIgnoredUsage = `data: {"type":"response.in_progress","response":{"usage":{"input_tokens":3,"x":"A"}}}`

func TestExtractUsageStreaming_IgnoredUsageAllocs(t *testing.T) {
	body := []byte(streamingIgnoredUsage)
	const maxIgnoredUsageAllocs = 3
	allocs := testing.AllocsPerRun(100, func() {
		if u := extractUsageStreaming(body); u != nil {
			t.Fatalf("unexpected usage: %+v", u)
		}
	})
	if allocs > maxIgnoredUsageAllocs {
		t.Errorf("ignored usage allocated %.1f times, ceiling %d", allocs, maxIgnoredUsageAllocs)
	}
}

// Corpus for the streaming usage decode.
func TestExtractUsageStreaming_Corpus(t *testing.T) {
	u := func(p, c, total, cached int) *request.Usage {
		out := &request.Usage{PromptTokens: p, CompletionTokens: c, TotalTokens: total}
		if cached >= 0 {
			out.PromptTokenDetails = &request.PromptTokenDetails{CachedTokens: cached}
		}
		return out
	}
	roundPastFloat53 := int64(9007199254740992)
	scaledExponent := int64(1000000000000000000)
	if strconv.IntSize == 32 {
		roundPastFloat53 = 0
		scaledExponent = 0
	}

	tests := []struct {
		name, body string
		want       *request.Usage
	}{
		{"empty_object", `data: {"usage":{}}`, u(0, 0, 0, -1)},
		{"unknown_fields", `data: {"usage":{"unknown":{"a":[1,{"b":"}"}]},"prompt_tokens":7}}`, u(7, 0, 0, -1)},
		{"wrong_type_usage", `data: {"usage":"oops","response":{"usage":{"input_tokens":3}},"type":"response.completed"}`, u(3, 0, 0, -1)},
		{"array_usage", `data: {"usage":[]}`, nil},
		{"number_usage", `data: {"usage":123}`, nil},
		{"prompt_wins_over_input", `data: {"usage":{"prompt_tokens":1,"input_tokens":2,"completion_tokens":3,"output_tokens":4,"total_tokens":5}}`, u(1, 3, 5, -1)},
		{"null_prompt_falls_to_input", `data: {"usage":{"prompt_tokens":null,"input_tokens":2,"completion_tokens":null,"output_tokens":4}}`, u(2, 4, 0, -1)},
		{"malformed_prompt_no_fallback", `data: {"usage":{"prompt_tokens":"x","input_tokens":2,"completion_tokens":true,"output_tokens":4,"total_tokens":"x"}}`, u(0, 0, 0, -1)},
		{"details_cached_null", `data: {"usage":{"prompt_tokens_details":{"cached_tokens":null}}}`, u(0, 0, 0, 0)},
		{"input_details_overwrite_null", `data: {"usage":{"prompt_tokens_details":{"cached_tokens":9},"input_tokens_details":{"cached_tokens":null}}}`, u(0, 0, 0, 0)},
		{"input_details_empty_retains", `data: {"usage":{"prompt_tokens_details":{"cached_tokens":9},"input_tokens_details":{}}}`, u(0, 0, 0, 9)},
		{"input_details_wrong_type_retains", `data: {"usage":{"prompt_tokens_details":{"cached_tokens":9},"input_tokens_details":0}}`, u(0, 0, 0, 9)},
		{"input_details_malformed_cached_overwrites", `data: {"usage":{"prompt_tokens_details":{"cached_tokens":9},"input_tokens_details":{"cached_tokens":"x"}}}`, u(0, 0, 0, 0)},
		{"details_without_cached", `data: {"usage":{"prompt_tokens":7,"prompt_tokens_details":{}}}`, u(7, 0, 0, -1)},
		{"duplicate_details_last_wins", `data: {"usage":{"prompt_tokens_details":{"cached_tokens":9},"prompt_tokens_details":{}}}`, u(0, 0, 0, -1)},
		{"duplicate_count_last_wins", `data: {"usage":{"prompt_tokens":1,"prompt_tokens":2}}`, u(2, 0, 0, -1)},
		{"duplicate_usage_last_wins", `data: {"usage":{"prompt_tokens":1},"usage":{"prompt_tokens":2}}`, u(2, 0, 0, -1)},
		{"float_and_exponent_counts", `data: {"usage":{"prompt_tokens":100.0,"completion_tokens":1e3,"total_tokens":10e-1}}`, u(100, 1000, 1, -1)},
		{"string_counts", `data: {"usage":{"prompt_tokens":"1024","completion_tokens":"1e3","total_tokens":"+1"}}`, u(1024, 1000, 1, -1)},
		{"rejected_counts", `data: {"usage":{"prompt_tokens":-1,"completion_tokens":1.5,"total_tokens":1e100}}`, u(0, 0, 0, -1)},
		{"rejected_string_counts", `data: {"usage":{"prompt_tokens":" 1","completion_tokens":"NaN","total_tokens":""}}`, u(0, 0, 0, -1)},
		{"integer_rounds_past_float53", `data: {"usage":{"prompt_tokens":9007199254740993}}`, u(int(roundPastFloat53), 0, 0, -1)},
		{"inner_key_is_case_sensitive", `data: {"usage":{"Prompt_Tokens":7}}`, u(0, 0, 0, -1)},
		{"escaped_inner_key", `data: {"usage":{"prompt\u005ftokens":7}}`, u(7, 0, 0, -1)},
		{"speech_done_wrong_type_usage", "data: {\"type\":\"speech.audio.done\",\"usage\":\"oops\",\"meta\":{\"usage\":{\"prompt_tokens\":1}}}\n" + `data: {"usage":{"prompt_tokens":7}}`, nil},
		{"speech_non_done_skips", "data: {\"type\":\"speech.audio.delta\",\"usage\":{\"prompt_tokens\":7}}\n" + `data: {"usage":{"prompt_tokens":8}}`, u(8, 0, 0, -1)},
		{"responses_in_progress_ignored", `data: {"type":"response.in_progress","response":{"usage":{"input_tokens":3}}}`, nil},
		{"continuous_last_wins", "data: {\"usage\":{\"prompt_tokens\":1}}\n" + `data: {"usage":{"prompt_tokens":2}}`, u(2, 0, 0, -1)},
		{"wrong_type_type_skips_line", `data: {"type":123,"usage":{"prompt_tokens":7}}`, nil},
		{"wrong_type_response_skips_line", `data: {"response":"oops","usage":{"prompt_tokens":7}}`, nil},
		{"null_response_keeps_usage", `data: {"response":null,"usage":{"prompt_tokens":7}}`, u(7, 0, 0, -1)},
		{"overflow_retains_previous_usage", "data: {\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":4}}\n" + `data: {"usage":{"prompt_tokens":1e1000,"completion_tokens":5}}`, u(7, 4, 0, -1)},
		{"responses_overflow_retains_previous_usage", "data: {\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":4}}\n" + `data: {"type":"response.completed","response":{"usage":{"unknown":1e1000,"input_tokens":5}}}`, u(7, 4, 0, -1)},
		{"overflow_count_rejects_usage", `data: {"usage":{"prompt_tokens":1e1000,"completion_tokens":3}}`, nil},
		{"overflow_unknown_rejects_usage", `data: {"usage":{"unknown":1e1000,"prompt_tokens":7}}`, nil},
		{"overflow_cached_rejects_usage", `data: {"usage":{"prompt_tokens_details":{"cached_tokens":1e1000}}}`, nil},
		{"noncanonical_duplicate_is_ignored", `data: {"usage":{"prompt_tokens":2,"Prompt_Tokens":1}}`, u(2, 0, 0, -1)},
		{"max_int_rounds_out_of_range", `data: {"usage":{"prompt_tokens":9223372036854775807}}`, u(0, 0, 0, -1)},
		{"overflow_digit_run_preserves_rest", `data: {"usage":{"prompt_tokens":9223372036854775808,"completion_tokens":3}}`, u(0, 3, 0, -1)},
		{"overflow_digit_run_exponent_scales_back", `data: {"usage":{"prompt_tokens":10000000000000000000e-10,"completion_tokens":10000000000000000000e-1,"total_tokens":"10000000000000000000e-10"}}`, u(1000000000, int(scaledExponent), 1000000000, -1)},
		{"exponent_overflow_reads_zero", `data: {"usage":{"prompt_tokens":1e19,"completion_tokens":3}}`, u(0, 3, 0, -1)},
		{"malformed_scaled_exponent_reads_zero", `data: {"usage":{"prompt_tokens":10000000000000000000e-100,"completion_tokens":"10000000000000000000e-10x"}}`, u(0, 0, 0, -1)},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if diff := cmp.Diff(tc.want, extractUsageStreaming([]byte(tc.body))); diff != "" {
				t.Errorf("extractUsageStreaming() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// Differential check against the map-based decode, over exact-case keys
// and counts the float64 decode reads exactly: all must agree field for field.
var usageDiffFields = []string{"prompt_tokens", "input_tokens", "completion_tokens", "output_tokens", "total_tokens", "prompt_tokens_details", "input_tokens_details", "cached_tokens", "unknown"}
var usageDiffValues = []string{`null`, `0`, `7`, `-1`, `1.5`, `100.0`, `1e3`, `1e100`, `10000000000000000000e-10`, `1e19`, `"1024"`, `"1e3"`, `"x"`, `""`, `" 7"`, `true`, `{}`, `[]`, `{"cached_tokens":9}`, `{"cached_tokens":null}`, `{"cached_tokens":"9"}`, `{"cached_tokens":"x"}`, `{"other":[1,{"b":"}"}]}`, `[1,{"cached_tokens":9}]`}

func usageDiffObject(pairs [][2]int) string {
	parts := make([]string, len(pairs))
	for i, p := range pairs {
		parts[i] = `"` + usageDiffFields[p[0]%len(usageDiffFields)] + `":` + usageDiffValues[p[1]%len(usageDiffValues)]
	}
	return "{" + strings.Join(parts, ",") + "}"
}

func baselineUsageDecode(raw json.RawMessage) *request.Usage {
	var fields map[string]any
	if json.Unmarshal(raw, &fields) != nil {
		return nil
	}
	return usageFromFields(fields)
}

func checkUsageDiff(t *testing.T, raw string) {
	t.Helper()
	got := extractUsageStreaming([]byte(`data: {"usage":` + raw + `}`))
	if diff := cmp.Diff(baselineUsageDecode(json.RawMessage(raw)), got); diff != "" {
		t.Fatalf("usage %s mismatch vs baseline (-want +got):\n%s", raw, diff)
	}
}

func TestExtractUsageStreaming_MatchesBaselineCorpus(t *testing.T) {
	tests := []struct{ name, raw string }{
		{"null", `null`},
		{"empty_object", `{}`},
		{"array", `[]`},
		{"malformed_object", `{bad`},
		{"null_alias", `{"prompt_tokens":null,"input_tokens":7}`},
		{"malformed_alias", `{"output_tokens":7,"completion_tokens":1.5}`},
		{"duplicate_count", `{"prompt_tokens":7,"prompt_tokens":-1}`},
		{"details_overwrite", `{"input_tokens_details":{"cached_tokens":null},"prompt_tokens_details":{"cached_tokens":9}}`},
		{"duplicate_details", `{"prompt_tokens_details":{"cached_tokens":9},"prompt_tokens_details":{}}`},
		{"large_integer", `{"total_tokens":9007199254740993}`},
		{"mixed_case_key", `{"input_tokens":7,"Prompt_Tokens":9}`},
		{"overflow_in_unknown_field", `{"input_tokens":7,"unknown":[1e1000]}`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			checkUsageDiff(t, tt.raw)
		})
	}
}

// FuzzExtractUsageStreamingMatchesBaseline builds usage objects from byte pairs.
func FuzzExtractUsageStreamingMatchesBaseline(f *testing.F) {
	f.Add([]byte{})
	for field := range usageDiffFields {
		for value := range usageDiffValues {
			f.Add([]byte{byte(field), byte(value)})
		}
	}
	for _, seed := range [][]byte{{0, 2, 1, 8, 2, 2, 3, 2, 4, 6}, {5, 16, 6, 17}, {5, 16, 6, 14}, {0, 2, 0, 0, 1, 2}} {
		f.Add(seed)
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		pairs := make([][2]int, 0, 8)
		for i := 0; i+1 < len(data) && len(pairs) < 8; i += 2 {
			pairs = append(pairs, [2]int{int(data[i]), int(data[i+1])})
		}
		checkUsageDiff(t, usageDiffObject(pairs))
	})
}

var extractUsageStreamingSink *request.Usage

// BenchmarkExtractUsageStreaming: with_usage/responses_completed are per
// usage frame (one per default stream, per chunk with continuous stats);
// usage_null/without_usage delta frames must not move.
func BenchmarkExtractUsageStreaming(b *testing.B) {
	for _, tc := range []struct{ name, body string }{
		{"with_usage", "data: {\"id\":\"chatcmpl-9f2\",\"object\":\"chat.completion.chunk\",\"created\":1767225600,\"model\":\"meta-llama/Llama-3.1-8B-Instruct\",\"choices\":[],\"usage\":{\"prompt_tokens\":512,\"completion_tokens\":128,\"total_tokens\":640,\"prompt_tokens_details\":{\"cached_tokens\":256}}}\n\n"},
		{"responses_completed", "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_9f2\",\"object\":\"response\",\"status\":\"completed\",\"model\":\"gpt-5\",\"output\":[{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"done\"}]}],\"usage\":{\"input_tokens\":512,\"output_tokens\":128,\"total_tokens\":640,\"input_tokens_details\":{\"cached_tokens\":256}}}}\n\n"},
		{"responses_ignored_usage", streamingIgnoredUsage},
		{"usage_null", "data: {\"id\":\"chatcmpl-9f2\",\"object\":\"chat.completion.chunk\",\"created\":1767225600,\"model\":\"meta-llama/Llama-3.1-8B-Instruct\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"token\"},\"finish_reason\":null}],\"usage\":null}\n\n"},
		{"without_usage", "data: {\"id\":\"chatcmpl-9f2\",\"object\":\"chat.completion.chunk\",\"created\":1767225600,\"model\":\"meta-llama/Llama-3.1-8B-Instruct\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"token\"},\"finish_reason\":null}]}\n\n"},
	} {
		b.Run(tc.name, func(b *testing.B) {
			body := []byte(tc.body)
			b.ReportAllocs()
			for b.Loop() {
				extractUsageStreamingSink = extractUsageStreaming(body)
			}
		})
	}
}
