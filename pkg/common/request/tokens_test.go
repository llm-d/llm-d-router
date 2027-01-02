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
	"encoding/json"
	"maps"
	"reflect"
	"strings"
	"testing"
)

// Regression test for the sampling_params sharing that CapSingleToken documents.
func TestCapSingleToken_LeavesTheCallersNestedMapIntact(t *testing.T) {
	client := map[string]any{
		"token_ids":         []any{1, 2, 3},
		FieldReturnTokenIDs: true,
		FieldSamplingParams: map[string]any{
			FieldMaxTokens:             200,
			FieldMinTokens:             10,
			FieldN:                     3,
			FieldPromptLogprobs:        1,
			FieldLogprobs:              2,
			FieldLogprobTokenIDs:       []int{32, 33},
			FieldTopLogprobs:           3,
			FieldPromptLogprobTokenIDs: []int{1, 2},
		},
	}

	prefill := maps.Clone(client)
	CapSingleToken(prefill, APITypeVLLMGenerate)

	decodeLimits := client[FieldSamplingParams].(map[string]any)
	if got := decodeLimits[FieldMaxTokens]; got != 200 {
		t.Errorf("decode request max_tokens = %v, want the client's 200", got)
	}
	if got, ok := decodeLimits[FieldMinTokens]; !ok || got != 10 {
		t.Errorf("decode request min_tokens = %v (present %v), want the client's 10", got, ok)
	}
	if got := decodeLimits[FieldN]; got != 3 {
		t.Errorf("decode request n = %v, want the client's 3", got)
	}

	prefillLimits := prefill[FieldSamplingParams].(map[string]any)
	if got := prefillLimits[FieldMaxTokens]; got != 1 {
		t.Errorf("prefill request max_tokens = %v, want 1", got)
	}
	if _, ok := prefillLimits[FieldMinTokens]; ok {
		t.Error("prefill request kept min_tokens")
	}
	if _, ok := prefillLimits[FieldN]; ok {
		t.Error("prefill request kept n")
	}
	if _, ok := prefill[FieldReturnTokenIDs]; ok || client[FieldReturnTokenIDs] != true {
		t.Error("only decode should keep return_token_ids")
	}
	for _, field := range []string{
		FieldPromptLogprobs, FieldPromptLogprobTokenIDs,
		FieldLogprobs, FieldLogprobTokenIDs, FieldTopLogprobs,
	} {
		if _, ok := decodeLimits[field]; !ok {
			t.Errorf("decode request lost %s", field)
		}
		if _, ok := prefillLimits[field]; ok {
			t.Errorf("prefill request kept %s", field)
		}
	}
}

// Callers add transfer params to the returned map, so writes into it must
// reach the body that is sent.
func TestCapSingleToken_ReturnsTheCappedMap(t *testing.T) {
	tests := []struct {
		name    string
		apiType APIType
		body    map[string]any
		limits  func(body map[string]any) map[string]any
	}{
		{
			name:    "chat completions returns the body",
			apiType: APITypeChatCompletions,
			body:    map[string]any{"model": "m"},
			limits:  func(body map[string]any) map[string]any { return body },
		},
		{
			name:    "generate returns the body's sampling_params",
			apiType: APITypeVLLMGenerate,
			body:    map[string]any{"model": "m", FieldSamplingParams: map[string]any{"temperature": 0.5}},
			limits:  func(body map[string]any) map[string]any { return body[FieldSamplingParams].(map[string]any) },
		},
		{
			name:    "generate returns a synthesized sampling_params",
			apiType: APITypeVLLMGenerate,
			body:    map[string]any{"model": "m"},
			limits:  func(body map[string]any) map[string]any { return body[FieldSamplingParams].(map[string]any) },
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := CapSingleToken(tt.body, tt.apiType)
			got["marker"] = true

			if limits := tt.limits(tt.body); limits["marker"] != true {
				t.Fatalf("write into the returned map did not reach the body: %v", tt.body)
			}
		})
	}
}

func TestCapSingleToken(t *testing.T) {
	tests := []struct {
		name    string
		apiType APIType
		body    map[string]any
		want    map[string]any
	}{
		{
			name:    "chat completions caps output fields and forces non-streaming",
			apiType: APITypeChatCompletions,
			body: map[string]any{
				"model":                 "m",
				"max_tokens":            100,
				"min_tokens":            5,
				"max_completion_tokens": 100,
				"stream":                true,
				"stream_options":        map[string]any{"include_usage": true},
			},
			want: map[string]any{
				"model":                 "m",
				"max_tokens":            1,
				"max_completion_tokens": 1,
				"stream":                false,
			},
		},
		{
			name:    "chat_completions_drops_synthetic_leg_options",
			apiType: APITypeChatCompletions,
			body: map[string]any{
				"model": "m", "n": 4, FieldPromptLogprobs: 1,
				FieldEcho: true, FieldReturnTokenIDs: true, FieldReturnPromptText: true,
				FieldLogprobs: true, FieldTopLogprobs: 3,
				FieldLogprobTokenIDs: []int{32, 33},
			},
			want: map[string]any{
				"model":                 "m",
				"max_tokens":            1,
				"max_completion_tokens": 1,
				"stream":                false,
			},
		},
		{
			name:    "max_completion_tokens is added even when the client omitted it",
			apiType: APITypeChatCompletions,
			body:    map[string]any{"model": "m"},
			want: map[string]any{
				"model":                 "m",
				"max_tokens":            1,
				"max_completion_tokens": 1,
				"stream":                false,
			},
		},
		{
			name:    "an unrecognized API is capped as chat completions",
			apiType: APIType(7),
			body: map[string]any{
				"model":           "m",
				"max_tokens":      100,
				"min_tokens":      5,
				"stream":          true,
				"stream_options":  map[string]any{"include_usage": true},
				"sampling_params": map[string]any{"max_tokens": 100},
			},
			want: map[string]any{
				"model":                 "m",
				"max_tokens":            1,
				"max_completion_tokens": 1,
				"stream":                false,
				"sampling_params":       map[string]any{"max_tokens": 100},
			},
		},
		{
			name:    "completions caps max_tokens, strips min_tokens, forces non-streaming",
			apiType: APITypeCompletions,
			body:    map[string]any{"model": "m", "max_tokens": 100, "min_tokens": 5},
			want:    map[string]any{"model": "m", "max_tokens": 1, "stream": false},
		},
		{
			name:    "messages caps only max_tokens, strips min_tokens, forces non-streaming",
			apiType: APITypeMessages,
			body:    map[string]any{"model": "m", "max_tokens": 50, "min_tokens": 5, "stream": true},
			want:    map[string]any{"model": "m", "max_tokens": 1, "stream": false},
		},
		{
			name:    "messages drops an enabled thinking whose budget cannot sit below the cap",
			apiType: APITypeMessages,
			body: map[string]any{
				"model":      "m",
				"max_tokens": 16000,
				"thinking":   map[string]any{"type": "enabled", "budget_tokens": 10000},
			},
			want: map[string]any{"model": "m", "max_tokens": 1, "stream": false},
		},
		{
			name:    "messages drops an enabled thinking held as raw JSON",
			apiType: APITypeMessages,
			body: map[string]any{
				"model":      "m",
				"max_tokens": 16000,
				"thinking":   json.RawMessage(`{"type":"enabled","budget_tokens":10000}`),
			},
			want: map[string]any{"model": "m", "max_tokens": 1, "stream": false},
		},
		{
			name:    "messages keeps a disabled thinking",
			apiType: APITypeMessages,
			body: map[string]any{
				"model":      "m",
				"max_tokens": 16000,
				"thinking":   map[string]any{"type": "disabled"},
			},
			want: map[string]any{
				"model":      "m",
				"max_tokens": 1,
				"stream":     false,
				"thinking":   map[string]any{"type": "disabled"},
			},
		},
		{
			name:    "chat completions leaves a thinking field alone",
			apiType: APITypeChatCompletions,
			body: map[string]any{
				"model":    "m",
				"thinking": map[string]any{"type": "enabled", "budget_tokens": 10000},
			},
			want: map[string]any{
				"model":                 "m",
				"max_tokens":            1,
				"max_completion_tokens": 1,
				"stream":                false,
				"thinking":              map[string]any{"type": "enabled", "budget_tokens": 10000},
			},
		},
		{
			name:    "streaming is forced false and stream_options stripped",
			apiType: APITypeCompletions,
			body:    map[string]any{"stream": true, "stream_options": map[string]any{"include_usage": true}},
			want:    map[string]any{"stream": false, "max_tokens": 1},
		},
		{
			name:    "generate caps max_tokens and strips min_tokens inside sampling_params",
			apiType: APITypeVLLMGenerate,
			body: map[string]any{
				"model":           "m",
				"sampling_params": map[string]any{"max_tokens": 100, "min_tokens": 5},
			},
			want: map[string]any{
				"model":           "m",
				"sampling_params": map[string]any{"max_tokens": 1},
				"stream":          false,
			},
		},
		{
			name:    "generate strips n inside sampling_params",
			apiType: APITypeVLLMGenerate,
			body: map[string]any{
				"model":           "m",
				"sampling_params": map[string]any{"max_tokens": 100, "n": 4},
			},
			want: map[string]any{
				"model":           "m",
				"sampling_params": map[string]any{"max_tokens": 1},
				"stream":          false,
			},
		},
		{
			name:    "generate_strips_prompt_scoring_fields_inside_sampling_params",
			apiType: APITypeVLLMGenerate,
			body: map[string]any{
				"model": "m",
				"sampling_params": map[string]any{
					"max_tokens":               100,
					FieldPromptLogprobs:        1,
					FieldPromptLogprobTokenIDs: []any{[]any{1}},
					FieldPromptLogprobStart:    4096,
				},
			},
			want: map[string]any{
				"model":           "m",
				"sampling_params": map[string]any{"max_tokens": 1},
				"stream":          false,
			},
		},
		{
			name:    "generate synthesizes sampling_params when absent",
			apiType: APITypeVLLMGenerate,
			body:    map[string]any{"model": "m"},
			want: map[string]any{
				"model":           "m",
				"sampling_params": map[string]any{"max_tokens": 1},
				"stream":          false,
			},
		},
		{
			// The sidecar caps the request straight off the client body, with no
			// type guard for sampling_params ahead of it, so a malformed value
			// arrives here. The request still has to carry a cap, so the field
			// is replaced.
			name:    "generate replaces a non-object sampling_params",
			apiType: APITypeVLLMGenerate,
			body:    map[string]any{"model": "m", "sampling_params": "not-an-object"},
			want: map[string]any{
				"model":           "m",
				"sampling_params": map[string]any{"max_tokens": 1},
				"stream":          false,
			},
		},
		{
			name:    "generate replaces a null sampling_params",
			apiType: APITypeVLLMGenerate,
			body:    map[string]any{"model": "m", "sampling_params": nil},
			want: map[string]any{
				"model":           "m",
				"sampling_params": map[string]any{"max_tokens": 1},
				"stream":          false,
			},
		},
		{
			name:    "generate leaves the top-level fields alone",
			apiType: APITypeVLLMGenerate,
			body: map[string]any{
				"max_tokens":            100,
				"max_completion_tokens": 100,
				"sampling_params":       map[string]any{"max_tokens": 100},
			},
			want: map[string]any{
				"max_tokens":            100,
				"max_completion_tokens": 100,
				"sampling_params":       map[string]any{"max_tokens": 1},
				"stream":                false,
			},
		},
		{
			// store is pinned false so the synthetic leg leaves no stored
			// response object; vLLM defaults an absent store to true. The
			// client's own store on a Responses body is overwritten, since
			// only prefill and priming legs are capped.
			name:    "responses caps max_output_tokens and pins store",
			apiType: APITypeResponses,
			body:    map[string]any{"model": "m", "max_output_tokens": 800, "store": true},
			want:    map[string]any{"model": "m", "max_output_tokens": 1, "stream": false, "store": false},
		},
		{
			// The Responses API has no max_tokens field; vLLM's ResponsesRequest
			// ignores it, so max_output_tokens is the only field that caps output
			// length and must be set even when the client never sent it.
			name:    "responses caps max_output_tokens even when the client omitted it",
			apiType: APITypeResponses,
			body:    map[string]any{"model": "m"},
			want:    map[string]any{"model": "m", "max_output_tokens": 1, "stream": false, "store": false},
		},
		{
			// max_tokens and max_completion_tokens are not Responses fields, so
			// tokenLimitFields does not name them and they are left as sent.
			// min_tokens is stripped for every API; see CapSingleToken.
			name:    "responses leaves fields the API does not use",
			apiType: APITypeResponses,
			body:    map[string]any{"model": "m", "max_tokens": 100, "min_tokens": 5, "max_output_tokens": 800},
			want:    map[string]any{"model": "m", "max_tokens": 100, "max_output_tokens": 1, "stream": false, "store": false},
		},
		{
			name:    "audio speech caps max_new_tokens",
			apiType: APITypeAudioSpeech,
			body:    map[string]any{"model": "m", "max_new_tokens": 800, "stream": true},
			want:    map[string]any{"model": "m", "max_new_tokens": 1, "stream": false},
		},
		{
			name:    "generate preserves other sampling_params entries",
			apiType: APITypeVLLMGenerate,
			body: map[string]any{
				"sampling_params": map[string]any{
					"extra_args": map[string]any{"kv_transfer_params": "x"},
				},
			},
			want: map[string]any{
				"sampling_params": map[string]any{
					"max_tokens": 1,
					"extra_args": map[string]any{"kv_transfer_params": "x"},
				},
				"stream": false,
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			CapSingleToken(tt.body, tt.apiType)
			if !reflect.DeepEqual(tt.body, tt.want) {
				t.Fatalf("got %v, want %v", tt.body, tt.want)
			}
		})
	}
}

func TestOutputTokenLimit(t *testing.T) {
	tests := []struct {
		name    string
		apiType APIType
		body    map[string]any
		want    int
		wantOK  bool
	}{
		{
			name:    "chat completions reads max_tokens",
			apiType: APITypeChatCompletions,
			body:    map[string]any{"max_tokens": float64(128)},
			want:    128,
			wantOK:  true,
		},
		{
			name:    "chat completions prefers the first field present",
			apiType: APITypeChatCompletions,
			body:    map[string]any{"max_completion_tokens": float64(64)},
			want:    64,
			wantOK:  true,
		},
		{
			name:    "chat completions prefers max_completion_tokens over max_tokens",
			apiType: APITypeChatCompletions,
			body:    map[string]any{"max_tokens": float64(16), "max_completion_tokens": float64(4000)},
			want:    4000,
			wantOK:  true,
		},
		{
			name:    "completions reads max_tokens",
			apiType: APITypeCompletions,
			body:    map[string]any{"max_tokens": float64(256)},
			want:    256,
			wantOK:  true,
		},
		{
			name:    "responses reads max_output_tokens",
			apiType: APITypeResponses,
			body:    map[string]any{"max_output_tokens": float64(800)},
			want:    800,
			wantOK:  true,
		},
		{
			name:    "audio speech reads max_new_tokens",
			apiType: APITypeAudioSpeech,
			body:    map[string]any{"max_new_tokens": float64(128)},
			want:    128,
			wantOK:  true,
		},
		{
			name:    "generate reads max_tokens from sampling_params",
			apiType: APITypeVLLMGenerate,
			body:    map[string]any{"sampling_params": map[string]any{"max_tokens": float64(50)}},
			want:    50,
			wantOK:  true,
		},
		{
			name:    "generate without sampling_params has no limit",
			apiType: APITypeVLLMGenerate,
			body:    map[string]any{"model": "m"},
			wantOK:  false,
		},
		{
			name:    "generate with a non-object sampling_params has no limit",
			apiType: APITypeVLLMGenerate,
			body:    map[string]any{"sampling_params": "nope"},
			wantOK:  false,
		},
		{
			name:    "absent field has no limit",
			apiType: APITypeChatCompletions,
			body:    map[string]any{"model": "m"},
			wantOK:  false,
		},
		{
			name:    "null field has no limit",
			apiType: APITypeChatCompletions,
			body:    map[string]any{"max_tokens": nil},
			wantOK:  false,
		},
		{
			name:    "negative value has no limit",
			apiType: APITypeChatCompletions,
			body:    map[string]any{"max_tokens": float64(-1)},
			wantOK:  false,
		},
		{
			name:    "non-integral value has no limit",
			apiType: APITypeChatCompletions,
			body:    map[string]any{"max_tokens": float64(1.5)},
			wantOK:  false,
		},
		{
			name:    "zero is a usable limit",
			apiType: APITypeChatCompletions,
			body:    map[string]any{"max_tokens": float64(0)},
			want:    0,
			wantOK:  true,
		},
		{
			name:    "json.Number is read",
			apiType: APITypeChatCompletions,
			body:    map[string]any{"max_tokens": json.Number("42")},
			want:    42,
			wantOK:  true,
		},
		{
			name:    "raw json bytes are read",
			apiType: APITypeChatCompletions,
			body:    map[string]any{"max_tokens": json.RawMessage(`321`)},
			want:    321,
			wantOK:  true,
		},
		{
			name:    "a Go int is read",
			apiType: APITypeChatCompletions,
			body:    map[string]any{"max_tokens": 77},
			want:    77,
			wantOK:  true,
		},
		{
			name:    "json.Number decimal form is read",
			apiType: APITypeChatCompletions,
			body:    map[string]any{"max_tokens": json.Number("64.0")},
			want:    64,
			wantOK:  true,
		},
		{
			name:    "wrong type has no limit",
			apiType: APITypeChatCompletions,
			body:    map[string]any{"max_tokens": "64"},
			wantOK:  false,
		},
		{
			name:    "out-of-range value has no limit",
			apiType: APITypeChatCompletions,
			body:    map[string]any{"max_tokens": float64(1e300)},
			wantOK:  false,
		},
		{
			name:    "falls back when the primary field is negative",
			apiType: APITypeChatCompletions,
			body:    map[string]any{"max_completion_tokens": float64(-1), "max_tokens": float64(50)},
			want:    50,
			wantOK:  true,
		},
		{
			name:    "falls back when the primary field is the wrong type",
			apiType: APITypeChatCompletions,
			body:    map[string]any{"max_completion_tokens": "bad", "max_tokens": float64(50)},
			want:    50,
			wantOK:  true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, ok := OutputTokenLimit(tt.body, tt.apiType)
			if ok != tt.wantOK {
				t.Fatalf("ok = %v, want %v", ok, tt.wantOK)
			}
			if ok && got != tt.want {
				t.Fatalf("limit = %d, want %d", got, tt.want)
			}
		})
	}
}

func TestOutputChoiceCount(t *testing.T) {
	tests := []struct {
		name    string
		apiType APIType
		body    map[string]any
		want    int
	}{
		{
			name:    "absent n defaults to one",
			apiType: APITypeChatCompletions,
			body:    map[string]any{"model": "m"},
			want:    1,
		},
		{
			name:    "chat completions reads n",
			apiType: APITypeChatCompletions,
			body:    map[string]any{"n": float64(4)},
			want:    4,
		},
		{
			name:    "generate reads n from sampling_params",
			apiType: APITypeVLLMGenerate,
			body:    map[string]any{"sampling_params": map[string]any{"n": float64(3)}},
			want:    3,
		},
		{
			name:    "generate without sampling_params defaults to one",
			apiType: APITypeVLLMGenerate,
			body:    map[string]any{"model": "m"},
			want:    1,
		},
		{
			name:    "zero clamps to one",
			apiType: APITypeChatCompletions,
			body:    map[string]any{"n": float64(0)},
			want:    1,
		},
		{
			name:    "negative clamps to one",
			apiType: APITypeChatCompletions,
			body:    map[string]any{"n": float64(-2)},
			want:    1,
		},
		{
			name:    "non-integral clamps to one",
			apiType: APITypeChatCompletions,
			body:    map[string]any{"n": float64(2.5)},
			want:    1,
		},
		{
			name:    "json.Number is read",
			apiType: APITypeChatCompletions,
			body:    map[string]any{"n": json.Number("5")},
			want:    5,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := OutputChoiceCount(tt.body, tt.apiType); got != tt.want {
				t.Fatalf("count = %d, want %d", got, tt.want)
			}
		})
	}
}

func TestPromptCount(t *testing.T) {
	tests := []struct {
		name string
		body string
		want int
	}{
		{"no_prompt", `{"model":"m"}`, 0},
		{"null", `{"prompt":null}`, 0},
		{"string", `{"prompt":"a"}`, 1},
		{"empty_list", `{"prompt":[]}`, 0},
		{"one_string", `{"prompt":["a"]}`, 1},
		{"strings", `{"prompt": [ "a", "b", "c" ]}`, 3},
		{"token_ids", `{"prompt":[1,2,3]}`, 1},
		{"one_token_id_list", `{"prompt":[[1,2,3]]}`, 1},
		{"token_id_lists", `{"prompt":[[1,2],[3]]}`, 2},
		{"embedding", `{"prompt_embeds":"b64"}`, 1},
		{"embeddings", `{"prompt_embeds":["b64","b64"]}`, 2},
		{"prompt_and_embedding", `{"prompt":"a","prompt_embeds":"b64"}`, 2},
		{"prompt_and_empty_embeddings", `{"prompt":"a","prompt_embeds":[]}`, 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			raw, err := DecodeRequestBody([]byte(tt.body), nil)
			if err != nil {
				t.Fatal(err)
			}
			var decoded map[string]any
			if err := json.Unmarshal([]byte(tt.body), &decoded); err != nil {
				t.Fatal(err)
			}
			for form, body := range map[string]map[string]any{"raw": raw, "decoded": decoded} {
				if got := PromptCount(body); got != tt.want {
					t.Errorf("%s: PromptCount(%s) = %d, want %d", form, tt.body, got, tt.want)
				}
			}
		})
	}
}

func TestSkipsExternalKV(t *testing.T) {
	tests := []struct {
		name    string
		apiType APIType
		body    string
		want    bool
	}{
		{"completions_plain", APITypeCompletions, `{"prompt":"x","logprobs":1}`, false},
		{"completions_prompt_logprobs_zero", APITypeCompletions, `{"prompt_logprobs":0}`, true},
		{"completions_prompt_logprobs_null", APITypeCompletions, `{"prompt_logprobs":null}`, false},
		{"completions_echo_only", APITypeCompletions, `{"echo":true}`, false},
		{"completions_echo_logprobs", APITypeCompletions, `{"echo":true,"logprobs":1,"max_tokens":0}`, true},
		{"completions_echo_logprobs_zero_stream", APITypeCompletions, `{"echo":true,"logprobs":0,"stream":true}`, true},
		{"completions_echo_logprobs_null", APITypeCompletions, `{"echo":true,"logprobs":null}`, false},
		{"completions_echo_false_logprobs", APITypeCompletions, `{"echo":false,"logprobs":1}`, false},
		{"chat_output_logprobs", APITypeChatCompletions, `{"logprobs":true,"top_logprobs":5}`, false},
		{"chat_prompt_logprobs", APITypeChatCompletions, `{"prompt_logprobs":1}`, true},
		{"chat_echo", APITypeChatCompletions, `{"echo":true}`, true},
		{"chat_echo_stream", APITypeChatCompletions, `{"echo":true,"stream":true}`, false},
		{"chat_prompt_logprobs_stream", APITypeChatCompletions, `{"prompt_logprobs":0,"stream":true}`, true},
		{"chat_echo_false", APITypeChatCompletions, `{"echo":false,"top_logprobs":2}`, false},
		{"generate_no_sampling_params", APITypeVLLMGenerate, `{"token_ids":[1]}`, false},
		{"generate_top_level_prompt_logprobs", APITypeVLLMGenerate, `{"prompt_logprobs":1,"sampling_params":{}}`, false},
		{"generate_prompt_logprobs_zero", APITypeVLLMGenerate, `{"sampling_params":{"prompt_logprobs":0}}`, true},
		{"generate_prompt_logprob_token_ids", APITypeVLLMGenerate, `{"sampling_params":{"prompt_logprob_token_ids":[[1,2]]}}`, true},
		{"generate_prompt_logprobs_skip_cache_false", APITypeVLLMGenerate, `{"sampling_params":{"prompt_logprobs":1,"skip_reading_prefix_cache":false}}`, true},
		{"generate_skip_cache_true", APITypeVLLMGenerate, `{"sampling_params":{"skip_reading_prefix_cache":true}}`, true},
		{"generate_skip_cache_false", APITypeVLLMGenerate, `{"sampling_params":{"skip_reading_prefix_cache":false,"logprobs":1}}`, false},
		{"sglang_generate", APITypeSGLangGenerate, `{"sampling_params":{"prompt_logprobs":1}}`, false},
		{"messages_echo", APITypeMessages, `{"echo":true,"prompt_logprobs":1}`, false},
		{"completions_beam_search", APITypeCompletions, `{"use_beam_search":true,"n":4}`, true},
		{"completions_beam_search_false", APITypeCompletions, `{"use_beam_search":false,"n":4}`, false},
		{"completions_beam_search_null", APITypeCompletions, `{"use_beam_search":null}`, false},
		{"chat_beam_search", APITypeChatCompletions, `{"use_beam_search":true,"n":4}`, true},
		{"chat_beam_search_single_beam", APITypeChatCompletions, `{"use_beam_search":true}`, true},
		{"chat_beam_search_stream", APITypeChatCompletions, `{"use_beam_search":true,"stream":true}`, true},
		{"chat_beam_search_false", APITypeChatCompletions, `{"use_beam_search":false}`, false},
		{"chat_beam_search_number", APITypeChatCompletions, `{"use_beam_search":1}`, true},
		{"chat_beam_search_number_zero", APITypeChatCompletions, `{"use_beam_search":0}`, false},
		{"chat_beam_search_number_zero_decimal", APITypeChatCompletions, `{"use_beam_search":0.0}`, false},
		{"chat_beam_search_string_true", APITypeChatCompletions, `{"use_beam_search":"true"}`, true},
		{"chat_beam_search_string_false", APITypeChatCompletions, `{"use_beam_search":"false"}`, false},
		{"chat_beam_search_string_off_upper", APITypeChatCompletions, `{"use_beam_search":"OFF"}`, false},
		{"chat_beam_search_unreadable", APITypeChatCompletions, `{"use_beam_search":"maybe"}`, true},
		{"completions_beam_search_number_zero", APITypeCompletions, `{"use_beam_search":0}`, false},
		{"completions_beam_search_string_false", APITypeCompletions, `{"use_beam_search":"false"}`, false},
		{"completions_prompt_logprobs_beam_search_zero", APITypeCompletions, `{"prompt_logprobs":1,"use_beam_search":0}`, true},
		{"generate_beam_search_ignored", APITypeVLLMGenerate, `{"use_beam_search":true,"sampling_params":{"use_beam_search":true}}`, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var body map[string]any
			if err := json.Unmarshal([]byte(tt.body), &body); err != nil {
				t.Fatal(err)
			}
			if got := SkipsExternalKV(body, tt.apiType); got != tt.want {
				t.Fatalf("SkipsExternalKV(%s) = %v, want %v", tt.body, got, tt.want)
			}
		})
	}
}

// An EPP parser keeps a JSON object as json.RawMessage.
func TestSkipsExternalKV_RawSamplingParams(t *testing.T) {
	body := map[string]any{
		FieldSamplingParams: json.RawMessage(`{"prompt_logprobs":1}`),
	}
	if !SkipsExternalKV(body, APITypeVLLMGenerate) {
		t.Fatal("got false, want true")
	}
}

func TestNonNegativeInt(t *testing.T) {
	tests := []struct {
		name   string
		v      any
		want   int
		wantOK bool
	}{
		{"float64", float64(3), 3, true},
		{"zero", float64(0), 0, true},
		{"json.Number", json.Number("7"), 7, true},
		{"json.Number decimal point", json.Number("100.0"), 100, true},
		{"json.Number exponent", json.Number("1e3"), 1000, true},
		{"int", 5, 5, true},
		{"int64", int64(9), 9, true},
		{"negative float64", float64(-1), 0, false},
		{"negative int", -1, 0, false},
		{"negative int64", int64(-1), 0, false},
		{"non-integral", 1.5, 0, false},
		{"non-integral json.Number", json.Number("1.5"), 0, false},
		{"malformed json.Number", json.Number("x"), 0, false},
		{"out of range", 1e300, 0, false},
		// 2^63 is the first float64 past MaxInt64; converting it to int is
		// platform-defined (negative on amd64, saturated on arm64).
		{"float64 at 2^63", float64(1 << 63), 0, false},
		{"json.Number at 2^63", json.Number("9223372036854775808"), 0, false},
		{"string", "3", 0, false},
		{"nil", nil, 0, false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := NonNegativeInt(tc.v)
			if got != tc.want || (err == nil) != tc.wantOK {
				t.Errorf("NonNegativeInt(%#v) = (%d, %v), want (%d, ok=%v)", tc.v, got, err, tc.want, tc.wantOK)
			}
		})
	}
}

func TestPlaceholderIsEmbed(t *testing.T) {
	for _, tc := range []struct {
		name   string
		raw    any
		length int
		want   []bool
	}{
		{name: "absent_or_null", raw: nil, length: 2},
		{name: "mask", raw: []any{false, true}, length: 2, want: []bool{false, true}},
		{name: "empty_mask_on_empty_span_is_no_mask", raw: []any{}, length: 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := PlaceholderIsEmbed(tc.raw, tc.length)
			if err != nil || !reflect.DeepEqual(got, tc.want) {
				t.Errorf("PlaceholderIsEmbed(%v, %d) = (%#v, %v), want (%#v, nil)", tc.raw, tc.length, got, err, tc.want)
			}
		})
	}
}

func TestPlaceholderIsEmbedInvalid(t *testing.T) {
	for _, tc := range []struct {
		name    string
		raw     any
		length  int
		wantErr string
	}{
		{name: "short", raw: []any{true}, length: 2, wantErr: "has 1 entries, want length 2"},
		{name: "long", raw: []any{true, true, true}, length: 2, wantErr: "has 3 entries, want length 2"},
		{name: "null_entry", raw: []any{true, nil}, length: 2, wantErr: "entry 1 must be a boolean"},
		{name: "number_entry", raw: []any{float64(1), float64(0)}, length: 2, wantErr: "entry 0 must be a boolean"},
		{name: "not_an_array", raw: map[string]any{"0": true}, length: 1, wantErr: "must be an array of booleans or null"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := PlaceholderIsEmbed(tc.raw, tc.length)
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("err = %v, want it to contain %q", err, tc.wantErr)
			}
		})
	}
}

func TestStreamRequested(t *testing.T) {
	for _, tc := range []struct {
		name      string
		body      map[string]any
		stream    bool
		wantError bool
	}{
		{name: "absent", body: map[string]any{}},
		{name: "null", body: map[string]any{FieldStream: nil}},
		{name: "true", body: map[string]any{FieldStream: true}, stream: true},
		{name: "false", body: map[string]any{FieldStream: false}},
		{name: "raw null", body: map[string]any{FieldStream: json.RawMessage(`null`)}},
		{name: "raw true", body: map[string]any{FieldStream: json.RawMessage(`true`)}, stream: true},
		{name: "raw false", body: map[string]any{FieldStream: json.RawMessage(`false`)}},
		{name: "string true", body: map[string]any{FieldStream: "true"}, wantError: true},
		{name: "string false", body: map[string]any{FieldStream: "false"}, wantError: true},
		{name: "number", body: map[string]any{FieldStream: json.Number("1")}, wantError: true},
		{name: "object", body: map[string]any{FieldStream: map[string]any{}}, wantError: true},
		{name: "array", body: map[string]any{FieldStream: []any{}}, wantError: true},
		{name: "undecodable raw", body: map[string]any{FieldStream: json.RawMessage(`{`)}, wantError: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			stream, err := StreamRequested(tc.body)
			if tc.wantError {
				if err == nil || err.Error() != "stream must be a boolean" {
					t.Fatalf("StreamRequested() error = %v, want stream must be a boolean", err)
				}
				return
			}
			if err != nil {
				t.Fatalf("StreamRequested() error = %v", err)
			}
			if stream != tc.stream {
				t.Errorf("StreamRequested() = %v, want %v", stream, tc.stream)
			}
		})
	}
}

func TestRejectStatefulResponsesFields(t *testing.T) {
	tests := []struct {
		name      string
		body      map[string]any
		wantField string // empty means no error
	}{
		{
			name: "no stateful fields",
			body: map[string]any{"input": "hi"},
		},
		{
			name:      "previous_response_id present",
			body:      map[string]any{"input": "hi", FieldPreviousResponseID: "resp-123"},
			wantField: FieldPreviousResponseID,
		},
		{
			name:      "conversation present",
			body:      map[string]any{"input": "hi", FieldConversation: "conv-123"},
			wantField: FieldConversation,
		},
		// An SDK that serializes an unset optional as null sends the key with a
		// null value, which leaves the turn as stateless as omitting it.
		{
			name: "previous_response_id null as raw bytes is unset",
			body: map[string]any{"input": "hi", FieldPreviousResponseID: json.RawMessage(`null`)},
		},
		{
			name: "previous_response_id null decoded is unset",
			body: map[string]any{"input": "hi", FieldPreviousResponseID: nil},
		},
		{
			name: "conversation null as raw bytes is unset",
			body: map[string]any{"input": "hi", FieldConversation: json.RawMessage(`null`)},
		},
		{
			name:      "previous_response_id as raw bytes is rejected",
			body:      map[string]any{"input": "hi", FieldPreviousResponseID: json.RawMessage(`"resp-123"`)},
			wantField: FieldPreviousResponseID,
		},
		{
			name:      "undecodable previous_response_id bytes are rejected",
			body:      map[string]any{"input": "hi", FieldPreviousResponseID: json.RawMessage(`"resp`)},
			wantField: FieldPreviousResponseID,
		},
		{
			name: "background false is the default, not rejected",
			body: map[string]any{"input": "hi", FieldBackground: false},
		},
		{
			name:      "background true is rejected",
			body:      map[string]any{"input": "hi", FieldBackground: true},
			wantField: FieldBackground,
		},
		{
			name: "input is a plain string, no content to walk",
			body: map[string]any{"input": "hi"},
		},
		{
			name: "input_text part has no file_id",
			body: map[string]any{"input": []any{
				map[string]any{"role": "user", "content": []any{
					map[string]any{"type": "input_text", "text": "hi"},
				}},
			}},
		},
		{
			name: "input_image part references a file_id",
			body: map[string]any{"input": []any{
				map[string]any{"role": "user", "content": []any{
					map[string]any{"type": "input_image", FieldFileID: "file-123"},
				}},
			}},
			wantField: FieldFileID,
		},
		// The Responses input schema carries file_id outside a message's content
		// too: on a computer_call_output's output object, and inside a
		// function_call_output's output array. Both are input item types, so a
		// walk fixed to input[].content[] forwards the request the guard exists
		// to catch.
		{
			name: "function_call_output output array references a file_id",
			body: map[string]any{"input": []any{
				map[string]any{"type": "function_call_output", "call_id": "c1", "output": []any{
					map[string]any{"type": "input_image", FieldFileID: "file-123", "detail": "auto"},
				}},
			}},
			wantField: FieldFileID,
		},
		{
			name: "computer_call_output output object references a file_id",
			body: map[string]any{"input": []any{
				map[string]any{"type": "computer_call_output", "call_id": "c1", "output": map[string]any{
					"type": "computer_screenshot", FieldFileID: "file-123",
				}},
			}},
			wantField: FieldFileID,
		},
		// Replaying a prior response's output items is the only multi-turn
		// path left once previous_response_id and conversation are refused, so
		// a citation the completed turn reported has to survive the replay. It
		// survives because file_citation is not a fileHydrationPartTypes entry,
		// which this case pins.
		{
			name: "a replayed file citation annotation is served",
			body: map[string]any{"input": []any{
				map[string]any{"role": "assistant", "content": []any{
					map[string]any{"type": "output_text", "text": "see the chart", "annotations": []any{
						map[string]any{"type": "file_citation", FieldFileID: "file-123"},
					}},
				}},
			}},
		},
		{
			name: "an input_file part references a file_id",
			body: map[string]any{"input": []any{
				map[string]any{"role": "user", "content": []any{
					map[string]any{"type": "input_file", FieldFileID: "file-123"},
				}},
			}},
			wantField: FieldFileID,
		},
		// A nullable file_id the client left unset is serialized as null by an
		// SDK that emits every field, and by the server on a computer_screenshot
		// a client replays from a prior response.
		{
			name: "an input_image with a null file_id is served",
			body: map[string]any{"input": []any{
				map[string]any{"role": "user", "content": []any{
					map[string]any{"type": "input_image", "image_url": "https://example.com/a.png", FieldFileID: nil},
				}},
			}},
		},
		{
			name: "a replayed computer_screenshot with a null file_id is served",
			body: map[string]any{"input": []any{
				map[string]any{"type": "computer_call_output", "call_id": "c1", "output": map[string]any{
					"type": "computer_screenshot", "image_url": "https://example.com/s.png", FieldFileID: nil,
				}},
			}},
		},
		// A file_id on an object the input schema gives no content part type is
		// not a hydration request.
		{
			name: "a file_id on an untyped object is served",
			body: map[string]any{"input": []any{
				map[string]any{"role": "user", "content": []any{
					map[string]any{"type": "input_text", "text": "hi", "source": map[string]any{FieldFileID: "file-123"}},
				}},
			}},
		},
		{
			name: "a tool output carrying no file reference is served",
			body: map[string]any{"input": []any{
				map[string]any{"type": "function_call_output", "call_id": "c1", "output": "42"},
			}},
		},
		{
			name: "malformed input array does not panic",
			body: map[string]any{"input": []any{"not a map", 42, map[string]any{"content": "not an array"}}},
		},
		// A caller that decodes a body selectively, as the sidecar proxy does,
		// leaves the fields it does not read as raw bytes. Skipping those would
		// report the request as supported without having inspected it.
		{
			name:      "background true as raw bytes is rejected",
			body:      map[string]any{"input": "hi", FieldBackground: json.RawMessage(`true`)},
			wantField: FieldBackground,
		},
		{
			name: "background false as raw bytes is the default",
			body: map[string]any{"input": "hi", FieldBackground: json.RawMessage(`false`)},
		},
		{
			name: "background null as raw bytes is the default",
			body: map[string]any{"input": "hi", FieldBackground: json.RawMessage(`null`)},
		},
		{
			name: "background null decoded is the default",
			body: map[string]any{"input": "hi", FieldBackground: nil},
		},
		// vLLM's request model coerces these to true, so a value this package
		// cannot read as false asks for the unsupported behavior.
		{
			name:      "background 1 as raw bytes is rejected",
			body:      map[string]any{"input": "hi", FieldBackground: json.RawMessage(`1`)},
			wantField: FieldBackground,
		},
		{
			name:      "background 1.0 as raw bytes is rejected",
			body:      map[string]any{"input": "hi", FieldBackground: json.RawMessage(`1.0`)},
			wantField: FieldBackground,
		},
		{
			name:      `background "true" as raw bytes is rejected`,
			body:      map[string]any{"input": "hi", FieldBackground: json.RawMessage(`"true"`)},
			wantField: FieldBackground,
		},
		{
			name:      `background "yes" as raw bytes is rejected`,
			body:      map[string]any{"input": "hi", FieldBackground: json.RawMessage(`"yes"`)},
			wantField: FieldBackground,
		},
		{
			name:      "background decoded as a number is rejected",
			body:      map[string]any{"input": "hi", FieldBackground: float64(1)},
			wantField: FieldBackground,
		},
		{
			name:      "undecodable background bytes are rejected",
			body:      map[string]any{"input": "hi", FieldBackground: json.RawMessage(`{`)},
			wantField: FieldBackground,
		},
		{
			name:      "file_id in an input array of raw bytes is rejected",
			body:      map[string]any{FieldInput: json.RawMessage(`[{"role":"user","content":[{"type":"input_image","file_id":"file-123"}]}]`)},
			wantField: FieldFileID,
		},
		{
			name: "input array of raw bytes with no file_id",
			body: map[string]any{FieldInput: json.RawMessage(`[{"role":"user","content":[{"type":"input_text","text":"hi"}]}]`)},
		},
		{
			name: "input string as raw bytes has nothing to walk",
			body: map[string]any{FieldInput: json.RawMessage(`"hi"`)},
		},
		// An input the walk cannot decode is refused rather than reported as
		// carrying no file_id.
		{
			name:      "input bytes that decode as neither array nor string are refused",
			body:      map[string]any{FieldInput: json.RawMessage(`[{"role":`)},
			wantField: FieldInput,
		},
		// A number outside float64 range is not an uninspectable input: the
		// model server parses it, so the walk has to reach the file_id beside
		// it and name that field rather than the whole input.
		{
			name:      "file_id beside an out-of-range number is named as file_id",
			body:      map[string]any{FieldInput: json.RawMessage(`[{"role":"user","content":[{"type":"input_image","file_id":"file-123"}]},1e999]`)},
			wantField: FieldFileID,
		},
		{
			name:      "out-of-range number nested in the content part still finds file_id",
			body:      map[string]any{FieldInput: json.RawMessage(`[{"role":"user","content":[{"type":"input_image","file_id":"file-123","detail":1e999}]}]`)},
			wantField: FieldFileID,
		},
		{
			name: "an out-of-range number with no file_id is served",
			body: map[string]any{FieldInput: json.RawMessage(`[{"role":"user","content":[{"type":"input_image","image_url":"https://example.com/a.jpg","detail":"auto"}],"pinned":1e999}]`)},
		},
		{
			name:      "input as a bare number is refused",
			body:      map[string]any{FieldInput: json.RawMessage(`42`)},
			wantField: FieldInput,
		},
		{
			name:      "input as an object is refused",
			body:      map[string]any{FieldInput: json.RawMessage(`{"role":"user"}`)},
			wantField: FieldInput,
		},
		// The same values already decoded. A caller passing a fully decoded
		// body gets the same verdict as one leaving the field raw, so the
		// walk is never skipped over an input it could not inspect.
		{
			name:      "a decoded input object is refused",
			body:      map[string]any{FieldInput: map[string]any{"role": "user"}},
			wantField: FieldInput,
		},
		{
			name:      "a decoded input number is refused",
			body:      map[string]any{FieldInput: float64(42)},
			wantField: FieldInput,
		},
		{
			name: "an absent input is accepted",
			body: map[string]any{FieldModel: "m"},
		},
		{
			name: "raw_null_input",
			body: map[string]any{FieldInput: json.RawMessage(" null ")},
		},
		{
			name:      "raw_empty_input",
			body:      map[string]any{FieldInput: json.RawMessage("")},
			wantField: FieldInput,
		},
		{
			name:      "raw_whitespace_input",
			body:      map[string]any{FieldInput: json.RawMessage("   \t\n ")},
			wantField: FieldInput,
		},
		{
			name: "raw_string_with_escapes_and_file_id_text",
			body: map[string]any{FieldInput: json.RawMessage(`"say \"file_id\": \"file-123\" and \u0066ile_id"`)},
		},
		{
			name:      "raw_string_unterminated",
			body:      map[string]any{FieldInput: json.RawMessage(`"hello`)},
			wantField: FieldInput,
		},
		{
			name:      "raw_string_invalid_escape",
			body:      map[string]any{FieldInput: json.RawMessage(`"hello\x"`)},
			wantField: FieldInput,
		},
		{
			name:      "raw_string_trailing_data",
			body:      map[string]any{FieldInput: json.RawMessage(`"hello" "world"`)},
			wantField: FieldInput,
		},
		{
			name:      "raw_null_trailing_data",
			body:      map[string]any{FieldInput: json.RawMessage(`null 1`)},
			wantField: FieldInput,
		},
		{
			name: "raw_array_empty",
			body: map[string]any{FieldInput: json.RawMessage(`[]`)},
		},
		{
			name:      "raw_array_trailing_data",
			body:      map[string]any{FieldInput: json.RawMessage(`[{"role":"user"}] {}`)},
			wantField: FieldInput,
		},
		{
			name:      "raw_array_trailing_data_with_file_id",
			body:      map[string]any{FieldInput: json.RawMessage(`[{"type":"input_image","file_id":"file-123"}] trailing`)},
			wantField: FieldInput,
		},
		{
			name: "raw_array_null_file_id_served",
			body: map[string]any{FieldInput: json.RawMessage(`[{"role":"user","content":[{"type":"input_image","image_url":"https://example.com/a.png","file_id": null}]}]`)},
		},
		{
			name:      "raw_array_null_file_id_then_non_null_file_id",
			body:      map[string]any{FieldInput: json.RawMessage(`[{"type":"input_image","file_id":null},{"type":"input_file","file_id":"file-123"}]`)},
			wantField: FieldFileID,
		},
		{
			name:      "raw_array_file_id_literal_null_string",
			body:      map[string]any{FieldInput: json.RawMessage(`[{"type":"input_image","file_id":"null"}]`)},
			wantField: FieldFileID,
		},
		{
			name:      "raw_array_file_id_whitespace_colon",
			body:      map[string]any{FieldInput: json.RawMessage(`[{"type":"input_image","file_id" : "file-123"}]`)},
			wantField: FieldFileID,
		},
		{
			name:      "raw_array_file_id_unicode_escaped_key",
			body:      map[string]any{FieldInput: json.RawMessage(`[{"type":"input_image","\u0066ile_id":"file-123"}]`)},
			wantField: FieldFileID,
		},
		{
			name: "raw_array_file_id_as_string_value_not_key",
			body: map[string]any{FieldInput: json.RawMessage(`[{"type":"input_text","text":"file_id"}]`)},
		},
		{
			name:      "raw_array_file_id_value_then_key",
			body:      map[string]any{FieldInput: json.RawMessage(`[{"type":"input_text","text":"file_id"},{"type":"input_image","file_id":"file-123"}]`)},
			wantField: FieldFileID,
		},
		{
			name: "raw_array_file_id_escaped_in_text",
			body: map[string]any{FieldInput: json.RawMessage(`[{"type":"input_text","text":"pass \"file_id\": \"file-123\""}]`)},
		},
		{
			name:      "raw_array_malformed_null_file_id",
			body:      map[string]any{FieldInput: json.RawMessage(`[{"type":"input_image","file_id":nullx}]`)},
			wantField: FieldInput,
		},
		{
			name:      "raw_array_malformed_after_null_file_id",
			body:      map[string]any{FieldInput: json.RawMessage(`[{"type":"input_image","file_id":null},{"broken":`)},
			wantField: FieldInput,
		},
		{
			name: "raw_array_replayed_file_citation_served",
			body: map[string]any{FieldInput: json.RawMessage(`[{"role":"assistant","content":[{"type":"output_text","text":"see chart","annotations":[{"type":"file_citation","file_id":"file-123"}]}]}]`)},
		},
		{
			name: "raw_array_duplicate_file_id_last_null_served",
			body: map[string]any{FieldInput: json.RawMessage(`[{"type":"input_image","file_id":"file-123","file_id":null}]`)},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := RejectStatefulResponsesFields(tt.body)
			if tt.wantField == "" {
				if err != nil {
					t.Fatalf("got error %v, want nil", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tt.wantField) {
				t.Fatalf("got error %v, want it to name field %q", err, tt.wantField)
			}
		})
	}
}

func TestRejectStatefulResponsesFields_RawInputZeroAllocs(t *testing.T) {
	tests := []struct {
		name string
		raw  string
	}{
		{"raw_string", `"Summarize the distributed systems latency budget."`},
		{"raw_null", `null`},
		{"raw_array_text", `[{"role":"user","content":[{"type":"input_text","text":"hello\nworld"}]}]`},
		{"raw_array_null_file_id", `[{"role":"user","content":[{"type":"input_image","image_url":"https://example.com/a.png","file_id":null}]}]`},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			body := map[string]any{FieldModel: "m", FieldInput: json.RawMessage(tt.raw)}
			allocs := testing.AllocsPerRun(100, func() {
				if err := RejectStatefulResponsesFields(body); err != nil {
					t.Fatal(err)
				}
			})
			if allocs != 0 {
				t.Fatalf("allocs = %v, want 0", allocs)
			}
		})
	}
}

func TestBoolFieldEnabled(t *testing.T) {
	tests := []struct {
		name string
		body map[string]any
		want bool
	}{
		{name: "absent", body: map[string]any{}, want: false},
		{name: "decoded null", body: map[string]any{FieldEcho: nil}, want: false},
		{name: "raw null", body: map[string]any{FieldEcho: json.RawMessage(`null`)}, want: false},
		{name: "decoded false", body: map[string]any{FieldEcho: false}, want: false},
		{name: "raw false", body: map[string]any{FieldEcho: json.RawMessage(`false`)}, want: false},
		{name: "decoded true", body: map[string]any{FieldEcho: true}, want: true},
		{name: "raw true", body: map[string]any{FieldEcho: json.RawMessage(`true`)}, want: true},
		{name: "string true", body: map[string]any{FieldEcho: "true"}, want: true},
		{name: "decoded number", body: map[string]any{FieldEcho: float64(1)}, want: true},
		{name: "raw number", body: map[string]any{FieldEcho: json.RawMessage(`1`)}, want: true},
		{name: "undecodable raw json", body: map[string]any{FieldEcho: json.RawMessage(`{`)}, want: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := BoolFieldEnabled(tt.body, FieldEcho); got != tt.want {
				t.Fatalf("BoolFieldEnabled() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestSkipsPrefixCache(t *testing.T) {
	tests := []struct {
		name string
		api  APIType
		body string
		want bool
	}{
		{"completions_plain", APITypeCompletions, `{"prompt":"x"}`, false},
		{"completions_prompt_logprobs_zero", APITypeCompletions, `{"prompt_logprobs":0}`, true},
		{"completions_prompt_logprobs_null", APITypeCompletions, `{"prompt_logprobs":null}`, false},
		{"completions_echo_only", APITypeCompletions, `{"echo":true}`, false},
		{"completions_logprobs_only", APITypeCompletions, `{"logprobs":5}`, false},
		{"completions_echo_logprobs_zero", APITypeCompletions, `{"echo":true,"logprobs":0}`, true},
		{"completions_echo_logprobs_null", APITypeCompletions, `{"echo":true,"logprobs":null}`, false},
		{"completions_echo_false_logprobs", APITypeCompletions, `{"echo":false,"logprobs":1}`, false},
		{"completions_echo_logprobs_stream", APITypeCompletions, `{"echo":true,"logprobs":1,"stream":true}`, true},
		{"completions_beam_search", APITypeCompletions, `{"use_beam_search":true}`, false},
		{"completions_prompt_logprobs_beam_search", APITypeCompletions, `{"prompt_logprobs":1,"use_beam_search":true}`, false},
		{"chat_plain", APITypeChatCompletions, `{"messages":[]}`, false},
		{"chat_prompt_logprobs_zero_stream", APITypeChatCompletions, `{"prompt_logprobs":0,"stream":true}`, true},
		{"chat_echo", APITypeChatCompletions, `{"echo":true}`, true},
		{"chat_echo_top_logprobs_null", APITypeChatCompletions, `{"echo":true,"top_logprobs":null}`, true},
		{"chat_echo_stream", APITypeChatCompletions, `{"echo":true,"stream":true}`, false},
		{"chat_echo_false", APITypeChatCompletions, `{"echo":false}`, false},
		{"chat_echo_beam_search_false", APITypeChatCompletions, `{"echo":true,"use_beam_search":false}`, true},
		{"chat_beam_search", APITypeChatCompletions, `{"use_beam_search":true}`, false},
		{"chat_prompt_logprobs_beam_search", APITypeChatCompletions, `{"prompt_logprobs":0,"use_beam_search":true}`, false},
		{"chat_prompt_logprobs_beam_search_string", APITypeChatCompletions, `{"prompt_logprobs":0,"use_beam_search":"true"}`, false},
		{"chat_echo_beam_search_number", APITypeChatCompletions, `{"echo":true,"use_beam_search":1}`, false},
		{"chat_echo_beam_search_null", APITypeChatCompletions, `{"echo":true,"use_beam_search":null}`, true},
		{"chat_echo_beam_search_number_zero", APITypeChatCompletions, `{"echo":true,"use_beam_search":0}`, true},
		{"chat_prompt_logprobs_beam_search_string_false", APITypeChatCompletions, `{"prompt_logprobs":0,"use_beam_search":"false"}`, true},
		{"chat_output_logprobs_only", APITypeChatCompletions, `{"logprobs":true,"top_logprobs":5}`, false},
		{"generate_no_sampling_params", APITypeVLLMGenerate, `{"token_ids":[1]}`, false},
		{"generate_top_level_field_ignored", APITypeVLLMGenerate, `{"prompt_logprobs":1,"sampling_params":{}}`, false},
		{"generate_prompt_logprobs_zero", APITypeVLLMGenerate, `{"sampling_params":{"prompt_logprobs":0}}`, true},
		{"generate_prompt_logprob_token_ids", APITypeVLLMGenerate, `{"sampling_params":{"prompt_logprob_token_ids":[[1,2]]}}`, true},
		{"generate_skip_null", APITypeVLLMGenerate, `{"sampling_params":{"prompt_logprobs":1,"skip_reading_prefix_cache":null}}`, true},
		{"generate_skip_true", APITypeVLLMGenerate, `{"sampling_params":{"prompt_logprobs":1,"skip_reading_prefix_cache":true}}`, true},
		{"generate_skip_true_without_logprobs", APITypeVLLMGenerate, `{"sampling_params":{"skip_reading_prefix_cache":true}}`, true},
		{"generate_skip_false", APITypeVLLMGenerate, `{"sampling_params":{"prompt_logprobs":1,"skip_reading_prefix_cache":false}}`, false},
		{"sglang_generate_ignored", APITypeSGLangGenerate, `{"sampling_params":{"prompt_logprobs":1}}`, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var body map[string]any
			decoder := json.NewDecoder(strings.NewReader(tt.body))
			decoder.UseNumber()
			if err := decoder.Decode(&body); err != nil {
				t.Fatal(err)
			}
			if got := SkipsPrefixCache(body, tt.api); got != tt.want {
				t.Errorf("got %v, want %v", got, tt.want)
			}
		})
	}
}

// CapSingleToken removes the scoring fields that disable prefix cache reads.
func TestSkipsPrefixCache_CapSingleToken(t *testing.T) {
	tests := []struct {
		name string
		api  APIType
		body string
	}{
		{"completions_prompt_logprobs", APITypeCompletions, `{"prompt_logprobs":1}`},
		{"completions_echo_logprobs", APITypeCompletions, `{"echo":true,"logprobs":1}`},
		{"chat_echo", APITypeChatCompletions, `{"echo":true}`},
		{"generate_prompt_logprobs", APITypeVLLMGenerate, `{"sampling_params":{"prompt_logprobs":1}}`},
		{"generate_prompt_logprob_token_ids", APITypeVLLMGenerate, `{"sampling_params":{"prompt_logprob_token_ids":[[1]]}}`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var body map[string]any
			if err := json.Unmarshal([]byte(tt.body), &body); err != nil {
				t.Fatal(err)
			}
			if !SkipsPrefixCache(body, tt.api) {
				t.Fatal("client body: got false, want true")
			}
			CapSingleToken(body, tt.api)
			if SkipsPrefixCache(body, tt.api) {
				t.Fatal("capped body: got true, want false")
			}
		})
	}
}

func BenchmarkRejectStatefulResponsesFields(b *testing.B) {
	textChunk := strings.Repeat("Summarize the distributed systems latency budget and tail behavior across replication groups. ", 350)
	imageData := strings.Repeat("A", 1<<20)

	tests := []struct {
		name    string
		raw     string
		wantErr bool
	}{
		{
			name: "string_32kib",
			raw:  `"` + textChunk + `"`,
		},
		{
			name: "array_text_32kib",
			raw:  `[{"role":"system","content":[{"type":"input_text","text":"You are a helpful assistant."}]},{"role":"user","content":[{"type":"input_text","text":"` + textChunk + `"}]}]`,
		},
		{
			name: "array_multimodal_1mib_null_file_id",
			raw:  `[{"role":"user","content":[{"type":"input_text","text":"Describe this image."},{"type":"input_image","image_url":"data:image/png;base64,` + imageData + `","file_id":null}]}]`,
		},
		{
			name:    "array_with_file_id",
			raw:     `[{"role":"user","content":[{"type":"input_text","text":"Read this file."},{"type":"input_file","file_id":"file-123"}]}]`,
			wantErr: true,
		},
	}

	for _, tt := range tests {
		raw := json.RawMessage(tt.raw)
		body := map[string]any{FieldModel: "m", FieldInput: raw}
		b.Run(tt.name, func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(len(raw)))
			for b.Loop() {
				err := RejectStatefulResponsesFields(body)
				if (err != nil) != tt.wantErr {
					b.Fatalf("RejectStatefulResponsesFields() err = %v, wantErr = %v", err, tt.wantErr)
				}
			}
		})
	}
}
