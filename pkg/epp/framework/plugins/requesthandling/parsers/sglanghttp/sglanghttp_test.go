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

package sglanghttp

import (
	"bytes"
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"k8s.io/utils/ptr"
	v1 "sigs.k8s.io/gateway-api-inference-extension/api/v1"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	parserutil "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/util"
)

func TestSGLangHTTPParser_RewritePriority(t *testing.T) {
	t.Run("strips client priority and writes resolved priority", func(t *testing.T) {
		parser := NewSGLangHTTPParser()
		got, mutated, err := parser.RewritePriority(fwkrh.PriorityRewriteContext{}, fwkrequest.PayloadMap{"input_ids": []any{1, 2, 3}, "priority": 100}, 2)
		if err != nil {
			t.Fatalf("RewritePriority() error = %v", err)
		}
		if !mutated {
			t.Errorf("mutated = false, want true")
		}
		if got.(fwkrequest.PayloadMap)["priority"] != 2 {
			t.Errorf("priority = %v, want 2", got.(fwkrequest.PayloadMap)["priority"])
		}
	})
	t.Run("writes priority when none supplied", func(t *testing.T) {
		parser := NewSGLangHTTPParser()
		got, mutated, err := parser.RewritePriority(fwkrh.PriorityRewriteContext{}, fwkrequest.PayloadMap{"input_ids": []any{1, 2, 3}}, 2)
		if err != nil {
			t.Fatalf("RewritePriority() error = %v", err)
		}
		if !mutated {
			t.Errorf("mutated = false, want true")
		}
		if got.(fwkrequest.PayloadMap)["priority"] != 2 {
			t.Errorf("priority = %v, want 2", got.(fwkrequest.PayloadMap)["priority"])
		}
	})
}

// A body rewritten for priority must reach SGLang with its other fields as the
// client sent them, including integers a float64 cannot represent.
func TestSGLangHTTPParser_RewritePriority_ForwardsParsedBodyIntact(t *testing.T) {
	parser := NewSGLangHTTPParser()
	body := []byte(`{"input_ids":[1,2,3],"sampling_params":{"max_new_tokens":16,"seed":9007199254740993,"temperature":0.8}}`)
	want := `{"input_ids":[1,2,3],"priority":2,"sampling_params":{"max_new_tokens":16,"seed":9007199254740993,"temperature":0.8}}`

	parsed, err := parser.ParseRequest(context.Background(), body, map[string]string{":path": "/generate"})
	if err != nil {
		t.Fatalf("ParseRequest() error = %v", err)
	}
	payload, ok := parsed.Body.Payload.(fwkrequest.PayloadMap)
	if !ok {
		t.Fatalf("Payload type = %T, want a PayloadMap", parsed.Body.Payload)
	}
	if _, raw := payload["input_ids"].(json.RawMessage); !raw {
		t.Errorf("input_ids type = %T, want json.RawMessage", payload["input_ids"])
	}
	rewritten, mutated, err := parser.RewritePriority(fwkrh.PriorityRewriteContext{}, payload, 2)
	if err != nil {
		t.Fatalf("RewritePriority() error = %v", err)
	}
	if !mutated {
		t.Fatalf("mutated = false, want true")
	}
	got, err := rewritten.Marshal()
	if err != nil {
		t.Fatalf("Marshal() error = %v", err)
	}
	if string(got) != want {
		t.Errorf("forwarded body mismatch:\n got: %s\nwant: %s", got, want)
	}
}

func TestSGLangHTTPParser_RewriteModelName(t *testing.T) {
	parser := NewSGLangHTTPParser()
	payload := fwkrequest.PayloadMap{"model": "client-model", "input_ids": []any{1, 2, 3}}

	got, err := parser.RewriteModelName(payload, "backend-model")
	if err != nil {
		t.Fatalf("RewriteModelName() error = %v", err)
	}
	m, ok := got.(fwkrequest.PayloadMap)
	if !ok {
		t.Fatalf("RewriteModelName() payload = %T, want PayloadMap", got)
	}
	if m["model"] != "backend-model" {
		t.Errorf("model = %v, want backend-model", m["model"])
	}
}

// A body rewritten for the resolved model must reach SGLang with its other
// fields as the client sent them, including integers a float64 cannot represent.
func TestSGLangHTTPParser_RewriteModelName_ForwardsParsedBodyIntact(t *testing.T) {
	parser := NewSGLangHTTPParser()
	body := []byte(`{"model":"client-model","input_ids":[1,2,3],"sampling_params":{"max_new_tokens":16,"seed":9007199254740993}}`)
	want := `{"input_ids":[1,2,3],"model":"backend-model","sampling_params":{"max_new_tokens":16,"seed":9007199254740993}}`

	parsed, err := parser.ParseRequest(context.Background(), body, map[string]string{":path": "/generate"})
	if err != nil {
		t.Fatalf("ParseRequest() error = %v", err)
	}
	if parsed.Body.Model != "client-model" {
		t.Fatalf("parsed model = %q, want client-model", parsed.Body.Model)
	}
	payload, ok := parsed.Body.Payload.(fwkrequest.PayloadMap)
	if !ok {
		t.Fatalf("Payload type = %T, want a PayloadMap", parsed.Body.Payload)
	}
	rewritten, err := parser.RewriteModelName(payload, "backend-model")
	if err != nil {
		t.Fatalf("RewriteModelName() error = %v", err)
	}
	got, err := rewritten.Marshal()
	if err != nil {
		t.Fatalf("Marshal() error = %v", err)
	}
	if string(got) != want {
		t.Errorf("forwarded body mismatch:\n got: %s\nwant: %s", got, want)
	}
}

// Fields the parser does not read are SGLang's to validate, so a number that
// does not fit a float64 is passed through instead of failing the request.
func TestSGLangHTTPParser_ParseRequest_LeavesUnreadNumbersToSGLang(t *testing.T) {
	parser := NewSGLangHTTPParser()
	body := []byte(`{"input_ids":[1,2,3],"sampling_params":{"temperature":1e400}}`)

	if _, err := parser.ParseRequest(context.Background(), body, map[string]string{":path": "/generate"}); err != nil {
		t.Fatalf("ParseRequest() error = %v, want nil", err)
	}
}

var benchmarkSGLangParseResult *fwkrh.ParseResult

func makeSGLangTokenArrayBody(tokenCount int) []byte {
	tokens := strings.Repeat("12345,", tokenCount-1) + "12345"
	return []byte(`{"input_ids":[` + tokens + `],"sampling_params":{"max_new_tokens":1}}`)
}

func BenchmarkSGLangHTTPParser_ParseRequest(b *testing.B) {
	parser := NewSGLangHTTPParser()
	headers := map[string]string{":path": "/generate"}
	for _, tc := range []struct {
		name  string
		count int
	}{
		{"4K", 4 * 1024},
		{"32K", 32 * 1024},
		{"256K", 256 * 1024},
		{"1M", 1_000_000},
	} {
		body := makeSGLangTokenArrayBody(tc.count)
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(len(body)))
			for b.Loop() {
				result, err := parser.ParseRequest(context.Background(), body, headers)
				if err != nil {
					b.Fatal(err)
				}
				benchmarkSGLangParseResult = result
			}
		})
	}
}

func BenchmarkSGLangHTTPParser_ParseRequestFallback1M(b *testing.B) {
	parser := NewSGLangHTTPParser()
	headers := map[string]string{":path": "/generate"}
	tokens := strings.Repeat("12345,", 1_000_000-1) + "12345.0"
	body := []byte(`{"input_ids":[` + tokens + `],"sampling_params":{"max_new_tokens":1}}`)
	b.ReportAllocs()
	b.SetBytes(int64(len(body)))
	for b.Loop() {
		_, _ = parser.ParseRequest(context.Background(), body, headers)
	}
}

func TestNewSGLangHTTPParser(t *testing.T) {
	parser := NewSGLangHTTPParser()
	want := fwkplugin.TypedName{Type: SGLangHTTPParserType, Name: SGLangHTTPParserType}
	if parser.TypedName() != want {
		t.Errorf("TypedName() = %v, want %v", parser.TypedName(), want)
	}
}

func TestSGLangHTTPParser_ParseRequest(t *testing.T) {
	parser := NewSGLangHTTPParser()

	tests := []struct {
		name    string
		headers map[string]string
		body    map[string]any
		want    *fwkrequest.InferenceRequestBody
		wantErr bool
	}{
		{
			name:    "basic input_ids",
			headers: map[string]string{":path": "/generate"},
			body:    map[string]any{"input_ids": []any{1, 2, 3}},
			want: &fwkrequest.InferenceRequestBody{
				Generate: &fwkrequest.GenerateRequest{TokenIDs: []uint32{1, 2, 3}},
			},
		},
		{
			name:    "model name is read",
			headers: map[string]string{":path": "/generate"},
			body:    map[string]any{"model": "llama-3-8b", "input_ids": []any{1, 2, 3}},
			want: &fwkrequest.InferenceRequestBody{
				Generate: &fwkrequest.GenerateRequest{TokenIDs: []uint32{1, 2, 3}},
				Model:    "llama-3-8b",
			},
		},
		{
			name:    "basic text prompt",
			headers: map[string]string{":path": "/generate"},
			body:    map[string]any{"text": "hello world"},
			want: &fwkrequest.InferenceRequestBody{
				Generate: &fwkrequest.GenerateRequest{Text: "hello world"},
			},
		},
		{
			name:    "text prompt with cache_salt mapped to CacheSalt",
			headers: map[string]string{":path": "/generate"},
			body:    map[string]any{"text": "hello world", "cache_salt": "salt-abc"},
			want: &fwkrequest.InferenceRequestBody{
				Generate: &fwkrequest.GenerateRequest{Text: "hello world", CacheSalt: "salt-abc"},
			},
		},
		{
			name:    "cache_salt mapped to CacheSalt",
			headers: map[string]string{":path": "/generate"},
			body:    map[string]any{"input_ids": []any{10, 20}, "cache_salt": "salt-abc"},
			want: &fwkrequest.InferenceRequestBody{
				Generate: &fwkrequest.GenerateRequest{TokenIDs: []uint32{10, 20}, CacheSalt: "salt-abc"},
			},
		},
		{
			// SGLang does not publish extra_key in KV events, so it must never equal a published salt.
			name:    "extra_key is kept as a separate namespace",
			headers: map[string]string{":path": "/generate"},
			body:    map[string]any{"input_ids": []any{10, 20}, "extra_key": "salt-abc"},
			want: &fwkrequest.InferenceRequestBody{
				Generate: &fwkrequest.GenerateRequest{TokenIDs: []uint32{10, 20}, CacheSalt: `["salt-abc",""]`},
			},
		},
		{
			name:    "extra_key and cache_salt are combined",
			headers: map[string]string{":path": "/generate"},
			body:    map[string]any{"input_ids": []any{10, 20}, "extra_key": "tenant-a", "cache_salt": "salt-abc"},
			want: &fwkrequest.InferenceRequestBody{
				Generate: &fwkrequest.GenerateRequest{TokenIDs: []uint32{10, 20}, CacheSalt: `["tenant-a","salt-abc"]`},
			},
		},
		{
			name:    "empty extra_key is not a salt",
			headers: map[string]string{":path": "/generate"},
			body:    map[string]any{"input_ids": []any{1, 2, 11}, "extra_key": ""},
			want: &fwkrequest.InferenceRequestBody{
				Generate: &fwkrequest.GenerateRequest{TokenIDs: []uint32{1, 2, 11}},
			},
		},
		{
			name:    "sampling_params max_new_tokens",
			headers: map[string]string{":path": "/generate"},
			body: map[string]any{
				"input_ids":       []any{1, 2, 3},
				"sampling_params": map[string]any{"max_new_tokens": 256},
			},
			want: &fwkrequest.InferenceRequestBody{
				Generate:        &fwkrequest.GenerateRequest{TokenIDs: []uint32{1, 2, 3}},
				MaxOutputTokens: ptr.To(int64(256)),
			},
		},
		{
			name:    "stream flag",
			headers: map[string]string{":path": "/generate"},
			body:    map[string]any{"input_ids": []any{1, 2, 3}, "stream": true},
			want: &fwkrequest.InferenceRequestBody{
				Generate: &fwkrequest.GenerateRequest{TokenIDs: []uint32{1, 2, 3}},
				Stream:   true,
			},
		},
		{
			name:    "unrelated fields are left for SGLang to validate",
			headers: map[string]string{":path": "/generate"},
			body: map[string]any{
				"text":      "ignored by the parser",
				"input_ids": []int{7, 8},
			},
			want: &fwkrequest.InferenceRequestBody{
				Generate: &fwkrequest.GenerateRequest{TokenIDs: []uint32{7, 8}},
			},
		},
		{
			name:    "missing input_ids",
			headers: map[string]string{":path": "/generate"},
			body:    map[string]any{"sampling_params": map[string]any{"temperature": 0.8}},
			wantErr: true,
		},
		{
			name:    "empty input_ids",
			headers: map[string]string{":path": "/generate"},
			body:    map[string]any{"input_ids": []any{}},
			wantErr: true,
		},
		{
			name:    "prefixed generate path",
			headers: map[string]string{":path": "/proxy/v1/generate"},
			body:    map[string]any{"input_ids": []any{1, 2, 3}},
			want: &fwkrequest.InferenceRequestBody{
				Generate: &fwkrequest.GenerateRequest{TokenIDs: []uint32{1, 2, 3}},
			},
		},
		{
			name:    "prefixed generate path with trailing slash",
			headers: map[string]string{":path": "/proxy/generate/"},
			body:    map[string]any{"input_ids": []any{1, 2, 3}},
			want: &fwkrequest.InferenceRequestBody{
				Generate: &fwkrequest.GenerateRequest{TokenIDs: []uint32{1, 2, 3}},
			},
		},
		{
			name:    "unsupported path",
			headers: map[string]string{":path": "/v1/completions"},
			body:    map[string]any{"input_ids": []any{1, 2, 3}},
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			bodyBytes, err := json.Marshal(tt.body)
			if err != nil {
				t.Fatalf("marshal body: %v", err)
			}
			got, err := parser.ParseRequest(context.Background(), bodyBytes, tt.headers)
			if (err != nil) != tt.wantErr {
				t.Fatalf("ParseRequest() error = %v, wantErr %v", err, tt.wantErr)
			}
			if tt.wantErr {
				return
			}
			wantMap, err := parserutil.UnmarshalEnvelope(bodyBytes, generateEnvelopeRawFields...)
			if err != nil {
				t.Fatalf("unmarshal body: %v", err)
			}
			tt.want.Payload = fwkrequest.PayloadMap(wantMap)
			tt.want.RawBody = bodyBytes
			if !got.JSONValidated {
				t.Errorf("JSONValidated = false, want true")
			}
			if got.SkipResponseProcessing {
				t.Errorf("SkipResponseProcessing = true, want false")
			}
			if diff := cmp.Diff(tt.want, got.Body); diff != "" {
				t.Errorf("Body mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestSGLangHTTPParser_EnvelopeSharesMediaInput(t *testing.T) {
	parser := NewSGLangHTTPParser()
	img := strings.Repeat("A", 256*1024)
	body := []byte(`{"model":"qwen-vl","input_ids":[1,2,3],"text":"prompt","image_data":["` + img + `"],"video_data":"v.mp4","audio_data":"a.wav","sampling_params":{"max_new_tokens":8}}`)

	parsed, err := parser.ParseRequest(context.Background(), body, map[string]string{":path": "/generate"})
	if err != nil {
		t.Fatalf("ParseRequest() error = %v", err)
	}
	payload, ok := parsed.Body.Payload.(fwkrequest.PayloadMap)
	if !ok {
		t.Fatalf("Payload type = %T, want PayloadMap", parsed.Body.Payload)
	}
	for _, key := range append(append([]string{}, generateEnvelopeRawFields...), "sampling_params") {
		raw, ok := payload[key].(json.RawMessage)
		if !ok {
			t.Fatalf("%s type = %T, want json.RawMessage", key, payload[key])
		}
		start := bytes.Index(body, raw)
		if start < 0 || &raw[0] != &body[start] {
			t.Errorf("%s is a copy, want a slice of the input buffer", key)
		}
		if cap(raw) != len(raw) {
			t.Errorf("%s capacity = %d, want %d", key, cap(raw), len(raw))
		}
	}
	if !bytes.Equal(parsed.Body.RawBody, body) {
		t.Errorf("RawBody mismatch")
	}
}

func TestSGLangHTTPParser_ParseRequest_ErrorPaths(t *testing.T) {
	parser := NewSGLangHTTPParser()
	headers := map[string]string{":path": "/generate"}

	tests := []struct {
		name        string
		body        string
		errContains string
	}{
		{
			name:        "negative token id",
			body:        `{"input_ids":[1,2,-1]}`,
			errContains: "input_ids must be an array of uint32 integers",
		},
		{
			name:        "fractional token id",
			body:        `{"input_ids":[1,2.5]}`,
			errContains: "input_ids must be an array of uint32 integers",
		},
		{
			name:        "overflowing token id",
			body:        `{"input_ids":[4294967296]}`,
			errContains: "input_ids must be an array of uint32 integers",
		},
		{
			name:        "a non string cache_salt",
			body:        `{"input_ids":[1,2,5],"cache_salt":7}`,
			errContains: "cache_salt must be a string",
		},
		{
			name:        "array_cache_salt",
			body:        `{"input_ids":[1,2,5],"cache_salt":["a"]}`,
			errContains: "cache_salt must be a string",
		},
		{
			name:        "non_string_extra_key",
			body:        `{"input_ids":[1,2,5],"extra_key":7}`,
			errContains: "extra_key must be a string",
		},
		{
			name:        "non_bool_stream",
			body:        `{"input_ids":[1,2,5],"stream":"yes"}`,
			errContains: "stream must be a boolean",
		},
		{
			name:        "empty input_ids",
			body:        `{"input_ids":[]}`,
			errContains: "input_ids cannot be empty",
		},
		{
			name:        "input embeds without input ids",
			body:        `{"input_embeds":[[0.1,0.2]]}`,
			errContains: "input_ids or text must be provided",
		},
		{
			name:        "empty text without input ids",
			body:        `{"text":""}`,
			errContains: "text cannot be empty",
		},
		{
			name:        "non-string text without input ids",
			body:        `{"text":123}`,
			errContains: "text must be a string",
		},
		{
			name:        "batched input_ids are rejected",
			body:        `{"input_ids":[[1,2],[3,4]]}`,
			errContains: "input_ids must be an array of uint32 integers",
		},
		{
			name:        "unsupported path",
			body:        `{"input_ids":[1]}`,
			errContains: "unsupported path",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			hdrs := headers
			if tt.name == "unsupported path" {
				hdrs = map[string]string{":path": "/v1/completions"}
			}
			_, err := parser.ParseRequest(context.Background(), []byte(tt.body), hdrs)
			if err == nil {
				t.Fatalf("ParseRequest() error = nil, want error containing %q", tt.errContains)
			}
			if !strings.Contains(err.Error(), tt.errContains) {
				t.Errorf("ParseRequest() error = %q, want substring %q", err.Error(), tt.errContains)
			}
		})
	}
}

func TestSGLangHTTPParser_ParseResponse(t *testing.T) {
	parser := NewSGLangHTTPParser()

	tests := []struct {
		name               string
		body               string
		headers            map[string]string
		want               *fwkrequest.Usage
		wantStreamedEvents int
		wantErr            bool
	}{
		{
			name: "non-streaming response",
			body: `{"text":"hello","meta_info":{"prompt_tokens":10,"completion_tokens":5}}`,
			want: &fwkrequest.Usage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15},
		},
		{
			name: "non-streaming with additional meta_info fields",
			body: `{"text":"hi","output_ids":[1,2],"meta_info":{"id":"req-1","prompt_tokens":8,"completion_tokens":3,"cached_tokens":2}}`,
			want: &fwkrequest.Usage{
				PromptTokens:     8,
				CompletionTokens: 3,
				TotalTokens:      11,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{
					CachedTokens: 2,
				},
			},
		},
		{
			name: "non-streaming parallel sampling response",
			body: `[{"text":"a","meta_info":{"prompt_tokens":8,"completion_tokens":3,"cached_tokens":2}},` +
				`{"text":"b","meta_info":{"prompt_tokens":8,"completion_tokens":4,"cached_tokens":8}}]`,
			want: &fwkrequest.Usage{
				PromptTokens:     8,
				CompletionTokens: 7,
				TotalTokens:      15,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{
					CachedTokens: 2,
				},
			},
		},
		{
			name:    "streaming — only final chunk (finish_reason set) is used",
			headers: map[string]string{"Content-Type": "text/event-stream"},
			body: "data: {\"text\":\"he\",\"meta_info\":{\"prompt_tokens\":10,\"completion_tokens\":2}}\n\n" +
				"data: {\"text\":\"hello\",\"meta_info\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"finish_reason\":{\"type\":\"stop\"}}}\n\n" +
				"data: [DONE]\n\n",
			want:               &fwkrequest.Usage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15},
			wantStreamedEvents: 2,
		},
		{
			name:               "streaming — intermediate chunk without finish_reason returns nil",
			headers:            map[string]string{"Content-Type": "text/event-stream"},
			body:               "data: {\"text\":\"he\",\"meta_info\":{\"prompt_tokens\":10,\"completion_tokens\":2}}\n\n",
			want:               nil,
			wantStreamedEvents: 1,
		},
		{
			name:    "streaming detected from content type",
			headers: map[string]string{"Content-Type": "text/event-stream; charset=utf-8"},
			body: "event: generation\n" +
				"data: {\"text\":\"hello\",\"meta_info\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"finish_reason\":{\"type\":\"stop\"}}}\n\n",
			want:               &fwkrequest.Usage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15},
			wantStreamedEvents: 1,
		},
		{
			name:               "streaming — [DONE] only",
			headers:            map[string]string{"Content-Type": "text/event-stream"},
			body:               "data: [DONE]\n\n",
			want:               nil,
			wantStreamedEvents: 0,
		},
		{
			name:    "streaming_crlf_line_endings",
			headers: map[string]string{"Content-Type": "text/event-stream"},
			body: "data: {\"text\":\"a\",\"meta_info\":{\"prompt_tokens\":10,\"completion_tokens\":1}}\r\n\r\n" +
				"data: {\"text\":\"ab\",\"meta_info\":{\"prompt_tokens\":10,\"completion_tokens\":2,\"finish_reason\":{\"type\":\"stop\"}}}\r\n\r\n" +
				"data: [DONE]\r\n\r\n",
			want:               &fwkrequest.Usage{PromptTokens: 10, CompletionTokens: 2, TotalTokens: 12},
			wantStreamedEvents: 2,
		},
		{
			name:    "streaming_counts_events_after_terminal_event",
			headers: map[string]string{"Content-Type": "text/event-stream"},
			body: "data: {\"text\":\"a\",\"meta_info\":{\"prompt_tokens\":10,\"completion_tokens\":3,\"finish_reason\":{\"type\":\"stop\"}}}\n\n" +
				"data: {\"text\":\"\"}\n\n" +
				"data: [DONE]\n\n",
			want:               &fwkrequest.Usage{PromptTokens: 10, CompletionTokens: 3, TotalTokens: 13},
			wantStreamedEvents: 2,
		},
		{
			name: "empty body",
			body: "",
			want: nil,
		},
		{
			name: "explicit zero usage is preserved",
			body: `{"text":"","meta_info":{"prompt_tokens":0,"completion_tokens":0}}`,
			want: &fwkrequest.Usage{},
		},
		{
			name:    "Invalid JSON returns error",
			body:    `{"meta_info":`,
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parser.ParseResponse(context.Background(), []byte(tt.body), tt.headers, true)
			if (err != nil) != tt.wantErr {
				t.Fatalf("ParseResponse() error = %v, wantErr %v", err, tt.wantErr)
			}
			if tt.wantErr {
				return
			}
			var gotUsage *fwkrequest.Usage
			var gotEvents int
			if got != nil {
				gotUsage = got.Usage
				gotEvents = got.StreamedEvents
			}
			if diff := cmp.Diff(tt.want, gotUsage); diff != "" {
				t.Errorf("Usage mismatch (-want +got):\n%s", diff)
			}
			if gotEvents != tt.wantStreamedEvents {
				t.Errorf("StreamedEvents = %d, want %d", gotEvents, tt.wantStreamedEvents)
			}
		})
	}
}

func TestSGLangHTTPParser_RejectsPathWithoutSegmentBoundary(t *testing.T) {
	parser := NewSGLangHTTPParser()
	for _, path := range []string{"/regenerate", "/health_generate", "/vertex_generate"} {
		t.Run(path, func(t *testing.T) {
			_, err := parser.ParseRequest(
				context.Background(),
				[]byte(`{"input_ids":[1]}`),
				map[string]string{":path": path},
			)
			if err == nil {
				t.Fatal("ParseRequest() error = nil, want unsupported path")
			}
		})
	}
}

func TestSGLangHTTPParser_Claims(t *testing.T) {
	parser := NewSGLangHTTPParser()
	got := parser.Claims()
	want := fwkrh.Claims{
		Paths:     []string{generatePathSuffix},
		Protocols: []v1.AppProtocol{v1.AppProtocolH2C, v1.AppProtocolHTTP},
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Claims() mismatch (-want +got):\n%s", diff)
	}
}
