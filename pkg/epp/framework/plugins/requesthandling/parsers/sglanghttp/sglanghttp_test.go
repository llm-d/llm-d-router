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
	"github.com/vmihailenco/msgpack/v5"
	"k8s.io/utils/ptr"
	v1 "sigs.k8s.io/gateway-api-inference-extension/api/v1"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	parserutil "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/util"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/tokenization"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
	"github.com/llm-d/llm-d-router/pkg/kvevents/engineadapter"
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

// input_ids is forwarded to SGLang exactly as the client wrote it, so a decimal
// form has to be refused here rather than forwarded: the []uint32 fallback
// rejects every one of them, and a fast path that read "1.0" would let through a
// value SGLang may not accept while still refusing "1e0".
func TestSGLangHTTPParser_ParseRequest_RejectsDecimalInputIDs(t *testing.T) {
	parser := NewSGLangHTTPParser()
	for _, tokens := range []string{"1.0", "1e0", "1.0,1e0", "1.5"} {
		body := []byte(`{"input_ids":[` + tokens + `],"sampling_params":{"max_new_tokens":1}}`)
		if _, err := parser.ParseRequest(context.Background(), body, map[string]string{":path": "/generate"}); err == nil {
			t.Errorf("input_ids [%s]: ParseRequest() error = nil, want a refusal", tokens)
		}
	}

	body := []byte(`{"input_ids":[1,2,3],"sampling_params":{"max_new_tokens":1}}`)
	if _, err := parser.ParseRequest(context.Background(), body, map[string]string{":path": "/generate"}); err != nil {
		t.Errorf("canonical input_ids: ParseRequest() error = %v, want nil", err)
	}
}

func TestSGLangHTTPParser_ParseRequest_InputIDForms(t *testing.T) {
	parser := NewSGLangHTTPParser()
	for name, tt := range map[string]struct {
		body string
		want []uint32
	}{
		"whitespace":                {body: ` { "input_ids" : [ 1 , 2 ] } `, want: []uint32{1, 2}},
		"escaped_key":               {body: `{"input_\u0069ds":[1]}`, want: []uint32{1}},
		"after_text":                {body: `{"text":"a","input_ids":[1]}`, want: []uint32{1}},
		"null_element":              {body: `{"input_ids":[1,null]}`, want: []uint32{1, 0}},
		"null_element_repeated_key": {body: `{"input_ids":[1],"input_ids":[2,null]}`, want: []uint32{2, 0}},
		"repeated_key":              {body: `{"input_ids":[1],"input_ids":[2]}`, want: []uint32{2}},
		"repeated_key_ends_a_batch": {body: `{"input_ids":[1],"input_ids":[[2],[3]]}`},
		"repeated_key_ends_as_null": {body: `{"input_ids":[1],"input_ids":null,"text":"a"}`},
	} {
		t.Run(name, func(t *testing.T) {
			got, err := parser.ParseRequest(t.Context(), []byte(tt.body), map[string]string{":path": "/generate"})
			if err != nil {
				t.Fatalf("ParseRequest() error = %v", err)
			}
			if diff := cmp.Diff(tt.want, got.Body.Generate.TokenIDs); diff != "" {
				t.Errorf("TokenIDs mismatch (-want +got):\n%s", diff)
			}
		})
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
	body := []byte(`{"model":"qwen-vl","input_ids":[1,2,3],"text":"prompt","image_data":["` + img + `"],"video_data":"v.mp4","audio_data":"a.wav","mm_hashes":["h1"],"mm_routing_labels":["img-1","vid-1","aud-1"],"mm_placeholders":[{"offset":0,"length":1},{"offset":1,"length":1},{"offset":2,"length":1}],"sampling_params":{"max_new_tokens":8}}`)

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
			name:        "array_extra_key",
			body:        `{"input_ids":[1,2,5],"extra_key":["a"]}`,
			errContains: "extra_key must be a string",
		},
		{
			name:        "non_bool_stream",
			body:        `{"input_ids":[1,2,5],"stream":"yes"}`,
			errContains: "stream must be a boolean",
		},
		{
			name:        "batched_non_bool_stream",
			body:        `{"text":["one","two"],"stream":["yes"]}`,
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
			name:        "mixed_batched_input_ids",
			body:        `{"input_ids":[[1,2],3]}`,
			errContains: "batched input_ids must be non-empty arrays of uint32 integers",
		},
		{
			name:        "null_batched_token_id",
			body:        `{"input_ids":[[1,null],[2]]}`,
			errContains: "batched input_ids must be non-empty arrays of uint32 integers",
		},
		{
			name:        "overflowing_batched_token_id",
			body:        `{"input_ids":[[1],[4294967296]]}`,
			errContains: "batched input_ids must be non-empty arrays of uint32 integers",
		},
		{
			name:        "negative_batched_token_id",
			body:        `{"input_ids":[[1],[-1]]}`,
			errContains: "batched input_ids must be non-empty arrays of uint32 integers",
		},
		{
			name:        "fractional_batched_token_id",
			body:        `{"input_ids":[[1.0]]}`,
			errContains: "batched input_ids must be non-empty arrays of uint32 integers",
		},
		{
			name:        "string_batched_token_id",
			body:        `{"input_ids":[["1"]]}`,
			errContains: "batched input_ids must be non-empty arrays of uint32 integers",
		},
		{
			name:        "empty_batched_prompt",
			body:        `{"input_ids":[[1],[]]}`,
			errContains: "batched input_ids must be non-empty arrays of uint32 integers",
		},
		{
			name:        "nested_batched_prompt",
			body:        `{"input_ids":[[[1]]]}`,
			errContains: "batched input_ids must be non-empty arrays of uint32 integers",
		},
		{
			name:        "empty_text_batch",
			body:        `{"text":[]}`,
			errContains: "batched text must be an array of non-empty strings",
		},
		{
			name:        "mixed_text_batch",
			body:        `{"text":["one",1]}`,
			errContains: "batched text must be an array of non-empty strings",
		},
		{
			name:        "null_text_batch",
			body:        `{"text":["one",null]}`,
			errContains: "batched text must be an array of non-empty strings",
		},
		{
			name:        "empty_string_text_batch",
			body:        `{"text":["one",""]}`,
			errContains: "batched text must be an array of non-empty strings",
		},
		{
			name:        "nested_text_batch",
			body:        `{"text":[["one"]]}`,
			errContains: "batched text must be an array of non-empty strings",
		},
		{
			name:        "token_array_then_nested_array",
			body:        `{"input_ids":[1,[2]]}`,
			errContains: "input_ids must be an array of uint32 integers",
		},
		{
			name:        "batched_image_data",
			body:        `{"input_ids":[1,2],"image_data":[["a.png"]]}`,
			errContains: "batched image_data is not supported",
		},
		{
			name:        "batched_image_data_after_null",
			body:        `{"input_ids":[1,2],"image_data":[null,["a.png"]]}`,
			errContains: "batched image_data is not supported",
		},
		{
			name:        "batched_video_data",
			body:        `{"input_ids":[1,2],"video_data":[["v.mp4"]]}`,
			errContains: "batched video_data is not supported",
		},
		{
			name:        "batched_audio_data",
			body:        `{"input_ids":[1,2],"audio_data":[["a.wav"]]}`,
			errContains: "batched audio_data is not supported",
		},
		{
			name:        "batched_mm_hashes",
			body:        `{"input_ids":[1,2],"mm_hashes":[["h1"]]}`,
			errContains: "batched mm_hashes is not supported",
		},
		{
			name:        "batched_mm_routing_labels",
			body:        `{"input_ids":[1,2],"image_data":"a.png","mm_routing_labels":[["lbl-1"]]}`,
			errContains: "batched mm_routing_labels is not supported",
		},
		{
			name:        "non_array_mm_routing_labels",
			body:        `{"input_ids":[1,2],"image_data":"a.png","mm_routing_labels":"lbl-1"}`,
			errContains: "mm_routing_labels must be an array of strings",
		},
		{
			name:        "non_array_mm_hashes",
			body:        `{"input_ids":[1,2],"mm_hashes":123}`,
			errContains: "mm_hashes must be an array of strings",
		},
		{
			name:        "null_element_in_mm_routing_labels",
			body:        `{"input_ids":[1,2],"image_data":"a.png","mm_routing_labels":[null]}`,
			errContains: "mm_routing_labels must be an array of strings",
		},
		{
			name:        "null_element_in_mm_hashes",
			body:        `{"input_ids":[1,2],"image_data":"a.png","mm_hashes":[null]}`,
			errContains: "mm_hashes must be an array of strings",
		},
		{
			name:        "mismatched_mm_routing_labels_count",
			body:        `{"input_ids":[1,2],"image_data":"a.png","mm_routing_labels":["img-1","img-2"]}`,
			errContains: "mm_routing_labels length (2) does not match media input count (1)",
		},
		{
			name:        "mm_routing_labels_without_media",
			body:        `{"input_ids":[1,2],"mm_routing_labels":["img-1"]}`,
			errContains: "mm_routing_labels length (1) does not match media input count (0)",
		},
		{
			name:        "non_array_or_object_mm_placeholders",
			body:        `{"input_ids":[1,2],"mm_placeholders":"bad"}`,
			errContains: "mm_placeholders must be an array or object",
		},
		{
			name:        "negative_offset_mm_placeholders",
			body:        `{"input_ids":[1,2],"mm_placeholders":[{"offset":-1,"length":2}]}`,
			errContains: "non-negative offset and positive length",
		},
		{
			name:        "zero_length_mm_placeholders",
			body:        `{"input_ids":[1,2],"mm_placeholders":[{"offset":0,"length":0}]}`,
			errContains: "non-negative offset and positive length",
		},
		{
			name:        "missing_length_mm_placeholders",
			body:        `{"input_ids":[1,2],"mm_placeholders":[{"offset":0}]}`,
			errContains: "non-negative offset and positive length",
		},
		{
			name:        "null_entry_mm_placeholders",
			body:        `{"input_ids":[1,2],"mm_placeholders":[null]}`,
			errContains: "non-negative offset and positive length",
		},
		{
			name:        "overflow_mm_placeholders",
			body:        `{"input_ids":[1,2],"mm_placeholders":[{"offset":9223372036854775807,"length":1}]}`,
			errContains: "non-negative offset and positive length",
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

func TestSGLangHTTPParser_ParseRequest_BatchedPrompts(t *testing.T) {
	parser := NewSGLangHTTPParser()
	headers := map[string]string{":path": "/generate"}

	for _, tt := range []struct {
		name       string
		body       string
		wantModel  string
		wantStream bool
	}{
		{name: "batched_text", body: `{"text":["one","two"],"stream":true}`, wantStream: true},
		{name: "batched_input_ids", body: `{"input_ids":[ [1,2], [3, 4294967295] ]}`},
		{name: "one_nested_prompt", body: `{"input_ids":[[1,2]]}`},
		{name: "per_prompt_sampling_params", body: `{"text":["one","two"],"sampling_params":[{"max_new_tokens":1},{"max_new_tokens":2}]}`},
		{name: "batched_input_ids_with_text", body: `{"input_ids":[[1],[2]],"text":"one"}`},
		{name: "model_is_read", body: `{"model":"llama-3-8b","text":["one","two"]}`, wantModel: "llama-3-8b"},
		{name: "per_prompt_cache_salt", body: `{"text":["one","two"],"cache_salt":["a","b"]}`},
		{name: "per_prompt_extra_key", body: `{"input_ids":[[1],[2]],"extra_key":["a","b"]}`},
	} {
		t.Run(tt.name, func(t *testing.T) {
			body := []byte(tt.body)
			got, err := parser.ParseRequest(context.Background(), body, headers)
			if err != nil {
				t.Fatalf("ParseRequest() error = %v", err)
			}
			wantMap, err := parserutil.UnmarshalEnvelope(body, generateEnvelopeRawFields...)
			if err != nil {
				t.Fatalf("unmarshal body: %v", err)
			}
			want := &fwkrh.ParseResult{
				Body: &fwkrequest.InferenceRequestBody{
					Generate: &fwkrequest.GenerateRequest{},
					Payload:  fwkrequest.PayloadMap(wantMap),
					RawBody:  body,
					Model:    tt.wantModel,
					Stream:   tt.wantStream,
				},
				JSONValidated:  true,
				OpaqueResponse: true,
			}
			if diff := cmp.Diff(want, got); diff != "" {
				t.Errorf("ParseRequest() mismatch (-want +got):\n%s", diff)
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
			name:               "streaming_null_finish_reason",
			headers:            map[string]string{"Content-Type": "text/event-stream"},
			body:               "data: {\"text\":\"he\",\"meta_info\":{\"prompt_tokens\":10,\"completion_tokens\":2,\"finish_reason\":null}}\n\n",
			want:               nil,
			wantStreamedEvents: 1,
		},
		{
			name:               "streaming_spaced_null_finish_reason",
			headers:            map[string]string{"Content-Type": "text/event-stream"},
			body:               "data: {\"text\":\"he\",\"meta_info\":{\"prompt_tokens\":10,\"completion_tokens\":2,\"finish_reason\" :\t null}}\n\n",
			want:               nil,
			wantStreamedEvents: 1,
		},
		{
			name:               "streaming_string_finish_reason",
			headers:            map[string]string{"Content-Type": "text/event-stream"},
			body:               "data: {\"text\":\"hello\",\"meta_info\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"finish_reason\":\"stop\"}}\n\n",
			want:               &fwkrequest.Usage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15},
			wantStreamedEvents: 1,
		},
		{
			name:               "streaming_spaced_object_finish_reason",
			headers:            map[string]string{"Content-Type": "text/event-stream"},
			body:               "data: {\"text\":\"hello\",\"meta_info\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"finish_reason\" : \t {\"type\":\"stop\"}}}\n\n",
			want:               &fwkrequest.Usage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15},
			wantStreamedEvents: 1,
		},
		{
			name:               "streaming_string_null_finish_reason",
			headers:            map[string]string{"Content-Type": "text/event-stream"},
			body:               "data: {\"text\":\"hello\",\"meta_info\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"finish_reason\":\"null\"}}\n\n",
			want:               &fwkrequest.Usage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15},
			wantStreamedEvents: 1,
		},
		{
			name:               "streaming_escaped_finish_reason_in_text_non_terminal",
			headers:            map[string]string{"Content-Type": "text/event-stream"},
			body:               "data: {\"text\":\"\\\"finish_reason\\\":{\\\"type\\\":\\\"stop\\\"}\",\"meta_info\":{\"prompt_tokens\":10,\"completion_tokens\":2,\"finish_reason\":null}}\n\n",
			want:               nil,
			wantStreamedEvents: 1,
		},
		{
			name:               "streaming_finish_reason_as_text_value_then_terminal",
			headers:            map[string]string{"Content-Type": "text/event-stream"},
			body:               "data: {\"text\":\"finish_reason\",\"meta_info\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"finish_reason\":{\"type\":\"stop\"}}}\n\n",
			want:               &fwkrequest.Usage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15},
			wantStreamedEvents: 1,
		},
		{
			name:               "streaming_earlier_null_then_terminal_on_same_line",
			headers:            map[string]string{"Content-Type": "text/event-stream"},
			body:               "data: {\"extra\":{\"finish_reason\":null},\"meta_info\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"finish_reason\":{\"type\":\"stop\"}}}\n\n",
			want:               &fwkrequest.Usage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15},
			wantStreamedEvents: 1,
		},
		{
			name:    "streaming_multi_chunk_non_terminal_then_terminal",
			headers: map[string]string{"Content-Type": "text/event-stream"},
			body: "data: {\"text\":\"a\",\"meta_info\":{\"prompt_tokens\":10,\"completion_tokens\":1,\"finish_reason\":null}}\n\n" +
				"data: {\"text\":\"\\\"finish_reason\\\":\\\"stop\\\"\",\"meta_info\":{\"prompt_tokens\":10,\"completion_tokens\":2}}\n\n" +
				"data: {\"text\":\"c\",\"meta_info\":{\"prompt_tokens\":10,\"completion_tokens\":3,\"finish_reason\": null}}\n\n" +
				"data: {\"text\":\"done\",\"meta_info\":{\"prompt_tokens\":10,\"completion_tokens\":4,\"cached_tokens\":6,\"finish_reason\":{\"type\":\"stop\"}}}\n\n" +
				"data: [DONE]\n\n",
			want: &fwkrequest.Usage{
				PromptTokens:       10,
				CompletionTokens:   4,
				TotalTokens:        14,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 6},
			},
			wantStreamedEvents: 4,
		},
		{
			name:    "streaming_malformed_json_counts_events",
			headers: map[string]string{"Content-Type": "text/event-stream"},
			body: "data: {not json\n\n" +
				"data: {\"meta_info\":{\"finish_reason\":\n\n" +
				"data: {\"meta_info\":{\"finish_reason\":{\"type\":\"stop\"\n\n",
			want:               nil,
			wantStreamedEvents: 3,
		},
		{
			name:    "json_with_event_stream_in_a_parameter",
			headers: map[string]string{"content-type": "application/json; note=text/event-stream"},
			body:    `{"text":"hello","meta_info":{"prompt_tokens":10,"completion_tokens":5}}`,
			want:    &fwkrequest.Usage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15},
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

func TestSGLangHTTPParser_ParseResponse_SampleCompletionTokens(t *testing.T) {
	parser := NewSGLangHTTPParser()
	headers := map[string]string{"Content-Type": "text/event-stream"}

	tests := []struct {
		name string
		body string
		want map[int]int
	}{
		{
			name: "every parallel sample that finished in the chunk is listed",
			body: "data: {\"text\":\"a\",\"index\":2,\"meta_info\":{\"prompt_tokens\":8,\"completion_tokens\":1,\"finish_reason\":null}}\n\n" +
				"data: {\"text\":\"b\",\"index\":1,\"meta_info\":{\"prompt_tokens\":8,\"completion_tokens\":4,\"finish_reason\":{\"type\":\"stop\"}}}\n\n" +
				"data: {\"text\":\"c\",\"index\":0,\"meta_info\":{\"prompt_tokens\":8,\"completion_tokens\":6,\"finish_reason\":{\"type\":\"length\",\"length\":6}}}\n\n",
			want: map[int]int{0: 6, 1: 4},
		},
		{
			name: "single sample is listed under index 0",
			body: "data: {\"text\":\"hello\",\"meta_info\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"finish_reason\":{\"type\":\"stop\"}}}\n\n",
			want: map[int]int{0: 5},
		},
		{
			name: "no sample finished",
			body: "data: {\"text\":\"a\",\"index\":1,\"meta_info\":{\"prompt_tokens\":8,\"completion_tokens\":1,\"finish_reason\":null}}\n\n",
			want: nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parser.ParseResponse(context.Background(), []byte(tt.body), headers, false)
			if err != nil {
				t.Fatalf("ParseResponse() error = %v", err)
			}
			if diff := cmp.Diff(tt.want, got.SampleCompletionTokens); diff != "" {
				t.Errorf("SampleCompletionTokens mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestSGLangHTTPParser_ParseResponse_NonTerminalDoesNotDecode(t *testing.T) {
	parser := NewSGLangHTTPParser()
	headers := map[string]string{"Content-Type": "text/event-stream"}
	ctx := t.Context()

	tests := []struct {
		name               string
		body               []byte
		wantStreamedEvents int
	}{
		{
			name:               "null_finish_reason",
			body:               []byte("data: {\"text\":\"hello\",\"meta_info\":{\"prompt_tokens\":10,\"completion_tokens\":2,\"finish_reason\":null}}\n\n"),
			wantStreamedEvents: 1,
		},
		{
			name:               "spaced_null_finish_reason",
			body:               []byte("data: {\"text\":\"hello\",\"meta_info\":{\"prompt_tokens\":10,\"completion_tokens\":2,\"finish_reason\" :\t null}}\n\n"),
			wantStreamedEvents: 1,
		},
		{
			name:               "absent_finish_reason",
			body:               []byte("data: {\"text\":\"hello\",\"meta_info\":{\"prompt_tokens\":10,\"completion_tokens\":2}}\n\n"),
			wantStreamedEvents: 1,
		},
		{
			name:               "escaped_finish_reason_in_text",
			body:               []byte("data: {\"text\":\"\\\"finish_reason\\\":{\\\"type\\\":\\\"stop\\\"}\",\"meta_info\":{\"prompt_tokens\":10,\"completion_tokens\":2,\"finish_reason\":null}}\n\n"),
			wantStreamedEvents: 1,
		},
		{
			name:               "plain_finish_reason_value_in_text",
			body:               []byte("data: {\"text\":\"finish_reason\",\"meta_info\":{\"prompt_tokens\":10,\"completion_tokens\":2,\"finish_reason\":null}}\n\n"),
			wantStreamedEvents: 1,
		},
		{
			name: "multi_chunk_non_terminal",
			body: []byte(
				"data: {\"text\":\"a\",\"meta_info\":{\"prompt_tokens\":10,\"completion_tokens\":1,\"finish_reason\":null}}\n\n" +
					"data: {\"text\":\"b\",\"meta_info\":{\"prompt_tokens\":10,\"completion_tokens\":2}}\n\n" +
					"data: {\"text\":\"c\",\"meta_info\":{\"prompt_tokens\":10,\"completion_tokens\":3,\"finish_reason\": null}}\n\n",
			),
			wantStreamedEvents: 3,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// One allocation: the ParsedResponse struct itself.
			allocs := testing.AllocsPerRun(100, func() {
				resp, err := parser.ParseResponse(ctx, tt.body, headers, false)
				if err != nil {
					t.Fatalf("ParseResponse() error = %v", err)
				}
				if resp.Usage != nil || resp.StreamedEvents != tt.wantStreamedEvents {
					t.Fatalf("ParseResponse() = %+v, want nil usage and %d events", resp, tt.wantStreamedEvents)
				}
			})
			if allocs != 1 {
				t.Errorf("ParseResponse() allocated %.1f times per call, want 1", allocs)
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

func TestSGLangHTTPParser_ParseRequest_Multimodal(t *testing.T) {
	t.Parallel()
	parser := NewSGLangHTTPParser()
	headers := map[string]string{":path": "/generate"}

	tests := []struct {
		name string
		body string
		want *tokenization.MultiModalFeatures
	}{
		{
			name: "single_image_routing_label_and_flat_placeholder",
			body: `{"input_ids":[1,2,3,4],"image_data":"a.png","mm_routing_labels":["img-1"],"mm_placeholders":[{"offset":1,"length":2}]}`,
			want: &tokenization.MultiModalFeatures{
				MMHashes:       map[string][]string{"image": {"img-1"}},
				MMPlaceholders: map[string][]kvblock.PlaceholderRange{"image": {{Offset: 1, Length: 2}}},
			},
		},
		{
			name: "mixed_modalities_split_in_sglang_order_with_flat_placeholders",
			body: `{"input_ids":[1,2,3,4,5,6],"image_data":["a.png","b.png"],"video_data":"v.mp4","audio_data":["a.wav"],"mm_routing_labels":["img-1","img-2","vid-1","aud-1"],"mm_placeholders":[{"offset":0,"length":1},{"offset":1,"length":1},{"offset":2,"length":1},{"offset":3,"length":1}]}`,
			want: &tokenization.MultiModalFeatures{
				MMHashes: map[string][]string{
					"image": {"img-1", "img-2"},
					"video": {"vid-1"},
					"audio": {"aud-1"},
				},
				MMPlaceholders: map[string][]kvblock.PlaceholderRange{
					"image": {{Offset: 0, Length: 1}, {Offset: 1, Length: 1}},
					"video": {{Offset: 2, Length: 1}},
					"audio": {{Offset: 3, Length: 1}},
				},
			},
		},
		{
			name: "mixed_modalities_with_map_placeholders",
			body: `{"input_ids":[1,2,3,4],"image_data":"a.png","video_data":"v.mp4","mm_routing_labels":["img-1","vid-1"],"mm_placeholders":{"image":[{"offset":0,"length":2}],"video":[{"offset":2,"length":2}]}}`,
			want: &tokenization.MultiModalFeatures{
				MMHashes: map[string][]string{
					"image": {"img-1"},
					"video": {"vid-1"},
				},
				MMPlaceholders: map[string][]kvblock.PlaceholderRange{
					"image": {{Offset: 0, Length: 2}},
					"video": {{Offset: 2, Length: 2}},
				},
			},
		},
		{
			name: "null_media_entry_skipped_with_second_modality",
			body: `{"input_ids":[1,2,3,4],"image_data":[null,"a.png"],"video_data":["v.mp4"],"mm_routing_labels":["img-1","vid-1"],"mm_placeholders":[{"offset":0,"length":2},{"offset":2,"length":2}]}`,
			want: &tokenization.MultiModalFeatures{
				MMHashes: map[string][]string{
					"image": {"img-1"},
					"video": {"vid-1"},
				},
				MMPlaceholders: map[string][]kvblock.PlaceholderRange{
					"image": {{Offset: 0, Length: 2}},
					"video": {{Offset: 2, Length: 2}},
				},
			},
		},
		{
			name: "media_objects_with_nested_arrays_and_escaped_quotes_are_not_batched",
			body: `{"input_ids":[1,2,3,4],"image_data":[{"url":"a.png","frames":[1,2]},"data:image/png;base64,\"[[["],"mm_routing_labels":["img-1","img-2"],"mm_placeholders":[{"offset":0,"length":2},{"offset":2,"length":2}]}`,
			want: &tokenization.MultiModalFeatures{
				MMHashes:       map[string][]string{"image": {"img-1", "img-2"}},
				MMPlaceholders: map[string][]kvblock.PlaceholderRange{"image": {{Offset: 0, Length: 2}, {Offset: 2, Length: 2}}},
			},
		},
		{
			name: "explicit_null_mm_routing_labels_accepted",
			body: `{"input_ids":[1,2,3,4],"image_data":"a.png","mm_routing_labels":null}`,
			want: nil,
		},
		{
			name: "partial_empty_routing_label_preserved_for_alignment",
			body: `{"input_ids":[1,2,3,4],"image_data":["a.png","b.png"],"mm_routing_labels":["","img-2"],"mm_placeholders":[{"offset":0,"length":2},{"offset":2,"length":2}]}`,
			want: &tokenization.MultiModalFeatures{
				MMHashes:       map[string][]string{"image": {"", "img-2"}},
				MMPlaceholders: map[string][]kvblock.PlaceholderRange{"image": {{Offset: 0, Length: 2}, {Offset: 2, Length: 2}}},
			},
		},
		{
			name: "all_empty_routing_labels_return_nil_features",
			body: `{"input_ids":[1,2,3,4],"image_data":"a.png","mm_routing_labels":[""],"mm_placeholders":[{"offset":0,"length":2}]}`,
			want: nil,
		},
		{
			name: "mm_hashes_never_pairs_mm_placeholders",
			body: `{"input_ids":[1,2,3,4],"image_data":"a.png","mm_hashes":["enc-hash-1"],"mm_placeholders":[{"offset":0,"length":2}]}`,
			want: &tokenization.MultiModalFeatures{
				MMHashes: map[string][]string{"image": {"enc-hash-1"}},
			},
		},
		{
			name: "mm_hashes_single_modality_video_fallback",
			body: `{"input_ids":[1,2,3,4],"video_data":"v.mp4","mm_hashes":["v1","v2"]}`,
			want: &tokenization.MultiModalFeatures{
				MMHashes: map[string][]string{"video": {"v1", "v2"}},
			},
		},
		{
			name: "mm_hashes_single_modality_audio_fallback",
			body: `{"input_ids":[1,2,3,4],"audio_data":"a.wav","mm_hashes":["a1","a2"]}`,
			want: &tokenization.MultiModalFeatures{
				MMHashes: map[string][]string{"audio": {"a1", "a2"}},
			},
		},
		{
			name: "mm_hashes_mixed_modality_exact_count_splits_in_order",
			body: `{"input_ids":[1,2,3,4],"image_data":"a.png","audio_data":"a.wav","mm_hashes":["img-h","aud-h"]}`,
			want: &tokenization.MultiModalFeatures{
				MMHashes: map[string][]string{
					"image": {"img-h"},
					"audio": {"aud-h"},
				},
			},
		},
		{
			name: "all_empty_routing_labels_falls_back_to_mm_hashes_without_placeholders",
			body: `{"input_ids":[1,2,3,4],"image_data":"a.png","mm_routing_labels":[""],"mm_hashes":["enc-1"],"mm_placeholders":[{"offset":0,"length":2}]}`,
			want: &tokenization.MultiModalFeatures{
				MMHashes: map[string][]string{"image": {"enc-1"}},
			},
		},
		{
			name: "all_empty_mm_hashes_return_nil_features",
			body: `{"input_ids":[1,2,3,4],"image_data":"a.png","mm_hashes":[""]}`,
			want: nil,
		},
		{
			name: "flat_placeholder_count_mismatch_drops_placeholders_without_panicking",
			body: `{"input_ids":[1,2,3,4],"image_data":["a.png","b.png"],"mm_routing_labels":["img-1","img-2"],"mm_placeholders":[{"offset":0,"length":2}]}`,
			want: &tokenization.MultiModalFeatures{
				MMHashes: map[string][]string{"image": {"img-1", "img-2"}},
			},
		},
		{
			name: "map_placeholder_count_mismatch_and_unknown_modality_drop_mismatched_entries",
			body: `{"input_ids":[1,2,3,4],"image_data":["a.png","b.png"],"video_data":"v.mp4","mm_routing_labels":["img-1","img-2","vid-1"],"mm_placeholders":{"image":[{"offset":0,"length":2}],"video":[{"offset":2,"length":2}],"other":[{"offset":0,"length":1}]}}`,
			want: &tokenization.MultiModalFeatures{
				MMHashes: map[string][]string{
					"image": {"img-1", "img-2"},
					"video": {"vid-1"},
				},
				MMPlaceholders: map[string][]kvblock.PlaceholderRange{
					"video": {{Offset: 2, Length: 2}},
				},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			parsed, err := parser.ParseRequest(t.Context(), []byte(tt.body), headers)
			if err != nil {
				t.Fatalf("ParseRequest() error = %v", err)
			}
			if diff := cmp.Diff(tt.want, parsed.Body.Generate.Features); diff != "" {
				t.Errorf("Features mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestSGLangHTTPParser_KVEventParity checks that parsed sglanghttp features
// match keys indexed from an SGLang BlockStored event at block size 16.
// Full production request-side masking lives in preciseprefixcache tests.
func TestSGLangHTTPParser_KVEventParity(t *testing.T) {
	t.Parallel()

	const (
		blockSize          = 16
		placeholder uint32 = 151655
		sentinel62  uint64 = 1_000_000 + (0x1234_5678_9abc << 12)
		modelName          = "qwen-vl"
		podID              = "pod-1"
	)

	reqTokens := make([]uint32, 32)
	evTokens := make([]any, 32)
	for i := range 32 {
		reqTokens[i] = uint32(500 + i) //nolint:gosec // small fixed bound
		evTokens[i] = uint64(reqTokens[i])
	}
	for i := 4; i < 12; i++ {
		reqTokens[i] = placeholder
		evTokens[i] = sentinel62 + uint64(i%4) //nolint:gosec // small fixed bound
	}
	scopedSalt := kvblock.ComposeSGLangMMCacheSalt("tenant-a", []string{"img-1"})

	rawReq, err := json.Marshal(map[string]any{
		"model":             modelName,
		"input_ids":         reqTokens,
		"image_data":        "a.png",
		"cache_salt":        scopedSalt,
		"mm_routing_labels": []string{"img-1"},
		"mm_placeholders":   []map[string]int{{"offset": 4, "length": 8}},
	})
	if err != nil {
		t.Fatalf("marshal request: %v", err)
	}
	parsed, err := NewSGLangHTTPParser().ParseRequest(t.Context(), rawReq, map[string]string{":path": "/generate"})
	if err != nil {
		t.Fatalf("ParseRequest() error = %v", err)
	}

	// Ingest the matching SGLang BlockStored event carrying 62-bit pad sentinels.
	idx, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
	if err != nil {
		t.Fatalf("NewInMemoryIndex() error = %v", err)
	}
	tp, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{
		BlockSizeTokens: blockSize,
		HashSeed:        "test",
	})
	if err != nil {
		t.Fatalf("NewChunkedTokenDatabase() error = %v", err)
	}
	consumer := kvevents.NewIndexConsumer(idx, tp)

	evPayload, err := msgpack.Marshal([]any{1.0, []any{map[string]any{
		"type":               "BlockStored",
		"block_hashes":       []uint64{900, 901},
		"token_ids":          evTokens,
		"block_size":         blockSize,
		"medium":             "GPU",
		"cache_salt":         "sglang-mm-v1:aaaa",
		"request_cache_salt": scopedSalt,
		"mm_routing_spans":   []any{[]any{[]any{4, 8, "img-1"}}, nil},
	}}, nil})
	if err != nil {
		t.Fatalf("marshal event: %v", err)
	}
	pod, model, batch, err := engineadapter.NewSGLangAdapter().ParseMessage(&kvevents.RawMessage{
		Topic: "kv@" + podID + "@" + modelName, Payload: evPayload,
	})
	if err != nil {
		t.Fatalf("ParseMessage() error = %v", err)
	}
	if err := consumer.ProcessEvents(t.Context(), kvevents.EventSource{Endpoint: pod, ModelName: model}, batch); err != nil {
		t.Fatalf("ProcessEvents() error = %v", err)
	}

	format, ok := consumer.CacheFormats().Get(podID)
	if !ok || !format.MaskMMTokens {
		t.Fatalf("CacheFormats.Get(%q) = (%+v, %v), want MaskMMTokens=true", podID, format, ok)
	}

	// Compute request block keys using the parsed features and canonical masking.
	maskedTokens := append([]uint32(nil), parsed.Body.Generate.TokenIDs...)
	for _, ranges := range parsed.Body.Generate.Features.MMPlaceholders {
		for _, r := range ranges {
			for p := r.Offset; p < r.Offset+r.Length; p++ {
				maskedTokens[p] = kvblock.CanonicalMMToken
			}
		}
	}
	extras := kvblock.ComputeBlockExtraFeatures(
		parsed.Body.Generate.Features.MMHashes,
		parsed.Body.Generate.Features.MMPlaceholders,
		blockSize, len(maskedTokens),
	)
	extras[0].CacheSalt = parsed.Body.Generate.CacheSalt
	keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, maskedTokens, modelName, extras)
	if err != nil {
		t.Fatalf("TokensToKVBlockKeys() error = %v", err)
	}
	found, err := idx.Lookup(t.Context(), keys, nil)
	if err != nil {
		t.Fatalf("Lookup() error = %v", err)
	}
	for i, k := range keys {
		if len(found[k]) != 1 || found[k][0].PodIdentifier != podID {
			t.Fatalf("block %d lookup = %v, want pod %q", i, found[k], podID)
		}
	}
}

func BenchmarkSGLangHTTPParser_ParseRequestMultimodal(b *testing.B) {
	parser := NewSGLangHTTPParser()
	headers := map[string]string{":path": "/generate"}
	img := strings.Repeat("A", 2*1024*1024)
	body := []byte(`{"model":"qwen-vl","input_ids":[1,2,3,4,5,6,7,8],"image_data":["` + img + `","` + img + `"],"mm_routing_labels":["img-1","img-2"],"mm_placeholders":[{"offset":0,"length":4},{"offset":4,"length":4}],"sampling_params":{"max_new_tokens":16}}`)
	b.ReportAllocs()
	b.SetBytes(int64(len(body)))
	for b.Loop() {
		result, err := parser.ParseRequest(context.Background(), body, headers)
		if err != nil {
			b.Fatal(err)
		}
		benchmarkSGLangParseResult = result
	}
}

var benchmarkSGLangParseResponse *fwkrh.ParsedResponse

func BenchmarkSGLangHTTPParser_ParseResponse_Streaming(b *testing.B) {
	parser := NewSGLangHTTPParser()
	headers := map[string]string{"Content-Type": "text/event-stream"}
	ctx := b.Context()

	nonTerminalNull := "data: {\"text\":\"hello world\",\"output_ids\":[1,2],\"meta_info\":{\"id\":\"req-1\",\"finish_reason\":null,\"prompt_tokens\":128,\"completion_tokens\":16,\"cached_tokens\":64,\"e2e_latency\":0.123}}\n\n"
	nonTerminalAbsent := "data: {\"text\":\"hello world\",\"output_ids\":[1,2],\"meta_info\":{\"id\":\"req-1\",\"prompt_tokens\":128,\"completion_tokens\":16,\"cached_tokens\":64,\"e2e_latency\":0.123}}\n\n"
	terminal := "data: {\"text\":\"hello world\",\"output_ids\":[1,2],\"meta_info\":{\"id\":\"req-1\",\"finish_reason\":{\"type\":\"stop\",\"matched\":2},\"prompt_tokens\":128,\"completion_tokens\":64,\"cached_tokens\":64,\"e2e_latency\":0.456}}\n\n"
	done := "data: [DONE]\n\n"

	for _, tc := range []struct {
		name string
		body []byte
	}{
		{name: "non_terminal_null", body: []byte(nonTerminalNull)},
		{name: "non_terminal_absent", body: []byte(nonTerminalAbsent)},
		{name: "terminal", body: []byte(terminal)},
		{name: "stream_64_chunks", body: []byte(strings.Repeat(nonTerminalNull, 63) + terminal + done)},
		{name: "stream_256_chunks", body: []byte(strings.Repeat(nonTerminalNull, 255) + terminal + done)},
	} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(len(tc.body)))
			for b.Loop() {
				resp, err := parser.ParseResponse(ctx, tc.body, headers, false)
				if err != nil {
					b.Fatal(err)
				}
				benchmarkSGLangParseResponse = resp
			}
		})
	}
}
