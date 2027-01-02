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

package vllmhttp

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"strconv"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/tokenization"
	"k8s.io/utils/ptr"
	v1 "sigs.k8s.io/gateway-api-inference-extension/api/v1"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwkplugins "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins"
	parserutil "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/util"
)

var (
	benchmarkVllmParseResult *fwkrh.ParseResult
	benchmarkVllmPayload     []byte
)

func makeVllmTokenArrayBody(tokenCount int) []byte {
	tokens := strings.Repeat("12345,", tokenCount-1) + "12345"
	return []byte(`{"model":"test","token_ids":[` + tokens + `],"sampling_params":{"max_tokens":1}}`)
}

func benchmarkVllmRequestParsing(b *testing.B, rewrite bool) {
	parser := NewVllmHTTPParser()
	headers := map[string]string{":path": "/inference/v1/generate"}
	for _, tc := range []struct {
		name  string
		count int
	}{
		{"4K", 4 * 1024},
		{"32K", 32 * 1024},
		{"256K", 256 * 1024},
		{"1M", 1_000_000},
	} {
		body := makeVllmTokenArrayBody(tc.count)
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(len(body)))
			for b.Loop() {
				result, err := parser.ParseRequest(context.Background(), body, headers)
				if err != nil {
					b.Fatal(err)
				}
				if !rewrite {
					benchmarkVllmParseResult = result
					continue
				}
				payload := result.Body.Payload.(fwkrequest.MarshalablePayload)
				rewritten, err := parser.RewriteModelName(payload, "backend-model")
				if err != nil {
					b.Fatal(err)
				}
				benchmarkVllmPayload, err = rewritten.Marshal()
				if err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkVllmHTTPParser_ParseRequest(b *testing.B) {
	benchmarkVllmRequestParsing(b, false)
}

func BenchmarkVllmHTTPParser_ParseRequestAndRewrite(b *testing.B) {
	benchmarkVllmRequestParsing(b, true)
}

func BenchmarkVllmHTTPParser_ParseRequestFallback1M(b *testing.B) {
	parser := NewVllmHTTPParser()
	headers := map[string]string{":path": "/inference/v1/generate"}
	tokens := strings.Repeat("12345,", 1_000_000-1) + "12345.0"
	body := []byte(`{"model":"test","token_ids":[` + tokens + `],"sampling_params":{"max_tokens":1}}`)
	b.ReportAllocs()
	b.SetBytes(int64(len(body)))
	for b.Loop() {
		result, err := parser.ParseRequest(context.Background(), body, headers)
		if err != nil {
			b.Fatal(err)
		}
		benchmarkVllmParseResult = result
	}
}

// Every accepted form of a body has to give what the typed decode of the whole
// body gives, and a payload that marshals back to the body.
func TestVllmHTTPParser_ParseRequest_GenerateForms(t *testing.T) {
	parser := NewVllmHTTPParser()
	headers := map[string]string{":path": "/inference/v1/generate"}
	for name, body := range map[string]string{
		"all_fields": `{"token_ids":[1,2,3],"model":"m","cache_salt":"s","sampling_params":{"max_tokens":7},` +
			`"features":{"mm_hashes":{"image":["h"]},"mm_placeholders":{"image":[{"offset":1,"length":2}]}}}`,
		"whitespace":            ` { "token_ids" : [ 1 , 2 ] , "stream" : true } `,
		"other_number_forms":    `{"token_ids":[1.0,2e0,-0]}`,
		"escaped_key":           `{"token_\u0069ds":[1]}`,
		"repeated_key":          `{"token_ids":[1],"token_ids":[2]}`,
		"null_fields":           `{"token_ids":[1],"cache_salt":null,"features":null}`,
		"empty_features":        `{"token_ids":[1],"features":{}}`,
		"number_beyond_float64": `{"token_ids":[1],"temperature":1e999}`,
	} {
		t.Run(name, func(t *testing.T) {
			var want fwkrequest.GenerateRequest
			if err := fwkrequest.UnmarshalExactCase([]byte(body), &want); err != nil {
				t.Fatal(err)
			}
			got, err := parser.ParseRequest(t.Context(), []byte(body), headers)
			if err != nil {
				t.Fatalf("ParseRequest() error = %v", err)
			}
			if !got.JSONValidated {
				t.Error("JSONValidated = false, want true")
			}
			if diff := cmp.Diff(&want, got.Body.Generate); diff != "" {
				t.Errorf("Generate mismatch (-typed +got):\n%s", diff)
			}
			if diff := cmp.Diff(fwkrequest.RequestPayload(fwkrequest.RawPayload(body)), got.Body.WirePayload()); diff != "" {
				t.Errorf("WirePayload() mismatch (-body +got):\n%s", diff)
			}
			payload := got.Body.Payload.(fwkrequest.PayloadMap)
			if _, isRaw := payload["sampling_params"].(json.RawMessage); isRaw {
				t.Error("sampling_params is raw JSON, want a map")
			}
			wire, err := json.Marshal(payload)
			if err != nil {
				t.Fatal(err)
			}
			var wantWire, gotWire any
			if err := errors.Join(parserutil.Unmarshal([]byte(body), &wantWire), parserutil.Unmarshal(wire, &gotWire)); err != nil {
				t.Fatal(err)
			}
			if diff := cmp.Diff(wantWire, gotWire); diff != "" {
				t.Errorf("payload mismatch (-body +payload):\n%s", diff)
			}
		})
	}
}

func TestNewVllmHTTPParser(t *testing.T) {
	parser := NewVllmHTTPParser()
	want := fwkplugin.TypedName{Type: VllmHTTPParserType, Name: VllmHTTPParserType}
	if parser.TypedName() != want {
		t.Errorf("TypedName() = %v, want %v", parser.TypedName(), want)
	}
}

func TestVllmHTTPParser_RewritePriority(t *testing.T) {
	plugin, err := VllmHTTPParserPluginFactory("test", nil, nil)
	if err != nil {
		t.Fatalf("VllmHTTPParserPluginFactory() error = %v", err)
	}
	parser, ok := plugin.(*VllmHTTPParser)
	if !ok {
		t.Fatalf("VllmHTTPParserPluginFactory() = %T, want *VllmHTTPParser", plugin)
	}
	payload := fwkrequest.PayloadMap{"model": "test", "token_ids": []any{1, 2, 3}}

	got, mutated, err := parser.RewritePriority(fwkrh.PriorityRewriteContext{TargetEndpoint: &fwkdl.EndpointMetadata{
		Labels: map[string]string{fwkplugins.EngineTypeLabelKey: "vllm"},
	}}, payload, 2)
	if err != nil {
		t.Fatalf("RewritePriority() error = %v", err)
	}
	if !mutated {
		t.Errorf("RewritePriority() mutated = false, want true")
	}
	m, ok := got.(fwkrequest.PayloadMap)
	if !ok {
		t.Fatalf("RewritePriority() payload = %T, want PayloadMap", got)
	}
	if gotPriority := m["priority"]; gotPriority != -2 {
		t.Errorf("priority = %v, want -2", gotPriority)
	}
}

func TestVllmHTTPParser_RewritePriorityOverwritesClientPriority(t *testing.T) {
	parser := NewVllmHTTPParser()
	payload := fwkrequest.PayloadMap{"model": "test", "token_ids": []any{1, 2, 3}, "priority": 100}

	got, mutated, err := parser.RewritePriority(fwkrh.PriorityRewriteContext{TargetEndpoint: &fwkdl.EndpointMetadata{
		Labels: map[string]string{fwkplugins.EngineTypeLabelKey: "vllm"},
	}}, payload, 2)
	if err != nil {
		t.Fatalf("RewritePriority() error = %v", err)
	}
	if !mutated {
		t.Errorf("RewritePriority() mutated = false, want true")
	}
	m, ok := got.(fwkrequest.PayloadMap)
	if !ok {
		t.Fatalf("RewritePriority() payload = %T, want PayloadMap", got)
	}
	if gotPriority := m["priority"]; gotPriority != -2 {
		t.Errorf("priority = %v, want -2", gotPriority)
	}
}

func TestVllmHTTPParser_ParseRequest_Generate(t *testing.T) {
	parser := NewVllmHTTPParser()

	tests := []struct {
		name    string
		headers map[string]string
		body    map[string]any
		want    *fwkrequest.InferenceRequestBody
		wantErr bool
	}{
		{
			name:    "generate request with token_ids",
			headers: map[string]string{":path": "/inference/v1/generate"},
			body: map[string]any{
				"token_ids": []any{1, 2, 3},
			},
			want: &fwkrequest.InferenceRequestBody{
				Generate: &fwkrequest.GenerateRequest{
					TokenIDs: []uint32{1, 2, 3},
				},
				Payload: fwkrequest.PayloadMap{
					"token_ids": json.RawMessage(`[1,2,3]`),
				},
			},
		},
		{
			name:    "generate request with trailing slash",
			headers: map[string]string{":path": "/inference/v1/generate/"},
			body: map[string]any{
				"token_ids": []any{1, 2, 3},
			},
			want: &fwkrequest.InferenceRequestBody{
				Generate: &fwkrequest.GenerateRequest{
					TokenIDs: []uint32{1, 2, 3},
				},
				Payload: fwkrequest.PayloadMap{
					"token_ids": json.RawMessage(`[1,2,3]`),
				},
			},
		},
		{
			name:    "generate request with trailing slash and query",
			headers: map[string]string{":path": "/inference/v1/generate/?request_id=123"},
			body: map[string]any{
				"token_ids": []any{1, 2, 3},
			},
			want: &fwkrequest.InferenceRequestBody{
				Generate: &fwkrequest.GenerateRequest{
					TokenIDs: []uint32{1, 2, 3},
				},
				Payload: fwkrequest.PayloadMap{
					"token_ids": json.RawMessage(`[1,2,3]`),
				},
			},
		},
		{
			name:    "stream flag that is not a boolean is rejected",
			headers: map[string]string{":path": "/inference/v1/generate"},
			body: map[string]any{
				"token_ids": []any{10, 20, 30},
				"stream":    "true",
			},
			wantErr: true,
		},
		{
			name:    "generate request with token_ids and cache_salt",
			headers: map[string]string{":path": "/inference/v1/generate"},
			body: map[string]any{
				"token_ids":  []any{10, 20, 30},
				"cache_salt": "abc123",
			},
			want: &fwkrequest.InferenceRequestBody{
				Generate: &fwkrequest.GenerateRequest{
					TokenIDs:  []uint32{10, 20, 30},
					CacheSalt: "abc123",
				},
				Payload: fwkrequest.PayloadMap{
					"token_ids":  json.RawMessage(`[10,20,30]`),
					"cache_salt": "abc123",
				},
			},
		},
		{
			name:    "generate request with token_ids and sampling_params",
			headers: map[string]string{":path": "/inference/v1/generate"},
			body: map[string]any{
				"token_ids": []any{1, 2, 3},
				"sampling_params": map[string]any{
					"temperature": 0.8,
					"max_tokens":  128,
				},
				"stream": true,
			},
			want: &fwkrequest.InferenceRequestBody{
				Generate: &fwkrequest.GenerateRequest{
					TokenIDs: []uint32{1, 2, 3},
				},
				Payload: fwkrequest.PayloadMap{
					"token_ids": json.RawMessage(`[1,2,3]`),
					"sampling_params": map[string]any{
						"temperature": json.Number("0.8"),
						"max_tokens":  json.Number("128"),
					},
					"stream": true,
				},
				Stream:          true,
				MaxOutputTokens: ptr.To(int64(128)),
			},
		},
		{
			name:    "generate request missing token_ids",
			headers: map[string]string{":path": "/inference/v1/generate"},
			body: map[string]any{
				"sampling_params": map[string]any{"temperature": 0.8},
			},
			wantErr: true,
		},
		{
			name:    "generate request with empty token_ids",
			headers: map[string]string{":path": "/inference/v1/generate"},
			body: map[string]any{
				"token_ids": []any{},
			},
			wantErr: true,
		},
		{
			name:    "generate request via x-original-path header",
			headers: map[string]string{"x-original-path": "/inference/v1/generate"},
			body: map[string]any{
				"token_ids": []any{5, 6, 7},
			},
			want: &fwkrequest.InferenceRequestBody{
				Generate: &fwkrequest.GenerateRequest{
					TokenIDs: []uint32{5, 6, 7},
				},
				Payload: fwkrequest.PayloadMap{
					"token_ids": json.RawMessage(`[5,6,7]`),
				},
			},
		},
		{
			name:    "generate request with multimodal features",
			headers: map[string]string{":path": "/inference/v1/generate"},
			body: map[string]any{
				"token_ids": []any{151644, 872, 198, 3838, 374, 279, 6722, 315, 9625, 30, 151645, 198, 151644, 77091, 198},
				"features": map[string]any{
					"mm_hashes": map[string]any{
						"image": []any{"abc123hash", "def456hash"},
					},
					"mm_placeholders": map[string]any{
						"image": []any{
							map[string]any{"offset": 1, "length": 3},
							map[string]any{"offset": 4, "length": 3},
						},
					},
				},
			},
			want: &fwkrequest.InferenceRequestBody{
				Generate: &fwkrequest.GenerateRequest{
					TokenIDs: []uint32{151644, 872, 198, 3838, 374, 279, 6722, 315, 9625, 30, 151645, 198, 151644, 77091, 198},
					Features: &tokenization.MultiModalFeatures{
						MMHashes: map[string][]string{
							"image": {"abc123hash", "def456hash"},
						},
						MMPlaceholders: map[string][]kvblock.PlaceholderRange{
							"image": {
								{Offset: 1, Length: 3},
								{Offset: 4, Length: 3},
							},
						},
					},
				},
				Payload: fwkrequest.PayloadMap{
					"token_ids": json.RawMessage(`[151644,872,198,3838,374,279,6722,315,9625,30,151645,198,151644,77091,198]`),
					"features": json.RawMessage(`{"mm_hashes":{"image":["abc123hash","def456hash"]},` +
						`"mm_placeholders":{"image":[{"length":3,"offset":1},{"length":3,"offset":4}]}}`),
				},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			bodyBytes, err := json.Marshal(tt.body)
			if err != nil {
				t.Fatalf("Invalid tt.body %v: cannot convert to bytes", tt.body)
			}
			got, err := parser.ParseRequest(context.Background(), bodyBytes, tt.headers)
			if (err != nil) != tt.wantErr {
				t.Fatalf("ParseRequest() error = %v, wantErr %v", err, tt.wantErr)
			}
			if tt.wantErr {
				return
			}
			if got.SkipResponseProcessing {
				t.Errorf("ParseRequest() got.SkipResponseProcessing = true, want false")
			}
			tt.want.RawBody = bodyBytes
			if diff := cmp.Diff(tt.want, got.Body); diff != "" {
				t.Errorf("ParseRequest() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestVllmHTTPParser_ParseRequest_GenerateErrorPaths confirms that
// unmarshal errors and the empty-token_ids case surface distinct messages,
// so callers see the underlying validation problem (e.g. negative token IDs)
// instead of a generic "must have non-empty token_ids" message.
func TestVllmHTTPParser_ParseRequest_GenerateErrorPaths(t *testing.T) {
	parser := NewVllmHTTPParser()
	headers := map[string]string{":path": "/inference/v1/generate"}

	tests := []struct {
		name        string
		body        string
		errContains string
	}{
		{
			name:        "negative token id surfaces unmarshal error",
			body:        `{"token_ids":[1,2,-1]}`,
			errContains: "token_ids: token id at index 2",
		},
		{
			name:        "empty token_ids surfaces empty-field error",
			body:        `{"token_ids":[]}`,
			errContains: "must have non-empty token_ids field",
		},
		{
			name:        "only_case_variant_Token_Ids",
			body:        `{"Token_Ids":[1,2,3]}`,
			errContains: "must have non-empty token_ids field",
		},
		{
			name:        "string_token_id",
			body:        `{"token_ids":["1",2]}`,
			errContains: "token id at index 0: expected number, got string",
		},
		{
			name:        "fractional_token_id",
			body:        `{"token_ids":[1.5]}`,
			errContains: "token id at index 0: expected non-negative integer, got 1.5",
		},
		{
			name:        "token_id_above_uint32",
			body:        `{"token_ids":[4294967296]}`,
			errContains: "above the uint32 range",
		},
		{
			name:        "nested_token_ids",
			body:        `{"token_ids":[[1,2]]}`,
			errContains: "token id at index 0: expected number",
		},
		{
			name:        "null_token_ids",
			body:        `{"token_ids":null}`,
			errContains: "must have non-empty token_ids field",
		},
		{
			name:        "token_ids_is_a_string",
			body:        `{"token_ids":"1"}`,
			errContains: "cannot unmarshal string",
		},
		{
			name:        "no_token_ids",
			body:        `{}`,
			errContains: "must have non-empty token_ids field",
		},
		{
			name:        "cache_salt_is_a_number",
			body:        `{"token_ids":[1],"cache_salt":5}`,
			errContains: "cannot unmarshal number into Go struct field .cache_salt",
		},
		{
			name:        "cache_salt_is_an_array",
			body:        `{"token_ids":[1],"cache_salt":["s"]}`,
			errContains: "cannot unmarshal array into Go struct field .cache_salt",
		},
		{
			name:        "features_is_an_array",
			body:        `{"token_ids":[1],"features":[]}`,
			errContains: "cannot unmarshal array into Go struct field .features",
		},
		{
			name:        "features_is_a_string",
			body:        `{"token_ids":[1],"features":"f"}`,
			errContains: "cannot unmarshal string into Go struct field .features",
		},
		{
			name:        "mm_hashes_is_an_array",
			body:        `{"token_ids":[1],"features":{"mm_hashes":[]}}`,
			errContains: "cannot unmarshal array into Go struct field .features.mm_hashes",
		},
		{
			name:        "trailing_data",
			body:        `{"token_ids":[1]} x`,
			errContains: "unexpected trailing data",
		},
		{
			name:        "trailing_comma",
			body:        `{"token_ids":[1],}`,
			errContains: "invalid character '}'",
		},
		{
			name:        "truncated_body",
			body:        `{"token_ids":[1`,
			errContains: "unexpected EOF",
		},
		{
			name:        "root_is_an_array",
			body:        `[1]`,
			errContains: "cannot unmarshal array",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := parser.ParseRequest(context.Background(), []byte(tt.body), headers)
			if err == nil {
				t.Fatalf("ParseRequest() error = nil, want error containing %q", tt.errContains)
			}
			if !strings.Contains(err.Error(), tt.errContains) {
				t.Errorf("ParseRequest() error = %q, want substring %q", err.Error(), tt.errContains)
			}
		})
	}
}

// vLLM decodes /inference/v1/generate with pydantic, which ignores a
// case-variant key such as "Token_Ids" beside "token_ids".
func TestVllmHTTPParser_ParseRequest_GenerateReadsExactCaseKeys(t *testing.T) {
	parser := NewVllmHTTPParser()
	headers := map[string]string{":path": "/inference/v1/generate"}

	tests := []struct {
		name string
		body string
		want *fwkrequest.GenerateRequest
	}{
		{
			name: "token_ids_ignores_Token_Ids_after",
			body: `{"model":"m","token_ids":[1,2,3],"Token_Ids":[9]}`,
			want: &fwkrequest.GenerateRequest{TokenIDs: []uint32{1, 2, 3}},
		},
		{
			name: "token_ids_ignores_Token_Ids_before",
			body: `{"model":"m","Token_Ids":[9],"token_ids":[1,2,3]}`,
			want: &fwkrequest.GenerateRequest{TokenIDs: []uint32{1, 2, 3}},
		},
		{
			name: "token_ids_ignores_nested_Token_Ids_after",
			body: `{"model":"m","token_ids":[1,2,3],"Token_Ids":[[9]]}`,
			want: &fwkrequest.GenerateRequest{TokenIDs: []uint32{1, 2, 3}},
		},
		{
			name: "cache_salt_ignores_Cache_Salt_after",
			body: `{"model":"m","token_ids":[1,2,3],"cache_salt":"tenant-a","Cache_Salt":"tenant-b"}`,
			want: &fwkrequest.GenerateRequest{TokenIDs: []uint32{1, 2, 3}, CacheSalt: "tenant-a"},
		},
		{
			name: "features_ignores_Features_after",
			body: `{"model":"m","token_ids":[1,2,3],` +
				`"features":{"mm_hashes":{"image":["h1"]},"mm_placeholders":{"image":[{"offset":0,"length":2}]}},` +
				`"Features":{"mm_hashes":{"image":["INJECTED"]},"mm_placeholders":{"image":[{"offset":1,"length":1}]}}}`,
			want: &fwkrequest.GenerateRequest{
				TokenIDs: []uint32{1, 2, 3},
				Features: &tokenization.MultiModalFeatures{
					MMHashes:       map[string][]string{"image": {"h1"}},
					MMPlaceholders: map[string][]kvblock.PlaceholderRange{"image": {{Offset: 0, Length: 2}}},
				},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parser.ParseRequest(context.Background(), []byte(tt.body), headers)
			if err != nil {
				t.Fatalf("ParseRequest() error = %v", err)
			}
			if diff := cmp.Diff(tt.want, got.Body.Generate); diff != "" {
				t.Errorf("ParseRequest() Generate mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestVllmHTTPParser_RejectsNonGeneratePaths confirms that non-generate paths
// are rejected with an error.
func TestVllmHTTPParser_RejectsNonGeneratePaths(t *testing.T) {
	parser := NewVllmHTTPParser()

	body := []byte(`{"token_ids":[1,2,3]}`)
	for _, path := range []string{
		"/v1/completions",
		"/inference/v1/generate/bad",
		"/inference/v1/generate/bad/",
	} {
		t.Run(path, func(t *testing.T) {
			got, err := parser.ParseRequest(context.Background(), body, map[string]string{":path": path})
			if err == nil {
				t.Fatal("ParseRequest() expected error for non-generate path, got nil")
			}
			if !strings.Contains(err.Error(), "unsupported path") {
				t.Errorf("expected error to contain 'unsupported path', got: %v", err)
			}
			if got != nil {
				t.Errorf("ParseRequest() result = %v, want nil", got)
			}
		})
	}
}

func TestVllmHTTPParser_ParseRequest_MaxOutputTokens(t *testing.T) {
	parser := NewVllmHTTPParser()
	headers := map[string]string{":path": "/inference/v1/generate"}

	tests := []struct {
		name string
		body map[string]any
		want *int64
	}{
		{
			name: "sampling_params max_tokens present",
			body: map[string]any{
				"token_ids":       []any{1, 2, 3},
				"sampling_params": map[string]any{"max_tokens": float64(128)},
			},
			want: ptr.To(int64(128)),
		},
		{
			name: "sampling_params max_tokens written as a decimal float",
			body: map[string]any{
				"token_ids":       []any{1, 2, 3},
				"sampling_params": map[string]any{"max_tokens": json.Number("1000.0")},
			},
			want: ptr.To(int64(1000)),
		},
		{
			name: "no sampling_params",
			body: map[string]any{"token_ids": []any{1, 2, 3}},
			want: nil,
		},
		{
			name: "sampling_params without max_tokens",
			body: map[string]any{
				"token_ids":       []any{1, 2, 3},
				"sampling_params": map[string]any{"temperature": 0.8},
			},
			want: nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			bodyBytes, err := json.Marshal(tt.body)
			if err != nil {
				t.Fatalf("marshal body: %v", err)
			}
			got, err := parser.ParseRequest(context.Background(), bodyBytes, headers)
			if err != nil {
				t.Fatalf("ParseRequest() error = %v", err)
			}
			if diff := cmp.Diff(tt.want, got.Body.MaxOutputTokens); diff != "" {
				t.Errorf("MaxOutputTokens mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestVllmHTTPParser_Claims(t *testing.T) {
	parser := NewVllmHTTPParser()
	got := parser.Claims()
	want := fwkrh.Claims{
		Paths:     []string{generatePathSuffix},
		Protocols: []v1.AppProtocol{v1.AppProtocolH2C, v1.AppProtocolHTTP},
	}

	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Claims() mismatch (-want +got):\n%s", diff)
	}
}

func TestVllmHTTPParser_RequestStreamUsage(t *testing.T) {
	includeUsage := map[string]any{"include_usage": true}
	tests := []struct {
		name        string
		path        string
		payload     fwkrequest.MarshalablePayload
		want        map[string]any
		wantChanged bool
	}{
		{
			name:        "generate_stream",
			path:        "/inference/v1/generate",
			payload:     fwkrequest.PayloadMap{"token_ids": []any{1, 2}, "stream": true},
			want:        map[string]any{"token_ids": []any{1, 2}, "stream": true, "stream_options": includeUsage},
			wantChanged: true,
		},
		{
			name:    "generate_without_stream",
			path:    "/inference/v1/generate",
			payload: fwkrequest.PayloadMap{"token_ids": []any{1, 2}},
			want:    map[string]any{"token_ids": []any{1, 2}},
		},
		{
			name:    "continuous_usage_only",
			path:    "/inference/v1/generate",
			payload: fwkrequest.PayloadMap{"stream": true, "stream_options": map[string]any{"continuous_usage_stats": true}},
			want:    map[string]any{"stream": true, "stream_options": map[string]any{"continuous_usage_stats": true}},
		},
		{
			name:    "stream_options_not_an_object",
			path:    "/inference/v1/generate",
			payload: fwkrequest.PayloadMap{"stream": true, "stream_options": "x"},
			want:    map[string]any{"stream": true, "stream_options": "x"},
		},
		{
			name:    "other_path",
			path:    "/v1/completions",
			payload: fwkrequest.PayloadMap{"stream": true},
			want:    map[string]any{"stream": true},
		},
		{
			name:    "client_asked_for_usage",
			path:    "/inference/v1/generate",
			payload: fwkrequest.PayloadMap{"stream": true, "stream_options": map[string]any{"include_usage": true}},
			want:    map[string]any{"stream": true, "stream_options": map[string]any{"include_usage": true}},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, changed := NewVllmHTTPParser().RequestStreamUsage(tt.path, tt.payload)
			if changed != tt.wantChanged {
				t.Errorf("RequestStreamUsage() changed = %v, want %v", changed, tt.wantChanged)
			}
			m, ok := got.(fwkrequest.PayloadMap)
			if !ok {
				t.Fatalf("RequestStreamUsage() payload = %T, want PayloadMap", got)
			}
			if diff := cmp.Diff(tt.want, map[string]any(m)); diff != "" {
				t.Errorf("RequestStreamUsage() payload mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestVllmHTTPParser_ParseResponse_GenerateStreamUsage(t *testing.T) {
	chunk := []byte("data: {\"request_id\":\"r\",\"output_mode\":\"tokens\",\"choices\":[],\"usage\":{\"prompt_tokens\":2,\"completion_tokens\":1,\"total_tokens\":3}}\n\ndata: [DONE]\n\n")
	got, err := NewVllmHTTPParser().ParseResponse(context.Background(), chunk, map[string]string{"content-type": "text/event-stream"}, true)
	if err != nil {
		t.Fatalf("ParseResponse() error = %v", err)
	}
	if got == nil || got.Usage == nil {
		t.Fatal("ParseResponse() did not read usage from the final generate frame")
	}
	if got.Usage.PromptTokens != 2 || got.Usage.CompletionTokens != 1 {
		t.Errorf("ParseResponse() usage = %+v, want 2 prompt and 1 completion tokens", got.Usage)
	}
}

func TestVllmHTTPParser_ParseRequest_PlaceholderRangeBounds(t *testing.T) {
	t.Parallel()
	p, hdrs, maxS := NewVllmHTTPParser(), map[string]string{":path": "/inference/v1/generate"}, strconv.Itoa(math.MaxInt)
	const wantErr = "invalid generate request: mm_placeholders entries must have non-negative offset, positive length, and representable end"
	type route struct{ name, fields string }
	routes := []route{
		{"canonical", `"token_ids":[1,2,3]`},
		{"decimal", `"token_ids":[1.0,2.0,3.0]`},
		{"repeated_key", `"token_ids":[4],"token_ids":[1,2,3]`},
	}
	for _, r := range append(routes, route{"fallback_empty", `"token_ids":[]`}) {
		for _, tc := range []struct{ name, ph string }{
			{"negative_offset", `{"offset":-1,"length":2}`}, {"zero_length", `{"offset":0,"length":0}`}, {"negative_length", `{"offset":0,"length":-1}`},
			{"missing_length", `{"offset":0}`}, {"null_entry", `null`},
			{"offset_one_max_int_length", `{"offset":1,"length":` + maxS + `}`}, {"max_int_offset_length_one", `{"offset":` + maxS + `,"length":1}`},
		} {
			t.Run("reject_"+r.name+"_"+tc.name, func(t *testing.T) {
				body := `{` + r.fields + `,"features":{"mm_hashes":{"image":["h1"]},"mm_placeholders":{"image":[` + tc.ph + `]}}}`
				if _, err := p.ParseRequest(t.Context(), []byte(body), hdrs); err == nil || !strings.Contains(err.Error(), wantErr) {
					t.Fatalf("ParseRequest() err = %v, want %q", err, wantErr)
				}
			})
		}
	}
	for _, r := range routes {
		for _, tc := range []struct {
			name   string
			off, n int
		}{{"zero_max", 0, math.MaxInt}, {"one_max_minus_one", 1, math.MaxInt - 1}, {"max_minus_one_one", math.MaxInt - 1, 1}} {
			t.Run("accept_"+r.name+"_"+tc.name, func(t *testing.T) {
				body := `{` + r.fields + `,"features":{"mm_hashes":{"image":["h1"]},"mm_placeholders":{"image":[{"offset":` + strconv.Itoa(tc.off) + `,"length":` + strconv.Itoa(tc.n) + `}]}}}`
				res, err := p.ParseRequest(t.Context(), []byte(body), hdrs)
				if err != nil || res.Body.Generate.Features == nil || cmp.Diff(map[string][]kvblock.PlaceholderRange{"image": {{Offset: tc.off, Length: tc.n}}}, res.Body.Generate.Features.MMPlaceholders) != "" {
					t.Fatalf("ParseRequest() = (%+v, %v), want placeholder (%d,%d)", res, err, tc.off, tc.n)
				}
				if diff := cmp.Diff([]uint32{1, 2, 3}, res.Body.Generate.TokenIDs); diff != "" {
					t.Fatalf("token IDs mismatch (-want +got):\n%s", diff)
				}
			})
		}
	}
}
