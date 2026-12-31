/*
Copyright 2025 The Kubernetes Authors.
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
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"mime/multipart"
	"net/textproto"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/cespare/xxhash/v2"
	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"k8s.io/utils/ptr"
	v1 "sigs.k8s.io/gateway-api-inference-extension/api/v1"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwkplugins "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins"
)

var (
	benchmarkOpenAIParseResult *fwkrh.ParseResult
	benchmarkOpenAIPayload     []byte
)

func makeOpenAITokenArrayBody(tokenCount int) []byte {
	tokens := strings.Repeat("12345,", tokenCount-1) + "12345"
	return []byte(`{"model":"test","prompt":[` + tokens + `],"max_tokens":1}`)
}

func benchmarkOpenAIRequestParsing(b *testing.B, rewrite bool) {
	parser := NewOpenAIParser()
	headers := map[string]string{":path": "/v1/completions"}
	cases := []struct {
		name string
		body []byte
	}{
		{name: "String/24KiB", body: []byte(`{"model":"test","prompt":"` + strings.Repeat("a", 24*1024) + `","max_tokens":1}`)},
		{name: "TokenIDs/4K", body: makeOpenAITokenArrayBody(4 * 1024)},
		{name: "TokenIDs/32K", body: makeOpenAITokenArrayBody(32 * 1024)},
		{name: "TokenIDs/256K", body: makeOpenAITokenArrayBody(256 * 1024)},
		{name: "TokenIDs/1M", body: makeOpenAITokenArrayBody(1_000_000)},
	}

	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(len(tc.body)))
			for b.Loop() {
				result, err := parser.ParseRequest(context.Background(), tc.body, headers)
				if err != nil {
					b.Fatal(err)
				}
				if !rewrite {
					benchmarkOpenAIParseResult = result
					continue
				}
				payload := result.Body.Payload.(request.MarshalablePayload)
				rewritten, err := parser.RewriteModelName(payload, "backend-model")
				if err != nil {
					b.Fatal(err)
				}
				benchmarkOpenAIPayload, err = rewritten.Marshal()
				if err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkOpenAIParser_ParseRequest(b *testing.B) {
	benchmarkOpenAIRequestParsing(b, false)
}

func BenchmarkOpenAIParser_ParseRequestAndRewrite(b *testing.B) {
	benchmarkOpenAIRequestParsing(b, true)
}

func TestNewOpenAIParser(t *testing.T) {
	parser := NewOpenAIParser()

	expectedName := fwkplugin.TypedName{
		Type: OpenAIParserType,
		Name: OpenAIParserType,
	}

	if diff := cmp.Diff(expectedName, parser.TypedName()); diff != "" {
		t.Errorf("TypedName() mismatch (-want +got):\n%s", diff)
	}
}

func TestOpenAIParser_RewritePriority(t *testing.T) {
	tests := []struct {
		name        string
		ctx         fwkrh.PriorityRewriteContext
		want        map[string]any
		wantMutated bool
		payload     request.MarshalablePayload
	}{
		{
			name:        "strips client priority and writes resolved priority",
			payload:     request.PayloadMap{"model": "test", "priority": 100},
			want:        map[string]any{"model": "test", "priority": 2},
			wantMutated: true,
		},
		{
			name:        "writes priority when none supplied",
			payload:     request.PayloadMap{"model": "test"},
			want:        map[string]any{"model": "test", "priority": 2},
			wantMutated: true,
		},
		{
			name:    "negates priority for vllm target",
			payload: request.PayloadMap{"model": "test"},
			ctx: fwkrh.PriorityRewriteContext{TargetEndpoint: &fwkdl.EndpointMetadata{
				Labels: map[string]string{fwkplugins.EngineTypeLabelKey: "vllm"},
			}},
			want:        map[string]any{"model": "test", "priority": -2},
			wantMutated: true,
		},
		{
			name:    "ignores legacy GAIE vllm target label",
			payload: request.PayloadMap{"model": "test"},
			ctx: fwkrh.PriorityRewriteContext{TargetEndpoint: &fwkdl.EndpointMetadata{
				Labels: map[string]string{"inference.networking.k8s.io/engine-type": "vllm"},
			}},
			want:        map[string]any{"model": "test", "priority": 2},
			wantMutated: true,
		},
		{
			name:        "leaves decisions request unchanged",
			payload:     request.PayloadMap{"model": "test", "priority": 100},
			ctx:         fwkrh.PriorityRewriteContext{RequestPath: "/v1/decisions"},
			want:        map[string]any{"model": "test", "priority": 100},
			wantMutated: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, mutated, err := NewOpenAIParser().RewritePriority(tt.ctx, tt.payload, 2)
			if err != nil {
				t.Fatalf("RewritePriority() error = %v", err)
			}
			if mutated != tt.wantMutated {
				t.Errorf("RewritePriority() mutated = %v, want %v", mutated, tt.wantMutated)
			}
			m, ok := got.(request.PayloadMap)
			if !ok {
				t.Fatalf("RewritePriority() payload = %T, want PayloadMap", got)
			}
			if diff := cmp.Diff(tt.want, map[string]any(m)); diff != "" {
				t.Errorf("RewritePriority() payload mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestOpenAIParser_RequestStreamUsage(t *testing.T) {
	includeUsage := map[string]any{reqcommon.FieldIncludeUsage: true}
	tests := []struct {
		name        string
		path        string
		payload     request.MarshalablePayload
		want        map[string]any
		wantChanged bool
	}{
		{
			name:        "chat completions stream",
			path:        "/v1/chat/completions",
			payload:     request.PayloadMap{"model": "m", "stream": true},
			want:        map[string]any{"model": "m", "stream": true, "stream_options": includeUsage},
			wantChanged: true,
		},
		{
			name:        "completions stream",
			path:        "/v1/completions",
			payload:     request.PayloadMap{"model": "m", "stream": true},
			want:        map[string]any{"model": "m", "stream": true, "stream_options": includeUsage},
			wantChanged: true,
		},
		{
			name:    "non-streaming chat completions",
			path:    "/v1/chat/completions",
			payload: request.PayloadMap{"model": "m"},
			want:    map[string]any{"model": "m"},
		},
		{
			name:    "client asked for usage",
			path:    "/v1/chat/completions",
			payload: request.PayloadMap{"stream": true, "stream_options": includeUsage},
			want:    map[string]any{"stream": true, "stream_options": includeUsage},
		},
		{
			name:    "responses stream",
			path:    "/v1/responses",
			payload: request.PayloadMap{"stream": true},
			want:    map[string]any{"stream": true},
		},
		{
			name:    "chat render",
			path:    "/v1/chat/completions/render",
			payload: request.PayloadMap{"stream": true},
			want:    map[string]any{"stream": true},
		},
		{
			name:    "responses_render",
			path:    "/v1/responses/render",
			payload: request.PayloadMap{"stream": true},
			want:    map[string]any{"stream": true},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, changed := NewOpenAIParser().RequestStreamUsage(tt.path, tt.payload)
			if changed != tt.wantChanged {
				t.Errorf("RequestStreamUsage() changed = %v, want %v", changed, tt.wantChanged)
			}
			m, ok := got.(request.PayloadMap)
			if !ok {
				t.Fatalf("RequestStreamUsage() payload = %T, want PayloadMap", got)
			}
			if diff := cmp.Diff(tt.want, map[string]any(m)); diff != "" {
				t.Errorf("RequestStreamUsage() payload mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// The option reaches the forwarded bytes once the parsed payload is repackaged,
// and the fields the parser keeps raw are forwarded as sent.
func TestOpenAIParser_RequestStreamUsageRepackages(t *testing.T) {
	for _, tc := range []struct {
		path      string
		body      string
		rawField  string
		wantField any
	}{
		{
			path:      "/v1/chat/completions",
			body:      `{"model":"m","stream":true,"stream_options":{"include_obfuscation":false},"messages":[{"role":"user","content":"hi"}]}`,
			rawField:  "messages",
			wantField: []any{map[string]any{"role": "user", "content": "hi"}},
		},
		{
			path:      "/v1/completions",
			body:      `{"model":"m","stream":true,"stream_options":{"include_obfuscation":false},"prompt":"hi"}`,
			rawField:  "prompt",
			wantField: "hi",
		},
	} {
		t.Run(tc.path, func(t *testing.T) {
			parser := NewOpenAIParser()
			headers := map[string]string{":path": tc.path}
			result, err := parser.ParseRequest(context.Background(), []byte(tc.body), headers)
			if err != nil {
				t.Fatalf("ParseRequest() error = %v", err)
			}
			payload, ok := result.Body.Payload.(request.MarshalablePayload)
			if !ok {
				t.Fatalf("payload = %T, want MarshalablePayload", result.Body.Payload)
			}
			if _, changed := parser.RequestStreamUsage(tc.path, payload); !changed {
				t.Fatal("RequestStreamUsage() changed = false, want true")
			}
			result.Body.Mutated = true
			marshaler, ok := result.Body.WirePayload().(request.Marshaler)
			if !ok {
				t.Fatalf("wire payload = %T, want Marshaler", result.Body.WirePayload())
			}
			out, err := marshaler.Marshal()
			if err != nil {
				t.Fatalf("Marshal() error = %v", err)
			}
			var forwarded map[string]any
			if err := json.Unmarshal(out, &forwarded); err != nil {
				t.Fatalf("forwarded body is not JSON: %v", err)
			}
			want := map[string]any{"include_obfuscation": false, "include_usage": true}
			if diff := cmp.Diff(want, forwarded["stream_options"]); diff != "" {
				t.Errorf("forwarded stream_options mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(tc.wantField, forwarded[tc.rawField]); diff != "" {
				t.Errorf("forwarded %s mismatch (-want +got):\n%s", tc.rawField, diff)
			}
		})
	}
}

func TestOpenAIParserPluginFactory(t *testing.T) {
	plugin, err := OpenAIParserPluginFactory("test", nil, nil)
	if err != nil {
		t.Fatalf("OpenAIParserPluginFactory() error = %v", err)
	}
	parser, ok := plugin.(*OpenAIParser)
	if !ok {
		t.Fatalf("OpenAIParserPluginFactory() = %T, want *OpenAIParser", plugin)
	}
	got, _, err := parser.RewritePriority(fwkrh.PriorityRewriteContext{}, request.PayloadMap{"model": "test"}, 2)
	if err != nil {
		t.Fatalf("RewritePriority() error = %v", err)
	}
	m := got.(request.PayloadMap)
	if gotPriority := m["priority"]; gotPriority != 2 {
		t.Errorf("priority = %v, want 2", gotPriority)
	}
}

func TestOpenAIParser_ParseRequest(t *testing.T) {
	parser := NewOpenAIParser()

	tests := []struct {
		name    string
		headers map[string]string
		body    map[string]any
		want    *request.InferenceRequestBody
		wantErr bool
	}{
		{
			name:    "completions request body",
			headers: map[string]string{":path": "/v1/completions"},
			body: map[string]any{
				"model":  "test",
				"prompt": "test prompt",
			},
			want: &request.InferenceRequestBody{
				Completions: &request.CompletionsRequest{
					Prompt: request.Prompt{Raw: "test prompt"},
				},
				Payload: request.PayloadMap{
					"model":  "test",
					"prompt": "test prompt",
				},
			},
		},
		{
			name:    "stream flag that is not a boolean is rejected",
			headers: map[string]string{":path": "/v1/completions"},
			body: map[string]any{
				"model":  "test",
				"prompt": "test prompt",
				"stream": "true",
			},
			wantErr: true,
		},
		{
			name:    "completions request with array of strings prompt",
			headers: map[string]string{":path": "/v1/completions"},
			body: map[string]any{
				"model":  "test",
				"prompt": []any{"Why is the sky blue?"},
			},
			want: &request.InferenceRequestBody{
				Completions: &request.CompletionsRequest{
					Prompt: request.Prompt{Strings: []string{"Why is the sky blue?"}},
				},
				Payload: request.PayloadMap{
					"model":  "test",
					"prompt": []any{"Why is the sky blue?"},
				},
			},
		},
		{
			name:    "completions request with multiple strings in prompt array",
			headers: map[string]string{":path": "/v1/completions"},
			body: map[string]any{
				"model":  "test",
				"prompt": []any{"prompt1", "prompt2"},
			},
			want: &request.InferenceRequestBody{
				Completions: &request.CompletionsRequest{
					Prompt: request.Prompt{Strings: []string{"prompt1", "prompt2"}},
				},
				Payload: request.PayloadMap{
					"model":  "test",
					"prompt": []any{"prompt1", "prompt2"},
				},
			},
		},
		{
			name:    "completions request with token IDs",
			headers: map[string]string{":path": "/v1/completions"},
			body: map[string]any{
				"model":  "test",
				"prompt": []any{1, 2, 3},
			},
			want: &request.InferenceRequestBody{
				Completions: &request.CompletionsRequest{
					Prompt: request.Prompt{TokenIDs: [][]uint32{{1, 2, 3}}},
				},
				Payload: request.PayloadMap{
					"model":  "test",
					"prompt": json.RawMessage(`[1,2,3]`),
				},
			},
		},
		{
			name:    "completions request with empty string array prompt rejected",
			headers: map[string]string{":path": "/v1/completions"},
			body: map[string]any{
				"model":  "test",
				"prompt": []any{},
			},
			wantErr: true,
		},
		{
			name:    "chat completions request body",
			headers: map[string]string{":path": "/v1/chat/completions"},
			body: map[string]any{
				"model": "test",
				"messages": []any{
					map[string]any{
						"role": "system", "content": "this is a system message",
					},
					map[string]any{
						"role": "user", "content": "hello",
					},
				},
			},
			want: &request.InferenceRequestBody{
				ChatCompletions: (&request.ChatCompletionsRequest{}).WithMessages([]request.Message{
					{Role: "system", Content: request.Content{Raw: "this is a system message"}},
					{Role: "user", Content: request.Content{Raw: "hello"}},
				}),
				Payload: request.PayloadMap{
					"model": "test",
					"messages": []any{
						map[string]any{
							"role": "system", "content": "this is a system message",
						},
						map[string]any{
							"role": "user", "content": "hello",
						},
					},
				},
			},
		},
		{
			name:    "chat completions request body with assistant tool calls",
			headers: map[string]string{":path": "/v1/chat/completions"},
			body: map[string]any{
				"model": "test",
				"messages": []any{
					map[string]any{
						"role":    "user",
						"content": "List files",
					},
					map[string]any{
						"role":    "assistant",
						"content": "Reflection.",
						"tool_calls": []any{
							map[string]any{
								"id":   "chatcmpl-tool-1",
								"type": "function",
								"function": map[string]any{
									"name":      "bash",
									"arguments": `{"command":"ls -la"}`,
								},
							},
						},
					},
				},
			},
			want: &request.InferenceRequestBody{
				ChatCompletions: (&request.ChatCompletionsRequest{}).WithMessages([]request.Message{
					{Role: "user", Content: request.Content{Raw: "List files"}},
					{
						Role:    "assistant",
						Content: request.Content{Raw: "Reflection."},
						ToolCalls: []json.RawMessage{
							json.RawMessage(`{"function":{"arguments":"{\"command\":\"ls -la\"}","name":"bash"},"id":"chatcmpl-tool-1","type":"function"}`),
						},
					},
				}),
				Payload: request.PayloadMap{
					"model": "test",
					"messages": []any{
						map[string]any{"role": "user", "content": "List files"},
						map[string]any{
							"role":    "assistant",
							"content": "Reflection.",
							"tool_calls": []any{
								map[string]any{
									"id":   "chatcmpl-tool-1",
									"type": "function",
									"function": map[string]any{
										"name":      "bash",
										"arguments": `{"command":"ls -la"}`,
									},
								},
							},
						},
					},
				},
			},
		},
		{
			name:    "chat completions render sub-path",
			headers: map[string]string{":path": "/v1/chat/completions/render"},
			body: map[string]any{
				"model":    "test",
				"messages": []any{map[string]any{"role": "user", "content": "hi"}},
			},
			want: &request.InferenceRequestBody{
				ChatCompletions: (&request.ChatCompletionsRequest{}).WithMessages([]request.Message{{Role: "user", Content: request.Content{Raw: "hi"}}}),
				Payload: request.PayloadMap{
					"model":    "test",
					"messages": []any{map[string]any{"role": "user", "content": "hi"}},
				},
			},
		},
		{
			name:    "chat completions render sub-path with trailing slash",
			headers: map[string]string{":path": "/v1/chat/completions/render/"},
			body: map[string]any{
				"model":    "test",
				"messages": []any{map[string]any{"role": "user", "content": "hi"}},
			},
			want: &request.InferenceRequestBody{
				ChatCompletions: (&request.ChatCompletionsRequest{}).WithMessages([]request.Message{{Role: "user", Content: request.Content{Raw: "hi"}}}),
				Payload: request.PayloadMap{
					"model":    "test",
					"messages": []any{map[string]any{"role": "user", "content": "hi"}},
				},
			},
		},
		{
			name:    "completions render sub-path",
			headers: map[string]string{":path": "/v1/completions/render"},
			body: map[string]any{
				"model":  "test",
				"prompt": "render this",
			},
			want: &request.InferenceRequestBody{
				Completions: &request.CompletionsRequest{
					Prompt: request.Prompt{Raw: "render this"},
				},
				Payload: request.PayloadMap{
					"model":  "test",
					"prompt": "render this",
				},
			},
		},
		{
			name:    "responses_render_sub_path",
			headers: map[string]string{":path": "/v1/responses/render"},
			body: map[string]any{
				"model": "test",
				"input": "hi",
			},
		},
		{
			name:    "responses_render_sub_path_with_trailing_slash",
			headers: map[string]string{":path": "/v1/responses/render/"},
			body: map[string]any{
				"model": "test",
				"input": "hi",
			},
		},
		{
			name:    "chat completions render sub-path with multimodal content",
			headers: map[string]string{":path": "/v1/chat/completions/render"},
			body: map[string]any{
				"model": "test",
				"messages": []any{
					map[string]any{
						"role": "user",
						"content": []any{
							map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64,abc"}},
							map[string]any{"type": "text", "text": "describe"},
						},
					},
				},
			},
			want: &request.InferenceRequestBody{
				ChatCompletions: (&request.ChatCompletionsRequest{}).WithMessages([]request.Message{
					{Role: "user", Content: request.Content{Structured: []request.ContentBlock{
						{Type: "image_url", ImageURL: request.ImageBlock{URL: "data:image/png;base64,abc"}},
						{Type: "text", Text: "describe"},
					}}},
				}),
				Payload: request.PayloadMap{
					"model": "test",
					"messages": []any{
						map[string]any{
							"role": "user",
							"content": []any{
								map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64,abc"}},
								map[string]any{"type": "text", "text": "describe"},
							},
						},
					},
				},
			},
		},
		{
			name:    "chat completions request body with multi-modal content",
			headers: map[string]string{":path": "/v1/chat/completions"},
			body: map[string]any{
				"model": "test",
				"messages": []any{
					map[string]any{
						"role": "system",
						"content": []map[string]any{
							{
								"type": "text",
								"text": "Describe this image in one sentence.",
							},
						},
					},
					map[string]any{
						"role": "user",
						"content": []map[string]any{
							{
								"type": "image_url",
								"image_url": map[string]any{
									"url": "https://example.com/images/dui.jpg.",
								},
							},
						},
					},
				},
			},
			want: &request.InferenceRequestBody{
				ChatCompletions: (&request.ChatCompletionsRequest{}).WithMessages([]request.Message{
					{Role: "system", Content: request.Content{
						Structured: []request.ContentBlock{
							{
								Text: "Describe this image in one sentence.",
								Type: "text",
							},
						},
					}},
					{Role: "user", Content: request.Content{
						Structured: []request.ContentBlock{
							{
								Type:     "image_url",
								ImageURL: request.ImageBlock{URL: "https://example.com/images/dui.jpg."},
							},
						},
					}},
				}),
				Payload: request.PayloadMap{
					"model": "test",
					"messages": []any{
						map[string]any{
							"role": "system",
							"content": []any{
								map[string]any{
									"type": "text",
									"text": "Describe this image in one sentence.",
								},
							},
						},
						map[string]any{
							"role": "user",
							"content": []any{map[string]any{
								"type": "image_url",
								"image_url": map[string]any{
									"url": "https://example.com/images/dui.jpg.",
								},
							},
							},
						},
					},
				},
			},
		},
		{
			name:    "chat completions request body with audio and video content",
			headers: map[string]string{":path": "/v1/chat/completions"},
			body: map[string]any{
				"model": "test",
				"messages": []any{
					map[string]any{
						"role": "user",
						"content": []map[string]any{
							{
								"type": "input_audio",
								"input_audio": map[string]any{
									"data":   "base64data",
									"format": "wav",
								},
							},
							{
								"type": "video_url",
								"video_url": map[string]any{
									"url": "https://example.com/video.mp4",
								},
							},
						},
					},
				},
			},
			want: &request.InferenceRequestBody{
				ChatCompletions: (&request.ChatCompletionsRequest{}).WithMessages([]request.Message{
					{Role: "user", Content: request.Content{
						Structured: []request.ContentBlock{
							{
								Type:       "input_audio",
								InputAudio: request.AudioBlock{Data: "base64data", Format: "wav"},
							},
							{
								Type:     "video_url",
								VideoURL: request.VideoBlock{URL: "https://example.com/video.mp4"},
							},
						},
					}},
				}),
				Payload: request.PayloadMap{
					"model": "test",
					"messages": []any{
						map[string]any{
							"role": "user",
							"content": []any{
								map[string]any{
									"type": "input_audio",
									"input_audio": map[string]any{
										"data":   "base64data",
										"format": "wav",
									},
								},
								map[string]any{
									"type": "video_url",
									"video_url": map[string]any{
										"url": "https://example.com/video.mp4",
									},
								},
							},
						},
					},
				},
			},
		},
		{
			name:    "chat completions with all optional fields",
			headers: map[string]string{":path": "/v1/chat/completions"},
			body: map[string]any{
				"model": "test",
				"messages": []any{
					map[string]any{"role": "user", "content": "hello"},
				},
				"tools":                        []any{map[string]any{"type": "function"}},
				"modalities":                   []any{"text", "audio"},
				"documents":                    []any{map[string]any{"content": "doc"}},
				"chat_template":                "custom template",
				"return_assistant_tokens_mask": true,
				"continue_final_message":       true,
				"add_generation_prompt":        true,
				"chat_template_kwargs":         map[string]any{"key": "value"},
			},
			want: &request.InferenceRequestBody{
				ChatCompletions: (&request.ChatCompletionsRequest{
					Tools:                     []json.RawMessage{json.RawMessage(`{"type":"function"}`)},
					Modalities:                []string{"text", "audio"},
					Documents:                 []json.RawMessage{json.RawMessage(`{"content":"doc"}`)},
					ChatTemplate:              "custom template",
					ReturnAssistantTokensMask: true,
					ContinueFinalMessage:      true,
					AddGenerationPrompt:       true,
					ChatTemplateKWArgs:        map[string]any{"key": "value"},
				}).WithMessages([]request.Message{{Role: "user", Content: request.Content{Raw: "hello"}}}),
				Payload: request.PayloadMap{
					"model": "test",
					"messages": []any{
						map[string]any{"role": "user", "content": "hello"},
					},
					"tools":                        []any{map[string]any{"type": "function"}},
					"modalities":                   []any{"text", "audio"},
					"documents":                    []any{map[string]any{"content": "doc"}},
					"chat_template":                "custom template",
					"return_assistant_tokens_mask": true,
					"continue_final_message":       true,
					"add_generation_prompt":        true,
					"chat_template_kwargs":         map[string]any{"key": "value"},
				},
			},
		},
		{
			name:    "nil body",
			headers: map[string]string{":path": "/v1/completions"},
			body:    nil,
			wantErr: true,
		},
		{
			name:    "invalid prompt format",
			headers: map[string]string{":path": "/v1/completions"},
			body: map[string]any{
				"model":  "test",
				"prompt": 123,
			},
			wantErr: true,
		},
		{
			name:    "invalid messages format",
			headers: map[string]string{":path": "/v1/chat/completions"},
			body: map[string]any{
				"model":    "test",
				"messages": "invalid",
			},
			wantErr: true,
		},
		{
			name:    "neither prompt nor messages",
			headers: map[string]string{":path": "/v1/completions"},
			body: map[string]any{
				"model": "test",
			},
			wantErr: true,
		},
		{
			name:    "empty messages array",
			headers: map[string]string{":path": "/v1/chat/completions"},
			body: map[string]any{
				"model":    "test",
				"messages": []any{},
			},
			wantErr: true,
		},
		{
			name:    "message with non-string role",
			headers: map[string]string{":path": "/v1/chat/completions"},
			body: map[string]any{
				"model": "test",
				"messages": []any{
					map[string]any{"role": 123, "content": "hello"},
				},
			},
			wantErr: true,
		},
		{
			name:    "message with non-string content",
			headers: map[string]string{":path": "/v1/chat/completions"},
			body: map[string]any{
				"model": "test",
				"messages": []any{
					map[string]any{"role": "user", "content": 123},
				},
			},
			wantErr: true,
		},
		{
			name:    "invalid tools format",
			headers: map[string]string{":path": "/v1/chat/completions"},
			body: map[string]any{
				"model": "test",
				"messages": []any{
					map[string]any{"role": "user", "content": "hello"},
				},
				"tools": "invalid",
			},
			wantErr: true,
		},
		{
			name:    "invalid documents format",
			headers: map[string]string{":path": "/v1/chat/completions"},
			body: map[string]any{
				"model": "test",
				"messages": []any{
					map[string]any{"role": "user", "content": "hello"},
				},
				"documents": "invalid",
			},
			wantErr: true,
		},
		{
			name:    "invalid chat_template format",
			headers: map[string]string{":path": "/v1/chat/completions"},
			body: map[string]any{
				"model": "test",
				"messages": []any{
					map[string]any{"role": "user", "content": "hello"},
				},
				"chat_template": 123,
			},
			wantErr: true,
		},
		{
			name:    "invalid return_assistant_tokens_mask format",
			headers: map[string]string{":path": "/v1/chat/completions"},
			body: map[string]any{
				"model": "test",
				"messages": []any{
					map[string]any{"role": "user", "content": "hello"},
				},
				"return_assistant_tokens_mask": "invalid",
			},
			wantErr: true,
		},
		{
			name:    "invalid continue_final_message format",
			headers: map[string]string{":path": "/v1/chat/completions"},
			body: map[string]any{
				"model": "test",
				"messages": []any{
					map[string]any{"role": "user", "content": "hello"},
				},
				"continue_final_message": "invalid",
			},
			wantErr: true,
		},
		{
			name:    "invalid add_generation_prompt format",
			headers: map[string]string{":path": "/v1/chat/completions"},
			body: map[string]any{
				"model": "test",
				"messages": []any{
					map[string]any{"role": "user", "content": "hello"},
				},
				"add_generation_prompt": "invalid",
			},
			wantErr: true,
		},
		{
			name:    "invalid chat_template_kwargs format",
			headers: map[string]string{":path": "/v1/chat/completions"},
			body: map[string]any{
				"model": "test",
				"messages": []any{
					map[string]any{"role": "user", "content": "hello"},
				},
				"chat_template_kwargs": "invalid",
			},
			wantErr: true,
		},
		{
			name:    "completions request with cache_salt",
			headers: map[string]string{":path": "/v1/completions"},
			body: map[string]any{
				"model":      "test",
				"prompt":     "test prompt",
				"cache_salt": "Z3V2bmV3aGxza3ZubGFoZ3Zud3V3ZWZ2bmd0b3V2bnZmc2xpZ3RoZ2x2aQ==",
			},
			want: &request.InferenceRequestBody{
				Completions: &request.CompletionsRequest{
					Prompt:    request.Prompt{Raw: "test prompt"},
					CacheSalt: "Z3V2bmV3aGxza3ZubGFoZ3Zud3V3ZWZ2bmd0b3V2bnZmc2xpZ3RoZ2x2aQ==",
				},
				Payload: request.PayloadMap{
					"model":      "test",
					"prompt":     "test prompt",
					"cache_salt": "Z3V2bmV3aGxza3ZubGFoZ3Zud3V3ZWZ2bmd0b3V2bnZmc2xpZ3RoZ2x2aQ==",
				},
			},
		},
		{
			name:    "chat completions request with cache_salt",
			headers: map[string]string{":path": "/v1/chat/completions"},
			body: map[string]any{
				"model": "test",
				"messages": []any{
					map[string]any{
						"role": "system", "content": "this is a system message",
					},
					map[string]any{
						"role": "user", "content": "hello",
					},
				},
				"cache_salt": "Z3V2bmV3aGxza3ZubGFoZ3Zud3V3ZWZ2bmd0b3V2bnZmc2xpZ3RoZ2x2aQ==",
			},
			want: &request.InferenceRequestBody{
				ChatCompletions: (&request.ChatCompletionsRequest{
					CacheSalt: "Z3V2bmV3aGxza3ZubGFoZ3Zud3V3ZWZ2bmd0b3V2bnZmc2xpZ3RoZ2x2aQ==",
				}).WithMessages([]request.Message{
					{Role: "system", Content: request.Content{Raw: "this is a system message"}},
					{Role: "user", Content: request.Content{Raw: "hello"}},
				}),
				Payload: request.PayloadMap{
					"model": "test",
					"messages": []any{
						map[string]any{
							"role": "system", "content": "this is a system message",
						},
						map[string]any{
							"role": "user", "content": "hello",
						},
					},
					"cache_salt": "Z3V2bmV3aGxza3ZubGFoZ3Zud3V3ZWZ2bmd0b3V2bnZmc2xpZ3RoZ2x2aQ==",
				},
			},
		},
		{
			name:    "responses request body",
			headers: map[string]string{":path": "/v1/responses"},
			body: map[string]any{
				"model":        "gpt-4o",
				"input":        "How do I check if a Python object is an instance of a class?",
				"instructions": "You are a coding assistant that talks like a pirate.",
			},
			want: &request.InferenceRequestBody{
				Responses: (&request.ResponsesRequest{}).
					WithInstructions("You are a coding assistant that talks like a pirate.").
					WithInput("How do I check if a Python object is an instance of a class?"),
				Payload: request.PayloadMap{
					"model":        "gpt-4o",
					"input":        "How do I check if a Python object is an instance of a class?",
					"instructions": "You are a coding assistant that talks like a pirate.",
				},
			},
		},
		{
			name:    "responses request with cache_salt",
			headers: map[string]string{":path": "/v1/responses"},
			body: map[string]any{
				"model":      "gpt-4o",
				"input":      "test input",
				"cache_salt": "abc123",
			},
			want: &request.InferenceRequestBody{
				Responses: (&request.ResponsesRequest{
					CacheSalt: "abc123",
				}).WithInput("test input"),
				Payload: request.PayloadMap{
					"model":      "gpt-4o",
					"input":      "test input",
					"cache_salt": "abc123",
				},
			},
		},
		{
			name:    "responses request missing input",
			headers: map[string]string{":path": "/v1/responses"},
			body: map[string]any{
				"model":        "gpt-4o",
				"instructions": "test instructions",
			},
			wantErr: true,
		},
		{
			name:    "text to speech request body",
			headers: map[string]string{":path": "/v1/audio/speech"},
			body: map[string]any{
				"model":           "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
				"input":           "Hello from llm-d.",
				"voice":           "default",
				"ref_audio":       "data:audio/wav;base64,UklGRg==",
				"ref_text":        "Hello.",
				"max_new_tokens":  128,
				"response_format": "wav",
			},
			want: &request.InferenceRequestBody{
				TextToSpeech: &request.TextToSpeechRequest{
					Input:    "Hello from llm-d.",
					RefText:  "Hello.",
					Voice:    "default",
					RefAudio: json.RawMessage(`"data:audio/wav;base64,UklGRg=="`),
				},
				MaxOutputTokens: ptr.To(int64(128)),
				Payload: request.PayloadMap{
					"model":           "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
					"input":           json.RawMessage(`"Hello from llm-d."`),
					"voice":           "default",
					"ref_audio":       "data:audio/wav;base64,UklGRg==",
					"ref_text":        "Hello.",
					"max_new_tokens":  json.Number("128"),
					"response_format": "wav",
				},
			},
		},
		{
			name:    "text to speech request with instructions",
			headers: map[string]string{":path": "/v1/audio/speech"},
			body: map[string]any{
				"model":        "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
				"input":        "Hello from llm-d.",
				"instructions": "Speak in a cheerful, upbeat radio-host voice.",
			},
			want: &request.InferenceRequestBody{
				TextToSpeech: &request.TextToSpeechRequest{
					Input:        "Hello from llm-d.",
					Instructions: "Speak in a cheerful, upbeat radio-host voice.",
				},
				Payload: request.PayloadMap{
					"model":        "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
					"input":        json.RawMessage(`"Hello from llm-d."`),
					"instructions": json.RawMessage(`"Speak in a cheerful, upbeat radio-host voice."`),
				},
			},
		},
		{
			name:    "text to speech request via prefix-mounted path with stream",
			headers: map[string]string{":path": "/openai/v1/audio/speech"},
			body: map[string]any{
				"model":  "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
				"input":  "Stream this response.",
				"voice":  "ryan",
				"stream": true,
			},
			want: &request.InferenceRequestBody{
				TextToSpeech: &request.TextToSpeechRequest{
					Input: "Stream this response.",
					Voice: "ryan",
				},
				Payload: request.PayloadMap{
					"model":  "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
					"input":  json.RawMessage(`"Stream this response."`),
					"voice":  "ryan",
					"stream": true,
				},
				Stream: true,
			},
		},
		{
			name:    "text to speech request with SSE stream format",
			headers: map[string]string{":path": "/v1/audio/speech"},
			body: map[string]any{
				"model":           "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
				"input":           "Stream this response as SSE.",
				"stream":          false,
				"stream_format":   "sse",
				"response_format": "pcm",
			},
			want: &request.InferenceRequestBody{
				TextToSpeech: &request.TextToSpeechRequest{
					Input: "Stream this response as SSE.",
				},
				Payload: request.PayloadMap{
					"model":           "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
					"input":           json.RawMessage(`"Stream this response as SSE."`),
					"stream":          false,
					"stream_format":   "sse",
					"response_format": "pcm",
				},
				Stream: true,
			},
		},
		{
			name:    "text to speech request with raw audio stream format",
			headers: map[string]string{":path": "/v1/audio/speech"},
			body: map[string]any{
				"model":           "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
				"input":           "Stream this response as raw audio.",
				"stream":          false,
				"stream_format":   "audio",
				"response_format": "wav",
			},
			want: &request.InferenceRequestBody{
				TextToSpeech: &request.TextToSpeechRequest{
					Input: "Stream this response as raw audio.",
				},
				Payload: request.PayloadMap{
					"model":           "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
					"input":           json.RawMessage(`"Stream this response as raw audio."`),
					"stream":          false,
					"stream_format":   "audio",
					"response_format": "wav",
				},
				Stream: true,
			},
		},
		{
			name:    "text to speech request with stream and raw audio stream format",
			headers: map[string]string{":path": "/v1/audio/speech"},
			body: map[string]any{
				"model":           "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
				"input":           "Stream this response.",
				"stream":          true,
				"stream_format":   "audio",
				"response_format": "pcm",
			},
			want: &request.InferenceRequestBody{
				TextToSpeech: &request.TextToSpeechRequest{
					Input: "Stream this response.",
				},
				Payload: request.PayloadMap{
					"model":           "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
					"input":           json.RawMessage(`"Stream this response."`),
					"stream":          true,
					"stream_format":   "audio",
					"response_format": "pcm",
				},
				Stream: true,
			},
		},
		{
			name:    "text to speech request with empty input",
			headers: map[string]string{":path": "/v1/audio/speech"},
			body: map[string]any{
				"model": "test",
				"input": "",
			},
			want: &request.InferenceRequestBody{
				TextToSpeech: &request.TextToSpeechRequest{},
				Payload: request.PayloadMap{
					"model": "test",
					"input": json.RawMessage(`""`),
				},
			},
		},
		{
			name:    "text to speech request missing input",
			headers: map[string]string{":path": "/v1/audio/speech"},
			body: map[string]any{
				"model": "test",
			},
			wantErr: true,
		},
		{
			name:    "text to speech request with non-string input",
			headers: map[string]string{":path": "/v1/audio/speech"},
			body: map[string]any{
				"model": "test",
				"input": []any{"not", "supported"},
			},
			wantErr: true,
		},
		{
			name:    "audio generate request body",
			headers: map[string]string{":path": "/v1/audio/generate"},
			body: map[string]any{
				"model":           "stabilityai/stable-audio-open-1.0",
				"input":           "a dog barking in the rain",
				"audio_length":    5.0,
				"response_format": "wav",
			},
			want: &request.InferenceRequestBody{
				AudioGenerate: &request.AudioGenerateRequest{
					Input: "a dog barking in the rain",
				},
				Payload: request.PayloadMap{
					"model":           "stabilityai/stable-audio-open-1.0",
					"input":           "a dog barking in the rain",
					"audio_length":    json.Number("5"),
					"response_format": "wav",
				},
			},
		},
		{
			name:    "audio generate request with stream_format is not treated as streaming",
			headers: map[string]string{":path": "/v1/audio/generate"},
			body: map[string]any{
				"model":         "stabilityai/stable-audio-open-1.0",
				"input":         "a dog barking in the rain",
				"stream_format": "audio",
			},
			want: &request.InferenceRequestBody{
				AudioGenerate: &request.AudioGenerateRequest{
					Input: "a dog barking in the rain",
				},
				Payload: request.PayloadMap{
					"model":         "stabilityai/stable-audio-open-1.0",
					"input":         "a dog barking in the rain",
					"stream_format": "audio",
				},
				Stream: false,
			},
		},
		{
			name:    "audio generate request missing input",
			headers: map[string]string{":path": "/v1/audio/generate"},
			body: map[string]any{
				"model": "test",
			},
			wantErr: true,
		},
		{
			name:    "audio generate request with non-string input",
			headers: map[string]string{":path": "/v1/audio/generate"},
			body: map[string]any{
				"model": "test",
				"input": []any{"not", "supported"},
			},
			wantErr: true,
		},
		{
			name:    "audio generate request with negative prompt",
			headers: map[string]string{":path": "/v1/audio/generate"},
			body: map[string]any{
				"model":           "stabilityai/stable-audio-open-1.0",
				"input":           "a dog barking in the rain",
				"negative_prompt": "silence",
			},
			want: &request.InferenceRequestBody{
				AudioGenerate: &request.AudioGenerateRequest{
					Input:          "a dog barking in the rain",
					NegativePrompt: "silence",
				},
				Payload: request.PayloadMap{
					"model":           "stabilityai/stable-audio-open-1.0",
					"input":           "a dog barking in the rain",
					"negative_prompt": "silence",
				},
			},
		},
		{
			name:    "audio generate request with non-string negative prompt",
			headers: map[string]string{":path": "/v1/audio/generate"},
			body: map[string]any{
				"model":           "test",
				"input":           "hello",
				"negative_prompt": 42,
			},
			wantErr: true,
		},
		{
			name:    "text to speech request with non-string cache_salt",
			headers: map[string]string{":path": "/v1/audio/speech"},
			body: map[string]any{
				"model":      "test",
				"input":      "hello",
				"cache_salt": 42,
			},
			wantErr: true,
		},
		{
			name:    "text to speech request with non-string instructions",
			headers: map[string]string{":path": "/v1/audio/speech"},
			body: map[string]any{
				"model":        "test",
				"input":        "hello",
				"instructions": 42,
			},
			wantErr: true,
		},
		{
			name:    "text to speech request with ref_text",
			headers: map[string]string{":path": "/v1/audio/speech"},
			body: map[string]any{
				"model":    "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
				"input":    "Hello from llm-d.",
				"ref_text": "This is the reference clip.",
			},
			want: &request.InferenceRequestBody{
				TextToSpeech: &request.TextToSpeechRequest{
					Input:   "Hello from llm-d.",
					RefText: "This is the reference clip.",
				},
				Payload: request.PayloadMap{
					"model":    "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
					"input":    json.RawMessage(`"Hello from llm-d."`),
					"ref_text": "This is the reference clip.",
				},
			},
		},
		{
			name:    "text to speech request with non-string ref_text",
			headers: map[string]string{":path": "/v1/audio/speech"},
			body: map[string]any{
				"model":    "test",
				"input":    "hello",
				"ref_text": 42,
			},
			wantErr: true,
		},
		// Path-based detection tests
		{
			name:    "conversations API via path",
			headers: map[string]string{":path": "/v1/conversations"},
			body: map[string]any{
				"model": "gpt-4o",
				"items": []map[string]any{
					{"type": "message", "role": "user", "content": "Hello"},
				},
			},
			want: &request.InferenceRequestBody{
				Conversations: &request.ConversationsRequest{
					Items: []request.ConversationItem{
						{Type: "message", Role: "user", Content: "Hello"},
					},
				},
				Payload: request.PayloadMap{
					"model": "gpt-4o",
					"items": []any{map[string]any{"type": "message", "role": "user", "content": "Hello"}},
				},
			},
		},
		{
			name:    "path from x-original-path header",
			headers: map[string]string{"x-original-path": "/v1/conversations"},
			body: map[string]any{
				"model": "gpt-4o",
				"items": []map[string]any{
					{"type": "message", "role": "user", "content": "Hello"},
				},
			},
			want: &request.InferenceRequestBody{
				Conversations: &request.ConversationsRequest{
					Items: []request.ConversationItem{
						{Type: "message", Role: "user", Content: "Hello"},
					},
				},
				Payload: request.PayloadMap{
					"model": "gpt-4o",
					"items": []any{
						map[string]any{"type": "message", "role": "user", "content": "Hello"},
					},
				},
			},
		},
		{
			name:    "defaults to completions API when no path header",
			headers: map[string]string{},
			body: map[string]any{
				"model":  "gpt-4o",
				"prompt": "test prompt",
			},
			want: &request.InferenceRequestBody{
				Completions: &request.CompletionsRequest{
					Prompt: request.Prompt{Raw: "test prompt"},
				},
				Payload: request.PayloadMap{
					"model":  "gpt-4o",
					"prompt": "test prompt",
				},
			},
		},
		{
			name:    "chat completions request body with stream",
			headers: map[string]string{":path": "/v1/chat/completions"},
			body: map[string]any{
				"model": "test",
				"messages": []any{
					map[string]any{"role": "user", "content": "hello"},
				},
				"stream": true,
			},
			want: &request.InferenceRequestBody{
				ChatCompletions: (&request.ChatCompletionsRequest{}).WithMessages([]request.Message{{Role: "user", Content: request.Content{Raw: "hello"}}}),
				Payload: request.PayloadMap{
					"model": "test",
					"messages": []any{
						map[string]any{"role": "user", "content": "hello"},
					},
					"stream": true,
				},
				Stream: true,
			},
		},
		// Embeddings API tests
		{
			name:    "embeddings request body with string input",
			headers: map[string]string{":path": "/v1/embeddings"},
			body: map[string]any{
				"model": "text-embedding-3-small",
				"input": "The food was delicious and the waiter...",
			},
			want: &request.InferenceRequestBody{
				Embeddings: &request.EmbeddingsRequest{
					Input: request.EmbeddingsInput{Raw: "The food was delicious and the waiter..."},
				},
				Payload: request.PayloadMap{
					"model": "text-embedding-3-small",
					"input": "The food was delicious and the waiter...",
				},
			},
		},
		{
			name:    "embeddings request body with array input",
			headers: map[string]string{":path": "/v1/embeddings"},
			body: map[string]any{
				"model": "text-embedding-3-small",
				"input": []any{"First document", "Second document"},
			},
			want: &request.InferenceRequestBody{
				Embeddings: &request.EmbeddingsRequest{
					Input: request.EmbeddingsInput{Strings: []string{"First document", "Second document"}},
				},
				Payload: request.PayloadMap{
					"model": "text-embedding-3-small",
					"input": []any{"First document", "Second document"},
				},
			},
		},
		{
			name:    "embeddings request with token IDs",
			headers: map[string]string{":path": "/v1/embeddings"},
			body: map[string]any{
				"model": "text-embedding-3-small",
				"input": []any{1, 2, 3},
			},
			want: &request.InferenceRequestBody{
				Embeddings: &request.EmbeddingsRequest{
					Input: request.EmbeddingsInput{TokenIDs: [][]uint32{{1, 2, 3}}},
				},
				Payload: request.PayloadMap{
					"model": "text-embedding-3-small",
					"input": json.RawMessage(`[1,2,3]`),
				},
			},
		},
		{
			name:    "embeddings request with cache_salt",
			headers: map[string]string{":path": "/v1/embeddings"},
			body: map[string]any{
				"model":      "text-embedding-3-small",
				"input":      "embed this text",
				"cache_salt": "embeddings-salt-123",
			},
			want: &request.InferenceRequestBody{
				Embeddings: &request.EmbeddingsRequest{
					Input:     request.EmbeddingsInput{Raw: "embed this text"},
					CacheSalt: "embeddings-salt-123",
				},
				Payload: request.PayloadMap{
					"model":      "text-embedding-3-small",
					"input":      "embed this text",
					"cache_salt": "embeddings-salt-123",
				},
			},
		},
		{
			name:    "embeddings API via x-original-path header",
			headers: map[string]string{"x-original-path": "/v1/embeddings"},
			body: map[string]any{
				"model": "text-embedding-3-small",
				"input": "text to embed",
			},
			want: &request.InferenceRequestBody{
				Embeddings: &request.EmbeddingsRequest{
					Input: request.EmbeddingsInput{Raw: "text to embed"},
				},
				Payload: request.PayloadMap{
					"model": "text-embedding-3-small",
					"input": "text to embed",
				},
			},
		},
		{
			name:    "embeddings request with messages",
			headers: map[string]string{":path": "/v1/embeddings"},
			body: map[string]any{
				"model": "nvidia/llama-nemotron-embed-vl-1b-v2",
				"messages": []any{map[string]any{"role": "user", "content": []any{
					map[string]any{"type": "image_url", "image_url": map[string]any{"url": "https://example.com/page.png"}},
				}}},
			},
			want: &request.InferenceRequestBody{
				Embeddings: &request.EmbeddingsRequest{
					Messages: request.EmbeddingsMessages{{{Role: "user", Content: request.Content{Structured: []request.ContentBlock{
						{Type: "image_url", ImageURL: request.ImageBlock{URL: "https://example.com/page.png"}},
					}}}}},
				},
				Payload: request.PayloadMap{
					"model": "nvidia/llama-nemotron-embed-vl-1b-v2",
					"messages": []any{map[string]any{"role": "user", "content": []any{
						map[string]any{"type": "image_url", "image_url": map[string]any{"url": "https://example.com/page.png"}},
					}}},
				},
			},
		},
		{
			name:    "embeddings request with conversations as input",
			headers: map[string]string{":path": "/v1/embeddings"},
			body: map[string]any{
				"model": "nvidia/llama-nemotron-embed-vl-1b-v2",
				"input": []any{
					[]any{map[string]any{"role": "query", "content": "first"}},
					[]any{map[string]any{"role": "document", "content": "second"}},
				},
			},
			want: &request.InferenceRequestBody{
				Embeddings: &request.EmbeddingsRequest{
					Messages: request.EmbeddingsMessages{
						{{Role: "query", Content: request.Content{Raw: "first"}}},
						{{Role: "document", Content: request.Content{Raw: "second"}}},
					},
				},
				Payload: request.PayloadMap{
					"model": "nvidia/llama-nemotron-embed-vl-1b-v2",
					"input": []any{
						[]any{map[string]any{"role": "query", "content": "first"}},
						[]any{map[string]any{"role": "document", "content": "second"}},
					},
				},
			},
		},
		{
			name:    "embeddings request missing input",
			headers: map[string]string{":path": "/v1/embeddings"},
			body: map[string]any{
				"model": "text-embedding-3-small",
			},
			wantErr: true,
		},
		{
			name:    "embeddings request with empty messages",
			headers: map[string]string{":path": "/v1/embeddings"},
			body: map[string]any{
				"model":    "text-embedding-3-small",
				"messages": []any{},
			},
			wantErr: true,
		},
		{
			name:    "embeddings request with null input",
			headers: map[string]string{":path": "/v1/embeddings"},
			body: map[string]any{
				"model": "text-embedding-3-small",
				"input": nil,
			},
			wantErr: true,
		},
		{
			name:    "images generations request body",
			headers: map[string]string{":path": "/v1/images/generations"},
			body: map[string]any{
				"model":               "test-image-model",
				"prompt":              "a cat wearing a spacesuit",
				"negative_prompt":     "blurry",
				"n":                   2,
				"size":                "1024x1024",
				"response_format":     "b64_json",
				"num_inference_steps": 30,
				"layers":              4,
				"resolution":          640,
				"guidance_scale":      7.5,
				"seed":                42,
			},
			want: &request.InferenceRequestBody{
				Images: &request.ImagesGenerationsRequest{
					Prompt:            "a cat wearing a spacesuit",
					N:                 ptr.To[int64](2),
					Size:              "1024x1024",
					NumInferenceSteps: ptr.To[int64](30),
					Layers:            ptr.To[int64](4),
					Resolution:        ptr.To[int64](640),
					NegativePrompt:    "blurry",
				},
				Payload: request.PayloadMap{
					"model":               "test-image-model",
					"prompt":              "a cat wearing a spacesuit",
					"negative_prompt":     "blurry",
					"n":                   json.Number("2"),
					"size":                "1024x1024",
					"response_format":     "b64_json",
					"num_inference_steps": json.Number("30"),
					"layers":              json.Number("4"),
					"resolution":          json.Number("640"),
					"guidance_scale":      json.Number("7.5"),
					"seed":                json.Number("42"),
				},
			},
		},
		{
			name:    "images generations request without model",
			headers: map[string]string{":path": "/v1/images/generations"},
			body: map[string]any{
				"prompt": "a dog",
			},
			want: &request.InferenceRequestBody{
				Images: &request.ImagesGenerationsRequest{
					Prompt: "a dog",
				},
				Payload: request.PayloadMap{
					"prompt": "a dog",
				},
			},
		},
		{
			name:    "images generations request via prefix-mounted path",
			headers: map[string]string{":path": "/openai/v1/images/generations"},
			body: map[string]any{
				"model":  "test-image-model",
				"prompt": "a dragon",
			},
			want: &request.InferenceRequestBody{
				Images: &request.ImagesGenerationsRequest{
					Prompt: "a dragon",
				},
				Payload: request.PayloadMap{
					"model":  "test-image-model",
					"prompt": "a dragon",
				},
			},
		},
		{
			name:    "images generations request missing prompt",
			headers: map[string]string{":path": "/v1/images/generations"},
			body: map[string]any{
				"model": "test-image-model",
				"size":  "512x512",
			},
			wantErr: true,
		},
		{
			name:    "images generations request with empty prompt",
			headers: map[string]string{":path": "/v1/images/generations"},
			body: map[string]any{
				"model":  "test-image-model",
				"prompt": "",
			},
			wantErr: true,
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

			path := strings.TrimRight(tt.headers[":path"], "/")
			if strings.HasSuffix(path, "/render") {
				if !got.SkipResponseProcessing {
					t.Fatal("render response must pass through")
				}
				if !got.Body.RenderRequest || string(got.Body.RawBody) != string(bodyBytes) || got.Body.Model != tt.body["model"] {
					t.Fatal("render request must preserve bytes and model routing metadata")
				}
				return
			}

			if got.SkipResponseProcessing != false {
				t.Errorf("ParseRequest() got.SkipResponseProcessing = %v, want false", got.SkipResponseProcessing)
			}

			tt.want.RawBody = bodyBytes
			payload, _ := tt.want.Payload.AsMap()
			for key, value := range payload {
				raw, err := json.Marshal(value)
				if err != nil {
					t.Fatal(err)
				}
				if slices.Contains(wantEnvelopeRawFields(tt.want), key) || raw[0] == '{' || raw[0] == '[' {
					payload[key] = json.RawMessage(raw)
				}
			}
			// Model is extracted from the request body's "model" field.
			tt.want.Model, _ = tt.body["model"].(string)

			if diff := cmp.Diff(tt.want, got.Body, ignoreLazyFields); diff != "" {
				t.Errorf("ParseRequest() mismatch (-want +got):\n%s", diff)
			}
			if tt.want.ChatCompletions != nil {
				if diff := cmp.Diff(tt.want.ChatCompletions.Messages(), got.Body.ChatCompletions.Messages()); diff != "" {
					t.Errorf("ParseRequest() messages mismatch (-want +got):\n%s", diff)
				}
			}
			if tt.want.Responses != nil {
				if diff := cmp.Diff(tt.want.Responses.Instructions(), got.Body.Responses.Instructions()); diff != "" {
					t.Errorf("ParseRequest() instructions mismatch (-want +got):\n%s", diff)
				}
				if diff := cmp.Diff(tt.want.Responses.Input(), got.Body.Responses.Input()); diff != "" {
					t.Errorf("ParseRequest() input mismatch (-want +got):\n%s", diff)
				}
			}
		})
	}
}

// ignoreLazyFields lets cmp compare requests without their messages and input,
// which tests compare through Messages and Input.
var ignoreLazyFields = cmpopts.IgnoreUnexported(request.ChatCompletionsRequest{}, request.ResponsesRequest{})

// wantEnvelopeRawFields returns the string fields that the payload keeps opaque
// for the API the expected body belongs to.
func wantEnvelopeRawFields(want *request.InferenceRequestBody) []string {
	switch {
	case want.Responses != nil:
		return envelopeRawFields[responsesAPI]
	case want.Completions != nil || want.ChatCompletions != nil:
		return envelopeRawFields[chatCompletionsAPI]
	case want.TextToSpeech != nil:
		return envelopeRawFields[audioSpeechAPI]
	case want.Embeddings != nil:
		return envelopeRawFields[embeddingsAPI]
	default:
		return nil
	}
}

// buildMultipartBody builds a multipart/form-data body with the given form
// fields and one image file part, returning the body and its content-type.
func buildMultipartBody(t *testing.T, fields map[string]string) ([]byte, string) {
	t.Helper()
	var buf bytes.Buffer
	w := multipart.NewWriter(&buf)
	for name, value := range fields {
		if err := w.WriteField(name, value); err != nil {
			t.Fatalf("WriteField(%q) error = %v", name, err)
		}
	}
	fw, err := w.CreateFormFile("image", "input.png")
	if err != nil {
		t.Fatalf("CreateFormFile() error = %v", err)
	}
	if _, err := fw.Write([]byte("fake png bytes")); err != nil {
		t.Fatalf("writing file part: %v", err)
	}
	if err := w.Close(); err != nil {
		t.Fatalf("Close() error = %v", err)
	}
	return buf.Bytes(), w.FormDataContentType()
}

func TestOpenAIParser_ParseRequest_ImagesGenerationsNonIntegerResolution(t *testing.T) {
	body := []byte(`{"model":"test-image-model","prompt":"a cat","resolution":"1024x1024","layers":"four"}`)
	result, err := NewOpenAIParser().ParseRequest(context.Background(), body,
		map[string]string{":path": "/v1/images/generations"})
	if err != nil {
		t.Fatal(err)
	}
	images := result.Body.Images
	if images == nil || images.Prompt != "a cat" {
		t.Fatalf("Images = %+v, want prompt a cat", images)
	}
	if images.Resolution != nil || images.Layers != nil {
		t.Errorf("Resolution/Layers = %v/%v, want nil for non-integer values", images.Resolution, images.Layers)
	}
}

func TestOpenAIParser_ParseRequest_ImagesGenerationsNumericStringResolution(t *testing.T) {
	body := []byte(`{"model":"test-image-model","prompt":"a cat","resolution":"640","layers":"4"}`)
	result, err := NewOpenAIParser().ParseRequest(context.Background(), body,
		map[string]string{":path": "/v1/images/generations"})
	if err != nil {
		t.Fatal(err)
	}
	images := result.Body.Images
	if images == nil || images.Prompt != "a cat" {
		t.Fatalf("Images = %+v, want prompt a cat", images)
	}
	if images.Resolution == nil || *images.Resolution != 640 {
		t.Errorf("Resolution = %v, want 640", images.Resolution)
	}
	if images.Layers == nil || *images.Layers != 4 {
		t.Errorf("Layers = %v, want 4", images.Layers)
	}
}

func TestOpenAIParser_ParseRequest_ImagesEdits(t *testing.T) {
	parser := NewOpenAIParser()

	// The captured form of the file part buildMultipartBody attaches to every
	// request: 14 bytes read as one head, hashed in full.
	attachedImage := request.UploadedMedia{
		ContentType: "application/octet-stream",
		SizeBytes:   int64(len("fake png bytes")),
		Head:        []byte("fake png bytes"),
		Hash:        xxhash.Sum64([]byte("fake png bytes")),
	}

	tests := []struct {
		name        string
		path        string
		fields      map[string]string
		contentType string // overrides the multipart content-type when set
		wantModel   string
		wantStream  bool
		wantImages  *request.ImagesGenerationsRequest
		wantErr     bool
	}{
		{
			name: "images edits request with all scalar fields",
			path: "/v1/images/edits",
			fields: map[string]string{
				"model":               "test-image-model",
				"prompt":              "add a hat to the cat",
				"n":                   "2",
				"size":                "1024x1024",
				"num_inference_steps": "30",
				"layers":              "4",
				"resolution":          "640",
				"negative_prompt":     "blurry",
			},
			wantModel: "test-image-model",
			wantImages: &request.ImagesGenerationsRequest{
				Prompt:            "add a hat to the cat",
				N:                 ptr.To[int64](2),
				Size:              "1024x1024",
				NumInferenceSteps: ptr.To[int64](30),
				Layers:            ptr.To[int64](4),
				Resolution:        ptr.To[int64](640),
				NegativePrompt:    "blurry",
				InputImages:       []request.UploadedMedia{attachedImage},
			},
		},
		{
			name:       "images edits request with prompt only",
			path:       "/v1/images/edits",
			fields:     map[string]string{"prompt": "make it night"},
			wantImages: &request.ImagesGenerationsRequest{Prompt: "make it night", InputImages: []request.UploadedMedia{attachedImage}},
		},
		{
			name: "images edits request with stream",
			path: "/v1/images/edits",
			fields: map[string]string{
				"prompt": "make it night",
				"stream": "true",
			},
			wantStream: true,
			wantImages: &request.ImagesGenerationsRequest{Prompt: "make it night", InputImages: []request.UploadedMedia{attachedImage}},
		},
		{
			name:       "images edits request via prefix-mounted path",
			path:       "/openai/v1/images/edits",
			fields:     map[string]string{"prompt": "make it night"},
			wantImages: &request.ImagesGenerationsRequest{Prompt: "make it night", InputImages: []request.UploadedMedia{attachedImage}},
		},
		{
			name:    "images edits request missing prompt",
			path:    "/v1/images/edits",
			fields:  map[string]string{"model": "test-image-model"},
			wantErr: true,
		},
		{
			name:    "images edits request with invalid n",
			path:    "/v1/images/edits",
			fields:  map[string]string{"prompt": "a cat", "n": "two"},
			wantErr: true,
		},
		{
			name:       "images edits request with non-integer layers",
			path:       "/v1/images/edits",
			fields:     map[string]string{"prompt": "a cat", "layers": "four"},
			wantImages: &request.ImagesGenerationsRequest{Prompt: "a cat", InputImages: []request.UploadedMedia{attachedImage}},
		},
		{
			name:       "images edits request with non-integer resolution",
			path:       "/v1/images/edits",
			fields:     map[string]string{"prompt": "a cat", "resolution": "high"},
			wantImages: &request.ImagesGenerationsRequest{Prompt: "a cat", InputImages: []request.UploadedMedia{attachedImage}},
		},
		{
			name:        "images edits request with non-multipart content-type",
			path:        "/v1/images/edits",
			fields:      map[string]string{"prompt": "a cat"},
			contentType: "application/json",
			wantErr:     true,
		},
		{
			name:        "images edits request missing boundary",
			path:        "/v1/images/edits",
			fields:      map[string]string{"prompt": "a cat"},
			contentType: "multipart/form-data",
			wantErr:     true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			body, ct := buildMultipartBody(t, tt.fields)
			if tt.contentType != "" {
				ct = tt.contentType
			}
			headers := map[string]string{":path": tt.path, reqcommon.HeaderContentType: ct}
			got, err := parser.ParseRequest(context.Background(), body, headers)
			if (err != nil) != tt.wantErr {
				t.Fatalf("ParseRequest() error = %v, wantErr %v", err, tt.wantErr)
			}
			if tt.wantErr {
				return
			}

			want := &request.InferenceRequestBody{
				Images:  tt.wantImages,
				Payload: request.RawPayload(body),
				Model:   tt.wantModel,
				Stream:  tt.wantStream,
			}
			if diff := cmp.Diff(want, got.Body); diff != "" {
				t.Errorf("ParseRequest() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestOpenAIParser_ParseRequestPreservesJSONError(t *testing.T) {
	parser := NewOpenAIParser()
	headers := map[string]string{":path": "/v1/completions"}

	_, err := parser.ParseRequest(
		context.Background(),
		[]byte("no healthy upstream"),
		headers,
	)
	if err == nil {
		t.Fatal("ParseRequest() error = nil, want JSON syntax error")
	}
	if !strings.Contains(err.Error(), "invalid character 'o' in literal null") {
		t.Fatalf("ParseRequest() error = %q, want JSON syntax error", err)
	}

	_, err = parser.ParseRequest(context.Background(), []byte(`{"prompt":123}`), headers)
	if err == nil {
		t.Fatal("ParseRequest() error = nil, want prompt validation error")
	}
	if got, want := err.Error(), "error extracting request body: invalid completions request: must have prompt field"; got != want {
		t.Fatalf("ParseRequest() error = %q, want %q", got, want)
	}
}

func TestOpenAIParser_ParseRequestCompletionsPromptEmbeds(t *testing.T) {
	parser := NewOpenAIParser()
	headers := map[string]string{":path": "/v1/completions"}

	for _, tt := range []struct {
		name    string
		body    string
		wantErr bool
	}{
		{name: "null prompt with prompt_embeds", body: `{"model":"m","prompt":null,"prompt_embeds":"AAAA"}`},
		{name: "empty prompt with prompt_embeds", body: `{"model":"m","prompt":"","prompt_embeds":"AAAA"}`},
		{name: "prompt_embeds without prompt", body: `{"model":"m","prompt_embeds":["AAAA","BBBB"]}`},
		{name: "empty_embeddings_without_prompt", body: `{"model":"m","prompt_embeds":[]}`, wantErr: true},
		{name: "null prompt without prompt_embeds", body: `{"model":"m","prompt":null}`, wantErr: true},
		{name: "null prompt_embeds", body: `{"model":"m","prompt_embeds":null}`, wantErr: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parser.ParseRequest(context.Background(), []byte(tt.body), headers)
			if tt.wantErr {
				if err == nil {
					t.Fatal("ParseRequest() error = nil, want prompt validation error")
				}
				return
			}
			if err != nil {
				t.Fatalf("ParseRequest() error = %v", err)
			}
			if got.Body.Completions == nil || got.Body.Model != "m" {
				t.Fatalf("ParseRequest() body = %+v, want completions request for model m", got.Body)
			}
		})
	}
}

func TestOpenAIParser_OutputChoiceCount(t *testing.T) {
	parser := NewOpenAIParser()
	for _, tt := range []struct {
		name string
		path string
		body string
		want int
	}{
		{name: "omitted", path: reqcommon.PathChatCompletions, body: `{"model":"m","messages":[{"role":"user","content":"hi"}]}`},
		{name: "null", path: reqcommon.PathChatCompletions, body: `{"model":"m","messages":[{"role":"user","content":"hi"}],"n":null}`},
		{name: "zero", path: reqcommon.PathChatCompletions, body: `{"model":"m","messages":[{"role":"user","content":"hi"}],"n":0}`},
		{name: "one", path: reqcommon.PathChatCompletions, body: `{"model":"m","messages":[{"role":"user","content":"hi"}],"n":1}`},
		{name: "negative", path: reqcommon.PathChatCompletions, body: `{"model":"m","messages":[{"role":"user","content":"hi"}],"n":-1}`},
		{name: "fractional", path: reqcommon.PathChatCompletions, body: `{"model":"m","messages":[{"role":"user","content":"hi"}],"n":1.5}`},
		{name: "string", path: reqcommon.PathChatCompletions, body: `{"model":"m","messages":[{"role":"user","content":"hi"}],"n":"4"}`},
		{name: "overflow", path: reqcommon.PathChatCompletions, body: `{"model":"m","messages":[{"role":"user","content":"hi"}],"n":1e20}`},
		{name: "uppercase", path: reqcommon.PathChatCompletions, body: `{"model":"m","messages":[{"role":"user","content":"hi"}],"N":4}`},
		{name: "integer", path: reqcommon.PathChatCompletions, body: `{"model":"m","messages":[{"role":"user","content":"hi"}],"n":4}`, want: 4},
		{name: "integral_float", path: reqcommon.PathChatCompletions, body: `{"model":"m","messages":[{"role":"user","content":"hi"}],"n":4.0}`, want: 4},
		{name: "completions", path: reqcommon.PathCompletions, body: `{"model":"m","prompt":"hi","n":4}`},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parser.ParseRequest(t.Context(), []byte(tt.body), map[string]string{":path": tt.path})
			if err != nil {
				t.Fatalf("ParseRequest() error = %v", err)
			}
			if got.Body.OutputChoiceCount != tt.want {
				t.Errorf("OutputChoiceCount = %d, want %d", got.Body.OutputChoiceCount, tt.want)
			}
		})
	}
}

func TestOpenAIParser_ParseRequestCompletionsExactCasePrompt(t *testing.T) {
	parser := NewOpenAIParser()
	headers := map[string]string{":path": "/v1/completions"}

	for _, tt := range []struct {
		name    string
		body    string
		wantRaw string
		wantIDs [][]uint32
		wantErr bool
	}{
		{
			name:    "token array overwritten by string prompt",
			body:    `{"model":"m","prompt":[1,2,3],"prompt":"hello"}`,
			wantRaw: "hello",
		},
		{
			name: "token array overwritten by null with prompt_embeds",
			body: `{"model":"m","prompt":[1,2,3],"prompt":null,"prompt_embeds":"AAAA"}`,
		},
		{
			name:    "string prompt ignores uppercase PROMPT token array",
			body:    `{"model":"m","prompt":"hello","PROMPT":[1,2,3]}`,
			wantRaw: "hello",
		},
		{
			name: "prompt_embeds ignores uppercase PROMPT token array",
			body: `{"model":"m","PROMPT":[1,2,3],"prompt_embeds":"AAAA"}`,
		},
		{
			name:    "token array prompt ignores uppercase PROMPT null",
			body:    `{"model":"m","prompt":[1,2,3],"PROMPT":null}`,
			wantIDs: [][]uint32{{1, 2, 3}},
		},
		{
			name:    "uppercase PROMPT alone is rejected",
			body:    `{"model":"m","PROMPT":"hello"}`,
			wantErr: true,
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parser.ParseRequest(context.Background(), []byte(tt.body), headers)
			if tt.wantErr {
				if err == nil {
					t.Fatal("ParseRequest() error = nil, want prompt validation error")
				}
				return
			}
			if err != nil {
				t.Fatalf("ParseRequest() error = %v", err)
			}
			if got.Body.Completions == nil {
				t.Fatal("ParseRequest() Completions = nil")
			}
			if got.Body.Completions.Prompt.Raw != tt.wantRaw {
				t.Fatalf("Prompt.Raw = %q, want %q", got.Body.Completions.Prompt.Raw, tt.wantRaw)
			}
			if diff := cmp.Diff(tt.wantIDs, got.Body.Completions.Prompt.TokenIDs); diff != "" {
				t.Fatalf("Prompt.TokenIDs mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// vLLM decodes request bodies with pydantic, which matches field names with
// exact case and ignores a case-variant key such as "Messages" or "Content".
// The router must score and hash the same exact-case value vLLM serves,
// regardless of where the case-variant key sits in the body.
func TestParseRequestReadsExactCaseKeysAsVLLMDoes(t *testing.T) {
	parser := NewOpenAIParser()
	headers := map[string]string{":path": reqcommon.PathChatCompletions}

	for _, tt := range []struct {
		name          string
		body          string
		wantText      string
		wantCacheSalt string
	}{
		{
			name:     "exact_case_keys_only",
			body:     `{"model":"m","messages":[{"role":"user","content":"hi"}]}`,
			wantText: "hi",
		},
		{
			name:     "messages_ignores_Messages_after",
			body:     `{"model":"m","messages":[{"role":"user","content":"hi"}],"Messages":[{"role":"user","content":"INJECTED"}]}`,
			wantText: "hi",
		},
		{
			name:     "messages_ignores_Messages_before",
			body:     `{"model":"m","Messages":[{"role":"user","content":"INJECTED"}],"messages":[{"role":"user","content":"hi"}]}`,
			wantText: "hi",
		},
		{
			name:     "messages_ignores_wrong_typed_Messages_after",
			body:     `{"model":"m","messages":[{"role":"user","content":"hi"}],"Messages":123}`,
			wantText: "hi",
		},
		{
			name:     "content_ignores_Content_after",
			body:     `{"model":"m","messages":[{"role":"user","content":"hi","Content":"INJECTED"}]}`,
			wantText: "hi",
		},
		{
			name:     "content_ignores_Content_before",
			body:     `{"model":"m","messages":[{"role":"user","Content":"INJECTED","content":"hi"}]}`,
			wantText: "hi",
		},
		{
			name:          "cache_salt_ignores_Cache_Salt_after",
			body:          `{"model":"m","cache_salt":"tenant-a","Cache_Salt":"tenant-b","messages":[{"role":"user","content":"hi"}]}`,
			wantText:      "hi",
			wantCacheSalt: "tenant-a",
		},
		{
			name:          "cache_salt_ignores_Cache_Salt_before",
			body:          `{"model":"m","Cache_Salt":"tenant-b","cache_salt":"tenant-a","messages":[{"role":"user","content":"hi"}]}`,
			wantText:      "hi",
			wantCacheSalt: "tenant-a",
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parser.ParseRequest(context.Background(), []byte(tt.body), headers)
			if err != nil {
				t.Fatalf("ParseRequest() error = %v", err)
			}
			if got.Body.ChatCompletions == nil || len(got.Body.ChatCompletions.Messages()) != 1 {
				t.Fatalf("ChatCompletions = %+v, want one message", got.Body.ChatCompletions)
			}
			if text := got.Body.ChatCompletions.Messages()[0].Content.Raw; text != tt.wantText {
				t.Fatalf("Messages[0].Content.Raw = %q, want %q", text, tt.wantText)
			}
			if salt := got.Body.ChatCompletions.CacheSalt; salt != tt.wantCacheSalt {
				t.Fatalf("CacheSalt = %q, want %q", salt, tt.wantCacheSalt)
			}
		})
	}
}

func TestParseRequestReadsExactCaseCompletionsCacheSaltAsVLLMDoes(t *testing.T) {
	parser := NewOpenAIParser()
	headers := map[string]string{":path": reqcommon.PathCompletions}

	for _, tt := range []struct {
		name string
		body string
	}{
		{name: "exact_case_cache_salt_only", body: `{"model":"m","prompt":"hi","cache_salt":"tenant-a"}`},
		{name: "cache_salt_ignores_Cache_Salt_after", body: `{"model":"m","prompt":"hi","cache_salt":"tenant-a","Cache_Salt":"tenant-b"}`},
		{name: "cache_salt_ignores_Cache_Salt_before", body: `{"model":"m","prompt":"hi","Cache_Salt":"tenant-b","cache_salt":"tenant-a"}`},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parser.ParseRequest(context.Background(), []byte(tt.body), headers)
			if err != nil {
				t.Fatalf("ParseRequest() error = %v", err)
			}
			if got.Body.Completions == nil {
				t.Fatal("ParseRequest() Completions = nil")
			}
			if salt := got.Body.Completions.CacheSalt; salt != "tenant-a" {
				t.Fatalf("CacheSalt = %q, want %q", salt, "tenant-a")
			}
		})
	}
}

// vLLM and vLLM-Omni decode these bodies with pydantic, which ignores a
// case-variant key such as "Input" beside "input".
func TestParseRequestReadsExactCaseTypedBodyKeysAsVLLMDoes(t *testing.T) {
	parser := NewOpenAIParser()
	hiConversation := request.EmbeddingsMessages{{{Role: "user", Content: request.Content{Raw: "hi"}}}}

	for _, tt := range []struct {
		name string
		path string
		body string
		want *request.InferenceRequestBody
	}{
		{
			name: "responses_input_ignores_Input_after",
			path: reqcommon.PathResponses,
			body: `{"model":"m","input":"hi","Input":"INJECTED"}`,
			want: &request.InferenceRequestBody{Responses: (&request.ResponsesRequest{}).WithInput("hi")},
		},
		{
			name: "responses_input_ignores_Input_before",
			path: reqcommon.PathResponses,
			body: `{"model":"m","Input":"INJECTED","input":"hi"}`,
			want: &request.InferenceRequestBody{Responses: (&request.ResponsesRequest{}).WithInput("hi")},
		},
		{
			name: "responses_ignores_Instructions",
			path: reqcommon.PathResponses,
			body: `{"model":"m","input":"hi","Instructions":"INJECTED"}`,
			want: &request.InferenceRequestBody{Responses: (&request.ResponsesRequest{}).WithInput("hi")},
		},
		{
			name: "responses_cache_salt_ignores_Cache_Salt_after",
			path: reqcommon.PathResponses,
			body: `{"model":"m","input":"hi","cache_salt":"tenant-a","Cache_Salt":"tenant-b"}`,
			want: &request.InferenceRequestBody{Responses: (&request.ResponsesRequest{CacheSalt: "tenant-a"}).WithInput("hi")},
		},
		{
			name: "responses_previous_response_id_ignores_Previous_Response_Id_after",
			path: reqcommon.PathResponses,
			body: `{"model":"m","input":"hi","previous_response_id":"resp_1","Previous_Response_Id":""}`,
			want: &request.InferenceRequestBody{Responses: (&request.ResponsesRequest{PreviousResponseID: "resp_1"}).WithInput("hi")},
		},
		{
			name: "responses_conversation_ignores_Conversation_after",
			path: reqcommon.PathResponses,
			body: `{"model":"m","input":"hi","conversation":"conv_1","Conversation":null}`,
			want: &request.InferenceRequestBody{Responses: (&request.ResponsesRequest{Conversation: "conv_1"}).WithInput("hi")},
		},
		{
			name: "conversations_items_ignores_Items_after",
			path: reqcommon.PathConversations,
			body: `{"items":[{"type":"message","role":"user","content":"hi"}],"Items":[{"type":"message","role":"user","content":"INJECTED"}]}`,
			want: &request.InferenceRequestBody{Conversations: &request.ConversationsRequest{
				Items: []request.ConversationItem{{Type: "message", Role: "user", Content: "hi"}},
			}},
		},
		{
			name: "conversations_item_content_ignores_Content_after",
			path: reqcommon.PathConversations,
			body: `{"items":[{"type":"message","role":"user","content":"hi","Content":"INJECTED"}]}`,
			want: &request.InferenceRequestBody{Conversations: &request.ConversationsRequest{
				Items: []request.ConversationItem{{Type: "message", Role: "user", Content: "hi"}},
			}},
		},
		{
			name: "audio_speech_input_ignores_Input_after",
			path: reqcommon.PathAudioSpeech,
			body: `{"model":"m","input":"hi","Input":"INJECTED"}`,
			want: &request.InferenceRequestBody{TextToSpeech: &request.TextToSpeechRequest{Input: "hi"}},
		},
		{
			name: "audio_speech_voice_ignores_Voice_after",
			path: reqcommon.PathAudioSpeech,
			body: `{"model":"m","input":"hi","voice":"alice","Voice":"bob"}`,
			want: &request.InferenceRequestBody{TextToSpeech: &request.TextToSpeechRequest{Input: "hi", Voice: "alice"}},
		},
		{
			name: "audio_generate_input_ignores_Input_after",
			path: reqcommon.PathAudioGenerate,
			body: `{"model":"m","input":"hi","Input":"INJECTED"}`,
			want: &request.InferenceRequestBody{AudioGenerate: &request.AudioGenerateRequest{Input: "hi"}},
		},
		{
			name: "embeddings_input_ignores_Input_after",
			path: reqcommon.PathEmbeddings,
			body: `{"model":"m","input":"hi","Input":"INJECTED"}`,
			want: &request.InferenceRequestBody{Embeddings: &request.EmbeddingsRequest{Input: request.EmbeddingsInput{Raw: "hi"}}},
		},
		{
			name: "embeddings_input_ignores_Input_before",
			path: reqcommon.PathEmbeddings,
			body: `{"model":"m","Input":"INJECTED","input":"hi"}`,
			want: &request.InferenceRequestBody{Embeddings: &request.EmbeddingsRequest{Input: request.EmbeddingsInput{Raw: "hi"}}},
		},
		{
			name: "embeddings_cache_salt_ignores_Cache_Salt_after",
			path: reqcommon.PathEmbeddings,
			body: `{"model":"m","input":"hi","cache_salt":"tenant-a","Cache_Salt":"tenant-b"}`,
			want: &request.InferenceRequestBody{Embeddings: &request.EmbeddingsRequest{Input: request.EmbeddingsInput{Raw: "hi"}, CacheSalt: "tenant-a"}},
		},
		{
			name: "embeddings_input_ignores_Messages",
			path: reqcommon.PathEmbeddings,
			body: `{"model":"m","input":"hi","Messages":[{"role":"user","content":"INJECTED"}]}`,
			want: &request.InferenceRequestBody{Embeddings: &request.EmbeddingsRequest{Input: request.EmbeddingsInput{Raw: "hi"}}},
		},
		{
			name: "embeddings_messages_content_ignores_Content_after",
			path: reqcommon.PathEmbeddings,
			body: `{"model":"m","messages":[{"role":"user","content":"hi","Content":"INJECTED"}]}`,
			want: &request.InferenceRequestBody{Embeddings: &request.EmbeddingsRequest{Messages: hiConversation}},
		},
		{
			name: "embeddings_messages_batch_content_ignores_Content_after",
			path: reqcommon.PathEmbeddings,
			body: `{"model":"m","messages":[[{"role":"user","content":"hi","Content":"INJECTED"}]]}`,
			want: &request.InferenceRequestBody{Embeddings: &request.EmbeddingsRequest{Messages: hiConversation}},
		},
		{
			name: "embeddings_input_conversation_content_ignores_Content_after",
			path: reqcommon.PathEmbeddings,
			body: `{"model":"m","input":[{"role":"user","content":"hi","Content":"INJECTED"}]}`,
			want: &request.InferenceRequestBody{Embeddings: &request.EmbeddingsRequest{Messages: hiConversation}},
		},
		{
			name: "images_prompt_ignores_Prompt_after",
			path: reqcommon.PathImagesGenerations,
			body: `{"model":"m","prompt":"hi","Prompt":"INJECTED"}`,
			want: &request.InferenceRequestBody{Images: &request.ImagesGenerationsRequest{Prompt: "hi"}},
		},
		{
			name: "images_resolution_ignores_Resolution_after",
			path: reqcommon.PathImagesGenerations,
			body: `{"model":"m","prompt":"hi","resolution":512,"Resolution":1024}`,
			want: &request.InferenceRequestBody{Images: &request.ImagesGenerationsRequest{Prompt: "hi", Resolution: ptr.To[int64](512)}},
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parser.ParseRequest(context.Background(), []byte(tt.body), map[string]string{":path": tt.path})
			if err != nil {
				t.Fatalf("ParseRequest() error = %v", err)
			}
			typed := &request.InferenceRequestBody{
				Responses:     got.Body.Responses,
				Conversations: got.Body.Conversations,
				TextToSpeech:  got.Body.TextToSpeech,
				AudioGenerate: got.Body.AudioGenerate,
				Embeddings:    got.Body.Embeddings,
				Images:        got.Body.Images,
			}
			if tt.want.Responses != nil && typed.Responses != nil {
				if diff := cmp.Diff(tt.want.Responses.Input(), typed.Responses.Input()); diff != "" {
					t.Errorf("ParseRequest() input mismatch (-want +got):\n%s", diff)
				}
			}
			if diff := cmp.Diff(tt.want, typed, ignoreLazyFields); diff != "" {
				t.Errorf("ParseRequest() typed body mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestOpenAIParser_RequestFieldErrors(t *testing.T) {
	for _, tt := range []struct {
		name      string
		path      string
		body      string
		wantField string
		wantErr   string
	}{
		{
			name: "tools type", body: `{"messages":[{"role":"user","content":"hello"}],"tools":{}}`, wantField: "tools",
			wantErr: "invalid chat completions request: tools: cannot unmarshal object into array",
		},
		{
			name: "message role type", body: `{"messages":[{"role":123}],"tools":[]}`, wantField: "messages",
			wantErr: "invalid chat completions request: messages.0.role: cannot unmarshal number into string",
		},
		{
			name: "bool field from number", body: `{"messages":[{"role":"user","content":"hi"}],"add_generation_prompt":1}`, wantField: "add_generation_prompt",
			wantErr: "invalid chat completions request: add_generation_prompt: cannot unmarshal number into bool",
		},
		{
			name: "bool field from string", body: `{"messages":[{"role":"user","content":"hi"}],"continue_final_message":"false"}`, wantField: "continue_final_message",
			wantErr: "invalid chat completions request: continue_final_message: cannot unmarshal string into bool",
		},
		{
			name: "object field from array", body: `{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":[]}`, wantField: "chat_template_kwargs",
			wantErr: "invalid chat completions request: chat_template_kwargs: cannot unmarshal array into object",
		},
		{
			name: "responses number out of range", path: reqcommon.PathResponses,
			body:      `{"input":[{"role":"user","content":"hi","maximum":1e400}]}`,
			wantField: "input",
			wantErr:   "invalid responses request: input.0.maximum: cannot unmarshal number 1e400 into float64",
		},
		{
			name: "responses_long_number_out_of_range", path: reqcommon.PathResponses, body: `{"input":[` + strings.Repeat("9", 400) + `]}`, wantField: "input",
			wantErr: "invalid responses request: input.0: cannot unmarshal number " + strings.Repeat("9", 400) + " into float64",
		},
		{
			name: "responses_number_out_of_range_after_escaped_quote", path: reqcommon.PathResponses, body: `{"input":["\\\"","\\\\",1e400]}`, wantField: "input",
			wantErr: "invalid responses request: input.2: cannot unmarshal number 1e400 into float64",
		},
		{
			name: "responses_number_out_of_range_in_repeated_input", path: reqcommon.PathResponses, body: `{"input":[1e400],"input":"b"}`, wantField: "input",
			wantErr: "invalid responses request: input.0: cannot unmarshal number 1e400 into float64",
		},
		{
			name: "responses_instructions_out_of_range", path: reqcommon.PathResponses, body: `{"input":"a","instructions":[1e400]}`, wantField: "instructions",
			wantErr: "invalid responses request: instructions.0: cannot unmarshal number 1e400 into float64",
		},
		{
			name: "responses_cache_salt_type", path: reqcommon.PathResponses, body: `{"input":"a","cache_salt":1}`, wantField: "cache_salt",
			wantErr: "invalid responses request: cache_salt: cannot unmarshal number into string",
		},
		{
			name: "responses_first_of_two_errors", path: reqcommon.PathResponses, body: `{"previous_response_id":{},"input":[1e400]}`, wantField: "previous_response_id",
			wantErr: "invalid responses request: previous_response_id: cannot unmarshal object into string",
		},
		{
			name: "responses_field_error_before_missing_input", path: reqcommon.PathResponses, body: `{"cache_salt":1}`, wantField: "cache_salt",
			wantErr: "invalid responses request: cache_salt: cannot unmarshal number into string",
		},
		{name: "responses_missing_input", path: reqcommon.PathResponses, body: `{"model":"m"}`, wantErr: "invalid responses request: must have input field"},
		{name: "responses_null_input", path: reqcommon.PathResponses, body: `{"input":null}`, wantErr: "invalid responses request: must have input field"},
		{name: "responses_malformed_JSON", path: reqcommon.PathResponses, body: `{"input":[`, wantErr: "unexpected end of JSON input"},
		{name: "responses_trailing_data", path: reqcommon.PathResponses, body: `{"input":"a"} {}`, wantErr: "invalid character '{' after top-level value"},
		{
			name: "completions string field from number", path: reqcommon.PathCompletions, body: `{"prompt":"hi","cache_salt":1}`, wantField: "cache_salt",
			wantErr: "invalid completions request: cache_salt: cannot unmarshal number into string",
		},
		{name: "missing messages", body: `{"tools":[]}`, wantErr: "invalid chat completions request: must have valid messages field"},
		{name: "only_case_variant_Messages", body: `{"Messages":[{"role":"user","content":"hi"}]}`, wantErr: "invalid chat completions request: must have valid messages field"},
		{name: "responses_only_case_variant_Input", path: reqcommon.PathResponses, body: `{"Input":"hi"}`, wantErr: "invalid responses request: must have input field"},
		{name: "embeddings_only_case_variant_Input", path: reqcommon.PathEmbeddings, body: `{"Input":"hi"}`, wantErr: "invalid embeddings request: must have input or messages field"},
		{name: "images_only_case_variant_Prompt", path: reqcommon.PathImagesGenerations, body: `{"Prompt":"hi"}`, wantErr: "invalid images generations request: must have prompt field"},
		{name: "malformed JSON", body: `{"tools":[`, wantErr: "unexpected end of JSON input"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			path := tt.path
			if path == "" {
				path = reqcommon.PathChatCompletions
			}
			_, err := NewOpenAIParser().ParseRequest(context.Background(), []byte(tt.body), map[string]string{":path": path})
			if err == nil {
				t.Fatal("expected parser failure")
			}
			if got, want := err.Error(), "error extracting request body: "+tt.wantErr; got != want {
				t.Fatalf("error = %q, want %q", got, want)
			}
			var fieldErr *fwkrh.RequestFieldError
			if got := errors.As(err, &fieldErr); got != (tt.wantField != "") {
				t.Fatalf("field error present = %v, want %v", got, tt.wantField != "")
			}
			if tt.wantField != "" {
				field, _, _ := strings.Cut(fieldErr.Field, ".")
				if field != tt.wantField {
					t.Fatalf("field = %q, want %q", field, tt.wantField)
				}
				if !errors.Is(err, fieldErr.Err) {
					t.Fatal("field error must preserve the original client error")
				}
			}
		})
	}
}

// TestOpenAIParser_ToolsStayRawJSON checks that tool definitions, document
// definitions, and message tool calls are kept as the client's raw JSON
// instead of being decoded, so their nested JSON costs no allocations per node
// and is never rejected for values the EPP does not read.
func TestOpenAIParser_ToolsStayRawJSON(t *testing.T) {
	const tool = `{"type":"function","function":{"name":"f","parameters":{"type":"object","maximum":1e400}}}`
	const toolCall = `{"id":"call_1","type":"function","function":{"name":"f","limit":1e400,"arguments":"{}"}}`
	const doc = `{"title":"t","text":"body"}`

	t.Run("chat_completions", func(t *testing.T) {
		body := `{"model":"m","messages":[{"role":"assistant","content":null,"tool_calls":[` + toolCall + `]}],"tools":[` + tool + `],"documents":[` + doc + `]}`
		got, err := NewOpenAIParser().ParseRequest(context.Background(), []byte(body), map[string]string{":path": reqcommon.PathChatCompletions})
		if err != nil {
			t.Fatalf("ParseRequest: %v", err)
		}
		chat := got.Body.ChatCompletions
		if chat == nil {
			t.Fatal("ChatCompletions is nil")
		}
		if len(chat.Tools) != 1 || string(chat.Tools[0]) != tool {
			t.Fatalf("Tools = %q, want [%s]", chat.Tools, tool)
		}
		if len(chat.Documents) != 1 || string(chat.Documents[0]) != doc {
			t.Fatalf("Documents = %q, want [%s]", chat.Documents, doc)
		}
		calls := chat.Messages()[0].ToolCalls
		if len(calls) != 1 || string(calls[0]) != toolCall {
			t.Fatalf("ToolCalls = %q, want [%s]", calls, toolCall)
		}
		if cap(calls[0]) != len(calls[0]) {
			t.Fatalf("cap(ToolCalls[0]) = %d, want %d", cap(calls[0]), len(calls[0]))
		}
	})

	t.Run("responses", func(t *testing.T) {
		body := `{"model":"m","input":"hi","tools":[` + tool + `]}`
		got, err := NewOpenAIParser().ParseRequest(context.Background(), []byte(body), map[string]string{":path": reqcommon.PathResponses})
		if err != nil {
			t.Fatalf("ParseRequest: %v", err)
		}
		responses := got.Body.Responses
		if responses == nil {
			t.Fatal("Responses is nil")
		}
		if want := "[" + tool + "]"; string(responses.Tools) != want {
			t.Fatalf("Tools = %s, want %s", responses.Tools, want)
		}
		if !responses.HasTools() {
			t.Fatal("HasTools() = false, want true")
		}
	})
}

func TestOpenAIParser_RepackagePreservesLargeJSONInteger(t *testing.T) {
	const seed = json.Number("9007199254740993")

	result, err := NewOpenAIParser().ParseRequest(
		context.Background(),
		[]byte(`{"model":"test","prompt":"hello","seed":9007199254740993}`),
		map[string]string{":path": "/v1/completions"},
	)
	if err != nil {
		t.Fatalf("ParseRequest() error = %v", err)
	}

	payload, ok := result.Body.Payload.(request.PayloadMap)
	if !ok {
		t.Fatalf("Payload type = %T, want requesthandling.PayloadMap", result.Body.Payload)
	}
	if got, ok := payload["seed"].(json.Number); !ok || got != seed {
		t.Fatalf("parsed seed = %v (%T), want %s (json.Number)", payload["seed"], payload["seed"], seed)
	}

	result.Body.MutatePayloadMap(func(payload request.PayloadMap) {
		payload["model"] = "backend-model"
	})
	repackaged, err := payload.Marshal()
	if err != nil {
		t.Fatalf("PayloadMap.Marshal() error = %v", err)
	}

	var got map[string]json.RawMessage
	if err := json.Unmarshal(repackaged, &got); err != nil {
		t.Fatalf("unmarshal repackaged payload: %v", err)
	}
	if string(got["model"]) != `"backend-model"` {
		t.Errorf("repackaged model = %s, want %q", got["model"], "backend-model")
	}
	if string(got["seed"]) != seed.String() {
		t.Errorf("repackaged seed = %s, want %s", got["seed"], seed)
	}
}

// The typed Responses fields hold what encoding/json gives for the client body,
// which differs from the exact-case, last-key-wins payload map for some bodies.
func TestOpenAIParser_ResponsesTypedFields(t *testing.T) {
	for _, tt := range []struct {
		name             string
		body             string
		wantInput        any
		wantInstructions any
		want             request.ResponsesRequest
	}{
		{name: "string", body: `{"input":"h\u00e9\n"}`, wantInput: "h\u00e9\n"},
		{name: "empty_string", body: `{"input":""}`, wantInput: ""},
		{name: "scalar", body: `{"input":7}`, wantInput: 7.0},
		{
			name:      "items_with_numbers",
			body:      `{"input":[{"role":"user","content":"1e400"},1.5,-2e3,9007199254740993,true,null]}`,
			wantInput: []any{map[string]any{"role": "user", "content": "1e400"}, 1.5, -2000.0, 9007199254740992.0, true, nil},
		},
		{name: "repeated_key_in_item", body: `{"input":[{"a":1,"a":2}]}`, wantInput: []any{map[string]any{"a": 2.0}}},
		{name: "invalid_utf8", body: "{\"input\":\"a\xffb\"}", wantInput: "a\ufffdb"},
		{name: "unicode_case_variant", body: `{"input":"a","in\u017ftructions":"b"}`, wantInput: "a"},
		{name: "repeated_input", body: `{"input":"a","input":["b"]}`, wantInput: []any{"b"}},
		{name: "null_after_string_field", body: `{"input":"a","cache_salt":"s","cache_salt":null}`, wantInput: "a", want: request.ResponsesRequest{CacheSalt: "s"}},
		{
			name:      "all_fields",
			body:      `{"input":"a","instructions":"i","tools":[ {"z":1e400} ],"cache_salt":"s","previous_response_id":"p","conversation":{"id":1}}`,
			wantInput: "a", wantInstructions: "i",
			want: request.ResponsesRequest{
				Tools: json.RawMessage(`[ {"z":1e400} ]`), CacheSalt: "s",
				PreviousResponseID: "p", Conversation: map[string]any{"id": 1.0},
			},
		},
		{
			name:      "null_fields",
			body:      `{"input":"a","instructions":null,"tools":null,"cache_salt":null,"previous_response_id":null,"conversation":null}`,
			wantInput: "a", want: request.ResponsesRequest{Tools: json.RawMessage(`null`)},
		},
		{
			name:      "scalar_instructions_and_tools",
			body:      `{"input":"a","instructions":5,"tools":"t"}`,
			wantInput: "a", wantInstructions: 5.0, want: request.ResponsesRequest{Tools: json.RawMessage(`"t"`)},
		},
		{name: "number_conversation", body: `{"input":"a","conversation":5}`, wantInput: "a", want: request.ResponsesRequest{Conversation: 5.0}},
		{name: "string_conversation", body: `{"input":"a","conversation":"c"}`, wantInput: "a", want: request.ResponsesRequest{Conversation: "c"}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, err := NewOpenAIParser().ParseRequest(t.Context(), []byte(tt.body), map[string]string{":path": reqcommon.PathResponses})
			if err != nil {
				t.Fatalf("ParseRequest() error = %v", err)
			}
			if diff := cmp.Diff(tt.wantInput, got.Body.Responses.Input()); diff != "" {
				t.Errorf("input mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(tt.wantInstructions, got.Body.Responses.Instructions()); diff != "" {
				t.Errorf("instructions mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(&tt.want, got.Body.Responses, ignoreLazyFields); diff != "" {
				t.Errorf("fields mismatch (-want +got):\n%s", diff)
			}
			if string(got.Body.RawBody) != tt.body {
				t.Errorf("RawBody = %s, want the client body", got.Body.RawBody)
			}
		})
	}
}

// Parsing must not decode input or instructions: its allocations do not depend on
// the number of items, unlike those of the first read. Later reads reuse the value.
func TestOpenAIParser_ResponsesFieldsDecodedOnFirstRead(t *testing.T) {
	for _, tt := range []struct {
		name, before string
		read         func(*request.ResponsesRequest) any
	}{
		{name: "input", before: `{"model":"m","tools":null,"temperature":1e-5,"input":`, read: (*request.ResponsesRequest).Input},
		{name: "instructions", before: `{"input":"a","instructions":`, read: (*request.ResponsesRequest).Instructions},
	} {
		t.Run(tt.name, func(t *testing.T) {
			allocations := func(items, reads int) float64 {
				item := `{"type":"message","role":"user","content":"say \"hi\""}`
				body := []byte(tt.before + `[` + strings.Repeat(item+",", items-1) + item + `]}`)
				return testing.AllocsPerRun(20, func() {
					result, err := NewOpenAIParser().ParseRequest(t.Context(), body, map[string]string{":path": reqcommon.PathResponses})
					if err != nil {
						t.Fatal(err)
					}
					for range reads {
						if len(tt.read(result.Body.Responses).([]any)) != items {
							t.Fatal("wrong item count")
						}
					}
				})
			}
			if one, many := allocations(1, 0), allocations(1000, 0); many > one+5 {
				t.Errorf("ParseRequest allocations = %v for 1000 items, %v for one", many, one)
			}
			unread, once, twice := allocations(1000, 0), allocations(1000, 1), allocations(1000, 2)
			if once < unread+1000 {
				t.Errorf("allocations with a read = %v, without = %v; want the field decoded by the read", once, unread)
			}
			if twice > once+5 {
				t.Errorf("allocations with two reads = %v, with one = %v; want the field decoded once", twice, once)
			}
		})
	}
}

// Every field of ResponsesRequest needs a case in parseResponsesEnvelope, which
// otherwise leaves it unset.
func TestOpenAIParser_ResponsesSetsEveryField(t *testing.T) {
	for _, field := range reflect.VisibleFields(reflect.TypeFor[request.ResponsesRequest]()) {
		if !field.IsExported() {
			continue
		}
		key, _, _ := strings.Cut(field.Tag.Get("json"), ",")
		t.Run(key, func(t *testing.T) {
			body := []byte(`{"input":"a","` + key + `":"x"}`)
			got, err := NewOpenAIParser().ParseRequest(t.Context(), body, map[string]string{":path": reqcommon.PathResponses})
			if err != nil {
				t.Fatalf("ParseRequest() error = %v", err)
			}
			if reflect.ValueOf(got.Body.Responses).Elem().FieldByIndex(field.Index).IsZero() {
				t.Errorf("%s is not set from %s", field.Name, body)
			}
		})
	}
}

func TestOpenAIParser_ResponsesWirePayloadKeepsClientBytes(t *testing.T) {
	// Tool parameters are rendered into the prompt as JSON, so a reordered key changes the tokens.
	body := []byte(`{"model":"test","input":"hi","tools":[{"type":"function","name":"lookup",` +
		`"parameters":{"type":"object","required":["zip"],"properties":{"zip":{"type":"string"},"city":{"type":"string"}}}}]}`)

	result, err := NewOpenAIParser().ParseRequest(context.Background(), body, map[string]string{":path": "/v1/responses"})
	if err != nil {
		t.Fatalf("ParseRequest() error = %v", err)
	}
	got, err := benchWireBytes(result)
	if err != nil {
		t.Fatalf("wire bytes: %v", err)
	}
	if !bytes.Equal(got, body) {
		t.Errorf("WirePayload() =\n%s\nwant the client body\n%s", got, body)
	}
}

// A responses render request keeps string input and instructions as received,
// also after a model rewrite makes the payload map the forwarded body.
func TestOpenAIParser_ResponsesRenderKeepsStringFieldsRaw(t *testing.T) {
	const (
		input        = `"a < b && c > d \u00e9"`
		instructions = `"use <b> & \"quotes\""`
	)
	body := []byte(`{"model":"test","input":` + input + `,"instructions":` + instructions + `}`)

	parser := NewOpenAIParser()
	result, err := parser.ParseRequest(context.Background(), body, map[string]string{":path": "/v1/responses/render"})
	if err != nil {
		t.Fatalf("ParseRequest() error = %v", err)
	}
	payload := result.Body.Payload.(request.PayloadMap)
	for field, want := range map[string]string{reqcommon.FieldInput: input, reqcommon.FieldInstructions: instructions} {
		raw, ok := payload[field].(json.RawMessage)
		if !ok {
			t.Fatalf("payload[%q] = %T, want json.RawMessage", field, payload[field])
		}
		if string(raw) != want {
			t.Errorf("payload[%q] = %s, want %s", field, raw, want)
		}
	}

	rewritten, err := parser.RewriteModelName(payload, "backend-model")
	if err != nil {
		t.Fatalf("RewriteModelName() error = %v", err)
	}
	got, err := reqcommon.MarshalRequestBody(rewritten.(request.PayloadMap))
	if err != nil {
		t.Fatalf("MarshalRequestBody() error = %v", err)
	}
	want := `{"input":` + input + `,"instructions":` + instructions + `,"model":"backend-model"}`
	if string(got) != want {
		t.Errorf("rewritten body = %s, want %s", got, want)
	}
}

func TestOpenAIParser_RewriteModelNamePreservesTokenInput(t *testing.T) {
	parser := NewOpenAIParser()
	tests := []struct {
		name, path, tokenField, body, wantTokens string
	}{
		{ //#nosec G101 -- tokenField names a JSON field, not a credential
			name:       "nested completions",
			path:       "/v1/completions",
			tokenField: "prompt",
			body:       `{"model":"client-model","prompt":[[1,2],[3,4294967295]],"max_tokens":8}`,
			wantTokens: `[[1,2],[3,4294967295]]`,
		},
		{
			name:       "embeddings exponent",
			path:       "/v1/embeddings",
			tokenField: "input",
			body:       `{"model":"client-model","input":[1e0],"encoding_format":"float"}`,
			wantTokens: `[1e0]`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result, err := parser.ParseRequest(context.Background(), []byte(tt.body), map[string]string{":path": tt.path})
			if err != nil {
				t.Fatalf("ParseRequest() error = %v", err)
			}
			payload, ok := result.Body.Payload.(request.PayloadMap)
			if !ok {
				t.Fatalf("Payload type = %T, want PayloadMap", result.Body.Payload)
			}

			rewritten, err := parser.RewriteModelName(payload, "backend-model")
			if err != nil {
				t.Fatalf("RewriteModelName() error = %v", err)
			}
			gotBytes, err := rewritten.Marshal()
			if err != nil {
				t.Fatalf("Marshal() error = %v", err)
			}

			var got map[string]json.RawMessage
			if err := json.Unmarshal(gotBytes, &got); err != nil {
				t.Fatalf("unmarshal rewritten payload: %v", err)
			}
			if string(got[tt.tokenField]) != tt.wantTokens {
				t.Errorf("rewritten %s = %s, want %s", tt.tokenField, got[tt.tokenField], tt.wantTokens)
			}
		})
	}
}

func TestOpenAIParser_ParseResponse(t *testing.T) {
	parser := NewOpenAIParser()

	tests := []struct {
		name        string
		body        []byte
		headers     map[string]string
		endOfStream bool
		want        *fwkrh.ParsedResponse
		wantErr     bool
	}{
		{
			name: "Chat Completion (uses prompt_tokens)",
			body: []byte(`{
				"object": "chat.completion",
				"usage": {
					"prompt_tokens": 10,
					"completion_tokens": 20,
					"total_tokens": 30
				}
			}`),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens:     10,
					CompletionTokens: 20,
					TotalTokens:      30,
				},
			},
		},
		{
			name: "Conversations API (uses input_tokens)",
			body: []byte(`{
				"object": "conversation",
				"usage": {
					"input_tokens": 15,
					"output_tokens": 25,
					"total_tokens": 40
				}
			}`),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens:     15,
					CompletionTokens: 25,
					TotalTokens:      40,
				},
			},
		},
		{
			name: "Full usage with standard cached token details",
			body: []byte(`{
					"object": "chat.completion",
					"usage": {
						"prompt_tokens": 100,
						"completion_tokens": 50,
						"total_tokens": 150,
						"prompt_tokens_details": {
							"cached_tokens": 40
						}
					}
			}`),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens:     100,
					CompletionTokens: 50,
					TotalTokens:      150,
					PromptTokenDetails: &request.PromptTokenDetails{
						CachedTokens: 40,
					},
				},
			},
		},
		{
			name: "Responses API with cached input token details",
			body: []byte(`{
				"object": "response",
				"usage": {
					"input_tokens": 100,
					"output_tokens": 50,
					"total_tokens": 150,
					"input_tokens_details": {
						"cached_tokens": 40
					}
				}
			}`),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens:     100,
					CompletionTokens: 50,
					TotalTokens:      150,
					PromptTokenDetails: &request.PromptTokenDetails{
						CachedTokens: 40,
					},
				},
			},
		},
		{
			name: "Fallback logic (unknown object type)",
			body: []byte(`{
				"object": "unknown_type",
				"usage": {
					"input_tokens": 5,
					"completion_tokens": 5,
					"total_tokens": 10
				}
			}`),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens:     5,
					CompletionTokens: 5,
					TotalTokens:      10,
				},
			},
		},
		{
			name: "Missing usage field returns error",
			body: []byte(`{"object": "chat.completion"}`),
			want: &fwkrh.ParsedResponse{
				Usage: nil,
			},
		},
		{
			name:    "Invalid JSON returns error",
			body:    []byte(`{malformed`),
			wantErr: true,
		},
		{
			name:    "Audio stream chunk",
			body:    []byte{0x52, 0x49, 0x46, 0x46},
			headers: map[string]string{reqcommon.HeaderContentType: "audio/wav"},
			want: &fwkrh.ParsedResponse{
				Usage: nil,
			},
		},
		{
			name: "Audio response with usage headers",
			body: []byte{0x52, 0x49, 0x46, 0x46},
			headers: map[string]string{
				"Content-Type":                   "audio/wav; charset=binary",
				"X-Vllm-Omni-Input-Tokens":       "12",
				"X-Vllm-Omni-Output-Tokens":      "24",
				"X-Vllm-Omni-Total-Tokens":       "36",
				"X-Vllm-Omni-Input-Text-Tokens":  "7",
				"X-Vllm-Omni-Input-Audio-Tokens": "5",
			},
			endOfStream: true,
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens:     12,
					CompletionTokens: 24,
					TotalTokens:      36,
				},
			},
		},
		{
			name:        "Video response without usage headers",
			body:        []byte{0x00, 0x00, 0x00, 0x18, 0x66, 0x74, 0x79, 0x70},
			headers:     map[string]string{reqcommon.HeaderContentType: "video/mp4"},
			endOfStream: true,
			want: &fwkrh.ParsedResponse{
				Usage: nil,
			},
		},
		{
			name: "Video response with usage headers",
			body: []byte{0x00, 0x00, 0x00, 0x18, 0x66, 0x74, 0x79, 0x70},
			headers: map[string]string{
				reqcommon.HeaderContentType: "video/mp4",
				"X-Vllm-Omni-Input-Tokens":  "9",
				"X-Vllm-Omni-Output-Tokens": "30",
				"X-Vllm-Omni-Total-Tokens":  "39",
			},
			endOfStream: true,
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens:     9,
					CompletionTokens: 30,
					TotalTokens:      39,
				},
			},
		},
		{
			name: "Octet-stream response with malformed usage headers",
			body: []byte{0x00, 0x01, 0x02},
			headers: map[string]string{
				reqcommon.HeaderContentType:      "application/octet-stream",
				"x-vllm-omni-input-tokens":       "invalid",
				"x-vllm-omni-output-tokens":      "-1",
				"x-vllm-omni-total-tokens":       "3.5",
				"x-vllm-omni-input-audio-tokens": "3",
			},
			endOfStream: true,
			want: &fwkrh.ParsedResponse{
				Usage: nil,
			},
		},
		{
			// response_format text: plain text carries no usage, and parsing
			// it as JSON would only log an error per response.
			name: "Plain-text transcription response",
			body: []byte(" Hello there.\n"),
			headers: map[string]string{
				reqcommon.HeaderContentType: "text/plain",
			},
			want:    nil,
			wantErr: false,
		},
		{
			name: "SRT transcription response",
			body: []byte("1\n00:00:00,000 --> 00:00:01,000\nHello\n\n"),
			headers: map[string]string{
				reqcommon.HeaderContentType: "application/x-subrip",
			},
			want:    nil,
			wantErr: false,
		},
		{
			name: "VTT transcription response",
			body: []byte("WEBVTT\n\n00:00.000 --> 00:01.000\nHello\n"),
			headers: map[string]string{
				reqcommon.HeaderContentType: "text/vtt",
			},
			want:    nil,
			wantErr: false,
		},
		{
			name: "JSON transcription response with duration usage",
			body: []byte(`{"text":" you","usage":{"type":"duration","seconds":1}}`),
			headers: map[string]string{
				reqcommon.HeaderContentType: "application/json",
			},
			// The duration usage shape carries no token fields, so usage
			// parses to zero values rather than nil.
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parser.ParseResponse(context.Background(), tt.body, tt.headers, tt.endOfStream)
			if (err != nil) != tt.wantErr {
				t.Fatalf("ParseResponse() error = %v, wantErr %v", err, tt.wantErr)
			}
			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Errorf("ParseResponse() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestOpenAIParser_ParseResponse_Streaming(t *testing.T) {
	parser := NewOpenAIParser()

	tests := []struct {
		name  string
		chunk []byte
		want  *fwkrh.ParsedResponse
	}{
		{
			name:  "Single data chunk with usage",
			chunk: []byte("data: {\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":10,\"total_tokens\":17}}\n"),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens:     7,
					CompletionTokens: 10,
					TotalTokens:      17,
				},
				StreamedEvents: 1,
			},
		},
		{
			name:  "Usage and DONE in the same multi-line response",
			chunk: []byte("data: {\"usage\":{\"prompt_tokens\":10,\"prompt_tokens_details\":{\"cached_tokens\":10}}}\ndata: [DONE]"),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens: 10,
					PromptTokenDetails: &request.PromptTokenDetails{
						CachedTokens: 10,
					},
				},
				StreamedEvents: 1,
			},
		},
		{
			name:  "Chunk without usage returns ParsedResponse with nil usage",
			chunk: []byte(`data: {"choices":[{"text":"hello"}]}`),
			want: &fwkrh.ParsedResponse{
				Usage:          nil,
				StreamedEvents: 1,
			},
		},
		{
			name:  "Chunk with usage text but no usage object returns nil usage",
			chunk: []byte(`data: {"choices":[{"delta":{"content":"usage"}}]}`),
			want: &fwkrh.ParsedResponse{
				Usage:          nil,
				StreamedEvents: 1,
			},
		},
		{
			name:  "DONE message returns error",
			chunk: []byte(`data: [DONE]`),
			want: &fwkrh.ParsedResponse{
				Usage: nil,
			},
		},
		{
			name:  "CRLF terminator is not counted",
			chunk: []byte("data: {\"choices\":[{\"text\":\"a\"}]}\r\ndata: [DONE]\r\n"),
			want: &fwkrh.ParsedResponse{
				Usage:          nil,
				StreamedEvents: 1,
			},
		},
		{
			name:  "Event cut after the prefix is counted with the prefix half",
			chunk: []byte("data: {\"choices\":[{\"text\":\"a\"}]}\ndata: {\"cho"),
			want: &fwkrh.ParsedResponse{
				Usage:          nil,
				StreamedEvents: 2,
			},
		},
		{
			name:  "Event cut inside the prefix is dropped",
			chunk: []byte(`ta: {"choices":[{"text":"b"}]}`),
			want: &fwkrh.ParsedResponse{
				Usage:          nil,
				StreamedEvents: 0,
			},
		},
		{
			name:  "Terminator cut mid-token is counted as an event",
			chunk: []byte(`data: [DO`),
			want: &fwkrh.ParsedResponse{
				Usage:          nil,
				StreamedEvents: 1,
			},
		},
		{
			name:  "Malformed JSON in stream (skipped)",
			chunk: []byte(`data: {bad-json}\ndata: {\"usage\":{\"total_tokens\":5}}`),
			want: &fwkrh.ParsedResponse{
				Usage:          nil,
				StreamedEvents: 1,
			},
		},
		{
			name:  "ResponsesAPI streaming with full response",
			chunk: []byte("event: response.completed\ndata: {\"response\":{\"id\":\"resp_8e38bd02b4f56572\",\"model\":\"Qwen/Qwen3-32B\",\"object\":\"response\",\"usage\":{\"input_tokens\":31,\"input_tokens_details\":{\"cached_tokens\":16},\"output_tokens\":3,\"output_tokens_details\":{\"reasoning_tokens\":0},\"total_tokens\":34}},\"type\":\"response.completed\"}"),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens:     31,
					CompletionTokens: 3,
					TotalTokens:      34,
					PromptTokenDetails: &request.PromptTokenDetails{
						CachedTokens: 16,
					},
				},
				StreamedEvents: 1,
			},
		},
		{
			name:  "ResponsesAPI without response.completed type returns nil",
			chunk: []byte("event: response.in_progress\ndata: {\"response\":{\"usage\":{\"input_tokens\":31,\"output_tokens\":3}},\"type\":\"response.in_progress\"}"),
			want: &fwkrh.ParsedResponse{
				Usage:          nil,
				StreamedEvents: 1,
			},
		},
		{
			name:  "ResponsesAPI incomplete terminal event carries usage",
			chunk: []byte("event: response.incomplete\ndata: {\"response\":{\"status\":\"incomplete\",\"incomplete_details\":{\"reason\":\"max_output_tokens\"},\"usage\":{\"input_tokens\":10,\"output_tokens\":3,\"total_tokens\":13}},\"type\":\"response.incomplete\"}"),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens:     10,
					CompletionTokens: 3,
					TotalTokens:      13,
				},
				StreamedEvents: 1,
				FinishReason:   reqcommon.FinishReasonLength,
			},
		},
		{
			name:  "ResponsesAPI failed terminal event carries usage",
			chunk: []byte("event: response.failed\ndata: {\"response\":{\"status\":\"failed\",\"usage\":{\"input_tokens\":10,\"output_tokens\":0,\"total_tokens\":10}},\"type\":\"response.failed\"}"),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens:     10,
					CompletionTokens: 0,
					TotalTokens:      10,
				},
				StreamedEvents: 1,
				FinishReason:   "failed",
			},
		},
		{
			name:  "ResponsesAPI with multiple events extracts from completed",
			chunk: []byte("event: response.output_text.delta\ndata: {\"delta\":\"Hello\",\"type\":\"response.output_text.delta\"}\n\nevent: response.completed\ndata: {\"response\":{\"usage\":{\"input_tokens\":39,\"output_tokens\":10,\"total_tokens\":49}},\"type\":\"response.completed\"}"),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens:     39,
					CompletionTokens: 10,
					TotalTokens:      49,
				},
				StreamedEvents: 2,
			},
		},
		{
			name:  "Speech audio done event",
			chunk: []byte("event: speech.audio.delta\ndata: {\"type\":\"speech.audio.delta\",\"audio\":\"UklGRg==\",\"response_format\":\"pcm\"}\n\nevent: speech.audio.done\ndata: {\"type\":\"speech.audio.done\",\"usage\":{\"input_tokens\":12,\"output_tokens\":24,\"total_tokens\":36}}"),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens:     12,
					CompletionTokens: 24,
					TotalTokens:      36,
				},
				StreamedEvents: 2,
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parser.ParseResponse(context.Background(), tt.chunk, map[string]string{reqcommon.HeaderContentType: reqcommon.MediaTypeEventStream}, true)
			if err != nil {
				t.Fatalf("ParseStreamResponse() error = %v", err)
			}
			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Errorf("ParseStreamResponse() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestHeaderValue(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name    string
		headers map[string]string
		key     string
		want    string
		wantOK  bool
	}{
		{
			name:   "nil_map",
			key:    reqcommon.HeaderContentType,
			wantOK: false,
		},
		{
			name:    "empty_map",
			headers: map[string]string{},
			key:     reqcommon.HeaderContentType,
			wantOK:  false,
		},
		{
			name:    "exact_case_hit",
			headers: map[string]string{":status": "200", reqcommon.HeaderContentType: reqcommon.MediaTypeEventStream},
			key:     reqcommon.HeaderContentType,
			want:    reqcommon.MediaTypeEventStream,
			wantOK:  true,
		},
		{
			name:    "exact_case_empty_value",
			headers: map[string]string{reqcommon.HeaderContentType: ""},
			key:     reqcommon.HeaderContentType,
			want:    "",
			wantOK:  true,
		},
		{
			name:    "case_insensitive_hit",
			headers: map[string]string{"Content-Type": "application/json"},
			key:     reqcommon.HeaderContentType,
			want:    "application/json",
			wantOK:  true,
		},
		{
			name:    "exact_case_wins_over_mixed_case",
			headers: map[string]string{reqcommon.HeaderContentType: reqcommon.MediaTypeEventStream, "Content-Type": "application/json"},
			key:     reqcommon.HeaderContentType,
			want:    reqcommon.MediaTypeEventStream,
			wantOK:  true,
		},
		{
			name:    "exact_case_empty_wins_over_mixed_case",
			headers: map[string]string{reqcommon.HeaderContentType: "", "Content-Type": "application/json"},
			key:     reqcommon.HeaderContentType,
			want:    "",
			wantOK:  true,
		},
		{
			name:    "missing_key",
			headers: map[string]string{":status": "200", "server": "uvicorn"},
			key:     reqcommon.HeaderContentType,
			wantOK:  false,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			// Repeat to catch non-deterministic map iteration if the exact-case lookup is bypassed.
			for range 64 {
				got, ok := headerValue(tc.headers, tc.key)
				if got != tc.want || ok != tc.wantOK {
					t.Fatalf("headerValue(%q) = (%q, %v), want (%q, %v)", tc.key, got, ok, tc.want, tc.wantOK)
				}
			}
		})
	}
}

func BenchmarkOpenAIParser_ParseResponse_Streaming(b *testing.B) {
	parser := NewOpenAIParser()
	tests := []struct {
		name  string
		chunk []byte
	}{
		{
			name:  "without_usage",
			chunk: []byte(`data: {"id":"chatcmpl-1","choices":[{"delta":{"content":"hello"}}]}`),
		},
		{
			name:  "with_usage",
			chunk: []byte(`data: {"usage":{"prompt_tokens":7,"completion_tokens":10,"total_tokens":17}}`),
		},
		{
			name:  "usage_null",
			chunk: []byte(`data: {"id":"chatcmpl-41764c93-f9d2-4f31-be08-3ba04fa25394","object":"chat.completion.chunk","created":1740002445,"model":"meta-llama/Llama-3.1-8B-Instruct","choices":[{"index":0,"delta":{"content":"hello"},"logprobs":null,"finish_reason":null}],"usage":null}`),
		},
		{
			name:  "usage_null_spaced",
			chunk: []byte(`data: {"id": "chatcmpl-41764c93-f9d2-4f31-be08-3ba04fa25394", "object": "chat.completion.chunk", "created": 1740002445, "model": "meta-llama/Llama-3.1-8B-Instruct", "choices": [{"index": 0, "delta": {"content": "hello"}, "logprobs": null, "finish_reason": null}], "usage": null}`),
		},
		{
			name:  "responses_completed",
			chunk: []byte("event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"status\":\"completed\",\"usage\":{\"input_tokens\":512,\"output_tokens\":128,\"total_tokens\":640,\"input_tokens_details\":{\"cached_tokens\":256}}}}\n\n"),
		},
		{
			name:  "speech_audio_done",
			chunk: []byte("event: speech.audio.done\ndata: {\"type\":\"speech.audio.done\",\"usage\":{\"input_tokens\":12,\"output_tokens\":24,\"total_tokens\":36}}\n\n"),
		},
	}

	for _, tt := range tests {
		b.Run(tt.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				if _, err := parser.parseStreamResponse(tt.chunk); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestOpenAIParser_Claims(t *testing.T) {
	parser := NewOpenAIParser()
	got := parser.Claims()
	want := fwkrh.Claims{
		Paths: []string{
			chatCompletionsAPI,
			completionsAPI,
			embeddingsAPI,
			responsesAPI,
			conversationsAPI,
			chatCompletionsAPI + "/render",
			completionsAPI + "/render",
			responsesAPI + "/render",
			imagesGenerationsAPI,
			imagesEditsAPI,
			videosAPI,
			videosSyncAPI,
			audioSpeechAPI,
			audioTranscriptionsAPI,
			audioTranslationsAPI,
			request.DecisionsPathSuffix,
			audioGenerateAPI,
		},
		Protocols: []v1.AppProtocol{v1.AppProtocolH2C, v1.AppProtocolHTTP},
	}

	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Claims() mismatch (-want +got):\n%s", diff)
	}
}

// Benchmark tests for performance comparison
func BenchmarkExtractRequestData_Completions(b *testing.B) {
	body := map[string]any{
		"model":  "test",
		"prompt": "test prompt",
	}
	headers := map[string]string{":path": "/v1/completions"}
	parser := NewOpenAIParser()

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		jsonBytes, err := json.Marshal(body)
		if err != nil {
			b.Errorf("body cannot be marshalled to JSON bytes")
		}
		_, err = parser.ParseRequest(context.Background(), jsonBytes, headers)
		if err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkExtractRequestData_ChatCompletions(b *testing.B) {
	body := map[string]any{
		"model": "test",
		"messages": []any{
			map[string]any{"role": "user", "content": "hello"},
		},
	}
	headers := map[string]string{":path": "/v1/chat/completions"}
	parser := NewOpenAIParser()

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		jsonBytes, err := json.Marshal(body)
		if err != nil {
			b.Errorf("body cannot be marshalled to JSON bytes")
		}
		_, err = parser.ParseRequest(context.Background(), jsonBytes, headers)
		if err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkExtractRequestData_ChatCompletionsWithOptionals(b *testing.B) {
	body := map[string]any{
		"model": "test",
		"messages": []any{
			map[string]any{"role": "user", "content": "hello"},
		},
		"tools":                        []any{map[string]any{"type": "function"}},
		"documents":                    []any{map[string]any{"content": "doc"}},
		"chat_template":                "custom template",
		"return_assistant_tokens_mask": true,
		"continue_final_message":       true,
		"add_generation_prompt":        true,
		"chat_template_kwargs":         map[string]any{"key": "value"},
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		jsonBytes, err := json.Marshal(body)
		if err != nil {
			b.Errorf("body cannot be marshalled to JSON bytes")
		}
		_, _, err = parseChatCompletionsBodyAndEnvelope(jsonBytes)
		if err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkExtractRequestData_Responses(b *testing.B) {
	body := map[string]any{
		"model":        "gpt-4o",
		"input":        "How do I check if a Python object is an instance of a class?",
		"instructions": "You are a coding assistant that talks like a pirate.",
	}
	headers := map[string]string{":path": "/v1/responses"}
	parser := NewOpenAIParser()

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		jsonBytes, err := json.Marshal(body)
		if err != nil {
			b.Errorf("body cannot be marshalled to JSON bytes")
		}
		_, err = parser.ParseRequest(context.Background(), jsonBytes, headers)
		if err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkExtractRequestData_Conversations(b *testing.B) {
	body := map[string]any{
		"model": "gpt-4o",
		"items": []map[string]any{
			{"type": "message", "role": "user", "content": "Hello"},
		},
	}
	headers := map[string]string{":path": "/v1/conversations"}
	parser := NewOpenAIParser()

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		jsonBytes, err := json.Marshal(body)
		if err != nil {
			b.Errorf("body cannot be marshalled to JSON bytes")
		}
		_, err = parser.ParseRequest(context.Background(), jsonBytes, headers)
		if err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkExtractRequestData_Embeddings(b *testing.B) {
	body := map[string]any{
		"model": "text-embedding-3-small",
		"input": "The food was delicious and the waiter...",
	}
	headers := map[string]string{":path": "/v1/embeddings"}
	jsonBytes, err := json.Marshal(body)
	if err != nil {
		b.Fatal(err)
	}
	parser := NewOpenAIParser()

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, err = parser.ParseRequest(context.Background(), jsonBytes, headers)
		if err != nil {
			b.Fatal(err)
		}
	}
}

func TestOpenAIParser_ParseRequest_MaxOutputTokens(t *testing.T) {
	parser := NewOpenAIParser()

	tests := []struct {
		name    string
		headers map[string]string
		body    map[string]any
		want    *int64
	}{
		{
			name:    "completions max_tokens",
			headers: map[string]string{":path": "/v1/completions"},
			body:    map[string]any{"model": "m", "prompt": "p", "max_tokens": float64(64)},
			want:    ptr.To(int64(64)),
		},
		{
			name:    "completions max_tokens written as a decimal float",
			headers: map[string]string{":path": "/v1/completions"},
			body:    map[string]any{"model": "m", "prompt": "p", "max_tokens": json.Number("1000.0")},
			want:    ptr.To(int64(1000)),
		},
		{
			name:    "completions absent",
			headers: map[string]string{":path": "/v1/completions"},
			body:    map[string]any{"model": "m", "prompt": "p"},
			want:    nil,
		},
		{
			name:    "chat max_completion_tokens preferred over legacy max_tokens",
			headers: map[string]string{":path": "/v1/chat/completions"},
			body: map[string]any{
				"model":                 "m",
				"messages":              []any{map[string]any{"role": "user", "content": "hi"}},
				"max_completion_tokens": float64(100),
				"max_tokens":            float64(50),
			},
			want: ptr.To(int64(100)),
		},
		{
			name:    "chat legacy max_tokens fallback",
			headers: map[string]string{":path": "/v1/chat/completions"},
			body: map[string]any{
				"model":      "m",
				"messages":   []any{map[string]any{"role": "user", "content": "hi"}},
				"max_tokens": float64(50),
			},
			want: ptr.To(int64(50)),
		},
		{
			name:    "responses max_output_tokens",
			headers: map[string]string{":path": "/v1/responses"},
			body:    map[string]any{"input": "hi", "max_output_tokens": float64(32)},
			want:    ptr.To(int64(32)),
		},
		{
			name:    "explicit zero binds",
			headers: map[string]string{":path": "/v1/completions"},
			body:    map[string]any{"model": "m", "prompt": "p", "max_tokens": float64(0)},
			want:    ptr.To(int64(0)),
		},
		{
			name:    "negative ignored",
			headers: map[string]string{":path": "/v1/completions"},
			body:    map[string]any{"model": "m", "prompt": "p", "max_tokens": float64(-5)},
			want:    nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			bodyBytes, err := json.Marshal(tt.body)
			if err != nil {
				t.Fatalf("marshal body: %v", err)
			}
			got, err := parser.ParseRequest(context.Background(), bodyBytes, tt.headers)
			if err != nil {
				t.Fatalf("ParseRequest() error = %v", err)
			}
			if diff := cmp.Diff(tt.want, got.Body.MaxOutputTokens); diff != "" {
				t.Errorf("MaxOutputTokens mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

const videoFormFieldNumFrames = "num_frames"

type videoFormPart struct {
	name, value, filename, mediaType string
}

func buildVideoForm(tb testing.TB, parts ...videoFormPart) ([]byte, string) {
	tb.Helper()
	var body bytes.Buffer
	writer := multipart.NewWriter(&body)
	for _, part := range parts {
		if part.filename == "" {
			if err := writer.WriteField(part.name, part.value); err != nil {
				tb.Fatal(err)
			}
			continue
		}
		header := make(textproto.MIMEHeader)
		header.Set("Content-Disposition", "form-data; name=\""+part.name+"\"; filename=\""+part.filename+"\"")
		header.Set("Content-Type", part.mediaType)
		file, err := writer.CreatePart(header)
		if err != nil {
			tb.Fatal(err)
		}
		if _, err := file.Write([]byte(part.value)); err != nil {
			tb.Fatal(err)
		}
	}
	if err := writer.Close(); err != nil {
		tb.Fatal(err)
	}
	return body.Bytes(), writer.FormDataContentType()
}

func TestOpenAIParser_ParseRequestVideos(t *testing.T) {
	media := string([]byte{0, 1, 255, '\r', '\n', '-', '-', 137})
	body, ct := buildVideoForm(t,
		videoFormPart{name: "prompt", value: "a cinematic shot"},
		videoFormPart{name: "model", value: "wan-t2v"},
		videoFormPart{name: "negative_prompt", value: "blur"},
		videoFormPart{name: "size", value: "832x480"},
		videoFormPart{name: "seconds", value: "1"},
		videoFormPart{name: "width", value: "832"},
		videoFormPart{name: "height", value: "480"},
		videoFormPart{name: videoFormFieldNumFrames, value: "9"},
		videoFormPart{name: "fps", value: "16"},
		videoFormPart{name: "num_inference_steps", value: "4"},
		videoFormPart{name: "num_outputs_per_prompt", value: "2"},
		videoFormPart{name: "seed", value: "17"},
		videoFormPart{name: "input_reference", value: media, filename: "reference.mp4", mediaType: "video/mp4"},
		videoFormPart{name: "extra_params", value: "{\"preencode_mp4\":true}"},
	)
	want := &request.VideoGenerationRequest{
		Prompt: "a cinematic shot", NegativePrompt: "blur", Size: "832x480", Seconds: "1",
		Width: ptr.To[int64](832), Height: ptr.To[int64](480), NumFrames: ptr.To[int64](9),
		FPS: ptr.To(16.0), NumInferenceSteps: ptr.To[int64](4),
		NumOutputsPerPrompt: ptr.To[int64](2), Seed: ptr.To[int64](17),
	}
	parser := NewOpenAIParser()
	for _, path := range []string{"/v1/videos", "/v1/videos/sync"} {
		t.Run(path, func(t *testing.T) {
			result, err := parser.ParseRequest(context.Background(), body,
				map[string]string{":path": path, reqcommon.HeaderContentType: ct})
			if err != nil {
				t.Fatal(err)
			}
			if result.Body.Model != "wan-t2v" {
				t.Errorf("Model = %q, want wan-t2v", result.Body.Model)
			}
			if diff := cmp.Diff(want, result.Body.Videos); diff != "" {
				t.Errorf("Videos mismatch (-want +got):\n%s", diff)
			}
			raw, ok := result.Body.Payload.(request.RawPayload)
			if !ok {
				t.Fatalf("Payload = %T, want RawPayload", result.Body.Payload)
			}
			if !bytes.Equal(raw, body) {
				t.Error("forwarded multipart body differs from the received body")
			}
			if result.SkipResponseProcessing {
				t.Error("video response processing was skipped")
			}
		})
	}
}

// A request with message-array input, ordered questions, and extra top-level fields.
const decisionsRequest = `{"model":"Qwen/Qwen3-0.6B",` +
	`"input":[{"role":"user","content":[{"type":"input_text","text":"Charged twice"}]}],` +
	`"questions":[{"type":"predicate","name":"urgent","instructions":"Is it urgent?"},` +
	`{"type":"choice","name":"team","instructions":"Which team?","choices":[{"value":"billing"},{"value":true}]},` +
	`{"type":"score","name":"tone","instructions":"How upset?","levels":[{"label":"calm"},{"label":"furious"}]}],` +
	`"safety_identifier":"user-9007199254740993","cache_salt":"tenant-a"}`

var decisionsHeaders = map[string]string{":path": "/v1/decisions"}

func TestOpenAIParser_ParseDecisionsRequest(t *testing.T) {
	result, err := NewOpenAIParser().ParseRequest(context.Background(), []byte(decisionsRequest), decisionsHeaders)
	if err != nil {
		t.Fatalf("ParseRequest() error = %v", err)
	}
	if result.SkipResponseProcessing || !result.JSONValidated {
		t.Errorf("SkipResponseProcessing = %v, JSONValidated = %v, want false, true", result.SkipResponseProcessing, result.JSONValidated)
	}
	body := result.Body
	if body.Model != "Qwen/Qwen3-0.6B" || !body.RenderRequest {
		t.Errorf("body = {Model:%q RenderRequest:%v}, want model set and render request", body.Model, body.RenderRequest)
	}
	if !bytes.Equal(body.RawBody, []byte(decisionsRequest)) {
		t.Errorf("RawBody = %s, want the request bytes", body.RawBody)
	}
}

func TestOpenAIParser_ParseDecisionsRequest_StringInput(t *testing.T) {
	body := `{"model":"m","input":"Charged \"twice\"","questions":[{"type":"predicate","instructions":"q"}]}`
	result, err := NewOpenAIParser().ParseRequest(context.Background(), []byte(body), decisionsHeaders)
	if err != nil {
		t.Fatalf("ParseRequest() error = %v", err)
	}
	if got := string(result.Body.Payload.(request.PayloadMap)[reqcommon.FieldInput].(json.RawMessage)); got != `"Charged \"twice\""` {
		t.Errorf("input = %s, want it kept opaque", got)
	}
}

func TestOpenAIParser_ParseDecisionsRequest_Errors(t *testing.T) {
	for name, body := range map[string]string{
		"invalid json":        `{"model":`,
		"missing questions":   `{"model":"m","input":"s"}`,
		"questions as object": `{"model":"m","input":"s","questions":{"q":{"type":"predicate"}}}`,
	} {
		t.Run(name, func(t *testing.T) {
			if _, err := NewOpenAIParser().ParseRequest(context.Background(), []byte(body), decisionsHeaders); err == nil {
				t.Error("ParseRequest() error = nil, want an error")
			}
		})
	}
}

func TestOpenAIParser_ParseRequestVideosOptionalAndDuplicateFields(t *testing.T) {
	body, ct := buildVideoForm(t,
		videoFormPart{name: "model", value: "first"},
		videoFormPart{name: "model", value: "uploaded bytes", filename: "model.mp4", mediaType: "video/mp4"},
		videoFormPart{name: "prompt", value: "first prompt"},
		videoFormPart{name: "model", value: "last"},
		videoFormPart{name: "prompt", value: "海边日出"},
	)
	result, err := NewOpenAIParser().ParseRequest(context.Background(), body,
		map[string]string{":path": "/v1/videos", reqcommon.HeaderContentType: ct})
	if err != nil {
		t.Fatal(err)
	}
	if result.Body.Model != "last" || result.Body.Videos.Prompt != "海边日出" {
		t.Errorf("duplicate fields: Model=%q Prompt=%q", result.Body.Model, result.Body.Videos.Prompt)
	}
	want := &request.VideoGenerationRequest{Prompt: "海边日出", NumOutputsPerPrompt: ptr.To[int64](1)}
	if diff := cmp.Diff(want, result.Body.Videos); diff != "" {
		t.Errorf("Videos mismatch (-want +got):\n%s", diff)
	}
}

func TestOpenAIParser_ParseRequestVideosInvalidForms(t *testing.T) {
	parser := NewOpenAIParser()
	for _, tc := range []struct {
		name, field, value string
	}{
		{name: "missing prompt"},
		{name: "invalid width", field: "width", value: "wide"},
		{name: "integral float height", field: "height", value: "480.0"},
		{name: "fractional frames", field: videoFormFieldNumFrames, value: "9.5"},
		{name: "invalid fps", field: "fps", value: "fast"},
		{name: "NaN fps", field: "fps", value: "NaN"},
		{name: "Inf fps", field: "fps", value: "Inf"},
		{name: "negative Inf fps", field: "fps", value: "-Inf"},
		{name: "integral float steps", field: "num_inference_steps", value: "4.0"},
		{name: "steps with whitespace", field: "num_inference_steps", value: " 4 "},
		{name: "invalid outputs", field: "num_outputs_per_prompt", value: "two"},
		{name: "seed overflow", field: "seed", value: "9223372036854775808"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			parts := []videoFormPart{}
			if tc.name != "missing prompt" {
				parts = append(parts, videoFormPart{name: "prompt", value: "a cat"})
			}
			if tc.field != "" {
				parts = append(parts, videoFormPart{name: tc.field, value: tc.value})
			}
			body, ct := buildVideoForm(t, parts...)
			if _, err := parser.ParseRequest(context.Background(), body,
				map[string]string{":path": "/v1/videos", reqcommon.HeaderContentType: ct}); err == nil {
				t.Error("ParseRequest accepted invalid form")
			}
		})
	}
	body, ct := buildVideoForm(t, videoFormPart{name: "prompt", value: "a cat"})
	for _, badCT := range []string{"application/json", "multipart/form-data"} {
		if _, err := parser.ParseRequest(context.Background(), body,
			map[string]string{":path": "/v1/videos", reqcommon.HeaderContentType: badCT}); err == nil {
			t.Errorf("ParseRequest accepted content-type %q", badCT)
		}
	}
	if _, err := parser.ParseRequest(context.Background(), body[:len(body)-20],
		map[string]string{":path": "/v1/videos", reqcommon.HeaderContentType: ct}); err == nil {
		t.Error("ParseRequest accepted a truncated form")
	}
}

func TestOpenAIParser_ParseRequestVideosForwardsFieldBounds(t *testing.T) {
	for _, tc := range []struct {
		name  string
		parts []videoFormPart
		want  *request.VideoGenerationRequest
	}{
		{
			name: "non-positive fields",
			parts: []videoFormPart{
				{name: "width", value: "0"},
				{name: "height", value: "-1"},
				{name: videoFormFieldNumFrames, value: "0"},
				{name: "fps", value: "0"},
				{name: "num_inference_steps", value: "0"},
				{name: "num_outputs_per_prompt", value: "0"},
				{name: "seed", value: "-1"},
			},
			want: &request.VideoGenerationRequest{
				Prompt: "a cat", Width: ptr.To[int64](0), Height: ptr.To[int64](-1),
				NumFrames: ptr.To[int64](0), FPS: ptr.To(0.0),
				NumInferenceSteps: ptr.To[int64](0), NumOutputsPerPrompt: ptr.To[int64](0), Seed: ptr.To[int64](-1),
			},
		},
		{
			name: "fields above backend limits",
			parts: []videoFormPart{
				{name: "num_inference_steps", value: "201"},
				{name: "num_outputs_per_prompt", value: "11"},
			},
			want: &request.VideoGenerationRequest{
				Prompt: "a cat", NumInferenceSteps: ptr.To[int64](201), NumOutputsPerPrompt: ptr.To[int64](11),
			},
		},
	} {
		for _, path := range []string{"/v1/videos", "/v1/videos/sync"} {
			t.Run(tc.name+path, func(t *testing.T) {
				parts := append([]videoFormPart{{name: "prompt", value: "a cat"}}, tc.parts...)
				body, ct := buildVideoForm(t, parts...)
				result, err := NewOpenAIParser().ParseRequest(context.Background(), body,
					map[string]string{":path": path, reqcommon.HeaderContentType: ct})
				if err != nil {
					t.Fatal(err)
				}
				if diff := cmp.Diff(tc.want, result.Body.Videos); diff != "" {
					t.Errorf("Videos mismatch (-want +got):\n%s", diff)
				}
				raw, ok := result.Body.Payload.(request.RawPayload)
				if !ok || !bytes.Equal(raw, body) {
					t.Errorf("Payload = %T, want unchanged RawPayload", result.Body.Payload)
				}
			})
		}
	}
}

func TestOpenAIParser_ImagesEditsSharesMultipartReader(t *testing.T) {
	media := string([]byte{0, 255, '\r', '\n'})
	body, ct := buildVideoForm(t,
		videoFormPart{name: "prompt", value: "add a hat"},
		videoFormPart{name: "n", value: "2"},
		videoFormPart{name: "image", value: media, filename: "input.png", mediaType: "image/png"},
	)
	result, err := NewOpenAIParser().ParseRequest(context.Background(), body,
		map[string]string{":path": "/v1/images/edits", reqcommon.HeaderContentType: ct})
	if err != nil {
		t.Fatal(err)
	}
	want := &request.ImagesGenerationsRequest{
		Prompt: "add a hat",
		N:      ptr.To[int64](2),
		InputImages: []request.UploadedMedia{{
			ContentType: "image/png",
			SizeBytes:   int64(len(media)),
			Head:        []byte(media),
			Hash:        xxhash.Sum64([]byte(media)),
		}},
	}
	if diff := cmp.Diff(want, result.Body.Images); diff != "" {
		t.Errorf("Images mismatch (-want +got):\n%s", diff)
	}
	raw, ok := result.Body.Payload.(request.RawPayload)
	if !ok || !bytes.Equal(raw, body) {
		t.Errorf("Payload = %T, want unchanged RawPayload", result.Body.Payload)
	}
}

// The uploaded image part is captured for input-cost estimation: size, head,
// content type, and a hash of the full stream. A file part under any other
// name is not the conditioning image and is ignored.
func TestOpenAIParser_ImagesEditsCapturesImagePart(t *testing.T) {
	media := strings.Repeat("x", request.UploadedMediaHeadBytes+2048)
	body, ct := buildVideoForm(t,
		videoFormPart{name: "prompt", value: "add a hat"},
		videoFormPart{name: "image", value: media, filename: "input.png", mediaType: "image/png"},
		videoFormPart{name: "mask", value: "maskbytes", filename: "mask.png", mediaType: "image/png"},
	)
	result, err := NewOpenAIParser().ParseRequest(context.Background(), body,
		map[string]string{":path": "/v1/images/edits", reqcommon.HeaderContentType: ct})
	if err != nil {
		t.Fatal(err)
	}
	if got := len(result.Body.Images.InputImages); got != 1 {
		t.Fatalf("captured %d image parts, want 1", got)
	}
	image := result.Body.Images.InputImages[0]
	if image.SizeBytes != int64(len(media)) {
		t.Errorf("SizeBytes = %d, want %d", image.SizeBytes, len(media))
	}
	if len(image.Head) != request.UploadedMediaHeadBytes || string(image.Head) != media[:request.UploadedMediaHeadBytes] {
		t.Errorf("Head = %d bytes, want the leading %d", len(image.Head), request.UploadedMediaHeadBytes)
	}
	if image.Hash != xxhash.Sum64String(media) {
		t.Error("Hash does not cover the full image part")
	}
	if image.ContentType != "image/png" {
		t.Errorf("ContentType = %q, want image/png", image.ContentType)
	}
}

// A multi-image edit captures every image part in form order, whether sent as
// repeated "image" parts or under the "image[]" alias; the mask stays ignored.
func TestOpenAIParser_ImagesEditsCapturesEveryImagePart(t *testing.T) {
	first, second, third := "first-image", "second-image-bytes", "third"
	body, ct := buildVideoForm(t,
		videoFormPart{name: "prompt", value: "merge these"},
		videoFormPart{name: "image", value: first, filename: "a.png", mediaType: "image/png"},
		videoFormPart{name: "image", value: second, filename: "b.jpg", mediaType: "image/jpeg"},
		videoFormPart{name: "mask", value: "maskbytes", filename: "mask.png", mediaType: "image/png"},
		videoFormPart{name: "image[]", value: third, filename: "c.webp", mediaType: "image/webp"},
	)
	result, err := NewOpenAIParser().ParseRequest(context.Background(), body,
		map[string]string{":path": "/v1/images/edits", reqcommon.HeaderContentType: ct})
	if err != nil {
		t.Fatal(err)
	}
	want := []request.UploadedMedia{
		{ContentType: "image/png", SizeBytes: int64(len(first)), Head: []byte(first), Hash: xxhash.Sum64String(first)},
		{ContentType: "image/jpeg", SizeBytes: int64(len(second)), Head: []byte(second), Hash: xxhash.Sum64String(second)},
		{ContentType: "image/webp", SizeBytes: int64(len(third)), Head: []byte(third), Hash: xxhash.Sum64String(third)},
	}
	if diff := cmp.Diff(want, result.Body.Images.InputImages); diff != "" {
		t.Errorf("InputImages mismatch (-want +got):\n%s", diff)
	}
}

// A request without an image part (or a generations request, which shares the
// typed body) leaves the captured media at its zero value.
func TestOpenAIParser_ImagesEditsNoImagePart(t *testing.T) {
	body, ct := buildVideoForm(t,
		videoFormPart{name: "prompt", value: "add a hat"},
		videoFormPart{name: "other", value: "not an image", filename: "other.bin", mediaType: "application/octet-stream"},
	)
	result, err := NewOpenAIParser().ParseRequest(context.Background(), body,
		map[string]string{":path": "/v1/images/edits", reqcommon.HeaderContentType: ct})
	if err != nil {
		t.Fatal(err)
	}
	if images := result.Body.Images.InputImages; len(images) != 0 {
		t.Errorf("InputImages = %+v, want none", images)
	}
}

func TestOpenAIParser_ParseRequestTranscriptions(t *testing.T) {
	media := string([]byte{0, 1, 255, '\r', '\n', '-', '-', 137})
	body, ct := buildVideoForm(t,
		videoFormPart{name: "file", value: media, filename: "audio.mp3", mediaType: "audio/mpeg"},
		videoFormPart{name: "model", value: "whisper-large-v3"},
		videoFormPart{name: "language", value: "en"},
		videoFormPart{name: "prompt", value: "previous segment text"},
		videoFormPart{name: "hotwords", value: "llm-d router"},
		videoFormPart{name: "max_completion_tokens", value: "128"},
		videoFormPart{name: "response_format", value: "verbose_json"},
		videoFormPart{name: "stream", value: "true"},
		videoFormPart{name: "model", value: "uploaded bytes", filename: "model.txt", mediaType: "text/plain"},
	)
	for _, path := range []string{"/v1/audio/transcriptions", "/v1/audio/translations"} {
		t.Run(path, func(t *testing.T) {
			result, err := NewOpenAIParser().ParseRequest(context.Background(), body,
				map[string]string{":path": path, reqcommon.HeaderContentType: ct})
			if err != nil {
				t.Fatal(err)
			}
			if result.Body.Model != "whisper-large-v3" {
				t.Errorf("Model = %q, want whisper-large-v3", result.Body.Model)
			}
			if !result.Body.Stream {
				t.Error("Stream = false, want true")
			}
			audio := result.Body.Transcriptions.Audio
			if result.Body.Transcriptions.Prompt != "previous segment text" {
				t.Errorf("Prompt = %q, want the conditioning text", result.Body.Transcriptions.Prompt)
			}
			if result.Body.Transcriptions.Hotwords != "llm-d router" {
				t.Errorf("Hotwords = %q, want the hotwords text", result.Body.Transcriptions.Hotwords)
			}
			if result.Body.MaxOutputTokens == nil || *result.Body.MaxOutputTokens != 128 {
				t.Errorf("MaxOutputTokens = %v, want 128", result.Body.MaxOutputTokens)
			}
			if audio.SizeBytes != int64(len(media)) || string(audio.Head) != media {
				t.Errorf("Audio = {SizeBytes:%d HeadLen:%d}, want the file part of %d bytes", audio.SizeBytes, len(audio.Head), len(media))
			}
			if audio.Hash != xxhash.Sum64([]byte(media)) {
				t.Error("Audio.Hash does not cover the file part's full stream")
			}
			if audio.ContentType != "audio/mpeg" {
				t.Errorf("Audio.ContentType = %q, want audio/mpeg", audio.ContentType)
			}
			raw, ok := result.Body.Payload.(request.RawPayload)
			if !ok {
				t.Fatalf("Payload = %T, want RawPayload", result.Body.Payload)
			}
			if !bytes.Equal(raw, body) {
				t.Error("forwarded multipart body differs from the received body")
			}
			if result.SkipResponseProcessing {
				t.Error("transcriptions response processing was skipped")
			}
		})
	}
}

func TestOpenAIParser_ParseRequestTranscriptionsFileOnly(t *testing.T) {
	body, ct := buildVideoForm(t,
		videoFormPart{name: "file", value: "audio", filename: "a.wav", mediaType: "audio/wav"})
	result, err := NewOpenAIParser().ParseRequest(context.Background(), body,
		map[string]string{":path": "/v1/audio/transcriptions", reqcommon.HeaderContentType: ct})
	if err != nil {
		t.Fatal(err)
	}
	if result.Body.Model != "" || result.Body.Stream {
		t.Errorf("body = {Model:%q Stream:%v}, want zero values", result.Body.Model, result.Body.Stream)
	}
	audio := result.Body.Transcriptions.Audio
	if audio.SizeBytes != 5 || string(audio.Head) != "audio" || audio.ContentType != "audio/wav" {
		t.Errorf("Audio = {SizeBytes:%d Head:%q ContentType:%q}, want the captured file part", audio.SizeBytes, audio.Head, audio.ContentType)
	}
}

// A file part larger than the head bound retains only its leading bytes, while
// the size and hash cover the full stream.
func TestOpenAIParser_ParseRequestTranscriptionsHeadBound(t *testing.T) {
	content := strings.Repeat("a", request.UploadedMediaHeadBytes+4096)
	body, ct := buildVideoForm(t,
		videoFormPart{name: "file", value: content, filename: "a.wav", mediaType: "audio/wav"})
	result, err := NewOpenAIParser().ParseRequest(context.Background(), body,
		map[string]string{":path": "/v1/audio/transcriptions", reqcommon.HeaderContentType: ct})
	if err != nil {
		t.Fatal(err)
	}
	audio := result.Body.Transcriptions.Audio
	if audio.SizeBytes != int64(len(content)) {
		t.Errorf("SizeBytes = %d, want %d", audio.SizeBytes, len(content))
	}
	if len(audio.Head) != request.UploadedMediaHeadBytes {
		t.Errorf("len(Head) = %d, want %d", len(audio.Head), request.UploadedMediaHeadBytes)
	}
	if audio.Hash != xxhash.Sum64String(content) {
		t.Error("Hash does not cover the full file part")
	}
}

// A form truncated inside the file part -- not just inside the trailing
// boundary -- must fail in the file reader rather than pass with a short
// capture.
func TestOpenAIParser_ParseRequestTranscriptionsTruncatedFilePart(t *testing.T) {
	content := strings.Repeat("a", 8192)
	body, ct := buildVideoForm(t,
		videoFormPart{name: "file", value: content, filename: "a.wav", mediaType: "audio/wav"},
		videoFormPart{name: "model", value: "whisper-large-v3"})
	// Cut inside the file part, past the part header and well before the
	// closing boundary.
	cut := len(body) - 200
	if _, err := NewOpenAIParser().ParseRequest(context.Background(), body[:cut],
		map[string]string{":path": "/v1/audio/transcriptions", reqcommon.HeaderContentType: ct}); err == nil {
		t.Error("ParseRequest accepted a form truncated inside the file part")
	}
}

func TestOpenAIParser_ParseRequestTranscriptionsInvalidForms(t *testing.T) {
	parser := NewOpenAIParser()
	headersFor := func(ct string) map[string]string {
		return map[string]string{":path": "/v1/audio/transcriptions", reqcommon.HeaderContentType: ct}
	}
	body, ct := buildVideoForm(t, videoFormPart{name: "model", value: "whisper-large-v3"})
	invalidStream, invalidCT := buildVideoForm(t,
		videoFormPart{name: "model", value: "whisper-large-v3"},
		videoFormPart{name: "stream", value: "maybe"})
	if _, err := parser.ParseRequest(context.Background(), invalidStream, headersFor(invalidCT)); err == nil {
		t.Error("ParseRequest accepted an invalid stream field")
	}
	for _, badCT := range []string{"application/json", "multipart/form-data"} {
		if _, err := parser.ParseRequest(context.Background(), body, headersFor(badCT)); err == nil {
			t.Errorf("ParseRequest accepted content-type %q", badCT)
		}
	}
	if _, err := parser.ParseRequest(context.Background(), body[:len(body)-20], headersFor(ct)); err == nil {
		t.Error("ParseRequest accepted a truncated form")
	}
}

func BenchmarkVideoParseRequest(b *testing.B) {
	media := strings.Repeat("m", 1<<20)
	for _, tc := range []struct {
		name, path string
		parts      []videoFormPart
	}{
		{name: "videos/1MiB-media", path: "/v1/videos", parts: []videoFormPart{
			{name: "prompt", value: strings.Repeat("a cinematic shot ", 16)},
			{name: "model", value: "wan-t2v"},
			{name: "width", value: "1280"}, {name: "height", value: "720"},
			{name: videoFormFieldNumFrames, value: "80"}, {name: "fps", value: "16"},
			{name: "num_inference_steps", value: "40"},
			{name: "input_reference", value: media, filename: "ref.mp4", mediaType: "video/mp4"},
		}},
		{name: "images-edits/1MiB-media", path: "/v1/images/edits", parts: []videoFormPart{
			{name: "prompt", value: strings.Repeat("a cinematic shot ", 16)},
			{name: "n", value: "2"},
			{name: "image", value: media, filename: "in.png", mediaType: "image/png"},
		}},
	} {
		b.Run(tc.name, func(b *testing.B) {
			body, ct := buildVideoForm(b, tc.parts...)
			headers := map[string]string{":path": tc.path, reqcommon.HeaderContentType: ct}
			parser := NewOpenAIParser()
			b.SetBytes(int64(len(body)))
			b.ReportAllocs()
			for b.Loop() {
				if _, err := parser.ParseRequest(context.Background(), body, headers); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// The forwarded body keeps every field byte for byte when the router rewrites the model.
func TestOpenAIParser_DecisionsRewriteModelNameRoundTrip(t *testing.T) {
	parser := NewOpenAIParser()
	result, err := parser.ParseRequest(context.Background(), []byte(decisionsRequest), decisionsHeaders)
	if err != nil {
		t.Fatalf("ParseRequest() error = %v", err)
	}
	rewritten, err := parser.RewriteModelName(result.Body.Payload.(request.MarshalablePayload), "served-model")
	if err != nil {
		t.Fatalf("RewriteModelName() error = %v", err)
	}
	out, err := rewritten.(request.Marshaler).Marshal()
	if err != nil {
		t.Fatalf("Marshal() error = %v", err)
	}
	var got, want map[string]json.RawMessage
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal([]byte(decisionsRequest), &want); err != nil {
		t.Fatal(err)
	}
	if string(got["model"]) != `"served-model"` {
		t.Errorf("model = %s, want \"served-model\"", got["model"])
	}
	delete(got, "model")
	delete(want, "model")
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("forwarded fields mismatch (-want +got):\n%s", diff)
	}
}

func TestOpenAIParser_ParseDecisionsResponse(t *testing.T) {
	body := `{"model":"m","answers":[{"type":"predicate","name":"urgent","probability":0.1}],` +
		`"usage":{"input_tokens":254,"input_tokens_details":{"cached_tokens":200,"cache_write_tokens":0},` +
		`"output_tokens":3,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":257}}`
	got, err := NewOpenAIParser().ParseResponse(context.Background(), []byte(body), map[string]string{"content-type": "application/json"}, true)
	if err != nil {
		t.Fatalf("ParseResponse() error = %v", err)
	}
	want := &request.Usage{
		PromptTokens:       254,
		CompletionTokens:   3,
		TotalTokens:        257,
		PromptTokenDetails: &request.PromptTokenDetails{CachedTokens: 200},
	}
	if diff := cmp.Diff(want, got.Usage); diff != "" {
		t.Errorf("Usage mismatch (-want +got):\n%s", diff)
	}
}

// The speech request's conditioning fields reach the typed body: they carry no
// input weight but the prefix-cache salt derives from them.
func TestOpenAIParser_ParseRequestTextToSpeechConditioning(t *testing.T) {
	body := `{
		"model": "qwen3-tts",
		"input": "hello",
		"instructions": "cheerfully",
		"ref_text": "sample transcript",
		"cache_salt": "tenant-a",
		"voice": "vivian",
		"language": "en",
		"task_type": "CustomVoice",
		"ref_audio": "https://example.com/voice.wav",
		"ref_audio_2": "https://example.com/second-voice.wav",
		"x_vector_only_mode": false
	}`
	result, err := NewOpenAIParser().ParseRequest(context.Background(), []byte(body),
		map[string]string{":path": "/v1/audio/speech"})
	if err != nil {
		t.Fatal(err)
	}
	speech := result.Body.TextToSpeech
	if speech.Voice != "vivian" || speech.Language != "en" || speech.TaskType != "CustomVoice" {
		t.Errorf("conditioning = {Voice:%q Language:%q TaskType:%q}, want the request's fields", speech.Voice, speech.Language, speech.TaskType)
	}
	if string(speech.RefAudio) != `"https://example.com/voice.wav"` {
		t.Errorf("RefAudio = %s, want the raw field", speech.RefAudio)
	}
	if string(speech.RefAudio2) != `"https://example.com/second-voice.wav"` {
		t.Errorf("RefAudio2 = %s, want the raw field", speech.RefAudio2)
	}
	if speech.XVectorOnlyMode == nil || *speech.XVectorOnlyMode {
		t.Errorf("XVectorOnlyMode = %v, want false", speech.XVectorOnlyMode)
	}
	if speech.CacheSalt != "tenant-a" {
		t.Errorf("CacheSalt = %q, want tenant-a", speech.CacheSalt)
	}
}

// The engine accepts "speaker" as an alias of "voice", and both as a string
// or an object carrying an id; every form fills the same normalized field. A
// null or empty id is the default voice, while a missing id is refused.
func TestOpenAIParser_ParseRequestTextToSpeechSpeakerAlias(t *testing.T) {
	for name, field := range map[string]string{"voice": "voice", "speaker": "speaker"} {
		for form, tc := range map[string]struct {
			value string
			want  string
			bad   bool
		}{
			"string":          {value: `"ryan"`, want: "ryan"},
			"object":          {value: `{"id": "ryan"}`, want: "ryan"},
			"null":            {value: `null`},
			"object null id":  {value: `{"id": null}`},
			"object empty id": {value: `{"id": ""}`},
			"object no id":    {value: `{}`, bad: true},
			"number":          {value: `5`, bad: true},
		} {
			t.Run(name+"/"+form, func(t *testing.T) {
				body := `{"input": "hello", "` + field + `": ` + tc.value + `}`
				result, err := NewOpenAIParser().ParseRequest(context.Background(), []byte(body),
					map[string]string{":path": "/v1/audio/speech"})
				if tc.bad {
					if err == nil {
						t.Errorf("ParseRequest accepted %s", tc.value)
					}
					return
				}
				if err != nil {
					t.Fatal(err)
				}
				if result.Body.TextToSpeech.Voice != tc.want {
					t.Errorf("Voice = %q, want %q", result.Body.TextToSpeech.Voice, tc.want)
				}
			})
		}
	}
}

// The engine normalizes a Higgs Audio v3 references array into ref_audio and
// ref_text, so the parser carries it for the fingerprint.
func TestOpenAIParser_ParseRequestTextToSpeechReferences(t *testing.T) {
	body := `{"input": "hello", "references": [{"audio_path": "https://example.com/voice.wav", "text": "hello there"}]}`
	result, err := NewOpenAIParser().ParseRequest(context.Background(), []byte(body),
		map[string]string{":path": "/v1/audio/speech"})
	if err != nil {
		t.Fatal(err)
	}
	want := `[{"audio_path": "https://example.com/voice.wav", "text": "hello there"}]`
	if string(result.Body.TextToSpeech.References) != want {
		t.Errorf("References = %s, want %s", result.Body.TextToSpeech.References, want)
	}
}

// The engine resolves the two fields by key presence: a present "voice",
// including an explicit null, wins over "speaker".
func TestOpenAIParser_ParseRequestTextToSpeechVoiceTakesPrecedence(t *testing.T) {
	for body, want := range map[string]string{
		`{"input": "hello", "voice": "ryan", "speaker": "vivian"}`: "ryan",
		`{"input": "hello", "voice": null, "speaker": "ryan"}`:     "",
		`{"input": "hello", "voice": "", "speaker": "ryan"}`:       "",
		`{"input": "hello", "speaker": "ryan"}`:                    "ryan",
	} {
		t.Run(body, func(t *testing.T) {
			result, err := NewOpenAIParser().ParseRequest(context.Background(), []byte(body),
				map[string]string{":path": "/v1/audio/speech"})
			if err != nil {
				t.Fatal(err)
			}
			if result.Body.TextToSpeech.Voice != want {
				t.Errorf("Voice = %q, want %q", result.Body.TextToSpeech.Voice, want)
			}
		})
	}
}

// A number where a voice belongs is neither of the two shapes the engine
// normalizes; the request is refused rather than forwarded for the engine to
// reject with its own error.
func TestOpenAIParser_ParseRequestTextToSpeechInvalidVoice(t *testing.T) {
	for _, body := range []string{`{"input": "hello", "voice": 5}`, `{"input": "hello", "speaker": [1]}`} {
		if _, err := NewOpenAIParser().ParseRequest(context.Background(), []byte(body),
			map[string]string{":path": "/v1/audio/speech"}); err == nil {
			t.Errorf("ParseRequest accepted %s", body)
		}
	}
}

// An explicit JSON null and an absent conditioning field are the same None to
// the engine, so the parser keeps them the same typed body, and the salt
// derived from it is a pure function of that body.
func TestOpenAIParser_ParseRequestTextToSpeechNullFields(t *testing.T) {
	withNull, err := NewOpenAIParser().ParseRequest(context.Background(),
		[]byte(`{"input": "hello", "ref_audio": null, "ref_audio_2": null, "references": null, "speaker_embedding": null}`),
		map[string]string{":path": "/v1/audio/speech"})
	if err != nil {
		t.Fatal(err)
	}
	if withNull.Body.TextToSpeech.RefAudio != nil || withNull.Body.TextToSpeech.RefAudio2 != nil || withNull.Body.TextToSpeech.References != nil || withNull.Body.TextToSpeech.SpeakerEmbedding != nil {
		t.Errorf("null fields = {%v %v %v %v}, want all nil", withNull.Body.TextToSpeech.RefAudio, withNull.Body.TextToSpeech.RefAudio2, withNull.Body.TextToSpeech.References, withNull.Body.TextToSpeech.SpeakerEmbedding)
	}
	absent, err := NewOpenAIParser().ParseRequest(context.Background(), []byte(`{"input": "hello"}`),
		map[string]string{":path": "/v1/audio/speech"})
	if err != nil {
		t.Fatal(err)
	}
	if diff := cmp.Diff(absent.Body.TextToSpeech, withNull.Body.TextToSpeech); diff != "" {
		t.Errorf("null and absent conditioning must parse to the same body (-absent +null):\n%s", diff)
	}
}

func TestOpenAIParser_ParseResponse_Completion(t *testing.T) {
	parser := NewOpenAIParser()
	body := func(choices string) []byte {
		return []byte(`{"object":"text_completion","choices":` + choices + `,"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}`)
	}
	tests := []struct {
		name string
		body []byte
		want *fwkrh.Completion
	}{
		{name: "stop", body: body(`[{"index":0,"text":"hello","finish_reason":"stop"}]`), want: &fwkrh.Completion{Text: "hello", FinishReason: "stop"}},
		{name: "length", body: body(`[{"index":0,"text":"partial","finish_reason":"length"}]`), want: &fwkrh.Completion{Text: "partial", FinishReason: "length"}},
		{name: "several choices", body: body(`[{"index":0,"text":"a","finish_reason":"stop"},{"index":1,"text":"b","finish_reason":"stop"}]`)},
		{name: "unfinished choice", body: body(`[{"index":0,"text":"a","finish_reason":null}]`)},
		{name: "aborted choice", body: body(`[{"index":0,"text":"a","finish_reason":"abort"}]`)},
		{name: "no text", body: body(`[{"index":0,"finish_reason":"stop"}]`)},
		{name: "chat completion", body: []byte(`{"object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"text_completion"},"finish_reason":"stop"}]}`)},
		{name: "error body", body: []byte(`{"object":"error","message":"text_completion failed"}`)},
		{
			name: "body over the size limit",
			body: body(`[{"index":0,"text":"` + strings.Repeat("a", maxCompletionResponseBytes) + `","finish_reason":"stop"}]`),
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parser.ParseResponse(context.Background(), tt.body, nil, true)
			if err != nil {
				t.Fatalf("ParseResponse() error = %v", err)
			}
			if diff := cmp.Diff(tt.want, got.Completion); diff != "" {
				t.Errorf("Completion mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestOpenAIParser_ParseResponse_UsageWithUnexpectedChoices checks that the
// completion fields decoded alongside usage do not change what usage returns.
func TestOpenAIParser_ParseResponse_UsageWithUnexpectedChoices(t *testing.T) {
	parser := NewOpenAIParser()
	wantUsage := &request.Usage{PromptTokens: 1, CompletionTokens: 2, TotalTokens: 3}
	usage := `"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}`
	for name, body := range map[string]string{
		"choices not an array": `{"object":"text_completion","choices":"x",` + usage + `}`,
		"text not a string":    `{"object":"text_completion","choices":[{"text":7,"finish_reason":"stop"}],` + usage + `}`,
		"object not a string":  `{"object":1,"choices":[{"text":"a","finish_reason":"stop"}],` + usage + `}`,
	} {
		t.Run(name, func(t *testing.T) {
			got, err := parser.ParseResponse(context.Background(), []byte(body), nil, true)
			if err != nil {
				t.Fatalf("ParseResponse() error = %v", err)
			}
			if diff := cmp.Diff(wantUsage, got.Usage); diff != "" {
				t.Errorf("Usage mismatch (-want +got):\n%s", diff)
			}
			if got.Completion != nil {
				t.Errorf("Completion = %+v, want nil", got.Completion)
			}
		})
	}
	if _, err := parser.ParseResponse(context.Background(), []byte(`{"usage":"x"}`), nil, true); err == nil {
		t.Error("ParseResponse() error = nil for a usage field that is not an object")
	}
}

func BenchmarkOpenAIParser_ParseResponse(b *testing.B) {
	parser := NewOpenAIParser()
	text := strings.Repeat("lorem ipsum ", 2000)
	for name, body := range map[string][]byte{
		"completions": []byte(`{"object":"text_completion","choices":[{"index":0,"text":"` + text + `","finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}`),
		"chat":        []byte(`{"object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"` + text + `"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}`),
	} {
		b.Run(name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				if _, err := parser.ParseResponse(context.Background(), body, nil, true); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// The model servers parse a form boolean with pydantic, which accepts these
// values in any letter case.
func TestOpenAIParser_ParseRequestFormStream(t *testing.T) {
	parser := NewOpenAIParser()
	for _, tc := range []struct {
		value string
		want  bool
	}{
		{"true", true}, {"True", true}, {"tRUE", true}, {"1", true}, {"t", true}, {"yes", true}, {"Y", true}, {"on", true},
		{"false", false}, {"FALSE", false}, {"0", false}, {"f", false}, {"no", false}, {"NO", false}, {"n", false}, {"off", false},
	} {
		for _, path := range []string{"/v1/audio/transcriptions", "/v1/audio/translations"} {
			audio, ct := buildVideoForm(t,
				videoFormPart{name: "model", value: "whisper-large-v3"},
				videoFormPart{name: "stream", value: tc.value})
			result, err := parser.ParseRequest(context.Background(), audio,
				map[string]string{":path": path, reqcommon.HeaderContentType: ct})
			if err != nil {
				t.Fatalf("%s stream=%q: %v", path, tc.value, err)
			}
			if result.Body.Stream != tc.want {
				t.Errorf("%s stream=%q: Stream = %v, want %v", path, tc.value, result.Body.Stream, tc.want)
			}
		}

		edit, ct := buildMultipartBody(t, map[string]string{"prompt": "make it night", "stream": tc.value})
		result, err := parser.ParseRequest(context.Background(), edit,
			map[string]string{":path": "/v1/images/edits", reqcommon.HeaderContentType: ct})
		if err != nil {
			t.Fatalf("images edits stream=%q: %v", tc.value, err)
		}
		if result.Body.Stream != tc.want {
			t.Errorf("images edits stream=%q: Stream = %v, want %v", tc.value, result.Body.Stream, tc.want)
		}
	}
	for _, value := range []string{"maybe", " true", ""} {
		edit, ct := buildMultipartBody(t, map[string]string{"prompt": "make it night", "stream": value})
		if _, err := parser.ParseRequest(context.Background(), edit,
			map[string]string{":path": "/v1/images/edits", reqcommon.HeaderContentType: ct}); err == nil {
			t.Errorf("images edits accepted stream=%q", value)
		}
		for _, path := range []string{"/v1/audio/transcriptions", "/v1/audio/translations"} {
			audio, ct := buildVideoForm(t,
				videoFormPart{name: "model", value: "whisper-large-v3"},
				videoFormPart{name: "stream", value: value})
			if _, err := parser.ParseRequest(context.Background(), audio,
				map[string]string{":path": path, reqcommon.HeaderContentType: ct}); err == nil {
				t.Errorf("%s accepted stream=%q", path, value)
			}
		}
	}
}

func TestOpenAIParser_ParseResponse_FinishReasonAndToolCalls(t *testing.T) {
	t.Parallel()

	parser := NewOpenAIParser()
	jsonHeaders := map[string]string{reqcommon.HeaderContentType: reqcommon.ContentTypeJSON}
	sseHeaders := map[string]string{reqcommon.HeaderContentType: reqcommon.MediaTypeEventStream}

	tests := []struct {
		name             string
		headers          map[string]string
		body             string
		wantFinishReason string
		wantHasToolCalls bool
	}{
		{
			name:             "non-streaming chat stop",
			headers:          jsonHeaders,
			body:             `{"object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":4,"completion_tokens":2,"total_tokens":6}}`,
			wantFinishReason: "stop",
			wantHasToolCalls: false,
		},
		{
			name:             "non-streaming chat tool_calls",
			headers:          jsonHeaders,
			body:             `{"object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","tool_calls":[{"id":"call_1","type":"function","function":{"name":"search","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}`,
			wantFinishReason: "tool_calls",
			wantHasToolCalls: true,
		},
		{
			name:             "non-streaming chat tool_calls array with stop finish_reason",
			headers:          jsonHeaders,
			body:             `{"object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","tool_calls":[{"id":"call_1"}]},"finish_reason":"stop"}]}`,
			wantFinishReason: "stop",
			wantHasToolCalls: true,
		},
		{
			name:             "non-streaming responses api function_call",
			headers:          jsonHeaders,
			body:             `{"status":"completed","output":[{"type":"function_call","name":"lookup"}]}`,
			wantFinishReason: "tool_calls",
			wantHasToolCalls: true,
		},
		{
			name:             "non-streaming responses api completed text",
			headers:          jsonHeaders,
			body:             `{"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"done"}]}]}`,
			wantFinishReason: "stop",
			wantHasToolCalls: false,
		},
		{
			name:             "streaming chat tool_calls delta before finish",
			headers:          sseHeaders,
			body:             "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\"}]},\"finish_reason\":null}]}\n\n",
			wantFinishReason: "",
			wantHasToolCalls: true,
		},
		{
			name:             "streaming chat finish_reason tool_calls",
			headers:          sseHeaders,
			body:             "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n",
			wantFinishReason: "tool_calls",
			wantHasToolCalls: true,
		},
		{
			name:             "non-streaming chat reports choice 0 finish_reason",
			headers:          jsonHeaders,
			body:             `{"object":"chat.completion","choices":[{"index":1,"message":{"role":"assistant","tool_calls":[{"id":"call_1"}]},"finish_reason":"tool_calls"},{"index":0,"message":{"role":"assistant","content":"x"},"finish_reason":"length"}]}`,
			wantFinishReason: "length",
			wantHasToolCalls: true,
		},
		{
			name:             "streaming chat reports choice 0 finish_reason",
			headers:          sseHeaders,
			body:             "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"length\"}]}\n\ndata: {\"choices\":[{\"index\":1,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n",
			wantFinishReason: "length",
			wantHasToolCalls: true,
		},
		{
			name:             "streaming chat finish_reason length",
			headers:          sseHeaders,
			body:             "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"x\"},\"finish_reason\":\"length\"}]}\n\ndata: [DONE]\n\n",
			wantFinishReason: "length",
			wantHasToolCalls: false,
		},
		{
			name:             "streaming responses api completed with function_call",
			headers:          sseHeaders,
			body:             "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[{\"type\":\"function_call\"}]}}\n\n",
			wantFinishReason: "tool_calls",
			wantHasToolCalls: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			got, err := parser.ParseResponse(context.Background(), []byte(tt.body), tt.headers, true)
			if err != nil {
				t.Fatalf("ParseResponse() error = %v", err)
			}
			if got == nil {
				t.Fatal("ParseResponse() returned nil")
			}
			if got.FinishReason != tt.wantFinishReason {
				t.Errorf("FinishReason = %q, want %q", got.FinishReason, tt.wantFinishReason)
			}
			if got.HasToolCalls != tt.wantHasToolCalls {
				t.Errorf("HasToolCalls = %v, want %v", got.HasToolCalls, tt.wantHasToolCalls)
			}
		})
	}
}

func TestOpenAIParser_ExtraKeyCacheSalt(t *testing.T) {
	t.Parallel()

	parser := NewOpenAIParser()
	tests := []struct {
		name             string
		path             string
		body             string
		wantCacheSalt    string
		wantPayloadExtra any
		wantHasExtraKey  bool
		wantPayloadSalt  any
		wantHasCacheSalt bool
	}{
		{
			name:             "chat completions with extra_key only",
			path:             "/v1/chat/completions",
			body:             `{"model":"m","messages":[{"role":"user","content":"hello"}],"extra_key":"tenant-a"}`,
			wantCacheSalt:    `["tenant-a",""]`,
			wantPayloadExtra: "tenant-a",
			wantHasExtraKey:  true,
		},
		{
			name:             "chat completions with extra_key and cache_salt",
			path:             "/v1/chat/completions",
			body:             `{"model":"m","messages":[{"role":"user","content":"hello"}],"extra_key":"tenant-a","cache_salt":"salt-b"}`,
			wantCacheSalt:    `["tenant-a","salt-b"]`,
			wantPayloadExtra: "tenant-a",
			wantHasExtraKey:  true,
			wantPayloadSalt:  "salt-b",
			wantHasCacheSalt: true,
		},
		{
			name:             "chat completions with empty extra_key keeps cache_salt",
			path:             "/v1/chat/completions",
			body:             `{"model":"m","messages":[{"role":"user","content":"hello"}],"extra_key":"","cache_salt":"salt-b"}`,
			wantCacheSalt:    "salt-b",
			wantPayloadExtra: "",
			wantHasExtraKey:  true,
			wantPayloadSalt:  "salt-b",
			wantHasCacheSalt: true,
		},
		{
			name:             "chat completions with null extra_key keeps cache_salt",
			path:             "/v1/chat/completions",
			body:             `{"model":"m","messages":[{"role":"user","content":"hello"}],"extra_key":null,"cache_salt":"salt-b"}`,
			wantCacheSalt:    "salt-b",
			wantPayloadExtra: nil,
			wantHasExtraKey:  true,
			wantPayloadSalt:  "salt-b",
			wantHasCacheSalt: true,
		},
		{
			name:             "chat completions ignores non-string extra_key",
			path:             "/v1/chat/completions",
			body:             `{"model":"m","messages":[{"role":"user","content":"hello"}],"extra_key":7,"cache_salt":"salt-b"}`,
			wantCacheSalt:    "salt-b",
			wantPayloadExtra: json.Number("7"),
			wantHasExtraKey:  true,
			wantPayloadSalt:  "salt-b",
			wantHasCacheSalt: true,
		},
		{
			name:             "chat completions ignores case-variant Extra_Key",
			path:             "/v1/chat/completions",
			body:             `{"model":"m","messages":[{"role":"user","content":"hello"}],"Extra_Key":"tenant-a","cache_salt":"salt-b"}`,
			wantCacheSalt:    "salt-b",
			wantPayloadSalt:  "salt-b",
			wantHasCacheSalt: true,
		},
		{
			name:             "completions with extra_key only",
			path:             "/v1/completions",
			body:             `{"model":"m","prompt":"hello","extra_key":"tenant-a"}`,
			wantCacheSalt:    `["tenant-a",""]`,
			wantPayloadExtra: "tenant-a",
			wantHasExtraKey:  true,
		},
		{
			name:             "completions with extra_key and cache_salt",
			path:             "/v1/completions",
			body:             `{"model":"m","prompt":"hello","extra_key":"tenant-a","cache_salt":"salt-b"}`,
			wantCacheSalt:    `["tenant-a","salt-b"]`,
			wantPayloadExtra: "tenant-a",
			wantHasExtraKey:  true,
			wantPayloadSalt:  "salt-b",
			wantHasCacheSalt: true,
		},
		{
			name:             "completions with empty extra_key keeps cache_salt",
			path:             "/v1/completions",
			body:             `{"model":"m","prompt":"hello","extra_key":"","cache_salt":"salt-b"}`,
			wantCacheSalt:    "salt-b",
			wantPayloadExtra: "",
			wantHasExtraKey:  true,
			wantPayloadSalt:  "salt-b",
			wantHasCacheSalt: true,
		},
		{
			name:             "completions ignores non-string extra_key",
			path:             "/v1/completions",
			body:             `{"model":"m","prompt":"hello","extra_key":7,"cache_salt":"salt-b"}`,
			wantCacheSalt:    "salt-b",
			wantPayloadExtra: json.Number("7"),
			wantHasExtraKey:  true,
			wantPayloadSalt:  "salt-b",
			wantHasCacheSalt: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			res, err := parser.ParseRequest(context.Background(), []byte(tc.body), map[string]string{":path": tc.path})
			if err != nil {
				t.Fatalf("ParseRequest() error = %v", err)
			}
			var gotSalt string
			switch tc.path {
			case "/v1/chat/completions":
				if res.Body.ChatCompletions == nil {
					t.Fatal("ChatCompletions is nil")
				}
				gotSalt = res.Body.ChatCompletions.CacheSalt
			case "/v1/completions":
				if res.Body.Completions == nil {
					t.Fatal("Completions is nil")
				}
				gotSalt = res.Body.Completions.CacheSalt
			}
			if gotSalt != tc.wantCacheSalt {
				t.Errorf("CacheSalt = %q, want %q", gotSalt, tc.wantCacheSalt)
			}
			payload, ok := res.Body.Payload.(request.PayloadMap)
			if !ok {
				t.Fatalf("Payload type = %T, want request.PayloadMap", res.Body.Payload)
			}
			gotExtra, hasExtra := payload[reqcommon.FieldExtraKey]
			if hasExtra != tc.wantHasExtraKey || !cmp.Equal(gotExtra, tc.wantPayloadExtra) {
				t.Errorf("Payload[extra_key] = (%#v, %v), want (%#v, %v)", gotExtra, hasExtra, tc.wantPayloadExtra, tc.wantHasExtraKey)
			}
			gotPayloadSalt, hasSalt := payload[reqcommon.FieldCacheSalt]
			if hasSalt != tc.wantHasCacheSalt || !cmp.Equal(gotPayloadSalt, tc.wantPayloadSalt) {
				t.Errorf("Payload[cache_salt] = (%#v, %v), want (%#v, %v)", gotPayloadSalt, hasSalt, tc.wantPayloadSalt, tc.wantHasCacheSalt)
			}
		})
	}
}
