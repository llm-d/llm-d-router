/*
Copyright 2025 The llm-d Authors.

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

package anthropic

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/utils/ptr"
	v1 "sigs.k8s.io/gateway-api-inference-extension/api/v1"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
)

func TestAnthropicParser_RequestFieldErrors(t *testing.T) {
	for _, tt := range []struct {
		name      string
		body      string
		wantField string
		wantErr   string
	}{
		{name: "tools type", body: `{"messages":[{"role":"user","content":"hello"}],"tools":{}}`, wantField: "tools"},
		{name: "nested tool name type", body: `{"messages":[{"role":"user","content":"hello"}],"tools":[{"name":123}]}`, wantField: "tools"},
		{name: "message role type", body: `{"messages":[{"role":123}],"tools":[]}`, wantField: "messages"},
		{name: "missing messages", body: `{"tools":[]}`},
		{name: "only_case_variant_Messages", body: `{"Messages":[{"role":"user","content":"hi"}]}`, wantErr: "invalid messages request: must have at least one message"},
		{name: "malformed JSON", body: `{"tools":[`},
	} {
		t.Run(tt.name, func(t *testing.T) {
			_, err := NewAnthropicParser().ParseRequest(context.Background(), []byte(tt.body), map[string]string{":path": reqcommon.PathMessages})
			require.Error(t, err)
			if tt.wantErr != "" {
				require.ErrorContains(t, err, tt.wantErr)
			}
			var fieldErr *fwkrh.RequestFieldError
			require.Equal(t, tt.wantField != "", errors.As(err, &fieldErr))
			if tt.wantField != "" {
				field, _, _ := strings.Cut(fieldErr.Field, ".")
				require.Equal(t, tt.wantField, field)
				require.ErrorIs(t, err, fieldErr.Err)
			}
		})
	}
}

// Clients and metrics see the text and field of these errors, so both are compared
// in full.
func TestAnthropicParser_RequestErrorText(t *testing.T) {
	for _, tt := range []struct {
		name      string
		body      string
		wantField string
		wantErr   string
	}{
		{
			name: "messages_string", body: `{"messages":"x"}`, wantField: "messages",
			wantErr: "error parsing messages request: json: cannot unmarshal string into Go struct field MessagesRequest.messages of type []request.AnthropicMessage",
		},
		{
			name: "messages_object", body: `{"messages":{}}`, wantField: "messages",
			wantErr: "error parsing messages request: json: cannot unmarshal object into Go struct field MessagesRequest.messages of type []request.AnthropicMessage",
		},
		{
			name: "messages_number", body: `{"messages":1}`, wantField: "messages",
			wantErr: "error parsing messages request: json: cannot unmarshal number into Go struct field MessagesRequest.messages of type []request.AnthropicMessage",
		},
		{
			name: "messages_bool", body: `{"messages":true}`, wantField: "messages",
			wantErr: "error parsing messages request: json: cannot unmarshal bool into Go struct field MessagesRequest.messages of type []request.AnthropicMessage",
		},
		{
			name: "message_number", body: `{"messages":[1]}`, wantField: "messages.0",
			wantErr: "error parsing messages request: json: cannot unmarshal number into MessagesRequest.messages.0 of type request.AnthropicMessage",
		},
		{
			name: "role_number", body: `{"messages":[{"role":"user"},{"role":1}]}`, wantField: "messages.1.role",
			wantErr: "error parsing messages request: json: cannot unmarshal number into Go struct field MessagesRequest.messages.1.role of type string",
		},
		{
			name: "content_number", body: `{"messages":[{"role":"user","content":1}]}`,
			wantErr: "error parsing messages request: anthropic content: must be a string or an array of content blocks",
		},
		{
			name: "content_object", body: `{"messages":[{"role":"user","content":{}}]}`,
			wantErr: "error parsing messages request: anthropic content: must be a string or an array of content blocks",
		},
		{
			name: "content_bool", body: `{"messages":[{"role":"user","content":true}]}`,
			wantErr: "error parsing messages request: anthropic content: must be a string or an array of content blocks",
		},
		{
			name: "block_number", body: `{"messages":[{"role":"user","content":[1]}]}`, wantField: "0",
			wantErr: "error parsing messages request: json: cannot unmarshal number into .0 of type request.AnthropicContentBlock",
		},
		{
			name: "block_type_number", body: `{"messages":[{"role":"user","content":[{"type":1}]}]}`, wantField: "0.type",
			wantErr: "error parsing messages request: json: cannot unmarshal number into Go struct field .0.type of type string",
		},
		{
			name: "block_text_number", body: `{"messages":[{"role":"user","content":[{"type":"text","text":1}]}]}`, wantField: "0.text",
			wantErr: "error parsing messages request: json: cannot unmarshal number into Go struct field .0.text of type string",
		},
		{
			name: "block_thinking_object", body: `{"messages":[{"role":"user","content":[{"thinking":{}}]}]}`, wantField: "0.thinking",
			wantErr: "error parsing messages request: json: cannot unmarshal object into Go struct field .0.thinking of type string",
		},
		{
			name: "system_number", body: `{"messages":[{"role":"user","content":"hi"}],"system":1}`,
			wantErr: "error parsing messages request: anthropic content: must be a string or an array of content blocks",
		},
		{
			name: "system_object", body: `{"messages":[{"role":"user","content":"hi"}],"system":{}}`,
			wantErr: "error parsing messages request: anthropic content: must be a string or an array of content blocks",
		},
		{
			name: "system_bool", body: `{"messages":[{"role":"user","content":"hi"}],"system":true}`,
			wantErr: "error parsing messages request: anthropic content: must be a string or an array of content blocks",
		},
		{
			name: "system_block_number", body: `{"messages":[{"role":"user","content":"hi"}],"system":[1]}`, wantField: "0",
			wantErr: "error parsing messages request: json: cannot unmarshal number into .0 of type request.AnthropicContentBlock",
		},
		{
			name: "system_block_text_number", body: `{"messages":[{"role":"user","content":"hi"}],"system":[{"text":1}]}`, wantField: "0.text",
			wantErr: "error parsing messages request: json: cannot unmarshal number into Go struct field .0.text of type string",
		},
		{
			name: "tools_object", body: `{"messages":[{"role":"user","content":"hi"}],"tools":{}}`, wantField: "tools",
			wantErr: "error parsing messages request: json: cannot unmarshal object into Go struct field MessagesRequest.tools of type []request.AnthropicTool",
		},
		{
			name: "tools_string", body: `{"messages":[{"role":"user","content":"hi"}],"tools":"x"}`, wantField: "tools",
			wantErr: "error parsing messages request: json: cannot unmarshal string into Go struct field MessagesRequest.tools of type []request.AnthropicTool",
		},
		{
			name: "tool_number", body: `{"messages":[{"role":"user","content":"hi"}],"tools":[1]}`, wantField: "tools.0",
			wantErr: "error parsing messages request: json: cannot unmarshal number into MessagesRequest.tools.0 of type request.AnthropicTool",
		},
		{
			name: "tool_name_number", body: `{"messages":[{"role":"user","content":"hi"}],"tools":[{"name":1}]}`, wantField: "tools.0.name",
			wantErr: "error parsing messages request: json: cannot unmarshal number into Go struct field MessagesRequest.tools.0.name of type string",
		},
		{
			name: "tool_description_array", body: `{"messages":[{"role":"user","content":"hi"}],"tools":[{"description":[]}]}`, wantField: "tools.0.description",
			wantErr: "error parsing messages request: json: cannot unmarshal array into Go struct field MessagesRequest.tools.0.description of type string",
		},
		{
			name: "tool_strict_string", body: `{"messages":[{"role":"user","content":"hi"}],"tools":[{"strict":"x"}]}`, wantField: "tools.0.strict",
			wantErr: "error parsing messages request: json: cannot unmarshal string into Go struct field MessagesRequest.tools.0.strict of type bool",
		},
		{
			name: "tool_defer_loading_number", body: `{"messages":[{"role":"user","content":"hi"}],"tools":[{"defer_loading":1}]}`, wantField: "tools.0.defer_loading",
			wantErr: "error parsing messages request: json: cannot unmarshal number into Go struct field MessagesRequest.tools.0.defer_loading of type bool",
		},
		{
			name: "cache_salt_number", body: `{"messages":[{"role":"user","content":"hi"}],"cache_salt":1}`, wantField: "cache_salt",
			wantErr: "error parsing messages request: json: cannot unmarshal number into Go struct field MessagesRequest.cache_salt of type string",
		},
		{
			name: "stream_string", body: `{"messages":[{"role":"user","content":"hi"}],"stream":"x"}`,
			wantErr: "invalid messages stream field: stream must be a boolean",
		},

		{
			name: "messages_missing", body: `{"model":"m"}`,
			wantErr: "invalid messages request: must have at least one message",
		},
		{
			name: "messages_null", body: `{"messages":null}`,
			wantErr: "invalid messages request: must have at least one message",
		},
		{
			name: "messages_empty", body: `{"messages":[]}`,
			wantErr: "invalid messages request: must have at least one message",
		},
		{
			name: "messages_empty_with_space", body: "{\"messages\":[ \n]}",
			wantErr: "invalid messages request: must have at least one message",
		},
		{
			name: "messages_other_case", body: `{"Messages":[{"role":"user","content":"hi"}]}`,
			wantErr: "invalid messages request: must have at least one message",
		},
		{
			name: "null_body", body: `null`,
			wantErr: "invalid messages request: must have at least one message",
		},

		{
			name: "repeated_messages_last_null", body: `{"messages":[{"role":"user","content":"hi"}],"messages":null}`,
			wantErr: "invalid messages request: must have at least one message",
		},
		{
			name: "repeated_messages_last_number", body: `{"messages":[{"role":"user","content":"hi"}],"messages":1}`, wantField: "messages",
			wantErr: "error parsing messages request: json: cannot unmarshal number into Go struct field MessagesRequest.messages of type []request.AnthropicMessage",
		},
		{
			name: "repeated_messages_first_invalid", body: `{"messages":[1],"messages":[{"role":"user","content":"hi"}]}`, wantField: "messages.0",
			wantErr: "error parsing messages request: json: cannot unmarshal number into MessagesRequest.messages.0 of type request.AnthropicMessage",
		},
		{
			name: "repeated_system_first_invalid", body: `{"messages":[{"role":"user","content":"hi"}],"system":1,"system":"s"}`,
			wantErr: "error parsing messages request: anthropic content: must be a string or an array of content blocks",
		},
		{
			name: "repeated_tools_first_invalid", body: `{"messages":[{"role":"user","content":"hi"}],"tools":1,"tools":[]}`, wantField: "tools",
			wantErr: "error parsing messages request: json: cannot unmarshal number into Go struct field MessagesRequest.tools of type []request.AnthropicTool",
		},
		{
			name: "repeated_role_first_invalid", body: `{"messages":[{"role":1,"role":"user"}]}`, wantField: "messages.0.role",
			wantErr: "error parsing messages request: json: cannot unmarshal number into Go struct field MessagesRequest.messages.0.role of type string",
		},

		{
			name: "empty_body", body: ``,
			wantErr: "error unmarshaling request body: EOF",
		},
		{
			name: "array_body", body: `[]`,
			wantErr: "error unmarshaling request body: json: cannot unmarshal array into Go value of type map[string]jsontext.Value",
		},
		{
			name: "truncated_body", body: `{"messages":[{"role":1}`,
			wantErr: "error unmarshaling request body: unexpected EOF",
		},
		{
			name: "trailing_comma", body: `{"messages":[{"role":"user","content":"hi"}],}`,
			wantErr: "error unmarshaling request body: invalid character '}' looking for beginning of object key string",
		},
		{
			name: "trailing_data", body: `{"messages":[{"role":"user","content":"hi"}]} x`,
			wantErr: "error unmarshaling request body: unexpected trailing data after JSON value: invalid character 'x' looking for beginning of value",
		},

		{
			name: "two_errors_messages_then_system", body: `{"messages":[{"role":1}],"system":1}`, wantField: "messages.0.role",
			wantErr: "error parsing messages request: json: cannot unmarshal number into Go struct field MessagesRequest.messages.0.role of type string",
		},
		{
			name: "two_errors_system_then_messages", body: `{"system":1,"messages":[{"role":1}]}`,
			wantErr: "error parsing messages request: anthropic content: must be a string or an array of content blocks",
		},
		{
			name: "two_errors_tools_then_messages", body: `{"tools":[1],"messages":"x"}`, wantField: "tools.0",
			wantErr: "error parsing messages request: json: cannot unmarshal number into MessagesRequest.tools.0 of type request.AnthropicTool",
		},
		{
			name: "two_errors_empty_messages_then_tools", body: `{"messages":[],"tools":1}`, wantField: "tools",
			wantErr: "error parsing messages request: json: cannot unmarshal number into Go struct field MessagesRequest.tools of type []request.AnthropicTool",
		},
		{
			name: "two_errors_empty_messages_then_cache_salt", body: `{"messages":[],"cache_salt":1}`, wantField: "cache_salt",
			wantErr: "error parsing messages request: json: cannot unmarshal number into Go struct field MessagesRequest.cache_salt of type string",
		},
		{
			name: "two_errors_stream_then_tools", body: `{"messages":[{"role":"user","content":"hi"}],"stream":"x","tools":1}`, wantField: "tools",
			wantErr: "error parsing messages request: json: cannot unmarshal number into Go struct field MessagesRequest.tools of type []request.AnthropicTool",
		},
		{
			name: "two_errors_role_then_syntax", body: `{"messages":[{"role":1}],}`,
			wantErr: "error unmarshaling request body: invalid character '}' looking for beginning of object key string",
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			_, err := NewAnthropicParser().ParseRequest(t.Context(), []byte(tt.body), map[string]string{":path": reqcommon.PathMessages})
			require.EqualError(t, err, tt.wantErr)
			var fieldErr *fwkrh.RequestFieldError
			field := ""
			if errors.As(err, &fieldErr) {
				field = fieldErr.Field
			}
			assert.Equal(t, tt.wantField, field)
		})
	}
}

func TestAnthropicParser_NoPriorityRewrite(t *testing.T) {
	// The Anthropic messages schema has no priority field and ignores extra keys.
	var parser any = NewAnthropicParser()
	_, ok := parser.(fwkrh.PriorityRewriter)
	assert.False(t, ok, "anthropic-parser must not advertise PriorityRewriter")
}

func TestNewAnthropicParser(t *testing.T) {
	parser := NewAnthropicParser()

	expectedName := fwkplugin.TypedName{
		Type: AnthropicParserType,
		Name: AnthropicParserType,
	}

	if diff := cmp.Diff(expectedName, parser.TypedName()); diff != "" {
		t.Errorf("TypedName() mismatch (-want +got):\n%s", diff)
	}
}

func TestAnthropicParser_ParseRequest(t *testing.T) {
	parser := NewAnthropicParser()

	tests := []struct {
		name    string
		headers map[string]string
		body    map[string]any
		want    *request.InferenceRequestBody
		wantErr bool
	}{
		{
			name:    "stream flag that is not a boolean is rejected",
			headers: map[string]string{":path": "/v1/messages"},
			body: map[string]any{
				"model":      "claude-sonnet-4-6",
				"max_tokens": float64(1024),
				"messages":   []any{map[string]any{"role": "user", "content": "Hello"}},
				"stream":     "true",
			},
			wantErr: true,
		},
		{
			name:    "simple text messages",
			headers: map[string]string{":path": "/v1/messages"},
			body: map[string]any{
				"model":      "claude-sonnet-4-6",
				"max_tokens": float64(1024),
				"messages": []any{
					map[string]any{"role": "user", "content": "Hello, Claude"},
				},
			},
			want: &request.InferenceRequestBody{
				MaxOutputTokens: ptr.To(int64(1024)),
				Messages: (&request.MessagesRequest{}).WithMessages([]request.AnthropicMessage{
					{Role: "user", Content: request.AnthropicContent{Raw: "Hello, Claude"}},
				}),
				Payload: request.PayloadMap{
					"model":      "claude-sonnet-4-6",
					"max_tokens": json.Number("1024"),
					"messages": []any{
						map[string]any{"role": "user", "content": "Hello, Claude"},
					},
				},
			},
		},
		{
			name:    "structured content blocks",
			headers: map[string]string{":path": "/v1/messages"},
			body: map[string]any{
				"model":      "claude-sonnet-4-6",
				"max_tokens": float64(1024),
				"messages": []any{
					map[string]any{
						"role": "user",
						"content": []any{
							map[string]any{"type": "text", "text": "Describe this image"},
						},
					},
				},
			},
			want: &request.InferenceRequestBody{
				MaxOutputTokens: ptr.To(int64(1024)),
				Messages: (&request.MessagesRequest{}).WithMessages([]request.AnthropicMessage{
					{Role: "user", Content: request.AnthropicContent{
						Structured: []request.AnthropicContentBlock{
							{Type: "text", Text: "Describe this image"},
						},
					}},
				}),
				Payload: request.PayloadMap{
					"model":      "claude-sonnet-4-6",
					"max_tokens": json.Number("1024"),
					"messages": []any{
						map[string]any{
							"role": "user",
							"content": []any{
								map[string]any{"type": "text", "text": "Describe this image"},
							},
						},
					},
				},
			},
		},
		{
			name:    "system prompt as string",
			headers: map[string]string{":path": "/v1/messages"},
			body: map[string]any{
				"model":      "claude-sonnet-4-6",
				"max_tokens": float64(1024),
				"system":     "You are a helpful assistant.",
				"messages": []any{
					map[string]any{"role": "user", "content": "Hello"},
				},
			},
			want: &request.InferenceRequestBody{
				MaxOutputTokens: ptr.To(int64(1024)),
				Messages: (&request.MessagesRequest{}).WithSystem(request.AnthropicContent{Raw: "You are a helpful assistant."}).WithMessages([]request.AnthropicMessage{
					{Role: "user", Content: request.AnthropicContent{Raw: "Hello"}},
				}),
				Payload: request.PayloadMap{
					"model":      "claude-sonnet-4-6",
					"max_tokens": json.Number("1024"),
					"system":     "You are a helpful assistant.",
					"messages": []any{
						map[string]any{"role": "user", "content": "Hello"},
					},
				},
			},
		},
		{
			name:    "system prompt as content blocks",
			headers: map[string]string{":path": "/v1/messages"},
			body: map[string]any{
				"model":      "claude-sonnet-4-6",
				"max_tokens": float64(1024),
				"system": []any{
					map[string]any{"type": "text", "text": "You are a helpful assistant."},
				},
				"messages": []any{
					map[string]any{"role": "user", "content": "Hello"},
				},
			},
			want: &request.InferenceRequestBody{
				MaxOutputTokens: ptr.To(int64(1024)),
				Messages: (&request.MessagesRequest{}).WithSystem(request.AnthropicContent{
					Structured: []request.AnthropicContentBlock{
						{Type: "text", Text: "You are a helpful assistant."},
					},
				}).WithMessages([]request.AnthropicMessage{
					{Role: "user", Content: request.AnthropicContent{Raw: "Hello"}},
				}),
				Payload: request.PayloadMap{
					"model":      "claude-sonnet-4-6",
					"max_tokens": json.Number("1024"),
					"system": []any{
						map[string]any{"type": "text", "text": "You are a helpful assistant."},
					},
					"messages": []any{
						map[string]any{"role": "user", "content": "Hello"},
					},
				},
			},
		},
		{
			name:    "message with image content",
			headers: map[string]string{":path": "/v1/messages"},
			body: map[string]any{
				"model":      "claude-sonnet-4-6",
				"max_tokens": float64(1024),
				"messages": []any{
					map[string]any{
						"role": "user",
						"content": []any{
							map[string]any{
								"type": "image",
								"source": map[string]any{
									"type":       "base64",
									"media_type": "image/png",
									"data":       "iVBORw0KGgo=",
								},
							},
							map[string]any{"type": "text", "text": "What is in this image?"},
						},
					},
				},
			},
			want: &request.InferenceRequestBody{
				MaxOutputTokens: ptr.To(int64(1024)),
				Messages: (&request.MessagesRequest{}).WithMessages([]request.AnthropicMessage{
					{Role: "user", Content: request.AnthropicContent{
						Structured: []request.AnthropicContentBlock{
							{
								Type: "image",
								// The test body is built from a map, so json.Marshal writes its keys sorted.
								Source: json.RawMessage(`{"data":"iVBORw0KGgo=","media_type":"image/png","type":"base64"}`),
							},
							{Type: "text", Text: "What is in this image?"},
						},
					}},
				}),
				Payload: request.PayloadMap{
					"model":      "claude-sonnet-4-6",
					"max_tokens": json.Number("1024"),
					"messages": []any{
						map[string]any{
							"role": "user",
							"content": []any{
								map[string]any{
									"type": "image",
									"source": map[string]any{
										"type":       "base64",
										"media_type": "image/png",
										"data":       "iVBORw0KGgo=",
									},
								},
								map[string]any{"type": "text", "text": "What is in this image?"},
							},
						},
					},
				},
			},
		},
		{
			name:    "request with tools",
			headers: map[string]string{":path": "/v1/messages"},
			body: map[string]any{
				"model":      "claude-sonnet-4-6",
				"max_tokens": float64(1024),
				"tools": []any{
					map[string]any{
						"name":        "get_weather",
						"description": "Get the weather",
					},
				},
				"messages": []any{
					map[string]any{"role": "user", "content": "What's the weather?"},
				},
			},
			want: &request.InferenceRequestBody{
				MaxOutputTokens: ptr.To(int64(1024)),
				Messages: (&request.MessagesRequest{}).WithTools([]request.AnthropicTool{
					{
						Name:        "get_weather",
						Description: "Get the weather",
					},
				}).WithMessages([]request.AnthropicMessage{
					{Role: "user", Content: request.AnthropicContent{Raw: "What's the weather?"}},
				}),
				Payload: request.PayloadMap{
					"model":      "claude-sonnet-4-6",
					"max_tokens": json.Number("1024"),
					"tools": []any{
						map[string]any{
							"name":        "get_weather",
							"description": "Get the weather",
						},
					},
					"messages": []any{
						map[string]any{"role": "user", "content": "What's the weather?"},
					},
				},
			},
		},
		{
			name:    "request with stream flag",
			headers: map[string]string{":path": "/v1/messages"},
			body: map[string]any{
				"model":      "claude-sonnet-4-6",
				"max_tokens": float64(1024),
				"stream":     true,
				"messages": []any{
					map[string]any{"role": "user", "content": "Hello"},
				},
			},
			want: &request.InferenceRequestBody{
				MaxOutputTokens: ptr.To(int64(1024)),
				Messages: (&request.MessagesRequest{}).WithMessages([]request.AnthropicMessage{
					{Role: "user", Content: request.AnthropicContent{Raw: "Hello"}},
				}),
				Payload: request.PayloadMap{
					"model":      "claude-sonnet-4-6",
					"max_tokens": json.Number("1024"),
					"stream":     true,
					"messages": []any{
						map[string]any{"role": "user", "content": "Hello"},
					},
				},
				Stream: true,
			},
		},
		{
			name:    "request with cache_salt",
			headers: map[string]string{":path": "/v1/messages"},
			body: map[string]any{
				"model":      "claude-sonnet-4-6",
				"max_tokens": float64(1024),
				"cache_salt": "test-salt-123",
				"messages": []any{
					map[string]any{"role": "user", "content": "Hello"},
				},
			},
			want: &request.InferenceRequestBody{
				MaxOutputTokens: ptr.To(int64(1024)),
				Messages: (&request.MessagesRequest{CacheSalt: "test-salt-123"}).WithMessages([]request.AnthropicMessage{
					{Role: "user", Content: request.AnthropicContent{Raw: "Hello"}},
				}),
				Payload: request.PayloadMap{
					"model":      "claude-sonnet-4-6",
					"max_tokens": json.Number("1024"),
					"cache_salt": "test-salt-123",
					"messages": []any{
						map[string]any{"role": "user", "content": "Hello"},
					},
				},
			},
		},
		{
			name:    "path from x-original-path header",
			headers: map[string]string{"x-original-path": "/v1/messages"},
			body: map[string]any{
				"model":      "claude-sonnet-4-6",
				"max_tokens": float64(1024),
				"messages": []any{
					map[string]any{"role": "user", "content": "Hello"},
				},
			},
			want: &request.InferenceRequestBody{
				MaxOutputTokens: ptr.To(int64(1024)),
				Messages: (&request.MessagesRequest{}).WithMessages([]request.AnthropicMessage{
					{Role: "user", Content: request.AnthropicContent{Raw: "Hello"}},
				}),
				Payload: request.PayloadMap{
					"model":      "claude-sonnet-4-6",
					"max_tokens": json.Number("1024"),
					"messages": []any{
						map[string]any{"role": "user", "content": "Hello"},
					},
				},
			},
		},
		{
			name:    "trailing slash on messages path",
			headers: map[string]string{":path": "/v1/messages/"},
			body: map[string]any{
				"model":      "claude-sonnet-4-6",
				"max_tokens": float64(1024),
				"messages": []any{
					map[string]any{"role": "user", "content": "Hello, Claude"},
				},
			},
			want: &request.InferenceRequestBody{
				MaxOutputTokens: ptr.To(int64(1024)),
				Messages: (&request.MessagesRequest{}).WithMessages([]request.AnthropicMessage{
					{Role: "user", Content: request.AnthropicContent{Raw: "Hello, Claude"}},
				}),
				Payload: request.PayloadMap{
					"model":      "claude-sonnet-4-6",
					"max_tokens": json.Number("1024"),
					"messages": []any{
						map[string]any{"role": "user", "content": "Hello, Claude"},
					},
				},
			},
		},
		{
			name:    "empty messages array",
			headers: map[string]string{":path": "/v1/messages"},
			body: map[string]any{
				"model":      "claude-sonnet-4-6",
				"max_tokens": float64(1024),
				"messages":   []any{},
			},
			wantErr: true,
		},
		{
			name:    "missing messages field",
			headers: map[string]string{":path": "/v1/messages"},
			body: map[string]any{
				"model":      "claude-sonnet-4-6",
				"max_tokens": float64(1024),
			},
			wantErr: true,
		},
		{
			name:    "nil body",
			headers: map[string]string{":path": "/v1/messages"},
			body:    nil,
			wantErr: true,
		},
		{
			name:    "unsupported path",
			headers: map[string]string{":path": "/v1/chat/completions"},
			body: map[string]any{
				"model":      "claude-sonnet-4-6",
				"max_tokens": float64(1024),
				"messages": []any{
					map[string]any{"role": "user", "content": "Hello"},
				},
			},
			wantErr: true,
		},
		{
			name:    "no path header",
			headers: map[string]string{},
			body: map[string]any{
				"model":      "claude-sonnet-4-6",
				"max_tokens": float64(1024),
				"messages": []any{
					map[string]any{"role": "user", "content": "Hello"},
				},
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
				if key == "system" || raw[0] == '{' || raw[0] == '[' {
					payload[key] = json.RawMessage(raw)
				}
			}
			// Model is extracted from the request body's "model" field.
			tt.want.Model, _ = tt.body["model"].(string)

			if diff := cmp.Diff(tt.want, got.Body, ignoreLazyFields); diff != "" {
				t.Errorf("ParseRequest() mismatch (-want +got):\n%s", diff)
			}
			assertSameMessages(t, tt.want.Messages, got.Body.Messages)
		})
	}
}

// ignoreLazyFields lets cmp compare requests without their messages, system, and
// tools, which assertSameMessages compares.
var ignoreLazyFields = cmpopts.IgnoreUnexported(request.MessagesRequest{})

func assertSameMessages(t *testing.T, want, got *request.MessagesRequest) {
	t.Helper()
	if diff := cmp.Diff(want.Messages(), got.Messages()); diff != "" {
		t.Errorf("Messages() mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(want.System(), got.System()); diff != "" {
		t.Errorf("System() mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(want.Tools(), got.Tools()); diff != "" {
		t.Errorf("Tools() mismatch (-want +got):\n%s", diff)
	}
	assert.Equal(t, want.CacheSalt, got.CacheSalt)
}

func TestAnthropicParser_ParseResponse(t *testing.T) {
	parser := NewAnthropicParser()

	tests := []struct {
		name    string
		body    []byte
		want    *fwkrh.ParsedResponse
		wantErr bool
	}{
		{
			name: "standard usage",
			body: []byte(`{
				"id": "msg_123",
				"type": "message",
				"role": "assistant",
				"content": [{"type": "text", "text": "Hello"}],
				"usage": {
					"input_tokens": 25,
					"output_tokens": 15
				}
			}`),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens:     25,
					CompletionTokens: 15,
					TotalTokens:      40,
				},
			},
		},
		{
			name: "usage with cache read tokens",
			body: []byte(`{
				"id": "msg_123",
				"type": "message",
				"usage": {
					"input_tokens": 100,
					"output_tokens": 50,
					"cache_read_input_tokens": 80
				}
			}`),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens:     180,
					CompletionTokens: 50,
					TotalTokens:      230,
					PromptTokenDetails: &request.PromptTokenDetails{
						CachedTokens: 80,
					},
				},
			},
		},
		{
			name: "usage reported as strings by a non-conforming provider",
			body: []byte(`{
				"id": "msg_123",
				"type": "message",
				"role": "assistant",
				"content": [{"type": "text", "text": "Hello"}],
				"usage": {
					"input_tokens": "100",
					"output_tokens": "50",
					"cache_read_input_tokens": "80"
				}
			}`),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens:     180,
					CompletionTokens: 50,
					TotalTokens:      230,
					PromptTokenDetails: &request.PromptTokenDetails{
						CachedTokens: 80,
					},
				},
			},
		},
		{
			name: "cache read reported as a string zero records a miss",
			body: []byte(`{
				"id": "msg_123",
				"type": "message",
				"role": "assistant",
				"content": [{"type": "text", "text": "Hello"}],
				"usage": {
					"input_tokens": 25,
					"output_tokens": 15,
					"cache_read_input_tokens": "0"
				}
			}`),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens:     25,
					CompletionTokens: 15,
					TotalTokens:      40,
					PromptTokenDetails: &request.PromptTokenDetails{
						CachedTokens: 0,
					},
				},
			},
		},
		{
			name: "usage with cache read and cache creation tokens",
			body: []byte(`{
				"id": "msg_123",
				"type": "message",
				"usage": {
					"input_tokens": 50,
					"output_tokens": 10,
					"cache_read_input_tokens": 100000,
					"cache_creation_input_tokens": 248
				}
			}`),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens:     100298,
					CompletionTokens: 10,
					TotalTokens:      100308,
					PromptTokenDetails: &request.PromptTokenDetails{
						CachedTokens: 100000,
					},
				},
			},
		},
		{
			// An explicit zero is a cache miss and has to reach the metrics layer
			// as a zero observation, not as a missing count.
			name: "usage with an explicit zero cache read tokens",
			body: []byte(`{
				"id": "msg_123",
				"type": "message",
				"usage": {
					"input_tokens": 100,
					"output_tokens": 50,
					"cache_read_input_tokens": 0
				}
			}`),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens:     100,
					CompletionTokens: 50,
					TotalTokens:      150,
					PromptTokenDetails: &request.PromptTokenDetails{
						CachedTokens: 0,
					},
				},
			},
		},
		{
			// The cache fields are optional, so an absent field must stay absent
			// rather than becoming a zero observation.
			name: "usage without cache read tokens",
			body: []byte(`{
				"id": "msg_123",
				"type": "message",
				"usage": {
					"input_tokens": 100,
					"output_tokens": 50,
					"cache_creation_input_tokens": 20
				}
			}`),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens:     120,
					CompletionTokens: 50,
					TotalTokens:      170,
				},
			},
		},
		{
			name: "missing usage field",
			body: []byte(`{"id": "msg_123", "type": "message"}`),
			want: &fwkrh.ParsedResponse{
				Usage: nil,
			},
		},
		{
			name:    "invalid JSON",
			body:    []byte(`{malformed`),
			wantErr: true,
		},
		{
			name: "empty body",
			body: []byte{},
			want: nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parser.ParseResponse(context.Background(), tt.body, map[string]string{}, false)
			if (err != nil) != tt.wantErr {
				t.Fatalf("ParseResponse() error = %v, wantErr %v", err, tt.wantErr)
			}
			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Errorf("ParseResponse() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestAnthropicParser_ParseResponse_Streaming(t *testing.T) {
	parser := NewAnthropicParser()

	tests := []struct {
		name  string
		chunk []byte
		want  *fwkrh.ParsedResponse
	}{
		{
			name:  "message_start with input tokens",
			chunk: []byte("event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_123\",\"usage\":{\"input_tokens\":25}}}"),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens: 25,
					TotalTokens:  25,
				},
				DisjointInputTokens: &fwkrh.DisjointInputTokens{Uncached: 25},
				StreamedEvents:      1,
			},
		},
		{
			name:  "message_delta with output tokens",
			chunk: []byte("event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":15}}"),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					CompletionTokens: 15,
					TotalTokens:      15,
				},
				DisjointInputTokens: &fwkrh.DisjointInputTokens{},
				StreamedEvents:      1,
				FinishReason:        "end_turn",
			},
		},
		{
			name:  "message_start with string input tokens",
			chunk: []byte("event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_123\",\"usage\":{\"input_tokens\":\"25\"}}}"),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens: 25,
					TotalTokens:  25,
				},
				DisjointInputTokens: &fwkrh.DisjointInputTokens{Uncached: 25},
				StreamedEvents:      1,
			},
		},
		{
			name:  "message_start with a spaceless data line",
			chunk: []byte("data:{\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":25}}}"),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens: 25,
					TotalTokens:  25,
				},
				DisjointInputTokens: &fwkrh.DisjointInputTokens{Uncached: 25},
				StreamedEvents:      1,
			},
		},
		{
			name: "full stream with both events",
			chunk: []byte("event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":25}}}\n\n" +
				"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello\"}}\n\n" +
				"event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":15}}"),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens:     25,
					CompletionTokens: 15,
					TotalTokens:      40,
				},
				DisjointInputTokens: &fwkrh.DisjointInputTokens{Uncached: 25},
				StreamedEvents:      3,
			},
		},
		{
			name: "stream with cache tokens",
			chunk: []byte("event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":100,\"cache_read_input_tokens\":80}}}\n\n" +
				"event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":50}}"),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens:     180,
					CompletionTokens: 50,
					TotalTokens:      230,
					PromptTokenDetails: &request.PromptTokenDetails{
						CachedTokens: 80,
					},
				},
				DisjointInputTokens: &fwkrh.DisjointInputTokens{Uncached: 100, CacheRead: 80},
				StreamedEvents:      2,
			},
		},
		{
			name: "message_delta input tokens supersede message_start",
			chunk: []byte("event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":2679,\"output_tokens\":3}}}\n\n" +
				"event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"input_tokens\":10682,\"output_tokens\":510}}"),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens:     10682,
					CompletionTokens: 510,
					TotalTokens:      11192,
				},
				DisjointInputTokens: &fwkrh.DisjointInputTokens{Uncached: 10682},
				StreamedEvents:      2,
			},
		},
		{
			name: "message_delta placeholder zero keeps the earlier cache read",
			chunk: []byte("event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":30,\"cache_read_input_tokens\":2000}}}\n\n" +
				"event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"input_tokens\":30,\"output_tokens\":15,\"cache_read_input_tokens\":0}}"),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens:     2030,
					CompletionTokens: 15,
					TotalTokens:      2045,
					PromptTokenDetails: &request.PromptTokenDetails{
						CachedTokens: 2000,
					},
				},
				DisjointInputTokens: &fwkrh.DisjointInputTokens{Uncached: 30, CacheRead: 2000},
				StreamedEvents:      2,
			},
		},
		{
			name: "message_delta omitting cache fields keeps the earlier cache read and creation",
			chunk: []byte("event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":30,\"cache_read_input_tokens\":2000,\"cache_creation_input_tokens\":100}}}\n\n" +
				"event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"input_tokens\":30,\"output_tokens\":15}}"),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens:     2130,
					CompletionTokens: 15,
					TotalTokens:      2145,
					PromptTokenDetails: &request.PromptTokenDetails{
						CachedTokens: 2000,
					},
				},
				DisjointInputTokens: &fwkrh.DisjointInputTokens{Uncached: 30, CacheRead: 2000, CacheCreation: 100},
				StreamedEvents:      2,
			},
		},
		{
			name: "message_delta explicit zero cache read with no earlier read",
			chunk: []byte("event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":30,\"cache_read_input_tokens\":0}}}\n\n" +
				"event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"input_tokens\":30,\"output_tokens\":15,\"cache_read_input_tokens\":0}}"),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens:     30,
					CompletionTokens: 15,
					TotalTokens:      45,
					PromptTokenDetails: &request.PromptTokenDetails{
						CachedTokens: 0,
					},
				},
				DisjointInputTokens: &fwkrh.DisjointInputTokens{Uncached: 30},
				StreamedEvents:      2,
			},
		},
		{
			name:  "message_delta explicit zero cache read with output tokens only",
			chunk: []byte("event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":15,\"cache_read_input_tokens\":0}}"),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens:     0,
					CompletionTokens: 15,
					TotalTokens:      15,
					PromptTokenDetails: &request.PromptTokenDetails{
						CachedTokens: 0,
					},
				},
				DisjointInputTokens: &fwkrh.DisjointInputTokens{},
				StreamedEvents:      1,
			},
		},
		{
			name:  "message_delta cache tokens",
			chunk: []byte("event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"input_tokens\":50,\"cache_read_input_tokens\":100000,\"cache_creation_input_tokens\":248,\"output_tokens\":10}}"),
			want: &fwkrh.ParsedResponse{
				Usage: &request.Usage{
					PromptTokens:     100298,
					CompletionTokens: 10,
					TotalTokens:      100308,
					PromptTokenDetails: &request.PromptTokenDetails{
						CachedTokens: 100000,
					},
				},
				DisjointInputTokens: &fwkrh.DisjointInputTokens{Uncached: 50, CacheRead: 100000, CacheCreation: 248},
				StreamedEvents:      1,
			},
		},
		{
			name:  "content delta without usage",
			chunk: []byte("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello\"}}"),
			want: &fwkrh.ParsedResponse{
				Usage:          nil,
				StreamedEvents: 1,
			},
		},
		{
			name:  "content delta with usage text but no usage object",
			chunk: []byte("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"usage\"}}"),
			want: &fwkrh.ParsedResponse{
				Usage:          nil,
				StreamedEvents: 1,
			},
		},
		{
			name:  "message_stop without usage",
			chunk: []byte("event: message_stop\ndata: {\"type\":\"message_stop\"}"),
			want: &fwkrh.ParsedResponse{
				Usage:          nil,
				StreamedEvents: 1,
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parser.ParseResponse(context.Background(), tt.chunk, map[string]string{reqcommon.HeaderContentType: reqcommon.MediaTypeEventStream}, true)
			if err != nil {
				t.Fatalf("ParseResponse() error = %v", err)
			}
			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Errorf("ParseResponse() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func BenchmarkAnthropicParser_ParseResponse_Streaming(b *testing.B) {
	tests := []struct {
		name  string
		chunk []byte
	}{
		{
			name:  "without_usage",
			chunk: []byte("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}"),
		},
		{
			name:  "with_usage",
			chunk: []byte("event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":15}}"),
		},
	}

	for _, tt := range tests {
		b.Run(tt.name, func(b *testing.B) {
			parser := NewAnthropicParser()
			ctx := b.Context()
			b.ReportAllocs()
			for b.Loop() {
				if _, err := parser.ParseResponse(ctx, tt.chunk, sseHeaders, false); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

var sseHeaders = map[string]string{reqcommon.HeaderContentType: reqcommon.MediaTypeEventStream}

func sseEvent(event, data string) string {
	return "event: " + event + "\ndata: " + data + "\n\n"
}

// Each chunk reports only the usage of its own events, so a message_delta in a
// later chunk carries none of the cache buckets message_start reported.
func TestAnthropicParser_ParseResponse_StreamChunksAreIndependent(t *testing.T) {
	start := sseEvent("message_start", `{"type":"message_start","message":{"usage":{"input_tokens":30,"cache_read_input_tokens":2000,"cache_creation_input_tokens":100,"output_tokens":1}}}`)
	blockDelta := sseEvent("content_block_delta", `{"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}`)
	delta := sseEvent("message_delta", `{"type":"message_delta","usage":{"output_tokens":15,"cache_read_input_tokens":0}}`)
	stop := sseEvent("message_stop", `{"type":"message_stop"}`)

	tests := []struct {
		name  string
		chunk string
		want  *fwkrh.ParsedResponse
	}{
		{
			name:  "message_start",
			chunk: start,
			want: &fwkrh.ParsedResponse{
				Usage:               &request.Usage{PromptTokens: 2130, TotalTokens: 2130, PromptTokenDetails: &request.PromptTokenDetails{CachedTokens: 2000}},
				DisjointInputTokens: &fwkrh.DisjointInputTokens{Uncached: 30, CacheRead: 2000, CacheCreation: 100},
				StreamedEvents:      1,
			},
		},
		{
			name:  "content_block_delta",
			chunk: blockDelta,
			want:  &fwkrh.ParsedResponse{StreamedEvents: 1},
		},
		{
			name:  "message_delta and message_stop",
			chunk: delta + stop,
			want: &fwkrh.ParsedResponse{
				Usage:               &request.Usage{CompletionTokens: 15, TotalTokens: 15, PromptTokenDetails: &request.PromptTokenDetails{}},
				DisjointInputTokens: &fwkrh.DisjointInputTokens{},
				StreamedEvents:      2,
			},
		},
		{
			name:  "message_stop",
			chunk: stop,
			want:  &fwkrh.ParsedResponse{StreamedEvents: 1},
		},
		{
			name:  "message_start without usage",
			chunk: sseEvent("message_start", `{"type":"message_start","message":{"id":"msg_2"}}`),
			want:  &fwkrh.ParsedResponse{StreamedEvents: 1},
		},
	}
	parser := NewAnthropicParser()
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parser.ParseResponse(t.Context(), []byte(tt.chunk), sseHeaders, false)
			require.NoError(t, err)
			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Errorf("ParseResponse() mismatch (-want +got):\n%s", diff)
			}
		})
	}

	got, err := parser.ParseResponse(t.Context(), nil, sseHeaders, true)
	require.NoError(t, err)
	assert.Nil(t, got, "an empty final frame reports nothing")
}

func TestAnthropicParser_ParseResponse_ContentTypeBoundaries(t *testing.T) {
	start := sseEvent("message_start", `{"type":"message_start","message":{"usage":{"input_tokens":30}}}`)

	t.Run("event stream parameter in a JSON media type", func(t *testing.T) {
		got, err := NewAnthropicParser().ParseResponse(t.Context(),
			[]byte(`{"usage":{"input_tokens":3,"output_tokens":2}}`),
			map[string]string{reqcommon.HeaderContentType: "application/json; note=text/event-stream"}, true)
		require.NoError(t, err)
		assert.Equal(t, &fwkrh.ParsedResponse{Usage: &request.Usage{PromptTokens: 3, CompletionTokens: 2, TotalTokens: 5}}, got)
	})

	t.Run("mixed case header and media type with parameters", func(t *testing.T) {
		got, err := NewAnthropicParser().ParseResponse(t.Context(), []byte(start),
			map[string]string{"Content-Type": "Text/Event-Stream; charset=utf-8"}, true)
		require.NoError(t, err)
		assert.Equal(t, &fwkrh.ParsedResponse{
			Usage:               &request.Usage{PromptTokens: 30, TotalTokens: 30},
			DisjointInputTokens: &fwkrh.DisjointInputTokens{Uncached: 30},
			StreamedEvents:      1,
		}, got)
	})
}

func TestAnthropicParser_Claims(t *testing.T) {
	parser := NewAnthropicParser()
	got := parser.Claims()
	want := fwkrh.Claims{
		Paths:     []string{messagesAPI, countTokensAPI, messagesAPI + "/render"},
		Protocols: []v1.AppProtocol{v1.AppProtocolH2C, v1.AppProtocolHTTP},
	}

	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Claims() mismatch (-want +got):\n%s", diff)
	}
}

func TestAnthropicParser_ParseRequest_CountTokens(t *testing.T) {
	parser := NewAnthropicParser()

	tests := []struct {
		name    string
		headers map[string]string
		body    []byte
		want    *request.InferenceRequestBody
		wantErr bool
	}{
		{
			name:    "model resolved for rewriting",
			headers: map[string]string{":path": "/v1/messages/count_tokens"},
			body: []byte(`{"model":"test-model",` +
				`"system":"You are a helpful assistant.",` +
				`"messages":[{"role":"user","content":"Hello"}]}`),
			want: &request.InferenceRequestBody{
				Model: "test-model",
				Payload: request.PayloadMap{
					"model":    "test-model",
					"system":   json.RawMessage(`"You are a helpful assistant."`),
					"messages": json.RawMessage(`[{"role":"user","content":"Hello"}]`),
				},
			},
		},
		{
			name:    "trailing slash",
			headers: map[string]string{":path": "/v1/messages/count_tokens/"},
			body:    []byte(`{"model":"test-model"}`),
			want: &request.InferenceRequestBody{
				Model:   "test-model",
				Payload: request.PayloadMap{"model": "test-model"},
			},
		},
		{
			name:    "path read from x-original-path header",
			headers: map[string]string{"x-original-path": "/v1/messages/count_tokens"},
			body:    []byte(`{"model":"test-model"}`),
			want: &request.InferenceRequestBody{
				Model:   "test-model",
				Payload: request.PayloadMap{"model": "test-model"},
			},
		},
		{
			// A body that resolves no model reaches the director, which rejects it
			// once the payload is marshalable, as it does on /v1/messages.
			name:    "null body resolves no model",
			headers: map[string]string{":path": "/v1/messages/count_tokens"},
			body:    []byte(`null`),
			want:    &request.InferenceRequestBody{Payload: request.PayloadMap{}},
		},
		{
			name:    "body without model",
			headers: map[string]string{":path": "/v1/messages/count_tokens"},
			body:    []byte(`{"messages":[{"role":"user","content":"Hello"}]}`),
			want: &request.InferenceRequestBody{
				Payload: request.PayloadMap{"messages": json.RawMessage(`[{"role":"user","content":"Hello"}]`)},
			},
		},
		{
			name:    "empty body",
			headers: map[string]string{":path": "/v1/messages/count_tokens"},
			body:    []byte{},
			wantErr: true,
		},
		{
			name:    "non-JSON body",
			headers: map[string]string{":path": "/v1/messages/count_tokens"},
			body:    []byte("not-json"),
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parser.ParseRequest(context.Background(), tt.body, tt.headers)
			if (err != nil) != tt.wantErr {
				t.Fatalf("ParseRequest() error = %v, wantErr %v", err, tt.wantErr)
			}
			if tt.wantErr {
				return
			}
			if !got.SkipResponseProcessing {
				t.Errorf("ParseRequest() SkipResponseProcessing = false, want true")
			}
			tt.want.RawBody = tt.body
			if diff := cmp.Diff(tt.want, got.Body); diff != "" {
				t.Errorf("ParseRequest() body mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestAnthropicParser_ParseRequest_MaxOutputTokens(t *testing.T) {
	parser := NewAnthropicParser()
	headers := map[string]string{":path": "/v1/messages"}
	msgs := []any{map[string]any{"role": "user", "content": "Hello"}}

	tests := []struct {
		name string
		body map[string]any
		want *int64
	}{
		{
			name: "max_tokens present",
			body: map[string]any{"model": "claude-sonnet-4-6", "max_tokens": float64(1024), "messages": msgs},
			want: ptr.To(int64(1024)),
		},
		{
			name: "max_tokens written as a decimal float",
			body: map[string]any{"model": "claude-sonnet-4-6", "max_tokens": json.Number("1000.0"), "messages": msgs},
			want: ptr.To(int64(1000)),
		},
		{
			name: "max_tokens absent",
			body: map[string]any{"model": "claude-sonnet-4-6", "messages": msgs},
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

// TestParseRequest_ToolBlocks verifies tool_use, tool_result, and thinking
// blocks survive parsing with their raw JSON (input order preserved) intact.
func TestParseRequest_ToolBlocks(t *testing.T) {
	parser := NewAnthropicParser()
	body := `{
		"model": "claude-sonnet-4-6",
		"max_tokens": 1024,
		"tools": [{
			"name": "get_weather",
			"description": "Get the weather",
			"input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}
		}],
		"messages": [
			{"role": "user", "content": "Weather in Zurich?"},
			{"role": "assistant", "content": [
				{"type": "thinking", "thinking": "need the tool"},
				{"type": "tool_use", "id": "toolu_01", "name": "get_weather", "input": {"city": "Zurich"}}
			]},
			{"role": "user", "content": [
				{"type": "tool_result", "tool_use_id": "toolu_01", "content": [
					{"type": "text", "text": "Sunny"}
				]}
			]}
		]
	}`

	got, err := parser.ParseRequest(context.Background(), []byte(body), map[string]string{":path": "/v1/messages"})
	require.NoError(t, err)
	require.NotNil(t, got.Body.Messages)

	msgs := got.Body.Messages.Messages()
	require.Len(t, msgs, 3)

	assistant := msgs[1].Content.Structured
	require.Len(t, assistant, 2)
	assert.Equal(t, "thinking", assistant[0].Type)
	assert.Equal(t, "need the tool", assistant[0].Thinking)
	assert.Equal(t, "tool_use", assistant[1].Type)
	assert.Equal(t, "toolu_01", assistant[1].ID)
	assert.Equal(t, "get_weather", assistant[1].Name)
	assert.JSONEq(t, `{"city": "Zurich"}`, string(assistant[1].Input))
	assert.Equal(t, `{"city": "Zurich"}`, string(assistant[1].Input), "input must keep wire bytes")

	toolResult := msgs[2].Content.Structured
	require.Len(t, toolResult, 1)
	assert.Equal(t, "tool_result", toolResult[0].Type)
	assert.Equal(t, "toolu_01", toolResult[0].ToolUseID)
	assert.Equal(t, "Sunny", toolResult[0].ToolResultContent().Structured[0].Text)

	tools := got.Body.Messages.Tools()
	require.Len(t, tools, 1)
	assert.Equal(t, "get_weather", tools[0].Name)
	assert.Equal(t, `{"type": "object", "properties": {"city": {"type": "string"}}}`, string(tools[0].InputSchema),
		"input_schema must keep wire bytes for order-faithful re-serialization")
}

// Regression test for search_result blocks rejected with a 400: their "source"
// is a URL string, not the object an image block uses. Block-level decoding is
// covered in requesthandling's TestAnthropicContent_UnmarshalJSON.
func TestParseRequest_SearchResultBlocks(t *testing.T) {
	parser := NewAnthropicParser()
	body := `{
		"model": "claude-sonnet-4-6",
		"max_tokens": 1024,
		"messages": [
			{"role": "user", "content": [
				{"type": "search_result", "source": "https://example.com/notes", "title": "Notes",
				 "content": [{"type": "text", "text": "The code word is alpha."}]},
				{"type": "text", "text": "Reply with the code word."}
			]},
			{"role": "assistant", "content": [
				{"type": "tool_use", "id": "toolu_01", "name": "search", "input": {"q": "weather"}}
			]},
			{"role": "user", "content": [
				{"type": "tool_result", "tool_use_id": "toolu_01", "content": [
					{"type": "search_result", "source": "https://example.com/report", "title": "Report",
					 "content": [{"type": "text", "text": "Sunny"}]}
				]}
			]}
		]
	}`

	got, err := parser.ParseRequest(context.Background(), []byte(body), map[string]string{":path": "/v1/messages"})
	require.NoError(t, err)
	require.NotNil(t, got.Body.Messages)
	assert.Equal(t, `"https://example.com/notes"`, string(got.Body.Messages.Messages()[0].Content.Structured[0].Source))
}

// Regression test for server tool result blocks rejected with a 400: their
// "content" is an object, not the string or array a tool_result carries.
// Block-level decoding is covered in requesthandling's TestAnthropicContent_UnmarshalJSON.
func TestParseRequest_ServerToolResultObjectContent(t *testing.T) {
	parser := NewAnthropicParser()
	body := `{
		"model": "claude-sonnet-4-6",
		"max_tokens": 1024,
		"messages": [
			{"role": "user", "content": "Search and run it."},
			{"role": "assistant", "content": [
				{"type": "server_tool_use", "id": "srvtoolu_01", "name": "web_search", "input": {"query": "weather"}},
				{"type": "web_search_tool_result", "tool_use_id": "srvtoolu_01",
				 "content": {"type": "web_search_tool_result_error", "error_code": "max_uses_exceeded"}},
				{"type": "server_tool_use", "id": "srvtoolu_02", "name": "bash_code_execution", "input": {"command": "ls"}},
				{"type": "bash_code_execution_tool_result", "tool_use_id": "srvtoolu_02",
				 "content": {"type": "bash_code_execution_result", "stdout": "data.csv", "stderr": "", "return_code": 0, "content": []}},
				{"type": "text", "text": "Done."}
			]},
			{"role": "user", "content": "Thanks."}
		]
	}`

	got, err := parser.ParseRequest(context.Background(), []byte(body), map[string]string{":path": "/v1/messages"})
	require.NoError(t, err)
	require.NotNil(t, got.Body.Messages)
	blocks := got.Body.Messages.Messages()[1].Content.Structured
	require.Len(t, blocks, 5)
	assert.JSONEq(t, `{"type": "web_search_tool_result_error", "error_code": "max_uses_exceeded"}`, string(blocks[1].Content))
	assert.JSONEq(t, `{"type": "bash_code_execution_result", "stdout": "data.csv", "stderr": "", "return_code": 0, "content": []}`, string(blocks[3].Content))
}

// vLLM decodes request bodies with pydantic, which matches field names with
// exact case and ignores a case-variant key such as "Messages" or "Content".
// The router must read the same exact-case value vLLM serves.
func TestParseRequestReadsExactCaseKeysAsVLLMDoes(t *testing.T) {
	parser := NewAnthropicParser()
	for _, tt := range []struct {
		name string
		body string
	}{
		{name: "exact_case_keys_only", body: `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`},
		{name: "messages_ignores_Messages_after", body: `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],"Messages":[{"role":"user","content":"INJECTED"}]}`},
		{name: "messages_ignores_Messages_before", body: `{"model":"m","max_tokens":8,"Messages":[{"role":"user","content":"INJECTED"}],"messages":[{"role":"user","content":"hi"}]}`},
		{name: "messages_ignores_wrong_typed_Messages_after", body: `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],"Messages":123}`},
		{name: "content_ignores_Content_after", body: `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi","Content":"INJECTED"}]}`},
		{name: "content_ignores_Content_before", body: `{"model":"m","max_tokens":8,"messages":[{"role":"user","Content":"INJECTED","content":"hi"}]}`},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parser.ParseRequest(context.Background(), []byte(tt.body), map[string]string{":path": reqcommon.PathMessages})
			require.NoError(t, err)
			require.NotNil(t, got.Body.Messages)
			require.Len(t, got.Body.Messages.Messages(), 1)
			assert.Equal(t, "hi", got.Body.Messages.Messages()[0].Content.Raw)
		})
	}
}

// Content blocks, image sources and tool_result content are decoded below the
// top-level request, so each needs the same exact-case reading as vLLM.
func TestParseRequestReadsExactCaseContentBlockKeysAsVLLMDoes(t *testing.T) {
	parser := NewAnthropicParser()
	for _, tt := range []struct {
		name               string
		system             string
		block              string
		wantSystemText     string
		wantText           string
		wantImageData      string
		wantToolResultText string
	}{
		{
			name:           "exact_case_text_block_only",
			system:         `[{"type":"text","text":"sys"}]`,
			block:          `{"type":"text","text":"hi"}`,
			wantSystemText: "sys",
			wantText:       "hi",
		},
		{
			name:           "text_block_ignores_Text_after",
			system:         `[{"type":"text","text":"sys"}]`,
			block:          `{"type":"text","text":"hi","Text":"INJECTED"}`,
			wantSystemText: "sys",
			wantText:       "hi",
		},
		{
			name:           "text_block_ignores_Text_before",
			system:         `[{"type":"text","text":"sys"}]`,
			block:          `{"type":"text","Text":"INJECTED","text":"hi"}`,
			wantSystemText: "sys",
			wantText:       "hi",
		},
		{
			name:           "system_text_block_ignores_Text_after",
			system:         `[{"type":"text","text":"sys","Text":"INJECTED"}]`,
			block:          `{"type":"text","text":"hi"}`,
			wantSystemText: "sys",
			wantText:       "hi",
		},
		{
			name:           "image_source_ignores_Data_after",
			system:         `[{"type":"text","text":"sys"}]`,
			block:          `{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAA","Data":"INJECTED"}}`,
			wantSystemText: "sys",
			wantImageData:  "AAA",
		},
		{
			name:               "tool_result_content_ignores_Text_after",
			system:             `[{"type":"text","text":"sys"}]`,
			block:              `{"type":"tool_result","tool_use_id":"toolu_01","content":[{"type":"text","text":"hi","Text":"INJECTED"}]}`,
			wantSystemText:     "sys",
			wantToolResultText: "hi",
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			body := `{"model":"m","max_tokens":8,"system":` + tt.system + `,"messages":[{"role":"user","content":[` + tt.block + `]}]}`
			got, err := parser.ParseRequest(context.Background(), []byte(body), map[string]string{":path": reqcommon.PathMessages})
			require.NoError(t, err)
			require.NotNil(t, got.Body.Messages)
			require.Len(t, got.Body.Messages.System().Structured, 1)
			require.Len(t, got.Body.Messages.Messages(), 1)
			require.Len(t, got.Body.Messages.Messages()[0].Content.Structured, 1)
			block := got.Body.Messages.Messages()[0].Content.Structured[0]

			var imageData string
			if src := block.ImageSource(); src != nil {
				imageData = src.Data
			}
			var toolResultText string
			if content := block.ToolResultContent().Structured; len(content) > 0 {
				toolResultText = content[0].Text
			}
			assert.Equal(t, tt.wantSystemText, got.Body.Messages.System().Structured[0].Text)
			assert.Equal(t, tt.wantText, block.Text)
			assert.Equal(t, tt.wantImageData, imageData)
			assert.Equal(t, tt.wantToolResultText, toolResultText)
		})
	}
}

func TestAnthropicParser_ParseResponse_FinishReasonAndToolCalls(t *testing.T) {
	t.Parallel()

	parser := NewAnthropicParser()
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
			name:             "non-streaming end_turn",
			headers:          jsonHeaders,
			body:             `{"id":"msg_1","type":"message","stop_reason":"end_turn","content":[{"type":"text","text":"hello"}],"usage":{"input_tokens":5,"output_tokens":3}}`,
			wantFinishReason: "end_turn",
			wantHasToolCalls: false,
		},
		{
			name:             "non-streaming tool_use",
			headers:          jsonHeaders,
			body:             `{"id":"msg_2","type":"message","stop_reason":"tool_use","content":[{"type":"tool_use","id":"tu_1","name":"read"}],"usage":{"input_tokens":5,"output_tokens":8}}`,
			wantFinishReason: "tool_use",
			wantHasToolCalls: true,
		},
		{
			name:             "non-streaming tool_use block without stop_reason",
			headers:          jsonHeaders,
			body:             `{"id":"msg_3","type":"message","content":[{"type":"tool_use","id":"tu_1","name":"read"}]}`,
			wantFinishReason: "",
			wantHasToolCalls: true,
		},
		{
			name:             "streaming content_block_start tool_use",
			headers:          sseHeaders,
			body:             "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tu_1\",\"name\":\"read\"}}\n\n",
			wantFinishReason: "",
			wantHasToolCalls: true,
		},
		{
			name:             "streaming message_delta stop_reason tool_use",
			headers:          sseHeaders,
			body:             "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":12}}\n\n",
			wantFinishReason: "tool_use",
			wantHasToolCalls: true,
		},
		{
			name:             "streaming message_delta stop_reason max_tokens",
			headers:          sseHeaders,
			body:             "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"},\"usage\":{\"output_tokens\":12}}\n\n",
			wantFinishReason: "max_tokens",
			wantHasToolCalls: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			got, err := parser.ParseResponse(context.Background(), []byte(tt.body), tt.headers, true)
			require.NoError(t, err)
			require.NotNil(t, got)
			assert.Equal(t, tt.wantFinishReason, got.FinishReason)
			assert.Equal(t, tt.wantHasToolCalls, got.HasToolCalls)
		})
	}
}
