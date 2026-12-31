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

package outlenbucket

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/require"
	"k8s.io/utils/ptr"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
)

// chatBody builds a request body with a chat-completions payload carrying the
// given tools and chat_template_kwargs.
func chatBody(tools []json.RawMessage, kwArgs map[string]any, maxOut *int64) *fwkrequest.InferenceRequestBody {
	return &fwkrequest.InferenceRequestBody{
		ChatCompletions: &fwkrequest.ChatCompletionsRequest{
			Tools:              tools,
			ChatTemplateKWArgs: kwArgs,
		},
		MaxOutputTokens: maxOut,
	}
}

// bodyOpts configures bodyWith for the extended signal tests. The raw-payload
// field (tool_choice) lives in payload; continueFinal and
// tools/kwArgs live on the typed ChatCompletions.
type bodyOpts struct {
	tools         []json.RawMessage
	kwArgs        map[string]any
	payload       map[string]any
	continueFinal bool
	maxOut        *int64
}

// bodyWith builds a request body exercising both the typed chat-completions
// fields and the raw JSON payload map that tool_choice is read from.
func bodyWith(o bodyOpts) *fwkrequest.InferenceRequestBody {
	b := &fwkrequest.InferenceRequestBody{
		ChatCompletions: &fwkrequest.ChatCompletionsRequest{
			Tools:                o.tools,
			ChatTemplateKWArgs:   o.kwArgs,
			ContinueFinalMessage: o.continueFinal,
		},
		MaxOutputTokens: o.maxOut,
	}
	if o.payload != nil {
		b.Payload = fwkrequest.PayloadMap(o.payload)
	}
	return b
}

func TestEstimateOutlen(t *testing.T) {
	oneTool := []json.RawMessage{json.RawMessage(`{"type":"function"}`)}

	tests := []struct {
		name string
		body *fwkrequest.InferenceRequestBody
		want Bucket
	}{
		{name: "nil body", body: nil, want: Unknown},
		{name: "empty body", body: &fwkrequest.InferenceRequestBody{}, want: Unknown},
		{
			name: "enable_thinking=true -> LONG",
			body: chatBody(nil, map[string]any{"enable_thinking": true}, nil),
			want: Long,
		},
		{
			name: "enable_thinking=false, no tools -> UNKNOWN",
			body: chatBody(nil, map[string]any{"enable_thinking": false}, nil),
			want: Unknown,
		},
		{
			name: "has_tools=true, enable_thinking absent -> SHORT",
			body: chatBody(oneTool, nil, nil),
			want: Short,
		},
		{
			name: "has_tools=true, enable_thinking=false -> SHORT",
			body: chatBody(oneTool, map[string]any{"enable_thinking": false}, nil),
			want: Short,
		},
		{
			name: "has_tools=true, enable_thinking=true -> LONG (thinking overrides)",
			body: chatBody(oneTool, map[string]any{"enable_thinking": true}, nil),
			want: Long,
		},
		{
			name: "thinking_budget>4000 without enable_thinking -> LONG",
			body: chatBody(nil, map[string]any{"thinking_budget": float64(8000)}, nil),
			want: Long,
		},
		{
			name: "thinking_budget>4000 with enable_thinking=false -> UNKNOWN (explicit false wins)",
			body: chatBody(nil, map[string]any{"enable_thinking": false, "thinking_budget": float64(8000)}, nil),
			want: Unknown,
		},
		{
			name: "thinking_budget<=4000 -> UNKNOWN",
			body: chatBody(nil, map[string]any{"thinking_budget": float64(4000)}, nil),
			want: Unknown,
		},
		{
			name: "max_output_tokens<500 -> SHORT",
			body: chatBody(nil, nil, ptr.To(int64(100))),
			want: Short,
		},
		{
			name: "max_output_tokens=499 -> SHORT",
			body: chatBody(nil, nil, ptr.To(int64(499))),
			want: Short,
		},
		{
			name: "max_output_tokens=500 -> UNKNOWN (boundary)",
			body: chatBody(nil, nil, ptr.To(int64(500))),
			want: Unknown,
		},
		{
			name: "max_output_tokens=0 -> UNKNOWN (zero ignored)",
			body: chatBody(nil, nil, ptr.To(int64(0))),
			want: Unknown,
		},
		{
			name: "enable_thinking as string \"true\" -> LONG",
			body: chatBody(nil, map[string]any{"enable_thinking": "true"}, nil),
			want: Long,
		},
		{
			name: "no chat completions, short cap -> SHORT",
			body: &fwkrequest.InferenceRequestBody{MaxOutputTokens: ptr.To(int64(50))},
			want: Short,
		},
		{
			name: "tools only on messages shape -> UNKNOWN (not inspected)",
			body: &fwkrequest.InferenceRequestBody{Messages: (&fwkrequest.MessagesRequest{}).WithTools([]fwkrequest.AnthropicTool{{Name: "f"}})},
			want: Unknown,
		},
		{
			name: "messages tool_choice auto -> UNKNOWN",
			body: &fwkrequest.InferenceRequestBody{
				Messages: (&fwkrequest.MessagesRequest{}).WithTools([]fwkrequest.AnthropicTool{{Name: "f"}}),
				Payload:  fwkrequest.PayloadMap{"tool_choice": json.RawMessage(`{"type":"auto"}`)},
			},
			want: Unknown,
		},
		{
			name: "messages tool_choice none -> UNKNOWN",
			body: &fwkrequest.InferenceRequestBody{
				Messages: &fwkrequest.MessagesRequest{},
				Payload:  fwkrequest.PayloadMap{"tool_choice": json.RawMessage(`{"type":"none"}`)},
			},
			want: Unknown,
		},
		{
			name: "messages tool_choice any -> SHORT (forced tool call)",
			body: &fwkrequest.InferenceRequestBody{
				Messages: &fwkrequest.MessagesRequest{},
				Payload:  fwkrequest.PayloadMap{"tool_choice": json.RawMessage(`{"type":"any"}`)},
			},
			want: Short,
		},
		{
			name: "messages tool_choice tool -> SHORT (forced tool call)",
			body: &fwkrequest.InferenceRequestBody{
				Messages: &fwkrequest.MessagesRequest{},
				Payload:  fwkrequest.PayloadMap{"tool_choice": json.RawMessage(`{"type":"tool","name":"f"}`)},
			},
			want: Short,
		},
		{
			name: "tools on responses shape -> SHORT",
			body: &fwkrequest.InferenceRequestBody{Responses: &fwkrequest.ResponsesRequest{Tools: json.RawMessage(`[{"type":"function"}]`)}},
			want: Short,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := EstimateOutlen(tc.body)
			require.Equal(t, tc.want, got, "got %s want %s", got, tc.want)
		})
	}
}

func TestPlugin_RequestHeader_PublishesAttribute(t *testing.T) {
	p, err := PluginFactory("outlen", nil, nil)
	require.NoError(t, err)
	plugin := p.(*Plugin)

	t.Run("LONG bucket published", func(t *testing.T) {
		req := &scheduling.InferenceRequest{
			Body: chatBody(nil, map[string]any{"enable_thinking": true}, nil),
		}
		require.NoError(t, plugin.RequestHeader(context.Background(), req))

		got, ok := scheduling.ReadRequestAttribute[Bucket](req, AttributeKey)
		require.True(t, ok, "attribute must be set")
		require.Equal(t, Long, got)
	})

	t.Run("SHORT bucket published", func(t *testing.T) {
		req := &scheduling.InferenceRequest{
			Body: chatBody([]json.RawMessage{json.RawMessage(`{"type":"function"}`)}, nil, nil),
		}
		require.NoError(t, plugin.RequestHeader(context.Background(), req))

		got, ok := scheduling.ReadRequestAttribute[Bucket](req, AttributeKey)
		require.True(t, ok)
		require.Equal(t, Short, got)
	})

	t.Run("UNKNOWN still published", func(t *testing.T) {
		req := &scheduling.InferenceRequest{Body: &fwkrequest.InferenceRequestBody{}}
		require.NoError(t, plugin.RequestHeader(context.Background(), req))

		got, ok := scheduling.ReadRequestAttribute[Bucket](req, AttributeKey)
		require.True(t, ok)
		require.Equal(t, Unknown, got)
	})

	t.Run("nil body is a no-op", func(t *testing.T) {
		req := &scheduling.InferenceRequest{}
		require.NoError(t, plugin.RequestHeader(context.Background(), req))

		_, ok := scheduling.ReadRequestAttribute[Bucket](req, AttributeKey)
		require.False(t, ok, "no attribute when body is nil")
	})
}

func TestBoolPtrFromAny(t *testing.T) {
	require.Equal(t, true, *boolPtrFromAny(true))
	require.Equal(t, false, *boolPtrFromAny(false))
	require.Equal(t, true, *boolPtrFromAny("true"))
	require.Equal(t, false, *boolPtrFromAny("false"))
	require.Equal(t, true, *boolPtrFromAny("1"))
	require.Equal(t, false, *boolPtrFromAny("0"))
	require.Equal(t, true, *boolPtrFromAny(float64(1)))
	require.Equal(t, false, *boolPtrFromAny(float64(0)))
	require.Equal(t, true, *boolPtrFromAny(json.Number("1")))
	require.Nil(t, boolPtrFromAny("maybe"))
	require.Nil(t, boolPtrFromAny(nil))
	require.Nil(t, boolPtrFromAny([]int{1}))
}

func TestInt64PtrFromAny(t *testing.T) {
	require.Equal(t, int64(8000), *int64PtrFromAny(float64(8000)))
	require.Equal(t, int64(8000), *int64PtrFromAny(json.Number("8000")))
	require.Equal(t, int64(8000), *int64PtrFromAny("8000"))
	require.Equal(t, int64(42), *int64PtrFromAny(42))
	require.Equal(t, int64(42), *int64PtrFromAny(int64(42)))
	require.Nil(t, int64PtrFromAny("not-a-number"))
	require.Nil(t, int64PtrFromAny(nil))
	require.Nil(t, int64PtrFromAny(true))
}

// namedToolChoice is an OpenAI tool_choice object forcing a specific function.
var namedToolChoice = map[string]any{"type": "function", "function": map[string]any{"name": "get_weather"}}

// TestEstimateOutlen_ExtendedSignals covers signals read from the raw payload
// map (tool_choice), the typed continue_final_message,
// vendor-specific normalizations (DeepSeek thinking.type, Nemotron reasoning_budget),
// the tool_choice="none" veto, and the max_output_tokens bin ceiling.
func TestEstimateOutlen_ExtendedSignals(t *testing.T) {
	oneTool := []json.RawMessage{json.RawMessage(`{"type":"function"}`)}

	tests := []struct {
		name string
		body *fwkrequest.InferenceRequestBody
		want Bucket
	}{
		// --- LONG pushers: DeepSeek thinking.type vendor normalization ---
		{
			name: "thinking.type=enabled -> LONG (normalizes to enable_thinking=true)",
			body: bodyWith(bodyOpts{kwArgs: map[string]any{"thinking": map[string]any{"type": "enabled"}}}),
			want: Long,
		},
		{
			name: "thinking.type=disabled -> UNKNOWN (normalizes to enable_thinking=false)",
			body: bodyWith(bodyOpts{kwArgs: map[string]any{"thinking": map[string]any{"type": "disabled"}}}),
			want: Unknown,
		},
		// --- LONG pushers: boolean thinking (DeepSeek V3.1, Granite 3.2 templates) ---
		{
			name: "thinking=true -> LONG",
			body: bodyWith(bodyOpts{kwArgs: map[string]any{"thinking": true}}),
			want: Long,
		},
		{
			name: "thinking=true + tools -> LONG (thinking overrides has_tools)",
			body: bodyWith(bodyOpts{tools: oneTool, kwArgs: map[string]any{"thinking": true}}),
			want: Long,
		},
		{
			name: "thinking=false + thinking_budget>4000 -> UNKNOWN (explicit false wins)",
			body: bodyWith(bodyOpts{kwArgs: map[string]any{"thinking": false, "thinking_budget": float64(8000)}}),
			want: Unknown,
		},
		// --- LONG pushers: Nemotron reasoning_budget alias ---
		{
			name: "reasoning_budget=5000 -> LONG (Nemotron alias for thinking_budget)",
			body: bodyWith(bodyOpts{kwArgs: map[string]any{"reasoning_budget": int64(5000)}}),
			want: Long,
		},
		{
			name: "thinking_budget=100 + reasoning_budget=5000 -> UNKNOWN (thinking_budget wins; 100 < 4000)",
			body: bodyWith(bodyOpts{kwArgs: map[string]any{"thinking_budget": int64(100), "reasoning_budget": int64(5000)}}),
			want: Unknown,
		},
		// --- SHORT pushers ---
		{
			name: "tool_choice=required -> SHORT",
			body: bodyWith(bodyOpts{payload: map[string]any{"tool_choice": "required"}}),
			want: Short,
		},
		{
			name: "tool_choice=named object -> SHORT",
			body: bodyWith(bodyOpts{payload: map[string]any{"tool_choice": namedToolChoice}}),
			want: Short,
		},
		{
			name: "continue_final_message=true -> SHORT",
			body: bodyWith(bodyOpts{continueFinal: true}),
			want: Short,
		},
		{
			name: "response_format json_object -> UNKNOWN (not a SHORT signal)",
			body: bodyWith(bodyOpts{payload: map[string]any{"response_format": map[string]any{"type": "json_object"}}}),
			want: Unknown,
		},
		{
			name: "response_format json_schema -> UNKNOWN (not a SHORT signal)",
			body: bodyWith(bodyOpts{payload: map[string]any{"response_format": map[string]any{"type": "json_schema"}}}),
			want: Unknown,
		},
		{
			name: "response_format text -> UNKNOWN (not a SHORT signal)",
			body: bodyWith(bodyOpts{payload: map[string]any{"response_format": map[string]any{"type": "text"}}}),
			want: Unknown,
		},
		// --- tool_choice="none" veto of the has_tools -> SHORT rule ---
		{
			name: "has_tools + tool_choice=none -> UNKNOWN (veto: tools won't be called)",
			body: bodyWith(bodyOpts{tools: oneTool, payload: map[string]any{"tool_choice": "none"}}),
			want: Unknown,
		},
		{
			name: "has_tools + tool_choice=auto -> SHORT (auto does not veto)",
			body: bodyWith(bodyOpts{tools: oneTool, payload: map[string]any{"tool_choice": "auto"}}),
			want: Short,
		},
		{
			name: "has_tools + no tool_choice -> SHORT (existing behavior preserved)",
			body: bodyWith(bodyOpts{tools: oneTool}),
			want: Short,
		},
		// --- max_output_tokens bin ceiling (downgrades a tentative LONG) ---
		{
			name: "enable_thinking=true + max_output=1500 -> UNKNOWN (LONG vetoed by cap<2000)",
			body: bodyWith(bodyOpts{kwArgs: map[string]any{"enable_thinking": true}, maxOut: ptr.To(int64(1500))}),
			want: Unknown,
		},
		{
			name: "enable_thinking=true + max_output=100 -> SHORT (LONG vetoed by cap<500)",
			body: bodyWith(bodyOpts{kwArgs: map[string]any{"enable_thinking": true}, maxOut: ptr.To(int64(100))}),
			want: Short,
		},
		{
			name: "enable_thinking=true + max_output=3000 -> LONG (cap above LONG floor)",
			body: bodyWith(bodyOpts{kwArgs: map[string]any{"enable_thinking": true}, maxOut: ptr.To(int64(3000))}),
			want: Long,
		},
		{
			name: "enable_thinking=true + max_output=0 -> LONG (zero cap ignored)",
			body: bodyWith(bodyOpts{kwArgs: map[string]any{"enable_thinking": true}, maxOut: ptr.To(int64(0))}),
			want: Long,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := EstimateOutlen(tc.body)
			require.Equal(t, tc.want, got, "got %s want %s", got, tc.want)
		})
	}
}

func TestApplyMaxOutputCeiling(t *testing.T) {
	// Only LONG is ever downgraded; SHORT/UNKNOWN pass through untouched.
	require.Equal(t, Short, applyMaxOutputCeiling(Short, ptr.To(int64(50))))
	require.Equal(t, Unknown, applyMaxOutputCeiling(Unknown, ptr.To(int64(50))))
	// LONG with a cap below the LONG floor is downgraded by cap size.
	require.Equal(t, Short, applyMaxOutputCeiling(Long, ptr.To(int64(499))))
	require.Equal(t, Unknown, applyMaxOutputCeiling(Long, ptr.To(int64(500))))
	require.Equal(t, Unknown, applyMaxOutputCeiling(Long, ptr.To(int64(1999))))
	// LONG with a cap at/above the floor, nil, or zero is left as LONG.
	require.Equal(t, Long, applyMaxOutputCeiling(Long, ptr.To(int64(2000))))
	require.Equal(t, Long, applyMaxOutputCeiling(Long, nil))
	require.Equal(t, Long, applyMaxOutputCeiling(Long, ptr.To(int64(0))))
}

func TestStringFromAny(t *testing.T) {
	require.Equal(t, "high", stringFromAny("high"))
	require.Equal(t, "", stringFromAny(nil))
	require.Equal(t, "", stringFromAny(42))
	require.Equal(t, "", stringFromAny(map[string]any{"type": "function"}))
}

func TestToolChoiceKind(t *testing.T) {
	chat := &fwkrequest.InferenceRequestBody{ChatCompletions: &fwkrequest.ChatCompletionsRequest{}}
	require.Equal(t, "none", toolChoiceKind(chat, "none"))
	require.Equal(t, "auto", toolChoiceKind(chat, "auto"))
	require.Equal(t, "required", toolChoiceKind(chat, "required"))
	require.Equal(t, "unknown", toolChoiceKind(chat, "custom"))
	require.Equal(t, "named", toolChoiceKind(chat, namedToolChoice))
	require.Equal(t, "unknown", toolChoiceKind(chat, nil))
	require.Equal(t, "unknown", toolChoiceKind(chat, 42))

	// UnmarshalEnvelope stores tool_choice objects and strings as json.RawMessage
	// on real chat-completions requests, so the classifier must decode both forms.
	require.Equal(t, "named", toolChoiceKind(chat, json.RawMessage(`{"type":"function","function":{"name":"get_weather"}}`)))
	require.Equal(t, "required", toolChoiceKind(chat, json.RawMessage(`"required"`)))
	require.Equal(t, "auto", toolChoiceKind(chat, json.RawMessage(`"auto"`)))
	require.Equal(t, "none", toolChoiceKind(chat, json.RawMessage(`"none"`)))
	require.Equal(t, "unknown", toolChoiceKind(chat, json.RawMessage("")))
	require.Equal(t, "unknown", toolChoiceKind(chat, json.RawMessage(`123`)))
}

func TestEstimateOutlen_ResponsesSignals(t *testing.T) {
	proofTool := []any{map[string]any{
		"type":       "function",
		"name":       "get_weather",
		"parameters": map[string]any{"type": "object"},
	}}
	proofToolRaw, err := json.Marshal(proofTool)
	require.NoError(t, err)

	tests := []struct {
		name string
		body *fwkrequest.InferenceRequestBody
		want Bucket
	}{
		{
			name: "responses with tools -> SHORT",
			body: &fwkrequest.InferenceRequestBody{
				Responses: (&fwkrequest.ResponsesRequest{Tools: proofToolRaw}).WithInput("hi"),
				Payload:   fwkrequest.PayloadMap{"input": "hi", "tools": proofTool},
			},
			want: Short,
		},
		{
			name: "responses with empty tools -> UNKNOWN",
			body: &fwkrequest.InferenceRequestBody{
				Responses: (&fwkrequest.ResponsesRequest{Tools: json.RawMessage(`[ ]`)}).WithInput("hi"),
				Payload:   fwkrequest.PayloadMap{"input": "hi", "tools": []any{}},
			},
			want: Unknown,
		},
		{
			name: "responses with null tools -> UNKNOWN",
			body: &fwkrequest.InferenceRequestBody{
				Responses: (&fwkrequest.ResponsesRequest{Tools: json.RawMessage(`null`)}).WithInput("hi"),
				Payload:   fwkrequest.PayloadMap{"input": "hi", "tools": nil},
			},
			want: Unknown,
		},
		{
			name: "responses with non-array tools -> UNKNOWN",
			body: &fwkrequest.InferenceRequestBody{
				Responses: (&fwkrequest.ResponsesRequest{Tools: json.RawMessage(`{"type":"function"}`)}).WithInput("hi"),
				Payload:   fwkrequest.PayloadMap{"input": "hi", "tools": map[string]any{"type": "function"}},
			},
			want: Unknown,
		},
		{
			name: "responses with nil tools -> UNKNOWN",
			body: &fwkrequest.InferenceRequestBody{
				Responses: (&fwkrequest.ResponsesRequest{}).WithInput("hi"),
				Payload:   fwkrequest.PayloadMap{"input": "hi"},
			},
			want: Unknown,
		},
		{
			name: "responses reasoning.effort=high -> LONG",
			body: &fwkrequest.InferenceRequestBody{
				Responses: (&fwkrequest.ResponsesRequest{}).WithInput("hi"),
				Payload:   fwkrequest.PayloadMap{"input": "hi", "reasoning": map[string]any{"effort": "high"}},
			},
			want: Long,
		},
		{
			name: "responses reasoning.effort=high as raw JSON -> LONG",
			body: &fwkrequest.InferenceRequestBody{
				Responses: (&fwkrequest.ResponsesRequest{}).WithInput("hi"),
				Payload:   fwkrequest.PayloadMap{"input": json.RawMessage(`"hi"`), "reasoning": json.RawMessage(`{"effort":"high"}`)},
			},
			want: Long,
		},
		{
			name: "responses reasoning.effort=medium -> LONG",
			body: &fwkrequest.InferenceRequestBody{
				Responses: (&fwkrequest.ResponsesRequest{}).WithInput("hi"),
				Payload:   fwkrequest.PayloadMap{"input": "hi", "reasoning": map[string]any{"effort": "medium"}},
			},
			want: Long,
		},
		{
			name: "responses reasoning.effort=low -> LONG",
			body: &fwkrequest.InferenceRequestBody{
				Responses: (&fwkrequest.ResponsesRequest{}).WithInput("hi"),
				Payload:   fwkrequest.PayloadMap{"input": "hi", "reasoning": map[string]any{"effort": "low"}},
			},
			want: Long,
		},
		{
			name: "responses reasoning.effort=none -> UNKNOWN",
			body: &fwkrequest.InferenceRequestBody{
				Responses: (&fwkrequest.ResponsesRequest{}).WithInput("hi"),
				Payload:   fwkrequest.PayloadMap{"input": "hi", "reasoning": map[string]any{"effort": "none"}},
			},
			want: Unknown,
		},
		{
			name: "responses reasoning.effort=none + tools -> SHORT",
			body: &fwkrequest.InferenceRequestBody{
				Responses: (&fwkrequest.ResponsesRequest{Tools: proofToolRaw}).WithInput("hi"),
				Payload: fwkrequest.PayloadMap{
					"input":     "hi",
					"tools":     proofTool,
					"reasoning": map[string]any{"effort": "none"},
				},
			},
			want: Short,
		},
		{
			name: "responses reasoning.effort=high + tools -> LONG (thinking overrides)",
			body: &fwkrequest.InferenceRequestBody{
				Responses: (&fwkrequest.ResponsesRequest{Tools: proofToolRaw}).WithInput("hi"),
				Payload: fwkrequest.PayloadMap{
					"input":     "hi",
					"tools":     proofTool,
					"reasoning": map[string]any{"effort": "high"},
				},
			},
			want: Long,
		},
		{
			name: "responses enable_thinking=true as decoded map -> LONG",
			body: &fwkrequest.InferenceRequestBody{
				Responses: (&fwkrequest.ResponsesRequest{Tools: proofToolRaw}).WithInput("hi"),
				Payload: fwkrequest.PayloadMap{
					"chat_template_kwargs": map[string]any{"enable_thinking": true},
					"reasoning":            map[string]any{"effort": "none"},
				},
			},
			want: Long,
		},
		{
			name: "responses enable_thinking=false as decoded map -> SHORT",
			body: &fwkrequest.InferenceRequestBody{
				Responses: (&fwkrequest.ResponsesRequest{Tools: proofToolRaw}).WithInput("hi"),
				Payload: fwkrequest.PayloadMap{
					"chat_template_kwargs": map[string]any{"enable_thinking": false},
					"reasoning":            map[string]any{"effort": "high"},
				},
			},
			want: Short,
		},
		{
			name: "responses reasoning.effort=high + max_output=100 -> SHORT (ceiling vetoes LONG)",
			body: &fwkrequest.InferenceRequestBody{
				Responses:       (&fwkrequest.ResponsesRequest{}).WithInput("hi"),
				Payload:         fwkrequest.PayloadMap{"input": "hi", "reasoning": map[string]any{"effort": "high"}},
				MaxOutputTokens: ptr.To(int64(100)),
			},
			want: Short,
		},
		{
			name: "responses reasoning.effort=high + max_output=1500 -> UNKNOWN (ceiling vetoes LONG)",
			body: &fwkrequest.InferenceRequestBody{
				Responses:       (&fwkrequest.ResponsesRequest{}).WithInput("hi"),
				Payload:         fwkrequest.PayloadMap{"input": "hi", "reasoning": map[string]any{"effort": "high"}},
				MaxOutputTokens: ptr.To(int64(1500)),
			},
			want: Unknown,
		},
		{
			name: "responses tools + tool_choice=none -> UNKNOWN (veto)",
			body: &fwkrequest.InferenceRequestBody{
				Responses: (&fwkrequest.ResponsesRequest{Tools: proofToolRaw}).WithInput("hi"),
				Payload:   fwkrequest.PayloadMap{"input": "hi", "tools": proofTool, "tool_choice": "none"},
			},
			want: Unknown,
		},
		{
			name: "responses tools + tool_choice=required -> SHORT",
			body: &fwkrequest.InferenceRequestBody{
				Responses: (&fwkrequest.ResponsesRequest{Tools: proofToolRaw}).WithInput("hi"),
				Payload:   fwkrequest.PayloadMap{"input": "hi", "tools": proofTool, "tool_choice": "required"},
			},
			want: Short,
		},
		{
			name: "responses malformed reasoning (scalar) -> UNKNOWN",
			body: &fwkrequest.InferenceRequestBody{
				Responses: (&fwkrequest.ResponsesRequest{}).WithInput("hi"),
				Payload:   fwkrequest.PayloadMap{"input": "hi", "reasoning": "invalid"},
			},
			want: Unknown,
		},
		{
			name: "responses malformed reasoning (number) -> UNKNOWN",
			body: &fwkrequest.InferenceRequestBody{
				Responses: (&fwkrequest.ResponsesRequest{}).WithInput("hi"),
				Payload:   fwkrequest.PayloadMap{"input": "hi", "reasoning": 42},
			},
			want: Unknown,
		},
		{
			name: "responses empty reasoning map -> UNKNOWN",
			body: &fwkrequest.InferenceRequestBody{
				Responses: (&fwkrequest.ResponsesRequest{}).WithInput("hi"),
				Payload:   fwkrequest.PayloadMap{"input": "hi", "reasoning": map[string]any{}},
			},
			want: Unknown,
		},
		{
			name: "non-responses payload with reasoning.effort -> UNKNOWN (reasoning.effort scoped to responses)",
			body: &fwkrequest.InferenceRequestBody{
				Messages: &fwkrequest.MessagesRequest{},
				Payload:  fwkrequest.PayloadMap{"reasoning": map[string]any{"effort": "high"}},
			},
			want: Unknown,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := EstimateOutlen(tc.body)
			require.Equal(t, tc.want, got, "got %s want %s", got, tc.want)
		})
	}
}

func TestEstimateOutlen_ParsedThinkingSignals(t *testing.T) {
	tests := []struct {
		name    string
		path    string
		payload string
		want    Bucket
	}{
		{
			name:    "responses explicit thinking with tools",
			path:    "/v1/responses",
			payload: `{"input":"hi","tools":[{"type":"function","name":"lookup","parameters":{"type":"object"}}],"chat_template_kwargs":{"enable_thinking":true}}`,
			want:    Long,
		},
		{
			name:    "responses explicit true overrides effort none",
			path:    "/v1/responses",
			payload: `{"input":"hi","tools":[{"type":"function","name":"lookup","parameters":{"type":"object"}}],"chat_template_kwargs":{"enable_thinking":true},"reasoning":{"effort":"none"}}`,
			want:    Long,
		},
		{
			name:    "responses explicit false overrides effort high",
			path:    "/v1/responses",
			payload: `{"input":"hi","chat_template_kwargs":{"enable_thinking":false},"reasoning":{"effort":"high"}}`,
			want:    Unknown,
		},
		{
			name:    "responses explicit false with tools overrides effort high",
			path:    "/v1/responses",
			payload: `{"input":"hi","tools":[{"type":"function","name":"lookup","parameters":{"type":"object"}}],"chat_template_kwargs":{"enable_thinking":false},"reasoning":{"effort":"high"}}`,
			want:    Short,
		},
		{
			name:    "responses absent explicit thinking falls back to effort",
			path:    "/v1/responses",
			payload: `{"input":"hi","chat_template_kwargs":{},"reasoning":{"effort":"high"}}`,
			want:    Long,
		},
		{
			name:    "responses explicit thinking with short cap",
			path:    "/v1/responses",
			payload: `{"input":"hi","chat_template_kwargs":{"enable_thinking":true},"max_output_tokens":100}`,
			want:    Short,
		},
		{
			name:    "responses explicit thinking with intermediate cap",
			path:    "/v1/responses",
			payload: `{"input":"hi","chat_template_kwargs":{"enable_thinking":true},"max_output_tokens":1500}`,
			want:    Unknown,
		},
		{
			name:    "chat effort high",
			path:    "/v1/chat/completions",
			payload: `{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"high"}`,
			want:    Long,
		},
		{
			name:    "chat effort low",
			path:    "/v1/chat/completions",
			payload: `{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"low"}`,
			want:    Long,
		},
		{
			name:    "chat effort none overrides large thinking budget",
			path:    "/v1/chat/completions",
			payload: `{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"none","chat_template_kwargs":{"thinking_budget":8000}}`,
			want:    Unknown,
		},
		{
			name:    "chat empty effort preserves thinking budget",
			path:    "/v1/chat/completions",
			payload: `{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"","chat_template_kwargs":{"thinking_budget":8000}}`,
			want:    Long,
		},
		{
			name:    "chat explicit true overrides effort none",
			path:    "/v1/chat/completions",
			payload: `{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":true},"reasoning_effort":"none"}`,
			want:    Long,
		},
		{
			name:    "chat explicit false overrides effort high",
			path:    "/v1/chat/completions",
			payload: `{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":false},"reasoning_effort":"high"}`,
			want:    Unknown,
		},
		{
			name:    "chat vendor disabled thinking overrides effort high",
			path:    "/v1/chat/completions",
			payload: `{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"thinking":{"type":"disabled"}},"reasoning_effort":"high"}`,
			want:    Unknown,
		},
		{
			name:    "chat effort high with tools",
			path:    "/v1/chat/completions",
			payload: `{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}],"reasoning_effort":"high"}`,
			want:    Long,
		},
		{
			name:    "chat effort high with short cap",
			path:    "/v1/chat/completions",
			payload: `{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"high","max_completion_tokens":100}`,
			want:    Short,
		},
		{
			name:    "chat effort high with intermediate cap",
			path:    "/v1/chat/completions",
			payload: `{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"high","max_completion_tokens":1500}`,
			want:    Unknown,
		},
		{
			name:    "completions effort is not inspected",
			path:    "/v1/completions",
			payload: `{"prompt":"hi","reasoning_effort":"high"}`,
			want:    Unknown,
		},
	}

	parser := openai.NewOpenAIParser()
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			parsed, err := parser.ParseRequest(context.Background(), []byte(tc.payload), map[string]string{":path": tc.path})
			require.NoError(t, err)
			require.Equal(t, tc.want, EstimateOutlen(parsed.Body))
		})
	}
}

func TestEstimateOutlenIgnoresTTS(t *testing.T) {
	body := &fwkrequest.InferenceRequestBody{
		TextToSpeech:    &fwkrequest.TextToSpeechRequest{Input: "hello"},
		MaxOutputTokens: ptr.To(int64(100)),
	}
	require.Equal(t, Unknown, EstimateOutlen(body))
}

func TestEstimateOutlenIgnoresImages(t *testing.T) {
	body := &fwkrequest.InferenceRequestBody{
		Images: &fwkrequest.ImagesGenerationsRequest{Prompt: "a red apple"},
	}
	require.Equal(t, Unknown, EstimateOutlen(body))
}

func TestEstimateOutlenIgnoresTranscriptions(t *testing.T) {
	body := &fwkrequest.InferenceRequestBody{
		Transcriptions:  &fwkrequest.TranscriptionRequest{Prompt: "a transcript"},
		MaxOutputTokens: ptr.To(int64(100)),
	}
	require.Equal(t, Unknown, EstimateOutlen(body))
}

func TestResponsesThinking(t *testing.T) {
	require.Equal(t, true, *responsesThinking(map[string]any{"effort": "high"}))
	require.Equal(t, true, *responsesThinking(map[string]any{"effort": "medium"}))
	require.Equal(t, true, *responsesThinking(map[string]any{"effort": "low"}))
	require.Equal(t, false, *responsesThinking(map[string]any{"effort": "none"}))
	require.Nil(t, responsesThinking(map[string]any{}))
	require.Nil(t, responsesThinking(map[string]any{"effort": ""}))
	require.Nil(t, responsesThinking(map[string]any{"effort": 123}))
	require.Nil(t, responsesThinking(nil))
	require.Nil(t, responsesThinking("invalid"))
	require.Nil(t, responsesThinking(123))
	// The parser keeps nested objects as raw JSON in the envelope.
	require.Equal(t, true, *responsesThinking(json.RawMessage(`{"effort":"high"}`)))
	require.Equal(t, false, *responsesThinking(json.RawMessage(`{"effort":"none"}`)))
	require.Nil(t, responsesThinking(json.RawMessage(`{}`)))
	require.Nil(t, responsesThinking(json.RawMessage(`null`)))
	require.Nil(t, responsesThinking(json.RawMessage(`"high"`)))
	require.Nil(t, responsesThinking(json.RawMessage(`{"effort":`)))
}
