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
	"testing"

	"github.com/stretchr/testify/require"

	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
)

func TestOpenAIStopReasonNonStreaming(t *testing.T) {
	tests := []struct {
		name     string
		body     string
		want     fwkrh.StopReason
		terminal bool
	}{
		{
			name: "chat_tool_calls",
			body: `{"object":"chat.completion","choices":[{"index":0,"finish_reason":"tool_calls"}]}`,
			want: fwkrh.StopReasonToolCall,
		},
		{
			name: "chat_mixed_choices_tool_wins",
			body: `{"object":"chat.completion","choices":[{"index":0,"finish_reason":"stop"},{"index":1,"finish_reason":"tool_calls"}]}`,
			want: fwkrh.StopReasonToolCall,
		},
		{
			name: "chat_mixed_choices_turn_beats_unknown",
			body: `{"object":"chat.completion","choices":[{"index":0,"finish_reason":"content_filter"},{"index":1,"finish_reason":"stop"}]}`,
			want: fwkrh.StopReasonTurnEnded,
		},
		{
			name: "chat_mixed_choices_turn_beats_unknown_reverse",
			body: `{"object":"chat.completion","choices":[{"index":0,"finish_reason":"stop"},{"index":1,"finish_reason":"content_filter"}]}`,
			want: fwkrh.StopReasonTurnEnded,
		},
		{
			name: "responses_function_call",
			body: `{"object":"response","status":"completed","output":[{"type":"function_call"}]}`,
			want: fwkrh.StopReasonToolCall,
		},
		{
			name: "responses_custom_tool_call",
			body: `{"object":"response","status":"completed","output":[{"type":"custom_tool_call"}]}`,
			want: fwkrh.StopReasonToolCall,
		},
		{
			name: "responses_incomplete_max_tokens",
			body: `{"object":"response","status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[{"type":"function_call"}]}`,
			want: fwkrh.StopReasonTurnEnded, terminal: true,
		},
		{
			name: "responses_incomplete_content_filter",
			body: `{"object":"response","status":"incomplete","incomplete_details":{"reason":"content_filter"},"output":[{"type":"function_call"}]}`,
			want: fwkrh.StopReasonUnknown, terminal: true,
		},
		{
			name: "responses_failed_with_function_call",
			body: `{"object":"response","status":"failed","output":[{"type":"function_call"}]}`,
			want: fwkrh.StopReasonUnknown, terminal: true,
		},
		{
			name: "responses_completed",
			body: `{"object":"response","status":"completed","output":[{"type":"message"}]}`,
			want: fwkrh.StopReasonTurnEnded,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := extractResponse([]byte(tt.body))
			require.NoError(t, err)
			require.Equal(t, tt.want, got.StopReason)
			require.Equal(t, tt.terminal, got.StopReasonTerminalFailure)
		})
	}
}

func TestOpenAIStopReasonStreaming(t *testing.T) {
	parser := NewOpenAIParser()
	tests := []struct {
		name     string
		chunk    string
		want     fwkrh.StopReason
		terminal bool
	}{
		{
			name:  "chat_stop",
			chunk: "data: " + `{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}` + "\n\n",
			want:  fwkrh.StopReasonTurnEnded,
		},
		{
			name:  "chat_null_finish_reason",
			chunk: "data: " + `{"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}]}` + "\n\n",
		},
		{
			name: "responses_function_call_then_completed",
			chunk: "event: response.output_item.done\ndata: " + `{"type":"response.output_item.done","item":{"type":"function_call"}}` + "\n\n" +
				"event: response.completed\ndata: " + `{"type":"response.completed","response":{"id":"resp_1"}}` + "\n\n",
			want: fwkrh.StopReasonToolCall,
		},
		{
			name: "responses_custom_tool_call_then_completed",
			chunk: "event: response.output_item.done\ndata: " + `{"type":"response.output_item.done","item":{"type":"custom_tool_call"}}` + "\n\n" +
				"event: response.completed\ndata: " + `{"type":"response.completed","response":{"id":"resp_1"}}` + "\n\n",
			want: fwkrh.StopReasonToolCall,
		},
		{
			name:  "responses_incomplete_without_status",
			chunk: "event: response.incomplete\ndata: " + `{"type":"response.incomplete","response":{"incomplete_details":{"reason":"max_output_tokens"},"output":[{"type":"function_call"}]}}` + "\n\n",
			want:  fwkrh.StopReasonTurnEnded, terminal: true,
		},
		{
			name:  "responses_failed",
			chunk: "event: response.failed\ndata: " + `{"type":"response.failed","response":{"output":[{"type":"function_call"}]}}` + "\n\n",
			want:  fwkrh.StopReasonUnknown, terminal: true,
		}, {
			name: "responses_failed_then_completed_stays_unknown",
			chunk: "event: response.failed\ndata: " + `{"type":"response.failed","response":{"status":"failed"}}` + "\n\n" +
				"event: response.completed\ndata: " + `{"type":"response.completed","response":{"id":"resp_1"}}` + "\n\n",
			want: fwkrh.StopReasonUnknown, terminal: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parser.parseStreamResponse([]byte(tt.chunk))
			require.NoError(t, err)
			require.Equal(t, tt.want, got.StopReason)
			require.Equal(t, tt.terminal, got.StopReasonTerminalFailure)
		})
	}
}

func TestOpenAIMightHaveStopReason(t *testing.T) {
	tests := []struct {
		name    string
		payload string
		want    bool
	}{
		{name: "null_finish_reason", payload: `{"choices":[{"finish_reason":null}]}`},
		{name: "spaced_null_finish_reason", payload: `{"choices":[{"finish_reason" : null}]}`},
		{name: "non_null_finish_reason", payload: `{"choices":[{"finish_reason":"stop"}]}`, want: true},
		{name: "spaced_non_null_finish_reason", payload: `{"choices":[{"finish_reason" : "stop"}]}`, want: true},
		{name: "function_call_item", payload: `{"item":{"type":"function_call"}}`, want: true},
		{name: "custom_tool_call_item", payload: `{"item":{"type":"custom_tool_call"}}`, want: true},
		{name: "terminal_event", payload: `{"type":"response.completed"}`, want: true},
		{name: "content_delta", payload: `{"choices":[{"delta":{"content":"hello"}}]}`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			require.Equal(t, tt.want, mightHaveStopReason([]byte(tt.payload)))
		})
	}
}
