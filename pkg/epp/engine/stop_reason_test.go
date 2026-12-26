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

package engine

import (
	"context"
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/anthropic"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

func newStopReasonSession(t *testing.T, path string, chunks ...string) (*Session, chan fwkrh.StopReason) {
	t.Helper()
	stopReasons := make(chan fwkrh.StopReason, len(chunks))
	director := &hookDirector{
		onResponseBody: func(_ context.Context, reqCtx *requestcontrol.RequestContext, endOfStream bool) {
			if endOfStream {
				stopReasons <- reqCtx.StopReason()
			}
		},
	}
	sess := NewSession(t.Context(), SessionDeps{
		Director: director,
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{
			openai.NewOpenAIParser(), anthropic.NewAnthropicParser(),
		}, logr.Discard()),
	})
	sess.ModelServerStreaming = true
	sess.Request.Headers = map[string]string{":path": path}
	sess.Response.Headers = map[string]string{reqcommon.HeaderContentType: reqcommon.MediaTypeEventStream}
	sess.SchedulingRequest = &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID}
	return sess, stopReasons
}

func TestSessionStopReason_AcrossChunks(t *testing.T) {
	tests := []struct {
		name   string
		path   string
		chunks []string
		want   fwkrh.StopReason
	}{
		{
			name: "openai_chat_turn_ended",
			path: reqcommon.APITypeChatCompletions.Path(),
			chunks: []string{
				"data: " + `{"choices":[{"index":0,"delta":{"content":"hi"}}]}` + "\n\n",
				"data: " + `{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}` + "\n\n",
			},
			want: fwkrh.StopReasonTurnEnded,
		},
		{
			name: "openai_responses_function_call_before_completed",
			path: reqcommon.APITypeResponses.Path(),
			chunks: []string{
				"event: response.output_item.done\ndata: " + `{"type":"response.output_item.done","item":{"type":"function_call"}}` + "\n\n",
				"event: response.completed\ndata: " + `{"type":"response.completed","response":{"id":"resp_1"}}` + "\n\n",
			},
			want: fwkrh.StopReasonToolCall,
		},
		{
			name: "openai_responses_terminal_failure_is_sticky",
			path: reqcommon.APITypeResponses.Path(),
			chunks: []string{
				"event: response.output_item.done\ndata: " + `{"type":"response.output_item.done","item":{"type":"function_call"}}` + "\n\n",
				"event: response.failed\ndata: " + `{"type":"response.failed","response":{"status":"failed"}}` + "\n\n",
				"event: response.completed\ndata: " + `{"type":"response.completed","response":{"id":"resp_1"}}` + "\n\n",
			},
			want: fwkrh.StopReasonUnknown,
		},
		{
			name: "anthropic_tool_use",
			path: reqcommon.APITypeMessages.Path(),
			chunks: []string{
				"event: message_delta\ndata: " + `{"type":"message_delta","delta":{"stop_reason":"tool_use"}}` + "\n\n",
				"event: message_stop\ndata: " + `{"type":"message_stop"}` + "\n\n",
			},
			want: fwkrh.StopReasonToolCall,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			sess, stopReasons := newStopReasonSession(t, tt.path, tt.chunks...)
			for i, chunk := range tt.chunks {
				sess.OnResponseBodyChunk(t.Context(), []byte(chunk), i == len(tt.chunks)-1)
			}
			select {
			case got := <-stopReasons:
				require.Equal(t, tt.want, got)
			default:
				t.Fatal("end-of-stream director call did not run")
			}
		})
	}
}

func TestRequestContext_RecordParsedStopReason(t *testing.T) {
	reqCtx := &requestcontrol.RequestContext{}
	reqCtx.RecordParsedStopReason(fwkrh.StopReasonToolCall, false)
	reqCtx.RecordParsedStopReason(fwkrh.StopReasonUnknown, false)
	require.Equal(t, fwkrh.StopReasonToolCall, reqCtx.StopReason())

	reqCtx.RecordParsedStopReason(fwkrh.StopReasonUnknown, true)
	reqCtx.RecordParsedStopReason(fwkrh.StopReasonToolCall, false)
	require.Equal(t, fwkrh.StopReasonUnknown, reqCtx.StopReason())
}
