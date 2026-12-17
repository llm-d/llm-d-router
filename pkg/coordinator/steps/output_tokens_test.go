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

package steps

import (
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

func TestSetOutputTokens(t *testing.T) {
	reqCtx := &pipeline.RequestContext{}
	require.Nil(t, reqCtx.OutputTokens, "a request reports no count until a worker does")

	setOutputTokens(reqCtx, 0)
	require.NotNil(t, reqCtx.OutputTokens, "a reported zero is a measurement, not a missing one")
	require.Equal(t, 0, *reqCtx.OutputTokens)

	first := reqCtx.OutputTokens
	setOutputTokens(reqCtx, 3)
	setOutputTokens(reqCtx, 7)
	require.Equal(t, 7, *reqCtx.OutputTokens, "the worker's last report is the request's count")
	require.Same(t, first, reqCtx.OutputTokens, "repeated reports reuse one allocation")
}

func TestObserveOutputTokensKeepsTheLastReportedCount(t *testing.T) {
	reqCtx := &pipeline.RequestContext{}
	observeOutputTokens(reqCtx, map[string]any{"prompt_tokens": 4.0})
	require.Nil(t, reqCtx.OutputTokens, "a block without an output count reports none")

	observeOutputTokens(reqCtx, map[string]any{"completion_tokens": 2.0})
	require.Equal(t, 2, *reqCtx.OutputTokens)

	// A later block that carries no count must not erase the one before it.
	observeOutputTokens(reqCtx, map[string]any{"prompt_tokens": 4.0})
	require.Equal(t, 2, *reqCtx.OutputTokens)

	observeOutputTokens(reqCtx, map[string]any{"completion_tokens": 9.0})
	require.Equal(t, 9, *reqCtx.OutputTokens, "the final frame's count wins")
}

// The HTTP decode path reads usage off a response that needs no rewrite, which
// is the common case: no prefill cache counts and no parity check.
func TestParityResponseWriterObservesOutputTokensWithoutRewriting(t *testing.T) {
	tests := []struct {
		name   string
		stream bool
		body   string
		want   *int
	}{
		{name: "json_chat", body: `{"id":"a","usage":{"prompt_tokens":4,"completion_tokens":6}}`, want: ptr(6)},
		{name: "json_responses", body: `{"response":{"usage":{"input_tokens":4,"output_tokens":5}}}`, want: ptr(5)},
		{name: "json_no_usage", body: `{"id":"a"}`},
		{name: "json_zero", body: `{"usage":{"completion_tokens":0}}`, want: ptr(0)},
		{name: "json_malformed_count", body: `{"usage":{"completion_tokens":"abc"}}`},
		{
			name:   "sse_final_frame_wins",
			stream: true,
			body: "data: {\"usage\":{\"completion_tokens\":1}}\n\n" +
				"data: {\"usage\":{\"completion_tokens\":12}}\n\n" +
				"data: [DONE]\n\n",
			want: ptr(12),
		},
		{name: "sse_no_usage", stream: true, body: "data: {\"id\":\"a\"}\n\ndata: [DONE]\n\n"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rec := httptest.NewRecorder()
			reqCtx := &pipeline.RequestContext{ResponseWriter: rec, Stream: tc.stream}

			writer, finalize := parityResponseWriter(reqCtx, nil, false, nil)
			writer.Header().Set("Content-Length", "99")
			writer.WriteHeader(http.StatusOK)
			_, err := writer.Write([]byte(tc.body))
			require.NoError(t, err)
			require.NoError(t, finalize())

			if tc.want == nil {
				require.Nil(t, reqCtx.OutputTokens)
			} else {
				require.NotNil(t, reqCtx.OutputTokens)
				require.Equal(t, *tc.want, *reqCtx.OutputTokens)
			}
			require.Equal(t, tc.body, rec.Body.String(), "observing usage must not change the response bytes")
			require.Equal(t, "99", rec.Header().Get("Content-Length"), "a passthrough writer keeps Content-Length")
			require.Equal(t, http.StatusOK, rec.Code)
		})
	}
}

// The vLLM gRPC Loopback path reports the count from finish_info while
// building the HTTP usage block.
func TestBuildHTTPGenerateResponseRecordsOutputTokens(t *testing.T) {
	reqCtx := &pipeline.RequestContext{}
	genResp := &vllmpb.GenerateResponse{
		PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 4},
		Outputs: &vllmpb.SequenceOutput{
			NumTokens: 1,
			FinishInfo: &vllmpb.FinishInfo{
				FinishReason:    vllmpb.FinishInfo_STOP,
				NumOutputTokens: 11,
			},
		},
	}

	_ = buildHTTPGenerateResponse(reqCtx, &pipeline.HTTPGenerateReply{}, genResp)

	require.NotNil(t, reqCtx.OutputTokens)
	require.Equal(t, 11, *reqCtx.OutputTokens, "finish_info supersedes the running frame count")
}

func ptr(n int) *int { return &n }
