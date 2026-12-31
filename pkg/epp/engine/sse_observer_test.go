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
	"net/http"
	"net/http/httptest"
	"strconv"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/usage"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/anthropic"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/sglanghttp"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllmhttp"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

type countingResponseParser struct {
	fwkrh.Parser
	parseResponseCalls atomic.Int64
}

func (p *countingResponseParser) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "counting-custom-parser", Name: "counting"}
}

func (p *countingResponseParser) ParseResponse(ctx context.Context, responseBytes []byte, headers map[string]string, endOfStream bool) (*fwkrh.ParsedResponse, error) {
	p.parseResponseCalls.Add(1)
	return p.Parser.ParseResponse(ctx, responseBytes, headers, endOfStream)
}

type responseRecordingDirector struct {
	noopDirector
	endOfStreamOK     bool
	finalUsage        int
	finalEvents       int
	finalErrCode      int
	finalCause        fwkrh.TerminationCause
	finalFinishReason string
	finalHasToolCalls bool
}

func (d *responseRecordingDirector) HandleResponseBody(_ context.Context, reqCtx *requestcontrol.RequestContext, endOfStream bool) *requestcontrol.RequestContext {
	if endOfStream {
		d.endOfStreamOK = true
		d.finalUsage = reqCtx.Usage.PromptTokens
		d.finalEvents = reqCtx.StreamedEvents
		d.finalErrCode = reqCtx.ResponseStreamErrorStatus
		d.finalCause = reqCtx.TerminationCause
		if reqCtx.ResponseSignals != nil {
			d.finalFinishReason = reqCtx.ResponseSignals.FinishReason
			d.finalHasToolCalls = reqCtx.ResponseSignals.HasToolCalls
		}
	}
	return reqCtx
}

func newTestSSEParserRegistry(t *testing.T, parser fwkrh.Parser) *parsing.ParserRegistry {
	t.Helper()
	return parsing.NewParserRegistry([]fwkrh.Parser{parser}, logr.Discard())
}

func TestSession_SSEResponseObserver_Parity(t *testing.T) {
	rewrittenCached := 77
	cases := []struct {
		name             string
		path             string
		parser           fwkrh.Parser
		writerOpts       usage.Options
		chunks           []string
		wantFinishReason string
		wantHasToolCalls bool
	}{
		{
			name:   "openai_chat_completions",
			path:   "/v1/chat/completions",
			parser: openai.NewOpenAIParser(),
			chunks: []string{
				"data: {\"id\":\"1\",\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\n",
				"data: {\"id\":\"1\",\"choices\":[{\"delta\":{\"content\":\" there\"}}]}\n\n",
				"data: {\"id\":\"1\",\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":25,\"total_tokens\":125,\"prompt_tokens_details\":{\"cached_tokens\":60}}}\n\n",
				"data: [DONE]\n\n",
			},
		},
		{
			name:   "openai_chat_completions_tool_calls",
			path:   "/v1/chat/completions",
			parser: openai.NewOpenAIParser(),
			chunks: []string{
				"data: {\"id\":\"1\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\"}]},\"finish_reason\":null}]}\n\n",
				"data: {\"id\":\"1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
				"data: {\"id\":\"1\",\"choices\":[],\"usage\":{\"prompt_tokens\":40,\"completion_tokens\":10,\"total_tokens\":50,\"prompt_tokens_details\":{\"cached_tokens\":20}}}\n\n",
				"data: [DONE]\n\n",
			},
			wantFinishReason: reqcommon.FinishReasonToolCalls,
			wantHasToolCalls: true,
		},
		{
			name:       "openai_chat_completions_cached_token_rewrite_with_finish_reason",
			path:       "/v1/chat/completions",
			parser:     openai.NewOpenAIParser(),
			writerOpts: usage.Options{CachedTokens: &rewrittenCached},
			chunks: []string{
				"data: {\"id\":\"1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":10,\"total_tokens\":110,\"prompt_tokens_details\":{\"cached_tokens\":30}}}\n\n",
				"data: [DONE]\n\n",
			},
			wantFinishReason: reqcommon.FinishReasonStop,
			wantHasToolCalls: false,
		},
		{
			name:   "openai_explicit_zero_cached_tokens",
			path:   "/v1/chat/completions",
			parser: openai.NewOpenAIParser(),
			chunks: []string{
				"data: {\"id\":\"1\",\"choices\":[],\"usage\":{\"prompt_tokens\":50,\"completion_tokens\":10,\"total_tokens\":60,\"prompt_tokens_details\":{\"cached_tokens\":0}}}\n\n",
				"data: [DONE]\n\n",
			},
		},
		{
			name:   "openai_responses",
			path:   "/v1/responses",
			parser: openai.NewOpenAIParser(),
			chunks: []string{
				"data: {\"type\":\"response.in_progress\",\"response\":{\"usage\":{\"input_tokens\":5}}}\n\n",
				"data: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n",
				"data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":80,\"output_tokens\":15,\"total_tokens\":95,\"input_tokens_details\":{\"cached_tokens\":30}}}}\n\n",
			},
		},
		{
			name:   "openai_responses_function_call",
			path:   "/v1/responses",
			parser: openai.NewOpenAIParser(),
			chunks: []string{
				"data: {\"type\":\"response.output_item.added\",\"item\":{\"type\":\"function_call\",\"name\":\"search\"}}\n\n",
				"data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[{\"type\":\"function_call\"}],\"usage\":{\"input_tokens\":80,\"output_tokens\":15,\"total_tokens\":95,\"input_tokens_details\":{\"cached_tokens\":30}}}}\n\n",
			},
			wantFinishReason: reqcommon.FinishReasonToolCalls,
			wantHasToolCalls: true,
		},
		{
			name:   "messages_api",
			path:   "/v1/messages",
			parser: anthropic.NewAnthropicParser(),
			chunks: []string{
				"data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":12,\"cache_read_input_tokens\":40,\"cache_creation_input_tokens\":8,\"output_tokens\":1}}}\n\n",
				"data: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"ok\"}}\n\n",
				"data: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":19}}\n\n",
			},
		},
		{
			name:   "messages_api_tool_use",
			path:   "/v1/messages",
			parser: anthropic.NewAnthropicParser(),
			chunks: []string{
				"data: {\"type\":\"message_start\",\"message\":{\"stop_reason\":null,\"usage\":{\"input_tokens\":12,\"cache_read_input_tokens\":40,\"cache_creation_input_tokens\":8,\"output_tokens\":1}}}\n\n",
				"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tu_1\",\"name\":\"read\"}}\n\n",
				"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":19}}\n\n",
			},
			wantFinishReason: reqcommon.StopReasonToolUse,
			wantHasToolCalls: true,
		},
		{
			name:   "vllm_generate",
			path:   reqcommon.PathVLLMGenerate,
			parser: vllmhttp.NewVllmHTTPParser(),
			chunks: []string{
				"data: {\"text\":\"hi\"}\n\n",
				"data: {\"usage\":{\"prompt_tokens\":33,\"completion_tokens\":7,\"total_tokens\":40}}\n\n",
				"data: [DONE]\n\n",
			},
		},
		{
			name:   "mid_stream_error_with_eof",
			path:   "/v1/chat/completions",
			parser: openai.NewOpenAIParser(),
			chunks: []string{
				"data: {\"id\":\"1\",\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n",
				"data: {\"error\":{\"code\":503,\"message\":\"overloaded\"}}\n\n",
				"data: [DONE]\n\n",
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			run := func(withObserver bool) (*Session, *responseRecordingDirector, ResponseHeaderAction) {
				dir := &responseRecordingDirector{}
				reg := newTestSSEParserRegistry(t, tc.parser)
				ctx := t.Context()
				var obs *usage.SSEResponseObserver
				var rec *httptest.ResponseRecorder
				var rw http.ResponseWriter
				var finalize func() error
				if withObserver {
					obs = usage.NewSSEResponseObserver()
					ctx = usage.WithSSEResponseObserver(ctx, obs)
					rec = httptest.NewRecorder()
					opts := tc.writerOpts
					opts.SSEObserver = obs
					rw, finalize = usage.NewResponseWriter(rec, opts, true)
				}

				sess := NewSession(ctx, SessionDeps{
					Director:       dir,
					ParserRegistry: reg,
				})
				_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
					Method:        http.MethodPost,
					Path:          tc.path,
					Headers:       map[string]string{":method": http.MethodPost, ":path": tc.path, "content-type": "application/json"},
					HasBody:       true,
					TrustedCaller: true,
				})
				require.NoError(t, err)

				action := sess.OnResponseHeaders(ctx, ResponseHeadersInput{
					StatusCode: http.StatusOK,
					Headers: map[string]string{
						":status":      "200",
						"content-type": "text/event-stream",
					},
				})
				for _, ch := range tc.chunks {
					out, _ := sess.OnResponseBodyChunk(ctx, []byte(ch), false)
					if withObserver {
						_, writeErr := rw.Write(out)
						require.NoError(t, writeErr)
					}
				}
				if withObserver {
					eofAt := time.Now().Add(-5 * time.Millisecond)
					sess.OnResponseBodyCompleteAt(ctx, eofAt)
					require.Equal(t, eofAt, sess.ResponseCompleteTimestamp)
					require.NoError(t, finalize())
				} else {
					sess.OnResponseBodyChunk(ctx, nil, true)
				}
				sess.Close(ctx)
				return sess, dir, action
			}

			base, baseDir, baseAction := run(false)
			dedup, dedupDir, dedupAction := run(true)

			require.False(t, baseAction.FinishOnClose)
			require.True(t, dedupAction.FinishOnClose)
			require.Equal(t, base.Usage, dedup.Usage)
			require.Equal(t, base.StreamedEvents, dedup.StreamedEvents)
			require.Equal(t, base.ResponseStreamErrorStatus, dedup.ResponseStreamErrorStatus)
			require.Equal(t, base.responseStatusCode, dedup.responseStatusCode)
			require.Equal(t, base.ResponseSize, dedup.ResponseSize)
			require.Equal(t, base.ResponseSignals, dedup.ResponseSignals)
			require.False(t, dedup.FirstTokenTimestamp.IsZero())
			require.True(t, dedupDir.endOfStreamOK)
			require.Equal(t, baseDir.finalUsage, dedupDir.finalUsage)
			require.Equal(t, baseDir.finalEvents, dedupDir.finalEvents)
			require.Equal(t, baseDir.finalErrCode, dedupDir.finalErrCode)
			require.Equal(t, tc.wantFinishReason, dedupDir.finalFinishReason)
			require.Equal(t, tc.wantHasToolCalls, dedupDir.finalHasToolCalls)
		})
	}
}

func TestSession_SSEResponseObserver_EarlyCloseSyncsError(t *testing.T) {
	obs := usage.NewSSEResponseObserver()
	ctx := usage.WithSSEResponseObserver(t.Context(), obs)
	dir := &responseRecordingDirector{}

	sess := NewSession(ctx, SessionDeps{
		Director:       dir,
		ParserRegistry: newTestSSEParserRegistry(t, openai.NewOpenAIParser()),
	})
	_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
		Method:        http.MethodPost,
		Path:          "/v1/chat/completions",
		Headers:       map[string]string{":method": http.MethodPost, ":path": "/v1/chat/completions", "content-type": "application/json"},
		HasBody:       true,
		TrustedCaller: true,
	})
	require.NoError(t, err)
	sess.TargetPod = &fwkdl.EndpointMetadata{}

	action := sess.OnResponseHeaders(ctx, ResponseHeadersInput{
		StatusCode: http.StatusOK,
		Headers:    map[string]string{":status": "200", "content-type": "text/event-stream"},
	})
	require.True(t, action.FinishOnClose)

	// Simulate force-stream receiving a mid-stream error frame and closing before EOF.
	sess.OnResponseBodyChunk(ctx, []byte("data: {\"error\":{\"code\":503,\"message\":\"overloaded\"}}\n\n"), false)
	obs.RecordDataEvent()
	obs.RecordStreamError(503)

	sess.Close(ctx)
	require.Equal(t, 1, sess.StreamedEvents)
	require.Equal(t, 503, sess.ResponseStreamErrorStatus)
	require.NotEmpty(t, sess.responseStatusCode)
	require.True(t, dir.endOfStreamOK)
	require.Equal(t, 503, dir.finalErrCode)
	require.Equal(t, fwkrh.TerminationCauseError, dir.finalCause)
}

func TestSession_SSEResponseObserver_Guards(t *testing.T) {
	t.Run("custom_parser_falls_back_to_epp_parsing", func(t *testing.T) {
		custom := &countingResponseParser{Parser: openai.NewOpenAIParser()}
		obs := usage.NewSSEResponseObserver()
		ctx := usage.WithSSEResponseObserver(t.Context(), obs)
		sess := NewSession(ctx, SessionDeps{
			Director:       &noopDirector{},
			ParserRegistry: newTestSSEParserRegistry(t, custom),
		})
		_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
			Method:        http.MethodPost,
			Path:          "/v1/chat/completions",
			Headers:       map[string]string{":method": http.MethodPost, ":path": "/v1/chat/completions"},
			HasBody:       true,
			TrustedCaller: true,
		})
		require.NoError(t, err)
		action := sess.OnResponseHeaders(ctx, ResponseHeadersInput{
			StatusCode: http.StatusOK,
			Headers:    map[string]string{":status": "200", "content-type": "text/event-stream"},
		})
		require.False(t, action.FinishOnClose)
		sess.OnResponseBodyChunk(ctx, []byte("data: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":2,\"total_tokens\":9}}\n\n"), false)
		sess.OnResponseBodyChunk(ctx, nil, true)
		require.Greater(t, custom.parseResponseCalls.Load(), int64(0))
		require.Equal(t, 7, sess.Usage.PromptTokens)
	})

	guardCases := []struct {
		name         string
		parser       fwkrh.Parser // the OpenAI parser when nil
		path         string       // /v1/chat/completions when empty
		noObserver   bool
		untrusted    bool
		toolCalling  bool
		modelRewrite bool
		streamUsage  bool
		batchPrefill bool
		status       int    // 200 when 0
		pseudoOnly   bool   // the status is only in the :status header
		contentType  string // text/event-stream when empty
		wantOptIn    bool
	}{
		{name: "untrusted_caller", untrusted: true},
		{name: "tool_calling_telemetry_enabled", toolCalling: true},
		{name: "model_name_rewrite_active", modelRewrite: true},
		{name: "stream_usage_requested", streamUsage: true},
		{name: "non_2xx_status", status: http.StatusInternalServerError},
		{name: "non_sse_response", contentType: "application/json"},
		{name: "batch_prefill_observer_set", batchPrefill: true},
		{name: "sglanghttp_parser", parser: sglanghttp.NewSGLangHTTPParser(), path: "/generate"},
		{name: "no_observer_in_context", noObserver: true},
		{name: "redirect_status_from_pseudo_header", status: http.StatusFound, pseudoOnly: true},
		{name: "ok_status_from_pseudo_header_opts_in", pseudoOnly: true, wantOptIn: true},
		{name: "valid_trusted_openai_stream_opts_in", wantOptIn: true},
	}

	for _, tc := range guardCases {
		t.Run(tc.name, func(t *testing.T) {
			parser, path, status, contentType := tc.parser, tc.path, tc.status, tc.contentType
			if parser == nil {
				parser = openai.NewOpenAIParser()
			}
			if path == "" {
				path = "/v1/chat/completions"
			}
			if status == 0 {
				status = http.StatusOK
			}
			if contentType == "" {
				contentType = "text/event-stream"
			}
			ctx := t.Context()
			if !tc.noObserver {
				ctx = usage.WithSSEResponseObserver(ctx, usage.NewSSEResponseObserver())
			}
			s := NewSession(ctx, SessionDeps{
				Director:                    &noopDirector{},
				ParserRegistry:              newTestSSEParserRegistry(t, parser),
				ToolCallingTelemetryEnabled: tc.toolCalling,
			})
			defer s.Close(ctx)
			_, err := s.OnRequestHeaders(ctx, RequestHeadersInput{Method: http.MethodPost, Path: path, HasBody: true, TrustedCaller: !tc.untrusted})
			require.NoError(t, err)
			if tc.modelRewrite {
				s.IncomingModelName = "alias-model"
				s.TargetModelName = "real-model"
			}
			s.StreamUsageRequested = tc.streamUsage
			if tc.batchPrefill {
				s.ObserveBatchPrefill = func([]byte) bool { return false }
			}
			in := ResponseHeadersInput{
				StatusCode: status,
				Headers:    map[string]string{":status": strconv.Itoa(status), "content-type": contentType},
			}
			if tc.pseudoOnly {
				in.StatusCode = 0
			}

			action := s.OnResponseHeaders(ctx, in)
			require.Equal(t, tc.wantOptIn, action.FinishOnClose)
			require.Equal(t, tc.wantOptIn, s.sseObserver != nil)
		})
	}

	t.Run("second_response_headers_clear_observer", func(t *testing.T) {
		ctx := usage.WithSSEResponseObserver(t.Context(), usage.NewSSEResponseObserver())
		s := NewSession(ctx, SessionDeps{Director: &noopDirector{}, ParserRegistry: newTestSSEParserRegistry(t, openai.NewOpenAIParser())})
		defer s.Close(ctx)
		_, err := s.OnRequestHeaders(ctx, RequestHeadersInput{Method: http.MethodPost, Path: "/v1/chat/completions", HasBody: true, TrustedCaller: true})
		require.NoError(t, err)
		action := s.OnResponseHeaders(ctx, ResponseHeadersInput{StatusCode: http.StatusOK, Headers: map[string]string{":status": "200", "content-type": "text/event-stream"}})
		require.True(t, action.FinishOnClose)
		action = s.OnResponseHeaders(ctx, ResponseHeadersInput{StatusCode: http.StatusOK, Headers: map[string]string{":status": "200", "content-type": "application/json"}})
		require.False(t, action.FinishOnClose)
		require.Nil(t, s.sseObserver)
	})
}

// TestSession_SSEResponseObserver_SkipsResponseParser feeds the session bytes
// that disagree with the observer: with the observer in use, the session
// reports only what the observer recorded.
func TestSession_SSEResponseObserver_SkipsResponseParser(t *testing.T) {
	obs := usage.NewSSEResponseObserver()
	ctx := usage.WithSSEResponseObserver(t.Context(), obs)
	dir := &responseRecordingDirector{}
	sess := NewSession(ctx, SessionDeps{
		Director:       dir,
		ParserRegistry: newTestSSEParserRegistry(t, openai.NewOpenAIParser()),
	})
	_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
		Method:        http.MethodPost,
		Path:          "/v1/chat/completions",
		Headers:       map[string]string{":method": http.MethodPost, ":path": "/v1/chat/completions", "content-type": "application/json"},
		HasBody:       true,
		TrustedCaller: true,
	})
	require.NoError(t, err)
	action := sess.OnResponseHeaders(ctx, ResponseHeadersInput{
		StatusCode: http.StatusOK,
		Headers:    map[string]string{":status": "200", "content-type": "text/event-stream"},
	})
	require.True(t, action.FinishOnClose)

	for _, ch := range []string{
		"data: {\"id\":\"1\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n",
		"data: {\"id\":\"1\",\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":2,\"total_tokens\":9}}\n\n",
		"data: {\"error\":{\"code\":503,\"message\":\"overloaded\"}}\n\n",
		"data: [DONE]\n\n",
	} {
		sess.OnResponseBodyChunk(ctx, []byte(ch), false)
	}
	obs.RecordDataEvent()
	sess.OnResponseBodyCompleteAt(ctx, time.Now())
	sess.Close(ctx)

	require.Equal(t, 1, sess.StreamedEvents)
	require.Zero(t, sess.Usage.PromptTokens)
	require.Zero(t, sess.ResponseStreamErrorStatus)
	require.Empty(t, sess.responseStatusCode)
	require.True(t, dir.endOfStreamOK)
	require.Equal(t, 1, dir.finalEvents)
}

// The keepalives a stream opens with are not its first byte when the caller
// scans the response.
func TestSession_SSEResponseObserver_SkipsOpeningComments(t *testing.T) {
	ctx := usage.WithSSEResponseObserver(t.Context(), usage.NewSSEResponseObserver())
	dir := &recordingSessionDirector{}
	sess := NewSession(ctx, SessionDeps{
		Director:       dir,
		ParserRegistry: newTestSSEParserRegistry(t, openai.NewOpenAIParser()),
	})
	defer sess.Close(ctx)
	_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{Method: http.MethodPost, Path: "/v1/chat/completions", HasBody: true, TrustedCaller: true})
	require.NoError(t, err)
	action := sess.OnResponseHeaders(ctx, ResponseHeadersInput{StatusCode: http.StatusOK, Headers: map[string]string{":status": "200", "content-type": "text/event-stream"}})
	require.True(t, action.FinishOnClose)

	sess.OnResponseBodyChunk(ctx, []byte(": keepalive\n\n"), false)
	require.Empty(t, dir.bodyCalls)
	require.True(t, sess.FirstTokenTimestamp.IsZero())

	sess.OnResponseBodyChunk(ctx, []byte("data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n"), false)
	require.Equal(t, []bool{false}, dir.bodyCalls)
	require.False(t, sess.FirstTokenTimestamp.IsZero())
}

func TestSession_SSEResponseObserver_CachedTokensChunkAllocs(t *testing.T) {
	obs := usage.NewSSEResponseObserver()
	ctx := usage.WithSSEResponseObserver(t.Context(), obs)
	sess := NewSession(ctx, SessionDeps{
		Director:       &noopDirector{},
		ParserRegistry: newTestSSEParserRegistry(t, openai.NewOpenAIParser()),
	})
	defer sess.Close(ctx)
	_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{Method: http.MethodPost, Path: "/v1/chat/completions", HasBody: true, TrustedCaller: true})
	require.NoError(t, err)
	action := sess.OnResponseHeaders(ctx, ResponseHeadersInput{StatusCode: http.StatusOK, Headers: map[string]string{":status": "200", "content-type": "text/event-stream"}})
	require.True(t, action.FinishOnClose)

	// A usage block with a cache count on every chunk, as continuous usage
	// stats and Messages API streams report it.
	obs.RecordUsageBlock(map[string]any{
		"prompt_tokens":         float64(10),
		"completion_tokens":     float64(1),
		"prompt_tokens_details": map[string]any{"cached_tokens": float64(4)},
	}, "", "")
	chunk := []byte("data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n")
	sess.OnResponseBodyChunk(ctx, chunk, false)
	require.NotNil(t, sess.Usage.PromptTokenDetails)

	allocs := testing.AllocsPerRun(100, func() {
		sess.OnResponseBodyChunk(ctx, chunk, false)
	})
	require.Zero(t, allocs, "a later chunk with an unchanged cache count must not allocate")
	require.Equal(t, 4, sess.Usage.PromptTokenDetails.CachedTokens)
}
