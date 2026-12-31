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
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/usage"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

func TestDecodeStep_SSEObserver(t *testing.T) {
	t.Run("in_process_prompt_token_parity_attaches_and_populates_observer", func(t *testing.T) {
		stream := strings.Join([]string{
			`data: {"id":"1","choices":[{"delta":{"content":"hello"}}]}`,
			``,
			`data: {"id":"1","choices":[],"usage":{"prompt_tokens":3,"completion_tokens":5,"total_tokens":8,"prompt_tokens_details":{"cached_tokens":2}}}`,
			``,
			`data: [DONE]`,
			``,
		}, "\n")

		var gotObs *usage.SSEResponseObserver
		gwClient := gateway.NewWithRoundTripper(roundTripperFunc(func(r *http.Request) (*http.Response, error) {
			gotObs = usage.SSEResponseObserverFromContext(r.Context())
			return sseHTTPResponse(stream), nil
		}), "http://epp.local")

		step, err := NewDecodeStep(gwClient, map[string]any{ParamPromptTokenParity: promptTokenParityWarn})
		require.NoError(t, err)

		rec := httptest.NewRecorder()
		reqCtx := &pipeline.RequestContext{
			OriginalPath:    testChatCompletionsPath,
			Model:           "llama-3",
			Stream:          true,
			TokenIDs:        []uint32{1, 2, 3},
			Body:            map[string]any{"model": "llama-3", "stream": true, "messages": []any{}},
			OriginalHeaders: http.Header{},
			ResponseWriter:  rec,
		}

		require.NoError(t, step.Execute(t.Context(), reqCtx))
		require.NotNil(t, gotObs)
		snap := gotObs.Snapshot()
		require.Equal(t, 2, snap.StreamedEvents)
		require.Equal(t, 0, snap.StreamErrorStatus)
		require.True(t, snap.HasUsage)
		require.Equal(t, usage.Tokens{
			PromptTokens:     3,
			CompletionTokens: 5,
			TotalTokens:      8,
			CachedTokens:     2,
			HasCachedTokens:  true,
		}, snap.Usage)
	})

	t.Run("in_process_cached_token_rewrite_records_pre_rewrite_usage", func(t *testing.T) {
		stream := strings.Join([]string{
			`data: {"id":"1","choices":[{"delta":{"content":"hi"}}]}`,
			``,
			`data: {"id":"1","choices":[],"usage":{"prompt_tokens":50,"completion_tokens":4,"total_tokens":54,"prompt_tokens_details":{"cached_tokens":10}}}`,
			``,
			`data: [DONE]`,
			``,
		}, "\n")

		var gotObs *usage.SSEResponseObserver
		gwClient := gateway.NewWithRoundTripper(roundTripperFunc(func(r *http.Request) (*http.Response, error) {
			gotObs = usage.SSEResponseObserverFromContext(r.Context())
			return sseHTTPResponse(stream), nil
		}), "http://epp.local")

		step, err := NewDecodeStep(gwClient, map[string]any{ParamPromptTokenParity: promptTokenParityOff})
		require.NoError(t, err)

		prefillCached := 42
		rec := httptest.NewRecorder()
		reqCtx := &pipeline.RequestContext{
			OriginalPath:        testChatCompletionsPath,
			Model:               "llama-3",
			Stream:              true,
			PrefillCachedTokens: &prefillCached,
			Body:                map[string]any{"model": "llama-3", "stream": true, "messages": []any{}},
			OriginalHeaders:     http.Header{},
			ResponseWriter:      rec,
		}

		require.NoError(t, step.Execute(t.Context(), reqCtx))
		require.NotNil(t, gotObs)
		require.Contains(t, rec.Body.String(), `"cached_tokens":42`)

		snap := gotObs.Snapshot()
		require.True(t, snap.HasUsage)
		require.True(t, snap.Usage.HasCachedTokens)
		require.Equal(t, 10, snap.Usage.CachedTokens)
	})

	t.Run("in_process_normal_streaming_decode_attaches_no_observer", func(t *testing.T) {
		var gotObs *usage.SSEResponseObserver
		gwClient := gateway.NewWithRoundTripper(roundTripperFunc(func(r *http.Request) (*http.Response, error) {
			gotObs = usage.SSEResponseObserverFromContext(r.Context())
			return sseHTTPResponse("data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n"), nil
		}), "http://epp.local")

		step, err := NewDecodeStep(gwClient, map[string]any{ParamPromptTokenParity: promptTokenParityOff})
		require.NoError(t, err)

		rec := httptest.NewRecorder()
		reqCtx := &pipeline.RequestContext{
			OriginalPath:    testChatCompletionsPath,
			Model:           "llama-3",
			Stream:          true,
			Body:            map[string]any{"model": "llama-3", "stream": true, "messages": []any{}},
			OriginalHeaders: http.Header{},
			ResponseWriter:  rec,
		}

		require.NoError(t, step.Execute(t.Context(), reqCtx))
		require.Nil(t, gotObs)
	})

	t.Run("remote_gateway_attaches_no_observer", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":2,\"completion_tokens\":1,\"total_tokens\":3}}\n\ndata: [DONE]\n\n")
		}))
		defer srv.Close()

		// Transport.Proxy sees each outbound request, so it reports whether
		// the request context carries an observer.
		var calls int
		var gotObs *usage.SSEResponseObserver
		transport := &http.Transport{Proxy: func(r *http.Request) (*url.URL, error) {
			calls++
			gotObs = usage.SSEResponseObserverFromContext(r.Context())
			return nil, nil //nolint:nilnil // a nil URL means no proxy
		}}
		defer transport.CloseIdleConnections()
		gwClient := gateway.NewWithTransport(transport, srv.URL)
		require.False(t, gwClient.IsInProcess())
		step, err := NewDecodeStep(gwClient, map[string]any{ParamPromptTokenParity: promptTokenParityWarn})
		require.NoError(t, err)

		rec := httptest.NewRecorder()
		reqCtx := &pipeline.RequestContext{
			OriginalPath:    testChatCompletionsPath,
			Model:           "llama-3",
			Stream:          true,
			TokenIDs:        []uint32{1, 2},
			Body:            map[string]any{"model": "llama-3", "stream": true, "messages": []any{}},
			OriginalHeaders: http.Header{},
			ResponseWriter:  rec,
		}
		require.NoError(t, step.Execute(t.Context(), reqCtx))
		require.Equal(t, 1, calls)
		require.Nil(t, gotObs)
	})
}

func TestConditionalDecodeStep_SSEObserver(t *testing.T) {
	stream := strings.Join([]string{
		`data: {"id":"1","choices":[{"delta":{"content":"hit"}}]}`,
		``,
		`data: {"id":"1","choices":[],"usage":{"prompt_tokens":4,"completion_tokens":2,"total_tokens":6}}`,
		``,
		`data: [DONE]`,
		``,
	}, "\n")

	var gotObs *usage.SSEResponseObserver
	gwClient := gateway.NewWithRoundTripper(roundTripperFunc(func(r *http.Request) (*http.Response, error) {
		gotObs = usage.SSEResponseObserverFromContext(r.Context())
		return sseHTTPResponse(stream), nil
	}), "http://epp.local")

	step, err := NewConditionalDecodeStep(gwClient, map[string]any{ParamPromptTokenParity: promptTokenParityWarn})
	require.NoError(t, err)

	rec := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		OriginalPath:    testChatCompletionsPath,
		Model:           "llama-3",
		Stream:          true,
		TokenIDs:        []uint32{1, 2, 3, 4},
		Body:            map[string]any{"model": "llama-3", "stream": true, "messages": []any{}},
		OriginalHeaders: http.Header{},
		ResponseWriter:  rec,
	}

	err = step.Execute(t.Context(), reqCtx)
	require.ErrorIs(t, err, pipeline.ErrPipelineDone)
	require.NotNil(t, gotObs)
	snap := gotObs.Snapshot()
	require.Equal(t, 2, snap.StreamedEvents)
	require.True(t, snap.HasUsage)
	require.Equal(t, 4, snap.Usage.PromptTokens)
	require.Equal(t, 2, snap.Usage.CompletionTokens)
}

func TestForceStream_SSEObserver(t *testing.T) {
	t.Run("success_populates_usage_and_events", func(t *testing.T) {
		stream := strings.Join([]string{
			`data: {"id":"chat-1","object":"chat.completion.chunk","created":1,"model":"llama-3","choices":[{"index":0,"delta":{"role":"assistant","content":"hi"}}]}`,
			``,
			`data: {"id":"chat-1","object":"chat.completion.chunk","created":1,"model":"llama-3","choices":[{"index":0,"delta":{"content":"!"},"finish_reason":"stop"}]}`,
			``,
			`data: {"id":"chat-1","object":"chat.completion.chunk","created":1,"model":"llama-3","choices":[],"usage":{"prompt_tokens":12,"completion_tokens":3,"total_tokens":15,"prompt_tokens_details":{"cached_tokens":4}}}`,
			``,
			`data: [DONE]`,
			``,
		}, "\n")

		var gotObs *usage.SSEResponseObserver
		gwClient := gateway.NewWithRoundTripper(roundTripperFunc(func(r *http.Request) (*http.Response, error) {
			gotObs = usage.SSEResponseObserverFromContext(r.Context())
			return sseHTTPResponse(stream), nil
		}), "http://epp.local")

		step, err := NewDecodeStep(gwClient, map[string]any{ParamPromptTokenParity: promptTokenParityOff})
		require.NoError(t, err)
		require.NoError(t, EnableForceStream([]pipeline.Step{step}, "1MiB", "256KiB", string(forceStreamDeliveryBuffered)))

		rec := httptest.NewRecorder()
		reqCtx := &pipeline.RequestContext{
			OriginalPath:    testChatCompletionsPath,
			Model:           "llama-3",
			Stream:          false,
			Body:            map[string]any{"model": "llama-3", "stream": false, "messages": []any{map[string]any{"role": "user", "content": "hi"}}},
			OriginalHeaders: http.Header{},
			ResponseWriter:  rec,
		}

		require.NoError(t, step.Execute(t.Context(), reqCtx))
		require.NotNil(t, gotObs)
		require.False(t, gotObs.Aborted())
		snap := gotObs.Snapshot()
		require.Equal(t, 3, snap.StreamedEvents)
		require.Equal(t, 0, snap.StreamErrorStatus)
		require.True(t, snap.HasUsage)
		require.Equal(t, usage.Tokens{
			PromptTokens:     12,
			CompletionTokens: 3,
			TotalTokens:      15,
			CachedTokens:     4,
			HasCachedTokens:  true,
		}, snap.Usage)
		require.Equal(t, reqcommon.FinishReasonStop, snap.FinishReason)
		require.False(t, snap.HasToolCalls)
	})

	t.Run("responses_terminal_event_populates_usage", func(t *testing.T) {
		stream := strings.Join([]string{
			`data: {"type":"response.created","response":{"id":"resp-1","model":"m","status":"in_progress"}}`,
			``,
			`data: {"type":"response.output_text.delta","delta":"hi"}`,
			``,
			`data: {"type":"response.completed","response":{"id":"resp-1","object":"response","model":"m","status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"hi"}]}],"usage":{"input_tokens":12,"input_tokens_details":{"cached_tokens":4},"output_tokens":3,"total_tokens":15}}}`,
			``,
		}, "\n")

		var gotObs *usage.SSEResponseObserver
		gwClient := gateway.NewWithRoundTripper(roundTripperFunc(func(r *http.Request) (*http.Response, error) {
			gotObs = usage.SSEResponseObserverFromContext(r.Context())
			return sseHTTPResponse(stream), nil
		}), "http://epp.local")

		step, err := NewDecodeStep(gwClient, map[string]any{ParamPromptTokenParity: promptTokenParityOff})
		require.NoError(t, err)
		require.NoError(t, EnableForceStream([]pipeline.Step{step}, "1MiB", "256KiB", string(forceStreamDeliveryBuffered)))

		rec := httptest.NewRecorder()
		reqCtx := &pipeline.RequestContext{
			OriginalPath:    reqcommon.PathResponses,
			Model:           "m",
			Stream:          false,
			Body:            map[string]any{"model": "m", "stream": false, "input": "hi"},
			OriginalHeaders: http.Header{},
			ResponseWriter:  rec,
		}

		require.NoError(t, step.Execute(t.Context(), reqCtx))
		require.NotNil(t, gotObs)
		require.False(t, gotObs.Aborted())
		snap := gotObs.Snapshot()
		require.Equal(t, 3, snap.StreamedEvents)
		require.Equal(t, 0, snap.StreamErrorStatus)
		require.True(t, snap.HasUsage)
		require.Equal(t, usage.Tokens{
			PromptTokens:     12,
			CompletionTokens: 3,
			TotalTokens:      15,
			CachedTokens:     4,
			HasCachedTokens:  true,
		}, snap.Usage)
		require.Equal(t, reqcommon.FinishReasonStop, snap.FinishReason)
		require.False(t, snap.HasToolCalls)
	})

	t.Run("responses_terminal_event_records_function_call_signals", func(t *testing.T) {
		stream := strings.Join([]string{
			`data: {"type":"response.output_item.added","item":{"type":"function_call","name":"lookup"}}`,
			``,
			`data: {"type":"response.completed","response":{"id":"resp-2","object":"response","model":"m","status":"completed","output":[{"type":"function_call","name":"lookup"}],"usage":{"input_tokens":12,"output_tokens":3,"total_tokens":15}}}`,
			``,
		}, "\n")

		var gotObs *usage.SSEResponseObserver
		gwClient := gateway.NewWithRoundTripper(roundTripperFunc(func(r *http.Request) (*http.Response, error) {
			gotObs = usage.SSEResponseObserverFromContext(r.Context())
			return sseHTTPResponse(stream), nil
		}), "http://epp.local")

		step, err := NewDecodeStep(gwClient, map[string]any{ParamPromptTokenParity: promptTokenParityOff})
		require.NoError(t, err)
		require.NoError(t, EnableForceStream([]pipeline.Step{step}, "1MiB", "256KiB", string(forceStreamDeliveryBuffered)))

		rec := httptest.NewRecorder()
		reqCtx := &pipeline.RequestContext{
			OriginalPath:    reqcommon.PathResponses,
			Model:           "m",
			Stream:          false,
			Body:            map[string]any{"model": "m", "stream": false, "input": "hi"},
			OriginalHeaders: http.Header{},
			ResponseWriter:  rec,
		}

		require.NoError(t, step.Execute(t.Context(), reqCtx))
		require.NotNil(t, gotObs)
		require.False(t, gotObs.Aborted())
		snap := gotObs.Snapshot()
		require.Equal(t, reqcommon.FinishReasonToolCalls, snap.FinishReason)
		require.True(t, snap.HasToolCalls)
	})

	t.Run("messages_events_populate_usage", func(t *testing.T) {
		stream := strings.Join([]string{
			`event: message_start`,
			`data: {"type":"message_start","message":{"id":"msg_1","type":"message","model":"m","role":"assistant","content":[],"usage":{"input_tokens":8,"cache_read_input_tokens":4,"output_tokens":1}}}`,
			``,
			`event: content_block_start`,
			`data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
			``,
			`event: content_block_delta`,
			`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}`,
			``,
			`event: content_block_stop`,
			`data: {"type":"content_block_stop","index":0}`,
			``,
			`event: message_delta`,
			`data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}`,
			``,
			`event: message_stop`,
			`data: {"type":"message_stop"}`,
			``,
		}, "\n")

		var gotObs *usage.SSEResponseObserver
		gwClient := gateway.NewWithRoundTripper(roundTripperFunc(func(r *http.Request) (*http.Response, error) {
			gotObs = usage.SSEResponseObserverFromContext(r.Context())
			return sseHTTPResponse(stream), nil
		}), "http://epp.local")

		step, err := NewDecodeStep(gwClient, map[string]any{ParamPromptTokenParity: promptTokenParityOff})
		require.NoError(t, err)
		require.NoError(t, EnableForceStream([]pipeline.Step{step}, "1MiB", "256KiB", string(forceStreamDeliveryBuffered)))

		rec := httptest.NewRecorder()
		reqCtx := &pipeline.RequestContext{
			OriginalPath: reqcommon.PathMessages,
			Model:        "m",
			Stream:       false,
			Body: map[string]any{
				"model":      "m",
				"stream":     false,
				"max_tokens": 16,
				"messages":   []any{map[string]any{"role": "user", "content": "hi"}},
			},
			OriginalHeaders: http.Header{},
			ResponseWriter:  rec,
		}

		require.NoError(t, step.Execute(t.Context(), reqCtx))
		require.NotNil(t, gotObs)
		require.False(t, gotObs.Aborted())
		snap := gotObs.Snapshot()
		require.Equal(t, 6, snap.StreamedEvents)
		require.Equal(t, 0, snap.StreamErrorStatus)
		require.True(t, snap.HasUsage)
		require.Equal(t, usage.Tokens{
			PromptTokens:     12,
			CompletionTokens: 3,
			TotalTokens:      15,
			CachedTokens:     4,
			HasCachedTokens:  true,
		}, snap.Usage)
		require.Equal(t, "end_turn", snap.FinishReason)
		require.False(t, snap.HasToolCalls)
	})

	t.Run("mid_stream_error_records_error_status", func(t *testing.T) {
		stream := strings.Join([]string{
			`data: {"id":"chat-1","object":"chat.completion.chunk","created":1,"model":"llama-3","choices":[{"index":0,"delta":{"role":"assistant","content":"hi"}}]}`,
			``,
			`data: {"error":{"code":503,"message":"overloaded"}}`,
			``,
		}, "\n")

		var gotObs *usage.SSEResponseObserver
		gwClient := gateway.NewWithRoundTripper(roundTripperFunc(func(r *http.Request) (*http.Response, error) {
			gotObs = usage.SSEResponseObserverFromContext(r.Context())
			return sseHTTPResponse(stream), nil
		}), "http://epp.local")

		step, err := NewDecodeStep(gwClient, map[string]any{ParamPromptTokenParity: promptTokenParityOff})
		require.NoError(t, err)
		require.NoError(t, EnableForceStream([]pipeline.Step{step}, "1MiB", "256KiB", string(forceStreamDeliveryBuffered)))

		rec := httptest.NewRecorder()
		reqCtx := &pipeline.RequestContext{
			OriginalPath:    testChatCompletionsPath,
			Model:           "llama-3",
			Stream:          false,
			Body:            map[string]any{"model": "llama-3", "stream": false, "messages": []any{map[string]any{"role": "user", "content": "hi"}}},
			OriginalHeaders: http.Header{},
			ResponseWriter:  rec,
		}

		err = step.Execute(t.Context(), reqCtx)
		require.Error(t, err)
		require.NotNil(t, gotObs)
		require.True(t, gotObs.Aborted(), "a scan that stops at an error frame is marked aborted")
		snap := gotObs.Snapshot()
		require.Equal(t, 2, snap.StreamedEvents)
		require.Equal(t, 503, snap.StreamErrorStatus)
	})

	t.Run("fallback_to_passthrough_does_not_carry_forced_observer", func(t *testing.T) {
		lossyStream := strings.Join([]string{
			`data: {"id":"chat-1","object":"chat.completion.chunk","created":1,"model":"llama-3","choices":[{"index":0,"delta":{"role":"assistant","reasoning":"secret"}}]}`,
			``,
			`data: [DONE]`,
			``,
		}, "\n")

		var mu sync.Mutex
		var observers []*usage.SSEResponseObserver
		gwClient := gateway.NewWithRoundTripper(roundTripperFunc(func(r *http.Request) (*http.Response, error) {
			mu.Lock()
			observers = append(observers, usage.SSEResponseObserverFromContext(r.Context()))
			callIdx := len(observers)
			mu.Unlock()
			if callIdx == 1 {
				return sseHTTPResponse(lossyStream), nil
			}
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": []string{reqcommon.ContentTypeJSON}},
				Body:       io.NopCloser(strings.NewReader(`{"id":"chat-1","choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6}}`)),
			}, nil
		}), "http://epp.local")

		step, err := NewDecodeStep(gwClient, map[string]any{ParamPromptTokenParity: promptTokenParityOff})
		require.NoError(t, err)
		require.NoError(t, EnableForceStream([]pipeline.Step{step}, "1MiB", "256KiB", string(forceStreamDeliveryBuffered)))

		rec := httptest.NewRecorder()
		reqCtx := &pipeline.RequestContext{
			OriginalPath:    testChatCompletionsPath,
			Model:           "llama-3",
			Stream:          false,
			Body:            map[string]any{"model": "llama-3", "stream": false, "messages": []any{map[string]any{"role": "user", "content": "hi"}}},
			OriginalHeaders: http.Header{},
			ResponseWriter:  rec,
		}

		require.NoError(t, step.Execute(t.Context(), reqCtx))
		require.Len(t, observers, 2)
		require.NotNil(t, observers[0], "forced stream attempt must attach observer")
		require.True(t, observers[0].Aborted(), "a scan that stops at a lossy frame is marked aborted")
		require.Nil(t, observers[1], "non-streaming fallback passthrough must not attach SSE observer")
	})

	t.Run("upstream_body_closed_before_client_write", func(t *testing.T) {
		stream := strings.Join([]string{
			`data: {"id":"chat-1","object":"chat.completion.chunk","created":1,"model":"llama-3","choices":[{"index":0,"delta":{"role":"assistant","content":"hi"},"finish_reason":"stop"}]}`,
			``,
			`data: [DONE]`,
			``,
		}, "\n")

		body := &closeRecordingBody{Reader: strings.NewReader(stream)}
		gwClient := gateway.NewWithRoundTripper(roundTripperFunc(func(*http.Request) (*http.Response, error) {
			resp := sseHTTPResponse("")
			resp.Body = body
			return resp, nil
		}), "http://epp.local")

		step, err := NewDecodeStep(gwClient, map[string]any{ParamPromptTokenParity: promptTokenParityOff})
		require.NoError(t, err)
		require.NoError(t, EnableForceStream([]pipeline.Step{step}, "1MiB", "256KiB", string(forceStreamDeliveryBuffered)))

		var writes int
		var closedAtFirstWrite bool
		rec := &writeHookRecorder{ResponseRecorder: httptest.NewRecorder(), onWrite: func() {
			if writes == 0 {
				closedAtFirstWrite = body.closed
			}
			writes++
		}}
		reqCtx := &pipeline.RequestContext{
			OriginalPath:    testChatCompletionsPath,
			Model:           "llama-3",
			Stream:          false,
			Body:            map[string]any{"model": "llama-3", "stream": false, "messages": []any{map[string]any{"role": "user", "content": "hi"}}},
			OriginalHeaders: http.Header{},
			ResponseWriter:  rec,
		}

		require.NoError(t, step.Execute(t.Context(), reqCtx))
		require.Positive(t, writes)
		require.True(t, closedAtFirstWrite, "the upstream body must be closed before the reply is written")
	})
}

// closeRecordingBody records whether Close was called.
type closeRecordingBody struct {
	io.Reader
	closed bool
}

func (b *closeRecordingBody) Close() error {
	b.closed = true
	return nil
}

// writeHookRecorder calls onWrite before each body write.
type writeHookRecorder struct {
	*httptest.ResponseRecorder
	onWrite func()
}

func (w *writeHookRecorder) Write(p []byte) (int, error) {
	w.onWrite()
	return w.ResponseRecorder.Write(p)
}
