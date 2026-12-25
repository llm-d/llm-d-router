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

package proxy

import (
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
)

// TestSharedStorage_StreamingDecodeFirstHeaders covers the headers of a
// streamed decode-first request. An attempt that ends in cache_threshold is
// discarded, so only the decode after prefill may set the client's headers.
func TestSharedStorage_StreamingDecodeFirstHeaders(t *testing.T) {
	const (
		roleEvent      = `data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null}]}` + "\n\n"
		stopEvent      = `data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}` + "\n\n"
		thresholdEvent = `data: {"choices":[{"delta":{},"finish_reason":"cache_threshold"}]}` + "\n\n"
	)
	tests := []struct {
		name        string
		firstEvents string
		wantAttempt string
	}{
		{name: "decode-first response", firstEvents: roleEvent + stopEvent, wantAttempt: "decode-first"},
		{name: "cache_threshold fallback", firstEvents: roleEvent + thresholdEvent, wantAttempt: "after-prefill"},
		{
			name:        "multiline_threshold",
			firstEvents: roleEvent + "data: {\r\ndata:" + strings.TrimPrefix(thresholdEvent, "data: {"),
			wantAttempt: "after-prefill",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			prefill := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{}`))
			}))
			defer prefill.Close()

			decodeURL, err := url.Parse("http://decoder:8000")
			require.NoError(t, err)
			srv := NewProxy(Config{Port: "0", DecoderURL: decodeURL, KVConnector: constants.KVConnectorSharedStorage})
			srv.logger = log.Log
			firstAttempt := make(chan struct{}, 1)
			firstAttempt <- struct{}{}
			srv.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				// Add, not Set: the reverse proxy adds upstream headers to the client's map.
				w.Header().Add("Content-Type", "text/event-stream")
				select {
				case <-firstAttempt:
					w.Header().Add("X-Decode-Attempt", "decode-first")
					_, _ = w.Write([]byte(tt.firstEvents))
				default:
					w.Header().Add("X-Decode-Attempt", "after-prefill")
					_, _ = w.Write([]byte(roleEvent + stopEvent))
				}
			})

			body := `{"model":"m","messages":[],"stream":true,"cache_hit_threshold":0.5}`
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(body))
			recorder := httptest.NewRecorder()
			srv.handleSharedStorage(recorder, req, strings.TrimPrefix(prefill.URL, "http://"), reqcommon.APITypeChatCompletions)

			require.Equal(t, http.StatusOK, recorder.Code)
			require.Equal(t, roleEvent+stopEvent, recorder.Body.String())
			header := recorder.Result().Header
			require.Equal(t, []string{tt.wantAttempt}, header.Values("X-Decode-Attempt"))
			require.Equal(t, []string{"text/event-stream"}, header.Values("Content-Type"))
		})
	}
}

// statefulResponsesTestBody is a /v1/responses body carrying the fields
// reqcommon.RejectStatefulResponsesFields refuses, shared by the tests that
// assert such a request is refused before it reaches any upstream.
const statefulResponsesTestBody = `{"model":"m","input":"hi","previous_response_id":"resp-123","conversation":"conv-123","background":true}`

// streamingDecodeFirstBody is a streaming chat-completions request that takes
// the decode-first path, shared by the tests that cover that path.
const streamingDecodeFirstBody = `{"model":"m","messages":[],"stream":true,"cache_hit_threshold":0.5}`

// requireStatefulResponsesRejected asserts the handler answered 400 naming the
// offending field and dispatched nothing upstream. previous_response_id is the
// first field RejectStatefulResponsesFields checks, so it is the one named for
// statefulResponsesTestBody.
func requireStatefulResponsesRejected(t *testing.T, recorder *httptest.ResponseRecorder, dispatched bool) {
	t.Helper()
	require.Equal(t, http.StatusBadRequest, recorder.Code)
	require.Contains(t, recorder.Body.String(), reqcommon.FieldPreviousResponseID)
	require.False(t, dispatched, "request reached an upstream despite an unsupported field")
}

// TestSharedStorage_RejectsStatefulResponsesFields covers handleSharedStorage's
// default path (no cache_hit_threshold): the request is refused in readJSONBody,
// so neither the prefill nor the decode upstream is ever dispatched.
func TestSharedStorage_RejectsStatefulResponsesFields(t *testing.T) {
	var dispatched bool
	prefill := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		dispatched = true
		w.WriteHeader(http.StatusOK)
	}))
	defer prefill.Close()

	decodeURL, err := url.Parse("http://decoder:8000")
	require.NoError(t, err)
	srv := NewProxy(Config{Port: "0", DecoderURL: decodeURL, KVConnector: constants.KVConnectorSharedStorage})
	srv.logger = log.Log
	srv.allowlistValidator = &AllowlistValidator{}
	srv.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		dispatched = true
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"finish_reason":"stop"}]}`))
	})

	req := httptest.NewRequest(http.MethodPost, reqcommon.PathResponses, strings.NewReader(statefulResponsesTestBody))
	req.Header.Set(routing.PrefillEndpointHeader, strings.TrimPrefix(prefill.URL, "http://"))
	recorder := httptest.NewRecorder()
	srv.disaggregatedPrefillHandler(reqcommon.APITypeResponses)(recorder, req)

	requireStatefulResponsesRejected(t, recorder, dispatched)
}

// signalingRecorder closes written after its first body write.
type signalingRecorder struct {
	*httptest.ResponseRecorder
	once    sync.Once
	written chan struct{}
}

func (r *signalingRecorder) Write(b []byte) (int, error) {
	defer r.once.Do(func() { close(r.written) })
	return r.ResponseRecorder.Write(b)
}

// TestSharedStorage_StreamingDecodeFirstAbort covers a streamed decode-first
// attempt that breaks mid-response, for example when the client disconnects.
// The reverse proxy then panics with http.ErrAbortHandler on the goroutine that
// runs the attempt. net/http only recovers that panic on the request
// goroutine, so it has to reach the caller there instead of exiting the process.
func TestSharedStorage_StreamingDecodeFirstAbort(t *testing.T) {
	const (
		roleEvent    = `data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null}]}` + "\n\n"
		contentEvent = `data: {"choices":[{"delta":{"content":"hi"},"finish_reason":null}]}` + "\n\n"
	)
	tests := []struct {
		name string
		// relayed is closed once the start of the stream has reached the client.
		decoder  func(relayed <-chan struct{}) http.Handler
		wantBody string
	}{
		{
			name: "abort after the stream reached the client",
			decoder: func(relayed <-chan struct{}) http.Handler {
				return http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
					w.WriteHeader(http.StatusOK)
					_, _ = io.WriteString(w, roleEvent+contentEvent)
					select {
					case <-relayed:
					case <-time.After(5 * time.Second):
					}
					panic(http.ErrAbortHandler)
				})
			},
			wantBody: roleEvent + contentEvent,
		},
		{
			name: "abort before the first chunk was inspected",
			decoder: func(<-chan struct{}) http.Handler {
				return http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
					w.WriteHeader(http.StatusOK)
					_, _ = io.WriteString(w, roleEvent)
					panic(http.ErrAbortHandler)
				})
			},
			wantBody: roleEvent,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			decodeURL, err := url.Parse("http://decoder:8000")
			require.NoError(t, err)
			srv := NewProxy(Config{Port: "0", DecoderURL: decodeURL, KVConnector: constants.KVConnectorSharedStorage})
			srv.logger = log.Log
			client := &signalingRecorder{ResponseRecorder: httptest.NewRecorder(), written: make(chan struct{})}
			srv.decoderProxy = tt.decoder(client.written)

			body := streamingDecodeFirstBody
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(body))
			require.PanicsWithValue(t, http.ErrAbortHandler, func() {
				srv.handleSharedStorage(client, req, "prefill:8000", reqcommon.APITypeChatCompletions)
			})
			require.Equal(t, http.StatusOK, client.Code)
			require.Equal(t, tt.wantBody, client.Body.String())
		})
	}
}

// commitRecorder records whether anything was written to the client.
// httptest.ResponseRecorder.Code defaults to 200 before WriteHeader, so that
// field cannot show that an abort left the response untouched.
type commitRecorder struct {
	*httptest.ResponseRecorder
	once      sync.Once
	written   chan struct{}
	committed bool
}

func (r *commitRecorder) WriteHeader(code int) {
	r.committed = true
	r.ResponseRecorder.WriteHeader(code)
}

func (r *commitRecorder) Write(b []byte) (int, error) {
	r.committed = true
	defer r.once.Do(func() {
		if r.written != nil {
			close(r.written)
		}
	})
	return r.ResponseRecorder.Write(b)
}

func (r *commitRecorder) Flush() {
	r.committed = true
	r.ResponseRecorder.Flush()
}

// TestSharedStorage_StreamingDecodeFirstErrorAbort covers an aborted decode
// that produced an error status, or no status at all. The abort has to be
// replayed on the request goroutine, and a missing status must not be flushed
// as an empty 200.
func TestSharedStorage_StreamingDecodeFirstErrorAbort(t *testing.T) {
	const (
		errEvent  = `data: {"error":{"message":"unavailable"}}` + "\n\n"
		errEvent2 = `data: {"error":{"message":"still down"}}` + "\n\n"
	)
	tests := []struct {
		name          string
		decoder       func(relayed <-chan struct{}) http.Handler
		wantStatus    int
		wantBody      string
		wantCommitted bool
	}{
		{
			name: "abort before any status was written",
			decoder: func(<-chan struct{}) http.Handler {
				return http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
					panic(http.ErrAbortHandler)
				})
			},
		},
		{
			name: "abort after an error status and a partial body",
			decoder: func(<-chan struct{}) http.Handler {
				return http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
					w.WriteHeader(http.StatusServiceUnavailable)
					_, _ = io.WriteString(w, errEvent)
					panic(http.ErrAbortHandler)
				})
			},
			wantStatus:    http.StatusServiceUnavailable,
			wantBody:      errEvent,
			wantCommitted: true,
		},
		{
			name: "abort after the error stream reached the client",
			decoder: func(relayed <-chan struct{}) http.Handler {
				return http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
					w.WriteHeader(http.StatusServiceUnavailable)
					_, _ = io.WriteString(w, errEvent+errEvent2)
					select {
					case <-relayed:
					case <-time.After(5 * time.Second):
					}
					panic(http.ErrAbortHandler)
				})
			},
			wantStatus:    http.StatusServiceUnavailable,
			wantBody:      errEvent + errEvent2,
			wantCommitted: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			decodeURL, err := url.Parse("http://decoder:8000")
			require.NoError(t, err)
			srv := NewProxy(Config{Port: "0", DecoderURL: decodeURL, KVConnector: constants.KVConnectorSharedStorage})
			srv.logger = log.Log
			client := &commitRecorder{ResponseRecorder: httptest.NewRecorder(), written: make(chan struct{})}
			srv.decoderProxy = tt.decoder(client.written)

			body := streamingDecodeFirstBody
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(body))
			require.PanicsWithValue(t, http.ErrAbortHandler, func() {
				srv.handleSharedStorage(client, req, "prefill:8000", reqcommon.APITypeChatCompletions)
			})
			require.Equal(t, tt.wantCommitted, client.committed)
			if tt.wantCommitted {
				require.Equal(t, tt.wantStatus, client.Code)
				require.Equal(t, tt.wantBody, client.Body.String())
			}
		})
	}
}

// TestSharedStorage_StreamingDecodeFirstErrorStatus covers a decode-first
// stream that fails with a real error status and does not abort. The status
// and body are forwarded and the handler returns.
func TestSharedStorage_StreamingDecodeFirstErrorStatus(t *testing.T) {
	const errEvent = `data: {"error":{"message":"unavailable"}}` + "\n\n"
	decodeURL, err := url.Parse("http://decoder:8000")
	require.NoError(t, err)
	srv := NewProxy(Config{Port: "0", DecoderURL: decodeURL, KVConnector: constants.KVConnectorSharedStorage})
	srv.logger = log.Log
	srv.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = io.WriteString(w, errEvent)
	})

	body := streamingDecodeFirstBody
	req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(body))
	client := httptest.NewRecorder()
	require.NotPanics(t, func() {
		srv.handleSharedStorage(client, req, "prefill:8000", reqcommon.APITypeChatCompletions)
	})
	require.Equal(t, http.StatusServiceUnavailable, client.Code)
	require.Equal(t, errEvent, client.Body.String())
}

func TestCacheThresholdStopReason(t *testing.T) {
	s := &Server{logger: log.Log}
	require.True(t, s.hasCacheThresholdFinishReason(map[string]any{
		"stop_reason": "cache_threshold",
	}))
	require.True(t, s.hasCacheThresholdFinishReason(map[string]any{
		"delta": map[string]any{"stop_reason": "cache_threshold"},
	}))
	require.False(t, s.hasCacheThresholdFinishReason(map[string]any{
		"stop_reason": "end_turn",
	}))
	require.True(t, s.hasCacheThresholdFinishReason(map[string]any{
		"choices": []any{map[string]any{"finish_reason": "cache_threshold"}},
	}))

	data := "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"cache_threshold\"}}\n\n"
	require.True(t, s.checkBufferedResponseForCacheThreshold(log.Log, data))
}

func TestCacheThresholdFinishReasonScansEveryChoice(t *testing.T) {
	s := &Server{}
	require.False(t, s.hasCacheThresholdFinishReason(map[string]any{
		"choices": []any{
			map[string]any{"finish_reason": "stop"},
		},
	}))
	require.True(t, s.hasCacheThresholdFinishReason(map[string]any{
		"choices": []any{
			map[string]any{"finish_reason": "stop"},
			map[string]any{"finish_reason": "cache_threshold"},
		},
	}))
	require.True(t, s.hasCacheThresholdFinishReason(map[string]any{
		"choices": []any{
			map[string]any{"finish_reason": "cache_threshold"},
		},
	}))
}

// TestSharedStorage_UpstreamErrorForwardsHeaders covers a prefill or buffered
// decode-first error: the upstream headers reach the client with the status.
func TestSharedStorage_UpstreamErrorForwardsHeaders(t *testing.T) {
	fail := http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("X-Upstream-Stage", "failed")
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = io.WriteString(w, `{"error":"unavailable"}`)
	})
	prefill := httptest.NewServer(fail)
	defer prefill.Close()

	tests := []struct {
		name string
		body string
	}{
		{name: "prefill failure", body: `{"model":"m","messages":[]}`},
		{name: "buffered decode-first failure", body: `{"model":"m","messages":[],"cache_hit_threshold":0.5}`},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			decodeURL, err := url.Parse("http://decoder:8000")
			require.NoError(t, err)
			srv := NewProxy(Config{Port: "0", DecoderURL: decodeURL, KVConnector: constants.KVConnectorSharedStorage})
			srv.logger = log.Log
			srv.decoderProxy = fail

			req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(tt.body))
			recorder := httptest.NewRecorder()
			srv.handleSharedStorage(recorder, req, strings.TrimPrefix(prefill.URL, "http://"), reqcommon.APITypeChatCompletions)

			require.Equal(t, http.StatusServiceUnavailable, recorder.Code)
			header := recorder.Result().Header
			require.Equal(t, "application/json", header.Get("Content-Type"))
			require.Equal(t, "failed", header.Get("X-Upstream-Stage"))
		})
	}
}

// TestSharedStorage_StreamingDecodeFirstInformationalStatus covers a decoder
// that sends a 1xx informational response (here 103 Early Hints) before its
// final 200. The reverse proxy relays the 1xx through WriteHeader, and the final
// status follows it (RFC 9110, section 15.2), so the attempt must still be
// inspected for cache_threshold and fall back to prefill.
func TestSharedStorage_StreamingDecodeFirstInformationalStatus(t *testing.T) {
	const (
		roleEvent      = `data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null}]}` + "\n\n"
		stopEvent      = `data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}` + "\n\n"
		thresholdEvent = `data: {"choices":[{"delta":{},"finish_reason":"cache_threshold"}]}` + "\n\n"
	)
	var prefillCalls, decodeCalls atomic.Int32
	prefill := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		prefillCalls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{}`))
	}))
	defer prefill.Close()
	decoder := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		first := decodeCalls.Add(1) == 1
		w.Header().Set("Link", "</style.css>; rel=preload")
		w.WriteHeader(http.StatusEarlyHints)
		w.Header().Del("Link")
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		if first {
			_, _ = io.WriteString(w, roleEvent+thresholdEvent)
			return
		}
		_, _ = io.WriteString(w, roleEvent+stopEvent)
	}))
	defer decoder.Close()

	decodeURL, err := url.Parse(decoder.URL)
	require.NoError(t, err)
	srv := NewProxy(Config{Port: "0", DecoderURL: decodeURL, KVConnector: constants.KVConnectorSharedStorage})
	srv.logger = log.Log
	srv.decoderProxy = srv.createDecoderProxyHandler(decodeURL, false)
	prefillHostPort := strings.TrimPrefix(prefill.URL, "http://")
	front := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		srv.handleSharedStorage(w, r, prefillHostPort, reqcommon.APITypeChatCompletions)
	}))
	defer front.Close()

	resp, err := http.Post(front.URL+reqcommon.PathChatCompletions, "application/json", strings.NewReader(streamingDecodeFirstBody))
	require.NoError(t, err)
	defer resp.Body.Close()
	got, err := io.ReadAll(resp.Body)
	require.NoError(t, err)

	require.Equal(t, http.StatusOK, resp.StatusCode)
	require.Equal(t, int32(1), prefillCalls.Load(), "cache_threshold attempt did not fall back to prefill")
	require.Equal(t, roleEvent+stopEvent, string(got))
}

func TestResponseWriterWithBufferRecordsFinalStatus(t *testing.T) {
	tests := []struct {
		name     string
		statuses []int
		want     int
	}{
		{name: "100 then 200", statuses: []int{http.StatusContinue, http.StatusOK}, want: http.StatusOK},
		{name: "103 then 200", statuses: []int{http.StatusEarlyHints, http.StatusOK}, want: http.StatusOK},
		{name: "100 and 103 then 400", statuses: []int{http.StatusContinue, http.StatusEarlyHints, http.StatusBadRequest}, want: http.StatusBadRequest},
		{name: "101 is final", statuses: []int{http.StatusSwitchingProtocols}, want: http.StatusSwitchingProtocols},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			w := newResponseWriterWithBuffer(httptest.NewRecorder())
			for _, code := range tt.statuses {
				w.WriteHeader(code)
			}
			require.Equal(t, tt.want, w.getStatusCode())
		})
	}
}

// TestSharedStorage_ReportsPrefillCachedTokens covers the usage the client
// sees after prefill: the prefill pod did the prompt work, so its cache counts
// are reported instead of the decode pod's. A prefill response with no usage,
// no count in its usage, or a body that fails to decode leaves the decode
// counts, and a decode-first success keeps them because no prefill ran.
func TestSharedStorage_ReportsPrefillCachedTokens(t *testing.T) {
	const (
		prefillUsage  = `{"id":"cmpl-prefill","object":"chat.completion","choices":[],"usage":{"prompt_tokens":64,"completion_tokens":1,"total_tokens":65,"prompt_tokens_details":{"cached_tokens":7,"created_cache_tokens":4608}}}`
		decodeUsage   = `{"id":"chatcmpl-test","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":64,"completion_tokens":1,"total_tokens":65,"prompt_tokens_details":{"cached_tokens":49,"created_cache_tokens":1920}}}`
		decodeSSE     = "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":64,\"completion_tokens\":1,\"total_tokens\":65,\"prompt_tokens_details\":{\"cached_tokens\":49,\"created_cache_tokens\":1920}}}\n\ndata: [DONE]\n\n"
		jsonRequest   = `{"model":"m","messages":[{"role":"user","content":"Hello"}],"max_tokens":50}`
		streamRequest = `{"model":"m","messages":[{"role":"user","content":"Hello"}],"max_tokens":50,"stream":true,"stream_options":{"include_usage":true}}`
	)
	tests := []struct {
		name        string
		request     string
		prefillBody string
		decodeBody  string
		decodeType  string
		wantPrefill bool
		wantCached  int
		wantCreated int
		// passthrough wants the decode body relayed byte for byte.
		passthrough bool
	}{
		{name: "JSON decode response", request: jsonRequest, prefillBody: prefillUsage, decodeBody: decodeUsage, wantPrefill: true, wantCached: 7, wantCreated: 4608},
		{
			name: "streamed decode response", request: streamRequest,
			prefillBody: prefillUsage, decodeBody: decodeSSE, decodeType: "text/event-stream", wantPrefill: true, wantCached: 7, wantCreated: 4608,
		},
		{
			// vLLM without --enable-prompt-tokens-details sends null details
			// however many tokens were cached, so no count was measured.
			name:        "prefill usage with null details",
			request:     jsonRequest,
			prefillBody: `{"id":"cmpl-prefill","object":"chat.completion","choices":[],"usage":{"prompt_tokens":64,"completion_tokens":1,"total_tokens":65,"prompt_tokens_details":null}}`,
			decodeBody:  decodeUsage, wantPrefill: true, wantCached: 49, wantCreated: 1920,
		},
		{
			name: "prefill response without usage", request: jsonRequest,
			prefillBody: `{"id":"cmpl-prefill","object":"chat.completion","choices":[]}`,
			decodeBody:  decodeUsage, wantPrefill: true, wantCached: 49, wantCreated: 1920, passthrough: true,
		},
		{
			name: "unrelated_fields_are_skipped", request: jsonRequest,
			prefillBody: `{"usage":{"prompt_tokens_details":{"cached_tokens":7}},"x":1e400}`,
			decodeBody:  decodeUsage, wantPrefill: true, wantCached: 7, wantCreated: 1920,
		},
		{
			// The invalid number follows the count inside the decoded usage block.
			name: "prefill response that fails to decode", request: jsonRequest,
			prefillBody: `{"usage":{"prompt_tokens":64,"completion_tokens":1,"total_tokens":65,"prompt_tokens_details":{"cached_tokens":7},"x":1e400}}`,
			decodeBody:  decodeUsage, wantPrefill: true, wantCached: 49, wantCreated: 1920,
		},
		{
			// The prefill measured cache writes only, so decode's hit count stays.
			name: "prefill usage with only created cache tokens", request: jsonRequest,
			prefillBody: `{"id":"cmpl-prefill","object":"chat.completion","choices":[],"usage":{"prompt_tokens":64,"completion_tokens":1,"total_tokens":65,"prompt_tokens_details":{"created_cache_tokens":4608}}}`,
			decodeBody:  decodeUsage, wantPrefill: true, wantCached: 49, wantCreated: 4608,
		},
		{
			name:        "decode-first success runs no prefill",
			request:     `{"model":"m","messages":[{"role":"user","content":"Hello"}],"max_tokens":50,"cache_hit_threshold":0.5}`,
			prefillBody: prefillUsage, decodeBody: decodeUsage, wantPrefill: false, wantCached: 49, wantCreated: 1920,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var prefillCalled atomic.Bool
			prefill := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				prefillCalled.Store(true)
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(tt.prefillBody))
			}))
			defer prefill.Close()

			decodeURL, err := url.Parse("http://decoder:8000")
			require.NoError(t, err)
			srv := NewProxy(Config{Port: "0", DecoderURL: decodeURL, KVConnector: constants.KVConnectorSharedStorage})
			srv.logger = log.Log
			recorder := &signalingRecorder{ResponseRecorder: httptest.NewRecorder(), written: make(chan struct{})}
			srv.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				contentType := tt.decodeType
				if contentType == "" {
					contentType = "application/json"
				}
				w.Header().Set("Content-Type", contentType)
				if contentType != "text/event-stream" {
					_, _ = w.Write([]byte(tt.decodeBody))
					return
				}
				// Decode holds the rest of its stream until the first event reaches the client.
				first, rest, _ := strings.Cut(tt.decodeBody, "\n\n")
				_, _ = io.WriteString(w, first+"\n\n")
				select {
				case <-recorder.written:
				case <-time.After(2 * time.Second):
					t.Error("the first decode event did not reach the client while decode was running")
				}
				_, _ = io.WriteString(w, rest)
			})

			req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(tt.request))
			srv.handleSharedStorage(recorder, req, strings.TrimPrefix(prefill.URL, "http://"), reqcommon.APITypeChatCompletions)

			require.Equal(t, http.StatusOK, recorder.Code, recorder.Body.String())
			require.Equal(t, tt.wantPrefill, prefillCalled.Load())
			body := recorder.Body.String()
			if tt.passthrough {
				require.Equal(t, tt.decodeBody, body)
			}
			if tt.decodeType == "text/event-stream" {
				require.Contains(t, body, `"content":"hello"`)
				require.Contains(t, body, "data: [DONE]")
			}
			require.Contains(t, body, fmt.Sprintf(`"prompt_tokens_details":{"cached_tokens":%d,"created_cache_tokens":%d}`, tt.wantCached, tt.wantCreated))
		})
	}
}

func TestSharedStorageStreamingProbe(t *testing.T) {
	for _, tc := range []struct {
		name, first, second string
	}{
		{"heartbeat", ": ping\n\ndata: {}\n\n", "data: {}\n\n"},
		{"blank_and_metadata", "\n\nevent: start\nid: 1\n\ndata: {}\n\n", "data: {}\n\n"},
		{"empty_data", "data: \n\nevent: message\ndata: {}\n\n", "data: {}\n\n"},
		{"multiline_event", "data: {\ndata: }\n\n", "data:{}\n\n"},
		{"crlf", "data:{}\r\n\r\n", "data:{}\r\n\r\n"},
		{"mixed", "data:{}\n\n", ": ping\r\n\r\ndata: [DONE]\r\n\r\n"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dst := httptest.NewRecorder()
			w := newResponseWriterWithBuffer(dst)
			stream := tc.first + tc.second
			for i := range len(stream) {
				_, err := w.Write([]byte{stream[i]})
				require.NoError(t, err)
				w.Flush()
				select {
				case <-w.firstChunkReady():
					require.Equal(t, len(stream), i+1, "probe released an incomplete response")
				default:
					require.Less(t, i+1, len(stream), "probe stalled after the second event")
				}
			}
			require.Empty(t, dst.Body.String())
			require.NoError(t, w.flushBufferAndGoDirect())
			require.Equal(t, stream, dst.Body.String())
		})
	}
}

func TestSharedStorageStreamingHeartbeatBeforeThreshold(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dst := httptest.NewRecorder()
		srv := &Server{decoderProxy: http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("X-Decode-Attempt", "first")
			_, _ = io.WriteString(w, ": ping\n\ndata: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n")
			w.(http.Flusher).Flush()
			// Let the probe process the first write before the threshold arrives.
			synctest.Wait()
			_, _ = io.WriteString(w, "data:{\"choices\":[{\"finish_reason\":\"cache_threshold\"}]}\r\n\r\n")
		})}
		req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(streamingDecodeFirstBody))
		prefill, err := srv.tryDecodeStreaming(newResponseWriterWithBuffer(dst), req)
		require.NoError(t, err)
		require.True(t, prefill)
		require.Empty(t, dst.Header())
		require.Empty(t, dst.Body.String())
		require.False(t, dst.Flushed)
	})
}

func TestSharedStorageStreamingProbeLimit(t *testing.T) {
	dst := httptest.NewRecorder()
	w := newResponseWriterWithBuffer(dst)
	comment := ":" + strings.Repeat("x", maxDecodeProbeBytes-1)
	_, err := io.WriteString(w, comment[:len(comment)-1])
	require.NoError(t, err)
	select {
	case <-w.firstChunkReady():
		t.Fatal("probe released before reaching its byte limit")
	default:
	}
	_, err = io.WriteString(w, comment[len(comment)-1:])
	require.NoError(t, err)
	select {
	case <-w.firstChunkReady():
	default:
		t.Fatal("probe still waiting for an event after reaching its byte limit")
	}
	_, err = io.WriteString(w, "\n\n")
	require.NoError(t, err)
	require.NoError(t, w.flushBufferAndGoDirect())
	require.Equal(t, comment+"\n\n", dst.Body.String())
}

// failingFlushWriter simulates a client connection whose Write fails when the
// buffered prefix is flushed.
type failingFlushWriter struct {
	header http.Header
	err    error
}

func (w *failingFlushWriter) Header() http.Header       { return w.header }
func (w *failingFlushWriter) WriteHeader(int)           {}
func (w *failingFlushWriter) Flush()                    {}
func (w *failingFlushWriter) Write([]byte) (int, error) { return 0, w.err }

func TestSharedStorage_StreamingThresholdCancelsFirstDecode(t *testing.T) {
	const (
		roleEvent      = `data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null}]}` + "\n\n"
		stopEvent      = `data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}` + "\n\n"
		thresholdEvent = `data: {"choices":[{"delta":{},"finish_reason":"cache_threshold"}]}` + "\n\n"
	)

	t.Run("try_decode_waits_for_exit", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			var decodeCanceled, decodeExited atomic.Bool
			srv := &Server{
				decoderProxy: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					defer decodeExited.Store(true)
					w.Header().Set("Content-Type", "text/event-stream")
					_, _ = io.WriteString(w, roleEvent+thresholdEvent)
					<-r.Context().Done()
					decodeCanceled.Store(true)
					// Delay exit on the fake clock so returning without waiting on done
					// observes decodeExited == false deterministically.
					time.Sleep(time.Millisecond)
					panic(http.ErrAbortHandler)
				}),
			}

			dst := httptest.NewRecorder()
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(streamingDecodeFirstBody))
			needsPrefill, err := srv.tryDecodeStreaming(newResponseWriterWithBuffer(dst), req)

			require.NoError(t, err)
			require.True(t, needsPrefill)
			require.True(t, decodeCanceled.Load(), "first decode context was not cancelled")
			require.True(t, decodeExited.Load(), "tryDecodeStreaming returned before first decode exited")
			require.NoError(t, req.Context().Err(), "cancelling the first decode must not cancel the client request")
			require.Empty(t, dst.Body.String())
		})
	})

	t.Run("in_process_exits_before_prefill", func(t *testing.T) {
		var firstDecodeCanceled, firstDecodeExited, exitedBeforePrefill atomic.Bool
		var decodeCalls atomic.Int32

		prefill := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			exitedBeforePrefill.Store(firstDecodeExited.Load())
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{}`))
		}))
		defer prefill.Close()

		decodeURL, err := url.Parse("http://decoder:8000")
		require.NoError(t, err)
		srv := NewProxy(Config{Port: "0", DecoderURL: decodeURL, KVConnector: constants.KVConnectorSharedStorage})
		srv.logger = log.Log
		srv.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			if decodeCalls.Add(1) == 1 {
				defer firstDecodeExited.Store(true)
				_, _ = io.WriteString(w, roleEvent+thresholdEvent)
				<-r.Context().Done()
				firstDecodeCanceled.Store(true)
				// Mirror httputil.ReverseProxy aborting on cancelled copy.
				panic(http.ErrAbortHandler)
			}
			_, _ = io.WriteString(w, roleEvent+stopEvent)
		})

		req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(streamingDecodeFirstBody))
		recorder := httptest.NewRecorder()
		srv.handleSharedStorage(recorder, req, strings.TrimPrefix(prefill.URL, "http://"), reqcommon.APITypeChatCompletions)

		require.Equal(t, http.StatusOK, recorder.Code)
		require.Equal(t, roleEvent+stopEvent, recorder.Body.String())
		require.True(t, firstDecodeCanceled.Load(), "first decode context was not cancelled")
		require.True(t, exitedBeforePrefill.Load(), "prefill started before first decode exited")
		require.NoError(t, req.Context().Err(), "cancelling the first decode must not cancel the client request")
	})

	t.Run("reverse_proxy_cancels_open_upstream_stream", func(t *testing.T) {
		var prefillCalls, decodeCalls atomic.Int32
		firstCanceled := make(chan struct{})

		prefill := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			prefillCalls.Add(1)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{}`))
		}))
		defer prefill.Close()

		decoder := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			if decodeCalls.Add(1) == 1 {
				_, _ = io.WriteString(w, roleEvent+thresholdEvent)
				w.(http.Flusher).Flush()
				<-r.Context().Done()
				close(firstCanceled)
				return
			}
			_, _ = io.WriteString(w, roleEvent+stopEvent)
		}))
		defer decoder.Close()

		decodeURL, err := url.Parse(decoder.URL)
		require.NoError(t, err)
		srv := NewProxy(Config{Port: "0", DecoderURL: decodeURL, KVConnector: constants.KVConnectorSharedStorage})
		srv.logger = log.Log
		srv.decoderProxy = srv.createDecoderProxyHandler(decodeURL, false)

		prefillHostPort := strings.TrimPrefix(prefill.URL, "http://")
		front := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			srv.handleSharedStorage(w, r, prefillHostPort, reqcommon.APITypeChatCompletions)
		}))
		defer front.Close()

		resp, err := http.Post(front.URL+reqcommon.PathChatCompletions, "application/json", strings.NewReader(streamingDecodeFirstBody))
		require.NoError(t, err)
		defer resp.Body.Close()
		got, err := io.ReadAll(resp.Body)
		require.NoError(t, err)

		require.Equal(t, http.StatusOK, resp.StatusCode)
		require.Equal(t, int32(1), prefillCalls.Load())
		require.Equal(t, roleEvent+stopEvent, string(got))
		select {
		case <-firstCanceled:
		case <-time.After(5 * time.Second):
			t.Fatal("upstream first decode stream was not cancelled after cache_threshold")
		}
	})
}

func TestSharedStorage_StreamingFlushErrorCancelsDecode(t *testing.T) {
	const (
		roleEvent    = `data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null}]}` + "\n\n"
		contentEvent = `data: {"choices":[{"delta":{"content":"hi"},"finish_reason":null}]}` + "\n\n"
	)

	tests := []struct {
		name   string
		status int
	}{
		{name: "ok_status", status: http.StatusOK},
		{name: "error_status", status: http.StatusServiceUnavailable},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				flushErr := errors.New("client write failed")
				var decodeCanceled, decodeExited atomic.Bool
				srv := &Server{
					decoderProxy: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
						defer decodeExited.Store(true)
						w.WriteHeader(tt.status)
						_, _ = io.WriteString(w, roleEvent+contentEvent)
						<-r.Context().Done()
						decodeCanceled.Store(true)
						time.Sleep(time.Millisecond)
						panic(http.ErrAbortHandler)
					}),
				}

				dst := &failingFlushWriter{header: make(http.Header), err: flushErr}
				req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(streamingDecodeFirstBody))
				needsPrefill, err := srv.tryDecodeStreaming(newResponseWriterWithBuffer(dst), req)

				require.ErrorIs(t, err, flushErr)
				require.False(t, needsPrefill)
				require.True(t, decodeCanceled.Load(), "decode context was not cancelled on flush error")
				require.True(t, decodeExited.Load(), "tryDecodeStreaming returned before decode goroutine exited")
			})
		})
	}
}
