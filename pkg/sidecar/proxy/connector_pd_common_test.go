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
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	otelcodes "go.opentelemetry.io/otel/codes"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/common/usage"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
)

// TestConcurrentPDCancellation covers which request a concurrent P/D failure
// cancels. Decode cannot receive KV after a failed prefill, and SGLang does not
// notify decode of it, so decode would otherwise wait for its KV transfer timeout.
func TestConcurrentPDCancellation(t *testing.T) {
	tests := []struct {
		name string
		// prefillStatus is returned once decode has started; zero blocks prefill until canceled.
		prefillStatus int
		// decode runs on the decode server once prefill has started.
		decode              func(w http.ResponseWriter, r *http.Request, cancelClient context.CancelFunc)
		wantPrefillCanceled bool
	}{
		{
			name:          "prefill failure cancels decode",
			prefillStatus: http.StatusServiceUnavailable,
			decode: func(_ http.ResponseWriter, r *http.Request, _ context.CancelFunc) {
				<-r.Context().Done()
			},
		},
		{
			name: "client disconnect cancels prefill",
			decode: func(_ http.ResponseWriter, _ *http.Request, cancelClient context.CancelFunc) {
				cancelClient()
			},
			wantPrefillCanceled: true,
		},
		{
			name: "successful decode leaves prefill running",
			decode: func(w http.ResponseWriter, _ *http.Request, _ context.CancelFunc) {
				w.WriteHeader(http.StatusOK)
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
			defer cancel()

			prefillStarted := make(chan struct{})
			prefillCanceled := make(chan struct{})
			prefillRelease := make(chan struct{})
			decodeStarted := make(chan struct{})
			prefill := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				close(prefillStarted)
				if tt.prefillStatus != 0 {
					select {
					case <-decodeStarted:
						w.WriteHeader(tt.prefillStatus)
					case <-r.Context().Done():
					}
					return
				}
				select {
				case <-r.Context().Done():
					close(prefillCanceled)
				case <-prefillRelease:
				}
			}))
			defer prefill.Close()
			decode := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				close(decodeStarted)
				select {
				case <-prefillStarted:
					tt.decode(w, r, cancel)
				case <-r.Context().Done():
				}
			}))
			defer decode.Close()

			prefillURL, err := url.Parse(prefill.URL)
			require.NoError(t, err)
			decodeURL, err := url.Parse(decode.URL)
			require.NoError(t, err)
			s := NewProxy(Config{Port: "0", DecoderURL: decodeURL})
			s.decoderProxy = s.createDecoderProxyHandler(decodeURL, false)

			body := []byte(`{"input_ids":[1]}`)
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathSGLangGenerate, bytes.NewReader(body)).WithContext(ctx)
			before := snapshotStageMetrics(t)
			s.runConcurrentPD(httptest.NewRecorder(), req, body, body, prefillURL.Host, constants.KVConnectorSGLang, false, nil, nil, false)
			require.NotErrorIs(t, ctx.Err(), context.DeadlineExceeded, "decode must not wait for the client deadline")

			// net/http cancels the request context after the handler returns.
			cancel()
			if tt.wantPrefillCanceled {
				select {
				case <-prefillCanceled:
				case <-time.After(time.Second):
					t.Fatal("client cancellation did not reach prefill")
				}
			} else {
				select {
				case <-prefillCanceled:
					t.Fatal("prefill canceled after decode returned")
				case <-time.After(20 * time.Millisecond):
				}
				close(prefillRelease)
			}
			// Wait for the prefill sample so it cannot leak into a later test's delta.
			require.Eventually(t, func() bool {
				return snapshotStageMetrics(t).delta(before).prefillCount == 1
			}, time.Second, 10*time.Millisecond)
		})
	}
}

func TestBufferedPrefillResponseLimit(t *testing.T) {
	w := &bufferedResponseWriter{bodyLimit: 4}
	n, err := w.Write([]byte("abcd"))
	require.NoError(t, err)
	require.Equal(t, 4, n)
	require.Equal(t, "abcd", string(w.bodyBytes()))

	n, err = w.Write([]byte("e"))
	require.ErrorIs(t, err, errPrefillResponseTooLarge)
	require.Zero(t, n)
	require.Empty(t, w.bodyBytes())

	n, err = w.Write([]byte("f"))
	require.ErrorIs(t, err, errPrefillResponseTooLarge)
	require.Zero(t, n)
}

func TestConcurrentPrefillLimitFailureDiscardsUpstreamResponse(t *testing.T) {
	req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, nil)
	upstream := &bufferedResponseWriter{}
	upstream.Header().Set("Content-Length", "4")
	_, _ = upstream.Write([]byte("abcd"))

	failed, relay := (&Server{}).concurrentPrefillFailed(req, upstream, errPrefillResponseTooLarge)
	require.True(t, failed)
	require.Equal(t, http.StatusBadGateway, relay.statusCode)
	require.Empty(t, relay.Header().Get("Content-Length"))
	require.NotContains(t, string(relay.bodyBytes()), "abcd")
}

// A prefill error response cancels decode and reaches the client in place of
// the 502 the decoder proxy writes for a cancelled request.
func TestRunConcurrentPDRelaysPrefillError(t *testing.T) {
	tests := []struct {
		status int
		body   string
	}{
		{http.StatusBadRequest, `{"object":"error","message":"invalid image payload","type":"BadRequestError","param":null,"code":400}`},
		{http.StatusServiceUnavailable, `{"object":"error","message":"prefill overloaded","type":"ServiceUnavailableError","param":null,"code":503}`},
	}
	for _, tt := range tests {
		t.Run(http.StatusText(tt.status), func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), concurrentPDTestWait)
			defer cancel()

			decodeStarted := make(chan struct{})
			prefill := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				select {
				case <-decodeStarted:
				case <-r.Context().Done():
					return
				}
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(tt.status)
				_, _ = w.Write([]byte(tt.body))
			}))
			defer prefill.Close()
			decode := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				close(decodeStarted)
				<-r.Context().Done()
			}))
			defer decode.Close()

			prefillURL, err := url.Parse(prefill.URL)
			require.NoError(t, err)
			decodeURL, err := url.Parse(decode.URL)
			require.NoError(t, err)
			s := NewProxy(Config{Port: "0", DecoderURL: decodeURL})
			s.decoderProxy = s.createDecoderProxyHandler(decodeURL, false)

			body := []byte(`{"input_ids":[1]}`)
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathSGLangGenerate, bytes.NewReader(body)).WithContext(ctx)
			rec := httptest.NewRecorder()
			s.runConcurrentPD(rec, req, body, body, prefillURL.Host, constants.KVConnectorSGLang, false, nil, nil, false)

			require.NoError(t, ctx.Err(), "decode must be cancelled before the client deadline")
			assert.Equal(t, tt.status, rec.Code)
			assert.Equal(t, "application/json", rec.Header().Get("Content-Type"))
			assert.JSONEq(t, tt.body, rec.Body.String())
		})
	}
}

// A prefill that has not answered within Config.PrefillTimeout fails the
// request while decode is still waiting for its KV. Without the timeout, decode
// holds the client until the engine's own KV-wait timeout.
func TestRunConcurrentPDPrefillTimeout(t *testing.T) {
	const (
		timeout = 50 * time.Millisecond
		token   = "data: first token\n\n"
	)
	tests := []struct {
		name      string
		streaming bool
		// prefillAnswers makes prefill answer 200 at once instead of holding.
		prefillAnswers bool
		wantCode       int
		wantFailStage  string
		wantDelta      stageMetrics
	}{
		{
			name:     "hung_prefill",
			wantCode: http.StatusGatewayTimeout, wantFailStage: routing.StagePrefill,
			wantDelta: stageMetrics{prefillCount: 1, prefillErrors: 1},
		},
		{
			name: "hung_prefill_streaming", streaming: true,
			wantCode: http.StatusGatewayTimeout, wantFailStage: routing.StagePrefill,
			wantDelta: stageMetrics{prefillCount: 1, prefillErrors: 1},
		},
		{
			name: "decode_outlasts_timeout_streaming", streaming: true, prefillAnswers: true,
			wantCode: http.StatusOK, wantFailStage: routing.StageNonePrefilled,
			wantDelta: stageMetrics{prefillCount: 1, decodeCount: 1},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var held *heldPrefill
			var prefillHost string
			// Decode waits for KV, which only a prefill that answers sends; a nil
			// channel never fires.
			var kvArrives <-chan time.Time
			if tt.prefillAnswers {
				answering := httptest.NewServer(statusHandler(http.StatusOK, `{}`))
				t.Cleanup(answering.Close)
				prefillHost = strings.TrimPrefix(answering.URL, "http://")
				kvArrives = time.After(4 * timeout)
			} else {
				held = newHeldPrefill(t)
				prefillHost = held.host()
			}
			decode := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.ReadAll(r.Body)
				if tt.streaming {
					// vLLM and SGLang send a stream's headers before its first token.
					w.Header().Set("Content-Type", "text/event-stream")
					w.WriteHeader(http.StatusOK)
					w.(http.Flusher).Flush()
				}
				select {
				case <-r.Context().Done():
					return
				case <-kvArrives:
				}
				_, _ = io.WriteString(w, token)
			}))
			defer decode.Close()
			decodeURL, err := url.Parse(decode.URL)
			require.NoError(t, err)
			s := NewProxy(Config{Port: "0", DecoderURL: decodeURL, PrefillTimeout: timeout})
			s.logger = log.Log
			s.decoderProxy = s.createDecoderProxyHandler(decodeURL, false)

			ctx, cancel := context.WithTimeout(t.Context(), concurrentPDTestWait)
			defer cancel()
			// Under a server context the reverse proxy panics with
			// http.ErrAbortHandler when a cancelled stream's body copy fails.
			ctx, summary := withRequestSummary(context.WithValue(ctx, http.ServerContextKey, &http.Server{}))
			body := []byte(`{"model":"m","messages":[],"stream":true}`)
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, bytes.NewReader(body)).WithContext(ctx)
			rec := httptest.NewRecorder()
			before := snapshotStageMetrics(t)
			s.runConcurrentPD(stampFailedStage(rec, summary), req, body, body, prefillHost,
				constants.KVConnectorMooncake, tt.streaming, nil, nil, false)

			require.NoError(t, ctx.Err(), "decode must not wait for the client deadline")
			assert.Equal(t, tt.wantCode, rec.Code, rec.Body.String())
			assert.Equal(t, tt.wantFailStage, rec.Header().Get(routing.FailedStageHeader))
			if tt.wantCode == http.StatusGatewayTimeout {
				assert.Contains(t, rec.Body.String(), "prefill request timed out after 50ms")
				assert.NotContains(t, rec.Body.String(), token)
				held.requireCancelled(t)
			} else {
				assert.Equal(t, token, rec.Body.String())
			}
			var delta stageMetrics
			require.Eventually(t, func() bool {
				delta = snapshotStageMetrics(t).delta(before)
				return delta.prefillCount == 1
			}, concurrentPDTestWait, 10*time.Millisecond, "prefill sample was not recorded")
			assert.Equal(t, tt.wantDelta, delta)
		})
	}
}

// A concurrent P/D request whose client gets the prefill failure records no
// decode duration or decode error. A non-streaming decode that answered the
// client before prefill failed is still recorded.
func TestRunConcurrentPDPrefillFailureDecodeMetrics(t *testing.T) {
	prefillOnly := stageMetrics{prefillCount: 1, prefillErrors: 1}
	tests := []struct {
		name      string
		streaming bool
		// decodeHeaders makes decode send its 200 stream headers before waiting for KV.
		decodeHeaders bool
		// decodeFinishes, when set, is the status decode answers with. Prefill
		// fails only after the decoder proxy has returned.
		decodeFinishes int
		wantCode       int
		wantFailStage  string
		wantDelta      stageMetrics
	}{
		{
			name:     "non_streaming",
			wantCode: http.StatusServiceUnavailable, wantFailStage: routing.StagePrefill, wantDelta: prefillOnly,
		},
		{
			name: "non_streaming_decode_finishes_first", decodeFinishes: http.StatusOK,
			wantCode: http.StatusOK, wantFailStage: routing.StageNone,
			wantDelta: stageMetrics{prefillCount: 1, prefillErrors: 1, decodeCount: 1},
		},
		{
			name: "non_streaming_decode_fails_first", decodeFinishes: http.StatusInternalServerError,
			wantCode: http.StatusInternalServerError, wantFailStage: routing.StageNone,
			wantDelta: stageMetrics{prefillCount: 1, prefillErrors: 1, decodeCount: 1, decodeErrors: 1},
		},
		{
			name: "streaming", streaming: true,
			wantCode: http.StatusServiceUnavailable, wantFailStage: routing.StagePrefill, wantDelta: prefillOnly,
		},
		{
			name: "streaming_decode_headers", streaming: true, decodeHeaders: true,
			wantCode: http.StatusServiceUnavailable, wantFailStage: routing.StagePrefill, wantDelta: prefillOnly,
		},
		{
			name: "streaming_decode_finishes_first", streaming: true, decodeFinishes: http.StatusOK,
			wantCode: http.StatusServiceUnavailable, wantFailStage: routing.StagePrefill, wantDelta: prefillOnly,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			failPrefill := make(chan struct{})
			prefill := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.ReadAll(r.Body)
				select {
				case <-failPrefill:
				case <-r.Context().Done():
					return
				}
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusServiceUnavailable)
				_, _ = io.WriteString(w, `{"object":"error","message":"prefill overloaded"}`)
			}))
			defer prefill.Close()
			decode := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.ReadAll(r.Body)
				if tt.decodeFinishes != 0 {
					w.WriteHeader(tt.decodeFinishes)
					_, _ = io.WriteString(w, "decode answer")
					return
				}
				if tt.decodeHeaders {
					w.Header().Set("Content-Type", "text/event-stream")
					w.WriteHeader(http.StatusOK)
					w.(http.Flusher).Flush()
				}
				close(failPrefill)
				<-r.Context().Done()
			}))
			defer decode.Close()
			decodeURL, err := url.Parse(decode.URL)
			require.NoError(t, err)
			s := NewProxy(Config{Port: "0", DecoderURL: decodeURL})
			s.logger = log.Log
			decoderProxy := s.createDecoderProxyHandler(decodeURL, false)
			s.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				decoderProxy.ServeHTTP(w, r)
				if tt.decodeFinishes != 0 {
					close(failPrefill)
					if !tt.streaming {
						// Return only once the prefill failure has cancelled decode.
						<-r.Context().Done()
					}
				}
			})

			ctx, cancel := context.WithTimeout(t.Context(), concurrentPDTestWait)
			defer cancel()
			ctx, summary := withRequestSummary(context.WithValue(ctx, http.ServerContextKey, &http.Server{}))
			body := []byte(`{"model":"m","messages":[],"stream":true}`)
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, bytes.NewReader(body)).WithContext(ctx)
			rec := httptest.NewRecorder()
			before := snapshotStageMetrics(t)
			s.runConcurrentPD(stampFailedStage(rec, summary), req, body, body,
				strings.TrimPrefix(prefill.URL, "http://"), constants.KVConnectorMooncake, tt.streaming, nil, nil, false)

			require.NoError(t, ctx.Err(), "decode must not wait for the client deadline")
			assert.Equal(t, tt.wantCode, rec.Code, rec.Body.String())
			assert.Equal(t, tt.wantFailStage, rec.Header().Get(routing.FailedStageHeader))
			var delta stageMetrics
			require.Eventually(t, func() bool {
				delta = snapshotStageMetrics(t).delta(before)
				return delta.prefillCount == 1
			}, concurrentPDTestWait, 10*time.Millisecond, "prefill sample was not recorded")
			assert.Equal(t, tt.wantDelta, delta)
		})
	}
}

const concurrentPDTestWait = 5 * time.Second

// heldPrefill is a prefill backend that holds its request until the request
// context ends and records that it was cancelled.
type heldPrefill struct {
	server    *httptest.Server
	started   chan struct{}
	cancelled atomic.Bool
}

func newHeldPrefill(t *testing.T) *heldPrefill {
	t.Helper()
	p := &heldPrefill{started: make(chan struct{})}
	p.server = httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
		// net/http only watches for a closed connection once the body is consumed.
		_, _ = io.ReadAll(r.Body)
		close(p.started)
		<-r.Context().Done()
		p.cancelled.Store(true)
	}))
	t.Cleanup(p.server.Close)
	return p
}

func (p *heldPrefill) host() string {
	return strings.TrimPrefix(p.server.URL, "http://")
}

// requireCancelled waits for the backend to observe the cancelled connection,
// which net/http reports asynchronously.
func (p *heldPrefill) requireCancelled(t *testing.T) {
	t.Helper()
	require.Eventually(t, p.cancelled.Load, concurrentPDTestWait, 10*time.Millisecond,
		"prefill backend did not observe the cancellation")
}

// runConcurrentPDAgainst runs runConcurrentPD with a prefill backend that never
// responds and returns the stage metrics delta once the prefill duration sample,
// the last metric the prefill goroutine records, has been observed. wantPanic is
// the value the call is expected to panic with; nil for a normal return.
func runConcurrentPDAgainst(ctx context.Context, t *testing.T, prefill *heldPrefill, decoder http.Handler, wantPanic any) stageMetrics {
	t.Helper()
	decoderURL, err := url.Parse("http://decoder:8000")
	require.NoError(t, err)
	s := NewProxy(Config{Port: "0", DecoderURL: decoderURL})
	s.logger = log.Log
	s.decoderProxy = decoder

	body := []byte(`{"model":"m","messages":[]}`)
	req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, bytes.NewReader(body)).WithContext(ctx)
	before := snapshotStageMetrics(t)
	func() {
		defer func() { require.Equal(t, wantPanic, recover()) }()
		s.runConcurrentPD(httptest.NewRecorder(), req, body, body, prefill.host(), constants.KVConnectorMooncake, false, nil, nil, false)
	}()

	prefill.requireCancelled(t)
	var delta stageMetrics
	require.Eventually(t, func() bool {
		delta = snapshotStageMetrics(t).delta(before)
		return delta.prefillCount == 1
	}, concurrentPDTestWait, 10*time.Millisecond, "prefill sample was not recorded")
	return delta
}

// A decode that fails ends the request, so prefill is cancelled rather than
// left to run the whole prompt.
func TestRunConcurrentPDDecodeFailureCancelsPrefill(t *testing.T) {
	prefill := newHeldPrefill(t)
	decoder := http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		<-prefill.started
		w.WriteHeader(http.StatusInternalServerError)
	})

	delta := runConcurrentPDAgainst(context.Background(), t, prefill, decoder, nil)
	assert.Equal(t, stageMetrics{prefillCount: 1, decodeCount: 1, decodeErrors: 1}, delta)
}

// A decode that aborts after sending headers (the reverse proxy panics with
// http.ErrAbortHandler) cancels prefill.
func TestRunConcurrentPDDecodeAbortCancelsPrefill(t *testing.T) {
	prefill := newHeldPrefill(t)
	decoder := http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		<-prefill.started
		w.WriteHeader(http.StatusOK)
		panic(http.ErrAbortHandler)
	})

	delta := runConcurrentPDAgainst(context.Background(), t, prefill, decoder, http.ErrAbortHandler)
	assert.Equal(t, stageMetrics{prefillCount: 1, decodeCount: 1, decodeErrors: 1}, delta)
}

// A prefill cancelled because the client left is not a prefill error.
func TestRunConcurrentPDClientCancelIsNotPrefillError(t *testing.T) {
	prefill := newHeldPrefill(t)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	decoder := http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		<-prefill.started
		cancel()
		w.WriteHeader(http.StatusOK)
	})

	delta := runConcurrentPDAgainst(ctx, t, prefill, decoder, nil)
	assert.Equal(t, stageMetrics{prefillCount: 1, decodeCount: 1}, delta)
}

// A prefill that outlives a successful decode by more than the grace period
// is cancelled.
func TestRunConcurrentPDGraceCancelsPrefill(t *testing.T) {
	previous := concurrentPrefillGrace
	concurrentPrefillGrace = 50 * time.Millisecond
	t.Cleanup(func() { concurrentPrefillGrace = previous })

	prefill := newHeldPrefill(t)
	decoder := http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		<-prefill.started
		w.WriteHeader(http.StatusOK)
	})

	delta := runConcurrentPDAgainst(context.Background(), t, prefill, decoder, nil)
	assert.Equal(t, stageMetrics{prefillCount: 1, decodeCount: 1}, delta)
}

func TestServePrefillRejectsOversizedResponse(t *testing.T) {
	for _, tc := range []struct {
		name, path string
		declared   bool
	}{
		{"http_content_length", reqcommon.PathChatCompletions, true},
		{"http_chunked", reqcommon.PathChatCompletions, false},
		{"grpc_content_length", vllmpb.Inference_Generate_FullMethodName, true},
		{"grpc_chunked", vllmpb.Inference_Generate_FullMethodName, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			pw := &bufferedResponseWriter{}
			req := httptest.NewRequest(http.MethodPost, tc.path, nil)
			h := http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				if tc.declared {
					w.Header().Set("Content-Length", strconv.Itoa(reqcommon.MaxPrefillResponseBytes+1))
				}
				w.WriteHeader(http.StatusServiceUnavailable)
				if !tc.declared {
					_, _ = w.Write(make([]byte, reqcommon.MaxPrefillResponseBytes))
				}
				_, err := w.Write([]byte("x"))
				if err != nil {
					panic(http.ErrAbortHandler)
				}
			})
			err := servePrefill(h, pw, req)
			require.ErrorIs(t, err, errPrefillResponseTooLarge)
			require.Empty(t, pw.bodyBytes())
			if isVLLMGRPCRequest(req) {
				outcome, extractErr := extractVLLMPrefillFinishInfo(pw, err, false)
				require.ErrorIs(t, extractErr, errPrefillResponseTooLarge)
				require.False(t, outcome.relayError)
			}
		})
	}
}

func TestRunConcurrentPDDiscardsSuccessfulHTTPPrefill(t *testing.T) {
	for _, streaming := range []bool{false, true} {
		t.Run("streaming_"+strconv.FormatBool(streaming), func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), concurrentPDTestWait)
			defer cancel()
			decodeURL, err := url.Parse("http://decoder:8000")
			require.NoError(t, err)
			s := NewProxy(Config{DecoderURL: decodeURL})
			s.allowlistValidator = &AllowlistValidator{}
			prefilled := make(chan struct{})
			s.prefillerProxies.Add("prefill:8000", http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				defer close(prefilled)
				w.Header().Set("Content-Length", strconv.Itoa(reqcommon.MaxPrefillResponseBytes+1))
				w.WriteHeader(http.StatusOK)
				_, writeErr := w.Write([]byte("x"))
				assert.NoError(t, writeErr)
				assert.Empty(t, w.(*bufferedResponseWriter).bodyBytes())
				n, writeErr := w.Write(make([]byte, reqcommon.MaxPrefillResponseBytes))
				assert.NoError(t, writeErr)
				assert.Equal(t, reqcommon.MaxPrefillResponseBytes, n)
			}))
			s.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				select {
				case <-prefilled:
					_, _ = io.WriteString(w, "decode")
				case <-r.Context().Done():
				}
			})
			rec := httptest.NewRecorder()
			req := httptest.NewRequestWithContext(ctx, http.MethodPost, reqcommon.PathSGLangGenerate, nil)
			s.runConcurrentPD(rec, req, nil, nil, "prefill:8000", constants.KVConnectorSGLang, streaming, nil, nil, false)
			require.NoError(t, ctx.Err())
			require.Equal(t, http.StatusOK, rec.Code)
			require.Equal(t, "decode", rec.Body.String())
		})
	}
}

func TestRunConcurrentPDRejectsOversizedHTTPError(t *testing.T) {
	for _, streaming := range []bool{false, true} {
		t.Run("streaming_"+strconv.FormatBool(streaming), func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), concurrentPDTestWait)
			defer cancel()
			started := make(chan struct{})
			decode := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				close(started)
				<-r.Context().Done()
			}))
			defer decode.Close()
			decodeURL, err := url.Parse(decode.URL)
			require.NoError(t, err)
			s := NewProxy(Config{DecoderURL: decodeURL})
			s.allowlistValidator = &AllowlistValidator{}
			s.decoderProxy = s.createDecoderProxyHandler(decodeURL, false)
			s.prefillerProxies.Add("prefill:8000", http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				select {
				case <-started:
				case <-r.Context().Done():
					return
				}
				w.Header().Set("Content-Length", strconv.Itoa(reqcommon.MaxPrefillResponseBytes+1))
				w.WriteHeader(http.StatusBadRequest)
				_, _ = io.WriteString(w, "upstream")
			}))
			rec := httptest.NewRecorder()
			req := httptest.NewRequestWithContext(ctx, http.MethodPost, reqcommon.PathSGLangGenerate, nil)
			s.runConcurrentPD(rec, req, nil, nil, "prefill:8000", constants.KVConnectorSGLang, streaming, nil, nil, false)
			require.NoError(t, ctx.Err())
			require.Equal(t, http.StatusBadGateway, rec.Code)
			require.NotContains(t, rec.Body.String(), "upstream")
		})
	}
}

func TestConcurrentPDNonStreamingUsageHoldWriteFailure(t *testing.T) {
	const (
		prefillHost        = "prefill:8000"
		decodeBody         = `{"id":"chatcmpl-test","object":"chat.completion","choices":[],"usage":{"prompt_tokens":64,"completion_tokens":1,"total_tokens":65,"prompt_tokens_details":{"cached_tokens":49}}}`
		prefillUsage       = `{"usage":{"prompt_tokens":64,"completion_tokens":1,"total_tokens":65,"prompt_tokens_details":{"cached_tokens":7}}}`
		prefillCreatedOnly = `{"usage":{"prompt_tokens":64,"completion_tokens":1,"total_tokens":65,"prompt_tokens_details":{"created_cache_tokens":57}}}`
	)

	for _, tc := range []struct {
		name            string
		prefillResponse string
	}{
		{name: "without_prefill_usage", prefillResponse: `{}`},
		{name: "with_prefill_cached_tokens", prefillResponse: prefillUsage},
		{name: "with_prefill_created_cache_tokens_only", prefillResponse: prefillCreatedOnly},
	} {
		t.Run(tc.name, func(t *testing.T) {
			spans := recordSpans(t)
			before := snapshotStageMetrics(t)

			var summary *requestSummary
			synctest.Test(t, func(t *testing.T) {
				ctx, sSummary := withRequestSummary(t.Context())
				summary = sSummary
				prefillReady, decodeReady := make(chan struct{}), make(chan struct{})

				s := NewProxy(Config{Port: "0", DecoderURL: &url.URL{Host: "decode:8000"}})
				s.logger = log.Log
				s.prefillerProxies.Add(prefillHost, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
					<-prefillReady
					w.Header().Set("Content-Type", "application/json")
					_, _ = io.WriteString(w, tc.prefillResponse)
				}))
				s.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
					<-decodeReady
					w.Header().Set("Content-Type", "application/json")
					_, err := io.WriteString(w, decodeBody)
					require.NoError(t, err)
				})

				req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, nil).WithContext(ctx)
				body := []byte(`{"model":"m"}`)
				done := make(chan struct{})
				go func() {
					defer close(done)
					s.runConcurrentPD(errWriter{}, req, body, body, prefillHost, constants.KVConnectorMooncake, false, nil, nil, true)
				}()

				close(prefillReady)
				synctest.Wait()
				close(decodeReady)
				<-done
			})

			require.Equal(t, routing.StageDecode, summary.failedStageMarker())
			require.Equal(t, stageMetrics{prefillCount: 1, decodeCount: 1, decodeErrors: 1}, snapshotStageMetrics(t).delta(before))
			decodeSpan := newSpanTree(t, spans.Ended()).span(t, "decode")
			require.Equal(t, otelcodes.Error, decodeSpan.Status().Code)
		})
	}
}

// TestMessagesReportsPrefillCacheCounts covers the usage of /v1/messages, whose
// cache counts are split from input_tokens. Decode counts the KV it loads as
// its own cache reads, so the client must see the prefill counts, in a JSON
// reply and in both streamed events that carry usage.
func TestMessagesReportsPrefillCacheCounts(t *testing.T) {
	const (
		prefillHost  = "prefill:8000"
		decodeUsage  = `{"input_tokens":0,"output_tokens":4,"cache_read_input_tokens":318,"cache_creation_input_tokens":0}`
		readUsage    = `{"input_tokens":302,"output_tokens":1,"cache_read_input_tokens":16}`
		readAndWrite = `{"input_tokens":62,"output_tokens":1,"cache_read_input_tokens":16,"cache_creation_input_tokens":240}`
	)
	readWant := map[string]any{"input_tokens": 302.0, "output_tokens": 4.0, "cache_read_input_tokens": 16.0, "cache_creation_input_tokens": 0.0}
	readAndWriteWant := map[string]any{"input_tokens": 62.0, "output_tokens": 4.0, "cache_read_input_tokens": 16.0, "cache_creation_input_tokens": 240.0}

	for _, tc := range []struct {
		connector    string
		handle       func(s *Server, w http.ResponseWriter, r *http.Request)
		prefillUsage string
		want         map[string]any
	}{
		{
			connector: constants.KVConnectorNIXLV2,
			handle: func(s *Server, w http.ResponseWriter, r *http.Request) {
				s.handleNIXLV2(w, r, prefillHost, p2pRouting{}, reqcommon.APITypeMessages)
			},
			prefillUsage: readAndWrite,
			want:         readAndWriteWant,
		},
		{
			connector: constants.KVConnectorSharedStorage,
			handle: func(s *Server, w http.ResponseWriter, r *http.Request) {
				s.handleSharedStorage(w, r, prefillHost, reqcommon.APITypeMessages)
			},
			prefillUsage: readAndWrite,
			want:         readAndWriteWant,
		},
		{
			connector: constants.KVConnectorOffloading,
			handle: func(s *Server, w http.ResponseWriter, r *http.Request) {
				s.handleP2P(w, r, prefillHost, p2pRouting{prefill: &p2pPeer{host: "prefill", port: p2pConnectorPort}}, reqcommon.APITypeMessages)
			},
			prefillUsage: readAndWrite,
			want:         readAndWriteWant,
		},
		{
			connector: constants.KVConnectorMooncake,
			handle: func(s *Server, w http.ResponseWriter, r *http.Request) {
				s.mooncakeEngineIDs.Add(prefillHost, map[string]string{"0": "engine"})
				s.handleMooncake(w, r, prefillHost, p2pRouting{}, reqcommon.APITypeMessages)
			},
			prefillUsage: readUsage,
			want:         readWant,
		},
	} {
		for _, streaming := range []bool{false, true} {
			t.Run(tc.connector+"/streaming="+strconv.FormatBool(streaming), func(t *testing.T) {
				synctest.Test(t, func(t *testing.T) {
					s := NewProxy(Config{DecoderURL: &url.URL{Scheme: "http", Host: "decode:8000"}, KVConnector: tc.connector})
					s.prefillerProxies.Add(prefillHost, statusHandler(http.StatusOK,
						`{"kv_transfer_params":{"remote_block_ids":[1]},"usage":`+tc.prefillUsage+`}`))
					s.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
						// Mooncake runs prefill concurrently and applies its counts
						// only once it is done.
						synctest.Wait()
						if !streaming {
							w.Header().Set("Content-Type", reqcommon.ContentTypeJSON)
							_, _ = io.WriteString(w, `{"type":"message","usage":`+decodeUsage+`}`)
							return
						}
						w.Header().Set("Content-Type", eventStreamContentType)
						_, _ = io.WriteString(w, "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":"+decodeUsage+"}}\n\n"+
							"event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":"+decodeUsage+"}\n\n"+
							"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n")
					})

					body := `{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"stream":` + strconv.FormatBool(streaming) + `}`
					rec := httptest.NewRecorder()
					tc.handle(s, rec, httptest.NewRequestWithContext(t.Context(), http.MethodPost, reqcommon.PathMessages, strings.NewReader(body)))
					require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())

					documents := []string{rec.Body.String()}
					wantBlocks := 1
					if streaming {
						documents = strings.Split(rec.Body.String(), "\n")
						wantBlocks = 2
					}
					var blocks []map[string]any
					for _, document := range documents {
						var event map[string]any
						if json.Unmarshal([]byte(strings.TrimPrefix(document, reqcommon.SSEDataPrefix)), &event) != nil {
							continue
						}
						if block, ok := usage.UsageBlock(event); ok {
							blocks = append(blocks, block)
						}
					}
					require.Len(t, blocks, wantBlocks, rec.Body.String())
					for _, block := range blocks {
						require.Equal(t, tc.want, block)
					}
				})
			})
		}
	}
}
