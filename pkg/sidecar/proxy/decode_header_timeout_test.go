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
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
)

const testDecodeHeaderTimeout = 100 * time.Millisecond

type roundTripperFunc func(*http.Request) (*http.Response, error)

func (f roundTripperFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

// decodeRequest returns a decode request whose headers must arrive within d.
func decodeRequest(ctx context.Context, d time.Duration) *http.Request {
	return httptest.NewRequestWithContext(withDecodeHeaderTimeout(ctx, d), http.MethodPost, reqcommon.PathChatCompletions, nil)
}

// heldHeaders stands in for a decoder that never sends its response headers:
// it returns when the request's context ends, with the context's cause, as
// http.Transport does.
func heldHeaders(r *http.Request) (*http.Response, error) {
	<-r.Context().Done()
	return nil, context.Cause(r.Context())
}

func TestHeaderTimeoutTransportHeldHeaders(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		tr := headerTimeoutTransport{next: roundTripperFunc(heldHeaders)}
		start := time.Now()
		resp, err := tr.RoundTrip(decodeRequest(t.Context(), testDecodeHeaderTimeout))
		if resp != nil {
			_ = resp.Body.Close()
		}
		require.ErrorIs(t, err, errDecodeHeaderTimeout)
		assert.Equal(t, testDecodeHeaderTimeout, time.Since(start))
	})
}

// A caller that goes away as the timer fires is not a decode timeout, so it is
// not charged to the decode endpoint.
func TestHeaderTimeoutTransportCallerGoneAtTimeout(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		tr := headerTimeoutTransport{next: roundTripperFunc(func(r *http.Request) (*http.Response, error) {
			resp, err := heldHeaders(r)
			// The timer has fired; the client disconnects before RoundTrip returns.
			cancel()
			return resp, err
		})}
		resp, err := tr.RoundTrip(decodeRequest(ctx, testDecodeHeaderTimeout))
		if resp != nil {
			_ = resp.Body.Close()
		}
		require.ErrorIs(t, err, context.Canceled)
		assert.NotErrorIs(t, err, errDecodeHeaderTimeout)
	})
}

// Only the wait for the response headers is bounded: a body that arrives after
// the timeout, and headers that take longer than it on a request without a
// timeout, still complete.
func TestHeaderTimeoutTransportBoundsOnlyHeaders(t *testing.T) {
	tests := []struct {
		name        string
		timeout     time.Duration
		headerDelay time.Duration
		bodyDelay   time.Duration
	}{
		{name: "slow_body_after_timely_headers", timeout: testDecodeHeaderTimeout, bodyDelay: 10 * testDecodeHeaderTimeout},
		{name: "no_timeout_set", headerDelay: 10 * testDecodeHeaderTimeout},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				// The decoder sends its headers after headerDelay and its body
				// after a further bodyDelay; a canceled request ends either wait.
				tr := headerTimeoutTransport{next: roundTripperFunc(func(r *http.Request) (*http.Response, error) {
					select {
					case <-r.Context().Done():
						return nil, context.Cause(r.Context())
					case <-time.After(tt.headerDelay):
					}
					pr, pw := io.Pipe()
					go func() {
						select {
						case <-r.Context().Done():
							pw.CloseWithError(context.Cause(r.Context()))
						case <-time.After(tt.bodyDelay):
							_, _ = io.WriteString(pw, "data: [DONE]\n\n")
							_ = pw.Close()
						}
					}()
					return &http.Response{StatusCode: http.StatusOK, Header: http.Header{}, Body: pr, Request: r}, nil
				})}

				resp, err := tr.RoundTrip(decodeRequest(t.Context(), tt.timeout))
				require.NoError(t, err)
				body, err := io.ReadAll(resp.Body)
				require.NoError(t, resp.Body.Close())
				require.NoError(t, err)
				assert.Equal(t, "data: [DONE]\n\n", string(body))
			})
		})
	}
}

// Only a streaming HTTP decode without chunking waits for its headers under the
// timeout. A non-streaming server sends its headers after generating, a gRPC
// server can hold them until its first message, and chunked decode sends each
// chunk without streaming.
func TestDecodeHeaderTimeoutFor(t *testing.T) {
	tests := []struct {
		name        string
		streaming   bool
		contentType string
		chunkSize   int
		want        time.Duration
	}{
		{name: "streaming_http", streaming: true, contentType: "application/json", want: testDecodeHeaderTimeout},
		{name: "non_streaming_http", contentType: "application/json"},
		{name: "streaming_grpc", streaming: true, contentType: "application/grpc"},
		{name: "streaming_chunked_decode", streaming: true, contentType: "application/json", chunkSize: 16},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := NewProxy(Config{Port: "0", DecodeHeaderTimeout: testDecodeHeaderTimeout, DecodeChunkSize: tt.chunkSize})
			r := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, nil)
			r.Header.Set(reqcommon.HeaderContentType, tt.contentType)

			assert.Equal(t, tt.want, s.decodeHeaderTimeoutFor(r, tt.streaming))
		})
	}
}

// The connectors that send decode on its own, before or after prefill, bound
// the wait for its response headers. A decoder that accepts a streaming request
// and never sends them gets the client a 504 marked as a decode failure. The
// non-streaming rows run with a 1ns timeout, so they would answer 504 if the
// timer were armed for them.
func TestSequentialConnectorsDecodeHeaderTimeout(t *testing.T) {
	sharedStorage := func(s *Server, w http.ResponseWriter, r *http.Request, prefillHost string) {
		s.handleSharedStorage(w, r, prefillHost, reqcommon.APITypeChatCompletions)
	}
	offloading := func(s *Server, w http.ResponseWriter, r *http.Request, prefillHost string) {
		p2p := p2pRouting{prefill: &p2pPeer{host: "10.0.0.1", port: 7777}}
		s.handleP2P(w, r, prefillHost, p2p, reqcommon.APITypeChatCompletions)
	}
	afterPrefill := stageMetrics{prefillCount: 1, decodeCount: 1}
	afterPrefillFailed := stageMetrics{prefillCount: 1, decodeCount: 1, decodeErrors: 1}

	tests := []struct {
		name        string
		serve       func(s *Server, w http.ResponseWriter, r *http.Request, prefillHost string)
		stream      bool
		decodeFirst bool
		// headersIn is how the decoder answers: held headers when false.
		headersIn bool
		timeout   time.Duration
		wantCode  int
		wantStage string
		wantDelta stageMetrics
	}{
		{name: "shared_storage_held", serve: sharedStorage, stream: true, timeout: 10 * time.Millisecond,
			wantCode: http.StatusGatewayTimeout, wantStage: routing.StageDecode, wantDelta: afterPrefillFailed},
		{name: "shared_storage_decode_first_held", serve: sharedStorage, stream: true, decodeFirst: true, timeout: 10 * time.Millisecond,
			wantCode: http.StatusGatewayTimeout, wantStage: routing.StageDecode, wantDelta: stageMetrics{decodeCount: 1, decodeErrors: 1}},
		{name: "offloading_held", serve: offloading, stream: true, timeout: 10 * time.Millisecond,
			wantCode: http.StatusGatewayTimeout, wantStage: routing.StageDecode, wantDelta: afterPrefillFailed},
		{name: "shared_storage_headers_in_time", serve: sharedStorage, stream: true, headersIn: true, timeout: time.Minute,
			wantCode: http.StatusOK, wantStage: routing.StageNonePrefilled, wantDelta: afterPrefill},
		{name: "offloading_headers_in_time", serve: offloading, stream: true, headersIn: true, timeout: time.Minute,
			wantCode: http.StatusOK, wantStage: routing.StageNonePrefilled, wantDelta: afterPrefill},
		{name: "shared_storage_non_streaming", serve: sharedStorage, headersIn: true, timeout: time.Nanosecond,
			wantCode: http.StatusOK, wantStage: routing.StageNonePrefilled, wantDelta: afterPrefill},
		{name: "offloading_non_streaming", serve: offloading, headersIn: true, timeout: time.Nanosecond,
			wantCode: http.StatusOK, wantStage: routing.StageNonePrefilled, wantDelta: afterPrefill},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			prefill := httptest.NewServer(statusHandler(http.StatusOK, `{"kv_transfer_params":{}}`))
			defer prefill.Close()
			prefillURL, err := url.Parse(prefill.URL)
			require.NoError(t, err)
			// The decoder holds its headers until the sidecar cancels the request.
			decoder := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				if !tt.headersIn {
					<-r.Context().Done()
					return
				}
				_, _ = io.WriteString(w, "data: [DONE]\n\n")
			}))
			defer decoder.Close()
			decoderURL, err := url.Parse(decoder.URL)
			require.NoError(t, err)

			s := NewProxy(Config{Port: "0", DecoderURL: decoderURL, DecodeHeaderTimeout: tt.timeout})
			s.logger = log.Log
			s.decoderProxy = s.createDecoderProxyHandler(decoderURL, false)

			before := snapshotStageMetrics(t)
			body := textChatBody()
			body[reqcommon.FieldStream] = tt.stream
			if tt.decodeFirst {
				body[reqcommon.FieldCacheHitThreshold] = 0.5
			}
			req := chatRequest(t, body)
			// The deadline ends the request only if the header timeout never fires.
			reqCtx, cancel := context.WithTimeout(context.WithValue(req.Context(), http.ServerContextKey, &http.Server{}), 10*time.Second)
			defer cancel()
			ctx, summary := withRequestSummary(reqCtx)
			rw := httptest.NewRecorder()
			tt.serve(s, stampFailedStage(rw, summary), req.WithContext(ctx), prefillURL.Host)

			assert.Equal(t, tt.wantCode, rw.Code, rw.Body.String())
			assert.Equal(t, tt.wantStage, rw.Header().Get(routing.FailedStageHeader))
			assert.Equal(t, tt.wantDelta, snapshotStageMetrics(t).delta(before))
			if tt.wantCode == http.StatusGatewayTimeout {
				assert.Contains(t, rw.Body.String(), "decode response headers timed out after 10ms")
			} else {
				assert.Contains(t, rw.Body.String(), "data: [DONE]")
			}
		})
	}
}
