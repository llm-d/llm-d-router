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
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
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
