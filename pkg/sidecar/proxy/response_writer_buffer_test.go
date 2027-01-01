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
	"bufio"
	"context"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/felixge/httpsnoop"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/contrib/instrumentation/net/http/otelhttp"
	"sigs.k8s.io/controller-runtime/pkg/log"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
)

type gatedWriteListener struct {
	net.Listener
	startOnce    sync.Once
	start        chan struct{}
	done         chan struct{}
	writeErr     error
	doneObserved atomic.Bool
	timedOut     atomic.Bool
}

func (l *gatedWriteListener) Accept() (net.Conn, error) {
	conn, err := l.Listener.Accept()
	if err != nil {
		return nil, err
	}
	return &gatedWriteConn{Conn: conn, listener: l}, nil
}

type gatedWriteConn struct {
	net.Conn
	listener *gatedWriteListener
	once     sync.Once
}

func (c *gatedWriteConn) Write(p []byte) (int, error) {
	c.once.Do(func() {
		c.listener.startOnce.Do(func() { close(c.listener.start) })
		select {
		case <-c.listener.done:
			c.listener.doneObserved.Store(true)
		case <-time.After(3 * time.Second):
			c.listener.timedOut.Store(true)
		}
	})
	if c.listener.writeErr != nil {
		return 0, c.listener.writeErr
	}
	return c.Conn.Write(p)
}

type flushingCommitRecorder struct {
	*commitRecorder
	flushOnce sync.Once
	flushed   chan struct{}
}

func (r *flushingCommitRecorder) Flush() {
	r.commitRecorder.Flush()
	r.flushOnce.Do(func() {
		if r.flushed != nil {
			close(r.flushed)
		}
	})
}

func newStreamingDecodeFirstRequest(ctx context.Context, frontURL string) (*http.Request, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, frontURL+reqcommon.PathChatCompletions, strings.NewReader(streamingDecodeFirstBody))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set(routing.PrefillEndpointHeader, "127.0.0.1:8000")
	return req, nil
}

func writeConfiguredTrailers(w http.ResponseWriter, announce, unannounced bool) {
	if announce {
		w.Header().Add("X-A", "one")
		w.Header().Add("X-A", "dup")
		w.Header().Add("X-A", "dup")
		w.Header().Add("X-A", "two")
	}
	if unannounced {
		w.Header().Add(http.TrailerPrefix+"X-B", "extra-1")
		w.Header().Add(http.TrailerPrefix+"X-B", "extra-2")
	}
}

func assertWireTrailers(t *testing.T, res *http.Response, announce, unannounced bool) {
	t.Helper()
	require.Empty(t, res.Header.Values("X-A"))
	require.Empty(t, res.Header.Values("X-B"))
	require.Empty(t, res.Header.Values(http.TrailerPrefix+"X-A"))
	require.Empty(t, res.Header.Values(http.TrailerPrefix+"X-B"))
	if announce {
		require.Equal(t, []string{"one", "dup", "dup", "two"}, res.Trailer.Values("X-A"))
	} else {
		require.Empty(t, res.Trailer.Values("X-A"))
	}
	if unannounced {
		require.Equal(t, []string{"extra-1", "extra-2"}, res.Trailer.Values("X-B"))
	} else {
		require.Empty(t, res.Trailer.Values("X-B"))
	}
}

func TestResponseWriterWithBuffer_StreamingWireTrailers(t *testing.T) {
	const body = "data: {}\n\ndata: {}\n\n"
	tests := []struct {
		name        string
		status      int
		announce    bool
		unannounced bool
	}{
		{name: "ok_announced_only", status: http.StatusOK, announce: true},
		{name: "ok_unannounced_only", status: http.StatusOK, unannounced: true},
		{name: "ok_mixed_multi_value", status: http.StatusOK, announce: true, unannounced: true},
		{name: "error_announced_only", status: http.StatusServiceUnavailable, announce: true},
		{name: "error_unannounced_only", status: http.StatusServiceUnavailable, unannounced: true},
		{name: "error_mixed_multi_value", status: http.StatusServiceUnavailable, announce: true, unannounced: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			start := make(chan struct{})
			done := make(chan struct{})
			var backendSawStart atomic.Bool
			backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				if tt.announce {
					w.Header().Add("Trailer", "X-A")
				}
				w.WriteHeader(tt.status)
				_, _ = io.WriteString(w, body)
				w.(http.Flusher).Flush()
				select {
				case <-start:
					backendSawStart.Store(true)
				case <-r.Context().Done():
					return
				case <-time.After(3 * time.Second):
					return
				}
				writeConfiguredTrailers(w, tt.announce, tt.unannounced)
			}))
			defer backend.Close()

			decodeURL, err := url.Parse(backend.URL)
			require.NoError(t, err)
			srv := NewProxy(Config{DecoderURL: decodeURL, KVConnector: constants.KVConnectorSharedStorage})
			srv.logger = log.Log
			srv.allowlistValidator = &AllowlistValidator{}

			front := httptest.NewUnstartedServer(srv.createRoutes())
			listener := &gatedWriteListener{Listener: front.Listener, start: start, done: done}
			front.Listener = listener
			rp := srv.decoderProxy
			var closeDone sync.Once
			srv.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				defer closeDone.Do(func() { close(done) })
				rp.ServeHTTP(w, r)
			})
			front.Start()
			defer front.Close()

			req, err := newStreamingDecodeFirstRequest(t.Context(), front.URL)
			require.NoError(t, err)
			res, err := front.Client().Do(req)
			require.NoError(t, err)
			gotBody, err := io.ReadAll(res.Body)
			_ = res.Body.Close()
			require.NoError(t, err)

			require.True(t, backendSawStart.Load(), "backend did not observe downstream write start")
			require.True(t, listener.doneObserved.Load(), "downstream write gate did not observe decoder exit")
			require.False(t, listener.timedOut.Load(), "downstream write gate timed out")
			require.Equal(t, tt.status, res.StatusCode)
			require.Equal(t, body, string(gotBody))
			assertWireTrailers(t, res, tt.announce, tt.unannounced)
		})
	}
}

func TestResponseWriterWithBuffer_StreamingShortSingleEventTrailers(t *testing.T) {
	const body = "data: {}\n\n"
	tests := []struct {
		name        string
		status      int
		announce    bool
		unannounced bool
	}{
		{name: "ok_announced_only", status: http.StatusOK, announce: true},
		{name: "ok_unannounced_only", status: http.StatusOK, unannounced: true},
		{name: "ok_mixed_multi_value", status: http.StatusOK, announce: true, unannounced: true},
		{name: "error_announced_only", status: http.StatusServiceUnavailable, announce: true},
		{name: "error_unannounced_only", status: http.StatusServiceUnavailable, unannounced: true},
		{name: "error_mixed_multi_value", status: http.StatusServiceUnavailable, announce: true, unannounced: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				if tt.announce {
					w.Header().Add("Trailer", "X-A")
				}
				w.WriteHeader(tt.status)
				_, _ = io.WriteString(w, body)
				// Force chunked encoding so unannounced http.TrailerPrefix trailers are emitted on the wire.
				if !tt.announce {
					w.(http.Flusher).Flush()
				}
				writeConfiguredTrailers(w, tt.announce, tt.unannounced)
			}))
			defer backend.Close()

			decodeURL, err := url.Parse(backend.URL)
			require.NoError(t, err)
			srv := NewProxy(Config{DecoderURL: decodeURL, KVConnector: constants.KVConnectorSharedStorage})
			srv.logger = log.Log
			srv.allowlistValidator = &AllowlistValidator{}

			front := httptest.NewServer(srv.createRoutes())
			defer front.Close()

			req, err := newStreamingDecodeFirstRequest(t.Context(), front.URL)
			require.NoError(t, err)
			res, err := front.Client().Do(req)
			require.NoError(t, err)
			gotBody, err := io.ReadAll(res.Body)
			_ = res.Body.Close()
			require.NoError(t, err)

			require.Equal(t, tt.status, res.StatusCode)
			require.Equal(t, body, string(gotBody))
			assertWireTrailers(t, res, tt.announce, tt.unannounced)
		})
	}
}

func TestResponseWriterWithBuffer_ConcurrentTrailerRace(t *testing.T) {
	wireCases := []struct {
		name   string
		status int
	}{
		{name: "wire_ok", status: http.StatusOK},
		{name: "wire_error", status: http.StatusServiceUnavailable},
	}

	for _, tt := range wireCases {
		t.Run(tt.name, func(t *testing.T) {
			const body = "data: {}\n\ndata: {}\n\n"
			backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				w.Header().Add("Trailer", "X-A")
				w.WriteHeader(tt.status)
				_, _ = io.WriteString(w, body)
				w.(http.Flusher).Flush()
				writeConfiguredTrailers(w, true, true)
			}))
			defer backend.Close()

			decodeURL, err := url.Parse(backend.URL)
			require.NoError(t, err)
			srv := NewProxy(Config{DecoderURL: decodeURL, KVConnector: constants.KVConnectorSharedStorage})
			srv.logger = log.Log
			srv.allowlistValidator = &AllowlistValidator{}

			front := httptest.NewServer(srv.createRoutes())
			defer front.Close()

			for range 16 {
				req, err := newStreamingDecodeFirstRequest(t.Context(), front.URL)
				require.NoError(t, err)
				res, err := front.Client().Do(req)
				require.NoError(t, err)
				gotBody, err := io.ReadAll(res.Body)
				_ = res.Body.Close()
				require.NoError(t, err)

				require.Equal(t, tt.status, res.StatusCode)
				require.Equal(t, body, string(gotBody))
				assertWireTrailers(t, res, true, true)
			}
		})
	}

	t.Run("retained_header_and_concurrent_trailers", func(t *testing.T) {
		for range 50 {
			rec := httptest.NewRecorder()
			bw := newResponseWriterWithBuffer(rec)
			retained := bw.Header()
			retained["X-Initial"] = []string{"keep"}
			retained.Add("Trailer", "X-A")
			bw.WriteHeader(http.StatusOK)
			_, err := bw.Write([]byte("data: {}\n\n"))
			require.NoError(t, err)

			start := make(chan struct{})
			var wg sync.WaitGroup
			wg.Add(1)
			go func() {
				defer wg.Done()
				<-start
				// Mutate the retained pre-status Header() map and slice elements
				// while also writing post-status trailers concurrently with flush.
				retained["X-Initial"][0] = "corrupted"
				retained.Set("X-After", "mutated")
				writeConfiguredTrailers(bw, true, true)
			}()

			close(start)
			require.NoError(t, bw.flushBufferAndGoDirect())
			wg.Wait()
			bw.flushTrailers()
			bw.flushTrailers()

			res := rec.Result()
			gotBody, err := io.ReadAll(res.Body)
			_ = res.Body.Close()
			require.NoError(t, err)

			require.Equal(t, http.StatusOK, res.StatusCode)
			require.Equal(t, "data: {}\n\n", string(gotBody))
			require.Equal(t, []string{"keep"}, res.Header.Values("X-Initial"))
			require.Empty(t, res.Header.Values("X-After"))
			assertWireTrailers(t, res, true, true)
		}
	})
}

func TestResponseWriterWithBuffer_DirectModeProgressiveDeliveryAndTrailers(t *testing.T) {
	const (
		event1 = "data: {\"seq\":1}\n\n"
		event2 = "data: {\"seq\":2}\n\n"
		event3 = "data: {\"seq\":3}\n\n"
	)
	firstTwoReceived := make(chan struct{})
	var closeReceived sync.Once
	var backendSawFirstTwo atomic.Bool
	defer closeReceived.Do(func() { close(firstTwoReceived) })

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Add("Trailer", "X-A")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, event1+event2)
		w.(http.Flusher).Flush()
		select {
		case <-firstTwoReceived:
			backendSawFirstTwo.Store(true)
		case <-r.Context().Done():
			return
		case <-time.After(3 * time.Second):
			return
		}
		_, _ = io.WriteString(w, event3)
		w.(http.Flusher).Flush()
		writeConfiguredTrailers(w, true, true)
	}))
	defer backend.Close()

	decodeURL, err := url.Parse(backend.URL)
	require.NoError(t, err)
	srv := NewProxy(Config{DecoderURL: decodeURL, KVConnector: constants.KVConnectorSharedStorage})
	srv.logger = log.Log
	srv.allowlistValidator = &AllowlistValidator{}

	front := httptest.NewServer(srv.createRoutes())
	defer front.Close()

	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	req, err := newStreamingDecodeFirstRequest(ctx, front.URL)
	require.NoError(t, err)
	res, err := front.Client().Do(req)
	require.NoError(t, err)
	defer res.Body.Close()

	reader := bufio.NewReader(res.Body)
	var prefix strings.Builder
	for !strings.Contains(prefix.String(), event2) {
		line, err := reader.ReadString('\n')
		require.NoError(t, err)
		prefix.WriteString(line)
	}
	require.Equal(t, event1+event2, prefix.String())
	closeReceived.Do(func() { close(firstTwoReceived) })

	rest, err := io.ReadAll(reader)
	require.NoError(t, err)
	require.True(t, backendSawFirstTwo.Load(), "backend did not observe client reading first two events")
	require.Equal(t, http.StatusOK, res.StatusCode)
	require.Equal(t, event3, string(rest))
	assertWireTrailers(t, res, true, true)
}

func TestResponseWriterWithBuffer_ImplicitOKWriteTrailers(t *testing.T) {
	tests := []struct {
		name string
		body string
	}{
		{name: "single_event", body: "data: {}\n\n"},
		{name: "two_events", body: "data: {}\n\ndata: {}\n\n"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			decodeURL, err := url.Parse("http://decoder:8000")
			require.NoError(t, err)
			srv := NewProxy(Config{DecoderURL: decodeURL, KVConnector: constants.KVConnectorSharedStorage})
			srv.logger = log.Log
			srv.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				w.Header().Add("Trailer", "X-A")
				_, _ = io.WriteString(w, tt.body)
				writeConfiguredTrailers(w, true, true)
			})

			front := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				srv.handleSharedStorage(w, r, "prefill:8000", reqcommon.APITypeChatCompletions)
			}))
			defer front.Close()

			req, err := newStreamingDecodeFirstRequest(t.Context(), front.URL)
			require.NoError(t, err)
			res, err := front.Client().Do(req)
			require.NoError(t, err)
			gotBody, err := io.ReadAll(res.Body)
			_ = res.Body.Close()
			require.NoError(t, err)

			require.Equal(t, http.StatusOK, res.StatusCode)
			require.Equal(t, tt.body, string(gotBody))
			assertWireTrailers(t, res, true, true)
		})
	}
}

func TestResponseWriterWithBuffer_Informational103ThenTrailers(t *testing.T) {
	const body = "data: {}\n\ndata: {}\n\n"
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Link", "</style.css>; rel=preload")
		w.WriteHeader(http.StatusEarlyHints)
		w.Header().Del("Link")
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Add("Trailer", "X-A")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, body)
		writeConfiguredTrailers(w, true, true)
	}))
	defer backend.Close()

	decodeURL, err := url.Parse(backend.URL)
	require.NoError(t, err)
	srv := NewProxy(Config{DecoderURL: decodeURL, KVConnector: constants.KVConnectorSharedStorage})
	srv.logger = log.Log
	srv.allowlistValidator = &AllowlistValidator{}

	front := httptest.NewServer(srv.createRoutes())
	defer front.Close()

	req, err := newStreamingDecodeFirstRequest(t.Context(), front.URL)
	require.NoError(t, err)
	res, err := front.Client().Do(req)
	require.NoError(t, err)
	gotBody, err := io.ReadAll(res.Body)
	_ = res.Body.Close()
	require.NoError(t, err)

	require.Equal(t, http.StatusOK, res.StatusCode)
	require.Empty(t, res.Header.Values("Link"))
	require.Equal(t, body, string(gotBody))
	assertWireTrailers(t, res, true, true)
}

func TestResponseWriterWithBuffer_FailedFlushNoTrailerLeak(t *testing.T) {
	const body = "data: {}\n\ndata: {}\n\n"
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
						w.Header().Add("Trailer", "X-A")
						w.WriteHeader(tt.status)
						_, _ = io.WriteString(w, body)
						<-r.Context().Done()
						decodeCanceled.Store(true)
						writeConfiguredTrailers(w, true, true)
						// Delay exit on the fake clock so returning before <-done
						// observes decodeExited == false deterministically.
						time.Sleep(time.Millisecond)
					}),
				}

				dst := &failingFlushWriter{header: make(http.Header), err: flushErr}
				bw := newResponseWriterWithBuffer(dst)
				req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(streamingDecodeFirstBody))
				needsPrefill, err := srv.tryDecodeStreaming(bw, req)

				require.ErrorIs(t, err, flushErr)
				require.False(t, needsPrefill)
				require.True(t, decodeCanceled.Load())
				require.True(t, decodeExited.Load())
				require.Empty(t, dst.Header().Values("X-A"))
				require.Empty(t, dst.Header().Values(http.TrailerPrefix+"X-B"))

				bw.flushTrailers()
				require.Empty(t, dst.Header().Values("X-A"))
				require.Empty(t, dst.Header().Values(http.TrailerPrefix+"X-B"))
			})
		})
	}
}

func TestResponseWriterWithBuffer_StreamingThroughOtelHTTP(t *testing.T) {
	const body = "data: {}\n\ndata: {}\n\n"
	statuses := []struct {
		name   string
		status int
	}{
		{name: "ok_status", status: http.StatusOK},
		{name: "error_status", status: http.StatusServiceUnavailable},
	}

	t.Run("trailers", func(t *testing.T) {
		for _, tt := range statuses {
			t.Run(tt.name, func(t *testing.T) {
				start := make(chan struct{})
				done := make(chan struct{})
				var backendSawStart atomic.Bool
				var closeDone sync.Once

				backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					w.Header().Set("Content-Type", "text/event-stream")
					w.Header().Add("Trailer", "X-A")
					w.WriteHeader(tt.status)
					_, _ = io.WriteString(w, body)
					w.(http.Flusher).Flush()
					select {
					case <-start:
						backendSawStart.Store(true)
					case <-r.Context().Done():
						return
					case <-time.After(3 * time.Second):
						return
					}
					writeConfiguredTrailers(w, true, true)
				}))
				defer backend.Close()

				decodeURL, err := url.Parse(backend.URL)
				require.NoError(t, err)
				srv := NewProxy(Config{DecoderURL: decodeURL, KVConnector: constants.KVConnectorSharedStorage})
				srv.logger = log.Log
				srv.allowlistValidator = &AllowlistValidator{}

				front := httptest.NewUnstartedServer(otelhttp.NewHandler(srv.createRoutes(), "llm-d-pd-proxy"))
				listener := &gatedWriteListener{Listener: front.Listener, start: start, done: done}
				front.Listener = listener
				rp := srv.decoderProxy
				srv.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					defer closeDone.Do(func() { close(done) })
					rp.ServeHTTP(w, r)
				})
				front.Start()
				defer front.Close()

				req, err := newStreamingDecodeFirstRequest(t.Context(), front.URL)
				require.NoError(t, err)
				res, err := front.Client().Do(req)
				require.NoError(t, err)
				gotBody, err := io.ReadAll(res.Body)
				_ = res.Body.Close()
				require.NoError(t, err)

				require.True(t, backendSawStart.Load(), "backend did not observe downstream write start")
				require.True(t, listener.doneObserved.Load(), "downstream write gate did not observe decoder exit")
				require.False(t, listener.timedOut.Load(), "downstream write gate timed out")
				require.Equal(t, tt.status, res.StatusCode)
				require.Equal(t, body, string(gotBody))
				assertWireTrailers(t, res, true, true)
			})
		}
	})

	t.Run("broken_socket_initial_flush", func(t *testing.T) {
		for _, tt := range statuses {
			t.Run(tt.name, func(t *testing.T) {
				start := make(chan struct{})
				done := make(chan struct{})
				handlerDone := make(chan struct{})
				var backendSawStart, initialCaptured atomic.Bool
				var closeDone, closeHandlerDone, initialOnce sync.Once
				var initialHeader http.Header

				backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					w.Header().Set("Content-Type", "text/event-stream")
					w.Header().Add("Trailer", "X-A")
					w.WriteHeader(tt.status)
					_, _ = io.WriteString(w, body)
					w.(http.Flusher).Flush()
					select {
					case <-start:
						backendSawStart.Store(true)
					case <-r.Context().Done():
						return
					case <-time.After(3 * time.Second):
						return
					}
					writeConfiguredTrailers(w, true, true)
				}))
				defer backend.Close()

				decodeURL, err := url.Parse(backend.URL)
				require.NoError(t, err)
				srv := NewProxy(Config{DecoderURL: decodeURL, KVConnector: constants.KVConnectorSharedStorage})
				srv.logger = log.Log
				srv.allowlistValidator = &AllowlistValidator{}

				otelHandler := otelhttp.NewHandler(srv.createRoutes(), "llm-d-pd-proxy")
				front := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					defer closeHandlerDone.Do(func() { close(handlerDone) })
					wrapped := httpsnoop.Wrap(w, httpsnoop.Hooks{
						WriteHeader: func(next httpsnoop.WriteHeaderFunc) httpsnoop.WriteHeaderFunc {
							return func(code int) {
								if !isInformationalStatus(code) {
									initialOnce.Do(func() {
										initialHeader = w.Header().Clone()
										initialCaptured.Store(true)
									})
								}
								next(code)
							}
						},
					})
					otelHandler.ServeHTTP(wrapped, r)
				}))
				listener := &gatedWriteListener{
					Listener: front.Listener,
					start:    start,
					done:     done,
					writeErr: errors.New("socket write failed"),
				}
				front.Listener = listener
				rp := srv.decoderProxy
				srv.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					defer closeDone.Do(func() { close(done) })
					rp.ServeHTTP(w, r)
				})
				front.Start()
				defer front.Close()

				req, err := newStreamingDecodeFirstRequest(t.Context(), front.URL)
				require.NoError(t, err)
				res, err := front.Client().Do(req)
				if res != nil {
					_ = res.Body.Close()
				}
				require.Error(t, err)

				select {
				case <-handlerDone:
				case <-time.After(5 * time.Second):
					t.Fatal("otelhttp handler did not exit")
				}
				require.True(t, backendSawStart.Load(), "backend did not observe downstream write start")
				require.True(t, listener.doneObserved.Load(), "downstream write gate did not observe decoder exit")
				require.False(t, listener.timedOut.Load(), "downstream write gate timed out")
				require.True(t, initialCaptured.Load(), "initial response headers were not captured")
				require.Empty(t, initialHeader.Values("X-A"))
				require.Empty(t, initialHeader.Values("X-B"))
				require.Empty(t, initialHeader.Values(http.TrailerPrefix+"X-A"))
				require.Empty(t, initialHeader.Values(http.TrailerPrefix+"X-B"))
			})
		}
	})
}

func TestResponseWriterWithBuffer_AbortedAttemptDiscardsTrailers(t *testing.T) {
	const (
		event1 = "data: {\"seq\":1}\n\n"
		event2 = "data: {\"seq\":2}\n\n"
	)
	tests := []struct {
		name          string
		status        int
		twoEvents     bool
		waitForFlush  bool
		wantCommitted bool
		wantBody      string
	}{
		{name: "zero_status_abort"},
		{name: "ok_abort_before_flush", status: http.StatusOK, wantCommitted: true, wantBody: event1},
		{name: "ok_abort_after_flush", status: http.StatusOK, twoEvents: true, waitForFlush: true, wantCommitted: true, wantBody: event1 + event2},
		{name: "error_abort_before_flush", status: http.StatusServiceUnavailable, wantCommitted: true, wantBody: event1},
		{name: "error_abort_after_flush", status: http.StatusServiceUnavailable, twoEvents: true, waitForFlush: true, wantCommitted: true, wantBody: event1 + event2},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			decodeURL, err := url.Parse("http://decoder:8000")
			require.NoError(t, err)
			srv := NewProxy(Config{DecoderURL: decodeURL, KVConnector: constants.KVConnectorSharedStorage})
			srv.logger = log.Log
			client := &flushingCommitRecorder{
				commitRecorder: &commitRecorder{ResponseRecorder: httptest.NewRecorder()},
				flushed:        make(chan struct{}),
			}
			var gateTimedOut, sawDirect atomic.Bool
			srv.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				if tt.status == 0 {
					w.Header().Set("X-Unsent", "discard")
					panic(http.ErrAbortHandler)
				}
				w.Header().Add("Trailer", "X-A")
				w.WriteHeader(tt.status)
				if tt.twoEvents {
					_, _ = io.WriteString(w, event1+event2)
				} else {
					_, _ = io.WriteString(w, event1)
				}
				if tt.waitForFlush {
					select {
					case <-client.flushed:
						if bw, ok := w.(*responseWriterWithBuffer); ok {
							// flushBufferAndGoDirect holds bw.mu across Flush, committed = true,
							// and buffering.Store(false), so acquiring bw.mu waits for direct mode.
							bw.mu.Lock()
							sawDirect.Store(!bw.buffering.Load() && bw.committed)
							bw.mu.Unlock()
						}
					case <-time.After(3 * time.Second):
						gateTimedOut.Store(true)
					}
				}
				writeConfiguredTrailers(w, true, true)
				panic(http.ErrAbortHandler)
			})

			req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(streamingDecodeFirstBody))
			require.PanicsWithValue(t, http.ErrAbortHandler, func() {
				srv.handleSharedStorage(client, req, "prefill:8000", reqcommon.APITypeChatCompletions)
			})
			if tt.waitForFlush {
				require.False(t, gateTimedOut.Load(), "timed out waiting for direct flush")
				require.True(t, sawDirect.Load(), "decoder did not observe direct mode after flush")
			}
			require.Equal(t, tt.wantCommitted, client.committed)
			require.Empty(t, client.Header().Values("X-A"))
			require.Empty(t, client.Header().Values(http.TrailerPrefix+"X-A"))
			require.Empty(t, client.Header().Values(http.TrailerPrefix+"X-B"))
			if !tt.wantCommitted {
				require.Empty(t, client.Header())
				return
			}
			require.Equal(t, tt.status, client.Code)
			require.Equal(t, tt.wantBody, client.Body.String())
		})
	}
}

func TestResponseWriterWithBuffer_CacheThresholdFallbackIsolatesTrailers(t *testing.T) {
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
		if decodeCalls.Add(1) == 1 {
			// Emit a single SSE event so ReverseProxy completes and writes
			// attempt-1 trailers before tryDecodeStreaming inspects the buffer.
			w.Header().Set("Content-Type", "text/event-stream")
			w.Header().Set("X-Attempt", "first")
			w.Header().Add("Trailer", "X-First-A")
			w.WriteHeader(http.StatusOK)
			_, _ = io.WriteString(w, thresholdEvent)
			w.Header().Add("X-First-A", "leaked")
			w.Header().Add(http.TrailerPrefix+"X-First-B", "leaked")
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("X-Attempt", "second")
		w.Header().Add("Trailer", "X-Second-A")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, roleEvent+stopEvent)
		w.Header().Add("X-Second-A", "ok")
		w.Header().Add(http.TrailerPrefix+"X-Second-B", "ok2")
	}))
	defer decoder.Close()

	decodeURL, err := url.Parse(decoder.URL)
	require.NoError(t, err)
	srv := NewProxy(Config{DecoderURL: decodeURL, KVConnector: constants.KVConnectorSharedStorage})
	srv.logger = log.Log
	srv.allowlistValidator = &AllowlistValidator{}

	front := httptest.NewServer(srv.createRoutes())
	defer front.Close()

	req, err := newStreamingDecodeFirstRequest(t.Context(), front.URL)
	require.NoError(t, err)
	req.Header.Set(routing.PrefillEndpointHeader, strings.TrimPrefix(prefill.URL, "http://"))
	res, err := front.Client().Do(req)
	require.NoError(t, err)
	gotBody, err := io.ReadAll(res.Body)
	_ = res.Body.Close()
	require.NoError(t, err)

	require.Equal(t, http.StatusOK, res.StatusCode)
	require.Equal(t, int32(1), prefillCalls.Load())
	require.Equal(t, int32(2), decodeCalls.Load())
	require.Equal(t, roleEvent+stopEvent, string(gotBody))
	require.Equal(t, []string{"second"}, res.Header.Values("X-Attempt"))
	require.Empty(t, res.Header.Values("X-First-A"))
	require.Empty(t, res.Header.Values("X-First-B"))
	require.Empty(t, res.Header.Values("X-Second-A"))
	require.Empty(t, res.Header.Values("X-Second-B"))
	require.Empty(t, res.Trailer.Values("X-First-A"))
	require.Empty(t, res.Trailer.Values("X-First-B"))
	require.Equal(t, []string{"ok"}, res.Trailer.Values("X-Second-A"))
	require.Equal(t, []string{"ok2"}, res.Trailer.Values("X-Second-B"))
}
