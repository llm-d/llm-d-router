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
	"compress/gzip"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"testing/iotest"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/contrib/instrumentation/net/http/otelhttp"
	"go.opentelemetry.io/otel"
	otelcodes "go.opentelemetry.io/otel/codes"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/eviction"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// writeChunks writes each chunk and flushes it, so the caller reads the
// chunk boundaries the pod sends.
func writeChunks(w http.ResponseWriter, contentType string, chunks ...string) {
	w.Header().Set(reqcommon.HeaderContentType, contentType)
	for _, c := range chunks {
		_, _ = io.WriteString(w, c)
		w.(http.Flusher).Flush()
	}
}

func TestResponseBody_Modes(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name            string
		path            string
		contentType     string
		chunks          []string
		rewrite         bool
		want            string
		wantLengthGone  bool
		wantContentType string
	}{
		{
			name:        "stream_rewrite_across_chunks",
			path:        chatPath,
			contentType: "text/event-stream",
			chunks:      []string{`data: {"model":"pod-mo`, `del","choices":[]}` + "\n\n", "data: [DONE]\n\n"},
			rewrite:     true,
			want:        `data: {"model":"client-model","choices":[]}` + "\n\ndata: [DONE]\n\n",
		},
		{
			name:        "stream_unchanged",
			path:        chatPath,
			contentType: "text/event-stream",
			chunks:      []string{`data: {"model":"pod-mo`, `del","choices":[]}` + "\n\n", "data: [DONE]\n\n"},
			want:        `data: {"model":"pod-model","choices":[]}` + "\n\ndata: [DONE]\n\n",
		},
		{
			name:           "buffer_rewrite",
			path:           chatPath,
			contentType:    reqcommon.ContentTypeJSON,
			chunks:         []string{`{"model":"pod-`, `model","choices":[]}`},
			rewrite:        true,
			want:           `{"model":"client-model","choices":[]}`,
			wantLengthGone: true,
		},
		{
			name:        "buffer_unchanged",
			path:        chatPath,
			contentType: reqcommon.ContentTypeJSON,
			chunks:      []string{`{"model":"pod-`, `model","choices":[]}`},
			want:        `{"model":"pod-model","choices":[]}`,
		},
		{
			name:        "opaque",
			path:        opaquePath,
			contentType: "application/octet-stream",
			chunks:      []string{`{"model":"pod-`, `model"}`},
			rewrite:     true,
			want:        `{"model":"pod-model"}`,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				writeChunks(w, tc.contentType, tc.chunks...)
			}))
			t.Cleanup(pod.Close)
			d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
			if tc.rewrite {
				d.incoming, d.target = "client-model", "pod-model"
			}
			rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{})

			resp, err := rt.RoundTrip(newRequest(t.Context(), t, http.MethodPost, tc.path, chatBody))
			require.NoError(t, err)
			body, err := io.ReadAll(iotest.OneByteReader(resp.Body))
			require.NoError(t, err)
			require.NoError(t, resp.Body.Close())

			assert.Equal(t, tc.want, string(body))
			if tc.wantLengthGone {
				assert.Equal(t, int64(-1), resp.ContentLength)
				assert.Empty(t, resp.Header.Get("Content-Length"))
			}
			ends, cause := d.ended()
			assert.Equal(t, 1, ends)
			assert.Empty(t, cause)
		})
	}
}

func TestResponseBody_GRPCTrailers(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name       string
		body       string
		status     string
		wantStatus string
	}{
		{name: "ok", body: "\x00\x00\x00\x00\x01y", status: "0", wantStatus: "0"},
		{name: "resource_exhausted", body: "\x00\x00\x00\x00\x01y", status: "8", wantStatus: "8"},
		// Content-Length: 0 headers without END_STREAM, then the trailers.
		{name: "empty_body_with_trailers", status: "8", wantStatus: "8"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			pod := newH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				w.Header().Set("Trailer", grpcframe.HeaderStatus)
				if tc.body == "" {
					w.Header().Set("Content-Length", "0")
				}
				writeChunks(w, grpcframe.MediaType, tc.body)
				w.Header().Set(grpcframe.HeaderStatus, tc.status)
			}))
			d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
			rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: h2cTransport(t)})

			resp, err := rt.RoundTrip(newGRPCRequest(t.Context(), t))
			require.NoError(t, err)
			body, err := io.ReadAll(resp.Body)
			require.NoError(t, err)
			require.NoError(t, resp.Body.Close())

			assert.Equal(t, tc.body, string(body))
			assert.Equal(t, tc.status, resp.Trailer.Get(grpcframe.HeaderStatus))
			d.mu.Lock()
			assert.Equal(t, tc.wantStatus, d.grpcStatus)
			assert.Equal(t, 1, d.ends)
			d.mu.Unlock()
		})
	}
}

// TestResponseBody_SkipResponseKeepsUpgradeAlive relays a WebSocket upgrade with
// eviction enabled: closing the session early would cancel the pod call context.
func TestResponseBody_SkipResponseKeepsUpgradeAlive(t *testing.T) {
	t.Parallel()
	pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		conn, brw, err := w.(http.Hijacker).Hijack()
		if err != nil {
			return
		}
		defer conn.Close()
		_, _ = brw.WriteString("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n")
		_ = brw.Flush()
		line, err := brw.ReadString('\n')
		if err != nil {
			return
		}
		_, _ = brw.WriteString("echo " + line)
		_ = brw.Flush()
	}))
	t.Cleanup(pod.Close)
	d := &director{pod: podEndpoint(t, pod.Listener.Addr().String()), evictions: eviction.NewEvictionRegistry()}
	rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{})
	req := newRequest(t.Context(), t, http.MethodGet, wsPath+"?model=m", nil)
	req.Header.Set("Upgrade", "websocket")
	req.Header.Set("Connection", "Upgrade")

	resp, err := rt.RoundTrip(req)
	require.NoError(t, err)
	require.Equal(t, http.StatusSwitchingProtocols, resp.StatusCode)
	rw, ok := resp.Body.(io.ReadWriteCloser)
	require.True(t, ok, "the 101 body must stay an io.ReadWriteCloser")

	_, err = io.WriteString(rw, "ping\n")
	require.NoError(t, err)
	line, err := bufio.NewReader(rw).ReadString('\n')
	require.NoError(t, err)
	assert.Equal(t, "echo ping\n", line)
	ends, _ := d.ended()
	assert.Zero(t, ends, "the session must stay open until the body ends")

	require.NoError(t, resp.Body.Close())
	ends, cause := d.ended()
	assert.Equal(t, 1, ends)
	assert.Equal(t, fwkrh.TerminationCauseNotObserved, cause)
}

func TestResponseBody_ClientDisconnect(t *testing.T) {
	t.Parallel()
	podCancelled := make(chan struct{})
	pod := newH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		writeChunks(w, "text/event-stream", "data: {\"choices\":[]}\n\n")
		<-r.Context().Done()
		close(podCancelled)
	}))
	d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
	rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: h2cTransport(t)})
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	resp, err := rt.RoundTrip(newRequest(ctx, t, http.MethodPost, chatPath, chatBody))
	require.NoError(t, err)
	_, err = resp.Body.Read(make([]byte, 64))
	require.NoError(t, err)
	cancel()
	_, err = io.ReadAll(resp.Body)
	require.ErrorIs(t, err, context.Canceled)
	require.NoError(t, resp.Body.Close())
	<-podCancelled

	ends, cause := d.ended()
	assert.Equal(t, 1, ends)
	assert.Equal(t, fwkrh.TerminationCauseClientDisconnect, cause)
}

// TestResponseBody_InterruptedStreamMarksSpan ends an event stream before the pod
// finishes it. It sets the global tracer provider, so it does not run in parallel.
func TestResponseBody_InterruptedStreamMarksSpan(t *testing.T) {
	tests := []struct {
		name            string
		clientCancel    bool
		wantDescription string
	}{
		{name: "client_cancels", clientCancel: true, wantDescription: engine.OutcomeCancelled},
		{name: "pod_aborts", wantDescription: engine.OutcomeFailed},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			recorder := tracetest.NewSpanRecorder()
			prev := otel.GetTracerProvider()
			tp := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder), sdktrace.WithSampler(sdktrace.AlwaysSample()))
			otel.SetTracerProvider(tp)
			t.Cleanup(func() {
				otel.SetTracerProvider(prev)
				_ = tp.Shutdown(context.Background())
			})

			firstRead := make(chan struct{})
			pod := newH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				writeChunks(w, "text/event-stream", "data: {\"choices\":[]}\n\n")
				if tt.clientCancel {
					<-r.Context().Done()
					return
				}
				select {
				case <-firstRead:
					panic(http.ErrAbortHandler)
				case <-r.Context().Done():
				}
			}))
			d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
			rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: h2cTransport(t)})
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()

			resp, err := rt.RoundTrip(newRequest(ctx, t, http.MethodPost, chatPath, chatBody))
			require.NoError(t, err)
			_, err = resp.Body.Read(make([]byte, 64))
			require.NoError(t, err)
			close(firstRead)
			if tt.clientCancel {
				cancel()
			}
			_, err = io.ReadAll(resp.Body)
			require.Error(t, err)
			require.NoError(t, resp.Body.Close())

			var statuses []sdktrace.Status
			for _, span := range recorder.Ended() {
				if span.Name() == "request" {
					statuses = append(statuses, span.Status())
					// The request does not ask for a stream, although the pod sends one.
					require.Contains(t, span.Attributes(), semconv.GenAIRequestStream(false))
				}
			}
			require.Equal(t, []sdktrace.Status{{Code: otelcodes.Error, Description: tt.wantDescription}}, statuses)
		})
	}
}

// The router instruments its pod transport, which hides http.NoBody. A response
// to HEAD and a 304 carry no body, whatever length they declare.
func TestResponseBody_DisconnectAfterHeaderOnlyResponseLeavesSpanUnset(t *testing.T) {
	plain := func(rt http.RoundTripper) http.RoundTripper { return rt }
	instrumented := func(rt http.RoundTripper) http.RoundTripper { return otelhttp.NewTransport(rt) }
	unset := sdktrace.Status{Code: otelcodes.Unset}
	tests := []struct {
		name           string
		wrap           func(http.RoundTripper) http.RoundTripper
		method         string
		path           string
		status         int
		declaredLength string
		wantStatus     sdktrace.Status
		wantOutcome    string
	}{
		{name: "plain_transport", wrap: plain, method: http.MethodPost, path: chatPath, status: http.StatusOK, wantStatus: unset, wantOutcome: engine.OutcomeCancelled},
		{name: "instrumented_transport", wrap: instrumented, method: http.MethodPost, path: chatPath, status: http.StatusOK, wantStatus: unset, wantOutcome: engine.OutcomeCancelled},
		{name: "plain_transport_opaque_response", wrap: plain, method: http.MethodPost, path: opaquePath, status: http.StatusOK, wantStatus: unset, wantOutcome: engine.OutcomeCompleted},
		{name: "instrumented_transport_opaque_response", wrap: instrumented, method: http.MethodPost, path: opaquePath, status: http.StatusOK, wantStatus: unset, wantOutcome: engine.OutcomeCancelled},
		{name: "head", wrap: instrumented, method: http.MethodHead, path: chatPath, status: http.StatusOK, declaredLength: "12", wantStatus: unset, wantOutcome: engine.OutcomeCancelled},
		{name: "head_no_declared_length", wrap: instrumented, method: http.MethodHead, path: chatPath, status: http.StatusOK, wantStatus: unset, wantOutcome: engine.OutcomeCancelled},
		{name: "not_modified", wrap: instrumented, method: http.MethodPost, path: chatPath, status: http.StatusNotModified, declaredLength: "12", wantStatus: unset, wantOutcome: engine.OutcomeCancelled},
		{
			name: "control_declared_body_never_arrives", wrap: instrumented, method: http.MethodPost, path: chatPath, status: http.StatusOK, declaredLength: "12",
			wantStatus:  sdktrace.Status{Code: otelcodes.Error, Description: engine.OutcomeCancelled},
			wantOutcome: engine.OutcomeCancelled,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			eppmetrics.Register()
			eppmetrics.Reset()
			t.Cleanup(eppmetrics.Reset)
			recorder := tracetest.NewSpanRecorder()
			prev := otel.GetTracerProvider()
			tp := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder), sdktrace.WithSampler(sdktrace.AlwaysSample()))
			otel.SetTracerProvider(tp)
			t.Cleanup(func() {
				otel.SetTracerProvider(prev)
				_ = tp.Shutdown(context.Background())
			})

			pod := newH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				if tt.declaredLength != "" {
					w.Header().Set("Content-Length", tt.declaredLength)
				}
				w.WriteHeader(tt.status)
				if tt.wantStatus.Code == otelcodes.Error {
					_ = http.NewResponseController(w).Flush()
					<-r.Context().Done()
				}
			}))
			d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
			rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: tt.wrap(h2cTransport(t))})
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()

			resp, err := rt.RoundTrip(newRequest(ctx, t, tt.method, tt.path, chatBody))
			require.NoError(t, err)
			cancel()
			_ = resp.Body.Close()

			var statuses []sdktrace.Status
			for _, span := range recorder.Ended() {
				if span.Name() == "request" {
					statuses = append(statuses, span.Status())
				}
			}
			require.Equal(t, []sdktrace.Status{tt.wantStatus}, statuses)
			require.Equal(t, []string{tt.wantOutcome}, requestOutcomes(t))
		})
	}
}

func requestOutcomes(t *testing.T) []string {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	var outcomes []string
	for _, family := range families {
		if family.GetName() != "llm_d_epp_request_outcome_total" {
			continue
		}
		for _, metric := range family.GetMetric() {
			for _, label := range metric.GetLabel() {
				if label.GetName() == "outcome" {
					outcomes = append(outcomes, label.GetValue())
				}
			}
		}
	}
	return outcomes
}

func TestResponseBody_EvictionAfterResponseHeaders(t *testing.T) {
	t.Parallel()
	podCancelled := make(chan struct{})
	pod := newH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		writeChunks(w, "text/event-stream", "data: {\"choices\":[]}\n\n")
		<-r.Context().Done()
		close(podCancelled)
	}))
	d := &director{pod: podEndpoint(t, pod.Listener.Addr().String()), evictions: eviction.NewEvictionRegistry()}
	rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: h2cTransport(t)})

	resp, err := rt.RoundTrip(newRequest(t.Context(), t, http.MethodPost, chatPath, chatBody))
	require.NoError(t, err)
	_, err = resp.Body.Read(make([]byte, 64))
	require.NoError(t, err)
	d.evict(t)
	_, err = io.ReadAll(resp.Body)
	require.Error(t, err)
	<-podCancelled
	require.NoError(t, resp.Body.Close())

	ends, cause := d.ended()
	assert.Equal(t, 1, ends)
	assert.Equal(t, fwkrh.TerminationCauseEvicted, cause)
}

// TestResponseBody_JSONCloseBeforeEOFCompletes decodes one JSON value over
// HTTP/2, where io.EOF arrives in a separate read, and closes the body.
func TestResponseBody_JSONCloseBeforeEOFCompletes(t *testing.T) {
	t.Parallel()
	pod := newH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		writeChunks(w, reqcommon.ContentTypeJSON, `{"model":"m","choices":[]}`)
	}))
	d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
	rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: h2cTransport(t)})

	resp, err := rt.RoundTrip(newRequest(t.Context(), t, http.MethodPost, chatPath, chatBody))
	require.NoError(t, err)
	require.Equal(t, 2, resp.ProtoMajor)
	var v map[string]any
	require.NoError(t, json.NewDecoder(resp.Body).Decode(&v))
	require.NoError(t, resp.Body.Close())

	ends, cause := d.ended()
	assert.Equal(t, 1, ends)
	assert.Empty(t, cause, "a drained body counts as complete")
}

// TestRoundTrip_UploadReservationFollowsBodyClose sends a body larger than the
// HTTP/2 stream window to a pod that answers before it reads the body.
func TestRoundTrip_UploadReservationFollowsBodyClose(t *testing.T) {
	t.Parallel()
	body := []byte(`{"model":"m","messages":[{"role":"user","content":"` + strings.Repeat("x", 8<<20) + `"}]}`)
	readBody := make(chan struct{})
	uploaded := make(chan struct{})
	finish := make(chan struct{})
	pod := newH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		writeChunks(w, "text/event-stream", "data: {\"choices\":[]}\n\n")
		<-readBody
		_, _ = io.Copy(io.Discard, r.Body)
		close(uploaded)
		<-finish
		writeChunks(w, "text/event-stream", "data: [DONE]\n\n")
	}))
	d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
	eng := newEngine(t, d, engine.Config{RequestBodyMemoryLimit: 64 << 20})
	rt := NewRoundTripper(eng, Config{PodTransport: h2cTransport(t)})
	req := newRequest(t.Context(), t, http.MethodPost, chatPath, body)
	req.GetBody = nil // the proxy uploads its own copy

	resp, err := rt.RoundTrip(req)
	require.NoError(t, err)
	assert.Equal(t, int64(len(body)), eng.RequestBodyBudget().UsedBytes(), "the upload is still in flight")

	close(readBody)
	<-uploaded
	require.Eventually(t, func() bool { return eng.RequestBodyBudget().UsedBytes() == 0 }, 5e9, 1e6,
		"the reservation must go when the upload ends, not when the response ends")
	close(finish)
	_, err = io.ReadAll(resp.Body)
	require.NoError(t, err)
	require.NoError(t, resp.Body.Close())
	assert.Zero(t, eng.RequestBodyBudget().UsedBytes())
}

// TestUploadBody_RetryHoldsReservation replays the body through GetBody, as the
// HTTP/2 transport does on REFUSED_STREAM, while the first reader is either done
// or still uploading.
func TestUploadBody_RetryHoldsReservation(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name                string
		firstEOFBeforeRetry bool
	}{
		{name: "first_eof_before_retry", firstEOFBeforeRetry: true},
		{name: "first_eof_after_retry"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			var released atomic.Bool
			u := &uploadBody{data: []byte("body"), release: func() { released.Store(true) }}
			first := u.open()
			if tc.firstEOFBeforeRetry {
				_, _ = io.ReadAll(first)
			}
			retry, err := u.getBody()
			require.NoError(t, err)
			_, _ = io.ReadAll(first)
			u.roundTripDone()
			assert.False(t, released.Load(), "the retry is still uploading")

			_, _ = io.ReadAll(retry)
			assert.True(t, released.Load())
			_, err = u.getBody()
			require.ErrorIs(t, err, errBodyReleased)
		})
	}
}

// TestResponseBody_CloseBeforePayloadEndsIsIncomplete closes a stream while the
// pod still has an event to send.
func TestResponseBody_CloseBeforePayloadEndsIsIncomplete(t *testing.T) {
	t.Parallel()
	next := make(chan struct{})
	pod := newH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		writeChunks(w, "text/event-stream", "data: {\"choices\":[]}\n\n")
		<-next
		writeChunks(w, "text/event-stream", "data: [DONE]\n\n")
	}))
	d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
	rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: h2cTransport(t)})

	resp, err := rt.RoundTrip(newRequest(t.Context(), t, http.MethodPost, chatPath, chatBody))
	require.NoError(t, err)
	_, err = resp.Body.Read(make([]byte, 64))
	require.NoError(t, err)
	close(next)
	require.NoError(t, resp.Body.Close())

	ends, cause := d.ended()
	assert.Equal(t, 1, ends)
	assert.Equal(t, fwkrh.TerminationCauseError, cause, "an unread event is not a complete response")
}

// TestResponseBody_GzipFromPodIsDecoded sends a caller Accept-Encoding to a pod
// that gzips when asked, with a model-name rewrite on the response.
func TestResponseBody_GzipFromPodIsDecoded(t *testing.T) {
	t.Parallel()
	pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
		if !strings.Contains(r.Header.Get("Accept-Encoding"), "gzip") {
			_, _ = io.WriteString(w, `{"model":"pod-model","choices":[]}`)
			return
		}
		w.Header().Set("Content-Encoding", "gzip")
		gz := gzip.NewWriter(w)
		_, _ = io.WriteString(gz, `{"model":"pod-model","choices":[]}`)
		_ = gz.Close()
	}))
	t.Cleanup(pod.Close)
	d := &director{pod: podEndpoint(t, pod.Listener.Addr().String()), incoming: "client-model", target: "pod-model"}
	rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{})
	req := newRequest(t.Context(), t, http.MethodPost, chatPath, chatBody)
	req.Header.Set("Accept-Encoding", "gzip")

	resp, err := rt.RoundTrip(req)
	require.NoError(t, err)
	body, err := io.ReadAll(resp.Body)
	require.NoError(t, err)
	require.NoError(t, resp.Body.Close())

	assert.JSONEq(t, `{"model":"client-model","choices":[]}`, string(body))
}
