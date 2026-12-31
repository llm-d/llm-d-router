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
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"runtime"
	"strings"
	"sync"
	"testing"
	"testing/iotest"
	"time"

	"github.com/go-logr/logr"
	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/require"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/trace"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// TestNewDecodeProxyRequest_ForwardsPeerTopology verifies that a non-empty
// reqCtx.PeerTopology, captured by PrefillStep from the prefill response, is
// set on the outgoing decode request's x-llm-d-peer-topology header.
func TestNewDecodeProxyRequest_ForwardsPeerTopology(t *testing.T) {
	gwClient := gateway.New(config.GatewayConfig{Address: "http://example.invalid"})

	reqCtx := &pipeline.RequestContext{
		RequestID:    "req-1",
		OriginalPath: "/inference/v1/generate",
		PeerTopology: "host=node12,zone=us-east1-a",
	}

	req, err := newDecodeProxyRequest(context.Background(), logr.Discard(), "decode", reqCtx, gwClient, map[string]any{}, nil)
	if err != nil {
		t.Fatalf("newDecodeProxyRequest: %v", err)
	}
	if got, want := req.Header.Get(reqcommon.PeerTopologyHeaderKey), "host=node12,zone=us-east1-a"; got != want {
		t.Fatalf("x-llm-d-peer-topology header = %q, want %q", got, want)
	}
}

// TestNewDecodeProxyRequest_OmitsPeerTopologyWhenEmpty verifies that no
// x-llm-d-peer-topology header is set on the decode request when the prefill
// response carried none (single-EPP-in-coordinator or no topology-stamp-handler).
func TestNewDecodeProxyRequest_OmitsPeerTopologyWhenEmpty(t *testing.T) {
	gwClient := gateway.New(config.GatewayConfig{Address: "http://example.invalid"})

	reqCtx := &pipeline.RequestContext{
		RequestID:    "req-1",
		OriginalPath: "/inference/v1/generate",
	}

	req, err := newDecodeProxyRequest(context.Background(), logr.Discard(), "decode", reqCtx, gwClient, map[string]any{}, nil)
	if err != nil {
		t.Fatalf("newDecodeProxyRequest: %v", err)
	}
	if got := req.Header.Get(reqcommon.PeerTopologyHeaderKey); got != "" {
		t.Fatalf("expected no x-llm-d-peer-topology header, got %q", got)
	}
}

// TestNewDecodeProxyRequest_PreferComesFromTheStepOnly verifies that a
// client-supplied Prefer header is not forwarded on a decode-phase request,
// while the conditional cache probe still sets its own.
func TestNewDecodeProxyRequest_PreferComesFromTheStepOnly(t *testing.T) {
	gwClient := gateway.New(config.GatewayConfig{Address: "http://example.invalid"})
	reqCtx := &pipeline.RequestContext{
		RequestID:       "req-1",
		OriginalPath:    "/v1/chat/completions",
		OriginalHeaders: http.Header{"Prefer": {"if-available"}},
	}

	req, err := newDecodeProxyRequest(context.Background(), logr.Discard(), "decode", reqCtx, gwClient, map[string]any{}, nil)
	if err != nil {
		t.Fatalf("newDecodeProxyRequest: %v", err)
	}
	if got := req.Header.Get("Prefer"); got != "" {
		t.Fatalf("client-supplied Prefer reached the decode request: %q", got)
	}

	probe, err := newDecodeProxyRequest(context.Background(), logr.Discard(), ConditionalDecodeStepName, reqCtx, gwClient, map[string]any{}, map[string]string{"Prefer": "if-available"})
	if err != nil {
		t.Fatalf("newDecodeProxyRequest: %v", err)
	}
	if got := probe.Header.Get("Prefer"); got != "if-available" {
		t.Fatalf("conditional probe Prefer = %q, want if-available", got)
	}
}

func TestNewDecodeProxyRequest_SignsWhenTrustedCallerAuthConfigured(t *testing.T) {
	auth, err := reqcommon.NewTrustedCallerAuth([][]byte{[]byte("test-shared-secret-key-000000001")}, 0)
	require.NoError(t, err)

	reqCtx := &pipeline.RequestContext{
		RequestID:       "req-decode-sign",
		OriginalPath:    reqcommon.PathChatCompletions,
		OriginalHeaders: http.Header{http.CanonicalHeaderKey(reqcommon.TrustedCallerAuthHeaderKey): {"v1=0.spoofed"}},
	}
	body := map[string]any{
		"model":              "llama-3-8b",
		"kv_transfer_params": map[string]any{"do_remote_prefill": true},
	}

	t.Run("signed_when_configured", func(t *testing.T) {
		gwClient := gateway.New(config.GatewayConfig{Address: "http://example.invalid"}, gateway.WithTrustedCallerAuth(auth))
		req, err := newDecodeProxyRequest(context.Background(), logr.Discard(), DecodeStepName, reqCtx, gwClient, body, nil)
		require.NoError(t, err)

		wireBody, err := io.ReadAll(req.Body)
		require.NoError(t, err)
		require.NoError(t, auth.Verify(
			req.Header.Get(reqcommon.TrustedCallerAuthHeaderKey),
			req.Header.Get(reqcommon.EPPProfileHeaderKey),
			wireBody,
		))
	})

	t.Run("signed_segmented_body_when_configured", func(t *testing.T) {
		gwClient := gateway.New(config.GatewayConfig{Address: "http://example.invalid"}, gateway.WithTrustedCallerAuth(auth))
		largeBody := map[string]any{
			"model":              "llama-3-8b",
			"messages":           json.RawMessage(`[{"role":"user","content":"` + strings.Repeat("a", 8192) + `"}]`),
			"kv_transfer_params": map[string]any{"do_remote_prefill": true},
		}
		req, err := newDecodeProxyRequest(t.Context(), logr.Discard(), DecodeStepName, reqCtx, gwClient, largeBody, nil)
		require.NoError(t, err)

		wireBody, err := io.ReadAll(req.Body)
		require.NoError(t, err)
		require.Equal(t, int64(len(wireBody)), req.ContentLength)
		require.NoError(t, auth.Verify(
			req.Header.Get(reqcommon.TrustedCallerAuthHeaderKey),
			req.Header.Get(reqcommon.EPPProfileHeaderKey),
			wireBody,
		))
	})

	t.Run("omitted_when_unconfigured", func(t *testing.T) {
		gwClient := gateway.New(config.GatewayConfig{Address: "http://example.invalid"})
		req, err := newDecodeProxyRequest(context.Background(), logr.Discard(), DecodeStepName, reqCtx, gwClient, body, nil)
		require.NoError(t, err)
		require.Empty(t, req.Header.Get(reqcommon.TrustedCallerAuthHeaderKey))
	})
}

func TestNewDecodeProxyRequest_SignsCapturedRoutingHeaders(t *testing.T) {
	auth, err := reqcommon.NewTrustedCallerAuth([][]byte{[]byte("test-shared-secret-key-000000001")}, 0)
	require.NoError(t, err)
	body := map[string]any{"model": "llama-3-8b"}

	t.Run("signed_when_configured", func(t *testing.T) {
		gwClient := gateway.New(config.GatewayConfig{Address: "http://example.invalid"}, gateway.WithTrustedCallerAuth(auth))
		req, err := newDecodeProxyRequest(t.Context(), logr.Discard(), DecodeStepName, newCapturedRevisionRequestContext(t), gwClient, body, nil)
		require.NoError(t, err)

		wireBody, err := io.ReadAll(req.Body)
		require.NoError(t, err)
		require.Equal(t, capturedRevision, req.Header.Get(reqcommon.DisaggregatedRevisionHeaderKey))
		verified, err := auth.VerifyRoutingHeaders(req.Header.Get(reqcommon.TrustedRoutingAuthHeaderKey), gateway.PhaseDecode, wireBody)
		require.NoError(t, err)
		require.Equal(t, capturedRevision, verified.Get(reqcommon.DisaggregatedRevisionHeaderKey))
	})

	t.Run("omitted_when_unconfigured", func(t *testing.T) {
		gwClient := gateway.New(config.GatewayConfig{Address: "http://example.invalid"})
		req, err := newDecodeProxyRequest(t.Context(), logr.Discard(), DecodeStepName, newCapturedRevisionRequestContext(t), gwClient, body, nil)
		require.NoError(t, err)
		require.Equal(t, capturedRevision, req.Header.Get(reqcommon.DisaggregatedRevisionHeaderKey))
		require.Empty(t, req.Header.Get(reqcommon.TrustedRoutingAuthHeaderKey))
	})
}

// TestNewDecodeProxy_StripsPeerTopologyFromClientResponse verifies that
// x-llm-d-peer-topology never reaches the client, even if a decode profile's
// response carries it (e.g. topology-stamp-handler misconfigured on decode
// rather than prefill). The header is meaningful only between the prefill and
// decode legs; ModifyResponse must strip it before ReverseProxy copies
// upstream response headers to the client.
func TestNewDecodeProxy_StripsPeerTopologyFromClientResponse(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set(reqcommon.PeerTopologyHeaderKey, "host=node12,zone=us-east1-a")
		w.WriteHeader(http.StatusOK)
	}))
	defer upstream.Close()

	req, err := http.NewRequestWithContext(context.Background(), http.MethodGet, upstream.URL, nil)
	if err != nil {
		t.Fatalf("new request: %v", err)
	}

	proxy, _ := newDecodeProxy(logr.Discard(), http.DefaultTransport, nil)
	rec := httptest.NewRecorder()
	proxy.ServeHTTP(rec, req)

	if got := rec.Header().Get(reqcommon.PeerTopologyHeaderKey); got != "" {
		t.Fatalf("x-llm-d-peer-topology leaked to client response, got %q", got)
	}
}

// The gateway's Envoy sets x-envoy-upstream-service-time for EPP. The client
// listener suppresses the x-envoy-* headers, so the coordinator must not pass
// this one on from the gateway's reply.
func TestNewDecodeProxy_StripsEnvoyServiceTimeFromClientResponse(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set(reqcommon.HeaderEnvoyUpstreamServiceTime, "12")
		w.Header().Set("x-keep", "kept")
		w.WriteHeader(http.StatusOK)
	}))
	defer upstream.Close()

	req, err := http.NewRequestWithContext(context.Background(), http.MethodGet, upstream.URL, nil)
	if err != nil {
		t.Fatalf("new request: %v", err)
	}

	proxy, _ := newDecodeProxy(logr.Discard(), http.DefaultTransport, nil)
	rec := httptest.NewRecorder()
	proxy.ServeHTTP(rec, req)

	if got := rec.Header().Get(reqcommon.HeaderEnvoyUpstreamServiceTime); got != "" {
		t.Errorf("%s reached the client: %q", reqcommon.HeaderEnvoyUpstreamServiceTime, got)
	}
	if got := rec.Header().Get("x-keep"); got != "kept" {
		t.Errorf("x-keep = %q, want kept", got)
	}
}

// TestNewDecodeProxy_MidStreamTruncationLogged drives the proxy against an
// upstream that promises a large Content-Length, writes a few bytes, then drops
// the connection. The copy fails after the 200 has been sent, so the only
// signal is the proxy's ErrorLog, which must reach the request logger with the
// partial-response marker.
func TestNewDecodeProxy_MidStreamTruncationLogged(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		hj, ok := w.(http.Hijacker)
		if !ok {
			t.Fatal("ResponseWriter is not a Hijacker")
		}
		conn, buf, err := hj.Hijack()
		if err != nil {
			t.Fatalf("hijack: %v", err)
		}
		// Promise 1000 bytes, send 5, then close: the copy hits an
		// unexpected EOF mid-body.
		_, _ = buf.WriteString("HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\nhello")
		_ = buf.Flush()
		_ = conn.Close()
	}))
	defer upstream.Close()

	var mu sync.Mutex
	var msgs []string
	logger := funcr.New(func(_, args string) {
		mu.Lock()
		msgs = append(msgs, args)
		mu.Unlock()
	}, funcr.Options{})

	req, err := http.NewRequestWithContext(context.Background(), http.MethodGet, upstream.URL, nil)
	if err != nil {
		t.Fatalf("new request: %v", err)
	}

	proxy, _ := newDecodeProxy(logger, http.DefaultTransport, nil)
	proxy.ServeHTTP(httptest.NewRecorder(), req)

	mu.Lock()
	defer mu.Unlock()
	for _, m := range msgs {
		if strings.Contains(m, "partial response") {
			return
		}
	}
	t.Fatalf("expected a partial-response error log, got %v", msgs)
}

// TestTimedRoundTripper_ExcludesStreamingBody drives the full decode proxy
// against an upstream that writes headers, flushes, then delays before the
// body. ServeHTTP wall-clock covers the body delay, but the wrapper's recorded
// duration must not: that is what keeps upstream_request_duration_seconds
// comparable to the non-streaming steps, which time only up to headers.
func TestTimedRoundTripper_ExcludesStreamingBody(t *testing.T) {
	const bodyDelay = 200 * time.Millisecond
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		w.(http.Flusher).Flush()
		time.Sleep(bodyDelay)
		_, _ = w.Write([]byte("done"))
	}))
	defer upstream.Close()

	var recorded time.Duration
	rt := &timedRoundTripper{
		inner:  http.DefaultTransport,
		record: func(_ context.Context, d time.Duration) { recorded = d },
	}
	logger := funcr.New(func(_, _ string) {}, funcr.Options{})
	proxy, _ := newDecodeProxy(logger, rt, nil)

	req, err := http.NewRequestWithContext(context.Background(), http.MethodGet, upstream.URL, nil)
	require.NoError(t, err)
	rec := httptest.NewRecorder()

	start := time.Now()
	proxy.ServeHTTP(rec, req)
	total := time.Since(start)

	require.GreaterOrEqual(t, total, bodyDelay, "ServeHTTP must cover the full body write")
	require.Less(t, recorded, bodyDelay, "recorded must exclude body streaming; got %v", recorded)
}

func TestTimedRoundTripper_RecordsOnTransportError(t *testing.T) {
	called := false
	rt := &timedRoundTripper{
		inner:  roundTripperFunc(func(_ *http.Request) (*http.Response, error) { return nil, http.ErrHandlerTimeout }),
		record: func(_ context.Context, _ time.Duration) { called = true },
	}
	req, err := http.NewRequestWithContext(context.Background(), http.MethodGet, "http://example.invalid/", nil)
	require.NoError(t, err)
	resp, err := rt.RoundTrip(req)
	if resp != nil {
		_ = resp.Body.Close()
	}
	require.Error(t, err)
	require.True(t, called, "record must fire on transport error to match gwClient.Post semantics")
}

// The decode step's span reaches the upstream duration through the outgoing
// request's context, so the recorder must receive that span after the reverse
// proxy clones the request.
func TestTimedRoundTripper_RecordsWithStepSpan(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	defer upstream.Close()

	provider := sdktrace.NewTracerProvider(sdktrace.WithSampler(sdktrace.AlwaysSample()))
	t.Cleanup(func() { require.NoError(t, provider.Shutdown(context.Background())) })
	stepCtx, span := provider.Tracer("decode-proxy-test").Start(context.Background(), "decode")
	defer span.End()

	var recordedSpanID trace.SpanID
	rt := &timedRoundTripper{
		inner: http.DefaultTransport,
		record: func(ctx context.Context, _ time.Duration) {
			recordedSpanID = trace.SpanFromContext(ctx).SpanContext().SpanID()
		},
	}
	logger := funcr.New(func(_, _ string) {}, funcr.Options{})
	proxy, _ := newDecodeProxy(logger, rt, nil)

	req, err := http.NewRequestWithContext(stepCtx, http.MethodGet, upstream.URL, nil)
	require.NoError(t, err)
	proxy.ServeHTTP(httptest.NewRecorder(), req)

	require.Equal(t, span.SpanContext().SpanID(), recordedSpanID)
}

func TestNewDecodeProxy_TransportErrorsUseOpenAIEnvelope(t *testing.T) {
	for _, tc := range []struct {
		name string
		err  error
	}{
		{name: "connection failure", err: errors.New("connection refused at private gateway")},
		{name: "response header timeout", err: backendTimeoutErr{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for _, path := range []string{reqcommon.PathChatCompletions, reqcommon.PathCompletions, reqcommon.PathResponses} {
				t.Run(path, func(t *testing.T) {
					transport := roundTripperFunc(func(_ *http.Request) (*http.Response, error) {
						return nil, tc.err
					})
					proxy, outcome := newDecodeProxy(logr.Discard(), transport, nil)
					req := httptest.NewRequest(http.MethodPost, path, nil)
					req.Header.Set(reqcommon.RequestIDHeaderKey, "req-1")
					rec := httptest.NewRecorder()

					proxy.ServeHTTP(rec, req)

					require.Equal(t, http.StatusBadGateway, rec.Code)
					require.Equal(t, reqcommon.ContentTypeJSON, rec.Header().Get(reqcommon.HeaderContentType))
					require.Equal(t, reqcommon.ContentTypeOptionsNoSniff, rec.Header().Get(reqcommon.HeaderContentTypeOptions))
					require.JSONEq(t, `{"error":{"message":"internal error (request_id: req-1)","type":"server_error","code":502}}`, rec.Body.String())
					require.ErrorIs(t, outcome.TransportErr, tc.err)
				})
			}
		})
	}
}

func TestNewDecodeProxy_TransportErrorsUseAnthropicEnvelope(t *testing.T) {
	for _, tc := range []struct {
		name string
		err  error
	}{
		{name: "connection failure", err: errors.New("connection refused at private gateway")},
		{name: "response header timeout", err: backendTimeoutErr{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			transport := roundTripperFunc(func(_ *http.Request) (*http.Response, error) {
				return nil, tc.err
			})
			proxy, outcome := newDecodeProxy(logr.Discard(), transport, nil)
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathMessages, nil)
			req.Header.Set(reqcommon.RequestIDHeaderKey, "req-1")
			rec := httptest.NewRecorder()

			proxy.ServeHTTP(rec, req)

			require.Equal(t, http.StatusBadGateway, rec.Code)
			require.Equal(t, reqcommon.ContentTypeJSON, rec.Header().Get(reqcommon.HeaderContentType))
			require.Equal(t, reqcommon.ContentTypeOptionsNoSniff, rec.Header().Get(reqcommon.HeaderContentTypeOptions))
			require.JSONEq(t, `{"type":"error","error":{"type":"api_error","message":"internal error (request_id: req-1)"}}`, rec.Body.String())
			require.ErrorIs(t, outcome.TransportErr, tc.err)
		})
	}
}

func TestNewDecodeProxy_GenerateTransportErrorsKeepEmptyBody(t *testing.T) {
	for _, path := range []string{reqcommon.PathVLLMGenerate, reqcommon.PathSGLangGenerate} {
		t.Run(path, func(t *testing.T) {
			transportErr := errors.New("connection refused")
			transport := roundTripperFunc(func(_ *http.Request) (*http.Response, error) {
				return nil, transportErr
			})
			proxy, outcome := newDecodeProxy(logr.Discard(), transport, nil)
			req := httptest.NewRequest(http.MethodPost, path, nil)
			rec := httptest.NewRecorder()

			proxy.ServeHTTP(rec, req)

			require.Equal(t, http.StatusBadGateway, rec.Code)
			require.Empty(t, rec.Body.String())
			require.Empty(t, rec.Header().Get(reqcommon.HeaderContentType))
			require.ErrorIs(t, outcome.TransportErr, transportErr)
		})
	}
}

// The vLLM generate route has no error envelope, so an empty 5xx gets a bare
// 502, as a transport failure does, without being recorded as one. An empty 503
// stays a 503.
func TestNewDecodeProxy_VLLMGenerateEmpty5xxKeepsEmptyBody(t *testing.T) {
	for _, tc := range []struct {
		name     string
		upstream int
		want     int
	}{
		{name: "internal_server_error", upstream: http.StatusInternalServerError, want: http.StatusBadGateway},
		{name: "service_unavailable", upstream: http.StatusServiceUnavailable, want: http.StatusServiceUnavailable},
	} {
		t.Run(tc.name, func(t *testing.T) {
			transport := roundTripperFunc(func(_ *http.Request) (*http.Response, error) {
				return &http.Response{
					StatusCode:    tc.upstream,
					Header:        http.Header{},
					Body:          http.NoBody,
					ContentLength: 0,
				}, nil
			})
			proxy, outcome := newDecodeProxy(logr.Discard(), transport, nil)
			rec := httptest.NewRecorder()

			proxy.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, reqcommon.PathVLLMGenerate, nil))

			require.Equal(t, tc.want, rec.Code)
			require.Empty(t, rec.Body.String())
			require.Empty(t, rec.Header().Get(reqcommon.HeaderContentType))
			require.Equal(t, tc.upstream, outcome.Status)
			require.NoError(t, outcome.TransportErr)
		})
	}
}

func TestNewDecodeProxy_UpstreamErrorsAreForwarded(t *testing.T) {
	const upstreamBody = `{"upstream_error":"preserve this response"}`
	for _, tc := range []struct {
		name   string
		status int
		body   string
	}{
		{name: "too_many_requests", status: http.StatusTooManyRequests, body: upstreamBody},
		{name: "internal_server_error", status: http.StatusInternalServerError, body: upstreamBody},
		{name: "bad_gateway", status: http.StatusBadGateway, body: upstreamBody},
		{name: "empty_too_many_requests", status: http.StatusTooManyRequests},
	} {
		t.Run(tc.name, func(t *testing.T) {
			transport := roundTripperFunc(func(_ *http.Request) (*http.Response, error) {
				return &http.Response{
					StatusCode:    tc.status,
					Header:        http.Header{reqcommon.HeaderContentType: {reqcommon.ContentTypeJSON}},
					Body:          io.NopCloser(strings.NewReader(tc.body)),
					ContentLength: int64(len(tc.body)),
				}, nil
			})
			proxy, outcome := newDecodeProxy(logr.Discard(), transport, nil)
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, nil)
			rec := httptest.NewRecorder()

			proxy.ServeHTTP(rec, req)

			require.Equal(t, tc.status, rec.Code)
			require.Equal(t, tc.body, rec.Body.String())
			require.Equal(t, tc.status, outcome.Status)
			require.NoError(t, outcome.TransportErr)
		})
	}
}

// A 5xx body is probed for emptiness; the probed byte must still reach the
// client.
func TestNewDecodeProxy_Probed5xxBodyIsForwarded(t *testing.T) {
	const body = `{"upstream_error":"preserve this response"}`
	transport := roundTripperFunc(func(_ *http.Request) (*http.Response, error) {
		return &http.Response{
			StatusCode:    http.StatusInternalServerError,
			Header:        http.Header{},
			Body:          io.NopCloser(strings.NewReader(body)),
			ContentLength: -1,
		}, nil
	})
	proxy, outcome := newDecodeProxy(logr.Discard(), transport, nil)
	rec := httptest.NewRecorder()

	proxy.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, nil))

	require.Equal(t, http.StatusInternalServerError, rec.Code)
	require.Equal(t, body, rec.Body.String())
	require.Equal(t, http.StatusInternalServerError, outcome.Status)
}

// A 5xx whose body read fails before any byte is a transport failure, not an
// empty reply.
func TestNewDecodeProxy_5xxBodyReadErrorIsTransportError(t *testing.T) {
	readErr := errors.New("connection reset")
	transport := roundTripperFunc(func(_ *http.Request) (*http.Response, error) {
		return &http.Response{
			StatusCode:    http.StatusInternalServerError,
			Header:        http.Header{},
			Body:          io.NopCloser(iotest.ErrReader(readErr)),
			ContentLength: -1,
		}, nil
	})
	proxy, outcome := newDecodeProxy(logr.Discard(), transport, nil)
	rec := httptest.NewRecorder()

	proxy.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, nil))

	require.Equal(t, http.StatusBadGateway, rec.Code)
	require.ErrorIs(t, outcome.TransportErr, readErr)
}

type roundTripperFunc func(*http.Request) (*http.Response, error)

func (f roundTripperFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

// logCaptureSink is a logr.LogSink that records every Info and Error call.
// Tests use it to assert which log level a code path takes.
type logCaptureSink struct {
	infos  []capturedLog
	errors []capturedLog
}

type capturedLog struct {
	level int
	msg   string
	err   error
}

func (s *logCaptureSink) Init(_ logr.RuntimeInfo) {}
func (s *logCaptureSink) Enabled(_ int) bool      { return true }
func (s *logCaptureSink) Info(level int, msg string, _ ...any) {
	s.infos = append(s.infos, capturedLog{level: level, msg: msg})
}
func (s *logCaptureSink) Error(err error, msg string, _ ...any) {
	s.errors = append(s.errors, capturedLog{msg: msg, err: err})
}
func (s *logCaptureSink) WithValues(_ ...any) logr.LogSink { return s }
func (s *logCaptureSink) WithName(_ string) logr.LogSink   { return s }

// backendTimeoutErr fakes net/http's errTimeout: a transport-level timeout
// whose Is method matches context.DeadlineExceeded even though the client's
// request context is not done. The ErrorHandler must not misclassify it as
// a client cancellation.
type backendTimeoutErr struct{}

func (backendTimeoutErr) Error() string     { return "net/http: timeout awaiting response headers" }
func (backendTimeoutErr) Is(err error) bool { return err == context.DeadlineExceeded }

// writeRecorder reports whether the handler under test wrote any part of a
// response, which httptest.ResponseRecorder alone cannot distinguish from its
// default 200.
type writeRecorder struct {
	*httptest.ResponseRecorder
	wrote bool
}

func (w *writeRecorder) WriteHeader(code int) {
	w.wrote = true
	w.ResponseRecorder.WriteHeader(code)
}

func (w *writeRecorder) Write(p []byte) (int, error) {
	w.wrote = true
	return w.ResponseRecorder.Write(p)
}

// brokenPipeWriter fails every body write, as a connection the client has
// closed does.
type brokenPipeWriter struct{ header http.Header }

func (w *brokenPipeWriter) Header() http.Header       { return w.header }
func (w *brokenPipeWriter) WriteHeader(int)           {}
func (w *brokenPipeWriter) Write([]byte) (int, error) { return 0, errors.New("write: broken pipe") }

// With http.ServerContextKey in the context, ReverseProxy panics
// http.ErrAbortHandler when the body copy fails, as under a real server.
func TestServeDecode_BodyCopyFailure(t *testing.T) {
	cases := []struct {
		name       string
		status     int
		clientGone bool
		wantPanic  bool
		wantStatus int // status on the UpstreamStreamedError; 0 means no error
	}{
		{name: "served stream, client gone", status: http.StatusOK, clientGone: true},
		{name: "error stream, client gone", status: http.StatusInternalServerError, clientGone: true, wantStatus: http.StatusInternalServerError},
		{name: "write failed, client present", status: http.StatusOK, wantPanic: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.WithValue(context.Background(), http.ServerContextKey, &http.Server{}))
			defer cancel()
			transport := roundTripperFunc(func(r *http.Request) (*http.Response, error) {
				if tc.clientGone {
					cancel()
				}
				return &http.Response{StatusCode: tc.status, Header: http.Header{}, Body: io.NopCloser(strings.NewReader("chunk")), Request: r}, nil
			})
			req := httptest.NewRequest(http.MethodPost, "http://gateway/v1/chat/completions", nil).WithContext(ctx)
			w := &brokenPipeWriter{header: http.Header{}}

			var out *decodeOutcome
			run := func() { out = serveDecode(logr.Discard(), transport, w, req, coordmetrics.UpstreamDecode, nil) }
			if tc.wantPanic {
				require.PanicsWithValue(t, http.ErrAbortHandler, run)
				return
			}
			run()
			require.Equal(t, tc.status, out.Status)
			err := out.streamedError(DecodeStepName)
			if tc.wantStatus == 0 {
				require.NoError(t, err)
				return
			}
			var streamed *pipeline.UpstreamStreamedError
			require.ErrorAs(t, err, &streamed)
			require.Equal(t, tc.wantStatus, streamed.StatusCode)
		})
	}
}

func TestNewDecodeProxy_ClientCancelNotLoggedAsError(t *testing.T) {
	// Classification is driven by the request context's state, not by the
	// error argument: a request whose context is done is a client-side
	// lifecycle event (disconnect or client deadline), anything else is a
	// backend fault. A done context writes nothing and records the context
	// error on the outcome. A transport-level timeout whose Is method
	// matches context.DeadlineExceeded (net/http's errTimeout, fired by
	// ResponseHeaderTimeout) must stay in the error log. errCacheMiss stays
	// swallowed (no log, no response) so the miss can fall through to the
	// rest of the pipeline.
	pastDeadline := time.Now().Add(-time.Second)

	cases := []struct {
		name   string
		reqCtx func() (context.Context, context.CancelFunc)
		err    error
		// wantStatus 0 means no response header is written.
		wantStatus    int
		wantErrorLogs int
	}{
		{
			name: "client cancelled",
			reqCtx: func() (context.Context, context.CancelFunc) {
				ctx, cancel := context.WithCancel(context.Background())
				cancel()
				return ctx, func() {}
			},
			err:           errors.New("connection reset by peer"),
			wantErrorLogs: 0,
		},
		{
			name: "client deadline exceeded",
			reqCtx: func() (context.Context, context.CancelFunc) {
				return context.WithDeadline(context.Background(), pastDeadline)
			},
			err:           errors.New("connection reset by peer"),
			wantErrorLogs: 0,
		},
		{
			name: "backend response header timeout stays an error",
			reqCtx: func() (context.Context, context.CancelFunc) {
				return context.Background(), func() {}
			},
			err:           backendTimeoutErr{},
			wantStatus:    http.StatusBadGateway,
			wantErrorLogs: 1,
		},
		{
			name: "transport failure",
			reqCtx: func() (context.Context, context.CancelFunc) {
				return context.Background(), func() {}
			},
			err:           errors.New("boom"),
			wantStatus:    http.StatusBadGateway,
			wantErrorLogs: 1,
		},
		{
			name: "cache miss falls through",
			reqCtx: func() (context.Context, context.CancelFunc) {
				return context.Background(), func() {}
			},
			err:           errCacheMiss,
			wantErrorLogs: 0,
		},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			sink := &logCaptureSink{}
			proxy, out := newDecodeProxy(logr.New(sink), http.DefaultTransport, nil)

			ctx, cancel := tt.reqCtx()
			defer cancel()
			rec := &writeRecorder{ResponseRecorder: httptest.NewRecorder()}
			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil).WithContext(ctx)
			proxy.ErrorHandler(rec, req, tt.err)

			if tt.wantStatus == 0 {
				require.False(t, rec.wrote, "no response header must be written")
			} else {
				require.True(t, rec.wrote)
				require.Equal(t, tt.wantStatus, rec.Code)
			}
			require.Equal(t, ctx.Err(), out.Cancelled, "Cancelled must mirror the request context's error")
			if got := len(sink.errors); got != tt.wantErrorLogs {
				t.Fatalf("Error-level logs: got %d (%v), want %d", got, sink.errors, tt.wantErrorLogs)
			}
			if errors.Is(tt.err, errCacheMiss) {
				require.Empty(t, rec.Body.String())
				require.Empty(t, rec.Header().Get(reqcommon.HeaderContentType))
			}
		})
	}
}

func TestDecodeOutcome_StreamedError(t *testing.T) {
	transportErr := errors.New("connection refused")

	tests := []struct {
		name       string
		outcome    decodeOutcome
		step       string
		wantStatus int
		wantCause  error
		// wantCancelled expects the context error itself, not an
		// UpstreamStreamedError.
		wantCancelled bool
	}{
		{name: "no response and no error", outcome: decodeOutcome{}, step: DecodeStepName},
		{name: "200", outcome: decodeOutcome{Status: http.StatusOK}, step: DecodeStepName},
		{name: "399, the last status below the error range", outcome: decodeOutcome{Status: 399}, step: DecodeStepName},
		{
			name:       "400, the first error status",
			outcome:    decodeOutcome{Status: http.StatusBadRequest},
			step:       DecodeStepName,
			wantStatus: http.StatusBadRequest,
		},
		{
			name:       "500",
			outcome:    decodeOutcome{Status: http.StatusInternalServerError},
			step:       DecodeStepName,
			wantStatus: http.StatusInternalServerError,
		},
		{
			name:       "500 from the conditional decode step carries that step's name",
			outcome:    decodeOutcome{Status: http.StatusInternalServerError},
			step:       ConditionalDecodeStepName,
			wantStatus: http.StatusInternalServerError,
		},
		{name: "transport failure", outcome: decodeOutcome{TransportErr: transportErr}, step: DecodeStepName, wantCause: transportErr},
		{
			name:      "transport failure from the conditional decode step carries that step's name",
			outcome:   decodeOutcome{TransportErr: transportErr},
			step:      ConditionalDecodeStepName,
			wantCause: transportErr,
		},
		{
			name:      "transport failure takes precedence over an error status",
			outcome:   decodeOutcome{Status: http.StatusBadGateway, TransportErr: transportErr},
			step:      DecodeStepName,
			wantCause: transportErr,
		},
		{
			name:          "client cancellation returns the context error",
			outcome:       decodeOutcome{Cancelled: context.Canceled},
			step:          ConditionalDecodeStepName,
			wantCancelled: true,
		},
		{
			name:          "client cancellation takes precedence over a transport failure",
			outcome:       decodeOutcome{Cancelled: context.Canceled, TransportErr: transportErr},
			step:          DecodeStepName,
			wantCancelled: true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.outcome.streamedError(tt.step)
			if tt.wantCancelled {
				require.ErrorIs(t, err, context.Canceled)
				var streamed *pipeline.UpstreamStreamedError
				require.False(t, errors.As(err, &streamed), "a cancellation is not an upstream error")
				require.Contains(t, err.Error(), tt.step)
				return
			}
			if tt.wantStatus == 0 && tt.wantCause == nil {
				require.NoError(t, err)
				return
			}
			var streamed *pipeline.UpstreamStreamedError
			require.ErrorAs(t, err, &streamed)
			require.Equal(t, tt.step, streamed.Step)
			require.Equal(t, tt.wantStatus, streamed.StatusCode)
			if tt.wantCause == nil {
				require.NoError(t, streamed.Cause)
			} else {
				require.ErrorIs(t, streamed.Cause, tt.wantCause)
			}
		})
	}
}

func TestNewDecodeProxy_UsesSharedBufferPool(t *testing.T) {
	proxyA, _ := newDecodeProxy(logr.Discard(), http.DefaultTransport, nil)
	proxyB, _ := newDecodeProxy(logr.Discard(), http.DefaultTransport, nil)
	require.Same(t, decodeProxyBufferPool, proxyA.BufferPool)
	require.Same(t, decodeProxyBufferPool, proxyB.BufferPool)
}

func TestProxyBufferPool(t *testing.T) {
	var created int
	p := &proxyBufferPool{
		pool: sync.Pool{
			New: func() any {
				created++
				buf := make([]byte, decodeProxyBufferSize)
				return &buf
			},
		},
	}

	buf := p.Get()
	require.Len(t, buf, decodeProxyBufferSize)
	require.Equal(t, decodeProxyBufferSize, cap(buf))
	require.Equal(t, 1, created)

	// Returning a resliced buffer with full capacity keeps its backing array valid.
	p.Put(buf[:16])
	reused := p.Get()
	require.Len(t, reused, decodeProxyBufferSize)
	require.Equal(t, decodeProxyBufferSize, cap(reused))

	// Wrong-capacity slices are discarded instead of polluting the pool.
	p.Put(make([]byte, 64))
	p.Put(make([]byte, decodeProxyBufferSize*2))
	fresh := p.Get()
	require.Len(t, fresh, decodeProxyBufferSize)
	require.Equal(t, decodeProxyBufferSize, cap(fresh))
}

type discardResponseWriter struct {
	header http.Header
}

func (w *discardResponseWriter) Header() http.Header         { return w.header }
func (w *discardResponseWriter) Write(p []byte) (int, error) { return len(p), nil }
func (w *discardResponseWriter) WriteHeader(int)             {}

func TestNewDecodeProxy_BufferPoolAvoids32KBAllocPerRequest(t *testing.T) {
	payload := bytes.Repeat([]byte("a"), 4*1024)
	transport := roundTripperFunc(func(req *http.Request) (*http.Response, error) {
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     make(http.Header),
			Body:       io.NopCloser(bytes.NewReader(payload)),
			Request:    req,
		}, nil
	})
	req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, "http://example.invalid/v1/chat/completions", nil)
	require.NoError(t, err)

	w := &discardResponseWriter{header: make(http.Header)}
	runOnce := func() {
		clear(w.header)
		proxy, _ := newDecodeProxy(logr.Discard(), transport, nil)
		proxy.ServeHTTP(w, req)
	}
	// Warm the pool before measuring.
	runOnce()

	const iterations = 100
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	for range iterations {
		runOnce()
	}
	runtime.ReadMemStats(&after)

	allocBytesPerOp := (after.TotalAlloc - before.TotalAlloc) / iterations
	require.Less(t, allocBytesPerOp, uint64(decodeProxyBufferSize),
		"pooled ReverseProxy must not allocate a 32 KB copy buffer per request")
}

func TestNewDecodeProxyRequest_SegmentedBodySetsContentLengthAndGetBody(t *testing.T) {
	gwClient := gateway.New(config.GatewayConfig{Address: "http://example.invalid"})
	rawMessages := json.RawMessage(`[{"role":"user","content":"` + strings.Repeat("m", 64*1024) + `"}]`)
	body := map[string]any{
		"max_tokens": 16,
		"messages":   rawMessages,
		"model":      "llama-3",
		"stream":     true,
	}
	wantBytes, err := reqcommon.MarshalRequestBody(body)
	require.NoError(t, err)

	reqCtx := &pipeline.RequestContext{
		RequestID:    "req-seg",
		OriginalPath: reqcommon.PathChatCompletions,
	}
	proxyReq, err := newDecodeProxyRequest(context.Background(), logr.Discard(), DecodeStepName, reqCtx, gwClient, body, nil)
	require.NoError(t, err)

	require.Equal(t, int64(len(wantBytes)), proxyReq.ContentLength)
	gotBody, err := io.ReadAll(proxyReq.Body)
	require.NoError(t, err)
	require.Equal(t, wantBytes, gotBody)

	require.NotNil(t, proxyReq.GetBody)
	for i := range 2 {
		rc, err := proxyReq.GetBody()
		require.NoError(t, err)
		replay, err := io.ReadAll(rc)
		require.NoError(t, err)
		require.True(t, bytes.Equal(wantBytes, replay), "replay %d differed", i)
	}

	bytesPerRun := allocedBytesPerRun(func() {
		r, bErr := newDecodeProxyRequest(context.Background(), logr.Discard(), DecodeStepName, reqCtx, gwClient, body, nil)
		if bErr != nil {
			t.Fatal(bErr)
		}
		_ = r
	})
	require.Less(t, bytesPerRun, uint64(len(rawMessages)/2),
		"newDecodeProxyRequest must not copy the 64 KB raw messages field")
}

func allocedBytesPerRun(f func()) uint64 {
	const runs = 20
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(1))
	f() // warm up
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	for range runs {
		f()
	}
	runtime.ReadMemStats(&after)
	return (after.TotalAlloc - before.TotalAlloc) / uint64(runs)
}

func withStubDefaultTransport(t *testing.T, rt http.RoundTripper) {
	t.Helper()
	orig := http.DefaultTransport
	http.DefaultTransport = rt
	t.Cleanup(func() { http.DefaultTransport = orig })
}

type segmentedBodyCapture struct {
	transport     http.RoundTripper
	capture       bool
	body          []byte
	contentLength int64
	bodyType      reflect.Type
	hasGetBody    bool
}

func newSegmentedBodyCapture(responseJSON string) *segmentedBodyCapture {
	c := &segmentedBodyCapture{capture: true}
	c.transport = roundTripperFunc(func(r *http.Request) (*http.Response, error) {
		if c.capture {
			c.bodyType = reflect.TypeOf(r.Body)
			c.contentLength = r.ContentLength
			c.hasGetBody = r.GetBody != nil
			var err error
			c.body, err = io.ReadAll(r.Body)
			if err != nil {
				return nil, err
			}
		}
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": []string{"application/json"}},
			Body:       io.NopCloser(strings.NewReader(responseJSON)),
		}, nil
	})
	return c
}

func (c *segmentedBodyCapture) assertSegmented(t *testing.T, rawLen int, want []byte, invoke func() error) {
	t.Helper()
	segmentsReaderType := reflect.TypeOf(reqcommon.NewSegmentsReader(nil))
	require.NoError(t, invoke())
	require.Equal(t, segmentsReaderType, c.bodyType, "step must install a multi-segment reader for large raw fields")
	require.True(t, c.hasGetBody, "step must populate GetBody for retries")
	require.Equal(t, int64(len(want)), c.contentLength)
	require.Equal(t, want, c.body)

	c.capture = false
	bytesPerRun := allocedBytesPerRun(func() {
		if runErr := invoke(); runErr != nil {
			t.Fatal(runErr)
		}
	})
	require.Less(t, bytesPerRun, uint64(rawLen/2),
		"step must not copy the 64 KB raw messages field")
}

func newLargeRawMessages() json.RawMessage {
	return json.RawMessage(`[{"role":"user","content":"` + strings.Repeat("s", 64*1024) + `"}]`)
}

func TestPrefillStep_LargeRawFieldUsesSegmentedBody(t *testing.T) {
	rawMessages := newLargeRawMessages()
	capture := newSegmentedBodyCapture(`{"kv_transfer_params":{}}`)
	withStubDefaultTransport(t, capture.transport)
	gwClient := gateway.NewWithTransport(nil, "http://example.invalid")

	rawStep, err := NewPrefillStep(gwClient, map[string]any{
		config.ParamWorkerFormat: config.WorkerFormatPassthrough,
	})
	require.NoError(t, err)
	step := rawStep.(*PrefillStep)
	newReqCtx := func() *pipeline.RequestContext {
		return &pipeline.RequestContext{
			RequestID:    "req-prefill-seg",
			OriginalPath: reqcommon.PathChatCompletions,
			Body: map[string]any{
				"messages": rawMessages,
				"model":    "llama-3",
			},
		}
	}
	probe := newReqCtx()
	format := resolveFormat(step.workerFormat, probe.OriginalPath)
	expectedBody, _, err := step.buildPrefillBody(context.Background(), probe, format)
	require.NoError(t, err)
	want, err := reqcommon.MarshalRequestBody(expectedBody)
	require.NoError(t, err)

	capture.assertSegmented(t, len(rawMessages), want, func() error {
		return step.Execute(context.Background(), newReqCtx())
	})
}

func TestEncodeStep_LargeRawFieldUsesSegmentedBody(t *testing.T) {
	rawMessages := newLargeRawMessages()
	capture := newSegmentedBodyCapture(`{}`)
	withStubDefaultTransport(t, capture.transport)
	gwClient := gateway.NewWithTransport(nil, "http://example.invalid")

	rawStep, err := NewEncodeStep(gwClient, map[string]any{
		config.ParamWorkerFormat: config.WorkerFormatPassthrough,
	})
	require.NoError(t, err)
	step := rawStep.(*EncodeStep)
	newBody := func() map[string]any {
		return map[string]any{
			"messages": rawMessages,
			"model":    "llama-3",
		}
	}
	want, err := reqcommon.MarshalRequestBody(newBody())
	require.NoError(t, err)

	capture.assertSegmented(t, len(rawMessages), want, func() error {
		reqCtx := &pipeline.RequestContext{
			RequestID:    "req-encode-seg",
			OriginalPath: reqcommon.PathChatCompletions,
		}
		_, _, execErr := step.executeOne(context.Background(), logr.Discard(), reqCtx, 0, newBody(), reqcommon.APITypeChatCompletions)
		return execErr
	})
}

func TestRenderStep_LargeRawFieldUsesSegmentedBody(t *testing.T) {
	rawMessages := newLargeRawMessages()
	capture := newSegmentedBodyCapture(`{"token_ids":[1,2,3]}`)

	rawStep, err := NewRenderStep(nil, map[string]any{"address": "http://example.invalid"})
	require.NoError(t, err)
	step := rawStep.(*RenderStep)
	step.client.Transport = capture.transport
	renderBody := map[string]any{
		"messages": rawMessages,
		"model":    "llama-3",
	}
	want, err := reqcommon.MarshalRequestBody(renderBody)
	require.NoError(t, err)

	capture.assertSegmented(t, len(rawMessages), want, func() error {
		reqCtx := &pipeline.RequestContext{
			RequestID:    "req-render-seg",
			OriginalPath: reqcommon.PathChatCompletions,
			Body: map[string]any{
				"messages": rawMessages,
				"model":    "llama-3",
			},
		}
		return step.Execute(context.Background(), reqCtx)
	})
}
