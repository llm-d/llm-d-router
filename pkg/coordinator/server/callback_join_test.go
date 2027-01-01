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

package server

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	promtestutil "github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel/baggage"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps/asyncbroker"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

const callbackUnmatchedTotal = "llm_d_coordinator_callback_unmatched_total"

// newCallbackRequest builds the /generate call that sgl-router sends for the
// client request it received under correlationID.
func newCallbackRequest(ctx context.Context, correlationID string) *http.Request {
	req := httptest.NewRequestWithContext(ctx, http.MethodPost, reqcommon.PathSGLangGenerate, strings.NewReader(`{"rid":"engine-rid","input_ids":[1,2]}`))
	if correlationID != "" {
		req.Header.Set(reqcommon.RequestIDHeaderKey, correlationID)
	}
	return req
}

func sglangLoopbackConfig(frontend string) config.ServerConfig {
	cfg := loopbackConfig(frontend)
	cfg.Loopback.Engine = config.LoopbackEngineSGLang
	return cfg
}

func newSGLangLoopbackServer(t *testing.T, cfg config.ServerConfig, steps []pipeline.Step, opts ...Option) *Server {
	t.Helper()
	srv, err := New(cfg, pipeline.New(steps), gateway.NewWithTransport(&http.Transport{}, stubGatewayURL), opts...)
	require.NoError(t, err)
	return srv
}

// openCorrelationID returns the correlation ID of a client request that stays
// open until the test ends.
func openCorrelationID(t *testing.T, srv *Server) string {
	t.Helper()
	slot := srv.renderSlots.acquire()
	t.Cleanup(slot.release)
	id, release := srv.forwarded.add(t.Context(), &pipeline.RequestContext{
		RequestID:       "client-id",
		OriginalHeaders: http.Header{"X-Tenant": {"tenant"}},
	}, slot)
	t.Cleanup(release)
	return id
}

func newChatRequest(ctx context.Context) *http.Request {
	return httptest.NewRequestWithContext(ctx, http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(`{"model":"m"}`))
}

// Two concurrent clients send the same request ID, and each gets two callbacks.
func TestLoopbackCallbackJoinsClientRequest(t *testing.T) {
	const requestID, callbacks = "same-id", 2
	reg := newMetricsRegistry(t)
	tenants := []string{"tenant-a", "tenant-b"}

	type observed struct{ tenant, requestID, headerID, profile, body string }
	seen := make(chan observed, len(tenants)*callbacks)
	step := stubStep{name: "decode", fn: func(_ context.Context, rc *pipeline.RequestContext) error {
		seen <- observed{
			tenant:    rc.OriginalHeaders.Get(metadata.FlowFairnessIDKey),
			requestID: rc.RequestID,
			headerID:  rc.OriginalHeaders.Get(reqcommon.RequestIDHeaderKey),
			profile:   rc.OriginalHeaders.Get(reqcommon.EPPProfileHeaderKey),
			body:      string(rc.OriginalBody),
		}
		// A step may rewrite the headers of its own request.
		rc.OriginalHeaders.Set(metadata.FlowFairnessIDKey, "rewritten")
		return nil
	}}

	correlationIDs := make(chan string, len(tenants))
	var bothOpen sync.WaitGroup
	bothOpen.Add(len(tenants))
	var srv *Server
	frontend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		correlationID := r.Header.Get(reqcommon.RequestIDHeaderKey)
		correlationIDs <- correlationID
		bothOpen.Done()
		bothOpen.Wait()
		for range callbacks {
			srv.callbackServer.Handler.ServeHTTP(httptest.NewRecorder(), newCallbackRequest(r.Context(), correlationID))
		}
		w.Header().Set(reqcommon.RequestIDHeaderKey, correlationID)
	}))
	t.Cleanup(frontend.Close)
	srv = newSGLangLoopbackServer(t, sglangLoopbackConfig(frontend.Listener.Addr().String()), []pipeline.Step{step})

	responses := make([]*httptest.ResponseRecorder, len(tenants))
	var clients sync.WaitGroup
	for i, tenant := range tenants {
		responses[i] = httptest.NewRecorder()
		req := newChatRequest(t.Context())
		req.Header.Set(reqcommon.RequestIDHeaderKey, requestID)
		req.Header.Set(metadata.FlowFairnessIDKey, tenant)
		req.Header.Set(reqcommon.EPPProfileHeaderKey, "decode")
		clients.Go(func() { srv.httpServer.Handler.ServeHTTP(responses[i], req) })
	}
	clients.Wait()

	first, second := <-correlationIDs, <-correlationIDs
	require.NotEqual(t, first, second)
	require.NotContains(t, []string{first, second}, requestID)
	for _, rec := range responses {
		require.Equal(t, http.StatusOK, rec.Code)
		require.Equal(t, []string{requestID}, rec.Result().Header.Values(reqcommon.RequestIDHeaderKey))
	}

	close(seen)
	var got []observed
	want := make([]observed, 0, len(tenants)*callbacks)
	for o := range seen {
		got = append(got, o)
	}
	for _, tenant := range tenants {
		for range callbacks {
			want = append(want, observed{tenant: tenant, requestID: requestID, headerID: requestID, body: `{"rid":"engine-rid","input_ids":[1,2]}`})
		}
	}
	require.ElementsMatch(t, want, got)

	model := map[string]string{"model_name": "m"}
	require.Equal(t, float64(len(tenants)), promtestutil.ToFloat64(mustCounter(t, reg, "llm_d_coordinator_request_total", model)))
	require.Zero(t, promtestutil.ToFloat64(mustRequestRunningGauge(t, reg, model)))
	require.Zero(t, seriesCount(t, reg, "llm_d_coordinator_request_error_total"))
	require.Zero(t, seriesCount(t, reg, callbackUnmatchedTotal))
}

func TestLoopbackCallbackJoinsClientTrace(t *testing.T) {
	recorder := setupSpanRecorder(t)
	var callbackBaggage string
	step := stubStep{name: "decode", fn: func(ctx context.Context, _ *pipeline.RequestContext) error {
		callbackBaggage = baggage.FromContext(ctx).String()
		return nil
	}}
	var srv *Server
	frontend := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
		req := newCallbackRequest(r.Context(), r.Header.Get(reqcommon.RequestIDHeaderKey))
		req.Header.Set("traceparent", "00-11111111111111111111111111111111-1111111111111111-01")
		req.Header.Set("baggage", "from=callback")
		srv.callbackServer.Handler.ServeHTTP(httptest.NewRecorder(), req)
	}))
	t.Cleanup(frontend.Close)
	srv = newSGLangLoopbackServer(t, sglangLoopbackConfig(frontend.Listener.Addr().String()), []pipeline.Step{step})

	req := newChatRequest(t.Context())
	req.Header.Set("traceparent", "00-"+upstreamTraceID+"-"+upstreamSpanID+"-01")
	req.Header.Set("baggage", "from=client")
	srv.httpServer.Handler.ServeHTTP(httptest.NewRecorder(), req)

	requireCallbackSpanParent(t, recorder)
	require.Equal(t, "from=client", callbackBaggage)
}

// requireCallbackSpanParent checks that the callback span is a child of the
// client request span.
func requireCallbackSpanParent(t *testing.T, recorder *tracetest.SpanRecorder) {
	t.Helper()
	var public, callback sdktrace.ReadOnlySpan
	for _, span := range recorder.Ended() {
		if span.SpanKind() != trace.SpanKindServer {
			continue
		}
		if span.Name() == "POST "+reqcommon.PathChatCompletions {
			public = span
		} else {
			callback = span
		}
	}
	require.NotNil(t, public)
	require.NotNil(t, callback)
	require.Equal(t, upstreamTraceID, callback.SpanContext().TraceID().String())
	require.Equal(t, public.SpanContext().SpanID(), callback.Parent().SpanID())
}

// blockingStep reports each start on started and runs until its context ends.
func blockingStep(started chan<- struct{}) pipeline.Step {
	return stubStep{name: "decode", fn: func(ctx context.Context, _ *pipeline.RequestContext) error {
		started <- struct{}{}
		<-ctx.Done()
		return ctx.Err()
	}}
}

// The frontend transport returns only after its callbacks, so the end of the
// client request cannot cancel them.
func TestLoopbackClientDisconnectCancelsCallbacks(t *testing.T) {
	const callbacks = 2
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	clientCtx, disconnect := context.WithCancel(ctx)
	defer disconnect()
	started := make(chan struct{}, callbacks)
	var srv *Server
	transport := loopbackRoundTripFunc(func(r *http.Request) (*http.Response, error) {
		var running sync.WaitGroup
		for range callbacks {
			req := newCallbackRequest(ctx, r.Header.Get(reqcommon.RequestIDHeaderKey))
			running.Go(func() { srv.callbackServer.Handler.ServeHTTP(httptest.NewRecorder(), req) })
			<-started
		}
		disconnect()
		running.Wait()
		return nil, context.Canceled
	})
	srv = newSGLangLoopbackServer(t, sglangLoopbackConfig("127.0.0.1:8000"), []pipeline.Step{blockingStep(started)}, WithFrontendTransport(transport))

	srv.httpServer.Handler.ServeHTTP(httptest.NewRecorder(), newChatRequest(clientCtx))
	require.NoError(t, ctx.Err(), "callbacks outlived the client request")
}

// The client stays connected, so only the end of its request can cancel the
// callback that the frontend left running.
func TestLoopbackResponseEndCancelsCallbacks(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	started := make(chan struct{}, 1)
	done := make(chan struct{})
	callback := httptest.NewRecorder()
	var srv *Server
	frontend := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
		req := newCallbackRequest(ctx, r.Header.Get(reqcommon.RequestIDHeaderKey))
		go func() {
			defer close(done)
			srv.callbackServer.Handler.ServeHTTP(callback, req)
		}()
		<-started
	}))
	t.Cleanup(frontend.Close)
	srv = newSGLangLoopbackServer(t, sglangLoopbackConfig(frontend.Listener.Addr().String()), []pipeline.Step{blockingStep(started)})

	rec := httptest.NewRecorder()
	srv.httpServer.Handler.ServeHTTP(rec, newChatRequest(t.Context()))
	require.Equal(t, http.StatusOK, rec.Code)
	<-done
	require.NoError(t, ctx.Err(), "the callback outlived the client request")
	require.Equal(t, http.StatusRequestTimeout, callback.Code)
}

func TestSGLangCallbackDataParallelRank(t *testing.T) {
	for _, tc := range []struct {
		name         string
		policy       reqcommon.BodyFieldsSanitizationPolicy
		callbackRank string
		want         string
	}{
		{"trust_caller", reqcommon.BodyFieldsSanitizationPolicyTrustCaller, "3", "3"},
		{"trust_caller_callback_without_rank", reqcommon.BodyFieldsSanitizationPolicyTrustCaller, "", ""},
		{"strip", reqcommon.BodyFieldsSanitizationPolicyStrip, "3", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			step := &capturingStep{}
			var srv *Server
			frontend := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
				req := newCallbackRequest(r.Context(), r.Header.Get(reqcommon.RequestIDHeaderKey))
				if tc.callbackRank != "" {
					req.Header.Set(routing.DataParallelRankHeader, tc.callbackRank)
				}
				srv.callbackServer.Handler.ServeHTTP(httptest.NewRecorder(), req)
			}))
			t.Cleanup(frontend.Close)
			cfg := sglangLoopbackConfig(frontend.Listener.Addr().String())
			cfg.BodyFieldsSanitizationPolicy = tc.policy
			srv = newSGLangLoopbackServer(t, cfg, []pipeline.Step{step})

			req := newChatRequest(t.Context())
			req.Header.Set(routing.DataParallelRankHeader, "7")
			srv.httpServer.Handler.ServeHTTP(httptest.NewRecorder(), req)
			require.NotNil(t, step.captured)
			require.Equal(t, tc.want, step.captured.OriginalHeaders.Get(routing.DataParallelRankHeader))
		})
	}
}

// sgl-router needs the /generate output, not a queued-request envelope.
func TestSGLangCallbackIgnoresAsyncMode(t *testing.T) {
	const tenantHeader = "x-llm-d-tenant"
	for _, tc := range []struct {
		name       string
		modeHeader string
		params     map[string]any
	}{
		{"default_header", "x-llm-d-async-mode", nil},
		{"configured_header", "x-serving-mode", map[string]any{"mode_header": "x-serving-mode"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			params := map[string]any{"redis_url": "redis://" + miniredis.RunT(t).Addr(), "wakeup_mode": "poll"}
			for name, value := range tc.params {
				params[name] = value
			}
			async, err := asyncbroker.New(nil, params)
			require.NoError(t, err)
			t.Cleanup(func() { _ = async.(io.Closer).Close() })
			step := &capturingStep{}
			var srv *Server
			frontend := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
				srv.callbackServer.Handler.ServeHTTP(httptest.NewRecorder(), newCallbackRequest(r.Context(), r.Header.Get(reqcommon.RequestIDHeaderKey)))
			}))
			t.Cleanup(frontend.Close)
			srv = newSGLangLoopbackServer(t, sglangLoopbackConfig(frontend.Listener.Addr().String()), []pipeline.Step{async, step})

			req := newChatRequest(t.Context())
			req.Header.Set(tc.modeHeader, "enqueue")
			req.Header.Set(tenantHeader, "team-a")
			srv.httpServer.Handler.ServeHTTP(httptest.NewRecorder(), req)

			require.NotNil(t, step.captured, "async-broker answered the callback")
			headers := step.captured.OriginalHeaders
			require.Empty(t, headers.Get(tc.modeHeader))
			require.Equal(t, "team-a", headers.Get(tenantHeader))
		})
	}
}

func TestSGLangCallbackRejectsUnmatched(t *testing.T) {
	step := &capturingStep{}
	var staleID string
	transport := loopbackRoundTripFunc(func(r *http.Request) (*http.Response, error) {
		staleID = r.Header.Get(reqcommon.RequestIDHeaderKey)
		panic("frontend transport")
	})
	srv := newSGLangLoopbackServer(t, sglangLoopbackConfig("127.0.0.1:8000"), []pipeline.Step{step}, WithFrontendTransport(transport))
	// The panic ends the client request, so its correlation ID must be stale.
	require.Panics(t, func() { srv.handleInference(httptest.NewRecorder(), newChatRequest(t.Context())) })
	require.NotEmpty(t, staleID)
	openID := openCorrelationID(t, srv)

	for _, tc := range []struct{ name, id, reason, wantLog string }{
		{"missing", "", "missing_id", "{}"},
		{"unknown", "unknown-id", "unknown_id", "unknown-id"},
		{"truncated", openID[:len(openID)-1], "unknown_id", openID[:len(openID)-1]},
		{"stale", staleID, "unknown_id", staleID},
		{"unsafe_to_log", "bad id", "unknown_id", "<redacted>"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reg := newMetricsRegistry(t)
			rec := httptest.NewRecorder()
			lines := handlerLogLines(t, func() {
				srv.callbackServer.Handler.ServeHTTP(rec, newCallbackRequest(t.Context(), tc.id))
			})
			require.Equal(t, http.StatusForbidden, rec.Code)
			require.Nil(t, step.captured)
			require.Equal(t, 1, seriesCount(t, reg, callbackUnmatchedTotal))
			require.Equal(t, 1.0, promtestutil.ToFloat64(mustCounter(t, reg, callbackUnmatchedTotal, map[string]string{"reason": tc.reason})))
			require.Len(t, lines, 1)
			require.Contains(t, lines[0], `"reason"="`+tc.reason+`"`)
			require.Contains(t, lines[0], tc.wantLog)
		})
	}
}

func TestSGLangLoopbackLogsCorrelationID(t *testing.T) {
	var correlationID string
	frontend := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
		correlationID = r.Header.Get(reqcommon.RequestIDHeaderKey)
	}))
	t.Cleanup(frontend.Close)
	srv := newSGLangLoopbackServer(t, sglangLoopbackConfig(frontend.Listener.Addr().String()), []pipeline.Step{&capturingStep{}})
	req := newChatRequest(t.Context())
	req.Header.Set(reqcommon.RequestIDHeaderKey, "client-id")
	lines := handlerLogLines(t, func() { srv.httpServer.Handler.ServeHTTP(httptest.NewRecorder(), req) })
	require.Len(t, lines, 1)
	require.Contains(t, lines[0], "received request")
	require.Contains(t, lines[0], "client-id")
	require.Contains(t, lines[0], `"correlationID"="`+correlationID+`"`)
}

// GrpcLlm sends no x-request-id, so the client request ID is forwarded as is
// and callbacks run on their own metadata.
func TestVLLMLoopbackDoesNotJoinCallbacks(t *testing.T) {
	reg := newMetricsRegistry(t)
	step := &capturingStep{}
	var frontendID string
	var srv *Server
	frontend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		frontendID = r.Header.Get(reqcommon.RequestIDHeaderKey)
		req := httptest.NewRequestWithContext(r.Context(), http.MethodPost, vllmpb.Inference_GenerateStream_FullMethodName,
			strings.NewReader(string(grpctest.Frame(t, &vllmpb.GenerateRequest{Model: "m"}))))
		req.Header.Set(metadata.FlowFairnessIDKey, "callback-tenant")
		srv.callbackServer.Handler.ServeHTTP(httptest.NewRecorder(), req)
		w.Header().Set(reqcommon.RequestIDHeaderKey, frontendID)
	}))
	t.Cleanup(frontend.Close)
	srv = newLoopbackServer(t, loopbackConfig(frontend.Listener.Addr().String()), step)

	req := newChatRequest(t.Context())
	req.Header.Set(reqcommon.RequestIDHeaderKey, "client-id")
	req.Header.Set(metadata.FlowFairnessIDKey, "client-tenant")
	rec := httptest.NewRecorder()
	srv.httpServer.Handler.ServeHTTP(rec, req)

	require.Equal(t, "client-id", frontendID)
	require.Equal(t, []string{"client-id"}, rec.Result().Header.Values(reqcommon.RequestIDHeaderKey))
	require.NotNil(t, step.captured)
	require.Equal(t, "callback-tenant", step.captured.OriginalHeaders.Get(metadata.FlowFairnessIDKey))
	require.Zero(t, seriesCount(t, reg, callbackUnmatchedTotal))
}

func BenchmarkForwardedRequests(b *testing.B) {
	req := &pipeline.RequestContext{RequestID: "client-id", OriginalHeaders: http.Header{}}
	b.Run("add_find_release", func(b *testing.B) {
		var forwarded forwardedRequests
		b.ReportAllocs()
		b.RunParallel(func(pb *testing.PB) {
			for pb.Next() {
				id, release := forwarded.add(context.Background(), req, nil)
				if forwarded.find(id) == nil {
					b.Error("open request not found")
				}
				release()
			}
		})
	})

	var forwarded forwardedRequests
	id, release := forwarded.add(context.Background(), req, nil)
	defer release()
	for _, tc := range []struct {
		name, value string
		found       bool
	}{
		{"find_open", id, true},
		{"find_missing", "", false},
		{"find_not_uuid", strings.Repeat("0123456-", 16), false},
	} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			b.RunParallel(func(pb *testing.PB) {
				for pb.Next() {
					if (forwarded.find(tc.value) != nil) != tc.found {
						b.Error("unexpected lookup result")
					}
				}
			})
		})
	}
}
