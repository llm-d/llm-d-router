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
	"sync"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	promtestutil "github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

func TestLoopbackRejectsAtMaxInflight(t *testing.T) {
	reg := newMetricsRegistry(t)
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	received := make(chan struct{}, 3)
	finish := make(chan struct{})
	frontend := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		received <- struct{}{}
		select {
		case <-finish:
		case <-ctx.Done():
		}
	}))
	t.Cleanup(frontend.Close)
	cfg := loopbackConfig(frontend.Listener.Addr().String())
	cfg.Loopback.MaxInflight = 1
	srv := newLoopbackServer(t, cfg)

	first := serveChatRequest(ctx, srv)
	waitLoopback(ctx, t, received)
	requireRenderInflight(t, reg, 1)

	rejected := httptest.NewRecorder()
	req := newChatRequest(ctx)
	req.Header.Set(reqcommon.RequestIDHeaderKey, "req-2")
	srv.httpServer.Handler.ServeHTTP(rejected, req)
	require.Equal(t, http.StatusServiceUnavailable, rejected.Code)
	require.Equal(t, "1", rejected.Header().Get("Retry-After"))
	require.Equal(t, "req-2", rejected.Header().Get(reqcommon.RequestIDHeaderKey))
	require.JSONEq(t, `{"error":{"message":"too many requests in flight (request_id: req-2)","type":"server_error","code":503}}`, rejected.Body.String())
	require.Equal(t, 1.0, promtestutil.ToFloat64(mustCounter(t, reg, "llm_d_coordinator_request_error_total",
		map[string]string{"model_name": "m", "error_code": coordmetrics.ErrorCodeOverloaded})))
	require.Empty(t, received, "the rejected request must not reach the frontend")
	requireRenderInflight(t, reg, 1)

	close(finish)
	require.Equal(t, http.StatusOK, waitLoopback(ctx, t, first).Code)
	requireRenderInflight(t, reg, 0)
	require.Equal(t, http.StatusOK, waitLoopback(ctx, t, serveChatRequest(ctx, srv)).Code)
}

func TestSGLangCallbackReleasesRenderSlot(t *testing.T) {
	reg := newMetricsRegistry(t)
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	called := make(chan struct{}, 2)
	finish := make(chan struct{})
	var srv *Server
	frontend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		for range 2 {
			rec := httptest.NewRecorder()
			srv.callbackServer.Handler.ServeHTTP(rec, newCallbackRequest(ctx, r.Header.Get(reqcommon.RequestIDHeaderKey)))
			if rec.Code != http.StatusOK {
				t.Errorf("callback status = %d, want %d", rec.Code, http.StatusOK)
			}
		}
		called <- struct{}{}
		select {
		case <-finish:
		case <-ctx.Done():
		}
	}))
	t.Cleanup(frontend.Close)
	cfg := sglangLoopbackConfig(frontend.Listener.Addr().String())
	cfg.Loopback.MaxInflight = 1
	srv = newSGLangLoopbackServer(t, cfg, []pipeline.Step{stubStep{name: "decode"}})

	first := serveChatRequest(ctx, srv)
	waitLoopback(ctx, t, called)
	requireRenderInflight(t, reg, 0)
	second := serveChatRequest(ctx, srv)
	waitLoopback(ctx, t, called)

	close(finish)
	require.Equal(t, http.StatusOK, waitLoopback(ctx, t, first).Code)
	require.Equal(t, http.StatusOK, waitLoopback(ctx, t, second).Code)
	requireRenderInflight(t, reg, 0)
}

func TestSGLangRejectionWithoutCallbackReleasesRenderSlot(t *testing.T) {
	reg := newMetricsRegistry(t)
	frontend, _ := newCapturingUpstream(t, http.StatusBadRequest, `{"error":{"message":"bad prompt"}}`)
	cfg := sglangLoopbackConfig(frontend.Listener.Addr().String())
	cfg.Loopback.MaxInflight = 1
	srv := newSGLangLoopbackServer(t, cfg, []pipeline.Step{stubStep{name: "decode"}})
	for range 2 {
		rec := httptest.NewRecorder()
		srv.httpServer.Handler.ServeHTTP(rec, newChatRequest(t.Context()))
		require.Equal(t, http.StatusBadRequest, rec.Code)
		requireRenderInflight(t, reg, 0)
	}
}

func TestRenderSlotsConcurrentAcquire(t *testing.T) {
	const limit, requests = 4, 64
	slots := newRenderSlots(limit)
	for range 200 {
		acquired := make(chan *renderSlot, requests)
		start := make(chan struct{})
		var running sync.WaitGroup
		for range requests {
			running.Go(func() {
				<-start
				if slot := slots.acquire(); slot != nil {
					acquired <- slot
				}
			})
		}
		close(start)
		running.Wait()
		close(acquired)
		require.Len(t, acquired, limit)
		for slot := range acquired {
			slot.release()
		}
	}
}

// The frontend answers without waiting for its callbacks, so the end of the
// request and both callbacks race to release one slot.
func TestSGLangConcurrentCallbacksReleaseRenderSlotOnce(t *testing.T) {
	const limit, requests = 4, 200
	reg := newMetricsRegistry(t)
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	var srv *Server
	var running sync.WaitGroup
	frontend := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
		correlationID := r.Header.Get(reqcommon.RequestIDHeaderKey)
		for range 2 {
			running.Go(func() {
				srv.callbackServer.Handler.ServeHTTP(httptest.NewRecorder(), newCallbackRequest(ctx, correlationID))
			})
		}
	}))
	t.Cleanup(frontend.Close)
	cfg := sglangLoopbackConfig(frontend.Listener.Addr().String())
	cfg.Loopback.MaxInflight = limit
	srv = newSGLangLoopbackServer(t, cfg, []pipeline.Step{stubStep{name: "decode"}})

	for range limit {
		running.Go(func() {
			for range requests {
				srv.httpServer.Handler.ServeHTTP(httptest.NewRecorder(), newChatRequest(ctx))
			}
		})
	}
	done := make(chan struct{})
	go func() {
		running.Wait()
		close(done)
	}()
	waitLoopback(ctx, t, done)

	requireRenderInflight(t, reg, 0)
	require.Empty(t, srv.renderSlots)
	require.Zero(t, seriesCount(t, reg, "llm_d_coordinator_request_error_total"))
}

func requireRenderInflight(t *testing.T, reg *prometheus.Registry, want float64) {
	t.Helper()
	require.Equal(t, want, promtestutil.ToFloat64(mustGauge(t, reg, "llm_d_coordinator_render_inflight", nil)))
}

func serveChatRequest(ctx context.Context, srv *Server) <-chan *httptest.ResponseRecorder {
	done := make(chan *httptest.ResponseRecorder, 1)
	go func() {
		rec := httptest.NewRecorder()
		srv.httpServer.Handler.ServeHTTP(rec, newChatRequest(ctx))
		done <- rec
	}()
	return done
}
