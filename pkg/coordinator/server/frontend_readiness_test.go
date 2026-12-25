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
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
)

func getReadyz(srv *Server) *httptest.ResponseRecorder {
	rec := httptest.NewRecorder()
	srv.httpServer.Handler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, pathReadyz, nil))
	return rec
}

func TestLoopbackReadyzFollowsFrontend(t *testing.T) {
	recorder := setupSpanRecorder(t)
	var status atomic.Int32
	frontend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet || r.URL.Path != "/health_generate" {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		w.WriteHeader(int(status.Load()))
	}))
	t.Cleanup(frontend.Close)
	srv := newLoopbackServer(t, loopbackConfig(frontend.Listener.Addr().String()))

	for _, step := range []struct{ frontendStatus, want int }{
		{http.StatusServiceUnavailable, http.StatusServiceUnavailable},
		{http.StatusOK, http.StatusOK},
	} {
		status.Store(int32(step.frontendStatus))
		require.Equal(t, step.want, getReadyz(srv).Code, "frontend status %d", step.frontendStatus)
	}

	frontend.Close()
	require.Equal(t, http.StatusServiceUnavailable, getReadyz(srv).Code)
	require.Empty(t, recorder.Ended(), "readiness checks are not traced")
}

func TestLoopbackHealthzIgnoresFrontend(t *testing.T) {
	frontend := httptest.NewServer(http.NotFoundHandler())
	frontend.Close()
	srv := newLoopbackServer(t, loopbackConfig(frontend.Listener.Addr().String()))

	rec := httptest.NewRecorder()
	srv.httpServer.Handler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, pathHealthz, nil))

	require.Equal(t, http.StatusOK, rec.Code)
}

func TestFrontendReadinessPathPerEngine(t *testing.T) {
	for _, tc := range []struct{ engine, want string }{
		{config.LoopbackEngineVLLM, "/health_generate"},
		{config.LoopbackEngineSGLang, "/readyz"},
	} {
		t.Run(tc.engine, func(t *testing.T) {
			frontend, capture := newCapturingUpstream(t, http.StatusOK, "")
			readiness := newFrontendReadiness(config.FrontendLoopbackConfig{
				Engine: tc.engine, FrontendAddr: frontend.Listener.Addr().String(),
			}, 5*time.Second)

			require.NoError(t, readiness.Ready())

			_, path, _, _, _ := capture.get()
			require.Equal(t, tc.want, path)
		})
	}
}

func TestFrontendReadinessTimesOut(t *testing.T) {
	frontend := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
		<-r.Context().Done()
	}))
	t.Cleanup(frontend.Close)
	readiness := newFrontendReadiness(config.FrontendLoopbackConfig{
		Engine: config.LoopbackEngineVLLM, FrontendAddr: frontend.Listener.Addr().String(),
	}, 10*time.Millisecond)

	require.ErrorIs(t, readiness.Ready(), context.DeadlineExceeded)
}
