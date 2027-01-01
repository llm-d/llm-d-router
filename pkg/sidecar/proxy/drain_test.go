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
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strconv"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
)

func serveDrain(ctx context.Context, s *Server, remoteAddr string) *httptest.ResponseRecorder {
	r := httptest.NewRequestWithContext(ctx, http.MethodPost, "/drain", nil)
	r.RemoteAddr = remoteAddr
	w := httptest.NewRecorder()
	s.drain.serve(w, r, s.logger)
	return w
}

func inferenceRequest(h http.Handler) *httptest.ResponseRecorder {
	r := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions,
		strings.NewReader(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`))
	r.Header.Set(routing.PrefillEndpointHeader, "prefill:8000")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, r)
	return w
}

// newDrainTestRank returns the routes of s with in-memory prefill and decode
// workers. Prefill answers once release is closed.
func newDrainTestRank(s *Server, release <-chan struct{}) http.Handler {
	s.allowlistValidator = &AllowlistValidator{}
	s.setKVConnector()
	h := s.createRoutes()
	s.prefillerProxies.Add("prefill:8000", http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		<-release
		statusHandler(http.StatusOK, `{"kv_transfer_params":{}}`).ServeHTTP(w, r)
	}))
	s.decoderProxy = statusHandler(http.StatusOK, `{"choices":[]}`)
	return h
}

func TestDrainWaitsForPendingPrefillAcrossRanks(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		decoderURL, err := url.Parse("http://127.0.0.1:8001")
		require.NoError(t, err)
		root := NewProxy(Config{DecoderURL: decoderURL, KVConnector: constants.KVConnectorNIXLV2})
		rank := root.Clone()
		release := make(chan struct{})
		rootRoutes := newDrainTestRank(root, release)
		rankRoutes := newDrainTestRank(rank, release)

		pending := make(chan *httptest.ResponseRecorder, 1)
		go func() { pending <- inferenceRequest(rankRoutes) }()
		synctest.Wait()

		drained := make(chan *httptest.ResponseRecorder, 1)
		go func() { drained <- serveDrain(t.Context(), root, "127.0.0.1:5000") }()
		time.Sleep(time.Second)
		require.Empty(t, drained, "drain returned while a request waited for prefill")
		require.Equal(t, http.StatusServiceUnavailable, inferenceRequest(rootRoutes).Code)

		close(release)
		require.Equal(t, http.StatusOK, (<-pending).Code)
		require.Equal(t, http.StatusOK, (<-drained).Code)
		require.Equal(t, http.StatusOK, inferenceRequest(rootRoutes).Code, "admission did not reopen")
	})
}

func TestDrainReopensWhenCallerGivesUp(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := NewProxy(Config{})
		var logged string
		s.logger = funcr.New(func(_, args string) { logged += args }, funcr.Options{})
		release := make(chan struct{})
		h := s.drain.track(func(http.ResponseWriter, *http.Request) { <-release })
		go inferenceRequest(h)
		synctest.Wait()

		ctx, cancel := context.WithTimeout(t.Context(), time.Second)
		defer cancel()
		serveDrain(ctx, s, "[::1]:5000")
		require.ErrorIs(t, ctx.Err(), context.DeadlineExceeded)
		require.Zero(t, s.drain.waiting.Load())
		require.Contains(t, logged, `"active"=1`)
		close(release)
	})
}

func TestDrainRejectsRemoteCaller(t *testing.T) {
	s := NewProxy(Config{})
	require.Equal(t, http.StatusForbidden, serveDrain(t.Context(), s, "10.0.0.7:5000").Code)
}

func TestDrainServedOnMetricsListener(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	s := NewProxy(Config{})
	s.MetricsListener = ln

	ctx, cancel := context.WithCancel(t.Context())
	served := make(chan error, 1)
	go func() { served <- s.serveMetrics(ctx) }()
	defer func() {
		cancel()
		require.NoError(t, <-served)
	}()

	req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, "http://"+ln.Addr().String()+"/drain", nil)
	require.NoError(t, err)
	resp, err := http.DefaultClient.Do(req)
	require.NoError(t, err)
	require.NoError(t, resp.Body.Close())
	require.Equal(t, http.StatusOK, resp.StatusCode)
	require.Equal(t, http.StatusNotFound, drainPost(t, ln.Addr().String(), "/drain/hold/"+firstAttempt))
}

const (
	firstAttempt  = "458f3a23-e4a1-4e31-b859-3b070a3c1887"
	secondAttempt = "8598e80c-172d-4640-953b-7d7a14046351"
)

func drainPost(t *testing.T, addr, path string) int {
	t.Helper()
	req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, "http://"+addr+path, nil)
	require.NoError(t, err)
	resp, err := http.DefaultClient.Do(req)
	require.NoError(t, err)
	require.NoError(t, resp.Body.Close())
	return resp.StatusCode
}

func TestDrainHeldAcrossRanksUntilMatchingRelease(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	decoderURL, err := url.Parse("http://127.0.0.1:8001")
	require.NoError(t, err)
	s := NewProxy(Config{DecoderURL: decoderURL, KVConnector: constants.KVConnectorNIXLV2, EnableHeldDrain: true})
	s.MetricsListener = ln
	ready := make(chan struct{})
	close(ready)
	rank := newDrainTestRank(s.Clone(), ready)
	ctx, cancel := context.WithCancel(t.Context())
	served := make(chan error, 1)
	go func() { served <- s.serveMetrics(ctx) }()
	defer func() { cancel(); require.NoError(t, <-served) }()
	addr := ln.Addr().String()
	require.Equal(t, http.StatusBadRequest, drainPost(t, addr, "/drain/hold/invalid"))
	require.Equal(t, http.StatusOK, drainPost(t, addr, "/drain/hold/"+firstAttempt))
	require.Equal(t, http.StatusOK, drainPost(t, addr, "/drain/hold/"+firstAttempt))
	require.Equal(t, http.StatusConflict, drainPost(t, addr, "/drain/hold/"+secondAttempt))
	require.Equal(t, http.StatusConflict, drainPost(t, addr, "/drain/release/"+secondAttempt))
	require.Equal(t, http.StatusOK, drainPost(t, addr, "/drain"))
	require.Equal(t, http.StatusServiceUnavailable, inferenceRequest(rank).Code)
	reply := httptest.NewRecorder()
	rank.ServeHTTP(reply, httptest.NewRequest(http.MethodPost, "/decode-only", nil))
	require.Equal(t, http.StatusServiceUnavailable, reply.Code)
	health := httptest.NewRecorder()
	rank.ServeHTTP(health, httptest.NewRequest(http.MethodGet, defaultHealthPath, nil))
	require.Equal(t, http.StatusOK, health.Code)
	require.Equal(t, http.StatusOK, drainPost(t, addr, "/drain/release/"+firstAttempt))
	require.Equal(t, http.StatusOK, inferenceRequest(rank).Code)
	require.Equal(t, http.StatusOK, drainPost(t, addr, "/drain/release/"+firstAttempt), "release retry")
	require.Equal(t, http.StatusConflict, drainPost(t, addr, "/drain/release/"+secondAttempt))
	require.Equal(t, http.StatusConflict, drainPost(t, addr, "/drain/hold/"+firstAttempt), "hold after its release")
	require.Equal(t, http.StatusOK, inferenceRequest(rank).Code)
	require.Equal(t, http.StatusOK, drainPost(t, addr, "/drain/hold/"+secondAttempt))
	require.Equal(t, http.StatusConflict, drainPost(t, addr, "/drain/release/"+firstAttempt))
	require.Equal(t, http.StatusServiceUnavailable, inferenceRequest(rank).Code)
}

func heldRequest(ctx context.Context, s *Server, peer string, release bool) int {
	r := httptest.NewRequestWithContext(ctx, http.MethodPost, "/", nil)
	r.RemoteAddr = peer
	r.SetPathValue("attempt", firstAttempt)
	w := httptest.NewRecorder()
	s.drain.held(w, r, s.logger, release)
	return w.Code
}

func TestDrainCanceledHoldRequiresAnotherWait(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := NewProxy(Config{EnableHeldDrain: true})
		const local = "[::1]:5000"
		release := make(chan struct{})
		h := s.drain.track(func(http.ResponseWriter, *http.Request) { <-release })
		go inferenceRequest(h)
		synctest.Wait()
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		result := make(chan int, 1)
		go func() { result <- heldRequest(ctx, s, local, false) }()
		synctest.Wait()
		require.Empty(t, result)
		require.Equal(t, http.StatusConflict, heldRequest(t.Context(), s, local, true))
		cancel()
		require.Equal(t, http.StatusRequestTimeout, <-result)
		close(release)
		synctest.Wait()
		require.Equal(t, http.StatusServiceUnavailable, inferenceRequest(h).Code)
		require.Equal(t, http.StatusOK, heldRequest(t.Context(), s, local, false))
		require.Equal(t, http.StatusForbidden, heldRequest(t.Context(), s, "10.0.0.1:5000", true))
		require.Equal(t, http.StatusServiceUnavailable, inferenceRequest(h).Code)
		require.Equal(t, http.StatusOK, heldRequest(t.Context(), s, local, true))
		require.Equal(t, http.StatusOK, inferenceRequest(h).Code)
	})
}

func TestDrainReleaseAbandonsUnfinishedHold(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := NewProxy(Config{EnableHeldDrain: true})
		const local = "[::1]:5000"
		release := make(chan struct{})
		defer close(release)
		stuck := s.drain.track(func(http.ResponseWriter, *http.Request) { <-release })
		admitted := s.drain.track(func(http.ResponseWriter, *http.Request) {})
		go inferenceRequest(stuck)
		synctest.Wait()

		ctx, cancel := context.WithTimeout(t.Context(), time.Second)
		defer cancel()
		require.Equal(t, http.StatusRequestTimeout, heldRequest(ctx, s, local, false))
		require.Equal(t, http.StatusServiceUnavailable, inferenceRequest(admitted).Code)

		require.Equal(t, http.StatusOK, heldRequest(t.Context(), s, local, true))
		require.Equal(t, http.StatusOK, inferenceRequest(admitted).Code)
		require.Zero(t, s.drain.waiting.Load())

		late, cancelLate := context.WithTimeout(t.Context(), time.Second)
		defer cancelLate()
		require.Equal(t, http.StatusConflict, heldRequest(late, s, local, false), "late hold")
		require.Equal(t, http.StatusOK, inferenceRequest(admitted).Code)
	})
}

func TestHeldDrainForwardsOnlyReadOnlyPaths(t *testing.T) {
	var s *Server
	decoder := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Active", strconv.FormatInt(s.drain.active.Load(), 10))
	}))
	defer decoder.Close()
	decoderURL, err := url.Parse(decoder.URL)
	require.NoError(t, err)

	for _, tt := range []struct {
		name, healthPath, method, target string
		want                             int
	}{
		{"get_metrics", "/sidecar", http.MethodGet, "/metrics", http.StatusOK},
		{"head_metrics", "/sidecar", http.MethodHead, "/metrics", http.StatusOK},
		{"get_models", "/sidecar", http.MethodGet, "/v1/models", http.StatusOK},
		{"get_sglang_loads", "/sidecar", http.MethodGet, "/v1/loads?format=prometheus", http.StatusOK},
		{"get_engine_health", "/sidecar", http.MethodGet, "/health", http.StatusOK},
		{"health_path_is_a_read_path", "/v1/models", http.MethodGet, "/metrics", http.StatusOK},
		{"post_metrics", "/sidecar", http.MethodPost, "/metrics", http.StatusServiceUnavailable},
		{"get_health_generate", "/sidecar", http.MethodGet, "/health_generate", http.StatusServiceUnavailable},
		{"get_realtime", "/sidecar", http.MethodGet, "/v1/realtime", http.StatusServiceUnavailable},
		{"get_release_memory", "/sidecar", http.MethodGet, "/release_memory_occupation", http.StatusServiceUnavailable},
	} {
		t.Run(tt.name, func(t *testing.T) {
			s = NewProxy(Config{DecoderURL: decoderURL, EnableHeldDrain: true, HealthPath: tt.healthPath})
			routes := s.createRoutes()
			require.Equal(t, http.StatusOK, heldRequest(t.Context(), s, "[::1]:5000", false))
			w := httptest.NewRecorder()
			routes.ServeHTTP(w, httptest.NewRequest(tt.method, tt.target, nil))
			require.Equal(t, tt.want, w.Code)
			if tt.want == http.StatusOK {
				require.Equal(t, "0", w.Header().Get("Active"), "a read delays the drain")
			}
		})
	}
}
