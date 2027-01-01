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
}
