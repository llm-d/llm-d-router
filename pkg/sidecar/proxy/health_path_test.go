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
	"net/http"
	"net/http/httptest"
	"net/url"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestValidateHealthPath(t *testing.T) {
	tests := []struct {
		name      string
		path      string
		wantError bool
	}{
		{name: "default_health", path: "/health"},
		{name: "custom_proxy_health", path: "/proxy/health"},
		{name: "healthz", path: "/healthz"},
		{name: "empty", path: "", wantError: true},
		{name: "root_only", path: "/", wantError: true},
		{name: "missing_leading_slash", path: "proxy/health", wantError: true},
		{name: "trailing_slash", path: "/proxy/health/", wantError: true},
		{name: "double_slash", path: "/proxy//health", wantError: true},
		{name: "dot_segment", path: "/proxy/../health", wantError: true},
		{name: "query_string", path: "/proxy/health?verbose=1", wantError: true},
		{name: "fragment", path: "/proxy/health#top", wantError: true},
		{name: "wildcard_braces", path: "/proxy/{id}", wantError: true},
		{name: "percent_encoded", path: "/proxy%2Fhealth", wantError: true},
		{name: "whitespace", path: "/proxy health", wantError: true},
		{name: "tab", path: "/proxy\thealth", wantError: true},
		{name: "nul_byte", path: "/proxy\x00health", wantError: true},
		{name: "del_byte", path: "/proxy\x7fhealth", wantError: true},
		{name: "chat_completions", path: "/v1/chat/completions", wantError: true},
		{name: "completions", path: "/v1/completions", wantError: true},
		{name: "vllm_grpc_generate", path: "/vllm.Inference/Generate", wantError: true},
		{name: "sglang_grpc_generate", path: "/sglang.api.v1.SglangService/Generate", wantError: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			opts, fs := newTestOptions(t)
			require.NoError(t, fs.Parse([]string{"--health-path=" + tt.path}))
			require.NoError(t, opts.Complete())
			err := opts.Validate()
			if tt.wantError {
				require.ErrorContains(t, err, "--health-path")
			} else {
				require.NoError(t, err)
			}
		})
	}
}

func TestProxyHealthPathRouting(t *testing.T) {
	var decoderHits atomic.Int32
	var decoderStatus atomic.Int32
	decoderStatus.Store(http.StatusServiceUnavailable)

	decoder := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		decoderHits.Add(1)
		w.Header().Set("X-From-Decoder", r.URL.Path)
		w.WriteHeader(int(decoderStatus.Load()))
	}))
	defer decoder.Close()

	decoderURL, err := url.Parse(decoder.URL)
	require.NoError(t, err)

	t.Run("default_intercepts_health", func(t *testing.T) {
		decoderHits.Store(0)
		p := NewProxy(Config{DecoderURL: decoderURL})
		handler := p.createRoutes()

		rec := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodGet, "/health", nil)
		handler.ServeHTTP(rec, req)

		require.Equal(t, http.StatusOK, rec.Code)
		require.Empty(t, rec.Header().Get("X-From-Decoder"))
		require.Zero(t, decoderHits.Load())

		rec = httptest.NewRecorder()
		handler.ServeHTTP(rec, httptest.NewRequest(http.MethodHead, "/health", nil))
		require.Equal(t, http.StatusOK, rec.Code)
		require.Empty(t, rec.Header().Get("X-From-Decoder"))
		require.Zero(t, decoderHits.Load())
	})

	t.Run("custom_health_path_passes_through_health_to_decoder", func(t *testing.T) {
		decoderHits.Store(0)
		decoderStatus.Store(http.StatusServiceUnavailable)
		p := NewProxy(Config{
			DecoderURL: decoderURL,
			HealthPath: "/proxy/health",
		})
		handler := p.createRoutes()

		// Proxy's own health path responds 200 without hitting the decoder.
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/proxy/health", nil))
		require.Equal(t, http.StatusOK, rec.Code)
		require.Empty(t, rec.Header().Get("X-From-Decoder"))
		require.Zero(t, decoderHits.Load())

		// GET /health passes through to the decoder and reflects decoder health (503).
		rec = httptest.NewRecorder()
		handler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/health", nil))
		require.Equal(t, http.StatusServiceUnavailable, rec.Code)
		require.Equal(t, "/health", rec.Header().Get("X-From-Decoder"))
		require.Equal(t, int32(1), decoderHits.Load())

		// When decoder recovers, GET /health returns 200 from the decoder.
		decoderStatus.Store(http.StatusOK)
		rec = httptest.NewRecorder()
		handler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/health", nil))
		require.Equal(t, http.StatusOK, rec.Code)
		require.Equal(t, "/health", rec.Header().Get("X-From-Decoder"))
		require.Equal(t, int32(2), decoderHits.Load())

		// HEAD follows GET: the proxy answers HEAD on its own path and
		// forwards HEAD /health to the decoder.
		rec = httptest.NewRecorder()
		handler.ServeHTTP(rec, httptest.NewRequest(http.MethodHead, "/proxy/health", nil))
		require.Equal(t, http.StatusOK, rec.Code)
		require.Empty(t, rec.Header().Get("X-From-Decoder"))
		require.Equal(t, int32(2), decoderHits.Load())

		rec = httptest.NewRecorder()
		handler.ServeHTTP(rec, httptest.NewRequest(http.MethodHead, "/health", nil))
		require.Equal(t, http.StatusOK, rec.Code)
		require.Equal(t, "/health", rec.Header().Get("X-From-Decoder"))
		require.Equal(t, int32(3), decoderHits.Load())
	})
}
