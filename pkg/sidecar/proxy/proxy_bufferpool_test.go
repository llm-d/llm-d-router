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
	"bytes"
	"net/http"
	"net/http/httptest"
	"net/http/httputil"
	"net/url"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestSidecarProxyBuffers(t *testing.T) {
	body := make([]byte, 64*1024+1)
	for i := range body {
		body[i] = byte(i ^ (i >> 8))
	}
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write(body)
	}))
	t.Cleanup(upstream.Close)

	u, err := url.Parse(upstream.URL)
	require.NoError(t, err)
	server := NewProxy(Config{DecoderURL: u})
	decoder := server.createDecoderProxyHandler(u, false)
	prefiller, err := server.prefillerProxyHandler(u.Host)
	require.NoError(t, err)
	encoder, err := server.encoderProxyHandler(u.Host)
	require.NoError(t, err)

	for _, tt := range []struct {
		name    string
		handler http.Handler
	}{
		{name: "decoder", handler: decoder},
		{name: "prefiller", handler: prefiller},
		{name: "encoder", handler: encoder},
	} {
		t.Run(tt.name, func(t *testing.T) {
			response := httptest.NewRecorder()
			tt.handler.ServeHTTP(response, httptest.NewRequest(http.MethodGet, "/", nil))
			require.Equal(t, http.StatusOK, response.Code)
			require.True(t, bytes.Equal(body, response.Body.Bytes()), "proxied body differs")

			proxy, ok := tt.handler.(*httputil.ReverseProxy)
			require.True(t, ok)
			require.NotNil(t, proxy.BufferPool)
			require.Same(t, decoder.BufferPool, proxy.BufferPool)
		})
	}

	t.Run("buffer_shape", func(t *testing.T) {
		const size = 32768
		pool := decoder.BufferPool
		require.NotNil(t, pool)
		buffer := pool.Get()
		require.Len(t, buffer, size)
		require.Equal(t, size, cap(buffer))
		pool.Put(buffer[:0])
		buffer = pool.Get()
		require.Len(t, buffer, size)
		require.Equal(t, size, cap(buffer))
		pool.Put(buffer)

		for _, capacity := range []int{size - 1, size + 1} {
			pool.Put(make([]byte, 0, capacity))
			buffer = pool.Get()
			require.Len(t, buffer, size)
			require.Equal(t, size, cap(buffer))
			pool.Put(buffer)
		}
	})
}
