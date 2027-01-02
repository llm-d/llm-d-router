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
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"net/http/httputil"
	"net/url"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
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
		second := pool.Get()
		require.Len(t, second, size)
		require.NotSame(t, &buffer[0], &second[0])
		pool.Put(second)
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

func TestSidecarProxyConcurrentStreams(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	const chunkSize = 32 * 1024
	decodeChunk := bytes.Repeat([]byte("d"), chunkSize)
	prefillChunk := bytes.Repeat([]byte("p"), chunkSize)
	resume := make(chan struct{})
	prefillCanceled := make(chan struct{})
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set(reqcommon.HeaderContentType, reqcommon.MediaTypeEventStream)
		switch r.URL.Path {
		case "/prefill":
			_, _ = w.Write(prefillChunk)
			if err := http.NewResponseController(w).Flush(); err != nil {
				return
			}
			select {
			case <-r.Context().Done():
				close(prefillCanceled)
			case <-ctx.Done():
			}
		case "/decode":
			_, _ = w.Write(decodeChunk)
			if err := http.NewResponseController(w).Flush(); err != nil {
				return
			}
			select {
			case <-resume:
				_, _ = w.Write(decodeChunk[:chunkSize-1])
			case <-ctx.Done():
			}
		}
	}))
	t.Cleanup(upstream.Close)

	u, err := url.Parse(upstream.URL)
	require.NoError(t, err)
	server := NewProxy(Config{DecoderURL: u})
	prefiller, err := server.prefillerProxyHandler(u.Host)
	require.NoError(t, err)
	proxies := http.NewServeMux()
	proxies.Handle("/prefill", prefiller)
	proxies.Handle("/decode", server.createDecoderProxyHandler(u, false))
	frontend := httptest.NewServer(proxies)
	t.Cleanup(frontend.Close)

	client := frontend.Client()
	readChunk := func(ctx context.Context, path string, want []byte) io.ReadCloser {
		t.Helper()
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, frontend.URL+path, nil)
		require.NoError(t, err)
		res, err := client.Do(req)
		require.NoError(t, err)
		t.Cleanup(func() { _ = res.Body.Close() })
		require.Equal(t, http.StatusOK, res.StatusCode)
		got := make([]byte, len(want))
		_, err = io.ReadFull(res.Body, got)
		require.NoError(t, err)
		require.True(t, bytes.Equal(want, got), "%s first chunk differs", path)
		return res.Body
	}

	prefillCtx, cancelPrefill := context.WithCancel(ctx)
	defer cancelPrefill()
	prefillBody := readChunk(prefillCtx, "/prefill", prefillChunk)
	decodeBody := readChunk(ctx, "/decode", decodeChunk)

	cancelPrefill()
	_ = prefillBody.Close()
	select {
	case <-prefillCanceled:
	case <-ctx.Done():
		t.Fatal("upstream prefill request remained open after client disconnect")
	}

	close(resume)
	tail, err := io.ReadAll(decodeBody)
	require.NoError(t, err)
	require.True(t, bytes.Equal(decodeChunk[:chunkSize-1], tail), "decode tail differs after prefill disconnect")
}
