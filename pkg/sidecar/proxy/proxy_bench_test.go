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
	"testing"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

type countingResponseWriter struct {
	header          http.Header
	status, written int
}

func (w *countingResponseWriter) Header() http.Header  { return w.header }
func (w *countingResponseWriter) WriteHeader(code int) { w.status = code }
func (w *countingResponseWriter) Flush()               {}
func (w *countingResponseWriter) Write(p []byte) (int, error) {
	w.written += len(p)
	return len(p), nil
}

func BenchmarkDecoderProxyServeHTTP(b *testing.B) {
	for _, tc := range []struct {
		name         string
		chunks, size int
	}{
		{"small", 1, 128},
		{"fixed", 1, 64 * 1024},
		{"stream", 32, 1024},
	} {
		b.Run(tc.name, func(b *testing.B) {
			chunk := make([]byte, tc.size)
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				if tc.chunks == 1 {
					_, _ = w.Write(chunk)
					return
				}
				w.Header().Set(reqcommon.HeaderContentType, reqcommon.MediaTypeEventStream)
				for range tc.chunks {
					_, _ = w.Write(chunk)
					if err := http.NewResponseController(w).Flush(); err != nil {
						return
					}
				}
			}))
			defer upstream.Close()
			u, err := url.Parse(upstream.URL)
			if err != nil {
				b.Fatal(err)
			}
			decoder := NewProxy(Config{DecoderURL: u}).createDecoderProxyHandler(u, false)
			req := httptest.NewRequest(http.MethodGet, "/", nil)
			b.ReportAllocs()
			for b.Loop() {
				w := &countingResponseWriter{header: make(http.Header)}
				decoder.ServeHTTP(w, req.Clone(req.Context()))
				if w.status != http.StatusOK || w.written != tc.chunks*tc.size {
					b.Fatalf("status %d, copied %d bytes", w.status, w.written)
				}
			}
		})
	}
}
