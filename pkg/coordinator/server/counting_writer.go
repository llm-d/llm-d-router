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
	"io"
	"net/http"
	"time"
)

// countingResponseWriter counts bytes written to the client so
// response_size_bytes can include partial writes on cancellation or disconnect,
// and stamps the first body byte of a 2xx response for request_ttft_seconds.
//
// It proxies Flush and Unwrap so http.ResponseController and middleware that
// need them work transparently. It does NOT proxy http.Hijacker: the
// coordinator serves inference HTTP only (no WebSocket/CONNECT upgrades), so
// hijacking is never needed. Unwrap is implemented so if a future caller
// uses http.ResponseController.Hijack(), the controller can reach the inner
// writer's Hijack method — but a direct w.(http.Hijacker) type assertion on
// the wrapper itself will fail. If hijack support becomes needed, add a
// Hijack method that delegates to the inner writer.
type countingResponseWriter struct {
	http.ResponseWriter
	n            int
	status       int
	firstByteAt  time.Time
	transportErr error
}

func newCountingResponseWriter(w http.ResponseWriter) *countingResponseWriter {
	return &countingResponseWriter{ResponseWriter: w}
}

// WriteHeader records the final status. A 1xx status is informational and
// another header follows it.
func (w *countingResponseWriter) WriteHeader(status int) {
	if w.status == 0 && status >= http.StatusOK {
		w.status = status
	}
	w.ResponseWriter.WriteHeader(status)
}

func (w *countingResponseWriter) Write(p []byte) (int, error) {
	n, err := w.ResponseWriter.Write(p)
	w.n += n
	// A Write with no WriteHeader before it sends an implicit 200.
	if n > 0 && w.firstByteAt.IsZero() && (w.status == 0 || w.status/100 == 2) {
		w.firstByteAt = time.Now()
	}
	return n, err
}

func (w *countingResponseWriter) BytesWritten() int { return w.n }

// FirstByteAt returns when the first body byte of a 2xx response was written
// through Write, or the zero time when none was. A body copied through
// ReadFrom is one call whose first byte is not observable here, so it is not
// stamped; streamed responses are written chunk by chunk through Write.
func (w *countingResponseWriter) FirstByteAt() time.Time { return w.firstByteAt }

func (w *countingResponseWriter) Unwrap() http.ResponseWriter { return w.ResponseWriter }

func (w *countingResponseWriter) Flush() {
	if f, ok := w.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

// ReadFrom implements io.ReaderFrom so io.Copy(dst, src) reaches the inner
// writer's optimized copy path (net/http's response writer supports
// sendfile-style copies once the response is streaming) instead of degrading
// to a per-chunk Write through this wrapper. Bytes copied are still counted
// so response_size_bytes stays exact, including the partial count on a
// mid-copy failure.
func (w *countingResponseWriter) ReadFrom(r io.Reader) (int64, error) {
	if rf, ok := w.ResponseWriter.(io.ReaderFrom); ok {
		n, err := rf.ReadFrom(r)
		w.n += int(n)
		return n, err
	}
	// The inner writer has no optimized path; copy straight into it and count
	// here, which still skips the per-chunk Write-wrapper indirection.
	n, err := io.Copy(w.ResponseWriter, r)
	w.n += int(n)
	return n, err
}
