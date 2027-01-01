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
	"io"
	"maps"
	"net/http"
	"sync"
	"time"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

// sseKeepalive is an SSE comment line. SSE clients ignore comment lines.
const sseKeepalive = ": keepalive\n\n"

// prefillKeepaliveWriter sends sseKeepalive to a streaming client at each
// interval until the handler starts the response. A proxy in front of the
// sidecar that closes a connection idle for longer than its timeout then keeps
// the connection open while prefill runs.
//
// The first keepalive sends a 200 event-stream status. After it, a status the
// handler writes cannot reach the client: a success status is dropped, and the
// body of an error status is held and sent as an SSE error event by finish.
// The handler writes its headers to a map of its own, which goes out with its
// status when no keepalive went out first.
type prefillKeepaliveWriter struct {
	dst     http.ResponseWriter
	header  http.Header
	apiType reqcommon.APIType

	mu sync.Mutex
	// committed reports that a keepalive sent the status.
	committed bool
	// responding reports that the handler started the response.
	responding bool
	// errorStatus and errorBody hold an error status the handler wrote after a
	// keepalive sent the status, and its body; errorBody is nil when it wrote
	// none.
	errorStatus int
	errorBody   *bytes.Buffer

	stopOnce sync.Once
	stop     chan struct{}
	done     chan struct{}
}

// startPrefillKeepalive wraps dst. The handler writes its response to the
// returned writer and calls finish before it returns: finish stops the
// keepalives and sends an error event for an error status written after a
// keepalive, in the format of apiType's stream. finish returns an error only
// when that event cannot be built.
func startPrefillKeepalive(dst http.ResponseWriter, apiType reqcommon.APIType, interval time.Duration) (w *prefillKeepaliveWriter, finish func() error) {
	w = &prefillKeepaliveWriter{
		dst:     dst,
		header:  dst.Header().Clone(),
		apiType: apiType,
		stop:    make(chan struct{}),
		done:    make(chan struct{}),
	}
	go w.run(interval)
	return w, w.finish
}

func (w *prefillKeepaliveWriter) run(interval time.Duration) {
	defer close(w.done)
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	for {
		select {
		case <-w.stop:
			return
		case <-ticker.C:
			if !w.keepalive() {
				return
			}
		}
	}
}

// keepalive sends one keepalive and reports whether to send more.
func (w *prefillKeepaliveWriter) keepalive() bool {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.responding {
		return false
	}
	if !w.committed {
		w.committed = true
		w.dst.Header().Set(reqcommon.HeaderContentType, reqcommon.MediaTypeEventStream)
		w.dst.Header().Set("Cache-Control", "no-cache")
		w.dst.WriteHeader(http.StatusOK)
	}
	if _, err := io.WriteString(w.dst, sseKeepalive); err != nil {
		return false
	}
	return http.NewResponseController(w.dst).Flush() == nil
}

func (w *prefillKeepaliveWriter) finish() error {
	w.mu.Lock()
	w.respond()
	w.mu.Unlock()
	<-w.done

	w.mu.Lock()
	defer w.mu.Unlock()
	if w.errorBody == nil {
		return nil
	}
	if err := writeStreamError(w.dst, w.apiType, w.errorStatus, w.errorBody.Bytes()); err != nil {
		return err
	}
	_ = http.NewResponseController(w.dst).Flush()
	return nil
}

// Header returns the handler's headers.
func (w *prefillKeepaliveWriter) Header() http.Header {
	return w.header
}

func (w *prefillKeepaliveWriter) WriteHeader(statusCode int) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if isInformationalStatus(statusCode) {
		if !w.committed {
			w.copyHeader()
			w.dst.WriteHeader(statusCode)
		}
		return
	}
	if w.responding {
		w.dst.WriteHeader(statusCode)
		return
	}
	w.respond()
	if !w.committed {
		w.copyHeader()
		w.dst.WriteHeader(statusCode)
		return
	}
	if isHTTPError(statusCode) {
		w.errorStatus = statusCode
		w.errorBody = &bytes.Buffer{}
		// net/http does not send a second status, but the wrappers below
		// record the failure. net/http logs a superfluous WriteHeader call
		// for it, as for a chunk that fails in streaming chunked decode.
		w.dst.WriteHeader(statusCode)
	}
}

func (w *prefillKeepaliveWriter) Write(b []byte) (int, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.startImplicitly()
	if w.errorBody != nil {
		return w.errorBody.Write(b)
	}
	return w.dst.Write(b)
}

func (w *prefillKeepaliveWriter) Flush() {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.startImplicitly()
	if w.errorBody != nil {
		return
	}
	_ = http.NewResponseController(w.dst).Flush()
}

// Unwrap gives http.ResponseController the destination writer.
func (w *prefillKeepaliveWriter) Unwrap() http.ResponseWriter {
	return w.dst
}

// startImplicitly starts the response for a write without a status, which
// net/http sends as a 200 with the handler's headers.
func (w *prefillKeepaliveWriter) startImplicitly() {
	if w.responding {
		return
	}
	w.respond()
	if !w.committed {
		w.copyHeader()
	}
}

func (w *prefillKeepaliveWriter) respond() {
	w.responding = true
	w.stopOnce.Do(func() { close(w.stop) })
}

// copyHeader makes the handler's headers the response headers. It keeps the
// destination map, which the wrappers below hold.
func (w *prefillKeepaliveWriter) copyHeader() {
	dst := w.dst.Header()
	for key := range dst {
		delete(dst, key)
	}
	maps.Copy(dst, w.header)
}
