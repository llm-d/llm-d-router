/*
Copyright 2025 The llm-d Authors.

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
	"slices"
	"strconv"
	"sync"
	"sync/atomic"

	"github.com/felixge/httpsnoop"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
)

// bufferedResponseWriter holds an upstream response for inspection or relay.
type bufferedResponseWriter struct {
	headers        http.Header
	buffer         bytes.Buffer
	statusCode     int
	bodyLimit      int
	overflowed     bool
	discardSuccess bool
}

func (w *bufferedResponseWriter) Header() http.Header {
	if w.headers == nil {
		w.headers = make(http.Header)
	}
	return w.headers
}

func (w *bufferedResponseWriter) Write(b []byte) (int, error) {
	if w.statusCode == 0 {
		w.WriteHeader(http.StatusOK)
	}
	if w.overflowed {
		return 0, errPrefillResponseTooLarge
	}
	if w.discardSuccess && !isHTTPError(w.statusCode) {
		return len(b), nil
	}
	if w.bodyLimit > 0 && len(b) > w.bodyLimit-w.buffer.Len() {
		w.overflowed = true
		w.buffer = bytes.Buffer{}
		return 0, errPrefillResponseTooLarge
	}
	return w.buffer.Write(b)
}

func (w *bufferedResponseWriter) WriteHeader(statusCode int) {
	if isInformationalStatus(statusCode) {
		return
	}
	w.statusCode = statusCode
	if w.bodyLimit <= 0 || (w.discardSuccess && !isHTTPError(statusCode)) {
		return
	}
	if n, err := strconv.ParseInt(w.headers.Get("Content-Length"), 10, 64); err == nil && n > int64(w.bodyLimit) {
		w.overflowed = true
		w.buffer = bytes.Buffer{}
	}
}

// bodyBytes returns the buffered body without copying.
func (w *bufferedResponseWriter) bodyBytes() []byte {
	return w.buffer.Bytes()
}

// responseStatus records the final status code written through a writer
// returned by captureResponseStatus and whether any body write failed, so a
// streamed response (SSE included) can be observed for error metrics without
// buffering its body.
type responseStatus struct {
	header       http.Header
	statusCode   int
	bytesWritten int64
	writeFailed  bool
}

// captureResponseStatus wraps w so writes pass straight through while being
// recorded in the returned responseStatus. httpsnoop gives the wrapper the same
// optional interfaces as w (http.Flusher, http.Hijacker, io.ReaderFrom), so
// wrappers stacked on top of it keep their own hooks for those interfaces.
func captureResponseStatus(w http.ResponseWriter) (http.ResponseWriter, *responseStatus) {
	s := &responseStatus{header: w.Header()}
	writer := httpsnoop.Wrap(w, httpsnoop.Hooks{
		WriteHeader: func(next httpsnoop.WriteHeaderFunc) httpsnoop.WriteHeaderFunc {
			return func(statusCode int) {
				// 1xx responses are informational; the final status follows them.
				// An error status after an implicit 200 (e.g. a later failing chunk
				// in streaming chunked decode) still marks the response failed.
				if statusCode >= http.StatusOK && (s.statusCode == 0 || isHTTPError(statusCode)) {
					s.statusCode = statusCode
				}
				next(statusCode)
			}
		},
		Write: func(next httpsnoop.WriteFunc) httpsnoop.WriteFunc {
			return func(b []byte) (int, error) {
				s.implicitOK()
				n, err := next(b)
				s.bytesWritten += int64(n)
				if err != nil {
					s.writeFailed = true
				}
				return n, err
			}
		},
		ReadFrom: func(next httpsnoop.ReadFromFunc) httpsnoop.ReadFromFunc {
			return func(src io.Reader) (int64, error) {
				s.implicitOK()
				n, err := next(src)
				s.bytesWritten += n
				if err != nil {
					s.writeFailed = true
				}
				return n, err
			}
		},
	})
	return writer, s
}

func (s *responseStatus) implicitOK() {
	if s.statusCode == 0 {
		s.statusCode = http.StatusOK
	}
}

// stampFailedStage wraps w so every response carries routing.FailedStageHeader,
// for the EPP to charge a failure to the endpoint that ran the failed stage.
// The values are documented on routing.FailedStageHeader. A value the model
// server set is dropped, so only the sidecar marks stages. The stamp goes on
// the first write, header or body: a response can be written without a status,
// which leaves the headers unset. A non-final 1xx status is forwarded without
// the header, and the stamp goes on the final status that follows it.
func stampFailedStage(w http.ResponseWriter, summary *requestSummary) http.ResponseWriter {
	var stamped atomic.Bool
	stamp := func() {
		if !stamped.CompareAndSwap(false, true) {
			return
		}
		header := w.Header()
		header.Del(routing.FailedStageHeader)
		header.Set(routing.FailedStageHeader, summary.failedStageMarker())
	}
	return httpsnoop.Wrap(w, httpsnoop.Hooks{
		WriteHeader: func(next httpsnoop.WriteHeaderFunc) httpsnoop.WriteHeaderFunc {
			return func(statusCode int) {
				if isInformationalStatus(statusCode) {
					w.Header().Del(routing.FailedStageHeader)
				} else {
					stamp()
				}
				next(statusCode)
			}
		},
		Write: func(next httpsnoop.WriteFunc) httpsnoop.WriteFunc {
			return func(b []byte) (int, error) {
				stamp()
				return next(b)
			}
		},
		ReadFrom: func(next httpsnoop.ReadFromFunc) httpsnoop.ReadFromFunc {
			return func(src io.Reader) (int64, error) {
				stamp()
				return next(src)
			}
		},
	})
}

// failed reports whether the response carried an error status or could not be
// delivered to the client. A response that wrote no status at all also counts
// as failed: the stage produced nothing, and net/http would send the client an
// empty 200.
func (s *responseStatus) failed() bool {
	return s.statusCode == 0 || isHTTPError(s.statusCode) || s.writeFailed || grpcframe.HasErrorStatus(s.header)
}

// upstreamFailed reports whether the response is evidence that the server behind
// the proxy is not the one the caller expects, as opposed to that server
// rejecting the request: it answered nothing, answered with a 5xx, or its answer
// could not be delivered. A 4xx is excluded — a malformed request, a rate limit
// or a load-shedding rejection leaves the server's identity untouched, and a
// caller that discards per-server state on this predicate would otherwise pay to
// re-learn it under exactly the load that produced the rejection.
//
// A gRPC model server reports its outcome as a grpc-status on a 200, so a
// non-OK status is classified by the HTTP status it corresponds to. Only the
// server-side statuses count, for the reason above: a client error such as
// InvalidArgument or ResourceExhausted leaves the server's identity untouched.
func (s *responseStatus) upstreamFailed() bool {
	if s.statusCode == 0 || s.statusCode >= http.StatusInternalServerError || s.writeFailed {
		return true
	}
	status, ok := grpcframe.Status(s.header)
	return ok && status != grpcframe.StatusOK && grpcframe.HTTPStatus(status) >= http.StatusInternalServerError
}

// abandoned reports whether the caller gave up before any part of the response
// body reached it. A streamed response whose headers are already committed as a
// 200 cannot be failed afterwards, so a transfer that never produced a byte —
// for example a KV pull that never completes — ends with the client timing out
// and no error status. The cancellation plus the empty body are then the only
// evidence that the request made no progress.
func (s *responseStatus) abandoned(ctx context.Context) bool {
	return ctx.Err() != nil && s.statusCode == http.StatusOK && s.bytesWritten == 0 && !s.writeFailed
}

// deferredCommitWriter holds all writes until the caller decides the outcome
// (the "commit point"). It is used by the MoRI-IO parallel WRITE dispatch so
// decode can run concurrently with prefill yet never surface a response to the
// client before prefill has succeeded:
//
//   - commit(dst): relay the buffered status/headers/body to dst and switch
//     to pass-through mode, so any further decode writes stream straight to
//     dst (SSE/streaming is preserved after the commit point). dst is chosen
//     at the commit point because it can depend on prefill's response.
//   - abort():  discard the buffered output and drop every subsequent write, so
//     a failed prefill can never let decode emit a (possibly 200) response; the
//     caller then writes the prefill error to the client directly.
//   - flushTrailers(): copy post-WriteHeader trailers buffered before commit
//     to dst. Call once after the decode goroutine exits.
//
// It is safe for concurrent use by the decode goroutine (Header/Write/
// WriteHeader/Flush) and the coordinating goroutine (commit/abort).
type deferredCommitWriter struct {
	dst http.ResponseWriter

	mu sync.Mutex
	// committed: caller decided prefill succeeded, decode's response may reach
	// the client. aborted: caller decided prefill failed, decode is discarded.
	committed bool
	aborted   bool
	// wroteHeader records that decode has produced its status/headers.
	wroteHeader bool
	// headerFlushed records that decode's status/headers have been relayed to
	// dst; after this, writes stream straight through.
	headerFlushed bool
	// writeFailed records that relaying decode's output to dst failed.
	writeFailed bool
	statusCode  int
	header      http.Header
	// trailers stores headers written after WriteHeader or Write while buffering,
	// such as HTTP/2 trailers copied by httputil.ReverseProxy. Keeping them out
	// of header lets flushCommitLocked read header without racing with
	// ReverseProxy trailer writes.
	trailers http.Header
	buffer   bytes.Buffer
	onFinish func() error
}

func newDeferredCommitWriter() *deferredCommitWriter {
	return &deferredCommitWriter{
		header: make(http.Header),
	}
}

func (w *deferredCommitWriter) Header() http.Header {
	w.mu.Lock()
	defer w.mu.Unlock()
	// Once decode's headers have been relayed, hand back the real writer's
	// header map. After WriteHeader or Write freezes initial headers, route
	// later writes (trailers) to trailers so header stays immutable for
	// flushCommitLocked.
	if w.headerFlushed {
		return w.dst.Header()
	}
	if w.wroteHeader {
		if w.trailers == nil {
			w.trailers = make(http.Header)
		}
		return w.trailers
	}
	return w.header
}

func (w *deferredCommitWriter) WriteHeader(statusCode int) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.aborted {
		return
	}
	// Informational 1xx statuses precede the final status. Recording them would
	// freeze initial headers early and mark the response failed via isHTTPError.
	if isInformationalStatus(statusCode) {
		return
	}
	if !w.wroteHeader {
		w.wroteHeader = true
		w.statusCode = statusCode
	}
	// If we've already committed, decode's header is now known -> relay it.
	if w.committed && !w.headerFlushed {
		w.flushCommitLocked()
	}
}

func (w *deferredCommitWriter) Write(b []byte) (int, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.aborted {
		// Response was discarded (prefill failed); silently drop decode output.
		return len(b), nil
	}
	if !w.wroteHeader {
		w.wroteHeader = true
		if w.statusCode == 0 {
			w.statusCode = http.StatusOK
		}
	}
	if w.committed {
		if !w.headerFlushed {
			w.flushCommitLocked()
		}
		n, err := w.dst.Write(b)
		if err != nil {
			w.writeFailed = true
		}
		return n, err
	}
	return w.buffer.Write(b)
}

// Flush only propagates once decode's response has been relayed to the client;
// while buffering it is a no-op so nothing reaches the client before the commit
// point.
func (w *deferredCommitWriter) Flush() {
	w.mu.Lock()
	streaming := w.headerFlushed && !w.aborted
	dst := w.dst
	w.mu.Unlock()
	if !streaming {
		return
	}
	if f, ok := dst.(http.Flusher); ok {
		f.Flush()
	}
}

// flushCommitLocked relays decode's buffered status/headers/body to dst and
// marks the response as flushed so subsequent writes stream through. Caller must
// hold w.mu and must have set committed.
func (w *deferredCommitWriter) flushCommitLocked() {
	if w.headerFlushed {
		return
	}
	dstHeader := w.dst.Header()
	for key, values := range w.header {
		dstHeader[key] = slices.Clone(values)
	}
	status := w.statusCode
	if status == 0 {
		status = http.StatusOK
	}
	w.headerFlushed = true
	w.dst.WriteHeader(status)
	if w.buffer.Len() > 0 {
		if _, err := w.dst.Write(w.buffer.Bytes()); err != nil {
			w.writeFailed = true
		}
		w.buffer.Reset()
	}
	if f, ok := w.dst.(http.Flusher); ok {
		f.Flush()
	}
}

// flushTrailers copies post-WriteHeader headers (such as HTTP/2 trailers) that
// were buffered before commit into dst. Call only after the decode goroutine
// exits so no concurrent Header() writes remain in flight.
func (w *deferredCommitWriter) flushTrailers() {
	w.mu.Lock()
	defer w.mu.Unlock()
	if !w.headerFlushed || len(w.trailers) == 0 {
		return
	}
	dstHeader := w.dst.Header()
	for key, values := range w.trailers {
		dstHeader[key] = append(slices.Clone(values), dstHeader[key]...)
	}
	clear(w.trailers)
}

// commit allows decode's response to reach dst, preserving decode's own
// status, headers, and body. If decode has already produced output it is flushed
// immediately; otherwise the flush is deferred until decode emits its header, so
// a fast-succeeding prefill never clobbers decode's status/headers with a
// synthesized default. Returns false if the writer had already been aborted.
func (w *deferredCommitWriter) commit(dst http.ResponseWriter) bool {
	return w.commitWithFinish(dst, nil)
}

// commitWithFinish behaves like commit and registers onFinish to be invoked by
// finishCommitted only if this call is the one that transitions the writer into
// the committed state.
func (w *deferredCommitWriter) commitWithFinish(dst http.ResponseWriter, onFinish func() error) bool {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.aborted {
		return false
	}
	if w.committed {
		return true
	}
	w.committed = true
	w.dst = dst
	w.onFinish = onFinish
	// Only flush now if decode already emitted its header/body; otherwise wait
	// for decode's WriteHeader/Write so we relay its real status and headers.
	if w.wroteHeader || w.buffer.Len() > 0 {
		w.flushCommitLocked()
	}
	return true
}

// finishCommitted runs the flush hook registered by the winning commit call,
// if any. Call only after the decode goroutine exits so no writes remain in flight.
func (w *deferredCommitWriter) finishCommitted() error {
	w.mu.Lock()
	fn := w.onFinish
	w.onFinish = nil
	w.mu.Unlock()
	if fn == nil {
		return nil
	}
	return fn()
}

// abort discards buffered output and drops all future writes. It is a no-op
// once decode's response has been relayed to the client, which the
// concurrent-dispatch decode abort path reaches: the response is already on the
// wire, so the caller tears the connection down instead. It returns whether
// this call discarded the response.
func (w *deferredCommitWriter) abort() bool {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.headerFlushed || w.aborted {
		return false
	}
	w.aborted = true
	w.buffer.Reset()
	return true
}

// failed reports whether decode's response carried an error status or could
// not be relayed to the client. A status of 0 means decode wrote nothing, or
// the writer was aborted before decode emitted a header; both count as failed.
// Call only after the decode goroutine exits because this reads header maps
// that decode mutates through Header() without holding w.mu.
func (w *deferredCommitWriter) failed() bool {
	w.mu.Lock()
	defer w.mu.Unlock()
	if isHTTPError(w.statusCode) || w.writeFailed || grpcframe.HasErrorStatus(w.header) || grpcframe.HasErrorStatus(w.trailers) {
		return true
	}
	return w.headerFlushed && grpcframe.HasErrorStatus(w.dst.Header())
}

// responseStarted reports whether decode's status/headers have reached the
// client. Callers that need to fail a request after the commit point use it to
// choose between writing their own error status, which is only possible while
// nothing has been relayed, and tearing the connection down.
func (w *deferredCommitWriter) responseStarted() bool {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.headerFlushed
}

type flushableResponseWriter interface {
	http.ResponseWriter
	http.Flusher
}

// Stop waiting for two data events on a stream of heartbeats or an unterminated line.
const maxDecodeProbeBytes = 4 << 20

// responseWriterWithBuffer wraps an http.ResponseWriter to buffer initial writes.
// Start in buffer mode to inspect the first chunk, then call flushBufferAndGoDirect()
// to write buffered content and switch to direct pass-through mode.
type responseWriterWithBuffer struct {
	writerFlusher flushableResponseWriter

	// buffering is checked atomically to allow lock-free fast paths
	// in direct mode (Write and Flush).
	buffering atomic.Bool

	// mu protects buffer, statusCode, wroteHeader, committed, initialHeader,
	// and probe state during buffering mode and the transition to direct mode.
	mu          sync.Mutex
	buffer      bytes.Buffer
	statusCode  int
	wroteHeader bool
	committed   bool

	// headersFrozen flips once when the first final status (or implicit 200
	// from Write) snapshots header into initialHeader and publishes the
	// trailers map reference with release-acquire ordering so Header() stays
	// lock-free during downstream I/O in flushBufferAndGoDirect.
	headersFrozen atomic.Bool

	// header holds headers written before the final status freezes them.
	// initialHeader holds the deep snapshot written on flushBufferAndGoDirect.
	// trailers contents are owned by the single upstream handler goroutine
	// until it exits (<-done), after which flushTrailers drains it under mu.
	header        http.Header
	initialHeader http.Header
	trailers      http.Header

	// The probe tracks offsets into buffer across writes under mu.
	ready      chan struct{}
	lineStart  int
	hasData    bool
	dataEvents int
}

// newResponseWriterWithBuffer creates a new writer starting in buffer mode.
func newResponseWriterWithBuffer(w flushableResponseWriter) *responseWriterWithBuffer {
	rw := &responseWriterWithBuffer{
		writerFlusher: w,
		header:        make(http.Header),
		ready:         make(chan struct{}),
	}
	rw.buffering.Store(true)
	return rw
}

func (w *responseWriterWithBuffer) Header() http.Header {
	if w.headersFrozen.Load() {
		return w.trailers
	}
	if !w.buffering.Load() {
		return w.writerFlusher.Header()
	}
	return w.header
}

// freezeHeaderLocked captures the final status and deep-clones initial headers
// once, isolating them from retained Header() maps and later trailer writes.
// Caller must hold w.mu.
func (w *responseWriterWithBuffer) freezeHeaderLocked(statusCode int) {
	if w.headersFrozen.Load() {
		return
	}
	w.statusCode = statusCode
	if len(w.header) > 0 {
		w.initialHeader = make(http.Header, len(w.header))
		for key, values := range w.header {
			w.initialHeader[key] = slices.Clone(values)
		}
	}
	w.trailers = make(http.Header)
	w.headersFrozen.Store(true)
}

func (w *responseWriterWithBuffer) Write(b []byte) (int, error) {
	if !w.buffering.Load() {
		return w.writerFlusher.Write(b)
	}

	// Buffering mode, need lock to protect buffer
	w.mu.Lock()

	// Double-check after acquiring lock (may have transitioned to direct mode)
	if !w.buffering.Load() {
		w.mu.Unlock()
		return w.writerFlusher.Write(b)
	}

	w.freezeHeaderLocked(http.StatusOK)

	// Write() always returns a nil error
	n, _ := w.buffer.Write(b)

	w.probeEvents(w.buffer.Bytes(), w.buffer.Len()-n)
	w.mu.Unlock()

	return n, nil
}

func (w *responseWriterWithBuffer) WriteHeader(statusCode int) {
	if !w.buffering.Load() {
		w.writerFlusher.WriteHeader(statusCode)
		return
	}

	w.mu.Lock()

	if !w.buffering.Load() {
		w.mu.Unlock()
		w.writerFlusher.WriteHeader(statusCode)
		return
	}

	// A 1xx precedes the final status; recording it would hide that status
	// and fail the attempt via isHTTPError before cache_threshold is checked.
	if statusCode != 0 && !isInformationalStatus(statusCode) {
		w.freezeHeaderLocked(statusCode)
	}
	w.mu.Unlock()
}

// isInformationalStatus reports whether statusCode is a non-final 1xx status,
// which net/http and httputil.ReverseProxy pass to WriteHeader before the
// final one. 101 Switching Protocols is final.
func isInformationalStatus(statusCode int) bool {
	return statusCode >= http.StatusContinue && statusCode < http.StatusOK && statusCode != http.StatusSwitchingProtocols
}

func (w *responseWriterWithBuffer) Flush() {
	if !w.buffering.Load() {
		w.writerFlusher.Flush()
	}
}

// firstChunkReady closes when the buffered decode attempt can be inspected.
func (w *responseWriterWithBuffer) firstChunkReady() <-chan struct{} {
	return w.ready
}

// A role announcement can precede cache_threshold. Only complete events with
// data count towards the two-event probe. Scan just the bytes appended by Write.
func (w *responseWriterWithBuffer) probeEvents(data []byte, off int) {
	select {
	case <-w.ready:
		return
	default:
	}
	if len(data) >= maxDecodeProbeBytes {
		close(w.ready)
		return
	}
	for off < len(data) {
		i := bytes.IndexByte(data[off:], '\n')
		if i < 0 {
			return
		}
		off += i + 1
		line := bytes.TrimSuffix(data[w.lineStart:off-1], []byte{'\r'})
		w.lineStart = off
		if len(line) != 0 {
			if payload, ok := reqcommon.SSEDataPayload(line); ok && len(bytes.TrimSpace(payload)) > 0 {
				w.hasData = true
			}
			continue
		}
		if w.hasData {
			w.hasData = false
			w.dataEvents++
			if w.dataEvents == 2 {
				close(w.ready)
				return
			}
		}
	}
}

func (w *responseWriterWithBuffer) writeHeaderOnce() {
	if w.wroteHeader {
		return
	}
	w.wroteHeader = true
	src := w.initialHeader
	if !w.headersFrozen.Load() {
		src = w.header
	}
	dstHeader := w.writerFlusher.Header()
	for key, values := range src {
		dstHeader[key] = slices.Clone(values)
	}
	if w.statusCode != 0 {
		w.writerFlusher.WriteHeader(w.statusCode)
	}
}

// flushTrailers publishes post-header trailers to the underlying writer once
// on a committed response. Call only after the upstream handler exits so no
// concurrent Header() writes remain in flight.
func (w *responseWriterWithBuffer) flushTrailers() {
	w.mu.Lock()
	defer w.mu.Unlock()
	if !w.committed || len(w.trailers) == 0 {
		return
	}
	dstHeader := w.writerFlusher.Header()
	for key, values := range w.trailers {
		if len(dstHeader[key]) == 0 {
			dstHeader[key] = slices.Clone(values)
		} else {
			dstHeader[key] = append(dstHeader[key], values...)
		}
	}
	clear(w.trailers)
}

// buffered returns the currently buffered content for inspection.
func (w *responseWriterWithBuffer) buffered() string {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.buffer.String()
}

// getStatusCode returns the status code that was set (0 if not set).
func (w *responseWriterWithBuffer) getStatusCode() int {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.statusCode
}

// flushBufferAndGoDirect writes any buffered content to the underlying writer
// and switches to direct mode for all subsequent writes.
func (w *responseWriterWithBuffer) flushBufferAndGoDirect() error {
	w.mu.Lock()
	defer w.mu.Unlock()

	if !w.buffering.Load() {
		return nil // already in direct mode
	}

	w.writeHeaderOnce()

	// Write buffered content to underlying writer
	if w.buffer.Len() > 0 {
		_, err := w.writerFlusher.Write(w.buffer.Bytes())
		if err != nil {
			return err
		}
	}

	w.buffer = bytes.Buffer{}

	// Flush BEFORE switching to direct mode.
	// This prevents concurrent Flush() calls on the underlying writer,
	// since the proxy goroutine's Flush() will no-op while buffering=true.
	// startHTTP wraps routes in otelhttp.NewHandler (v0.71.0), whose httpsnoop
	// Flush hook drops the inner function and swallows FlushError, making
	// ResponseController.Flush() error handling unreachable in the running
	// sidecar. Write failures above still return early before committed becomes
	// true and skip trailer publication.
	w.writerFlusher.Flush()
	w.committed = true

	// Switch to direct mode. After this, the proxy goroutine handles
	// all writes and flushes directly (no concurrency with us).
	w.buffering.Store(false)

	return nil
}
