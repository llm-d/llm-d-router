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
	"errors"
	"io"
	"net/http"
	"sync"
	"time"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
)

const (
	// drainLimit and drainTimeout bound the read to io.EOF when a caller closes
	// a response body early, such as after one decoded JSON value.
	drainLimit   = 64 << 10
	drainTimeout = time.Second
)

var errDrainTimeout = errors.New("response body drain timed out")

// uploadBody holds a buffered request body and its budget reservation. The
// transport can replay the body through GetBody during RoundTrip, and over
// HTTP/2 it reads the body after RoundTrip returns but closes it only when the
// stream ends. The release therefore waits for RoundTrip to return, then
// happens when the latest reader reaches io.EOF or every reader is closed.
type uploadBody struct {
	mu       sync.Mutex
	data     []byte
	release  func()
	readers  int
	seq      int // the number of readers opened; a retry supersedes earlier readers
	returned bool
	uploaded bool
}

func (u *uploadBody) open() io.ReadCloser {
	u.mu.Lock()
	defer u.mu.Unlock()
	return u.openLocked()
}

func (u *uploadBody) openLocked() io.ReadCloser {
	u.readers++
	u.seq++
	u.uploaded = false
	return &uploadReader{r: bytes.NewReader(u.data), u: u, seq: u.seq}
}

func (u *uploadBody) getBody() (io.ReadCloser, error) {
	u.mu.Lock()
	defer u.mu.Unlock()
	if u.release == nil {
		return nil, errBodyReleased
	}
	return u.openLocked(), nil
}

func (u *uploadBody) roundTripDone() {
	u.update(func() { u.returned = true })
}

func (u *uploadBody) update(f func()) {
	u.mu.Lock()
	defer u.mu.Unlock()
	f()
	if u.returned && (u.uploaded || u.readers == 0) {
		u.releaseLocked()
	}
}

func (u *uploadBody) abort() {
	u.mu.Lock()
	defer u.mu.Unlock()
	u.releaseLocked()
}

func (u *uploadBody) releaseLocked() {
	if u.release != nil {
		u.release()
		u.release = nil
		u.data = nil
	}
}

// uploadReader is one read of an uploadBody. Read runs on one transport
// goroutine; Close can run on another.
type uploadReader struct {
	r         *bytes.Reader
	u         *uploadBody
	seq       int
	eofOnce   sync.Once
	closeOnce sync.Once
}

func (r *uploadReader) Read(p []byte) (int, error) {
	if r.r == nil {
		return 0, io.EOF
	}
	n, err := r.r.Read(p)
	if err == io.EOF {
		r.r = nil // drop the bytes, which the transport holds until the stream ends
		r.eofOnce.Do(func() {
			r.u.update(func() { r.u.uploaded = r.u.uploaded || r.seq == r.u.seq })
		})
	}
	return n, err
}

func (r *uploadReader) Close() error {
	r.closeOnce.Do(func() { r.u.update(func() { r.u.readers-- }) })
	return nil
}

// skipBody keeps the session of a call with SkipResponseProcessing open until
// io.EOF or Close, because closing it cancels the context of the pod call.
type skipBody struct {
	io.ReadCloser
	c         *call
	closeOnce sync.Once
}

func (b *skipBody) Read(p []byte) (int, error) {
	returned := false
	defer b.c.endOnPanic(&returned, b)
	n, err := b.ReadCloser.Read(p)
	if err == io.EOF {
		b.c.end()
	}
	returned = true
	return n, err
}

func (b *skipBody) Close() error {
	var err error
	b.closeOnce.Do(func() {
		returned := false
		defer b.c.endOnPanic(&returned, nil)
		err = b.ReadCloser.Close()
		returned = true
		b.c.end()
	})
	return err
}

// skipRWBody keeps the io.Writer of a 101 Switching Protocols body, which
// httputil.ReverseProxy needs to relay an upgraded connection.
type skipRWBody struct {
	*skipBody
	w io.Writer
}

func (b skipRWBody) Write(p []byte) (int, error) {
	returned := false
	defer b.c.endOnPanic(&returned, b.skipBody)
	n, err := b.w.Write(p)
	returned = true
	return n, err
}

func newSkipBody(c *call, resp *http.Response) io.ReadCloser {
	sb := &skipBody{ReadCloser: resp.Body, c: c}
	if rw, ok := resp.Body.(io.ReadWriteCloser); ok && resp.StatusCode == http.StatusSwitchingProtocols {
		return skipRWBody{skipBody: sb, w: rw}
	}
	return sb
}

// eppResponseBody feeds the response body of a pod call through the session
// in the body mode of the engine. Read and Close run on the caller goroutine.
type eppResponseBody struct {
	c        *call
	upstream io.ReadCloser
	resp     *http.Response
	mode     engine.BodyMode
	// hold buffers a body the engine rewrites until io.EOF.
	hold            bool
	evictionTrailer bool
	// finishOnClose defers end-of-stream completion until Close so an
	// in-process caller scanning SSE can finish processing the final chunk
	// before EPP finalizes usage metrics.
	finishOnClose bool
	eof           bool
	eofAt         time.Time
	pending       []byte // engine output not yet returned to the caller
	err           error  // terminal read result, io.EOF after the response ended
	closed        bool
	// drainBuf reads the tail that Close drains, which is whitespace or the
	// first bytes of a payload the caller left unread.
	drainBuf [64]byte
}

func newResponseBody(c *call, resp *http.Response, action engine.ResponseHeaderAction) *eppResponseBody {
	return &eppResponseBody{
		c:               c,
		upstream:        resp.Body,
		resp:            resp,
		mode:            action.BodyMode,
		hold:            action.BodyMode == engine.BodyModeBuffer && action.LengthChanges,
		finishOnClose:   action.FinishOnClose,
		evictionTrailer: action.EvictionTrailer,
	}
}

func (b *eppResponseBody) Read(p []byte) (int, error) {
	returned := false
	defer b.c.endOnPanic(&returned, b)
	n, err := b.read(p)
	returned = true
	return n, err
}

func (b *eppResponseBody) read(p []byte) (int, error) {
	if len(p) == 0 {
		return 0, nil
	}
	for {
		if len(b.pending) > 0 {
			n := copy(p, b.pending)
			b.pending = b.pending[n:]
			return n, nil
		}
		if b.err != nil {
			return 0, b.err
		}
		n, err := b.upstream.Read(p)
		out := b.chunk(p[:n])
		m := copy(p, out)
		b.pending = append(b.pending, out[m:]...)
		if b.evictionTrailer && b.c.sess.Context().Err() != nil {
			if reason := b.c.sess.EvictionTrailerReason(); reason != "" {
				// ReverseProxy aborts the stream on a read error. EOF lets it forward
				// trailers, while Close records the interrupted session as evicted.
				b.resp.Trailer.Set(errcommon.RequestDroppedReasonHeaderKey, string(reason))
				b.err = io.EOF
				b.c.end()
				if m == 0 {
					return 0, io.EOF
				}
				return m, nil
			}
		}
		if err == io.EOF {
			switch {
			case b.finishOnClose:
				b.eof = true
				b.eofAt = time.Now()
			case b.hold:
				// chunk returned nothing, so pending is empty.
				b.pending = b.finish()
			default:
				b.pending = append(b.pending, b.finish()...)
			}
		}
		if err != nil {
			b.err = err
		}
		if m > 0 {
			return m, nil
		}
	}
}

// chunk passes data to the session and returns the bytes for the caller.
func (b *eppResponseBody) chunk(data []byte) []byte {
	if len(data) == 0 {
		return nil
	}
	out, _ := b.c.sess.OnResponseBodyChunk(b.c.callCtx, data, false)
	if b.mode == engine.BodyModeBuffer {
		// The session copies a buffered body and returns it at the end.
		if b.hold {
			return nil
		}
		out = data
	}
	b.c.sess.ObserveForwardedResponse(out, false)
	return out
}

// finish ends the response in the session and closes the call. It returns
// the bytes the session still holds.
func (b *eppResponseBody) finish() []byte {
	return b.finishAt(time.Time{})
}

func (b *eppResponseBody) finishAt(completedAt time.Time) []byte {
	if trailers := b.trailers(); len(trailers) > 0 {
		b.c.sess.OnResponseTrailers(b.c.callCtx, trailers)
	}
	var out []byte
	if completedAt.IsZero() {
		out, _ = b.c.sess.OnResponseBodyChunk(b.c.callCtx, nil, true)
	} else {
		out, _ = b.c.sess.OnResponseBodyCompleteAt(b.c.callCtx, completedAt)
	}
	if b.mode == engine.BodyModeBuffer && !b.hold {
		out = nil
	}
	b.c.sess.ObserveForwardedResponse(out, true)
	b.c.sess.MarkForwardedResponseComplete()
	b.c.end()
	return out
}

// trailers returns the grpc-status trailer. OnResponseHeaders carries the
// status of a trailers-only response.
func (b *eppResponseBody) trailers() map[string]string {
	if gs, ok := grpcframe.Status(b.resp.Trailer); ok {
		return map[string]string{grpcframe.HeaderStatus: gs}
	}
	return nil
}

// Close drains the rest of the body under drainLimit and drainTimeout while it
// holds only whitespace, so a caller that stops after the last JSON value or
// data: [DONE] still completes the call. A caller that closes before the
// payload ends, or after the session was cancelled, does not complete it; nor
// does a caller that reported its SSE scan aborted, whose body is not drained.
func (b *eppResponseBody) Close() error {
	if b.closed {
		return nil
	}
	b.closed = true
	returned := false
	defer b.c.endOnPanic(&returned, nil)
	err := b.drainAndClose()
	returned = true
	if b.err == nil || b.err == io.EOF {
		// No read from the pod failed, so a call still open here was given up by its caller.
		b.c.abandon()
	} else {
		b.c.end()
	}
	return err
}

func (b *eppResponseBody) drainAndClose() (err error) {
	defer func() { err = b.upstream.Close() }()
	// A caller that stopped scanning early did not record the whole stream, so
	// the response is not drained or completed, and Session.Close ends it
	// abnormally.
	aborted := b.c.sess.SSEScanAborted()
	if !aborted && b.err == nil && b.c.sess.Context().Err() == nil && isBlank(b.pending) {
		b.drain()
	}
	if b.finishOnClose && b.eof && isBlank(b.pending) && !aborted {
		b.finishAt(b.eofAt)
	}
	return nil
}

func (b *eppResponseBody) drain() {
	stop := time.AfterFunc(drainTimeout, func() { b.c.cancel(errDrainTimeout) })
	defer stop.Stop()
	for total := 0; total < drainLimit; {
		n, err := b.upstream.Read(b.drainBuf[:])
		if err != nil && err != io.EOF && context.Cause(b.c.ctx) != errDrainTimeout {
			// A read that drainTimeout cut short is not a pod failure.
			b.err = err
		}
		data := b.drainBuf[:n]
		if !isBlank(data) {
			return
		}
		total += n
		b.chunk(data)
		if err == io.EOF {
			if b.finishOnClose {
				b.eof = true
				b.eofAt = time.Now()
			} else {
				b.finish()
			}
			return
		}
		if err != nil {
			return
		}
	}
}

func isBlank(data []byte) bool {
	return len(bytes.TrimSpace(data)) == 0
}
