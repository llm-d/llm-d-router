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
	"errors"
	"io"
	"net/http"
	"sync"
	"time"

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
	mu   sync.Mutex
	data []byte
	// res or reserved bytes of budget are returned once, on release.
	res       *engine.RequestBodyReservation
	reserved  int64
	budget    *engine.RequestBodyBudget
	released  bool
	readers   int
	seq       int // the number of readers opened; a retry supersedes earlier readers
	returned  bool
	uploaded  bool
	usedFirst bool
	first     uploadReader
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
	var r *uploadReader
	if !u.usedFirst {
		u.usedFirst = true
		r = &u.first
	} else {
		r = new(uploadReader)
	}
	r.r.Reset(u.data)
	r.u = u
	r.seq = u.seq
	return r
}

func (u *uploadBody) getBody() (io.ReadCloser, error) {
	u.mu.Lock()
	defer u.mu.Unlock()
	if u.released {
		return nil, errBodyReleased
	}
	return u.openLocked(), nil
}

func (u *uploadBody) roundTripDone() {
	u.mu.Lock()
	u.returned = true
	u.maybeReleaseLocked()
	u.mu.Unlock()
}

func (u *uploadBody) markUploaded(seq int) {
	u.mu.Lock()
	if seq == u.seq {
		u.uploaded = true
	}
	u.maybeReleaseLocked()
	u.mu.Unlock()
}

func (u *uploadBody) readerClosed() {
	u.mu.Lock()
	u.readers--
	u.maybeReleaseLocked()
	u.mu.Unlock()
}

func (u *uploadBody) maybeReleaseLocked() {
	if u.returned && (u.uploaded || u.readers == 0) && !u.released {
		u.released = true
		if u.res != nil {
			u.res.Release()
			u.res = nil
		}
		if u.reserved > 0 {
			u.budget.Release(u.reserved)
			u.reserved = 0
		}
		u.data = nil
	}
}

// uploadReader is one read of an uploadBody. Read runs on one transport
// goroutine; Close can run on another.
type uploadReader struct {
	r         bytes.Reader
	done      bool
	u         *uploadBody
	seq       int
	eofOnce   sync.Once
	closeOnce sync.Once
}

func (r *uploadReader) Read(p []byte) (int, error) {
	if r.done {
		return 0, io.EOF
	}
	n, err := r.r.Read(p)
	if err == io.EOF {
		r.done = true
		r.r.Reset(nil) // drop the bytes, which the transport holds until the stream ends
		r.eofOnce.Do(func() {
			r.u.markUploaded(r.seq)
		})
	}
	return n, err
}

func (r *uploadReader) Close() error {
	r.closeOnce.Do(func() { r.u.readerClosed() })
	return nil
}

// skipBody keeps the session of a call with SkipResponseProcessing open until
// io.EOF or Close, because closing it cancels the context of the pod call.
type skipBody struct {
	io.ReadCloser
	c *call
}

func (b *skipBody) Read(p []byte) (int, error) {
	n, err := b.ReadCloser.Read(p)
	if err == io.EOF {
		b.c.end()
	}
	return n, err
}

func (b *skipBody) Close() error {
	err := b.ReadCloser.Close()
	b.c.end()
	return err
}

// skipRWBody keeps the io.Writer of a 101 Switching Protocols body, which
// httputil.ReverseProxy needs to relay an upgraded connection.
type skipRWBody struct {
	*skipBody
	w io.Writer
}

func (b skipRWBody) Write(p []byte) (int, error) {
	return b.w.Write(p)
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
	hold    bool
	pending []byte // engine output not yet returned to the caller
	err     error  // terminal read result, io.EOF after the response ended
	closed  bool
	// drainBuf reads the tail that Close drains, which is whitespace or the
	// first bytes of a payload the caller left unread.
	drainBuf [64]byte
}

func newResponseBody(c *call, resp *http.Response, action engine.ResponseHeaderAction) *eppResponseBody {
	return &eppResponseBody{
		c:        c,
		upstream: resp.Body,
		resp:     resp,
		mode:     action.BodyMode,
		hold:     action.BodyMode == engine.BodyModeBuffer && action.LengthChanges,
	}
}

func (b *eppResponseBody) Read(p []byte) (int, error) {
	if len(p) == 0 {
		return 0, nil
	}
	if b.closed {
		if b.err != nil {
			return 0, b.err
		}
		return 0, io.EOF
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
		if err == io.EOF {
			if b.hold {
				// chunk returned nothing, so pending is empty.
				b.pending = b.finish()
			} else {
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
	if trailers := b.trailers(); len(trailers) > 0 {
		b.c.sess.OnResponseTrailers(b.c.callCtx, trailers)
	}
	out, _ := b.c.sess.OnResponseBodyChunk(b.c.callCtx, nil, true)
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
// payload ends, or after the session was cancelled, does not complete it.
func (b *eppResponseBody) Close() error {
	if b.closed {
		return nil
	}
	b.closed = true
	if b.err == nil && b.c.sess.Context().Err() == nil && isBlank(b.pending) {
		b.drain()
	}
	err := b.upstream.Close()
	b.c.end()
	putCall(b.c)
	b.c = nil
	return err
}

func (b *eppResponseBody) drain() {
	cancel := b.c.cancel
	stop := time.AfterFunc(drainTimeout, func() { cancel(errDrainTimeout) })
	defer stop.Stop()
	for total := 0; total < drainLimit; {
		n, err := b.upstream.Read(b.drainBuf[:])
		data := b.drainBuf[:n]
		if !isBlank(data) {
			return
		}
		total += n
		b.chunk(data)
		if err == io.EOF {
			b.finish()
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
