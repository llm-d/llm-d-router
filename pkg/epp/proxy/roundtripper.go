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

// Package proxy runs an engine.Session around a call to a model server pod,
// as an http.RoundTripper that an in-process HTTP proxy uses in place of the
// Envoy ext_proc hop.
package proxy

import (
	"bytes"
	"context"
	"crypto/subtle"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"time"

	"go.opentelemetry.io/otel/trace"
	"google.golang.org/grpc/codes"
	"k8s.io/apimachinery/pkg/util/sets"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	"github.com/llm-d/llm-d-router/pkg/epp/util/request"
)

// ErrResponseHeaderTimeout reports that the response headers did not arrive
// within Config.HeaderTimeout of RoundTrip entry.
var ErrResponseHeaderTimeout = errors.New("timeout awaiting response headers")

// inputControlKeys maps the request.InputControlHeaders to the names
// http.Header stores them under. Header.Del would build most of them again for
// every pod call.
var inputControlKeys = func() map[string]string {
	keys := make(map[string]string, request.InputControlHeaders.Len())
	for name := range request.InputControlHeaders {
		keys[name] = http.CanonicalHeaderKey(name)
	}
	return keys
}()

// errBodyReleased reports a GetBody call after the upload body was released.
var errBodyReleased = errors.New("request body already released")

const (
	// readChunk is the smallest growth step of the request body buffer.
	readChunk = 32 << 10
	// maxPrealloc caps the buffer allocated from a declared Content-Length.
	maxPrealloc = 1 << 20
	// upstreamConnectError is the grpc-message of a failed gRPC pod call.
	upstreamConnectError = "upstream connect error"
)

// Config configures a RoundTripper.
type Config struct {
	// PodTransport sends the calls to the model server pods. Nil selects
	// http.DefaultTransport.
	PodTransport http.RoundTripper
	// BackendScheme is the URL scheme of pod calls: "http" (default) or "https".
	BackendScheme string
	// HeaderTimeout bounds the time from RoundTrip entry to the response
	// headers, including admission and the flow-control queue wait. Zero
	// disables the timer.
	HeaderTimeout time.Duration
	// TrustToken marks a request from the in-process pipeline: a request whose
	// x-llm-d-trusted-caller-auth header equals it runs as a trusted caller.
	// Empty trusts no request.
	TrustToken string
}

// RoundTripper routes each request through an engine.Session to the pod the
// engine selects. It dials only the first target and never retries.
type RoundTripper struct {
	engine *engine.Engine
	cfg    Config
}

// NewRoundTripper returns a RoundTripper that routes through eng.
func NewRoundTripper(eng *engine.Engine, cfg Config) *RoundTripper {
	if cfg.PodTransport == nil {
		cfg.PodTransport = http.DefaultTransport
	}
	if cfg.BackendScheme == "" {
		cfg.BackendScheme = "http"
	}
	return &RoundTripper{engine: eng, cfg: cfg}
}

// call is the state of one RoundTrip.
type call struct {
	rt      *RoundTripper
	req     *http.Request
	ctx     context.Context // req.Context, cancelled by the header timer
	callCtx context.Context // the session's request context after OnRequestHeaders
	cancel  context.CancelCauseFunc
	timer   *time.Timer
	sess    *engine.Session
	grpc    bool

	body        []byte
	parsed      *engine.ParsedSegments // set instead of body when the session read the caller's segments
	bodyRead    bool
	reserved    int64
	reservation *engine.RequestBodyReservation

	endOnce sync.Once
}

// RoundTrip implements http.RoundTripper. A request the engine answers or
// rejects gets a synthetic response: a trailers-only response for a gRPC call.
// Every returned response carries req as its Request.
func (rt *RoundTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	ctx, cancel := context.WithCancelCause(req.Context())
	c := &call{rt: rt, req: req, ctx: ctx, cancel: cancel}
	if rt.cfg.HeaderTimeout > 0 {
		c.timer = time.AfterFunc(rt.cfg.HeaderTimeout, func() { cancel(ErrResponseHeaderTimeout) })
	}
	c.sess = rt.engine.NewSession(ctx)
	c.callCtx = ctx

	returned := false
	defer c.endOnPanic(&returned, nil)
	resp, err := c.run()
	returned = true
	if err != nil || resp.Body == nil || isReply(resp) {
		c.end()
	}
	return resp, err
}

func (c *call) run() (*http.Response, error) {
	in, trusted := requestHeaders(c.req, c.rt.cfg.TrustToken)
	in.TrustedCaller = trusted
	c.grpc = in.IsGRPC

	action, err := c.sess.OnRequestHeaders(c.ctx, in)
	if callCtx := c.sess.CallContext(); callCtx != nil {
		c.callCtx = callCtx
	}
	if err != nil {
		c.closeReqBody()
		return c.fail(err)
	}
	if !action.NeedBody {
		if action.Decision.Kind == engine.DecisionLocalReply {
			c.closeReqBody()
			return c.reply(action.Decision.LocalReply), nil
		}
		return c.send(action.Decision)
	}

	if err := c.rt.engine.CheckRequestBodyHeaderLimits(c.sess.Request.Headers); err != nil {
		c.sess.RecordError(err)
		c.closeReqBody()
		return c.fail(err)
	}
	engineErr, readErr, err := c.awaitBody()
	if err != nil {
		return nil, err
	}
	if readErr != nil {
		if errors.Is(context.Cause(c.ctx), ErrResponseHeaderTimeout) {
			return nil, c.timeoutError()
		}
		if c.req.Context().Err() == nil {
			c.sess.RecordError(readErr)
		}
		return nil, fmt.Errorf("reading request body: %w", readErr)
	}
	if engineErr != nil {
		c.sess.RecordError(engineErr)
		return c.fail(engineErr)
	}

	bodyCtx := c.callCtx
	if c.reserved > 0 {
		c.reservation = c.rt.engine.RequestBodyBudget().NewReservation(c.reserved)
		c.reserved = 0
		bodyCtx = fwkrequest.WithRequestBodyRetention(bodyCtx, c.reservation.Retain)
	}
	var decision engine.RoutingDecision
	if c.parsed != nil {
		decision, err = c.sess.OnParsedSegments(bodyCtx, c.parsed, nil)
	} else {
		decision, err = c.sess.OnRequestBody(bodyCtx, c.body, nil)
	}
	if err != nil {
		return c.fail(err)
	}
	if decision.Kind == engine.DecisionLocalReply {
		c.sess.MarkAnswered()
		return c.reply(decision.LocalReply), nil
	}
	return c.send(&decision)
}

// loadSegmentedBody reserves the declared length of an in-memory body that
// reqcommon.SegmentedBody returned and uses its segments without reading
// req.Body: in place when it is a single non-empty segment or when the session
// can read several, otherwise joined into one buffer. Parsers may return strings
// that point into a segment used in place, so the caller must not modify it while
// the request is live.
func (c *call) loadSegmentedBody(segs [][]byte) error {
	total := c.req.ContentLength
	if total > math.MaxInt {
		return errcommon.Error{Code: errcommon.PayloadTooLarge, Msg: "request body too large"}
	}
	added, err := c.rt.engine.ReserveRequestBodyChunk(0, int(total))
	if err != nil {
		return err
	}
	c.reserved = added
	if c.req.GetBody != nil {
		c.parsed = c.sess.ParseSegments(segs)
	}
	if c.parsed == nil {
		c.body = reqcommon.JoinSegments(segs)
	}
	return nil
}

// bodyRead is the result of readBody. engineErr is a limit the engine answers;
// readErr is a failed read.
type bodyRead struct {
	body               []byte
	reserved           int64
	engineErr, readErr error
}

// awaitBody reads the request body on its own goroutine, so the header timer
// and a client disconnect end a stalled upload. When c.ctx ends first, it
// closes the body to unblock the read and returns err; the unbuffered channel
// leaves the reservation with the read goroutine, which releases it. An
// in-memory body from reqcommon.SegmentedBody is loaded on the calling
// goroutine, with c.ctx checked before and after the load.
func (c *call) awaitBody() (engineErr, readErr, err error) {
	c.bodyRead = true
	if segs, ok := reqcommon.SegmentedBody(c.req); ok {
		defer c.closeReqBody()
		if c.ctx.Err() != nil {
			return nil, context.Cause(c.ctx), nil
		}
		engineErr = c.loadSegmentedBody(segs)
		if c.ctx.Err() != nil {
			return nil, context.Cause(c.ctx), nil
		}
		return engineErr, nil, nil
	}
	done := make(chan bodyRead)
	budget := c.rt.engine.RequestBodyBudget()
	go func() {
		r := readBody(c.ctx, c.rt.engine, c.req)
		select {
		case done <- r:
		case <-c.ctx.Done():
			if r.reserved > 0 {
				budget.Release(r.reserved)
			}
		}
	}()
	select {
	case r := <-done:
		c.body, c.reserved = r.body, r.reserved
		c.closeReqBody()
		return r.engineErr, r.readErr, nil
	case <-c.ctx.Done():
		// An HTTP/1 server body blocks Close behind a pending Read.
		go c.closeReqBody()
		if errors.Is(context.Cause(c.ctx), ErrResponseHeaderTimeout) {
			return nil, nil, c.timeoutError()
		}
		return nil, nil, fmt.Errorf("reading request body: %w", context.Cause(c.ctx))
	}
}

// readBody buffers the request body against the engine's size limit and shared
// body budget, and stops once ctx ends. It touches no session state, so it can
// run on its own goroutine. Parsers may return strings that point into the
// returned body without copying, so the body must not be pooled, reused, or
// modified while the request is live.
func readBody(ctx context.Context, eng *engine.Engine, req *http.Request) bodyRead {
	r := io.Reader(req.Body)
	// maxBuf bounds buffer growth: the declared length, or one byte past the
	// size limit, whichever is smaller. A non-positive value is unbounded.
	maxBuf := req.ContentLength
	if limit := eng.MaxRequestBodySize(); limit > 0 {
		r = io.LimitReader(r, int64(limit)+1)
		if maxBuf <= 0 || maxBuf > int64(limit)+1 {
			maxBuf = int64(limit) + 1
		}
	}
	out := bodyRead{body: make([]byte, 0, min(max(req.ContentLength, 0), maxPrealloc))}
	var probe []byte
	for {
		dst := out.body[len(out.body):cap(out.body)]
		if len(dst) == 0 {
			if req.ContentLength <= 0 || int64(len(out.body)) == req.ContentLength {
				// The body may be complete, and a reader can return the last byte
				// with a nil error and io.EOF on the next read, so look for more
				// without growing the buffer.
				if probe == nil {
					probe = make([]byte, 1)
				}
				dst = probe
			} else {
				out.body = growBody(out.body, maxBuf)
				dst = out.body[len(out.body):cap(out.body)]
			}
		}
		if ctx.Err() != nil {
			out.readErr = context.Cause(ctx)
			return out
		}
		n, err := r.Read(dst)
		if ctx.Err() != nil {
			out.readErr = context.Cause(ctx)
			return out
		}
		if n > 0 {
			added, reserveErr := eng.ReserveRequestBodyChunk(len(out.body), n)
			out.reserved += added
			if reserveErr != nil {
				out.engineErr = reserveErr
				return out
			}
			if len(out.body)+n > cap(out.body) {
				out.body = growBody(out.body, maxBuf)
			}
			out.body = append(out.body, dst[:n]...)
		}
		if err == io.EOF {
			return out
		}
		if err != nil {
			out.readErr = err
			return out
		}
	}
}

// growBody doubles the capacity of b, by at least readChunk, and stops at
// maxBuf while len(b) is below it.
// slices.Grow would round the doubled size up by the runtime's growth steps.
func growBody(b []byte, maxBuf int64) []byte {
	grow := max(readChunk, len(b))
	if rem := maxBuf - int64(len(b)); rem > 0 && int64(grow) > rem {
		grow = int(rem)
	}
	grown := make([]byte, len(b), len(b)+grow)
	copy(grown, b)
	return grown
}

// send forwards the request to the first target and wraps the response.
func (c *call) send(d *engine.RoutingDecision) (*http.Response, error) {
	if len(d.Targets) == 0 {
		err := errcommon.Error{Code: errcommon.Internal, Msg: "routing decision has no target endpoint"}
		c.sess.RecordError(err)
		c.closeReqBody()
		return c.fail(err)
	}
	target := d.Targets[0].HostPort
	out, err := c.outbound(d, target)
	if err != nil {
		c.sess.RecordError(err)
		c.closeReqBody()
		return c.fail(err)
	}
	var up *uploadBody
	switch {
	case d.MutatedBody != nil:
		up = c.attach(out, d.MutatedBody)
	case c.bodyRead && c.req.GetBody != nil:
		// The caller's body is in memory, so the copy can go before the send.
		n := int64(len(c.body))
		if c.parsed != nil {
			n = c.req.ContentLength
		}
		c.releaseBody()
		body, err := c.req.GetBody()
		if err != nil {
			return nil, fmt.Errorf("replaying request body: %w", err)
		}
		out.Body, out.GetBody, out.ContentLength = body, c.req.GetBody, n
	case c.bodyRead:
		up = c.attach(out, c.body)
	}
	c.body, c.parsed = nil, nil

	// A transport panic can leave even a retry reader open. Once the
	// transport returns, the upload may still be running over HTTP/2.
	var upstream io.ReadCloser
	defer func() {
		if up != nil {
			up.abort()
		}
		if upstream != nil {
			_ = upstream.Close()
		}
	}()
	c.sess.MarkRequestSent()
	sentAt := time.Now()
	resp, err := c.rt.cfg.PodTransport.RoundTrip(out)
	if err == nil {
		upstream = resp.Body
	}
	if up != nil {
		up.roundTripDone()
		up = nil
	}
	timerStopped := c.stopTimer()
	if err == nil && !timerStopped {
		upstream = nil
		_ = resp.Body.Close()
		err = ErrResponseHeaderTimeout
	}
	if c.sess.Context().Err() != nil {
		if reply := c.sess.EvictionReply(); reply != nil {
			return c.reply(reply), nil
		}
	}
	if err != nil {
		if errors.Is(err, ErrResponseHeaderTimeout) || errors.Is(context.Cause(c.ctx), ErrResponseHeaderTimeout) {
			return nil, c.timeoutError()
		}
		if c.req.Context().Err() != nil {
			return nil, fmt.Errorf("sending request to %s: %w", target, err)
		}
		c.sess.RecordError(err)
		if !d.SkipResponseProcessing {
			// The response plugins get the status Envoy answers a failed upstream
			// call with, so retry-avoidance-filter and endpoint-health-filter
			// charge the pod.
			c.sess.OnResponseHeaders(c.callCtx, engine.ResponseHeadersInput{
				StatusCode:     http.StatusServiceUnavailable,
				ServedEndpoint: target,
			})
		}
		if c.grpc {
			return c.grpcReply(codes.Unavailable, upstreamConnectError, nil), nil
		}
		return nil, fmt.Errorf("sending request to %s: %w", target, err)
	}
	resp.Request = c.req

	if d.SkipResponseProcessing {
		resp.Body = newSkipBody(c, resp)
		upstream = nil
		return resp, nil
	}

	gs, hasGS := grpcframe.Status(resp.Header)
	headers, duplicates := lowerHeaders(resp.Header)
	// For the plugins, as behind Envoy. The client does not get it, because the
	// mutations leave out a header that arrives with the response.
	headers[reqcommon.HeaderEnvoyUpstreamServiceTime] = strconv.FormatInt(time.Since(sentAt).Milliseconds(), 10)
	action := c.sess.OnResponseHeaders(c.callCtx, engine.ResponseHeadersInput{
		StatusCode:     resp.StatusCode,
		Headers:        headers,
		Duplicates:     duplicates,
		GRPCStatus:     gs,
		HasGRPCStatus:  hasGS,
		ServedEndpoint: target,
		EndOfStream:    resp.Body == http.NoBody,
	})
	for _, k := range action.Mutations.Remove {
		resp.Header.Del(k)
	}
	for k, v := range action.Mutations.Set {
		if !strings.HasPrefix(k, ":") {
			resp.Header.Set(k, v)
		}
	}
	if action.EvictionTrailer {
		// ReverseProxy builds its Trailer announcement from the response map.
		if resp.Trailer == nil {
			resp.Trailer = make(http.Header)
		}
		resp.Trailer[http.CanonicalHeaderKey(errcommon.RequestDroppedReasonHeaderKey)] = nil
	}
	if action.LengthChanges || action.EvictionTrailer {
		resp.ContentLength = -1
		resp.Header.Del("Content-Length")
	}
	resp.Body = newResponseBody(c, resp, action)
	upstream = nil
	return resp, nil
}

// outbound builds the pod request from the caller's request and the decision.
func (c *call) outbound(d *engine.RoutingDecision, target string) (*http.Request, error) {
	out := c.req.Clone(c.sess.Context())
	out.URL.Scheme = c.rt.cfg.BackendScheme
	out.URL.Host = target
	out.Host = ""
	for _, k := range d.HeaderMutations.Remove {
		if key, ok := inputControlKeys[k]; ok {
			delete(out.Header, key)
			continue
		}
		out.Header.Del(k)
	}
	for k, v := range d.HeaderMutations.Set {
		switch {
		case k == ":path":
			u, err := url.ParseRequestURI(v)
			if err != nil {
				return nil, errcommon.Error{Code: errcommon.Internal, Msg: fmt.Sprintf("invalid :path rewrite %q", v)}
			}
			out.URL.Path, out.URL.RawPath, out.URL.RawQuery = u.Path, u.RawPath, u.RawQuery
		case strings.HasPrefix(k, ":"), strings.EqualFold(k, "Content-Length"):
			// net/http derives both from the URL and the attached body.
		default:
			out.Header.Set(k, v)
		}
	}
	// The proxy dials the pod itself, so no hop reads the destination header.
	out.Header.Del(metadata.DestinationEndpointKey)
	if !d.SkipResponseProcessing {
		// http.Transport decompresses only the gzip it negotiated itself, and the
		// engine reads the response bytes.
		out.Header.Del("Accept-Encoding")
	}
	return out, nil
}

// attach sets data as the body of out. The upload owns the body reservation
// and releases it once the transport is done with the body.
func (c *call) attach(out *http.Request, data []byte) *uploadBody {
	if len(data) == 0 {
		c.releaseBody()
		out.Body, out.GetBody, out.ContentLength = http.NoBody, nil, 0
		return nil
	}
	up := &uploadBody{data: data, release: c.takeRelease()}
	out.Body = up.open()
	out.GetBody = up.getBody
	out.ContentLength = int64(len(data))
	return up
}

// fail answers an engine or adapter error. A cancelled request or an error
// with no HTTP status returns an error instead.
func (c *call) fail(err error) (*http.Response, error) {
	if errors.Is(context.Cause(c.ctx), ErrResponseHeaderTimeout) {
		return nil, c.timeoutError()
	}
	if c.req.Context().Err() != nil {
		return nil, fmt.Errorf("%w: %w", c.req.Context().Err(), err)
	}
	c.sess.Logger().Error(err, "Failed to process request")
	formatted, formatErr := errcommon.FormatError(err, c.sess.APIType(), c.sess.RequestID())
	if formatErr != nil {
		return nil, err
	}
	headers := formatted.Headers
	if headers == nil {
		headers = make(map[string]string, 1)
	}
	headers[reqcommon.HeaderContentType] = reqcommon.ContentTypeJSON
	return c.reply(&engine.LocalReply{
		StatusCode: formatted.StatusCode,
		GRPCCode:   formatted.GRPCCode,
		Headers:    headers,
		Body:       formatted.Body,
	}), nil
}

// timeoutError records the header timeout on the session and returns it.
func (c *call) timeoutError() error {
	err := headerTimeoutError{after: c.rt.cfg.HeaderTimeout}
	c.sess.RecordError(errcommon.Error{Code: errcommon.RequestTimeout, Msg: err.Error()})
	return err
}

// headerTimeoutError is ErrResponseHeaderTimeout with the time that ran out.
// Timeout reports true, as it does for the header timeout of net/http.
type headerTimeoutError struct{ after time.Duration }

func (e headerTimeoutError) Error() string {
	return fmt.Sprintf("%v after %s", ErrResponseHeaderTimeout, e.after)
}

func (headerTimeoutError) Unwrap() error { return ErrResponseHeaderTimeout }
func (headerTimeoutError) Timeout() bool { return true }

// replyBody marks a synthetic response so RoundTrip ends the call at once.
type replyBody struct{ io.Reader }

func (replyBody) Close() error { return nil }

func isReply(resp *http.Response) bool {
	_, ok := resp.Body.(replyBody)
	return ok
}

// reply converts a LocalReply into a synthetic response. A gRPC call gets a
// trailers-only response whose grpc-message is the reply body, as Envoy sends.
func (c *call) reply(r *engine.LocalReply) *http.Response {
	status := r.StatusCode
	if status == 0 {
		status = http.StatusOK
	}
	if c.grpc {
		code := r.GRPCCode
		if code == codes.OK {
			code = grpcframe.UpstreamHTTPStatusToCode(status)
		}
		return c.grpcReply(code, string(r.Body), r.Headers)
	}
	h := make(http.Header, len(r.Headers))
	for k, v := range r.Headers {
		h.Set(k, v)
	}
	c.setCorrelationHeaders(h)
	return &http.Response{
		Status:        strconv.Itoa(status) + " " + http.StatusText(status),
		StatusCode:    status,
		Proto:         "HTTP/1.1",
		ProtoMajor:    1,
		ProtoMinor:    1,
		Header:        h,
		Body:          replyBody{bytes.NewReader(r.Body)},
		ContentLength: int64(len(r.Body)),
		Request:       c.req,
	}
}

func (c *call) grpcReply(code codes.Code, msg string, headers map[string]string) *http.Response {
	h := make(http.Header, len(headers)+3)
	for k, v := range headers {
		h.Set(k, v)
	}
	c.setCorrelationHeaders(h)
	h.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
	h.Set(grpcframe.HeaderStatus, strconv.FormatUint(uint64(code), 10))
	if msg != "" {
		h.Set(grpcframe.HeaderMessage, grpcframe.EncodeStatusMessage(msg))
	}
	return &http.Response{
		Status:     "200 OK",
		StatusCode: http.StatusOK,
		Proto:      "HTTP/2.0",
		ProtoMajor: 2,
		Header:     h,
		Body:       replyBody{bytes.NewReader(nil)},
		Request:    c.req,
	}
}

// setCorrelationHeaders writes the request ID and trace context onto a reply,
// so an error the proxy answers itself carries what a routed response carries.
// A value the reply already holds under either key is replaced, so the client
// receives one of each.
func (c *call) setCorrelationHeaders(h http.Header) {
	requestID, traceparent := c.sess.CorrelationHeaders()
	if requestID != "" {
		h.Set(reqcommon.RequestIDHeaderKey, requestID)
	}
	if traceparent != "" {
		h.Set(reqcommon.TraceparentHeaderKey, traceparent)
	}
}

// end ends a call whose response finished or failed. The session sees the
// caller context, so a header timeout of c.ctx does not read as a client
// disconnect.
func (c *call) end() {
	c.endWith(false, nil)
}

// abandon ends a call whose caller stopped reading before the response ended. The session sees a cancelled
// context, as in cmd/epp when the client of the gateway goes away.
func (c *call) abandon() {
	c.endWith(true, nil)
}

// A panic during a body read can also unwind through the caller's deferred
// Close. End the session first so Close cannot drain or abandon the response.
func (c *call) endOnPanic(returned *bool, body io.Closer) {
	if *returned {
		return
	}
	if body != nil {
		defer body.Close()
	}
	c.endWith(false, errcommon.Error{Code: errcommon.Internal, Msg: "internal error"})
}

// endWith closes the session, then frees the buffered body and the call context.
// Session cleanup hooks run while the body is still reserved.
func (c *call) endWith(abandoned bool, failure error) {
	c.endOnce.Do(func() {
		defer c.cancel(nil)
		defer c.releaseBody()
		c.stopTimer()
		ctx := c.req.Context()
		if abandoned {
			var cancel context.CancelFunc
			ctx, cancel = context.WithCancel(ctx)
			cancel()
		}
		defer c.sess.Close(ctx)
		if failure != nil {
			c.sess.RecordError(failure)
		}
	})
}

// stopTimer stops the header timer. It reports false when the timer fired.
func (c *call) stopTimer() bool {
	return c.timer == nil || c.timer.Stop()
}

func (c *call) closeReqBody() {
	if c.req.Body != nil {
		_ = c.req.Body.Close()
	}
}

// takeRelease hands the body reservation to the caller and returns its release.
func (c *call) takeRelease() func() {
	res, reserved := c.reservation, c.reserved
	c.reservation, c.reserved = nil, 0
	budget := c.rt.engine.RequestBodyBudget()
	return func() {
		if res != nil {
			res.Release()
		}
		if reserved > 0 {
			budget.Release(reserved)
		}
	}
}

func (c *call) releaseBody() {
	c.takeRelease()()
	c.body = nil
}

// requestHeaders converts req into the engine view: lowercase keys with the
// last value of a repeated header, as the ext_proc adapter builds them.
func requestHeaders(req *http.Request, trustToken string) (engine.RequestHeadersInput, bool) {
	in := engine.RequestHeadersInput{
		Method:  req.Method,
		Path:    req.URL.RequestURI(),
		HasBody: req.Body != nil && req.Body != http.NoBody,
	}
	headers := make(map[string]string, len(req.Header)+1)
	var grpcContentType, teTrailers, upgradeWebSocket, connectionUpgrade, trusted bool
	// A span on the request context, such as a Coordinator step span, is the
	// parent of the EPP span, so the caller's wire trace context is ignored.
	ctxSpan := trace.SpanContextFromContext(req.Context()).IsValid()
	for k, vals := range req.Header {
		if len(vals) == 0 {
			continue
		}
		key := strings.ToLower(k)
		if ctxSpan && (key == "traceparent" || key == "tracestate") {
			continue
		}
		for _, v := range vals {
			switch key {
			case reqcommon.HeaderContentType:
				grpcContentType = grpcContentType || grpcframe.IsContentType(v)
			case grpcframe.HeaderTE:
				teTrailers = teTrailers || grpcframe.HasTETrailers(v)
			case "upgrade":
				upgradeWebSocket = upgradeWebSocket || strings.EqualFold(strings.TrimSpace(v), "websocket")
			case "connection":
				connectionUpgrade = connectionUpgrade || hasToken(v, "upgrade")
			case "traceparent", "tracestate", "baggage":
				if in.TraceHeaders == nil {
					in.TraceHeaders = make(http.Header, 3)
				}
				in.TraceHeaders.Add(key, v)
			}
		}
		if key == reqcommon.TrustedCallerAuthHeaderKey && trustToken != "" && len(vals) == 1 &&
			subtle.ConstantTimeCompare([]byte(vals[0]), []byte(trustToken)) == 1 {
			trusted = true
			continue
		}
		if request.InternalRoutingHeaders.Has(key) {
			continue
		}
		_, seen := headers[key]
		if seen || len(vals) > 1 {
			if in.Duplicates == nil {
				in.Duplicates = sets.New[string]()
			}
			in.Duplicates.Insert(key)
		}
		headers[key] = vals[len(vals)-1]
	}
	if req.ContentLength > 0 {
		headers["content-length"] = strconv.FormatInt(req.ContentLength, 10)
	}
	in.Headers = headers
	in.IsWebSocket = upgradeWebSocket && connectionUpgrade
	path, _, _ := strings.Cut(in.Path, "?")
	in.IsGRPC = grpcContentType || (teTrailers && grpcframe.HasPackageQualifiedMethodPath(path))
	return in, trusted
}

// lowerHeaders converts h into lowercase keys with the last value of a
// repeated header, and the set of repeated keys. The map has room for
// HeaderEnvoyUpstreamServiceTime, which the caller adds.
func lowerHeaders(h http.Header) (map[string]string, sets.Set[string]) {
	out := make(map[string]string, len(h)+1)
	var duplicates sets.Set[string]
	for k, vals := range h {
		if len(vals) == 0 {
			continue
		}
		key := strings.ToLower(k)
		if _, seen := out[key]; seen || len(vals) > 1 {
			if duplicates == nil {
				duplicates = sets.New[string]()
			}
			duplicates.Insert(key)
		}
		if key == metadata.TrailerHeaderKey {
			out[key] = strings.Join(vals, ", ")
		} else {
			out[key] = vals[len(vals)-1]
		}
	}
	return out, duplicates
}

func hasToken(v, token string) bool {
	for rest := v; rest != ""; {
		var t string
		t, rest, _ = strings.Cut(rest, ",")
		if strings.EqualFold(strings.TrimSpace(t), token) {
			return true
		}
	}
	return false
}
