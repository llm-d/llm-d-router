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

package steps

import (
	"context"
	"errors"
	"fmt"
	"log"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strings"
	"sync"
	"time"

	"github.com/go-logr/logr"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"

	"github.com/llm-d/llm-d-router/pkg/coordinator/common/httplog"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// errCacheMiss signals that the conditional-decode cache probe was a miss.
// It flows from the proxy's ModifyResponse to its ErrorHandler, which swallows
// it so the miss can fall through to the rest of the pipeline.
var errCacheMiss = errors.New("cache miss")

// decodeProxyBufferSize matches the default 32 KB copy buffer of
// httputil.ReverseProxy.
const decodeProxyBufferSize = 32 * 1024

// proxyBufferPool implements httputil.BufferPool with a sync.Pool of fixed-size
// slices. Both decode and conditional-decode share decodeProxyBufferPool.
type proxyBufferPool struct {
	pool sync.Pool
}

var decodeProxyBufferPool = &proxyBufferPool{
	pool: sync.Pool{
		New: func() any {
			buf := make([]byte, decodeProxyBufferSize)
			return &buf
		},
	},
}

func (p *proxyBufferPool) Get() []byte {
	return *p.pool.Get().(*[]byte)
}

func (p *proxyBufferPool) Put(b []byte) {
	if cap(b) != decodeProxyBufferSize {
		return
	}
	b = b[:decodeProxyBufferSize]
	p.pool.Put(&b)
}

// newDecodeProxyRequest builds the decode-phase POST to the gateway: it marshals
// body, targets gwClient.BaseURL()+reqCtx.OriginalPath, and stamps the JSON
// content-type, forwarded headers, request id, and decode phase header. step
// names the caller for error wrapping; extraHeaders carries step-specific
// headers (the conditional cache probe sets Prefer).
func newDecodeProxyRequest(ctx context.Context, logger logr.Logger, step string, reqCtx *pipeline.RequestContext, gwClient *gateway.Client, body map[string]any, extraHeaders map[string]string) (*http.Request, error) {
	bodySegments, err := reqcommon.MarshalRequestBodySegments(body)
	if err != nil {
		return nil, fmt.Errorf("%s: marshal: %w", step, err)
	}

	upstreamURL, err := url.Parse(gwClient.BaseURL() + reqCtx.OriginalPath)
	if err != nil {
		return nil, fmt.Errorf("%s: parse url: %w", step, err)
	}

	proxyReq, err := http.NewRequestWithContext(ctx, http.MethodPost, upstreamURL.String(), nil)
	if err != nil {
		return nil, fmt.Errorf("%s: creating request: %w", step, err)
	}
	bodyLen := gwClient.SetSegmentedBody(proxyReq, bodySegments)
	proxyReq.Header.Set(gateway.ContentTypeHeader, reqcommon.ContentTypeJSON)
	for k, v := range reqCtx.PhaseRequestHeaders() {
		proxyReq.Header.Set(k, v)
	}
	proxyReq.Header.Set(reqcommon.RequestIDHeaderKey, reqCtx.RequestID)
	proxyReq.Header.Set(reqcommon.EPPProfileHeaderKey, gateway.PhaseDecode)
	if reqCtx.PeerTopology != "" {
		proxyReq.Header.Set(reqcommon.PeerTopologyHeaderKey, reqCtx.PeerTopology)
	}
	for k, v := range extraHeaders {
		proxyReq.Header.Set(k, v)
	}
	gwClient.SignRequest(proxyReq, bodySegments...)

	if v := logger.V(logutil.DEBUG); v.Enabled() {
		v.Info("request body", "method", "POST", "path", reqCtx.OriginalPath, "bodyLen", bodyLen, "headers", httplog.RedactedHeaders(proxyReq.Header))
	}

	// The decode request is proxied straight to the gateway and never passes through
	// gateway.Client.Request, which is what logs full request bodies at TRACE for
	// the prefill and encode requests. Log the redacted body here so the decode request's
	// fields (min_tokens, max_tokens, ...) are observable at the same verbosity.
	if v := logger.V(logutil.TRACE); v.Enabled() {
		v.Info("request body", "method", "POST", "path", reqCtx.OriginalPath, "headers", httplog.RedactedHeaders(proxyReq.Header), logutil.HTTPBodyKey, gateway.RedactBodySegments(bodySegments))
	}

	return proxyReq, nil
}

// decodeOutcome captures the visible result of a decode-phase proxy call.
// Status is the upstream HTTP status observed via ModifyResponse (0 if the
// round trip failed before headers). TransportErr carries a round-trip failure
// (connection refused, timeout, TCP reset) after the ErrorHandler has already
// answered 502. Both fields let the caller emit error metrics without another
// write to the client, which is already committed by the proxy. Cancelled
// carries the request context's error when the round trip failed because the
// client's request ended. Rerun is set when the round trip failed and the step
// runs again; the proxy then answered nothing.
type decodeOutcome struct {
	Status       int
	TransportErr error
	Cancelled    error
	Rerun        *pipeline.StepRerunError
}

// newDecodeProxy builds the streaming reverse proxy for a decode-phase request
// and a decodeOutcome the caller reads after ServeHTTP returns. modifyResponse,
// when non-nil, inspects each upstream response (the conditional cache probe
// uses it to detect a miss) and runs after the outcome captures the status.
// Transport errors are logged and answered 502, except errCacheMiss, which is
// swallowed so the miss falls through. An upstream 5xx with no body is
// answered 502 too, or 503 when that is its status, but is not logged or
// recorded as a transport error (see gateway.ErrEmptyServerError). A round trip
// ended by the client's request context, or by a StepRerunError (see
// rerunTransport), is recorded on the outcome and answered with nothing.
//
// A failure after the upstream response has started streaming cannot become a
// 502: the 200 status and partial body are already on the wire, so the proxy
// aborts the connection (the client sees a truncated response). The stdlib only
// surfaces that case through its ErrorLog, so ErrorLog is wired to the
// request-scoped logger to make the truncation observable with the request id.
func newDecodeProxy(logger logr.Logger, transport http.RoundTripper, modifyResponse func(*http.Response) error) (*httputil.ReverseProxy, *decodeOutcome) {
	out := &decodeOutcome{}
	proxy := &httputil.ReverseProxy{
		Director:      func(_ *http.Request) {}, //nolint:staticcheck // SA1019: Rewrite does not append X-Forwarded-For, which Director does.
		FlushInterval: -1,
		Transport:     transport,
		BufferPool:    decodeProxyBufferPool,
		// A decode profile's response headers are otherwise copied verbatim to
		// the client; strip coordinator-internal headers (e.g. the peer-topology
		// header, meaningful only between the prefill and decode legs) so a
		// plugin configured on the decode profile cannot leak them to the caller.
		ModifyResponse: func(resp *http.Response) error {
			out.Status = resp.StatusCode
			pipeline.StripInternalHeaders(resp.Header)
			if modifyResponse != nil {
				if err := modifyResponse(resp); err != nil {
					return err
				}
			}
			return gateway.CheckServerErrorBody(resp)
		},
		ErrorLog: log.New(&proxyErrorLogWriter{logger: logger}, "", 0),
		ErrorHandler: func(w http.ResponseWriter, req *http.Request, proxyErr error) {
			if errors.Is(proxyErr, errCacheMiss) {
				return
			}
			// A request whose context already ended (client disconnected, or a
			// client-set deadline expired) is a routine lifecycle event, not a
			// backend fault. Check req.Context().Err() rather than proxyErr's
			// identity: Transport.RoundTrip's ResponseHeaderTimeout returns
			// net/http's errTimeout, which satisfies
			// errors.Is(err, context.DeadlineExceeded) by stdlib design and
			// would otherwise misclassify a hung backend as a client cancellation.
			if ctxErr := req.Context().Err(); ctxErr != nil {
				out.Cancelled = ctxErr
				logger.V(logutil.VERBOSE).Info("decode proxy: client cancelled", "error", proxyErr)
				return
			}
			// The pipeline logs the cause when it runs the step again.
			if errors.As(proxyErr, &out.Rerun) {
				return
			}
			status := out.Status
			if !errors.Is(proxyErr, gateway.ErrEmptyServerError) {
				status = 0
				out.TransportErr = proxyErr
				logger.Error(proxyErr, "proxy error")
			}
			writeGatewayError(logger, w, status, reqcommon.DetectAPIType(req.URL.Path), req.Header.Get(reqcommon.RequestIDHeaderKey))
		},
	}
	return proxy, out
}

// writeGatewayError answers for a decode leg that gave no response to relay:
// 503 when upstreamStatus is 503, as the server does for the other legs, and 502
// otherwise. It writes the error envelope of apiType with the request id, or no
// body on a route that has no envelope.
func writeGatewayError(logger logr.Logger, w http.ResponseWriter, upstreamStatus int, apiType reqcommon.APIType, requestID string) {
	status, message := http.StatusBadGateway, reqcommon.InternalErrorMessage(requestID)
	if upstreamStatus == http.StatusServiceUnavailable {
		status, message = upstreamStatus, reqcommon.WithRequestID(DecodeStepName+" service unavailable", requestID)
	}
	switch apiType {
	case reqcommon.APITypeChatCompletions, reqcommon.APITypeCompletions, reqcommon.APITypeResponses, reqcommon.APITypeMessages:
		if err := reqcommon.WriteAPIError(w, apiType, status, message); err != nil {
			logger.Error(err, "failed to write error response")
		}
	default:
		w.WriteHeader(status)
	}
}

// serveDecode wraps transport with instrumentedTransport itself, so callers
// pass the raw transport. Passing an already instrumented one counts the call
// twice in upstream_request_total. It also applies the header timeout that the
// context of proxyReq carries.
func serveDecode(logger logr.Logger, transport http.RoundTripper, w http.ResponseWriter, proxyReq *http.Request,
	upstream string, modifyResponse func(*http.Response) error) (out *decodeOutcome) {
	var proxy *httputil.ReverseProxy
	proxy, out = newDecodeProxy(logger, headerTimeoutTransport{next: instrumentedTransport(transport, upstream)}, modifyResponse)
	defer func() {
		r := recover()
		if r == nil {
			return
		}
		// Internal prefill cancellation must abort a response that already started.
		var upstreamErr *pipeline.UpstreamError
		ctx := proxyReq.Context()
		if r != http.ErrAbortHandler || ctx.Err() == nil || errors.As(context.Cause(ctx), &upstreamErr) {
			panic(r)
		}
		logger.V(logutil.VERBOSE).Info("decode proxy: request cancelled mid-stream", "status", out.Status)
	}()
	proxy.ServeHTTP(w, proxyReq)
	return out
}

// streamedError converts a decode outcome to the error its step returns. A
// Cancelled round trip returns the context error, so the caller ends the
// request as a cancellation, and Rerun returns as it is; otherwise a
// TransportErr takes precedence over a recorded Status.
func (o *decodeOutcome) streamedError(step string) error {
	if o.Cancelled != nil {
		return fmt.Errorf("%s: %w", step, o.Cancelled)
	}
	if o.Rerun != nil {
		return o.Rerun
	}
	if o.TransportErr != nil {
		return &pipeline.UpstreamStreamedError{Step: step, Cause: o.TransportErr}
	}
	if o.Status >= http.StatusBadRequest {
		return &pipeline.UpstreamStreamedError{Step: step, StatusCode: o.Status}
	}
	return nil
}

// proxyErrorLogWriter adapts the reverse proxy's *log.Logger sink to the
// request-scoped logr. The proxy logs here when a read fails mid-copy, after
// the response has started, which is the only signal that the client received a
// truncated partial response.
type proxyErrorLogWriter struct {
	logger logr.Logger
}

func (w *proxyErrorLogWriter) Write(p []byte) (int, error) {
	w.logger.Error(errors.New(strings.TrimSpace(string(p))), "decode proxy streaming error: client received a partial response")
	return len(p), nil
}

// timedRoundTripper wraps an http.RoundTripper and reports the wall-clock time
// spent inside inner.RoundTrip. RoundTrip returns as soon as response headers
// arrive (or a transport-level error occurs), so this measures the same
// "single outbound call" the non-streaming steps time by wrapping gwClient.Post
// and keeps upstream_request_duration_seconds comparable across upstreams; the
// decode-path ReverseProxy would otherwise fold streaming body-copy duration
// into the same histogram.
type timedRoundTripper struct {
	inner  http.RoundTripper
	record func(context.Context, time.Duration)
}

func (t *timedRoundTripper) RoundTrip(r *http.Request) (*http.Response, error) {
	start := time.Now()
	resp, err := t.inner.RoundTrip(r)
	t.record(r.Context(), time.Since(start))
	return resp, err
}

// instrumentedTransport wraps base in a timedRoundTripper that reports
// upstream_request_total and upstream_request_duration_seconds for upstream.
// base may be nil; http.DefaultTransport is substituted then, matching
// http.Client.Do.
func instrumentedTransport(base http.RoundTripper, upstream string) http.RoundTripper {
	if base == nil {
		base = http.DefaultTransport
	}
	coordmetrics.IncUpstreamRequestTotal(upstream)
	return &timedRoundTripper{
		inner: base,
		record: func(ctx context.Context, d time.Duration) {
			coordmetrics.RecordUpstreamRequestDuration(ctx, upstream, d)
		},
	}
}
