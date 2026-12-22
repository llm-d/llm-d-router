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
	"errors"
	"io"
	"net"
	"net/http"
	"net/textproto"
	"net/url"
	"path"
	"slices"
	"strings"
	"sync"

	"github.com/go-logr/logr"
	"github.com/google/uuid"
	"google.golang.org/grpc/codes"
	ctrl "sigs.k8s.io/controller-runtime"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/epp/util/request"
)

const (
	pathHealthz = "/healthz"
	pathReadyz  = "/readyz"

	copyBufSize = 32 << 10
)

var (
	hdrConnection       = http.CanonicalHeaderKey("connection")
	hdrContentType      = http.CanonicalHeaderKey(reqcommon.HeaderContentType)
	hdrDataParallelRank = http.CanonicalHeaderKey(routing.DataParallelRankHeader)
	hdrEPPProfile       = http.CanonicalHeaderKey(reqcommon.EPPProfileHeaderKey)
	hdrGRPCMessage      = http.CanonicalHeaderKey(grpcframe.HeaderMessage)
	hdrGRPCStatus       = http.CanonicalHeaderKey(grpcframe.HeaderStatus)
	hdrGRPCStatusBin    = http.CanonicalHeaderKey(grpcframe.HeaderStatusDetailsBin)
	hdrRequestID        = http.CanonicalHeaderKey(reqcommon.RequestIDHeaderKey)
	hdrTE               = http.CanonicalHeaderKey(grpcframe.HeaderTE)
	hdrUnsanitizedBody  = http.CanonicalHeaderKey(reqcommon.UnsanitizedBodyHeaderKey)
	hdrUpgrade          = http.CanonicalHeaderKey("upgrade")
	hdrXForwardedFor    = http.CanonicalHeaderKey("x-forwarded-for")

	hopByHopHeaders = map[string]struct{}{
		http.CanonicalHeaderKey("connection"):          {},
		http.CanonicalHeaderKey("keep-alive"):          {},
		http.CanonicalHeaderKey("proxy-authenticate"):  {},
		http.CanonicalHeaderKey("proxy-authorization"): {},
		http.CanonicalHeaderKey("proxy-connection"):    {},
		http.CanonicalHeaderKey("te"):                  {},
		http.CanonicalHeaderKey("trailer"):             {},
		http.CanonicalHeaderKey("transfer-encoding"):   {},
		http.CanonicalHeaderKey("upgrade"):             {},
	}

	// internalHeaders are stripped from both inbound requests and outbound
	// responses so untrusted clients cannot supply internal routing controls
	// and EPP plugin response headers do not leak to clients.
	internalHeaders = buildInternalHeaders()

	// requestOnlyStrippedHeaders are stripped from inbound requests in addition
	// to internalHeaders, while remaining allowed on responses.
	requestOnlyStrippedHeaders = map[string]struct{}{
		http.CanonicalHeaderKey(reqcommon.DisaggregatedRevisionHeaderKey): {},
		http.CanonicalHeaderKey(reqcommon.RenderFingerprintHeaderKey):     {},
	}

	copyBufPool = sync.Pool{
		New: func() any {
			buf := make([]byte, copyBufSize)
			return &buf
		},
	}

	errEngineNotConfigured = errors.New("engine is not configured")
)

func buildInternalHeaders() map[string]struct{} {
	keys := []string{
		reqcommon.EPPProfileHeaderKey,
		reqcommon.RevisionDecisionIDHeaderKey,
		reqcommon.PeerTopologyHeaderKey,
		reqcommon.UnsanitizedBodyHeaderKey,
		reqcommon.TrustedCallerAuthHeaderKey,
		reqcommon.TrustedRoutingAuthHeaderKey,
		routing.EndpointPinHeader,
		routing.PreferHeader,
	}
	out := make(map[string]struct{}, len(keys)+request.InternalRoutingHeaders.Len())
	for _, k := range keys {
		out[http.CanonicalHeaderKey(k)] = struct{}{}
	}
	for k := range request.InternalRoutingHeaders {
		out[http.CanonicalHeaderKey(k)] = struct{}{}
	}
	return out
}

// HandlerConfig configures a direct HTTP/SSE/gRPC Handler backed by a RoundTripper.
type HandlerConfig struct {
	// ReadinessCheck is called by /readyz and ReadyHandler. When nil, the
	// handler falls back to rt's engine.Ready().
	ReadinessCheck func() error

	// DisableProbeRoutes disables built-in GET /healthz and GET /readyz
	// handling in ServeHTTP so callers can route probes externally or mount
	// HealthHandler and ReadyHandler separately.
	DisableProbeRoutes bool

	// HTTPAllowedPaths optionally enforces an HTTP path allowlist before
	// invoking RoundTripper. When nil, HTTP path allowlisting is left to the
	// engine's ParserRegistry.
	HTTPAllowedPaths *reqcommon.HTTPPathAllowlist

	// GRPCAllowedMethods optionally enforces a gRPC method allowlist before
	// invoking RoundTripper. When nil, gRPC method allowlisting is left to the
	// engine's ParserRegistry.
	GRPCAllowedMethods *reqcommon.GRPCMethodAllowlist

	// ProfileHeader, when non-empty, is stamped as x-llm-d-epp-profile after
	// stripping any client-supplied value. When empty, client values are still
	// stripped and no profile header is added.
	ProfileHeader string

	// MaxRequestBodyBytes bounds inbound request bodies via an upfront
	// Content-Length check and http.MaxBytesReader. When <= 0, the engine's
	// MaxRequestBodySize() is used; <= 0 there disables the cap.
	MaxRequestBodyBytes int64

	// TrustClientIP preserves an inbound X-Forwarded-For header without
	// appending the TCP peer IP. Enable only behind a trusted L7 proxy; the
	// default (false) appends the TCP peer from RemoteAddr.
	TrustClientIP bool

	// Logger is the base logger for request handling. When zero, ctrl.Log
	// named "proxy" is used.
	Logger logr.Logger
}

// Handler serves HTTP, SSE, WebSocket, and gRPC requests directly through a
// RoundTripper without httputil.ReverseProxy or coordinator middleware.
type Handler struct {
	rt                  *RoundTripper
	cfg                 HandlerConfig
	readyCheck          func() error
	maxRequestBodyBytes int64
	logger              logr.Logger
}

// NewHandler returns a Handler that serves requests directly over rt.
func NewHandler(rt *RoundTripper, cfg HandlerConfig) *Handler {
	if rt == nil {
		panic("proxy: RoundTripper is required")
	}
	readyCheck := cfg.ReadinessCheck
	if readyCheck == nil {
		if rt.engine != nil {
			readyCheck = rt.engine.Ready
		} else {
			readyCheck = func() error { return errEngineNotConfigured }
		}
	}
	maxBody := cfg.MaxRequestBodyBytes
	if maxBody <= 0 && rt.engine != nil {
		maxBody = int64(rt.engine.MaxRequestBodySize())
	}
	logger := cfg.Logger
	if logger.IsZero() {
		logger = ctrl.Log.WithName("proxy")
	}
	return &Handler{
		rt:                  rt,
		cfg:                 cfg,
		readyCheck:          readyCheck,
		maxRequestBodyBytes: maxBody,
		logger:              logger,
	}
}

// HealthHandler returns an http.Handler for liveness probes (200 OK).
func (h *Handler) HealthHandler() http.Handler {
	return http.HandlerFunc(h.serveHealth)
}

// ReadyHandler returns an http.Handler for readiness probes (200 OK when ready,
// 503 Service Unavailable otherwise).
func (h *Handler) ReadyHandler() http.Handler {
	return http.HandlerFunc(h.serveReady)
}

func (h *Handler) serveHealth(w http.ResponseWriter, _ *http.Request) {
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte("ok"))
}

func (h *Handler) serveReady(w http.ResponseWriter, _ *http.Request) {
	if err := h.readyCheck(); err != nil {
		h.logger.V(logutil.DEFAULT).Info("not ready", "error", err)
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = w.Write([]byte("not ready"))
		return
	}
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte("ok"))
}

// ServeHTTP handles probe routes (unless disabled), canonicalizes paths,
// scrubs untrusted headers, enforces optional allowlists and body limits, and
// proxies directly through RoundTripper.
func (h *Handler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if !h.cfg.DisableProbeRoutes && r.Method == http.MethodGet {
		switch r.URL.Path {
		case pathHealthz:
			h.serveHealth(w, r)
			return
		case pathReadyz:
			h.serveReady(w, r)
			return
		}
	}

	requestID := firstHeaderValue(r.Header, hdrRequestID)
	clientRequestID := requestID
	requestIDReplaced := !reqcommon.ValidRequestID(requestID)
	if requestIDReplaced {
		requestID = uuid.NewString()
	}

	logger := h.logger.WithValues(reqcommon.RequestIDHeaderKey, requestID)
	if requestIDReplaced && clientRequestID != "" {
		// Log only the rejected length so attacker-controlled content never reaches logs.
		logger.V(logutil.DEFAULT).Info("replaced invalid client request ID", "rejectedLength", len(clientRequestID))
	}

	isGRPC := isGRPCRequest(r)

	// Reject encoded path separators (%2F, %5C, or literal backslash) before
	// allowlists or the engine see the path. HTTP clients receive a 307 to the
	// decoded, cleaned path; gRPC clients do not follow redirects and receive
	// PERMISSION_DENIED.
	if hasEncodedSeparator(r.URL.EscapedPath()) {
		if !isGRPC {
			target := url.URL{
				Path:     cleanPath(strings.ReplaceAll(r.URL.Path, `\`, "/")),
				RawQuery: r.URL.RawQuery,
			}
			logger.V(logutil.DEFAULT).Info("redirected encoded path separator", "location", target.String())
			http.Redirect(w, r, target.String(), http.StatusTemporaryRedirect)
			return
		}
		logger.V(logutil.DEFAULT).Info("rejected gRPC method with encoded path separator")
		grpcframe.WriteError(w, codes.PermissionDenied, "gRPC method is not allowed")
		return
	}

	outURL := r.URL
	if c := cleanPath(r.URL.Path); c != r.URL.Path || (r.URL.RawPath != "" && r.URL.RawPath != r.URL.Path) {
		rawMatchesPath := r.URL.RawPath != "" && r.URL.RawPath == r.URL.Path
		urlCopy := *r.URL
		urlCopy.Path = c
		urlCopy.RawPath = ""
		if rawMatchesPath && strings.ContainsAny(c, "!'()") {
			urlCopy.RawPath = c
		}
		outURL = &urlCopy
	}

	if isGRPC {
		if h.cfg.GRPCAllowedMethods != nil && !h.cfg.GRPCAllowedMethods.Allows(outURL.EscapedPath()) {
			logger.V(logutil.DEFAULT).Info("rejected gRPC method outside the allowlist")
			grpcframe.WriteError(w, codes.PermissionDenied, "gRPC method is not allowed")
			return
		}
	} else if h.cfg.HTTPAllowedPaths != nil && !h.cfg.HTTPAllowedPaths.Allows(outURL.EscapedPath()) {
		http.Error(w, "HTTP path is not allowed", http.StatusForbidden)
		return
	}

	clientPath := outURL.Path
	if h.maxRequestBodyBytes > 0 && r.ContentLength > h.maxRequestBodyBytes {
		logger.V(logutil.DEFAULT).Info("request body exceeds cap", "capBytes", h.maxRequestBodyBytes, "contentLength", r.ContentLength)
		writePayloadTooLarge(logger, w, isGRPC, clientPath)
		return
	}

	outReq := *r
	outReq.URL = outURL
	outReq.RequestURI = ""
	outReq.Header = h.buildOutboundHeaders(r, requestID, isGRPC)
	if h.maxRequestBodyBytes > 0 && r.Body != nil && r.Body != http.NoBody {
		outReq.Body = http.MaxBytesReader(w, r.Body, h.maxRequestBodyBytes)
	}

	resp, err := h.rt.RoundTrip(&outReq)
	if err != nil {
		h.writeRoundTripError(logger, w, r, isGRPC, clientPath, requestID, err)
		return
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode == http.StatusSwitchingProtocols {
		h.serveUpgrade(logger, w, r, resp)
		return
	}

	if isGRPC {
		if _, hasGS := grpcframe.Status(resp.Header); hasGS {
			h.serveGRPCTrailersOnly(logger, w, r, resp)
			return
		}
	}

	copyResponseHeaders(w.Header(), resp.Header, false)
	w.WriteHeader(resp.StatusCode)

	shouldFlush := isGRPC || isEventStream(resp.Header) || resp.ContentLength == -1
	h.streamBody(logger, w, r, resp.Body, shouldFlush)
	copyResponseTrailers(w.Header(), resp.Trailer)
}

func (h *Handler) buildOutboundHeaders(r *http.Request, requestID string, isGRPC bool) http.Header {
	nominated := connectionTokens(r.Header)
	wsUpgrade := !isGRPC && isWebSocketUpgrade(r.Header)

	out := make(http.Header, len(r.Header)+3)
	for k, vals := range r.Header {
		if len(vals) == 0 {
			continue
		}
		ck := http.CanonicalHeaderKey(k)
		if _, hop := hopByHopHeaders[ck]; hop {
			switch {
			case ck == hdrTE:
				if slices.ContainsFunc(vals, grpcframe.HasTETrailers) {
					out[hdrTE] = []string{"trailers"}
				}
			case wsUpgrade && (ck == hdrUpgrade || ck == hdrConnection):
				out[ck] = vals
			}
			continue
		}
		if nominated != nil {
			if _, drop := nominated[ck]; drop && !(wsUpgrade && ck == hdrUpgrade) {
				continue
			}
		}
		if _, strip := internalHeaders[ck]; strip {
			continue
		}
		if _, strip := requestOnlyStrippedHeaders[ck]; strip {
			continue
		}
		if !isGRPC && ck == hdrDataParallelRank {
			continue
		}
		if existing, exists := out[ck]; exists {
			out[ck] = append(slices.Clone(existing), vals...)
		} else {
			out[ck] = vals
		}
	}

	if peerIP, _, err := net.SplitHostPort(r.RemoteAddr); err == nil {
		if prior := out[hdrXForwardedFor]; len(prior) > 0 {
			if !h.cfg.TrustClientIP {
				out[hdrXForwardedFor] = []string{strings.Join(prior, ", ") + ", " + peerIP}
			}
		} else {
			out[hdrXForwardedFor] = []string{peerIP}
		}
	}

	out[hdrRequestID] = []string{requestID}
	if h.cfg.ProfileHeader != "" {
		out[hdrEPPProfile] = []string{h.cfg.ProfileHeader}
	}
	out[hdrUnsanitizedBody] = []string{"true"}
	return out
}

// serveGRPCTrailersOnly writes a gRPC response whose initial headers carry
// grpc-status. When the body and trailers are empty, it writes headers without
// flushing so net/http's HTTP/2 server emits a single HEADERS frame with
// END_STREAM. If body bytes or trailers are present, grpc-status, grpc-message,
// and grpc-status-details-bin are moved to HTTP/2 trailers via TrailerPrefix so
// grpc-go clients never receive an END_STREAM DATA frame without trailers.
func (h *Handler) serveGRPCTrailersOnly(logger logr.Logger, w http.ResponseWriter, r *http.Request, resp *http.Response) {
	bufPtr := copyBufPool.Get().(*[]byte)
	buf := *bufPtr
	defer copyBufPool.Put(bufPtr)

	var nr int
	var rerr error
	if resp.Body != nil && resp.Body != http.NoBody {
		for {
			nr, rerr = resp.Body.Read(buf)
			if nr > 0 || rerr != nil {
				break
			}
		}
	} else {
		rerr = io.EOF
	}

	if nr == 0 && errors.Is(rerr, io.EOF) && len(resp.Trailer) == 0 {
		copyResponseHeaders(w.Header(), resp.Header, false)
		w.WriteHeader(resp.StatusCode)
		return
	}

	// Body bytes or separate trailers require an initial HEADERS frame followed
	// by trailing HEADERS carrying the gRPC status fields.
	copyResponseHeaders(w.Header(), resp.Header, true)
	w.WriteHeader(resp.StatusCode)

	rc := http.NewResponseController(w)
	if nr > 0 {
		if _, werr := w.Write(buf[:nr]); werr != nil {
			if r.Context().Err() == nil {
				logger.V(logutil.VERBOSE).Info("proxy response write failed", "error", werr)
			}
			return
		}
		_ = rc.Flush()
	}
	if rerr == nil {
		h.streamBodyWithBuf(logger, w, r, resp.Body, rc, buf, true)
	} else if !errors.Is(rerr, io.EOF) {
		logStreamReadError(logger, r, rerr)
	}

	grpcframe.CopyTrailers(w.Header(), resp.Header)
	copyResponseTrailers(w.Header(), resp.Trailer)
}

func (h *Handler) streamBody(logger logr.Logger, w http.ResponseWriter, r *http.Request, body io.Reader, shouldFlush bool) {
	if body == nil || body == http.NoBody {
		return
	}
	bufPtr := copyBufPool.Get().(*[]byte)
	buf := *bufPtr
	defer copyBufPool.Put(bufPtr)

	var rc *http.ResponseController
	if shouldFlush {
		rc = http.NewResponseController(w)
	}
	h.streamBodyWithBuf(logger, w, r, body, rc, buf, shouldFlush)
}

func (h *Handler) streamBodyWithBuf(logger logr.Logger, w http.ResponseWriter, r *http.Request, body io.Reader, rc *http.ResponseController, buf []byte, shouldFlush bool) {
	for {
		nr, rerr := body.Read(buf)
		if nr > 0 {
			if _, werr := w.Write(buf[:nr]); werr != nil {
				if r.Context().Err() == nil {
					logger.V(logutil.VERBOSE).Info("proxy response write failed", "error", werr)
				}
				return
			}
			if shouldFlush {
				_ = rc.Flush()
			}
		}
		if rerr != nil {
			if !errors.Is(rerr, io.EOF) {
				logStreamReadError(logger, r, rerr)
			}
			return
		}
	}
}

func (h *Handler) serveUpgrade(logger logr.Logger, w http.ResponseWriter, r *http.Request, resp *http.Response) {
	backConn, ok := resp.Body.(io.ReadWriteCloser)
	if !ok {
		logger.Error(errors.New("101 response body is not ReadWriteCloser"), "proxy upgrade error")
		w.WriteHeader(http.StatusBadGateway)
		return
	}

	rc := http.NewResponseController(w)
	conn, brw, err := rc.Hijack()
	if err != nil {
		logger.Error(err, "proxy upgrade hijack failed")
		w.WriteHeader(http.StatusBadGateway)
		return
	}
	defer func() { _ = conn.Close() }()

	hdr := make(http.Header, len(resp.Header))
	copyUpgradeResponseHeaders(hdr, resp.Header)

	if _, err := brw.WriteString("HTTP/1.1 101 Switching Protocols\r\n"); err != nil {
		return
	}
	if err := hdr.Write(brw); err != nil {
		return
	}
	if _, err := brw.WriteString("\r\n"); err != nil {
		return
	}
	if err := brw.Flush(); err != nil {
		return
	}

	done := make(chan struct{}, 2)
	go func() {
		copyPooled(backConn, brw)
		_ = backConn.Close()
		done <- struct{}{}
	}()
	go func() {
		copyPooled(conn, backConn)
		_ = conn.Close()
		done <- struct{}{}
	}()

	var firstDone bool
	select {
	case <-done:
		firstDone = true
	case <-r.Context().Done():
	}
	_ = backConn.Close()
	_ = conn.Close()
	if firstDone {
		<-done
	} else {
		<-done
		<-done
	}
}

func copyPooled(dst io.Writer, src io.Reader) {
	bufPtr := copyBufPool.Get().(*[]byte)
	buf := *bufPtr
	defer copyBufPool.Put(bufPtr)
	_, _ = io.CopyBuffer(dst, src, buf)
}

func (h *Handler) writeRoundTripError(logger logr.Logger, w http.ResponseWriter, r *http.Request, isGRPC bool, clientPath, requestID string, err error) {
	var maxBytesErr *http.MaxBytesError
	if errors.As(err, &maxBytesErr) {
		logger.V(logutil.DEFAULT).Info("request body exceeds cap", "capBytes", maxBytesErr.Limit)
		writePayloadTooLarge(logger, w, isGRPC, clientPath)
		return
	}

	if errors.Is(err, ErrResponseHeaderTimeout) {
		logger.Error(err, "proxy response header timeout")
		switch {
		case isGRPC:
			grpcframe.WriteError(w, codes.DeadlineExceeded, reqcommon.InternalErrorMessage(requestID))
		case isInferenceAPIPath(clientPath):
			writeAPIError(logger, w, clientPath, http.StatusGatewayTimeout, reqcommon.InternalErrorMessage(requestID))
		default:
			w.WriteHeader(http.StatusGatewayTimeout)
		}
		return
	}

	// Classify client disconnect by request context state rather than err
	// identity, because transport timeouts satisfy errors.Is(err, context.DeadlineExceeded).
	if ctxErr := r.Context().Err(); ctxErr != nil {
		logger.V(logutil.VERBOSE).Info("proxy client cancelled", "error", ctxErr)
	} else {
		logger.Error(err, "proxy error")
	}

	switch {
	case isGRPC:
		grpcframe.WriteError(w, codes.Unavailable, reqcommon.InternalErrorMessage(requestID))
	case isInferenceAPIPath(clientPath):
		writeAPIError(logger, w, clientPath, http.StatusBadGateway, reqcommon.InternalErrorMessage(requestID))
	default:
		w.WriteHeader(http.StatusBadGateway)
	}
}

func writePayloadTooLarge(logger logr.Logger, w http.ResponseWriter, isGRPC bool, clientPath string) {
	switch {
	case isGRPC:
		grpcframe.WriteError(w, codes.ResourceExhausted, "request body too large")
	case isInferenceAPIPath(clientPath):
		writeAPIError(logger, w, clientPath, http.StatusRequestEntityTooLarge, "request body too large")
	default:
		w.WriteHeader(http.StatusRequestEntityTooLarge)
	}
}

func writeAPIError(logger logr.Logger, w http.ResponseWriter, clientPath string, status int, msg string) {
	if err := reqcommon.WriteAPIError(w, reqcommon.DetectAPIType(clientPath), status, msg); err != nil {
		logger.Error(err, "failed to write error response")
	}
}

func logStreamReadError(logger logr.Logger, r *http.Request, err error) {
	if r.Context().Err() != nil {
		logger.V(logutil.VERBOSE).Info("proxy response stream cancelled", "error", err)
		return
	}
	logger.Error(err, "proxy response streaming error: client received a partial response")
}

func copyResponseHeaders(dst, src http.Header, excludeGRPCStatus bool) {
	nominated := connectionTokens(src)
	for k, vals := range src {
		if len(vals) == 0 {
			continue
		}
		ck := http.CanonicalHeaderKey(k)
		if _, hop := hopByHopHeaders[ck]; hop {
			continue
		}
		if nominated != nil {
			if _, drop := nominated[ck]; drop {
				continue
			}
		}
		if _, strip := internalHeaders[ck]; strip {
			continue
		}
		if excludeGRPCStatus && isGRPCStatusHeader(ck) {
			continue
		}
		dst[ck] = vals
	}
}

func copyUpgradeResponseHeaders(dst, src http.Header) {
	nominated := connectionTokens(src)
	for k, vals := range src {
		if len(vals) == 0 {
			continue
		}
		ck := http.CanonicalHeaderKey(k)
		if _, hop := hopByHopHeaders[ck]; hop && ck != hdrUpgrade && ck != hdrConnection {
			continue
		}
		if nominated != nil {
			if _, drop := nominated[ck]; drop && ck != hdrUpgrade {
				continue
			}
		}
		if _, strip := internalHeaders[ck]; strip {
			continue
		}
		dst[ck] = vals
	}
}

func copyResponseTrailers(dst, src http.Header) {
	for k, vals := range src {
		if len(vals) == 0 {
			continue
		}
		ck := http.CanonicalHeaderKey(k)
		if _, strip := internalHeaders[ck]; strip {
			continue
		}
		dst[http.TrailerPrefix+ck] = vals
	}
}

func isGRPCStatusHeader(ck string) bool {
	return ck == hdrGRPCStatus || ck == hdrGRPCMessage || ck == hdrGRPCStatusBin
}

func isGRPCRequest(r *http.Request) bool {
	if slices.ContainsFunc(r.Header[hdrContentType], grpcframe.IsContentType) {
		return true
	}
	return grpcframe.HasPackageQualifiedMethodPath(r.URL.Path) &&
		slices.ContainsFunc(r.Header[hdrTE], grpcframe.HasTETrailers)
}

func isWebSocketUpgrade(h http.Header) bool {
	var hasUpgrade, hasConn bool
	for _, v := range h[hdrUpgrade] {
		if strings.EqualFold(strings.TrimSpace(v), "websocket") {
			hasUpgrade = true
			break
		}
	}
	if !hasUpgrade {
		return false
	}
	for _, v := range h[hdrConnection] {
		if hasToken(v, "upgrade") {
			hasConn = true
			break
		}
	}
	return hasConn
}

func isEventStream(h http.Header) bool {
	for _, v := range h[hdrContentType] {
		mediaType, _, _ := strings.Cut(v, ";")
		if strings.EqualFold(strings.TrimSpace(mediaType), reqcommon.MediaTypeEventStream) {
			return true
		}
	}
	return false
}

// cleanPath merges repeated slashes, resolves dot segments, and preserves a
// trailing slash.
func cleanPath(p string) string {
	if !strings.HasPrefix(p, "/") {
		return p
	}
	c := path.Clean(p)
	if c != "/" && strings.HasSuffix(p, "/") {
		if c == p[:len(p)-1] {
			return p
		}
		c += "/"
	}
	return c
}

func hasEncodedSeparator(escapedPath string) bool {
	if strings.IndexByte(escapedPath, '%') < 0 {
		return false
	}
	p := strings.ToUpper(escapedPath)
	return strings.Contains(p, "%2F") || strings.Contains(p, "%5C")
}

// connectionTokens returns canonical header names nominated by Connection, or
// nil when no Connection header is present.
func connectionTokens(h http.Header) map[string]struct{} {
	vals := h[hdrConnection]
	if len(vals) == 0 {
		return nil
	}
	var tokens map[string]struct{}
	for _, val := range vals {
		for token := range strings.SplitSeq(val, ",") {
			if token = textproto.TrimString(token); token != "" {
				if tokens == nil {
					tokens = make(map[string]struct{})
				}
				tokens[http.CanonicalHeaderKey(token)] = struct{}{}
			}
		}
	}
	return tokens
}

func firstHeaderValue(h http.Header, canonicalKey string) string {
	if vals := h[canonicalKey]; len(vals) > 0 {
		return vals[0]
	}
	return ""
}

func isInferenceAPIPath(p string) bool {
	switch p {
	case reqcommon.PathChatCompletions, reqcommon.PathCompletions, reqcommon.PathResponses,
		reqcommon.PathConversations, reqcommon.PathModels, reqcommon.PathEmbeddings,
		reqcommon.PathAudioSpeech, reqcommon.PathAudioGenerate, reqcommon.PathImagesGenerations,
		reqcommon.PathImagesEdits, reqcommon.PathVideos, reqcommon.PathVideosSync,
		reqcommon.PathMessages, reqcommon.PathVLLMGenerate, reqcommon.PathSGLangGenerate:
		return true
	default:
		return false
	}
}
