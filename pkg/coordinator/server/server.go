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
	"context"
	"errors"
	"fmt"
	"math"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"path"
	"sync/atomic"

	"github.com/go-chi/chi/v5"
	"github.com/go-chi/chi/v5/middleware"
	"go.opentelemetry.io/contrib/instrumentation/net/http/otelhttp"
	otelsemconv "go.opentelemetry.io/otel/semconv/v1.41.0"
	"go.opentelemetry.io/otel/trace"
	"golang.org/x/sync/errgroup"
	ctrl "sigs.k8s.io/controller-runtime"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"

	"github.com/llm-d/llm-d-router/pkg/coordinator/common/sockopt"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline/builder"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
)

var serverLog = ctrl.Log.WithName("server")

var (
	loggedRequestHeaders  = []string{"Content-Type", reqcommon.RequestIDHeaderKey, reqcommon.EPPProfileHeaderKey, "Prefer"}
	loggedResponseHeaders = []string{"Content-Type", reqcommon.RequestIDHeaderKey}
)

func pickHeaders(h http.Header, names []string) map[string]string {
	out := make(map[string]string, len(names))
	for _, n := range names {
		v := h.Get(n)
		if v == "" {
			continue
		}
		if n == reqcommon.RequestIDHeaderKey && !reqcommon.ValidRequestID(v) {
			v = "<redacted>"
		}
		out[n] = v
	}
	return out
}

func logRequestResponse(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		log := serverLog.V(logutil.DEBUG)
		if !log.Enabled() {
			next.ServeHTTP(w, r)
			return
		}
		log.Info("request",
			"method", r.Method,
			"path", r.URL.Path,
			"headers", pickHeaders(r.Header, loggedRequestHeaders))
		ww := middleware.NewWrapResponseWriter(w, r.ProtoMajor)
		next.ServeHTTP(ww, r)
		log.Info("response",
			"method", r.Method,
			"path", r.URL.Path,
			"status", ww.Status(),
			"headers", pickHeaders(ww.Header(), loggedResponseHeaders))
	})
}

// Probe routes, kept out of tracing by otelHandler.
const (
	pathHealthz = "/healthz"
	pathReadyz  = "/readyz"
)

// otelHandler runs next under a server span whose parent is the W3C trace
// context carried by the incoming request. It is installed unconditionally:
// with span export disabled the spans are non-recording, and extraction still
// has to happen so the context reaches outbound calls.
//
// Probe routes are skipped: the kubelet polls them for the life of the pod
// and they reach no other service.
//
// The span starts under the method alone and routeSpanName renames it once a
// route matches. Naming it after the raw path would give every passthrough
// path and every async request ID its own span name.
func otelHandler(next http.Handler, opts ...otelhttp.Option) http.Handler {
	return otelhttp.NewHandler(next, "coordinator", append(opts,
		otelhttp.WithSpanNameFormatter(func(_ string, r *http.Request) string {
			return r.Method
		}),
		otelhttp.WithFilter(func(r *http.Request) bool {
			return r.URL == nil || (r.URL.Path != pathHealthz && r.URL.Path != pathReadyz)
		}),
	)...)
}

func isServedInferencePath(cleanPath string) bool {
	if reqcommon.DetectAPIType(cleanPath).Path() == cleanPath {
		return true
	}
	_, ok := lookupGRPCRoute(cleanPath)
	return ok
}

// canonicalizeInferencePath rewrites a POST whose path, cleaned by path.Clean,
// is an inference API path and a POST route of routes, so a trailing slash,
// repeated slashes, dot segments or an encoded slash reach that route, its
// request checks, and the pipeline. Any other request reaches next as sent. The
// request is copied, as http.StripPrefix does, so middleware outside this one
// keeps the client's path.
func canonicalizeInferencePath(routes chi.Routes) func(http.Handler) http.Handler {
	return func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method != http.MethodPost {
				next.ServeHTTP(w, r)
				return
			}
			c := path.Clean(r.URL.Path)
			if (c == r.URL.Path && r.URL.RawPath == "") || !isServedInferencePath(c) ||
				!routes.Match(chi.NewRouteContext(), http.MethodPost, c) {
				next.ServeHTTP(w, r)
				return
			}
			next.ServeHTTP(w, withPath(r, c))
		})
	}
}

// withPath returns a copy of r with its decoded path set to p and no raw
// path, as http.StripPrefix copies, so middleware outside keeps the client's
// path.
func withPath(r *http.Request, p string) *http.Request {
	r2 := new(http.Request)
	*r2 = *r
	r2.URL = new(url.URL)
	*r2.URL = *r.URL
	r2.URL.Path = p
	r2.URL.RawPath = ""
	return r2
}

// routeSpanName names the server span after the matched route template and
// records it as http.route. otelhttp cannot do this itself: chi sets
// Request.Pattern on its own copy of the request, and resets the route
// context once the request finishes, so the pattern is only readable from
// middleware inside the router. Passthrough requests match no route and keep
// the method-only name.
func routeSpanName(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		next.ServeHTTP(w, r)
		span := trace.SpanFromContext(r.Context())
		if !span.IsRecording() {
			return
		}
		if pattern := chi.RouteContext(r.Context()).RoutePattern(); pattern != "" {
			span.SetName(r.Method + " " + pattern)
			span.SetAttributes(otelsemconv.HTTPRoute(pattern))
		}
	})
}

// RouteRegistrar is implemented by pipeline steps that serve auxiliary HTTP
// endpoints from the coordinator listener, beyond the built-in inference
// routes (for example, result retrieval for a queueing step). RegisterRoutes
// is called once per implementing step at server construction, after the
// built-in routes are registered. chi keeps the last handler registered for
// a pattern, so a step registering a path the server already owns would
// silently take over that route: steps must use paths of their own.
type RouteRegistrar interface {
	RegisterRoutes(r chi.Router)
}

// AsyncServingStep is implemented by pipeline steps that let a client header
// replace the response of a request, for example with a queued-request
// envelope. AsyncModeHeader returns the name of that header.
type AsyncServingStep interface {
	AsyncModeHeader() string
}

// Option configures optional Server settings at construction time.
type Option func(*Server)

// WithWorkerProtocol sets the worker protocol ("http" or "grpc") used by the
// server when deciding whether HTTP POST /inference/v1/generate translates to
// vllm.Inference gRPC worker legs.
func WithWorkerProtocol(protocol string) Option {
	return func(s *Server) {
		s.workerProtocol = protocol
	}
}

// WithRealIP sets whether the server takes the client address from the
// X-Forwarded-For and X-Real-IP headers (default true). Enable it only behind
// a trusted L7 hop that sets those headers; behind an L4 load balancer the
// client sets them itself.
func WithRealIP(enabled bool) Option {
	return func(s *Server) {
		s.realIP = enabled
	}
}

// WithReadinessCheck adds a check that /readyz runs after the drain check. A
// check that returns an error makes /readyz answer 503.
func WithReadinessCheck(check func() error) Option {
	return func(s *Server) {
		if check != nil {
			s.readinessChecks = append(s.readinessChecks, check)
		}
	}
}

// WithFrontendTransport sets the RoundTripper for loopback requests to
// server.loopback.frontend_addr. Callers must pass it when server.loopback
// uses an in-process gateway client, because an in-process gateway rewrites
// the destination to a worker pod. Server passes rt directly to the frontend
// proxy, so the caller owns pooling, timeouts, and trace propagation. The
// frontend check of /readyz does not use rt.
// rt must set Request on its responses, as http.Transport does.
func WithFrontendTransport(rt http.RoundTripper) Option {
	return func(s *Server) {
		s.frontendTransport = rt
	}
}

type Server struct {
	frontendProxy *httputil.ReverseProxy
	// frontendTransport holds the RoundTripper from WithFrontendTransport.
	// When nil, New reuses gwClient.Transport() unless the gateway is in-process.
	frontendTransport http.RoundTripper
	loopback          config.FrontendLoopbackConfig
	// mediaPrefetch is the replace-media-urls step of the pipeline, run on a
	// request with media before it is forwarded to the vLLM frontend. Nil
	// unless server.loopback.forward_media is set.
	mediaPrefetch                pipeline.Step
	forwarded                    forwardedRequests
	renderSlots                  renderSlots
	asyncModeHeaders             []string
	httpServer                   *http.Server
	callbackServer               *http.Server
	pipeline                     *pipeline.Pipeline
	workerProtocol               string
	maxRequestBodySize           int64
	bodyFieldsSanitizationPolicy reqcommon.BodyFieldsSanitizationPolicy
	passthrough                  *passthroughHandler
	secureServing                bool
	certPath                     string
	tls                          tlsProfile
	draining                     atomic.Bool
	realIP                       bool
	readinessChecks              []func() error
}

func New(cfg config.ServerConfig, p *pipeline.Pipeline, gwClient *gateway.Client, opts ...Option) (*Server, error) {
	maxBodySize := cfg.MaxRequestBodySize
	if maxBodySize == 0 {
		// Zero means unset; Viper fills this from the config default in
		// production. Direct callers (e.g. tests) that leave it unset get
		// the same default.
		maxBodySize = config.DefaultMaxRequestBodySize
	}
	if maxBodySize < 0 {
		return nil, fmt.Errorf("server: MaxRequestBodySize must be positive, got %d", maxBodySize)
	}
	if maxBodySize > (math.MaxInt64-1)/config.BytesPerMB {
		// maxRequestBodySize*1024*1024+1 is used as the io.LimitReader sentinel;
		// an MB value that overflows int64 when converted to bytes would cause
		// LimitReader to receive a negative limit and return immediate EOF.
		return nil, fmt.Errorf("server: MaxRequestBodySize must be at most %d MB, got %d", int64((math.MaxInt64-1)/config.BytesPerMB), maxBodySize)
	}
	if err := cfg.BodyFieldsSanitizationPolicy.Validate(); err != nil {
		return nil, fmt.Errorf("server: %w", err)
	}
	sanitizationPolicy := cfg.BodyFieldsSanitizationPolicy.Effective()
	grpcMethods, err := reqcommon.NewGRPCMethodAllowlist(cfg.GRPCAllowedMethods)
	if err != nil {
		return nil, fmt.Errorf("server: grpc_allowed_methods: %w", err)
	}
	httpPaths, err := reqcommon.NewHTTPPathAllowlist(cfg.HTTPAllowedPaths)
	if err != nil {
		return nil, fmt.Errorf("server: http_allowed_paths: %w", err)
	}
	passthrough, err := newPassthroughHandler(gwClient, maxBodySize, sanitizationPolicy != reqcommon.BodyFieldsSanitizationPolicyTrustCaller, grpcMethods, httpPaths)
	if err != nil {
		return nil, err
	}
	profile, err := parseTLSProfile(cfg.TLSMinVersion, cfg.TLSCipherSuites)
	if err != nil {
		return nil, err
	}
	s := &Server{
		pipeline:                     p,
		workerProtocol:               config.WorkerProtocolHTTP,
		maxRequestBodySize:           maxBodySize,
		bodyFieldsSanitizationPolicy: sanitizationPolicy,
		passthrough:                  passthrough,
		secureServing:                cfg.SecureServing,
		certPath:                     cfg.CertPath,
		tls:                          profile,
		realIP:                       true,
	}
	for _, opt := range opts {
		if opt != nil {
			opt(s)
		}
	}
	if err := config.ValidateWorkerProtocol(s.workerProtocol); err != nil {
		return nil, fmt.Errorf("server: %w", err)
	}
	if s.workerProtocol == "" {
		s.workerProtocol = config.WorkerProtocolHTTP
	}

	if err := cfg.ValidateLoopback(s.workerProtocol); err != nil {
		return nil, err
	}
	if cfg.Loopback.Engine != "" {
		if len(p.Steps()) == 0 {
			return nil, errors.New("server: server.loopback requires at least one pipeline step")
		}
		s.loopback = cfg.Loopback
		s.renderSlots = newRenderSlots(cfg.Loopback.MaxInflight)
		if len(cfg.Loopback.ForwardMedia) > 0 {
			prefetch := mediaPrefetchStep(p.Steps())
			if prefetch == nil {
				return nil, fmt.Errorf("server: server.loopback.forward_media requires a %q step in pipeline.steps, which downloads the media before the forward", steps.ReplaceMediaURLsStepName)
			}
			s.mediaPrefetch = prefetch
		}
		s.callbackServer = &http.Server{Addr: cfg.Loopback.CallbackAddr, ReadTimeout: cfg.ReadTimeout}
		if cfg.Loopback.Engine == config.LoopbackEngineVLLM {
			protocols := new(http.Protocols)
			protocols.SetUnencryptedHTTP2(true)
			s.callbackServer.Protocols = protocols
			s.callbackServer.Handler = s.vllmGenerationHandler()
		} else {
			s.callbackServer.Handler = s.sglangCallbackHandler(gwClient)
		}
		frontendTransport := s.frontendTransport
		if frontendTransport == nil {
			if gwClient.IsInProcess() {
				return nil, errors.New("server: server.loopback with an in-process gateway requires WithFrontendTransport")
			}
			frontendTransport = gwClient.Transport()
		}
		s.frontendProxy = newFrontendProxy(cfg.Loopback.FrontendAddr, frontendTransport)
		s.readinessChecks = append(s.readinessChecks, newFrontendReadiness(cfg.Loopback, frontendReadinessTimeout).Ready)
	}

	r := chi.NewRouter()
	// Outside Recoverer, so a request whose handler panicked is still renamed.
	r.Use(routeSpanName)
	r.Use(middleware.RequestID)
	if s.realIP {
		r.Use(middleware.RealIP) //nolint:staticcheck // enabled only behind a trusted hop that sets the forwarded-IP headers
	}
	r.Use(middleware.Recoverer)
	r.Use(logRequestResponse)
	// After logRequestResponse, so the log keeps the path the client sent.
	r.Use(canonicalizeInferencePath(r))

	// With no steps, every non-probe request reaches the passthrough.
	if len(p.Steps()) > 0 {
		r.Post(reqcommon.PathChatCompletions, s.handleInference)
		r.Post(reqcommon.PathCompletions, s.handleInference)
		r.Post(reqcommon.PathResponses, s.handleInference)
		r.Post(reqcommon.PathMessages, s.handleInference)
		r.Post(reqcommon.PathVLLMGenerate, s.handleInference)
		if builder.SupportsSGLangHTTPGenerate(p.Steps(), s.workerProtocol) || cfg.Loopback.Engine == config.LoopbackEngineSGLang {
			r.Post(reqcommon.PathSGLangGenerate, s.handleInference)
		}
		for _, gr := range grpcRoutes {
			scan := gr.scan
			r.Post(gr.path, func(w http.ResponseWriter, req *http.Request) {
				s.serveGRPC(w, req, scan, true)
			})
		}
	}
	r.Get(pathHealthz, s.handleHealth)
	r.Get(pathReadyz, s.handleReady)
	r.NotFound(s.passthrough.ServeHTTP)

	for _, step := range p.Steps() {
		if rr, ok := step.(RouteRegistrar); ok {
			rr.RegisterRoutes(r)
		}
		if as, ok := step.(AsyncServingStep); ok {
			s.asyncModeHeaders = append(s.asyncModeHeaders, as.AsyncModeHeader())
		}
	}

	s.httpServer = &http.Server{
		Addr:        cfg.ListenAddr,
		Handler:     s.closeWhenDraining(otelHandler(r)),
		ReadTimeout: cfg.ReadTimeout,
	}
	if !cfg.SecureServing {
		protocols := new(http.Protocols)
		protocols.SetHTTP1(true)
		protocols.SetUnencryptedHTTP2(true)
		s.httpServer.Protocols = protocols
	}

	return s, nil
}

// ListenAndServe binds cfg.ListenAddr and serves until shutdown. The address
// is bound before any TLS setup, so it is held for the lifetime of the
// server rather than only from the point TLS setup completes. With secure
// serving enabled the listener speaks TLS; ctx bounds the certificate
// reloader.
func (s *Server) ListenAndServe(ctx context.Context) error {
	l, err := (&net.ListenConfig{Control: sockopt.Control}).Listen(ctx, "tcp", s.httpServer.Addr)
	if err != nil {
		return err
	}
	return s.Serve(ctx, l)
}

// Serve accepts on the already bound listener l instead of binding
// cfg.ListenAddr itself. With secure serving enabled the listener speaks
// TLS; ctx bounds the certificate reloader. l is closed when Serve returns.
func (s *Server) Serve(ctx context.Context, l net.Listener) error {
	if s.callbackServer == nil {
		return s.servePublic(ctx, l)
	}
	// Serve may receive a listener bound to a different port than listen_addr.
	bound := config.ServerConfig{ListenAddr: l.Addr().String(), Loopback: s.loopback}
	if err := bound.ValidateLoopback(s.workerProtocol); err != nil {
		_ = l.Close()
		return err
	}
	callback, err := (&net.ListenConfig{}).Listen(ctx, "tcp4", s.callbackServer.Addr)
	if err != nil {
		_ = l.Close()
		return fmt.Errorf("bind generation callback: %w", err)
	}
	return s.serveWithCallback(ctx, l, callback)
}

func (s *Server) serveWithCallback(ctx context.Context, public, callback net.Listener) error {
	var group errgroup.Group
	group.Go(func() error {
		err := s.callbackServer.Serve(callback)
		if errors.Is(err, http.ErrServerClosed) {
			return nil
		}
		_ = s.httpServer.Close()
		return fmt.Errorf("generation callback: %w", err)
	})
	group.Go(func() error {
		err := s.servePublic(ctx, public)
		if errors.Is(err, http.ErrServerClosed) {
			return nil
		}
		_ = s.callbackServer.Close()
		return err
	})
	if err := group.Wait(); err != nil {
		return err
	}
	return http.ErrServerClosed
}

func (s *Server) servePublic(ctx context.Context, l net.Listener) error {
	if !s.secureServing {
		return s.httpServer.Serve(l)
	}
	// http.Server.ServeTLS returns without closing l when its HTTP/2 setup
	// rejects the configured cipher suites. Every other path closes l inside
	// http.Server.Serve, so this close is usually the second one and its
	// error is always net.ErrClosed.
	defer func() { _ = l.Close() }()
	tlsConfig, err := s.listenerTLSConfig(ctx)
	if err != nil {
		return err
	}
	s.httpServer.TLSConfig = tlsConfig
	return s.httpServer.ServeTLS(l, "", "")
}

// StartDrain makes /readyz return 503 and closes each connection after its
// next response while the listener keeps accepting. Idle connections stay
// open so a request already written by a pooled client is served instead of
// reset; Shutdown closes the ones that stay idle.
func (s *Server) StartDrain() {
	s.draining.Store(true)
}

// closeWhenDraining sets Connection: close on every response during a drain.
// net/http's HTTP/2 server turns that header into a GOAWAY.
func (s *Server) closeWhenDraining(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		dw := &drainResponseWriter{ResponseWriter: w, draining: &s.draining}
		next.ServeHTTP(dw, r)
		dw.WriteHeader(http.StatusOK)
	})
}

type drainResponseWriter struct {
	http.ResponseWriter
	draining    *atomic.Bool
	wroteHeader bool
}

func (w *drainResponseWriter) WriteHeader(status int) {
	if w.wroteHeader {
		return
	}
	// Non-101 informational responses leave final headers uncommitted and must not carry Connection: close.
	w.wroteHeader = status >= http.StatusOK || status == http.StatusSwitchingProtocols
	if w.wroteHeader && status != http.StatusSwitchingProtocols && w.draining.Load() {
		w.Header().Set("Connection", "close")
	}
	w.ResponseWriter.WriteHeader(status)
}

func (w *drainResponseWriter) Write(p []byte) (int, error) {
	w.WriteHeader(http.StatusOK)
	return w.ResponseWriter.Write(p)
}

func (w *drainResponseWriter) Flush() {
	_ = w.FlushError()
}

func (w *drainResponseWriter) FlushError() error {
	w.WriteHeader(http.StatusOK)
	return http.NewResponseController(w.ResponseWriter).Flush()
}

func (w *drainResponseWriter) Unwrap() http.ResponseWriter { return w.ResponseWriter }

func (s *Server) Shutdown(ctx context.Context) error {
	err := s.httpServer.Shutdown(ctx)
	if s.callbackServer != nil {
		// Close also releases the long-lived health watch.
		return errors.Join(err, s.callbackServer.Close())
	}
	return err
}
