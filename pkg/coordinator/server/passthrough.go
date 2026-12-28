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
	"errors"
	"fmt"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"path"
	"slices"
	"strings"

	"github.com/go-logr/logr"
	"github.com/google/uuid"
	"google.golang.org/grpc/codes"
	ctrl "sigs.k8s.io/controller-runtime"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"

	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// passthroughHandler is the chi NotFound handler. A client path the coordinator
// does not register (e.g. /v1/models, /v1/messages/count_tokens, /v1/embeddings)
// is reverse-proxied to the gateway with x-llm-d-epp-profile: decode, so EPP dispatches
// it to a decode pod. Method, body, query, and forwarded headers are preserved;
// X-Request-Id is validated and replaced with a UUID if malformed, and
// coordinator-owned headers are stripped from the request and the response,
// as on the registered paths.
type passthroughHandler struct {
	gatewayURL          *url.URL
	transport           http.RoundTripper
	maxRequestBodySize  int64
	markUnsanitizedBody bool
	// grpcMethods names the gRPC methods that the passthrough forwards. A
	// model server serves admin RPCs on its generation port, so every other
	// gRPC method is answered with PERMISSION_DENIED.
	grpcMethods reqcommon.GRPCMethodAllowlist
	httpPaths   reqcommon.HTTPPathAllowlist
}

// newPassthroughHandler resolves and validates the gateway target once, at
// server construction, so a misconfigured gateway URL fails startup rather
// than the first passthrough request. maxRequestBodySize is the same MB
// bound New() applies to /v1/chat/completions et al; the passthrough enforces
// it via http.MaxBytesReader so unregistered paths cannot bypass the cap.
func newPassthroughHandler(gwClient *gateway.Client, maxRequestBodySize int64, markUnsanitizedBody bool, grpcMethods reqcommon.GRPCMethodAllowlist, httpPaths reqcommon.HTTPPathAllowlist) (*passthroughHandler, error) {
	if gwClient == nil {
		return nil, errors.New("server: gateway client is required")
	}
	gatewayURL, err := url.Parse(gwClient.BaseURL())
	if err != nil {
		return nil, fmt.Errorf("server: parse gateway URL %q: %w", gwClient.BaseURL(), err)
	}
	if gatewayURL.Host == "" {
		return nil, fmt.Errorf("server: gateway URL %q is missing a host", gwClient.BaseURL())
	}
	return &passthroughHandler{
		gatewayURL:          gatewayURL,
		transport:           gwClient.Transport(),
		maxRequestBodySize:  maxRequestBodySize,
		markUnsanitizedBody: markUnsanitizedBody,
		grpcMethods:         grpcMethods,
		httpPaths:           httpPaths,
	}, nil
}

func (h *passthroughHandler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	requestID := r.Header.Get(reqcommon.RequestIDHeaderKey)
	clientRequestID := requestID
	requestIDReplaced := !reqcommon.ValidRequestID(requestID)
	if requestIDReplaced {
		requestID = uuid.New().String()
	}

	logger := ctrl.Log.WithName("passthrough").WithValues(reqcommon.RequestIDHeaderKey, requestID)
	if requestIDReplaced && clientRequestID != "" {
		// Log the rejected length, never the raw value, to avoid reflecting
		// attacker-controlled content into the log.
		logger.V(logutil.DEFAULT).Info("replaced invalid client request ID", "rejectedLength", len(clientRequestID))
	}
	logger.V(logutil.DEFAULT).Info("received request", "method", r.Method, "path", r.URL.Path)
	// Clean the path as Envoy's merge_slashes, normalize_path and
	// path_with_escaped_slashes_action: UNESCAPE_AND_REDIRECT do, before the
	// allowlist and EPP see it, so the forwarded path does not depend on a
	// gateway doing the same. EscapedPath encodes a literal backslash as %5C, so
	// it counts as an encoded separator. An HTTP path with one is never
	// forwarded: the client is redirected to the decoded, cleaned path, and the
	// follow-up request takes it through the allowlist. The target is cleaned
	// here because http.Redirect treats a leading "//" as a scheme-relative URL
	// to another host. gRPC clients do not follow redirects, so a gRPC path
	// with one is checked as sent and the method allowlist rejects it.
	if hasEncodedSeparator(r.URL.EscapedPath()) {
		if !isGRPCRequest(r) {
			target := url.URL{Path: cleanPassthroughPath(strings.ReplaceAll(r.URL.Path, `\`, "/")), RawQuery: r.URL.RawQuery}
			logger.V(logutil.DEFAULT).Info("redirected encoded path separator", "location", target.String())
			http.Redirect(w, r, target.String(), http.StatusTemporaryRedirect)
			return
		}
	} else if c := cleanPassthroughPath(r.URL.Path); c != r.URL.Path || (r.URL.RawPath != "" && r.URL.RawPath != r.URL.Path) {
		// Go sets RawPath equal to Path for unescaped !, ', (, and ). When
		// RawPath is empty, EscapedPath encodes them and fails the literal
		// allowlist. Paths that mix those characters with percent-escapes
		// (such as /v1/items(42)%41) have RawPath != Path, so withPath clears
		// RawPath and the allowlist returns 403.
		rawMatchesPath := r.URL.RawPath != "" && r.URL.RawPath == r.URL.Path
		r = withPath(r, c)
		// Restore RawPath only when those four characters remain. EscapedPath
		// encodes no other allowlisted character, and strings.ContainsAny
		// avoids allocating an escaped string.
		if rawMatchesPath && strings.ContainsAny(c, "!'()") {
			r.URL.RawPath = c
		}
	}

	isGRPC := isGRPCRequest(r)
	if isGRPC {
		if !h.grpcMethods.Allows(r.URL.EscapedPath()) {
			logger.V(logutil.DEFAULT).Info("rejected gRPC method outside the allowlist")
			grpcframe.WriteError(w, codes.PermissionDenied, "gRPC method is not allowed")
			return
		}
	} else if !h.httpPaths.Allows(r.URL.EscapedPath()) {
		http.Error(w, "HTTP path is not allowed", http.StatusForbidden)
		return
	}

	r.Body = http.MaxBytesReader(w, r.Body, h.maxRequestBodySize*config.BytesPerMB)

	proxy := newPassthroughProxy(logger, h.gatewayURL, h.transport, requestID, r.Method, r.URL.Path, h.markUnsanitizedBody)
	if isGRPC {
		// Reset FlushInterval to 0 for gRPC so ReverseProxy does not flush the
		// header block of a trailers-only response (ContentLength == 0) before
		// END_STREAM. ReverseProxy still flushes immediately when ContentLength
		// is -1, which covers gRPC streams. A gRPC response with a declared
		// Content-Length is not flushed per write; gRPC servers do not send one
		// on streams.
		proxy.FlushInterval = 0
	}
	proxy.ServeHTTP(w, r) //#nosec G704 -- h.gatewayURL is operator-configured, never request-derived
}

// cleanPassthroughPath merges repeated slashes and resolves dot segments, and
// keeps a trailing slash, which the gateway normalization also keeps.
func cleanPassthroughPath(p string) string {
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

var forwardedHeaderKeys = []struct {
	canonical string
	lower     string
}{
	{canonical: "Forwarded", lower: "forwarded"},
	{canonical: "X-Forwarded-Host", lower: "x-forwarded-host"},
	{canonical: "X-Forwarded-Proto", lower: "x-forwarded-proto"},
}

// passthroughBufferPool outlives the proxy, which is built for each request.
var passthroughBufferPool = &frontendBufferPool{}

// newPassthroughProxy builds the reverse proxy that streams to the gateway.
// The rewrite routes the outbound URL to the gateway address, strips the
// coordinator-owned headers, and stamps the decode profile and sanitized
// request id. Transport errors return 502, as does an empty 5xx to a
// non-HEAD request on a route with an error envelope (see
// gateway.ErrEmptyServerError); a failure after
// the upstream response has started can only surface through ErrorLog, so it
// is wired to the request-scoped logger. clientPath selects the error body
// format because ModifyResponse and ErrorHandler see the outbound request,
// whose path carries the gateway address path.
func newPassthroughProxy(logger logr.Logger, gatewayURL *url.URL, transport http.RoundTripper, requestID, clientMethod, clientPath string, markUnsanitizedBody bool) *httputil.ReverseProxy {
	return &httputil.ReverseProxy{
		Rewrite: func(pr *httputil.ProxyRequest) {
			nominated := pipeline.ConnectionTokens(pr.In.Header)
			if !nominated["x-forwarded-for"] {
				if vals := pr.In.Header.Values("X-Forwarded-For"); len(vals) > 0 {
					pr.Out.Header["X-Forwarded-For"] = slices.Clone(vals)
				}
			}

			if clientIP, _, err := net.SplitHostPort(pr.In.RemoteAddr); err == nil {
				if prior := pr.Out.Header["X-Forwarded-For"]; len(prior) > 0 {
					clientIP = strings.Join(prior, ", ") + ", " + clientIP
				}
				pr.Out.Header.Set("X-Forwarded-For", clientIP)
			}

			for _, h := range forwardedHeaderKeys {
				if !nominated[h.lower] {
					if vals := pr.In.Header.Values(h.canonical); len(vals) > 0 {
						pr.Out.Header[h.canonical] = slices.Clone(vals)
					}
				}
			}

			// SetURL also prepends the path of the gateway address.
			pr.SetURL(gatewayURL)

			pipeline.StripInternalHeaders(pr.Out.Header)
			pr.Out.Header.Del(reqcommon.DisaggregatedRevisionHeaderKey)
			pr.Out.Header.Set(reqcommon.RequestIDHeaderKey, requestID)
			pr.Out.Header.Set(reqcommon.EPPProfileHeaderKey, gateway.PhaseDecode)
			if markUnsanitizedBody {
				if !isGRPCRequest(pr.In) {
					pr.Out.Header.Del(routing.DataParallelRankHeader)
				}
				pr.Out.Header.Set(reqcommon.UnsanitizedBodyHeaderKey, "true")
			}
		},
		// A plugin on the decode profile can stamp coordinator-owned headers on
		// the response. An empty 5xx is rewritten only on a route with an error
		// envelope; elsewhere a bare 502 would carry no more than the reply.
		ModifyResponse: func(resp *http.Response) error {
			pipeline.StripInternalHeaders(resp.Header)
			// A HEAD response never has a body, so its 5xx is forwarded as is.
			if _, ok := passthroughErrorAPI(clientPath); ok && clientMethod != http.MethodHead {
				return gateway.CheckServerErrorBody(resp)
			}
			return nil
		},
		FlushInterval: -1,
		Transport:     transport,
		BufferPool:    passthroughBufferPool,
		ErrorLog:      log.New(&passthroughErrorLogWriter{logger: logger}, "", 0),
		ErrorHandler: func(w http.ResponseWriter, req *http.Request, err error) {
			isGRPC := isGRPCRequest(req)
			apiType, hasEnvelope := passthroughErrorAPI(clientPath)
			var maxBytesErr *http.MaxBytesError
			if errors.As(err, &maxBytesErr) {
				logger.V(logutil.DEFAULT).Info("passthrough proxy: request body exceeds cap", "capBytes", maxBytesErr.Limit)
				switch {
				case isGRPC:
					grpcframe.WriteError(w, codes.ResourceExhausted, "request body too large")
				case hasEnvelope:
					rejectInference(logger, w, apiType, http.StatusRequestEntityTooLarge, "request body too large")
				default:
					w.WriteHeader(http.StatusRequestEntityTooLarge)
				}
				return
			}
			// A request whose context already ended (client disconnected, or a
			// client-set deadline expired) is a routine lifecycle event, not a
			// backend fault. Check req.Context().Err() rather than err's identity:
			// Transport.RoundTrip's ResponseHeaderTimeout returns net/http's
			// errTimeout, which satisfies errors.Is(err, context.DeadlineExceeded)
			// by stdlib design and would otherwise misclassify a hung backend as
			// a client cancellation.
			if ctxErr := req.Context().Err(); ctxErr != nil {
				logger.V(logutil.VERBOSE).Info("passthrough proxy: client cancelled", "error", ctxErr)
			} else if !errors.Is(err, gateway.ErrEmptyServerError) {
				logger.Error(err, "passthrough proxy error")
			}
			switch {
			case isGRPC:
				grpcframe.WriteError(w, codes.Unavailable, reqcommon.InternalErrorMessage(requestID))
			case hasEnvelope:
				rejectInference(logger, w, apiType, http.StatusBadGateway, reqcommon.InternalErrorMessage(requestID))
			default:
				w.WriteHeader(http.StatusBadGateway)
			}
		},
	}
}

// isGRPCRequest reports whether r carries a gRPC Content-Type, or a TE header
// containing trailers on a package-qualified gRPC method path suffix. Python
// grpcio drops content-type without validating it and keys only on
// te: trailers. Requiring a package-qualified method suffix for the te-only
// case keeps HTTP requests such as /v1/models and /v1/embeddings out of the
// gRPC allowlist. Every header line is scanned because Go stores duplicate
// header lines separately and ReverseProxy forwards them.
func isGRPCRequest(r *http.Request) bool {
	if slices.ContainsFunc(r.Header.Values(reqcommon.HeaderContentType), grpcframe.IsContentType) {
		return true
	}
	return grpcframe.HasPackageQualifiedMethodPath(r.URL.Path) &&
		slices.ContainsFunc(r.Header.Values(grpcframe.HeaderTE), grpcframe.HasTETrailers)
}

// passthroughErrorAPIs lists the API paths whose passthrough errors carry an
// error envelope. Paths below one of them, such as /v1/messages/count_tokens,
// use the same envelope.
var passthroughErrorAPIs = []string{
	reqcommon.PathChatCompletions, reqcommon.PathCompletions, reqcommon.PathResponses,
	reqcommon.PathConversations, reqcommon.PathModels, reqcommon.PathEmbeddings, reqcommon.PathAudioSpeech,
	reqcommon.PathAudioGenerate, reqcommon.PathImagesGenerations, reqcommon.PathImagesEdits,
	reqcommon.PathVideos, reqcommon.PathMessages,
}

// passthroughErrorAPI reports the API whose error envelope answers a
// passthrough error on path. It matches whole path segments so that a path
// such as /v1/messagesX does not take the /v1/messages envelope.
func passthroughErrorAPI(path string) (reqcommon.APIType, bool) {
	for _, p := range passthroughErrorAPIs {
		if path == p || strings.HasPrefix(path, p+"/") {
			return reqcommon.DetectAPIType(p), true
		}
	}
	return 0, false
}

// passthroughErrorLogWriter adapts httputil.ReverseProxy's *log.Logger sink to
// logr. The stdlib proxy writes here when a read fails after the response has
// started, which is the only signal that the client received a truncated body.
type passthroughErrorLogWriter struct {
	logger logr.Logger
}

func (w *passthroughErrorLogWriter) Write(p []byte) (int, error) {
	w.logger.Error(errors.New(strings.TrimSpace(string(p))), "passthrough proxy streaming error: client received a partial response")
	return len(p), nil
}
