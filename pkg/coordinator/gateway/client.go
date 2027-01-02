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

package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"time"

	"go.opentelemetry.io/contrib/instrumentation/net/http/otelhttp"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"

	"github.com/llm-d/llm-d-router/pkg/coordinator/common/httplog"
	"github.com/llm-d/llm-d-router/pkg/coordinator/common/sockopt"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
)

// Option configures a Client.
type Option func(*Client)

// WithTrustedCallerAuth attaches a shared-secret HMAC signer so pipeline
// requests carry x-llm-d-trusted-caller-auth for EPP verification.
func WithTrustedCallerAuth(auth *reqcommon.TrustedCallerAuth) Option {
	return func(c *Client) {
		c.trustedCallerAuth = auth
	}
}

// WithInProcessTrustToken stamps token on x-llm-d-trusted-caller-auth of
// every pipeline request, including StreamGRPCUnsigned, in place of an HMAC
// signature. An in-process EPP that holds the same token trusts the caller
// without verifying a signature. Routing-header proofs are still signed only
// with WithTrustedCallerAuth.
func WithInProcessTrustToken(token string) Option {
	return func(c *Client) {
		c.trustToken = token
	}
}

// Client is an HTTP client configured for persistent connections to the Inference Gateway.
type Client struct {
	httpClient        *http.Client
	baseURL           string
	trustedCallerAuth *reqcommon.TrustedCallerAuth
	trustToken        string
	inProcess         bool
}

// New creates a Client from a GatewayConfig, constructing an http.Transport
// with the configured connection pool and timeout settings.
func New(cfg config.GatewayConfig, opts ...Option) *Client {
	return NewWithTransport(newTransport(cfg), cfg.Address, opts...)
}

// newTransport builds the connection pool for gateway traffic. Proxy is left
// nil so in-cluster destinations are never routed through HTTP(S)_PROXY.
func newTransport(cfg config.GatewayConfig) *http.Transport {
	return &http.Transport{
		DialContext: (&net.Dialer{
			Timeout:   30 * time.Second,
			KeepAlive: 30 * time.Second,
			Control:   sockopt.Control,
		}).DialContext,
		MaxIdleConnsPerHost:   cfg.MaxIdleConnsPerHost,
		IdleConnTimeout:       cfg.IdleConnTimeout,
		ResponseHeaderTimeout: cfg.Timeout,
		ForceAttemptHTTP2:     true,
	}
}

// NewWithTransport creates a Client using the provided transport and base URL.
// A nil transport is valid; http.Client will fall back to http.DefaultTransport.
func NewWithTransport(transport *http.Transport, baseURL string, opts ...Option) *Client {
	// A typed-nil *http.Transport assigned to the RoundTripper interface field
	// yields a non-nil interface, which would defeat http.Client's own
	// c.Transport != nil check and the wrapper's nil-guard below. Normalize
	// to a plain nil interface so both paths pick up http.DefaultTransport.
	var rt http.RoundTripper
	if transport != nil {
		baseRT := http.RoundTripper(transport)
		if !strings.HasPrefix(baseURL, "https://") && transport.Protocols == nil {
			baseRT = grpcframe.NewH2CAwareTransport(transport)
		}
		// otelhttp injects W3C trace context on every outbound request, so the
		// gateway, EPP, and sidecar spans join the trace that started here.
		// Transport() hands this wrapper to the decode and passthrough reverse
		// proxies, which inject for the same reason. The default span name
		// stays fixed per method: the passthrough forwards arbitrary paths.
		rt = otelhttp.NewTransport(baseRT)
	}
	return newClient(rt, baseURL, false, opts...)
}

// NewWithRoundTripper creates a Client that sends every request through rt
// unwrapped: it adds no h2c or otelhttp layer, so rt owns protocol selection,
// trace injection, connection pooling, and timeouts. A nil interface value
// selects http.DefaultTransport.
func NewWithRoundTripper(rt http.RoundTripper, baseURL string, opts ...Option) *Client {
	return newClient(rt, baseURL, rt != nil, opts...)
}

func newClient(rt http.RoundTripper, baseURL string, inProcess bool, opts ...Option) *Client {
	c := &Client{
		httpClient: &http.Client{Transport: rt, CheckRedirect: reqcommon.RejectRedirect},
		baseURL:    baseURL,
		inProcess:  inProcess,
	}
	for _, opt := range opts {
		if opt != nil {
			opt(c)
		}
	}
	return c
}

// IsInProcess reports whether c routes requests through an in-process
// RoundTripper (created via NewWithRoundTripper with a non-nil transport)
// rather than a remote HTTP gateway. Callers use this to avoid attaching
// in-process-only context values on remote gateway calls.
func (c *Client) IsInProcess() bool {
	return c != nil && c.inProcess
}

// SetSegmentedBody installs segments as the body of req. An in-process client
// uses reqcommon.SetInProcessSegmentedBody, so its RoundTripper can take a
// single segment without copying; a remote client keeps the
// reqcommon.SetSegmentedBody body that HTTP/1.1 writes with the headers.
func (c *Client) SetSegmentedBody(req *http.Request, segments [][]byte) int64 {
	if c.IsInProcess() {
		return reqcommon.SetInProcessSegmentedBody(req, segments)
	}
	return reqcommon.SetSegmentedBody(req, segments)
}

// SignRequest authenticates the profile and wire body, and signs captured
// routing metadata when present. With an in-process trust token it stamps the
// token instead. Without either it removes both auth headers.
func (c *Client) SignRequest(req *http.Request, bodySegments ...[]byte) {
	body := reqcommon.NewBodyDigest(bodySegments...)
	c.signRoutingHeaders(req, body)
	if c.trustToken != "" || c.trustedCallerAuth == nil {
		c.setTrustToken(req)
		return
	}
	profile := req.Header.Get(reqcommon.EPPProfileHeaderKey)
	req.Header.Set(reqcommon.TrustedCallerAuthHeaderKey, c.trustedCallerAuth.SignDigest(profile, body))
}

// SignsRoutingHeaders reports whether c turns the routing metadata of a request
// into a signed proof. Without it, metadata that a step prepares is discarded.
func (c *Client) SignsRoutingHeaders() bool {
	return c != nil && c.trustedCallerAuth != nil
}

// setTrustToken replaces x-llm-d-trusted-caller-auth with the in-process trust
// token, or removes it when none is configured.
func (c *Client) setTrustToken(req *http.Request) {
	if c.trustToken == "" {
		req.Header.Del(reqcommon.TrustedCallerAuthHeaderKey)
		return
	}
	req.Header.Set(reqcommon.TrustedCallerAuthHeaderKey, c.trustToken)
}

func (c *Client) signRoutingHeaders(req *http.Request, body *reqcommon.BodyDigest) {
	routing := req.Header.Get(reqcommon.TrustedRoutingAuthHeaderKey)
	req.Header.Del(reqcommon.TrustedRoutingAuthHeaderKey)
	// url.Values.Encode escapes ';', so a ';' marks a caller-supplied proof
	// rather than routing metadata from PhaseRequestHeaders.
	if c.trustedCallerAuth != nil && routing != "" && !strings.Contains(routing, ";") {
		profile := req.Header.Get(reqcommon.EPPProfileHeaderKey)
		if req.Header.Get(reqcommon.MMHashesHeaderKey) != "" {
			body = nil // The EPP does not see the body of this call.
		}
		req.Header.Set(reqcommon.TrustedRoutingAuthHeaderKey, c.trustedCallerAuth.SignRoutingHeadersDigest(profile, routing, body))
	}
}

// Request sends an HTTP request to the gateway at the given path. The returned
// response body is always readable; it is buffered into memory only at TRACE,
// where it is logged and re-wrapped, and otherwise handed back as the unread
// stream. The caller owns closing the body.
func (c *Client) Request(ctx context.Context, method, path string, body []byte, headers map[string]string) (*http.Response, error) {
	var segments [][]byte
	if body != nil {
		segments = [][]byte{body}
	}
	return c.RequestSegments(ctx, method, path, segments, headers)
}

// RequestSegments sends an HTTP request whose body is the concatenation of
// segments without joining them, so large raw fields can be shared across
// steps. At TRACE verbosity the segments are joined only to redact and log the
// request body. The returned response body follows the same contract as Request.
func (c *Client) RequestSegments(ctx context.Context, method, path string, segments [][]byte, headers map[string]string) (*http.Response, error) {
	return c.request(ctx, method, path, segments, headers, false)
}

// PostStreaming sends a POST whose response body must remain unread at TRACE.
func (c *Client) PostStreaming(ctx context.Context, path string, segments [][]byte, headers map[string]string) (*http.Response, error) {
	return c.request(ctx, http.MethodPost, path, segments, headers, true)
}

// GetStreaming sends a GET whose response body must remain unread at TRACE.
func (c *Client) GetStreaming(ctx context.Context, path string, headers map[string]string) (*http.Response, error) {
	return c.request(ctx, http.MethodGet, path, nil, headers, true)
}

func (c *Client) request(ctx context.Context, method, path string, segments [][]byte, headers map[string]string, streaming bool) (*http.Response, error) {
	url := c.baseURL + path

	req, err := http.NewRequestWithContext(ctx, method, url, nil)
	if err != nil {
		return nil, fmt.Errorf("creating request: %w", err)
	}
	if segments != nil {
		c.SetSegmentedBody(req, segments)
	}

	req.Header.Set(ContentTypeHeader, reqcommon.ContentTypeJSON)
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	c.SignRequest(req, segments...)

	logger := log.FromContext(ctx).WithName("gateway")
	if segments != nil {
		if v := logger.V(logutil.TRACE); v.Enabled() {
			v.Info("request body", "method", method, "path", path, "headers", httplog.RedactedHeaders(req.Header), logutil.HTTPBodyKey, RedactBodySegments(segments))
		}
	}

	resp, err := c.httpClient.Do(req) //#nosec -- baseURL is operator-configured (cfg.Address); path is a fixed APIType constant, never request-derived
	if err != nil {
		return nil, fmt.Errorf("sending request to gateway: %w", err)
	}

	switch req.Header.Get(reqcommon.EPPProfileHeaderKey) {
	case PhasePrefill, PhaseEncode:
		resp.Body = http.MaxBytesReader(nil, resp.Body, reqcommon.MaxPrefillResponseBytes)
	}

	// Buffer the body only to log it at TRACE; otherwise hand the caller the
	// unread stream so large prefill/encode responses are not held in memory.
	if v := logger.V(logutil.TRACE); !streaming && v.Enabled() {
		respBody, readErr := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		var replay io.Reader = bytes.NewReader(respBody)
		if readErr == nil {
			v.Info("response body", "status", resp.StatusCode, logutil.HTTPBodyKey, RedactBody(respBody))
		} else {
			v.Info("response body", "status", resp.StatusCode, "error", readErr, logutil.HTTPBodyKey, RedactBody(respBody))
			// Replay the failure too, so TRACE does not change what the caller sees.
			replay = &readThenFail{Reader: replay, err: readErr}
		}
		resp.Body = io.NopCloser(replay)
	}

	return resp, nil
}

// readThenFail yields Reader's bytes and then err in place of io.EOF.
type readThenFail struct {
	io.Reader
	err error
}

func (r *readThenFail) Read(p []byte) (int, error) {
	n, err := r.Reader.Read(p)
	if errors.Is(err, io.EOF) {
		return n, r.err
	}
	return n, err
}

// Post is a convenience method for POST requests.
func (c *Client) Post(ctx context.Context, path string, body []byte, headers map[string]string) (*http.Response, error) {
	return c.Request(ctx, http.MethodPost, path, body, headers)
}

// PostSegments is a convenience method for segmented POST requests.
func (c *Client) PostSegments(ctx context.Context, path string, segments [][]byte, headers map[string]string) (*http.Response, error) {
	return c.RequestSegments(ctx, http.MethodPost, path, segments, headers)
}

// StreamGRPC sends a signed gRPC POST request to the gateway and returns the
// streaming response without buffering the body, regardless of log verbosity.
// The body is sent as the concatenation of segments, which are not joined, so
// a large segment can be shared between requests.
func (c *Client) StreamGRPC(ctx context.Context, path string, headers map[string]string, segments ...[]byte) (*http.Response, error) {
	return c.streamGRPC(ctx, path, headers, true, segments...)
}

// StreamGRPCUnsigned skips the body-fields signature for legs without
// router-owned transfer fields. It still signs any captured routing metadata
// and stamps the in-process trust token.
func (c *Client) StreamGRPCUnsigned(ctx context.Context, path string, headers map[string]string, segments ...[]byte) (*http.Response, error) {
	return c.streamGRPC(ctx, path, headers, false, segments...)
}

func (c *Client) streamGRPC(ctx context.Context, path string, headers map[string]string, sign bool, segments ...[]byte) (*http.Response, error) {
	url := c.baseURL + path

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, nil)
	if err != nil {
		return nil, fmt.Errorf("creating gRPC request: %w", err)
	}
	bodyLen := c.SetSegmentedBody(req, segments)
	req.Header.Set(ContentTypeHeader, grpcframe.MediaType)
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	if sign {
		c.SignRequest(req, segments...)
	} else {
		c.setTrustToken(req)
		c.signRoutingHeaders(req, reqcommon.NewBodyDigest(segments...))
	}

	req.Header.Set("TE", "trailers")

	logger := log.FromContext(ctx).WithName("gateway")
	if v := logger.V(logutil.DEBUG); v.Enabled() {
		v.Info("gRPC request", "path", path, "bodyLen", bodyLen, "headers", httplog.RedactedHeaders(req.Header))
	}

	resp, err := c.httpClient.Do(req) //#nosec -- baseURL is operator-configured (cfg.Address); path is validated upstream
	if err != nil {
		return nil, fmt.Errorf("sending gRPC request to gateway: %w", err)
	}
	return resp, nil
}

// ErrEmptyServerError signals a 5xx with no body, such as the gateway's own
// reply when its ext_proc call fails. A proxy's ModifyResponse returns it so
// its ErrorHandler answers with an error body carrying the request id.
var ErrEmptyServerError = errors.New("upstream 5xx with an empty body")

// CheckServerErrorBody returns ErrEmptyServerError for a 5xx response with no
// body, the read error when its body read fails before any byte, and nil
// otherwise. It reads one byte of a 5xx body instead of trusting
// Content-Length, which is -1 for a chunked reply, and puts the byte back.
func CheckServerErrorBody(resp *http.Response) error {
	if resp.StatusCode < http.StatusInternalServerError {
		return nil
	}
	var b [1]byte
	n, err := io.ReadFull(resp.Body, b[:])
	if n == 0 {
		if errors.Is(err, io.EOF) {
			return ErrEmptyServerError
		}
		return err
	}
	resp.Body = struct {
		io.Reader
		io.Closer
	}{io.MultiReader(bytes.NewReader(b[:n]), resp.Body), resp.Body}
	return nil
}

// BaseURL returns the gateway base URL (e.g. "http://inference-gateway:80").
func (c *Client) BaseURL() string {
	return c.baseURL
}

// Transport returns the underlying HTTP transport for reuse by reverse proxies.
func (c *Client) Transport() http.RoundTripper {
	return c.httpClient.Transport
}

// Log-redaction limits, applied when a request/response body is logged at TRACE.
const (
	// maxRedactStringLen is the longest JSON string value kept verbatim; longer
	// values are replaced with a marker so tensor blobs, base64, and URLs do not
	// drown out the structural fields.
	maxRedactStringLen = 50
	// maxRedactRawBodyLen bounds a non-JSON body logged verbatim.
	maxRedactRawBodyLen = 200
	// maxRedactElems caps how many array elements are kept before a count marker.
	maxRedactElems = 10
	// maxRedactDepth caps redactStrings recursion so a deeply nested adversarial
	// body cannot drive it toward the 500-level encoding/json limit on a trace log.
	maxRedactDepth = 32
)

// RedactBody parses JSON and redacts oversized string values (see
// maxRedactStringLen); a body that is not valid JSON is returned verbatim, or
// truncated at maxRedactRawBodyLen. It is exported for the decode reverse-proxy
// path, which bypasses Client.Request and so redacts its own body before logging.
func RedactBody(data []byte) any {
	var v any
	if err := json.Unmarshal(data, &v); err != nil {
		if len(data) > maxRedactRawBodyLen {
			return string(data[:maxRedactRawBodyLen]) + "..."
		}
		return string(data)
	}
	return redactStrings(v)
}

// RedactBodySegments joins segments and redacts the JSON body for TRACE logs.
func RedactBodySegments(segments [][]byte) any {
	return RedactBody(reqcommon.JoinSegments(segments))
}

func redactStrings(v any) any {
	return redactStringsDepth(v, 0)
}

func redactStringsDepth(v any, depth int) any {
	if depth >= maxRedactDepth {
		return "[truncated]"
	}
	switch val := v.(type) {
	case string:
		if len(val) > maxRedactStringLen {
			if strings.HasPrefix(val, "data:") {
				return "[base64]"
			}
			if strings.HasPrefix(val, "http://") || strings.HasPrefix(val, "https://") {
				return "[url]"
			}
			return "..."
		}
		return val
	case map[string]any:
		out := make(map[string]any, len(val))
		for k, item := range val {
			out[k] = redactStringsDepth(item, depth+1)
		}
		return out
	case []any:
		if len(val) > maxRedactElems {
			out := make([]any, maxRedactElems+1)
			for i := 0; i < maxRedactElems; i++ {
				out[i] = redactStringsDepth(val[i], depth+1)
			}
			out[maxRedactElems] = fmt.Sprintf("... +%d more", len(val)-maxRedactElems)
			return out
		}
		out := make([]any, len(val))
		for i, item := range val {
			out[i] = redactStringsDepth(item, depth+1)
		}
		return out
	default:
		return v
	}
}
