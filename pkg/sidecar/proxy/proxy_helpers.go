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
	"crypto/tls"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"path"
	"path/filepath"
	"slices"
	"syscall"
	"time"

	"github.com/go-logr/logr"
	"github.com/google/uuid"
	"go.opentelemetry.io/contrib/instrumentation/net/http/otelhttp"
	"sigs.k8s.io/controller-runtime/pkg/log"

	tlsutil "github.com/llm-d/llm-d-router/internal/tls"
	"github.com/llm-d/llm-d-router/pkg/common"
	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
)

const logBodyBytesKey = "bodyBytes"

// startHTTP starts the HTTP reverse proxy.
func (s *Server) startHTTP(ctx context.Context) error {
	ln := s.HTTPListener
	var err error
	if ln == nil {
		ln, err = net.Listen("tcp", ":"+s.config.Port)
		if err != nil {
			s.logger.Error(err, "Failed to start")
			return err
		}
	}
	s.addr = ln.Addr()
	close(s.readyCh)

	// Wrap handler with OpenTelemetry middleware to extract trace context from incoming requests
	// The attribution handoff wraps it so every route's server span carries EPP's fairness identity.
	handler := tracing.WithAttributionHandoff(otelhttp.NewHandler(s.handler, "llm-d-pd-proxy",
		otelhttp.WithSpanNameFormatter(func(_ string, r *http.Request) string {
			path := ""
			if r.URL != nil {
				path = r.URL.Path
			}
			return r.Method + " " + path
		}),
	))

	server := &http.Server{
		Handler: handler,
		// No ReadTimeout/WriteTimeout for LLM inference - can take hours for large contexts
		IdleTimeout:       300 * time.Second, // 5 minutes for keep-alive connections
		ReadHeaderTimeout: 30 * time.Second,  // Reasonable for headers only
		MaxHeaderBytes:    1 << 20,           // 1 MB for headers is sufficient
	}
	if !s.config.SecureServing {
		protocols := new(http.Protocols)
		protocols.SetHTTP1(true)
		protocols.SetUnencryptedHTTP2(true)
		server.Protocols = protocols
	}

	var cert *tls.Certificate
	if s.config.SecureServing {
		var tempCert tls.Certificate
		if s.config.CertPath != "" {
			certFile := filepath.Join(s.config.CertPath, "tls.crt")
			keyFile := filepath.Join(s.config.CertPath, "tls.key")
			tempCert, err = tls.LoadX509KeyPair(certFile, keyFile)
			if err != nil {
				return fmt.Errorf("load key pair from cert %q and key %q: %w", certFile, keyFile, err)
			}
		} else {
			tempCert, err = tlsutil.CreateSelfSignedTLSCertificate(s.logger)
			if err != nil {
				return fmt.Errorf("create self-signed certificate: %w", err)
			}
		}
		cert = &tempCert
	}

	if cert != nil {
		getCertificate := func(info *tls.ClientHelloInfo) (*tls.Certificate, error) {
			return cert, nil
		}
		if s.config.CertPath != "" {
			reloader, err := common.NewCertReloader(ctx, s.config.CertPath, cert)
			if err != nil {
				return fmt.Errorf("start certificate reloader: %w", err)
			}
			getCertificate = func(info *tls.ClientHelloInfo) (*tls.Certificate, error) {
				return reloader.Get(), nil
			}
		}

		// MinVersion is a literal so gosec/CodeQL can resolve it statically;
		// Options.Complete already rejects a configured version below TLS 1.2.
		// An empty suite list leaves CipherSuites nil, which selects the
		// crypto/tls default, matching the coordinator and EPP.
		minVersion := uint16(tls.VersionTLS12)
		if s.config.TLSMinVersion > tls.VersionTLS12 {
			minVersion = s.config.TLSMinVersion
		}
		server.TLSConfig = &tls.Config{
			MinVersion:     minVersion,
			CipherSuites:   s.config.TLSCipherSuites,
			GetCertificate: getCertificate,
		}
	}
	s.logger.Info("server TLS", "tls", s.config.SecureServing, "cert_path", s.config.CertPath)

	// Serve returns as soon as Shutdown starts, so startHTTP waits on
	// shutdownDone to keep the process alive while in-flight requests finish.
	shutdownDone := make(chan struct{})
	go func() {
		defer close(shutdownDone)
		<-ctx.Done()
		s.logger.Info("shutting down")

		ctx, cancelFn := context.WithTimeout(context.WithoutCancel(ctx), 60*time.Second)
		defer cancelFn()
		if err := server.Shutdown(ctx); err != nil {
			s.logger.Error(err, "failed to gracefully shutdown")
		}
	}()

	s.logger.Info("starting", "addr", s.addr.String())
	if cert != nil {
		if err := server.ServeTLS(ln, "", ""); err != nil && err != http.ErrServerClosed {
			s.logger.Error(err, "failed to start")
			return err
		}
	} else {
		if err := server.Serve(ln); err != nil && err != http.ErrServerClosed {
			s.logger.Error(err, "failed to start")
			return err
		}
	}

	<-shutdownDone
	return nil
}

// Passthrough decoder handler
func (s *Server) createDecoderProxyHandler(decoderURL *url.URL, decoderInsecureSkipVerify bool) *httputil.ReverseProxy {
	decoderProxy := httputil.NewSingleHostReverseProxy(decoderURL)
	decoderProxy.Transport = headerTimeoutTransport{next: s.newProxyTransport(decoderURL.Scheme, decoderInsecureSkipVerify)}
	decoderProxy.ErrorHandler = func(res http.ResponseWriter, r *http.Request, err error) {

		// Log errors from the decoder proxy
		logger, ctxErr := logr.FromContext(r.Context())
		if ctxErr != nil {
			// Requests on the catch-all route skip the handler that seeds one.
			logger = s.logger
		}
		var writeError error
		var prefillErr *prefillFailedError
		switch {
		case errors.As(context.Cause(r.Context()), &prefillErr):
			logger.Info("concurrent-dispatch prefill failed; returning prefill error",
				"status", prefillErr.response.statusCode, logBodyBytesKey, prefillErr.response.buffer.Len())
			if isVLLMGRPCRequest(r) {
				s.relayVLLMPrefillFailure(res, r, prefillErr.response, vllmPrefillOutcome{relayError: true})
				break
			}
			// A key with http.TrailerPrefix is sent as a trailer whether it is
			// set before or after WriteHeader, so a buffered gRPC status relays
			// as the HTTP/2 trailer the backend sent.
			maps.Copy(res.Header(), prefillErr.response.headers)
			res.WriteHeader(prefillErr.response.statusCode)
			_, writeError = res.Write(prefillErr.response.bodyBytes())

		case errors.Is(err, errDecodeHeaderTimeout):
			// Marked before the 504 is written, so that the EPP charges it to
			// this decode endpoint.
			markStageFailed(r.Context(), routing.StageDecode)
			logger.Error(err, "decoder sent no response headers in time",
				"decoderURL", decoderURL.String())
			writeError = sendError(res, r, http.StatusGatewayTimeout, err.Error())

		case errors.Is(err, syscall.ECONNREFUSED):
			// The engine name matches the configured connector's engine.
			engine := "vLLM"
			if s.config.KVConnector == constants.KVConnectorSGLang {
				engine = "SGLang"
			}
			logger.Error(err, "failed to connect to "+engine+" decoder",
				"decoderURL", s.config.DecoderURL.String())
			// 502, because the EPP reads a 503 from this pod as the engine's own.
			writeError = sendError(res, r, http.StatusBadGateway,
				"The decode node is not ready. Please check that the "+engine+" service is running and the port configuration is correct.")

		default:
			logger.Error(err, "http: proxy error",
				"decoderURL", s.config.DecoderURL.String())
			writeError = errorBadGateway(res, r)
		}
		if writeError != nil {
			logger.Error(writeError, "failed to send error response to client")
		}
	}
	return decoderProxy
}

// decodeHeaderTimeoutFor returns how long the decoder has to send the response
// headers of the decode request that follows the completed prefill of r, or 0
// when they are not bounded. A streaming OpenAI-compatible server sends its
// headers when it accepts a request, before its engine produces a token, so
// headers that do not arrive mean a hung decoder. A non-streaming server sends
// them only after generation, a gRPC server can hold them until its first
// message, and chunked decode sends each chunk without streaming.
func (s *Server) decodeHeaderTimeoutFor(r *http.Request, streaming bool) time.Duration {
	if !streaming || isGRPCRequest(r) || s.config.DecodeChunkSize > 0 {
		return 0
	}
	return s.config.DecodeHeaderTimeout
}

// decodeHeaderTimeoutKey is the context key of a decode request's header
// timeout.
type decodeHeaderTimeoutKey struct{}

// withDecodeHeaderTimeout returns ctx carrying d, the time the decoder has to
// send the response headers of a request made with ctx. ctx is returned
// unchanged when d is not positive.
func withDecodeHeaderTimeout(ctx context.Context, d time.Duration) context.Context {
	if d <= 0 {
		return ctx
	}
	return context.WithValue(ctx, decodeHeaderTimeoutKey{}, d)
}

// headerTimeoutTransport cancels a request whose context carries a decode
// header timeout when its response headers do not arrive in time. The timer
// stops at the headers, so the body that follows is not bounded.
type headerTimeoutTransport struct {
	next http.RoundTripper
}

func (t headerTimeoutTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	d, ok := req.Context().Value(decodeHeaderTimeoutKey{}).(time.Duration)
	if !ok {
		return t.next.RoundTrip(req)
	}
	ctx, cancel := context.WithCancelCause(req.Context())
	timer := time.AfterFunc(d, func() { cancel(errDecodeHeaderTimeout) })
	resp, err := t.next.RoundTrip(req.WithContext(ctx))
	if !timer.Stop() {
		// The timer fired before the headers arrived.
		if err == nil {
			_ = resp.Body.Close()
		}
		// A caller that went away as the timer fired is not a decode timeout.
		// The transport returns the cause of ctx, errDecodeHeaderTimeout once
		// the timer fired, so the caller's error is returned instead of err.
		if parentErr := req.Context().Err(); parentErr != nil {
			return nil, parentErr
		}
		return nil, fmt.Errorf("%w after %v", errDecodeHeaderTimeout, d)
	}
	if err != nil {
		cancel(nil)
		return nil, err
	}
	resp.Body = &cancelOnClose{ReadCloser: resp.Body, cancel: cancel}
	return resp, nil
}

// cancelOnClose releases the context of a response when its body is closed.
type cancelOnClose struct {
	io.ReadCloser
	cancel context.CancelCauseFunc
}

func (b *cancelOnClose) Close() error {
	err := b.ReadCloser.Close()
	b.cancel(nil)
	return err
}

func bodyAsJSON(r *http.Request) ([]byte, map[string]any, error) {
	defer r.Body.Close()
	raw, err := io.ReadAll(r.Body)
	if err != nil {
		return nil, nil, fmt.Errorf("failed to read request body: %w", err)
	}
	parsed, err := decodeRequestBody(raw)
	if err != nil {
		return nil, nil, fmt.Errorf("%w: %w", errInvalidJSON, err)
	}
	return raw, parsed, nil
}

// inspectedRequestFields lists the top-level request fields the sidecar reads
// as Go values; see reqcommon.DecodeRequestBody for why every other field stays
// raw.
var inspectedRequestFields = map[string]struct{}{
	// kv_transfer_params is deliberately NOT decoded as Go values: the only
	// reader, clientPromptTokenIDs, handles the raw json.RawMessage form, and
	// decoding it would materialize a long prompt_token_ids array (one boxed
	// value per token) only to serialize it right back.
	reqcommon.FieldECTransferParams:     {},
	reqcommon.FieldMaxTokens:            {},
	reqcommon.FieldMaxCompletionTokens:  {},
	reqcommon.FieldMaxOutputTokens:      {},
	reqcommon.FieldMinTokens:            {},
	reqcommon.FieldSamplingParams:       {},
	reqcommon.FieldStream:               {},
	reqcommon.FieldStreamOptions:        {},
	reqcommon.FieldEcho:                 {},
	reqcommon.FieldN:                    {},
	reqcommon.FieldCacheHitThreshold:    {},
	reqcommon.FieldContinueFinalMessage: {},
	reqcommon.FieldAddGenerationPrompt:  {},
}

// requestMessages returns the request's messages, decoding the array on first
// use and keeping each element as raw bytes so that re-marshaling the request
// preserves the key order inside every message. An absent field yields a nil
// slice and no error.
func requestMessages(req map[string]any) ([]json.RawMessage, error) {
	switch v := req[reqcommon.FieldMessages].(type) {
	case nil:
		return nil, nil
	case []json.RawMessage:
		return v, nil
	case json.RawMessage:
		var messages []json.RawMessage
		if err := json.Unmarshal(v, &messages); err != nil {
			return nil, err
		}
		return messages, nil
	default:
		return nil, fmt.Errorf("messages is %T, want a JSON array", v)
	}
}

// decodeRequestBody parses a JSON object body, applying inspectedRequestFields.
func decodeRequestBody(raw []byte) (map[string]any, error) {
	return reqcommon.DecodeRequestBody(raw, inspectedRequestFields)
}

func (s *Server) readJSONBody(r *http.Request, w http.ResponseWriter) ([]byte, map[string]any, bool) {
	logger := log.FromContext(r.Context())
	raw, parsed, err := bodyAsJSON(r)
	if err != nil {
		logger.V(logging.DEBUG).Info("invalid request body", "error", jsonErrorForLog(err))
		if writeErr := errorJSONInvalid(w, r, err); writeErr != nil {
			logger.Error(writeErr, "failed to send error response to client")
		}
		return nil, nil, false
	}
	if _, err := reqcommon.StreamRequested(parsed); err != nil {
		logger.V(logging.DEBUG).Info("invalid request body", "error", err)
		if writeErr := errorJSONInvalid(w, r, err); writeErr != nil {
			logger.Error(writeErr, "failed to send error response to client")
		}
		return nil, nil, false
	}
	// createRoutes registers exact POST routes with and without a trailing slash
	// for each inference path and derives apiType from DetectAPIType. The decoder
	// catch-all handles extra segments and unrelated paths without reading their
	// bodies, so those requests bypass this guard.
	if reqcommon.DetectAPIType(r.URL.Path) == reqcommon.APITypeResponses {
		if err := reqcommon.RejectStatefulResponsesFields(parsed); err != nil {
			logger.Info("rejecting unsupported responses field", "error", err, "path", r.URL.Path)
			if writeErr := errorJSONInvalid(w, r, err); writeErr != nil {
				logger.Error(writeErr, "failed to send error response to client")
			}
			return nil, nil, false
		}
	}
	return raw, parsed, true
}

// sglangBootstrapFields are the top-level fields from which an SGLang decode
// server reads the prefill pod and room to pull KV blocks from.
var sglangBootstrapFields = []string{reqcommon.FieldBootstrapHost, reqcommon.FieldBootstrapPort, reqcommon.FieldBootstrapRoom}

// deleteCallerPDFlags removes a caller's do_remote_prefill and do_remote_decode
// from kv_transfer_params and from sampling_params.extra_args.kv_transfer_params,
// which vLLM's generate route reads, and a caller's sglangBootstrapFields, and
// reports whether any was present. The P/D connectors set these fields
// themselves. A caller's do_remote_prefill on a decoder-only request makes
// vLLM's NIXL scheduler assert, and a caller's bootstrap_host and
// bootstrap_port make an SGLang decode server connect to that address.
func deleteCallerPDFlags(body map[string]any) bool {
	removed := false
	for _, field := range sglangBootstrapFields {
		if _, ok := body[field]; ok {
			delete(body, field)
			removed = true
		}
	}
	if params, ok := body[reqcommon.FieldKVTransferParams].(json.RawMessage); ok {
		if cleaned, stripped := stripPDFlags(params); stripped {
			removed = true
			if cleaned == nil {
				delete(body, reqcommon.FieldKVTransferParams)
			} else {
				body[reqcommon.FieldKVTransferParams] = cleaned
			}
		}
	}
	return deleteExtraArgsPDFlags(body) || removed
}

func deleteExtraArgsPDFlags(body map[string]any) bool {
	switch samplingParams := body[reqcommon.FieldSamplingParams].(type) {
	case map[string]any:
		extraArgs, _ := samplingParams[reqcommon.FieldExtraArgs].(map[string]any)
		params, _ := extraArgs[reqcommon.FieldKVTransferParams].(map[string]any)
		return deletePDFlags(params)
	case json.RawMessage:
		var samplingFields, extraArgs map[string]json.RawMessage
		if json.Unmarshal(samplingParams, &samplingFields) != nil ||
			json.Unmarshal(samplingFields[reqcommon.FieldExtraArgs], &extraArgs) != nil {
			return false
		}
		cleaned, stripped := stripPDFlags(extraArgs[reqcommon.FieldKVTransferParams])
		if !stripped {
			return false
		}
		if cleaned == nil {
			delete(extraArgs, reqcommon.FieldKVTransferParams)
		} else {
			extraArgs[reqcommon.FieldKVTransferParams] = cleaned
		}
		rawExtraArgs, err := json.Marshal(extraArgs)
		if err != nil {
			return false
		}
		samplingFields[reqcommon.FieldExtraArgs] = rawExtraArgs
		rawSampling, err := json.Marshal(samplingFields)
		if err != nil {
			return false
		}
		body[reqcommon.FieldSamplingParams] = json.RawMessage(rawSampling)
		return true
	}
	return false
}

// deletePDFlags removes do_remote_prefill and do_remote_decode from params and
// reports whether either was present.
func deletePDFlags[V any](params map[string]V) bool {
	_, hasPrefill := params[reqcommon.FieldDoRemotePrefill]
	_, hasDecode := params[reqcommon.FieldDoRemoteDecode]
	delete(params, reqcommon.FieldDoRemotePrefill)
	delete(params, reqcommon.FieldDoRemoteDecode)
	return hasPrefill || hasDecode
}

// stripPDFlags returns params without do_remote_prefill and do_remote_decode,
// or nil when no other key is left, and whether either flag was present. Params
// that cannot name a flag, such as one holding only prompt_token_ids, are not decoded.
func stripPDFlags(params json.RawMessage) (json.RawMessage, bool) {
	if !bytes.Contains(params, []byte(reqcommon.FieldDoRemotePrefill)) &&
		!bytes.Contains(params, []byte(reqcommon.FieldDoRemoteDecode)) && !escapesKeyChar(params) {
		return params, false
	}
	var fields map[string]json.RawMessage
	if json.Unmarshal(params, &fields) != nil {
		return params, false
	}
	if !deletePDFlags(fields) {
		return params, false
	}
	if len(fields) == 0 {
		return nil, true
	}
	cleaned, err := json.Marshal(fields)
	if err != nil {
		return params, false
	}
	return cleaned, true
}

// decoderOnlyRequest returns r with deleteCallerPDFlags applied,
// re-encoding the body only when it changed. Responses bodies go through
// readJSONBody's guards. Any other body that can name kv_transfer_params or a
// bootstrap field and does not decode is refused, since the engine's parser
// accepts bodies Go rejects.
func (s *Server) decoderOnlyRequest(w http.ResponseWriter, r *http.Request, p2p p2pRouting, apiType reqcommon.APIType) (*http.Request, bool) {
	body := p2p.body
	if body == nil {
		switch {
		case apiType == reqcommon.APITypeResponses:
			raw, parsed, ok := s.readJSONBody(r, w)
			if !ok {
				return r, false
			}
			r, body = cloneRequestWithBody(r.Context(), r, raw), parsed
		case r.Body == nil:
			return r, true
		default:
			raw, err := readBody(r)
			_ = r.Body.Close()
			if err != nil {
				if writeErr := errorJSONInvalid(w, r, fmt.Errorf("failed to read request body: %w", err)); writeErr != nil {
					log.FromContext(r.Context()).Error(writeErr, "failed to send error response to client")
				}
				return r, false
			}
			r = cloneRequestWithBody(r.Context(), r, raw)
			// A key spelled with \u escapes, or a UTF-16 or UTF-32 body, which
			// always holds a NUL byte, has no literal key to find.
			if !bytes.Contains(raw, []byte(reqcommon.FieldKVTransferParams)) &&
				!slices.ContainsFunc(sglangBootstrapFields, func(field string) bool { return bytes.Contains(raw, []byte(field)) }) &&
				!escapesKeyChar(raw) && !bytes.Contains(raw, []byte{0}) {
				return r, true
			}
			// No inspected fields, so a number Go cannot hold does not hide the flags.
			if body, err = reqcommon.DecodeRequestBody(raw, nil); err != nil {
				if writeErr := errorJSONInvalid(w, r, fmt.Errorf("%w: %w", errInvalidJSON, err)); writeErr != nil {
					log.FromContext(r.Context()).Error(writeErr, "failed to send error response to client")
				}
				return r, false
			}
		}
	}
	if !deleteCallerPDFlags(body) {
		return r, true
	}
	raw, err := json.Marshal(body)
	if err != nil {
		if writeErr := errorJSONInvalid(w, r, err); writeErr != nil {
			log.FromContext(r.Context()).Error(writeErr, "failed to send error response to client")
		}
		return r, false
	}
	return cloneRequestWithBody(r.Context(), r, raw), true
}

// escapesKeyChar reports whether raw holds a \u escape of '_' or a lower-case
// letter, U+005F or U+0061 to U+007A, which spell kv_transfer_params, both
// P/D flags, and the bootstrap fields.
func escapesKeyChar(raw []byte) bool {
	for {
		i := bytes.Index(raw, []byte(`\u00`))
		if i < 0 || i+4 >= len(raw) {
			return false
		}
		if c := raw[i+4]; c == '5' || c == '6' || c == '7' {
			return true
		}
		raw = raw[i+4:]
	}
}

// readBody reads r.Body into one buffer sized from r.ContentLength. The cap
// bounds what a client reserves by sending the header and withholding the body.
func readBody(r *http.Request) ([]byte, error) {
	const maxPresize = 4 << 20
	if r.ContentLength <= 0 || r.ContentLength > maxPresize {
		return io.ReadAll(r.Body)
	}
	buf := bytes.NewBuffer(make([]byte, 0, r.ContentLength+bytes.MinRead))
	_, err := buf.ReadFrom(r.Body)
	return buf.Bytes(), err
}

func cloneRequestWithBody(ctx context.Context, r *http.Request, body []byte) *http.Request {
	cloned := r.Clone(ctx)
	setRequestBody(cloned, body)
	return cloned
}

// setRequestBody installs body on r, replacing the Body and GetBody that
// r.Clone copies from the original request.
func setRequestBody(r *http.Request, body []byte) {
	r.Body = io.NopCloser(bytes.NewReader(body))
	// Lets the HTTP/2 transport replay the body after a GOAWAY or REFUSED_STREAM.
	r.GetBody = func() (io.ReadCloser, error) { return io.NopCloser(bytes.NewReader(body)), nil }
	r.ContentLength = int64(len(body))
}

func newUUID() string {
	return uuid.New().String()
}

// requestIDFor returns the valid inbound x-request-id of r, so the sidecar and
// the engines share the gateway's ID, or a new UUID.
func requestIDFor(r *http.Request) (string, error) {
	if id := r.Header.Get(reqcommon.RequestIDHeaderKey); reqcommon.ValidRequestID(id) {
		return id, nil
	}
	reqUUID, err := uuid.NewUUID()
	if err != nil {
		return "", err
	}
	return reqUUID.String(), nil
}

// isHTTPError returns true if the status code indicates an error (not in the 2xx range).
func isHTTPError(statusCode int) bool {
	return statusCode < http.StatusOK || statusCode >= http.StatusMultipleChoices
}

// isRetryableStatus returns true for transient 5xx errors where retrying
// the same host is likely to succeed (e.g. TCP connection reset, overloaded
// accept queue). Non-transient errors like 500/501 indicate bugs or
// unsupported operations and should fail fast.
func isRetryableStatus(statusCode int) bool {
	return statusCode == http.StatusBadGateway ||
		statusCode == http.StatusServiceUnavailable ||
		statusCode == http.StatusGatewayTimeout
}

// WriteAll writes b to w, discarding the error. The caller has already sent
// headers and status, so there is no recovery action for a write failure.
func WriteAll(w io.Writer, b []byte) {
	_, _ = w.Write(b)
}

// redirectEncodedInferencePath answers a POST whose percent-encoded path
// decodes to an inference API path with a 307 to the decoded path. EPP picks its
// request parser from the encoded path and ServeMux matches it segment by
// segment, so the two can classify such a request differently. The redirect
// brings the client back through EPP with the clean path, as ServeMux does for
// repeated slashes and dot segments. Only POST is served on these paths, so
// other methods pass through. httpPaths and grpcPaths list the paths the
// sidecar serves as inference routes; a path it forwards to the decoder
// catch-all is not redirected.
func redirectEncodedInferencePath(next http.Handler, httpPaths, grpcPaths []string) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost && r.URL.RawPath != "" {
			if c := path.Clean(r.URL.Path); slices.Contains(httpPaths, c) || slices.Contains(grpcPaths, c) {
				target := url.URL{Path: c, RawQuery: r.URL.RawQuery}
				http.Redirect(w, r, target.String(), http.StatusTemporaryRedirect)
				return
			}
		}
		next.ServeHTTP(w, r)
	})
}
