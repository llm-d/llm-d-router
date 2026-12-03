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

package tokenizer

import (
	"bytes"
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/llm-d/llm-d-router/pkg/common/observability/toolcalling"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/tokenization"
	tokenizerTypes "github.com/llm-d/llm-d-router/pkg/kvcache/tokenization/types"

	"go.opentelemetry.io/contrib/instrumentation/net/http/otelhttp"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"
	"golang.org/x/time/rate"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
)

const (
	defaultHTTPRenderURL       = "http://localhost:8000"
	defaultHTTPRenderTimeout   = 5 * time.Second
	defaultHTTPRenderMMTimeout = 30 * time.Second

	completionsRenderPath  = "/v1/completions/render"
	chatRenderPath         = "/v1/chat/completions/render"
	messagesRenderPath     = "/v1/messages/render"
	responsesRenderPath    = "/v1/responses/render"
	componentTokenizerHTTP = "tokenizer_http" //#nosec G101 – metric component label, not a credential

	// Bound draining while allowing connection reuse for small error responses.
	maxErrorResponseDrainBytes = 1024

	// vllmAPIKeyEnvVar names the environment variable holding the render
	// endpoint's API key, sent by the warmup probe as a Bearer token. Request
	// paths forward the inbound client's Authorization header instead.
	vllmAPIKeyEnvVar = "VLLM_API_KEY" //#nosec G101 -- environment variable name, not a credential value
)

// authHeaderCtxKey carries the inbound request's Authorization header from
// Plugin.Produce to the render call without widening tokenInputProducer.produce.
type authHeaderCtxKey struct{}

type renderToolAttributesCtxKey struct{}

type renderToolBaselineCtxKey struct{}

type renderToolBaseline struct {
	source     toolcalling.RequestSnapshot
	comparison toolcalling.RequestSnapshot
}

type renderTraceTransport struct {
	base http.RoundTripper
}

func (t *renderTraceTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	// otelhttp starts the client span before calling the underlying transport.
	if span := trace.SpanFromContext(req.Context()); span.IsRecording() {
		attrs, _ := req.Context().Value(renderToolAttributesCtxKey{}).([]attribute.KeyValue)
		span.SetAttributes(attrs...)
	}
	return t.base.RoundTrip(req)
}

// withAuthHeader returns ctx carrying the Authorization header value verbatim.
func withAuthHeader(ctx context.Context, value string) context.Context {
	return context.WithValue(ctx, authHeaderCtxKey{}, value)
}

// authHeaderFromContext returns the Authorization header value on ctx, or "".
func authHeaderFromContext(ctx context.Context) string {
	value, _ := ctx.Value(authHeaderCtxKey{}).(string)
	return value
}

// vllmWarmupAuthHeader returns the Authorization header value for the warmup
// probe, from VLLM_API_KEY; empty when the variable is unset.
func vllmWarmupAuthHeader() string {
	if key := os.Getenv(vllmAPIKeyEnvVar); key != "" {
		return "Bearer " + key
	}
	return ""
}

// renderStatusError is a non-2xx response from the render endpoint.
type renderStatusError struct {
	StatusCode int
}

func (e *renderStatusError) Error() string {
	return fmt.Sprintf("vLLM render returned status %d", e.StatusCode)
}

// errRenderDecode marks a 2xx render response whose body could not be decoded.
var errRenderDecode = errors.New("unmarshal response")

// Payload errors can contain request or response values. Keep the cause for classification
// without including it in errors printed by logs or traces.
type renderPayloadError struct {
	summary error
	cause   error
}

func (e *renderPayloadError) Error() string { return e.summary.Error() }

func (e *renderPayloadError) Unwrap() []error {
	return []error{e.summary, e.cause}
}

// isRenderAuthError reports whether err carries a 401 or 403 render response.
func isRenderAuthError(err error) bool {
	var se *renderStatusError
	return errors.As(err, &se) && (se.StatusCode == http.StatusUnauthorized || se.StatusCode == http.StatusForbidden)
}

// vllmConfig configures the vLLM /render backend. Future protocol fields
// (e.g., grpc) can be added under the same vllm block.
type vllmConfig struct {
	// MessagesRenderMode selects "auto" (default), "native" or "legacy" Messages rendering.
	// The "legacy" value is deprecated.
	MessagesRenderMode string `json:"messagesRenderMode,omitempty"`
	// ResponsesRenderMode selects "auto" (default), "native" or "legacy" Responses rendering.
	// The "legacy" value is deprecated.
	ResponsesRenderMode string `json:"responsesRenderMode,omitempty"`
	// URL is the base URL of the vLLM render endpoint (no trailing slash).
	// Can be a loopback sidecar or a dedicated Service.
	// Defaults to http://localhost:8000.
	URL string `json:"url,omitempty"`
	// PrefillOnly reserves one output token on the render copy, without changing inference.
	PrefillOnly bool `json:"prefillOnly,omitempty"`
	// OmitMMKwargs asks vLLM to leave processed multimodal tensors out of render responses.
	OmitMMKwargs bool `json:"omitMMKwargs,omitempty"`
	// EndpointDiscovery sends render requests directly to endpoints published
	// by the configured data-layer discovery provider. Mutually exclusive with URL.
	EndpointDiscovery *endpointDiscoveryConfig `json:"endpointDiscovery,omitempty"`
	// Timeout is the per-request timeout for completions
	// (Go duration string, e.g. "5s"). Defaults to 5s.
	Timeout string `json:"timeout,omitempty"`
	// MMTimeout allows image download/processing for Chat and Messages requests.
	// These endpoints use max(Timeout, MMTimeout) without inspecting content.
	// Defaults to 30s.
	MMTimeout string `json:"mmTimeout,omitempty"`
	// CACertPath is a PEM CA bundle used to verify the render endpoint's
	// server certificate when the URL scheme is https. When empty, the
	// system CA pool is used.
	CACertPath string `json:"caCertPath,omitempty"`
	// ClientCertPath and ClientKeyPath present a client certificate for
	// mTLS with the render endpoint. Both must be set together.
	ClientCertPath string `json:"clientCertPath,omitempty"`
	ClientKeyPath  string `json:"clientKeyPath,omitempty"`
	// InsecureSkipVerify disables verification of the render endpoint's
	// server certificate. Use for self-signed certificates in development
	// or when the cluster manages its own PKI.
	InsecureSkipVerify bool `json:"insecureSkipVerify,omitempty"`
	// CircuitBreaker skips rendering after consecutive render timeouts, so
	// requests route without tokens instead of waiting for the render budget.
	// Unset disables it.
	CircuitBreaker *circuitBreakerConfig `json:"circuitBreaker,omitempty"`
	// ConcurrencyLimit caps in-flight render calls per render path with a
	// limit that adapts to render latency, so calls over it route without
	// tokens instead of queueing at the renderer. Unset disables it.
	ConcurrencyLimit *concurrencyLimitConfig `json:"concurrencyLimit,omitempty"`
}

// vllmHTTPRenderer implements the tokenizer interface by calling vLLM's
// native render endpoints.
type vllmHTTPRenderer struct {
	client         *http.Client
	endpointPicker renderEndpointPicker
	timeout        time.Duration
	mmTimeout      time.Duration
	attemptTimeout time.Duration
	prefillOnly    bool
	omitMMKwargs   bool
	// pluginName is the plugin_name label on the render metrics.
	pluginName string
	failureLog rate.Sometimes
	// failuresSinceLog counts failures since the last failure log line,
	// including the one being logged.
	failuresSinceLog atomic.Int64
	// breakers holds one circuit breaker per render path and is nil unless
	// circuitBreaker is configured.
	breakers map[string]*renderCircuitBreaker
	// limiters holds one concurrency limiter per render path and is nil
	// unless concurrencyLimit is configured.
	limiters map[string]*renderConcurrencyLimiter
}

func newVLLMHTTPRenderer(cfg *vllmConfig) (*vllmHTTPRenderer, error) {
	if cfg.URL != "" && cfg.EndpointDiscovery != nil {
		return nil, errors.New("only one of 'url' or 'endpointDiscovery' may be set")
	}

	var endpointPicker renderEndpointPicker
	var attemptTimeout time.Duration
	if cfg.EndpointDiscovery != nil {
		if cfg.hasTLS() {
			return nil, errors.New("endpointDiscovery uses HTTP and cannot be combined with TLS settings; use 'url' for HTTPS")
		}
		discovered, err := newDiscoveredEndpointPicker(cfg.EndpointDiscovery)
		if err != nil {
			return nil, err
		}
		endpointPicker = discovered
		if value := cfg.EndpointDiscovery.AttemptTimeout; value != "" {
			attemptTimeout, err = time.ParseDuration(value)
			if err != nil || attemptTimeout <= 0 {
				return nil, fmt.Errorf("invalid 'endpointDiscovery.attemptTimeout' %q: must be a positive duration", value)
			}
		}
	} else {
		url := strings.TrimRight(cfg.URL, "/")
		if url == "" {
			url = defaultHTTPRenderURL
		}
		endpointPicker = fixedEndpointPicker(url)
	}
	timeout, err := parseHTTPDuration(cfg.Timeout, defaultHTTPRenderTimeout)
	if err != nil {
		return nil, fmt.Errorf("invalid 'timeout': %w", err)
	}
	mmTimeout, err := parseHTTPDuration(cfg.MMTimeout, defaultHTTPRenderMMTimeout)
	if err != nil {
		return nil, fmt.Errorf("invalid 'mmTimeout': %w", err)
	}
	transport, err := newRenderTransport(cfg)
	if err != nil {
		return nil, err
	}
	var breakers map[string]*renderCircuitBreaker
	if cfg.CircuitBreaker != nil {
		if breakers, err = newRenderCircuitBreakers(cfg.CircuitBreaker); err != nil {
			return nil, err
		}
	}
	var limiters map[string]*renderConcurrencyLimiter
	if cfg.ConcurrencyLimit != nil {
		conversation := max(timeout, mmTimeout)
		budgets := map[string]time.Duration{
			completionsRenderPath: timeout,
			chatRenderPath:        conversation,
			messagesRenderPath:    conversation,
			responsesRenderPath:   conversation,
		}
		if limiters, err = newRenderConcurrencyLimiters(cfg.ConcurrencyLimit, budgets); err != nil {
			return nil, err
		}
	}
	return &vllmHTTPRenderer{
		client: &http.Client{Transport: otelhttp.NewTransport(&renderTraceTransport{base: transport}, otelhttp.WithSpanNameFormatter(
			// Name the outbound span after the render route instead of the
			// transport's default "HTTP POST" so traces identify render calls.
			func(_ string, r *http.Request) string { return "tokenize_render " + r.URL.Path },
		), otelhttp.WithFilter(func(r *http.Request) bool {
			return r.Context().Value(unobservedRenderCtxKey{}) == nil
		}))},
		endpointPicker: endpointPicker,
		timeout:        timeout,
		mmTimeout:      mmTimeout,
		attemptTimeout: attemptTimeout,
		prefillOnly:    cfg.PrefillOnly,
		omitMMKwargs:   cfg.OmitMMKwargs,
		failureLog:     rate.Sometimes{Interval: renderFailureLogInterval},
		breakers:       breakers,
		limiters:       limiters,
	}, nil
}

// newRenderTransport returns an http.Transport tuned for the render endpoint:
// HTTP/2 is disabled (vLLM doesn't support it) and the idle-connection pool
// is sized for the in-pod sidecar case while still being reasonable for a
// dedicated render Service. When the config carries TLS fields (caCertPath,
// clientCertPath/clientKeyPath, insecureSkipVerify), the transport is
// configured for https.
func newRenderTransport(cfg *vllmConfig) (*http.Transport, error) {
	t := http.DefaultTransport.(*http.Transport).Clone()
	t.MaxIdleConns = 0
	t.MaxIdleConnsPerHost = 16
	t.IdleConnTimeout = 90 * time.Second
	// Disable HTTP/2: vLLM doesn't support it. ForceAttemptHTTP2 alone is
	// not enough — clearing TLSNextProto prevents ALPN-negotiated h2 too.
	t.ForceAttemptHTTP2 = false
	t.TLSNextProto = map[string]func(string, *tls.Conn) http.RoundTripper{}

	if cfg.hasTLS() {
		tlsCfg, err := renderTLSConfig(cfg)
		if err != nil {
			return nil, err
		}
		t.TLSClientConfig = tlsCfg
	}
	return t, nil
}

func (c *vllmConfig) hasTLS() bool {
	return c.InsecureSkipVerify || c.CACertPath != "" || c.ClientCertPath != "" || c.ClientKeyPath != ""
}

func renderTLSConfig(cfg *vllmConfig) (*tls.Config, error) {
	tc := &tls.Config{InsecureSkipVerify: cfg.InsecureSkipVerify} //#nosec

	if !cfg.InsecureSkipVerify && cfg.CACertPath != "" {
		pem, err := os.ReadFile(cfg.CACertPath)
		if err != nil {
			return nil, fmt.Errorf("reading render CA cert %s: %w", cfg.CACertPath, err)
		}
		pool := x509.NewCertPool()
		if !pool.AppendCertsFromPEM(pem) {
			return nil, fmt.Errorf("no valid CA certs in %s", cfg.CACertPath)
		}
		tc.RootCAs = pool
	}

	if cfg.ClientCertPath != "" || cfg.ClientKeyPath != "" {
		cert, err := tls.LoadX509KeyPair(cfg.ClientCertPath, cfg.ClientKeyPath)
		if err != nil {
			return nil, fmt.Errorf("loading render client cert: %w", err)
		}
		tc.Certificates = []tls.Certificate{cert}
	}
	return tc, nil
}

func parseHTTPDuration(s string, def time.Duration) (time.Duration, error) {
	if s == "" {
		return def, nil
	}
	return time.ParseDuration(s)
}

// Render forwards a completions request, including token arrays, to vLLM.
func (r *vllmHTTPRenderer) Render(ctx context.Context, payload fwkrequest.RequestPayload) ([][]uint32, [][]tokenizerTypes.Offset, error) {
	var resp []renderResponse
	if err := r.postJSON(ctx, completionsRenderPath, payload, r.timeout, &resp); err != nil {
		return nil, nil, err
	}
	if len(resp) == 0 {
		return nil, nil, errors.New("vLLM render returned empty response")
	}
	allTokenIDs := make([][]uint32, len(resp))
	for i, r := range resp {
		allTokenIDs[i] = r.TokenIDs
	}
	return allTokenIDs, nil, nil
}

func (r *vllmHTTPRenderer) RenderChat(ctx context.Context, payload fwkrequest.RequestPayload) ([]uint32, *tokenization.MultiModalFeatures, error) {
	return r.renderConversation(ctx, chatRenderPath, payload)
}

// RenderMessages leaves Anthropic conversion to vLLM.
func (r *vllmHTTPRenderer) RenderMessages(ctx context.Context, payload fwkrequest.RequestPayload) ([]uint32, *tokenization.MultiModalFeatures, error) {
	return r.renderConversation(ctx, messagesRenderPath, payload)
}

// RenderResponses leaves Responses rendering to vLLM.
func (r *vllmHTTPRenderer) RenderResponses(ctx context.Context, payload fwkrequest.RequestPayload) ([]uint32, *tokenization.MultiModalFeatures, error) {
	return r.renderConversation(ctx, responsesRenderPath, payload)
}

func (r *vllmHTTPRenderer) renderConversation(ctx context.Context, path string, payload fwkrequest.RequestPayload) ([]uint32, *tokenization.MultiModalFeatures, error) {
	var resp renderResponse
	if err := r.postJSON(ctx, path, payload, r.produceTimeout(), &resp); err != nil {
		return nil, nil, err
	}
	return resp.TokenIDs, toKVCacheMM(resp.Features), nil
}

// produceTimeout permits multimodal rendering without inspecting content.
func (r *vllmHTTPRenderer) produceTimeout() time.Duration {
	return max(r.timeout, r.mmTimeout)
}

// renderResponse is the subset of vLLM's GenerateRequest we consume.
type renderResponse struct {
	TokenIDs []uint32          `json:"token_ids"`
	Features *renderMMFeatures `json:"features,omitempty"`
}

type renderMMFeatures struct {
	MMHashes       map[string][]string            `json:"mm_hashes"`
	MMPlaceholders map[string][]renderPlaceholder `json:"mm_placeholders"`
}

type renderPlaceholder struct {
	Offset int `json:"offset"`
	Length int `json:"length"`
}

// toKVCacheMM converts vLLM's wire-format multimodal features into the kvcache
// map shape used by the rest of the tokenization pipeline.
func toKVCacheMM(f *renderMMFeatures) *tokenization.MultiModalFeatures {
	if f == nil || (len(f.MMHashes) == 0 && len(f.MMPlaceholders) == 0) {
		return nil
	}
	out := &tokenization.MultiModalFeatures{
		MMHashes:       f.MMHashes,
		MMPlaceholders: make(map[string][]kvblock.PlaceholderRange, len(f.MMPlaceholders)),
	}
	for k, prs := range f.MMPlaceholders {
		ranges := make([]kvblock.PlaceholderRange, len(prs))
		for i, pr := range prs {
			ranges[i] = kvblock.PlaceholderRange{Offset: pr.Offset, Length: pr.Length}
		}
		out.MMPlaceholders[k] = ranges
	}
	return out
}

// postJSON permits one retry on a different endpoint within the request budget.
func (r *vllmHTTPRenderer) postJSON(ctx context.Context, path string, body fwkrequest.RequestPayload, timeout time.Duration, out any) (err error) {
	var payload []byte
	switch body := body.(type) {
	case fwkrequest.RawPayload:
		payload = body
	case fwkrequest.PayloadProto:
		return errors.New("native vLLM rendering requires an HTTP JSON payload")
	case fwkrequest.Marshaler:
		payload, err = body.Marshal()
		if err != nil {
			return &renderPayloadError{summary: errors.New("marshal request"), cause: err}
		}
	default:
		return errors.New("native vLLM rendering requires an HTTP JSON payload")
	}
	inboundPayload := payload
	if r.prefillOnly {
		if payload, err = renderOnlyBudget(path, payload); err != nil {
			return fmt.Errorf("apply render-only output budget: %w", err)
		}
	}
	if r.omitMMKwargs {
		if payload, err = omitMMKwargs(payload); err != nil {
			return fmt.Errorf("omit multimodal kwargs: %w", err)
		}
	}
	var toolStatuses []toolcalling.FieldStatus
	if toolcalling.TelemetryEnabled(ctx) && ctx.Value(unobservedRenderCtxKey{}) == nil {
		switch path {
		case chatRenderPath, messagesRenderPath, responsesRenderPath:
			// Telemetry capture failures must not change rendering behavior.
			var snapshot toolcalling.RequestSnapshot
			var statuses []toolcalling.FieldStatus
			var compareErr error
			if baseline, ok := ctx.Value(renderToolBaselineCtxKey{}).(*renderToolBaseline); ok {
				if baseline != nil {
					snapshot = baseline.source
					var forwarded toolcalling.RequestSnapshot
					forwarded, compareErr = toolcalling.CaptureRequestJSON(reqcommon.DetectAPIType(path), payload)
					if compareErr == nil {
						statuses, compareErr = toolcalling.CompareRequests(baseline.comparison, forwarded)
					}
				}
			} else {
				snapshot, statuses, compareErr = compareRenderToolFields(ctx, reqcommon.DetectAPIType(path), inboundPayload, payload, r.prefillOnly || r.omitMMKwargs)
			}
			if compareErr == nil {
				toolStatuses = statuses
			}
			if span := trace.SpanFromContext(ctx); span.IsRecording() {
				attrs := snapshot.SpanAttributes(statuses)
				span.SetAttributes(attrs...)
				if len(attrs) > 0 {
					ctx = context.WithValue(ctx, renderToolAttributesCtxKey{}, attrs)
				}
			}
		}
	}

	// Probes for warmup and render-mode discovery bypass the concurrency
	// limit and the circuit breaker.
	observed := ctx.Value(unobservedRenderCtxKey{}) == nil
	// The limit is checked first: a call it rejects after the breaker admitted
	// it as the half-open probe would leave the breaker waiting for that probe.
	limiter := r.limiters[path]
	if limiter != nil && observed {
		if !r.acquireRender(path, limiter) {
			return errRenderConcurrencyLimited
		}
	} else {
		limiter = nil
	}
	if b := r.breakers[path]; b != nil && observed {
		allowed, generation := r.admitRender(ctx, path, b)
		if !allowed {
			if limiter != nil {
				limiter.release()
			}
			return errRenderCircuitOpen
		}
		defer func() { r.recordRender(ctx, path, b, generation, err) }()
	}

	start := time.Now()
	reqCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	defer func() { r.observeRender(ctx, path, timeout, time.Since(start), err) }()
	if limiter != nil {
		defer func() { r.completeRender(path, limiter, time.Since(start), err) }()
	}

	affinityKey, _ := ctx.Value(renderAffinityKeyCtxKey{}).(string)
	baseURL, err := r.endpointPicker.Pick(affinityKey)
	if err != nil {
		return fmt.Errorf("pick render endpoint: %w", err)
	}
	if len(toolStatuses) > 0 {
		eppmetrics.RecordToolCallingFieldStatuses(componentTokenizerHTTP, toolcalling.DirectionRequest, toolStatuses)
	}
	picker, canRetry := r.endpointPicker.(retryingRenderEndpointPicker)
	retryable, attemptErr := r.postJSONAttempt(reqCtx, baseURL, path, payload, out)
	if attemptErr == nil || !retryable || !canRetry || reqCtx.Err() != nil {
		return attemptErr
	}
	baseURL, err = picker.PickExcluding(affinityKey, map[string]struct{}{baseURL: {}})
	if errors.Is(err, errNoRenderEndpoints) {
		return attemptErr
	}
	if err != nil {
		return fmt.Errorf("pick alternate render endpoint: %w", err)
	}
	_, err = r.postJSONAttempt(reqCtx, baseURL, path, payload, out)
	return err
}

// Compare the serialized render copy without re-capturing an unchanged body.
func compareRenderToolFields(ctx context.Context, surface reqcommon.APIType, inbound, outbound []byte, outboundValidated bool) (toolcalling.RequestSnapshot, []toolcalling.FieldStatus, error) {
	before, ok := toolcalling.RequestSnapshotForBody(ctx, surface, inbound)
	if !ok {
		var err error
		before, err = toolcalling.CaptureRequestJSON(surface, inbound)
		if err != nil {
			return before, nil, err
		}
	}
	after := before
	if !bytes.Equal(inbound, outbound) {
		if outboundValidated && before.CanSkipCapture(outbound) {
			return before, nil, nil
		}
		capture := toolcalling.CaptureRequestJSON
		if outboundValidated {
			capture = toolcalling.CaptureValidatedRequestJSON
		}
		var err error
		after, err = capture(surface, outbound)
		if err != nil {
			return before, nil, err
		}
	}
	statuses, err := toolcalling.CompareRequests(before, after)
	return before, statuses, err
}

// renderOnlyBudget caps the output budget on the render copy of a JSON
// envelope. Nested values stay raw JSON, so message and tool content reaches
// the renderer with its key order intact.
func renderOnlyBudget(path string, payload []byte) ([]byte, error) {
	var envelope map[string]json.RawMessage
	if err := json.Unmarshal(payload, &envelope); err != nil {
		return nil, err
	}
	// Automatic prompt truncation depends on the original output budget.
	if truncate, ok := envelope[reqcommon.FieldTruncatePromptTokens]; ok && !bytes.Equal(bytes.TrimSpace(truncate), []byte("null")) {
		return payload, nil
	}
	envelope["max_tokens"] = json.RawMessage("1")
	if _, ok := envelope["max_completion_tokens"]; ok {
		envelope["max_completion_tokens"] = json.RawMessage("1")
	}
	// vLLM truncates a Responses prompt for any truncation value except "disabled", including null.
	if _, ok := envelope["max_output_tokens"]; ok {
		if truncation, set := envelope["truncation"]; !set || bytes.Equal(bytes.TrimSpace(truncation), []byte(`"disabled"`)) {
			envelope["max_output_tokens"] = json.RawMessage("1")
		}
	}
	if _, ok := envelope["min_tokens"]; ok {
		envelope["min_tokens"] = json.RawMessage("0")
	}
	// vLLM requires an enabled thinking's budget_tokens to stay below max_tokens and applies
	// it only as a sampling budget, so dropping it leaves the rendered prompt unchanged.
	if path == messagesRenderPath {
		var thinking struct {
			Type string `json:"type"`
		}
		if json.Unmarshal(envelope["thinking"], &thinking) == nil && thinking.Type == reqcommon.ThinkingTypeEnabled {
			delete(envelope, "thinking")
		}
	}
	return json.Marshal(envelope)
}

// omitMMKwargsFields carries both spellings of the vLLM render option. vLLM v0.32 reads
// return_mm_kwargs; versions with vllm-project/vllm#61427 read mm_payload, which takes precedence
// over return_mm_kwargs. A version without a field ignores it.
var omitMMKwargsFields = []byte(`"return_mm_kwargs":false,"mm_payload":"none"`)

// omitMMKwargs adds omitMMKwargsFields before the closing brace of the render copy of a JSON
// object. It splices instead of decoding, because the body can carry megabytes of base64 images.
// A later duplicate key wins in vLLM's parser, so client-sent values cannot override them.
func omitMMKwargs(payload []byte) ([]byte, error) {
	end := bytes.LastIndexByte(payload, '}')
	head := bytes.TrimSpace(payload[:max(end, 0)])
	if end < 0 || len(head) == 0 || head[0] != '{' || len(bytes.TrimSpace(payload[end+1:])) != 0 {
		return nil, errors.New("render payload is not a JSON object")
	}
	out := make([]byte, 0, len(payload)+len(omitMMKwargsFields)+1)
	out = append(out, payload[:end]...)
	if head[len(head)-1] != '{' {
		out = append(out, ',')
	}
	out = append(out, omitMMKwargsFields...)
	return append(out, payload[end:]...), nil
}

// postJSONAttempt sends one render request and reports whether another endpoint may succeed.
func (r *vllmHTTPRenderer) postJSONAttempt(reqCtx context.Context, baseURL, path string, payload []byte, out any) (bool, error) {
	if r.attemptTimeout > 0 {
		var cancel context.CancelFunc
		reqCtx, cancel = context.WithTimeout(reqCtx, r.attemptTimeout)
		defer cancel()
	}
	httpReq, err := http.NewRequestWithContext(reqCtx, http.MethodPost, baseURL+path, bytes.NewReader(payload))
	if err != nil {
		return false, fmt.Errorf("build request: %w", err)
	}
	httpReq.Header.Set("Content-Type", "application/json")
	// The render endpoint may require the same credential as inference;
	// forward the inbound Authorization when present.
	if auth := authHeaderFromContext(reqCtx); auth != "" {
		httpReq.Header.Set("Authorization", auth)
	}

	httpResp, err := r.client.Do(httpReq)
	if err != nil {
		return true, fmt.Errorf("post %s: %w", path, err)
	}
	defer httpResp.Body.Close()

	if httpResp.StatusCode < 200 || httpResp.StatusCode >= 300 {
		_, _ = io.CopyN(io.Discard, httpResp.Body, maxErrorResponseDrainBytes)
		return isRetryableRenderStatus(httpResp.StatusCode), &renderStatusError{StatusCode: httpResp.StatusCode}
	}
	if err := decodeRenderResponse(httpResp, out); err != nil {
		// Connection failures can surface after successful response headers.
		var networkErr net.Error
		retryable := reqCtx.Err() != nil || errors.As(err, &networkErr) || errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF)
		return retryable, &renderPayloadError{summary: errRenderDecode, cause: err}
	}
	return false, nil
}

// maxPooledRenderResponseBytes is the largest response buffer returned to the pool, so a buffer
// grown by an unusually large response is not held between renders.
const maxPooledRenderResponseBytes = 16 << 20

var renderResponseBuffers = sync.Pool{New: func() any { return new(bytes.Buffer) }}

// decodeRenderResponse reads the body into a pooled buffer sized from Content-Length before
// unmarshaling, because json.Decoder grows its buffer by doubling to hold the whole value.
func decodeRenderResponse(httpResp *http.Response, out any) error {
	buf := renderResponseBuffers.Get().(*bytes.Buffer)
	buf.Reset()
	defer func() {
		if buf.Cap() <= maxPooledRenderResponseBytes {
			renderResponseBuffers.Put(buf)
		}
	}()
	if n := httpResp.ContentLength; n > 0 {
		// ReadFrom keeps MinRead bytes free for the read that returns EOF.
		buf.Grow(int(min(n, maxPooledRenderResponseBytes)) + bytes.MinRead)
	}
	if _, err := buf.ReadFrom(httpResp.Body); err != nil {
		return err
	}
	if buf.Len() == 0 {
		return io.EOF
	}
	// Unmarshal appends to the existing slice, so one allocation holds every token ID.
	if resp, ok := out.(*renderResponse); ok && resp.TokenIDs == nil {
		if n := tokenIDsLen(buf.Bytes()); n > 0 {
			resp.TokenIDs = make([]uint32, 0, n)
		}
	}
	return json.Unmarshal(buf.Bytes(), out)
}

var tokenIDsKey = []byte(`"token_ids":[`)

// tokenIDsLen counts the elements of the first token_ids array in a compact JSON body.
func tokenIDsLen(body []byte) int {
	start := bytes.Index(body, tokenIDsKey)
	if start < 0 {
		return 0
	}
	ids := body[start+len(tokenIDsKey):]
	end := bytes.IndexByte(ids, ']')
	if end <= 0 {
		return 0
	}
	return bytes.Count(ids[:end], []byte{','}) + 1
}

// isRetryableRenderStatus reports whether a different endpoint may succeed.
func isRetryableRenderStatus(status int) bool {
	return status == http.StatusRequestTimeout || status == http.StatusTooManyRequests || status >= 500 && status <= 599
}
