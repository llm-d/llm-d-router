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
	"context"
	"crypto/tls"
	"encoding/json"
	"math/rand/v2"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strings"
	"sync"
	"time"

	"github.com/go-logr/logr"
	lru "github.com/hashicorp/golang-lru/v2"
	"github.com/hashicorp/golang-lru/v2/expirable"
	"go.opentelemetry.io/contrib/instrumentation/net/http/otelhttp"
	"golang.org/x/sync/errgroup"
	"golang.org/x/sync/singleflight"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
)

const (
	schemeHTTPS = "https"

	defaultMaxIdleConnsPerHost = 1024

	// tracerScope is the OTel instrumentation scope for the sidecar proxy.
	tracerScope = "llm-d-router/pkg/sidecar/proxy"
)

// Config represents the complete runtime configuration for the proxy server.
type Config struct {
	// Port is the port the sidecar is listening on.
	Port string
	// HealthPath is the path of the sidecar's own health check. Empty means "/health".
	HealthPath string
	// DecoderURL is the URL of the local decoder (vLLM) instance.
	DecoderURL *url.URL

	// KVConnector is the name of the KV protocol between prefiller and decoder.
	KVConnector string
	// ECConnector is the name of the EC protocol between encoder and prefiller (for EPD mode).
	// If empty, encoder stage is skipped.
	ECConnector string
	// DataParallelSize is the value passed to the vLLM server's --DATA_PARALLEL-SIZE argument.
	DataParallelSize int

	// MaxIdleConnsPerHost controls how many idle keep-alive connections are
	// maintained per host for the reverse proxy transports. Set this to at
	// least the expected concurrency level to avoid connection churn.
	MaxIdleConnsPerHost int

	// EnablePrefillerSampling configures the proxy to randomly choose from the set
	// of provided prefill hosts instead of always using the first one.
	EnablePrefillerSampling bool

	// PrefillMaxRetries is the number of additional attempts when a prefill
	// request fails with a 5xx error (e.g. connection reset → 502).
	// 0 means no retries (original behavior).
	PrefillMaxRetries int
	// PrefillRetryBackoff is the delay between prefill retry attempts.
	PrefillRetryBackoff time.Duration
	// PrefillTimeout bounds the first prefill attempt and each retry
	// separately. 0 means no timeout.
	PrefillTimeout time.Duration
	// DecodeHeaderTimeout bounds the wait for the decoder's response headers
	// on a streaming HTTP decode request that does not run alongside prefill.
	// 0 means no timeout.
	DecodeHeaderTimeout time.Duration
	// PrefillerPathRewrites rewrite the path of prefill requests, so the
	// prefill leg can reach a proxy in front of the prefill engine that routes
	// only its own paths. Rules apply in order and the first match wins; a
	// request no rule matches keeps its path. Decode requests are unchanged.
	PrefillerPathRewrites []PathRewrite

	// UseTLSForPrefiller indicates whether to use TLS when sending requests to prefillers.
	UseTLSForPrefiller bool
	// UseTLSForDecoder indicates whether to use TLS when sending requests to the decoder.
	UseTLSForDecoder bool
	// UseTLSForEncoder indicates whether to use TLS when sending requests to encoders.
	UseTLSForEncoder bool
	// InsecureSkipVerifyForPrefiller configures the proxy to skip TLS verification for requests to the prefiller.
	InsecureSkipVerifyForPrefiller bool
	// InsecureSkipVerifyForEncoder configures the proxy to skip TLS verification for requests to the encoder.
	InsecureSkipVerifyForEncoder bool
	// InsecureSkipVerifyForDecoder configures the proxy to skip TLS verification for requests to the decoder.
	InsecureSkipVerifyForDecoder bool

	// SecureServing enables TLS for the sidecar server itself.
	SecureServing bool
	// CertPath is the path to TLS certificates for the sidecar server.
	CertPath string
	// TLSMinVersion is the minimum TLS version accepted by the sidecar server.
	TLSMinVersion uint16
	// TLSCipherSuites are the TLS 1.2 and below cipher suites accepted by the sidecar server.
	TLSCipherSuites []uint16

	// MetricsPort is the port for the Prometheus /metrics endpoint. 0 (the
	// default) disables it; when > 0 the sidecar serves the shared metrics
	// registry (carrying the moriio_dns_* and llm_d_disagg_sidecar_* counters)
	// at /metrics on that port, on a separate address from the data-plane
	// proxy port so the model server's own /metrics path stays reachable
	// through the proxy. Takes precedence over the MORIIO_METRICS_ADDR env
	// var (kept for backward compatibility).
	MetricsPort int
	// MetricsCertDir is the directory holding tls.crt and tls.key for the
	// metrics endpoint. Empty (the default) serves metrics over plain HTTP.
	// Independent of SecureServing/CertPath, which apply to the data-plane
	// listener.
	MetricsCertDir string

	// MooncakeBootstrapPort is the port used to query the Mooncake bootstrap endpoint on prefill pods.
	MooncakeBootstrapPort int

	// ECMooncakePort is the ec_port the Mooncake EC consumer listens on for
	// control messages. Used with --ec-connector=ec-mooncake.
	ECMooncakePort int

	// ECMooncakePodIP is the local decoder's address as encoder pods reach
	// it, named as the Mooncake EC consumer when a request has no prefiller.
	ECMooncakePodIP string

	// EnableP2PPull declares that the OffloadingConnector P2P tier is available
	// for cached-prefix pulls even when the PD connector is not offloading, i.e.
	// the engines run MultiConnector(NixlConnector + OffloadingConnector). It has
	// no effect with --kv-connector=offloading, where the tier is always present.
	EnableP2PPull bool

	// EnableSSRFProtection enables SSRF protection using InferencePool allowlisting.
	EnableSSRFProtection bool

	// ForwardPromptTokenIDs carries a client-supplied
	// kv_transfer_params.prompt_token_ids onto the prefill and decode
	// requests. It must only be enabled when the gateway in front runs the
	// forward-prompt-token-ids EPP plugin (or a trusted coordinator): vLLM
	// serves those IDs instead of rendering messages, so a caller that
	// supplies its own list bypasses every messages-level gateway policy
	// (injected system prompts, guardrails, prompt-token limits). Defaults
	// to false, which drops the field exactly as the connectors did before.
	ForwardPromptTokenIDs bool
	// InferencePoolNamespace is the Kubernetes namespace of the InferencePool to watch.
	InferencePoolNamespace string
	// InferencePoolName is the name of the InferencePool to watch.
	InferencePoolName string
	// PoolGroup is the API group of the InferencePool resource.
	PoolGroup string

	// DecodeChunkSize is the token budget per decode chunk.
	// Chunked decode is enabled when this value is > 0.
	DecodeChunkSize int

	// Tracing enables OpenTelemetry tracing.
	Tracing bool
	// EnableToolCallingTelemetry enables tool-specific request observations.
	EnableToolCallingTelemetry bool
	// MoRIIOWriteMode enables MoRI-IO WRITE-mode: the sidecar populates the
	// prefill request's kv_transfer_params so the prefill engine pushes KV to decode
	// via RDMA Write. Only meaningful with --kv-connector=nixlv2.
	MoRIIOWriteMode bool
	// MoRIIODecodeNotifyPort is the decode pod's base MoRI-IO notify port.
	MoRIIODecodeNotifyPort int
	// MoRIIODecodeHandshakePort is the decode pod's base MoRI-IO handshake port.
	MoRIIODecodeHandshakePort int
	// MoRIIODecodePodIP is decode's routable address, used as the prefill request's
	// remote_host so prefill handshakes with decode (not itself). Must not be
	// localhost; typically the POD_IP downward-API value. May be set to a
	// Kubernetes DNS name (e.g., an LWS pod name), which is resolved to an IP at
	// startup in Complete(); raw IPs are passed through unchanged.
	MoRIIODecodePodIP string

	// MoRIIOParallelDispatch fires the prefill and decode requests concurrently,
	// synthesising decode's kv_transfer_params from config instead of reading
	// them from the prefill response. Requires MoRIIOWriteMode.
	MoRIIOParallelDispatch bool
	// MoRIIOParallelDecodeWaitTimeout bounds how long the parallel WRITE
	// dispatch waits for the prefill outcome before cancelling decode, so a
	// hung or failed prefill cannot make decode wait for KV that never
	// arrives. Zero falls back to defaultMoRIIOParallelDecodeWaitTimeout.
	MoRIIOParallelDecodeWaitTimeout time.Duration
	// MoRIIOPrefillHandshakePort is the prefill pod's base MoRI-IO handshake port.
	MoRIIOPrefillHandshakePort int
	// MoRIIOPrefillNotifyPort is the prefill pod's base MoRI-IO notify port.
	MoRIIOPrefillNotifyPort int
	// MoRIIOTPSize is the tensor-parallel size of the engines, echoed into
	// kv_transfer_params[tp_size] in parallel-dispatch mode.
	MoRIIOTPSize int
	// MoRIIODPSize is the data-parallel world size, emitted as remote_dp_size on
	// both requests. Wide-EP (TP=1, DP>1) must set this so the decode connector
	// registers RDMA notifies against every DP rank; 1 leaves the wire unchanged.
	MoRIIODPSize int

	// MoRIIORemoteHosts is the ordered list of prefill-side pod IPs across which
	// vLLM fans out its per-DP-rank handshake, emitted as the decode request's
	// remote_hosts. host[i] serves DP ranks [i*MoRIIODPSizeLocal, (i+1)*...).
	// Empty disables fan-out (single-host fallback).
	MoRIIORemoteHosts []string
	// MoRIIODPSizeLocal is the per-pod DP size, mapping a global DP rank to a pod
	// via pod_idx = dp_rank / MoRIIODPSizeLocal. 0 means single-pod.
	MoRIIODPSizeLocal int
	// MoRIIODecodeHosts is the decode-side counterpart of MoRIIORemoteHosts,
	// emitted as the prefill request's remote_hosts. A multi-pod deployment sets
	// both; the lists must use opposite sides or every cross-pod handshake hangs.
	// DNS names (e.g., LWS pod names) are automatically resolved to IPs at startup.
	MoRIIODecodeHosts []string

	// MoRIIORemoteHostSpecs / MoRIIODecodeHostSpecs / MoRIIODecodePodIPSpec hold
	// the ORIGINAL host specs (DNS names or raw IPs) exactly as supplied on the
	// CLI, captured in Complete() before one-shot resolution rewrites the
	// resolved fields above. The request path re-resolves these specs through a
	// short-TTL hostResolver so a peer pod that restarts with a new IP is picked
	// up without a router restart. Raw-IP specs pass through unchanged.
	MoRIIORemoteHostSpecs []string
	MoRIIODecodeHostSpecs []string
	MoRIIODecodePodIPSpec string

	// BidirectionalKVXfer lets the prefill engine read a conversation's KV blocks
	// from the decode engine that served the previous turn, instead of recomputing
	// the history. Only meaningful with --kv-connector=nixlv2 and Chat Completions.
	BidirectionalKVXfer bool
	// BidirectionalSessionHeader is the request header carrying the EPP session
	// token, which must name an endpoint of this pod for a request to receive a replay.
	BidirectionalSessionHeader string
	// BidirectionalCacheSize is the maximum number of cached decode-side
	// kv_transfer_params entries, one per conversation turn awaiting its follow-up.
	BidirectionalCacheSize int
	// BidirectionalCacheTTL is how long an entry stays usable. It must stay below
	// the engine's decoder KV block TTL, after which the blocks are released: the
	// engine starts its timer when the request finishes and the sidecar when the
	// response has been delivered.
	BidirectionalCacheTTL time.Duration
	// PodName and PodNamespace identify this pod, matched against the endpoint
	// the EPP encodes in the session token. Populated from POD_NAME and
	// POD_NAMESPACE.
	PodName      string
	PodNamespace string
}

// MarshalJSON implements json.Marshaler for Config.
// It overrides the default marshaling of DecoderURL (*url.URL) to serialize it as a string.
func (c Config) MarshalJSON() ([]byte, error) {
	// alias avoids infinite recursion when calling json.Marshal below
	type alias Config
	decoderURL := ""
	if c.DecoderURL != nil {
		decoderURL = c.DecoderURL.String()
	}
	return json.Marshal(struct {
		alias
		DecoderURL string
	}{
		alias:      alias(c),
		DecoderURL: decoderURL,
		// Tracing is serialized automatically as it is part of alias
	})
}

// String returns a JSON representation of Config for logging and debugging.
// It implements fmt.Stringer.
func (c Config) String() string {
	b, _ := json.Marshal(c)
	return string(b)
}

// pdConnectorHandler handles a P/D KV connector request. p2pRouting carries
// the prefill pod's P2P tier address and the validated peer to pull cached
// prefix from; the APIType selects the fields that cap the prefill request.
type pdConnectorHandler func(http.ResponseWriter, *http.Request, string, p2pRouting, reqcommon.APIType)

// ecConnectorHandler handles an encoder disaggregation request. p2pRouting
// carries the prefill pod's P2P tier address and the pull source for the
// stage that follows the encoder stage; the encoder stage rebuilds the body,
// so the body fields are not forwarded.
type ecConnectorHandler func(http.ResponseWriter, *http.Request, string, []string, p2pRouting, reqcommon.APIType)

// Server is the reverse proxy server
type Server struct {
	logger             logr.Logger
	addr               net.Addr      // the proxy TCP address
	readyCh            chan struct{} // closed once addr is set and server is listening
	handler            http.Handler  // the routes built by createRoutes
	allowlistValidator *AllowlistValidator
	handlePDConnector  pdConnectorHandler // handles the Prefiller-Decoder connector request
	handleECConnector  ecConnectorHandler // handles the Encoder disaggregation connector request.
	prefillerURLPrefix string
	encoderURLPrefix   string

	decoderProxy            http.Handler                          // decoder proxy handler
	prefillerProxies        *lru.Cache[string, http.Handler]      // cached prefiller proxy handlers
	encoderProxies          *lru.Cache[string, http.Handler]      // cached encoder proxy handlers
	mooncakeEngineIDs       *lru.Cache[string, map[string]string] // cached mooncake dp_rank->engine_id per prefill host:port
	mooncakeRefreshGroup    *singleflight.Group                   // coalesces concurrent mooncake bootstrap queries per prefill host:port
	mooncakeRefreshAt       *lru.Cache[string, time.Time]         // last miss-triggered mooncake bootstrap refresh time per prefill host:port
	mooncakeRefreshCooldown time.Duration                         // minimum interval between miss-triggered mooncake bootstrap refreshes
	dataParallelProxies     map[string]http.Handler               // Proxies to other vLLM servers
	forwardDataParallel     bool                                  // Use special Data Parallel work around

	prefillSamplerFn func(n int) int        // allow test override
	nixlRequestIDFn  func() (string, error) // allow test override

	// kvReuseCache holds decode-side kv_transfer_params awaiting the conversation's
	// next request (see bidirectional_kv.go). Shared by data-parallel rank clones.
	// Nil unless config.BidirectionalKVXfer.
	kvReuseCache *expirable.LRU[string, *kvReuseEntry]

	// hostResolver re-resolves MoRI-IO peer DNS specs to IPs on a short TTL so
	// peer pod restarts are picked up on the request path. Lazily initialized
	// via resolverOnce (clone-safe; each Server gets its own).
	resolverOnce sync.Once
	hostResolver *hostResolver

	config Config

	// HTTPListener is an optional pre-bound listener for the data-plane HTTP
	// server. When set, startHTTP serves on it and does not call net.Listen.
	// Reserving the port in advance of Start closes the window in which another
	// process can take a port that was selected but not yet bound. config.Port
	// is still used for data-parallel rank math.
	HTTPListener net.Listener

	// MetricsListener is an optional pre-bound listener for the /metrics
	// server. When set, serveMetrics serves on it and does not call net.Listen.
	MetricsListener net.Listener

	// DataParallelListeners holds pre-bound listeners for data-parallel rank
	// clones 1..N-1 (index 0 is rank 1). When non-empty, startDataParallel
	// assigns each to the corresponding clone's HTTPListener instead of
	// calling net.Listen. Production leaves this nil and clones bind from
	// config.Port + rank.
	DataParallelListeners []net.Listener
}

// resolver lazily initializes and returns the request-path host resolver.
// Initialization is deferred so it can use s.logger (populated in Start) and
// so Clone'd servers each get their own instance.
func (s *Server) resolver() *hostResolver {
	s.resolverOnce.Do(func() {
		s.hostResolver = newHostResolver(s.logger, resolveTTLFromEnv())
		s.seedResolver(s.hostResolver)
	})
	return s.hostResolver
}

// seedResolver primes the request-path resolver with the spec->IP mappings that
// Complete() already resolved at startup, so the first request does not repeat
// those lookups and a request-time DNS failure still serves the startup IP
// instead of the raw hostname (which would hang the MoRI-IO handshake). Specs
// and their resolved IPs are captured positionally in Complete(); a length
// mismatch (e.g. a Config built directly in tests) skips seeding for that list.
func (s *Server) seedResolver(r *hostResolver) {
	seedPairs := func(specs, ips []string) {
		if len(specs) != len(ips) {
			return
		}
		for i := range specs {
			r.seed(specs[i], ips[i])
		}
	}
	seedPairs(s.config.MoRIIODecodeHostSpecs, s.config.MoRIIODecodeHosts)
	seedPairs(s.config.MoRIIORemoteHostSpecs, s.config.MoRIIORemoteHosts)
	r.seed(s.config.MoRIIODecodePodIPSpec, s.config.MoRIIODecodePodIP)
}

// currentDecodeHosts returns the decode-side peer IPs for the current request,
// re-resolving the original specs through the short-TTL resolver. The request
// context bounds any cold-start lookup so a cancelled/timed-out request cancels
// the DNS lookup. Falls back to the boot-resolved config field when no specs
// were captured (e.g. tests that build Config directly).
func (s *Server) currentDecodeHosts(ctx context.Context) []string {
	if len(s.config.MoRIIODecodeHostSpecs) == 0 {
		return s.config.MoRIIODecodeHosts
	}
	return s.resolver().resolve(ctx, s.config.MoRIIODecodeHostSpecs)
}

// currentRemoteHosts is the prefill-side counterpart of currentDecodeHosts.
func (s *Server) currentRemoteHosts(ctx context.Context) []string {
	if len(s.config.MoRIIORemoteHostSpecs) == 0 {
		return s.config.MoRIIORemoteHosts
	}
	return s.resolver().resolve(ctx, s.config.MoRIIORemoteHostSpecs)
}

// currentDecodePodIP returns decode's advertised remote_host for the current
// request, re-resolving the original spec through the short-TTL resolver. The
// request context bounds any cold-start lookup.
func (s *Server) currentDecodePodIP(ctx context.Context) string {
	if s.config.MoRIIODecodePodIPSpec == "" {
		return s.config.MoRIIODecodePodIP
	}
	return s.resolver().resolveOne(ctx, s.config.MoRIIODecodePodIPSpec)
}

// NewProxy creates a new routing reverse proxy from the given Config.
func NewProxy(config Config) *Server {
	prefillerCache, _ := lru.New[string, http.Handler](1024)
	encoderCache, _ := lru.New[string, http.Handler](1024)
	mooncakeEngineIDs, _ := lru.New[string, map[string]string](1024)
	mooncakeRefreshAt, _ := lru.New[string, time.Time](1024)

	server := &Server{
		readyCh:                 make(chan struct{}),
		prefillerProxies:        prefillerCache,
		encoderProxies:          encoderCache,
		mooncakeEngineIDs:       mooncakeEngineIDs,
		mooncakeRefreshGroup:    &singleflight.Group{},
		mooncakeRefreshAt:       mooncakeRefreshAt,
		mooncakeRefreshCooldown: mooncakeBootstrapRefreshCooldown,
		prefillerURLPrefix:      "http://",
		encoderURLPrefix:        "http://",
		config:                  config,
		dataParallelProxies:     map[string]http.Handler{},
		forwardDataParallel:     true,
		prefillSamplerFn:        rand.IntN,
		nixlRequestIDFn:         newNIXLV2RequestID,
		kvReuseCache:            newKVReuseCache(config),
	}

	server.setKVConnector()
	if config.UseTLSForPrefiller {
		server.prefillerURLPrefix = "https://"
	}

	if config.ECConnector != "" {
		server.setECConnector()
		if config.UseTLSForEncoder {
			server.encoderURLPrefix = "https://"
		}
	}

	return server
}

// Start the HTTP reverse proxy.
// allowlistValidator is constructed from s.config on first call; inject an alternative before calling Start to override.
func (s *Server) Start(ctx context.Context) error {
	s.logger = log.FromContext(ctx).WithName("proxy server on port " + s.config.Port)

	if s.allowlistValidator == nil {
		var err error
		s.allowlistValidator, err = NewAllowlistValidator(
			s.config.EnableSSRFProtection,
			s.config.PoolGroup,
			s.config.InferencePoolNamespace,
			s.config.InferencePoolName,
		)
		if err != nil {
			return err
		}
	}

	// The server logs this so it appears once: every data parallel rank starts the shared validator.
	if s.allowlistValidator.enabled {
		defer s.allowlistValidator.Stop()
		if err := s.allowlistValidator.Start(ctx); err != nil {
			return err
		}
	} else {
		s.logger.Info("warning: SSRF protection is disabled; targets taken from the request are not checked against the InferencePool",
			"flag", "--"+enableSSRFProtection,
			"headers", routing.HeaderNames(routing.PrefillEndpointHeader, routing.EncoderEndpointsHeader),
			"bodyField", reqcommon.FieldKVTransferParams+"."+reqcommon.FieldRemoteKVSource)
	}

	// Configure handlers
	s.handler = s.createRoutes()

	grp, ctx := errgroup.WithContext(ctx)
	if err := s.startDataParallel(ctx, grp); err != nil {
		return err
	}

	grp.Go(func() error {
		return s.startHTTP(ctx)
	})

	// Opt-in Prometheus /metrics endpoint (--metrics-port or MORIIO_METRICS_ADDR); no-op when unset.
	s.maybeStartMetrics(ctx, grp)

	return grp.Wait()
}

// Clone returns a partially initialized Server that is not ready to serve requests.
// Routes, connector handlers, decoderProxy, and listeners are not copied;
// callers initialize them after setting the clone's serving and decoder addresses.
func (s *Server) Clone() *Server {
	return &Server{
		addr:                    s.addr,
		readyCh:                 make(chan struct{}),
		allowlistValidator:      s.allowlistValidator,
		prefillerURLPrefix:      s.prefillerURLPrefix,
		encoderURLPrefix:        s.encoderURLPrefix,
		prefillerProxies:        s.prefillerProxies,
		encoderProxies:          s.encoderProxies,
		mooncakeEngineIDs:       s.mooncakeEngineIDs,
		mooncakeRefreshGroup:    s.mooncakeRefreshGroup,
		mooncakeRefreshAt:       s.mooncakeRefreshAt,
		mooncakeRefreshCooldown: s.mooncakeRefreshCooldown,
		dataParallelProxies:     s.dataParallelProxies,
		forwardDataParallel:     s.forwardDataParallel,
		prefillSamplerFn:        s.prefillSamplerFn,
		nixlRequestIDFn:         s.nixlRequestIDFn,
		kvReuseCache:            s.kvReuseCache,
		config:                  s.config,
	}
}

// newProxyTransport returns an http.RoundTripper backed by an http.Transport
// cloned from the default with connection-pool settings applied. If scheme is
// schemeHTTPS the transport's TLSClientConfig is set accordingly. The transport
// is wrapped with otelhttp so outbound requests carry W3C trace context,
// keeping EPP, routing-proxy, and vLLM spans in a single trace.
func (s *Server) newProxyTransport(scheme string, insecureSkipVerify bool) http.RoundTripper {
	maxIdle := s.config.MaxIdleConnsPerHost
	if maxIdle <= 0 {
		maxIdle = defaultMaxIdleConnsPerHost
	}
	t := http.DefaultTransport.(*http.Transport).Clone()
	t.MaxIdleConns = 0 // unlimited
	t.MaxIdleConnsPerHost = maxIdle
	t.MaxConnsPerHost = 0 // unlimited
	t.IdleConnTimeout = 90 * time.Second
	if scheme == schemeHTTPS {
		t.TLSClientConfig = &tls.Config{
			InsecureSkipVerify: insecureSkipVerify, //#nosec
			MinVersion:         tls.VersionTLS12,
			CipherSuites: []uint16{
				tls.TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256,
				tls.TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384,
				tls.TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256,
				tls.TLS_ECDHE_ECDSA_WITH_AES_256_GCM_SHA384,
				tls.TLS_ECDHE_RSA_WITH_CHACHA20_POLY1305,
				tls.TLS_ECDHE_ECDSA_WITH_CHACHA20_POLY1305,
			},
		}
		return otelhttp.NewTransport(t)
	}
	return otelhttp.NewTransport(grpcframe.NewH2CAwareTransport(t))
}

// oneKVTransferPerRequest reports whether the connector's kv_transfer_params
// name the KV of one prompt. vLLM applies them to every prompt of a
// /v1/completions list, so all prompts would decode from the KV of one.
func (s *Server) oneKVTransferPerRequest() bool {
	return s.config.KVConnector == constants.KVConnectorNIXLV2 || s.config.KVConnector == constants.KVConnectorMooncake
}

func (s *Server) setKVConnector() {

	switch s.config.KVConnector {
	case constants.KVConnectorSharedStorage:
		s.handlePDConnector = func(w http.ResponseWriter, r *http.Request, host string, p2p p2pRouting, apiType reqcommon.APIType) {
			if isVLLMGRPCRequest(r) {
				s.handleSharedStorageVLLMGRPC(w, r, host, p2p)
				return
			}
			s.handleSharedStorage(w, r, host, apiType)
		}
	case constants.KVConnectorSGLang:
		// SGLang sends the same body to the prefill and decode requests and caps no
		// output tokens, so it does not use the API type.
		s.handlePDConnector = func(w http.ResponseWriter, r *http.Request, host string, _ p2pRouting, _ reqcommon.APIType) {
			s.handleSGLang(w, r, host)
		}
	case constants.KVConnectorMooncake:
		s.handlePDConnector = func(w http.ResponseWriter, r *http.Request, host string, p2p p2pRouting, apiType reqcommon.APIType) {
			if isVLLMGRPCRequest(r) {
				s.handleMooncakeVLLMGRPC(w, r, host, p2p)
				return
			}
			s.handleMooncake(w, r, host, p2p, apiType)
		}
	case constants.KVConnectorOffloading:
		s.handlePDConnector = func(w http.ResponseWriter, r *http.Request, host string, p2p p2pRouting, apiType reqcommon.APIType) {
			if isVLLMGRPCRequest(r) {
				s.handleP2PVLLMGRPC(w, r, host, p2p)
				return
			}
			s.handleP2P(w, r, host, p2p, apiType)
		}
	case constants.KVConnectorNIXLV2:
		fallthrough
	default:
		s.handlePDConnector = func(w http.ResponseWriter, r *http.Request, host string, p2p p2pRouting, apiType reqcommon.APIType) {
			if isVLLMGRPCRequest(r) {
				s.handleNIXLV2VLLMGRPC(w, r, host, p2p)
				return
			}
			s.handleNIXLV2(w, r, host, p2p, apiType)
		}
	}
}

func (s *Server) setECConnector() {
	ecConnector := s.config.ECConnector

	if ecConnector == "" {
		// No encoder connector specified, encoder stage will be skipped
		return
	}

	switch ecConnector {
	case constants.ECExampleConnector:
		s.handleECConnector = s.handleECSharedStorage
	case constants.ECConnectorNIXL:
		s.handleECConnector = s.handleECNIXL
	case constants.ECConnectorMooncake:
		s.handleECConnector = s.handleECMooncake
	default:
		// Unknown EC connector value, skip encoder stage. Validate() should
		// have rejected this earlier; reaching here means the validation was
		// bypassed (e.g., programmatic config) and the binary degrades.
		s.logger.Info("warning: unknown ec-connector; encoder stage will be skipped",
			"ecConnector", ecConnector, "supported", supportedECConnectorNamesStr)
		return
	}
}

func (s *Server) createRoutes() http.Handler {
	// Configure handlers
	mux := http.NewServeMux()

	// The sidecar's own health check. GET patterns also match HEAD.
	hp := s.config.HealthPath
	if hp == "" {
		hp = defaultHealthPath
	}
	mux.HandleFunc("GET "+hp, func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
	})

	// Intercept inference requests for disaggregated prefill.
	registerInferenceRoute := func(routePath string, apiType reqcommon.APIType) {
		handler := s.disaggregatedPrefillHandler(apiType)
		mux.HandleFunc("POST "+routePath, handler)
		mux.HandleFunc("POST "+routePath+"/{$}", func(w http.ResponseWriter, r *http.Request) {
			r = r.Clone(r.Context())
			r.URL.Path = routePath
			r.URL.RawPath = ""
			handler(w, r)
		})
	}
	// DetectAPIType owns the HTTP path-to-API mapping; deriving it here keeps
	// the HTTP routes from drifting away from it.
	for _, path := range routing.PDHTTPPaths {
		registerInferenceRoute(path, reqcommon.DetectAPIType(path))
	}
	grpcPaths := make([]string, 0, len(routing.PDVLLMGRPCMethods)+1)
	for grpcMethod, apiType := range routing.PDVLLMGRPCMethods {
		grpcPaths = append(grpcPaths, grpcMethod)
		registerInferenceRoute(grpcMethod, apiType)
	}
	// Only the sglang connector reads an SGLang protobuf body. With any other
	// connector the path stays on the decoder catch-all below, which forwards
	// the call decode-only as before.
	if s.config.KVConnector == constants.KVConnectorSGLang {
		grpcPaths = append(grpcPaths, sglangapiv1.SglangService_Generate_FullMethodName)
		registerInferenceRoute(sglangapiv1.SglangService_Generate_FullMethodName, reqcommon.APITypeSGLangGenerate)
	}

	s.decoderProxy = s.createDecoderProxyHandler(s.config.DecoderURL, s.config.InsecureSkipVerifyForDecoder)

	mux.Handle("/", s.decoderProxy)

	return redirectEncodedInferencePath(mux, routing.PDHTTPPaths, grpcPaths)
}

// createProxyHandler creates a reverse proxy handler for the given host:port.
// It uses the provided cache, URL prefix, and TLS settings.
func (s *Server) createProxyHandler(
	hostPort string,
	cache *lru.Cache[string, http.Handler],
	urlPrefix string,
	insecureSkipVerify bool,
) (http.Handler, error) {
	// Backward compatible behavior: trim `http:` prefix. Trim before the cache
	// lookup so a scheme-prefixed value and its bare form share one cache entry;
	// looking up the untrimmed value would miss every time and build a new
	// handler and connection per request.
	hostPort, _ = strings.CutPrefix(hostPort, "http://")

	// Check cache first
	proxy, exists := cache.Get(hostPort)
	if exists {
		return proxy, nil
	}

	u, err := url.Parse(urlPrefix + hostPort)
	if err != nil {
		s.logger.Error(err, "failed to parse URL", "hostPort", hostPort)
		return nil, err
	}

	newProxy := httputil.NewSingleHostReverseProxy(u)
	newProxy.Transport = s.newProxyTransport(u.Scheme, insecureSkipVerify)
	// The default handler answers with an empty 502, which the connectors relay
	// to the client as the prefill response.
	newProxy.ErrorHandler = func(w http.ResponseWriter, r *http.Request, err error) {
		logger, ctxErr := logr.FromContext(r.Context())
		if ctxErr != nil {
			logger = s.logger
		}
		logger.Error(err, "http: proxy error", "target", u.String())
		if writeErr := errorBadGateway(w, r); writeErr != nil {
			logger.Error(writeErr, "failed to send error response to client")
		}
	}
	cache.Add(hostPort, newProxy)

	return newProxy, nil
}

func (s *Server) prefillerProxyHandler(hostPort string) (http.Handler, error) {
	proxy, err := s.createProxyHandler(
		hostPort,
		s.prefillerProxies,
		s.prefillerURLPrefix,
		s.config.InsecureSkipVerifyForPrefiller,
	)
	if err != nil || len(s.config.PrefillerPathRewrites) == 0 {
		return proxy, err
	}
	return rewritePrefillPath(proxy, s.config.PrefillerPathRewrites), nil
}

func (s *Server) encoderProxyHandler(hostPort string) (http.Handler, error) {
	return s.createProxyHandler(
		hostPort,
		s.encoderProxies,
		s.encoderURLPrefix,
		s.config.InsecureSkipVerifyForEncoder,
	)
}
