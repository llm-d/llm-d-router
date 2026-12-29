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
	"context"
	"errors"
	"flag"
	"fmt"
	"math"
	"net"
	"net/url"
	"os"
	"path"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/go-logr/logr"
	"github.com/spf13/pflag"
	"sigs.k8s.io/controller-runtime/pkg/log/zap"

	tlsutil "github.com/llm-d/llm-d-router/internal/tls"
	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
	"sigs.k8s.io/yaml"
)

const (
	// MoRIIOFeatureEnabled controls whether MoRI-IO WRITE-mode and Wide-EP
	// features are available. Set to false to keep the feature dormant until
	// full validation and CI integration is complete in a future RC.
	//
	// When false, any attempt to use --moriio-write-mode or related flags will
	// fail with a clear error message directing users to wait for the feature
	// to be officially released.
	//
	// AMD-MoRI-IO: Feature enabled for 1P1D (DP=EP=8) intra-node Wide-EP
	// and 2P2D (DP=EP=16) inter-node Wide-EP with LeaderWorkerSet support.
	MoRIIOFeatureEnabled = true

	// Flags
	port                      = "port"
	healthPath                = "health-path"
	modelServerPort           = "model-server-port"
	dataParallelSize          = "data-parallel-size"
	kvConnector               = "kv-connector"
	ecConnector               = "ec-connector"
	mooncakeBootstrapPortFlag = "mooncake-bootstrap-port"
	ecMooncakePortFlag        = "ec-mooncake-port"
	ecMooncakePodIPFlag       = "ec-mooncake-pod-ip"
	enableP2PPull             = "enable-p2p-pull"
	forwardPromptTokenIDs     = "forward-prompt-token-ids"
	enableSSRFProtection      = "enable-ssrf-protection"
	enablePrefillerSampling   = "enable-prefiller-sampling"
	enableTLS                 = "enable-tls"
	tlsInsecureSkipVerify     = "tls-insecure-skip-verify"
	tlsMinVersion             = "tls-min-version"
	tlsCipherSuites           = "tls-cipher-suites"
	secureServing             = "secure-serving"
	secureProxy               = "secure-proxy"
	certPath                  = "cert-path"
	inferencePool             = "inference-pool"
	poolGroup                 = "pool-group"
	maxIdleConnsPerHost       = "max-idle-conns-per-host"
	prefillMaxRetries         = "prefill-max-retries"
	prefillRetryBackoff       = "prefill-retry-backoff"
	prefillTimeout            = "prefill-timeout"
	decodeHeaderTimeout       = "decode-header-timeout"
	prefillerPathRewrite      = "prefiller-path-rewrite"
	decodeChunkSize           = "decode-chunk-size"
	inlineConfiguration       = "configuration"
	configurationFile         = "configuration-file"
	tracingFlag               = "tracing"
	toolCallingTelemetryFlag  = "enable-tool-calling-telemetry"
	metricsPort               = "metrics-port"
	metricsCertDir            = "metrics-cert-dir"

	enableBidirectionalKVXfer  = "enable-bidirectional-kv-xfer"
	bidirectionalSessionHeader = "bidirectional-session-header"
	bidirectionalCacheSize     = "bidirectional-cache-size"
	bidirectionalCacheTTL      = "bidirectional-cache-ttl"

	// Environment variables
	envInferencePool           = "INFERENCE_POOL"
	envEnablePrefillerSampling = "ENABLE_PREFILLER_SAMPLING"
	envMooncakeBootstrapPort   = "MOONCAKE_BOOTSTRAP_PORT"
	envECMooncakePort          = "EC_MOONCAKE_PORT"
	envPodName                 = "POD_NAME"
	envPodNamespace            = "POD_NAMESPACE"

	// Defaults
	defaultPort                  = "8000"
	defaultHealthPath            = "/health"
	defaultModelServerPort       = "8200"
	defaultDataParallelSize      = 1
	defaultMooncakeBootstrapPort = 8998
	// defaultECMooncakePort matches the ec_port default of vLLM's ECTransferConfig.
	defaultECMooncakePort = 14579

	// defaultBidirectionalSessionHeader is the EPP session-affinity plugin's default header.
	defaultBidirectionalSessionHeader = routing.SessionTokenHeader
	defaultBidirectionalCacheSize     = 4096
	// defaultBidirectionalCacheTTL leaves 30 seconds below vLLM's default
	// decoder_kv_blocks_ttl (480 seconds), which starts when the decode request
	// finishes, before the sidecar stores the entry.
	defaultBidirectionalCacheTTL = 450 * time.Second

	// defaultMoRIIOParallelDecodeWaitTimeout backstops the parallel WRITE
	// dispatch: it bounds how long the decode request waits on the prefill outcome
	// (and thus KV) before being cancelled, so a hung/failed prefill fails the
	// request instead of hanging. Prefill in parallel dispatch is capped to one
	// token, so it normally resolves well within this window.
	defaultMoRIIOParallelDecodeWaitTimeout = 30 * time.Second

	// TLS stages
	prefillStage = "prefiller"
	decodeStage  = "decoder"
	encodeStage  = "encoder"
)

// yamlConfiguration represents structure of YAML configuration for sidecar proxy
type yamlConfiguration struct {
	Port                       int      `json:"port,omitempty"`
	HealthPath                 string   `json:"health-path,omitempty"`
	ModelServerPort            int      `json:"model-server-port,omitempty"`
	MooncakeBootstrapPort      int      `json:"mooncake-bootstrap-port,omitempty"`
	ECMooncakePort             int      `json:"ec-mooncake-port,omitempty"`
	ECMooncakePodIP            string   `json:"ec-mooncake-pod-ip,omitempty"`
	DataParallelSize           int      `json:"data-parallel-size,omitempty"`
	KVConnector                string   `json:"kv-connector,omitempty"`
	ECConnector                string   `json:"ec-connector,omitempty"`
	EnableSSRFProtection       *bool    `json:"enable-ssrf-protection,omitempty"`
	EnablePrefillerSampling    *bool    `json:"enable-prefiller-sampling,omitempty"`
	EnableP2PPull              *bool    `json:"enable-p2p-pull,omitempty"`
	ForwardPromptTokenIDs      *bool    `json:"forward-prompt-token-ids,omitempty"`
	SecureServing              *bool    `json:"secure-serving,omitempty"`
	SecureProxy                *bool    `json:"secure-proxy,omitempty"`
	CertPath                   string   `json:"cert-path,omitempty"`
	EnableTLS                  []string `json:"enable-tls,omitempty"`
	TLSInsecureSkipVerify      []string `json:"tls-insecure-skip-verify,omitempty"`
	TLSMinVersion              string   `json:"tls-min-version,omitempty"`
	TLSCipherSuites            []string `json:"tls-cipher-suites,omitempty"`
	InferencePool              string   `json:"inference-pool,omitempty"`
	PoolGroup                  string   `json:"pool-group,omitempty"`
	MaxIdleConnsPerHost        int      `json:"max-idle-conns-per-host,omitempty"`
	PrefillMaxRetries          *int     `json:"prefill-max-retries,omitempty"`
	PrefillRetryBackoff        string   `json:"prefill-retry-backoff,omitempty"`
	PrefillTimeout             string   `json:"prefill-timeout,omitempty"`
	DecodeHeaderTimeout        string   `json:"decode-header-timeout,omitempty"`
	DecodeChunkSize            int      `json:"decode-chunk-size,omitempty"`
	Tracing                    *bool    `json:"tracing,omitempty"`
	EnableToolCallingTelemetry *bool    `json:"enable-tool-calling-telemetry,omitempty"`
	MetricsPort                int      `json:"metrics-port,omitempty"`
	MetricsCertDir             string   `json:"metrics-cert-dir,omitempty"`

	EnableBidirectionalKVXfer  *bool  `json:"enable-bidirectional-kv-xfer,omitempty"`
	BidirectionalSessionHeader string `json:"bidirectional-session-header,omitempty"`
	BidirectionalCacheSize     int    `json:"bidirectional-cache-size,omitempty"`
	BidirectionalCacheTTL      string `json:"bidirectional-cache-ttl,omitempty"`

	// PrefillerPathRewrites are the --prefiller-path-rewrite rules, in order.
	PrefillerPathRewrites []PathRewrite `json:"prefiller-path-rewrites,omitempty"`
}

// Options holds the CLI-facing configuration for the pd-sidecar proxy.
// It embeds Config which represents the complete processed runtime configuration.
// After Options.Complete(), the embedded Config is fully populated and ready to
// pass directly to NewProxy.
type Options struct {
	// Config holds the processed runtime configuration (populated by Complete()).
	// Fields with direct CLI flags are bound here via embedding; derived fields are set in Complete().
	Config

	// modelServerPort is the port the model server (vLLM, SGLang, etc.) is listening on; used to compute Config.DecoderURL in Complete().
	modelServerPort string
	// enableTLS is the list of stages to enable TLS for; used to compute Config.UseTLSFor* in Complete().
	enableTLS []string
	// tlsInsecureSkipVerify is the list of stages to skip TLS verification for; used to compute Config.InsecureSkipVerifyFor* in Complete().
	tlsInsecureSkipVerify []string
	tlsMinVersion         string
	tlsCipherSuites       []string
	// prefillerPathRewrites holds the --prefiller-path-rewrite values; parsed into Config.PrefillerPathRewrites in Complete().
	prefillerPathRewrites []string
	// inferencePool in namespace/name or name format; used to compute Config.InferencePoolNamespace/Name in Complete().
	inferencePool string

	loggingOptions      zap.Options // loggingOptions holds the zap logging configuration
	pflagSet            *pflag.FlagSet
	inlineConfiguration string
	fileConfiguration   string
}

var (
	// supportedKVConnectors defines all valid P/D KV connector types
	supportedKVConnectors = map[string]struct{}{
		constants.KVConnectorNIXLV2:        {},
		constants.KVConnectorSharedStorage: {},
		constants.KVConnectorSGLang:        {},
		constants.KVConnectorMooncake:      {},
		constants.KVConnectorOffloading:    {},
	}

	// supportedECConnectors defines all valid E/P EC connector types
	supportedECConnectors = map[string]struct{}{
		constants.ECExampleConnector:  {},
		constants.ECConnectorNIXL:     {},
		constants.ECConnectorMooncake: {},
	}

	// supportedTLSStages defines all valid stages for TLS configuration
	supportedTLSStages = map[string]struct{}{
		prefillStage: {},
		decodeStage:  {},
		encodeStage:  {},
	}

	supportedKVConnectorNamesStr = strings.Join([]string{constants.KVConnectorNIXLV2, constants.KVConnectorSharedStorage, constants.KVConnectorSGLang, constants.KVConnectorMooncake, constants.KVConnectorOffloading}, ", ")
	supportedECConnectorNamesStr = strings.Join([]string{constants.ECExampleConnector, constants.ECConnectorNIXL, constants.ECConnectorMooncake}, ", ")

	supportedTLSStageNamesStr = strings.Join([]string{prefillStage, decodeStage, encodeStage}, ", ")
)

// NewOptions returns a new Options struct initialized with default values.
func NewOptions() *Options {
	enablePrefillerSampling := false
	if val, err := strconv.ParseBool(os.Getenv(envEnablePrefillerSampling)); err == nil {
		enablePrefillerSampling = val
	}

	mooncakeBootstrapPort := defaultMooncakeBootstrapPort
	if portStr := os.Getenv(envMooncakeBootstrapPort); portStr != "" {
		if port, err := strconv.Atoi(portStr); err == nil {
			mooncakeBootstrapPort = port
		}
	}

	ecMooncakePort := defaultECMooncakePort
	if portStr := os.Getenv(envECMooncakePort); portStr != "" {
		if port, err := strconv.Atoi(portStr); err == nil {
			ecMooncakePort = port
		}
	}

	return &Options{
		Config: Config{
			Port:                    defaultPort,
			HealthPath:              defaultHealthPath,
			KVConnector:             constants.KVConnectorNIXLV2,
			DataParallelSize:        defaultDataParallelSize,
			SecureServing:           true,
			EnablePrefillerSampling: enablePrefillerSampling,
			MaxIdleConnsPerHost:     defaultMaxIdleConnsPerHost,
			PrefillMaxRetries:       0,
			PrefillRetryBackoff:     200 * time.Millisecond,
			MooncakeBootstrapPort:   mooncakeBootstrapPort,
			ECMooncakePort:          ecMooncakePort,
			ECMooncakePodIP:         os.Getenv("POD_IP"),
			PoolGroup:               routing.InferencePoolAPIGroup,
			DecodeChunkSize:         0,
			Tracing:                 false,
			// MoRI-IO defaults: off, preserving existing NIXLv2 behaviour.
			// Port defaults match vLLM's MoRI-IO connector defaults.
			MoRIIOWriteMode:           false,
			MoRIIODecodeNotifyPort:    61005,
			MoRIIODecodeHandshakePort: 6301,
			MoRIIODecodePodIP:         os.Getenv("POD_IP"),
			MoRIIOParallelDispatch:    false,

			MoRIIOParallelDecodeWaitTimeout: defaultMoRIIOParallelDecodeWaitTimeout,
			MoRIIOPrefillHandshakePort:      6301,
			MoRIIOPrefillNotifyPort:         61005,
			MoRIIOTPSize:                    1,
			MoRIIODPSize:                    1,
			// Wide-EP multi-pod: empty disables fan-out (single-pod fallback).
			MoRIIORemoteHosts: nil,
			MoRIIODPSizeLocal: 0,
			MoRIIODecodeHosts: nil,

			BidirectionalSessionHeader: defaultBidirectionalSessionHeader,
			BidirectionalCacheSize:     defaultBidirectionalCacheSize,
			BidirectionalCacheTTL:      defaultBidirectionalCacheTTL,
			PodName:                    os.Getenv(envPodName),
			PodNamespace:               os.Getenv(envPodNamespace),
		},
		modelServerPort: defaultModelServerPort,
		inferencePool:   os.Getenv(envInferencePool),
	}
}

// AddFlags binds the Options fields to command-line flags on the given FlagSet.
// It also sets up zap logging flags and integrates Go flags with pflag.
func (opts *Options) AddFlags(fs *pflag.FlagSet) {
	if opts.pflagSet == nil {
		opts.pflagSet = fs
	}
	goFlagSet := flag.NewFlagSet("goFlagSet", flag.ContinueOnError)
	// Add logging flags to the standard flag set
	opts.loggingOptions.BindFlags(goFlagSet)
	// Add Go flags to pflag (for zap options compatibility)
	fs.AddGoFlagSet(goFlagSet)
	fs.StringVar(&opts.Port, port, opts.Port, "the port the sidecar is listening on")
	fs.StringVar(&opts.HealthPath, healthPath, opts.HealthPath,
		"HTTP path for the sidecar's own GET/HEAD health check (200 OK). "+
			"Setting a path other than /health (e.g. /proxy/health) lets GET/HEAD /health pass through to the local decoder model server. "+
			"Do not use a path the model server serves, such as /metrics, which the sidecar would then answer instead. "+
			"When changed, update any Kubernetes probes on the sidecar container to match.")
	fs.StringVar(&opts.modelServerPort, modelServerPort, opts.modelServerPort,
		fmt.Sprintf("the port the model server is listening on (default %s)", defaultModelServerPort))
	fs.IntVar(&opts.DataParallelSize, dataParallelSize, opts.DataParallelSize, "the model server's data-parallel size")
	fs.StringVar(&opts.KVConnector, kvConnector, opts.KVConnector,
		"the KV protocol between prefiller and decoder. Supported: "+supportedKVConnectorNamesStr)
	fs.StringVar(&opts.ECConnector, ecConnector, opts.ECConnector,
		"the EC protocol between encoder and prefiller (for EPD mode). Supported: "+supportedECConnectorNamesStr+". Leave empty to skip encoder stage.")
	fs.IntVar(&opts.MooncakeBootstrapPort, mooncakeBootstrapPortFlag, opts.MooncakeBootstrapPort,
		"the port used to query the Mooncake bootstrap endpoint on prefill pods (only used with --kv-connector=mooncake)")
	fs.IntVar(&opts.ECMooncakePort, ecMooncakePortFlag, opts.ECMooncakePort,
		"the ec_port the EC consumer (prefiller, or the local decoder without a prefiller) listens on for Mooncake EC control (only used with --ec-connector=ec-mooncake)")
	fs.StringVar(&opts.ECMooncakePodIP, ecMooncakePodIPFlag, opts.ECMooncakePodIP,
		"the local decoder's address reachable from encoder pods, named to encoders as the EC consumer when a request has no prefiller. Defaults to the POD_IP env var (only used with --ec-connector=ec-mooncake)")
	fs.BoolVar(&opts.ForwardPromptTokenIDs, forwardPromptTokenIDs, opts.ForwardPromptTokenIDs,
		"Carry kv_transfer_params.prompt_token_ids onto prefill and decode requests. Only enable behind a gateway running the forward-prompt-token-ids EPP plugin.")
	fs.BoolVar(&opts.EnableP2PPull, enableP2PPull, opts.EnableP2PPull,
		"declare the OffloadingConnector P2P tier available for cached-prefix pulls when the PD connector is NIXL, i.e. engines run MultiConnector(NixlConnector + OffloadingConnector). Rejected with any other --kv-connector; offloading provides the tier natively without this flag.")
	fs.BoolVar(&opts.SecureServing, secureServing, opts.SecureServing, "Serve the listener over TLS.")
	fs.BoolVar(&opts.SecureServing, secureProxy, opts.SecureServing, "Deprecated: use --secure-serving instead.")
	_ = fs.MarkDeprecated(secureProxy, "use --secure-serving instead")
	fs.StringVar(&opts.CertPath, certPath, opts.CertPath, "Directory with tls.crt and tls.key for secure serving. Empty generates a self-signed certificate, which is only suitable for testing.")
	fs.BoolVar(&opts.EnableSSRFProtection, enableSSRFProtection, opts.EnableSSRFProtection, "enable SSRF protection using InferencePool allowlisting")
	fs.BoolVar(&opts.EnablePrefillerSampling, enablePrefillerSampling, opts.EnablePrefillerSampling, "if true, the target prefill instance will be selected randomly from among the provided prefill host values")
	fs.StringVar(&opts.PoolGroup, poolGroup, opts.PoolGroup,
		"Kubernetes resource group of the InferencePool this sidecar is associated with. "+
			"Only `inference.networking.k8s.io` is currently supported.")
	fs.IntVar(&opts.DecodeChunkSize, decodeChunkSize, opts.DecodeChunkSize, "Deprecated: chunked decode will be removed in a future release. Enables chunked decode mode when > 0; value is the token budget per chunk. For best performance should be a multiple of the block size.")
	fs.BoolVar(&opts.Tracing, tracingFlag, opts.Tracing, "Enable OpenTelemetry tracing")
	fs.BoolVar(&opts.EnableToolCallingTelemetry, toolCallingTelemetryFlag, opts.EnableToolCallingTelemetry, "Enable tool-calling request telemetry")
	fs.IntVar(&opts.MetricsPort, metricsPort, opts.MetricsPort, "Port for the Prometheus /metrics endpoint (exposes the moriio_dns_* and llm_d_disagg_sidecar_* counters). 0 (the default) disables it. Takes precedence over the MORIIO_METRICS_ADDR env var.")
	fs.StringVar(&opts.MetricsCertDir, metricsCertDir, opts.MetricsCertDir, "Directory with tls.crt and tls.key for the metrics endpoint. Empty serves metrics over plain HTTP. Independent of --secure-serving and --cert-path, which apply to the serving listener.")

	fs.BoolVar(&opts.BidirectionalKVXfer, enableBidirectionalKVXfer, opts.BidirectionalKVXfer,
		"let the prefill engine read a conversation's KV blocks from the decode engine that served its previous turn instead of recomputing the history. "+
			"Applies to Chat Completions with --kv-connector=nixlv2 against engines running NIXL with bidirectional_kv_xfer. "+
			"Requires POD_NAME and POD_NAMESPACE (downward API) and the EPP session-affinity encoded-endpoint token on requests. See docs/disaggregation.md.")
	fs.StringVar(&opts.BidirectionalSessionHeader, bidirectionalSessionHeader, opts.BidirectionalSessionHeader,
		"request header carrying the EPP session token; must match the session-affinity plugin's header (only used with --enable-bidirectional-kv-xfer)")
	fs.IntVar(&opts.BidirectionalCacheSize, bidirectionalCacheSize, opts.BidirectionalCacheSize,
		"maximum number of conversation turns whose decode-side KV blocks are kept for a follow-up request (only used with --enable-bidirectional-kv-xfer)")
	fs.DurationVar(&opts.BidirectionalCacheTTL, bidirectionalCacheTTL, opts.BidirectionalCacheTTL,
		"how long a conversation turn's decode-side KV blocks stay usable; must stay below the engine's decoder_kv_blocks_ttl (only used with --enable-bidirectional-kv-xfer)")

	// MoRI-IO WRITE-mode flags. Only meaningful with --kv-connector=nixlv2
	// against vLLM engines running MoRI-IO in WRITE mode.
	fs.BoolVar(&opts.MoRIIOWriteMode, "moriio-write-mode", opts.MoRIIOWriteMode,
		"Enable MoRI-IO WRITE-mode passthrough in kv_transfer_params. Requires --kv-connector=nixlv2.")
	fs.IntVar(&opts.MoRIIODecodeNotifyPort, "moriio-decode-notify-port", opts.MoRIIODecodeNotifyPort,
		"Base MoRI-IO notify port on the decode pod.")
	fs.StringVar(&opts.MoRIIODecodePodIP, "moriio-local-pod-ip", opts.MoRIIODecodePodIP,
		"Decode pod's routable address, used as the prefill request's remote_host. "+
			"A Kubernetes DNS name (e.g., 'pod-name.namespace.svc.cluster.local') "+
			"is resolved to an IP at startup; a literal IP is used as-is. "+
			"Defaults to the POD_IP env var. Required with --moriio-write-mode.")
	fs.IntVar(&opts.MoRIIODecodeHandshakePort, "moriio-decode-handshake-port", opts.MoRIIODecodeHandshakePort,
		"Base MoRI-IO handshake port on the decode pod.")

	// Concurrent-dispatch flags: synthesise decode's kv_transfer_params from
	// config so prefill and decode dispatch can overlap.
	fs.BoolVar(&opts.MoRIIOParallelDispatch, "moriio-parallel-dispatch", opts.MoRIIOParallelDispatch,
		"Fire prefill and decode concurrently. OFF by default (serial dispatch via handleNIXLV2 is the SLA-safe path); opt-in only. Requires --moriio-write-mode.")
	fs.DurationVar(&opts.MoRIIOParallelDecodeWaitTimeout, "moriio-parallel-decode-wait-timeout", opts.MoRIIOParallelDecodeWaitTimeout,
		"Backstop timeout for parallel dispatch: how long decode may wait on the prefill outcome/KV before being cancelled so the request fails instead of hanging. Only used with --moriio-parallel-dispatch.")
	fs.IntVar(&opts.MoRIIOPrefillHandshakePort, "moriio-prefill-handshake-port", opts.MoRIIOPrefillHandshakePort,
		"Prefill pod's base MoRI-IO handshake port, used to build the decode request in parallel-dispatch mode.")
	fs.IntVar(&opts.MoRIIOPrefillNotifyPort, "moriio-prefill-notify-port", opts.MoRIIOPrefillNotifyPort,
		"Prefill pod's base MoRI-IO notify port.")
	fs.IntVar(&opts.MoRIIOTPSize, "moriio-tp-size", opts.MoRIIOTPSize,
		"Tensor-parallel size of the engines, echoed into kv_transfer_params[tp_size].")
	fs.IntVar(&opts.MoRIIODPSize, "moriio-dp-size", opts.MoRIIODPSize,
		"Data-parallel world size, emitted as kv_transfer_params[remote_dp_size] on both requests. "+
			"Set to the engine DP size for Wide-EP (TP=1, DP>1); default 1 leaves the wire unchanged.")

	// Wide-EP multi-pod fan-out. Optional: empty preserves single-pod behaviour.
	// remote_hosts carries the opposite side's pod DNS names (decode on the prefill
	// request and vice versa); dp-size-local maps a global DP rank to a pod via
	// pod_idx = dp_rank / dp_size_local.
	// DNS names are resolved to IPs at startup (LWS-compatible).
	fs.StringSliceVar(&opts.MoRIIORemoteHosts, "moriio-remote-hosts", opts.MoRIIORemoteHosts,
		"Wide-EP: comma-separated remote (prefill-side) pod hosts for per-DP-rank fan-out. "+
			"Kubernetes DNS names (e.g., 'pod-name.namespace.svc.cluster.local') "+
			"are resolved to IPs at startup; literal IPs are used as-is. "+
			"Pair with --moriio-dp-size-local.")
	fs.IntVar(&opts.MoRIIODPSizeLocal, "moriio-dp-size-local", opts.MoRIIODPSizeLocal,
		"Wide-EP: per-pod DP size used to map a global DP rank to a pod index. "+
			"Must satisfy --moriio-dp-size = dp-size-local * len(hosts).")
	fs.StringSliceVar(&opts.MoRIIODecodeHosts, "moriio-decode-hosts", opts.MoRIIODecodeHosts,
		"Wide-EP: comma-separated decode-side pod hosts, emitted as the prefill request's "+
			"remote_hosts. Kubernetes DNS names (e.g., 'pod-name.namespace.svc.cluster.local') "+
			"are resolved to IPs at startup; literal IPs are used as-is. "+
			"Pair with --moriio-dp-size-local.")

	fs.StringSliceVar(&opts.enableTLS, enableTLS, opts.enableTLS, "stages to enable TLS for. Supported: "+supportedTLSStageNamesStr+". Can be specified multiple times or as comma-separated values.")
	fs.StringSliceVar(&opts.tlsInsecureSkipVerify, tlsInsecureSkipVerify, opts.tlsInsecureSkipVerify, "stages to skip TLS verification for. Supported: "+supportedTLSStageNamesStr+". Can be specified multiple times or as comma-separated values.")
	fs.StringVar(&opts.tlsMinVersion, tlsMinVersion, opts.tlsMinVersion,
		"Minimum TLS version for secure serving (e.g., VersionTLS12, VersionTLS13). Empty uses VersionTLS12.")
	fs.StringSliceVar(&opts.tlsCipherSuites, tlsCipherSuites, opts.tlsCipherSuites,
		"Comma-separated list of TLS cipher suites for secure serving (Go crypto/tls names, e.g., TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256). Empty uses the crypto/tls default. Only effective for TLS 1.2 and below; TLS 1.3 cipher suites are not configurable.")
	fs.StringVar(&opts.inferencePool, inferencePool, opts.inferencePool, "InferencePool in namespace/name or name format (e.g., default/my-pool or my-pool). A single name implies the 'default' namespace. Can also use INFERENCE_POOL env var.")

	fs.IntVar(&opts.MaxIdleConnsPerHost, "max-idle-conns-per-host", opts.MaxIdleConnsPerHost, "max idle keep-alive connections per host for reverse proxy transports; set to at least the expected concurrency")
	fs.IntVar(&opts.PrefillMaxRetries, prefillMaxRetries, opts.PrefillMaxRetries, "max retry attempts when a prefill request fails with a 5xx error; 0 means no retries (default)")
	fs.DurationVar(&opts.PrefillRetryBackoff, prefillRetryBackoff, opts.PrefillRetryBackoff, "delay between prefill retry attempts")
	fs.DurationVar(&opts.PrefillTimeout, prefillTimeout, opts.PrefillTimeout, "timeout for the first prefill attempt and each retry separately; an attempt that times out before the response arrives is retried under --prefill-max-retries, and a timed-out last attempt answers 504; 0 means no timeout (default)")
	fs.DurationVar(&opts.DecodeHeaderTimeout, decodeHeaderTimeout, opts.DecodeHeaderTimeout, "timeout for the decoder's response headers on a streaming HTTP decode request of the nixlv2, shared-storage and offloading connectors; when it expires the sidecar cancels decode and answers 504; 0 means no timeout (default)")
	fs.StringArrayVar(&opts.prefillerPathRewrites, prefillerPathRewrite, opts.prefillerPathRewrites,
		"rewrite the path of prefill requests, as <exact|prefix>:<from>=<to>; repeat for more rules. "+
			"Rules apply in order and the first match wins, so list specific rules first. "+
			"exact matches only the path <from> and replaces it with <to>; prefix matches <from> and every path under it "+
			"(by path element, so /v1 does not match /v10) and replaces that prefix with <to>. "+
			"<from> and <to> are decoded paths: write them without percent-encoding, and without \"?\" or \"#\". "+
			"The query string is kept and decode requests are unchanged. "+
			"Example: --prefiller-path-rewrite=exact:/v1/chat/completions=/v1/projects/P/locations/L/endpoints/E/chat/completions")
	fs.StringVar(&opts.inlineConfiguration, inlineConfiguration, "", "Sidecar configuration in YAML provided as inline specification. Example `--configuration={port: 8085, model-server-port: 8203}. Inline configuration and file configuration are mutually exclusive.`")
	fs.StringVar(&opts.fileConfiguration, configurationFile, "", "Path to file which contains sidecar configuration in YAML. Example `--configuration-file=/etc/config/sidecar-config.yaml`. Inline configuration and file configuration are mutually exclusive.")
}

// validateStages checks if all stages in the slice are valid according to the supportedStages map
func validateStages(stages []string, supportedStages map[string]struct{}, flagName string) error {
	for _, stage := range stages {
		if _, ok := supportedStages[stage]; !ok {
			return fmt.Errorf("%s stages must be one of: %s", flagName, supportedTLSStageNamesStr)
		}
	}
	return nil
}

// Complete performs post-processing of parsed command-line arguments.
// It extracts YAML configuration (if provided), handles migration from deprecated flags,
// parses the InferencePool field, computes boolean TLS fields, and builds Config.DecoderURL.
// After Complete(), opts.Config is fully populated.
func (opts *Options) Complete() error {
	if err := opts.extractYAMLConfiguration(); err != nil {
		return err
	}

	// Parse inferencePool field (namespace/name or just name) into Config.
	if opts.inferencePool != "" {
		parts := strings.SplitN(opts.inferencePool, "/", 2)
		if len(parts) == 2 {
			opts.InferencePoolNamespace = parts[0]
			opts.InferencePoolName = parts[1]
		} else {
			opts.InferencePoolNamespace = "default"
			opts.InferencePoolName = parts[0]
		}
	}

	// Flag rules replace YAML rules (mergeYAMLConfiguration skips YAML when the flag is set).
	if len(opts.prefillerPathRewrites) > 0 {
		rules := make([]PathRewrite, 0, len(opts.prefillerPathRewrites))
		for _, v := range opts.prefillerPathRewrites {
			rule, err := parsePathRewrite(v)
			if err != nil {
				return fmt.Errorf("--%s: %w", prefillerPathRewrite, err)
			}
			rules = append(rules, rule)
		}
		opts.PrefillerPathRewrites = rules
	}

	// Compute Config TLS fields from stage slices
	opts.UseTLSForPrefiller = slices.Contains(opts.enableTLS, prefillStage)
	opts.UseTLSForDecoder = slices.Contains(opts.enableTLS, decodeStage)
	opts.UseTLSForEncoder = slices.Contains(opts.enableTLS, encodeStage)
	opts.InsecureSkipVerifyForPrefiller = slices.Contains(opts.tlsInsecureSkipVerify, prefillStage)
	opts.InsecureSkipVerifyForEncoder = slices.Contains(opts.tlsInsecureSkipVerify, encodeStage)
	opts.InsecureSkipVerifyForDecoder = slices.Contains(opts.tlsInsecureSkipVerify, decodeStage)
	version, err := tlsutil.ParseTLSVersion(opts.tlsMinVersion)
	if err != nil {
		return err
	}
	opts.TLSMinVersion = version
	suites, err := tlsutil.ParseCipherSuites(opts.tlsCipherSuites)
	if err != nil {
		return err
	}
	opts.TLSCipherSuites = suites

	// Compute Config.DecoderURL from modelServerPort and decoder TLS setting
	scheme := "http"
	if opts.UseTLSForDecoder {
		scheme = schemeHTTPS
	}
	opts.DecoderURL, err = url.Parse(scheme + "://localhost:" + opts.modelServerPort)
	if err != nil {
		return fmt.Errorf("failed to parse target URL: %w", err)
	}

	// MoRI-IO feature gate: when MoRIIOFeatureEnabled is false, reject ANY
	// --moriio-* flag at a non-default value. This keeps the feature fully
	// dormant until CI and production validation is complete. Even flags like
	// --moriio-dp-size > 1 can affect routing behavior (X-Data-Parallel-Rank
	// header) without WRITE mode, so all MoRI-IO flags must be blocked.
	if !MoRIIOFeatureEnabled && opts.hasMoRIIOFlagsSet() {
		return errors.New(
			"MoRI-IO WRITE-mode and Wide-EP features are not yet enabled in this release. " +
				"The --moriio-* flags are reserved for a future release candidate. " +
				"Please remove all --moriio-* flags, or wait for the " +
				"official feature release. See pkg/sidecar/proxy/MORIIO_README.md for details")
	}

	// WRITE mode without a routable decode pod IP makes prefill handshake with
	// itself and hang silently, so fail fast.
	if opts.MoRIIOWriteMode && opts.MoRIIODecodePodIP == "" {
		return errors.New(
			"--moriio-write-mode requires --moriio-local-pod-ip (or the POD_IP " +
				"env var) set to decode's routable pod IP")
	}

	// Concurrent dispatch needs the fields only WRITE mode synthesises.
	if opts.MoRIIOParallelDispatch && !opts.MoRIIOWriteMode {
		return errors.New("--moriio-parallel-dispatch requires --moriio-write-mode")
	}

	// Both requests share the same dp_size / dp_size_local contract; only the host
	// list differs.
	if err := validateWideEPHosts(
		"--moriio-remote-hosts", opts.MoRIIORemoteHosts,
		opts.MoRIIODPSize, opts.MoRIIODPSizeLocal); err != nil {
		return err
	}
	if err := validateWideEPHosts(
		"--moriio-decode-hosts", opts.MoRIIODecodeHosts,
		opts.MoRIIODPSize, opts.MoRIIODPSizeLocal); err != nil {
		return err
	}

	// Capture the ORIGINAL host specs before one-shot resolution rewrites the
	// resolved fields. The request-path hostResolver re-resolves these on a
	// short TTL so peer pod restarts (new IP) are eventually picked up. Literal
	// IPs stored here pass through the resolver unchanged.
	opts.MoRIIORemoteHostSpecs = append([]string(nil), opts.MoRIIORemoteHosts...)
	opts.MoRIIODecodeHostSpecs = append([]string(nil), opts.MoRIIODecodeHosts...)
	opts.MoRIIODecodePodIPSpec = opts.MoRIIODecodePodIP

	// LWS-compatible DNS resolution: resolve hostnames to IPs at startup. This
	// aligns with Kubernetes LeaderWorkerSet patterns where pod addresses are
	// DNS names (e.g., "moriio-prefill-0-0.namespace.svc"); a literal IP is
	// used as-is.
	resolvedRemote, remoteErr := resolveHostsToIPs(opts.MoRIIORemoteHosts)
	if remoteErr != nil {
		return fmt.Errorf("resolving --moriio-remote-hosts: %w", remoteErr)
	}
	opts.MoRIIORemoteHosts = resolvedRemote

	resolvedDecode, decodeErr := resolveHostsToIPs(opts.MoRIIODecodeHosts)
	if decodeErr != nil {
		return fmt.Errorf("resolving --moriio-decode-hosts: %w", decodeErr)
	}
	opts.MoRIIODecodeHosts = resolvedDecode

	// Single-host counterpart: --moriio-local-pod-ip is decode's advertised
	// remote_host on the prefill request. Resolve it the same way so it can be an
	// LWS DNS name (a literal IP passes through unchanged).
	if opts.MoRIIODecodePodIP != "" {
		resolved, podIPErr := resolveHostsToIPs([]string{opts.MoRIIODecodePodIP})
		if podIPErr != nil {
			return fmt.Errorf("resolving --moriio-local-pod-ip: %w", podIPErr)
		}
		opts.MoRIIODecodePodIP = resolved[0]
	}

	return nil
}

// hasMoRIIOFlagsSet returns true if any --moriio-* flag is set to a non-default
// value. Used by the dormant feature gate to reject any MoRI-IO configuration
// when the feature is not yet enabled.
func (opts *Options) hasMoRIIOFlagsSet() bool {
	// Behavioral flags that affect routing or wire shape
	if opts.MoRIIOWriteMode || opts.MoRIIOParallelDispatch {
		return true
	}
	// DP-size > 1 triggers X-Data-Parallel-Rank header even without WRITE mode
	if opts.MoRIIODPSize > 1 {
		return true
	}
	// Wide-EP multi-pod configuration
	if len(opts.MoRIIORemoteHosts) > 0 || len(opts.MoRIIODecodeHosts) > 0 {
		return true
	}
	if opts.MoRIIODPSizeLocal > 0 {
		return true
	}
	return false
}

// validateWideEPHosts checks the multi-pod fan-out invariants for one host
// list: dpLocal must divide dpSize and the host count must equal the pod count
// (dpSize / dpLocal), since vLLM indexes hosts[dp_rank / dpLocal]. A misconfig
// otherwise surfaces only as a cross-pod handshake that hangs, so it fails fast.
// Lists of 0 or 1 host are the single-pod case and pass unchecked.
func validateWideEPHosts(flag string, hosts []string, dpSize, dpLocal int) error {
	if len(hosts) <= 1 {
		return nil
	}
	if dpLocal <= 0 {
		return fmt.Errorf(
			"%s has %d entries but --moriio-dp-size-local is %d; "+
				"Wide-EP multi-pod requires dp-size-local > 0 so vLLM "+
				"can compute pod_idx = dp_rank / dp_size_local",
			flag, len(hosts), dpLocal)
	}
	if dpSize%dpLocal != 0 {
		return fmt.Errorf(
			"--moriio-dp-size (%d) must be divisible by "+
				"--moriio-dp-size-local (%d) for Wide-EP multi-pod (%s)",
			dpSize, dpLocal, flag)
	}
	if dpSize/dpLocal != len(hosts) {
		return fmt.Errorf(
			"%s has %d entries but dp-size/dp-size-local = %d; the "+
				"count of hosts must match the number of pods so the "+
				"per-rank pod_idx mapping covers every DP rank",
			flag, len(hosts), dpSize/dpLocal)
	}
	return nil
}

// resolveHostsToIPs resolves DNS names (e.g., "pod-name.namespace.svc") to IPs
// at startup, preferring IPv4. A literal IP (e.g., "10.0.0.1") is used as-is.
// Resolution happens once at startup.
func resolveHostsToIPs(hosts []string) ([]string, error) {
	if len(hosts) == 0 {
		return hosts, nil
	}
	resolved := make([]string, len(hosts))
	for i, host := range hosts {
		// A literal IP is used as-is (no lookup).
		if ip := net.ParseIP(host); ip != nil {
			resolved[i] = host
			continue
		}
		// Resolve DNS name to IP (IPv4-preferred)
		ip, err := resolveSingleHost(host)
		if err != nil {
			return nil, err
		}
		resolved[i] = ip
	}
	return resolved, nil
}

// resolveSingleHost resolves one DNS name to a single IP string, preferring
// IPv4 and falling back to the first returned address. Callers must handle raw
// IP passthrough before calling this. The lookup is bounded by a context
// timeout sourced from resolveTimeoutFromEnv() (default defaultResolveTimeout),
// the same bound the request-path resolver uses, so a slow or hanging resolver
// cannot stall startup indefinitely. Shares lookupIPv4Preferred with the
// request-path TTL resolver so both apply identical bounding and
// IPv4-preference semantics.
func resolveSingleHost(host string) (string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), resolveTimeoutFromEnv())
	defer cancel()
	return lookupIPv4Preferred(ctx, net.DefaultResolver.LookupIPAddr, host)
}

// Validate checks the Options for invalid or conflicting values.
// Complete must be called before Validate.
func (opts *Options) Validate() error {
	// Validate data parallel size
	if opts.DataParallelSize < 1 {
		return fmt.Errorf("--data-parallel-size must be a positive integer, got %d", opts.DataParallelSize)
	}

	port, err := strconv.Atoi(opts.Port)
	if err != nil {
		return fmt.Errorf("--port must be a valid integer, got %q", opts.Port)
	}
	if err := validatePortRange(port, opts.DataParallelSize); err != nil {
		return fmt.Errorf("--port %w", err)
	}

	if err := validateHealthPath(opts.HealthPath); err != nil {
		return fmt.Errorf("--%s: %w", healthPath, err)
	}

	portFlagName := "--" + modelServerPort
	msPort, err := strconv.Atoi(opts.modelServerPort)
	if err != nil {
		return fmt.Errorf("%s must be a valid integer, got %q", portFlagName, opts.modelServerPort)
	}
	if err := validatePortRange(msPort, opts.DataParallelSize); err != nil {
		return fmt.Errorf("%s %w", portFlagName, err)
	}

	// Validate KV connector
	if _, ok := supportedKVConnectors[opts.KVConnector]; !ok {
		return fmt.Errorf("--kv-connector must be one of: %s", supportedKVConnectorNamesStr)
	}

	// Validate EC connector if provided
	if opts.ECConnector != "" {
		if _, ok := supportedECConnectors[opts.ECConnector]; !ok {
			return fmt.Errorf("--ec-connector must be one of: %s", supportedECConnectorNamesStr)
		}
	}

	// Validate TLS stages
	if err := validateStages(opts.enableTLS, supportedTLSStages, "--enable-tls"); err != nil {
		return err
	}
	if err := validateStages(opts.tlsInsecureSkipVerify, supportedTLSStages, "--tls-insecure-skip-verify"); err != nil {
		return err
	}

	// Validate inferencePool format if provided
	if opts.inferencePool != "" {
		if strings.Count(opts.inferencePool, "/") > 1 {
			return errors.New("--inference-pool must be in format 'namespace/name' or 'name', not multiple slashes")
		}
		parts := strings.Split(opts.inferencePool, "/")
		for _, part := range parts {
			if part == "" {
				return errors.New("--inference-pool cannot have empty namespace or name")
			}
		}
	}

	// Validate prefill retry configuration
	if opts.PrefillMaxRetries > 0 && opts.PrefillRetryBackoff <= 0 {
		return fmt.Errorf("--prefill-retry-backoff must be positive when --prefill-max-retries > 0, got %v", opts.PrefillRetryBackoff)
	}
	if opts.PrefillTimeout < 0 {
		return fmt.Errorf("--prefill-timeout must be non-negative (0 means no timeout), got %v", opts.PrefillTimeout)
	}
	if opts.DecodeHeaderTimeout < 0 {
		return fmt.Errorf("--decode-header-timeout must be non-negative (0 means no timeout), got %v", opts.DecodeHeaderTimeout)
	}
	if err := validatePathRewrites(opts.PrefillerPathRewrites); err != nil {
		return fmt.Errorf("--%s: %w", prefillerPathRewrite, err)
	}

	// Validate chunked decode
	if opts.DecodeChunkSize < 0 {
		return fmt.Errorf("--decode-chunk-size must be a non-negative integer (0 disables chunked decode), got %d", opts.DecodeChunkSize)
	}

	// Validate mooncake bootstrap port
	if opts.MooncakeBootstrapPort < 1 || opts.MooncakeBootstrapPort > 65535 {
		return fmt.Errorf("--mooncake-bootstrap-port must be between 1 and 65535, got %d", opts.MooncakeBootstrapPort)
	}

	if opts.ECConnector == constants.ECConnectorMooncake {
		if opts.ECMooncakePort < 1 || opts.ECMooncakePort > 65535 {
			return fmt.Errorf("--ec-mooncake-port must be between 1 and 65535, got %d", opts.ECMooncakePort)
		}
		// vLLM offsets each DP rank's control port by data_parallel_index *
		// tensor_parallel_size, which the sidecar cannot derive.
		if opts.DataParallelSize > 1 {
			return fmt.Errorf("--ec-connector=%s does not support --data-parallel-size > 1, got %d",
				constants.ECConnectorMooncake, opts.DataParallelSize)
		}
	}

	// --enable-p2p-pull composes the OffloadingConnector P2P tier alongside NIXL
	// via MultiConnector; it is only meaningful with the NIXLv2 PD connector.
	// offloading already provides the tier natively and needs no flag.
	if opts.EnableP2PPull && opts.KVConnector != constants.KVConnectorNIXLV2 {
		return fmt.Errorf("--enable-p2p-pull requires --kv-connector=%s (got %q)", constants.KVConnectorNIXLV2, opts.KVConnector)
	}

	if opts.BidirectionalKVXfer {
		if opts.KVConnector != constants.KVConnectorNIXLV2 {
			return fmt.Errorf("--%s requires --%s=%s (got %q)", enableBidirectionalKVXfer, kvConnector, constants.KVConnectorNIXLV2, opts.KVConnector)
		}
		if opts.MoRIIOWriteMode {
			return fmt.Errorf("--%s is not supported with --moriio-write-mode", enableBidirectionalKVXfer)
		}
		if opts.DecodeChunkSize > 0 {
			return fmt.Errorf("--%s is not supported with --%s", enableBidirectionalKVXfer, decodeChunkSize)
		}
		if opts.PodName == "" || opts.PodNamespace == "" {
			return fmt.Errorf("--%s requires the %s and %s environment variables (Kubernetes downward API)", enableBidirectionalKVXfer, envPodName, envPodNamespace)
		}
		if opts.BidirectionalSessionHeader == "" {
			return fmt.Errorf("--%s must not be empty", bidirectionalSessionHeader)
		}
		if opts.BidirectionalCacheSize <= 0 {
			return fmt.Errorf("--%s must be positive, got %d", bidirectionalCacheSize, opts.BidirectionalCacheSize)
		}
		if opts.BidirectionalCacheTTL <= 0 {
			return fmt.Errorf("--%s must be positive, got %v", bidirectionalCacheTTL, opts.BidirectionalCacheTTL)
		}
	}

	// Validate SSRF protection requirements
	if opts.EnableSSRFProtection {
		if opts.InferencePoolNamespace == "" || opts.InferencePoolName == "" {
			return errors.New("--inference-pool flag or INFERENCE_POOL environment variable is required when --enable-ssrf-protection is true")
		}
	}

	return nil
}

func validateHealthPath(p string) error {
	if p == "" {
		return errors.New("must not be empty")
	}
	if !strings.HasPrefix(p, "/") {
		return fmt.Errorf("must start with '/', got %q", p)
	}
	if p == "/" {
		return errors.New("must not be '/' (would shadow all GET routes)")
	}
	if strings.IndexFunc(p, func(r rune) bool { return r <= ' ' || r == 0x7f }) >= 0 {
		return fmt.Errorf("must not contain whitespace or control characters, got %q", p)
	}
	if strings.ContainsAny(p, "?#{}%") {
		return fmt.Errorf("must be a plain path without '?', '#', '{', '}', or '%%', got %q", p)
	}
	if path.Clean(p) != p {
		return fmt.Errorf("must be a clean path without trailing '/' or dot segments, got %q", p)
	}
	if isInferencePath(p) {
		return fmt.Errorf("must not be an inference path the sidecar serves, got %q", p)
	}
	return nil
}

// isInferencePath reports whether p is an HTTP or gRPC path the sidecar
// registers for disaggregated inference. A GET on such a path passes through
// to the decoder, so the health check must not take it.
func isInferencePath(p string) bool {
	if slices.Contains(routing.PDHTTPPaths, p) || p == sglangapiv1.SglangService_Generate_FullMethodName {
		return true
	}
	_, ok := routing.PDVLLMGRPCMethods[p]
	return ok
}

func validatePortRange(startPort, rangeSize int) error {
	const maxPort = math.MaxUint16

	if rangeSize <= 0 || rangeSize >= maxPort {
		return errors.New("invalid port range")
	}

	if startPort < 1 || startPort > maxPort {
		return fmt.Errorf("start port %d is out of valid range [1, %d]", startPort, maxPort)
	}

	endPort := startPort + rangeSize - 1
	if endPort > maxPort {
		return fmt.Errorf("port range [%d, %d] exceeds maximum port value", startPort, endPort)
	}

	return nil
}

// NewLogger returns a logger configured from the Options logging flags with
// OpenTelemetry field names and severity fields.
func (opts *Options) NewLogger() logr.Logger {
	return logutil.NewLoggerWithOptions(
		"llm-d-router-disagg-sidecar",
		&opts.loggingOptions,
	)
}

// extractYAMLConfiguration extracts sidecar configuration (if provided)
// from `--configuration` and `--configuration-file` parameters
func (opts *Options) extractYAMLConfiguration() error {
	var yamlConfiguration yamlConfiguration
	var yamlData []byte
	var err error

	switch {
	case opts.inlineConfiguration != "" && opts.fileConfiguration != "":
		return fmt.Errorf("flags --%s and --%s are mutually exclusive", inlineConfiguration, configurationFile)

	case opts.inlineConfiguration != "":
		yamlData = []byte(opts.inlineConfiguration)

	case opts.fileConfiguration != "":
		yamlData, err = os.ReadFile(opts.fileConfiguration)
		if err != nil {
			return fmt.Errorf("failed to read sidecar configuration from file: %w", err)
		}
	}

	if yamlData == nil {
		return nil
	}

	// fail on unknown YAML fields
	if err := yaml.UnmarshalStrict(yamlData, &yamlConfiguration); err != nil {
		return fmt.Errorf("failed to unmarshal sidecar configuration: %w", err)
	}

	opts.mergeYAMLConfiguration(yamlConfiguration)
	return nil
}

// mergeYAMLConfiguration merges provided yamlConfiguration into Options struct,
// respecting precedence of command-line flags (i.e., YAML values are only applied if corresponding flag was not explicitly set by user)
func (opts *Options) mergeYAMLConfiguration(cfg yamlConfiguration) {
	if cfg.Port != 0 && !opts.isFlagSet(port) {
		opts.Port = strconv.Itoa(cfg.Port)
	}
	if cfg.HealthPath != "" && !opts.isFlagSet(healthPath) {
		opts.HealthPath = cfg.HealthPath
	}
	if cfg.ModelServerPort != 0 && !opts.isFlagSet(modelServerPort) {
		opts.modelServerPort = strconv.Itoa(cfg.ModelServerPort)
	}
	if cfg.MooncakeBootstrapPort != 0 && !opts.isFlagSet(mooncakeBootstrapPortFlag) {
		opts.MooncakeBootstrapPort = cfg.MooncakeBootstrapPort
	}
	if cfg.ECMooncakePort != 0 && !opts.isFlagSet(ecMooncakePortFlag) {
		opts.ECMooncakePort = cfg.ECMooncakePort
	}
	if cfg.ECMooncakePodIP != "" && !opts.isFlagSet(ecMooncakePodIPFlag) {
		opts.ECMooncakePodIP = cfg.ECMooncakePodIP
	}
	if cfg.DataParallelSize != 0 && !opts.isFlagSet(dataParallelSize) {
		opts.DataParallelSize = cfg.DataParallelSize
	}
	if cfg.MaxIdleConnsPerHost != 0 && !opts.isFlagSet(maxIdleConnsPerHost) {
		opts.MaxIdleConnsPerHost = cfg.MaxIdleConnsPerHost
	}

	if cfg.KVConnector != "" && !opts.isFlagSet(kvConnector) {
		opts.KVConnector = cfg.KVConnector
	}
	if cfg.ECConnector != "" && !opts.isFlagSet(ecConnector) {
		opts.ECConnector = cfg.ECConnector
	}

	if cfg.EnableSSRFProtection != nil && !opts.isFlagSet(enableSSRFProtection) {
		opts.EnableSSRFProtection = *cfg.EnableSSRFProtection
	}
	if cfg.EnablePrefillerSampling != nil && !opts.isFlagSet(enablePrefillerSampling) {
		opts.EnablePrefillerSampling = *cfg.EnablePrefillerSampling
	}
	if cfg.EnableP2PPull != nil && !opts.isFlagSet(enableP2PPull) {
		opts.EnableP2PPull = *cfg.EnableP2PPull
	}
	if cfg.ForwardPromptTokenIDs != nil && !opts.isFlagSet(forwardPromptTokenIDs) {
		opts.ForwardPromptTokenIDs = *cfg.ForwardPromptTokenIDs
	}

	if !opts.isSecureServingFlagSet() {
		switch {
		case cfg.SecureServing != nil:
			opts.SecureServing = *cfg.SecureServing
		case cfg.SecureProxy != nil:
			opts.SecureServing = *cfg.SecureProxy
		}
	}
	if cfg.CertPath != "" && !opts.isFlagSet(certPath) {
		opts.CertPath = cfg.CertPath
	}

	if len(cfg.EnableTLS) > 0 && !opts.isFlagSet(enableTLS) {
		opts.enableTLS = cfg.EnableTLS
	}
	if len(cfg.TLSInsecureSkipVerify) > 0 && !opts.isFlagSet(tlsInsecureSkipVerify) {
		opts.tlsInsecureSkipVerify = cfg.TLSInsecureSkipVerify
	}
	if cfg.TLSMinVersion != "" && !opts.isFlagSet(tlsMinVersion) {
		opts.tlsMinVersion = cfg.TLSMinVersion
	}
	if len(cfg.TLSCipherSuites) > 0 && !opts.isFlagSet(tlsCipherSuites) {
		opts.tlsCipherSuites = cfg.TLSCipherSuites
	}

	if cfg.InferencePool != "" && !opts.isFlagSet(inferencePool) {
		opts.inferencePool = cfg.InferencePool
	}
	if cfg.PoolGroup != "" && !opts.isFlagSet(poolGroup) {
		opts.PoolGroup = cfg.PoolGroup
	}
	if cfg.PrefillMaxRetries != nil && !opts.isFlagSet(prefillMaxRetries) {
		opts.PrefillMaxRetries = *cfg.PrefillMaxRetries
	}
	if cfg.PrefillRetryBackoff != "" && !opts.isFlagSet(prefillRetryBackoff) {
		d, err := time.ParseDuration(cfg.PrefillRetryBackoff)
		if err != nil {
			fmt.Fprintf(os.Stderr, "WARNING: ignoring invalid %s value %q: %v; using default %v\n",
				prefillRetryBackoff, cfg.PrefillRetryBackoff, err, opts.PrefillRetryBackoff)
		} else {
			opts.PrefillRetryBackoff = d
		}
	}
	if len(cfg.PrefillerPathRewrites) > 0 && !opts.isFlagSet(prefillerPathRewrite) {
		opts.PrefillerPathRewrites = cfg.PrefillerPathRewrites
	}
	if cfg.PrefillTimeout != "" && !opts.isFlagSet(prefillTimeout) {
		d, err := time.ParseDuration(cfg.PrefillTimeout)
		if err != nil {
			fmt.Fprintf(os.Stderr, "WARNING: ignoring invalid %s value %q: %v; using default %v\n",
				prefillTimeout, cfg.PrefillTimeout, err, opts.PrefillTimeout)
		} else {
			opts.PrefillTimeout = d
		}
	}
	if cfg.DecodeHeaderTimeout != "" && !opts.isFlagSet(decodeHeaderTimeout) {
		d, err := time.ParseDuration(cfg.DecodeHeaderTimeout)
		if err != nil {
			fmt.Fprintf(os.Stderr, "WARNING: ignoring invalid %s value %q: %v; using default %v\n",
				decodeHeaderTimeout, cfg.DecodeHeaderTimeout, err, opts.DecodeHeaderTimeout)
		} else {
			opts.DecodeHeaderTimeout = d
		}
	}
	if cfg.DecodeChunkSize != 0 && !opts.isFlagSet(decodeChunkSize) {
		opts.DecodeChunkSize = cfg.DecodeChunkSize
	}
	if cfg.MetricsPort != 0 && !opts.isFlagSet(metricsPort) {
		opts.MetricsPort = cfg.MetricsPort
	}
	if cfg.MetricsCertDir != "" && !opts.isFlagSet(metricsCertDir) {
		opts.MetricsCertDir = cfg.MetricsCertDir
	}
	if cfg.Tracing != nil && !opts.isFlagSet(tracingFlag) {
		opts.Tracing = *cfg.Tracing
	}
	if cfg.EnableToolCallingTelemetry != nil && !opts.isFlagSet(toolCallingTelemetryFlag) {
		opts.EnableToolCallingTelemetry = *cfg.EnableToolCallingTelemetry
	}
	if cfg.EnableBidirectionalKVXfer != nil && !opts.isFlagSet(enableBidirectionalKVXfer) {
		opts.BidirectionalKVXfer = *cfg.EnableBidirectionalKVXfer
	}
	if cfg.BidirectionalSessionHeader != "" && !opts.isFlagSet(bidirectionalSessionHeader) {
		opts.BidirectionalSessionHeader = cfg.BidirectionalSessionHeader
	}
	if cfg.BidirectionalCacheSize != 0 && !opts.isFlagSet(bidirectionalCacheSize) {
		opts.BidirectionalCacheSize = cfg.BidirectionalCacheSize
	}
	if cfg.BidirectionalCacheTTL != "" && !opts.isFlagSet(bidirectionalCacheTTL) {
		d, err := time.ParseDuration(cfg.BidirectionalCacheTTL)
		if err != nil {
			fmt.Fprintf(os.Stderr, "WARNING: ignoring invalid %s value %q: %v; using default %v\n",
				bidirectionalCacheTTL, cfg.BidirectionalCacheTTL, err, opts.BidirectionalCacheTTL)
		} else {
			opts.BidirectionalCacheTTL = d
		}
	}
}

func (opts *Options) isSecureServingFlagSet() bool {
	return opts.isFlagSet(secureServing) || opts.isFlagSet(secureProxy)
}

// isFlagSet returns true if flag was set by user
func (opts *Options) isFlagSet(parameter string) bool {
	if opts.pflagSet != nil {
		flag := opts.pflagSet.Lookup(parameter)
		if flag != nil && flag.Changed {
			return true
		}
	}
	return false
}
