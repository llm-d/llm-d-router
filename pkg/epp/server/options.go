/*
Copyright 2025 The Kubernetes Authors.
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
	"crypto/tls"
	"crypto/x509"
	"errors"
	"fmt"
	"math"
	"net"
	"net/netip"
	"os"
	"path/filepath"
	"runtime/debug"
	"strconv"
	"strings"
	"time"

	"github.com/spf13/pflag"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/client-go/tools/leaderelection"
	ctrl "sigs.k8s.io/controller-runtime"
	metricsserver "sigs.k8s.io/controller-runtime/pkg/metrics/server"

	tlsutil "github.com/llm-d/llm-d-router/internal/tls"
	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

const (
	DefaultGrpcPort               = 9002
	DefaultMaxRequestBodySize     = 32 << 20         // 32 MiB per-request body cap
	defaultRequestBodyMemoryLimit = 256 << 20        // 256 MiB fallback when GOMEMLIMIT is unset
	DefaultRequestBodyTimeout     = 60 * time.Second // total time allowed to receive a request body
	DefaultPoolNamespace          = "default"        // default when pool namespace is empty (CLI flag default is empty)
	DefaultDrainTimeout           = 30 * time.Second // graceful shutdown drain window
	// Leader election timings; these are the controller-runtime defaults.
	DefaultLeaseDuration      = 15 * time.Second
	DefaultRenewDeadline      = 10 * time.Second
	DefaultRetryPeriod        = 2 * time.Second
	MinRefreshMetricsInterval = 50 * time.Millisecond
)

// deprecatedMetricFlags lists metric flags that are superseded by engineConfigs
// in EndpointPickerConfig. They are rejected if explicitly set and suppressed from logs.
var deprecatedMetricFlags = map[string]struct{}{
	"total-queued-requests-metric":     {},
	"total-running-requests-metric":    {},
	"kv-cache-usage-percentage-metric": {},
	"lora-info-metric":                 {},
	"cache-info-metric":                {},
}

// IsDeprecatedMetricFlag reports whether the given flag name is a deprecated metric flag.
func IsDeprecatedMetricFlag(name string) bool {
	_, ok := deprecatedMetricFlags[name]
	return ok
}

// Options contains configuration values necessary to create and run the EPP.
type Options struct {
	//
	// ext_proc configuration.
	//
	GRPCPort                  uint16        // gRPC port used for communicating with Envoy proxy.
	EnableLeaderElection      bool          // Enables leader election for high availability
	LeaseName                 string        // Leader election Lease name; empty derives epp-<pool-namespace>-<pool-name>.llm-d.ai.
	LeaseDuration             time.Duration // How long a standby waits after the last renewal before it takes the lease.
	RenewDeadline             time.Duration // How long the leader retries a failed renewal before it gives up leadership.
	RetryPeriod               time.Duration // Wait between attempts to acquire or renew the lease.
	DrainTimeout              time.Duration // Graceful shutdown drain window; ext_proc keeps serving this long after SIGTERM.
	GRPCMaxRecvMsgSize        int           // Maximum size of a gRPC message to receive (parsed bytes).
	GRPCMaxSendMsgSize        int           // Maximum size of a gRPC message to send (parsed bytes).
	GRPCMaxRecvMsgSizeStr     string        // Raw string value from CLI flag for receive limit.
	GRPCMaxSendMsgSizeStr     string        // Raw string value from CLI flag for send limit.
	MaxRequestBodySize        int           // Maximum request body size in bytes; 0 means unlimited.
	MaxRequestBodySizeStr     string        // Raw string value from CLI flag for the request body limit.
	RequestBodyMemoryLimit    int64         // Shared EPP buffered request-body byte limit.
	RequestBodyMemoryLimitStr string        // Raw string value from CLI flag for the shared body budget.
	RequestBodyTimeout        time.Duration // Total time allowed to receive the request body; 0 disables it.
	//
	// InferencePool.
	//
	PoolGroup     string // Kubernetes resource group of the InferencePool this Endpoint Picker is associated with.
	PoolNamespace string // Namespace of the InferencePool this Endpoint Picker is associated with.
	PoolName      string // Name of the InferencePool this Endpoint Picker is associated with.
	//
	// Endpoints (in lieu of using an InferencePool for service discovery).
	//
	EndpointSelector            labels.Selector // Parsed selector to filter model server pods on. Set via --endpoint-selector flag and parsed in Complete().
	EndpointTargetPorts         []int           // Target ports of model server pods.
	DataParallelStartRankLabel  string          // Pod label holding the pod's index in a data-parallel group that spans pods.
	DisableEndpointSubsetFilter bool            // Disables respecting destination endpoint subset metadata in EPP.
	EmitEndpointScores          bool            // Enables emitting per-endpoint scheduler scores in the request-path dynamic metadata.
	//
	// MSP metrics scraping.
	//
	RefreshMetricsInterval           time.Duration // Interval to refresh metrics.
	RefreshPrometheusMetricsInterval time.Duration // Interval to flush Prometheus metrics.
	MetricsStalenessThreshold        time.Duration // Duration after which metrics are considered stale.
	TotalQueuedRequestsMetric        string        // Prometheus metric specification for the number of queued requests.
	TotalRunningRequestsMetric       string        // Prometheus metric specification for the number of running requests.
	KVCacheUsagePercentageMetric     string        // Prometheus metric specification for the fraction of KV-cache blocks currently in use.
	LoRAInfoMetric                   string        // Prometheus metric specification for the LoRA info metrics.
	CacheInfoMetric                  string        // Prometheus metric specification for the cache info metrics.
	//
	// Plugin state.
	//
	PluginStateStalenessThreshold time.Duration // Inactivity duration after which a request's plugin state is reaped.
	//
	// Diagnostics.
	//
	logging.LoggingOptions              // Logging configuration.
	Tracing                    bool     // Enables emitting traces.
	TraceBaggageKeys           []string // W3C Baggage keys recorded as attributes on the request span.
	EnableToolCallingTelemetry bool     // Enables tool-calling request and response telemetry.
	HealthChecking             bool     // Enables health checking.
	MetricsPort                uint16   // The metrics port exposed by EPP.
	MetricsBindAddress         string   // IP address the metrics server listens on. Empty listens on all interfaces.
	GRPCHealthPort             uint16   // The port used for gRPC liveness and readiness probes.
	EnablePprof                bool     // Enables pprof handlers.
	EnableEndpointsAPI         bool     // Serves the read-only endpoints API on the metrics server.
	CertPath                   string   // The path to the certificate for secure serving.
	EnableCertReload           bool     // Enables certificate reloading of the certificates specified in --cert-path.
	SecureServing              bool     // Enables secure serving.
	TLSMinVersion              string   // Minimum TLS version for secure serving (e.g., VersionTLS12, VersionTLS13).
	TLSCipherSuites            []string // TLS cipher suites (Go crypto/tls names). Only effective for TLS 1.2 and below.
	tlsMinVersionValue         uint16   // Parsed TLS min version value.
	tlsCipherSuiteValues       []uint16 // Parsed TLS cipher suite values.
	MetricsEndpointAuth        bool     // Enables authentication and authorization of the metrics endpoint.
	MetricsClientCAFile        string   // PEM CA that requires a verified client cert on the metrics endpoint.
	ClientCAFile               string   // PEM CA that requires a verified client cert on the serving listener.
	MetricsCertDir             string   // Directory with the metrics server certificates that enables metrics TLS.
	EnableGRPCStreamMetrics    bool     // Enables ext_proc gRPC stream metrics (in-flight gauge, hold duration, completions counter by code).
	// EnableRequestIDResponseHeader returns the resolved request ID to the client.
	EnableRequestIDResponseHeader bool
	// EnableTraceparentResponseHeader returns the request span's W3C trace context to
	// the client, which exposes trace IDs outside the cluster.
	EnableTraceparentResponseHeader bool
	// clientCAs is the CA pool parsed from ClientCAFile.
	clientCAs *x509.CertPool
	// FairnessIDMetricLabelLimit caps the number of distinct fairness_id label values recorded on metrics; values
	// beyond the cap collapse to a single overflow series, and 0 collapses all of them. default-flow and
	// operator-configured fairness IDs do not count against the cap. Bounds metric cardinality in deployments with
	// many distinct fairness IDs.
	FairnessIDMetricLabelLimit int
	// SchedulingDecisionsHistory is the number of recent scheduling decisions retained for
	// /debug/scheduling/recent. 0 disables the endpoint and decision collection.
	SchedulingDecisionsHistory int
	// SchedulingDecisionsTopEndpoints is the number of highest-scoring endpoints recorded per
	// profile in each retained decision.
	SchedulingDecisionsTopEndpoints int
	//
	// Configuration.
	//
	ConfigFile      string   // The path to the configuration file.
	ConfigText      string   // The configuration specified as text, in lieu of a file.
	WatchConfigFile bool     // Watches ConfigFile and reloads supported changes.
	ObjectivesFile  string   // Objectives (name, priority) loaded in file-discovery mode.
	FeatureGates    []string // Feature gates applied on top of the configuration's featureGates.

	AllowExperimentalPlugins bool // Allows loading of experimental Alpha plugins.
	ValidateConfig           bool // Validates the configuration and exits without starting the EPP.

	// internal
	fs                        *pflag.FlagSet // FlagSet used in AddFlags() and consulted in Validate()
	endpointSelectorStr       string         // Raw string from --endpoint-selector flag, parsed to EndpointSelector in Complete()
	defaultMaxRequestBodySize int            // Default MaxRequestBodySize chosen by NewOptions() so Complete() can adjust it when only request-body-memory-limit changes.
}

func defaultRequestBodyMemoryLimitBytes() int64 {
	if limit := debug.SetMemoryLimit(-1); limit > 0 && limit < math.MaxInt64 {
		if derived := limit / 16; derived > 0 {
			return derived
		}
		return 1
	}
	return defaultRequestBodyMemoryLimit
}

func defaultMaxRequestBodySizeForLimit(bodyLimit int64) int {
	if bodyLimit > 0 {
		if half := max(bodyLimit/2, 1); half < int64(DefaultMaxRequestBodySize) {
			return int(half)
		}
	}
	return DefaultMaxRequestBodySize
}

// NewOptions returns a new Options struct initialized with the default values.
func NewOptions() *Options {
	bodyLimit := defaultRequestBodyMemoryLimitBytes()
	maxBody := defaultMaxRequestBodySizeForLimit(bodyLimit)
	return &Options{ // "zero" values are no explicitly set
		GRPCPort:                         DefaultGrpcPort,
		MaxRequestBodySize:               maxBody,
		defaultMaxRequestBodySize:        maxBody,
		RequestBodyMemoryLimit:           bodyLimit,
		RequestBodyTimeout:               DefaultRequestBodyTimeout,
		DrainTimeout:                     DefaultDrainTimeout,
		LeaseDuration:                    DefaultLeaseDuration,
		RenewDeadline:                    DefaultRenewDeadline,
		RetryPeriod:                      DefaultRetryPeriod,
		PoolGroup:                        routing.InferencePoolAPIGroup,
		EndpointTargetPorts:              []int{},
		DisableEndpointSubsetFilter:      false,
		EmitEndpointScores:               false,
		RefreshMetricsInterval:           MinRefreshMetricsInterval,
		RefreshPrometheusMetricsInterval: 5 * time.Second,
		MetricsStalenessThreshold:        2 * time.Second,
		TotalQueuedRequestsMetric:        "vllm:num_requests_waiting",
		TotalRunningRequestsMetric:       "vllm:num_requests_running",
		KVCacheUsagePercentageMetric:     "vllm:kv_cache_usage_perc",
		LoRAInfoMetric:                   "vllm:lora_requests_info",
		CacheInfoMetric:                  "vllm:cache_config_info",
		PluginStateStalenessThreshold:    fwkplugin.DefaultStalenessThreshold,
		LoggingOptions:                   *logging.NewOptions(),
		Tracing:                          true,
		EnableRequestIDResponseHeader:    true,
		MetricsPort:                      9090,
		FairnessIDMetricLabelLimit:       metricsutil.DefaultFairnessIDLabelLimit,
		GRPCHealthPort:                   9003,
		EnablePprof:                      true,
		SchedulingDecisionsHistory:       0,
		SchedulingDecisionsTopEndpoints:  5,
		SecureServing:                    true,
		MetricsEndpointAuth:              true,
	}
}

func (opts *Options) AddFlags(fs *pflag.FlagSet) {
	if fs == nil {
		fs = pflag.CommandLine
	}
	opts.fs = fs

	fs.Uint16Var(&opts.GRPCPort, "grpc-port", opts.GRPCPort, "gRPC port used for communicating with Envoy proxy.")
	fs.BoolVar(&opts.EnableLeaderElection, "ha-enable-leader-election", opts.EnableLeaderElection,
		"Enables leader election for high availability. When enabled, readiness probes will only pass on the leader.")
	fs.StringVar(&opts.LeaseName, "ha-lease-name", opts.LeaseName,
		"Leader election: name of the Lease in the pool namespace. Defaults to epp-<pool-namespace>-<pool-name>.llm-d.ai. "+
			"A second EPP deployment for the same pool with its own lease can hold leadership while traffic moves to it.")
	fs.DurationVar(&opts.LeaseDuration, "ha-lease-duration", opts.LeaseDuration,
		"Leader election: how long a standby waits after the leader's last renewal before it takes the lease.")
	fs.DurationVar(&opts.RenewDeadline, "ha-renew-deadline", opts.RenewDeadline,
		"Leader election: how long the leader retries a failed lease renewal, for example against a slow API server, "+
			"before it gives up leadership. Must be shorter than ha-lease-duration.")
	fs.DurationVar(&opts.RetryPeriod, "ha-retry-period", opts.RetryPeriod,
		"Leader election: wait between attempts to acquire or renew the lease.")
	fs.DurationVar(&opts.DrainTimeout, "drain-timeout", opts.DrainTimeout,
		"Graceful shutdown drain window. On SIGTERM the EPP goes NotServing and releases its leader lease "+
			"immediately, then keeps serving ext_proc for this duration so in-flight and pre-DNS-refresh requests "+
			"are not rejected.")
	fs.StringVar(&opts.GRPCMaxRecvMsgSizeStr, "grpc-max-recv-msg-size", opts.GRPCMaxRecvMsgSizeStr, "Maximum size of a gRPC message to receive (e.g., 10MiB, 25MB).")
	fs.StringVar(&opts.GRPCMaxSendMsgSizeStr, "grpc-max-send-msg-size", opts.GRPCMaxSendMsgSizeStr, "Maximum size of a gRPC message to send (e.g., 10MiB, 25MB).")
	fs.StringVar(&opts.MaxRequestBodySizeStr, "max-request-body-size", opts.MaxRequestBodySizeStr,
		"Maximum size of a single request body (e.g., 32MiB, 100MB). Default: 32MiB (or half of request-body-memory-limit if smaller). "+
			"A larger body is rejected with 413. Set to 0 to disable the per-request cap.")
	fs.StringVar(&opts.RequestBodyMemoryLimitStr, "request-body-memory-limit", opts.RequestBodyMemoryLimitStr,
		"Maximum total buffered request body bytes held across concurrent streams. "+
			"Default: one sixteenth of GOMEMLIMIT, or 256MiB when GOMEMLIMIT is unset.")
	fs.DurationVar(&opts.RequestBodyTimeout, "request-body-timeout", opts.RequestBodyTimeout,
		"Reject a request with 408 when the full request body does not arrive within this duration, releasing buffered bytes. "+
			"Time after the body completes (queueing, scheduling, response) is not bounded. 0 disables the timeout.")
	fs.StringVar(&opts.PoolGroup, "pool-group", opts.PoolGroup,
		"Kubernetes resource group of the InferencePool this Endpoint Picker is associated with. "+
			"Only `inference.networking.k8s.io` is currently supported.")
	fs.StringVar(&opts.PoolNamespace, "pool-namespace", opts.PoolNamespace,
		"Namespace of the InferencePool this Endpoint Picker is associated with.")
	fs.StringVar(&opts.PoolName, "pool-name", opts.PoolName, "Name of the InferencePool this Endpoint Picker is associated with. "+
		"With file discovery or a Kubernetes-backed discovery plugin, a logical name for the lease, metrics and flow control scope; no InferencePool is read.")
	fs.StringVar(&opts.endpointSelectorStr, "endpoint-selector", opts.endpointSelectorStr,
		"Selector to filter model server pods on. "+
			"Supports Kubernetes label selector syntax: equality-based (e.g., 'app=vllm,env=prod'), "+
			"set-based (e.g., 'env in (prod,staging),tier!=frontend'), and existence (e.g., 'key,!deprecated').")
	fs.IntSliceVar(&opts.EndpointTargetPorts, "endpoint-target-ports", opts.EndpointTargetPorts, "Target ports of model server pods. "+
		"Format: a comma-separated list of numbers without whitespace (e.g., '3000,3001,3002').")
	fs.StringVar(&opts.DataParallelStartRankLabel, "data-parallel-start-rank-label", opts.DataParallelStartRankLabel,
		"Pod label holding the pod's index in a data-parallel group that spans pods, such as "+
			"leaderworkerset.sigs.k8s.io/worker-index. Pod k then serves global ranks k*N to k*N+N-1, where N is "+
			"the pod's rank count, and requests and metrics use the global rank. A pod with more than one rank "+
			"and no valid label gets no endpoints. vLLM's Python API server reads x-data-parallel-rank as a "+
			"pod-local index under hybrid or external load balancing, so this label requires the vLLM Rust frontend.")
	fs.BoolVar(&opts.DisableEndpointSubsetFilter, "disable-endpoint-subset-filter", opts.DisableEndpointSubsetFilter,
		"Disables respecting the destination endpoint subset metadata for dispatching requests in EPP.")
	_ = fs.MarkDeprecated("disable-endpoint-subset-filter",
		"endpoint subsetting is deprecated and will be removed; the flag will be removed with it")
	fs.BoolVar(&opts.EmitEndpointScores, "emit-endpoint-scores", opts.EmitEndpointScores,
		"Enables emitting the scheduler's per-endpoint scores in the request-path dynamic metadata under the "+
			"'x-gateway-destination-endpoint-scores' key of the 'envoy.lb' namespace.")
	fs.DurationVar(&opts.RefreshMetricsInterval, "refresh-metrics-interval", opts.RefreshMetricsInterval, "Interval to refresh metrics.")
	fs.DurationVar(&opts.RefreshPrometheusMetricsInterval, "refresh-prometheus-metrics-interval", opts.RefreshPrometheusMetricsInterval,
		"Interval to flush Prometheus metrics.")
	fs.DurationVar(&opts.MetricsStalenessThreshold, "metrics-staleness-threshold", opts.MetricsStalenessThreshold,
		"Duration after which metrics are considered stale. This is used to determine if an endpoint's metrics are fresh enough.")
	fs.StringVar(&opts.TotalQueuedRequestsMetric, "total-queued-requests-metric", opts.TotalQueuedRequestsMetric,
		"Prometheus metric for the number of queued requests.")
	_ = fs.MarkDeprecated("total-queued-requests-metric", "use engineConfigs in EndpointPickerConfig instead")
	fs.StringVar(&opts.TotalRunningRequestsMetric, "total-running-requests-metric", opts.TotalRunningRequestsMetric,
		"Prometheus metric for the number of running requests.")
	_ = fs.MarkDeprecated("total-running-requests-metric", "use engineConfigs in EndpointPickerConfig instead")
	fs.StringVar(&opts.KVCacheUsagePercentageMetric, "kv-cache-usage-percentage-metric", opts.KVCacheUsagePercentageMetric,
		"Prometheus metric for the fraction of KV-cache blocks currently in use (from 0 to 1).")
	_ = fs.MarkDeprecated("kv-cache-usage-percentage-metric", "use engineConfigs in EndpointPickerConfig instead")
	fs.StringVar(&opts.LoRAInfoMetric, "lora-info-metric", opts.LoRAInfoMetric,
		"Prometheus metric for the LoRA info metrics (must be in vLLM label format).")
	_ = fs.MarkDeprecated("lora-info-metric", "use engineConfigs in EndpointPickerConfig instead")
	fs.StringVar(&opts.CacheInfoMetric, "cache-info-metric", opts.CacheInfoMetric, "Prometheus metric for the cache info metrics.")
	_ = fs.MarkDeprecated("cache-info-metric", "use engineConfigs in EndpointPickerConfig instead")

	fs.DurationVar(&opts.PluginStateStalenessThreshold, "plugin-state-staleness-threshold", opts.PluginStateStalenessThreshold,
		"Inactivity duration after which a request's plugin state (e.g. in-flight load accounting) is reaped. "+
			"Set this above the maximum expected request duration to avoid releasing in-flight accounting for long-running requests.")

	opts.LoggingOptions.AddFlags(fs) // Add logging flags.

	fs.BoolVar(&opts.Tracing, "tracing", opts.Tracing, "Enables emitting traces.")
	fs.StringSliceVar(&opts.TraceBaggageKeys, "trace-baggage-keys", opts.TraceBaggageKeys,
		"Comma-separated W3C Baggage keys to record as attributes on the request span, each named after its key. "+
			"Baggage is set by the client, so list only keys that are safe to export. Empty records none.")
	fs.BoolVar(&opts.EnableToolCallingTelemetry, "enable-tool-calling-telemetry", opts.EnableToolCallingTelemetry, "Enable tool-calling request and response telemetry.")
	fs.BoolVar(&opts.EnableRequestIDResponseHeader, "enable-request-id-response-header", opts.EnableRequestIDResponseHeader,
		"Return the resolved x-request-id to the client, so a reported request can be found in the EPP logs and traces.")
	fs.BoolVar(&opts.EnableTraceparentResponseHeader, "enable-traceparent-response-header", opts.EnableTraceparentResponseHeader,
		"Return the request span's W3C traceparent to the client. This exposes trace IDs outside the cluster.")
	fs.BoolVar(&opts.HealthChecking, "health-checking", opts.HealthChecking, "Enables health checking.")
	fs.Uint16Var(&opts.MetricsPort, "metrics-port", opts.MetricsPort, "The metrics port exposed by EPP.")
	fs.StringVar(&opts.MetricsBindAddress, "metrics-bind-address", opts.MetricsBindAddress,
		"IP address the metrics server listens on, with the port from --metrics-port. Empty listens on all interfaces.")
	fs.Uint16Var(&opts.GRPCHealthPort, "grpc-health-port", opts.GRPCHealthPort,
		"The port used for gRPC liveness and readiness probes.")
	fs.BoolVar(&opts.EnablePprof, "enable-pprof", opts.EnablePprof,
		"Enables pprof handlers. Defaults to true. Set to false to disable pprof handlers.")
	fs.BoolVar(&opts.EnableEndpointsAPI, "enable-endpoints-api", opts.EnableEndpointsAPI,
		"Serves a read-only list of the pool's endpoints and their labels at "+EndpointsAPIPath+" on the metrics server. Defaults to false.")
	fs.IntVar(&opts.SchedulingDecisionsHistory, "scheduling-decisions-history", opts.SchedulingDecisionsHistory,
		"Number of recent scheduling decisions retained for the /debug/scheduling/recent endpoint. "+
			"0 disables the endpoint and decision collection. Defaults to 0.")
	fs.IntVar(&opts.SchedulingDecisionsTopEndpoints, "scheduling-decisions-top-endpoints", opts.SchedulingDecisionsTopEndpoints,
		"Number of highest-scoring endpoints recorded per scheduler profile in each retained decision. "+
			"Only effective when scheduling-decisions-history is greater than 0. Defaults to 5.")
	fs.StringVar(&opts.CertPath, "cert-path", opts.CertPath,
		"Directory with tls.crt and tls.key for secure serving. Empty generates a self-signed certificate, which is only suitable for testing.")
	fs.BoolVar(&opts.EnableCertReload, "enable-cert-reload", opts.EnableCertReload,
		"Enables certificate reloading of the certificates specified in --cert-path.")
	fs.BoolVar(&opts.EnableGRPCStreamMetrics, "enable-grpc-stream-metrics", opts.EnableGRPCStreamMetrics,
		"Enables ext_proc gRPC stream metrics (in-flight gauge, hold-duration histogram, completions counter by code).")
	fs.IntVar(&opts.FairnessIDMetricLabelLimit, "fairness-id-metric-label-limit", opts.FairnessIDMetricLabelLimit,
		"Caps the number of distinct fairness_id label values recorded on metrics; values beyond the cap collapse to a "+
			"single overflow series, and 0 collapses all of them. default-flow and operator-configured fairness IDs "+
			"do not count against the cap. "+
			"Bounds metric cardinality with many distinct fairness IDs.")
	fs.BoolVar(&opts.SecureServing, "secure-serving", opts.SecureServing, "Serve the listener over TLS.")
	fs.StringVar(&opts.TLSMinVersion, "tls-min-version", opts.TLSMinVersion,
		"Minimum TLS version for secure serving (e.g., VersionTLS12, VersionTLS13). Empty uses VersionTLS12.")
	fs.StringSliceVar(&opts.TLSCipherSuites, "tls-cipher-suites", opts.TLSCipherSuites,
		"Comma-separated list of TLS cipher suites for secure serving (Go crypto/tls names, e.g., TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256). Empty uses the crypto/tls default. Only effective for TLS 1.2 and below; TLS 1.3 cipher suites are not configurable.")
	fs.BoolVar(&opts.MetricsEndpointAuth, "metrics-endpoint-auth", opts.MetricsEndpointAuth,
		"Enables authentication and authorization of the metrics endpoint.")
	fs.StringVar(&opts.MetricsClientCAFile, "metrics-client-ca-file", opts.MetricsClientCAFile,
		"PEM CA for metrics mTLS: require verified client certs.")
	fs.StringVar(&opts.ClientCAFile, "client-ca-file", opts.ClientCAFile,
		"PEM CA for mTLS on the serving listener: require a verified client certificate from the gateway. Requires --secure-serving.")
	fs.StringVar(&opts.MetricsCertDir, "metrics-cert-dir", opts.MetricsCertDir,
		"Directory with tls.crt and tls.key for the metrics endpoint. Empty serves metrics over plain HTTP. Independent of --secure-serving and --cert-path, which apply to the serving listener.")
	fs.StringVar(&opts.ConfigFile, "config-file", opts.ConfigFile, "The path to the configuration file.")
	fs.StringVar(&opts.ConfigText, "config-text", opts.ConfigText, "The configuration specified as text, in lieu of a file.")
	fs.StringVar(&opts.ObjectivesFile, "objectives-file", opts.ObjectivesFile,
		"YAML file of objectives (name, priority) loaded at startup. File-discovery mode only.")
	fs.BoolVar(&opts.WatchConfigFile, "watch-config-file", opts.WatchConfigFile, "Watches --config-file and reloads supported scheduling profile changes.")
	fs.StringSliceVar(&opts.FeatureGates, "feature-gates", opts.FeatureGates,
		"Comma-separated list of feature gates to enable or disable, in kubelet style "+
			"(e.g., 'flowControl=true'). A bare name enables the gate. Applied after the "+
			"configuration's featureGates list, so these override entries set there.")
	fs.BoolVar(&opts.AllowExperimentalPlugins, "allow-experimental-plugins", opts.AllowExperimentalPlugins,
		"Allows loading of experimental Alpha plugins.")
	fs.BoolVar(&opts.ValidateConfig, "validate-config", opts.ValidateConfig,
		"Validate the configuration and exit, without connecting to Kubernetes or starting any server.")
}

func (opts *Options) Complete() error {
	if opts.endpointSelectorStr != "" {
		selector, err := labels.Parse(opts.endpointSelectorStr)
		if err != nil {
			return fmt.Errorf("invalid endpoint-selector %q: %w", opts.endpointSelectorStr, err)
		}
		opts.EndpointSelector = selector
	}

	opts.EndpointTargetPorts = removeDuplicatePorts(opts.EndpointTargetPorts)

	if opts.GRPCMaxRecvMsgSizeStr != "" {
		s := sanitizeSizeString(opts.GRPCMaxRecvMsgSizeStr)
		q, err := resource.ParseQuantity(s)
		if err != nil {
			return fmt.Errorf("invalid grpc-max-recv-msg-size: %w", err)
		}
		val, ok := q.AsInt64()
		if !ok {
			return fmt.Errorf("grpc-max-recv-msg-size overflows maximum supported size: %s", s)
		}
		if val < 0 {
			return fmt.Errorf("grpc-max-recv-msg-size must be non-negative, got %d", val)
		}
		if val > int64(math.MaxInt) {
			return fmt.Errorf("grpc-max-recv-msg-size overflows int: %d", val)
		}
		opts.GRPCMaxRecvMsgSize = int(val)
	}
	if opts.GRPCMaxSendMsgSizeStr != "" {
		s := sanitizeSizeString(opts.GRPCMaxSendMsgSizeStr)
		q, err := resource.ParseQuantity(s)
		if err != nil {
			return fmt.Errorf("invalid grpc-max-send-msg-size: %w", err)
		}
		val, ok := q.AsInt64()
		if !ok {
			return fmt.Errorf("grpc-max-send-msg-size overflows maximum supported size: %s", s)
		}
		if val < 0 {
			return fmt.Errorf("grpc-max-send-msg-size must be non-negative, got %d", val)
		}
		if val > int64(math.MaxInt) {
			return fmt.Errorf("grpc-max-send-msg-size overflows int: %d", val)
		}
		opts.GRPCMaxSendMsgSize = int(val)
	}
	if opts.MaxRequestBodySizeStr != "" {
		s := sanitizeSizeString(opts.MaxRequestBodySizeStr)
		q, err := resource.ParseQuantity(s)
		if err != nil {
			return fmt.Errorf("invalid max-request-body-size: %w", err)
		}
		val, ok := q.AsInt64()
		if !ok {
			return fmt.Errorf("max-request-body-size overflows maximum supported size: %s", s)
		}
		if val < 0 {
			return fmt.Errorf("max-request-body-size must be non-negative, got %d", val)
		}
		if val > int64(math.MaxInt) {
			return fmt.Errorf("max-request-body-size overflows int: %d", val)
		}
		opts.MaxRequestBodySize = int(val)
	}

	if opts.RequestBodyMemoryLimitStr != "" {
		s := sanitizeSizeString(opts.RequestBodyMemoryLimitStr)
		q, err := resource.ParseQuantity(s)
		if err != nil {
			return fmt.Errorf("invalid request-body-memory-limit: %w", err)
		}
		val, ok := q.AsInt64()
		if !ok || val <= 0 {
			return errors.New("request-body-memory-limit must be a positive integer number of bytes")
		}
		opts.RequestBodyMemoryLimit = val
	}
	if opts.MaxRequestBodySizeStr == "" && opts.MaxRequestBodySize == opts.defaultMaxRequestBodySize {
		opts.MaxRequestBodySize = defaultMaxRequestBodySizeForLimit(opts.RequestBodyMemoryLimit)
	}

	if opts.MetricsClientCAFile != "" {
		if _, err := os.Stat(opts.MetricsClientCAFile); err != nil {
			return fmt.Errorf("%w: %s: %v", errMetricsCertUnreadable, opts.MetricsClientCAFile, err)
		}
	}
	if opts.MetricsCertDir != "" {
		for _, name := range []string{"tls.crt", "tls.key"} {
			p := filepath.Join(opts.MetricsCertDir, name)
			if _, err := os.Stat(p); err != nil {
				return fmt.Errorf("%w: %s: %v", errMetricsCertUnreadable, p, err)
			}
		}
	}

	if opts.ClientCAFile != "" {
		caPEM, err := os.ReadFile(opts.ClientCAFile)
		if err != nil {
			return fmt.Errorf("%w %s: %v", errReadClientCA, opts.ClientCAFile, err)
		}
		pool := x509.NewCertPool()
		if !pool.AppendCertsFromPEM(caPEM) {
			return fmt.Errorf("%w: %s", errNoValidClientCA, opts.ClientCAFile)
		}
		opts.clientCAs = pool
	}

	v, err := tlsutil.ParseTLSVersion(opts.TLSMinVersion)
	if err != nil {
		return err
	}
	opts.tlsMinVersionValue = v
	suites, err := tlsutil.ParseCipherSuites(opts.TLSCipherSuites)
	if err != nil {
		return err
	}
	opts.tlsCipherSuiteValues = suites

	// Complete logging options.
	return opts.LoggingOptions.Complete()
}

var (
	errMetricsClientCARequiresCertDir = errors.New(`"metrics-client-ca-file" requires "metrics-cert-dir"`)
	errMetricsTLSWithoutAuth          = errors.New(`"metrics-cert-dir" enables metrics TLS without authentication; set "metrics-client-ca-file" or "metrics-endpoint-auth"`)
	errMetricsCertUnreadable          = errors.New("metrics TLS: cert file unreadable")
	errReadMetricsClientCA            = errors.New("reading metrics client CA")
	errNoValidMetricsCA               = errors.New("no valid CA certs in metrics client CA file")
	errClientCARequiresSecureServing  = errors.New(`"client-ca-file" requires "secure-serving"`)
	errReadClientCA                   = errors.New("reading client CA")
	errNoValidClientCA                = errors.New("no valid CA certs in client CA file")
)

// ConfigureMetricsTLS enables TLS, and optional client mTLS, on the metrics server.
func ConfigureMetricsTLS(opts *Options, mo *metricsserver.Options) error {
	if opts.MetricsCertDir == "" && opts.MetricsClientCAFile == "" {
		return nil
	}
	mo.SecureServing = true
	if opts.MetricsCertDir != "" {
		mo.CertDir = opts.MetricsCertDir
	}
	var clientCAs *x509.CertPool
	if opts.MetricsClientCAFile != "" {
		caPEM, err := os.ReadFile(opts.MetricsClientCAFile)
		if err != nil {
			return fmt.Errorf("%w %s: %v", errReadMetricsClientCA, opts.MetricsClientCAFile, err)
		}
		clientCAs = x509.NewCertPool()
		if !clientCAs.AppendCertsFromPEM(caPEM) {
			return fmt.Errorf("%w: %s", errNoValidMetricsCA, opts.MetricsClientCAFile)
		}
	}
	mo.TLSOpts = append(mo.TLSOpts, func(c *tls.Config) {
		c.MinVersion = tls.VersionTLS12
		if clientCAs != nil {
			c.ClientCAs = clientCAs
			c.ClientAuth = tls.RequireAndVerifyClientCert
		}
	})
	return nil
}

// MetricsAddr returns the address the metrics server listens on.
func (opts *Options) MetricsAddr() string {
	return net.JoinHostPort(opts.MetricsBindAddress, strconv.Itoa(int(opts.MetricsPort)))
}

func (opts *Options) Validate() error {
	if opts.MetricsBindAddress != "" {
		if _, err := netip.ParseAddr(opts.MetricsBindAddress); err != nil {
			return fmt.Errorf("invalid metrics-bind-address %q: must be an IP address without a port; set the port with --metrics-port", opts.MetricsBindAddress)
		}
	}
	// pool-name and endpoint-selector are checked on the Kubernetes discovery
	// path only; file discovery reads neither.
	if opts.EndpointSelector != nil {
		if len(opts.EndpointTargetPorts) == 0 || len(opts.EndpointTargetPorts) > 8 {
			return fmt.Errorf("flag %q should have length from 1 to 8", "endpoint-target-ports")
		}
		for _, port := range opts.EndpointTargetPorts { // valid port range
			if port < 1 || port > 65535 {
				return fmt.Errorf("invalid port number %d in %q", port, "endpoint-target-ports")
			}
		}
	}

	if opts.ConfigText != "" && opts.ConfigFile != "" {
		return fmt.Errorf("both the %q and %q flags cannot be set at the same time", "config-file", "config-text")
	}
	if opts.WatchConfigFile && opts.ConfigFile == "" {
		return fmt.Errorf("flag %q requires %q", "watch-config-file", "config-file")
	}

	if opts.SchedulingDecisionsHistory < 0 {
		return fmt.Errorf("flag %q must not be negative", "scheduling-decisions-history")
	}
	if opts.SchedulingDecisionsHistory > 0 && opts.SchedulingDecisionsTopEndpoints < 1 {
		return fmt.Errorf("flag %q must be at least 1 when decision history is enabled", "scheduling-decisions-top-endpoints")
	}

	if opts.MetricsClientCAFile != "" && opts.MetricsCertDir == "" {
		return errMetricsClientCARequiresCertDir
	}
	if opts.MetricsCertDir != "" && opts.MetricsClientCAFile == "" && !opts.MetricsEndpointAuth {
		return errMetricsTLSWithoutAuth
	}
	if opts.ClientCAFile != "" && !opts.SecureServing {
		return errClientCARequiresSecureServing
	}

	if opts.RefreshMetricsInterval < MinRefreshMetricsInterval {
		ctrl.Log.WithName("options").Info("Warning: refresh-metrics-interval below minimum, clamped",
			"requested", opts.RefreshMetricsInterval, "effective", MinRefreshMetricsInterval)
		opts.RefreshMetricsInterval = MinRefreshMetricsInterval
	}
	// client-go's leader elector rejects these at startup; report them as flag errors instead.
	if opts.EnableLeaderElection {
		if opts.RetryPeriod <= 0 {
			return fmt.Errorf("ha-retry-period must be positive, got %s", opts.RetryPeriod)
		}
		if opts.RenewDeadline <= time.Duration(leaderelection.JitterFactor*float64(opts.RetryPeriod)) {
			return fmt.Errorf("ha-renew-deadline (%s) must be greater than %.1f x ha-retry-period (%s)",
				opts.RenewDeadline, leaderelection.JitterFactor, opts.RetryPeriod)
		}
		if opts.LeaseDuration <= opts.RenewDeadline {
			return fmt.Errorf("ha-lease-duration (%s) must be greater than ha-renew-deadline (%s)",
				opts.LeaseDuration, opts.RenewDeadline)
		}
	}
	if opts.RefreshPrometheusMetricsInterval <= 0 {
		return fmt.Errorf("refresh-prometheus-metrics-interval must be positive, got %v", opts.RefreshPrometheusMetricsInterval)
	}
	if opts.GRPCMaxRecvMsgSize < 0 {
		return fmt.Errorf("grpc-max-recv-msg-size must be non-negative, got %d", opts.GRPCMaxRecvMsgSize)
	}
	if opts.GRPCMaxSendMsgSize < 0 {
		return fmt.Errorf("grpc-max-send-msg-size must be non-negative, got %d", opts.GRPCMaxSendMsgSize)
	}
	if opts.MaxRequestBodySize < 0 {
		return fmt.Errorf("max-request-body-size must be non-negative, got %d", opts.MaxRequestBodySize)
	}
	if opts.RequestBodyMemoryLimit <= 0 {
		return errors.New("request-body-memory-limit must be positive")
	}
	if opts.MaxRequestBodySize > 0 && int64(opts.MaxRequestBodySize) > opts.RequestBodyMemoryLimit {
		return fmt.Errorf("max-request-body-size (%d) must not exceed request-body-memory-limit (%d)",
			opts.MaxRequestBodySize, opts.RequestBodyMemoryLimit)
	}
	if opts.RequestBodyTimeout < 0 {
		return fmt.Errorf("request-body-timeout must be non-negative, got %s", opts.RequestBodyTimeout)
	}
	if opts.FairnessIDMetricLabelLimit < 0 {
		return fmt.Errorf("fairness-id-metric-label-limit must be non-negative, got %d", opts.FairnessIDMetricLabelLimit)
	}

	if opts.PluginStateStalenessThreshold <= 0 {
		return fmt.Errorf("plugin-state-staleness-threshold must be positive, got %v", opts.PluginStateStalenessThreshold)
	}
	if opts.PoolGroup != routing.InferencePoolAPIGroup {
		return fmt.Errorf("pool-group must be %q, got %q", routing.InferencePoolAPIGroup, opts.PoolGroup)
	}
	if opts.MetricsStalenessThreshold <= 0 {
		return fmt.Errorf("metrics-staleness-threshold must be positive, got %v", opts.MetricsStalenessThreshold)
	}

	// Validate deprecated metric flags are not explicitly set
	for flagName := range deprecatedMetricFlags {
		if f := opts.fs.Lookup(flagName); f != nil && f.Changed {
			return fmt.Errorf("flag %q is deprecated and cannot be used; configure metrics via engineConfigs in EndpointPickerConfig instead", flagName)
		}
	}

	// Validate logging options.
	return opts.LoggingOptions.Validate()
}

func sanitizeSizeString(s string) string {
	s = strings.TrimSpace(s)
	if len(s) > 1 && (s[len(s)-1] == 'B' || s[len(s)-1] == 'b') {
		return s[:len(s)-1]
	}
	return s
}

func removeDuplicatePorts(ports []int) []int {
	seen := sets.NewInt()
	unique := make([]int, 0, len(ports))

	for _, val := range ports {
		if !seen.Has(val) {
			unique = append(unique, val)
			seen.Insert(val)
		}
	}
	return unique
}

// TLSMinVersionValue returns the parsed uint16 TLS min version.
func (opts *Options) TLSMinVersionValue() uint16 {
	return opts.tlsMinVersionValue
}

// TLSCipherSuiteValues returns the parsed uint16 TLS cipher suite IDs.
func (opts *Options) TLSCipherSuiteValues() []uint16 {
	return opts.tlsCipherSuiteValues
}

// ClientCAPool returns the CA pool parsed from ClientCAFile, or nil when the
// serving listener does not require client certificates.
func (opts *Options) ClientCAPool() *x509.CertPool {
	return opts.clientCAs
}

// LeaderElectionOverride returns a controller manager option override that applies the lease
// name and timings. It is a no-op on the manager options when leader election is disabled.
func (opts *Options) LeaderElectionOverride() func(*ctrl.Options) {
	return func(o *ctrl.Options) {
		if !o.LeaderElection {
			return
		}
		if opts.LeaseName != "" {
			o.LeaderElectionID = opts.LeaseName
		}
		leaseDuration, renewDeadline, retryPeriod := opts.LeaseDuration, opts.RenewDeadline, opts.RetryPeriod
		o.LeaseDuration, o.RenewDeadline, o.RetryPeriod = &leaseDuration, &renewDeadline, &retryPeriod
	}
}
