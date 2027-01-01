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

package main

import (
	"bytes"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/netip"
	"os"
	"reflect"
	"strings"
	"time"

	"github.com/spf13/viper"
	"go.opentelemetry.io/contrib/instrumentation/net/http/otelhttp"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/apimachinery/pkg/labels"
	"sigs.k8s.io/controller-runtime/pkg/certwatcher"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/coordinator/common/sockopt"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	sourcehttp "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/http"
)

// routerConfig is the cmd/router configuration file. The log_level, tracing,
// server, and pipeline keys are those of the Coordinator; the server keys of
// routerServerConfig, backend, and epp are specific to cmd/router.
type routerConfig struct {
	coordinator *config.Config
	server      routerServerConfig
	backend     backendConfig
	engine      engine.Config
	// decisionsHistory and decisionsTopEndpoints size the recorder behind
	// /debug/scheduling/recent. Zero history disables it.
	decisionsHistory      int
	decisionsTopEndpoints int
	// schedulingCapture serves the scheduling capture endpoints.
	schedulingCapture bool
}

// routerServerConfig holds the server keys that cmd/router adds to the
// Coordinator server block. server.metrics_port and server.metrics_cert_dir
// configure the EPP metrics and admin server.
type routerServerConfig struct {
	MetricsBindAddress    string `mapstructure:"metrics_bind_address"`
	MetricsEndpointAuth   bool   `mapstructure:"metrics_endpoint_auth"`
	EnablePprof           bool   `mapstructure:"enable_pprof"`
	EnableEndpointsAPI    bool   `mapstructure:"enable_endpoints_api"`
	TrustForwardedHeaders bool   `mapstructure:"trust_forwarded_headers"`
	// Coordinator holds the server keys that config.Load reads.
	Coordinator map[string]any `mapstructure:",remain"`
}

// defaultBackendIdleConnTimeout is below vLLM's default HTTP keep-alive timeout
// (VLLM_HTTP_TIMEOUT_KEEP_ALIVE, 5s), so the router closes an idle connection
// before the pod closes it under a request.
const defaultBackendIdleConnTimeout = 4 * time.Second

// backendConfig configures the transport from cmd/router to the worker pods.
type backendConfig struct {
	Scheme              string        `mapstructure:"scheme"`
	Timeout             time.Duration `mapstructure:"timeout"`
	MaxIdleConns        int           `mapstructure:"max_idle_conns"`
	MaxIdleConnsPerHost int           `mapstructure:"max_idle_conns_per_host"`
	IdleConnTimeout     time.Duration `mapstructure:"idle_conn_timeout"`
	InsecureSkipVerify  bool          `mapstructure:"insecure_skip_verify"`
	CACertPath          string        `mapstructure:"ca_cert_path"`
	ClientCertPath      string        `mapstructure:"client_cert_path"`
	ClientKeyPath       string        `mapstructure:"client_key_path"`
}

// eppConfig maps the epp block onto engine.Config.
type eppConfig struct {
	ConfigFile                       string        `mapstructure:"config_file"`
	ConfigText                       string        `mapstructure:"config_text"`
	WatchConfigFile                  bool          `mapstructure:"watch_config_file"`
	ObjectivesFile                   string        `mapstructure:"objectives_file"`
	FeatureGates                     []string      `mapstructure:"feature_gates"`
	AllowExperimentalPlugins         bool          `mapstructure:"allow_experimental_plugins"`
	PoolNamespace                    string        `mapstructure:"pool_namespace"`
	PoolName                         string        `mapstructure:"pool_name"`
	EndpointSelector                 string        `mapstructure:"endpoint_selector"`
	EndpointTargetPorts              []int         `mapstructure:"endpoint_target_ports"`
	DataParallelStartRankLabel       string        `mapstructure:"data_parallel_start_rank_label"`
	DisableEndpointSubsetFilter      bool          `mapstructure:"disable_endpoint_subset_filter"`
	RefreshMetricsInterval           time.Duration `mapstructure:"refresh_metrics_interval"`
	RefreshPrometheusMetricsInterval time.Duration `mapstructure:"refresh_prometheus_metrics_interval"`
	MetricsStalenessThreshold        time.Duration `mapstructure:"metrics_staleness_threshold"`
	PluginStateStalenessThreshold    time.Duration `mapstructure:"plugin_state_staleness_threshold"`
	RequestBodyMemoryLimit           string        `mapstructure:"request_body_memory_limit"`
	EnableToolCallingTelemetry       bool          `mapstructure:"enable_tool_calling_telemetry"`
	TraceBaggageKeys                 []string      `mapstructure:"trace_baggage_keys"`
	EnableRequestIDResponseHeader    bool          `mapstructure:"enable_request_id_response_header"`
	EnableTraceparentResponseHeader  bool          `mapstructure:"enable_traceparent_response_header"`
	FairnessIDMetricLabelLimit       int           `mapstructure:"fairness_id_metric_label_limit"`
	SchedulingDecisionsHistory       int           `mapstructure:"scheduling_decisions_history"`
	SchedulingDecisionsTopEndpoints  int           `mapstructure:"scheduling_decisions_top_endpoints"`
	EnableSchedulingCapture          bool          `mapstructure:"enable_scheduling_capture"`
}

type routerFile struct {
	Server  routerServerConfig `mapstructure:"server"`
	Backend backendConfig      `mapstructure:"backend"`
	EPP     eppConfig          `mapstructure:"epp"`
	// Coordinator holds the top-level keys that config.Load reads.
	Coordinator map[string]any `mapstructure:",remain"`
}

// loadConfig reads the cmd/router configuration file at path. The Coordinator
// keys load through config.Load, so they keep its defaults and COORDINATOR_*
// environment overrides.
func loadConfig(path string) (*routerConfig, error) {
	v := viper.New()
	v.SetConfigFile(path)
	v.SetEnvPrefix("COORDINATOR")
	v.SetEnvKeyReplacer(strings.NewReplacer(".", "_"))
	routerKeys := []string{"backend", "epp"}
	// Unmarshal reads only keys viper knows about, and AutomaticEnv registers
	// none, so a key with no default needs a binding for its env override.
	for prefix, t := range map[string]reflect.Type{
		"server":  reflect.TypeFor[routerServerConfig](),
		"backend": reflect.TypeFor[backendConfig](),
		"epp":     reflect.TypeFor[eppConfig](),
	} {
		for i := range t.NumField() {
			if key := t.Field(i).Tag.Get("mapstructure"); !strings.HasPrefix(key, ",") {
				_ = v.BindEnv(prefix + "." + key)
				routerKeys = append(routerKeys, prefix+"."+key)
			}
		}
	}
	coord, err := config.Load(path, routerKeys...)
	if err != nil {
		return nil, err
	}
	data, err := os.ReadFile(path) //#nosec G304 -- operator-configured path
	if err != nil {
		return nil, fmt.Errorf("reading config: %w", err)
	}
	if err := v.ReadConfig(bytes.NewReader(data)); err != nil {
		return nil, fmt.Errorf("reading config: %w", err)
	}
	if err := config.PrepareSections(v, "server", "backend", "epp"); err != nil {
		return nil, err
	}
	// A misspelled backend or epp key fails here, any other in config.Load.
	if err := config.CheckKeys(data, &routerFile{}); err != nil {
		return nil, err
	}
	v.AutomaticEnv()
	// The address can come from COORDINATOR_GATEWAY_ADDRESS alone.
	if v.InConfig("gateway") || coord.Gateway.Address != "" {
		return nil, errors.New("gateway is not supported by cmd/router: the router dials the worker pods itself; configure backend instead")
	}
	if e := coord.Server.Loopback.Engine; e != "" && e != config.LoopbackEngineVLLM {
		return nil, fmt.Errorf("server.loopback.engine must be %q in cmd/router, got %q", config.LoopbackEngineVLLM, e)
	}

	def := engine.DefaultConfig()
	for key, value := range map[string]any{
		"server.metrics_endpoint_auth":            true,
		"backend.scheme":                          "http",
		"backend.timeout":                         60 * time.Second,
		"backend.max_idle_conns":                  1000,
		"backend.max_idle_conns_per_host":         100,
		"backend.idle_conn_timeout":               defaultBackendIdleConnTimeout,
		"epp.refresh_metrics_interval":            def.RefreshMetricsInterval,
		"epp.refresh_prometheus_metrics_interval": def.RefreshPrometheusMetricsInterval,
		"epp.metrics_staleness_threshold":         def.MetricsStalenessThreshold,
		"epp.plugin_state_staleness_threshold":    def.PluginStateStalenessThreshold,
		"epp.enable_request_id_response_header":   def.EnableRequestIDResponseHeader,
		"epp.fairness_id_metric_label_limit":      def.FairnessIDMetricLabelLimit,
		"epp.scheduling_decisions_top_endpoints":  5,
	} {
		v.SetDefault(key, value)
	}
	var file routerFile
	if err := v.Unmarshal(&file); err != nil {
		return nil, fmt.Errorf("unmarshalling config: %w", err)
	}

	if err := file.Backend.validate(); err != nil {
		return nil, err
	}
	if err := file.Server.validate(coord.Server.MetricsCertDir); err != nil {
		return nil, err
	}
	eng, err := file.EPP.engineConfig(def)
	if err != nil {
		return nil, err
	}
	size := min(int64(config.DefaultMaxRequestBodySize)*config.BytesPerMB, eng.RequestBodyMemoryLimit/2)
	if v.IsSet("server.max_request_body_size") {
		// The engine reads 0 as unlimited, the Coordinator as its default.
		if coord.Server.MaxRequestBodySize < 1 {
			return nil, fmt.Errorf("server.max_request_body_size must be positive, got %d", coord.Server.MaxRequestBodySize)
		}
		// A worker call can be larger than the client body, because
		// replace-media-urls inlines media after the Coordinator checks it.
		eng.MaxRequestBodySize = int(max(size, coord.Server.MaxRequestBodySize*config.BytesPerMB))
	} else {
		// The Coordinator limit is in whole MiB and rounds size down.
		if size < config.BytesPerMB {
			return nil, fmt.Errorf("epp.request_body_memory_limit of %d bytes leaves a request body limit under 1 MiB: set it to at least 2Mi", eng.RequestBodyMemoryLimit)
		}
		eng.MaxRequestBodySize = int(size)
		coord.Server.MaxRequestBodySize = size / config.BytesPerMB
	}
	if err := eng.Validate(); err != nil {
		return nil, fmt.Errorf("epp: %w", err)
	}
	if file.EPP.SchedulingDecisionsHistory < 0 {
		return nil, fmt.Errorf("epp.scheduling_decisions_history must be non-negative, got %d", file.EPP.SchedulingDecisionsHistory)
	}
	if file.EPP.SchedulingDecisionsHistory > 0 && file.EPP.SchedulingDecisionsTopEndpoints < 1 {
		return nil, fmt.Errorf("epp.scheduling_decisions_top_endpoints must be at least 1, got %d", file.EPP.SchedulingDecisionsTopEndpoints)
	}
	// The capture endpoints start and stop captures and serve request IDs.
	if file.EPP.EnableSchedulingCapture && !file.Server.MetricsEndpointAuth {
		return nil, errors.New("epp.enable_scheduling_capture requires server.metrics_endpoint_auth")
	}

	return &routerConfig{
		coordinator:           coord,
		server:                file.Server,
		backend:               file.Backend,
		engine:                eng,
		decisionsHistory:      file.EPP.SchedulingDecisionsHistory,
		decisionsTopEndpoints: file.EPP.SchedulingDecisionsTopEndpoints,
		schedulingCapture:     file.EPP.EnableSchedulingCapture,
	}, nil
}

// engineConfig maps e onto def. PoolNamespace falls back to the NAMESPACE
// environment variable, PodName comes from POD_NAME, and
// StartupConfigRevision from EPP_STARTUP_CONFIG_REVISION, as in cmd/epp.
func (e eppConfig) engineConfig(def engine.Config) (engine.Config, error) {
	cfg := def
	cfg.ConfigFile = e.ConfigFile
	cfg.ConfigText = e.ConfigText
	cfg.WatchConfigFile = e.WatchConfigFile
	cfg.ObjectivesFile = e.ObjectivesFile
	cfg.FeatureGates = e.FeatureGates
	cfg.AllowExperimentalPlugins = e.AllowExperimentalPlugins
	cfg.PoolNamespace = e.PoolNamespace
	if cfg.PoolNamespace == "" {
		cfg.PoolNamespace = os.Getenv("NAMESPACE")
	}
	cfg.PoolName = e.PoolName
	cfg.PodName = os.Getenv("POD_NAME")
	cfg.StartupConfigRevision = os.Getenv("EPP_STARTUP_CONFIG_REVISION")
	if e.EndpointSelector != "" {
		selector, err := labels.Parse(e.EndpointSelector)
		if err != nil {
			return cfg, fmt.Errorf("epp.endpoint_selector %q: %w", e.EndpointSelector, err)
		}
		cfg.EndpointSelector = selector
	}
	if e.EndpointTargetPorts != nil {
		cfg.EndpointTargetPorts = engine.RemoveDuplicatePorts(e.EndpointTargetPorts)
	}
	cfg.DataParallelStartRankLabel = e.DataParallelStartRankLabel
	cfg.DisableEndpointSubsetFilter = e.DisableEndpointSubsetFilter
	cfg.RefreshMetricsInterval = e.RefreshMetricsInterval
	cfg.RefreshPrometheusMetricsInterval = e.RefreshPrometheusMetricsInterval
	cfg.MetricsStalenessThreshold = e.MetricsStalenessThreshold
	cfg.PluginStateStalenessThreshold = e.PluginStateStalenessThreshold
	if e.RequestBodyMemoryLimit != "" {
		q, err := resource.ParseQuantity(engine.SanitizeSizeString(e.RequestBodyMemoryLimit))
		if err != nil {
			return cfg, fmt.Errorf("epp.request_body_memory_limit %q: %w", e.RequestBodyMemoryLimit, err)
		}
		// As in cmd/epp: Value would round "100m" up to one byte.
		limit, ok := q.AsInt64()
		if !ok || limit <= 0 {
			return cfg, fmt.Errorf("epp.request_body_memory_limit %q must be a positive whole number of bytes", e.RequestBodyMemoryLimit)
		}
		cfg.RequestBodyMemoryLimit = limit
	}
	cfg.EnableToolCallingTelemetry = e.EnableToolCallingTelemetry
	cfg.TraceBaggageKeys = e.TraceBaggageKeys
	cfg.EnableRequestIDResponseHeader = e.EnableRequestIDResponseHeader
	cfg.EnableTraceparentResponseHeader = e.EnableTraceparentResponseHeader
	cfg.FairnessIDMetricLabelLimit = e.FairnessIDMetricLabelLimit
	return cfg, nil
}

func (b backendConfig) validate() error {
	if b.Scheme != "http" && b.Scheme != "https" {
		return fmt.Errorf(`backend.scheme must be "http" or "https", got %q`, b.Scheme)
	}
	if b.Timeout < 0 {
		return fmt.Errorf("backend.timeout must be non-negative, got %s", b.Timeout)
	}
	if b.CACertPath != "" && b.Scheme != "https" {
		return fmt.Errorf(`backend.ca_cert_path requires backend.scheme "https", got %q`, b.Scheme)
	}
	if (b.ClientCertPath == "") != (b.ClientKeyPath == "") {
		return errors.New("backend.client_cert_path and backend.client_key_path must be set together")
	}
	if b.ClientCertPath != "" && b.Scheme != "https" {
		return fmt.Errorf(`backend.client_cert_path requires backend.scheme "https", got %q`, b.Scheme)
	}
	// A certificate rotation closes only idle connections; one in flight at the
	// rotation is closed by the idle timeout once it finishes.
	if b.ClientCertPath != "" && b.IdleConnTimeout <= 0 {
		return fmt.Errorf("backend.idle_conn_timeout must be positive when backend.client_cert_path is set, got %s", b.IdleConnTimeout)
	}
	return nil
}

// validate applies the metrics server checks of cmd/epp. certDir is
// server.metrics_cert_dir.
func (s routerServerConfig) validate(certDir string) error {
	if s.MetricsBindAddress != "" {
		if _, err := netip.ParseAddr(s.MetricsBindAddress); err != nil {
			return fmt.Errorf("server.metrics_bind_address %q must be an IP address without a port; set the port with server.metrics_port", s.MetricsBindAddress)
		}
	}
	if certDir != "" && !s.MetricsEndpointAuth {
		return errors.New("server.metrics_cert_dir requires server.metrics_endpoint_auth: TLS without authentication serves the admin handlers to any client")
	}
	return nil
}

// frontendTransport builds the transport to server.loopback.frontend_addr: the
// one cmd/coordinator uses, with the timeout and pool sizes of the backend
// block. It reaches the frontend over 127.0.0.1, without the engine, the trust
// token, or the TLS settings of the pods.
func (b backendConfig) frontendTransport() http.RoundTripper {
	return gateway.New(config.GatewayConfig{
		Timeout:             b.Timeout,
		MaxIdleConnsPerHost: b.MaxIdleConnsPerHost,
		IdleConnTimeout:     b.IdleConnTimeout,
	}).Transport()
}

// podTransport builds the transport that proxy.RoundTripper dials worker pods
// with. The response header timeout is left to proxy.Config.HeaderTimeout,
// which also covers admission and the flow-control queue wait. Proxy is nil
// so pod traffic never goes through HTTP(S)_PROXY. The returned certificate
// watcher is nil without a client certificate.
func (b backendConfig) podTransport() (http.RoundTripper, *certwatcher.CertWatcher, error) {
	t := &http.Transport{
		DialContext: (&net.Dialer{
			Timeout:   30 * time.Second,
			KeepAlive: 30 * time.Second,
			Control:   sockopt.Control,
		}).DialContext,
		MaxIdleConns:        b.MaxIdleConns,
		MaxIdleConnsPerHost: b.MaxIdleConnsPerHost,
		IdleConnTimeout:     b.IdleConnTimeout,
		ForceAttemptHTTP2:   true,
	}
	var rt http.RoundTripper
	var cw *certwatcher.CertWatcher
	if b.Scheme == "https" {
		var err error
		rt, cw, err = sourcehttp.TLSTransport(t, sourcehttp.TLSOptions{
			SkipVerify:     b.InsecureSkipVerify,
			CACertPath:     b.CACertPath,
			ClientCertPath: b.ClientCertPath,
			ClientKeyPath:  b.ClientKeyPath,
		})
		if err != nil {
			return nil, nil, fmt.Errorf("backend: %w", err)
		}
	} else {
		// Plaintext gRPC calls need h2c; HTTPS negotiates h2 through ALPN.
		rt = grpcframe.NewH2CAwareTransport(t)
	}
	// One client span per worker call, carrying the pod address.
	return otelhttp.NewTransport(rt), cw, nil
}
