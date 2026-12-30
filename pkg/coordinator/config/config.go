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

package config

import (
	"bytes"
	"errors"
	"fmt"
	"net"
	"net/netip"
	"os"
	"slices"
	"strings"
	"time"

	"github.com/go-viper/mapstructure/v2"
	"github.com/spf13/viper"
	"sigs.k8s.io/yaml"

	"github.com/llm-d/llm-d-router/pkg/common/request"
)

type Config struct {
	LogLevel int            `mapstructure:"log_level"`
	Tracing  bool           `mapstructure:"tracing"`
	Server   ServerConfig   `mapstructure:"server"`
	Gateway  GatewayConfig  `mapstructure:"gateway"`
	Pipeline PipelineConfig `mapstructure:"pipeline"`

	// DeprecatedKeys are keys set in the file or environment that have no
	// effect; main reports them at startup since this package has no logger.
	DeprecatedKeys []string `mapstructure:"-"`

	// DeprecatedAliases are deprecated keys set in the file or environment that
	// remain honored as compatibility aliases; main reports them at startup.
	DeprecatedAliases []DeprecatedAlias `mapstructure:"-"`
}

// DeprecatedAlias names a deprecated config key that is still honored and the
// replacement key operators should migrate to.
type DeprecatedAlias struct {
	Key         string
	Replacement string
}

// BytesPerMB is the number of bytes in one megabyte.
const BytesPerMB = 1024 * 1024

// DefaultServerReadTimeout bounds server reads when no timeout is configured.
const DefaultServerReadTimeout = 30 * time.Second

// DefaultMaxRequestBodySize is the default cap for server.max_request_body_size,
// in megabytes. It is generous enough to accommodate multimodal requests that
// inline images as data: URIs; text-only deployments can lower it.
const DefaultMaxRequestBodySize = 64 // 64 MB

type ServerConfig struct {
	Loopback                     FrontendLoopbackConfig               `mapstructure:"loopback"`
	ListenAddr                   string                               `mapstructure:"listen_addr"`
	MetricsPort                  int                                  `mapstructure:"metrics_port"` // default 9090; non-positive disables the endpoint
	MetricsCertDir               string                               `mapstructure:"metrics_cert_dir"`
	SecureServing                bool                                 `mapstructure:"secure_serving"`
	CertPath                     string                               `mapstructure:"cert_path"`
	TLSMinVersion                string                               `mapstructure:"tls_min_version"`
	TLSCipherSuites              []string                             `mapstructure:"tls_cipher_suites"`
	ReadTimeout                  time.Duration                        `mapstructure:"read_timeout"`
	ShutdownTimeout              time.Duration                        `mapstructure:"shutdown_timeout"`
	DrainTimeout                 time.Duration                        `mapstructure:"drain_timeout"`
	MaxRequestBodySize           int64                                `mapstructure:"max_request_body_size"`
	BodyFieldsSanitizationPolicy request.BodyFieldsSanitizationPolicy `mapstructure:"body_fields_sanitization_policy"`
	HTTPAllowedPaths             []string                             `mapstructure:"http_allowed_paths"`
	GRPCAllowedMethods           []string                             `mapstructure:"grpc_allowed_methods"`
}

const LoopbackEngineSGLang = "sglang"

const LoopbackEngineVLLM = "vllm"

const loopbackHost = "127.0.0.1"

// FrontendLoopbackConfig connects a pod-local frontend to the generation pipeline.
// The zero value disables forwarding.
type FrontendLoopbackConfig struct {
	Engine       string `mapstructure:"engine"`
	FrontendAddr string `mapstructure:"frontend_addr"`
	CallbackAddr string `mapstructure:"callback_addr"`
	MaxInflight  int    `mapstructure:"max_inflight"` // 0 sets no limit
	// ForwardMedia lists the media modalities whose requests are forwarded to
	// the frontend too. Empty (the default) keeps every request with media
	// parts on the direct pipeline. Only "image", and only with engine vllm,
	// is supported. The replace-media-urls step of pipeline.steps then runs
	// before the forward, so the frontend receives data URIs.
	ForwardMedia []string `mapstructure:"forward_media"`
}

// IsZero reports whether l leaves loopback unset.
func (l FrontendLoopbackConfig) IsZero() bool {
	return l.Engine == "" && l.FrontendAddr == "" && l.CallbackAddr == "" && l.MaxInflight == 0 && len(l.ForwardMedia) == 0
}

// ForwardsMedia reports whether requests with media of modality m are
// forwarded to the frontend.
func (l FrontendLoopbackConfig) ForwardsMedia(m request.Modality) bool {
	return slices.Contains(l.ForwardMedia, string(m))
}

// ValidateLoopback checks the pod-local endpoints and their worker protocol.
func (s ServerConfig) ValidateLoopback(workerProtocol string) error {
	l := s.Loopback
	if l.IsZero() {
		return nil
	}
	switch l.Engine {
	case LoopbackEngineVLLM:
		if workerProtocol != WorkerProtocolGRPC {
			return fmt.Errorf("vLLM loopback requires pipeline.worker_protocol %q", WorkerProtocolGRPC)
		}
	case LoopbackEngineSGLang:
		if workerProtocol != WorkerProtocolHTTP {
			return fmt.Errorf("SGLang loopback requires pipeline.worker_protocol %q", WorkerProtocolHTTP)
		}
	default:
		return fmt.Errorf("server.loopback.engine must be %q or %q, got %q", LoopbackEngineVLLM, LoopbackEngineSGLang, l.Engine)
	}
	if l.MaxInflight < 0 {
		return fmt.Errorf("server.loopback.max_inflight must be non-negative, got %d", l.MaxInflight)
	}
	for i, m := range l.ForwardMedia {
		if m != string(request.ModalityImage) {
			return fmt.Errorf("server.loopback.forward_media supports only %q, got %q", request.ModalityImage, m)
		}
		if slices.Contains(l.ForwardMedia[:i], m) {
			return fmt.Errorf("server.loopback.forward_media lists %q twice", m)
		}
	}
	if len(l.ForwardMedia) > 0 && l.Engine != LoopbackEngineVLLM {
		return fmt.Errorf("server.loopback.forward_media requires server.loopback.engine %q: the %s frontend does not accept media", LoopbackEngineVLLM, l.Engine)
	}
	frontend, err := loopbackPort(l.FrontendAddr)
	if err != nil {
		return fmt.Errorf("server.loopback.frontend_addr: %w", err)
	}
	callback, err := loopbackPort(l.CallbackAddr)
	if err != nil {
		return fmt.Errorf("server.loopback.callback_addr: %w", err)
	}
	if frontend == callback {
		return errors.New("server.loopback requires distinct frontend and callback ports")
	}
	if frontend == s.MetricsPort {
		return errors.New("server.loopback.frontend_addr must not point to server.metrics_port")
	}
	// The coordinator dials the frontend, so a self-forwarding loop would not fail at bind time.
	if public, err := net.ResolveTCPAddr("tcp", s.ListenAddr); err == nil && public.Port == frontend {
		if public.IP == nil || public.IP.IsUnspecified() || public.IP.String() == loopbackHost {
			return errors.New("server.loopback.frontend_addr must not point to server.listen_addr")
		}
	}
	return nil
}

func loopbackPort(addr string) (int, error) {
	ap, err := netip.ParseAddrPort(addr)
	if err != nil || ap.Addr().String() != loopbackHost || ap.Port() == 0 {
		return 0, fmt.Errorf("expected %s with a nonzero TCP port, got %q", loopbackHost, addr)
	}
	return int(ap.Port()), nil
}

type GatewayConfig struct {
	Address             string        `mapstructure:"address"`
	MaxIdleConnsPerHost int           `mapstructure:"max_idle_conns_per_host"`
	IdleConnTimeout     time.Duration `mapstructure:"idle_conn_timeout"`
	Timeout             time.Duration `mapstructure:"timeout"`
	AuthSecretEnv       string        `mapstructure:"auth_secret_env"`
	AuthSecretFile      string        `mapstructure:"auth_secret_file"`
}

// Worker protocol values for PipelineConfig.WorkerProtocol.
const (
	WorkerProtocolHTTP = "http"
	WorkerProtocolGRPC = "grpc"
)

// ValidateWorkerProtocol checks that protocol is empty ("http" default),
// "http", or "grpc".
func ValidateWorkerProtocol(protocol string) error {
	switch protocol {
	case "", WorkerProtocolHTTP, WorkerProtocolGRPC:
		return nil
	default:
		return fmt.Errorf("pipeline.worker_protocol must be %q or %q, got %q",
			WorkerProtocolHTTP, WorkerProtocolGRPC, protocol)
	}
}

// Worker format values and parameter keys for PipelineConfig.WorkerFormat and
// step-level overrides on encode and prefill.
const (
	WorkerFormatPassthrough = "passthrough"
	WorkerFormatTokens      = "tokens"

	ParamWorkerFormat    = "worker_format"
	ParamUseOpenAIFormat = "use_openai_format"
)

// ValidateWorkerFormat checks that format is empty ("passthrough" default),
// "passthrough", or "tokens".
func ValidateWorkerFormat(format string) error {
	switch format {
	case "", WorkerFormatPassthrough, WorkerFormatTokens:
		return nil
	default:
		return fmt.Errorf("pipeline.%s must be %q or %q, got %q",
			ParamWorkerFormat, WorkerFormatPassthrough, WorkerFormatTokens, format)
	}
}

// WorkerFormatFromLegacyBool maps the deprecated use_openai_format boolean to
// its worker_format enum value.
func WorkerFormatFromLegacyBool(useOpenAIFormat bool) string {
	if useOpenAIFormat {
		return WorkerFormatPassthrough
	}
	return WorkerFormatTokens
}

const KVConnectorSGLang = "kv-sglang"

type PipelineConfig struct {
	KVConnector    string `mapstructure:"kv_connector"`
	ECConnector    string `mapstructure:"ec_connector"`
	WorkerProtocol string `mapstructure:"worker_protocol"`
	WorkerFormat   string `mapstructure:"worker_format"`
	// KVConnectorParams configures KVConnector; the connector decodes it, so
	// unknown keys fail the pipeline build at startup.
	KVConnectorParams map[string]any `mapstructure:"kv_connector_params"`
	// DecodeHeaderTimeout bounds the wait for the response headers of an HTTP
	// decode call that streams its reply. Zero leaves it to gateway.timeout.
	DecodeHeaderTimeout time.Duration `mapstructure:"decode_header_timeout"`
	// UseOpenAIFormat maps true to WorkerFormatPassthrough and false to
	// WorkerFormatTokens.
	//
	// Deprecated: Use WorkerFormat instead.
	UseOpenAIFormat           *bool        `mapstructure:"use_openai_format"`
	ForwardResponseHeaders    []string     `mapstructure:"forward_response_headers"`
	ForceStream               bool         `mapstructure:"force_stream"`
	ForceStreamBufferSize     string       `mapstructure:"force_stream_buffer_size"`
	ForceStreamMaxRequestSize string       `mapstructure:"force_stream_max_request_size"`
	ForceStreamDelivery       string       `mapstructure:"force_stream_delivery"`
	MaxStepReruns             int          `mapstructure:"max_step_reruns"`
	Steps                     []StepConfig `mapstructure:"steps"`
}

// ResolvedWorkerFormat validates and returns the effective worker format from
// WorkerFormat and the deprecated UseOpenAIFormat alias, defaulting to
// WorkerFormatPassthrough when neither is set.
func (p PipelineConfig) ResolvedWorkerFormat() (string, error) {
	if p.WorkerFormat != "" && p.UseOpenAIFormat != nil {
		return "", fmt.Errorf("pipeline.%s and deprecated pipeline.%s cannot both be set",
			ParamWorkerFormat, ParamUseOpenAIFormat)
	}
	if p.WorkerFormat != "" {
		if err := ValidateWorkerFormat(p.WorkerFormat); err != nil {
			return "", err
		}
		return p.WorkerFormat, nil
	}
	if p.UseOpenAIFormat != nil {
		return WorkerFormatFromLegacyBool(*p.UseOpenAIFormat), nil
	}
	return WorkerFormatPassthrough, nil
}

type StepConfig struct {
	Type   string         `mapstructure:"type"`
	Params map[string]any `mapstructure:"params"`
}

// PrepareSections stores an empty map for each section that v's config file
// leaves out or leaves with no children ("gateway:"). Such a section reads as
// null, which hides its env overrides from Unmarshal. It rejects a section
// that is a scalar or list, which Unmarshal can miss when an env var sets a
// key under it. A section names at most one nested level, such as
// "server.loopback". Call it after ReadInConfig and before AutomaticEnv, so
// the checks see only the file.
func PrepareSections(v *viper.Viper, sections ...string) error {
	for _, section := range sections {
		if v.InConfig(section) {
			if _, ok := v.Get(section).(map[string]any); !ok {
				return fmt.Errorf("reading config: %s must be a mapping", section)
			}
			continue
		}
		empty := map[string]any{}
		if parent, child, nested := strings.Cut(section, "."); nested {
			empty[parent] = map[string]any{child: map[string]any{}}
		} else {
			empty[section] = map[string]any{}
		}
		if err := v.MergeConfigMap(empty); err != nil {
			return fmt.Errorf("reading config: %w", err)
		}
	}
	return nil
}

// CheckKeys returns an error that names the keys of the YAML file data that
// result has no field for, other than the known ones. It parses the file itself,
// because viper leaves out keys without a value ("gateways:").
func CheckKeys(data []byte, result any, known ...string) error {
	var raw map[string]any
	if err := yaml.Unmarshal(data, &raw); err != nil {
		return fmt.Errorf("reading config: %w", err)
	}
	var decoded mapstructure.Metadata
	dec, err := mapstructure.NewDecoder(&mapstructure.DecoderConfig{
		Metadata:         &decoded,
		Result:           result,
		WeaklyTypedInput: true,
		DecodeHook: mapstructure.ComposeDecodeHookFunc(
			mapstructure.StringToTimeDurationHookFunc(),
			mapstructure.StringToSliceHookFunc(","),
		),
	})
	if err != nil {
		return fmt.Errorf("unmarshalling config: %w", err)
	}
	if err := dec.Decode(raw); err != nil {
		return fmt.Errorf("unmarshalling config: %w", err)
	}
	unknown := slices.DeleteFunc(decoded.Unused, func(key string) bool {
		return slices.Contains(known, strings.ToLower(key))
	})
	if len(unknown) > 0 {
		slices.Sort(unknown)
		return fmt.Errorf("unknown config keys: %s", strings.Join(unknown, ", "))
	}
	return nil
}

// Load reads the configuration file at path. A key that nothing reads is an
// error, so a misspelled key cannot leave its setting on the default without
// notice. callerKeys names the sections ("backend") and keys
// ("server.enable_pprof") of the file that the caller reads itself.
func Load(path string, callerKeys ...string) (*Config, error) {
	// writeTimeoutKey is a server key that no longer has an effect.
	const writeTimeoutKey = "server.write_timeout"

	data, err := os.ReadFile(path) //#nosec G304 -- operator-configured path
	if err != nil {
		return nil, fmt.Errorf("reading config: %w", err)
	}
	v := viper.New()
	v.SetConfigFile(path)
	v.SetEnvPrefix("COORDINATOR")
	v.SetEnvKeyReplacer(strings.NewReplacer(".", "_"))

	v.SetDefault("log_level", 2)
	v.SetDefault("tracing", false)
	v.SetDefault("server.loopback.engine", "")
	v.SetDefault("server.loopback.frontend_addr", "")
	v.SetDefault("server.loopback.callback_addr", "")
	v.SetDefault("server.loopback.max_inflight", 0)
	v.SetDefault("server.loopback.forward_media", []string{})
	v.SetDefault("server.listen_addr", ":8080")
	v.SetDefault("server.metrics_port", 9090)
	v.SetDefault("server.metrics_cert_dir", "")
	v.SetDefault("server.secure_serving", true)
	v.SetDefault("server.cert_path", "")
	v.SetDefault("server.tls_min_version", "")
	v.SetDefault("server.tls_cipher_suites", []string{})
	v.SetDefault("server.read_timeout", DefaultServerReadTimeout)
	v.SetDefault("server.shutdown_timeout", 25*time.Second)
	v.SetDefault("server.drain_timeout", 0)
	v.SetDefault("server.max_request_body_size", DefaultMaxRequestBodySize)
	v.SetDefault("server.body_fields_sanitization_policy", string(request.BodyFieldsSanitizationPolicyStrip))
	v.SetDefault("server.http_allowed_paths", []string{})
	v.SetDefault("server.grpc_allowed_methods", []string{})
	v.SetDefault("gateway.max_idle_conns_per_host", 100)
	v.SetDefault("gateway.idle_conn_timeout", 90*time.Second)
	v.SetDefault("gateway.timeout", 60*time.Second)
	v.SetDefault("gateway.auth_secret_env", "")
	v.SetDefault("gateway.auth_secret_file", "")
	v.SetDefault("pipeline.worker_protocol", WorkerProtocolHTTP)
	// Bind both format keys without defaults so v.IsSet distinguishes explicit
	// file or env values from the default for conflict and deprecation checks.
	_ = v.BindEnv("pipeline." + ParamWorkerFormat)
	_ = v.BindEnv("pipeline." + ParamUseOpenAIFormat)
	// Unmarshal reads only keys viper knows about, and AutomaticEnv registers
	// none, so a key with no default needs a binding for its env override.
	_ = v.BindEnv("gateway.address")
	_ = v.BindEnv("pipeline.kv_connector")
	_ = v.BindEnv("pipeline.ec_connector")
	v.SetDefault("pipeline.forward_response_headers", []string{request.DisaggregatedRevisionHeaderKey})
	v.SetDefault("pipeline.force_stream", false)
	v.SetDefault("pipeline.force_stream_buffer_size", "")
	v.SetDefault("pipeline.force_stream_max_request_size", "")
	v.SetDefault("pipeline.force_stream_delivery", "")
	v.SetDefault("pipeline.decode_header_timeout", 0)
	v.SetDefault("pipeline.max_step_reruns", 0)

	if err := v.ReadConfig(bytes.NewReader(data)); err != nil {
		return nil, fmt.Errorf("reading config: %w", err)
	}
	if err := PrepareSections(v, "server", "server.loopback", "gateway", "pipeline", "pipeline.kv_connector_params"); err != nil {
		return nil, err
	}
	// Enabled after the section checks, which must see only the file.
	v.AutomaticEnv()
	// Other connectors reject non-empty kv_connector_params.
	if v.GetString("pipeline.kv_connector") == KVConnectorSGLang {
		_ = v.BindEnv("pipeline.kv_connector_params.bootstrap_port")
	}

	var cfg Config
	if err := v.Unmarshal(&cfg); err != nil {
		return nil, fmt.Errorf("unmarshalling config: %w", err)
	}
	if err := CheckKeys(data, &Config{}, slices.Concat(callerKeys, []string{writeTimeoutKey})...); err != nil {
		return nil, err
	}
	if v.IsSet(writeTimeoutKey) {
		cfg.DeprecatedKeys = append(cfg.DeprecatedKeys, writeTimeoutKey)
	}

	if cfg.Server.DrainTimeout < 0 {
		return nil, fmt.Errorf("server.drain_timeout must be non-negative, got %s", cfg.Server.DrainTimeout)
	}
	if cfg.Server.ShutdownTimeout < 0 {
		return nil, fmt.Errorf("server.shutdown_timeout must be non-negative, got %s", cfg.Server.ShutdownTimeout)
	}

	if cfg.Gateway.AuthSecretEnv != "" && cfg.Gateway.AuthSecretFile != "" {
		return nil, errors.New("gateway.auth_secret_env and gateway.auth_secret_file cannot both be set")
	}

	hasFormat := v.IsSet("pipeline." + ParamWorkerFormat)
	hasLegacy := v.IsSet("pipeline." + ParamUseOpenAIFormat)
	if hasFormat && hasLegacy {
		return nil, fmt.Errorf("pipeline.%s and deprecated pipeline.%s cannot both be set",
			ParamWorkerFormat, ParamUseOpenAIFormat)
	}
	if hasLegacy {
		cfg.DeprecatedAliases = append(cfg.DeprecatedAliases, DeprecatedAlias{
			Key:         "pipeline." + ParamUseOpenAIFormat,
			Replacement: "pipeline." + ParamWorkerFormat,
		})
	}
	workerFormat, err := cfg.Pipeline.ResolvedWorkerFormat()
	if err != nil {
		return nil, err
	}
	cfg.Pipeline.WorkerFormat = workerFormat
	cfg.Pipeline.UseOpenAIFormat = nil

	for i, step := range cfg.Pipeline.Steps {
		if _, ok := step.Params[ParamUseOpenAIFormat]; ok {
			cfg.DeprecatedAliases = append(cfg.DeprecatedAliases, DeprecatedAlias{
				Key:         fmt.Sprintf("pipeline.steps[%d].params.%s", i, ParamUseOpenAIFormat),
				Replacement: fmt.Sprintf("pipeline.steps[%d].params.%s", i, ParamWorkerFormat),
			})
		}
	}
	return &cfg, nil
}
