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
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/llm-d/llm-d-router/pkg/common/request"
)

// writeConfig writes body to a temp file and returns its path.
func writeConfig(t *testing.T, body string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "coordinator.yaml")
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatalf("writing fixture: %v", err)
	}
	return path
}

func TestLoadDefaults(t *testing.T) {
	// An empty file: every assertion below comes from SetDefault, not YAML.
	cfg, err := Load(writeConfig(t, ""))
	if err != nil {
		t.Fatalf("Load() error = %v", err)
	}

	checks := []struct {
		name string
		got  any
		want any
	}{
		{"log_level", cfg.LogLevel, 2},
		{"server.listen_addr", cfg.Server.ListenAddr, ":8080"},
		{"server.loopback unset", cfg.Server.Loopback.IsZero(), true},
		{"server.metrics_port", cfg.Server.MetricsPort, 9090},
		{"server.metrics_cert_dir", cfg.Server.MetricsCertDir, ""},
		{"server.secure_serving", cfg.Server.SecureServing, true},
		{"server.cert_path", cfg.Server.CertPath, ""},
		{"server.tls_min_version", cfg.Server.TLSMinVersion, ""},
		{"server.read_timeout", cfg.Server.ReadTimeout, 30 * time.Second},
		{"server.shutdown_timeout", cfg.Server.ShutdownTimeout, 25 * time.Second},
		{"server.drain_timeout", cfg.Server.DrainTimeout, time.Duration(0)},
		{"server.max_request_body_size", cfg.Server.MaxRequestBodySize, int64(DefaultMaxRequestBodySize)},
		{"server.body_fields_sanitization_policy", cfg.Server.BodyFieldsSanitizationPolicy, request.BodyFieldsSanitizationPolicyStrip},
		{"gateway.max_idle_conns_per_host", cfg.Gateway.MaxIdleConnsPerHost, 100},
		{"gateway.idle_conn_timeout", cfg.Gateway.IdleConnTimeout, 90 * time.Second},
		{"gateway.timeout", cfg.Gateway.Timeout, 60 * time.Second},
		{"gateway.auth_secret_env", cfg.Gateway.AuthSecretEnv, ""},
		{"gateway.auth_secret_file", cfg.Gateway.AuthSecretFile, ""},
		{"pipeline.worker_protocol", cfg.Pipeline.WorkerProtocol, "http"},
		{"pipeline.worker_format", cfg.Pipeline.WorkerFormat, WorkerFormatPassthrough},
		{"pipeline.max_step_reruns", cfg.Pipeline.MaxStepReruns, 0},
		{"pipeline.decode_header_timeout", cfg.Pipeline.DecodeHeaderTimeout, time.Duration(0)},
	}
	for _, c := range checks {
		if c.got != c.want {
			t.Errorf("%s = %v, want %v", c.name, c.got, c.want)
		}
	}

	if got := cfg.Pipeline.ForwardResponseHeaders; len(got) != 1 || got[0] != "x-llm-d-disagg-revision" {
		t.Errorf("pipeline.forward_response_headers = %v, want default revision header", got)
	}

	if len(cfg.Server.TLSCipherSuites) != 0 {
		t.Errorf("server.tls_cipher_suites = %v, want empty", cfg.Server.TLSCipherSuites)
	}

	if len(cfg.DeprecatedKeys) != 0 {
		t.Errorf("DeprecatedKeys = %v, want empty", cfg.DeprecatedKeys)
	}
	if len(cfg.DeprecatedAliases) != 0 {
		t.Errorf("DeprecatedAliases = %v, want empty", cfg.DeprecatedAliases)
	}
}

func TestLoadGatewayAuthSecretConflict(t *testing.T) {
	body := "gateway:\n  auth_secret_env: MY_SECRET\n  auth_secret_file: /etc/secret\n"
	_, err := Load(writeConfig(t, body))
	if err == nil {
		t.Fatal("Load() succeeded with both gateway.auth_secret_env and gateway.auth_secret_file set, want error")
	}
	if !strings.Contains(err.Error(), "cannot both be set") {
		t.Fatalf("Load() error = %q, want substring %q", err.Error(), "cannot both be set")
	}
}

func TestLoadWorkerFormat(t *testing.T) {
	tests := []struct {
		name        string
		body        string
		envKey      string
		envVal      string
		wantFormat  string
		wantAliases []DeprecatedAlias
	}{
		{
			name:       "explicit_passthrough",
			body:       "pipeline:\n  worker_format: passthrough\n",
			wantFormat: WorkerFormatPassthrough,
		},
		{
			name:       "explicit_tokens",
			body:       "pipeline:\n  worker_format: tokens\n",
			wantFormat: WorkerFormatTokens,
		},
		{
			name:       "env_tokens",
			body:       "",
			envKey:     "COORDINATOR_PIPELINE_WORKER_FORMAT",
			envVal:     "tokens",
			wantFormat: WorkerFormatTokens,
		},
		{
			name:       "legacy_file_true",
			body:       "pipeline:\n  use_openai_format: true\n",
			wantFormat: WorkerFormatPassthrough,
			wantAliases: []DeprecatedAlias{
				{Key: "pipeline.use_openai_format", Replacement: "pipeline.worker_format"},
			},
		},
		{
			name:       "legacy_file_false",
			body:       "pipeline:\n  use_openai_format: false\n",
			wantFormat: WorkerFormatTokens,
			wantAliases: []DeprecatedAlias{
				{Key: "pipeline.use_openai_format", Replacement: "pipeline.worker_format"},
			},
		},
		{
			name:       "legacy_env_false",
			body:       "",
			envKey:     "COORDINATOR_PIPELINE_USE_OPENAI_FORMAT",
			envVal:     "false",
			wantFormat: WorkerFormatTokens,
			wantAliases: []DeprecatedAlias{
				{Key: "pipeline.use_openai_format", Replacement: "pipeline.worker_format"},
			},
		},
		{
			name:       "legacy_step_param_reports_alias",
			body:       "pipeline:\n  worker_format: passthrough\n  steps:\n    - type: encode\n      params:\n        use_openai_format: false\n",
			wantFormat: WorkerFormatPassthrough,
			wantAliases: []DeprecatedAlias{
				{Key: "pipeline.steps[0].params.use_openai_format", Replacement: "pipeline.steps[0].params.worker_format"},
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if tt.envKey != "" {
				t.Setenv(tt.envKey, tt.envVal)
			}
			cfg, err := Load(writeConfig(t, tt.body))
			if err != nil {
				t.Fatalf("Load() error = %v", err)
			}
			if cfg.Pipeline.WorkerFormat != tt.wantFormat {
				t.Errorf("pipeline.worker_format = %q, want %q", cfg.Pipeline.WorkerFormat, tt.wantFormat)
			}
			if cfg.Pipeline.UseOpenAIFormat != nil {
				t.Errorf("pipeline.use_openai_format = %v, want nil after normalization", *cfg.Pipeline.UseOpenAIFormat)
			}
			if !slices.Equal(cfg.DeprecatedAliases, tt.wantAliases) {
				t.Errorf("DeprecatedAliases = %v, want %v", cfg.DeprecatedAliases, tt.wantAliases)
			}
			if len(cfg.DeprecatedKeys) != 0 {
				t.Errorf("DeprecatedKeys = %v, want empty", cfg.DeprecatedKeys)
			}
		})
	}
}

func TestLoadWorkerFormatErrors(t *testing.T) {
	tests := []struct {
		name   string
		body   string
		envKey string
		envVal string
	}{
		{
			name: "invalid_value",
			body: "pipeline:\n  worker_format: openai\n",
		},
		{
			name:   "invalid_env_value",
			body:   "",
			envKey: "COORDINATOR_PIPELINE_WORKER_FORMAT",
			envVal: "invalid",
		},
		{
			name: "both_set_in_file",
			body: "pipeline:\n  worker_format: passthrough\n  use_openai_format: true\n",
		},
		{
			name:   "file_format_and_env_legacy",
			body:   "pipeline:\n  worker_format: passthrough\n",
			envKey: "COORDINATOR_PIPELINE_USE_OPENAI_FORMAT",
			envVal: "false",
		},
		{
			name:   "file_legacy_and_env_format",
			body:   "pipeline:\n  use_openai_format: true\n",
			envKey: "COORDINATOR_PIPELINE_WORKER_FORMAT",
			envVal: "tokens",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if tt.envKey != "" {
				t.Setenv(tt.envKey, tt.envVal)
			}
			if _, err := Load(writeConfig(t, tt.body)); err == nil {
				t.Fatal("Load() error = nil, want failure")
			}
		})
	}
}

func TestLoadServerTimeoutErrors(t *testing.T) {
	tests := []struct {
		name   string
		body   string
		envKey string
		envVal string
	}{
		{
			name: "negative_drain_timeout",
			body: "server:\n  drain_timeout: -10s\n",
		},
		{
			name: "negative_shutdown_timeout",
			body: "server:\n  shutdown_timeout: -10s\n",
		},
		{
			name:   "negative_env_drain_timeout",
			envKey: "COORDINATOR_SERVER_DRAIN_TIMEOUT",
			envVal: "-10s",
		},
		{
			name: "malformed_drain_timeout",
			body: "server:\n  drain_timeout: 10sfoo\n",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if tt.envKey != "" {
				t.Setenv(tt.envKey, tt.envVal)
			}
			if _, err := Load(writeConfig(t, tt.body)); err == nil {
				t.Fatal("Load() error = nil, want failure")
			}
		})
	}
}

func TestLoadNullServerTimeouts(t *testing.T) {
	cfg, err := Load(writeConfig(t, "server:\n  drain_timeout: null\n  shutdown_timeout: null\n"))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Server.DrainTimeout != 0 {
		t.Errorf("drain timeout = %s, want 0s", cfg.Server.DrainTimeout)
	}
	if cfg.Server.ShutdownTimeout != 25*time.Second {
		t.Errorf("shutdown timeout = %s, want 25s", cfg.Server.ShutdownTimeout)
	}
}

func TestLoadDeprecatedWriteTimeout(t *testing.T) {
	tests := []struct {
		name string
		body string
		env  bool
	}{
		{name: "file", body: "server:\n  write_timeout: 600s\n"},
		{name: "env", body: "", env: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if tt.env {
				t.Setenv("COORDINATOR_SERVER_WRITE_TIMEOUT", "600s")
			}
			cfg, err := Load(writeConfig(t, tt.body))
			if err != nil {
				t.Fatalf("Load() error = %v", err)
			}
			if want := []string{"server.write_timeout"}; !slices.Equal(cfg.DeprecatedKeys, want) {
				t.Errorf("DeprecatedKeys = %v, want %v", cfg.DeprecatedKeys, want)
			}
		})
	}
}

func TestLoadUnknownKeys(t *testing.T) {
	for _, tc := range []struct {
		name    string
		body    string
		wantErr string
	}{
		{name: "top_level", body: "pipelines:\n  steps: []\n", wantErr: "unknown config keys: pipelines"},
		{name: "every_section", body: "server:\n  listen: :8080\n  loopback:\n    frontend: vllm\ngateway:\n  addr: a\npipeline:\n  decode_headers_timeout: 30s\n  steps:\n    - type: decode\n      param: {}\n",
			wantErr: "unknown config keys: gateway.addr, pipeline.decode_headers_timeout, pipeline.steps[0].param, server.listen, server.loopback.frontend"},
		{name: "bare", body: "gateways:\npipeline:\n  decode_headers_timeout:\n", wantErr: "unknown config keys: gateways, pipeline.decode_headers_timeout"},
		{name: "null", body: "gateways: null\npipeline:\n  steps:\n    - type: decode\n      param: null\n", wantErr: "unknown config keys: gateways, pipeline.steps[0].param"},
		{name: "empty_map", body: "gateways: {}\nserver:\n  loopbacks: {}\n", wantErr: "unknown config keys: gateways, server.loopbacks"},
		{name: "next_to_the_callers", body: "backend:\n  scheme: https\nbackends:\n  scheme: https\n", wantErr: "unknown config keys: backends"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Load(writeConfig(t, tc.body), "backend", "server.enable_pprof")
			if err == nil || err.Error() != tc.wantErr {
				t.Fatalf("Load() error = %v, want %q", err, tc.wantErr)
			}
		})
	}
}

func TestLoadKnownKeys(t *testing.T) {
	for _, tc := range []struct {
		name string
		body string
	}{
		{name: "of_the_caller", body: "backend:\n  scheme: https\nserver:\n  enable_pprof: true\n"},
		{name: "of_the_caller_in_upper_case", body: "Backend:\n  scheme: https\nServer:\n  Enable_Pprof: true\n"},
		{name: "without_a_value", body: "gateway:\nbackend: {}\nserver:\n  loopback: {}\n  enable_pprof:\npipeline:\n  decode_header_timeout: null\n"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := Load(writeConfig(t, tc.body), "backend", "server.enable_pprof"); err != nil {
				t.Fatalf("Load() = %v", err)
			}
		})
	}
}

func TestLoadEnvOverride(t *testing.T) {
	const body = "log_level: 2\npipeline:\n  worker_format: passthrough\n"

	tests := []struct {
		name   string
		envKey string
		envVal string
		check  func(*Config) (got, want any)
	}{
		{
			name:   "server.body_fields_sanitization_policy",
			envKey: "COORDINATOR_SERVER_BODY_FIELDS_SANITIZATION_POLICY",
			envVal: "reject",
			check: func(c *Config) (any, any) {
				return c.Server.BodyFieldsSanitizationPolicy, request.BodyFieldsSanitizationPolicyReject
			},
		},
		{
			name:   "gateway.auth_secret_env",
			envKey: "COORDINATOR_GATEWAY_AUTH_SECRET_ENV",
			envVal: "CALLER_AUTH_SECRET",
			check: func(c *Config) (any, any) {
				return c.Gateway.AuthSecretEnv, "CALLER_AUTH_SECRET"
			},
		},
		{
			name:   "gateway.auth_secret_file",
			envKey: "COORDINATOR_GATEWAY_AUTH_SECRET_FILE",
			envVal: "/etc/secrets/caller-auth",
			check: func(c *Config) (any, any) {
				return c.Gateway.AuthSecretFile, "/etc/secrets/caller-auth"
			},
		},
		{
			name:   "top-level scalar",
			envKey: "COORDINATOR_LOG_LEVEL",
			envVal: "5",
			check:  func(c *Config) (any, any) { return c.LogLevel, 5 },
		},
		{
			// Nested keys reach viper only because Load installs a "." -> "_"
			// env key replacer; config/coordinator/coordinator.yaml documents this var.
			name:   "worker format",
			envKey: "COORDINATOR_PIPELINE_WORKER_FORMAT",
			envVal: "tokens",
			check:  func(c *Config) (any, any) { return c.Pipeline.WorkerFormat, WorkerFormatTokens },
		},
		{
			name:   "worker protocol",
			envKey: "COORDINATOR_PIPELINE_WORKER_PROTOCOL",
			envVal: "grpc",
			check:  func(c *Config) (any, any) { return c.Pipeline.WorkerProtocol, "grpc" },
		},
		{
			name:   "force stream",
			envKey: "COORDINATOR_PIPELINE_FORCE_STREAM",
			envVal: "true",
			check:  func(c *Config) (any, any) { return c.Pipeline.ForceStream, true },
		},
		{
			name:   "force stream buffer size",
			envKey: "COORDINATOR_PIPELINE_FORCE_STREAM_BUFFER_SIZE",
			envVal: "512MiB",
			check:  func(c *Config) (any, any) { return c.Pipeline.ForceStreamBufferSize, "512MiB" },
		},
		{
			name:   "force stream max request size",
			envKey: "COORDINATOR_PIPELINE_FORCE_STREAM_MAX_REQUEST_SIZE",
			envVal: "128KiB",
			check:  func(c *Config) (any, any) { return c.Pipeline.ForceStreamMaxRequestSize, "128KiB" },
		},
		{
			name:   "force_stream_delivery",
			envKey: "COORDINATOR_PIPELINE_FORCE_STREAM_DELIVERY",
			envVal: "incremental",
			check:  func(c *Config) (any, any) { return c.Pipeline.ForceStreamDelivery, "incremental" },
		},
		{
			name:   "max step re-runs",
			envKey: "COORDINATOR_PIPELINE_MAX_STEP_RERUNS",
			envVal: "2",
			check:  func(c *Config) (any, any) { return c.Pipeline.MaxStepReruns, 2 },
		},
		{
			name:   "decode_header_timeout",
			envKey: "COORDINATOR_PIPELINE_DECODE_HEADER_TIMEOUT",
			envVal: "20s",
			check:  func(c *Config) (any, any) { return c.Pipeline.DecodeHeaderTimeout, 20 * time.Second },
		},
		{
			name:   "metrics certificate path",
			envKey: "COORDINATOR_SERVER_METRICS_CERT_DIR",
			envVal: "/etc/coordinator-metrics",
			check:  func(c *Config) (any, any) { return c.Server.MetricsCertDir, "/etc/coordinator-metrics" },
		},
		{
			name:   "secure serving",
			envKey: "COORDINATOR_SERVER_SECURE_SERVING",
			envVal: "false",
			check:  func(c *Config) (any, any) { return c.Server.SecureServing, false },
		},
		{
			name:   "inference listener certificate path",
			envKey: "COORDINATOR_SERVER_CERT_PATH",
			envVal: "/etc/coordinator-tls",
			check:  func(c *Config) (any, any) { return c.Server.CertPath, "/etc/coordinator-tls" },
		},
		{
			// gateway.address and the connector keys have no default and body
			// omits them, so only the environment names them.
			name:   "gateway_address",
			envKey: "COORDINATOR_GATEWAY_ADDRESS",
			envVal: "http://inference-gateway:80",
			check:  func(c *Config) (any, any) { return c.Gateway.Address, "http://inference-gateway:80" },
		},
		{
			name:   "kv_connector",
			envKey: "COORDINATOR_PIPELINE_KV_CONNECTOR",
			envVal: "kv-nixl",
			check:  func(c *Config) (any, any) { return c.Pipeline.KVConnector, "kv-nixl" },
		},
		{
			name:   "ec_connector",
			envKey: "COORDINATOR_PIPELINE_EC_CONNECTOR",
			envVal: "ec-nixl",
			check:  func(c *Config) (any, any) { return c.Pipeline.ECConnector, "ec-nixl" },
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv(tt.envKey, tt.envVal)
			cfg, err := Load(writeConfig(t, body))
			if err != nil {
				t.Fatalf("Load() error = %v", err)
			}
			if got, want := tt.check(cfg); got != want {
				t.Errorf("%s override: got %v, want %v", tt.envKey, got, want)
			}
		})
	}
}

func TestLoadMetricsCertDir(t *testing.T) {
	cfg, err := Load(writeConfig(t, "server:\n  metrics_cert_dir: /etc/coordinator-metrics\n"))
	if err != nil {
		t.Fatalf("Load() error = %v", err)
	}
	if got, want := cfg.Server.MetricsCertDir, "/etc/coordinator-metrics"; got != want {
		t.Errorf("server.metrics_cert_dir = %q, want %q", got, want)
	}
}

func TestLoadInferenceListenerTLS(t *testing.T) {
	cfg, err := Load(writeConfig(t, "server:\n  secure_serving: false\n  cert_path: /etc/coordinator-tls\n"))
	if err != nil {
		t.Fatalf("Load() error = %v", err)
	}
	if cfg.Server.SecureServing {
		t.Error("server.secure_serving = true, want false")
	}
	if got, want := cfg.Server.CertPath, "/etc/coordinator-tls"; got != want {
		t.Errorf("server.cert_path = %q, want %q", got, want)
	}
}

// A section header with no children must not hide the section's env overrides.
func TestLoadEnvOverrideEmptySection(t *testing.T) {
	t.Setenv("COORDINATOR_SERVER_LISTEN_ADDR", ":9999")
	t.Setenv("COORDINATOR_SERVER_LOOPBACK_ENGINE", LoopbackEngineVLLM)
	t.Setenv("COORDINATOR_SERVER_LOOPBACK_FRONTEND_ADDR", "127.0.0.1:8001")
	t.Setenv("COORDINATOR_SERVER_LOOPBACK_CALLBACK_ADDR", "127.0.0.1:8002")
	t.Setenv("COORDINATOR_GATEWAY_ADDRESS", "http://gateway.test")
	t.Setenv("COORDINATOR_GATEWAY_AUTH_SECRET_ENV", "CALLER_AUTH_SECRET")
	t.Setenv("COORDINATOR_PIPELINE_KV_CONNECTOR", "kv-nixl")

	for name, body := range map[string]string{
		"bare sections":   "server:\ngateway:\npipeline:\n",
		"bare subsection": "server:\n  loopback:\ngateway:\npipeline:\n",
	} {
		t.Run(name, func(t *testing.T) {
			path := writeConfig(t, body)

			// Unmarshal walks viper's keys in map order, so one load can pass by chance.
			for range 50 {
				cfg, err := Load(path)
				if err != nil {
					t.Fatalf("Load() error = %v", err)
				}
				got := []string{cfg.Server.ListenAddr, cfg.Gateway.Address, cfg.Gateway.AuthSecretEnv, cfg.Pipeline.KVConnector}
				want := []string{":9999", "http://gateway.test", "CALLER_AUTH_SECRET", "kv-nixl"}
				if !slices.Equal(got, want) {
					t.Fatalf("Load() = %q, want %q", got, want)
				}
				wantLoopback := FrontendLoopbackConfig{Engine: LoopbackEngineVLLM, FrontendAddr: "127.0.0.1:8001", CallbackAddr: "127.0.0.1:8002"}
				if !sameLoopback(cfg.Server.Loopback, wantLoopback) {
					t.Fatalf("server.loopback = %+v, want %+v", cfg.Server.Loopback, wantLoopback)
				}
				if cfg.Server.MetricsPort != 9090 || cfg.Gateway.MaxIdleConnsPerHost != 100 {
					t.Fatalf("defaults lost: metrics_port %d, max_idle_conns_per_host %d",
						cfg.Server.MetricsPort, cfg.Gateway.MaxIdleConnsPerHost)
				}
			}
		})
	}
}

// Neither the empty-section fill nor an env override may turn a malformed section into a valid one.
func TestLoadScalarSectionFails(t *testing.T) {
	for _, env := range []map[string]string{nil, {
		"COORDINATOR_SERVER_LISTEN_ADDR":     ":9999",
		"COORDINATOR_SERVER_LOOPBACK_ENGINE": LoopbackEngineVLLM,
		"COORDINATOR_GATEWAY_ADDRESS":        "http://gateway.test",
		"COORDINATOR_PIPELINE_KV_CONNECTOR":  "kv-sglang",
		"COORDINATOR_PIPELINE_WORKER_FORMAT": WorkerFormatTokens,

		"COORDINATOR_PIPELINE_KV_CONNECTOR_PARAMS_BOOTSTRAP_PORT": "9200",
	}} {
		for _, body := range []string{
			"server: 5\n", "server: []\n", "server:\n  loopback: bad\n", "gateway: text\n", "pipeline: true\n",
			"pipeline:\n  kv_connector_params: bad\n",
		} {
			t.Run(fmt.Sprintf("env=%t/%s", env != nil, strings.TrimSpace(body)), func(t *testing.T) {
				for k, val := range env {
					t.Setenv(k, val)
				}
				path := writeConfig(t, body)
				// Unmarshal walks viper's keys in map order, so one load can fail by chance.
				for range 50 {
					if _, err := Load(path); err == nil {
						t.Fatalf("Load(%q) succeeded, want an error", body)
					}
				}
			})
		}
	}
}

func TestLoadEnvOverrideCipherSuites(t *testing.T) {
	t.Setenv("COORDINATOR_SERVER_TLS_CIPHER_SUITES", "TLS_AES_128_GCM_SHA256,TLS_AES_256_GCM_SHA384")

	cfg, err := Load(writeConfig(t, "log_level: 2\n"))
	if err != nil {
		t.Fatalf("Load() error = %v", err)
	}
	want := []string{"TLS_AES_128_GCM_SHA256", "TLS_AES_256_GCM_SHA384"}
	if !slices.Equal(cfg.Server.TLSCipherSuites, want) {
		t.Errorf("server.tls_cipher_suites = %v, want %v", cfg.Server.TLSCipherSuites, want)
	}
}

func TestLoadHTTPAllowedPaths(t *testing.T) {
	cfg, err := Load(writeConfig(t, "server:\n  http_allowed_paths:\n  - /v1/example\n"))
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(cfg.Server.HTTPAllowedPaths, []string{"/v1/example"}) {
		t.Errorf("server.http_allowed_paths = %v, want [/v1/example]", cfg.Server.HTTPAllowedPaths)
	}
}

func TestLoadGRPCAllowedMethods(t *testing.T) {
	cfg, err := Load(writeConfig(t, "log_level: 2\n"))
	if err != nil {
		t.Fatalf("Load() error = %v", err)
	}
	if len(cfg.Server.GRPCAllowedMethods) != 0 {
		t.Errorf("server.grpc_allowed_methods = %v, want empty", cfg.Server.GRPCAllowedMethods)
	}

	cfg, err = Load(writeConfig(t, "server:\n  grpc_allowed_methods:\n  - /vllm.Control/GetModelInfo\n  - /vllm.Control/ListLoras\n"))
	if err != nil {
		t.Fatalf("Load() error = %v", err)
	}
	want := []string{"/vllm.Control/GetModelInfo", "/vllm.Control/ListLoras"}
	if !slices.Equal(cfg.Server.GRPCAllowedMethods, want) {
		t.Errorf("server.grpc_allowed_methods = %v, want %v", cfg.Server.GRPCAllowedMethods, want)
	}
}

func TestLoadEnvOverrideGRPCAllowedMethods(t *testing.T) {
	t.Setenv("COORDINATOR_SERVER_GRPC_ALLOWED_METHODS", "/vllm.Control/GetModelInfo,/vllm.Control/ListLoras")

	cfg, err := Load(writeConfig(t, "log_level: 2\n"))
	if err != nil {
		t.Fatalf("Load() error = %v", err)
	}
	want := []string{"/vllm.Control/GetModelInfo", "/vllm.Control/ListLoras"}
	if !slices.Equal(cfg.Server.GRPCAllowedMethods, want) {
		t.Errorf("server.grpc_allowed_methods = %v, want %v", cfg.Server.GRPCAllowedMethods, want)
	}
}

func TestLoadStepParams(t *testing.T) {
	const body = `log_level: 2
pipeline:
  forward_response_headers:
    - x-llm-d-disagg-revision
    - x-disagg-slice
  steps:
    - type: replace-media-urls
      params:
        download_timeout: 10s
        max_concurrent_downloads: 10
        allow_private_networks: true
        allowed_domains:
          - images.example.com
    - type: prefill
`
	cfg, err := Load(writeConfig(t, body))
	if err != nil {
		t.Fatalf("Load() error = %v", err)
	}

	if len(cfg.Pipeline.Steps) != 2 {
		t.Fatalf("got %d steps, want 2", len(cfg.Pipeline.Steps))
	}
	if got := cfg.Pipeline.ForwardResponseHeaders; len(got) != 2 || got[0] != "x-llm-d-disagg-revision" || got[1] != "x-disagg-slice" {
		t.Fatalf("pipeline.forward_response_headers = %v, want revision and slice headers", got)
	}

	first := cfg.Pipeline.Steps[0]
	if first.Type != "replace-media-urls" {
		t.Errorf("step[0].type = %q, want replace-media-urls", first.Type)
	}
	// Params is map[string]any, so each value keeps the type YAML decoded it
	// to; steps assert these at decode time. Pin the representative shapes.
	if v, ok := first.Params["download_timeout"].(string); !ok || v != "10s" {
		t.Errorf("download_timeout = %#v, want string \"10s\"", first.Params["download_timeout"])
	}
	if v, ok := first.Params["max_concurrent_downloads"].(int); !ok || v != 10 {
		t.Errorf("max_concurrent_downloads = %#v, want int 10", first.Params["max_concurrent_downloads"])
	}
	if v, ok := first.Params["allow_private_networks"].(bool); !ok || v != true {
		t.Errorf("allow_private_networks = %#v, want bool true", first.Params["allow_private_networks"])
	}
	if _, ok := first.Params["allowed_domains"].([]any); !ok {
		t.Errorf("allowed_domains = %#v, want []any", first.Params["allowed_domains"])
	}

	// A step with no params block decodes to a nil/empty map, not an error.
	if cfg.Pipeline.Steps[1].Type != "prefill" {
		t.Errorf("step[1].type = %q, want prefill", cfg.Pipeline.Steps[1].Type)
	}
	if len(cfg.Pipeline.Steps[1].Params) != 0 {
		t.Errorf("step[1].params = %#v, want empty", cfg.Pipeline.Steps[1].Params)
	}
}

func TestLoadExplicitEmptyForwardResponseHeaders(t *testing.T) {
	cfg, err := Load(writeConfig(t, "pipeline:\n  forward_response_headers: []\n"))
	if err != nil {
		t.Fatalf("Load() error = %v", err)
	}
	if len(cfg.Pipeline.ForwardResponseHeaders) != 0 {
		t.Fatalf("pipeline.forward_response_headers = %v, want explicitly disabled", cfg.Pipeline.ForwardResponseHeaders)
	}
}

func TestLoadMaxStepReruns(t *testing.T) {
	cfg, err := Load(writeConfig(t, "pipeline:\n  max_step_reruns: 1\n"))
	if err != nil {
		t.Fatalf("Load() error = %v", err)
	}
	if got := cfg.Pipeline.MaxStepReruns; got != 1 {
		t.Fatalf("pipeline.max_step_reruns = %d, want 1", got)
	}
}

func TestLoadMissingFile(t *testing.T) {
	if _, err := Load(filepath.Join(t.TempDir(), "does-not-exist.yaml")); err == nil {
		t.Fatal("Load() of missing file: got nil error, want failure")
	}
}

func TestLoadLoopback(t *testing.T) {
	t.Setenv("COORDINATOR_SERVER_LOOPBACK_CALLBACK_ADDR", "127.0.0.1:8081")
	t.Setenv("COORDINATOR_SERVER_LOOPBACK_MAX_INFLIGHT", "16")
	cfg, err := Load(writeConfig(t, `server:
  loopback:
    engine: vllm
    frontend_addr: "127.0.0.1:8000"
pipeline:
  worker_protocol: grpc
`))
	if err != nil {
		t.Fatal(err)
	}
	want := FrontendLoopbackConfig{Engine: "vllm", FrontendAddr: "127.0.0.1:8000", CallbackAddr: "127.0.0.1:8081", MaxInflight: 16}
	if !sameLoopback(cfg.Server.Loopback, want) {
		t.Errorf("loopback = %+v, want %+v", cfg.Server.Loopback, want)
	}
}

// sameLoopback compares loopback configs, reading a nil and an empty
// forward_media as equal.
func sameLoopback(a, b FrontendLoopbackConfig) bool {
	return a.Engine == b.Engine && a.FrontendAddr == b.FrontendAddr && a.CallbackAddr == b.CallbackAddr &&
		a.MaxInflight == b.MaxInflight && slices.Equal(a.ForwardMedia, b.ForwardMedia)
}

func TestLoadLoopbackForwardMedia(t *testing.T) {
	const body = `server:
  loopback:
    engine: vllm
    frontend_addr: "127.0.0.1:8000"
    callback_addr: "127.0.0.1:8081"
%s
pipeline:
  worker_protocol: grpc
`
	cfg, err := Load(writeConfig(t, fmt.Sprintf(body, "")))
	if err != nil {
		t.Fatal(err)
	}
	if len(cfg.Server.Loopback.ForwardMedia) != 0 {
		t.Errorf("forward_media default = %q, want empty", cfg.Server.Loopback.ForwardMedia)
	}
	cfg, err = Load(writeConfig(t, fmt.Sprintf(body, "    forward_media: [image]")))
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(cfg.Server.Loopback.ForwardMedia, []string{string(request.ModalityImage)}) {
		t.Errorf("forward_media = %q, want [image]", cfg.Server.Loopback.ForwardMedia)
	}
	t.Setenv("COORDINATOR_SERVER_LOOPBACK_FORWARD_MEDIA", "image")
	cfg, err = Load(writeConfig(t, fmt.Sprintf(body, "")))
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(cfg.Server.Loopback.ForwardMedia, []string{string(request.ModalityImage)}) {
		t.Errorf("forward_media from env = %q, want [image]", cfg.Server.Loopback.ForwardMedia)
	}
}

func TestValidateLoopbackForwardMedia(t *testing.T) {
	base := ServerConfig{ListenAddr: ":8080", MetricsPort: 9090, Loopback: FrontendLoopbackConfig{
		Engine: LoopbackEngineVLLM, FrontendAddr: "127.0.0.1:8000", CallbackAddr: "127.0.0.1:8081",
	}}
	for _, tc := range []struct {
		name, engine, protocol string
		forward                []string
		wantErr                string
	}{
		{"image", LoopbackEngineVLLM, WorkerProtocolGRPC, []string{"image"}, ""},
		{"video", LoopbackEngineVLLM, WorkerProtocolGRPC, []string{"video"}, `supports only "image"`},
		{"uppercase", LoopbackEngineVLLM, WorkerProtocolGRPC, []string{"Image"}, `supports only "image"`},
		{"duplicate", LoopbackEngineVLLM, WorkerProtocolGRPC, []string{"image", "image"}, "twice"},
		{"sglang", LoopbackEngineSGLang, WorkerProtocolHTTP, []string{"image"}, `requires server.loopback.engine "vllm"`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := base
			cfg.Loopback.Engine = tc.engine
			cfg.Loopback.ForwardMedia = tc.forward
			err := cfg.ValidateLoopback(tc.protocol)
			if tc.wantErr == "" {
				if err != nil {
					t.Fatalf("ValidateLoopback() error = %v", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("ValidateLoopback() error = %v, want %q", err, tc.wantErr)
			}
		})
	}
}
