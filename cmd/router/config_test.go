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
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"maps"
	"math"
	"math/big"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"runtime/debug"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/labels"
	"sigs.k8s.io/yaml"

	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline/builder"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	sourcehttp "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/http"
)

const mib = 1 << 20

// eppBlock is an epp block that passes engine.Config validation.
const eppBlock = `
epp:
  pool_name: pool
  config_text: "{}"
`

func writeConfig(t *testing.T, body string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "router.yaml")
	require.NoError(t, os.WriteFile(path, []byte(body), 0o600))
	return path
}

func TestLoadConfig_Defaults(t *testing.T) {
	cfg, err := loadConfig(writeConfig(t, eppBlock))
	require.NoError(t, err)

	assert.Equal(t, backendConfig{
		Scheme:              "http",
		Timeout:             60 * time.Second,
		MaxIdleConns:        1000,
		MaxIdleConnsPerHost: 100,
		IdleConnTimeout:     4 * time.Second,
	}, cfg.backend)
	assert.Equal(t, routerServerConfig{MetricsEndpointAuth: true}, cfg.server)
	assert.Equal(t, 0, cfg.decisionsHistory)
	assert.Equal(t, 5, cfg.decisionsTopEndpoints)
	assert.False(t, cfg.schedulingCapture)

	def := engine.DefaultConfig()
	assert.Equal(t, "pool", cfg.engine.PoolName)
	assert.Equal(t, def.RequestBodyMemoryLimit, cfg.engine.RequestBodyMemoryLimit)
	assert.Equal(t, def.RefreshMetricsInterval, cfg.engine.RefreshMetricsInterval)
	assert.Equal(t, def.FairnessIDMetricLabelLimit, cfg.engine.FairnessIDMetricLabelLimit)
	assert.True(t, cfg.engine.EnableRequestIDResponseHeader)
	wantBody := min(64*mib, def.RequestBodyMemoryLimit/2)
	assert.Equal(t, int(wantBody), cfg.engine.MaxRequestBodySize)
	assert.Equal(t, wantBody/mib, cfg.coordinator.Server.MaxRequestBodySize)
}

const exampleFile = "../../config/router/router.yaml"

// commentedKey matches a commented key of the example file: a key of the top
// level, of the server and epp blocks, or of the commented backend block.
var commentedKey = regexp.MustCompile(`(?m)^( *)# ((?:  )?[a-z_]+:.*)$`)

func TestLoadConfig_ExampleFile(t *testing.T) {
	cfg, err := loadConfig(exampleFile)
	require.NoError(t, err)

	assert.Equal(t, "kv-nixl", cfg.coordinator.Pipeline.KVConnector)
	assert.Equal(t, "/config/default-plugins.yaml", cfg.engine.ConfigFile)
	assert.False(t, cfg.engine.AllowExperimentalPlugins)
	assert.Equal(t, "app=my-model-server", cfg.engine.EndpointSelector.String())
	assert.Equal(t, []int{8000}, cfg.engine.EndpointTargetPorts)

	// Build rejects a step type that does not exist.
	_, err = builder.Build(cfg.coordinator, gateway.New(config.GatewayConfig{}))
	require.NoError(t, err)
}

// Each commented value of the example file is the default of its key: the
// file with those values set loads the same config as the file as it is.
func TestLoadConfig_ExampleFileDefaults(t *testing.T) {
	// The default of server.max_request_body_size depends on the memory limit.
	previous := debug.SetMemoryLimit(math.MaxInt64)
	t.Cleanup(func() { debug.SetMemoryLimit(previous) })

	want, err := loadConfig(exampleFile)
	require.NoError(t, err)

	body, err := os.ReadFile(exampleFile)
	require.NoError(t, err)
	got, err := loadConfig(writeConfig(t, commentedKey.ReplaceAllString(string(body), "$1$2")))
	require.NoError(t, err)

	opts := []cmp.Option{
		cmpopts.EquateEmpty(),
		cmp.AllowUnexported(routerConfig{}),
		// The map holds the server keys that are set in the file.
		cmpopts.IgnoreFields(routerServerConfig{}, "Coordinator"),
		cmp.Comparer(func(a, b labels.Selector) bool { return a.String() == b.String() }),
	}
	assert.Empty(t, cmp.Diff(want, got, opts...))
}

// The example file lists each backend and epp key and each server key that
// cmd/router adds, and has no server key that no config reads.
func TestLoadConfig_ExampleFileKeys(t *testing.T) {
	body, err := os.ReadFile(exampleFile)
	require.NoError(t, err)
	var file struct {
		Server  map[string]any `json:"server"`
		Backend map[string]any `json:"backend"`
		EPP     map[string]any `json:"epp"`
	}
	require.NoError(t, yaml.Unmarshal([]byte(commentedKey.ReplaceAllString(string(body), "$1$2")), &file))

	routerServerKeys := configKeys(reflect.TypeFor[routerServerConfig]())
	serverKeys := slices.Collect(maps.Keys(file.Server))
	assert.ElementsMatch(t, configKeys(reflect.TypeFor[backendConfig]()), slices.Collect(maps.Keys(file.Backend)))
	assert.ElementsMatch(t, configKeys(reflect.TypeFor[eppConfig]()), slices.Collect(maps.Keys(file.EPP)))
	assert.Subset(t, serverKeys, routerServerKeys)
	assert.Subset(t, append(routerServerKeys, configKeys(reflect.TypeFor[config.ServerConfig]())...), serverKeys)
}

// configKeys returns the config keys of the fields of structType.
func configKeys(structType reflect.Type) []string {
	var keys []string
	for i := range structType.NumField() {
		if key, _, _ := strings.Cut(structType.Field(i).Tag.Get("mapstructure"), ","); key != "" {
			keys = append(keys, key)
		}
	}
	return keys
}

func TestLoadConfig_RemovesDuplicateTargetPorts(t *testing.T) {
	cfg, err := loadConfig(writeConfig(t, `
epp:
  config_text: "{}"
  endpoint_selector: app=vllm
  endpoint_target_ports: [8001, 8000, 8001]
`))
	require.NoError(t, err)
	assert.Equal(t, []int{8001, 8000}, cfg.engine.EndpointTargetPorts)
}

// Keys without a default need an env binding, or Unmarshal skips them.
func TestLoadConfig_EnvOverrides(t *testing.T) {
	t.Setenv("COORDINATOR_EPP_POOL_NAME", "env-pool")
	t.Setenv("COORDINATOR_SERVER_TRUST_FORWARDED_HEADERS", "true")
	t.Setenv("COORDINATOR_BACKEND_CA_CERT_PATH", "/etc/router/ca.pem")
	cfg, err := loadConfig(writeConfig(t, "backend:\n  scheme: https\nepp:\n  config_text: \"{}\"\n"))
	require.NoError(t, err)

	assert.Equal(t, "env-pool", cfg.engine.PoolName)
	assert.True(t, cfg.server.TrustForwardedHeaders)
	assert.Equal(t, "/etc/router/ca.pem", cfg.backend.CACertPath)
}

// The Helm chart sets these variables on the pod, as for cmd/epp.
func TestLoadConfig_EnvDefaults(t *testing.T) {
	t.Setenv("NAMESPACE", "env-ns")
	t.Setenv("POD_NAME", "router-0")
	t.Setenv("EPP_STARTUP_CONFIG_REVISION", "rev-1")
	cfg, err := loadConfig(writeConfig(t, eppBlock))
	require.NoError(t, err)

	assert.Equal(t, "env-ns", cfg.engine.PoolNamespace)
	assert.Equal(t, "router-0", cfg.engine.PodName)
	assert.Equal(t, "rev-1", cfg.engine.StartupConfigRevision)
}

// A Deployment moved over from cmd/coordinator can keep the variable.
func TestLoadConfig_GatewayAddressFromEnv(t *testing.T) {
	t.Setenv("COORDINATOR_GATEWAY_ADDRESS", "http://envoy")
	_, err := loadConfig(writeConfig(t, eppBlock))
	require.ErrorContains(t, err, "gateway is not supported")
}

// A section with no children reads as null. Without an empty map in its
// place, whether an env override beats a default depends on map order, so
// the load repeats.
func TestLoadConfig_EmptySectionEnvOverrides(t *testing.T) {
	t.Setenv("COORDINATOR_SERVER_METRICS_ENDPOINT_AUTH", "false")
	t.Setenv("COORDINATOR_BACKEND_SCHEME", "https")
	t.Setenv("COORDINATOR_BACKEND_INSECURE_SKIP_VERIFY", "true")
	t.Setenv("COORDINATOR_EPP_POOL_NAME", "env-pool")
	t.Setenv("COORDINATOR_EPP_CONFIG_TEXT", "{}")
	path := writeConfig(t, "server:\nbackend:\nepp:\n")
	for range 20 {
		cfg, err := loadConfig(path)
		require.NoError(t, err)
		require.False(t, cfg.server.MetricsEndpointAuth)
		require.Equal(t, "https", cfg.backend.Scheme)
		require.True(t, cfg.backend.InsecureSkipVerify)
		require.Equal(t, "env-pool", cfg.engine.PoolName)
	}
}

func TestLoadConfig_BodyLimits(t *testing.T) {
	for _, tc := range []struct {
		name          string
		body          string
		wantBudget    int64
		wantEngine    int
		wantServerMiB int64
	}{
		{
			name:          "quantity_clamps_default_to_half_the_budget",
			body:          "epp:\n  request_body_memory_limit: 100Mi\n",
			wantBudget:    100 * mib,
			wantEngine:    50 * mib,
			wantServerMiB: 50,
		},
		{
			name:          "byte_count",
			body:          "epp:\n  request_body_memory_limit: 1073741824\n",
			wantBudget:    1 << 30,
			wantEngine:    64 * mib,
			wantServerMiB: 64,
		},
		{
			name:          "byte_suffix",
			body:          "epp:\n  request_body_memory_limit: 100MiB\n",
			wantBudget:    100 * mib,
			wantEngine:    50 * mib,
			wantServerMiB: 50,
		},
		{
			name:          "smallest_budget",
			body:          "epp:\n  request_body_memory_limit: 2Mi\n",
			wantBudget:    2 * mib,
			wantEngine:    mib,
			wantServerMiB: 1,
		},
		{
			name:          "explicit_server_limit_keeps_engine_default",
			body:          "server:\n  max_request_body_size: 8\nepp:\n  request_body_memory_limit: 1Gi\n",
			wantBudget:    1 << 30,
			wantEngine:    64 * mib,
			wantServerMiB: 8,
		},
		{
			name:          "explicit_server_limit_above_engine_default",
			body:          "server:\n  max_request_body_size: 128\nepp:\n  request_body_memory_limit: 1Gi\n",
			wantBudget:    1 << 30,
			wantEngine:    128 * mib,
			wantServerMiB: 128,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg, err := loadConfig(writeConfig(t, tc.body+"  pool_name: pool\n  config_text: \"{}\"\n"))
			require.NoError(t, err)
			assert.Equal(t, tc.wantBudget, cfg.engine.RequestBodyMemoryLimit)
			assert.Equal(t, tc.wantEngine, cfg.engine.MaxRequestBodySize)
			assert.Equal(t, tc.wantServerMiB, cfg.coordinator.Server.MaxRequestBodySize)
		})
	}
}

func TestLoadConfig_Errors(t *testing.T) {
	for _, tc := range []struct {
		name string
		body string
		want string
	}{
		{
			name: "gateway_block",
			body: "gateway:\n  address: http://envoy\n" + eppBlock,
			want: "gateway is not supported",
		},
		{
			name: "loopback_sglang",
			body: "server:\n  loopback:\n    engine: sglang\n    frontend_addr: 127.0.0.1:8000\n    callback_addr: 127.0.0.1:8001\n" + eppBlock,
			want: "server.loopback.engine must be",
		},
		{
			name: "server_limit_zero",
			body: "server:\n  max_request_body_size: 0\n" + eppBlock,
			want: "server.max_request_body_size must be positive",
		},
		{
			name: "bad_quantity",
			body: eppBlock + "  request_body_memory_limit: lots\n",
			want: "epp.request_body_memory_limit",
		},
		{
			name: "fractional_quantity",
			body: eppBlock + "  request_body_memory_limit: 100m\n",
			want: "must be a positive whole number of bytes",
		},
		{
			name: "budget_below_two_mib",
			body: eppBlock + "  request_body_memory_limit: \"2097151\"\n",
			want: "set it to at least 2Mi",
		},
		{
			name: "unknown_epp_key",
			body: eppBlock + "  poolname: pool\n",
			want: "poolname",
		},
		{
			name: "unknown_top_level_key",
			body: "backends:\n  scheme: https\n" + eppBlock,
			want: "unknown config keys: backends",
		},
		{
			name: "unknown_server_key",
			body: "server:\n  enable_pprofs: true\n" + eppBlock,
			want: "unknown config keys: server.enable_pprofs",
		},
		{
			name: "unknown_pipeline_key",
			body: "pipeline:\n  decode_headers_timeout: 30s\n" + eppBlock,
			want: "unknown config keys: pipeline.decode_headers_timeout",
		},
		{
			name: "unknown_backend_key",
			body: "backend:\n  read_timeout: 5s\n" + eppBlock,
			want: "read_timeout",
		},
		{
			name: "unknown_backend_key_without_a_value",
			body: "backend:\n  schemes:\n" + eppBlock,
			want: "unknown config keys: backend.schemes",
		},
		{
			name: "unknown_epp_key_without_a_value",
			body: eppBlock + "  poolname: {}\n",
			want: "unknown config keys: epp.poolname",
		},
		{
			name: "server_limit_above_budget",
			body: "server:\n  max_request_body_size: 64\n" + eppBlock + "  request_body_memory_limit: 32Mi\n",
			want: "must not exceed request-body-memory-limit",
		},
		{
			name: "bad_scheme",
			body: "backend:\n  scheme: ftp\n" + eppBlock,
			want: "backend.scheme",
		},
		{
			name: "backend_not_a_mapping",
			body: "backend: [http]\n" + eppBlock,
			want: "backend must be a mapping",
		},
		{
			name: "negative_backend_timeout",
			body: "backend:\n  timeout: -1s\n" + eppBlock,
			want: "backend.timeout",
		},
		{
			name: "ca_cert_path_without_https",
			body: "backend:\n  ca_cert_path: /etc/router/ca.pem\n" + eppBlock,
			want: "backend.ca_cert_path",
		},
		{
			name: "client_cert_without_key",
			body: "backend:\n  scheme: https\n  client_cert_path: /etc/router/tls.crt\n" + eppBlock,
			want: "backend.client_cert_path and backend.client_key_path must be set together",
		},
		{
			name: "client_key_without_cert",
			body: "backend:\n  scheme: https\n  client_key_path: /etc/router/tls.key\n" + eppBlock,
			want: "backend.client_cert_path and backend.client_key_path must be set together",
		},
		{
			name: "client_cert_without_https",
			body: "backend:\n  client_cert_path: /etc/router/tls.crt\n  client_key_path: /etc/router/tls.key\n" + eppBlock,
			want: `backend.client_cert_path requires backend.scheme "https"`,
		},
		{
			name: "client_cert_without_idle_conn_timeout",
			body: "backend:\n  scheme: https\n  client_cert_path: /etc/router/tls.crt\n  client_key_path: /etc/router/tls.key\n  idle_conn_timeout: 0s\n" + eppBlock,
			want: "backend.idle_conn_timeout must be positive when backend.client_cert_path is set, got 0s",
		},
		{
			name: "metrics_bind_address_with_port",
			body: "server:\n  metrics_bind_address: 0.0.0.0:9090\n" + eppBlock,
			want: "server.metrics_bind_address",
		},
		{
			name: "metrics_tls_without_auth",
			body: "server:\n  metrics_cert_dir: /etc/router/metrics\n  metrics_endpoint_auth: false\n" + eppBlock,
			want: "server.metrics_cert_dir",
		},
		{
			name: "negative_decision_history",
			body: eppBlock + "  scheduling_decisions_history: -1\n",
			want: "epp.scheduling_decisions_history",
		},
		{
			name: "scheduling_capture_without_auth",
			body: "server:\n  metrics_endpoint_auth: false\n" + eppBlock + "  enable_scheduling_capture: true\n",
			want: "epp.enable_scheduling_capture requires server.metrics_endpoint_auth",
		},
		{
			name: "bad_endpoint_selector",
			body: eppBlock + "  endpoint_selector: \"a in (\"\n",
			want: "epp.endpoint_selector",
		},
		{
			name: "decision_history_without_endpoints",
			body: eppBlock + "  scheduling_decisions_history: 10\n  scheduling_decisions_top_endpoints: 0\n",
			want: "epp.scheduling_decisions_top_endpoints",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := loadConfig(writeConfig(t, tc.body))
			require.ErrorContains(t, err, tc.want)
		})
	}
}

// untrustedCA is a self-signed CA that did not sign the test pod's certificate.
var untrustedCA = sync.OnceValues(func() ([]byte, error) {
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		return nil, err
	}
	tmpl := &x509.Certificate{
		SerialNumber:          big.NewInt(1),
		Subject:               pkix.Name{CommonName: "untrusted-ca"},
		NotBefore:             time.Now().Add(-time.Hour),
		NotAfter:              time.Now().Add(time.Hour),
		IsCA:                  true,
		KeyUsage:              x509.KeyUsageCertSign,
		BasicConstraintsValid: true,
	}
	return x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
})

// clientCert is a self-signed client certificate and its key, in PEM.
type clientCert struct{ cert, key []byte }

func newClientCert(commonName string) (clientCert, error) {
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		return clientCert{}, err
	}
	tmpl := &x509.Certificate{
		SerialNumber: big.NewInt(2),
		Subject:      pkix.Name{CommonName: commonName},
		NotBefore:    time.Now().Add(-time.Hour),
		NotAfter:     time.Now().Add(time.Hour),
		KeyUsage:     x509.KeyUsageDigitalSignature,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageClientAuth},
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
	if err != nil {
		return clientCert{}, err
	}
	keyDER, err := x509.MarshalECPrivateKey(key)
	if err != nil {
		return clientCert{}, err
	}
	return clientCert{
		cert: pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}),
		key:  pem.EncodeToMemory(&pem.Block{Type: "EC PRIVATE KEY", Bytes: keyDER}),
	}, nil
}

var (
	clientCertV1 = sync.OnceValues(func() (clientCert, error) { return newClientCert("client-v1") })
	clientCertV2 = sync.OnceValues(func() (clientCert, error) { return newClientCert("client-v2") })
)

func writeClientCert(t *testing.T, c clientCert, certPath, keyPath string) {
	t.Helper()
	require.NoError(t, os.WriteFile(certPath, c.cert, 0o600))
	require.NoError(t, os.WriteFile(keyPath, c.key, 0o600))
}

func writePEM(t *testing.T, der []byte) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "ca.pem")
	require.NoError(t, os.WriteFile(path, pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}), 0o600))
	return path
}

func TestPodTransport_HTTPS(t *testing.T) {
	pod := httptest.NewTLSServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	t.Cleanup(pod.Close)
	podCA := writePEM(t, pod.Certificate().Raw)
	otherDER, err := untrustedCA()
	require.NoError(t, err)
	otherCA := writePEM(t, otherDER)
	call := func(t *testing.T, b backendConfig) error {
		t.Helper()
		rt, _, err := b.podTransport()
		require.NoError(t, err)
		req, err := http.NewRequestWithContext(t.Context(), http.MethodGet, pod.URL, nil)
		require.NoError(t, err)
		resp, err := rt.RoundTrip(req)
		if err == nil {
			_ = resp.Body.Close()
		}
		return err
	}

	for _, tc := range []struct {
		name    string
		backend backendConfig
	}{
		{name: "skip_verify_without_ca", backend: backendConfig{Scheme: "https", InsecureSkipVerify: true}},
		{name: "ca_verifies_pod", backend: backendConfig{Scheme: "https", CACertPath: podCA}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			require.NoError(t, call(t, tc.backend))
		})
	}

	for _, tc := range []struct {
		name    string
		backend backendConfig
	}{
		{name: "ca_overrides_skip_verify", backend: backendConfig{Scheme: "https", InsecureSkipVerify: true, CACertPath: otherCA}},
		{name: "verify_without_ca", backend: backendConfig{Scheme: "https"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var verifyErr *tls.CertificateVerificationError
			require.ErrorAs(t, call(t, tc.backend), &verifyErr)
		})
	}
}

func TestPodTransport_InvalidTLSFiles(t *testing.T) {
	path := filepath.Join(t.TempDir(), "bad.pem")
	require.NoError(t, os.WriteFile(path, []byte("not a certificate"), 0o600))
	for _, tc := range []struct {
		name    string
		backend backendConfig
		want    error
	}{
		{name: "invalid_ca_cert", backend: backendConfig{Scheme: "https", CACertPath: path}, want: sourcehttp.ErrNoValidCACerts},
		{name: "invalid_client_cert", backend: backendConfig{Scheme: "https", ClientCertPath: path, ClientKeyPath: path}, want: sourcehttp.ErrLoadClientCert},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, _, err := tc.backend.podTransport()
			require.ErrorIs(t, err, tc.want)
		})
	}
}
