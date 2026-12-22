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
	"math/big"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/engine"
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
		MaxIdleConnsPerHost: 16,
		IdleConnTimeout:     90 * time.Second,
		InsecureSkipVerify:  true,
	}, cfg.backend)
	assert.Equal(t, routerServerConfig{MetricsEndpointAuth: true}, cfg.server)
	assert.Equal(t, 0, cfg.decisionsHistory)
	assert.Equal(t, 5, cfg.decisionsTopEndpoints)

	def := engine.DefaultConfig()
	assert.Equal(t, "pool", cfg.engine.PoolName)
	assert.Equal(t, def.RequestBodyMemoryLimit, cfg.engine.RequestBodyMemoryLimit)
	assert.Equal(t, def.RefreshMetricsInterval, cfg.engine.RefreshMetricsInterval)
	assert.Equal(t, def.FairnessIDMetricLabelLimit, cfg.engine.FairnessIDMetricLabelLimit)
	assert.True(t, cfg.engine.EnableRequestIDResponseHeader)
	wantBody := min(64*mib, def.RequestBodyMemoryLimit/2)
	assert.Equal(t, int(wantBody), cfg.engine.MaxRequestBodySize)
	assert.Equal(t, max(1, wantBody/mib), cfg.coordinator.Server.MaxRequestBodySize)
}

// Keys without a default need an env binding, or Unmarshal skips them.
func TestLoadConfig_EnvOverrides(t *testing.T) {
	t.Setenv("COORDINATOR_EPP_POOL_NAME", "env-pool")
	t.Setenv("COORDINATOR_SERVER_TRUST_FORWARDED_HEADERS", "true")
	t.Setenv("COORDINATOR_BACKEND_CA_CERT_PATH", "/etc/router/ca.pem")
	cfg, err := loadConfig(writeConfig(t, "epp:\n  config_text: \"{}\"\n"))
	require.NoError(t, err)

	assert.Equal(t, "env-pool", cfg.engine.PoolName)
	assert.True(t, cfg.server.TrustForwardedHeaders)
	assert.Equal(t, "/etc/router/ca.pem", cfg.backend.CACertPath)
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
			name:          "explicit_server_limit_applies_to_both_layers",
			body:          "server:\n  max_request_body_size: 8\nepp:\n  request_body_memory_limit: 1Gi\n",
			wantBudget:    1 << 30,
			wantEngine:    8 * mib,
			wantServerMiB: 8,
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
			name: "loopback_block",
			body: "server:\n  loopback:\n    engine: vllm\n    frontend_addr: 127.0.0.1:8000\n    callback_addr: 127.0.0.1:8001\n" + eppBlock,
			want: "server.loopback is not supported",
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
		rt, err := b.podTransport()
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

func TestPodTransport_InvalidCACert(t *testing.T) {
	path := filepath.Join(t.TempDir(), "bad.pem")
	require.NoError(t, os.WriteFile(path, []byte("not a certificate"), 0o600))
	_, err := backendConfig{Scheme: "https", CACertPath: path}.podTransport()
	require.ErrorContains(t, err, "no valid CA certificates")
}
