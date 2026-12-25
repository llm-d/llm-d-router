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

package runner

import (
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"math/big"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/spf13/pflag"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

// writeSelfSignedMetricsCert writes tls.crt and tls.key to dir. The returned
// certificate is self-signed, so it serves as server cert, client CA and
// client cert at once.
func writeSelfSignedMetricsCert(t *testing.T, dir string) (tls.Certificate, *x509.Certificate) {
	t.Helper()
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	require.NoError(t, err)
	tmpl := &x509.Certificate{
		SerialNumber:          big.NewInt(1),
		Subject:               pkix.Name{CommonName: "metrics"},
		NotBefore:             time.Now().Add(-time.Hour),
		NotAfter:              time.Now().Add(time.Hour),
		IsCA:                  true,
		BasicConstraintsValid: true,
		KeyUsage:              x509.KeyUsageDigitalSignature | x509.KeyUsageCertSign,
		ExtKeyUsage:           []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth, x509.ExtKeyUsageClientAuth},
		IPAddresses:           []net.IP{net.ParseIP("127.0.0.1")},
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
	require.NoError(t, err)
	leaf, err := x509.ParseCertificate(der)
	require.NoError(t, err)
	keyDER, err := x509.MarshalECPrivateKey(key)
	require.NoError(t, err)
	certPEM := pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der})
	keyPEM := pem.EncodeToMemory(&pem.Block{Type: "EC PRIVATE KEY", Bytes: keyDER})
	require.NoError(t, os.WriteFile(filepath.Join(dir, "tls.crt"), certPEM, 0o600))
	require.NoError(t, os.WriteFile(filepath.Join(dir, "tls.key"), keyPEM, 0o600))
	pair, err := tls.X509KeyPair(certPEM, keyPEM)
	require.NoError(t, err)
	return pair, leaf
}

// startFileDiscoveryWithMetricsTLS runs the file-discovery mode with the
// endpoints API enabled and returns the host:port of its metrics server.
func startFileDiscoveryWithMetricsTLS(t *testing.T, certDir, clientCAFile string) string {
	t.Helper()
	rawURL, _, _ := startFileDiscoveryForEndpointsAPI(t, true, func(opts *runserver.Options) {
		fs := pflag.NewFlagSet(t.Name(), pflag.ContinueOnError)
		opts.AddFlags(fs)
		require.NoError(t, fs.Parse([]string{
			"--pool-name", testPoolName,
			"--metrics-cert-dir", certDir,
			"--metrics-client-ca-file", clientCAFile,
		}))
		// Run applies the same checks before it selects the mode.
		require.NoError(t, opts.Complete())
		require.NoError(t, opts.Validate())
	})
	u, err := url.Parse(rawURL)
	require.NoError(t, err)
	require.Eventually(t, func() bool {
		conn, err := net.DialTimeout("tcp", u.Host, 200*time.Millisecond)
		if err != nil {
			return false
		}
		_ = conn.Close()
		return true
	}, 10*time.Second, 10*time.Millisecond, "metrics server did not accept connections")
	return u.Host
}

// metricsClient returns a client that trusts root and presents clientCerts. It
// opens a new connection for each request.
func metricsClient(root *x509.Certificate, clientCerts ...tls.Certificate) *http.Client {
	roots := x509.NewCertPool()
	roots.AddCert(root)
	return &http.Client{
		Timeout: 2 * time.Second,
		Transport: &http.Transport{
			DisableKeepAlives: true,
			TLSClientConfig: &tls.Config{
				RootCAs:      roots,
				Certificates: clientCerts,
				MinVersion:   tls.VersionTLS12,
			},
		},
	}
}

func requireStatus(t *testing.T, client *http.Client, url string, want int) {
	t.Helper()
	resp, err := client.Get(url)
	require.NoError(t, err)
	defer resp.Body.Close()
	require.Equal(t, want, resp.StatusCode, "GET %s", url)
}

// TestRunWithFileDiscovery_MetricsTLS checks that --metrics-cert-dir and
// --metrics-client-ca-file apply to the metrics server of the file-discovery
// mode.
func TestRunWithFileDiscovery_MetricsTLS(t *testing.T) {
	t.Run("cert_dir_and_client_ca", func(t *testing.T) {
		certDir := t.TempDir()
		pair, leaf := writeSelfSignedMetricsCert(t, certDir)
		addr := startFileDiscoveryWithMetricsTLS(t, certDir, filepath.Join(certDir, "tls.crt"))

		// A Go TLS server answers a plain HTTP request with 400.
		for _, path := range []string{"/metrics", engine.PluginStateDebugPath, engine.EndpointsAPIPath} {
			requireStatus(t, metricsClient(leaf, pair), "http://"+addr+path, http.StatusBadRequest)
		}
		requireStatus(t, metricsClient(leaf, pair), "https://"+addr+"/metrics", http.StatusOK)

		resp, err := metricsClient(leaf).Get("https://" + addr + "/metrics")
		if err == nil {
			_ = resp.Body.Close()
		}
		require.ErrorContains(t, err, "certificate required")
	})

	t.Run("cert_dir_only", func(t *testing.T) {
		certDir := t.TempDir()
		_, leaf := writeSelfSignedMetricsCert(t, certDir)
		addr := startFileDiscoveryWithMetricsTLS(t, certDir, "")

		requireStatus(t, metricsClient(leaf), "http://"+addr+"/metrics", http.StatusBadRequest)
		requireStatus(t, metricsClient(leaf), "https://"+addr+"/metrics", http.StatusOK)
	})

	t.Run("reloads_rotated_key_pair", func(t *testing.T) {
		certDir := t.TempDir()
		_, oldLeaf := writeSelfSignedMetricsCert(t, certDir)
		addr := startFileDiscoveryWithMetricsTLS(t, certDir, "")
		requireStatus(t, metricsClient(oldLeaf), "https://"+addr+"/metrics", http.StatusOK)

		_, newLeaf := writeSelfSignedMetricsCert(t, certDir)
		client := metricsClient(newLeaf)
		require.Eventually(t, func() bool {
			resp, err := client.Get("https://" + addr + "/metrics")
			if err != nil {
				return false
			}
			_ = resp.Body.Close()
			return resp.StatusCode == http.StatusOK
		}, 10*time.Second, 50*time.Millisecond, "metrics server did not pick up the new key pair")
	})
}

// TestRunWithFileDiscovery_InvalidMetricsTLSFiles checks that readable but
// invalid files stop the EPP instead of falling back to plain HTTP.
func TestRunWithFileDiscovery_InvalidMetricsTLSFiles(t *testing.T) {
	validDir := t.TempDir()
	writeSelfSignedMetricsCert(t, validDir)
	invalidDir := t.TempDir()
	for _, name := range []string{"tls.crt", "tls.key"} {
		require.NoError(t, os.WriteFile(filepath.Join(invalidDir, name), []byte("not a pem"), 0o600))
	}

	tests := []struct {
		name         string
		certDir      string
		clientCAFile string
		wantErr      string
	}{
		{name: "invalid_key_pair", certDir: invalidDir, wantErr: "metrics TLS: load key pair"},
		{name: "invalid_client_ca", certDir: validDir, clientCAFile: filepath.Join(invalidDir, "tls.crt"), wantErr: "no valid CA certs in metrics client CA file"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			opts := runserver.NewOptions()
			opts.MetricsCertDir = tc.certDir
			opts.MetricsClientCAFile = tc.clientCAFile

			ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
			defer cancel()
			err := NewRunner().runWithFileDiscovery(ctx, opts, nil)
			require.ErrorContains(t, err, tc.wantErr)
		})
	}
}
