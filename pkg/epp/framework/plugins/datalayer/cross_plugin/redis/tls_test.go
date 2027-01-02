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

package redis

import (
	"bufio"
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/json"
	"encoding/pem"
	"fmt"
	"io"
	"math/big"
	"net"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

type testCA struct {
	cert    *x509.Certificate
	key     *ecdsa.PrivateKey
	pemData []byte
}

func buildTestCA(t *testing.T) *testCA {
	t.Helper()
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	require.NoError(t, err)
	now := time.Now().Add(-time.Hour)
	tmpl := &x509.Certificate{
		SerialNumber:          big.NewInt(1),
		Subject:               pkix.Name{CommonName: "redis-syncer-test-ca"},
		NotBefore:             now,
		NotAfter:              now.Add(24 * time.Hour),
		IsCA:                  true,
		BasicConstraintsValid: true,
		KeyUsage:              x509.KeyUsageCertSign | x509.KeyUsageCRLSign | x509.KeyUsageDigitalSignature,
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
	require.NoError(t, err)
	cert, err := x509.ParseCertificate(der)
	require.NoError(t, err)
	return &testCA{
		cert:    cert,
		key:     key,
		pemData: pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}),
	}
}

func (ca *testCA) writeCAPEM(t *testing.T) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "ca.pem")
	require.NoError(t, os.WriteFile(path, ca.pemData, 0o600))
	return path
}

func (ca *testCA) issueFiles(t *testing.T, dnsNames []string, ips []net.IP, eku []x509.ExtKeyUsage) (certPath, keyPath string) {
	t.Helper()
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	require.NoError(t, err)
	if len(eku) == 0 {
		eku = []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth, x509.ExtKeyUsageClientAuth}
	}
	serial, err := rand.Int(rand.Reader, big.NewInt(1<<62))
	require.NoError(t, err)
	now := time.Now().Add(-time.Minute)
	tmpl := &x509.Certificate{
		SerialNumber: serial,
		Subject:      pkix.Name{CommonName: "redis-syncer-leaf"},
		NotBefore:    now,
		NotAfter:     now.Add(2 * time.Hour),
		KeyUsage:     x509.KeyUsageDigitalSignature,
		ExtKeyUsage:  eku,
		DNSNames:     dnsNames,
		IPAddresses:  ips,
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, ca.cert, &key.PublicKey, ca.key)
	require.NoError(t, err)
	keyDER, err := x509.MarshalECPrivateKey(key)
	require.NoError(t, err)
	dir := t.TempDir()
	certPath = filepath.Join(dir, "tls.crt")
	keyPath = filepath.Join(dir, "tls.key")
	require.NoError(t, os.WriteFile(certPath, pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}), 0o600))
	require.NoError(t, os.WriteFile(keyPath, pem.EncodeToMemory(&pem.Block{Type: "EC PRIVATE KEY", Bytes: keyDER}), 0o600))
	return certPath, keyPath
}

func TestFactoryTLSConfigAcceptAndReject(t *testing.T) {
	ca := buildTestCA(t)
	caPath := ca.writeCAPEM(t)
	certPath, keyPath := ca.issueFiles(t, []string{"localhost"}, []net.IP{net.ParseIP("127.0.0.1")}, nil)
	relCA := filepath.Join("relative", "ca.pem")

	testCases := []struct {
		name    string
		params  string
		wantErr string
		check   func(t *testing.T, syncer *RedisSyncer)
	}{
		{
			name:   "empty_tls_uses_system_roots",
			params: `{"tls": {}}`,
			check: func(t *testing.T, syncer *RedisSyncer) {
				cfg := syncer.client.Options().TLSConfig
				require.NotNil(t, cfg)
				require.Equal(t, uint16(tls.VersionTLS12), cfg.MinVersion)
				require.Nil(t, cfg.RootCAs)
				require.Empty(t, cfg.Certificates)
				require.False(t, cfg.InsecureSkipVerify)
			},
		},
		{
			name: "ca_and_server_name",
			params: fmt.Sprintf(
				`{"tls": {"caCertPath": %q, "serverName": "redis.example", "minVersion": "VersionTLS13"}}`,
				caPath,
			),
			check: func(t *testing.T, syncer *RedisSyncer) {
				cfg := syncer.client.Options().TLSConfig
				require.NotNil(t, cfg)
				require.NotNil(t, cfg.RootCAs)
				require.Equal(t, "redis.example", cfg.ServerName)
				require.Equal(t, uint16(tls.VersionTLS13), cfg.MinVersion)
				require.False(t, cfg.InsecureSkipVerify)
			},
		},
		{
			name: "mtls_client_certificate",
			params: fmt.Sprintf(
				`{"username": "router", "tls": {"caCertPath": %q, "certPath": %q, "keyPath": %q}}`,
				caPath, certPath, keyPath,
			),
			check: func(t *testing.T, syncer *RedisSyncer) {
				require.Equal(t, "router", syncer.client.Options().Username)
				cfg := syncer.client.Options().TLSConfig
				require.NotNil(t, cfg)
				require.NotNil(t, cfg.GetClientCertificate)
			},
		},
		{
			name:   "insecure_skip_verify_without_ca",
			params: `{"tls": {"insecureSkipVerify": true}}`,
			check: func(t *testing.T, syncer *RedisSyncer) {
				cfg := syncer.client.Options().TLSConfig
				require.NotNil(t, cfg)
				require.True(t, cfg.InsecureSkipVerify)
			},
		},
		{
			name: "ca_overrides_insecure_skip_verify",
			params: fmt.Sprintf(
				`{"tls": {"caCertPath": %q, "insecureSkipVerify": true}}`,
				caPath,
			),
			check: func(t *testing.T, syncer *RedisSyncer) {
				cfg := syncer.client.Options().TLSConfig
				require.NotNil(t, cfg)
				require.NotNil(t, cfg.RootCAs)
				require.False(t, cfg.InsecureSkipVerify)
			},
		},
		{
			name: "cert_without_key",
			params: fmt.Sprintf(
				`{"tls": {"certPath": %q}}`,
				certPath,
			),
			wantErr: "tls.certPath and tls.keyPath must both be set",
		},
		{
			name: "key_without_cert",
			params: fmt.Sprintf(
				`{"tls": {"keyPath": %q}}`,
				keyPath,
			),
			wantErr: "tls.certPath and tls.keyPath must both be set",
		},
		{
			name: "relative_ca_path",
			params: fmt.Sprintf(
				`{"tls": {"caCertPath": %q}}`,
				relCA,
			),
			wantErr: "must be an absolute path",
		},
		{
			name: "relative_cert_path",
			params: fmt.Sprintf(
				`{"tls": {"certPath": "tls.crt", "keyPath": %q}}`,
				keyPath,
			),
			wantErr: "must be an absolute path",
		},
		{
			name: "relative_key_path",
			params: fmt.Sprintf(
				`{"tls": {"certPath": %q, "keyPath": "tls.key"}}`,
				certPath,
			),
			wantErr: "must be an absolute path",
		},
		{
			name: "missing_ca_file",
			params: fmt.Sprintf(
				`{"tls": {"caCertPath": %q}}`,
				filepath.Join(t.TempDir(), "missing-ca.pem"),
			),
			wantErr: "tls.caCertPath",
		},
		{
			name:    "invalid_min_version",
			params:  `{"tls": {"minVersion": "VersionTLS10"}}`,
			wantErr: "tls.minVersion",
		},
		{
			name: "invalid_ca_pem",
			params: fmt.Sprintf(
				`{"tls": {"caCertPath": %q}}`,
				func() string {
					path := filepath.Join(t.TempDir(), "bad.pem")
					require.NoError(t, os.WriteFile(path, []byte("not a certificate"), 0o600))
					return path
				}(),
			),
			wantErr: "no valid CA certificates",
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			plugin, err := RedisSyncerFactory("redis", json.NewDecoder(strings.NewReader(tc.params)), nil)
			if tc.wantErr != "" {
				require.ErrorContains(t, err, tc.wantErr)
				require.Nil(t, plugin)
				return
			}
			require.NoError(t, err)
			syncer := plugin.(*RedisSyncer)
			t.Cleanup(func() { require.NoError(t, syncer.client.Close()) })
			tc.check(t, syncer)
		})
	}
}

func TestFactoryTLSReloadsRotatedClientCertificate(t *testing.T) {
	ca := buildTestCA(t)
	certPath, keyPath := ca.issueFiles(t, nil, nil, []x509.ExtKeyUsage{x509.ExtKeyUsageClientAuth})

	plugin, err := RedisSyncerFactory("redis", json.NewDecoder(strings.NewReader(fmt.Sprintf(
		`{"tls": {"certPath": %q, "keyPath": %q}}`,
		certPath, keyPath,
	))), nil)
	require.NoError(t, err)
	syncer := plugin.(*RedisSyncer)
	t.Cleanup(func() { require.NoError(t, syncer.client.Close()) })
	getCert := syncer.client.Options().TLSConfig.GetClientCertificate
	require.NotNil(t, getCert)

	before, err := getCert(&tls.CertificateRequestInfo{})
	require.NoError(t, err)

	newCertPath, newKeyPath := ca.issueFiles(t, nil, nil, []x509.ExtKeyUsage{x509.ExtKeyUsageClientAuth})
	require.NoError(t, os.Rename(newCertPath, certPath))
	require.NoError(t, os.Rename(newKeyPath, keyPath))

	after, err := getCert(&tls.CertificateRequestInfo{})
	require.NoError(t, err)
	require.NotEqual(t, before.Certificate[0], after.Certificate[0])
}

// startTLSRESPStub listens with TLS and answers PING with PONG so go-redis can
// complete a Ping over TLS. It optionally requires a client certificate.
func startTLSRESPStub(t *testing.T, serverTLS *tls.Config) (addr string, sawTLS *atomic.Bool) {
	t.Helper()
	sawTLS = &atomic.Bool{}
	ln, err := tls.Listen("tcp", "127.0.0.1:0", serverTLS)
	require.NoError(t, err)
	t.Cleanup(func() { _ = ln.Close() })

	go func() {
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			go serveTLSRESP(conn, sawTLS)
		}
	}()
	return ln.Addr().String(), sawTLS
}

func serveTLSRESP(conn net.Conn, sawTLS *atomic.Bool) {
	defer conn.Close()
	_ = conn.SetDeadline(time.Now().Add(5 * time.Second))
	if _, ok := conn.(*tls.Conn); ok {
		sawTLS.Store(true)
		if err := conn.(*tls.Conn).Handshake(); err != nil {
			return
		}
	}
	r := bufio.NewReader(conn)
	for {
		line, err := r.ReadString('\n')
		if err != nil {
			return
		}
		if !strings.HasPrefix(line, "*") {
			continue
		}
		var n int
		if _, err := fmt.Sscanf(line, "*%d", &n); err != nil || n < 1 {
			continue
		}
		var cmd string
		for i := 0; i < n; i++ {
			header, err := r.ReadString('\n')
			if err != nil {
				return
			}
			var size int
			if _, err := fmt.Sscanf(header, "$%d", &size); err != nil {
				return
			}
			buf := make([]byte, size+2) // value + CRLF
			if _, err := io.ReadFull(r, buf); err != nil {
				return
			}
			if i == 0 {
				cmd = strings.ToUpper(string(buf[:size]))
			}
		}
		switch cmd {
		case "PING":
			_, _ = io.WriteString(conn, "+PONG\r\n")
		case "HELLO":
			// go-redis may negotiate RESP3; reject so it falls back to RESP2.
			_, _ = io.WriteString(conn, "-ERR unknown command\r\n")
		case "CLIENT":
			_, _ = io.WriteString(conn, "+OK\r\n")
		case "AUTH":
			_, _ = io.WriteString(conn, "+OK\r\n")
		default:
			_, _ = io.WriteString(conn, "+OK\r\n")
		}
	}
}

func TestFactoryDialUsesTLS(t *testing.T) {
	ca := buildTestCA(t)
	caPath := ca.writeCAPEM(t)
	serverCert, serverKey := ca.issueFiles(t, []string{"localhost"}, []net.IP{net.ParseIP("127.0.0.1")}, []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth})
	clientCert, clientKey := ca.issueFiles(t, nil, nil, []x509.ExtKeyUsage{x509.ExtKeyUsageClientAuth})

	serverPair, err := tls.LoadX509KeyPair(serverCert, serverKey)
	require.NoError(t, err)
	clientCAPool := x509.NewCertPool()
	require.True(t, clientCAPool.AppendCertsFromPEM(ca.pemData))

	serverTLS := &tls.Config{
		Certificates: []tls.Certificate{serverPair},
		ClientCAs:    clientCAPool,
		ClientAuth:   tls.RequireAndVerifyClientCert,
		MinVersion:   tls.VersionTLS12,
	}
	addr, sawTLS := startTLSRESPStub(t, serverTLS)

	params := fmt.Sprintf(
		`{"address": %q, "username": "router", "tls": {"caCertPath": %q, "certPath": %q, "keyPath": %q, "serverName": "localhost"}}`,
		addr, caPath, clientCert, clientKey,
	)
	plugin, err := RedisSyncerFactory("redis", json.NewDecoder(strings.NewReader(params)), nil)
	require.NoError(t, err)
	syncer := plugin.(*RedisSyncer)
	t.Cleanup(func() { require.NoError(t, syncer.client.Close()) })

	require.Equal(t, "router", syncer.client.Options().Username)
	require.NotNil(t, syncer.client.Options().TLSConfig)
	require.NoError(t, syncer.client.Ping(t.Context()).Err())
	require.True(t, sawTLS.Load(), "expected a TLS connection to the stub")
}

func TestFactoryTLSClientRefusesPlaintextListener(t *testing.T) {
	ca := buildTestCA(t)
	caPath := ca.writeCAPEM(t)

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	t.Cleanup(func() { _ = ln.Close() })
	go func() {
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			_ = conn.Close()
		}
	}()

	params := fmt.Sprintf(
		`{"address": %q, "tls": {"caCertPath": %q, "serverName": "localhost"}}`,
		ln.Addr().String(), caPath,
	)
	plugin, err := RedisSyncerFactory("redis", json.NewDecoder(strings.NewReader(params)), nil)
	require.NoError(t, err)
	syncer := plugin.(*RedisSyncer)
	t.Cleanup(func() { require.NoError(t, syncer.client.Close()) })

	ctx, cancel := context.WithTimeout(t.Context(), 200*time.Millisecond)
	defer cancel()
	err = syncer.client.Ping(ctx).Err()
	require.Error(t, err)
}
