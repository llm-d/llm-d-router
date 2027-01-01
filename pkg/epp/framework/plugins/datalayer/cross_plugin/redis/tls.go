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
	"crypto/tls"
	"crypto/x509"
	"errors"
	"fmt"
	"os"
	"path/filepath"

	tlsutil "github.com/llm-d/llm-d-router/internal/tls"
)

// redisTLSConfig configures the Redis client TLS connection.
// Presence of the tls block enables TLS. Paths must be absolute.
type redisTLSConfig struct {
	CACertPath         string `json:"caCertPath"`
	CertPath           string `json:"certPath"`
	KeyPath            string `json:"keyPath"`
	ServerName         string `json:"serverName"`
	InsecureSkipVerify bool   `json:"insecureSkipVerify"`
	MinVersion         string `json:"minVersion"`
}

func buildTLSConfig(cfg *redisTLSConfig) (*tls.Config, error) {
	if cfg == nil {
		return nil, nil //nolint:nilnil // A nil config selects plaintext TCP.
	}

	minVersion, err := tlsutil.ParseTLSVersion(cfg.MinVersion)
	if err != nil {
		return nil, fmt.Errorf("redis-syncer: invalid tls.minVersion: %w", err)
	}
	if minVersion == 0 {
		minVersion = tls.VersionTLS12
	}

	hasCert := cfg.CertPath != ""
	hasKey := cfg.KeyPath != ""
	if hasCert != hasKey {
		return nil, errors.New("redis-syncer: tls.certPath and tls.keyPath must both be set for mTLS")
	}

	for _, field := range []struct {
		name string
		path string
	}{
		{name: "tls.caCertPath", path: cfg.CACertPath},
		{name: "tls.certPath", path: cfg.CertPath},
		{name: "tls.keyPath", path: cfg.KeyPath},
	} {
		if field.path == "" {
			continue
		}
		if !filepath.IsAbs(field.path) {
			return nil, fmt.Errorf("redis-syncer: %s must be an absolute path, got %q", field.name, field.path)
		}
	}

	tlsCfg := &tls.Config{
		MinVersion: minVersion,
		ServerName: cfg.ServerName,
		// When a CA bundle is configured, the client always verifies the server.
		// insecureSkipVerify is for test environments that rely on the system or
		// no trust store; it is ignored when caCertPath is set.
		InsecureSkipVerify: cfg.InsecureSkipVerify && cfg.CACertPath == "", // #nosec G402 -- operator-supplied; CA path forces verification
	}

	if cfg.CACertPath != "" {
		caPEM, err := os.ReadFile(cfg.CACertPath) // #nosec G304 -- operator-configured absolute path validated above
		if err != nil {
			return nil, fmt.Errorf("redis-syncer: read tls.caCertPath %q: %w", cfg.CACertPath, err)
		}
		pool := x509.NewCertPool()
		if !pool.AppendCertsFromPEM(caPEM) {
			return nil, fmt.Errorf("redis-syncer: no valid CA certificates found in %q", cfg.CACertPath)
		}
		tlsCfg.RootCAs = pool
	}

	if hasCert {
		certPath, keyPath := cfg.CertPath, cfg.KeyPath
		load := func() (*tls.Certificate, error) {
			pair, err := tls.LoadX509KeyPair(certPath, keyPath)
			if err != nil {
				return nil, fmt.Errorf("redis-syncer: load tls.certPath/tls.keyPath: %w", err)
			}
			return &pair, nil
		}
		// Unreadable or mismatched files fail the factory rather than the first dial.
		if _, err := load(); err != nil {
			return nil, err
		}
		// Reading on every handshake picks up rotated certificates on new connections.
		tlsCfg.GetClientCertificate = func(*tls.CertificateRequestInfo) (*tls.Certificate, error) {
			return load()
		}
	}

	return tlsCfg, nil
}
