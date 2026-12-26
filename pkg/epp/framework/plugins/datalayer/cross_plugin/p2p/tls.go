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

package p2p

import (
	"bytes"
	"context"
	"crypto/tls"
	"crypto/x509"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"

	"google.golang.org/grpc/credentials"
	"google.golang.org/grpc/peer"
	"k8s.io/apimachinery/pkg/types"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/certwatcher"

	tlsutil "github.com/llm-d/llm-d-router/internal/tls"
)

const defaultClusterDomain = "cluster.local"

type p2pTLSConfig struct {
	CertPath          string `json:"certPath"`
	KeyPath           string `json:"keyPath"`
	CACertPath        string `json:"caCertPath"`
	MTLS              bool   `json:"mtls"`
	SPIFFETrustDomain string `json:"spiffeTrustDomain,omitempty"`
	ClusterDomain     string `json:"clusterDomain,omitempty"`
	MinVersion        string `json:"minVersion,omitempty"`
	Namespace         string `json:"namespace,omitempty"`
}

type p2pTLS struct {
	mtls              bool
	spiffeTrustDomain string
	clusterDomain     string
	minVersion        uint16
	namespace         string
	localPod          string
	certPath          string
	keyPath           string
	caPool            *x509.CertPool
	activeCert        atomic.Pointer[tls.Certificate]
	watcher           atomic.Pointer[certwatcher.CertWatcher]
	reloadMu          sync.Mutex
	rejectedReloads   atomic.Uint64

	mu      sync.Mutex
	started bool
	cancel  context.CancelFunc
	done    chan struct{}
}

func newP2PTLS(cfg *p2pTLSConfig) (*p2pTLS, error) {
	if cfg == nil {
		return nil, errors.New("p2p-syncer: tls configuration is required")
	}
	for _, field := range []struct {
		name string
		path string
	}{
		{name: "tls.certPath", path: cfg.CertPath},
		{name: "tls.keyPath", path: cfg.KeyPath},
		{name: "tls.caCertPath", path: cfg.CACertPath},
	} {
		if field.path == "" {
			return nil, fmt.Errorf("p2p-syncer: %s is required when tls is configured", field.name)
		}
		if !filepath.IsAbs(field.path) {
			return nil, fmt.Errorf("p2p-syncer: %s must be an absolute path, got %q", field.name, field.path)
		}
	}

	minVersion, err := tlsutil.ParseTLSVersion(cfg.MinVersion)
	if err != nil {
		return nil, fmt.Errorf("p2p-syncer: invalid tls.minVersion: %w", err)
	}
	if minVersion == 0 {
		minVersion = tls.VersionTLS12
	}

	rawClusterDomain := cfg.ClusterDomain
	if rawClusterDomain == "" {
		rawClusterDomain = defaultClusterDomain
	}
	clusterDomain, err := normalizeDNSName(rawClusterDomain)
	if err != nil {
		return nil, fmt.Errorf("p2p-syncer: invalid tls.clusterDomain: %w", err)
	}

	var spiffeTrustDomain string
	if cfg.SPIFFETrustDomain != "" {
		spiffeTrustDomain, err = normalizeDNSName(cfg.SPIFFETrustDomain)
		if err != nil {
			return nil, fmt.Errorf("p2p-syncer: invalid tls.spiffeTrustDomain: %w", err)
		}
	}

	namespace := cfg.Namespace
	if envNS, ok := os.LookupEnv("NAMESPACE"); ok && envNS != "" {
		if namespace == "" {
			namespace = envNS
		} else if namespace != envNS {
			return nil, fmt.Errorf("p2p-syncer: configured tls.namespace %q does not match NAMESPACE %q", namespace, envNS)
		}
	}
	if namespace != "" && !isDNS1123Label(namespace) {
		return nil, fmt.Errorf("p2p-syncer: invalid tls.namespace %q", namespace)
	}

	caPEM, err := os.ReadFile(cfg.CACertPath) // #nosec G304 -- operator-configured absolute path validated above
	if err != nil {
		return nil, fmt.Errorf("p2p-syncer: read tls.caCertPath %q: %w", cfg.CACertPath, err)
	}
	caPool := x509.NewCertPool()
	if !caPool.AppendCertsFromPEM(caPEM) {
		return nil, fmt.Errorf("p2p-syncer: no valid CA certificates found in %q", cfg.CACertPath)
	}

	pair, err := tls.LoadX509KeyPair(cfg.CertPath, cfg.KeyPath)
	if err != nil {
		return nil, fmt.Errorf("p2p-syncer: load TLS certificate and key: %w", err)
	}
	if len(pair.Certificate) == 0 {
		return nil, errors.New("p2p-syncer: local TLS certificate chain is empty")
	}
	leaf := pair.Leaf
	if leaf == nil {
		leaf, err = x509.ParseCertificate(pair.Certificate[0])
		if err != nil {
			return nil, fmt.Errorf("p2p-syncer: parse local TLS certificate: %w", err)
		}
		pair.Leaf = leaf
	}

	id, err := extractPeerIdentity(leaf, spiffeTrustDomain, clusterDomain)
	if err != nil {
		return nil, fmt.Errorf("p2p-syncer: invalid local TLS certificate identity: %w", err)
	}
	if namespace != "" && id.Namespace != namespace {
		return nil, fmt.Errorf("p2p-syncer: local TLS certificate namespace %q does not match %q", id.Namespace, namespace)
	}
	if namespace == "" {
		namespace = id.Namespace
	}

	t := &p2pTLS{
		mtls:              cfg.MTLS,
		spiffeTrustDomain: spiffeTrustDomain,
		clusterDomain:     clusterDomain,
		minVersion:        minVersion,
		namespace:         namespace,
		localPod:          id.Pod,
		certPath:          cfg.CertPath,
		keyPath:           cfg.KeyPath,
		caPool:            caPool,
	}
	t.activeCert.Store(&pair)
	return t, nil
}

func (t *p2pTLS) validateLocalPair(pair tls.Certificate) (*tls.Certificate, error) {
	if len(pair.Certificate) == 0 {
		return nil, errors.New("p2p-syncer: local TLS certificate chain is empty")
	}
	leaf := pair.Leaf
	if leaf == nil {
		var err error
		leaf, err = x509.ParseCertificate(pair.Certificate[0])
		if err != nil {
			return nil, fmt.Errorf("p2p-syncer: parse local TLS certificate: %w", err)
		}
		pair.Leaf = leaf
	}
	id, err := t.extractIdentity(leaf)
	if err != nil {
		return nil, fmt.Errorf("p2p-syncer: invalid local TLS certificate identity: %w", err)
	}
	if id.Namespace != t.namespace {
		return nil, fmt.Errorf("p2p-syncer: local TLS certificate namespace %q does not match %q", id.Namespace, t.namespace)
	}
	if id.Pod != t.localPod {
		return nil, fmt.Errorf("p2p-syncer: local TLS certificate pod %q does not match %q", id.Pod, t.localPod)
	}
	return &pair, nil
}

func (t *p2pTLS) getCertificate(_ *tls.ClientHelloInfo) (*tls.Certificate, error) {
	return t.activeCert.Load(), nil
}

func (t *p2pTLS) extractIdentity(leaf *x509.Certificate) (peerIdentity, error) {
	return extractPeerIdentity(leaf, t.spiffeTrustDomain, t.clusterDomain)
}

func (t *p2pTLS) verifyEnvelope(auth peerIdentity, boundReplica string, env envelope) error {
	return verifyEnvelopeIdentity(auth, t.namespace, boundReplica, env)
}

func (t *p2pTLS) serverCredentials() credentials.TransportCredentials {
	return credentials.NewTLS(t.serverTLSConfig())
}

func (t *p2pTLS) serverTLSConfig() *tls.Config {
	cfg := &tls.Config{
		MinVersion:     tls.VersionTLS12,
		NextProtos:     []string{"h2"},
		GetCertificate: t.getCertificate,
		ClientAuth:     tls.NoClientCert,
	}
	if t.minVersion > tls.VersionTLS12 {
		cfg.MinVersion = t.minVersion
	}
	if t.mtls {
		cfg.ClientAuth = tls.RequireAndVerifyClientCert
		cfg.ClientCAs = t.caPool
		cfg.VerifyConnection = t.verifyClientConnection
	}
	return cfg
}

func (t *p2pTLS) verifyClientConnection(cs tls.ConnectionState) error {
	if len(cs.VerifiedChains) == 0 || len(cs.PeerCertificates) == 0 {
		return errors.New("p2p-syncer: client certificate was not verified")
	}
	id, err := t.extractIdentity(cs.PeerCertificates[0])
	if err != nil {
		return fmt.Errorf("p2p-syncer: invalid client peer identity: %w", err)
	}
	if t.namespace != "" && id.Namespace != t.namespace {
		return fmt.Errorf("p2p-syncer: client peer namespace %q does not match configured namespace %q", id.Namespace, t.namespace)
	}
	return nil
}

func (t *p2pTLS) clientCredentials(expected types.NamespacedName) credentials.TransportCredentials {
	return credentials.NewTLS(t.clientTLSConfigWithCustomVerification(expected))
}

func (t *p2pTLS) clientTLSConfigWithCustomVerification(expected types.NamespacedName) *tls.Config {
	cfg := &tls.Config{
		MinVersion:         tls.VersionTLS12,
		NextProtos:         []string{"h2"},
		RootCAs:            t.caPool,
		InsecureSkipVerify: true, // #nosec G402 -- VerifyConnection performs full x509 chain verification and SPIFFE/DNS SAN identity matching
		VerifyConnection:   t.verifyServerConnection(expected),
	}
	if t.minVersion > tls.VersionTLS12 {
		cfg.MinVersion = t.minVersion
	}
	if t.mtls {
		cfg.GetClientCertificate = func(*tls.CertificateRequestInfo) (*tls.Certificate, error) {
			return t.getCertificate(nil)
		}
	}
	return cfg
}

func (t *p2pTLS) verifyServerConnection(expected types.NamespacedName) func(tls.ConnectionState) error {
	return func(cs tls.ConnectionState) error {
		if expected.Name == "" || expected.Namespace == "" {
			return errors.New("p2p-syncer: expected peer namespace and name are required")
		}
		if len(cs.PeerCertificates) == 0 {
			return errors.New("p2p-syncer: server presented no certificates")
		}
		intermediates := x509.NewCertPool()
		for _, cert := range cs.PeerCertificates[1:] {
			intermediates.AddCert(cert)
		}
		if _, err := cs.PeerCertificates[0].Verify(x509.VerifyOptions{
			Roots:         t.caPool,
			Intermediates: intermediates,
			KeyUsages:     []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
		}); err != nil {
			return fmt.Errorf("p2p-syncer: verify server certificate chain: %w", err)
		}
		id, err := t.extractIdentity(cs.PeerCertificates[0])
		if err != nil {
			return fmt.Errorf("p2p-syncer: invalid server peer identity: %w", err)
		}
		if t.namespace != "" && id.Namespace != t.namespace {
			return fmt.Errorf("p2p-syncer: server peer namespace %q does not match configured namespace %q", id.Namespace, t.namespace)
		}
		if id.Namespace != expected.Namespace || id.Pod != expected.Name {
			return fmt.Errorf("p2p-syncer: server identity %s/%s does not match expected peer %s/%s",
				id.Namespace, id.Pod, expected.Namespace, expected.Name)
		}
		return nil
	}
}

func (t *p2pTLS) start(ctx context.Context) error {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.started {
		return nil
	}
	w, err := certwatcher.New(t.certPath, t.keyPath)
	if err != nil {
		return fmt.Errorf("p2p-syncer: load TLS certificate watcher: %w", err)
	}
	closeWatcher := func() {
		closeCtx, closeCancel := context.WithCancel(context.Background())
		closeCancel()
		_ = w.Start(closeCtx)
	}
	rawFirst, err := w.GetCertificate(nil)
	if err != nil || rawFirst == nil {
		closeWatcher()
		if err != nil {
			return fmt.Errorf("p2p-syncer: read initial TLS certificate from watcher: %w", err)
		}
		return errors.New("p2p-syncer: initial TLS certificate from watcher is empty")
	}
	validatedFirst, err := t.validateLocalPair(*rawFirst)
	if err != nil {
		closeWatcher()
		return err
	}
	t.activeCert.Store(validatedFirst)
	logger := ctrl.LoggerFrom(ctx)
	var callbackReady atomic.Bool
	w.RegisterCallback(func(cert tls.Certificate) {
		if !callbackReady.Load() {
			return
		}
		t.reloadMu.Lock()
		defer t.reloadMu.Unlock()
		candidate := &cert
		if latest, err := w.GetCertificate(nil); err == nil && latest != nil {
			candidate = latest
		}
		cur := t.activeCert.Load()
		if cur != nil && len(cur.Certificate) > 0 && len(candidate.Certificate) > 0 && bytes.Equal(cur.Certificate[0], candidate.Certificate[0]) {
			return
		}
		validated, err := t.validateLocalPair(*candidate)
		if err != nil {
			t.rejectedReloads.Add(1)
			logger.Error(err, "p2p-syncer: rejected reloaded TLS certificate")
			return
		}
		t.activeCert.Store(validated)
	})
	callbackReady.Store(true)
	t.watcher.Store(w)
	watcherCtx, cancel := context.WithCancel(ctx)
	done := make(chan struct{})
	t.started = true
	t.cancel = cancel
	t.done = done
	go func() {
		defer close(done)
		if err := w.Start(watcherCtx); err != nil && watcherCtx.Err() == nil {
			ctrl.LoggerFrom(ctx).Error(err, "p2p-syncer: certwatcher stopped unexpectedly")
		}
	}()
	return nil
}

func (t *p2pTLS) stop() {
	t.mu.Lock()
	if !t.started {
		t.mu.Unlock()
		return
	}
	cancel := t.cancel
	done := t.done
	t.started = false
	t.cancel = nil
	t.done = nil
	t.mu.Unlock()
	cancel()
	<-done
	t.watcher.Store(nil)
}

func peerIdentityFromStream(ctx context.Context, t *p2pTLS) (peerIdentity, error) {
	p, ok := peer.FromContext(ctx)
	if !ok {
		return peerIdentity{}, errors.New("p2p-syncer: missing peer information")
	}
	tlsInfo, ok := p.AuthInfo.(credentials.TLSInfo)
	if !ok || len(tlsInfo.State.VerifiedChains) == 0 || len(tlsInfo.State.PeerCertificates) == 0 {
		return peerIdentity{}, errors.New("p2p-syncer: missing verified TLS peer certificate")
	}
	id, err := t.extractIdentity(tlsInfo.State.PeerCertificates[0])
	if err != nil {
		return peerIdentity{}, err
	}
	if t.namespace != "" && id.Namespace != t.namespace {
		return peerIdentity{}, fmt.Errorf("p2p-syncer: peer namespace %q does not match configured namespace %q", id.Namespace, t.namespace)
	}
	return id, nil
}
