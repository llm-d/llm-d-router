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
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/gob"
	"encoding/json"
	"encoding/pem"
	"fmt"
	"math/big"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/uuid"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials"
	"google.golang.org/grpc/peer"
	"google.golang.org/grpc/status"
	"k8s.io/apimachinery/pkg/types"

	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/internal/crossreplica"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/p2p/internal/v2pb"
)

type testCA struct {
	cert       *x509.Certificate
	key        *ecdsa.PrivateKey
	pemData    []byte
	nextSerial atomic.Int64
}

type leafSpec struct {
	uris        []*url.URL
	dnsNames    []string
	ips         []net.IP
	extKeyUsage []x509.ExtKeyUsage
	notBefore   time.Time
	notAfter    time.Time
}

var (
	cachedPrimaryCAOnce sync.Once
	cachedPrimaryCA     *testCA
	cachedOtherCAOnce   sync.Once
	cachedOtherCA       *testCA
)

func buildTestCA(cn string) *testCA {
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		panic(err)
	}
	now := time.Now().Add(-time.Hour)
	tmpl := &x509.Certificate{
		SerialNumber:          big.NewInt(1),
		Subject:               pkix.Name{CommonName: cn},
		NotBefore:             now,
		NotAfter:              now.Add(24 * time.Hour),
		IsCA:                  true,
		BasicConstraintsValid: true,
		KeyUsage:              x509.KeyUsageCertSign | x509.KeyUsageCRLSign | x509.KeyUsageDigitalSignature,
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
	if err != nil {
		panic(err)
	}
	cert, err := x509.ParseCertificate(der)
	if err != nil {
		panic(err)
	}
	pemData := pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der})
	ca := &testCA{cert: cert, key: key, pemData: pemData}
	ca.nextSerial.Store(10)
	return ca
}

func (ca *testCA) writeCAPEM(t *testing.T) string {
	t.Helper()
	pemPath := filepath.Join(t.TempDir(), "ca.pem")
	require.NoError(t, os.WriteFile(pemPath, ca.pemData, 0o600))
	return pemPath
}

func primaryTestCA() *testCA {
	cachedPrimaryCAOnce.Do(func() { cachedPrimaryCA = buildTestCA("p2p-test-ca") })
	return cachedPrimaryCA
}

func otherTestCA() *testCA {
	cachedOtherCAOnce.Do(func() { cachedOtherCA = buildTestCA("p2p-other-ca") })
	return cachedOtherCA
}

func (ca *testCA) issuePEM(t *testing.T, spec leafSpec) (certPEM, keyPEM []byte, serial *big.Int) {
	t.Helper()
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	require.NoError(t, err)
	serial = big.NewInt(ca.nextSerial.Add(1))
	eku := spec.extKeyUsage
	if len(eku) == 0 {
		eku = []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth, x509.ExtKeyUsageClientAuth}
	}
	now := time.Now().Add(-time.Minute)
	notBefore := spec.notBefore
	if notBefore.IsZero() {
		notBefore = now
	}
	notAfter := spec.notAfter
	if notAfter.IsZero() {
		notAfter = now.Add(2 * time.Hour)
	}
	tmpl := &x509.Certificate{
		SerialNumber: serial,
		Subject:      pkix.Name{CommonName: "p2p-leaf"},
		NotBefore:    notBefore,
		NotAfter:     notAfter,
		KeyUsage:     x509.KeyUsageDigitalSignature,
		ExtKeyUsage:  eku,
		URIs:         spec.uris,
		DNSNames:     spec.dnsNames,
		IPAddresses:  spec.ips,
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, ca.cert, &key.PublicKey, ca.key)
	require.NoError(t, err)
	keyDER, err := x509.MarshalECPrivateKey(key)
	require.NoError(t, err)
	certPEM = pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der})
	keyPEM = pem.EncodeToMemory(&pem.Block{Type: "EC PRIVATE KEY", Bytes: keyDER})
	return certPEM, keyPEM, serial
}

func (ca *testCA) issueFiles(t *testing.T, spec leafSpec) (certPath, keyPath string, serial *big.Int) {
	t.Helper()
	dir := t.TempDir()
	certPEM, keyPEM, serial := ca.issuePEM(t, spec)
	certPath = filepath.Join(dir, "tls.crt")
	keyPath = filepath.Join(dir, "tls.key")
	require.NoError(t, os.WriteFile(certPath, certPEM, 0o600))
	require.NoError(t, os.WriteFile(keyPath, keyPEM, 0o600))
	return certPath, keyPath, serial
}

func spiffeURL(t *testing.T, raw string) *url.URL {
	t.Helper()
	u, err := url.Parse(raw)
	require.NoError(t, err)
	return u
}

func spiffeSpec(t *testing.T, trustDomain, ns, pod string) leafSpec {
	t.Helper()
	return leafSpec{uris: []*url.URL{spiffeURL(t, "spiffe://"+trustDomain+"/ns/"+ns+"/pod/"+pod)}}
}

func dnsSpec(ns, pod string) leafSpec {
	return leafSpec{dnsNames: []string{pod + "." + ns + ".pod.cluster.local"}}
}

func newTLSReplica(t *testing.T, name string, cfg *p2pTLSConfig) *replica {
	t.Helper()
	return newTLSReplicaWithProtocol(t, name, protocolVersionV1, cfg)
}

func encodeEnvelopeMsg(t *testing.T, env envelope) []byte {
	t.Helper()
	var buf bytes.Buffer
	require.NoError(t, gob.NewEncoder(&buf).Encode(env))
	return buf.Bytes()
}

func hasGoroutineMatching(substrs ...string) bool {
	stacks, _ := goroutineStacks()
	for frame := range stacks {
		for _, sub := range substrs {
			if strings.Contains(frame, sub) {
				return true
			}
		}
	}
	return false
}

func TestTLSFactoryValidation(t *testing.T) {
	t.Setenv("NAMESPACE", "")
	t.Setenv("POD_NAME", "epp-0")
	ca := primaryTestCA()
	caPath := ca.writeCAPEM(t)
	certPath, keyPath, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-0"))
	dnsCertPath, dnsKeyPath, _ := ca.issueFiles(t, dnsSpec(testNamespace, "epp-0"))
	otherNSDNSCert, otherNSDNSKey, _ := ca.issueFiles(t, dnsSpec("other-ns", "epp-0"))
	otherKeyCert, _, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-1"))
	svcCert, svcKey, _ := ca.issueFiles(t, leafSpec{dnsNames: []string{"epp.router.svc.cluster.local"}})
	wildcardCert, wildcardKey, _ := ca.issueFiles(t, leafSpec{dnsNames: []string{"*.router.pod.cluster.local"}})
	ipCert, ipKey, _ := ca.issueFiles(t, leafSpec{ips: []net.IP{net.ParseIP("127.0.0.1")}})
	workloadCert, workloadKey, _ := ca.issueFiles(t, leafSpec{uris: []*url.URL{spiffeURL(t, "spiffe://cluster.local/ns/router/sa/epp")}})

	badCAPath := filepath.Join(t.TempDir(), "bad-ca.pem")
	require.NoError(t, os.WriteFile(badCAPath, []byte("not a pem"), 0o600))

	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	_, freePort, _ := net.SplitHostPort(listener.Addr().String())
	require.NoError(t, listener.Close())

	t.Run("nil_tls_config_rejected_by_newP2PTLS", func(t *testing.T) {
		_, err := newP2PTLS(nil)
		require.Error(t, err)
	})

	t.Run("nil_tls_stays_plaintext", func(t *testing.T) {
		params := fmt.Sprintf(`{"port": %q}`, freePort)
		plugin, err := P2PSyncerFactory("p2p", json.NewDecoder(strings.NewReader(params)), nil)
		require.NoError(t, err)
		s := plugin.(*P2PSyncer)
		t.Cleanup(s.close)
		assert.Nil(t, s.tls)
		assert.Nil(t, s.listener)
	})

	t.Run("new_p2p_syncer_stays_plaintext", func(t *testing.T) {
		s := newP2PSyncer(t.Context(), "p2p-default", "epp-0", "127.0.0.1:0", freePort, 30*time.Second, 100*time.Millisecond)
		t.Cleanup(s.close)
		assert.Equal(t, "p2p-default", s.TypedName().Name)
		assert.Equal(t, freePort, s.port)
		assert.Nil(t, s.tls)
		assert.Nil(t, s.listener)
	})

	t.Run("valid_spiffe_opens_no_port_or_watcher", func(t *testing.T) {
		t.Setenv("NAMESPACE", testNamespace)
		_, before := goroutineStacks()
		params := fmt.Sprintf(`{"port": %q, "tls": {"certPath": %q, "keyPath": %q, "caCertPath": %q, "mtls": true, "spiffeTrustDomain": "cluster.local"}}`,
			freePort, certPath, keyPath, caPath)
		for range 12 {
			plugin, err := P2PSyncerFactory("p2p", json.NewDecoder(strings.NewReader(params)), nil)
			require.NoError(t, err)
			s := plugin.(*P2PSyncer)
			require.NotNil(t, s.tls)
			assert.Equal(t, testNamespace, s.tls.namespace)
			assert.Nil(t, s.listener)
			assert.Nil(t, s.tls.watcher.Load())
			assert.False(t, s.tls.started)
			s.close()
		}
		runtime.GC()
		_, after := goroutineStacks()
		assert.LessOrEqual(t, after, before+2)
		assert.False(t, hasGoroutineMatching("certwatcher", "fsnotify"))
	})

	t.Run("omitted_namespace_defaults_to_local_cert_namespace", func(t *testing.T) {
		params := fmt.Sprintf(`{"port": %q, "tls": {"certPath": %q, "keyPath": %q, "caCertPath": %q, "mtls": true, "spiffeTrustDomain": "cluster.local"}}`,
			freePort, certPath, keyPath, caPath)
		plugin, err := P2PSyncerFactory("p2p", json.NewDecoder(strings.NewReader(params)), nil)
		require.NoError(t, err)
		s := plugin.(*P2PSyncer)
		t.Cleanup(s.close)
		require.NotNil(t, s.tls)
		assert.Equal(t, testNamespace, s.tls.namespace)
		assert.Nil(t, s.tls.watcher.Load())
		assert.False(t, s.tls.started)
		replicaID := "epp-peer-" + uuid.NewString()
		env := envelope{Replica: replicaID, Pod: "epp-peer"}
		require.NoError(t, s.tls.verifyEnvelope(peerIdentity{Namespace: testNamespace, Pod: "epp-peer", Kind: peerIdentitySPIFFE}, "", env))
		require.Error(t, s.tls.verifyEnvelope(peerIdentity{Namespace: "other-ns", Pod: "epp-peer", Kind: peerIdentitySPIFFE}, "", env))
	})

	t.Run("accept_any_address_without_mtls_is_valid", func(t *testing.T) {
		params := fmt.Sprintf(`{"port": %q, "acceptAnyAddress": true, "tls": {"certPath": %q, "keyPath": %q, "caCertPath": %q, "mtls": false}}`,
			freePort, dnsCertPath, dnsKeyPath, caPath)
		plugin, err := P2PSyncerFactory("p2p", json.NewDecoder(strings.NewReader(params)), nil)
		require.NoError(t, err)
		s := plugin.(*P2PSyncer)
		t.Cleanup(s.close)
		assert.True(t, s.acceptAnyAddress)
		assert.NotNil(t, s.tls)
		assert.False(t, s.tls.mtls)
		assert.Equal(t, testNamespace, s.tls.namespace)
	})

	invalidCases := []struct {
		name  string
		envNS string
		tls   string
	}{
		{name: "missing_cert_path", tls: fmt.Sprintf(`{"keyPath": %q, "caCertPath": %q}`, keyPath, caPath)},
		{name: "missing_key_path", tls: fmt.Sprintf(`{"certPath": %q, "caCertPath": %q}`, certPath, caPath)},
		{name: "missing_ca_path", tls: fmt.Sprintf(`{"certPath": %q, "keyPath": %q}`, certPath, keyPath)},
		{name: "relative_cert_path", tls: fmt.Sprintf(`{"certPath": "tls.crt", "keyPath": %q, "caCertPath": %q}`, keyPath, caPath)},
		{name: "relative_key_path", tls: fmt.Sprintf(`{"certPath": %q, "keyPath": "tls.key", "caCertPath": %q}`, certPath, caPath)},
		{name: "relative_ca_path", tls: fmt.Sprintf(`{"certPath": %q, "keyPath": %q, "caCertPath": "ca.pem"}`, certPath, keyPath)},
		{name: "unreadable_ca_path", tls: fmt.Sprintf(`{"certPath": %q, "keyPath": %q, "caCertPath": %q}`, certPath, keyPath, filepath.Join(t.TempDir(), "missing.pem"))},
		{name: "invalid_ca_pem", tls: fmt.Sprintf(`{"certPath": %q, "keyPath": %q, "caCertPath": %q}`, certPath, keyPath, badCAPath)},
		{name: "cert_key_mismatch", tls: fmt.Sprintf(`{"certPath": %q, "keyPath": %q, "caCertPath": %q, "spiffeTrustDomain": "cluster.local"}`, otherKeyCert, keyPath, caPath)},
		{name: "min_version_tls11", tls: fmt.Sprintf(`{"certPath": %q, "keyPath": %q, "caCertPath": %q, "minVersion": "VersionTLS11"}`, dnsCertPath, dnsKeyPath, caPath)},
		{name: "min_version_unknown", tls: fmt.Sprintf(`{"certPath": %q, "keyPath": %q, "caCertPath": %q, "minVersion": "TLS99"}`, dnsCertPath, dnsKeyPath, caPath)},
		{name: "unknown_tls_field", tls: fmt.Sprintf(`{"certPath": %q, "keyPath": %q, "caCertPath": %q, "skipVerify": true}`, dnsCertPath, dnsKeyPath, caPath)},
		{name: "invalid_cluster_domain_wildcard", tls: fmt.Sprintf(`{"certPath": %q, "keyPath": %q, "caCertPath": %q, "clusterDomain": "*.local"}`, dnsCertPath, dnsKeyPath, caPath)},
		{name: "invalid_spiffe_trust_domain", tls: fmt.Sprintf(`{"certPath": %q, "keyPath": %q, "caCertPath": %q, "spiffeTrustDomain": "cluster.local."}`, dnsCertPath, dnsKeyPath, caPath)},
		{name: "missing_spiffe_trust_domain_with_spiffe_cert", tls: fmt.Sprintf(`{"certPath": %q, "keyPath": %q, "caCertPath": %q}`, certPath, keyPath, caPath)},
		{name: "tls_only_shared_svc_cert", tls: fmt.Sprintf(`{"certPath": %q, "keyPath": %q, "caCertPath": %q, "mtls": false}`, svcCert, svcKey, caPath)},
		{name: "tls_only_wildcard_cert", tls: fmt.Sprintf(`{"certPath": %q, "keyPath": %q, "caCertPath": %q, "mtls": false}`, wildcardCert, wildcardKey, caPath)},
		{name: "tls_only_ip_only_cert", tls: fmt.Sprintf(`{"certPath": %q, "keyPath": %q, "caCertPath": %q, "mtls": false}`, ipCert, ipKey, caPath)},
		{name: "tls_only_wrong_namespace_cert", tls: fmt.Sprintf(`{"certPath": %q, "keyPath": %q, "caCertPath": %q, "mtls": false, "namespace": "router"}`, otherNSDNSCert, otherNSDNSKey, caPath)},
		{name: "mtls_shared_svc_cert", tls: fmt.Sprintf(`{"certPath": %q, "keyPath": %q, "caCertPath": %q, "mtls": true}`, svcCert, svcKey, caPath)},
		{name: "mtls_wildcard_cert", tls: fmt.Sprintf(`{"certPath": %q, "keyPath": %q, "caCertPath": %q, "mtls": true}`, wildcardCert, wildcardKey, caPath)},
		{name: "mtls_ip_only_cert", tls: fmt.Sprintf(`{"certPath": %q, "keyPath": %q, "caCertPath": %q, "mtls": true}`, ipCert, ipKey, caPath)},
		{name: "mtls_workload_only_spiffe_cert", tls: fmt.Sprintf(`{"certPath": %q, "keyPath": %q, "caCertPath": %q, "mtls": true, "spiffeTrustDomain": "cluster.local"}`, workloadCert, workloadKey, caPath)},
		{name: "namespace_env_mismatch", envNS: "other-ns", tls: fmt.Sprintf(`{"certPath": %q, "keyPath": %q, "caCertPath": %q, "mtls": true, "spiffeTrustDomain": "cluster.local", "namespace": "router"}`, certPath, keyPath, caPath)},
		{name: "local_cert_namespace_mismatch", tls: fmt.Sprintf(`{"certPath": %q, "keyPath": %q, "caCertPath": %q, "mtls": true, "spiffeTrustDomain": "cluster.local", "namespace": "other-ns"}`, certPath, keyPath, caPath)},
		{name: "invalid_namespace_label", tls: fmt.Sprintf(`{"certPath": %q, "keyPath": %q, "caCertPath": %q, "namespace": "Bad_NS"}`, dnsCertPath, dnsKeyPath, caPath)},
	}
	for _, tt := range invalidCases {
		t.Run(tt.name, func(t *testing.T) {
			if tt.envNS != "" {
				t.Setenv("NAMESPACE", tt.envNS)
			}
			params := fmt.Sprintf(`{"port": %q, "tls": %s}`, freePort, tt.tls)
			_, err := P2PSyncerFactory("p2p", json.NewDecoder(strings.NewReader(params)), nil)
			require.Error(t, err)
		})
	}
}

func TestMTLSStartRejectsInvalidPodName(t *testing.T) {
	t.Setenv("NAMESPACE", testNamespace)
	ca := primaryTestCA()
	caPath := ca.writeCAPEM(t)
	certPath, keyPath, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-0"))
	tlsCfg, err := newP2PTLS(&p2pTLSConfig{
		CertPath:          certPath,
		KeyPath:           keyPath,
		CACertPath:        caPath,
		MTLS:              true,
		SPIFFETrustDomain: "cluster.local",
		Namespace:         testNamespace,
	})
	require.NoError(t, err)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	s := newP2PSyncerWithTLS(ctx, "p2p", "Bad_Host.local", "127.0.0.1:0", "", 30*time.Second, 100*time.Millisecond, tlsCfg)
	t.Cleanup(s.close)
	err = s.Start(ctx)
	require.Error(t, err)
	assert.Nil(t, s.listener)
}

func TestTLSStartRejectsMismatchedPodName(t *testing.T) {
	t.Setenv("NAMESPACE", testNamespace)
	ca := primaryTestCA()
	caPath := ca.writeCAPEM(t)
	certPath, keyPath, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-a"))

	for _, tc := range []struct {
		name    string
		mtls    bool
		podName string
	}{
		{name: "tls_only_mismatched_pod", mtls: false, podName: "epp-b"},
		{name: "mtls_mismatched_pod", mtls: true, podName: "epp-b"},
		{name: "tls_only_empty_pod", mtls: false, podName: ""},
		{name: "mtls_empty_pod", mtls: true, podName: ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tlsCfg, err := newP2PTLS(&p2pTLSConfig{
				CertPath:          certPath,
				KeyPath:           keyPath,
				CACertPath:        caPath,
				MTLS:              tc.mtls,
				SPIFFETrustDomain: "cluster.local",
				Namespace:         testNamespace,
			})
			require.NoError(t, err)
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			s := newP2PSyncerWithTLS(ctx, "p2p", tc.podName, "127.0.0.1:0", "", 30*time.Second, 100*time.Millisecond, tlsCfg)
			t.Cleanup(s.close)
			err = s.Start(ctx)
			require.Error(t, err)
			assert.Nil(t, s.listener)
		})
	}
}

func TestTLSStartClosesListenerWhenWatcherFails(t *testing.T) {
	t.Setenv("NAMESPACE", testNamespace)
	ca := primaryTestCA()
	caPath := ca.writeCAPEM(t)
	certPath, keyPath, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-0"))
	tlsCfg, err := newP2PTLS(&p2pTLSConfig{
		CertPath:          certPath,
		KeyPath:           keyPath,
		CACertPath:        caPath,
		MTLS:              true,
		SPIFFETrustDomain: "cluster.local",
		Namespace:         testNamespace,
	})
	require.NoError(t, err)
	assert.Nil(t, tlsCfg.watcher.Load())

	probe, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	addr := probe.Addr().String()
	require.NoError(t, probe.Close())

	require.NoError(t, os.Remove(certPath))
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	s := newP2PSyncerWithTLS(ctx, "p2p", "epp-0", addr, "", 30*time.Second, 100*time.Millisecond, tlsCfg)
	t.Cleanup(s.close)
	err = s.Start(ctx)
	require.Error(t, err)
	assert.Nil(t, s.listener)

	rebind, err := net.Listen("tcp", addr)
	require.NoError(t, err)
	require.NoError(t, rebind.Close())
}

func atomicReplaceCert(t *testing.T, certPath, keyPath string, certPEM, keyPEM []byte) {
	t.Helper()
	dir := filepath.Dir(certPath)
	tmpCert := filepath.Join(dir, "tls.crt.new")
	tmpKey := filepath.Join(dir, "tls.key.new")
	require.NoError(t, os.WriteFile(tmpCert, certPEM, 0o600))
	require.NoError(t, os.WriteFile(tmpKey, keyPEM, 0o600))
	require.NoError(t, os.Rename(tmpCert, certPath))
	require.NoError(t, os.Rename(tmpKey, keyPath))
}

func TestTLSStartRejectsReplacedCertAndClosesListener(t *testing.T) {
	t.Setenv("NAMESPACE", testNamespace)
	ca := primaryTestCA()
	caPath := ca.writeCAPEM(t)
	otherPodCertPEM, otherPodKeyPEM, _ := ca.issuePEM(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-b"))
	otherNSCertPEM, otherNSKeyPEM, _ := ca.issuePEM(t, spiffeSpec(t, "cluster.local", "other-ns", "epp-a"))

	for _, tc := range []struct {
		name    string
		mtls    bool
		certPEM []byte
		keyPEM  []byte
		wantErr string
	}{
		{name: "tls_only_other_pod", mtls: false, certPEM: otherPodCertPEM, keyPEM: otherPodKeyPEM, wantErr: "epp-b"},
		{name: "mtls_other_pod", mtls: true, certPEM: otherPodCertPEM, keyPEM: otherPodKeyPEM, wantErr: "epp-b"},
		{name: "tls_only_other_namespace", mtls: false, certPEM: otherNSCertPEM, keyPEM: otherNSKeyPEM, wantErr: "other-ns"},
		{name: "mtls_other_namespace", mtls: true, certPEM: otherNSCertPEM, keyPEM: otherNSKeyPEM, wantErr: "other-ns"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			certPath, keyPath, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-a"))
			tlsCfg, err := newP2PTLS(&p2pTLSConfig{
				CertPath:          certPath,
				KeyPath:           keyPath,
				CACertPath:        caPath,
				MTLS:              tc.mtls,
				SPIFFETrustDomain: "cluster.local",
				Namespace:         testNamespace,
			})
			require.NoError(t, err)

			probe, err := net.Listen("tcp", "127.0.0.1:0")
			require.NoError(t, err)
			addr := probe.Addr().String()
			_, port, err := net.SplitHostPort(addr)
			require.NoError(t, err)
			require.NoError(t, probe.Close())

			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			s := newP2PSyncerWithTLS(ctx, "p2p", "epp-a", addr, port, 30*time.Second, 100*time.Millisecond, tlsCfg)
			t.Cleanup(s.close)

			atomicReplaceCert(t, certPath, keyPath, tc.certPEM, tc.keyPEM)

			err = s.Start(ctx)
			require.ErrorContains(t, err, tc.wantErr)
			assert.Nil(t, s.listener)
			assert.False(t, s.tls.started)
			assert.Nil(t, s.tls.watcher.Load())

			rebind, err := net.Listen("tcp", addr)
			require.NoError(t, err)
			require.NoError(t, rebind.Close())

			assert.Eventually(t, func() bool {
				return !hasGoroutineMatching("certwatcher", "fsnotify")
			}, eventually, 10*time.Millisecond)
		})
	}
}

func TestTLSFactoryPodNameResolution(t *testing.T) {
	t.Setenv("NAMESPACE", testNamespace)
	origHostname := currentHostname
	t.Cleanup(func() { currentHostname = origHostname })

	ca := primaryTestCA()
	caPath := ca.writeCAPEM(t)
	dottedSACert, dottedSAKey, _ := ca.issueFiles(t, leafSpec{
		uris: []*url.URL{spiffeURL(t, "spiffe://cluster.local/ns/"+testNamespace+"/sa/epp.prod/pod/epp-a")},
	})
	hostCert, hostKey, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-host"))

	freePort := func(t *testing.T) string {
		t.Helper()
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		require.NoError(t, err)
		_, port, err := net.SplitHostPort(ln.Addr().String())
		require.NoError(t, err)
		require.NoError(t, ln.Close())
		return port
	}

	tests := []struct {
		name      string
		mtls      bool
		envPod    string
		hostname  string
		certPath  string
		keyPath   string
		wantError bool
	}{
		{name: "tls_only_pod_name_env_overrides_hostname", mtls: false, envPod: "epp-a", hostname: "different-spec-hostname", certPath: dottedSACert, keyPath: dottedSAKey},
		{name: "mtls_pod_name_env_overrides_hostname", mtls: true, envPod: "epp-a", hostname: "different-spec-hostname", certPath: dottedSACert, keyPath: dottedSAKey},
		{name: "tls_only_pod_name_env_mismatch_rejected", mtls: false, envPod: "epp-b", hostname: "epp-a", certPath: dottedSACert, keyPath: dottedSAKey, wantError: true},
		{name: "mtls_pod_name_env_mismatch_rejected", mtls: true, envPod: "epp-b", hostname: "epp-a", certPath: dottedSACert, keyPath: dottedSAKey, wantError: true},
		{name: "tls_only_empty_pod_name_falls_back_to_hostname", mtls: false, envPod: "", hostname: "epp-host", certPath: hostCert, keyPath: hostKey},
		{name: "mtls_empty_pod_name_falls_back_to_hostname", mtls: true, envPod: "", hostname: "epp-host", certPath: hostCert, keyPath: hostKey},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("POD_NAME", tt.envPod)
			currentHostname = func() (string, error) { return tt.hostname, nil }
			port := freePort(t)
			params := fmt.Sprintf(`{"port": %q, "tls": {"certPath": %q, "keyPath": %q, "caCertPath": %q, "mtls": %t, "spiffeTrustDomain": "cluster.local"}}`,
				port, tt.certPath, tt.keyPath, caPath, tt.mtls)
			plugin, err := P2PSyncerFactory("p2p", json.NewDecoder(strings.NewReader(params)), nil)
			require.NoError(t, err)
			s := plugin.(*P2PSyncer)
			ctx, cancel := context.WithCancel(t.Context())
			t.Cleanup(func() {
				cancel()
				s.close()
			})
			err = s.Start(ctx)
			if tt.wantError {
				require.Error(t, err)
				assert.Nil(t, s.listener)
				return
			}
			require.NoError(t, err)
			assert.NotNil(t, s.listener)
		})
	}
}

func TestTLS12HandshakeVersion(t *testing.T) {
	t.Setenv("NAMESPACE", testNamespace)
	ca := primaryTestCA()
	caPath := ca.writeCAPEM(t)
	srvCert, srvKey, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-server"))
	cliCert, cliKey, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-client"))

	srv := newTLSReplica(t, "epp-server", &p2pTLSConfig{
		CertPath: srvCert, KeyPath: srvKey, CACertPath: caPath,
		MTLS: true, SPIFFETrustDomain: "cluster.local", Namespace: testNamespace,
	})
	allowLoopbackClient(t, srv)

	cliTLS, err := newP2PTLS(&p2pTLSConfig{
		CertPath: cliCert, KeyPath: cliKey, CACertPath: caPath,
		MTLS: true, SPIFFETrustDomain: "cluster.local", Namespace: testNamespace,
	})
	require.NoError(t, err)

	cliCfg := cliTLS.clientTLSConfigWithCustomVerification(types.NamespacedName{Namespace: testNamespace, Name: "epp-server"})
	cliCfg.MaxVersion = tls.VersionTLS12
	conn, err := tls.Dial("tcp", srv.address(), cliCfg)
	require.NoError(t, err)
	defer func() { _ = conn.Close() }()
	assert.Equal(t, uint16(tls.VersionTLS12), conn.ConnectionState().Version)
}

func TestTLSExpiredServerCertRejected(t *testing.T) {
	t.Setenv("NAMESPACE", testNamespace)
	ca := primaryTestCA()
	caPath := ca.writeCAPEM(t)
	cliCert, cliKey, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-client"))
	cliTLS, err := newP2PTLS(&p2pTLSConfig{
		CertPath: cliCert, KeyPath: cliKey, CACertPath: caPath,
		MTLS: true, SPIFFETrustDomain: "cluster.local", Namespace: testNamespace,
	})
	require.NoError(t, err)

	now := time.Now()
	expiredSpec := spiffeSpec(t, "cluster.local", testNamespace, "epp-server")
	expiredSpec.notBefore = now.Add(-2 * time.Hour)
	expiredSpec.notAfter = now.Add(-time.Hour)
	expiredPEM, _, _ := ca.issuePEM(t, expiredSpec)
	expiredBlock, _ := pem.Decode(expiredPEM)
	require.NotNil(t, expiredBlock)
	expiredLeaf, err := x509.ParseCertificate(expiredBlock.Bytes)
	require.NoError(t, err)

	validPEM, _, _ := ca.issuePEM(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-server"))
	validBlock, _ := pem.Decode(validPEM)
	require.NotNil(t, validBlock)
	validLeaf, err := x509.ParseCertificate(validBlock.Bytes)
	require.NoError(t, err)

	verify := cliTLS.verifyServerConnection(types.NamespacedName{Namespace: testNamespace, Name: "epp-server"})
	err = verify(tls.ConnectionState{PeerCertificates: []*x509.Certificate{expiredLeaf}})
	require.Error(t, err)
	var certErr x509.CertificateInvalidError
	require.ErrorAs(t, err, &certErr)
	assert.Equal(t, x509.Expired, certErr.Reason)

	require.NoError(t, verify(tls.ConnectionState{PeerCertificates: []*x509.Certificate{validLeaf}}))
}

func TestTLSMeshSyncSPIFFEAndDNS(t *testing.T) {
	t.Setenv("NAMESPACE", testNamespace)
	ca := primaryTestCA()
	caPath := ca.writeCAPEM(t)
	aSPIFFECert, aSPIFFEKey, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-a"))
	bSPIFFECert, bSPIFFEKey, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-b"))
	aDNSCert, aDNSKey, _ := ca.issueFiles(t, dnsSpec(testNamespace, "epp-a"))
	bDNSCert, bDNSKey, _ := ca.issueFiles(t, dnsSpec(testNamespace, "epp-b"))

	tests := []struct {
		name string
		cfgA *p2pTLSConfig
		cfgB *p2pTLSConfig
	}{
		{
			name: "spiffe_mtls_default_min_version",
			cfgA: &p2pTLSConfig{CertPath: aSPIFFECert, KeyPath: aSPIFFEKey, CACertPath: caPath, MTLS: true, SPIFFETrustDomain: "cluster.local", Namespace: testNamespace},
			cfgB: &p2pTLSConfig{CertPath: bSPIFFECert, KeyPath: bSPIFFEKey, CACertPath: caPath, MTLS: true, SPIFFETrustDomain: "cluster.local", Namespace: testNamespace},
		},
		{
			name: "dns_mtls_tls13",
			cfgA: &p2pTLSConfig{CertPath: aDNSCert, KeyPath: aDNSKey, CACertPath: caPath, MTLS: true, MinVersion: "VersionTLS13", Namespace: testNamespace},
			cfgB: &p2pTLSConfig{CertPath: bDNSCert, KeyPath: bDNSKey, CACertPath: caPath, MTLS: true, MinVersion: "VersionTLS13", Namespace: testNamespace},
		},
		{
			name: "tls_only_spiffe_server",
			cfgA: &p2pTLSConfig{CertPath: aSPIFFECert, KeyPath: aSPIFFEKey, CACertPath: caPath, MTLS: false, SPIFFETrustDomain: "cluster.local", Namespace: testNamespace},
			cfgB: &p2pTLSConfig{CertPath: bSPIFFECert, KeyPath: bSPIFFEKey, CACertPath: caPath, MTLS: false, SPIFFETrustDomain: "cluster.local", Namespace: testNamespace},
		},
		{
			name: "tls_only_dns_server",
			cfgA: &p2pTLSConfig{CertPath: aDNSCert, KeyPath: aDNSKey, CACertPath: caPath, MTLS: false, Namespace: testNamespace},
			cfgB: &p2pTLSConfig{CertPath: bDNSCert, KeyPath: bDNSKey, CACertPath: caPath, MTLS: false, Namespace: testNamespace},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			a := newTLSReplica(t, "epp-a", tt.cfgA)
			b := newTLSReplica(t, "epp-b", tt.cfgB)
			mesh(a, b)
			a.loads.set(testEndpointID, 5)
			b.loads.set(testEndpointID, 3)
			publishUntil(t, func() bool {
				return a.requests(testEndpointID) == 8 && b.requests(testEndpointID) == 8
			}, a, b)
		})
	}
}

func TestTLSOnlyRejectsInvalidServerCertificates(t *testing.T) {
	t.Setenv("NAMESPACE", testNamespace)
	ca := primaryTestCA()
	caPath := ca.writeCAPEM(t)
	otherCA := otherTestCA()
	otherCAPath := otherCA.writeCAPEM(t)

	validCert, validKey, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-server"))
	ipCert, ipKey, _ := ca.issueFiles(t, leafSpec{ips: []net.IP{net.ParseIP("127.0.0.1")}})
	untrustedCert, untrustedKey, _ := otherCA.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-server"))

	clientTLS, err := newP2PTLS(&p2pTLSConfig{
		CertPath: validCert, KeyPath: validKey, CACertPath: caPath,
		MTLS: false, SPIFFETrustDomain: "cluster.local", Namespace: testNamespace,
	})
	require.NoError(t, err)

	tests := []struct {
		name      string
		serverCfg *p2pTLSConfig
		expected  types.NamespacedName
	}{
		{
			name:      "wrong_server_pod",
			serverCfg: &p2pTLSConfig{CertPath: validCert, KeyPath: validKey, CACertPath: caPath, SPIFFETrustDomain: "cluster.local"},
			expected:  types.NamespacedName{Namespace: testNamespace, Name: "other-pod"},
		},
		{
			name:      "wrong_server_namespace",
			serverCfg: &p2pTLSConfig{CertPath: validCert, KeyPath: validKey, CACertPath: caPath, SPIFFETrustDomain: "cluster.local"},
			expected:  types.NamespacedName{Namespace: "other-ns", Name: "epp-server"},
		},
		{
			name:      "untrusted_server_ca",
			serverCfg: &p2pTLSConfig{CertPath: untrustedCert, KeyPath: untrustedKey, CACertPath: otherCAPath, SPIFFETrustDomain: "cluster.local"},
			expected:  types.NamespacedName{Namespace: testNamespace, Name: "epp-server"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			srv := newTLSReplica(t, "epp-server", tt.serverCfg)
			allowLoopbackClient(t, srv)
			conn, err := grpc.NewClient(srv.address(),
				grpc.WithTransportCredentials(clientTLS.clientCredentials(tt.expected)),
				grpc.WithDefaultCallOptions(grpc.ForceCodec(frameCodec{})),
			)
			require.NoError(t, err)
			t.Cleanup(func() { _ = conn.Close() })
			ctx, cancel := context.WithTimeout(t.Context(), time.Second)
			defer cancel()
			_, err = conn.NewStream(ctx, &publishStream, publishMethod)
			require.Error(t, err)
			require.NotEqual(t, codes.DeadlineExceeded, status.Code(err))
		})
	}

	t.Run("ip_san_only_server_cert", func(t *testing.T) {
		ipPair, err := tls.LoadX509KeyPair(ipCert, ipKey)
		require.NoError(t, err)
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		require.NoError(t, err)
		rawSrv := grpc.NewServer(grpc.Creds(credentials.NewTLS(&tls.Config{
			MinVersion:   tls.VersionTLS12,
			NextProtos:   []string{"h2"},
			Certificates: []tls.Certificate{ipPair},
		})))
		go func() { _ = rawSrv.Serve(ln) }()
		t.Cleanup(rawSrv.Stop)

		conn, err := grpc.NewClient(ln.Addr().String(),
			grpc.WithTransportCredentials(clientTLS.clientCredentials(types.NamespacedName{Namespace: testNamespace, Name: "epp-server"})),
			grpc.WithDefaultCallOptions(grpc.ForceCodec(frameCodec{})),
		)
		require.NoError(t, err)
		t.Cleanup(func() { _ = conn.Close() })
		ctx, cancel := context.WithTimeout(t.Context(), time.Second)
		defer cancel()
		_, err = conn.NewStream(ctx, &publishStream, publishMethod)
		require.Error(t, err)
		require.NotEqual(t, codes.DeadlineExceeded, status.Code(err))
	})
}

func TestMTLSRejectsInvalidClientCertificates(t *testing.T) {
	t.Setenv("NAMESPACE", testNamespace)
	ca := primaryTestCA()
	caPath := ca.writeCAPEM(t)
	otherCA := otherTestCA()

	srvCert, srvKey, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-server"))
	validCliCert, validCliKey, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-client"))
	wrongTDCert, wrongTDKey, _ := ca.issueFiles(t, spiffeSpec(t, "other.local", testNamespace, "epp-client"))
	wrongNSCert, wrongNSKey, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", "other-ns", "epp-client"))
	wildcardCert, wildcardKey, _ := ca.issueFiles(t, leafSpec{dnsNames: []string{"*.router.pod.cluster.local"}})
	workloadCert, workloadKey, _ := ca.issueFiles(t, leafSpec{uris: []*url.URL{spiffeURL(t, "spiffe://cluster.local/ns/router/sa/epp")}})
	untrustedCert, untrustedKey, _ := otherCA.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-client"))

	srv := newTLSReplica(t, "epp-server", &p2pTLSConfig{
		CertPath: srvCert, KeyPath: srvKey, CACertPath: caPath,
		MTLS: true, SPIFFETrustDomain: "cluster.local", Namespace: testNamespace,
	})
	allowLoopbackClient(t, srv)
	srv.publish(t)

	loadPair := func(certPath, keyPath string) *tls.Certificate {
		c, err := tls.LoadX509KeyPair(certPath, keyPath)
		require.NoError(t, err)
		return &c
	}
	caPool := x509.NewCertPool()
	require.True(t, caPool.AppendCertsFromPEM(ca.pemData))

	tests := []struct {
		name       string
		clientCert *tls.Certificate
	}{
		{name: "missing_client_cert"},
		{name: "wrong_trust_domain", clientCert: loadPair(wrongTDCert, wrongTDKey)},
		{name: "wrong_namespace", clientCert: loadPair(wrongNSCert, wrongNSKey)},
		{name: "wildcard_only_cert", clientCert: loadPair(wildcardCert, wildcardKey)},
		{name: "workload_only_spiffe_cert", clientCert: loadPair(workloadCert, workloadKey)},
		{name: "untrusted_client_ca", clientCert: loadPair(untrustedCert, untrustedKey)},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := &tls.Config{
				MinVersion:         tls.VersionTLS12,
				NextProtos:         []string{"h2"},
				RootCAs:            caPool,
				ServerName:         "epp-server",
				InsecureSkipVerify: true,
				VerifyConnection: func(cs tls.ConnectionState) error {
					_, err := cs.PeerCertificates[0].Verify(x509.VerifyOptions{Roots: caPool, KeyUsages: []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth}})
					return err
				},
			}
			if tt.clientCert != nil {
				cfg.Certificates = []tls.Certificate{*tt.clientCert}
			}
			conn, err := grpc.NewClient(srv.address(),
				grpc.WithTransportCredentials(credentials.NewTLS(cfg)),
				grpc.WithDefaultCallOptions(grpc.ForceCodec(frameCodec{})),
			)
			require.NoError(t, err)
			t.Cleanup(func() { _ = conn.Close() })
			ctx, cancel := context.WithTimeout(t.Context(), time.Second)
			defer cancel()
			stream, err := conn.NewStream(ctx, &publishStream, publishMethod)
			if err == nil {
				raw, encErr := crossreplica.EncodeValue(&attrconcurrency.InFlightLoad{Requests: 1})
				require.NoError(t, encErr)
				_ = stream.SendMsg(encodeEnvelopeMsg(t, envelope{
					Key: string(testStateKey), Replica: "epp-client-" + uuid.NewString(), Pod: "epp-client",
					Values: map[string][]byte{testEndpointID: raw},
				}))
				err = stream.RecvMsg(new([]byte))
			}
			require.Error(t, err)
			require.NotEqual(t, codes.DeadlineExceeded, status.Code(err))
			assert.Zero(t, srv.requests(testEndpointID))
		})
	}

	t.Run("valid_client_control", func(t *testing.T) {
		ctrlSrv := newTLSReplica(t, "epp-server", &p2pTLSConfig{
			CertPath: srvCert, KeyPath: srvKey, CACertPath: caPath,
			MTLS: true, SPIFFETrustDomain: "cluster.local", Namespace: testNamespace,
		})
		allowLoopbackClient(t, ctrlSrv)
		ctrlSrv.publish(t)

		cliTLS, err := newP2PTLS(&p2pTLSConfig{
			CertPath: validCliCert, KeyPath: validCliKey, CACertPath: caPath,
			MTLS: true, SPIFFETrustDomain: "cluster.local", Namespace: testNamespace,
		})
		require.NoError(t, err)
		conn, err := grpc.NewClient(ctrlSrv.address(),
			grpc.WithTransportCredentials(cliTLS.clientCredentials(types.NamespacedName{Namespace: testNamespace, Name: "epp-server"})),
			grpc.WithDefaultCallOptions(grpc.ForceCodec(frameCodec{})),
		)
		require.NoError(t, err)
		t.Cleanup(func() { _ = conn.Close() })
		ctx, cancel := context.WithTimeout(t.Context(), eventually)
		defer cancel()
		stream, err := conn.NewStream(ctx, &publishStream, publishMethod)
		require.NoError(t, err)
		raw, err := crossreplica.EncodeValue(&attrconcurrency.InFlightLoad{Requests: 7})
		require.NoError(t, err)
		require.NoError(t, stream.SendMsg(encodeEnvelopeMsg(t, envelope{
			Key: string(testStateKey), Replica: "epp-client-" + uuid.NewString(), Pod: "epp-client",
			Values: map[string][]byte{testEndpointID: raw},
		})))
		require.Eventually(t, func() bool { return ctrlSrv.requests(testEndpointID) == 7 }, eventually, tick)
	})
}

func TestMTLSSpoofedEnvelopeRejectedAndAcceptAnyAddressEnforcesMTLS(t *testing.T) {
	t.Setenv("NAMESPACE", testNamespace)
	ca := primaryTestCA()
	caPath := ca.writeCAPEM(t)
	srvCert, srvKey, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-server"))
	cliCert, cliKey, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-prod-1"))

	srvTLS, err := newP2PTLS(&p2pTLSConfig{
		CertPath: srvCert, KeyPath: srvKey, CACertPath: caPath,
		MTLS: true, SPIFFETrustDomain: "cluster.local", Namespace: testNamespace,
	})
	require.NoError(t, err)
	cliTLS, err := newP2PTLS(&p2pTLSConfig{
		CertPath: cliCert, KeyPath: cliKey, CACertPath: caPath,
		MTLS: true, SPIFFETrustDomain: "cluster.local", Namespace: testNamespace,
	})
	require.NoError(t, err)

	ctx, cancel := context.WithCancel(context.Background())
	syncer := newP2PSyncerWithTLS(ctx, "p2p", "epp-server", "127.0.0.1:0", "", 30*time.Second, 100*time.Millisecond, srvTLS)
	syncer.acceptAnyAddress = true
	require.NoError(t, syncer.Start(ctx))
	srv := &replica{name: "epp-server", syncer: syncer, loads: newLoads(), peers: &staticPeers{}, cancel: cancel}
	t.Cleanup(func() {
		cancel()
		syncer.close()
	})
	srv.publish(t)

	raw, err := crossreplica.EncodeValue(&attrconcurrency.InFlightLoad{Requests: 42})
	require.NoError(t, err)

	tests := []struct {
		name  string
		first *envelope
		bad   envelope
	}{
		{
			name: "claim_other_pod",
			bad: envelope{
				Key: string(testStateKey), Replica: "epp-other-" + uuid.NewString(), Pod: "epp-other",
				Values: map[string][]byte{testEndpointID: raw},
			},
		},
		{
			name: "claim_sibling_pod",
			bad: envelope{
				Key: string(testStateKey), Replica: "epp-prod-10-" + uuid.NewString(), Pod: "epp-prod-10",
				Values: map[string][]byte{testEndpointID: raw},
			},
		},
		{
			name: "mismatched_env_pod",
			bad: envelope{
				Key: string(testStateKey), Replica: "epp-prod-1-" + uuid.NewString(), Pod: "epp-prod-2",
				Values: map[string][]byte{testEndpointID: raw},
			},
		},
		{
			name: "malformed_uuid",
			bad: envelope{
				Key: string(testStateKey), Replica: "epp-prod-1-bad-uuid", Pod: "epp-prod-1",
				Values: map[string][]byte{testEndpointID: raw},
			},
		},
		{
			name: "spoofed_self_replica",
			bad: envelope{
				Key: string(testStateKey), Replica: srv.syncer.replicaID, Pod: "epp-server",
				Values: map[string][]byte{testEndpointID: raw},
			},
		},
		{
			name: "changed_replica_mid_stream",
			first: &envelope{
				Key: string(testStateKey), Replica: "epp-prod-1-" + uuid.NewString(), Pod: "epp-prod-1",
			},
			bad: envelope{
				Key: string(testStateKey), Replica: "epp-prod-1-" + uuid.NewString(), Pod: "epp-prod-1",
				Values: map[string][]byte{testEndpointID: raw},
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			conn, err := grpc.NewClient(srv.address(),
				grpc.WithTransportCredentials(cliTLS.clientCredentials(types.NamespacedName{Namespace: testNamespace, Name: "epp-server"})),
				grpc.WithDefaultCallOptions(grpc.ForceCodec(frameCodec{})),
			)
			require.NoError(t, err)
			t.Cleanup(func() { _ = conn.Close() })
			streamCtx, streamCancel := context.WithTimeout(t.Context(), eventually)
			defer streamCancel()
			stream, err := conn.NewStream(streamCtx, &publishStream, publishMethod)
			require.NoError(t, err)
			if tt.first != nil {
				require.NoError(t, stream.SendMsg(encodeEnvelopeMsg(t, *tt.first)))
			}
			require.NoError(t, stream.SendMsg(encodeEnvelopeMsg(t, tt.bad)))
			err = stream.RecvMsg(new([]byte))
			require.Equal(t, codes.PermissionDenied, status.Code(err))
			assert.Zero(t, srv.requests(testEndpointID))
		})
	}
}

func TestTLSSessionResumptionRunsVerifyConnection(t *testing.T) {
	t.Setenv("NAMESPACE", testNamespace)
	ca := primaryTestCA()
	caPath := ca.writeCAPEM(t)
	srvCert, srvKey, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-server"))
	cliCert, cliKey, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-client"))

	srvTLS, err := newP2PTLS(&p2pTLSConfig{
		CertPath: srvCert, KeyPath: srvKey, CACertPath: caPath,
		MTLS: true, SPIFFETrustDomain: "cluster.local", Namespace: testNamespace,
	})
	require.NoError(t, err)

	var srvVerifyCalls atomic.Int64
	srvCfg := srvTLS.serverTLSConfig()
	srvCfg.MinVersion = tls.VersionTLS13
	require.NotNil(t, srvCfg.VerifyConnection)
	origSrvVC := srvCfg.VerifyConnection
	srvCfg.VerifyConnection = func(cs tls.ConnectionState) error {
		srvVerifyCalls.Add(1)
		return origSrvVC(cs)
	}
	ln, err := tls.Listen("tcp", "127.0.0.1:0", srvCfg)
	require.NoError(t, err)
	t.Cleanup(func() { _ = ln.Close() })

	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			go func(conn net.Conn) {
				defer func() { _ = conn.Close() }()
				_ = conn.(*tls.Conn).Handshake()
				buf := make([]byte, 1)
				if _, err := conn.Read(buf); err == nil {
					_, _ = conn.Write(buf)
				}
			}(c)
		}
	}()

	cliTLS, err := newP2PTLS(&p2pTLSConfig{
		CertPath: cliCert, KeyPath: cliKey, CACertPath: caPath,
		MTLS: true, SPIFFETrustDomain: "cluster.local", Namespace: testNamespace,
	})
	require.NoError(t, err)

	var cliVerifyCalls atomic.Int64
	expected := types.NamespacedName{Namespace: testNamespace, Name: "epp-server"}
	cliCfg := cliTLS.clientTLSConfigWithCustomVerification(expected)
	cliCfg.MinVersion = tls.VersionTLS13
	cliCfg.ClientSessionCache = tls.NewLRUClientSessionCache(8)
	require.NotNil(t, cliCfg.VerifyConnection)
	origCliVC := cliCfg.VerifyConnection
	cliCfg.VerifyConnection = func(cs tls.ConnectionState) error {
		cliVerifyCalls.Add(1)
		return origCliVC(cs)
	}

	c1, err := tls.Dial("tcp", ln.Addr().String(), cliCfg)
	require.NoError(t, err)
	require.False(t, c1.ConnectionState().DidResume)
	_, err = c1.Write([]byte{1})
	require.NoError(t, err)
	reply := make([]byte, 1)
	_, err = c1.Read(reply)
	require.NoError(t, err)
	require.NoError(t, c1.Close())

	c2, err := tls.Dial("tcp", ln.Addr().String(), cliCfg)
	require.NoError(t, err)
	require.True(t, c2.ConnectionState().DidResume)
	require.NoError(t, c2.Close())

	require.Eventually(t, func() bool { return srvVerifyCalls.Load() >= 2 }, eventually, tick)
	assert.GreaterOrEqual(t, cliVerifyCalls.Load(), int64(2))
}

func TestCertWatcherHotReloadAndCleanStop(t *testing.T) {
	t.Setenv("NAMESPACE", testNamespace)
	ca := primaryTestCA()
	caPath := ca.writeCAPEM(t)
	cliCert, cliKey, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-client"))
	otherCertPEM, otherKeyPEM, _ := ca.issuePEM(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-other"))
	otherNSCertPEM, otherNSKeyPEM, otherNSSerial := ca.issuePEM(t, spiffeSpec(t, "cluster.local", "other-ns", "epp-server"))

	for _, tc := range []struct {
		name string
		mtls bool
	}{
		{name: "tls_only", mtls: false},
		{name: "mtls", mtls: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			certPath, keyPath, serial1 := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-server"))
			srv := newTLSReplica(t, "epp-server", &p2pTLSConfig{
				CertPath: certPath, KeyPath: keyPath, CACertPath: caPath,
				MTLS: tc.mtls, SPIFFETrustDomain: "cluster.local", Namespace: testNamespace,
			})
			allowLoopbackClient(t, srv)

			cliTLS, err := newP2PTLS(&p2pTLSConfig{
				CertPath: cliCert, KeyPath: cliKey, CACertPath: caPath,
				MTLS: tc.mtls, SPIFFETrustDomain: "cluster.local", Namespace: testNamespace,
			})
			require.NoError(t, err)

			handshakeSerial := func() (*big.Int, error) {
				cfg := cliTLS.clientTLSConfigWithCustomVerification(types.NamespacedName{Namespace: testNamespace, Name: "epp-server"})
				conn, err := tls.Dial("tcp", srv.address(), cfg)
				if err != nil {
					return nil, err
				}
				defer func() { _ = conn.Close() }()
				return conn.ConnectionState().PeerCertificates[0].SerialNumber, nil
			}

			got, err := handshakeSerial()
			require.NoError(t, err)
			assert.Equal(t, 0, serial1.Cmp(got))

			atomicReplaceCert(t, certPath, keyPath, otherCertPEM, otherKeyPEM)
			require.Eventually(t, func() bool {
				return srv.syncer.tls.rejectedReloads.Load() >= 1
			}, 5*time.Second, 25*time.Millisecond)

			got, err = handshakeSerial()
			require.NoError(t, err)
			assert.Equal(t, 0, serial1.Cmp(got))

			beforeNS := srv.syncer.tls.rejectedReloads.Load()
			atomicReplaceCert(t, certPath, keyPath, otherNSCertPEM, otherNSKeyPEM)
			require.Eventually(t, func() bool {
				w := srv.syncer.tls.watcher.Load()
				if w == nil {
					return false
				}
				raw, err := w.GetCertificate(nil)
				if err != nil || raw == nil || len(raw.Certificate) == 0 {
					return false
				}
				leaf, err := x509.ParseCertificate(raw.Certificate[0])
				if err != nil {
					return false
				}
				return otherNSSerial.Cmp(leaf.SerialNumber) == 0 && srv.syncer.tls.rejectedReloads.Load() > beforeNS
			}, 5*time.Second, 25*time.Millisecond)

			got, err = handshakeSerial()
			require.NoError(t, err)
			assert.Equal(t, 0, serial1.Cmp(got))

			certPEM2, keyPEM2, serial2 := ca.issuePEM(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-server"))
			atomicReplaceCert(t, certPath, keyPath, certPEM2, keyPEM2)
			require.Eventually(t, func() bool {
				cur := srv.syncer.tls.activeCert.Load()
				return cur != nil && cur.Leaf != nil && serial2.Cmp(cur.Leaf.SerialNumber) == 0
			}, 5*time.Second, 25*time.Millisecond)

			got, err = handshakeSerial()
			require.NoError(t, err)
			assert.Equal(t, 0, serial2.Cmp(got))

			srv.cancel()
			srv.syncer.close()
			assert.Nil(t, srv.syncer.tls.watcher.Load())
			assert.Eventually(t, func() bool {
				return !hasGoroutineMatching("certwatcher", "fsnotify")
			}, eventually, 10*time.Millisecond)
		})
	}
}

func TestMTLSClientCertHotReloadAndSyncAfterReconnect(t *testing.T) {
	for _, protocolVersion := range protocolVersions {
		t.Run(protocolVersion, func(t *testing.T) { testClientCertHotReload(t, protocolVersion) })
	}
}

func testClientCertHotReload(t *testing.T, protocolVersion string) {
	t.Setenv("NAMESPACE", testNamespace)
	ca := primaryTestCA()
	caPath := ca.writeCAPEM(t)
	aCertPath, aKeyPath, cliSerial1 := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-a"))
	bCertPath, bKeyPath, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-b"))
	cCertPath, cKeyPath, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-c"))

	a := newTLSReplicaWithProtocol(t, "epp-a", protocolVersion, &p2pTLSConfig{
		CertPath: aCertPath, KeyPath: aKeyPath, CACertPath: caPath,
		MTLS: true, SPIFFETrustDomain: "cluster.local", Namespace: testNamespace,
	})
	b := newTLSReplicaWithProtocol(t, "epp-b", protocolVersion, &p2pTLSConfig{
		CertPath: bCertPath, KeyPath: bKeyPath, CACertPath: caPath,
		MTLS: true, SPIFFETrustDomain: "cluster.local", Namespace: testNamespace,
	})
	mesh(a, b)
	a.loads.set(testEndpointID, 5)
	b.loads.set(testEndpointID, 3)
	publishUntil(t, func() bool {
		return a.requests(testEndpointID) == 8 && b.requests(testEndpointID) == 8
	}, a, b)

	seenSerial := make(chan *big.Int, 4)
	ln, err := tls.Listen("tcp", "127.0.0.1:0", b.syncer.tls.serverTLSConfig())
	require.NoError(t, err)
	t.Cleanup(func() { _ = ln.Close() })
	go func() {
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			go func(c net.Conn) {
				defer func() { _ = c.Close() }()
				tlsConn := c.(*tls.Conn)
				if err := tlsConn.Handshake(); err == nil && len(tlsConn.ConnectionState().PeerCertificates) > 0 {
					seenSerial <- tlsConn.ConnectionState().PeerCertificates[0].SerialNumber
				}
			}(conn)
		}
	}()

	probeClientSerial := func() *big.Int {
		t.Helper()
		cfg := a.syncer.tls.clientTLSConfigWithCustomVerification(types.NamespacedName{Namespace: testNamespace, Name: "epp-b"})
		conn, err := tls.Dial("tcp", ln.Addr().String(), cfg)
		require.NoError(t, err)
		require.NoError(t, conn.Close())
		select {
		case s := <-seenSerial:
			return s
		case <-time.After(eventually):
			t.Fatal("timed out waiting for client certificate serial")
			return nil
		}
	}

	assert.Equal(t, 0, cliSerial1.Cmp(probeClientSerial()))

	certPEM2, keyPEM2, cliSerial2 := ca.issuePEM(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-a"))
	atomicReplaceCert(t, aCertPath, aKeyPath, certPEM2, keyPEM2)
	require.Eventually(t, func() bool {
		cur := a.syncer.tls.activeCert.Load()
		return cur != nil && cur.Leaf != nil && cliSerial2.Cmp(cur.Leaf.SerialNumber) == 0
	}, 5*time.Second, 25*time.Millisecond)

	assert.Equal(t, 0, cliSerial2.Cmp(probeClientSerial()))

	c := newTLSReplicaWithProtocol(t, "epp-c", protocolVersion, &p2pTLSConfig{
		CertPath: cCertPath, KeyPath: cKeyPath, CACertPath: caPath,
		MTLS: true, SPIFFETrustDomain: "cluster.local", Namespace: testNamespace,
	})
	mesh(a, c)
	a.loads.set(testEndpointID, 19)
	c.loads.set(testEndpointID, 2)
	publishUntil(t, func() bool {
		return a.link("epp-c") != nil && c.requests(testEndpointID) == 21
	}, a, c)
	require.Equal(t, protocolVersion, a.linkProtocol("epp-c"))
}

func newTLSReplicaWithProtocol(t *testing.T, name, protocolVersion string, cfg *p2pTLSConfig) *replica {
	t.Helper()
	t.Setenv("NAMESPACE", testNamespace)
	tlsCfg, err := newP2PTLS(cfg)
	require.NoError(t, err)
	ctx, cancel := context.WithCancel(context.Background())
	syncer := newP2PSyncerWithTLS(ctx, "p2p", name, "127.0.0.1:0", "", 30*time.Second, 100*time.Millisecond, tlsCfg)
	syncer.protocolVersion = protocolVersion
	require.NoError(t, syncer.Start(ctx))
	r := &replica{name: name, syncer: syncer, loads: newLoads(), peers: &staticPeers{}, cancel: cancel}
	syncer.SetPeerSource(r.peers)
	t.Cleanup(func() {
		cancel()
		syncer.close()
	})
	return r
}

func TestV2TLSMeshSync(t *testing.T) {
	t.Setenv("NAMESPACE", testNamespace)
	ca := primaryTestCA()
	caPath := ca.writeCAPEM(t)
	aSPIFFECert, aSPIFFEKey, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-a"))
	bSPIFFECert, bSPIFFEKey, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-b"))
	aDNSCert, aDNSKey, _ := ca.issueFiles(t, dnsSpec(testNamespace, "epp-a"))
	bDNSCert, bDNSKey, _ := ca.issueFiles(t, dnsSpec(testNamespace, "epp-b"))

	tests := []struct {
		name  string
		protA string
		protB string
		cfgA  *p2pTLSConfig
		cfgB  *p2pTLSConfig
	}{
		{
			name:  "v2_spiffe_mtls",
			protA: protocolVersionV2,
			protB: protocolVersionV2,
			cfgA:  &p2pTLSConfig{CertPath: aSPIFFECert, KeyPath: aSPIFFEKey, CACertPath: caPath, MTLS: true, SPIFFETrustDomain: "cluster.local", Namespace: testNamespace},
			cfgB:  &p2pTLSConfig{CertPath: bSPIFFECert, KeyPath: bSPIFFEKey, CACertPath: caPath, MTLS: true, SPIFFETrustDomain: "cluster.local", Namespace: testNamespace},
		},
		{
			name:  "v2_dns_mtls_tls13",
			protA: protocolVersionV2,
			protB: protocolVersionV2,
			cfgA:  &p2pTLSConfig{CertPath: aDNSCert, KeyPath: aDNSKey, CACertPath: caPath, MTLS: true, MinVersion: "VersionTLS13", Namespace: testNamespace},
			cfgB:  &p2pTLSConfig{CertPath: bDNSCert, KeyPath: bDNSKey, CACertPath: caPath, MTLS: true, MinVersion: "VersionTLS13", Namespace: testNamespace},
		},
		{
			name:  "v2_tls_only_spiffe",
			protA: protocolVersionV2,
			protB: protocolVersionV2,
			cfgA:  &p2pTLSConfig{CertPath: aSPIFFECert, KeyPath: aSPIFFEKey, CACertPath: caPath, MTLS: false, SPIFFETrustDomain: "cluster.local", Namespace: testNamespace},
			cfgB:  &p2pTLSConfig{CertPath: bSPIFFECert, KeyPath: bSPIFFEKey, CACertPath: caPath, MTLS: false, SPIFFETrustDomain: "cluster.local", Namespace: testNamespace},
		},
		{
			name:  "v1_and_v2_mixed_spiffe_mtls",
			protA: protocolVersionV2,
			protB: protocolVersionV1,
			cfgA:  &p2pTLSConfig{CertPath: aSPIFFECert, KeyPath: aSPIFFEKey, CACertPath: caPath, MTLS: true, SPIFFETrustDomain: "cluster.local", Namespace: testNamespace},
			cfgB:  &p2pTLSConfig{CertPath: bSPIFFECert, KeyPath: bSPIFFEKey, CACertPath: caPath, MTLS: true, SPIFFETrustDomain: "cluster.local", Namespace: testNamespace},
		},
	}
	wantProto := func(v string) int32 {
		if v == protocolVersionV2 {
			return linkProtocolV2
		}
		return linkProtocolV1
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			a := newTLSReplicaWithProtocol(t, "epp-a", tt.protA, tt.cfgA)
			b := newTLSReplicaWithProtocol(t, "epp-b", tt.protB, tt.cfgB)
			mesh(a, b)
			a.loads.set(testEndpointID, 7)
			b.loads.set(testEndpointID, 4)
			publishUntil(t, func() bool {
				return a.link("epp-b") != nil && b.link("epp-a") != nil &&
					a.requests(testEndpointID) == 11 && b.requests(testEndpointID) == 11
			}, a, b)
			assert.Equal(t, wantProto(tt.protA), a.link("epp-b").protocol())
			assert.Equal(t, wantProto(tt.protB), b.link("epp-a").protocol())
		})
	}
}

func TestV2MTLSSpoofedHelloAndMidStreamHello(t *testing.T) {
	t.Setenv("NAMESPACE", testNamespace)
	ca := primaryTestCA()
	caPath := ca.writeCAPEM(t)
	srvCert, srvKey, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-server"))
	cliCert, cliKey, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-prod-1"))

	srvTLS, err := newP2PTLS(&p2pTLSConfig{
		CertPath: srvCert, KeyPath: srvKey, CACertPath: caPath,
		MTLS: true, SPIFFETrustDomain: "cluster.local", Namespace: testNamespace,
	})
	require.NoError(t, err)
	cliTLS, err := newP2PTLS(&p2pTLSConfig{
		CertPath: cliCert, KeyPath: cliKey, CACertPath: caPath,
		MTLS: true, SPIFFETrustDomain: "cluster.local", Namespace: testNamespace,
	})
	require.NoError(t, err)

	ctx, cancel := context.WithCancel(context.Background())
	syncer := newP2PSyncerWithTLS(ctx, "p2p", "epp-server", "127.0.0.1:0", "", 30*time.Second, 100*time.Millisecond, srvTLS)
	syncer.protocolVersion = protocolVersionV2
	syncer.acceptAnyAddress = true
	require.NoError(t, syncer.Start(ctx))
	srv := &replica{name: "epp-server", syncer: syncer, loads: newLoads(), peers: &staticPeers{}, cancel: cancel}
	t.Cleanup(func() {
		cancel()
		syncer.close()
	})
	srv.publish(t)

	raw, err := crossreplica.EncodeValue(&attrconcurrency.InFlightLoad{Requests: 42})
	require.NoError(t, err)

	tests := []struct {
		name      string
		replicaID string
		podName   string
	}{
		{name: "claim_other_pod", replicaID: "epp-other-" + uuid.NewString(), podName: "epp-other"},
		{name: "claim_sibling_pod", replicaID: "epp-prod-10-" + uuid.NewString(), podName: "epp-prod-10"},
		{name: "mismatched_pod_name", replicaID: "epp-prod-1-" + uuid.NewString(), podName: "epp-prod-2"},
		{name: "malformed_uuid", replicaID: "epp-prod-1-bad-uuid", podName: "epp-prod-1"},
		{name: "spoofed_self_replica", replicaID: srv.syncer.replicaID, podName: "epp-server"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			conn, err := grpc.NewClient(srv.address(),
				grpc.WithTransportCredentials(cliTLS.clientCredentials(types.NamespacedName{Namespace: testNamespace, Name: "epp-server"})),
			)
			require.NoError(t, err)
			t.Cleanup(func() { _ = conn.Close() })
			streamCtx, streamCancel := context.WithTimeout(t.Context(), eventually)
			defer streamCancel()
			stream, err := v2pb.NewPeerSyncClient(conn).Sync(streamCtx)
			require.NoError(t, err)
			require.NoError(t, stream.Send(&v2pb.SyncRequest{
				Body: &v2pb.SyncRequest_Hello{
					Hello: &v2pb.Hello{
						ReplicaId:     tt.replicaID,
						PodName:       tt.podName,
						MaxFrameBytes: uint32(maxV2MessageBytes),
						Capabilities:  []v2pb.Capability{v2pb.Capability_CAPABILITY_SNAPSHOTS},
					},
				},
			}))
			_, err = stream.Recv()
			require.Equal(t, codes.PermissionDenied, status.Code(err))
			assert.Zero(t, srv.requests(testEndpointID))
			srv.syncer.recvMu.Lock()
			assert.Empty(t, srv.syncer.peers)
			assert.Empty(t, srv.syncer.received)
			srv.syncer.recvMu.Unlock()
		})
	}

	t.Run("mid_stream_hello_cannot_rebind_replica", func(t *testing.T) {
		origReplica := "epp-prod-1-" + uuid.NewString()
		spoofReplica := "epp-other-" + uuid.NewString()
		conn, err := grpc.NewClient(srv.address(),
			grpc.WithTransportCredentials(cliTLS.clientCredentials(types.NamespacedName{Namespace: testNamespace, Name: "epp-server"})),
		)
		require.NoError(t, err)
		t.Cleanup(func() { _ = conn.Close() })
		streamCtx, streamCancel := context.WithTimeout(t.Context(), eventually)
		defer streamCancel()
		stream, err := v2pb.NewPeerSyncClient(conn).Sync(streamCtx)
		require.NoError(t, err)
		require.NoError(t, stream.Send(&v2pb.SyncRequest{
			Body: &v2pb.SyncRequest_Hello{
				Hello: &v2pb.Hello{
					ReplicaId:     origReplica,
					PodName:       "epp-prod-1",
					MaxFrameBytes: uint32(maxV2MessageBytes),
					Capabilities:  []v2pb.Capability{v2pb.Capability_CAPABILITY_SNAPSHOTS},
				},
			},
		}))
		ack, err := stream.Recv()
		require.NoError(t, err)
		require.NotNil(t, ack.GetHelloAck())
		require.NoError(t, stream.Send(&v2pb.SyncRequest{
			Body: &v2pb.SyncRequest_Hello{
				Hello: &v2pb.Hello{
					ReplicaId:     spoofReplica,
					PodName:       "epp-other",
					MaxFrameBytes: uint32(maxV2MessageBytes),
					Capabilities:  []v2pb.Capability{v2pb.Capability_CAPABILITY_SNAPSHOTS},
				},
			},
		}))
		require.NoError(t, stream.Send(&v2pb.SyncRequest{
			Body: &v2pb.SyncRequest_Snapshot{
				Snapshot: &v2pb.SnapshotBatch{
					StateKey: string(testStateKey),
					Values:   []*v2pb.EndpointValue{{EndpointId: testEndpointID, Payload: raw}},
				},
			},
		}))
		require.Eventually(t, func() bool { return srv.requests(testEndpointID) == 42 }, eventually, tick)
		srv.syncer.recvMu.Lock()
		assert.Contains(t, srv.syncer.peers, origReplica)
		assert.NotContains(t, srv.syncer.peers, spoofReplica)
		assert.Equal(t, "epp-prod-1", srv.syncer.peers[origReplica].pod)
		srv.syncer.recvMu.Unlock()
	})
}

// v2Hello opens a v2 stream to srv with creds, sends a Hello as pod, and returns the stream and the
// error of the reply. A failed handshake ends the stream with codes.Unavailable.
func v2Hello(t *testing.T, srv *replica, creds credentials.TransportCredentials, pod string) (v2pb.PeerSync_SyncClient, error) {
	t.Helper()
	conn, err := grpc.NewClient(srv.address(), grpc.WithTransportCredentials(creds))
	require.NoError(t, err)
	t.Cleanup(func() { _ = conn.Close() })
	ctx, cancel := context.WithTimeout(t.Context(), eventually)
	t.Cleanup(cancel)
	stream, err := v2pb.NewPeerSyncClient(conn).Sync(ctx)
	if err != nil {
		return nil, err
	}
	// The reply below reports why a send fails.
	_ = stream.Send(&v2pb.SyncRequest{Body: &v2pb.SyncRequest_Hello{Hello: &v2pb.Hello{
		ReplicaId:     pod + "-" + uuid.NewString(),
		PodName:       pod,
		MaxFrameBytes: uint32(maxV2MessageBytes),
		Capabilities:  []v2pb.Capability{v2pb.Capability_CAPABILITY_SNAPSHOTS},
	}}})
	reply, err := stream.Recv()
	if err != nil {
		return stream, err
	}
	require.NotNil(t, reply.GetHelloAck())
	return stream, nil
}

func TestV2MTLSRejectsInvalidCertificates(t *testing.T) {
	t.Setenv("NAMESPACE", testNamespace)
	ca := primaryTestCA()
	caPath := ca.writeCAPEM(t)
	other := otherTestCA()
	expired := func(pod string) leafSpec {
		spec := spiffeSpec(t, "cluster.local", testNamespace, pod)
		spec.notBefore, spec.notAfter = time.Now().Add(-2*time.Hour), time.Now().Add(-time.Hour)
		return spec
	}
	valid := func(pod string) leafSpec { return spiffeSpec(t, "cluster.local", testNamespace, pod) }
	config := func(issuer *testCA, spec leafSpec) *p2pTLSConfig {
		certPath, keyPath, _ := issuer.issueFiles(t, spec)
		return &p2pTLSConfig{CertPath: certPath, KeyPath: keyPath, CACertPath: caPath, MTLS: true, SPIFFETrustDomain: "cluster.local"}
	}
	withoutClientCert := config(ca, valid("epp-client"))
	withoutClientCert.MTLS = false

	for _, tc := range []struct {
		name           string
		server, client *p2pTLSConfig
		want           codes.Code
	}{
		{name: "valid", server: config(ca, valid("epp-server")), client: config(ca, valid("epp-client")), want: codes.OK},
		{name: "expired_server", server: config(ca, expired("epp-server")), client: config(ca, valid("epp-client")), want: codes.Unavailable},
		{name: "untrusted_server", server: config(other, valid("epp-server")), client: config(ca, valid("epp-client")), want: codes.Unavailable},
		{name: "expired_client", server: config(ca, valid("epp-server")), client: config(ca, expired("epp-client")), want: codes.Unavailable},
		{name: "untrusted_client", server: config(ca, valid("epp-server")), client: config(other, valid("epp-client")), want: codes.Unavailable},
		{name: "client_without_certificate", server: config(ca, valid("epp-server")), client: withoutClientCert, want: codes.Unavailable},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := newTLSReplicaWithProtocol(t, "epp-server", protocolVersionV2, tc.server)
			allowLoopbackClient(t, srv)
			client, err := newP2PTLS(tc.client)
			require.NoError(t, err)

			_, err = v2Hello(t, srv, client.clientCredentials(types.NamespacedName{Namespace: testNamespace, Name: "epp-server"}), "epp-client")

			require.Equal(t, tc.want, status.Code(err), "%v", err)
		})
	}
}

// A resumed session carries no certificate, so the server must take the identity from the first
// handshake and still bind the Hello to it.
func TestV2MTLSResumedSessionKeepsIdentity(t *testing.T) {
	t.Setenv("NAMESPACE", testNamespace)
	ca := primaryTestCA()
	caPath := ca.writeCAPEM(t)
	srvCert, srvKey, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-server"))
	cliCert, cliKey, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-client"))
	srv := newTLSReplicaWithProtocol(t, "epp-server", protocolVersionV2, &p2pTLSConfig{
		CertPath: srvCert, KeyPath: srvKey, CACertPath: caPath,
		MTLS: true, MinVersion: "VersionTLS13", SPIFFETrustDomain: "cluster.local",
	})
	allowLoopbackClient(t, srv)
	client, err := newP2PTLS(&p2pTLSConfig{
		CertPath: cliCert, KeyPath: cliKey, CACertPath: caPath,
		MTLS: true, SPIFFETrustDomain: "cluster.local",
	})
	require.NoError(t, err)
	cfg := client.clientTLSConfigWithCustomVerification(types.NamespacedName{Namespace: testNamespace, Name: "epp-server"})
	cfg.ClientSessionCache = tls.NewLRUClientSessionCache(1)
	creds := credentials.NewTLS(cfg)
	resumed := func(stream v2pb.PeerSync_SyncClient) bool {
		p, ok := peer.FromContext(stream.Context())
		require.True(t, ok)
		return p.AuthInfo.(credentials.TLSInfo).State.DidResume
	}

	first, err := v2Hello(t, srv, creds, "epp-client")
	require.NoError(t, err)
	require.False(t, resumed(first))
	second, err := v2Hello(t, srv, creds, "epp-client")
	require.NoError(t, err)
	require.True(t, resumed(second))
	third, err := v2Hello(t, srv, creds, "epp-other")
	require.Equal(t, codes.PermissionDenied, status.Code(err), "%v", err)
	require.True(t, resumed(third))
}

func TestV2ToV1FallbackOverMTLS(t *testing.T) {
	t.Setenv("NAMESPACE", testNamespace)
	ca := primaryTestCA()
	caPath := ca.writeCAPEM(t)
	aCert, aKey, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-a"))
	bCert, bKey, _ := ca.issueFiles(t, spiffeSpec(t, "cluster.local", testNamespace, "epp-b"))

	bTLS, err := newP2PTLS(&p2pTLSConfig{
		CertPath: bCert, KeyPath: bKey, CACertPath: caPath,
		MTLS: true, SPIFFETrustDomain: "cluster.local", Namespace: testNamespace,
	})
	require.NoError(t, err)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	require.NoError(t, bTLS.start(ctx))
	t.Cleanup(bTLS.stop)

	var received atomic.Int64
	v1Only := grpc.NewServer(grpc.Creds(bTLS.serverCredentials()))
	v1Only.RegisterService(&grpc.ServiceDesc{
		ServiceName: serviceName,
		HandlerType: (*any)(nil),
		Streams: []grpc.StreamDesc{{
			StreamName: publishStream.StreamName,
			Handler: func(_ any, stream grpc.ServerStream) error {
				authID, err := peerIdentityFromStream(stream.Context(), bTLS)
				if err != nil {
					return status.Error(codes.Unauthenticated, err.Error())
				}
				var bound string
				for {
					var msg []byte
					if err := stream.RecvMsg(&msg); err != nil {
						return nil
					}
					var env envelope
					if err := gob.NewDecoder(bytes.NewReader(msg)).Decode(&env); err != nil {
						continue
					}
					if err := bTLS.verifyEnvelope(authID, bound, env); err != nil {
						return status.Error(codes.PermissionDenied, err.Error())
					}
					if bound == "" {
						bound = env.Replica
					}
					if raw, ok := env.Values[testEndpointID]; ok {
						val, decErr := crossreplica.DecodeValue(raw, &attrconcurrency.InFlightLoad{})
						if decErr == nil {
							received.Store(val.(*attrconcurrency.InFlightLoad).Requests)
						}
					}
				}
			},
			ClientStreams: true,
		}},
	}, struct{}{})
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	go func() { _ = v1Only.Serve(ln) }()
	t.Cleanup(v1Only.Stop)

	a := newTLSReplicaWithProtocol(t, "epp-a", protocolVersionV2, &p2pTLSConfig{
		CertPath: aCert, KeyPath: aKey, CACertPath: caPath,
		MTLS: true, SPIFFETrustDomain: "cluster.local", Namespace: testNamespace,
	})
	a.peers.set(peerOf("epp-b", ln.Addr().String()))
	a.loads.set(testEndpointID, 13)
	publishUntil(t, func() bool {
		l := a.link("epp-b")
		return l != nil && l.protocol() == linkProtocolV1 && received.Load() == 13
	}, a)
}
