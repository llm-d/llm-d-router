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
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/asn1"
	"math/big"
	"net"
	"net/url"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/uuid"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

var (
	testIdentityKeyOnce sync.Once
	testIdentityKey     *ecdsa.PrivateKey
)

func identityTestKey(t *testing.T) *ecdsa.PrivateKey {
	t.Helper()
	testIdentityKeyOnce.Do(func() {
		key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
		if err != nil {
			panic(err)
		}
		testIdentityKey = key
	})
	return testIdentityKey
}

func certWithRawURIs(t *testing.T, rawURIs []string, dnsNames []string, ips []net.IP) *x509.Certificate {
	t.Helper()
	entries := make([]asn1.RawValue, 0, len(rawURIs)+len(dnsNames)+len(ips))
	for _, raw := range rawURIs {
		entries = append(entries, asn1.RawValue{
			Class: asn1.ClassContextSpecific,
			Tag:   6,
			Bytes: []byte(raw),
		})
	}
	for _, dns := range dnsNames {
		entries = append(entries, asn1.RawValue{
			Class: asn1.ClassContextSpecific,
			Tag:   2,
			Bytes: []byte(dns),
		})
	}
	for _, ip := range ips {
		ip4 := ip.To4()
		if ip4 != nil {
			ip = ip4
		}
		entries = append(entries, asn1.RawValue{
			Class: asn1.ClassContextSpecific,
			Tag:   7,
			Bytes: ip,
		})
	}
	sanBytes, err := asn1.Marshal(entries)
	require.NoError(t, err)
	key := identityTestKey(t)
	now := time.Now().Add(-time.Minute)
	tmpl := &x509.Certificate{
		SerialNumber: big.NewInt(1),
		Subject:      pkix.Name{CommonName: "test"},
		NotBefore:    now,
		NotAfter:     now.Add(time.Hour),
		KeyUsage:     x509.KeyUsageDigitalSignature,
		ExtraExtensions: []pkix.Extension{{
			Id:    oidExtensionSubjectAltName,
			Value: sanBytes,
		}},
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
	require.NoError(t, err)
	leaf, err := x509.ParseCertificate(der)
	require.NoError(t, err)
	return leaf
}

func TestExtractPeerIdentitySuccess(t *testing.T) {
	tests := []struct {
		name              string
		rawURIs           []string
		dnsNames          []string
		ips               []net.IP
		spiffeTrustDomain string
		clusterDomain     string
		want              peerIdentity
	}{
		{
			name:              "spiffe_ns_pod",
			rawURIs:           []string{"spiffe://cluster.local/ns/router/pod/epp-0"},
			spiffeTrustDomain: "cluster.local",
			clusterDomain:     "cluster.local",
			want:              peerIdentity{Namespace: "router", Pod: "epp-0", Kind: peerIdentitySPIFFE},
		},
		{
			name:              "spiffe_ns_sa_pod",
			rawURIs:           []string{"spiffe://cluster.local/ns/router/sa/epp-sa/pod/epp-prod-1"},
			spiffeTrustDomain: "cluster.local",
			clusterDomain:     "cluster.local",
			want:              peerIdentity{Namespace: "router", Pod: "epp-prod-1", Kind: peerIdentitySPIFFE},
		},
		{
			name:              "spiffe_ns_dotted_sa_pod",
			rawURIs:           []string{"spiffe://cluster.local/ns/router/sa/epp.prod/pod/epp-a"},
			spiffeTrustDomain: "cluster.local",
			clusterDomain:     "cluster.local",
			want:              peerIdentity{Namespace: "router", Pod: "epp-a", Kind: peerIdentitySPIFFE},
		},
		{
			name:              "spiffe_preferred_over_conflicting_dns_and_ip",
			rawURIs:           []string{"spiffe://mesh.example/ns/router/pod/epp-a"},
			dnsNames:          []string{"epp-b.other.pod.cluster.local"},
			ips:               []net.IP{net.ParseIP("10.0.0.1")},
			spiffeTrustDomain: "MESH.EXAMPLE",
			clusterDomain:     "cluster.local",
			want:              peerIdentity{Namespace: "router", Pod: "epp-a", Kind: peerIdentitySPIFFE},
		},
		{
			name:              "spiffe_duplicate_identical_sans_ok",
			rawURIs:           []string{"spiffe://cluster.local/ns/router/pod/epp-0", "spiffe://CLUSTER.LOCAL/ns/router/sa/epp/pod/epp-0"},
			spiffeTrustDomain: "cluster.local",
			clusterDomain:     "cluster.local",
			want:              peerIdentity{Namespace: "router", Pod: "epp-0", Kind: peerIdentitySPIFFE},
		},
		{
			name:          "dns_pod_fallback",
			dnsNames:      []string{"epp-0.router.pod.cluster.local"},
			clusterDomain: "cluster.local",
			want:          peerIdentity{Namespace: "router", Pod: "epp-0", Kind: peerIdentityDNS},
		},
		{
			name:          "dns_headless_svc_fallback",
			dnsNames:      []string{"epp-0.epp-headless.router.svc.cluster.local"},
			clusterDomain: "cluster.local",
			want:          peerIdentity{Namespace: "router", Pod: "epp-0", Kind: peerIdentityDNS},
		},
		{
			name:          "dns_uppercase_and_single_trailing_dot",
			dnsNames:      []string{"EPP-0.ROUTER.POD.CLUSTER.LOCAL."},
			clusterDomain: "cluster.local",
			want:          peerIdentity{Namespace: "router", Pod: "epp-0", Kind: peerIdentityDNS},
		},
		{
			name:          "dns_custom_cluster_domain",
			dnsNames:      []string{"epp-0.router.pod.custom.local"},
			clusterDomain: "CUSTOM.LOCAL",
			want:          peerIdentity{Namespace: "router", Pod: "epp-0", Kind: peerIdentityDNS},
		},
		{
			name:          "dns_ignores_shared_svc_and_short_name_and_ip",
			dnsNames:      []string{"epp.router.svc.cluster.local", "epp", "epp-0.router.pod.cluster.local"},
			ips:           []net.IP{net.ParseIP("10.0.0.2")},
			clusterDomain: "cluster.local",
			want:          peerIdentity{Namespace: "router", Pod: "epp-0", Kind: peerIdentityDNS},
		},
		{
			name:          "dns_duplicate_identical_pod_and_svc_ok",
			dnsNames:      []string{"epp-0.router.pod.cluster.local", "epp-0.epp-headless.router.svc.cluster.local"},
			clusterDomain: "cluster.local",
			want:          peerIdentity{Namespace: "router", Pod: "epp-0", Kind: peerIdentityDNS},
		},
		{
			name:          "dns_wildcard_skipped_alongside_valid_pod_dns",
			dnsNames:      []string{"*.router.pod.cluster.local", "epp-0.router.pod.cluster.local"},
			clusterDomain: "cluster.local",
			want:          peerIdentity{Namespace: "router", Pod: "epp-0", Kind: peerIdentityDNS},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			leaf := certWithRawURIs(t, tt.rawURIs, tt.dnsNames, tt.ips)
			got, err := extractPeerIdentity(leaf, tt.spiffeTrustDomain, tt.clusterDomain)
			require.NoError(t, err)
			assert.Equal(t, tt.want, got)
		})
	}
}

func TestExtractPeerIdentityRejected(t *testing.T) {
	tests := []struct {
		name              string
		rawURIs           []string
		dnsNames          []string
		ips               []net.IP
		spiffeTrustDomain string
		clusterDomain     string
	}{
		{
			name:              "spiffe_missing_trust_domain_no_dns_downgrade",
			rawURIs:           []string{"spiffe://cluster.local/ns/router/pod/epp-0"},
			dnsNames:          []string{"epp-0.router.pod.cluster.local"},
			spiffeTrustDomain: "",
			clusterDomain:     "cluster.local",
		},
		{
			name:              "spiffe_wrong_trust_domain_no_dns_downgrade",
			rawURIs:           []string{"spiffe://other.local/ns/router/pod/epp-0"},
			dnsNames:          []string{"epp-0.router.pod.cluster.local"},
			spiffeTrustDomain: "cluster.local",
			clusterDomain:     "cluster.local",
		},
		{
			name:              "spiffe_trust_domain_subdomain_suffix_rejected",
			rawURIs:           []string{"spiffe://sub.cluster.local/ns/router/pod/epp-0"},
			spiffeTrustDomain: "cluster.local",
			clusterDomain:     "cluster.local",
		},
		{
			name:              "spiffe_trust_domain_string_suffix_rejected",
			rawURIs:           []string{"spiffe://evilcluster.local/ns/router/pod/epp-0"},
			spiffeTrustDomain: "cluster.local",
			clusterDomain:     "cluster.local",
		},
		{
			name:              "spiffe_trust_domain_wildcard_rejected",
			rawURIs:           []string{"spiffe://*.cluster.local/ns/router/pod/epp-0"},
			spiffeTrustDomain: "cluster.local",
			clusterDomain:     "cluster.local",
		},
		{
			name:              "spiffe_uppercase_scheme_no_dns_downgrade",
			rawURIs:           []string{"SPIFFE://cluster.local/ns/router/pod/epp-0"},
			dnsNames:          []string{"epp-0.router.pod.cluster.local"},
			spiffeTrustDomain: "cluster.local",
			clusterDomain:     "cluster.local",
		},
		{
			name:              "spiffe_opaque_no_dns_downgrade",
			rawURIs:           []string{"spiffe:ns/router/pod/epp-0"},
			dnsNames:          []string{"epp-0.router.pod.cluster.local"},
			spiffeTrustDomain: "cluster.local",
			clusterDomain:     "cluster.local",
		},
		{
			name:              "spiffe_percent_encoded_rejected",
			rawURIs:           []string{"spiffe://cluster.local/ns/router/pod/%65pp-0"},
			spiffeTrustDomain: "cluster.local",
			clusterDomain:     "cluster.local",
		},
		{
			name:              "spiffe_userinfo_rejected",
			rawURIs:           []string{"spiffe://user@cluster.local/ns/router/pod/epp-0"},
			spiffeTrustDomain: "cluster.local",
			clusterDomain:     "cluster.local",
		},
		{
			name:              "spiffe_port_rejected",
			rawURIs:           []string{"spiffe://cluster.local:443/ns/router/pod/epp-0"},
			spiffeTrustDomain: "cluster.local",
			clusterDomain:     "cluster.local",
		},
		{
			name:              "spiffe_empty_port_rejected",
			rawURIs:           []string{"spiffe://cluster.local:/ns/router/pod/epp-0"},
			spiffeTrustDomain: "cluster.local",
			clusterDomain:     "cluster.local",
		},
		{
			name:              "spiffe_query_rejected",
			rawURIs:           []string{"spiffe://cluster.local/ns/router/pod/epp-0?a=1"},
			spiffeTrustDomain: "cluster.local",
			clusterDomain:     "cluster.local",
		},
		{
			name:              "spiffe_bare_query_rejected",
			rawURIs:           []string{"spiffe://cluster.local/ns/router/pod/epp-0?"},
			spiffeTrustDomain: "cluster.local",
			clusterDomain:     "cluster.local",
		},
		{
			name:              "spiffe_fragment_rejected",
			rawURIs:           []string{"spiffe://cluster.local/ns/router/pod/epp-0#frag"},
			spiffeTrustDomain: "cluster.local",
			clusterDomain:     "cluster.local",
		},
		{
			name:              "spiffe_bare_fragment_rejected",
			rawURIs:           []string{"spiffe://cluster.local/ns/router/pod/epp-0#"},
			spiffeTrustDomain: "cluster.local",
			clusterDomain:     "cluster.local",
		},
		{
			name:              "spiffe_trailing_slash_rejected",
			rawURIs:           []string{"spiffe://cluster.local/ns/router/pod/epp-0/"},
			spiffeTrustDomain: "cluster.local",
			clusterDomain:     "cluster.local",
		},
		{
			name:              "spiffe_double_slash_rejected",
			rawURIs:           []string{"spiffe://cluster.local/ns/router//pod/epp-0"},
			spiffeTrustDomain: "cluster.local",
			clusterDomain:     "cluster.local",
		},
		{
			name:              "spiffe_dot_segment_rejected",
			rawURIs:           []string{"spiffe://cluster.local/ns/router/./pod/epp-0"},
			spiffeTrustDomain: "cluster.local",
			clusterDomain:     "cluster.local",
		},
		{
			name:              "spiffe_dotdot_segment_rejected",
			rawURIs:           []string{"spiffe://cluster.local/ns/router/../pod/epp-0"},
			spiffeTrustDomain: "cluster.local",
			clusterDomain:     "cluster.local",
		},
		{
			name:              "spiffe_workload_only_no_dns_downgrade",
			rawURIs:           []string{"spiffe://cluster.local/ns/router/sa/epp"},
			dnsNames:          []string{"epp-0.router.pod.cluster.local"},
			spiffeTrustDomain: "cluster.local",
			clusterDomain:     "cluster.local",
		},
		{
			name:              "spiffe_conflicting_identities",
			rawURIs:           []string{"spiffe://cluster.local/ns/router/pod/epp-0", "spiffe://cluster.local/ns/router/pod/epp-1"},
			spiffeTrustDomain: "cluster.local",
			clusterDomain:     "cluster.local",
		},
		{
			name:              "spiffe_invalid_sa_label",
			rawURIs:           []string{"spiffe://cluster.local/ns/router/sa/bad_sa/pod/epp-0"},
			spiffeTrustDomain: "cluster.local",
			clusterDomain:     "cluster.local",
		},
		{
			name:              "spiffe_invalid_sa_double_dot",
			rawURIs:           []string{"spiffe://cluster.local/ns/router/sa/epp..prod/pod/epp-0"},
			spiffeTrustDomain: "cluster.local",
			clusterDomain:     "cluster.local",
		},
		{
			name:              "spiffe_uppercase_pod_label",
			rawURIs:           []string{"spiffe://cluster.local/ns/router/pod/EPP-0"},
			spiffeTrustDomain: "cluster.local",
			clusterDomain:     "cluster.local",
		},
		{
			name:          "dns_shared_service_only",
			dnsNames:      []string{"epp.router.svc.cluster.local"},
			clusterDomain: "cluster.local",
		},
		{
			name:          "dns_wildcard_pod_only",
			dnsNames:      []string{"*.router.pod.cluster.local"},
			clusterDomain: "cluster.local",
		},
		{
			name:          "dns_wildcard_svc_only",
			dnsNames:      []string{"*.svc.router.svc.cluster.local"},
			clusterDomain: "cluster.local",
		},
		{
			name:          "dns_double_trailing_dot",
			dnsNames:      []string{"epp-0.router.pod.cluster.local.."},
			clusterDomain: "cluster.local",
		},
		{
			name:          "dns_wrong_cluster_domain",
			dnsNames:      []string{"epp-0.router.pod.other.local"},
			clusterDomain: "cluster.local",
		},
		{
			name:          "dns_conflicting_pods",
			dnsNames:      []string{"epp-0.router.pod.cluster.local", "epp-1.router.pod.cluster.local"},
			clusterDomain: "cluster.local",
		},
		{
			name:          "dns_conflicting_namespaces",
			dnsNames:      []string{"epp-0.ns-a.pod.cluster.local", "epp-0.ns-b.pod.cluster.local"},
			clusterDomain: "cluster.local",
		},
		{
			name:          "ip_san_only",
			ips:           []net.IP{net.ParseIP("127.0.0.1"), net.ParseIP("10.0.0.1")},
			clusterDomain: "cluster.local",
		},
		{
			name:          "empty_sans",
			clusterDomain: "cluster.local",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			leaf := certWithRawURIs(t, tt.rawURIs, tt.dnsNames, tt.ips)
			_, err := extractPeerIdentity(leaf, tt.spiffeTrustDomain, tt.clusterDomain)
			require.Error(t, err)
		})
	}
}

func TestExtractPeerIdentityDirectURLValidation(t *testing.T) {
	leaf := &x509.Certificate{
		URIs: []*url.URL{{
			Scheme: "SPIFFE",
			Host:   "cluster.local",
			Path:   "/ns/router/pod/epp-0",
		}},
		DNSNames: []string{"epp-0.router.pod.cluster.local"},
	}
	_, err := extractPeerIdentity(leaf, "cluster.local", "cluster.local")
	require.Error(t, err)

	trailingDotLeaf := &x509.Certificate{
		URIs: []*url.URL{{
			Scheme: "spiffe",
			Host:   "cluster.local.",
			Path:   "/ns/router/pod/epp-0",
		}},
		DNSNames: []string{"epp-0.router.pod.cluster.local"},
	}
	_, err = extractPeerIdentity(trailingDotLeaf, "cluster.local", "cluster.local")
	require.Error(t, err)

	constructedEntry, err := asn1.Marshal(asn1.RawValue{
		Class:      asn1.ClassContextSpecific,
		Tag:        6,
		IsCompound: true,
		Bytes:      []byte("spiffe://cluster.local/ns/router/pod/epp-0"),
	})
	require.NoError(t, err)
	constructedSAN, err := asn1.Marshal([]asn1.RawValue{{FullBytes: constructedEntry}})
	require.NoError(t, err)
	constructedLeaf := &x509.Certificate{
		DNSNames: []string{"epp-0.router.pod.cluster.local"},
		Extensions: []pkix.Extension{{
			Id:    oidExtensionSubjectAltName,
			Value: constructedSAN,
		}},
	}
	_, err = extractPeerIdentity(constructedLeaf, "cluster.local", "cluster.local")
	require.Error(t, err)

	nilLeafErr := func() error {
		_, err := extractPeerIdentity(nil, "cluster.local", "cluster.local")
		return err
	}()
	require.Error(t, nilLeafErr)
}

func TestParseReplicaPod(t *testing.T) {
	const validUUID = "550e8400-e29b-41d4-a716-446655440000"
	tests := []struct {
		name    string
		replica string
		wantPod string
		wantErr bool
	}{
		{name: "hyphenated_pod_1", replica: "epp-prod-1-" + validUUID, wantPod: "epp-prod-1"},
		{name: "hyphenated_pod_10", replica: "epp-prod-10-" + validUUID, wantPod: "epp-prod-10"},
		{name: "max_length_pod", replica: strings.Repeat("a", 63) + "-" + validUUID, wantPod: strings.Repeat("a", 63)},
		{name: "empty", replica: "", wantErr: true},
		{name: "oversized_pod", replica: strings.Repeat("a", 64) + "-" + validUUID, wantErr: true},
		{name: "missing_hyphen", replica: "eppprod1" + validUUID, wantErr: true},
		{name: "missing_pod", replica: "-" + validUUID, wantErr: true},
		{name: "uppercase_uuid", replica: "epp-prod-1-" + strings.ToUpper(validUUID), wantErr: true},
		{name: "malformed_uuid", replica: "epp-prod-1-not-a-valid-uuid-at-all-0000", wantErr: true},
		{name: "uppercase_pod", replica: "EPP-1-" + validUUID, wantErr: true},
		{name: "underscore_pod", replica: "epp_1-" + validUUID, wantErr: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parseReplicaPod(tt.replica)
			if tt.wantErr {
				require.Error(t, err)
				return
			}
			require.NoError(t, err)
			assert.Equal(t, tt.wantPod, got)
		})
	}
}

func TestVerifyEnvelopeIdentity(t *testing.T) {
	auth := peerIdentity{Namespace: "router", Pod: "epp-prod-1", Kind: peerIdentitySPIFFE}
	id1 := "epp-prod-1-" + uuid.NewString()
	id2 := "epp-prod-1-" + uuid.NewString()
	sibling := "epp-prod-10-" + uuid.NewString()

	require.NoError(t, verifyEnvelopeIdentity(auth, "router", "", envelope{Replica: id1, Pod: "epp-prod-1"}))
	require.NoError(t, verifyEnvelopeIdentity(auth, "router", id1, envelope{Replica: id1, Pod: "epp-prod-1"}))
	require.Error(t, verifyEnvelopeIdentity(auth, "router", id1, envelope{Replica: id2, Pod: "epp-prod-1"}))
	require.Error(t, verifyEnvelopeIdentity(auth, "router", "", envelope{Replica: id1, Pod: "epp-prod-10"}))
	require.Error(t, verifyEnvelopeIdentity(auth, "router", "", envelope{Replica: sibling, Pod: "epp-prod-10"}))
	require.Error(t, verifyEnvelopeIdentity(auth, "other", "", envelope{Replica: id1, Pod: "epp-prod-1"}))
	require.Error(t, verifyEnvelopeIdentity(auth, "router", "", envelope{Replica: "bad", Pod: "epp-prod-1"}))
}

func BenchmarkVerifyEnvelopeIdentityFastPath(b *testing.B) {
	auth := peerIdentity{Namespace: "router", Pod: "epp-prod-1", Kind: peerIdentitySPIFFE}
	replicaID := "epp-prod-1-" + uuid.NewString()
	env := envelope{Replica: replicaID, Pod: "epp-prod-1"}
	b.ReportAllocs()
	for b.Loop() {
		if err := verifyEnvelopeIdentity(auth, "router", replicaID, env); err != nil {
			b.Fatal(err)
		}
	}
}
