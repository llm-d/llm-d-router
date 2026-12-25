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
	"crypto/x509"
	"encoding/asn1"
	"errors"
	"fmt"
	"net/url"
	"strings"

	"github.com/google/uuid"
	apivalidation "k8s.io/apimachinery/pkg/api/validation"
)

type peerIdentityKind string

const (
	peerIdentitySPIFFE peerIdentityKind = "spiffe"
	peerIdentityDNS    peerIdentityKind = "dns"
)

type peerIdentity struct {
	Namespace string
	Pod       string
	Kind      peerIdentityKind
}

var oidExtensionSubjectAltName = asn1.ObjectIdentifier{2, 5, 29, 17}

func isASCII(s string) bool {
	for i := range len(s) {
		if s[i] >= 128 {
			return false
		}
	}
	return true
}

func isDNS1123Label(s string) bool {
	if len(s) == 0 || len(s) > 63 {
		return false
	}
	for i := range len(s) {
		c := s[i]
		isAlnum := (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')
		if i == 0 || i == len(s)-1 {
			if !isAlnum {
				return false
			}
			continue
		}
		if !isAlnum && c != '-' {
			return false
		}
	}
	return true
}

func normalizeDNSName(raw string) (string, error) {
	if raw == "" {
		return "", errors.New("empty DNS name")
	}
	if !isASCII(raw) {
		return "", fmt.Errorf("non-ASCII DNS name %q", raw)
	}
	if strings.Contains(raw, "*") {
		return "", fmt.Errorf("wildcard not allowed in DNS name %q", raw)
	}
	name := strings.ToLower(raw)
	if len(name) > 253 {
		return "", fmt.Errorf("length of DNS name %q exceeds 253 characters", raw)
	}
	if strings.HasPrefix(name, ".") || strings.HasSuffix(name, ".") {
		return "", fmt.Errorf("leading or trailing dot in DNS name %q", raw)
	}
	for label := range strings.SplitSeq(name, ".") {
		if !isDNS1123Label(label) {
			return "", fmt.Errorf("invalid label %q in DNS name %q", label, raw)
		}
	}
	return name, nil
}

func rawSANURIs(leaf *x509.Certificate) ([]string, bool, error) {
	var found bool
	var out []string
	for _, ext := range leaf.Extensions {
		if !ext.Id.Equal(oidExtensionSubjectAltName) {
			continue
		}
		found = true
		var seq asn1.RawValue
		rest, err := asn1.Unmarshal(ext.Value, &seq)
		if err != nil {
			return nil, true, fmt.Errorf("p2p-syncer: unmarshal SAN extension: %w", err)
		}
		if len(rest) != 0 || !seq.IsCompound || seq.Tag != asn1.TagSequence {
			return nil, true, errors.New("p2p-syncer: invalid SAN extension encoding")
		}
		data := seq.Bytes
		for len(data) > 0 {
			var elem asn1.RawValue
			data, err = asn1.Unmarshal(data, &elem)
			if err != nil {
				return nil, true, fmt.Errorf("p2p-syncer: unmarshal SAN entry: %w", err)
			}
			if elem.Class == asn1.ClassContextSpecific && elem.Tag == 6 {
				if elem.IsCompound {
					return nil, true, errors.New("p2p-syncer: constructed SAN URI entry is not allowed")
				}
				out = append(out, string(elem.Bytes))
			}
		}
	}
	return out, found, nil
}

func extractPeerIdentity(leaf *x509.Certificate, spiffeTrustDomain, clusterDomain string) (peerIdentity, error) {
	if leaf == nil {
		return peerIdentity{}, errors.New("p2p-syncer: missing peer certificate")
	}
	rawURIs, hasSAN, err := rawSANURIs(leaf)
	if err != nil {
		return peerIdentity{}, err
	}
	var rawSPIFFE []string
	if hasSAN {
		for _, raw := range rawURIs {
			if len(raw) >= 7 && strings.EqualFold(raw[:7], "spiffe:") {
				rawSPIFFE = append(rawSPIFFE, raw)
			}
		}
	}
	var spiffeURIs []*url.URL
	for _, u := range leaf.URIs {
		if u != nil && strings.EqualFold(u.Scheme, "spiffe") {
			spiffeURIs = append(spiffeURIs, u)
		}
	}
	if len(rawSPIFFE) > 0 || len(spiffeURIs) > 0 {
		return extractSPIFFEIdentity(rawSPIFFE, spiffeURIs, spiffeTrustDomain)
	}
	return extractDNSIdentity(leaf.DNSNames, clusterDomain)
}

func extractSPIFFEIdentity(rawSPIFFE []string, spiffeURIs []*url.URL, spiffeTrustDomain string) (peerIdentity, error) {
	if spiffeTrustDomain == "" {
		return peerIdentity{}, errors.New("p2p-syncer: spiffeTrustDomain is required for SPIFFE URI SAN certificates")
	}
	trustDomain, err := normalizeDNSName(spiffeTrustDomain)
	if err != nil {
		return peerIdentity{}, fmt.Errorf("p2p-syncer: invalid spiffeTrustDomain: %w", err)
	}

	var (
		hasIdentity bool
		identity    peerIdentity
	)
	record := func(id peerIdentity) error {
		if !hasIdentity {
			hasIdentity = true
			identity = id
			return nil
		}
		if identity != id {
			return fmt.Errorf("p2p-syncer: conflicting SPIFFE pod identities %s/%s and %s/%s",
				identity.Namespace, identity.Pod, id.Namespace, id.Pod)
		}
		return nil
	}

	if len(rawSPIFFE) > 0 {
		for _, raw := range rawSPIFFE {
			id, err := parseRawSPIFFEURI(raw, trustDomain)
			if err != nil {
				return peerIdentity{}, err
			}
			if err := record(id); err != nil {
				return peerIdentity{}, err
			}
		}
		return identity, nil
	}

	for _, u := range spiffeURIs {
		id, err := parseSPIFFEURL(u, trustDomain)
		if err != nil {
			return peerIdentity{}, err
		}
		if err := record(id); err != nil {
			return peerIdentity{}, err
		}
	}
	if !hasIdentity {
		return peerIdentity{}, errors.New("p2p-syncer: no SPIFFE pod identity found")
	}
	return identity, nil
}

func parseRawSPIFFEURI(raw, trustDomain string) (peerIdentity, error) {
	if !isASCII(raw) {
		return peerIdentity{}, fmt.Errorf("p2p-syncer: SPIFFE URI %q must be ASCII", raw)
	}
	if !strings.HasPrefix(raw, "spiffe://") {
		return peerIdentity{}, fmt.Errorf("p2p-syncer: SPIFFE URI %q must start with lowercase spiffe://", raw)
	}
	if strings.ContainsAny(raw, "%?#@") {
		return peerIdentity{}, fmt.Errorf("p2p-syncer: SPIFFE URI %q must not contain percent-encoding, userinfo, query, or fragment", raw)
	}
	rest := strings.TrimPrefix(raw, "spiffe://")
	host, pathRest, hasSlash := strings.Cut(rest, "/")
	if host == "" {
		return peerIdentity{}, fmt.Errorf("p2p-syncer: SPIFFE URI %q has empty trust domain", raw)
	}
	if strings.Contains(host, ":") {
		return peerIdentity{}, fmt.Errorf("p2p-syncer: SPIFFE URI %q must not contain a port", raw)
	}
	if !hasSlash {
		return peerIdentity{}, fmt.Errorf("p2p-syncer: SPIFFE URI %q must include a path", raw)
	}
	return validateSPIFFEComponents(raw, host, "/"+pathRest, trustDomain)
}

func parseSPIFFEURL(u *url.URL, trustDomain string) (peerIdentity, error) {
	raw := u.String()
	if !isASCII(raw) {
		return peerIdentity{}, fmt.Errorf("p2p-syncer: SPIFFE URI %q must be ASCII", raw)
	}
	if u.Scheme != "spiffe" {
		return peerIdentity{}, fmt.Errorf("p2p-syncer: SPIFFE URI %q must use lowercase spiffe scheme", raw)
	}
	if u.Opaque != "" {
		return peerIdentity{}, fmt.Errorf("p2p-syncer: SPIFFE URI %q must not be opaque", raw)
	}
	if u.User != nil {
		return peerIdentity{}, fmt.Errorf("p2p-syncer: SPIFFE URI %q must not contain userinfo", raw)
	}
	if u.Host == "" {
		return peerIdentity{}, fmt.Errorf("p2p-syncer: SPIFFE URI %q has empty trust domain", raw)
	}
	if u.Port() != "" || strings.HasSuffix(u.Host, ":") {
		return peerIdentity{}, fmt.Errorf("p2p-syncer: SPIFFE URI %q must not contain a port", raw)
	}
	if u.RawQuery != "" || u.ForceQuery {
		return peerIdentity{}, fmt.Errorf("p2p-syncer: SPIFFE URI %q must not contain a query", raw)
	}
	if u.Fragment != "" || u.RawFragment != "" || strings.Contains(raw, "#") {
		return peerIdentity{}, fmt.Errorf("p2p-syncer: SPIFFE URI %q must not contain a fragment", raw)
	}
	if u.RawPath != "" || strings.Contains(raw, "%") {
		return peerIdentity{}, fmt.Errorf("p2p-syncer: SPIFFE URI %q must not contain percent-encoding", raw)
	}
	if !strings.HasPrefix(raw, "spiffe://") {
		return peerIdentity{}, fmt.Errorf("p2p-syncer: SPIFFE URI %q must start with spiffe://", raw)
	}
	return validateSPIFFEComponents(raw, u.Host, u.Path, trustDomain)
}

func validateSPIFFEComponents(raw, host, path, trustDomain string) (peerIdentity, error) {
	normHost, err := normalizeDNSName(host)
	if err != nil {
		return peerIdentity{}, fmt.Errorf("p2p-syncer: invalid SPIFFE trust domain in %q: %w", raw, err)
	}
	if normHost != trustDomain {
		return peerIdentity{}, fmt.Errorf("p2p-syncer: SPIFFE trust domain %q does not match expected %q", normHost, trustDomain)
	}
	if !strings.HasPrefix(path, "/") || strings.HasSuffix(path, "/") {
		return peerIdentity{}, fmt.Errorf("p2p-syncer: invalid SPIFFE path in %q", raw)
	}
	parts := strings.Split(path[1:], "/")
	for _, seg := range parts {
		if seg == "" || seg == "." || seg == ".." {
			return peerIdentity{}, fmt.Errorf("p2p-syncer: invalid SPIFFE path segment in %q", raw)
		}
	}
	var ns, pod string
	switch {
	case len(parts) == 4 && parts[0] == "ns" && parts[2] == "pod":
		ns, pod = parts[1], parts[3]
	case len(parts) == 6 && parts[0] == "ns" && parts[2] == "sa" && parts[4] == "pod":
		if len(apivalidation.ValidateServiceAccountName(parts[3], false)) != 0 {
			return peerIdentity{}, fmt.Errorf("p2p-syncer: invalid service account label %q in SPIFFE URI %q", parts[3], raw)
		}
		ns, pod = parts[1], parts[5]
	case len(parts) == 4 && parts[0] == "ns" && parts[2] == "sa":
		return peerIdentity{}, fmt.Errorf("p2p-syncer: workload-only SPIFFE URI %q carries no pod identity", raw)
	default:
		return peerIdentity{}, fmt.Errorf("p2p-syncer: unsupported SPIFFE path in %q", raw)
	}
	if !isDNS1123Label(ns) || !isDNS1123Label(pod) {
		return peerIdentity{}, fmt.Errorf("p2p-syncer: invalid namespace or pod label in SPIFFE URI %q", raw)
	}
	return peerIdentity{Namespace: ns, Pod: pod, Kind: peerIdentitySPIFFE}, nil
}

func extractDNSIdentity(dnsNames []string, clusterDomain string) (peerIdentity, error) {
	domain, err := normalizeDNSName(clusterDomain)
	if err != nil {
		return peerIdentity{}, fmt.Errorf("p2p-syncer: invalid clusterDomain: %w", err)
	}
	suffix := "." + domain
	var (
		hasIdentity bool
		identity    peerIdentity
	)
	for _, raw := range dnsNames {
		if raw == "" || strings.Contains(raw, "*") || !isASCII(raw) {
			continue
		}
		name := strings.ToLower(raw)
		name = strings.TrimSuffix(name, ".")
		if name == "" || len(name) > 253 || strings.HasPrefix(name, ".") || strings.HasSuffix(name, ".") {
			continue
		}
		if !strings.HasSuffix(name, suffix) {
			continue
		}
		prefix := strings.TrimSuffix(name, suffix)
		labels := strings.Split(prefix, ".")
		var ns, pod string
		switch {
		case len(labels) == 3 && labels[2] == "pod":
			pod, ns = labels[0], labels[1]
		case len(labels) == 4 && labels[3] == "svc":
			if !isDNS1123Label(labels[1]) {
				continue
			}
			pod, ns = labels[0], labels[2]
		default:
			continue
		}
		if !isDNS1123Label(pod) || !isDNS1123Label(ns) {
			continue
		}
		candidate := peerIdentity{Namespace: ns, Pod: pod, Kind: peerIdentityDNS}
		if !hasIdentity {
			hasIdentity = true
			identity = candidate
			continue
		}
		if identity != candidate {
			return peerIdentity{}, fmt.Errorf("p2p-syncer: conflicting DNS pod identities %s/%s and %s/%s",
				identity.Namespace, identity.Pod, candidate.Namespace, candidate.Pod)
		}
	}
	if !hasIdentity {
		return peerIdentity{}, fmt.Errorf("p2p-syncer: no pod identity found in DNS SANs for cluster domain %q", domain)
	}
	return identity, nil
}

func parseReplicaPod(replica string) (string, error) {
	const maxReplicaLen = 63 + 1 + 36
	if replica == "" || len(replica) > maxReplicaLen {
		return "", fmt.Errorf("p2p-syncer: invalid replica ID %q", replica)
	}
	if len(replica) <= 37 || replica[len(replica)-37] != '-' {
		return "", fmt.Errorf("p2p-syncer: replica ID %q must be <pod>-<uuid>", replica)
	}
	uuidPart := replica[len(replica)-36:]
	parsed, err := uuid.Parse(uuidPart)
	if err != nil || parsed.String() != uuidPart {
		return "", fmt.Errorf("p2p-syncer: replica ID %q has invalid canonical UUID suffix", replica)
	}
	pod := replica[:len(replica)-37]
	if !isDNS1123Label(pod) {
		return "", fmt.Errorf("p2p-syncer: replica ID %q has invalid pod name %q", replica, pod)
	}
	return pod, nil
}

func verifyEnvelopeIdentity(auth peerIdentity, configuredNS, boundReplica string, env envelope) error {
	if boundReplica != "" && env.Replica == boundReplica && env.Pod == auth.Pod && (configuredNS == "" || auth.Namespace == configuredNS) {
		return nil
	}
	replicaPod, err := parseReplicaPod(env.Replica)
	if err != nil {
		return err
	}
	if env.Pod != replicaPod {
		return fmt.Errorf("p2p-syncer: envelope pod %q does not match replica pod %q", env.Pod, replicaPod)
	}
	if replicaPod != auth.Pod {
		return fmt.Errorf("p2p-syncer: envelope pod %q does not match authenticated peer pod %q", replicaPod, auth.Pod)
	}
	if configuredNS != "" && auth.Namespace != configuredNS {
		return fmt.Errorf("p2p-syncer: authenticated peer namespace %q does not match configured namespace %q", auth.Namespace, configuredNS)
	}
	if boundReplica != "" && env.Replica != boundReplica {
		return fmt.Errorf("p2p-syncer: stream replica ID changed from %q to %q", boundReplica, env.Replica)
	}
	return nil
}
