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

package request

import (
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"net/url"
	"os"
	"strconv"
	"strings"
	"time"
)

const (
	// DefaultTrustedCallerAuthMaxSkew is the default allowed clock skew between
	// the caller that signs x-llm-d-trusted-caller-auth and the EPP that
	// verifies it.
	DefaultTrustedCallerAuthMaxSkew = 60 * time.Second
	// MinTrustedCallerAuthMaxSkew is the smallest allowed clock skew, matching
	// the 1-second resolution of the signature timestamp.
	MinTrustedCallerAuthMaxSkew = time.Second
	// MinTrustedCallerAuthKeyLen is the minimum accepted secret key length in
	// bytes, matching the HMAC-SHA256 output size (RFC 7518 section 3.2).
	MinTrustedCallerAuthKeyLen = sha256.Size

	trustedCallerAuthVersionPrefix = "v1="
	trustedCallerAuthDomain        = "llm-d-trusted-caller-v1"

	// A proof with these covers routing headers without the body.
	headersOnlyAuthVersionPrefix = "h1="
	headersOnlyAuthDomain        = "llm-d-trusted-headers-v1"
)

var (
	// ErrTrustedCallerAuthMissing indicates the request carried no signature header.
	ErrTrustedCallerAuthMissing = errors.New("trusted caller auth header is missing")
	// ErrTrustedCallerAuthMalformed indicates the header value did not match the v1 format.
	ErrTrustedCallerAuthMalformed = errors.New("trusted caller auth header is malformed")
	// ErrTrustedCallerAuthExpired indicates the signature timestamp fell outside the allowed clock skew.
	ErrTrustedCallerAuthExpired = errors.New("trusted caller auth timestamp is outside allowed clock skew")
	// ErrTrustedCallerAuthInvalid indicates the signature did not match any configured key.
	ErrTrustedCallerAuthInvalid = errors.New("trusted caller auth signature is invalid")
)

// TrustedCallerAuth signs and verifies per-request HMAC-SHA256 headers for
// trusted internal callers such as the Coordinator. It is immutable after
// construction and safe for concurrent use.
type TrustedCallerAuth struct {
	keys    [][]byte
	maxSkew time.Duration
}

// ResolveTrustedCallerKeys loads one or more shared secret keys from either an
// environment variable or a file. Newline-separated non-empty lines become
// distinct keys so operators can rotate keys without downtime: the first key
// signs outbound requests and every key verifies inbound requests.
func ResolveTrustedCallerKeys(secretEnv, secretFile string) ([][]byte, error) {
	if secretEnv == "" && secretFile == "" {
		return nil, errors.New("trusted caller auth requires secretEnv or secretFile")
	}
	if secretEnv != "" && secretFile != "" {
		return nil, errors.New("trusted caller auth secretEnv and secretFile are mutually exclusive")
	}

	var raw string
	if secretEnv != "" {
		val, ok := os.LookupEnv(secretEnv)
		if !ok {
			return nil, fmt.Errorf("trusted caller auth secret environment variable %q is not set", secretEnv)
		}
		raw = val
	} else {
		data, err := os.ReadFile(secretFile) //#nosec G304 -- secret file path comes from operator config
		if err != nil {
			return nil, fmt.Errorf("read trusted caller auth secret file %q: %w", secretFile, err)
		}
		raw = string(data)
	}

	lines := strings.Split(raw, "\n")
	keys := make([][]byte, 0, len(lines))
	for _, line := range lines {
		trimmed := strings.TrimSpace(line)
		if trimmed != "" {
			keys = append(keys, []byte(trimmed))
		}
	}
	if len(keys) == 0 {
		return nil, errors.New("trusted caller auth secret is empty")
	}
	return keys, nil
}

// NewTrustedCallerAuth constructs a TrustedCallerAuth from explicit keys and a
// clock skew tolerance. A zero maxSkew selects DefaultTrustedCallerAuthMaxSkew.
func NewTrustedCallerAuth(keys [][]byte, maxSkew time.Duration) (*TrustedCallerAuth, error) {
	if len(keys) == 0 {
		return nil, errors.New("trusted caller auth requires at least one key")
	}
	copied := make([][]byte, len(keys))
	for i, k := range keys {
		if len(k) < MinTrustedCallerAuthKeyLen {
			return nil, fmt.Errorf("trusted caller auth key %d must be at least %d bytes, got %d", i, MinTrustedCallerAuthKeyLen, len(k))
		}
		copied[i] = append([]byte(nil), k...)
	}
	if maxSkew == 0 {
		maxSkew = DefaultTrustedCallerAuthMaxSkew
	}
	if maxSkew < MinTrustedCallerAuthMaxSkew {
		return nil, fmt.Errorf("trusted caller auth maxClockSkew must be at least %s, got %s", MinTrustedCallerAuthMaxSkew, maxSkew)
	}
	return &TrustedCallerAuth{
		keys:    copied,
		maxSkew: maxSkew,
	}, nil
}

// NewTrustedCallerAuthFromConfig loads keys from secretEnv or secretFile and
// constructs a TrustedCallerAuth.
func NewTrustedCallerAuthFromConfig(secretEnv, secretFile string, maxSkew time.Duration) (*TrustedCallerAuth, error) {
	keys, err := ResolveTrustedCallerKeys(secretEnv, secretFile)
	if err != nil {
		return nil, err
	}
	return NewTrustedCallerAuth(keys, maxSkew)
}

// MaxClockSkew returns the configured clock skew tolerance.
func (a *TrustedCallerAuth) MaxClockSkew() time.Duration {
	if a == nil {
		return 0
	}
	return a.maxSkew
}

// String formats metadata without exposing secret key material.
func (a *TrustedCallerAuth) String() string {
	if a == nil {
		return "<nil>"
	}
	return fmt.Sprintf("{keys: %d, maxClockSkew: %s}", len(a.keys), a.maxSkew)
}

// GoString formats metadata without exposing secret key material.
func (a *TrustedCallerAuth) GoString() string {
	return a.String()
}

// BodyDigest is the SHA-256 of a request body, computed on first use. The body
// proof and the routing proof of one request share it, so a large body is
// scanned once per hop. It is not safe for concurrent use.
type BodyDigest struct {
	segments [][]byte
	sum      [sha256.Size]byte
	done     bool
}

// NewBodyDigest returns the digest of the concatenation of bodySegments. Their
// bytes must not change while the digest is in use.
func NewBodyDigest(bodySegments ...[]byte) *BodyDigest {
	return &BodyDigest{segments: bodySegments}
}

func (d *BodyDigest) value() [sha256.Size]byte {
	if !d.done {
		d.sum, d.done = computeBodyDigest(d.segments...), true
	}
	return d.sum
}

// Sign computes the x-llm-d-trusted-caller-auth header value for eppProfile and
// the concatenation of bodySegments at the current wall-clock time.
func (a *TrustedCallerAuth) Sign(eppProfile string, bodySegments ...[]byte) string {
	return a.SignAt(eppProfile, time.Now(), bodySegments...)
}

// SignDigest is Sign for a body whose digest another proof shares.
func (a *TrustedCallerAuth) SignDigest(eppProfile string, body *BodyDigest) string {
	return a.signAt(eppProfile, time.Now(), "", body)
}

// SignAt computes the x-llm-d-trusted-caller-auth header value at timestamp now.
func (a *TrustedCallerAuth) SignAt(eppProfile string, now time.Time, bodySegments ...[]byte) string {
	return a.signAt(eppProfile, now, "", NewBodyDigest(bodySegments...))
}

// SignRoutingHeaders authenticates URL-encoded routing headers, the profile, and the wire body.
func (a *TrustedCallerAuth) SignRoutingHeaders(eppProfile, routingHeaders string, bodySegments ...[]byte) string {
	return a.SignRoutingHeadersDigest(eppProfile, routingHeaders, NewBodyDigest(bodySegments...))
}

// SignRoutingHeadersDigest is SignRoutingHeaders for a body whose digest another proof shares.
// With a nil body the proof covers the headers and the profile alone, for a
// call whose body the EPP does not see. Whoever reads such a proof can use its
// headers with another body until the timestamp expires.
func (a *TrustedCallerAuth) SignRoutingHeadersDigest(eppProfile, routingHeaders string, body *BodyDigest) string {
	return routingHeaders + ";" + a.signAt(eppProfile, time.Now(), routingHeaders, body)
}

// VerifyRoutingHeaders returns the authenticated routing headers for this request.
func (a *TrustedCallerAuth) VerifyRoutingHeaders(proof, eppProfile string, body []byte) (url.Values, error) {
	return a.VerifyRoutingHeadersDigest(proof, eppProfile, NewBodyDigest(body))
}

// VerifyRoutingHeadersDigest is VerifyRoutingHeaders for a body whose digest another proof shares.
// With a nil body only a proof of the headers alone passes. Such a proof also
// passes with a body, because a gateway can send the body of a call that was
// signed without it.
func (a *TrustedCallerAuth) VerifyRoutingHeadersDigest(proof, eppProfile string, body *BodyDigest) (url.Values, error) {
	headers, signature, ok := strings.Cut(proof, ";")
	if !ok || headers == "" {
		return nil, ErrTrustedCallerAuthMalformed
	}
	if err := a.verifyAt(signature, eppProfile, body, time.Now(), headers); err != nil {
		return nil, err
	}
	return url.ParseQuery(headers)
}

func (a *TrustedCallerAuth) signAt(eppProfile string, now time.Time, routingHeaders string, body *BodyDigest) string {
	ts := now.Unix()
	mac := computeTrustedCallerMAC(a.keys[0], ts, eppProfile, body, routingHeaders)
	prefix := trustedCallerAuthVersionPrefix
	if body == nil {
		prefix = headersOnlyAuthVersionPrefix
	}
	var out strings.Builder
	out.Grow(len(prefix) + 20 + 1 + hex.EncodedLen(len(mac)))
	out.WriteString(prefix)
	out.WriteString(strconv.FormatInt(ts, 10))
	out.WriteByte('.')
	out.WriteString(hex.EncodeToString(mac))
	return out.String()
}

// Verify validates headerValue against eppProfile and body at the current time.
func (a *TrustedCallerAuth) Verify(headerValue, eppProfile string, body []byte) error {
	return a.VerifyAt(headerValue, eppProfile, body, time.Now())
}

// VerifyDigest is Verify for a body whose digest another proof shares.
func (a *TrustedCallerAuth) VerifyDigest(headerValue, eppProfile string, body *BodyDigest) error {
	return a.verifyAt(headerValue, eppProfile, body, time.Now(), "")
}

// VerifyAt validates headerValue against eppProfile and body at timestamp now.
func (a *TrustedCallerAuth) VerifyAt(headerValue, eppProfile string, body []byte, now time.Time) error {
	return a.verifyAt(headerValue, eppProfile, NewBodyDigest(body), now, "")
}

func (a *TrustedCallerAuth) verifyAt(headerValue, eppProfile string, body *BodyDigest, now time.Time, routingHeaders string) error {
	trimmed := strings.TrimSpace(headerValue)
	if trimmed == "" {
		return ErrTrustedCallerAuthMissing
	}
	rest, ok := strings.CutPrefix(trimmed, trustedCallerAuthVersionPrefix)
	if !ok && routingHeaders != "" {
		if rest, ok = strings.CutPrefix(trimmed, headersOnlyAuthVersionPrefix); ok {
			body = nil
		}
	} else if ok && body == nil {
		return ErrTrustedCallerAuthInvalid
	}
	if !ok {
		return ErrTrustedCallerAuthMalformed
	}
	tsStr, macHex, ok := strings.Cut(rest, ".")
	if !ok || tsStr == "" || len(macHex) != hex.EncodedLen(sha256.Size) {
		return ErrTrustedCallerAuthMalformed
	}
	ts, err := strconv.ParseInt(tsStr, 10, 64)
	if err != nil || strconv.FormatInt(ts, 10) != tsStr {
		return ErrTrustedCallerAuthMalformed
	}
	gotMAC, err := hex.DecodeString(macHex)
	if err != nil || len(gotMAC) != sha256.Size {
		return ErrTrustedCallerAuthMalformed
	}

	// Truncate now to whole seconds to match the header's 1-second timestamp
	// resolution, and use Time.Before/After to avoid int64 duration overflow on
	// extreme attacker-supplied timestamps.
	nowSec := time.Unix(now.Unix(), 0)
	tsTime := time.Unix(ts, 0)
	if tsTime.Before(nowSec.Add(-a.maxSkew)) || tsTime.After(nowSec.Add(a.maxSkew)) {
		return ErrTrustedCallerAuthExpired
	}

	for _, key := range a.keys {
		expected := computeTrustedCallerMAC(key, ts, eppProfile, body, routingHeaders)
		if hmac.Equal(gotMAC, expected) {
			return nil
		}
	}
	return ErrTrustedCallerAuthInvalid
}

func computeBodyDigest(bodySegments ...[]byte) [sha256.Size]byte {
	if len(bodySegments) == 1 {
		return sha256.Sum256(bodySegments[0])
	}
	h := sha256.New()
	for _, seg := range bodySegments {
		if len(seg) > 0 {
			h.Write(seg)
		}
	}
	var sum [sha256.Size]byte
	h.Sum(sum[:0])
	return sum
}

func computeTrustedCallerMAC(key []byte, ts int64, eppProfile string, body *BodyDigest, routingHeaders string) []byte {
	mac := hmac.New(sha256.New, key)
	// Match header-profile-handler: trim whitespace, keep profile case.
	normalizedProfile := strings.TrimSpace(eppProfile)
	var buf [64]byte
	var zero = [1]byte{0}

	domain := trustedCallerAuthDomain
	if body == nil {
		domain = headersOnlyAuthDomain
	}
	mac.Write([]byte(domain))
	mac.Write(zero[:])
	mac.Write(strconv.AppendInt(buf[:0], ts, 10))
	mac.Write(zero[:])
	mac.Write(strconv.AppendInt(buf[:0], int64(len(normalizedProfile)), 10))
	mac.Write([]byte{':'})
	mac.Write([]byte(normalizedProfile))
	mac.Write(zero[:])
	if body != nil {
		bodyDigest := body.value()
		mac.Write(bodyDigest[:])
	}
	if routingHeaders != "" {
		// The fixed-length body digest keeps the routing MAC input distinct from a body-only MAC.
		mac.Write([]byte(routingHeaders))
	}
	return mac.Sum(nil)
}
