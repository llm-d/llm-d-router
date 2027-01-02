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
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

const (
	testCallerAuthKey1 = "test-shared-secret-key-000000001"
	testCallerAuthKey2 = "test-shared-secret-key-000000002"
)

func TestTrustedCallerAuth_SignAndVerifyRoutingHeaders(t *testing.T) {
	t.Parallel()
	const profile = "decode"
	const headers = "x-rollout-revision=ready-revision"
	body := []byte("request body")
	auth, err := NewTrustedCallerAuth([][]byte{[]byte(testCallerAuthKey1)}, 0)
	require.NoError(t, err)

	proof := auth.SignRoutingHeaders(profile, headers, body[:7], body[7:])

	verified, err := auth.VerifyRoutingHeaders(proof, profile, body)
	require.NoError(t, err)
	require.Equal(t, "ready-revision", verified.Get("x-rollout-revision"))
	// A routing proof signature must not verify as a body-fields signature.
	_, signature, _ := strings.Cut(proof, ";")
	require.ErrorIs(t, auth.Verify(signature, profile, body), ErrTrustedCallerAuthInvalid)
}

// A proof of the headers alone passes with and without a body, and a proof over
// a body passes only with that body.
func TestTrustedCallerAuth_RoutingHeadersWithoutBody(t *testing.T) {
	t.Parallel()
	const profile = "encode"
	const headers = "x-llm-d-mm-hashes=image%3A9f2c"
	auth, err := NewTrustedCallerAuth([][]byte{[]byte(testCallerAuthKey1)}, 0)
	require.NoError(t, err)

	headersOnly := auth.SignRoutingHeadersDigest(profile, headers, nil)
	for _, body := range []*BodyDigest{nil, NewBodyDigest([]byte("any body"))} {
		verified, err := auth.VerifyRoutingHeadersDigest(headersOnly, profile, body)
		require.NoError(t, err)
		require.Equal(t, "image:9f2c", verified.Get(MMHashesHeaderKey))
	}
	_, signature, _ := strings.Cut(headersOnly, ";")
	for _, tampered := range []string{"x-llm-d-mm-hashes=image%3A0000;" + signature, headers + ";" + strings.Replace(signature, "h1=", "v1=", 1)} {
		_, err = auth.VerifyRoutingHeadersDigest(tampered, profile, nil)
		require.ErrorIs(t, err, ErrTrustedCallerAuthInvalid)
	}
	_, err = auth.VerifyRoutingHeadersDigest(headersOnly, "decode", nil)
	require.ErrorIs(t, err, ErrTrustedCallerAuthInvalid)
	// It is no proof for the fields of a body.
	require.ErrorIs(t, auth.Verify(signature, profile, nil), ErrTrustedCallerAuthMalformed)

	withBody := auth.SignRoutingHeaders(profile, headers, []byte("body"))
	_, err = auth.VerifyRoutingHeadersDigest(withBody, profile, nil)
	require.ErrorIs(t, err, ErrTrustedCallerAuthInvalid)
}

// One digest gives the same two proofs as hashing the body for each, and each
// proof is still checked on its own.
func TestTrustedCallerAuth_ProofsShareBodyDigest(t *testing.T) {
	t.Parallel()
	const profile = "prefill"
	const headers = "x-rollout-revision=ready-revision"
	body := []byte("request body")
	auth, err := NewTrustedCallerAuth([][]byte{[]byte(testCallerAuthKey1)}, 0)
	require.NoError(t, err)

	signed := bytes.Clone(body)
	digest := NewBodyDigest(signed[:7], signed[7:])
	bodyProof := auth.SignDigest(profile, digest)
	clear(signed) // the second proof must not read the body again
	routingProof := auth.SignRoutingHeadersDigest(profile, headers, digest)
	require.NoError(t, auth.Verify(bodyProof, profile, body))
	_, err = auth.VerifyRoutingHeaders(routingProof, profile, body)
	require.NoError(t, err)

	received := NewBodyDigest(body)
	require.NoError(t, auth.VerifyDigest(bodyProof, profile, received))
	verified, err := auth.VerifyRoutingHeadersDigest(routingProof, profile, received)
	require.NoError(t, err)
	require.Equal(t, "ready-revision", verified.Get("x-rollout-revision"))
	_, routingSignature, _ := strings.Cut(routingProof, ";")
	require.ErrorIs(t, auth.VerifyDigest(routingSignature, profile, received), ErrTrustedCallerAuthInvalid)
	_, err = auth.VerifyRoutingHeadersDigest(headers+";"+bodyProof, profile, received)
	require.ErrorIs(t, err, ErrTrustedCallerAuthInvalid)
}

func TestTrustedCallerAuth_VerifyRoutingHeadersErrors(t *testing.T) {
	t.Parallel()
	const profile = "decode"
	body := []byte("request body")
	auth, err := NewTrustedCallerAuth([][]byte{[]byte(testCallerAuthKey1)}, 0)
	require.NoError(t, err)
	proof := auth.SignRoutingHeaders(profile, "x-rollout-revision=ready-revision", body)
	_, signature, _ := strings.Cut(proof, ";")

	tests := []struct {
		name    string
		proof   string
		profile string
		body    []byte
		wantErr error
	}{
		{name: "empty_proof", proof: "", profile: profile, body: body, wantErr: ErrTrustedCallerAuthMalformed},
		{name: "missing_separator", proof: "x-rollout-revision=ready-revision" + signature, profile: profile, body: body, wantErr: ErrTrustedCallerAuthMalformed},
		{name: "empty_header_list", proof: ";" + signature, profile: profile, body: body, wantErr: ErrTrustedCallerAuthMalformed},
		{name: "header_name", proof: "x-other-revision=ready-revision;" + signature, profile: profile, body: body, wantErr: ErrTrustedCallerAuthInvalid},
		{name: "header_value", proof: "x-rollout-revision=other-revision;" + signature, profile: profile, body: body, wantErr: ErrTrustedCallerAuthInvalid},
		{name: "profile", proof: proof, profile: "prefill", body: body, wantErr: ErrTrustedCallerAuthInvalid},
		{name: "body", proof: proof, profile: profile, body: []byte("different body"), wantErr: ErrTrustedCallerAuthInvalid},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			_, err := auth.VerifyRoutingHeaders(tt.proof, tt.profile, tt.body)
			require.ErrorIs(t, err, tt.wantErr)
		})
	}
}

func TestTrustedCallerAuth_SignAndVerify(t *testing.T) {
	t.Parallel()

	now := time.Unix(1764878400, 900_000_000)
	body := []byte(`{"model":"llama","kv_transfer_params":{"do_remote_prefill":true}}`)
	auth, err := NewTrustedCallerAuth([][]byte{[]byte(testCallerAuthKey1)}, 60*time.Second)
	require.NoError(t, err)

	tests := []struct {
		name         string
		signProfile  string
		signSegments [][]byte
		verProfile   string
		verBody      []byte
		verTime      time.Time
	}{
		{
			name:         "single_segment_exact_match",
			signProfile:  "decode",
			signSegments: [][]byte{body},
			verProfile:   "decode",
			verBody:      body,
			verTime:      now,
		},
		{
			name:         "segmented_body_matches_contiguous_bytes",
			signProfile:  "prefill",
			signSegments: [][]byte{body[:10], nil, body[10:30], {}, body[30:]},
			verProfile:   "prefill",
			verBody:      body,
			verTime:      now,
		},
		{
			name:         "profile_whitespace_normalized",
			signProfile:  " decode ",
			signSegments: [][]byte{body},
			verProfile:   "decode",
			verBody:      body,
			verTime:      now,
		},
		{
			name:         "empty_body_and_empty_profile",
			signProfile:  "",
			signSegments: nil,
			verProfile:   "",
			verBody:      nil,
			verTime:      now,
		},
		{
			name:         "within_past_clock_skew_boundary",
			signProfile:  "decode",
			signSegments: [][]byte{body},
			verProfile:   "decode",
			verBody:      body,
			verTime:      now.Add(60 * time.Second),
		},
		{
			name:         "within_future_clock_skew_boundary",
			signProfile:  "decode",
			signSegments: [][]byte{body},
			verProfile:   "decode",
			verBody:      body,
			verTime:      now.Add(-60 * time.Second),
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			sig := auth.SignAt(tc.signProfile, now, tc.signSegments...)
			require.NoError(t, auth.VerifyAt(sig, tc.verProfile, tc.verBody, tc.verTime))
		})
	}
}

func TestTrustedCallerAuth_VerifyErrors(t *testing.T) {
	t.Parallel()

	now := time.Unix(1764878400, 0)
	body := []byte(`{"model":"llama","kv_transfer_params":{"do_remote_prefill":true}}`)
	auth, err := NewTrustedCallerAuth([][]byte{[]byte(testCallerAuthKey1)}, 60*time.Second)
	require.NoError(t, err)
	otherAuth, err := NewTrustedCallerAuth([][]byte{[]byte(testCallerAuthKey2)}, 60*time.Second)
	require.NoError(t, err)

	validSig := auth.SignAt("decode", now, body)
	otherSig := otherAuth.SignAt("decode", now, body)

	tests := []struct {
		name    string
		header  string
		profile string
		body    []byte
		verTime time.Time
		wantErr error
	}{
		{
			name:    "missing_header",
			header:  "",
			profile: "decode",
			body:    body,
			verTime: now,
			wantErr: ErrTrustedCallerAuthMissing,
		},
		{
			name:    "whitespace_only_header",
			header:  "   ",
			profile: "decode",
			body:    body,
			verTime: now,
			wantErr: ErrTrustedCallerAuthMissing,
		},
		{
			name:    "wrong_version_prefix",
			header:  strings.Replace(validSig, "v1=", "v2=", 1),
			profile: "decode",
			body:    body,
			verTime: now,
			wantErr: ErrTrustedCallerAuthMalformed,
		},
		{
			name:    "missing_separator",
			header:  "v1=1764878400",
			profile: "decode",
			body:    body,
			verTime: now,
			wantErr: ErrTrustedCallerAuthMalformed,
		},
		{
			name:    "non_canonical_timestamp",
			header:  "v1=+1764878400." + strings.Repeat("a", 64),
			profile: "decode",
			body:    body,
			verTime: now,
			wantErr: ErrTrustedCallerAuthMalformed,
		},
		{
			name:    "short_mac_hex",
			header:  "v1=1764878400.deadbeef",
			profile: "decode",
			body:    body,
			verTime: now,
			wantErr: ErrTrustedCallerAuthMalformed,
		},
		{
			name:    "non_hex_mac",
			header:  "v1=1764878400." + strings.Repeat("z", 64),
			profile: "decode",
			body:    body,
			verTime: now,
			wantErr: ErrTrustedCallerAuthMalformed,
		},
		{
			name:    "expired_past_skew",
			header:  validSig,
			profile: "decode",
			body:    body,
			verTime: now.Add(61 * time.Second),
			wantErr: ErrTrustedCallerAuthExpired,
		},
		{
			name:    "future_beyond_skew",
			header:  validSig,
			profile: "decode",
			body:    body,
			verTime: now.Add(-61 * time.Second),
			wantErr: ErrTrustedCallerAuthExpired,
		},
		{
			name:    "extreme_negative_timestamp_does_not_overflow",
			header:  "v1=-9223372036854775808." + strings.Repeat("a", 64),
			profile: "decode",
			body:    body,
			verTime: now,
			wantErr: ErrTrustedCallerAuthExpired,
		},
		{
			name:    "wrong_key",
			header:  otherSig,
			profile: "decode",
			body:    body,
			verTime: now,
			wantErr: ErrTrustedCallerAuthInvalid,
		},
		{
			name:    "tampered_body",
			header:  validSig,
			profile: "decode",
			body:    []byte(`{"model":"llama","kv_transfer_params":{"do_remote_prefill":false}}`),
			verTime: now,
			wantErr: ErrTrustedCallerAuthInvalid,
		},
		{
			name:    "tampered_body_same_length",
			header:  validSig,
			profile: "decode",
			body:    []byte(`{"model":"gemma","kv_transfer_params":{"do_remote_prefill":true}}`),
			verTime: now,
			wantErr: ErrTrustedCallerAuthInvalid,
		},
		{
			name:    "tampered_profile_prevents_cross_phase_replay",
			header:  validSig,
			profile: "prefill",
			body:    body,
			verTime: now,
			wantErr: ErrTrustedCallerAuthInvalid,
		},
		{
			name:    "tampered_profile_same_length",
			header:  validSig,
			profile: "encode",
			body:    body,
			verTime: now,
			wantErr: ErrTrustedCallerAuthInvalid,
		},
		{
			name:    "tampered_profile_case_mismatch",
			header:  validSig,
			profile: "Decode",
			body:    body,
			verTime: now,
			wantErr: ErrTrustedCallerAuthInvalid,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			err := auth.VerifyAt(tc.header, tc.profile, tc.body, tc.verTime)
			require.ErrorIs(t, err, tc.wantErr)
		})
	}
}

func TestTrustedCallerAuth_KeyRotation(t *testing.T) {
	t.Parallel()

	now := time.Unix(1764878400, 0)
	body := []byte(`{"model":"llama"}`)
	oldKey := []byte(testCallerAuthKey1)
	newKey := []byte(testCallerAuthKey2)

	oldSigner, err := NewTrustedCallerAuth([][]byte{oldKey}, 0)
	require.NoError(t, err)
	newSigner, err := NewTrustedCallerAuth([][]byte{newKey, oldKey}, 0)
	require.NoError(t, err)
	dualVerifier, err := NewTrustedCallerAuth([][]byte{newKey, oldKey}, 0)
	require.NoError(t, err)
	newOnlyVerifier, err := NewTrustedCallerAuth([][]byte{newKey}, 0)
	require.NoError(t, err)

	oldSig := oldSigner.SignAt("prefill", now, body)
	newSig := newSigner.SignAt("prefill", now, body)

	// Dual verifier accepts signatures from both old and new signers.
	require.NoError(t, dualVerifier.VerifyAt(oldSig, "prefill", body, now))
	require.NoError(t, dualVerifier.VerifyAt(newSig, "prefill", body, now))
	// New signer uses the first key (newKey), so a new-only verifier accepts it and rejects oldSig.
	require.NoError(t, newOnlyVerifier.VerifyAt(newSig, "prefill", body, now))
	require.ErrorIs(t, newOnlyVerifier.VerifyAt(oldSig, "prefill", body, now), ErrTrustedCallerAuthInvalid)
}

func TestTrustedCallerAuth_StringRedactsSecrets(t *testing.T) {
	t.Parallel()

	const secret = "super-sensitive-hmac-secret-value"
	auth, err := NewTrustedCallerAuth([][]byte{[]byte(secret)}, 30*time.Second)
	require.NoError(t, err)

	for _, formatted := range []string{
		auth.String(),
		fmt.Sprintf("%v", auth),
		fmt.Sprintf("%+v", auth),
		fmt.Sprintf("%#v", auth),
	} {
		require.NotContains(t, formatted, secret)
	}
}

func TestTrustedCallerAuth_DefensiveKeyCopy(t *testing.T) {
	t.Parallel()

	now := time.Unix(1764878400, 0)
	body := []byte(`{"model":"llama"}`)
	rawKey := []byte(testCallerAuthKey1)

	auth, err := NewTrustedCallerAuth([][]byte{rawKey}, 0)
	require.NoError(t, err)
	sigBefore := auth.SignAt("decode", now, body)

	copy(rawKey, testCallerAuthKey2)
	require.NoError(t, auth.VerifyAt(sigBefore, "decode", body, now))
}

func TestNewTrustedCallerAuth_InvalidInputs(t *testing.T) {
	t.Parallel()

	validKey := []byte(testCallerAuthKey1)
	shortKey := []byte(strings.Repeat("k", MinTrustedCallerAuthKeyLen-1))

	tests := []struct {
		name    string
		keys    [][]byte
		maxSkew time.Duration
		wantErr string
	}{
		{name: "no_keys", keys: nil, wantErr: "at least one key"},
		{name: "empty_key_entry", keys: [][]byte{validKey, {}}, wantErr: "at least 32 bytes"},
		{name: "short_key_below_minimum", keys: [][]byte{shortKey}, wantErr: "at least 32 bytes"},
		{name: "negative_skew", keys: [][]byte{validKey}, maxSkew: -time.Second, wantErr: "maxClockSkew must be at least"},
		{name: "sub_second_skew", keys: [][]byte{validKey}, maxSkew: 500 * time.Millisecond, wantErr: "maxClockSkew must be at least"},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			_, err := NewTrustedCallerAuth(tc.keys, tc.maxSkew)
			require.ErrorContains(t, err, tc.wantErr)
		})
	}
}

func TestResolveTrustedCallerKeys_EnvAndFile(t *testing.T) {
	t.Run("env_multiline_keys", func(t *testing.T) {
		t.Setenv("TEST_CALLER_AUTH_KEYS", "  "+testCallerAuthKey1+" \r\n\n"+testCallerAuthKey2+"\n")
		keys, err := ResolveTrustedCallerKeys("TEST_CALLER_AUTH_KEYS", "")
		require.NoError(t, err)
		require.Equal(t, [][]byte{[]byte(testCallerAuthKey1), []byte(testCallerAuthKey2)}, keys)
	})

	t.Run("file_multiline_keys", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "secret")
		require.NoError(t, os.WriteFile(path, []byte(testCallerAuthKey1+"\n\n"+testCallerAuthKey2+"\r\n"), 0o600))
		keys, err := ResolveTrustedCallerKeys("", path)
		require.NoError(t, err)
		require.Equal(t, [][]byte{[]byte(testCallerAuthKey1), []byte(testCallerAuthKey2)}, keys)
	})

	t.Run("neither_set", func(t *testing.T) {
		_, err := ResolveTrustedCallerKeys("", "")
		require.ErrorContains(t, err, "requires secretEnv or secretFile")
	})

	t.Run("both_set", func(t *testing.T) {
		_, err := ResolveTrustedCallerKeys("SOME_ENV", "/tmp/some-file")
		require.ErrorContains(t, err, "mutually exclusive")
	})

	t.Run("unset_env", func(t *testing.T) {
		_, err := ResolveTrustedCallerKeys("TEST_UNSET_CALLER_AUTH_VAR_4824", "")
		require.ErrorContains(t, err, "is not set")
	})

	t.Run("empty_env", func(t *testing.T) {
		t.Setenv("TEST_EMPTY_CALLER_AUTH_VAR", "  \n\t ")
		_, err := ResolveTrustedCallerKeys("TEST_EMPTY_CALLER_AUTH_VAR", "")
		require.ErrorContains(t, err, "secret is empty")
	})

	t.Run("missing_file", func(t *testing.T) {
		_, err := ResolveTrustedCallerKeys("", filepath.Join(t.TempDir(), "does-not-exist"))
		require.ErrorContains(t, err, "read trusted caller auth secret file")
	})

	t.Run("empty_file", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "empty")
		require.NoError(t, os.WriteFile(path, []byte("\n  \n"), 0o600))
		_, err := ResolveTrustedCallerKeys("", path)
		require.ErrorContains(t, err, "secret is empty")
	})
}
