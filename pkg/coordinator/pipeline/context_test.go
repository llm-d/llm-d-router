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

package pipeline

import (
	"bytes"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
)

func TestUnsignedGRPCPhaseSignsCapturedRevision(t *testing.T) {
	const header = "x-rollout-revision"
	const revision = "ready-revision"
	auth, err := reqcommon.NewTrustedCallerAuth([][]byte{make([]byte, 32)}, 0)
	if err != nil {
		t.Fatal(err)
	}
	type capturedRequest struct {
		headers http.Header
		body    []byte
		err     error
	}
	received := make(chan capturedRequest, 1)
	server := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		received <- capturedRequest{headers: r.Header.Clone(), body: body, err: err}
		w.WriteHeader(http.StatusOK)
	}))
	client := gateway.New(config.GatewayConfig{Address: server.URL}, gateway.WithTrustedCallerAuth(auth))
	rc := &RequestContext{forwardResponseHeaders: map[string]struct{}{header: {}}}
	rc.CaptureResponseHeaders(http.Header{http.CanonicalHeaderKey(header): {revision}})
	headers := rc.PhaseRequestHeaders()
	headers[reqcommon.EPPProfileHeaderKey] = gateway.PhaseDecode
	resp, err := client.StreamGRPCUnsigned(t.Context(), "/vllm.Inference/Generate", headers, []byte{0, 0, 0, 0, 5}, []byte("hello"))
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()

	got := <-received
	if got.err != nil {
		t.Fatal(got.err)
	}
	if got := got.headers.Get(header); got != revision {
		t.Fatalf("forwarded revision = %q, want %q", got, revision)
	}
	if got.headers.Get(reqcommon.TrustedCallerAuthHeaderKey) != "" {
		t.Fatal("unsigned gRPC phase sent a body-fields signature")
	}
	verified, err := auth.VerifyRoutingHeaders(got.headers.Get(reqcommon.TrustedRoutingAuthHeaderKey), gateway.PhaseDecode, got.body)
	if err != nil || verified.Get(header) != revision {
		t.Fatalf("verified revision = %q, error = %v", verified.Get(header), err)
	}
}

func TestPhaseRequestHeadersSignCapturedRevision(t *testing.T) {
	const custom = "x-rollout-revision"
	const revision = "ready-revision"
	body := []byte(`{"model":"test"}`)
	auth, err := reqcommon.NewTrustedCallerAuth([][]byte{make([]byte, 32)}, 0)
	if err != nil {
		t.Fatal(err)
	}
	rc := &RequestContext{
		OriginalHeaders: http.Header{
			http.CanonicalHeaderKey(custom):                                {"client-value"},
			http.CanonicalHeaderKey(reqcommon.TrustedRoutingAuthHeaderKey): {"client-value"},
		},
		forwardResponseHeaders: map[string]struct{}{custom: {}},
	}
	if headers := rc.PhaseRequestHeaders(); headers[custom] != "" || headers[reqcommon.TrustedRoutingAuthHeaderKey] != "" {
		t.Fatal("first phase forwarded caller routing metadata")
	}
	rc.CaptureResponseHeaders(http.Header{http.CanonicalHeaderKey(custom): {revision}})
	req := httptest.NewRequest(http.MethodPost, "/", bytes.NewReader(body))
	for name, value := range rc.PhaseRequestHeaders() {
		req.Header.Set(name, value)
	}
	req.Header.Set(reqcommon.EPPProfileHeaderKey, "decode")
	client := gateway.NewWithTransport(nil, "", gateway.WithTrustedCallerAuth(auth))
	client.SignRequest(req, body)
	if got := req.Header.Get(custom); got != revision {
		t.Fatalf("decode revision = %q, want %q", got, revision)
	}
	verified, err := auth.VerifyRoutingHeaders(req.Header.Get(reqcommon.TrustedRoutingAuthHeaderKey), "decode", body)
	if err != nil || verified.Get(custom) != revision {
		t.Fatalf("verified revision = %q, error = %v", verified.Get(custom), err)
	}
	if err := auth.Verify(req.Header.Get(reqcommon.TrustedCallerAuthHeaderKey), "decode", body); err != nil {
		t.Fatal(err)
	}
}

func TestForwardedHeaders_NormalizesKeysToLowercase(t *testing.T) {
	rc := &RequestContext{
		OriginalHeaders: http.Header{
			"X-Request-Id":    {"abc-123"},
			"X-Forwarded-For": {"10.0.0.1"},
		},
	}

	out := rc.ForwardedHeaders()

	if got := out["x-request-id"]; got != "abc-123" {
		t.Fatalf("x-request-id = %q, want %q", got, "abc-123")
	}
	if _, ok := out["X-Request-Id"]; ok {
		t.Errorf("canonical key X-Request-Id should not be present; keys must be lowercased")
	}
	if got := out["x-forwarded-for"]; got != "10.0.0.1" {
		t.Errorf("x-forwarded-for = %q, want %q", got, "10.0.0.1")
	}
}

// A forwarding step re-stamps x-request-id from the lowercase constant. The
// forwarded copy must use the same lowercase key so the two do not coexist as
// distinct map entries.
func TestForwardedHeaders_RequestIDDoesNotDuplicateOnRestamp(t *testing.T) {
	rc := &RequestContext{
		RequestID: "abc-123",
		OriginalHeaders: http.Header{
			"X-Request-Id": {"abc-123"},
		},
	}

	headers := rc.ForwardedHeaders()
	headers["x-request-id"] = rc.RequestID

	count := 0
	for k := range headers {
		if k == "x-request-id" || k == "X-Request-Id" {
			count++
		}
	}
	if count != 1 {
		t.Fatalf("request-id header present %d times, want 1: %v", count, headers)
	}
}

func TestForwardedHeaders_ExcludesHopByHopAndContentHeaders(t *testing.T) {
	rc := &RequestContext{
		OriginalHeaders: http.Header{
			"Connection":      {"keep-alive"},
			"Content-Length":  {"42"},
			"Host":            {"example.com"},
			"Content-Type":    {"application/json"},
			"Accept-Encoding": {"gzip, deflate, br"},
			"X-Request-Id":    {"abc-123"},
		},
	}

	out := rc.ForwardedHeaders()

	for _, excluded := range []string{"connection", "content-length", "host", "content-type", "accept-encoding"} {
		if _, ok := out[excluded]; ok {
			t.Errorf("header %q should be excluded from forwarded headers", excluded)
		}
	}
	if _, ok := out["x-request-id"]; !ok {
		t.Errorf("x-request-id should be forwarded")
	}
}

func TestForwardedHeaders_ExcludesInternalRoutingHeaders(t *testing.T) {
	rc := &RequestContext{
		OriginalHeaders: http.Header{
			"X-Llm-D-Epp-Profile":                    {"decode"},
			"X-Llm-D-Pin-Host-Port":                  {"10.0.3.7:8000"},
			"Prefer":                                 {"if-available"},
			"X-Llm-D-Kv-Cache-Prefill-P2p-Host-Port": {"10.0.0.9:7777"},
			"X-Llm-D-Prefiller-Data-Parallel-Rank":   {"2"},
			"X-Request-Id":                           {"abc-123"},
			"Authorization":                          {"Bearer token"},
		},
	}

	out := rc.ForwardedHeaders()

	for _, name := range []string{"x-llm-d-epp-profile", "x-llm-d-pin-host-port", "prefer", routing.KVCachePrefillHeader, routing.PrefillDataParallelRankHeader} {
		if _, ok := out[name]; ok {
			t.Fatalf("%s should not be forwarded: %v", name, out)
		}
	}
	if got := out["x-request-id"]; got != "abc-123" {
		t.Errorf("x-request-id = %q, want %q", got, "abc-123")
	}
	if got := out["authorization"]; got != "Bearer token" {
		t.Errorf("authorization = %q, want %q", got, "Bearer token")
	}
}

func TestForwardedHeaders_UsesCoordinatorRevisionDecisionID(t *testing.T) {
	rc := &RequestContext{
		RevisionDecisionID: "coordinator-decision-id",
		OriginalHeaders: http.Header{
			"X-Llm-D-Revision-Decision-Id": {"client-decision-id"},
		},
	}

	out := rc.ForwardedHeaders()
	if got := out[reqcommon.RevisionDecisionIDHeaderKey]; got != rc.RevisionDecisionID {
		t.Errorf("revision decision ID = %q, want %q", got, rc.RevisionDecisionID)
	}
}

func TestForwardedHeaders_ExcludesClientSuppliedPeerTopology(t *testing.T) {
	rc := &RequestContext{
		OriginalHeaders: http.Header{
			"X-LLM-D-Peer-Topology": {"host=spoofed"},
		},
	}

	out := rc.ForwardedHeaders()

	if _, ok := out["x-llm-d-peer-topology"]; ok {
		t.Fatalf("x-llm-d-peer-topology should not be forwarded: %v", out)
	}
}

func TestStripInternalHeaders(t *testing.T) {
	headers := http.Header{
		"X-Llm-D-Kv-Cache-Prefill-P2p-Host-Port": {"10.0.0.9:7777"},
		"X-Llm-D-Prefiller-Data-Parallel-Rank":   {"2"},
		"X-Llm-D-Peer-Topology":                  {"host=spoofed"},
		"X-Llm-D-Unsanitized-Body":               {"true"},
		"X-Llm-D-Trusted-Caller-Auth":            {"v1=1764878400.deadbeef"},
		"X-Request-Id":                           {"abc-123"},
	}

	StripInternalHeaders(headers)

	for _, name := range []string{routing.KVCachePrefillHeader, routing.PrefillDataParallelRankHeader, reqcommon.PeerTopologyHeaderKey, reqcommon.UnsanitizedBodyHeaderKey, reqcommon.TrustedCallerAuthHeaderKey} {
		if headers.Get(name) != "" {
			t.Fatalf("%s should be stripped: %v", name, headers)
		}
	}
	if got := headers.Get("x-request-id"); got != "abc-123" {
		t.Errorf("x-request-id = %q, want %q", got, "abc-123")
	}
}

func TestForwardedHeaders_ExcludesTrustedCallerAuth(t *testing.T) {
	rc := &RequestContext{
		OriginalHeaders: http.Header{
			"X-Llm-D-Trusted-Caller-Auth": {"v1=1764878400.deadbeef"},
			"X-Keep":                      {"kept"},
		},
	}

	out := rc.ForwardedHeaders()

	if _, ok := out[reqcommon.TrustedCallerAuthHeaderKey]; ok {
		t.Fatalf("%s should not be forwarded: %v", reqcommon.TrustedCallerAuthHeaderKey, out)
	}
	if got := out["x-keep"]; got != "kept" {
		t.Errorf("x-keep = %q, want %q", got, "kept")
	}
}

func TestForwardedHeaders_NilOriginalHeaders(t *testing.T) {
	rc := &RequestContext{}
	if out := rc.ForwardedHeaders(); len(out) != 0 {
		t.Fatalf("expected empty map for nil OriginalHeaders, got %v", out)
	}
}

func TestForwardedHeaders_UsesRevisionDecisionIDWithoutOriginalHeaders(t *testing.T) {
	rc := &RequestContext{RevisionDecisionID: "coordinator-decision-id"}
	out := rc.ForwardedHeaders()
	if got := out[reqcommon.RevisionDecisionIDHeaderKey]; got != rc.RevisionDecisionID {
		t.Errorf("revision decision ID = %q, want %q", got, rc.RevisionDecisionID)
	}
}

func TestForwardedHeaders_ExcludesConnectionNominatedHeaders(t *testing.T) {
	rc := &RequestContext{
		OriginalHeaders: http.Header{
			"Connection":   {"keep-alive, X-Hop-Secret, x-second-hop"},
			"X-Hop-Secret": {"secret"},
			"X-Second-Hop": {"drop"},
			"X-Keep":       {"kept"},
		},
	}

	out := rc.ForwardedHeaders()

	for _, excluded := range []string{"connection", "x-hop-secret", "x-second-hop"} {
		if _, ok := out[excluded]; ok {
			t.Errorf("header %q should be excluded: %v", excluded, out)
		}
	}
	if got := out["x-keep"]; got != "kept" {
		t.Errorf("x-keep = %q, want %q", got, "kept")
	}
}

func TestStripHopByHopHeaders_RemovesConnectionNominatedHeaders(t *testing.T) {
	headers := http.Header{
		"Connection":       {"X-Hop-Secret, keep-alive"},
		"Proxy-Connection": {"keep-alive"},
		"X-Hop-Secret":     {"secret"},
		"X-Keep":           {"kept"},
	}

	StripHopByHopHeaders(headers)

	for _, excluded := range []string{"Connection", "Proxy-Connection", "X-Hop-Secret"} {
		if got := headers.Values(excluded); len(got) != 0 {
			t.Errorf("%s should be stripped: %v", excluded, headers)
		}
	}
	if got := headers.Get("x-keep"); got != "kept" {
		t.Errorf("X-Keep = %q, want %q", got, "kept")
	}
}
