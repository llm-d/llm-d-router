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
	"net/http"
	"net/url"
	"testing"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
)

func TestPhaseRequestHeaders_DropsClientRoutingMetadataBeforeCapture(t *testing.T) {
	const custom = "x-rollout-revision"
	rc := &RequestContext{
		OriginalHeaders: http.Header{
			http.CanonicalHeaderKey(custom):                                {"client-value"},
			http.CanonicalHeaderKey(reqcommon.TrustedRoutingAuthHeaderKey): {"client-value"},
		},
		forwardResponseHeaders: map[string]struct{}{custom: {}},
	}

	headers := rc.PhaseRequestHeaders()

	if _, ok := headers[custom]; ok {
		t.Fatalf("reserved header %s forwarded from client: %v", custom, headers)
	}
	if _, ok := headers[reqcommon.TrustedRoutingAuthHeaderKey]; ok {
		t.Fatalf("client-supplied %s forwarded: %v", reqcommon.TrustedRoutingAuthHeaderKey, headers)
	}
}

func TestPhaseRequestHeaders_EncodesCapturedForwardableHeaders(t *testing.T) {
	const custom = "x-rollout-revision"
	const revision = "ready-revision"
	rc := &RequestContext{
		forwardResponseHeaders: map[string]struct{}{
			custom:                                   {},
			reqcommon.DisaggregatedRevisionHeaderKey: {},
		},
	}
	rc.CaptureResponseHeaders(http.Header{
		http.CanonicalHeaderKey(custom):                                   {revision},
		http.CanonicalHeaderKey(reqcommon.DisaggregatedRevisionHeaderKey): {revision},
	})

	headers := rc.PhaseRequestHeaders()

	want := url.Values{custom: {revision}, reqcommon.DisaggregatedRevisionHeaderKey: {revision}}
	for name := range want {
		if got := headers[name]; got != revision {
			t.Fatalf("%s = %q, want %q", name, got, revision)
		}
	}
	if got := headers[reqcommon.TrustedRoutingAuthHeaderKey]; got != want.Encode() {
		t.Fatalf("%s = %q, want %q", reqcommon.TrustedRoutingAuthHeaderKey, got, want.Encode())
	}
}

func TestPhaseRequestHeaders_ExcludesNonForwardableDownstreamHeaders(t *testing.T) {
	const custom = "x-rollout-revision"
	tests := []struct {
		name        string
		downstream  map[string]string
		wantRouting string
	}{
		{
			name: "mixed",
			downstream: map[string]string{
				custom:                        "ready-revision",
				"connection":                  "close",
				reqcommon.EPPProfileHeaderKey: "decode",
			},
			wantRouting: url.Values{custom: {"ready-revision"}}.Encode(),
		},
		{
			name: "none_forwardable",
			downstream: map[string]string{
				"connection":                  "close",
				reqcommon.EPPProfileHeaderKey: "decode",
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rc := &RequestContext{downstreamHeaders: tt.downstream}

			headers := rc.PhaseRequestHeaders()

			for _, name := range []string{"connection", reqcommon.EPPProfileHeaderKey} {
				if _, ok := headers[name]; ok {
					t.Fatalf("non-forwardable %s forwarded: %v", name, headers)
				}
			}
			got, ok := headers[reqcommon.TrustedRoutingAuthHeaderKey]
			if tt.wantRouting == "" {
				if ok {
					t.Fatalf("%s = %q, want absent", reqcommon.TrustedRoutingAuthHeaderKey, got)
				}
				return
			}
			if got != tt.wantRouting {
				t.Fatalf("%s = %q, want %q", reqcommon.TrustedRoutingAuthHeaderKey, got, tt.wantRouting)
			}
		})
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
			"X-Llm-D-Epp-Profile":                        {"decode"},
			"X-Llm-D-Pin-Host-Port":                      {"10.0.3.7:8000"},
			"Prefer":                                     {"if-available"},
			"X-Llm-D-Kv-Cache-Prefill-P2p-Host-Port":     {"10.0.0.9:7777"},
			"X-Llm-D-Data-Parallel-Rank-Space":           {"global"},
			"X-Llm-D-Prefiller-Data-Parallel-Rank":       {"2"},
			"X-Llm-D-Prefiller-Data-Parallel-Rank-Space": {"global"},
			"X-Request-Id":                               {"abc-123"},
			"Authorization":                              {"Bearer token"},
		},
	}

	out := rc.ForwardedHeaders()

	for _, name := range []string{
		"x-llm-d-epp-profile",
		"x-llm-d-pin-host-port",
		"prefer",
		routing.KVCachePrefillHeader,
		routing.DataParallelRankSpaceHeader,
		routing.PrefillDataParallelRankHeader,
		routing.PrefillDataParallelRankSpaceHeader,
	} {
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
		"X-Llm-D-Kv-Cache-Prefill-P2p-Host-Port":     {"10.0.0.9:7777"},
		"X-Llm-D-Data-Parallel-Rank-Space":           {"global"},
		"X-Llm-D-Prefiller-Data-Parallel-Rank":       {"2"},
		"X-Llm-D-Prefiller-Data-Parallel-Rank-Space": {"local"},
		"X-Llm-D-Peer-Topology":                      {"host=spoofed"},
		"X-Llm-D-Unsanitized-Body":                   {"true"},
		"X-Llm-D-Trusted-Caller-Auth":                {"v1=1764878400.deadbeef"},
		"X-Request-Id":                               {"abc-123"},
	}
	for _, name := range reqcommon.SGLangOverrideHeaderKeys {
		headers.Set(name, "client-value")
	}
	headers.Set(reqcommon.MMPlaceholderSpansHeaderKey, "0:4096:image:9f2c")
	headers.Set(reqcommon.HeaderEnvoyUpstreamServiceTime, "12")

	StripInternalHeaders(headers)
	if n := testing.AllocsPerRun(10, func() { StripInternalHeaders(headers) }); n != 0 {
		t.Fatalf("StripInternalHeaders makes %v allocations", n)
	}

	stripped := append([]string{
		routing.KVCachePrefillHeader,
		routing.DataParallelRankSpaceHeader,
		routing.PrefillDataParallelRankHeader,
		routing.PrefillDataParallelRankSpaceHeader,
		reqcommon.PeerTopologyHeaderKey,
		reqcommon.UnsanitizedBodyHeaderKey,
		reqcommon.TrustedCallerAuthHeaderKey,
		reqcommon.MMPlaceholderSpansHeaderKey,
		reqcommon.HeaderEnvoyUpstreamServiceTime,
	}, reqcommon.SGLangOverrideHeaderKeys...)
	for _, name := range stripped {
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

func TestForwardedHeaders_ExcludesClientOverrides(t *testing.T) {
	names := []string{
		"x-override-bootstrap-host",
		"x-override-bootstrap-port",
		"x-override-bootstrap-room",
		"x-override-routed-dp-rank",
		"x-override-disagg-prefill-dp-rank",
	}
	rc := &RequestContext{OriginalHeaders: http.Header{"X-Keep": {"kept"}}}
	for _, name := range names {
		rc.OriginalHeaders.Set(name, "client-value")
	}

	out := rc.ForwardedHeaders()

	for _, name := range names {
		if _, ok := out[name]; ok {
			t.Errorf("%s should not be forwarded: %v", name, out)
		}
	}
	if got := out["x-keep"]; got != "kept" {
		t.Errorf("x-keep = %q, want %q", got, "kept")
	}
}
