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

package httplog

import (
	"net/http"
	"strings"
	"testing"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

func TestRedactedHeaders_LowercasesAndFlattensHTTPHeader(t *testing.T) {
	h := http.Header{
		"X-Request-Id":        {"abc-123"},
		"X-Llm-D-Epp-Profile": {"decode"},
	}

	out := RedactedHeaders(h)

	if got := out["x-request-id"]; got != "abc-123" {
		t.Errorf("x-request-id = %q, want %q", got, "abc-123")
	}
	if got := out["x-llm-d-epp-profile"]; got != "decode" {
		t.Errorf("x-llm-d-epp-profile = %q, want %q", got, "decode")
	}
	if _, ok := out["X-Request-Id"]; ok {
		t.Errorf("canonical key must not be present; keys are lowercased")
	}
}

// The request.Header field (typed http.Header) is accepted without an explicit
// conversion, matching the call sites in the gateway and step packages.
func TestRedactedHeaders_AcceptsRequestHeaderField(t *testing.T) {
	req, err := http.NewRequest(http.MethodGet, "http://example.com", nil)
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("X-Request-Id", "req-field-id")

	out := RedactedHeaders(req.Header)

	if got := out["x-request-id"]; got != "req-field-id" {
		t.Errorf("x-request-id = %q, want %q", got, "req-field-id")
	}
}

func TestRedactedHeaders_LowercasesStringMap(t *testing.T) {
	out := RedactedHeaders(map[string]string{
		"x-request-id":        "abc-123",
		"X-LLM-D-EPP-Profile": "encode",
	})

	if got := out["x-request-id"]; got != "abc-123" {
		t.Errorf("x-request-id = %q, want %q", got, "abc-123")
	}
	if got := out["x-llm-d-epp-profile"]; got != "encode" {
		t.Errorf("x-llm-d-epp-profile = %q, want %q", got, "encode")
	}
}

func TestRedactedHeaders_RedactsSensitiveRegardlessOfInputCase(t *testing.T) {
	out := RedactedHeaders(http.Header{
		"Authorization":                {"Bearer secret"},
		"X-Api-Key":                    {"key"},
		"X-Llm-D-Trusted-Caller-Auth":  {"v1=1764878400.deadbeef"},
		"X-Llm-D-Mm-Placeholder-Spans": {"1:3:image:client-uuid"},
		"Accept":                       {"*/*"},
	})

	if got := out["authorization"]; got != redactedValue {
		t.Errorf("authorization = %q, want %q", got, redactedValue)
	}
	if got := out["x-api-key"]; got != redactedValue {
		t.Errorf("x-api-key = %q, want %q", got, redactedValue)
	}
	if got := out[reqcommon.TrustedCallerAuthHeaderKey]; got != redactedValue {
		t.Errorf("%s = %q, want %q", reqcommon.TrustedCallerAuthHeaderKey, got, redactedValue)
	}
	if got := out[reqcommon.MMPlaceholderSpansHeaderKey]; got != redactedValue {
		t.Errorf("%s = %q, want %q", reqcommon.MMPlaceholderSpansHeaderKey, got, redactedValue)
	}
	if got := out["accept"]; got != "*/*" {
		t.Errorf("accept = %q, want %q", got, "*/*")
	}
}

// An empty value retains the key with an empty string, whether the input is a
// valueless slice or an empty string, so both input forms behave the same.
func TestRedactedHeaders_EmptyValueRetainsKey(t *testing.T) {
	fromSlice := RedactedHeaders(http.Header{"X-Empty": {}})
	if got, ok := fromSlice["x-empty"]; !ok || got != "" {
		t.Errorf("x-empty = %q (present=%v), want %q present", got, ok, "")
	}

	fromString := RedactedHeaders(map[string]string{"X-Empty": ""})
	if got, ok := fromString["x-empty"]; !ok || got != "" {
		t.Errorf("x-empty = %q (present=%v), want %q present", got, ok, "")
	}
}

func TestRedactedHeaders_TruncatesLongValue(t *testing.T) {
	long := strings.Repeat("a", maxValueLen+10)
	const phase = "decode"
	out := RedactedHeaders(http.Header{
		"X-Gateway-Peer-Metadata": {long},
		"X-Llm-D-Epp-Profile":     {phase},
	})

	want := long[:maxValueLen] + "...[truncated]"
	if got := out["x-gateway-peer-metadata"]; got != want {
		t.Errorf("long value not truncated:\n got %q\nwant %q", got, want)
	}
	if got := out["x-llm-d-epp-profile"]; got != phase {
		t.Errorf("short value should be unchanged, got %q", got)
	}
}
