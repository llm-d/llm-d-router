/*
Copyright 2025 The Kubernetes Authors.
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

package handlers

import (
	"bytes"
	"context"
	"encoding/json"
	"maps"
	"net"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	configPb "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	envoyTypePb "github.com/envoyproxy/go-control-plane/envoy/type/v3"
	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/baggage"
	"go.opentelemetry.io/otel/propagation"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace"
	"go.opentelemetry.io/otel/trace/noop"
	grpcmetadata "google.golang.org/grpc/metadata"
	"google.golang.org/protobuf/types/known/structpb"
	"k8s.io/apimachinery/pkg/util/sets"
	"sigs.k8s.io/controller-runtime/pkg/log"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/common/observability/toolcalling"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/anthropic"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/passthrough"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/sglanghttp"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllminference"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
	"github.com/llm-d/llm-d-router/pkg/epp/util/request"
)

func TestExtractTraceContext(t *testing.T) {
	otel.SetTextMapPropagator(propagation.TraceContext{})

	const (
		traceID = "0af7651916cd43dd8448eb211c80319c"
		spanID  = "b7ad6b7169203331"
	)

	tests := []struct {
		name         string
		headers      []*configPb.HeaderValue
		wantTraceID  string
		wantRemote   bool
		wantHasTrace bool
	}{
		{
			name: "extracts upstream traceparent",
			headers: []*configPb.HeaderValue{
				{Key: "traceparent", Value: "00-" + traceID + "-" + spanID + "-01"},
			},
			wantTraceID:  traceID,
			wantRemote:   true,
			wantHasTrace: true,
		},
		{
			name: "case-insensitive header key",
			headers: []*configPb.HeaderValue{
				{Key: "TraceParent", RawValue: []byte("00-" + traceID + "-" + spanID + "-01")},
			},
			wantTraceID:  traceID,
			wantRemote:   true,
			wantHasTrace: true,
		},
		{
			name: "duplicate_traceparent_uses_first",
			headers: []*configPb.HeaderValue{
				{Key: "traceparent", Value: "00-" + traceID + "-" + spanID + "-01"},
				{Key: "traceparent", Value: "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0c9902b7-01"},
			},
			wantTraceID:  traceID,
			wantRemote:   true,
			wantHasTrace: true,
		},
		{
			name: "no traceparent yields no remote span context",
			headers: []*configPb.HeaderValue{
				{Key: "x-test", Value: "val"},
			},
			wantHasTrace: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			req := &extProcPb.ProcessingRequest_RequestHeaders{
				RequestHeaders: &extProcPb.HttpHeaders{
					Headers: &configPb.HeaderMap{Headers: tc.headers},
				},
			}

			r := &Request{}
			var in inboundRequest
			in.populate(r, req)
			ctx := extractTraceContextFromRequest(context.Background(), r, in.traceHeaders)
			sc := trace.SpanContextFromContext(ctx)

			assert.Equal(t, tc.wantHasTrace, sc.IsValid(), "span context validity should match")
			if tc.wantHasTrace {
				assert.Equal(t, tc.wantTraceID, sc.TraceID().String(), "trace ID should match upstream")
				assert.Equal(t, tc.wantRemote, sc.IsRemote(), "span context should be remote")
			}
		})
	}
}

func TestExtractTraceContextPrefersHTTPHeadersOverGRPCMetadata(t *testing.T) {
	otel.SetTextMapPropagator(propagation.TraceContext{})

	const (
		metadataTraceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0c9902b7-01"
		headerTraceparent   = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
	)
	ctx := grpcmetadata.NewIncomingContext(context.Background(), grpcmetadata.Pairs("traceparent", metadataTraceparent))
	req := &extProcPb.ProcessingRequest_RequestHeaders{
		RequestHeaders: &extProcPb.HttpHeaders{
			Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{{Key: "traceparent", Value: headerTraceparent}}},
		},
	}

	r := &Request{}
	var in inboundRequest
	in.populate(r, req)
	sc := trace.SpanContextFromContext(extractTraceContextFromRequest(ctx, r, in.traceHeaders))

	assert.True(t, sc.IsValid())
	assert.Equal(t, "0af7651916cd43dd8448eb211c80319c", sc.TraceID().String())
}

func TestHandleRequestHeaders(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name          string
		headers       []*configPb.HeaderValue
		wantHeaders   map[string]string
		wantAbsent    []string
		wantObjective string
		wantTarget    string
	}{
		{
			name: "Lowercases mixed-case header keys",
			headers: []*configPb.HeaderValue{
				{Key: "X-Test", Value: "val"},
			},
			wantHeaders: map[string]string{"x-test": "val"},
		},
		{
			name: "Prefers RawValue over Value",
			headers: []*configPb.HeaderValue{
				{Key: metadata.ObjectiveKey, RawValue: []byte("binary-id"), Value: "wrong-id"},
			},
			wantObjective: "binary-id",
		},
		{
			name: "Prefers new control headers over old aliases",
			headers: []*configPb.HeaderValue{
				{Key: metadata.OldObjectiveKey, Value: "old-objective"},
				{Key: metadata.ObjectiveKey, Value: "new-objective"},
				{Key: metadata.OldModelNameRewriteKey, Value: "old-model"},
				{Key: metadata.ModelNameRewriteKey, Value: "new-model"},
			},
			wantObjective: "new-objective",
			wantTarget:    "new-model",
		},
		{
			name: "Falls back to old aliases when the new control headers are empty",
			headers: []*configPb.HeaderValue{
				{Key: metadata.ObjectiveKey, Value: ""},
				{Key: metadata.OldObjectiveKey, Value: "old-objective"},
				{Key: metadata.ModelNameRewriteKey, Value: ""},
				{Key: metadata.OldModelNameRewriteKey, Value: "old-model"},
			},
			wantObjective: "old-objective",
			wantTarget:    "old-model",
		},
		{
			name: "Preserves caller auth header on ingress for verification",
			headers: []*configPb.HeaderValue{
				{Key: "X-Llm-D-Trusted-Caller-Auth", Value: "v1=1764878400.deadbeef"},
			},
			wantHeaders: map[string]string{
				reqcommon.TrustedCallerAuthHeaderKey: "v1=1764878400.deadbeef",
			},
		},
		{
			name: "Drops client-supplied routing headers",
			headers: []*configPb.HeaderValue{
				{Key: "X-Prefiller-Host-Port", Value: "10.0.0.1:9090"},
				{Key: routing.EncoderEndpointsHeader, Value: "10.0.0.2:9090"},
				{Key: routing.DataParallelEndpointHeader, Value: "10.0.0.3:9090"},
				{Key: routing.KVCachePrefillHeader, Value: "10.0.0.1:7777"},
				{Key: routing.KVCacheSourceHeader, Value: "10.0.0.4:7777"},
				{Key: routing.LegacyKVCacheSourceHeaders[0], Value: "10.0.0.4:8000"},
				{Key: routing.LegacyKVCacheSourceHeaders[1], Value: "10.0.0.4:8000"},
				{Key: "x-test", Value: "val"},
			},
			wantHeaders: map[string]string{"x-test": "val"},
			wantAbsent: []string{
				routing.PrefillEndpointHeader,
				routing.EncoderEndpointsHeader,
				routing.DataParallelEndpointHeader,
				routing.KVCachePrefillHeader,
				routing.KVCacheSourceHeader,
				routing.LegacyKVCacheSourceHeaders[0],
				routing.LegacyKVCacheSourceHeaders[1],
			},
		},
		{
			name: "drops_client_sglang_override_headers",
			headers: clientHeaderValues(reqcommon.SGLangOverrideHeaderKeys,
				&configPb.HeaderValue{Key: "x-test", Value: "val"},
				&configPb.HeaderValue{Key: reqcommon.RequestIDHeaderKey, Value: "req-1"},
			),
			wantHeaders: map[string]string{"x-test": "val", reqcommon.RequestIDHeaderKey: "req-1"},
			wantAbsent:  reqcommon.SGLangOverrideHeaderKeys,
		},
		{
			name: "drops_client_sglang_override_headers_mixed_case",
			headers: clientHeaderValues(mixedCaseHeaderNames(reqcommon.SGLangOverrideHeaderKeys),
				&configPb.HeaderValue{Key: "x-test", Value: "val"},
				&configPb.HeaderValue{Key: reqcommon.RequestIDHeaderKey, Value: "req-1"},
			),
			wantHeaders: map[string]string{"x-test": "val", reqcommon.RequestIDHeaderKey: "req-1"},
			wantAbsent:  reqcommon.SGLangOverrideHeaderKeys,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			server := &StreamingServer{}
			reqCtx := &RequestContext{
				Request: &Request{Headers: make(map[string]string)},
			}
			req := &extProcPb.ProcessingRequest_RequestHeaders{
				RequestHeaders: &extProcPb.HttpHeaders{
					Headers: &configPb.HeaderMap{Headers: tc.headers},
				},
			}

			err := server.HandleRequestHeaders(context.Background(), reqCtx, req)
			assert.NoError(t, err, "HandleRequestHeaders should not return an error")

			assert.Equal(t, tc.wantObjective, reqCtx.ObjectiveKey, "ObjectiveKey should match expected value")
			assert.Equal(t, tc.wantTarget, reqCtx.TargetModelName, "TargetModelName should match expected value")

			if tc.wantHeaders != nil {
				for k, v := range tc.wantHeaders {
					assert.Equal(t, v, reqCtx.Request.Headers[k], "Header %q should match expected value", k)
				}
			}
			for _, k := range tc.wantAbsent {
				assert.NotContains(t, reqCtx.Request.Headers, k)
			}
		})
	}
}

// generateHeaders must inject W3C trace context for Envoy to forward to vLLM,
// and must not re-forward a client-supplied traceparent after injection.
func TestGenerateHeaders_InjectsTraceContext(t *testing.T) {
	useTracerProvider(t, sdktrace.NewTracerProvider(sdktrace.WithSampler(sdktrace.AlwaysSample())))

	const clientTraceparent = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"

	tracer := tracing.Tracer("test")
	ctx, span := tracer.Start(context.Background(), "request", trace.WithSpanKind(trace.SpanKindServer))
	defer span.End()

	server := &StreamingServer{}
	reqCtx := &RequestContext{
		TargetEndpoint: "1.2.3.4:8080",
		Request: &Request{
			Headers: map[string]string{
				"traceparent": clientTraceparent,
				"x-user-data": "important",
			},
		},
	}

	results := server.generateHeaders(ctx, reqCtx)

	gotHeaders := make(map[string]string)
	traceparentCount := 0
	for _, h := range results {
		key := strings.ToLower(h.Header.Key)
		gotHeaders[key] = string(h.Header.RawValue)
		if key == "traceparent" {
			traceparentCount++
		}
	}

	traceparent := gotHeaders["traceparent"]
	require.NotEmpty(t, traceparent, "expected traceparent to be injected into outbound headers")
	require.Equal(t, 1, traceparentCount, "expected exactly one traceparent header")
	require.Contains(t, traceparent, span.SpanContext().TraceID().String(),
		"outbound traceparent must carry the active EPP span trace ID")
	require.NotContains(t, traceparent, "0af7651916cd43dd8448eb211c80319c",
		"client traceparent must not be re-forwarded after injection")
	assert.Equal(t, "important", gotHeaders["x-user-data"])
}

// With tracing disabled the noop tracer keeps the extracted remote span context,
// so the client's trace headers are forwarded unchanged.
func TestGenerateHeaders_ForwardsTraceContextWhenTracingDisabled(t *testing.T) {
	useTracerProvider(t, noop.NewTracerProvider())
	tracing.InitTextMapPropagator()

	const clientTraceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0c9902b7-01"
	req := &extProcPb.ProcessingRequest_RequestHeaders{RequestHeaders: &extProcPb.HttpHeaders{
		Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
			{Key: "traceparent", RawValue: []byte(clientTraceparent)},
			{Key: "tracestate", RawValue: []byte("vendor=abc")},
		}},
	}}
	r := &Request{}
	var in inboundRequest
	in.populate(r, req)
	ctx := extractTraceContextFromRequest(context.Background(), r, in.traceHeaders)
	ctx, span := tracing.Tracer("test").Start(ctx, "request", trace.WithSpanKind(trace.SpanKindServer))
	defer span.End()

	server := &StreamingServer{}
	reqCtx := &RequestContext{
		TargetEndpoint: "1.2.3.4:8080",
		Request: &Request{Headers: map[string]string{
			"traceparent": clientTraceparent,
			"tracestate":  "vendor=abc",
		}},
	}
	got := map[string]string{}
	for _, h := range server.generateHeaders(ctx, reqCtx) {
		got[strings.ToLower(h.Header.Key)] = string(h.Header.RawValue)
	}
	assert.Equal(t, clientTraceparent, got["traceparent"])
	assert.Equal(t, "vendor=abc", got["tracestate"])
}

func TestGenerateHeaders_MergesMultipleBaggageHeaders(t *testing.T) {
	useTracerProvider(t, noop.NewTracerProvider())
	tracing.InitTextMapPropagator()

	req := &extProcPb.ProcessingRequest_RequestHeaders{RequestHeaders: &extProcPb.HttpHeaders{
		Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
			{Key: "Baggage", RawValue: []byte("focus.workload.id=support_bot")},
			{Key: "baggage", RawValue: []byte("tenant.id=t-7")},
		}},
	}}
	r := &Request{}
	var in inboundRequest
	in.populate(r, req)
	ctx := extractTraceContextFromRequest(context.Background(), r, in.traceHeaders)

	server := &StreamingServer{}
	reqCtx := &RequestContext{
		TargetEndpoint: "1.2.3.4:8080",
		Request:        &Request{Headers: map[string]string{}},
	}
	got := map[string]string{}
	for _, h := range server.generateHeaders(ctx, reqCtx) {
		got[strings.ToLower(h.Header.Key)] = string(h.Header.RawValue)
	}

	parsed, err := baggage.Parse(got["baggage"])
	require.NoError(t, err)
	assert.Equal(t, "support_bot", parsed.Member("focus.workload.id").Value())
	assert.Equal(t, "t-7", parsed.Member("tenant.id").Value())
}

// Envoy keeps a client header unless the mutation removes it, so a trace header
// the propagator does not re-inject must be removed.
func TestGenerateRequestHeaderResponse_RemovesUninjectedTraceHeaders(t *testing.T) {
	const traceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0c9902b7-01"

	tests := []struct {
		name    string
		client  map[string]string
		wantSet map[string]string
	}{
		{
			name:    "valid headers are set from the propagator",
			client:  map[string]string{"traceparent": traceparent, "tracestate": "vendor=abc", "baggage": "k=v"},
			wantSet: map[string]string{"traceparent": traceparent, "tracestate": "vendor=abc", "baggage": "k=v"},
		},
		{
			name:   "tracestate without traceparent",
			client: map[string]string{"tracestate": "vendor=abc"},
		},
		{
			name:    "malformed tracestate",
			client:  map[string]string{"traceparent": traceparent, "tracestate": "vendor"},
			wantSet: map[string]string{"traceparent": traceparent},
		},
		{
			name:    "malformed baggage",
			client:  map[string]string{"traceparent": traceparent, "baggage": "=;;=bad"},
			wantSet: map[string]string{"traceparent": traceparent},
		},
		{
			name:   "invalid traceparent",
			client: map[string]string{"traceparent": "garbage", "tracestate": "vendor=abc"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			useTracerProvider(t, noop.NewTracerProvider())
			tracing.InitTextMapPropagator()

			clientHeaders := make([]*configPb.HeaderValue, 0, len(tc.client))
			for k, v := range tc.client {
				clientHeaders = append(clientHeaders, &configPb.HeaderValue{Key: k, RawValue: []byte(v)})
			}
			r := &Request{}
			var in inboundRequest
			in.populate(r, &extProcPb.ProcessingRequest_RequestHeaders{
				RequestHeaders: &extProcPb.HttpHeaders{Headers: &configPb.HeaderMap{Headers: clientHeaders}},
			})
			ctx := extractTraceContextFromRequest(context.Background(), r, in.traceHeaders)
			ctx, span := tracing.Tracer("test").Start(ctx, "request", trace.WithSpanKind(trace.SpanKindServer))
			defer span.End()

			reqCtx := &RequestContext{
				TargetEndpoint: "1.2.3.4:8080",
				Request:        &Request{Headers: tc.client},
				Response:       &Response{},
			}
			mutation := (&StreamingServer{}).generateRequestHeaderResponse(ctx, reqCtx).
				GetRequestHeaders().GetResponse().GetHeaderMutation()

			gotSet := make(map[string]string)
			for _, h := range mutation.GetSetHeaders() {
				gotSet[strings.ToLower(h.Header.Key)] = string(h.Header.RawValue)
			}
			for _, name := range []string{"traceparent", "tracestate", "baggage"} {
				if want, ok := tc.wantSet[name]; ok {
					assert.Equal(t, want, gotSet[name], name)
					assert.NotContains(t, mutation.GetRemoveHeaders(), name)
					continue
				}
				assert.NotContains(t, gotSet, name)
				assert.Contains(t, mutation.GetRemoveHeaders(), name)
			}
		})
	}
}

func TestGenerateHeaders_Sanitization(t *testing.T) {
	server := &StreamingServer{}
	reqCtx := &RequestContext{
		TargetEndpoint: "1.2.3.4:8080",
		RequestSize:    123,
		Request: &Request{
			Headers: map[string]string{
				"x-user-data":                   "important",                  // should passthrough
				metadata.ObjectiveKey:           "sensitive-objective-id",     // should be stripped
				metadata.OldObjectiveKey:        "old-sensitive-objective-id", // should be stripped
				metadata.DestinationEndpointKey: "1.1.1.1:666",                // should be stripped
				"content-length":                "99999",                      // should be stripped (re-added by logic)
				"traceparent":                   "00-deadbeefdeadbeefdeadbeefdeadbeef-deadbeefdeadbeef-01",
			},
		},
	}

	results := server.generateHeaders(context.Background(), reqCtx)

	gotHeaders := make(map[string]string)
	for _, h := range results {
		gotHeaders[h.Header.Key] = string(h.Header.RawValue)
	}

	assert.Contains(t, gotHeaders, "x-user-data")
	assert.NotContains(t, gotHeaders, metadata.ObjectiveKey)
	assert.NotContains(t, gotHeaders, metadata.OldObjectiveKey)
	assert.Equal(t, "1.2.3.4:8080", gotHeaders[metadata.DestinationEndpointKey])
	assert.Equal(t, "123", gotHeaders["Content-Length"])
	assert.NotContains(t, gotHeaders, "traceparent")
}

// A multi-cluster hub forwards the client's input-control headers: its endpoint
// is a cluster EPP that applies the objective and fairness ID. Every other
// EPP-owned header is still set or stripped by EPP.
func TestGenerateRequestHeaderResponse_HubForwardsInputControlHeaders(t *testing.T) {
	client := map[string]string{
		"x-user-data":                         "important",
		metadata.ObjectiveKey:                 "premium",
		metadata.FlowFairnessIDKey:            "tenant-a",
		metadata.InferenceTTLHeaderKey:        "30s",
		reqcommon.RevisionDecisionIDHeaderKey: "rev-7",
		reqcommon.UnsanitizedBodyHeaderKey:    "true",
		reqcommon.TrustedCallerAuthHeaderKey:  "v1=1764878400.deadbeef",
		metadata.DestinationEndpointKey:       "1.1.1.1:666",
	}
	inputControl := []string{metadata.ObjectiveKey, metadata.FlowFairnessIDKey,
		metadata.InferenceTTLHeaderKey, reqcommon.RevisionDecisionIDHeaderKey,
		reqcommon.UnsanitizedBodyHeaderKey}
	mutate := func(forward bool, resolvedTenant string) (map[string]string, []string) {
		server := &StreamingServer{}
		server.SetForwardInputControlHeaders(forward)
		reqCtx := &RequestContext{
			TargetEndpoint:    "1.2.3.4:8080",
			Request:           &Request{Headers: maps.Clone(client)},
			Response:          &Response{},
			SchedulingRequest: &fwksched.InferenceRequest{FairnessID: resolvedTenant},
		}
		mutation := server.generateRequestHeaderResponse(context.Background(), reqCtx).
			GetRequestHeaders().GetResponse().GetHeaderMutation()
		set := map[string]string{}
		for _, h := range mutation.GetSetHeaders() {
			key := strings.ToLower(h.Header.Key)
			_, dup := set[key]
			assert.False(t, dup, "%s set twice", key)
			set[key] = string(h.Header.RawValue)
		}
		return set, mutation.GetRemoveHeaders()
	}

	t.Run("model-server EPP strips input-control headers", func(t *testing.T) {
		set, removed := mutate(false, "tenant-a")
		assert.Equal(t, "important", set["x-user-data"])
		assert.Equal(t, "1.2.3.4:8080", set[metadata.DestinationEndpointKey])
		for _, key := range inputControl {
			assert.NotContains(t, set, key)
			assert.Contains(t, removed, key)
		}
		assert.NotContains(t, set, reqcommon.TrustedCallerAuthHeaderKey)
		assert.Contains(t, removed, reqcommon.TrustedCallerAuthHeaderKey)
	})
	t.Run("hub forwards every input-control header", func(t *testing.T) {
		set, removed := mutate(true, "tenant-a")
		assert.Equal(t, "important", set["x-user-data"])
		assert.Equal(t, "1.2.3.4:8080", set[metadata.DestinationEndpointKey], "EPP still owns the destination")
		for _, key := range inputControl {
			assert.Equal(t, client[key], set[key], "hub forwards %s", key)
			assert.NotContains(t, removed, key)
		}
		assert.NotContains(t, set, reqcommon.TrustedCallerAuthHeaderKey)
		assert.Contains(t, removed, reqcommon.TrustedCallerAuthHeaderKey)
	})
	t.Run("hub forwards the client's tenant, not the one it resolved", func(t *testing.T) {
		set, _ := mutate(true, "tenant-a/agent-42")
		assert.Equal(t, "tenant-a", set[metadata.FlowFairnessIDKey])
	})
}

// EPP hands the sidecar the fairness identity it resolved, replacing any client
// copy. Without a sampled trace it sends nothing and removes client copies, so the
// identity stays off the wire and a client cannot supply its own attribution.
func TestGenerateRequestHeaderResponse_AttributionHandoff(t *testing.T) {
	t.Parallel()

	spanContext := func(flags trace.TraceFlags) trace.SpanContext {
		return trace.NewSpanContext(trace.SpanContextConfig{
			TraceID:    trace.TraceID{1},
			SpanID:     trace.SpanID{1},
			TraceFlags: flags,
		})
	}
	handoff := []string{tracing.FairnessIDHandoffHeader, tracing.FairnessSourceHandoffHeader}

	tests := []struct {
		name        string
		sampled     bool
		attributed  bool
		wantHandoff bool
	}{
		{name: "sampled trace hands off the resolved identity", sampled: true, attributed: true, wantHandoff: true},
		{name: "unsampled trace removes client copies", sampled: false, attributed: true},
		{name: "no resolved identity removes client copies", sampled: true, attributed: false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			flags := trace.TraceFlags(0)
			if tc.sampled {
				flags = trace.FlagsSampled
			}
			ctx := trace.ContextWithSpanContext(context.Background(), spanContext(flags))
			if tc.attributed {
				ctx = tracing.BeginRequestAttribution(ctx, "")
				tracing.SetRequestAttribution(ctx, "agent-7", tracing.AttributionSourceAgentIdentity)
			}
			reqCtx := &RequestContext{
				TargetEndpoint: "1.2.3.4:8080",
				Request: &Request{Headers: map[string]string{
					tracing.FairnessIDHandoffHeader:     "forged",
					tracing.FairnessSourceHandoffHeader: tracing.AttributionSourceHeader,
				}},
				Response: &Response{},
			}

			mutation := (&StreamingServer{}).generateRequestHeaderResponse(ctx, reqCtx).
				GetRequestHeaders().GetResponse().GetHeaderMutation()

			gotSet := make(map[string][]string)
			for _, h := range mutation.GetSetHeaders() {
				gotSet[h.Header.Key] = append(gotSet[h.Header.Key], string(h.Header.RawValue))
			}
			if tc.wantHandoff {
				assert.Equal(t, []string{"agent-7"}, gotSet[tracing.FairnessIDHandoffHeader])
				assert.Equal(t, []string{tracing.AttributionSourceAgentIdentity}, gotSet[tracing.FairnessSourceHandoffHeader])
				assert.NotContains(t, mutation.GetRemoveHeaders(), tracing.FairnessIDHandoffHeader)
				assert.NotContains(t, mutation.GetRemoveHeaders(), tracing.FairnessSourceHandoffHeader)
				return
			}
			for _, h := range handoff {
				assert.NotContains(t, gotSet, h)
				assert.Contains(t, mutation.GetRemoveHeaders(), h)
			}
		})
	}
}

func TestGenerateRequestHeaderResponse_MergeMetadata(t *testing.T) {
	t.Parallel()

	server := &StreamingServer{}
	reqCtx := &RequestContext{
		TargetEndpoint: "1.2.3.4:8080",
		Request: &Request{
			Headers: make(map[string]string),
		},
		Response: &Response{
			DynamicMetadata: &structpb.Struct{
				Fields: map[string]*structpb.Value{
					"existing_namespace": {
						Kind: &structpb.Value_StructValue{
							StructValue: &structpb.Struct{
								Fields: map[string]*structpb.Value{
									"existing_key": {Kind: &structpb.Value_StringValue{StringValue: "existing_value"}},
								},
							},
						},
					},
				},
			},
		},
	}

	resp := server.generateRequestHeaderResponse(context.Background(), reqCtx)

	// Check that the existing metadata is preserved
	existingNamespace, ok := resp.DynamicMetadata.Fields["existing_namespace"]
	assert.True(t, ok, "Expected existing_namespace to be in DynamicMetadata")
	existingKey, ok := existingNamespace.GetStructValue().Fields["existing_key"]
	assert.True(t, ok, "Expected existing_key to be in existing_namespace")
	assert.Equal(t, "existing_value", existingKey.GetStringValue(), "Unexpected value for existing_key")

	// Check that the new metadata is added
	endpointNamespace, ok := resp.DynamicMetadata.Fields[metadata.DestinationEndpointNamespace]
	assert.True(t, ok, "Expected DestinationEndpointNamespace to be in DynamicMetadata")
	endpointKey, ok := endpointNamespace.GetStructValue().Fields[metadata.DestinationEndpointKey]
	assert.True(t, ok, "Expected DestinationEndpointKey to be in DestinationEndpointNamespace")
	assert.Equal(t, "1.2.3.4:8080", endpointKey.GetStringValue(), "Unexpected value for DestinationEndpointKey")
}

func TestGenerateRequestHeaderResponse_EndpointScores(t *testing.T) {
	t.Parallel()

	scores := map[string]float64{
		"1.2.3.4:8080": 0.91,
		"5.6.7.8:8080": 0.74,
	}

	tests := []struct {
		name               string
		emitEndpointScores bool
		targetScores       map[string]float64
		wantScores         map[string]float64
	}{
		{
			name:               "enabled with scores",
			emitEndpointScores: true,
			targetScores:       scores,
			wantScores:         scores,
		},
		{
			name:               "enabled without scores",
			emitEndpointScores: true,
		},
		{
			name:         "disabled with scores",
			targetScores: scores,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			server := &StreamingServer{}
			server.SetEmitEndpointScores(tc.emitEndpointScores)
			reqCtx := &RequestContext{
				TargetEndpoint:       "1.2.3.4:8080,5.6.7.8:8080",
				TargetEndpointScores: tc.targetScores,
				Request: &Request{
					Headers: make(map[string]string),
				},
				Response: &Response{},
			}

			resp := server.generateRequestHeaderResponse(context.Background(), reqCtx)

			endpointNamespace, ok := resp.DynamicMetadata.Fields[metadata.DestinationEndpointNamespace]
			assert.True(t, ok, "Expected DestinationEndpointNamespace to be in DynamicMetadata")
			endpointKey, ok := endpointNamespace.GetStructValue().Fields[metadata.DestinationEndpointKey]
			assert.True(t, ok, "Expected DestinationEndpointKey to be in DestinationEndpointNamespace")
			assert.Equal(t, "1.2.3.4:8080,5.6.7.8:8080", endpointKey.GetStringValue(), "Unexpected value for DestinationEndpointKey")

			scoresValue, ok := endpointNamespace.GetStructValue().Fields[metadata.DestinationEndpointScoresKey]
			if tc.wantScores == nil {
				assert.False(t, ok, "Expected DestinationEndpointScoresKey to be absent from DestinationEndpointNamespace")
				return
			}
			assert.True(t, ok, "Expected DestinationEndpointScoresKey to be in DestinationEndpointNamespace")
			gotScores := make(map[string]float64)
			for endpoint, score := range scoresValue.GetStructValue().Fields {
				gotScores[endpoint] = score.GetNumberValue()
			}
			assert.Equal(t, tc.wantScores, gotScores, "Unexpected values for DestinationEndpointScoresKey")
		})
	}
}

type emitScoresCapturingDirector struct {
	mockDirector
	seenEmitEndpointScores bool
	scores                 map[string]float64
}

func (d *emitScoresCapturingDirector) HandleRequest(_ context.Context, reqCtx *RequestContext, _ *fwkrequest.InferenceRequestBody) (*RequestContext, error) {
	d.seenEmitEndpointScores = reqCtx.EmitEndpointScores
	reqCtx.TargetEndpoint = "1.2.3.4:8080"
	if reqCtx.EmitEndpointScores {
		reqCtx.TargetEndpointScores = d.scores
	}
	return reqCtx, nil
}

func TestProcessPropagatesEmitEndpointScores(t *testing.T) {
	t.Parallel()

	scores := map[string]float64{
		"1.2.3.4:8080": 0.91,
		"5.6.7.8:8080": 0.74,
	}

	tests := []struct {
		name               string
		emitEndpointScores bool
	}{
		{
			name:               "disabled_by_default",
			emitEndpointScores: false,
		},
		{
			name:               "enabled",
			emitEndpointScores: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			ctx := log.IntoContext(t.Context(), logr.Discard())
			director := &emitScoresCapturingDirector{scores: scores}
			registry := parsing.NewParserRegistry([]fwkrh.Parser{passthrough.NewPassthroughParser()}, logr.Discard())
			server := NewStreamingServer(nil, director, registry, 0)
			if tc.emitEndpointScores {
				server.SetEmitEndpointScores(true)
			}

			srv := &replayProcessServer{
				ctx: ctx,
				reqs: []*extProcPb.ProcessingRequest{
					{Request: &extProcPb.ProcessingRequest_RequestHeaders{
						RequestHeaders: &extProcPb.HttpHeaders{
							Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
								{Key: ":method", RawValue: []byte("POST")},
								{Key: ":path", RawValue: []byte("/v1/chat/completions")},
							}},
						},
					}},
					{Request: &extProcPb.ProcessingRequest_RequestBody{
						RequestBody: &extProcPb.HttpBody{Body: []byte(`{"model":"m","prompt":"hi"}`), EndOfStream: true},
					}},
				},
			}

			require.NoError(t, server.Process(srv))
			assert.Equal(t, tc.emitEndpointScores, director.seenEmitEndpointScores, "reqCtx.EmitEndpointScores mismatch")

			require.NotEmpty(t, srv.sentResponses)
			endpointNamespace, ok := srv.sentResponses[0].GetDynamicMetadata().GetFields()[metadata.DestinationEndpointNamespace]
			require.True(t, ok, "expected DestinationEndpointNamespace in DynamicMetadata")
			scoresValue, hasScores := endpointNamespace.GetStructValue().GetFields()[metadata.DestinationEndpointScoresKey]
			if !tc.emitEndpointScores {
				assert.False(t, hasScores, "expected DestinationEndpointScoresKey to be absent when disabled")
				return
			}
			require.True(t, hasScores, "expected DestinationEndpointScoresKey when enabled")
			gotScores := make(map[string]float64, len(scoresValue.GetStructValue().GetFields()))
			for ep, val := range scoresValue.GetStructValue().GetFields() {
				gotScores[ep] = val.GetNumberValue()
			}
			assert.Equal(t, scores, gotScores)
		})
	}
}

func TestGenerateRequestHeaderResponse_RemovesUnsetRoutingHeaders(t *testing.T) {
	t.Parallel()

	// Every spelling Envoy must strip, deprecated aliases included: a client
	// supplying either name must not reach the sidecar.
	canonical := []string{
		routing.PrefillEndpointHeader,
		routing.KVCachePrefillHeader,
		routing.KVCacheSourceHeader,
		routing.LegacyKVCacheSourceHeaders[0],
		routing.LegacyKVCacheSourceHeaders[1],
		routing.PrefillDataParallelRankHeader,
		routing.EncoderEndpointsHeader,
		routing.DataParallelEndpointHeader,
		routing.EndpointPinHeader,
	}
	allRoutingHeaders := make([]string, 0, 2*len(canonical))
	for _, h := range canonical {
		allRoutingHeaders = append(allRoutingHeaders, routing.HeaderNames(h)...)
	}

	tests := []struct {
		name        string
		headers     map[string]string
		wantSet     map[string]string
		wantRemoved []string
	}{
		{
			name:        "decode-only removes every routing header",
			headers:     map[string]string{},
			wantRemoved: allRoutingHeaders,
		},
		{
			// The disagg handler writes both spellings (routing.SetRoutingHeader), so
			// a sidecar on either side of the rename reads a prefill target.
			name: "prefill selected sets both spellings and removes the rest",
			headers: map[string]string{
				routing.PrefillEndpointHeader:       "10.0.0.1:8000",
				routing.LegacyPrefillEndpointHeader: "10.0.0.1:8000",
			},
			wantSet: map[string]string{
				routing.PrefillEndpointHeader:       "10.0.0.1:8000",
				routing.LegacyPrefillEndpointHeader: "10.0.0.1:8000",
			},
			wantRemoved: []string{
				routing.PrefillDataParallelRankHeader,
				routing.EncoderEndpointsHeader,
				routing.LegacyEncoderEndpointsHeader,
				routing.DataParallelEndpointHeader,
				routing.KVCachePrefillHeader,
				routing.KVCacheSourceHeader,
				routing.LegacyKVCacheSourceHeaders[0],
				routing.LegacyKVCacheSourceHeaders[1],
				routing.EndpointPinHeader,
			},
		},
		{
			name: "prefill rank is set with its prefill target",
			headers: map[string]string{
				routing.PrefillEndpointHeader:         "10.0.0.1:8000",
				routing.LegacyPrefillEndpointHeader:   "10.0.0.1:8000",
				routing.PrefillDataParallelRankHeader: "1",
			},
			wantSet: map[string]string{
				routing.PrefillEndpointHeader:         "10.0.0.1:8000",
				routing.LegacyPrefillEndpointHeader:   "10.0.0.1:8000",
				routing.PrefillDataParallelRankHeader: "1",
			},
			wantRemoved: []string{
				routing.EncoderEndpointsHeader,
				routing.LegacyEncoderEndpointsHeader,
				routing.DataParallelEndpointHeader,
				routing.KVCachePrefillHeader,
				routing.KVCacheSourceHeader,
				routing.LegacyKVCacheSourceHeaders[0],
				routing.LegacyKVCacheSourceHeaders[1],
				routing.EndpointPinHeader,
			},
		},
		{
			// An older EPP in a mixed fleet, or a hand-set legacy value: the canonical
			// spelling is unset and must still be stripped.
			name:    "legacy spelling only still strips the canonical name",
			headers: map[string]string{routing.LegacyPrefillEndpointHeader: "10.0.0.1:8000"},
			wantSet: map[string]string{routing.LegacyPrefillEndpointHeader: "10.0.0.1:8000"},
			wantRemoved: []string{
				routing.PrefillEndpointHeader,
				routing.PrefillDataParallelRankHeader,
				routing.EncoderEndpointsHeader,
				routing.LegacyEncoderEndpointsHeader,
				routing.DataParallelEndpointHeader,
				routing.KVCachePrefillHeader,
				routing.KVCacheSourceHeader,
				routing.LegacyKVCacheSourceHeaders[0],
				routing.LegacyKVCacheSourceHeaders[1],
				routing.EndpointPinHeader,
			},
		},
		{
			// The screener reads the client pin, so it stays on the request;
			// the model server must not see it.
			name:        "a client pin is removed and not set",
			headers:     map[string]string{routing.EndpointPinHeader: "10.0.0.1:8000"},
			wantRemoved: allRoutingHeaders,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			server := &StreamingServer{}
			reqCtx := &RequestContext{
				TargetEndpoint: "1.2.3.4:8080",
				Request:        &Request{Headers: tc.headers},
				Response:       &Response{},
			}

			mutation := server.generateRequestHeaderResponse(context.Background(), reqCtx).
				GetRequestHeaders().GetResponse().GetHeaderMutation()

			gotSet := make(map[string]string)
			for _, h := range mutation.GetSetHeaders() {
				gotSet[h.Header.Key] = string(h.Header.RawValue)
			}
			for k, v := range tc.wantSet {
				assert.Equal(t, v, gotSet[k])
			}
			// The context carries no trace, so client copies of the attribution
			// handoff and the trace headers are removed too.
			wantRemoved := slices.Concat(tc.wantRemoved, clientControlHeaders,
				[]string{tracing.FairnessIDHandoffHeader, tracing.FairnessSourceHandoffHeader},
				sets.List(request.CallerAuthHeaders),
				sets.List(request.TracePropagationHeaders),
				reqcommon.SGLangOverrideHeaderKeys)
			assert.ElementsMatch(t, wantRemoved, mutation.GetRemoveHeaders())
		})
	}
}

// clientControlHeaders are the input control and output injection names,
// aliases included, that generateHeaders leaves unset on an unsampled request.
var clientControlHeaders = sets.List(request.InputControlHeaders.
	Union(request.OutputInjectionHeaders).
	Difference(sets.New(
		metadata.DestinationEndpointKey,
		tracing.FairnessIDHandoffHeader,
		tracing.FairnessSourceHandoffHeader,
	)))

// Envoy keeps a client header unless the mutation removes it, so a client copy
// of a control or injection name reaches the model server unless it is listed
// in RemoveHeaders.
func TestGenerateRequestHeaderResponse_RemovesClientControlHeaders(t *testing.T) {
	t.Parallel()

	headers := map[string]string{metadata.DestinationEndpointKey: "9.9.9.9:1"}
	for _, h := range clientControlHeaders {
		headers[h] = "client-value"
	}
	reqCtx := &RequestContext{
		TargetEndpoint: "1.2.3.4:8080",
		Request:        &Request{Headers: headers},
		Response:       &Response{},
	}

	mutation := (&StreamingServer{}).generateRequestHeaderResponse(context.Background(), reqCtx).
		GetRequestHeaders().GetResponse().GetHeaderMutation()

	gotSet := make(map[string]string)
	for _, h := range mutation.GetSetHeaders() {
		gotSet[h.Header.Key] = string(h.Header.RawValue)
	}
	for _, h := range clientControlHeaders {
		assert.Contains(t, mutation.GetRemoveHeaders(), h)
		assert.NotContains(t, gotSet, h)
	}
	// EPP replaces the client's destination, so the name is set and not removed.
	assert.Equal(t, "1.2.3.4:8080", gotSet[metadata.DestinationEndpointKey])
	assert.NotContains(t, mutation.GetRemoveHeaders(), metadata.DestinationEndpointKey)
}

// Envoy forwards a client header unless remove_headers lists it, so a header a
// plugin deletes from the request must be listed there.
func TestGenerateRequestHeaderResponse_RemovesDeletedClientHeaders(t *testing.T) {
	t.Parallel()

	// The context is unsampled and no plugin set a routing header.
	baseRemoved := sets.List(eppOwnedHeaders.Difference(sets.New(metadata.DestinationEndpointKey)))

	tests := []struct {
		name        string
		deleted     []string
		wantRemoved []string
	}{
		{
			name:        "no header deleted",
			wantRemoved: baseRemoved,
		},
		{
			name:        "a deleted client header is removed",
			deleted:     []string{"x-llm-d-lane"},
			wantRemoved: slices.Concat(baseRemoved, []string{"x-llm-d-lane"}),
		},
		{
			// EPP sets the destination; only the system-owned guard keeps
			// content-length out.
			name:        "deleted system-owned headers are not added to remove_headers",
			deleted:     []string{metadata.DestinationEndpointKey, "content-length"},
			wantRemoved: baseRemoved,
		},
		{
			name:        "a deleted pseudo-header or host is not removed",
			deleted:     []string{":authority", "host"},
			wantRemoved: baseRemoved,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			server := &StreamingServer{}
			reqCtx := &RequestContext{
				Request:  &Request{Headers: make(map[string]string)},
				Response: &Response{},
			}
			req := &extProcPb.ProcessingRequest_RequestHeaders{
				RequestHeaders: &extProcPb.HttpHeaders{
					Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
						{Key: "X-LLM-D-Lane", Value: "client-chosen-lane"},
						{Key: "x-keep", Value: "kept"},
						{Key: metadata.DestinationEndpointKey, Value: "9.9.9.9:1"},
						{Key: "content-length", Value: "42"},
						{Key: ":authority", Value: "gw.example.com"},
						{Key: "host", Value: "gw.example.com"},
					}},
				},
			}
			require.NoError(t, server.HandleRequestHeaders(context.Background(), reqCtx, req))
			for _, h := range tc.deleted {
				delete(reqCtx.Request.Headers, h)
			}
			reqCtx.TargetEndpoint = "1.2.3.4:8080"

			mutation := server.generateRequestHeaderResponse(context.Background(), reqCtx).
				GetRequestHeaders().GetResponse().GetHeaderMutation()

			gotSet := make(map[string]string)
			for _, h := range mutation.GetSetHeaders() {
				gotSet[h.Header.Key] = string(h.Header.RawValue)
			}
			assert.NotContains(t, gotSet, "x-keep", "unchanged client header must not be echoed")
			assert.NotContains(t, mutation.GetRemoveHeaders(), "x-keep", "kept client header must not be removed")
			assert.Equal(t, "1.2.3.4:8080", gotSet[metadata.DestinationEndpointKey])
			for _, h := range tc.deleted {
				if h != metadata.DestinationEndpointKey {
					assert.NotContains(t, gotSet, h)
				}
			}
			assert.ElementsMatch(t, tc.wantRemoved, mutation.GetRemoveHeaders())
		})
	}
}

func TestFallbackToRandomEndpoint(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name               string
		endpoint           *datalayer.EndpointMetadata
		requestSize        int
		wantTargetEndpoint string
		wantBodyRespLen    int
	}{
		{
			name: "IPv4 endpoint without body",
			endpoint: &datalayer.EndpointMetadata{
				Address: "1.2.3.4",
				Port:    "80",
			},
			requestSize:        0,
			wantTargetEndpoint: "1.2.3.4:80",
			wantBodyRespLen:    0,
		},
		{
			name: "IPv6 endpoint without body",
			endpoint: &datalayer.EndpointMetadata{
				Address: "fd99:0:0:8::bec5",
				Port:    "8000",
			},
			requestSize:        0,
			wantTargetEndpoint: "[fd99:0:0:8::bec5]:8000",
			wantBodyRespLen:    0,
		},
		{
			name: "With body",
			endpoint: &datalayer.EndpointMetadata{
				Address: "1.2.3.4",
				Port:    "80",
			},
			requestSize:        9,
			wantTargetEndpoint: "1.2.3.4:80",
			wantBodyRespLen:    1,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			server := &StreamingServer{
				director: &mockDirectorRequest{endpoint: tc.endpoint},
			}
			reqCtx := &RequestContext{
				Request:  &Request{Headers: make(map[string]string), RawBody: []byte("test body")},
				Response: &Response{Headers: make(map[string]string)},
			}

			err := server.fallbackToRandomEndpoint(context.Background(), reqCtx, tc.requestSize)
			assert.NoError(t, err)
			assert.Equal(t, tc.wantTargetEndpoint, reqCtx.TargetEndpoint)

			if tc.wantBodyRespLen > 0 {
				assert.NotNil(t, reqCtx.reqBodyResp)
				assert.Len(t, reqCtx.reqBodyResp, tc.wantBodyRespLen)
				bodyResp := reqCtx.reqBodyResp[0].GetRequestBody().GetResponse()
				assert.NotNil(t, bodyResp.BodyMutation)
				streamedResp := bodyResp.BodyMutation.GetStreamedResponse()
				assert.NotNil(t, streamedResp)
				assert.Equal(t, []byte("test body"), streamedResp.Body)
			} else {
				assert.Nil(t, reqCtx.reqBodyResp)
			}
		})
	}
}

func TestFallbackToRandomEndpointWithoutEndpoints(t *testing.T) {
	t.Parallel()

	server := &StreamingServer{director: &emptyPoolDirector{}}
	reqCtx := &RequestContext{
		Request:  &Request{Headers: make(map[string]string)},
		Response: &Response{Headers: make(map[string]string)},
	}

	err := server.fallbackToRandomEndpoint(context.Background(), reqCtx, 0)
	var epErr errcommon.Error
	require.ErrorAs(t, err, &epErr)
	assert.Equal(t, errcommon.ServiceUnavailable, epErr.Code)
	assert.Equal(t, string(errcommon.RequestDroppedReasonNoEndpoints), epErr.Headers[errcommon.RequestDroppedReasonHeaderKey])
}

func TestFallbackToEndpoint_DataParallelRankHeader(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name     string
		endpoint *datalayer.EndpointMetadata
		wantRank string
		wantSet  bool
	}{
		{
			name: "rank endpoint sets x-data-parallel-rank",
			endpoint: &datalayer.EndpointMetadata{
				Address:      "10.0.0.1",
				Port:         "8000",
				RankIndex:    3,
				RankByHeader: true,
			},
			wantRank: "3",
			wantSet:  true,
		},
		{
			// A port of a multi-port pod has a RankIndex and no marker.
			name: "endpoint without the marker leaves x-data-parallel-rank unset",
			endpoint: &datalayer.EndpointMetadata{
				Address:   "10.0.0.1",
				Port:      "8001",
				RankIndex: 1,
			},
			wantSet: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			server := &StreamingServer{
				director: &mockDirectorRequest{endpoint: tc.endpoint},
			}
			reqCtx := &RequestContext{
				Request:  &Request{Headers: make(map[string]string)},
				Response: &Response{Headers: make(map[string]string)},
			}

			require.NoError(t, server.fallbackToRandomEndpoint(context.Background(), reqCtx, 0))
			mutation := reqCtx.reqHeaderResp.GetRequestHeaders().GetResponse().GetHeaderMutation()
			require.NotNil(t, mutation)

			var gotRank string
			var found bool
			for _, h := range mutation.GetSetHeaders() {
				if h.GetHeader().GetKey() == routing.DataParallelRankHeader {
					gotRank = string(h.GetHeader().GetRawValue())
					found = true
				}
			}
			assert.Equal(t, tc.wantSet, found)
			if tc.wantSet {
				assert.Equal(t, tc.wantRank, gotRank)
			}
		})
	}
}

type emptyPoolDirector struct {
	Director
}

func (*emptyPoolDirector) GetRandomEndpoint() *datalayer.EndpointMetadata {
	return nil
}

func (*emptyPoolDirector) HandleRequest(_ context.Context, reqCtx *RequestContext, _ *fwkrequest.InferenceRequestBody) (*RequestContext, error) {
	return reqCtx, errcommon.Error{
		Code:    errcommon.ServiceUnavailable,
		Msg:     "no pods available in datastore",
		Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonNoEndpoints)},
	}
}

func headersFrame(headers map[string]string) *extProcPb.ProcessingRequest_RequestHeaders {
	hv := make([]*configPb.HeaderValue, 0, len(headers))
	for k, v := range headers {
		hv = append(hv, &configPb.HeaderValue{Key: k, Value: v})
	}
	return &extProcPb.ProcessingRequest_RequestHeaders{
		RequestHeaders: &extProcPb.HttpHeaders{Headers: &configPb.HeaderMap{Headers: hv}},
	}
}

func TestIsWebSocketUpgrade(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name    string
		headers map[string]string
		want    bool
	}{
		{
			name:    "canonical upgrade",
			headers: map[string]string{"connection": "Upgrade", "upgrade": "websocket"},
			want:    true,
		},
		{
			name:    "case-insensitive values and token list",
			headers: map[string]string{"Connection": "keep-alive, UPGRADE", "Upgrade": "WebSocket"},
			want:    true,
		},
		{
			name:    "missing connection header",
			headers: map[string]string{"upgrade": "websocket"},
			want:    false,
		},
		{
			name:    "missing upgrade header",
			headers: map[string]string{"connection": "Upgrade"},
			want:    false,
		},
		{
			name:    "non-websocket upgrade",
			headers: map[string]string{"connection": "Upgrade", "upgrade": "h2c"},
			want:    false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			r := &Request{}
			var in inboundRequest
			in.populate(r, headersFrame(tc.headers))
			assert.Equal(t, tc.want, in.webSocketUpgrade)
		})
	}
}

func TestHandleRequestHeadersRejectsNonGetWebSocketUpgrade(t *testing.T) {
	t.Parallel()

	server := &StreamingServer{director: &mockDirectorRequest{}}
	reqCtx := &RequestContext{
		Request:  &Request{Headers: make(map[string]string)},
		Response: &Response{Headers: make(map[string]string)},
	}

	err := server.HandleRequestHeaders(context.Background(), reqCtx, headersFrame(map[string]string{
		":method":    http.MethodPost,
		"connection": "Upgrade",
		"upgrade":    "websocket",
	}))

	assert.Equal(t, errcommon.BadRequest, errcommon.CanonicalCode(err))
	assert.Empty(t, reqCtx.TargetEndpoint)
}

func grpcTestRegistry(t *testing.T) *parsing.ParserRegistry {
	t.Helper()
	registry := parsing.NewParserRegistry([]fwkrh.Parser{
		vllminference.NewVllmInferenceParser(), anthropic.NewAnthropicParser(), passthrough.NewPassthroughParser(),
	}, logr.Discard())
	methods, err := reqcommon.NewGRPCMethodAllowlist([]string{"/vllm.Control/GetModelInfo"})
	require.NoError(t, err)
	registry.SetGRPCMethodAllowlist(methods)
	return registry
}

func TestHandleRequestHeadersAcceptsClientHTTPPaths(t *testing.T) {
	registry := parsing.NewParserRegistry([]fwkrh.Parser{
		anthropic.NewAnthropicParser(), passthrough.NewPassthroughParser(),
	}, logr.Discard())
	paths, err := reqcommon.NewHTTPPathAllowlist([]string{"/v1/example"})
	require.NoError(t, err)
	registry.SetHTTPPathAllowlist(paths)
	server := &StreamingServer{director: &mockDirectorRequest{}, parserRegistry: registry}
	for _, path := range []string{"/provider/v1/messages", "/v1/videos/job/content", "/v1/example?model=m"} {
		reqCtx := &RequestContext{Request: &Request{}, Response: &Response{}}
		req := headersFrame(map[string]string{":method": http.MethodPost, ":path": path})
		require.NoError(t, server.HandleRequestHeaders(t.Context(), reqCtx, req), "path %q", path)
	}
}

func TestHandleRequestHeadersRejectsDisallowedHTTPPath(t *testing.T) {
	t.Parallel()
	for _, tt := range []struct {
		name        string
		path        string
		endOfStream bool
		upgrade     bool
	}{
		{name: "unknown", path: "/v1/unknown"},
		{name: "bodyless", path: "/health_generate", endOfStream: true},
		{name: "non_client", path: "/metrics"},
		{name: "upgrade", path: "/operator", upgrade: true},
		{name: "invalid_prefix", path: "/../v1/messages"},
		{name: "extra_video_segment", path: "/v1/videos/job/other"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			registry := parsing.NewParserRegistry([]fwkrh.Parser{
				anthropic.NewAnthropicParser(), passthrough.NewPassthroughParser(),
			}, logr.Discard())
			server := &StreamingServer{director: &mockDirectorRequest{}, parserRegistry: registry}
			reqCtx := &RequestContext{Request: &Request{}, Response: &Response{}}
			headers := map[string]string{":method": http.MethodGet, ":path": tt.path}
			if tt.upgrade {
				headers["connection"] = "upgrade"
				headers["upgrade"] = "websocket"
			}
			req := headersFrame(headers)
			req.RequestHeaders.EndOfStream = tt.endOfStream
			err := server.HandleRequestHeaders(t.Context(), reqCtx, req)
			require.Equal(t, errcommon.Forbidden, errcommon.CanonicalCode(err))
			require.Empty(t, reqCtx.TargetEndpoint)
		})
	}
}

func TestHandleRequestHeadersRejectsDisallowedGRPCMethod(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name        string
		path        string
		contentType string
		te          string
		endOfStream bool
	}{
		{name: "control_method", path: "/vllm.Control/Shutdown", contentType: "application/grpc"},
		{name: "control_method_with_proto_subtype", path: "/vllm.Control/LoadLora", contentType: "application/grpc+proto"},
		{name: "control_method_without_a_body", path: "/vllm.Control/Shutdown", contentType: "application/grpc", endOfStream: true},
		{name: "control_method_with_a_query", path: "/vllm.Control/Shutdown?x=1", contentType: "application/grpc"},
		{name: "unknown_service", path: "/sglang.api.v1.SglangService/Abort", contentType: "application/grpc"},
		{name: "te_trailers_without_content_type", path: "/vllm.Control/Shutdown", te: "trailers"},
		{name: "te_trailers_with_text_plain", path: "/vllm.Control/Shutdown", contentType: "text/plain", te: "trailers"},
		{name: "te_trailers_with_json", path: "/vllm.Control/Shutdown", contentType: "application/json", te: "trailers"},
		{name: "te_trailers_with_grpc_web", path: "/vllm.Control/Shutdown", contentType: "application/grpc-web", te: "trailers"},
		{name: "te_trailers_in_multi_token_header", path: "/vllm.Control/Shutdown", contentType: "text/plain", te: "gzip, TRAILERS;q=1"},
		{name: "te_trailers_with_query", path: "/vllm.Control/Shutdown?x=1", te: "trailers"},
		{name: "prefixed_control_method_with_te_trailers", path: "/openai/vllm.Control/Shutdown", contentType: "text/plain", te: "trailers"},
		{name: "unqualified_path_with_grpc_content_type", path: "/v1/models", contentType: "application/grpc"},
		{name: "http_parser_claim_with_grpc_content_type", path: "/v1/messages", contentType: "application/grpc"},
		{name: "non_literal_path_with_grpc_content_type", path: "/../v1/messages", contentType: "application/grpc", endOfStream: true},
		{name: "non_literal_path_with_te_trailers", path: "/../a.v1/messages", te: "trailers", endOfStream: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			server := &StreamingServer{director: &mockDirectorRequest{}, parserRegistry: grpcTestRegistry(t)}
			reqCtx := &RequestContext{
				Request:  &Request{Headers: make(map[string]string)},
				Response: &Response{Headers: make(map[string]string)},
			}
			headers := map[string]string{":method": http.MethodPost, ":path": tt.path}
			if tt.contentType != "" {
				headers["content-type"] = tt.contentType
			}
			if tt.te != "" {
				headers["te"] = tt.te
			}
			req := headersFrame(headers)
			req.RequestHeaders.EndOfStream = tt.endOfStream

			err := server.HandleRequestHeaders(context.Background(), reqCtx, req)

			assert.Equal(t, errcommon.Forbidden, errcommon.CanonicalCode(err))
			assert.Empty(t, reqCtx.TargetEndpoint)
		})
	}

	t.Run("duplicate_content_type_lines", func(t *testing.T) {
		t.Parallel()
		server := &StreamingServer{director: &mockDirectorRequest{}, parserRegistry: grpcTestRegistry(t)}
		reqCtx := &RequestContext{
			Request:  &Request{Headers: make(map[string]string)},
			Response: &Response{Headers: make(map[string]string)},
		}
		req := headersFrameLines(
			[2]string{":method", http.MethodPost},
			[2]string{":path", "/vllm.Control/Shutdown"},
			[2]string{"content-type", "text/plain"},
			[2]string{"content-type", "application/grpc"},
		)

		err := server.HandleRequestHeaders(context.Background(), reqCtx, req)

		assert.Equal(t, errcommon.Forbidden, errcommon.CanonicalCode(err))
		assert.Empty(t, reqCtx.TargetEndpoint)
	})

	t.Run("duplicate_te_lines", func(t *testing.T) {
		t.Parallel()
		server := &StreamingServer{director: &mockDirectorRequest{}, parserRegistry: grpcTestRegistry(t)}
		reqCtx := &RequestContext{
			Request:  &Request{Headers: make(map[string]string)},
			Response: &Response{Headers: make(map[string]string)},
		}
		req := headersFrameLines(
			[2]string{":method", http.MethodPost},
			[2]string{":path", "/vllm.Control/Shutdown"},
			[2]string{"content-type", "text/plain"},
			[2]string{"te", "gzip"},
			[2]string{"te", "trailers"},
		)

		err := server.HandleRequestHeaders(context.Background(), reqCtx, req)

		assert.Equal(t, errcommon.Forbidden, errcommon.CanonicalCode(err))
		assert.Empty(t, reqCtx.TargetEndpoint)
	})

	t.Run("te_before_grpc_content_type_on_unqualified_path", func(t *testing.T) {
		t.Parallel()
		server := &StreamingServer{director: &mockDirectorRequest{}, parserRegistry: grpcTestRegistry(t)}
		reqCtx := &RequestContext{
			Request:  &Request{Headers: make(map[string]string)},
			Response: &Response{Headers: make(map[string]string)},
		}
		req := headersFrameLines(
			[2]string{":method", http.MethodPost},
			[2]string{":path", "/v1/models"},
			[2]string{"te", "trailers"},
			[2]string{"content-type", "application/grpc"},
		)

		err := server.HandleRequestHeaders(context.Background(), reqCtx, req)

		assert.Equal(t, errcommon.Forbidden, errcommon.CanonicalCode(err))
		assert.Empty(t, reqCtx.TargetEndpoint)
	})

	t.Run("nil_parser_registry_fails_closed", func(t *testing.T) {
		t.Parallel()
		server := &StreamingServer{director: &mockDirectorRequest{}}
		reqCtx := &RequestContext{
			Request:  &Request{Headers: make(map[string]string)},
			Response: &Response{Headers: make(map[string]string)},
		}
		req := headersFrame(map[string]string{
			":method": http.MethodPost, ":path": "/vllm.Control/Shutdown", "content-type": "application/grpc",
		})

		err := server.HandleRequestHeaders(context.Background(), reqCtx, req)

		assert.Equal(t, errcommon.Forbidden, errcommon.CanonicalCode(err))
		assert.Empty(t, reqCtx.TargetEndpoint)
	})
}

func TestHandleRequestHeadersAcceptsAllowedGRPCMethod(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name        string
		path        string
		contentType string
		te          string
	}{
		{name: "method_that_a_parser_claims", path: "/vllm.Inference/GenerateStream", contentType: "application/grpc"},
		{name: "prefixed_method_with_te_trailers", path: "/proxy/vllm.Inference/GenerateStream", te: "trailers"},
		{name: "health_check", path: "/grpc.health.v1.Health/Check", contentType: "application/grpc"},
		{name: "health_check_with_te_trailers_only", path: "/grpc.health.v1.Health/Check", te: "trailers"},
		{name: "configured_method", path: "/vllm.Control/GetModelInfo", contentType: "application/grpc"},
		{name: "http_path_without_a_parser", path: "/v1/models", contentType: "application/json"},
		{name: "http_request_with_non_trailers_te", path: "/v1/models", contentType: "application/json", te: "gzip"},
		{name: "http_models_with_te_trailers", path: "/v1/models", te: "trailers"},
		{name: "prefixed_http_models_with_te_trailers", path: "/openai/v1/models", te: "trailers"},
		{name: "http_model_id_with_dot_and_te_trailers", path: "/v1/models/gpt-4.1", te: "trailers"},
		{name: "http_embeddings_with_te_trailers", path: "/v1/embeddings", contentType: "application/json", te: "trailers"},
		{name: "http_request_without_a_content_type", path: "/health", contentType: ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			server := &StreamingServer{director: &mockDirectorRequest{}, parserRegistry: grpcTestRegistry(t)}
			reqCtx := &RequestContext{
				Request:  &Request{Headers: make(map[string]string)},
				Response: &Response{Headers: make(map[string]string)},
			}
			headers := map[string]string{
				":method": http.MethodPost, ":path": tt.path, "content-type": tt.contentType,
			}
			if tt.te != "" {
				headers["te"] = tt.te
			}

			err := server.HandleRequestHeaders(context.Background(), reqCtx, headersFrame(headers))

			require.NoError(t, err)
			assert.Equal(t, tt.path, reqCtx.Request.Headers[":path"])
		})
	}
}

func TestHandleRequestHeadersResponderAnswersModelsGetWithTETrailers(t *testing.T) {
	t.Parallel()

	responder := &testResponder{response: &fwkrh.LocalResponse{
		StatusCode: http.StatusOK,
		Headers:    map[string]string{"content-type": "application/json"},
		Body:       []byte(`{"object":"list"}`),
	}}
	server := NewStreamingServer(&responderTestDatastore{}, &mockDirector{}, grpcTestRegistry(t), 0)
	server.SetResponders([]fwkrh.Responder{responder})
	reqCtx := newResponderRequestContext()
	req := headersFrame(map[string]string{
		":method": http.MethodGet,
		":path":   reqcommon.PathModels,
		"te":      "trailers",
	})
	req.RequestHeaders.EndOfStream = true

	err := server.HandleRequestHeaders(context.Background(), reqCtx, req)

	require.NoError(t, err)
	assert.Equal(t, 1, responder.calls)
	assert.Equal(t, requestAnsweredLocal, reqCtx.requestState)
	require.NotNil(t, reqCtx.localResp)
	assert.Equal(t, envoyTypePb.StatusCode_OK, reqCtx.localResp.GetImmediateResponse().GetStatus().GetCode())
}

// The non-GET upgrade rejection returns before the header copy loop, so the
// reply's id must come from the RequestHeaders branch of Process.
func TestProcessEarlyRejectionCarriesRequestID(t *testing.T) {
	tests := []struct {
		name      string
		requestID string
		wantID    string
	}{
		{name: "client_id", requestID: "client-id", wantID: `client-id`},
		{name: "omitted_header", wantID: `[0-9a-f-]{36}`},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			headers := map[string]string{
				":method":    http.MethodPost,
				":path":      "/v1/realtime",
				"connection": "Upgrade",
				"upgrade":    "websocket",
			}
			if tt.requestID != "" {
				headers[reqcommon.RequestIDHeaderKey] = tt.requestID
			}
			srv := &replayProcessServer{ctx: context.Background(), reqs: []*extProcPb.ProcessingRequest{{Request: headersFrame(headers)}}}
			server := NewStreamingServer(nil, &mockDirectorRequest{}, nil, 0)

			require.NoError(t, server.Process(srv))

			require.Len(t, srv.sentResponses, 1)
			resp := srv.sentResponses[0].GetImmediateResponse()
			require.Equal(t, envoyTypePb.StatusCode_BadRequest, resp.GetStatus().GetCode())
			assert.Regexp(t, `WebSocket upgrade requires the GET method \(request_id: `+tt.wantID+`\)`, string(resp.GetBody()))
		})
	}
}

func headersFrameLines(lines ...[2]string) *extProcPb.ProcessingRequest_RequestHeaders {
	hv := make([]*configPb.HeaderValue, 0, len(lines))
	for _, l := range lines {
		hv = append(hv, &configPb.HeaderValue{Key: l[0], Value: l[1]})
	}
	return &extProcPb.ProcessingRequest_RequestHeaders{
		RequestHeaders: &extProcPb.HttpHeaders{Headers: &configPb.HeaderMap{Headers: hv}},
	}
}

func TestIsWebSocketUpgradeMultiLineHeaders(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name  string
		lines [][2]string
		want  bool
	}{
		{
			name: "upgrade token on the second Connection line",
			lines: [][2]string{
				{"Connection", "keep-alive"},
				{"Connection", "Upgrade"},
				{"Upgrade", "websocket"},
			},
			want: true,
		},
		{
			name: "websocket on the second Upgrade line",
			lines: [][2]string{
				{"Upgrade", "h2c"},
				{"Upgrade", "websocket"},
				{"Connection", "Upgrade"},
			},
			want: true,
		},
		{
			name: "no upgrade token on any Connection line",
			lines: [][2]string{
				{"Connection", "keep-alive"},
				{"Connection", "close"},
				{"Upgrade", "websocket"},
			},
			want: false,
		},
		{
			name: "upgrade token without a websocket Upgrade line",
			lines: [][2]string{
				{"Connection", "Upgrade"},
				{"Upgrade", "h2c"},
			},
			want: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			r := &Request{}
			var in inboundRequest
			in.populate(r, headersFrameLines(tc.lines...))
			assert.Equal(t, tc.want, in.webSocketUpgrade)
		})
	}
}

func TestHandleRequestHeaders_WebSocketUpgradeRoutesThroughDirector(t *testing.T) {
	t.Parallel()

	director := &schedulingDirector{}
	server := &StreamingServer{director: director}
	reqCtx := &RequestContext{
		Request:  &Request{Headers: make(map[string]string)},
		Response: &Response{Headers: make(map[string]string)},
	}

	err := server.HandleRequestHeaders(context.Background(), reqCtx, headersFrame(map[string]string{
		":method":    http.MethodGet,
		"connection": "Upgrade",
		"upgrade":    "websocket",
	}))

	require.NoError(t, err)
	assert.Equal(t, "1.2.3.4:80", reqCtx.TargetEndpoint,
		"an upgrade must route through the Director's scheduling pipeline, not a random pick")
	assert.Equal(t, requestResponseProcessingSkipped, reqCtx.requestState)
	require.NotNil(t, reqCtx.reqHeaderResp, "the upgrade must answer with a header response")
	assert.Equal(t, 1, director.handleRequestCalls, "the Director must schedule the upgrade exactly once")
}

func TestHandleRequestHeaders_WebSocketUpgradeResolvesModelFromPathQuery(t *testing.T) {
	t.Parallel()

	director := &schedulingDirector{}
	server := &StreamingServer{director: director}
	reqCtx := &RequestContext{
		Request:  &Request{Headers: make(map[string]string)},
		Response: &Response{Headers: make(map[string]string)},
	}

	err := server.HandleRequestHeaders(context.Background(), reqCtx, headersFrame(map[string]string{
		":method":    http.MethodGet,
		":path":      "/v1/realtime?model=Qwen%2FQwen3-Omni-30B-A3B-Instruct&duplex=1",
		"connection": "Upgrade",
		"upgrade":    "websocket",
	}))

	require.NoError(t, err)
	require.NotNil(t, director.handleRequestBody)
	assert.Equal(t, "Qwen/Qwen3-Omni-30B-A3B-Instruct", director.handleRequestBody.Model,
		"the upgrade has no body, so the model must come from the ?model= path query")
}

func TestHandleRequestHeaders_WebSocketUpgradeKeepsRewriteTargetOutOfIncomingModel(t *testing.T) {
	t.Parallel()

	director := &schedulingDirector{}
	server := &StreamingServer{director: director}
	reqCtx := &RequestContext{
		Request:  &Request{Headers: make(map[string]string)},
		Response: &Response{Headers: make(map[string]string)},
	}

	err := server.HandleRequestHeaders(context.Background(), reqCtx, headersFrame(map[string]string{
		":method":                    http.MethodGet,
		":path":                      "/v1/realtime?model=client-facing-model&duplex=1",
		metadata.ModelNameRewriteKey: "rewrite-target-model",
		"connection":                 "Upgrade",
		"upgrade":                    "websocket",
	}))

	require.NoError(t, err)
	require.NotNil(t, director.handleRequestBody)
	assert.Equal(t, "client-facing-model", director.handleRequestBody.Model,
		"the rewrite header names the target; the client-facing model must come from the query")
	assert.Equal(t, "rewrite-target-model", reqCtx.TargetModelName,
		"the rewrite header stays the target, so the request counter keeps both labels like the body path")
}

func TestHandleRequestHeaders_WebSocketUpgradeWithoutEndpoints(t *testing.T) {
	t.Parallel()

	server := &StreamingServer{director: &emptyPoolDirector{}}
	reqCtx := &RequestContext{
		Request:  &Request{Headers: make(map[string]string)},
		Response: &Response{Headers: make(map[string]string)},
	}

	err := server.HandleRequestHeaders(context.Background(), reqCtx, headersFrame(map[string]string{
		":method":    http.MethodGet,
		"connection": "Upgrade",
		"upgrade":    "websocket",
	}))

	require.Error(t, err)
	assert.Equal(t, errcommon.ServiceUnavailable, errcommon.CanonicalCode(err))
	assert.Empty(t, reqCtx.TargetEndpoint)
	// An admission rejection reaching the client must carry the dropped-reason
	// header, exactly as a body-path rejection does.
	var typed errcommon.Error
	require.ErrorAs(t, err, &typed)
	assert.Equal(t, string(errcommon.RequestDroppedReasonNoEndpoints),
		typed.Headers[errcommon.RequestDroppedReasonHeaderKey])
}

func TestHandleRequestHeaders_WebSocketUpgradeWithEndOfStreamStillSchedules(t *testing.T) {
	t.Parallel()

	director := &schedulingDirector{}
	server := &StreamingServer{director: director}
	reqCtx := &RequestContext{
		Request:  &Request{Headers: make(map[string]string)},
		Response: &Response{Headers: make(map[string]string)},
	}

	frame := headersFrame(map[string]string{
		":method":    http.MethodGet,
		"connection": "Upgrade",
		"upgrade":    "websocket",
	})
	frame.RequestHeaders.EndOfStream = true

	err := server.HandleRequestHeaders(context.Background(), reqCtx, frame)

	require.NoError(t, err)
	assert.Equal(t, 1, director.handleRequestCalls,
		"an upgrade marked EndOfStream must still be scheduled, not degraded to the random-endpoint fallback")
	assert.Equal(t, "1.2.3.4:80", reqCtx.TargetEndpoint)
}

func TestProcessClosesStreamAfterWebSocketUpgrade(t *testing.T) {
	t.Parallel()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	// The client sends the rank on two lines; the map keeps the last ("5"),
	// and prepareRequest picks the same rank, so the value comparison alone
	// would drop the header and forward both client lines upstream.
	stream := &blockingReplayProcessServer{replayProcessServer{ctx: ctx, reqs: []*extProcPb.ProcessingRequest{
		{Request: headersFrameLines(
			[2]string{":method", http.MethodGet},
			[2]string{":path", "/v1/realtime"},
			[2]string{"x-request-id", "test-request-id"},
			[2]string{"connection", "Upgrade"},
			[2]string{"upgrade", "websocket"},
			[2]string{"sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ=="},
			[2]string{"sec-websocket-version", "13"},
			[2]string{routing.DataParallelRankHeader, "3"},
			[2]string{routing.DataParallelRankHeader, "5"},
		)},
		// A WebSocket frame the EPP must never receive.
		{Request: &extProcPb.ProcessingRequest_RequestBody{
			RequestBody: &extProcPb.HttpBody{Body: []byte{0x81, 0x82, 0, 0, 0, 0, 'h', 'i'}},
		}},
	}}}
	server := NewStreamingServer(nil, &mockDirectorRequest{rank: "5"}, nil, 0)

	done := make(chan error, 1)
	go func() { done <- server.Process(stream) }()
	select {
	case err := <-done:
		require.NoError(t, err)
	case <-time.After(5 * time.Second):
		t.Fatal("Process kept the ext_proc stream open after a WebSocket upgrade")
	}

	require.Len(t, stream.sentResponses, 1)
	setHeaders := map[string]string{}
	for _, h := range stream.sentResponses[0].GetRequestHeaders().GetResponse().GetHeaderMutation().GetSetHeaders() {
		setHeaders[h.GetHeader().GetKey()] = string(h.GetHeader().GetRawValue())
	}
	assert.Equal(t, "1.2.3.4:80", setHeaders[metadata.DestinationEndpointKey])
	// Client headers are forwarded by Envoy's original request: the mutation
	// must neither set nor remove them.
	for _, key := range []string{
		"connection", "upgrade", "sec-websocket-key", "sec-websocket-version", "x-request-id",
	} {
		assert.NotContains(t, setHeaders, key)
	}
	// A header the EPP overwrote after collection keeps its EPP value: the
	// scheduler's data-parallel rank wins over the client's -- even though the
	// pick matches the client's last line, re-setting it collapses the
	// client's two-line header to the single scheduler-picked value.
	assert.Equal(t, "5", setHeaders[routing.DataParallelRankHeader])
	mutationHeaders := stream.sentResponses[0].GetRequestHeaders().GetResponse().GetHeaderMutation().GetRemoveHeaders()
	removeHeaders := make([]string, 0, len(mutationHeaders))
	for _, key := range mutationHeaders {
		removeHeaders = append(removeHeaders, strings.ToLower(key))
	}
	assert.NotContains(t, removeHeaders, "connection")
	assert.NotContains(t, removeHeaders, "upgrade")
	assert.NotContains(t, removeHeaders, "sec-websocket-key")
}

// A hub forwards the client's input-control headers to the cluster EPP; an
// upgrade must keep forwarding them instead of stripping them.
func TestProcessWebSocketUpgradeForwardsInputControlHeaders(t *testing.T) {
	t.Parallel()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	stream := &blockingReplayProcessServer{replayProcessServer{ctx: ctx, reqs: []*extProcPb.ProcessingRequest{
		{Request: headersFrame(map[string]string{
			":method":                  http.MethodGet,
			":path":                    "/v1/realtime",
			metadata.ObjectiveKey:      "team-a-objective",
			metadata.FlowFairnessIDKey: "team-a",
			"connection":               "Upgrade",
			"upgrade":                  "websocket",
		})},
	}}}
	server := NewStreamingServer(nil, &mockDirectorRequest{}, nil, 0)
	server.SetForwardInputControlHeaders(true)

	done := make(chan error, 1)
	go func() { done <- server.Process(stream) }()
	select {
	case err := <-done:
		require.NoError(t, err)
	case <-time.After(5 * time.Second):
		t.Fatal("Process kept the ext_proc stream open after a WebSocket upgrade")
	}

	require.Len(t, stream.sentResponses, 1)
	mutation := stream.sentResponses[0].GetRequestHeaders().GetResponse().GetHeaderMutation()
	removeHeaders := make([]string, 0, len(mutation.GetRemoveHeaders()))
	for _, key := range mutation.GetRemoveHeaders() {
		removeHeaders = append(removeHeaders, strings.ToLower(key))
	}
	// Unchanged single-line headers are not re-set: a hub forwards them by
	// leaving Envoy's originals in place, so the mutation must not remove
	// them either.
	assert.NotContains(t, removeHeaders, metadata.ObjectiveKey)
	assert.NotContains(t, removeHeaders, metadata.FlowFairnessIDKey)
}

type mockDirectorRequest struct {
	Director
	endpoint *datalayer.EndpointMetadata
	// rank is the scheduler-picked data-parallel rank prepareRequest would
	// write; empty means no rank (a non-RankByHeader pool).
	rank string
}

func (m *mockDirectorRequest) HandleRequest(_ context.Context, reqCtx *RequestContext, _ *fwkrequest.InferenceRequestBody) (*RequestContext, error) {
	endpoint := defaultTestEndpoint()
	reqCtx.TargetEndpoint = net.JoinHostPort(endpoint.GetIPAddress(), endpoint.GetPort())
	// prepareRequest sets the scheduler-picked rank after the client headers
	// are collected; the mutation must carry this value, not the client's.
	if m.rank != "" {
		reqCtx.Request.Headers[routing.DataParallelRankHeader] = m.rank
	}
	return reqCtx, nil
}

func (m *mockDirectorRequest) GetRandomEndpoint() *datalayer.EndpointMetadata {
	if m.endpoint != nil {
		return m.endpoint
	}
	return defaultTestEndpoint()
}

func defaultTestEndpoint() *datalayer.EndpointMetadata {
	return &datalayer.EndpointMetadata{
		Address: "1.2.3.4",
		Port:    "80",
	}
}

// schedulingDirector records Director.HandleRequest calls so a test can tell
// whether the request path scheduled the request instead of picking randomly.
type schedulingDirector struct {
	Director
	handleRequestCalls int
	handleRequestBody  *fwkrequest.InferenceRequestBody
}

// GetRandomEndpoint answers every plain random pick with no endpoint, so a
// random fallback surfaces as an error rather than a routed request.
func (*schedulingDirector) GetRandomEndpoint() *datalayer.EndpointMetadata {
	return nil
}

func (d *schedulingDirector) HandleRequest(_ context.Context, reqCtx *RequestContext, body *fwkrequest.InferenceRequestBody) (*RequestContext, error) {
	d.handleRequestCalls++
	d.handleRequestBody = body
	endpoint := defaultTestEndpoint()
	reqCtx.TargetEndpoint = net.JoinHostPort(endpoint.GetIPAddress(), endpoint.GetPort())
	return reqCtx, nil
}

// Attribution must be established from the incoming headers before the Director
// runs, so a request that fails or returns early is still attributed.
func TestRequestAttributionAtIngress(t *testing.T) {
	previous := otel.GetTracerProvider()
	recorder := tracetest.NewSpanRecorder()
	// Mirror InitTracing: the processor is what attributes spans in production.
	provider := sdktrace.NewTracerProvider(
		sdktrace.WithSpanProcessor(tracing.NewRequestAttributionProcessor()),
		sdktrace.WithSpanProcessor(recorder),
	)
	otel.SetTracerProvider(provider)
	t.Cleanup(func() { otel.SetTracerProvider(previous); _ = provider.Shutdown(context.Background()) })

	for _, tc := range []struct {
		name               string
		headers            []*configPb.HeaderValue
		wantID, wantSource string
	}{
		{"canonical header", []*configPb.HeaderValue{{Key: metadata.FlowFairnessIDKey, Value: "team-a"}}, "team-a", tracing.AttributionSourceHeader},
		{"deprecated alias", []*configPb.HeaderValue{{Key: metadata.OldFlowFairnessIDKey, Value: "team-b"}}, "team-b", tracing.AttributionSourceHeader},
		{"empty canonical falls back to alias", []*configPb.HeaderValue{{Key: metadata.FlowFairnessIDKey, Value: ""}, {Key: metadata.OldFlowFairnessIDKey, Value: "team-b"}}, "team-b", tracing.AttributionSourceHeader},
		{"duplicate_canonical_last_wins", []*configPb.HeaderValue{{Key: metadata.FlowFairnessIDKey, Value: "team-a"}, {Key: metadata.FlowFairnessIDKey, Value: "team-b"}}, "team-b", tracing.AttributionSourceHeader},
		{"empty_then_nonempty_canonical", []*configPb.HeaderValue{{Key: metadata.FlowFairnessIDKey, Value: ""}, {Key: metadata.FlowFairnessIDKey, Value: "team-a"}}, "team-a", tracing.AttributionSourceHeader},
		{"nonempty_then_empty_canonical_falls_back_to_alias", []*configPb.HeaderValue{{Key: metadata.FlowFairnessIDKey, Value: "team-a"}, {Key: metadata.FlowFairnessIDKey, Value: ""}, {Key: metadata.OldFlowFairnessIDKey, Value: "team-b"}}, "team-b", tracing.AttributionSourceHeader},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := &Request{}
			var in inboundRequest
			in.populate(r, &extProcPb.ProcessingRequest_RequestHeaders{
				RequestHeaders: &extProcPb.HttpHeaders{
					Headers:     &configPb.HeaderMap{Headers: tc.headers},
					EndOfStream: true,
				},
			})
			ctx := extractTraceContextFromRequest(context.Background(), r, in.traceHeaders)

			_, span := tracing.Tracer().Start(ctx, "request")
			span.End()

			ended := recorder.Ended()
			attrs := attribute.NewSet(ended[len(ended)-1].Attributes()...)
			id, hasID := attrs.Value(semconv.LLMDEPPFairnessIDKey)
			source, hasSource := attrs.Value(semconv.LLMDEPPFairnessSourceKey)

			require.True(t, hasID && hasSource, "identity and source are recorded together")
			assert.Equal(t, tc.wantID, id.AsString())
			assert.Equal(t, tc.wantSource, source.AsString())
		})
	}
}

func TestCompareEPPToolCallingSnapshotToBody(t *testing.T) {
	inboundBody := []byte(`{"tools":[{"function":{"name":"private","parameters":{"type":"object"}}}],"tool_choice":"required","parallel_tool_calls":true}`)
	outbound := []byte(`{"parallel_tool_calls":true,"tool_choice":"auto","tools":[{"function":{"parameters":{"type":"object"},"name":"private"}}]}`)

	parserBody := bytes.Clone(inboundBody)
	inbound, err := toolcalling.CaptureRequestJSON(reqcommon.APITypeChatCompletions, parserBody)
	require.NoError(t, err)
	parserBody[0] = 'x' // The captured snapshot remains stable if the parser's copy is changed.
	statuses, err := compareEPPToolCallingSnapshotToBody(reqcommon.APITypeChatCompletions, inbound, inboundBody, outbound)
	require.NoError(t, err)
	require.Equal(t, toolcalling.FieldStatusPreserved, statusForField(t, statuses, toolcalling.FieldTools).Status)
	require.Equal(t, toolcalling.FieldStatusChanged, statusForField(t, statuses, toolcalling.FieldToolChoice).Status)
	require.True(t, statusForField(t, statuses, toolcalling.FieldToolChoice).Observed)

	statuses, err = compareEPPToolCallingSnapshotToBody(reqcommon.APITypeChatCompletions, inbound, inboundBody, []byte(`{"tools":[`))
	require.Error(t, err)
	require.Empty(t, statuses, "a failed capture does not establish field rejection")
}

func TestCompareEPPToolCallingUnchangedBodyAllocations(t *testing.T) {
	body := []byte(`{"tools":[{"type":"function","function":{"name":"private","parameters":{"type":"object"}}}],"tool_choice":"required"}`)
	snapshot, err := toolcalling.CaptureRequestJSON(reqcommon.APITypeChatCompletions, body)
	require.NoError(t, err)
	outbound := bytes.Clone(body)
	baseline := testing.AllocsPerRun(20, func() {
		_, compareErr := toolcalling.CompareRequests(snapshot, snapshot)
		require.NoError(t, compareErr)
	})
	unchanged := testing.AllocsPerRun(20, func() {
		_, compareErr := compareEPPToolCallingSnapshotToBody(reqcommon.APITypeChatCompletions, snapshot, body, outbound)
		require.NoError(t, compareErr)
	})
	require.LessOrEqual(t, unchanged, baseline, "unchanged bodies should reuse the captured fields")
}

func BenchmarkCompareEPPToolCallingSnapshotToBody(b *testing.B) {
	for _, size := range []int{1024, 64 * 1024, 1024 * 1024} {
		plain := []byte(`{"model":"m","messages":[{"role":"user","content":"` + strings.Repeat("x", size) + `"}]}`)
		toolBody := append(bytes.Clone(plain[:len(plain)-1]), []byte(`,"tools":[{"type":"function","function":{"name":"private","parameters":{"type":"object"}}}],"tool_choice":"auto"}`)...)
		rewrittenPlain := bytes.Replace(plain, []byte(`"model":"m"`), []byte(`"model":"other"`), 1)
		for _, tt := range []struct {
			name     string
			inbound  []byte
			outbound []byte
		}{
			{name: "unchanged_tool", inbound: toolBody, outbound: bytes.Clone(toolBody)},
			{name: "changed_tool", inbound: toolBody, outbound: bytes.Replace(toolBody, []byte(`"auto"`), []byte(`"none"`), 1)},
			{name: "unchanged_non_tool", inbound: plain, outbound: bytes.Clone(plain)},
			{name: "rewritten_non_tool", inbound: plain, outbound: rewrittenPlain},
			{name: "rewritten_prompt_field_words", inbound: plain, outbound: bytes.Replace(rewrittenPlain, []byte(`"content":"`), []byte(`"content":"tools tool_choice `), 1)},
			{name: "rewritten_escaped_prompt", inbound: plain, outbound: bytes.Replace(rewrittenPlain, []byte(`"content":"`), []byte(`"content":"\u0061`), 1)},
		} {
			b.Run(tt.name+"/"+strconv.Itoa(size), func(b *testing.B) {
				snapshot, err := toolcalling.CaptureRequestJSON(reqcommon.APITypeChatCompletions, tt.inbound)
				if err != nil {
					b.Fatal(err)
				}
				b.ReportAllocs()
				b.ResetTimer()
				for b.Loop() {
					if _, err := compareEPPToolCallingSnapshotToBody(reqcommon.APITypeChatCompletions, snapshot, tt.inbound, tt.outbound); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

func TestToolCallingAPIForPath(t *testing.T) {
	tests := []struct {
		path   string
		want   reqcommon.APIType
		wantOK bool
	}{
		{path: "/v1/chat/completions", want: reqcommon.APITypeChatCompletions, wantOK: true},
		{path: "/prefix/v1/messages", want: reqcommon.APITypeMessages, wantOK: true},
		{path: "/v1/responses", want: reqcommon.APITypeResponses, wantOK: true},
		{path: "/v1/projects/demo/locations/us/endpoints/model/chat/completions", want: reqcommon.APITypeChatCompletions, wantOK: true},
		{path: "/provider/messages/", want: reqcommon.APITypeMessages, wantOK: true},
		{path: "/provider/responses?stream=true", want: reqcommon.APITypeResponses, wantOK: true},
		{path: "/v1/chat/completions/?stream=true", want: reqcommon.APITypeChatCompletions, wantOK: true},
		{path: reqcommon.PathCompletions, wantOK: false},
		{path: reqcommon.PathVLLMGenerate, wantOK: false},
		{path: reqcommon.PathSGLangGenerate, wantOK: false},
		{path: "/provider" + reqcommon.PathCompletions + "/?stream=true", wantOK: false},
		{path: "/provider" + reqcommon.PathVLLMGenerate + "/?stream=true", wantOK: false},
		{path: "/provider" + reqcommon.PathSGLangGenerate + "/?stream=true", wantOK: false},
		{path: "/v1/chat/completions/render", wantOK: false},
		{path: "/v1/messages/render", wantOK: false},
		{path: "/v1/messages/count_tokens", wantOK: false},
		{path: "/v1/responses/response-id", wantOK: false},
		{path: "/v1/notchat/completions", wantOK: false},
		{path: "/v1/notmessages", wantOK: false},
		{path: "/v1/chat/completions-extra", wantOK: false},
		{path: "/v1/embeddings?route=/v1/chat/completions", wantOK: false},
		{path: "/unknown", wantOK: false},
		{path: "", wantOK: false},
		{path: "/v1/embeddings", wantOK: false},
	}
	for _, tt := range tests {
		t.Run(tt.path, func(t *testing.T) {
			got, ok := toolCallingAPIForPath(tt.path)
			require.Equal(t, tt.wantOK, ok)
			if ok {
				require.Equal(t, tt.want, got)
			}
		})
	}
}

func statusForField(t *testing.T, statuses []toolcalling.FieldStatus, field toolcalling.Field) toolcalling.FieldStatus {
	t.Helper()
	for _, status := range statuses {
		if status.Field == field {
			return status
		}
	}
	t.Fatalf("field %q missing from status list", field)
	return toolcalling.FieldStatus{}
}

type requestIntegrityDirector struct {
	mockDirector
	outbound           string
	inPlace            bool
	err                error
	called             bool
	checkInboundBuffer func()
	checkSnapshot      func(context.Context, []byte)
}

func (d *requestIntegrityDirector) HandleRequest(ctx context.Context, reqCtx *RequestContext, _ *fwkrequest.InferenceRequestBody) (*RequestContext, error) {
	d.called = true
	if d.checkSnapshot != nil {
		d.checkSnapshot(ctx, reqCtx.Request.RawBody)
	}
	if d.outbound != "" {
		if d.inPlace {
			copy(reqCtx.Request.RawBody, d.outbound)
		} else {
			reqCtx.Request.RawBody = []byte(d.outbound)
		}
		reqCtx.RequestSize = len(d.outbound)
	}
	if d.checkInboundBuffer != nil {
		d.checkInboundBuffer()
	}
	return reqCtx, d.err
}

func TestProcessSGLangGenerate(t *testing.T) {
	for _, tc := range []struct {
		name      string
		body      string
		wantBatch bool
	}{
		{name: "batched_text", body: `{"text":["one", "two"],"stream":true}`, wantBatch: true},
		{name: "batched_input_ids", body: `{"input_ids":[ [1,2], [3,4] ]}`, wantBatch: true},
		{name: "batched_text_with_per_prompt_cache_salt", body: `{"text":["one","two"],"cache_salt":["a","b"]}`, wantBatch: true},
		{name: "single_text", body: `{"text":"one"}`},
		{name: "single_input_ids", body: `{"input_ids":[1,2]}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv, director := processGenerate(t, tc.body)

			require.Len(t, srv.sentResponses, 2)
			require.Equal(t, tc.body, string(srv.sentResponses[1].GetRequestBody().GetResponse().GetBodyMutation().GetStreamedResponse().GetBody()))
			require.NotNil(t, director.body)
			require.NotNil(t, director.body.Generate)
			require.IsType(t, fwkrequest.PayloadMap{}, director.body.Payload)
			hasPrompt := len(director.body.Generate.TokenIDs) > 0 || director.body.Generate.Text != ""
			require.Equal(t, !tc.wantBatch, hasPrompt)
			require.Equal(t, tc.wantBatch, director.reqCtx.opaqueResponse)
		})
	}
}

func TestProcessSGLangGenerateRejectsRequest(t *testing.T) {
	for _, tc := range []struct {
		name string
		body string
	}{
		{name: "mixed_input_ids", body: `{"input_ids":[[1,2],3]}`},
		{name: "null_batched_token_id", body: `{"input_ids":[[1,null],[2]]}`},
		{name: "overflowing_batched_token_id", body: `{"input_ids":[[4294967296]]}`},
		{name: "mixed_text_batch", body: `{"text":["one",1]}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv, director := processGenerate(t, tc.body)

			require.Len(t, srv.sentResponses, 1)
			require.Equal(t, envoyTypePb.StatusCode_BadRequest, srv.sentResponses[0].GetImmediateResponse().GetStatus().GetCode())
			require.Nil(t, director.body)
		})
	}
}

func processGenerate(t *testing.T, body string) (*scriptedProcessServer, *generateRequestDirector) {
	t.Helper()
	director := &generateRequestDirector{}
	srv := &scriptedProcessServer{
		ctx: t.Context(),
		reqs: []*extProcPb.ProcessingRequest{
			newRequestHeaders(map[string]string{":path": "/generate"}),
			requestBodyMsg([]byte(body)),
		},
	}
	registry := parsing.NewParserRegistry([]fwkrh.Parser{sglanghttp.NewSGLangHTTPParser()}, logr.Discard())
	require.NoError(t, NewStreamingServer(nil, director, registry, 0).Process(srv))
	return srv, director
}

type generateRequestDirector struct {
	mockDirector
	reqCtx *RequestContext
	body   *fwkrequest.InferenceRequestBody
}

func (d *generateRequestDirector) HandleRequest(_ context.Context, reqCtx *RequestContext, body *fwkrequest.InferenceRequestBody) (*RequestContext, error) {
	d.reqCtx = reqCtx
	d.body = body
	return reqCtx, nil
}

func TestRequestParserJSONValidation(t *testing.T) {
	for _, tt := range []struct {
		name   string
		parser fwkrh.Parser
		path   string
		body   string
		want   bool
	}{
		{name: "chat", parser: openai.NewOpenAIParser(), path: reqcommon.PathChatCompletions, body: `{"messages":[{"role":"user","content":"hello"}]}`, want: true},
		{name: "Responses", parser: openai.NewOpenAIParser(), path: reqcommon.PathResponses, body: `{"input":"hello"}`, want: true},
		{name: "Messages", parser: anthropic.NewAnthropicParser(), path: reqcommon.PathMessages, body: `{"messages":[{"role":"user","content":"hello"}]}`, want: true},
		{name: "passthrough", parser: passthrough.NewPassthroughParser(), path: reqcommon.PathChatCompletions, body: `{"tools":[`},
	} {
		t.Run(tt.name, func(t *testing.T) {
			body := []byte(tt.body)
			result, err := tt.parser.ParseRequest(context.Background(), body, map[string]string{":path": tt.path})
			require.NoError(t, err)
			require.Equal(t, tt.want, result.JSONValidated)
			require.Equal(t, tt.body, string(body), "parser must preserve the original bytes")
			if result.JSONValidated {
				require.True(t, json.Valid(body))
			}
		})
	}
}

func TestProcessRequestToolCallingIntegrity(t *testing.T) {
	const (
		chatBody      = `{"model":"m","messages":[{"role":"user","content":"private_prompt_content"}],"tools":[{"type":"function","function":{"name":"private_tool_name","parameters":{"type":"object","description":"private_schema_content"}}}],"tool_choice":"required","parallel_tool_calls":true,"response_format":{"type":"json_object"}}`
		plainBody     = `{"model":"m","messages":[{"role":"user","content":"hello"}]}`
		responsesBody = `{"model":"m","input":"private_prompt_content","tools":[{"type":"function","name":"private_tool_name","parameters":{"type":"object","description":"private_schema_content"}}],"tool_choice":{"type":"function","name":"private_tool_name"},"parallel_tool_calls":true,"response_format":null}`
	)
	for _, tt := range []struct {
		name                  string
		path                  string
		body                  string
		outbound              string
		inPlace               bool
		parser                fwkrh.Parser
		directorErr           error
		wantErrorStatus       envoyTypePb.StatusCode
		wantErrorMessage      string
		wantDirector          bool
		wantSurface           string
		wantChoice            string
		wantToolBucket        string
		wantFields            map[string]string
		wantToolCallingAbsent bool
		disabled              bool
	}{
		{
			name: "tool telemetry disabled", path: reqcommon.PathChatCompletions,
			body: chatBody, wantDirector: true, disabled: true,
		},
		{
			name: "chat fields preserved", path: reqcommon.PathChatCompletions,
			body: chatBody, wantDirector: true, wantSurface: "chat_completions",
			wantChoice: "required", wantToolBucket: "1",
			wantFields: map[string]string{"tools": "preserved", "tool_choice": "preserved", "parallel_tool_calls": "preserved", "response_format": "preserved"},
		},
		{
			name: "in-place tool choice change", path: reqcommon.PathChatCompletions,
			body:     `{"model":"m","messages":[{"role":"user","content":"hello"}],"tool_choice":"auto"}`,
			outbound: `{"model":"m","messages":[{"role":"user","content":"hello"}],"tool_choice":"none"}`, inPlace: true,
			wantDirector: true, wantSurface: "chat_completions", wantChoice: "auto",
			wantFields: map[string]string{"tool_choice": "changed"},
		},
		{
			name: "introduced tool fields", path: reqcommon.PathChatCompletions,
			body: plainBody, outbound: chatBody,
			wantDirector: true, wantSurface: "chat_completions", wantToolCallingAbsent: true,
			wantFields: map[string]string{"tools": "changed", "tool_choice": "changed", "parallel_tool_calls": "changed", "response_format": "changed"},
		},
		{
			name: "introduced escaped tool fields", path: reqcommon.PathChatCompletions,
			body: plainBody, outbound: strings.ReplaceAll(strings.ReplaceAll(chatBody, `"tools"`, `"to\u006fls"`), `"tool_choice"`, `"tool\u005fchoice"`),
			wantDirector: true, wantSurface: "chat_completions", wantToolCallingAbsent: true,
			wantFields: map[string]string{"tools": "changed", "tool_choice": "changed", "parallel_tool_calls": "changed", "response_format": "changed"},
		},
		{
			name: "model rewrite preserves tool fields", path: reqcommon.PathChatCompletions,
			body: chatBody, outbound: strings.Replace(chatBody, `"model":"m"`, `"model":"other"`, 1),
			wantDirector: true, wantSurface: "chat_completions", wantChoice: "required", wantToolBucket: "1",
			wantFields: map[string]string{"tools": "preserved", "tool_choice": "preserved", "parallel_tool_calls": "preserved", "response_format": "preserved"},
		},
		{
			name: "equivalent reserialization preserves tool fields", path: reqcommon.PathChatCompletions,
			body: chatBody, outbound: strings.ReplaceAll(chatBody, `,`, ",\n "),
			wantDirector: true, wantSurface: "chat_completions", wantChoice: "required", wantToolBucket: "1",
			wantFields: map[string]string{"tools": "preserved", "tool_choice": "preserved", "parallel_tool_calls": "preserved", "response_format": "preserved"},
		},
		{
			name: "provider chat route records request telemetry", path: "/v1/projects/demo/locations/us/endpoints/model/chat/completions?stream=true",
			body: chatBody, wantDirector: true, wantSurface: "chat_completions",
			wantChoice: "required", wantToolBucket: "1",
			wantFields: map[string]string{"tools": "preserved", "tool_choice": "preserved", "parallel_tool_calls": "preserved", "response_format": "preserved"},
		},
		{
			name: "Responses preserves supported fields and sanitizes named choice", path: reqcommon.PathResponses,
			body: responsesBody, wantDirector: true, wantSurface: "responses",
			wantChoice: "named", wantToolBucket: "1",
			wantFields: map[string]string{"tools": "preserved", "tool_choice": "preserved", "parallel_tool_calls": "preserved"},
		},
		{
			name: "Responses compares serialized changes and drops", path: "/provider/responses/?stream=true",
			body: responsesBody, outbound: `{"model":"m","input":"hello","tools":[],"tool_choice":"auto","response_format":null}`,
			wantDirector: true, wantSurface: "responses", wantChoice: "named", wantToolBucket: "1",
			wantFields: map[string]string{"tools": "changed", "tool_choice": "changed", "parallel_tool_calls": "dropped"},
		},
		{
			name: "Responses structured output emits no tool telemetry", path: reqcommon.PathResponses,
			body:         `{"model":"m","input":"hello","text":{"format":{"type":"json_object"}},"response_format":null}`,
			wantDirector: true,
		},
		{
			name: "chat render does not emit inference tool telemetry", path: reqcommon.PathChatCompletions + "/render",
			body: chatBody, wantDirector: true,
		},
		{
			name: "Messages render does not emit inference tool telemetry", path: reqcommon.PathMessages + "/render",
			body: `{"model":"m","messages":[{"role":"user","content":"hello"}],"tools":[],"tool_choice":{"type":"any"}}`, wantDirector: true,
		},
		{
			name: "Messages count_tokens does not emit inference tool telemetry", path: reqcommon.PathMessages + "/count_tokens",
			body: `{"model":"m","messages":[{"role":"user","content":"hello"}],"tools":[],"tool_choice":{"type":"any"}}`, wantDirector: true,
		},
		{
			name: "serialized body changes and drops fields", path: reqcommon.PathChatCompletions,
			body:         chatBody,
			outbound:     `{"model":"m","messages":[{"role":"user","content":"private_prompt_content"}],"tools":[{"function":{"parameters":{"description":"private_schema_content","type":"object"},"name":"private_tool_name"},"type":"function"}],"tool_choice":"auto","response_format":{"type":"json_object"}}`,
			wantDirector: true, wantSurface: "chat_completions", wantChoice: "required", wantToolBucket: "1",
			wantFields: map[string]string{"tools": "preserved", "tool_choice": "changed", "parallel_tool_calls": "dropped", "response_format": "preserved"},
		},
		{
			name: "all tool fields dropped", path: reqcommon.PathChatCompletions,
			body: chatBody, outbound: plainBody, wantDirector: true,
			wantSurface: "chat_completions", wantChoice: "required", wantToolBucket: "1",
			wantFields: map[string]string{"tools": "dropped", "tool_choice": "dropped", "parallel_tool_calls": "dropped", "response_format": "dropped"},
		},
		{
			name: "structured output preserved without tool presence", path: reqcommon.PathChatCompletions,
			body:         `{"model":"m","messages":[{"role":"user","content":"hello"}],"response_format":{"type":"json_object"}}`,
			wantDirector: true, wantSurface: "chat_completions", wantToolCallingAbsent: true,
			wantFields: map[string]string{"response_format": "preserved"},
		},
		{
			name: "structured output changed without tool presence", path: reqcommon.PathChatCompletions,
			body:         `{"model":"m","messages":[{"role":"user","content":"hello"}],"response_format":{"type":"json_object"}}`,
			outbound:     `{"model":"m","messages":[{"role":"user","content":"hello"}],"response_format":{"type":"text"}}`,
			wantDirector: true, wantSurface: "chat_completions", wantToolCallingAbsent: true,
			wantFields: map[string]string{"response_format": "changed"},
		},
		{
			name: "structured output dropped without tool presence", path: reqcommon.PathChatCompletions,
			body:     `{"model":"m","messages":[{"role":"user","content":"hello"}],"response_format":{"type":"json_object"}}`,
			outbound: plainBody, wantDirector: true, wantSurface: "chat_completions", wantToolCallingAbsent: true,
			wantFields: map[string]string{"response_format": "dropped"},
		},
		{
			name: "null structured output without tool presence", path: reqcommon.PathChatCompletions,
			body:         `{"model":"m","messages":[{"role":"user","content":"hello"}],"response_format":null}`,
			wantDirector: true, wantSurface: "chat_completions", wantToolCallingAbsent: true,
			wantFields: map[string]string{"response_format": "preserved"},
		},
		{
			name: "missing messages does not reject tool fields", path: reqcommon.PathChatCompletions,
			body: `{"model":"m","tools":[],"tool_choice":"required"}`, wantErrorStatus: envoyTypePb.StatusCode_BadRequest,
			wantSurface: "chat_completions", wantChoice: "required",
		},
		{
			name: "chat invalid tools type rejects only tools", path: reqcommon.PathChatCompletions,
			body:             `{"model":"m","messages":[{"role":"user","content":"hello"}],"tools":"private_tool_value","tool_choice":"required","parallel_tool_calls":true}`,
			wantErrorStatus:  envoyTypePb.StatusCode_BadRequest,
			wantErrorMessage: "error extracting request body: invalid chat completions request: tools: cannot unmarshal string into array",
			wantSurface:      "chat_completions", wantChoice: "required",
			wantFields: map[string]string{"tools": "rejected"},
		},
		{
			name: "chat invalid message role does not reject tools", path: reqcommon.PathChatCompletions,
			body:             `{"model":"m","messages":[{"role":123,"content":"hello"}],"tools":[],"tool_choice":"required"}`,
			wantErrorStatus:  envoyTypePb.StatusCode_BadRequest,
			wantErrorMessage: "error extracting request body: invalid chat completions request: messages.0.role: cannot unmarshal number into string",
			wantSurface:      "chat_completions", wantChoice: "required",
		},
		{
			name: "Messages invalid tools type rejects only tools", path: reqcommon.PathMessages,
			body:            `{"model":"m","messages":[{"role":"user","content":"hello"}],"tools":false,"tool_choice":{"type":"any"}}`,
			wantErrorStatus: envoyTypePb.StatusCode_BadRequest,
			wantSurface:     "messages", wantChoice: "required",
			wantFields: map[string]string{"tools": "rejected"},
		},
		{
			name: "Messages invalid tool name type rejects only tools", path: reqcommon.PathMessages,
			body:            `{"model":"m","messages":[{"role":"user","content":"hello"}],"tools":[{"name":123}],"tool_choice":{"type":"any"}}`,
			wantErrorStatus: envoyTypePb.StatusCode_BadRequest,
			wantSurface:     "messages", wantChoice: "required", wantToolBucket: "1",
			wantFields: map[string]string{"tools": "rejected"},
		},
		{
			name: "Messages invalid tool strict type rejects only tools", path: reqcommon.PathMessages,
			body:            `{"model":"m","messages":[{"role":"user","content":"hello"}],"tools":[{"name":"private_tool_name","strict":"private_invalid_value"}],"tool_choice":{"type":"any"}}`,
			wantErrorStatus: envoyTypePb.StatusCode_BadRequest,
			wantSurface:     "messages", wantChoice: "required", wantToolBucket: "1",
			wantFields: map[string]string{"tools": "rejected"},
		},
		{
			name: "Messages invalid message role does not reject tools", path: reqcommon.PathMessages,
			body:            `{"model":"m","messages":[{"role":123,"content":"hello"}],"tools":[],"tool_choice":{"type":"any"}}`,
			wantErrorStatus: envoyTypePb.StatusCode_BadRequest,
			wantSurface:     "messages", wantChoice: "required",
		},
		{
			name: "unvalidated tool choice remains accepted", path: reqcommon.PathChatCompletions,
			body:         `{"model":"m","messages":[{"role":"user","content":"hello"}],"tool_choice":123}`,
			wantDirector: true, wantSurface: "chat_completions", wantChoice: "unknown",
			wantFields: map[string]string{"tool_choice": "preserved"},
		},
		{
			name: "generic director BadRequest does not reject tool fields", path: reqcommon.PathChatCompletions,
			body: chatBody, directorErr: errcommon.Error{Code: errcommon.BadRequest, Msg: "request rejected"},
			wantErrorStatus: envoyTypePb.StatusCode_BadRequest, wantDirector: true,
			wantSurface: "chat_completions", wantChoice: "required", wantToolBucket: "1",
		},
		{
			name: "no endpoints does not reject tool fields", path: reqcommon.PathChatCompletions,
			body: chatBody, directorErr: errcommon.Error{Code: errcommon.ServiceUnavailable, Msg: "no endpoints available"},
			wantErrorStatus: envoyTypePb.StatusCode_ServiceUnavailable, wantDirector: true,
			wantSurface: "chat_completions", wantChoice: "required", wantToolBucket: "1",
		},
		{
			name: "capacity shedding does not reject tool fields", path: reqcommon.PathChatCompletions,
			body: chatBody, directorErr: errcommon.Error{Code: errcommon.ResourceExhausted, Msg: "no request capacity"},
			wantErrorStatus: envoyTypePb.StatusCode_TooManyRequests, wantDirector: true,
			wantSurface: "chat_completions", wantChoice: "required", wantToolBucket: "1",
		},
		{
			name: "internal director error does not reject tool fields", path: reqcommon.PathChatCompletions,
			body: chatBody, directorErr: errcommon.Error{Code: errcommon.Internal, Msg: "request processing failed"},
			wantErrorStatus: envoyTypePb.StatusCode_InternalServerError, wantDirector: true,
			wantSurface: "chat_completions", wantChoice: "required", wantToolBucket: "1",
		},
		{
			name: "non-tool scheduling failure emits no tool telemetry", path: reqcommon.PathChatCompletions,
			body: plainBody, directorErr: errcommon.Error{Code: errcommon.ServiceUnavailable, Msg: "no endpoints available"},
			wantErrorStatus: envoyTypePb.StatusCode_ServiceUnavailable, wantDirector: true,
		},
		{
			name: "failed outbound capture emits no guessed field outcomes", path: reqcommon.PathChatCompletions,
			body: chatBody, outbound: `{"tools":[`, wantDirector: true,
			wantSurface: "chat_completions", wantChoice: "required", wantToolBucket: "1",
		},
		{
			name: "Messages missing messages does not reject tool fields", path: reqcommon.PathMessages,
			body:            `{"model":"m","tools":[],"tool_choice":{"type":"any"}}`,
			wantErrorStatus: envoyTypePb.StatusCode_BadRequest,
			wantSurface:     "messages", wantChoice: "required",
		},
		{
			name: "malformed body has no guessed statuses", path: reqcommon.PathChatCompletions,
			body: `{"model":"m","tools":[`, wantErrorStatus: envoyTypePb.StatusCode_BadRequest,
		},
		{
			name: "non-tool request", path: reqcommon.PathChatCompletions,
			body: plainBody, wantDirector: true,
		},
		{
			name: "plain model rewrite emits no tool telemetry", path: reqcommon.PathChatCompletions,
			body: plainBody, outbound: strings.Replace(plainBody, `"model":"m"`, `"model":"other"`, 1), wantDirector: true,
		},
		{
			name: "plain priority rewrite emits no tool telemetry", path: reqcommon.PathChatCompletions,
			body: plainBody, outbound: strings.Replace(plainBody, `"model":"m"`, `"model":"m","priority":1`, 1), wantDirector: true,
		},
		{
			name: "passthrough malformed JSON has no guessed statuses", path: reqcommon.PathChatCompletions,
			body: `{"tools":[`, parser: passthrough.NewPassthroughParser(), wantDirector: true,
		},
		{
			name: "passthrough trailing JSON has no guessed statuses", path: reqcommon.PathChatCompletions,
			body: `{"tools":[]} {}`, parser: passthrough.NewPassthroughParser(), wantDirector: true,
		},
		{
			name: "passthrough null has no tool fields", path: reqcommon.PathChatCompletions,
			body: `null`, parser: passthrough.NewPassthroughParser(), wantDirector: true,
		},
		{
			name: "passthrough valid JSON preserves tool fields", path: reqcommon.PathChatCompletions,
			body: chatBody, parser: passthrough.NewPassthroughParser(), wantDirector: true,
			wantSurface: "chat_completions", wantChoice: "required", wantToolBucket: "1",
			wantFields: map[string]string{"tools": "preserved", "tool_choice": "preserved", "parallel_tool_calls": "preserved", "response_format": "preserved"},
		},
		{
			name: "nested tool fields are not request fields", path: reqcommon.PathChatCompletions,
			body: `{"model":"m","messages":[{"role":"user","content":"hello","tools":[],"tool_choice":"required"}]}`, wantDirector: true,
		},
		{
			name: "Messages counts only supported fields", path: reqcommon.PathMessages,
			body:         `{"model":"m","messages":[{"role":"user","content":"hello"}],"tools":[{"name":"private_tool_name","input_schema":{"type":"object"}}],"tool_choice":{"type":"tool","name":"private_tool_name"},"parallel_tool_calls":true,"response_format":null}`,
			outbound:     `{"model":"m","messages":[{"role":"user","content":"hello"}],"tools":[{"name":"private_tool_name","input_schema":{"type":"object"}}],"tool_choice":{"type":"tool","name":"private_tool_name"}}`,
			wantDirector: true, wantSurface: "messages", wantChoice: "named", wantToolBucket: "1",
			wantFields: map[string]string{"tools": "preserved", "tool_choice": "preserved"},
		},
		{
			name: "Messages unsupported fields emit no telemetry", path: reqcommon.PathMessages,
			body: `{"model":"m","messages":[{"role":"user","content":"hello"}],"parallel_tool_calls":true,"response_format":null}`, wantDirector: true,
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			metrics.Register()
			metrics.Reset()
			t.Cleanup(metrics.Reset)
			exporter := tracetest.NewInMemoryExporter()
			provider := sdktrace.NewTracerProvider(sdktrace.WithSyncer(exporter), sdktrace.WithSampler(sdktrace.AlwaysSample()))
			useTracerProvider(t, provider)
			t.Cleanup(func() { require.NoError(t, provider.Shutdown(context.Background())) })
			if tt.inPlace {
				require.Len(t, tt.outbound, len(tt.body))
			}
			requestBuffer := new(bytes.Buffer)
			director := &requestIntegrityDirector{
				outbound: tt.outbound, inPlace: tt.inPlace, err: tt.directorErr,
				checkInboundBuffer: func() {
					require.Equal(t, tt.body, requestBuffer.String(), "inbound buffer must remain intact through Director processing")
				},
			}
			if tt.wantSurface != "" && tt.wantDirector {
				apiType, ok := toolCallingAPIForPath(tt.path)
				require.True(t, ok)
				director.checkSnapshot = func(ctx context.Context, body []byte) {
					got, ok := toolcalling.RequestSnapshotForBody(ctx, apiType, body)
					require.True(t, ok)
					want, err := toolcalling.CaptureRequestJSON(apiType, []byte(tt.body))
					require.NoError(t, err)
					require.Equal(t, want.Summary(), got.Summary())
				}
			}
			bodySplit := len(tt.body) / 2
			srv := &scriptedProcessServer{
				ctx: context.Background(),
				reqs: []*extProcPb.ProcessingRequest{
					newRequestHeaders(map[string]string{":path": tt.path, "traceparent": upstreamTraceparent, reqcommon.RequestIDHeaderKey: "req-1"}),
					{Request: &extProcPb.ProcessingRequest_RequestBody{RequestBody: &extProcPb.HttpBody{
						Body: []byte(tt.body[:bodySplit]),
					}}},
					{Request: &extProcPb.ProcessingRequest_RequestBody{RequestBody: &extProcPb.HttpBody{
						Body: []byte(tt.body[bodySplit:]), EndOfStream: true,
					}}},
				},
			}
			parsers := []fwkrh.Parser{openai.NewOpenAIParser(), anthropic.NewAnthropicParser()}
			if tt.parser != nil {
				parsers = []fwkrh.Parser{tt.parser}
			}
			registry := parsing.NewParserRegistry(parsers, logr.Discard())
			server := NewStreamingServer(nil, director, registry, 0)
			server.SetToolCallingTelemetryEnabled(!tt.disabled)
			server.bufferPool.New = func() any { return requestBuffer }
			require.NoError(t, server.Process(srv))
			require.Zero(t, requestBuffer.Len(), "request buffer must be reset on success and failure")
			require.Equal(t, tt.wantDirector, director.called)
			if tt.wantErrorStatus != 0 {
				require.Len(t, srv.sentResponses, 1)
				require.Equal(t, tt.wantErrorStatus, srv.sentResponses[0].GetImmediateResponse().GetStatus().GetCode())
				wantErrorMessage := tt.wantErrorMessage
				if tt.path == reqcommon.PathMessages {
					var messages fwkrequest.MessagesRequest
					if decodeErr := json.Unmarshal([]byte(tt.body), &messages); decodeErr != nil {
						wantErrorMessage = "error parsing messages request: " + decodeErr.Error()
					}
				}
				if wantErrorMessage != "" {
					var errorBody struct {
						Error struct {
							Message string `json:"message"`
						} `json:"error"`
					}
					require.NoError(t, json.Unmarshal(srv.sentResponses[0].GetImmediateResponse().GetBody(), &errorBody))
					require.Equal(t, reqcommon.WithRequestID(wantErrorMessage, "req-1"), errorBody.Error.Message)
				}
			} else {
				require.Len(t, srv.sentResponses, 2)
				wantBody := tt.body
				if tt.outbound != "" {
					wantBody = tt.outbound
				}
				require.Equal(t, wantBody, string(srv.sentResponses[1].GetRequestBody().GetResponse().GetBodyMutation().GetStreamedResponse().GetBody()))
			}

			gotFields := make(map[string]string)
			families, err := ctrlmetrics.Registry.Gather()
			require.NoError(t, err)
			for _, family := range families {
				if family.GetName() != "llm_d_epp_tool_calling_field_status_total" {
					continue
				}
				for _, metric := range family.GetMetric() {
					labels := make(map[string]string)
					for _, label := range metric.GetLabel() {
						labels[label.GetName()] = label.GetValue()
					}
					require.Len(t, labels, 4)
					require.Equal(t, toolcalling.ComponentEPP, labels[toolcalling.MetricLabelComponent])
					require.Equal(t, toolcalling.DirectionRequest, labels[toolcalling.MetricLabelDirection])
					require.Equal(t, float64(1), metric.GetCounter().GetValue())
					field := labels[toolcalling.MetricLabelField]
					require.NotContains(t, gotFields, field, "a field must be counted only once")
					gotFields[field] = labels[toolcalling.MetricLabelStatus]
				}
			}
			require.Len(t, gotFields, len(tt.wantFields))
			for field, status := range tt.wantFields {
				require.Equal(t, status, gotFields[field])
			}

			var requestSpans tracetest.SpanStubs
			for _, span := range exporter.GetSpans() {
				if span.Name == "request" {
					requestSpans = append(requestSpans, span)
				}
			}
			require.Len(t, requestSpans, 1)
			require.Equal(t, upstreamTraceID, requestSpans[0].SpanContext.TraceID().String())
			require.Equal(t, "00f067aa0c9902b7", requestSpans[0].Parent.SpanID().String())
			gotAttrs := make(map[string]any)
			for _, attr := range requestSpans[0].Attributes {
				if strings.HasPrefix(string(attr.Key), "llm_d.tool_calling.") {
					gotAttrs[string(attr.Key)] = attr.Value.AsInterface()
				}
			}
			wantAttrs := make(map[string]any)
			if tt.wantSurface != "" {
				wantAttrs["llm_d.tool_calling.api_surface"] = tt.wantSurface
				wantAttrs["llm_d.tool_calling.present"] = !tt.wantToolCallingAbsent
				if !tt.wantToolCallingAbsent {
					wantAttrs["llm_d.tool_calling.tool_choice"] = tt.wantChoice
				}
				if tt.wantToolBucket != "" {
					wantAttrs["llm_d.tool_calling.tool_count"] = tt.wantToolBucket
				}
				for field, status := range tt.wantFields {
					wantAttrs["llm_d.tool_calling.field."+field+".status"] = status
				}
			}
			require.Equal(t, wantAttrs, gotAttrs)
		})
	}
}

func TestGenerateRequestHeaderResponse_EmitsOnlyChangedHeaders(t *testing.T) {
	t.Run("unchanged client headers are not echoed; added and modified headers are set", func(t *testing.T) {
		server := &StreamingServer{}
		reqCtx := &RequestContext{
			TargetEndpoint: "10.0.0.1:8000",
			RequestSize:    128,
			Request:        &Request{},
			Response:       &Response{},
		}
		envoyReq := &extProcPb.ProcessingRequest_RequestHeaders{
			RequestHeaders: &extProcPb.HttpHeaders{
				Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
					{Key: ":method", RawValue: []byte("POST")},
					{Key: ":path", RawValue: []byte("/v1/chat/completions")},
					{Key: "Authorization", RawValue: []byte("Bearer secret-token")},
					{Key: "X-Unchanged", RawValue: []byte("keep-me")},
					{Key: "X-Modified", RawValue: []byte("before")},
					{Key: "X-Deleted", RawValue: []byte("drop-me")},
					{Key: reqcommon.RequestIDHeaderKey, RawValue: []byte("client-req-id")},
					{Key: metadata.ObjectiveKey, RawValue: []byte("prod")},
				}},
			},
		}
		require.NoError(t, server.HandleRequestHeaders(context.Background(), reqCtx, envoyReq))

		reqCtx.Request.Headers["x-modified"] = "after"
		reqCtx.Request.Headers["x-added"] = "new-value"
		delete(reqCtx.Request.Headers, "x-deleted")

		mutation := server.generateRequestHeaderResponse(context.Background(), reqCtx).
			GetRequestHeaders().GetResponse().GetHeaderMutation()

		gotSet := make(map[string]string, len(mutation.GetSetHeaders()))
		for _, h := range mutation.GetSetHeaders() {
			gotSet[h.GetHeader().GetKey()] = string(h.GetHeader().GetRawValue())
		}

		assert.Equal(t, map[string]string{
			metadata.DestinationEndpointKey: "10.0.0.1:8000",
			"Content-Length":                "128",
			"x-modified":                    "after",
			"x-added":                       "new-value",
		}, gotSet)
		assert.Contains(t, mutation.GetRemoveHeaders(), "x-deleted")
		assert.Contains(t, mutation.GetRemoveHeaders(), metadata.ObjectiveKey)
		assert.NotContains(t, mutation.GetRemoveHeaders(), "x-unchanged")
		assert.NotContains(t, mutation.GetRemoveHeaders(), "authorization")
		assert.NotContains(t, mutation.GetRemoveHeaders(), reqcommon.RequestIDHeaderKey)
	})

	t.Run("hub mode leaves unchanged input-control headers untouched and emits modified ones", func(t *testing.T) {
		server := &StreamingServer{}
		server.SetForwardInputControlHeaders(true)
		reqCtx := &RequestContext{
			TargetEndpoint: "10.0.0.2:8000",
			Request:        &Request{},
			Response:       &Response{},
		}
		envoyReq := &extProcPb.ProcessingRequest_RequestHeaders{
			RequestHeaders: &extProcPb.HttpHeaders{
				Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
					{Key: "x-user-data", RawValue: []byte("important")},
					{Key: metadata.ObjectiveKey, RawValue: []byte("premium")},
					{Key: metadata.FlowFairnessIDKey, RawValue: []byte("tenant-a")},
					{Key: metadata.InferenceTTLHeaderKey, RawValue: []byte("30s")},
					{Key: metadata.DestinationEndpointKey, RawValue: []byte("9.9.9.9:1")},
				}},
			},
		}
		require.NoError(t, server.HandleRequestHeaders(context.Background(), reqCtx, envoyReq))

		reqCtx.Request.Headers[metadata.FlowFairnessIDKey] = "tenant-b"
		delete(reqCtx.Request.Headers, metadata.InferenceTTLHeaderKey)

		mutation := server.generateRequestHeaderResponse(context.Background(), reqCtx).
			GetRequestHeaders().GetResponse().GetHeaderMutation()

		gotSet := make(map[string]string, len(mutation.GetSetHeaders()))
		for _, h := range mutation.GetSetHeaders() {
			gotSet[h.GetHeader().GetKey()] = string(h.GetHeader().GetRawValue())
		}

		assert.Equal(t, map[string]string{
			metadata.DestinationEndpointKey: "10.0.0.2:8000",
			metadata.FlowFairnessIDKey:      "tenant-b",
		}, gotSet)
		assert.NotContains(t, mutation.GetRemoveHeaders(), metadata.ObjectiveKey, "unchanged input-control header must stay forwarded")
		assert.NotContains(t, mutation.GetRemoveHeaders(), metadata.FlowFairnessIDKey, "modified input-control header must not be removed")
		assert.Contains(t, mutation.GetRemoveHeaders(), metadata.InferenceTTLHeaderKey, "deleted input-control header must be removed")
		assert.NotContains(t, mutation.GetRemoveHeaders(), "x-user-data")
	})

	t.Run("generated x-request-id is emitted when client omits it", func(t *testing.T) {
		ctx := log.IntoContext(t.Context(), logr.Discard())
		registry := parsing.NewParserRegistry([]fwkrh.Parser{passthrough.NewPassthroughParser()}, logr.Discard())
		server := NewStreamingServer(nil, &mockDirector{}, registry, 0)

		srv := &replayProcessServer{
			ctx: ctx,
			reqs: []*extProcPb.ProcessingRequest{
				{Request: &extProcPb.ProcessingRequest_RequestHeaders{
					RequestHeaders: &extProcPb.HttpHeaders{
						Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
							{Key: ":method", RawValue: []byte("POST")},
							{Key: ":path", RawValue: []byte("/v1/chat/completions")},
							{Key: "x-unchanged", RawValue: []byte("val")},
						}},
					},
				}},
				{Request: &extProcPb.ProcessingRequest_RequestBody{
					RequestBody: &extProcPb.HttpBody{Body: []byte(`{"model":"m","prompt":"hi"}`), EndOfStream: true},
				}},
			},
		}
		require.NoError(t, server.Process(srv))
		require.NotEmpty(t, srv.sentResponses)
		gotSet := make(map[string]string)
		for _, h := range srv.sentResponses[0].GetRequestHeaders().GetResponse().GetHeaderMutation().GetSetHeaders() {
			gotSet[h.GetHeader().GetKey()] = string(h.GetHeader().GetRawValue())
		}
		assert.NotEmpty(t, gotSet[reqcommon.RequestIDHeaderKey], "generated x-request-id must be emitted to Envoy")
		assert.NotContains(t, gotSet, "x-unchanged")
		assert.NotContains(t, gotSet, ":method")
	})

	t.Run("duplicate inbound request header is re-emitted so Envoy collapses it", func(t *testing.T) {
		server := &StreamingServer{}
		reqCtx := &RequestContext{
			TargetEndpoint: "10.0.0.3:8000",
			Request:        &Request{},
			Response:       &Response{},
		}
		envoyReq := &extProcPb.ProcessingRequest_RequestHeaders{
			RequestHeaders: &extProcPb.HttpHeaders{
				Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
					{Key: routing.DataParallelRankHeader, RawValue: []byte("7")},
					{Key: routing.DataParallelRankHeader, RawValue: []byte("1")},
					{Key: "x-unique", RawValue: []byte("stay")},
				}},
			},
		}
		require.NoError(t, server.HandleRequestHeaders(context.Background(), reqCtx, envoyReq))
		reqCtx.Request.Headers[routing.DataParallelRankHeader] = "1"

		mutation := server.generateRequestHeaderResponse(context.Background(), reqCtx).
			GetRequestHeaders().GetResponse().GetHeaderMutation()

		gotSet := make(map[string]string, len(mutation.GetSetHeaders()))
		for _, h := range mutation.GetSetHeaders() {
			gotSet[h.GetHeader().GetKey()] = string(h.GetHeader().GetRawValue())
		}

		assert.Equal(t, "1", gotSet[routing.DataParallelRankHeader], "duplicate inbound header must be emitted to overwrite all client copies")
		assert.NotContains(t, gotSet, "x-unique")
	})

	t.Run("hub mode on EndOfStream and WebSocket upgrades preserves input-control headers and strips caller auth", func(t *testing.T) {
		for _, tc := range []struct {
			name        string
			forward     bool
			endOfStream bool
			headers     []*configPb.HeaderValue
		}{
			{
				name:        "EndOfStream hub mode",
				forward:     true,
				endOfStream: true,
				headers: []*configPb.HeaderValue{
					{Key: ":method", RawValue: []byte(http.MethodGet)},
					{Key: metadata.ObjectiveKey, RawValue: []byte("premium")},
					{Key: reqcommon.TrustedCallerAuthHeaderKey, RawValue: []byte("secret-hop-token")},
				},
			},
			{
				name:        "EndOfStream non-hub mode",
				forward:     false,
				endOfStream: true,
				headers: []*configPb.HeaderValue{
					{Key: ":method", RawValue: []byte(http.MethodGet)},
					{Key: metadata.ObjectiveKey, RawValue: []byte("premium")},
					{Key: reqcommon.TrustedCallerAuthHeaderKey, RawValue: []byte("secret-hop-token")},
				},
			},
			{
				name:    "WebSocket upgrade hub mode",
				forward: true,
				headers: []*configPb.HeaderValue{
					{Key: ":method", RawValue: []byte(http.MethodGet)},
					{Key: "connection", RawValue: []byte("Upgrade")},
					{Key: "upgrade", RawValue: []byte("websocket")},
					{Key: metadata.ObjectiveKey, RawValue: []byte("premium")},
					{Key: reqcommon.TrustedCallerAuthHeaderKey, RawValue: []byte("secret-hop-token")},
				},
			},
			{
				name:    "WebSocket upgrade non-hub mode",
				forward: false,
				headers: []*configPb.HeaderValue{
					{Key: ":method", RawValue: []byte(http.MethodGet)},
					{Key: "connection", RawValue: []byte("Upgrade")},
					{Key: "upgrade", RawValue: []byte("websocket")},
					{Key: metadata.ObjectiveKey, RawValue: []byte("premium")},
					{Key: reqcommon.TrustedCallerAuthHeaderKey, RawValue: []byte("secret-hop-token")},
				},
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				server := &StreamingServer{director: &mockDirectorRequest{}}
				server.SetForwardInputControlHeaders(tc.forward)
				reqCtx := &RequestContext{
					Request:  &Request{},
					Response: &Response{},
				}
				envoyReq := &extProcPb.ProcessingRequest_RequestHeaders{
					RequestHeaders: &extProcPb.HttpHeaders{
						Headers:     &configPb.HeaderMap{Headers: tc.headers},
						EndOfStream: tc.endOfStream,
					},
				}
				require.NoError(t, server.HandleRequestHeaders(context.Background(), reqCtx, envoyReq))
				mutation := reqCtx.reqHeaderResp.GetRequestHeaders().GetResponse().GetHeaderMutation()
				if tc.forward {
					assert.NotContains(t, mutation.GetRemoveHeaders(), metadata.ObjectiveKey)
				} else {
					assert.Contains(t, mutation.GetRemoveHeaders(), metadata.ObjectiveKey)
				}
				assert.Contains(t, mutation.GetRemoveHeaders(), reqcommon.TrustedCallerAuthHeaderKey)
				assert.Nil(t, reqCtx.reqInbound.headers, "the inbound header snapshot must be cleared after generating header response")
			})
		}
	})
}

func clientHeaderValues(names []string, extra ...*configPb.HeaderValue) []*configPb.HeaderValue {
	values := make([]*configPb.HeaderValue, 0, len(names)+len(extra))
	for _, name := range names {
		values = append(values, &configPb.HeaderValue{Key: name, Value: "2"})
	}
	return append(values, extra...)
}

func mixedCaseHeaderNames(names []string) []string {
	mixed := make([]string, 0, len(names))
	for i, name := range names {
		if i%2 == 0 {
			mixed = append(mixed, http.CanonicalHeaderKey(name))
		} else {
			mixed = append(mixed, strings.ToUpper(name))
		}
	}
	return mixed
}

func setHeaderValues(mutation *extProcPb.HeaderMutation) map[string]string {
	set := make(map[string]string, len(mutation.GetSetHeaders()))
	for _, h := range mutation.GetSetHeaders() {
		set[h.GetHeader().GetKey()] = string(h.GetHeader().GetRawValue())
	}
	return set
}

func assertClientSGLangOverridesRemoved(t *testing.T, mutation *extProcPb.HeaderMutation) {
	t.Helper()

	set := setHeaderValues(mutation)
	for _, name := range reqcommon.SGLangOverrideHeaderKeys {
		assert.Contains(t, mutation.GetRemoveHeaders(), name)
		assert.NotContains(t, set, name)
	}
	assert.NotContains(t, mutation.GetRemoveHeaders(), "x-test")
	assert.NotContains(t, set, "x-test")
}

func TestGenerateRequestHeaderResponse_RemovesClientSGLangOverrideHeaders(t *testing.T) {
	newContext := func(t *testing.T, server *StreamingServer, headerNames []string) *RequestContext {
		t.Helper()

		reqCtx := &RequestContext{
			TargetEndpoint: "10.0.0.1:8000",
			RequestSize:    128,
			Request:        &Request{},
			Response:       &Response{},
		}
		envoyReq := &extProcPb.ProcessingRequest_RequestHeaders{
			RequestHeaders: &extProcPb.HttpHeaders{
				Headers: &configPb.HeaderMap{Headers: clientHeaderValues(headerNames,
					&configPb.HeaderValue{Key: ":method", RawValue: []byte(http.MethodPost)},
					&configPb.HeaderValue{Key: ":path", RawValue: []byte(reqcommon.PathChatCompletions)},
					&configPb.HeaderValue{Key: "x-test", Value: "val"},
				)},
			},
		}
		require.NoError(t, server.HandleRequestHeaders(t.Context(), reqCtx, envoyReq))
		return reqCtx
	}

	tests := []struct {
		name        string
		headerNames []string
		hubMode     bool
	}{
		{name: "lowercase", headerNames: reqcommon.SGLangOverrideHeaderKeys},
		{name: "mixed_case", headerNames: mixedCaseHeaderNames(reqcommon.SGLangOverrideHeaderKeys)},
		{name: "hub_mode", headerNames: reqcommon.SGLangOverrideHeaderKeys, hubMode: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			server := &StreamingServer{}
			server.SetForwardInputControlHeaders(tc.hubMode)
			reqCtx := newContext(t, server, tc.headerNames)

			mutation := server.generateRequestHeaderResponse(t.Context(), reqCtx).
				GetRequestHeaders().GetResponse().GetHeaderMutation()

			assertClientSGLangOverridesRemoved(t, mutation)
		})
	}

	t.Run("plugin_set_value_is_emitted_and_not_removed", func(t *testing.T) {
		server := &StreamingServer{}
		reqCtx := newContext(t, server, []string{reqcommon.SGLangOverrideRoutedDPRankHeaderKey})
		reqCtx.Request.Headers[reqcommon.SGLangOverrideRoutedDPRankHeaderKey] = "2"

		mutation := server.generateRequestHeaderResponse(t.Context(), reqCtx).
			GetRequestHeaders().GetResponse().GetHeaderMutation()

		assert.Equal(t, "2", setHeaderValues(mutation)[reqcommon.SGLangOverrideRoutedDPRankHeaderKey])
		assert.NotContains(t, mutation.GetRemoveHeaders(), reqcommon.SGLangOverrideRoutedDPRankHeaderKey)
		for _, name := range reqcommon.SGLangOverrideHeaderKeys {
			if name != reqcommon.SGLangOverrideRoutedDPRankHeaderKey {
				assert.Contains(t, mutation.GetRemoveHeaders(), name)
			}
		}
	})
}

func TestHandleRequestHeaders_RemovesClientSGLangOverrideHeadersWithoutBody(t *testing.T) {
	websocketHeaders := []*configPb.HeaderValue{
		{Key: "connection", RawValue: []byte("Upgrade")},
		{Key: "upgrade", RawValue: []byte("websocket")},
	}
	tests := []struct {
		name        string
		headerNames []string
		path        string
		endOfStream bool
		extra       []*configPb.HeaderValue
	}{
		{
			name:        "bodyless_lowercase",
			headerNames: reqcommon.SGLangOverrideHeaderKeys,
			path:        reqcommon.PathModels,
			endOfStream: true,
		},
		{
			name:        "bodyless_mixed_case",
			headerNames: mixedCaseHeaderNames(reqcommon.SGLangOverrideHeaderKeys),
			path:        reqcommon.PathModels,
			endOfStream: true,
		},
		{
			name:        "websocket_upgrade_lowercase",
			headerNames: reqcommon.SGLangOverrideHeaderKeys,
			path:        "/v1/realtime?model=m",
			extra:       websocketHeaders,
		},
		{
			name:        "websocket_upgrade_mixed_case",
			headerNames: mixedCaseHeaderNames(reqcommon.SGLangOverrideHeaderKeys),
			path:        "/v1/realtime?model=m",
			extra:       websocketHeaders,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			server := &StreamingServer{director: &mockDirectorRequest{}}
			reqCtx := &RequestContext{
				Request:  &Request{},
				Response: &Response{},
			}
			envoyReq := &extProcPb.ProcessingRequest_RequestHeaders{
				RequestHeaders: &extProcPb.HttpHeaders{
					Headers: &configPb.HeaderMap{Headers: clientHeaderValues(tc.headerNames, slices.Concat(tc.extra,
						[]*configPb.HeaderValue{
							{Key: ":method", RawValue: []byte(http.MethodGet)},
							{Key: ":path", RawValue: []byte(tc.path)},
							{Key: "x-test", Value: "val"},
						})...)},
					EndOfStream: tc.endOfStream,
				},
			}

			require.NoError(t, server.HandleRequestHeaders(t.Context(), reqCtx, envoyReq))

			assertClientSGLangOverridesRemoved(t,
				reqCtx.reqHeaderResp.GetRequestHeaders().GetResponse().GetHeaderMutation())
		})
	}
}

func TestGenerateRequestHeaderResponse_ConstantAllocsForUnchangedHeaders(t *testing.T) {
	ctx := log.IntoContext(t.Context(), logr.Discard())
	measure := func(count int) float64 {
		server := &StreamingServer{director: &mockDirector{}}
		reqCtx := &RequestContext{
			TargetEndpoint: "10.0.0.1:8000",
			RequestSize:    512,
			Request:        &Request{},
			Response:       &Response{},
		}
		require.NoError(t, server.HandleRequestHeaders(ctx, reqCtx, buildBenchEnvoyRequestHeaders(count)))
		return testing.AllocsPerRun(50, func() {
			_ = server.generateRequestHeaderResponse(ctx, reqCtx)
		})
	}

	allocs20 := measure(20)
	allocs50 := measure(50)
	assert.Equal(t, allocs20, allocs50,
		"unchanged client headers must not scale generateRequestHeaderResponse allocations (20 headers: %.1f, 50 headers: %.1f)",
		allocs20, allocs50)
}
