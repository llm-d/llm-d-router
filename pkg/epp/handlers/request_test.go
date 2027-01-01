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
	"strings"
	"testing"
	"time"

	configPb "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	extProcFilterPb "github.com/envoyproxy/go-control-plane/envoy/extensions/filters/http/ext_proc/v3"
	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	envoyTypePb "github.com/envoyproxy/go-control-plane/envoy/type/v3"
	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/baggage"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace/noop"
	grpcmetadata "google.golang.org/grpc/metadata"
	"sigs.k8s.io/controller-runtime/pkg/log"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/common/observability/toolcalling"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/anthropic"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/passthrough"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/sglanghttp"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllminference"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

func newTestStreamingServer(deps engine.Dependencies) *StreamingServer {
	return newStreamingServerWithEngine(engine.NewWithDependencies(deps), 0, 0)
}

func newTraceTestServer() *StreamingServer {
	registry := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard())
	return newTestStreamingServer(engine.Dependencies{Director: &mockDirector{}, ParserRegistry: registry})
}

func requestHeadersWithPath(headers []*configPb.HeaderValue) []*configPb.HeaderValue {
	all := make([]*configPb.HeaderValue, 0, len(headers)+1)
	all = append(all, &configPb.HeaderValue{Key: ":path", RawValue: []byte(reqcommon.PathCompletions)})
	return append(all, headers...)
}

func processRequestHeaders(ctx context.Context, t *testing.T, headers []*configPb.HeaderValue) {
	t.Helper()
	stream := &scriptedProcessServer{
		ctx: ctx,
		reqs: []*extProcPb.ProcessingRequest{{
			Request: &extProcPb.ProcessingRequest_RequestHeaders{
				RequestHeaders: &extProcPb.HttpHeaders{
					Headers: &configPb.HeaderMap{Headers: requestHeadersWithPath(headers)},
				},
			},
		}},
	}
	require.NoError(t, newTraceTestServer().Process(stream))
}

func processRequestHeaderMutation(t *testing.T, headers []*configPb.HeaderValue) *extProcPb.HeaderMutation {
	t.Helper()
	stream := &replayProcessServer{
		ctx: context.Background(),
		reqs: []*extProcPb.ProcessingRequest{
			{
				Request: &extProcPb.ProcessingRequest_RequestHeaders{
					RequestHeaders: &extProcPb.HttpHeaders{
						Headers: &configPb.HeaderMap{Headers: requestHeadersWithPath(headers)},
					},
				},
			},
			{
				Request: &extProcPb.ProcessingRequest_RequestBody{
					RequestBody: &extProcPb.HttpBody{
						Body:        []byte(`{"model":"m","prompt":"hi"}`),
						EndOfStream: true,
					},
				},
			},
		},
	}
	require.NoError(t, newTraceTestServer().Process(stream))
	require.NotEmpty(t, stream.sentResponses)
	return stream.sentResponses[0].GetRequestHeaders().GetResponse().GetHeaderMutation()
}

func TestExtractTraceContext(t *testing.T) {
	recorder := tracetest.NewSpanRecorder()
	provider := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder))
	useTracerProvider(t, provider)
	t.Cleanup(func() { _ = provider.Shutdown(context.Background()) })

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
			recorder.Reset()
			processRequestHeaders(context.Background(), t, tc.headers)
			ended := recorder.Ended()
			require.Len(t, ended, 1)

			parent := ended[0].Parent()
			assert.Equal(t, tc.wantHasTrace, parent.IsValid(), "parent span context validity should match")
			if tc.wantHasTrace {
				assert.Equal(t, tc.wantTraceID, parent.TraceID().String(), "parent trace ID should match upstream")
				assert.Equal(t, spanID, parent.SpanID().String(), "parent span ID should match upstream")
				assert.Equal(t, tc.wantRemote, parent.IsRemote(), "parent span context should be remote")
				assert.Equal(t, tc.wantTraceID, ended[0].SpanContext().TraceID().String(), "request span should join upstream trace")
			}
		})
	}
}

func TestExtractTraceContextPrefersHTTPHeadersOverGRPCMetadata(t *testing.T) {
	recorder := tracetest.NewSpanRecorder()
	provider := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder))
	useTracerProvider(t, provider)
	t.Cleanup(func() { _ = provider.Shutdown(context.Background()) })

	const (
		metadataTraceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0c9902b7-01"
		headerTraceparent   = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
	)
	ctx := grpcmetadata.NewIncomingContext(context.Background(), grpcmetadata.Pairs("traceparent", metadataTraceparent))
	processRequestHeaders(ctx, t, []*configPb.HeaderValue{{Key: "traceparent", Value: headerTraceparent}})

	ended := recorder.Ended()
	require.Len(t, ended, 1)
	parent := ended[0].Parent()
	assert.True(t, parent.IsValid())
	assert.True(t, parent.IsRemote())
	assert.Equal(t, "0af7651916cd43dd8448eb211c80319c", parent.TraceID().String())
	assert.Equal(t, "b7ad6b7169203331", parent.SpanID().String())
	assert.Equal(t, "0af7651916cd43dd8448eb211c80319c", ended[0].SpanContext().TraceID().String())
}

func TestInboundRequestPopulate_EnvoyNormalization(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name        string
		headers     []*configPb.HeaderValue
		wantHeaders map[string]string
		wantAbsent  []string
	}{
		{
			name: "lowercases_mixed_case_header_keys",
			headers: []*configPb.HeaderValue{
				{Key: "X-Test", Value: "val"},
			},
			wantHeaders: map[string]string{"x-test": "val"},
		},
		{
			name: "prefers_raw_value_over_value",
			headers: []*configPb.HeaderValue{
				{Key: metadata.ObjectiveKey, RawValue: []byte("binary-id"), Value: "wrong-id"},
			},
			wantHeaders: map[string]string{metadata.ObjectiveKey: "binary-id"},
		},
		{
			name: "preserves_caller_auth_header_on_ingress",
			headers: []*configPb.HeaderValue{
				{Key: "X-Llm-D-Trusted-Caller-Auth", Value: "v1=1764878400.deadbeef"},
			},
			wantHeaders: map[string]string{
				reqcommon.TrustedCallerAuthHeaderKey: "v1=1764878400.deadbeef",
			},
		},
		{
			name: "drops_client_supplied_routing_headers",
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
			t.Parallel()
			var in inboundRequest
			in.populate(&extProcPb.ProcessingRequest_RequestHeaders{
				RequestHeaders: &extProcPb.HttpHeaders{
					Headers: &configPb.HeaderMap{Headers: tc.headers},
				},
			})
			for k, v := range tc.wantHeaders {
				assert.Equal(t, v, in.headers[k], "Header %q should match expected value", k)
			}
			for _, k := range tc.wantAbsent {
				assert.NotContains(t, in.headers, k)
			}
		})
	}
}

// With tracing disabled the noop tracer keeps the extracted remote span context,
// so the client's trace headers are forwarded unchanged.
func TestGenerateHeaders_ForwardsTraceContextWhenTracingDisabled(t *testing.T) {
	useTracerProvider(t, noop.NewTracerProvider())
	tracing.InitTextMapPropagator()

	const clientTraceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0c9902b7-01"
	mutation := processRequestHeaderMutation(t, []*configPb.HeaderValue{
		{Key: "traceparent", RawValue: []byte(clientTraceparent)},
		{Key: "tracestate", RawValue: []byte("vendor=abc")},
	})
	got := map[string]string{}
	for _, h := range mutation.GetSetHeaders() {
		got[strings.ToLower(h.Header.Key)] = string(h.Header.RawValue)
	}
	assert.Equal(t, clientTraceparent, got["traceparent"])
	assert.Equal(t, "vendor=abc", got["tracestate"])
}

func TestGenerateHeaders_MergesMultipleBaggageHeaders(t *testing.T) {
	useTracerProvider(t, noop.NewTracerProvider())
	tracing.InitTextMapPropagator()

	mutation := processRequestHeaderMutation(t, []*configPb.HeaderValue{
		{Key: "Baggage", RawValue: []byte("focus.workload.id=support_bot")},
		{Key: "baggage", RawValue: []byte("tenant.id=t-7")},
	})
	got := map[string]string{}
	for _, h := range mutation.GetSetHeaders() {
		got[strings.ToLower(h.Header.Key)] = string(h.Header.RawValue)
	}

	parsed, err := baggage.Parse(got["baggage"])
	require.NoError(t, err)
	assert.Equal(t, "support_bot", parsed.Member("focus.workload.id").Value())
	assert.Equal(t, "t-7", parsed.Member("tenant.id").Value())
}

// Envoy keeps a client header unless the mutation removes it, so a trace header
// the propagator does not re-inject must be removed.
func TestRequestHeaderMutation_RemovesUninjectedTraceHeaders(t *testing.T) {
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
			mutation := processRequestHeaderMutation(t, clientHeaders)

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

type emitScoresCapturingDirector struct {
	mockDirector
	seenEmitEndpointScores bool
	scores                 map[string]float64
}

func (d *emitScoresCapturingDirector) HandleRequest(_ context.Context, reqCtx *requestcontrol.RequestContext, _ *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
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
			server := newTestStreamingServer(engine.Dependencies{
				Config:         engine.Config{EmitEndpointScores: tc.emitEndpointScores},
				Director:       director,
				ParserRegistry: registry,
			})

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

func headersFrame(headers map[string]string) *extProcPb.ProcessingRequest_RequestHeaders {
	hv := make([]*configPb.HeaderValue, 0, len(headers))
	for k, v := range headers {
		hv = append(hv, &configPb.HeaderValue{Key: k, Value: v})
	}
	return &extProcPb.ProcessingRequest_RequestHeaders{
		RequestHeaders: &extProcPb.HttpHeaders{Headers: &configPb.HeaderMap{Headers: hv}},
	}
}

// Envoy sends the body of a route with request_body_mode NONE straight to the
// model server. The EPP then routes on the headers, and still processes the
// response.
func TestProcessRequestHeadersWithoutBody(t *testing.T) {
	call := map[string]string{
		":method": http.MethodPost, ":path": vllmpb.Inference_Generate_FullMethodName, "content-type": "application/grpc", "content-length": "16777216",
		reqcommon.MMHashesHeaderKey: "image:h1", reqcommon.RequestModelHeaderKey: "m",
	}
	noBody := &extProcPb.ProtocolConfiguration{ResponseBodyMode: extProcFilterPb.ProcessingMode_FULL_DUPLEX_STREAMED}
	process := func(t *testing.T, headers map[string]string, modes *extProcPb.ProtocolConfiguration, rest ...*extProcPb.ProcessingRequest) (*headersOnlyDirector, []*extProcPb.ProcessingResponse) {
		director := &headersOnlyDirector{}
		server := newTestStreamingServer(engine.Dependencies{Director: director,
			ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{vllminference.NewVllmInferenceParser()}, logr.Discard())})
		srv := &replayProcessServer{ctx: log.IntoContext(t.Context(), logr.Discard()),
			reqs: append([]*extProcPb.ProcessingRequest{{Request: headersFrame(headers), ProtocolConfig: modes}}, rest...)}
		require.NoError(t, server.Process(srv))
		return director, srv.sentResponses
	}
	response := &extProcPb.ProcessingRequest{Request: &extProcPb.ProcessingRequest_ResponseHeaders{
		ResponseHeaders: &extProcPb.HttpHeaders{Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{{Key: ":status", RawValue: []byte("200")}}}},
	}}

	t.Run("routed_on_the_headers", func(t *testing.T) {
		director, sent := process(t, call, noBody, response)
		require.Len(t, sent, 2)
		mutation := sent[0].GetRequestHeaders().GetResponse().GetHeaderMutation()
		set := make(map[string]string)
		for _, h := range mutation.GetSetHeaders() {
			set[h.GetHeader().GetKey()] = string(h.GetHeader().GetRawValue())
		}
		assert.Equal(t, "1.2.3.4:80", set[metadata.DestinationEndpointKey])
		assert.NotContains(t, set, "Content-Length")
		assert.Subset(t, mutation.GetRemoveHeaders(), []string{reqcommon.MMHashesHeaderKey, reqcommon.RequestModelHeaderKey})
		assert.NotNil(t, sent[1].GetResponseHeaders())
		require.NotNil(t, director.body)
		assert.Equal(t, "m", director.body.Model)
		assert.Equal(t, 1<<24, director.requestSize)
	})
	t.Run("body_needed", func(t *testing.T) {
		headers := maps.Clone(call)
		delete(headers, reqcommon.MMHashesHeaderKey)
		director, sent := process(t, headers, noBody)
		require.Len(t, sent, 1)
		got := make(map[string]string)
		for _, h := range sent[0].GetImmediateResponse().GetHeaders().GetSetHeaders() {
			got[h.GetHeader().GetKey()] = string(h.GetHeader().GetRawValue())
		}
		assert.Equal(t, "true", got[reqcommon.BodyRequiredHeaderKey])
		assert.Nil(t, director.body)
	})
	t.Run("gateway_sends_the_body", func(t *testing.T) {
		body := grpctest.Frame(t, &vllmpb.GenerateRequest{Model: "m", Prompt: &vllmpb.GenerateRequest_Text{Text: "hi"}})
		director, sent := process(t, call, &extProcPb.ProtocolConfiguration{RequestBodyMode: extProcFilterPb.ProcessingMode_FULL_DUPLEX_STREAMED},
			&extProcPb.ProcessingRequest{Request: &extProcPb.ProcessingRequest_RequestBody{RequestBody: &extProcPb.HttpBody{Body: body, EndOfStream: true}}})
		require.NotEmpty(t, sent)
		require.NotNil(t, director.body)
		assert.Equal(t, "hi", director.body.Generate.Text)
	})
}

// headersOnlyDirector keeps the request that it routes.
type headersOnlyDirector struct {
	mockDirectorRequest
	body        *fwkrequest.InferenceRequestBody
	requestSize int
}

func (d *headersOnlyDirector) HandleRequest(ctx context.Context, reqCtx *requestcontrol.RequestContext, body *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	d.body, d.requestSize = body, reqCtx.RequestSize
	return d.mockDirectorRequest.HandleRequest(ctx, reqCtx, body)
}

func (*headersOnlyDirector) HandleResponseHeader(_ context.Context, reqCtx *requestcontrol.RequestContext) *requestcontrol.RequestContext {
	return reqCtx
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
			var in inboundRequest
			in.populate(headersFrame(tc.headers))
			assert.Equal(t, tc.want, in.webSocketUpgrade)
		})
	}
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

func TestProcessRejectsDisallowedGRPCMethod_MultiLineHeaders(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name  string
		lines [][2]string
	}{
		{
			name: "duplicate_content_type_lines",
			lines: [][2]string{
				{":method", http.MethodPost},
				{":path", "/vllm.Control/Shutdown"},
				{"content-type", "text/plain"},
				{"content-type", "application/grpc"},
			},
		},
		{
			name: "duplicate_te_lines",
			lines: [][2]string{
				{":method", http.MethodPost},
				{":path", "/vllm.Control/Shutdown"},
				{"content-type", "text/plain"},
				{"te", "gzip"},
				{"te", "trailers"},
			},
		},
		{
			name: "te_before_grpc_content_type_on_unqualified_path",
			lines: [][2]string{
				{":method", http.MethodPost},
				{":path", "/v1/models"},
				{"te", "trailers"},
				{"content-type", "application/grpc"},
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			server := newTestStreamingServer(engine.Dependencies{
				Director:       &mockDirectorRequest{},
				ParserRegistry: grpcTestRegistry(t),
			})
			srv := &replayProcessServer{
				ctx:  t.Context(),
				reqs: []*extProcPb.ProcessingRequest{{Request: headersFrameLines(tc.lines...)}},
			}
			require.NoError(t, server.Process(srv))
			require.Len(t, srv.sentResponses, 1)
			resp := srv.sentResponses[0].GetImmediateResponse()
			require.NotNil(t, resp)
			assert.Equal(t, envoyTypePb.StatusCode_Forbidden, resp.GetStatus().GetCode())
		})
	}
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
			server := newTestStreamingServer(engine.Dependencies{Director: &mockDirectorRequest{}})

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
			var in inboundRequest
			in.populate(headersFrameLines(tc.lines...))
			assert.Equal(t, tc.want, in.webSocketUpgrade)
		})
	}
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
	server := newTestStreamingServer(engine.Dependencies{Director: &mockDirectorRequest{rank: "5"}})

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
	server := newTestStreamingServer(engine.Dependencies{
		Director:                   &mockDirectorRequest{},
		ForwardInputControlHeaders: true,
	})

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
	rank       string
	setHeaders map[string]string
}

func (m *mockDirectorRequest) HandleRequest(_ context.Context, reqCtx *requestcontrol.RequestContext, _ *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	endpoint := defaultTestEndpoint()
	reqCtx.TargetEndpoint = net.JoinHostPort(endpoint.GetIPAddress(), endpoint.GetPort())
	// prepareRequest sets the scheduler-picked rank after the client headers
	// are collected; the mutation must carry this value, not the client's.
	if m.rank != "" {
		reqCtx.Request.Headers[routing.DataParallelRankHeader] = m.rank
	}
	maps.Copy(reqCtx.Request.Headers, m.setHeaders)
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
			recorder.Reset()
			processRequestHeaders(context.Background(), t, tc.headers)

			ended := recorder.Ended()
			require.Len(t, ended, 1)
			attrs := attribute.NewSet(ended[0].Attributes()...)
			id, hasID := attrs.Value(semconv.LLMDEPPFairnessIDKey)
			source, hasSource := attrs.Value(semconv.LLMDEPPFairnessSourceKey)

			require.True(t, hasID && hasSource, "identity and source are recorded together")
			assert.Equal(t, tc.wantID, id.AsString())
			assert.Equal(t, tc.wantSource, source.AsString())
		})
	}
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

func (d *requestIntegrityDirector) HandleRequest(ctx context.Context, reqCtx *requestcontrol.RequestContext, _ *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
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
			headersEoS := &extProcPb.ProcessingRequest{
				Request: &extProcPb.ProcessingRequest_ResponseHeaders{
					ResponseHeaders: &extProcPb.HttpHeaders{EndOfStream: true},
				},
			}
			srv, director := processGenerate(t, tc.body, headersEoS)

			require.Len(t, srv.sentResponses, 3)
			require.Equal(t, tc.body, string(srv.sentResponses[1].GetRequestBody().GetResponse().GetBodyMutation().GetStreamedResponse().GetBody()))
			require.NotNil(t, director.body)
			require.NotNil(t, director.body.Generate)
			require.IsType(t, fwkrequest.PayloadMap{}, director.body.Payload)
			hasPrompt := len(director.body.Generate.TokenIDs) > 0 || director.body.Generate.Text != ""
			require.Equal(t, !tc.wantBatch, hasPrompt)
			// Only an opaque response completes in HandleResponseBody on a headers-only response.
			require.Equal(t, tc.wantBatch, director.responseBodyEoS)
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

func processGenerate(t *testing.T, body string, extra ...*extProcPb.ProcessingRequest) (*scriptedProcessServer, *generateRequestDirector) {
	t.Helper()
	director := &generateRequestDirector{}
	reqs := append([]*extProcPb.ProcessingRequest{
		newRequestHeaders(map[string]string{":path": "/generate"}),
		requestBodyMsg([]byte(body)),
	}, extra...)
	srv := &scriptedProcessServer{
		ctx:  t.Context(),
		reqs: reqs,
	}
	registry := parsing.NewParserRegistry([]fwkrh.Parser{sglanghttp.NewSGLangHTTPParser()}, logr.Discard())
	require.NoError(t, newTestStreamingServer(engine.Dependencies{Director: director, ParserRegistry: registry}).Process(srv))
	return srv, director
}

type generateRequestDirector struct {
	mockDirector
	body            *fwkrequest.InferenceRequestBody
	responseBodyEoS bool
}

func (d *generateRequestDirector) HandleRequest(_ context.Context, reqCtx *requestcontrol.RequestContext, body *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	d.body = body
	return reqCtx, nil
}

func (d *generateRequestDirector) HandleResponseBody(_ context.Context, reqCtx *requestcontrol.RequestContext, endOfStream bool) *requestcontrol.RequestContext {
	if endOfStream {
		d.responseBodyEoS = true
	}
	return reqCtx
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
				apiType, ok := reqcommon.MatchAPIType(tt.path)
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
			server := newTestStreamingServer(engine.Dependencies{
				Config:         engine.Config{EnableToolCallingTelemetry: !tt.disabled},
				Director:       director,
				ParserRegistry: registry,
			})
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

func TestProcessRequestHeaders_EmitsGeneratedRequestIDAndCollapsesDuplicates(t *testing.T) {
	t.Run("generated_x_request_id_emitted_when_client_omits_it", func(t *testing.T) {
		ctx := log.IntoContext(t.Context(), logr.Discard())
		registry := parsing.NewParserRegistry([]fwkrh.Parser{passthrough.NewPassthroughParser()}, logr.Discard())
		server := newTestStreamingServer(engine.Dependencies{Director: &mockDirector{}, ParserRegistry: registry})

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

	t.Run("duplicate_inbound_request_header_reemitted", func(t *testing.T) {
		ctx := log.IntoContext(t.Context(), logr.Discard())
		registry := parsing.NewParserRegistry([]fwkrh.Parser{passthrough.NewPassthroughParser()}, logr.Discard())
		server := newTestStreamingServer(engine.Dependencies{
			Director:       &mockDirectorRequest{rank: "1"},
			ParserRegistry: registry,
		})
		srv := &replayProcessServer{
			ctx: ctx,
			reqs: []*extProcPb.ProcessingRequest{
				{Request: &extProcPb.ProcessingRequest_RequestHeaders{
					RequestHeaders: &extProcPb.HttpHeaders{
						Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
							{Key: ":method", RawValue: []byte("POST")},
							{Key: ":path", RawValue: []byte("/v1/chat/completions")},
							{Key: routing.DataParallelRankHeader, RawValue: []byte("7")},
							{Key: routing.DataParallelRankHeader, RawValue: []byte("1")},
							{Key: "x-unique", RawValue: []byte("stay")},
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
		assert.Equal(t, "1", gotSet[routing.DataParallelRankHeader])
		assert.NotContains(t, gotSet, "x-unique")
	})

	t.Run("bodyless_request_routes_to_random_endpoint", func(t *testing.T) {
		ctx := log.IntoContext(t.Context(), logr.Discard())
		server := newTestStreamingServer(engine.Dependencies{
			Director: &mockDirectorRequest{endpoint: &datalayer.EndpointMetadata{Address: "fd99:0:0:8::bec5", Port: "8000"}},
		})
		frame := headersFrame(map[string]string{":method": http.MethodGet, ":path": reqcommon.PathModels})
		frame.RequestHeaders.EndOfStream = true
		srv := &replayProcessServer{
			ctx:  ctx,
			reqs: []*extProcPb.ProcessingRequest{{Request: frame}},
		}
		require.NoError(t, server.Process(srv))
		require.Len(t, srv.sentResponses, 1)
		gotSet := make(map[string]string)
		for _, h := range srv.sentResponses[0].GetRequestHeaders().GetResponse().GetHeaderMutation().GetSetHeaders() {
			gotSet[h.GetHeader().GetKey()] = string(h.GetHeader().GetRawValue())
		}
		assert.Equal(t, "[fd99:0:0:8::bec5]:8000", gotSet[metadata.DestinationEndpointKey])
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

func TestProcessRequestHeaders_RemovesClientSGLangOverrideHeaders(t *testing.T) {
	websocketHeaders := []*configPb.HeaderValue{
		{Key: "connection", RawValue: []byte("Upgrade")},
		{Key: "upgrade", RawValue: []byte("websocket")},
	}
	tests := []struct {
		name        string
		method      string
		path        string
		headerNames []string
		extra       []*configPb.HeaderValue
		body        string
		endOfStream bool
		hubMode     bool
	}{
		{
			name:        "scheduled_lowercase",
			method:      http.MethodPost,
			path:        reqcommon.PathChatCompletions,
			headerNames: reqcommon.SGLangOverrideHeaderKeys,
			body:        `{"model":"m","prompt":"hi"}`,
		},
		{
			name:        "scheduled_mixed_case",
			method:      http.MethodPost,
			path:        reqcommon.PathChatCompletions,
			headerNames: mixedCaseHeaderNames(reqcommon.SGLangOverrideHeaderKeys),
			body:        `{"model":"m","prompt":"hi"}`,
		},
		{
			name:        "scheduled_hub_mode",
			method:      http.MethodPost,
			path:        reqcommon.PathChatCompletions,
			headerNames: reqcommon.SGLangOverrideHeaderKeys,
			body:        `{"model":"m","prompt":"hi"}`,
			hubMode:     true,
		},
		{
			name:        "bodyless_lowercase",
			method:      http.MethodGet,
			path:        reqcommon.PathModels,
			headerNames: reqcommon.SGLangOverrideHeaderKeys,
			endOfStream: true,
		},
		{
			name:        "bodyless_mixed_case",
			method:      http.MethodGet,
			path:        reqcommon.PathModels,
			headerNames: mixedCaseHeaderNames(reqcommon.SGLangOverrideHeaderKeys),
			endOfStream: true,
		},
		{
			name:        "websocket_upgrade_lowercase",
			method:      http.MethodGet,
			path:        "/v1/realtime?model=m",
			headerNames: reqcommon.SGLangOverrideHeaderKeys,
			extra:       websocketHeaders,
		},
		{
			name:        "websocket_upgrade_mixed_case",
			method:      http.MethodGet,
			path:        "/v1/realtime?model=m",
			headerNames: mixedCaseHeaderNames(reqcommon.SGLangOverrideHeaderKeys),
			extra:       websocketHeaders,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx := log.IntoContext(t.Context(), logr.Discard())
			registry := parsing.NewParserRegistry([]fwkrh.Parser{passthrough.NewPassthroughParser()}, logr.Discard())
			server := newTestStreamingServer(engine.Dependencies{
				Director:                   &mockDirectorRequest{},
				ParserRegistry:             registry,
				ForwardInputControlHeaders: tc.hubMode,
			})
			reqs := []*extProcPb.ProcessingRequest{{
				Request: &extProcPb.ProcessingRequest_RequestHeaders{
					RequestHeaders: &extProcPb.HttpHeaders{
						Headers: &configPb.HeaderMap{Headers: clientHeaderValues(tc.headerNames, slices.Concat(tc.extra,
							[]*configPb.HeaderValue{
								{Key: ":method", RawValue: []byte(tc.method)},
								{Key: ":path", RawValue: []byte(tc.path)},
								{Key: "x-test", Value: "val"},
							})...)},
						EndOfStream: tc.endOfStream,
					},
				},
			}}
			if tc.body != "" {
				reqs = append(reqs, &extProcPb.ProcessingRequest{
					Request: &extProcPb.ProcessingRequest_RequestBody{
						RequestBody: &extProcPb.HttpBody{Body: []byte(tc.body), EndOfStream: true},
					},
				})
			}
			srv := &replayProcessServer{ctx: ctx, reqs: reqs}
			require.NoError(t, server.Process(srv))
			require.NotEmpty(t, srv.sentResponses)

			assertClientSGLangOverridesRemoved(t,
				srv.sentResponses[0].GetRequestHeaders().GetResponse().GetHeaderMutation())
		})
	}

	t.Run("plugin_set_value_is_emitted_and_not_removed", func(t *testing.T) {
		ctx := log.IntoContext(t.Context(), logr.Discard())
		registry := parsing.NewParserRegistry([]fwkrh.Parser{passthrough.NewPassthroughParser()}, logr.Discard())
		server := newTestStreamingServer(engine.Dependencies{
			Director: &mockDirectorRequest{
				setHeaders: map[string]string{reqcommon.SGLangOverrideRoutedDPRankHeaderKey: "2"},
			},
			ParserRegistry: registry,
		})
		srv := &replayProcessServer{
			ctx: ctx,
			reqs: []*extProcPb.ProcessingRequest{
				{Request: &extProcPb.ProcessingRequest_RequestHeaders{
					RequestHeaders: &extProcPb.HttpHeaders{
						Headers: &configPb.HeaderMap{Headers: clientHeaderValues([]string{reqcommon.SGLangOverrideRoutedDPRankHeaderKey},
							&configPb.HeaderValue{Key: ":method", RawValue: []byte(http.MethodPost)},
							&configPb.HeaderValue{Key: ":path", RawValue: []byte(reqcommon.PathChatCompletions)},
							&configPb.HeaderValue{Key: "x-test", Value: "val"},
						)},
					},
				}},
				{Request: &extProcPb.ProcessingRequest_RequestBody{
					RequestBody: &extProcPb.HttpBody{Body: []byte(`{"model":"m","prompt":"hi"}`), EndOfStream: true},
				}},
			},
		}
		require.NoError(t, server.Process(srv))
		require.NotEmpty(t, srv.sentResponses)

		mutation := srv.sentResponses[0].GetRequestHeaders().GetResponse().GetHeaderMutation()
		assert.Equal(t, "2", setHeaderValues(mutation)[reqcommon.SGLangOverrideRoutedDPRankHeaderKey])
		assert.NotContains(t, mutation.GetRemoveHeaders(), reqcommon.SGLangOverrideRoutedDPRankHeaderKey)
		for _, name := range reqcommon.SGLangOverrideHeaderKeys {
			if name != reqcommon.SGLangOverrideRoutedDPRankHeaderKey {
				assert.Contains(t, mutation.GetRemoveHeaders(), name)
			}
		}
	})
}

func TestDecisionToRequestHeaderResponse_ConstantAllocsForUnchangedHeaders(t *testing.T) {
	ctx := log.IntoContext(t.Context(), logr.Discard())
	measure := func(count int) float64 {
		server := newTestStreamingServer(engine.Dependencies{Director: &mockDirector{}})
		envoyReq := buildBenchEnvoyRequestHeaders(count)
		envoyReq.RequestHeaders.EndOfStream = true
		var reqIn inboundRequest
		reqIn.populate(envoyReq)
		sess := server.newSession(ctx)
		action, err := sess.OnRequestHeaders(ctx, reqIn.toEngineInput(true))
		require.NoError(t, err)
		sess.Close(ctx)
		decision := action.Decision
		return testing.AllocsPerRun(50, func() {
			_ = decisionToRequestHeaderResponse(decision)
		})
	}

	allocs20 := measure(20)
	allocs50 := measure(50)
	assert.Equal(t, allocs20, allocs50,
		"unchanged client headers must not scale decisionToRequestHeaderResponse allocations (20 headers: %.1f, 50 headers: %.1f)",
		allocs20, allocs50)
}
