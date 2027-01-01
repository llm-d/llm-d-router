/*
Copyright 2025 The llm-d Authors.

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
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"regexp"
	"strings"
	"testing"
	"time"

	configPb "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/go-logr/logr"
	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/propagation"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace"
	"go.opentelemetry.io/otel/trace/noop"
	coltracepb "go.opentelemetry.io/proto/otlp/collector/trace/v1"
	commonpb "go.opentelemetry.io/proto/otlp/common/v1"
	grpcmetadata "google.golang.org/grpc/metadata"
	"google.golang.org/protobuf/proto"
	"sigs.k8s.io/controller-runtime/pkg/log"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/common/observability/toolcalling"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/anthropic"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

const (
	upstreamTraceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0c9902b7-01"
	// upstreamTraceID is the trace ID of upstreamTraceparent: the trace the EPP
	// must join rather than starting a fresh one.
	upstreamTraceID = "4bf92f3577b34da6a3ce929d0e0e4736"
)

// scriptedProcessServer replays its messages in order, then reports EOF so
// Process returns cleanly.
type scriptedProcessServer struct {
	mockProcessServer
	ctx  context.Context
	reqs []*extProcPb.ProcessingRequest
}

func (m *scriptedProcessServer) Recv() (*extProcPb.ProcessingRequest, error) {
	if len(m.reqs) == 0 {
		return nil, io.EOF
	}
	req := m.reqs[0]
	m.reqs = m.reqs[1:]
	return req, nil
}

func (m *scriptedProcessServer) Context() context.Context { return m.ctx }

func newRequestHeaders(headers map[string]string) *extProcPb.ProcessingRequest {
	values := make([]*configPb.HeaderValue, 0, len(headers))
	for key, value := range headers {
		values = append(values, &configPb.HeaderValue{Key: key, RawValue: []byte(value)})
	}
	return &extProcPb.ProcessingRequest{
		Request: &extProcPb.ProcessingRequest_RequestHeaders{
			RequestHeaders: &extProcPb.HttpHeaders{
				Headers: &configPb.HeaderMap{Headers: values},
				// EndOfStream would route to a random endpoint and need a director.
				EndOfStream: false,
			},
		},
	}
}

// runProcess drives Process over a single RequestHeaders message and returns the
// lines it logged.
func runProcess(t *testing.T, headers map[string]string) []string {
	return runProcessWithContext(context.Background(), t, headers)
}

func runProcessWithContext(ctx context.Context, t *testing.T, headers map[string]string) []string {
	t.Helper()

	var logged []string
	capture := funcr.New(func(prefix, args string) {
		logged = append(logged, prefix+" "+args)
	}, funcr.Options{Verbosity: 2})

	srv := &scriptedProcessServer{
		ctx:  log.IntoContext(ctx, capture),
		reqs: []*extProcPb.ProcessingRequest{newRequestHeaders(headers)},
	}
	require.NoError(t, newTestStreamingServer(engine.Dependencies{}).Process(srv))

	return logged
}

func TestProcessCorrelatesRequestLogsWithGRPCMetadata(t *testing.T) {
	useTracerProvider(t, sdktrace.NewTracerProvider(sdktrace.WithSampler(sdktrace.AlwaysSample())))

	const metadataTraceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0c9902b7-01"
	ctx := grpcmetadata.NewIncomingContext(context.Background(), grpcmetadata.Pairs("traceparent", metadataTraceparent))
	entry := entryLine(t, runProcessWithContext(ctx, t, map[string]string{
		"x-request-id": "req-grpc-metadata",
	}))

	require.Contains(t, entry, upstreamTraceID, "EPP should join the trace from incoming gRPC metadata")
}

func entryLine(t *testing.T, logged []string) string {
	t.Helper()

	for _, rec := range logged {
		if strings.Contains(rec, "EPP received request") {
			return rec
		}
	}
	t.Fatalf("entry-point log line not found in %v", logged)
	return ""
}

// Pins the entry-point wiring rather than the helper: this fails if server.go
// stops installing the enriched logger.
func TestProcessCorrelatesRequestLogsWithTrace(t *testing.T) {
	useTracerProvider(t, sdktrace.NewTracerProvider(sdktrace.WithSampler(sdktrace.AlwaysSample())))

	entry := entryLine(t, runProcess(t, map[string]string{
		"traceparent":  upstreamTraceparent,
		"x-request-id": "req-correlation-1",
	}))

	require.Contains(t, entry, tracing.LogKeyTraceID)
	require.Contains(t, entry, tracing.LogKeySpanID)
	require.Contains(t, entry, upstreamTraceID, "must join the upstream trace, not start a fresh one")
	require.Contains(t, entry, "req-correlation-1", "correlation must not displace the request ID")
	require.Equal(t, 1, strings.Count(entry, tracing.LogKeyTraceID), "trace_id must appear once: %q", entry)
}

// With tracing off the span context is invalid, so request logs are unchanged.
func TestProcessOmitsCorrelationWhenTracingDisabled(t *testing.T) {
	useTracerProvider(t, noop.NewTracerProvider())

	entry := entryLine(t, runProcess(t, map[string]string{"x-request-id": "req-correlation-2"}))

	require.Contains(t, entry, "req-correlation-2")
	require.NotContains(t, entry, tracing.LogKeyTraceID)
	require.NotContains(t, entry, tracing.LogKeySpanID)
}

func TestProcessAttributesAPISurface(t *testing.T) {
	for _, tt := range []struct {
		name, path, body, surface string
	}{
		{name: "plain messages", path: reqcommon.PathMessages, body: `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`, surface: "messages"},
		{name: "plain chat", path: reqcommon.PathChatCompletions, body: `{"model":"m","messages":[{"role":"user","content":"hi"}]}`, surface: "chat_completions"},
		{name: "malformed messages", path: reqcommon.PathMessages, body: `{"model":`, surface: "messages"},
		{name: "unknown path", path: "/v1/embeddings", body: `{}`, surface: "unknown"},
		{name: "missing path", surface: "unknown"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			recorder := tracetest.NewSpanRecorder()
			useTracerProvider(t, sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder)))
			reqs := []*extProcPb.ProcessingRequest{newRequestHeaders(map[string]string{":path": tt.path, "traceparent": upstreamTraceparent})}
			if tt.body != "" {
				reqs = append(reqs, &extProcPb.ProcessingRequest{Request: &extProcPb.ProcessingRequest_RequestBody{RequestBody: &extProcPb.HttpBody{
					Body: []byte(tt.body), EndOfStream: true,
				}}})
			}
			registry := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser(), anthropic.NewAnthropicParser()}, logr.Discard())
			srv := &scriptedProcessServer{ctx: context.Background(), reqs: reqs}
			_ = newTestStreamingServer(engine.Dependencies{Director: &agentIdentityDirector{}, ParserRegistry: registry}).Process(srv)

			var requestSpans []sdktrace.ReadOnlySpan
			for _, span := range recorder.Ended() {
				if span.Name() == "request" {
					requestSpans = append(requestSpans, span)
				}
			}
			require.Len(t, requestSpans, 1)
			attrs := attribute.NewSet(requestSpans[0].Attributes()...)
			surface, ok := attrs.Value(semconv.LLMDEPPAPISurfaceKey)
			require.True(t, ok, "API attribution must include requests without tools and parser failures")
			require.Equal(t, tt.surface, surface.AsString())
			require.Equal(t, upstreamTraceID, requestSpans[0].SpanContext().TraceID().String())
		})
	}
}

// Searching a request ID in the trace backend must find the request's trace, so
// the root request span carries it whether the client supplied one or EPP
// generated it. The span records the validated ID, the one a reply and an error
// body quote, so a client header the EPP refuses never reaches the backend.
func TestProcessAttributesRequestIDOnRequestSpan(t *testing.T) {
	for _, tt := range []struct {
		name      string
		headers   map[string]string
		wantExact string
	}{
		{
			name:      "client supplied",
			headers:   map[string]string{":path": reqcommon.PathChatCompletions, reqcommon.RequestIDHeaderKey: "req-from-client"},
			wantExact: "req-from-client",
		},
		{
			name:    "generated when absent",
			headers: map[string]string{":path": reqcommon.PathChatCompletions},
		},
		{
			name:    "generated when the client value is invalid",
			headers: map[string]string{":path": reqcommon.PathChatCompletions, reqcommon.RequestIDHeaderKey: "bad id <script>"},
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			recorder := tracetest.NewSpanRecorder()
			useTracerProvider(t, sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder)))

			srv := &scriptedProcessServer{
				ctx: context.Background(),
				reqs: []*extProcPb.ProcessingRequest{
					newRequestHeaders(tt.headers),
					{Request: &extProcPb.ProcessingRequest_RequestBody{RequestBody: &extProcPb.HttpBody{
						Body:        []byte(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`),
						EndOfStream: true,
					}}},
				},
			}
			registry := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard())
			_ = newTestStreamingServer(engine.Dependencies{Director: &agentIdentityDirector{}, ParserRegistry: registry}).Process(srv)

			var requestSpans []sdktrace.ReadOnlySpan
			for _, span := range recorder.Ended() {
				if span.Name() == "request" {
					requestSpans = append(requestSpans, span)
				}
			}
			require.Len(t, requestSpans, 1)

			attrs := attribute.NewSet(requestSpans[0].Attributes()...)
			got, ok := attrs.Value(semconv.GenAIRequestIDKey)
			require.True(t, ok, "root request span must carry gen_ai.request.id")
			if tt.wantExact != "" {
				require.Equal(t, tt.wantExact, got.AsString())
				return
			}
			require.NotEmpty(t, got.AsString(), "EPP must attribute the request ID it generated")
			require.NotEqual(t, tt.headers[reqcommon.RequestIDHeaderKey], got.AsString())
		})
	}
}

// agentIdentityDirector resolves the fairness identity inside HandleRequest, as
// the real Director does after the request span opened.
type agentIdentityDirector struct {
	mockDirector
	err error
}

func (d *agentIdentityDirector) HandleRequest(ctx context.Context, reqCtx *requestcontrol.RequestContext, _ *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	tracing.SetRequestAttribution(ctx, "agent-7", tracing.AttributionSourceAgentIdentity)
	return reqCtx, d.err
}

// conversationDirector builds a SchedulingRequest from the inbound headers so
// ResolveConversationID can run after HandleRequest, as the real director does.
type conversationDirector struct {
	mockDirector
	fairnessID     string
	fairnessSource string
}

func (d *conversationDirector) HandleRequest(ctx context.Context, reqCtx *requestcontrol.RequestContext, _ *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	headers := map[string]string{}
	if reqCtx.Request != nil {
		for k, v := range reqCtx.Request.Headers {
			headers[k] = v
		}
	}
	fairnessID := d.fairnessID
	source := d.fairnessSource
	if fairnessID == "" {
		fairnessID, _ = metadata.GetLowerCaseHeaderValue(headers, metadata.FlowFairnessIDKey)
		source = tracing.AttributionSourceHeader
	}
	if fairnessID != "" {
		if source == "" {
			source = tracing.AttributionSourceHeader
		}
		tracing.SetRequestAttribution(ctx, fairnessID, source)
	}
	reqCtx.SchedulingRequest = &fwksched.InferenceRequest{
		Headers:    headers,
		FairnessID: fairnessID,
	}
	return reqCtx, nil
}

// gen_ai.conversation.id is independent of fairness: a tenant fairness ID with
// an x-session-id header stamps the session on the request span only, and a
// fairness ID alone leaves the attribute unset.
func TestProcessAttributesConversationIDOnRequestSpan(t *testing.T) {
	for _, tt := range []struct {
		name           string
		headers        map[string]string
		fairnessID     string
		fairnessSource string
		wantExact      string
		wantAbsent     bool
	}{
		{
			name: "tenant fairness with x-session-id",
			headers: map[string]string{
				":path":                    reqcommon.PathChatCompletions,
				metadata.FlowFairnessIDKey: "tenant-a",
				"x-session-id":             "session-a",
			},
			fairnessID:     "tenant-a",
			fairnessSource: tracing.AttributionSourceTenantKey,
			wantExact:      "session-a",
		},
		{
			name: "fairness id alone",
			headers: map[string]string{
				":path":                    reqcommon.PathChatCompletions,
				metadata.FlowFairnessIDKey: "tenant-a",
			},
			fairnessID:     "tenant-a",
			fairnessSource: tracing.AttributionSourceHeader,
			wantAbsent:     true,
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			recorder := tracetest.NewSpanRecorder()
			useTracerProvider(t, sdktrace.NewTracerProvider(
				sdktrace.WithSpanProcessor(tracing.NewRequestAttributionProcessor()),
				sdktrace.WithSpanProcessor(recorder),
			))

			srv := &scriptedProcessServer{
				ctx: context.Background(),
				reqs: []*extProcPb.ProcessingRequest{
					newRequestHeaders(tt.headers),
					{Request: &extProcPb.ProcessingRequest_RequestBody{RequestBody: &extProcPb.HttpBody{
						Body:        []byte(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`),
						EndOfStream: true,
					}}},
				},
			}
			registry := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard())
			_ = newTestStreamingServer(engine.Dependencies{
				Director: &conversationDirector{
					fairnessID:     tt.fairnessID,
					fairnessSource: tt.fairnessSource,
				},
				ParserRegistry: registry,
			}).Process(srv)

			var requestSpans, otherWithConversation int
			for _, span := range recorder.Ended() {
				attrs := attribute.NewSet(span.Attributes()...)
				_, hasConversation := attrs.Value(semconv.GenAIConversationIDKey)
				if span.Name() == "request" {
					requestSpans++
					if tt.wantAbsent {
						require.False(t, hasConversation, "fairness alone must not set gen_ai.conversation.id")
						continue
					}
					got, ok := attrs.Value(semconv.GenAIConversationIDKey)
					require.True(t, ok, "request span must carry gen_ai.conversation.id")
					require.Equal(t, tt.wantExact, got.AsString())
					continue
				}
				if hasConversation {
					otherWithConversation++
				}
			}
			require.Equal(t, 1, requestSpans)
			require.Zero(t, otherWithConversation, "gen_ai.conversation.id must be on the request span only")
		})
	}
}

// The request span opens before the Director resolves the fairness identity, so
// Process must refresh it afterwards on both the success and error paths.
func TestProcessRefreshesRequestSpanAfterDirectorResolvesFairness(t *testing.T) {
	for name, directorErr := range map[string]error{
		"success": nil,
		"error":   errors.New("stop after attribution"),
	} {
		t.Run(name, func(t *testing.T) {
			recorder := tracetest.NewSpanRecorder()
			useTracerProvider(t, sdktrace.NewTracerProvider(
				sdktrace.WithSpanProcessor(tracing.NewRequestAttributionProcessor()),
				sdktrace.WithSpanProcessor(recorder),
			))

			srv := &scriptedProcessServer{
				ctx: context.Background(),
				reqs: []*extProcPb.ProcessingRequest{
					newRequestHeaders(map[string]string{":path": "/v1/completions"}),
					{Request: &extProcPb.ProcessingRequest_RequestBody{RequestBody: &extProcPb.HttpBody{
						Body:        []byte(`{"model":"m","prompt":"hi"}`),
						EndOfStream: true,
					}}},
				},
			}
			registry := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard())
			_ = newTestStreamingServer(engine.Dependencies{Director: &agentIdentityDirector{err: directorErr}, ParserRegistry: registry}).Process(srv)

			var requestSpans []sdktrace.ReadOnlySpan
			for _, span := range recorder.Ended() {
				if span.Name() == "request" {
					requestSpans = append(requestSpans, span)
				}
			}
			require.Len(t, requestSpans, 1)

			attrs := attribute.NewSet(requestSpans[0].Attributes()...)
			id, hasID := attrs.Value(semconv.LLMDEPPFairnessIDKey)
			source, hasSource := attrs.Value(semconv.LLMDEPPFairnessSourceKey)
			require.True(t, hasID && hasSource, "fairness attribution must be paired")
			require.Equal(t, "agent-7", id.AsString())
			require.Equal(t, tracing.AttributionSourceAgentIdentity, source.AsString())
		})
	}
}

// Baggage is client-controlled, so only allowlisted entries reach the request
// span, and they leave the attributes the EPP sets alone.
func TestProcessRecordsAllowlistedBaggageOnRequestSpan(t *testing.T) {
	longValue := strings.Repeat("v", engine.MaxBaggageAttributeValueLen+10)
	clientBaggage := "focus.workload.id=support_bot,focus.task.id=" + longValue + ",other.key=ignored"

	for _, tt := range []struct {
		name    string
		keys    []string
		baggage []string
		want    map[string]string
	}{
		{name: "empty allowlist", baggage: []string{clientBaggage}},
		{
			name:    "allowlisted keys",
			keys:    []string{"focus.workload.id", " focus.task.id ", "focus.outcome.id", ""},
			baggage: []string{clientBaggage},
			want: map[string]string{
				"focus.workload.id": "support_bot",
				"focus.task.id":     longValue[:engine.MaxBaggageAttributeValueLen],
			},
		},
		{
			name:    "multiple_baggage_headers",
			keys:    []string{"focus.workload.id", "focus.task.id"},
			baggage: []string{"focus.workload.id=support_bot", "focus.task.id=task_1,other.key=ignored"},
			want: map[string]string{
				"focus.workload.id": "support_bot",
				"focus.task.id":     "task_1",
			},
		},
		{
			name:    "duplicate_key_across_baggage_headers",
			keys:    []string{"focus.workload.id"},
			baggage: []string{"focus.workload.id=first", "focus.workload.id=second"},
			want: map[string]string{
				"focus.workload.id": "second",
			},
		},
		{
			// The cap falls inside the two-byte rune, which is dropped whole.
			name:    "value cut on a rune boundary",
			keys:    []string{"focus.workload.id"},
			baggage: []string{"focus.workload.id=" + strings.Repeat("v", engine.MaxBaggageAttributeValueLen-1) + "%C3%A9"},
			want:    map[string]string{"focus.workload.id": strings.Repeat("v", engine.MaxBaggageAttributeValueLen-1)},
		},
		{
			name:    "allowlisted EPP attribute names",
			keys:    []string{string(semconv.LLMDEPPFairnessIDKey), string(semconv.LLMDEPPAPISurfaceKey)},
			baggage: []string{string(semconv.LLMDEPPFairnessIDKey) + "=spoofed," + string(semconv.LLMDEPPAPISurfaceKey) + "=spoofed"},
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			recorder := tracetest.NewSpanRecorder()
			useTracerProvider(t, sdktrace.NewTracerProvider(
				sdktrace.WithSpanProcessor(tracing.NewRequestAttributionProcessor()),
				sdktrace.WithSpanProcessor(recorder),
			))
			tracing.InitTextMapPropagator()

			reqHeaders := make([]*configPb.HeaderValue, 0, 2+len(tt.baggage))
			reqHeaders = append(reqHeaders,
				&configPb.HeaderValue{Key: ":path", RawValue: []byte(reqcommon.PathCompletions)},
				&configPb.HeaderValue{Key: metadata.FlowFairnessIDKey, RawValue: []byte("tenant-a")},
			)
			for _, value := range tt.baggage {
				reqHeaders = append(reqHeaders, &configPb.HeaderValue{Key: "baggage", RawValue: []byte(value)})
			}

			server := newTestStreamingServer(engine.Dependencies{
				Config: engine.Config{TraceBaggageKeys: tt.keys},
			})
			srv := &scriptedProcessServer{ctx: context.Background(), reqs: []*extProcPb.ProcessingRequest{{
				Request: &extProcPb.ProcessingRequest_RequestHeaders{
					RequestHeaders: &extProcPb.HttpHeaders{
						Headers: &configPb.HeaderMap{Headers: reqHeaders},
					},
				},
			}}}
			require.NoError(t, server.Process(srv))

			var requestSpans []sdktrace.ReadOnlySpan
			for _, span := range recorder.Ended() {
				if span.Name() == "request" {
					requestSpans = append(requestSpans, span)
				}
			}
			require.Len(t, requestSpans, 1)

			attrs := attribute.NewSet(requestSpans[0].Attributes()...)
			for _, key := range []string{"focus.workload.id", "focus.task.id", "focus.outcome.id", "other.key"} {
				value, ok := attrs.Value(attribute.Key(key))
				want, wanted := tt.want[key]
				require.Equal(t, wanted, ok, "attribute %q", key)
				require.Equal(t, want, value.AsString(), "attribute %q", key)
			}

			id, _ := attrs.Value(semconv.LLMDEPPFairnessIDKey)
			source, _ := attrs.Value(semconv.LLMDEPPFairnessSourceKey)
			surface, _ := attrs.Value(semconv.LLMDEPPAPISurfaceKey)
			require.Equal(t, "tenant-a", id.AsString())
			require.Equal(t, tracing.AttributionSourceHeader, source.AsString())
			require.Equal(t, "completions", surface.AsString())
		})
	}
}

// Streams that share a client-supplied x-request-id must get distinct EPP request IDs.
func TestProcessAssignsUniqueEPPRequestID(t *testing.T) {
	useTracerProvider(t, noop.NewTracerProvider())

	headers := map[string]string{"x-request-id": "req-duplicate"}
	first := entryLine(t, runProcess(t, headers))
	second := entryLine(t, runProcess(t, headers))

	require.Contains(t, first, "req-duplicate")
	require.Contains(t, second, "req-duplicate")
	firstID, secondID := loggedValue(t, first, engine.LogKeyEPPRequestID), loggedValue(t, second, engine.LogKeyEPPRequestID)
	require.NotEmpty(t, firstID)
	require.NotEqual(t, firstID, secondID)
}

func loggedValue(t *testing.T, rec, key string) string {
	t.Helper()

	m := regexp.MustCompile(`"` + regexp.QuoteMeta(key) + `"="([^"]*)"`).FindStringSubmatch(rec)
	require.NotNil(t, m, "%q not found in %q", key, rec)
	return m[1]
}

func TestProcessToolCallingPassthroughWithNonRecordingSpan(t *testing.T) {
	for _, disabled := range []bool{false, true} {
		name := "unsampled"
		if disabled {
			name = "disabled"
		}
		t.Run(name, func(t *testing.T) {
			recorder := tracetest.NewSpanRecorder()
			provider := sdktrace.NewTracerProvider(sdktrace.WithSampler(sdktrace.NeverSample()), sdktrace.WithSpanProcessor(recorder))
			t.Cleanup(func() { require.NoError(t, provider.Shutdown(context.Background())) })
			if disabled {
				useTracerProvider(t, noop.NewTracerProvider())
			} else {
				useTracerProvider(t, provider)
			}
			eppmetrics.Register()
			t.Cleanup(eppmetrics.Reset)

			for _, api := range []struct {
				path     string
				response string
			}{
				{path: reqcommon.PathChatCompletions, response: `{"choices":[{"message":{"tool_calls":[{"id":"call_1"}]}}]}`},
				{path: reqcommon.PathMessages, response: `{"content":[{"type":"tool_use","id":"call_1","name":"sentinel_name","input":{}}]}`},
			} {
				for _, eventStream := range []bool{false, true} {
					mode := "JSON"
					if eventStream {
						mode = "SSE"
					}
					t.Run(api.path+"/"+mode, func(t *testing.T) {
						eppmetrics.Reset()
						requestBody := []byte(`{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"hello"}],"tools":[]}`)
						contentType, response := "application/json", api.response
						if eventStream {
							contentType, response = "text/event-stream", "data: "+api.response+"\n\n"
						}
						srv := &replayProcessServer{
							ctx: context.Background(),
							reqs: []*extProcPb.ProcessingRequest{
								newRequestHeaders(map[string]string{":path": api.path, "traceparent": upstreamTraceparent}),
								{Request: &extProcPb.ProcessingRequest_RequestBody{RequestBody: &extProcPb.HttpBody{Body: requestBody, EndOfStream: true}}},
								{Request: &extProcPb.ProcessingRequest_ResponseHeaders{ResponseHeaders: &extProcPb.HttpHeaders{Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{{Key: "content-type", RawValue: []byte(contentType)}}}}}},
							},
						}
						chunks := []string{response}
						if eventStream {
							chunks = []string{response[:3], response[3:]}
						}
						for i, chunk := range chunks {
							srv.reqs = append(srv.reqs, &extProcPb.ProcessingRequest{Request: &extProcPb.ProcessingRequest_ResponseBody{ResponseBody: &extProcPb.HttpBody{Body: []byte(chunk), EndOfStream: i == len(chunks)-1}}})
						}
						registry := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser(), anthropic.NewAnthropicParser()}, logr.Discard())
						server := newTestStreamingServer(engine.Dependencies{
							Config:         engine.Config{EnableToolCallingTelemetry: true},
							Director:       &mockDirector{},
							ParserRegistry: registry,
						})
						require.NoError(t, server.Process(srv))

						var forwardedRequest, forwardedResponse []byte
						for _, sent := range srv.sentResponses {
							if chunk := sent.GetRequestBody(); chunk != nil {
								forwardedRequest = append(forwardedRequest, chunk.GetResponse().GetBodyMutation().GetStreamedResponse().GetBody()...)
							}
							if chunk := sent.GetResponseBody(); chunk != nil {
								forwardedResponse = append(forwardedResponse, chunk.GetResponse().GetBodyMutation().GetStreamedResponse().GetBody()...)
							}
						}
						require.Equal(t, requestBody, forwardedRequest)
						require.Equal(t, response, string(forwardedResponse))
						require.Empty(t, recorder.Ended())

						families, err := ctrlmetrics.Registry.Gather()
						require.NoError(t, err)
						foundMetric := false
						for _, family := range families {
							if family.GetName() != "llm_d_epp_tool_calling_field_status_total" {
								continue
							}
							foundMetric = true
							require.Len(t, family.GetMetric(), 1)
							sample := family.GetMetric()[0]
							require.Len(t, sample.GetLabel(), 4)
							require.True(t, metricHasLabels(sample, map[string]string{
								toolcalling.MetricLabelComponent: toolcalling.ComponentEPP,
								toolcalling.MetricLabelDirection: toolcalling.DirectionRequest,
								toolcalling.MetricLabelField:     string(toolcalling.FieldTools),
								toolcalling.MetricLabelStatus:    string(toolcalling.FieldStatusPreserved),
							}))
							require.Equal(t, float64(1), sample.GetCounter().GetValue())
						}
						require.True(t, foundMetric, "request metrics must be recorded independently of tracing")
					})
				}
			}
		})
	}
}

func TestProcessExportsToolCallingTelemetryOverOTLP(t *testing.T) {
	exported := make(chan *coltracepb.ExportTraceServiceRequest, 16)
	collector := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/traces" {
			t.Errorf("unexpected export path %s", r.URL.Path)
		}
		payload, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("read exported traces: %v", err)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		request := new(coltracepb.ExportTraceServiceRequest)
		if err := proto.Unmarshal(payload, request); err != nil {
			t.Errorf("decode exported traces: %v", err)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		select {
		case exported <- request:
		default:
			t.Error("unexpected number of trace exports")
		}
		w.Header().Set("Content-Type", "application/x-protobuf")
	}))
	t.Cleanup(collector.Close)

	previousProvider, previousPropagator, previousHandler := otel.GetTracerProvider(), otel.GetTextMapPropagator(), otel.GetErrorHandler()
	t.Cleanup(func() {
		otel.SetTracerProvider(previousProvider)
		otel.SetTextMapPropagator(previousPropagator)
		otel.SetErrorHandler(previousHandler)
	})
	// Keep exporter configuration independent of the developer's collector settings.
	for _, entry := range os.Environ() {
		key, _, _ := strings.Cut(entry, "=")
		if strings.HasPrefix(key, "OTEL_") {
			t.Setenv(key, "")
		}
	}
	t.Setenv("OTEL_TRACES_EXPORTER", "otlp")
	t.Setenv("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", "http/protobuf")
	t.Setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", collector.URL+"/v1/traces")
	t.Setenv("OTEL_TRACES_SAMPLER", "always_on")
	shutdown, err := tracing.InitTracing(t.Context(), logr.Discard(), "tool-calling-test")
	require.NoError(t, err)
	flush := func() {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		require.NoError(t, shutdown(ctx))
	}
	t.Cleanup(flush)

	eppmetrics.Register()
	expectedBySpanID := make(map[string][]attribute.KeyValue)
	for _, api := range []struct {
		surface  reqcommon.APIType
		path     string
		tools    string
		choice   any
		fields   []toolcalling.Field
		response string
		event    string
	}{
		{
			surface: reqcommon.APITypeChatCompletions, path: "/v1/chat/completions",
			tools:  `[{"type":"function","function":{"name":"sentinel_name","parameters":{"type":"object","properties":{"sentinel_schema":{"type":"string"}}}}}]`,
			choice: "auto", fields: []toolcalling.Field{toolcalling.FieldTools, toolcalling.FieldToolChoice, toolcalling.FieldParallelToolCalls, toolcalling.FieldResponseFormat},
			response: `{"choices":[{"message":{"tool_calls":[{"function":{"name":"sentinel_name","arguments":"sentinel_arguments"}}]}}]}`,
			event:    `data: {"choices":[{"delta":{"tool_calls":[{"function":{"name":"sentinel_name","arguments":"sentinel_arguments"}}]}}]}` + "\n\n",
		},
		{
			surface: reqcommon.APITypeMessages, path: "/v1/messages",
			tools:  `[{"name":"sentinel_name","input_schema":{"type":"object","properties":{"sentinel_schema":{"type":"string"}}}}]`,
			choice: map[string]any{"type": "auto"}, fields: []toolcalling.Field{toolcalling.FieldTools, toolcalling.FieldToolChoice},
			response: `{"content":[{"type":"tool_use","name":"sentinel_name","input":{"secret":"sentinel_arguments"}}]}`,
			event:    `data: {"type":"content_block_start","content_block":{"type":"tool_use","name":"sentinel_name","input":{"secret":"sentinel_arguments"}}}` + "\n\n",
		},
	} {
		for _, mode := range []string{"JSON", "SSE", "non-tool", "SSE_value", "SSE_parameters", "SSE_mixed_case", "SSE_raw_precedence", "JSON_SSE_parameter"} {
			t.Run(api.surface.String()+"/"+mode, func(t *testing.T) {
				eppmetrics.Reset()
				body := map[string]any{"model": "m", "max_tokens": 16, "messages": []any{map[string]any{"role": "user", "content": "sentinel_prompt"}}}
				if mode != "non-tool" {
					body[string(toolcalling.FieldTools)] = json.RawMessage(api.tools)
					body[string(toolcalling.FieldToolChoice)] = api.choice
					if api.surface == reqcommon.APITypeChatCompletions {
						body[string(toolcalling.FieldParallelToolCalls)] = false
						body[string(toolcalling.FieldResponseFormat)] = map[string]any{"type": "json_object"}
					}
				}
				requestBody, err := json.Marshal(body)
				require.NoError(t, err)
				contentType, chunks := "application/json", []string{api.response}
				if strings.HasPrefix(mode, "SSE") {
					contentType = "text/event-stream"
					chunks = []string{api.event[:3], api.event[3:]}
				}
				header := &configPb.HeaderValue{Key: reqcommon.HeaderContentType, RawValue: []byte(contentType)}
				switch mode {
				case "SSE_parameters":
					header.RawValue = []byte("text/event-stream; charset=utf-8")
				case "SSE_mixed_case":
					header.RawValue = []byte("Text/Event-Stream")
				case "JSON_SSE_parameter":
					header.RawValue = []byte(`application/json; note="text/event-stream"`)
				case "SSE_value":
					header.Value, header.RawValue = contentType, nil
				case "SSE_raw_precedence":
					header.Value = "application/json"
				}
				srv := &replayProcessServer{
					ctx: context.Background(),
					reqs: []*extProcPb.ProcessingRequest{
						newRequestHeaders(map[string]string{":path": api.path, "traceparent": upstreamTraceparent, reqcommon.RequestIDHeaderKey: api.surface.String() + "-" + mode}),
						{Request: &extProcPb.ProcessingRequest_RequestBody{RequestBody: &extProcPb.HttpBody{Body: requestBody, EndOfStream: true}}},
						{Request: &extProcPb.ProcessingRequest_ResponseHeaders{ResponseHeaders: &extProcPb.HttpHeaders{Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{header}}}}},
					},
				}
				for i, chunk := range chunks {
					srv.reqs = append(srv.reqs, &extProcPb.ProcessingRequest{Request: &extProcPb.ProcessingRequest_ResponseBody{ResponseBody: &extProcPb.HttpBody{Body: []byte(chunk), EndOfStream: i == len(chunks)-1}}})
				}
				registry := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser(), anthropic.NewAnthropicParser()}, logr.Discard())
				server := newTestStreamingServer(engine.Dependencies{
					Config:         engine.Config{EnableToolCallingTelemetry: true},
					Director:       &mockDirector{},
					ParserRegistry: registry,
				})
				require.NoError(t, server.Process(srv))

				var forwardedRequest, forwardedResponse []byte
				outboundTraceparent := ""
				for _, response := range srv.sentResponses {
					if header := response.GetRequestHeaders(); header != nil {
						for _, option := range header.GetResponse().GetHeaderMutation().GetSetHeaders() {
							if option.GetHeader().GetKey() == "traceparent" {
								outboundTraceparent = string(option.GetHeader().GetRawValue())
							}
						}
					}
					if chunk := response.GetRequestBody(); chunk != nil {
						forwardedRequest = append(forwardedRequest, chunk.GetResponse().GetBodyMutation().GetStreamedResponse().GetBody()...)
					}
					if chunk := response.GetResponseBody(); chunk != nil {
						forwardedResponse = append(forwardedResponse, chunk.GetResponse().GetBodyMutation().GetStreamedResponse().GetBody()...)
					}
				}
				require.Equal(t, requestBody, forwardedRequest)
				require.Equal(t, strings.Join(chunks, ""), string(forwardedResponse))
				parts := strings.Split(outboundTraceparent, "-")
				require.Len(t, parts, 4)
				require.Equal(t, upstreamTraceID, parts[1])

				snapshot, err := toolcalling.CaptureRequestJSON(api.surface, requestBody)
				require.NoError(t, err)
				statuses, err := toolcalling.CompareRequests(snapshot, snapshot)
				require.NoError(t, err)
				attrs := snapshot.SpanAttributes(statuses)
				attrs = append(attrs, (toolcalling.ResponseSummary{ToolCallingRequested: mode != "non-tool", UpstreamToolCallPresent: true, ForwardedToolCallPresent: true}).SpanAttributes()...)
				expectedBySpanID[parts[2]] = attrs

				families, err := ctrlmetrics.Registry.Gather()
				require.NoError(t, err)
				foundMetric := false
				for _, family := range families {
					if family.GetName() != "llm_d_epp_tool_calling_field_status_total" {
						continue
					}
					foundMetric = true
					if mode == "non-tool" {
						require.Empty(t, family.GetMetric())
						continue
					}
					require.Len(t, family.GetMetric(), len(api.fields))
					for _, sample := range family.GetMetric() {
						labels := make(map[string]string)
						for _, label := range sample.GetLabel() {
							labels[label.GetName()] = label.GetValue()
						}
						require.Len(t, labels, 4)
						require.Equal(t, toolcalling.ComponentEPP, labels[toolcalling.MetricLabelComponent])
						require.Equal(t, toolcalling.DirectionRequest, labels[toolcalling.MetricLabelDirection])
						require.Equal(t, string(toolcalling.FieldStatusPreserved), labels[toolcalling.MetricLabelStatus])
						require.Contains(t, api.fields, toolcalling.Field(labels[toolcalling.MetricLabelField]))
						require.Equal(t, float64(1), sample.GetCounter().GetValue())
					}
				}
				require.Equal(t, mode != "non-tool", foundMetric, "only tool requests should emit field metrics")
			})
		}
	}
	flush()
	for len(exported) > 0 {
		request := <-exported
		require.NotContains(t, request.String(), "sentinel_")
		for _, resourceSpans := range request.GetResourceSpans() {
			for _, scopeSpans := range resourceSpans.GetScopeSpans() {
				for _, span := range scopeSpans.GetSpans() {
					id := hex.EncodeToString(span.GetSpanId())
					expected, exists := expectedBySpanID[id]
					require.True(t, exists, "unexpected exported span %s", span.GetName())
					delete(expectedBySpanID, id)
					require.Equal(t, upstreamTraceID, hex.EncodeToString(span.GetTraceId()))
					require.Equal(t, strings.Split(upstreamTraceparent, "-")[2], hex.EncodeToString(span.GetParentSpanId()))
					actual := make(map[string]*commonpb.AnyValue)
					for _, attr := range span.GetAttributes() {
						if strings.HasPrefix(attr.GetKey(), "llm_d.tool_calling.") {
							actual[attr.GetKey()] = attr.GetValue()
						}
					}
					require.Len(t, actual, len(expected))
					for _, want := range expected {
						require.Contains(t, actual, string(want.Key))
						value := new(commonpb.AnyValue)
						switch typed := want.Value.AsInterface().(type) {
						case string:
							value.Value = &commonpb.AnyValue_StringValue{StringValue: typed}
						case bool:
							value.Value = &commonpb.AnyValue_BoolValue{BoolValue: typed}
						default:
							t.Fatalf("unexpected attribute type for %s", want.Key)
						}
						require.True(t, proto.Equal(value, actual[string(want.Key)]), "attribute %s", want.Key)
					}
				}
			}
		}
	}
	require.Empty(t, expectedBySpanID, "every request span must reach the OTLP collector")
}

// useTracerProvider installs tp and the W3C propagator for the duration of the
// test, restoring the previous globals afterwards.
func useTracerProvider(t *testing.T, tp trace.TracerProvider) {
	t.Helper()

	prevTP, prevProp := otel.GetTracerProvider(), otel.GetTextMapPropagator()
	otel.SetTracerProvider(tp)
	otel.SetTextMapPropagator(propagation.TraceContext{})
	t.Cleanup(func() {
		otel.SetTracerProvider(prevTP)
		otel.SetTextMapPropagator(prevProp)
	})
}
