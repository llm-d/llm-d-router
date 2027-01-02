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
	"context"
	"io"
	"strings"
	"testing"

	configPb "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/go-logr/logr"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/types/known/structpb"
	"sigs.k8s.io/controller-runtime/pkg/log"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	"github.com/llm-d/llm-d-router/pkg/common/envoy"
	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/anthropic"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

// Chat completions stream as vLLM sends it with include_usage set, and as the
// client receives it once the usage-only frame is removed.
const (
	usageStreamContent = "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"}}]}\n\n" +
		"data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"
	usageStreamFrame = "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2,\"total_tokens\":7}}\n\n"
	usageStreamDone  = "data: [DONE]\n\n"
	usageStream      = usageStreamContent + usageStreamFrame + usageStreamDone
	usageStreamWant  = usageStreamContent + usageStreamDone
)

type mockDirector struct {
	stream bool
	// usageRequested marks the request as one whose stream usage the director requested.
	usageRequested bool
}

func (m *mockDirector) HandleResponseBody(ctx context.Context, reqCtx *requestcontrol.RequestContext, endOfStream bool) *requestcontrol.RequestContext {
	return reqCtx
}
func (m *mockDirector) HandleResponseHeader(ctx context.Context, reqCtx *requestcontrol.RequestContext) *requestcontrol.RequestContext {
	return reqCtx
}
func (m *mockDirector) GetRandomEndpoint() *fwkdl.EndpointMetadata {
	return &fwkdl.EndpointMetadata{}
}
func (m *mockDirector) HandleRequest(ctx context.Context, reqCtx *requestcontrol.RequestContext, inferenceRequestBody *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	if m.stream {
		reqCtx.SchedulingRequest = &fwksched.InferenceRequest{Body: &fwkrequest.InferenceRequestBody{Stream: true}}
	}
	reqCtx.StreamUsageRequested = m.usageRequested
	return reqCtx, nil
}

type terminatedProcessServer struct {
	replayProcessServer
	terminalErr     error
	failBodySend    int
	failTrailerSend bool
	bodySends       int
	evictCh         chan struct{}
	evictAfterBody  bool
}

func (srv *terminatedProcessServer) Send(resp *extProcPb.ProcessingResponse) error {
	if resp.GetResponseBody() != nil {
		srv.bodySends++
		if srv.bodySends == srv.failBodySend {
			return status.Error(codes.Unavailable, "body send failed")
		}
	}
	if resp.GetResponseTrailers() != nil && srv.failTrailerSend {
		return status.Error(codes.Unavailable, "trailer send failed")
	}
	err := srv.replayProcessServer.Send(resp)
	if srv.evictCh != nil && ((!srv.evictAfterBody && resp.GetResponseHeaders() != nil) || (srv.evictAfterBody && resp.GetResponseBody() != nil)) {
		close(srv.evictCh)
	}
	return err
}

func (srv *terminatedProcessServer) Recv() (*extProcPb.ProcessingRequest, error) {
	if len(srv.reqs) == 0 && srv.evictCh != nil {
		<-srv.Context().Done()
		return nil, srv.Context().Err()
	}
	if len(srv.reqs) == 0 && srv.terminalErr != nil {
		return nil, srv.terminalErr
	}
	return srv.replayProcessServer.Recv()
}

type responseEvictLookup struct{ ch chan struct{} }

func (lookup responseEvictLookup) BindCancel(_ string, cancel func()) {
	select {
	case <-lookup.ch:
		cancel()
		return
	default:
	}
	go func() {
		<-lookup.ch
		cancel()
	}()
}
func (responseEvictLookup) GetReason(string) errcommon.RequestDroppedReason { return "" }
func (responseEvictLookup) Deregister(string)                               {}

type evictedStream struct {
	replayProcessServer
	responseEvictLookup
	evict func()
}

func (s *evictedStream) BindCancel(_ string, cancel func()) { s.evict = cancel }

func (s *evictedStream) Send(resp *extProcPb.ProcessingResponse) error {
	if resp.GetResponseBody() != nil {
		s.evict()
	}
	return s.replayProcessServer.Send(resp)
}

func processEvictedStream(t *testing.T, end *extProcPb.ProcessingRequest) []*extProcPb.ProcessingResponse {
	t.Helper()
	srv := &evictedStream{}
	srv.ctx = t.Context()
	srv.reqs = append(outcomeRequest("/v1/completions", outcomeTestBody),
		responseHeadersMsg("text/event-stream", false, "trailer", "x-first", "trailer", "x-second"),
		responseBodyMsg([]byte(usageStreamContent), false), responseBodyMsg([]byte("discard"), false), end)
	server := newTestStreamingServer(engine.Dependencies{
		Director: &mockDirector{}, EvictionLookup: srv,
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
	})
	require.NoError(t, server.Process(srv))
	return srv.sentResponses
}

func TestProcessStreamingEvictionTrailer(t *testing.T) {
	msgs := processEvictedStream(t, responseTrailersMsg("0"))
	var announcement string
	var chunks int
	for _, msg := range msgs {
		require.Nil(t, msg.GetImmediateResponse())
		if msg.GetResponseBody() != nil {
			chunks++
		}
		for _, h := range msg.GetResponseHeaders().GetResponse().GetHeaderMutation().GetSetHeaders() {
			if h.GetHeader().GetKey() == "trailer" {
				announcement = envoy.GetHeaderValue(h.GetHeader())
			}
		}
	}
	require.Equal(t, 1, chunks)
	require.Equal(t, "x-first, x-second, "+errcommon.RequestDroppedReasonHeaderKey, announcement)
	trailers := msgs[len(msgs)-1].GetResponseTrailers().GetHeaderMutation().GetSetHeaders()
	require.Len(t, trailers, 1)
	require.Equal(t, errcommon.RequestDroppedReasonHeaderKey, trailers[0].GetHeader().GetKey())
	require.Equal(t, "evicted", envoy.GetHeaderValue(trailers[0].GetHeader()))
}

func TestProcessStreamingEvictionBodyEnd(t *testing.T) {
	msgs := processEvictedStream(t, responseBodyMsg([]byte("discard"), true))
	final := msgs[len(msgs)-1].GetResponseBody().GetResponse().GetBodyMutation().GetStreamedResponse()
	require.True(t, final.GetEndOfStream())
	require.Empty(t, final.GetBody())
}

func TestProcessRetainsToolCallingTelemetryOnResponseTermination(t *testing.T) {
	for _, api := range []struct{ path, json, sse string }{
		{reqcommon.PathChatCompletions, `{"choices":[{"message":{"tool_calls":[{"function":{"name":"sentinel_name","arguments":"sentinel_arguments"}}]}}]}`, `{"choices":[{"delta":{"tool_calls":[{"function":{"name":"sentinel_name","arguments":"sentinel_arguments"}}]}}]}`},
		{reqcommon.PathMessages, `{"content":[{"type":"tool_use","name":"sentinel_name","input":{"secret":"sentinel_arguments"}}]}`, `{"type":"content_block_start","content_block":{"type":"tool_use","name":"sentinel_name","input":{"secret":"sentinel_arguments"}}}`},
	} {
		toolEvent := "data: " + api.sse + "\n\n"
		toolJSON := api.json
		padding := `{"padding":"` + strings.Repeat("x", envoy.BodyByteLimit) + `",`
		largeJSON := padding + toolJSON[1:]
		largeEvent := "data: " + padding + api.sse[1:] + "\n\n"
		for _, tt := range []struct {
			name                 string
			eventStream          bool
			body                 string
			endOfStream          bool
			terminalErr          error
			wantPresent          bool
			wantErr              bool
			nonTool              bool
			skipResponse         bool
			unreadable           bool
			trailers             bool
			finalBody            string
			failBodySend         int
			failTrailerSend      bool
			wantForwardedMissing bool
			unsampled            bool
			telemetryDisabled    bool
			evicted              bool
			streamRequest        bool
		}{
			{name: "SSE EOF after tool call", eventStream: true, body: toolEvent, terminalErr: io.EOF, wantPresent: true},
			{name: "SSE cancelled after tool call", eventStream: true, body: toolEvent, terminalErr: status.Error(codes.Canceled, "cancelled"), wantPresent: true},
			{name: "SSE receive failure after tool call", eventStream: true, body: toolEvent, terminalErr: status.Error(codes.Unavailable, "upstream disconnected"), wantPresent: true, wantErr: true},
			{name: "SSE incomplete event", eventStream: true, body: `data: {"choices":[{"delta":{"tool_calls":[`, terminalErr: io.EOF},
			{name: "JSON incomplete response", body: `{"choices":[`, terminalErr: io.EOF},
			{name: "response headers only", terminalErr: io.EOF},
			{name: "completed SSE", eventStream: true, body: toolEvent, endOfStream: true, terminalErr: io.EOF, wantPresent: true},
			{name: "SSE missing final newline", eventStream: true, body: strings.TrimSuffix(toolEvent, "\n"), endOfStream: true, terminalErr: io.EOF, unreadable: true},
			{name: "SSE unterminated line at EOS", eventStream: true, body: strings.TrimSuffix(toolEvent, "\n\n"), endOfStream: true, terminalErr: io.EOF, unreadable: true},
			{name: "SSE completed through trailers", eventStream: true, body: toolEvent, trailers: true, terminalErr: io.EOF, wantPresent: true},
			{name: "SSE unfinished event through trailers", eventStream: true, body: strings.TrimSuffix(toolEvent, "\n"), trailers: true, terminalErr: io.EOF, unreadable: true},
			{name: "completed JSON", body: toolJSON, endOfStream: true, terminalErr: io.EOF, wantPresent: true},
			{name: "telemetry disabled", body: toolJSON, endOfStream: true, terminalErr: io.EOF, telemetryDisabled: true},
			{name: "malformed SSE at EOS", eventStream: true, body: "data: {invalid json}\n\n", endOfStream: true, terminalErr: io.EOF, unreadable: true},
			{name: "truncated JSON at EOS", body: `{"choices":[`, endOfStream: true, terminalErr: io.EOF, unreadable: true},
			{name: "non-tool request", body: `{"choices":[]}`, terminalErr: io.EOF, nonTool: true},
			{name: "request phase only", terminalErr: io.EOF, skipResponse: true},
			{name: "cancelled before tool call", terminalErr: status.Error(codes.Canceled, "cancelled")},
			{name: "receive failure before tool call", terminalErr: status.Error(codes.Unavailable, "disconnected"), wantErr: true},
			{name: "JSON first send failure", body: toolJSON, endOfStream: true, failBodySend: 1, wantPresent: true, wantForwardedMissing: true, wantErr: true},
			{name: "large JSON success", body: largeJSON, endOfStream: true, terminalErr: io.EOF, wantPresent: true},
			{name: "large JSON first send failure", body: largeJSON, endOfStream: true, failBodySend: 1, wantPresent: true, wantForwardedMissing: true, wantErr: true},
			{name: "large JSON final send failure", body: largeJSON, endOfStream: true, failBodySend: 2, wantPresent: true, wantForwardedMissing: true, wantErr: true},
			{name: "SSE first send failure", eventStream: true, body: toolEvent, endOfStream: true, failBodySend: 1, wantPresent: true, wantForwardedMissing: true, wantErr: true},
			{name: "SSE final EOS send failure", eventStream: true, body: toolEvent, finalBody: "data: [DONE]\n\n", endOfStream: true, failBodySend: 2, wantPresent: true, wantErr: true},
			{name: "SSE split event send failure", eventStream: true, body: strings.TrimSuffix(toolEvent, "\n"), finalBody: "\n", endOfStream: true, failBodySend: 2, wantPresent: true, wantForwardedMissing: true, wantErr: true},
			{name: "large SSE success", eventStream: true, body: largeEvent, endOfStream: true, terminalErr: io.EOF, wantPresent: true},
			{name: "large SSE final send failure", eventStream: true, body: largeEvent, endOfStream: true, failBodySend: 2, wantPresent: true, wantForwardedMissing: true, wantErr: true},
			{name: "SSE sent event before later fragment failure", eventStream: true, body: toolEvent + strings.Repeat(": ping\n", envoy.BodyByteLimit/7+1), endOfStream: true, failBodySend: 2, wantPresent: true, wantErr: true},
			{name: "JSON completed through trailers", body: toolJSON, trailers: true, terminalErr: io.EOF, wantPresent: true},
			{name: "JSON trailer send failure", body: toolJSON, trailers: true, failTrailerSend: true, wantPresent: true, wantErr: true},
			{name: "SSE trailer send failure", eventStream: true, body: toolEvent, trailers: true, failTrailerSend: true, wantPresent: true, wantErr: true},
			{name: "non-tool send failure", body: `{"choices":[]}`, endOfStream: true, failBodySend: 1, nonTool: true, wantErr: true},
			{name: "unsampled send failure", body: largeJSON, endOfStream: true, failBodySend: 2, unsampled: true, wantErr: true},
			{name: "evicted before tool call", eventStream: true, evicted: true},
			{name: "evicted after tool call", eventStream: true, body: toolEvent, evicted: true, wantPresent: true},
			{name: "JSON reply to streaming request", streamRequest: true, body: toolJSON, endOfStream: true, terminalErr: io.EOF, wantPresent: true},
			{name: "split JSON reply to streaming request", streamRequest: true, body: toolJSON[:len(toolJSON)/2], finalBody: toolJSON[len(toolJSON)/2:], endOfStream: true, terminalErr: io.EOF, wantPresent: true},
			{name: "split JSON reply to streaming request with trailers", streamRequest: true, body: toolJSON[:len(toolJSON)/2], finalBody: toolJSON[len(toolJSON)/2:], trailers: true, terminalErr: io.EOF, wantPresent: true},
			{name: "large JSON reply to streaming request", streamRequest: true, body: largeJSON, endOfStream: true, terminalErr: io.EOF, wantPresent: true},
			{name: "JSON send failure for streaming request", streamRequest: true, body: largeJSON, endOfStream: true, failBodySend: 2, wantPresent: true, wantForwardedMissing: true, wantErr: true},
		} {
			t.Run(api.path+"/"+tt.name, func(t *testing.T) {
				recorder := tracetest.NewSpanRecorder()
				sampler := sdktrace.AlwaysSample()
				if tt.unsampled {
					sampler = sdktrace.NeverSample()
				}
				provider := sdktrace.NewTracerProvider(sdktrace.WithSampler(sampler), sdktrace.WithSpanProcessor(recorder))
				useTracerProvider(t, provider)
				t.Cleanup(func() { require.NoError(t, provider.Shutdown(context.Background())) })

				contentType := "application/json"
				if tt.eventStream {
					contentType = "text/event-stream"
				}
				requestBody := `{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"hello"}]}`
				if !tt.nonTool {
					requestBody = `{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"hello"}],"tools":[]}`
				}
				ctx, cancel := context.WithCancel(context.Background())
				t.Cleanup(cancel)
				srv := &terminatedProcessServer{
					replayProcessServer: replayProcessServer{
						ctx: ctx,
						reqs: []*extProcPb.ProcessingRequest{
							newRequestHeaders(map[string]string{":path": api.path}),
							{Request: &extProcPb.ProcessingRequest_RequestBody{
								RequestBody: &extProcPb.HttpBody{Body: []byte(requestBody), EndOfStream: true},
							}},
						},
					},
					terminalErr:     tt.terminalErr,
					failBodySend:    tt.failBodySend,
					failTrailerSend: tt.failTrailerSend,
				}
				if tt.evicted {
					srv.evictCh, srv.evictAfterBody = make(chan struct{}), tt.body != ""
				}
				if !tt.skipResponse {
					srv.reqs = append(srv.reqs, &extProcPb.ProcessingRequest{Request: &extProcPb.ProcessingRequest_ResponseHeaders{
						ResponseHeaders: &extProcPb.HttpHeaders{Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
							{Key: "content-type", RawValue: []byte(contentType)},
						}}},
					}})
				}
				if tt.body != "" {
					srv.reqs = append(srv.reqs, &extProcPb.ProcessingRequest{Request: &extProcPb.ProcessingRequest_ResponseBody{
						ResponseBody: &extProcPb.HttpBody{Body: []byte(tt.body), EndOfStream: tt.endOfStream && tt.finalBody == ""},
					}})
				}
				if tt.finalBody != "" {
					srv.reqs = append(srv.reqs, &extProcPb.ProcessingRequest{Request: &extProcPb.ProcessingRequest_ResponseBody{
						ResponseBody: &extProcPb.HttpBody{Body: []byte(tt.finalBody), EndOfStream: tt.endOfStream},
					}})
				}
				if tt.trailers {
					srv.reqs = append(srv.reqs, &extProcPb.ProcessingRequest{Request: &extProcPb.ProcessingRequest_ResponseTrailers{
						ResponseTrailers: &extProcPb.HttpTrailers{Trailers: &configPb.HeaderMap{}},
					}})
				}
				registry := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser(), anthropic.NewAnthropicParser()}, logr.Discard())
				var evictionLookup engine.EvictionLookup
				if tt.evicted {
					evictionLookup = responseEvictLookup{srv.evictCh}
				}
				server := newTestStreamingServer(engine.Dependencies{
					Config:         engine.Config{EnableToolCallingTelemetry: !tt.telemetryDisabled},
					Director:       &mockDirector{stream: tt.streamRequest},
					ParserRegistry: registry,
					EvictionLookup: evictionLookup,
				})
				err := server.Process(srv)
				if tt.wantErr {
					require.Error(t, err)
				} else {
					require.NoError(t, err)
				}
				if tt.evicted {
					require.NotNil(t, srv.sentResponses[len(srv.sentResponses)-1].GetImmediateResponse())
				}
				if tt.failBodySend > 0 {
					require.Equal(t, tt.failBodySend, srv.bodySends)
				}
				var forwarded []byte
				for _, sent := range srv.sentResponses {
					if sent.GetResponseBody() != nil {
						forwarded = append(forwarded, sent.GetResponseBody().GetResponse().GetBodyMutation().GetStreamedResponse().GetBody()...)
					}
				}
				wantBody := tt.body + tt.finalBody
				if tt.failBodySend > 0 {
					wantBody = tt.body[:min(len(tt.body), (tt.failBodySend-1)*envoy.BodyByteLimit)]
				} else if !tt.eventStream && !tt.endOfStream && !tt.trailers {
					wantBody = ""
				}
				require.Equal(t, wantBody, string(forwarded))

				ended := recorder.Ended()
				if tt.unsampled {
					require.Empty(t, ended)
					return
				}
				require.Len(t, ended, 1)
				attributes := make(map[string]bool)
				for _, attr := range ended[0].Attributes() {
					attributes[string(attr.Key)] = attr.Value.AsBool()
					require.NotContains(t, attr.Value.String(), "sentinel_")
				}
				for key, want := range map[string]bool{
					string(semconv.LLMDToolCallingResponseUpstreamPresentKey):              tt.wantPresent,
					string(semconv.LLMDToolCallingResponseForwardedPresentKey):             tt.wantPresent && !tt.wantForwardedMissing,
					string(semconv.LLMDToolCallingResponseUpstreamDetectionIncompleteKey):  (!tt.endOfStream && !tt.trailers) || tt.unreadable,
					string(semconv.LLMDToolCallingResponseForwardedDetectionIncompleteKey): (!tt.endOfStream && !tt.trailers) || tt.unreadable || tt.failBodySend > 0 || tt.failTrailerSend,
				} {
					if tt.nonTool || tt.skipResponse || tt.telemetryDisabled {
						require.NotContains(t, attributes, key)
						continue
					}
					require.Contains(t, attributes, key)
					require.Equal(t, want, attributes[key], key)
				}
			})
		}
	}
}

// histogramSampleCount reports how many observations a histogram holds,
// and zero when the series was never created.
func histogramSampleCount(t *testing.T, name string) uint64 {
	t.Helper()

	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	for _, family := range families {
		if family.GetName() != name {
			continue
		}
		for _, metric := range family.GetMetric() {
			return metric.GetHistogram().GetSampleCount()
		}
	}
	return 0
}

func metricHasLabels(metric *dto.Metric, labels map[string]string) bool {
	got := make(map[string]string, len(metric.GetLabel()))
	for _, label := range metric.GetLabel() {
		got[label.GetName()] = label.GetValue()
	}
	for key, want := range labels {
		if got[key] != want {
			return false
		}
	}
	return true
}

type modelRewritingDirector struct {
	mockDirector
	incomingModel string
	targetModel   string
}

func (d *modelRewritingDirector) HandleRequest(ctx context.Context, reqCtx *requestcontrol.RequestContext, body *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	reqCtx.IncomingModelName = d.incomingModel
	reqCtx.TargetModelName = d.targetModel
	return d.mockDirector.HandleRequest(ctx, reqCtx, body)
}

func TestProcessRewritesModelNameAcrossChunks(t *testing.T) {
	for _, tc := range []struct {
		name          string
		targetModel   string
		incomingModel string
	}{
		{name: "equal_length", targetModel: "vllm-backend-01", incomingModel: "public-model-01"},
		{name: "shorter", targetModel: "meta-llama/Llama-3.1-8B-Instruct", incomingModel: "llama-8b"},
		{name: "longer", targetModel: "llama-8b", incomingModel: "meta-llama/Llama-3.1-8B-Instruct"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			chunks := []string{
				`data: {"id":"1","model":"` + tc.targetModel + `","choices":[{"delta":{"content":"hello"}}]}` + "\n\n",
				`data: {"id":"1","model":"` + tc.targetModel + `","choices":[{"delta":{"content":" world"}}]}` + "\n\n",
				"data: [DONE]\n\n",
			}
			want := `data: {"id":"1","model":"` + tc.incomingModel + `","choices":[{"delta":{"content":"hello"}}]}` + "\n\n" +
				`data: {"id":"1","model":"` + tc.incomingModel + `","choices":[{"delta":{"content":" world"}}]}` + "\n\n" +
				"data: [DONE]\n\n"

			srv := &replayProcessServer{
				ctx: context.Background(),
				reqs: []*extProcPb.ProcessingRequest{
					newRequestHeaders(map[string]string{":path": reqcommon.PathChatCompletions}),
					{Request: &extProcPb.ProcessingRequest_RequestBody{RequestBody: &extProcPb.HttpBody{
						Body:        []byte(`{"model":"` + tc.incomingModel + `","stream":true,"messages":[{"role":"user","content":"hi"}]}`),
						EndOfStream: true,
					}}},
					{Request: &extProcPb.ProcessingRequest_ResponseHeaders{ResponseHeaders: &extProcPb.HttpHeaders{
						Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
							{Key: reqcommon.HeaderContentType, RawValue: []byte(reqcommon.MediaTypeEventStream)},
						}},
					}}},
				},
			}
			for i, chunk := range chunks {
				srv.reqs = append(srv.reqs, &extProcPb.ProcessingRequest{Request: &extProcPb.ProcessingRequest_ResponseBody{
					ResponseBody: &extProcPb.HttpBody{Body: []byte(chunk), EndOfStream: i == len(chunks)-1},
				}})
			}
			director := &modelRewritingDirector{
				mockDirector:  mockDirector{stream: true},
				incomingModel: tc.incomingModel,
				targetModel:   tc.targetModel,
			}
			registry := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard())
			require.NoError(t, newTestStreamingServer(engine.Dependencies{Director: director, ParserRegistry: registry}).Process(srv))

			var forwarded []byte
			for _, sent := range srv.sentResponses {
				if body := sent.GetResponseBody(); body != nil {
					forwarded = append(forwarded, body.GetResponse().GetBodyMutation().GetStreamedResponse().GetBody()...)
				}
			}
			require.Equal(t, want, string(forwarded))
		})
	}
}

// TestGenerateResponseBodyResponses_DynamicMetadata verifies that DynamicMetadata is attached
// to the last ProcessingResponse chunk and not to earlier chunks.
func TestGenerateResponseBodyResponses_DynamicMetadata(t *testing.T) {
	meta := &structpb.Struct{
		Fields: map[string]*structpb.Value{
			"envoy.lb": structpb.NewStructValue(&structpb.Struct{
				Fields: map[string]*structpb.Value{
					"x-gateway-inference-request-cost": structpb.NewNumberValue(42),
				},
			}),
		},
	}

	tests := []struct {
		name            string
		body            []byte
		dynamicMetadata *structpb.Struct
		wantMetaOnLast  bool
	}{
		{
			name:            "metadata_attached_to_last_chunk",
			body:            []byte(`{"result":"ok"}`),
			dynamicMetadata: meta,
			wantMetaOnLast:  true,
		},
		{
			name:            "no_metadata_when_nil",
			body:            []byte(`{"result":"ok"}`),
			dynamicMetadata: nil,
			wantMetaOnLast:  false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			responses := generateResponseBodyResponses(tc.body, true, tc.dynamicMetadata)
			require.NotEmpty(t, responses, "expected at least one response")

			last := responses[len(responses)-1]
			if tc.wantMetaOnLast {
				require.NotNil(t, last.DynamicMetadata, "expected DynamicMetadata on last chunk")
				envoyLb, ok := last.DynamicMetadata.Fields["envoy.lb"]
				require.True(t, ok, "expected envoy.lb namespace in DynamicMetadata")
				cost, ok := envoyLb.GetStructValue().Fields["x-gateway-inference-request-cost"]
				require.True(t, ok)
				assert.Equal(t, float64(42), cost.GetNumberValue())
			} else {
				assert.Nil(t, last.DynamicMetadata, "expected no DynamicMetadata when none provided")
			}

			for i, r := range responses[:len(responses)-1] {
				assert.Nil(t, r.DynamicMetadata, "chunk %d should not have DynamicMetadata", i)
			}
		})
	}
}

type responseHeaderMutatingDirector struct {
	mockDirector
	mutate func(headers map[string]string)
}

func (d *responseHeaderMutatingDirector) HandleResponseHeader(_ context.Context, reqCtx *requestcontrol.RequestContext) *requestcontrol.RequestContext {
	if d.mutate != nil {
		d.mutate(reqCtx.Response.Headers)
	}
	return reqCtx
}

func TestProcessResponseHeaders_EmitsOnlyChangedStripsFailedStageAndKeepsDuplicates(t *testing.T) {
	t.Parallel()

	t.Run("emits_only_changed_and_strips_failed_stage", func(t *testing.T) {
		t.Parallel()
		director := &responseHeaderMutatingDirector{
			mutate: func(headers map[string]string) {
				headers["x-rewritten"] = "new"
				headers["x-llm-d-peer-topology"] = "host=node12"
			},
		}
		server := newTestStreamingServer(engine.Dependencies{Director: director})
		srv := &replayProcessServer{
			ctx: log.IntoContext(t.Context(), logr.Discard()),
			reqs: []*extProcPb.ProcessingRequest{{
				Request: &extProcPb.ProcessingRequest_ResponseHeaders{
					ResponseHeaders: &extProcPb.HttpHeaders{
						Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
							{Key: ":status", RawValue: []byte("200")},
							{Key: "content-type", RawValue: []byte("application/json")},
							{Key: "x-backend-server", RawValue: []byte("vllm")},
							{Key: "x-rewritten", RawValue: []byte("old")},
							{Key: routing.FailedStageHeader, RawValue: []byte(routing.StagePrefill)},
						}},
					},
				},
			}},
		}
		require.NoError(t, server.Process(srv))
		require.Len(t, srv.sentResponses, 1)
		mutation := srv.sentResponses[0].GetResponseHeaders().GetResponse().GetHeaderMutation()
		gotSet := make(map[string]string, len(mutation.GetSetHeaders()))
		for _, h := range mutation.GetSetHeaders() {
			gotSet[h.GetHeader().GetKey()] = string(h.GetHeader().GetRawValue())
		}
		assert.Equal(t, map[string]string{
			"x-went-into-resp-headers": "true",
			"x-rewritten":              "new",
			"x-llm-d-peer-topology":    "host=node12",
		}, gotSet)
		assert.Equal(t, []string{routing.FailedStageHeader}, mutation.GetRemoveHeaders())
	})

	t.Run("duplicate_inbound_response_header_emitted_only_when_changed", func(t *testing.T) {
		t.Parallel()
		server := newTestStreamingServer(engine.Dependencies{Director: &responseHeaderMutatingDirector{
			mutate: func(headers map[string]string) { headers["x-dup-rewritten"] = "new" },
		}})
		srv := &replayProcessServer{
			ctx: log.IntoContext(t.Context(), logr.Discard()),
			reqs: []*extProcPb.ProcessingRequest{{
				Request: &extProcPb.ProcessingRequest_ResponseHeaders{
					ResponseHeaders: &extProcPb.HttpHeaders{
						Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
							{Key: ":status", RawValue: []byte("200")},
							{Key: "x-dup", RawValue: []byte("first")},
							{Key: "x-dup", RawValue: []byte("second")},
							{Key: "x-dup-rewritten", RawValue: []byte("first")},
							{Key: "x-dup-rewritten", RawValue: []byte("second")},
							{Key: "x-unique", RawValue: []byte("stay")},
						}},
					},
				},
			}},
		}
		require.NoError(t, server.Process(srv))
		require.Len(t, srv.sentResponses, 1)
		mutation := srv.sentResponses[0].GetResponseHeaders().GetResponse().GetHeaderMutation()
		gotSet := make(map[string]string, len(mutation.GetSetHeaders()))
		for _, h := range mutation.GetSetHeaders() {
			gotSet[h.GetHeader().GetKey()] = string(h.GetHeader().GetRawValue())
		}
		assert.NotContains(t, gotSet, "x-dup")
		assert.Equal(t, "new", gotSet["x-dup-rewritten"])
		assert.NotContains(t, gotSet, "x-unique")
	})

	t.Run("repopulating_clears_previous_headers_and_first_grpc_status_wins", func(t *testing.T) {
		t.Parallel()
		var in inboundResponse
		first := &extProcPb.ProcessingRequest_ResponseHeaders{
			ResponseHeaders: &extProcPb.HttpHeaders{
				Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
					{Key: ":status", RawValue: []byte("100")},
					{Key: "x-first-only", RawValue: []byte("stale")},
				}},
			},
		}
		in.populate(first, logr.Discard())
		assert.Equal(t, "stale", in.headers["x-first-only"])

		in.populated = false
		second := &extProcPb.ProcessingRequest_ResponseHeaders{
			ResponseHeaders: &extProcPb.HttpHeaders{
				Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
					{Key: ":status", RawValue: []byte("200")},
					{Key: "grpc-status", RawValue: []byte("")},
					{Key: "grpc-status", RawValue: []byte("13")},
				}},
			},
		}
		meta := in.populate(second, logr.Discard())
		assert.NotContains(t, in.headers, "x-first-only")
		assert.True(t, meta.hasGRPCStatus)
		assert.Empty(t, meta.grpcStatus)
	})
}

func TestActionToResponseHeaderResponse_ConstantAllocsForUnchangedHeaders(t *testing.T) {
	ctx := log.IntoContext(t.Context(), logr.Discard())
	measure := func(count int) float64 {
		server := newTestStreamingServer(engine.Dependencies{Director: &mockDirector{}})
		var respIn inboundResponse
		meta := respIn.populate(buildBenchEnvoyResponseHeaders(count), logr.Discard())
		sess := server.newSession(ctx)
		action := sess.OnResponseHeaders(ctx, engine.ResponseHeadersInput{
			Headers:       respIn.headers,
			Duplicates:    respIn.duplicates,
			GRPCStatus:    meta.grpcStatus,
			HasGRPCStatus: meta.hasGRPCStatus,
		})
		sess.Close(ctx)
		return testing.AllocsPerRun(50, func() {
			_ = actionToResponseHeaderResponse(action)
		})
	}

	allocs15 := measure(15)
	allocs40 := measure(40)
	assert.Equal(t, allocs15, allocs40,
		"unchanged upstream headers must not scale actionToResponseHeaderResponse allocations (15 headers: %.1f, 40 headers: %.1f)",
		allocs15, allocs40)
}
