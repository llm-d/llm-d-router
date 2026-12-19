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
	"encoding/binary"
	"fmt"
	"io"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	configPb "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/go-logr/logr"
	"github.com/google/go-cmp/cmp"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel/attribute"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace"
	"go.opentelemetry.io/otel/trace/noop"
	uberzap "go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/types/known/structpb"
	"sigs.k8s.io/controller-runtime/pkg/log"
	crzap "sigs.k8s.io/controller-runtime/pkg/log/zap"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	"github.com/llm-d/llm-d-router/pkg/common/envoy"
	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/common/observability/toolcalling"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/anthropic"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/sglanggrpc"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/sglanghttp"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllminference"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

const (
	body = `
	{
		"id": "cmpl-573498d260f2423f9e42817bbba3743a",
		"object": "text_completion",
		"created": 1732563765,
		"model": "Qwen/Qwen3-32B",
		"choices": [
			{
				"index": 0,
				"text": " Chronicle\nThe San Francisco Chronicle has a new book review section, and it's a good one. The reviews are short, but they're well-written and well-informed. The Chronicle's book review section is a good place to start if you're looking for a good book review.\nThe Chronicle's book review section is a good place to start if you're looking for a good book review. The Chronicle's book review section",
				"logprobs": null,
				"finish_reason": "length",
				"stop_reason": null,
				"prompt_logprobs": null
			}
		],
		"usage": {
			"prompt_tokens": 11,
			"total_tokens": 111,
			"completion_tokens": 100
		}
	}
	`

	bodyWithoutUsage = `
	{
		"id": "cmpl-573498d260f2423f9e42817bbba3743a",
		"object": "text_completion",
		"created": 1732563765,
		"model": "Qwen/Qwen3-32B",
		"choices": [
			{
				"index": 0,
				"text": " Chronicle\nThe San Francisco Chronicle has a new book review section, and it's a good one. The reviews are short, but they're well-written and well-informed. The Chronicle's book review section is a good place to start if you're looking for a good book review.\nThe Chronicle's book review section is a good place to start if you're looking for a good book review. The Chronicle's book review section",
				"logprobs": null,
				"finish_reason": "length",
				"stop_reason": null,
				"prompt_logprobs": null
			}
		]
	}
	`

	bodyInvalidJSON = `
	{
		"id": "cmpl-573498d260f2423f9e42817bbba3743a",
		"object": "text_completion",
		"created": 1732563765,
		"model": "Qwen/Qwen3-32B",
		"choices": [
			{
				"invalid json"
			}
		]
	}
	`

	//#nosec G101 -- JSON response body fixture, not a credential
	bodyWithCachedTokens = `
	{
		"id": "cmpl-573498d260f2423f9e42817bbba3743a",
		"object": "text_completion",
		"created": 1732563765,
		"model": "Qwen/Qwen3-32B",
		"choices": [
			{
				"index": 0,
				"text": " Chronicle\nThe San Francisco Chronicle has a new book review section, and it's a good one. The reviews are short, but they're well-written and well-informed. The Chronicle's book review section is a good place to start if you're looking for a good book review.\nThe Chronicle's book review section is a good place to start if you're looking for a good book review. The Chronicle's book review section",
				"logprobs": null,
				"finish_reason": "length",
				"stop_reason": null,
				"prompt_logprobs": null
			}
		],
		"usage": {
			"prompt_tokens": 11,
			"total_tokens": 111,
			"completion_tokens": 100,
			"prompt_tokens_details": {
				"cached_tokens": 10
			}
		}
	}
	`

	streamingBodyWithoutUsage = `data: {"id":"cmpl-41764c93-f9d2-4f31-be08-3ba04fa25394","object":"text_completion","created":1740002445,"model":"food-review-0","choices":[],"usage":null}
	`

	streamingBodyWithUsage = `data: {"id":"cmpl-41764c93-f9d2-4f31-be08-3ba04fa25394","object":"text_completion","created":1740002445,"model":"food-review-0","choices":[],"usage":{"prompt_tokens":7,"total_tokens":17,"completion_tokens":10}}
data: [DONE]
	`
	//#nosec G101 -- JSON response body fixture, not a credential
	streamingBodyWithUsageAndCachedTokens = `data: {"id":"cmpl-41764c93-f9d2-4f31-be08-3ba04fa25394","object":"text_completion","created":1740002445,"model":"food-review-0","choices":[],"usage":{"prompt_tokens":7,"total_tokens":17,"completion_tokens":10,"prompt_tokens_details":{"cached_tokens":5}}}
data: [DONE]
	`
)

type mockDirector struct {
	stream bool
	// usageRequested marks the request as one whose stream usage the director requested.
	usageRequested bool
}

func (m *mockDirector) HandleResponseBody(ctx context.Context, reqCtx *RequestContext, endOfStream bool) *RequestContext {
	return reqCtx
}
func (m *mockDirector) HandleResponseHeader(ctx context.Context, reqCtx *RequestContext) *RequestContext {
	return reqCtx
}
func (m *mockDirector) GetRandomEndpoint() *fwkdl.EndpointMetadata {
	return &fwkdl.EndpointMetadata{}
}
func (m *mockDirector) HandleRequest(ctx context.Context, reqCtx *RequestContext, inferenceRequestBody *fwkrequest.InferenceRequestBody) (*RequestContext, error) {
	if m.stream {
		reqCtx.SchedulingRequest = &fwksched.InferenceRequest{Body: &fwkrequest.InferenceRequestBody{Stream: true}}
	}
	reqCtx.StreamUsageRequested = m.usageRequested
	return reqCtx, nil
}

func TestHandleResponseBody(t *testing.T) {
	ctx := logutil.NewTestLoggerIntoContext(context.Background())

	tests := []struct {
		name   string
		body   []byte
		reqCtx *RequestContext
		want   fwkrequest.Usage
	}{
		{
			name: "success",
			body: []byte(body),
			want: fwkrequest.Usage{
				PromptTokens:     11,
				TotalTokens:      111,
				CompletionTokens: 100,
			},
		},
		{
			name: "success with cached tokens",
			body: []byte(bodyWithCachedTokens),
			want: fwkrequest.Usage{
				PromptTokens:     11,
				TotalTokens:      111,
				CompletionTokens: 100,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{
					CachedTokens: 10,
				},
			},
		},
		{
			name: "success body without usage, the HandleResponseBody should still return non-nil error",
			body: []byte(bodyWithoutUsage),
			want: fwkrequest.Usage{}, // Since the usage is not set in the responseBody, this usage should be empty.
		},
		{
			name: "success invalid joson body, the HandleResponseBody should still return non-nil error",
			body: []byte(bodyInvalidJSON),
			want: fwkrequest.Usage{}, // Since the response is invalid json, the usage cannot be extrcated.
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			server := &StreamingServer{
				parserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
			}
			server.director = &mockDirector{}
			reqCtx := test.reqCtx
			if reqCtx == nil {
				reqCtx = &RequestContext{
					Response:          &Response{},
					SchedulingRequest: &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
				}
			}
			server.HandleResponseBody(ctx, reqCtx, test.body, true)
			if diff := cmp.Diff(test.want, reqCtx.Usage); diff != "" {
				t.Errorf("HandleResponseBody returned unexpected response, diff(-want, +got): %v", diff)
			}
		})
	}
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

func (lookup responseEvictLookup) Get(string) chan struct{}                 { return lookup.ch }
func (responseEvictLookup) GetReason(string) errcommon.RequestDroppedReason { return "" }
func (responseEvictLookup) Deregister(string)                               {}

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
				server := NewStreamingServer(nil, &mockDirector{stream: tt.streamRequest}, registry, 0)
				server.SetToolCallingTelemetryEnabled(!tt.telemetryDisabled)
				if tt.evicted {
					server.SetEvictChannelLookup(responseEvictLookup{srv.evictCh})
				}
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

func TestToolCallingResponseSkipsNonRecordingSpan(t *testing.T) {
	provider := sdktrace.NewTracerProvider(sdktrace.WithSampler(sdktrace.NeverSample()))
	t.Cleanup(func() { require.NoError(t, provider.Shutdown(context.Background())) })
	_, unsampled := provider.Tracer("test").Start(context.Background(), "request")
	t.Cleanup(func() { unsampled.End() })
	_, disabled := noop.NewTracerProvider().Tracer("test").Start(context.Background(), "request")
	t.Cleanup(func() { disabled.End() })

	for _, tt := range []struct {
		name string
		span trace.Span
	}{
		{name: "nil"},
		{name: "disabled", span: disabled},
		{name: "unsampled", span: unsampled},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if tt.span != nil {
				require.False(t, tt.span.IsRecording())
			}
			for _, eventStream := range []bool{false, true} {
				name := "JSON"
				if eventStream {
					name = "SSE"
				}
				t.Run(name, func(t *testing.T) {
					reqCtx := &RequestContext{
						toolCallingSurface:             reqcommon.APITypeChatCompletions,
						toolCallingRequest:             true,
						toolCallingResponseEventStream: eventStream,
					}
					payload := []byte(`{"choices":[{"message":{"tool_calls":[{"id":"call_1"}]}}]}`)
					if eventStream {
						payload = []byte("data: " + string(payload) + "\n\n")
						reqCtx.observeToolCallingResponse(payload[:3], false, false, tt.span)
						reqCtx.observeToolCallingResponse(payload[:3], false, true, tt.span)
						assert.Nil(t, reqCtx.toolCallingUpstreamDetector)
						assert.Nil(t, reqCtx.toolCallingForwardedDetector)
						payload = payload[3:]
					}
					reqCtx.observeToolCallingResponse(payload, true, false, tt.span)
					reqCtx.observeToolCallingResponse(payload, true, true, tt.span)
					assert.Nil(t, reqCtx.toolCallingUpstreamDetector)
					assert.Nil(t, reqCtx.toolCallingForwardedDetector)
					assert.False(t, reqCtx.toolCallingUpstreamPresent)
					assert.False(t, reqCtx.toolCallingForwardedPresent)
					assert.False(t, reqCtx.toolCallingResponseRecorded)
				})
			}
			t.Run("interrupted", func(t *testing.T) {
				reqCtx := &RequestContext{toolCallingRequest: true}
				reqCtx.recordToolCallingResponse(tt.span)
				assert.False(t, reqCtx.toolCallingResponseRecorded)
			})
		})
	}
}

func TestObserveToolCallingResponseRecordsUpstreamAndForwardedPresence(t *testing.T) {
	recorder := tracetest.NewSpanRecorder()
	provider := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder))
	t.Cleanup(func() { require.NoError(t, provider.Shutdown(context.Background())) })
	_, span := provider.Tracer("test").Start(context.Background(), "request")

	reqCtx := &RequestContext{
		toolCallingSurface: reqcommon.APITypeChatCompletions,
		toolCallingRequest: true,
	}
	upstream := []byte(`{"model":"internal","choices":[{"message":{"tool_calls":[{"function":{"name":"sentinel_name","arguments":"sentinel_arguments"}}]}}]}`)
	forwarded := []byte(`{"model":"public","choices":[{"message":{"content":"no tool call"}}]}`)
	reqCtx.observeToolCallingResponse(upstream, true, false, span)
	reqCtx.observeToolCallingResponse(forwarded, true, true, span)
	reqCtx.responseComplete, reqCtx.toolCallingForwardedComplete = true, true
	reqCtx.recordToolCallingResponse(span)
	span.End()

	ended := recorder.Ended()
	require.Len(t, ended, 1)
	attributes := make(map[string]bool, len(ended[0].Attributes()))
	for _, attribute := range ended[0].Attributes() {
		attributes[string(attribute.Key)] = attribute.Value.AsBool()
		assert.NotContains(t, attribute.Value.String(), "sentinel_")
	}
	assert.True(t, attributes[string(semconv.LLMDToolCallingResponseUpstreamPresentKey)])
	assert.False(t, attributes[string(semconv.LLMDToolCallingResponseForwardedPresentKey)])
	assert.False(t, attributes[string(semconv.LLMDToolCallingResponseUpstreamDetectionIncompleteKey)])
	assert.False(t, attributes[string(semconv.LLMDToolCallingResponseForwardedDetectionIncompleteKey)])
}

func TestObserveToolCallingResponseReportsOversizedSSEDetection(t *testing.T) {
	recorder := tracetest.NewSpanRecorder()
	provider := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder))
	t.Cleanup(func() { require.NoError(t, provider.Shutdown(context.Background())) })
	_, span := provider.Tracer("test").Start(context.Background(), "request")

	reqCtx := &RequestContext{
		toolCallingSurface:             reqcommon.APITypeChatCompletions,
		toolCallingRequest:             true,
		toolCallingResponseEventStream: true,
	}
	oversized := make([]byte, 2<<20)
	copy(oversized, "data: ")
	for i := len("data: "); i < len(oversized); i++ {
		oversized[i] = 'x'
	}
	reqCtx.observeToolCallingResponse(oversized, true, false, span)
	reqCtx.observeToolCallingResponse(oversized, true, true, span)
	reqCtx.responseComplete, reqCtx.toolCallingForwardedComplete = true, true
	reqCtx.recordToolCallingResponse(span)
	span.End()

	ended := recorder.Ended()
	require.Len(t, ended, 1)
	attributes := make(map[string]bool, len(ended[0].Attributes()))
	for _, attribute := range ended[0].Attributes() {
		attributes[string(attribute.Key)] = attribute.Value.AsBool()
	}
	assert.False(t, attributes[string(semconv.LLMDToolCallingResponseUpstreamPresentKey)])
	assert.False(t, attributes[string(semconv.LLMDToolCallingResponseForwardedPresentKey)])
	assert.True(t, attributes[string(semconv.LLMDToolCallingResponseUpstreamDetectionIncompleteKey)])
	assert.True(t, attributes[string(semconv.LLMDToolCallingResponseForwardedDetectionIncompleteKey)])
}

func TestObserveToolCallingResponseHandlesFragmentedSSE(t *testing.T) {
	recorder := tracetest.NewSpanRecorder()
	provider := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder))
	t.Cleanup(func() { require.NoError(t, provider.Shutdown(context.Background())) })
	_, span := provider.Tracer("test").Start(context.Background(), "request")

	reqCtx := &RequestContext{
		toolCallingSurface:             reqcommon.APITypeMessages,
		toolCallingRequest:             true,
		toolCallingResponseEventStream: true,
	}
	first := []byte("event: content_block_start\ndata: {\"type\":\"content_block_start\",")
	second := []byte("\"content_block\":{\"type\":\"tool_use\"}}\n\n")
	reqCtx.observeToolCallingResponse(first, false, false, span)
	reqCtx.observeToolCallingResponse(first, false, true, span)
	require.False(t, reqCtx.toolCallingUpstreamPresent)
	require.False(t, reqCtx.toolCallingForwardedPresent)
	require.False(t, reqCtx.toolCallingResponseRecorded)
	reqCtx.observeToolCallingResponse(second, true, false, span)
	reqCtx.observeToolCallingResponse(second, true, true, span)
	require.False(t, reqCtx.toolCallingResponseRecorded)
	reqCtx.responseComplete, reqCtx.toolCallingForwardedComplete = true, true
	reqCtx.recordToolCallingResponse(span)

	require.True(t, reqCtx.toolCallingResponseRecorded)
	require.True(t, reqCtx.toolCallingUpstreamPresent)
	require.True(t, reqCtx.toolCallingForwardedPresent)
	span.End()
	ended := recorder.Ended()
	require.Len(t, ended, 1)
	require.ElementsMatch(t, (toolcalling.ResponseSummary{
		ToolCallingRequested:     true,
		UpstreamToolCallPresent:  true,
		ForwardedToolCallPresent: true,
	}).SpanAttributes(), ended[0].Attributes())
}

func TestObserveToolCallingResponseSkipsNonToolRequest(t *testing.T) {
	provider := sdktrace.NewTracerProvider()
	t.Cleanup(func() { require.NoError(t, provider.Shutdown(context.Background())) })
	_, span := provider.Tracer("test").Start(context.Background(), "request")
	t.Cleanup(func() { span.End() })
	require.True(t, span.IsRecording())

	reqCtx := &RequestContext{toolCallingSurface: reqcommon.APITypeChatCompletions}
	reqCtx.observeToolCallingResponse([]byte(`{"choices":[]}`), true, false, span)
	reqCtx.observeToolCallingResponse([]byte(`{"choices":[]}`), true, true, span)

	assert.Nil(t, reqCtx.toolCallingUpstreamDetector)
	assert.Nil(t, reqCtx.toolCallingForwardedDetector)
	assert.False(t, reqCtx.toolCallingResponseRecorded)
}

func TestClearToolCallingResponseDetectors(t *testing.T) {
	upstreamDetector, err := toolcalling.NewResponseDetector(reqcommon.APITypeChatCompletions, true)
	require.NoError(t, err)
	forwardedDetector, err := toolcalling.NewResponseDetector(reqcommon.APITypeChatCompletions, true)
	require.NoError(t, err)
	partial := []byte(`data: {"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"sentinel_arguments"}}]}}]}`)
	upstreamDetector.Observe(partial, false)
	forwardedDetector.Observe(partial, false)

	reqCtx := &RequestContext{
		toolCallingUpstreamDetector:  upstreamDetector,
		toolCallingForwardedDetector: forwardedDetector,
	}
	reqCtx.clearToolCallingResponseDetectors()

	assert.Nil(t, reqCtx.toolCallingUpstreamDetector)
	assert.Nil(t, reqCtx.toolCallingForwardedDetector)
	assert.False(t, upstreamDetector.Observe(nil, true), "closed upstream detector must discard the partial event")
	assert.False(t, forwardedDetector.Observe(nil, true), "closed forwarded detector must discard the partial event")
}

func TestHandleStreamedResponseBody(t *testing.T) {
	ctx := logutil.NewTestLoggerIntoContext(context.Background())
	tests := []struct {
		name    string
		body    []byte
		want    fwkrequest.Usage
		wantErr bool
	}{
		{
			name:    "streaming request without usage",
			body:    []byte(streamingBodyWithoutUsage),
			wantErr: false,
			// In the middle of streaming response, so request context response is not set yet.
		},
		{
			name:    "streaming request with usage",
			body:    []byte(streamingBodyWithUsage),
			wantErr: false,
			want: fwkrequest.Usage{
				PromptTokens:     7,
				TotalTokens:      17,
				CompletionTokens: 10,
			},
		},
		{
			name:    "streaming request with usage and cached tokens",
			body:    []byte(streamingBodyWithUsageAndCachedTokens),
			wantErr: false,
			want: fwkrequest.Usage{
				PromptTokens:     7,
				TotalTokens:      17,
				CompletionTokens: 10,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{
					CachedTokens: 5,
				},
			},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			server := &StreamingServer{
				parserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
			}
			server.director = &mockDirector{}
			reqCtx := &RequestContext{
				Response: &Response{
					Headers: map[string]string{
						"content-type": "text/event-stream; charset=utf-8",
					},
				},
				SchedulingRequest: &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
			}
			server.HandleResponseBody(ctx, reqCtx, test.body, true) // Hard coded to true since openAIParser does not endOfStream to switch logic.

			if diff := cmp.Diff(test.want, reqCtx.Usage); diff != "" {
				t.Errorf("HandleResponseBody returned unexpected response, diff(-want, +got): %v", diff)
			}
		})
	}
}

func TestHandleResponseBodyWithoutSchedulingRequest(t *testing.T) {
	ctx := logutil.NewTestLoggerIntoContext(context.Background())
	eppmetrics.Register()
	eppmetrics.Reset()
	t.Cleanup(eppmetrics.Reset)

	server := &StreamingServer{
		parserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
	}
	server.director = &mockDirector{}
	timeBaseline := time.Now()
	reqCtx := &RequestContext{
		IncomingModelName:         "incoming-model",
		TargetModelName:           "target-model",
		Priority:                  3,
		RequestReceivedTimestamp:  timeBaseline,
		ResponseCompleteTimestamp: timeBaseline.Add(time.Second),
		Response: &Response{
			Headers: map[string]string{},
		},
	}

	require.NotPanics(t, func() {
		server.HandleResponseBody(ctx, reqCtx, []byte(body), true)
	})

	histogram := findHistogramMetric(t, "llm_d_epp_request_ntpot_seconds", map[string]string{
		"model_name":        "incoming-model",
		"target_model_name": "target-model",
		"fairness_id":       reqcommon.DefaultFairnessID,
		"priority":          "3",
	})
	require.Equal(t, uint64(1), histogram.GetSampleCount())
}

func findHistogramMetric(t *testing.T, name string, labels map[string]string) *dto.Histogram {
	t.Helper()

	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	for _, family := range families {
		if family.GetName() != name {
			continue
		}
		for _, metric := range family.GetMetric() {
			if metricHasLabels(metric, labels) {
				return metric.GetHistogram()
			}
		}
	}
	t.Fatalf("metric %q with labels %v not found", name, labels)
	return nil
}

// histogramSampleCount reports how many observations a histogram holds for the
// given labels, and zero when the series was never created.
func histogramSampleCount(t *testing.T, name string, labels map[string]string) uint64 {
	t.Helper()

	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	for _, family := range families {
		if family.GetName() != name {
			continue
		}
		for _, metric := range family.GetMetric() {
			if metricHasLabels(metric, labels) {
				return metric.GetHistogram().GetSampleCount()
			}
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

func TestHandleResponseMetricsByAPISurface(t *testing.T) {
	for _, apiType := range []reqcommon.APIType{reqcommon.APITypeMessages, reqcommon.APITypeChatCompletions} {
		for _, mode := range []string{"json", "streaming", "interrupted"} {
			t.Run(apiType.String()+"/"+mode, func(t *testing.T) {
				eppmetrics.Register()
				eppmetrics.Reset()
				t.Cleanup(eppmetrics.Reset)
				streaming := mode != "json"
				complete := mode != "interrupted"
				contentType := reqcommon.ContentTypeJSON
				chunks := [][]byte{[]byte(`{"content":[{"type":"text","text":"hi"}],"usage":{"input_tokens":2,"output_tokens":3,"cache_read_input_tokens":1}}`)}
				if apiType == reqcommon.APITypeChatCompletions {
					chunks = [][]byte{[]byte(`{"choices":[{"message":{"content":"hi"}}],"usage":{"prompt_tokens":3,"completion_tokens":3,"prompt_tokens_details":{"cached_tokens":1}}}`)}
				}
				if streaming {
					contentType = reqcommon.MediaTypeEventStream
					if apiType == reqcommon.APITypeMessages {
						chunks = [][]byte{
							[]byte("event: message_start\ndata: " + `{"type":"message_start","message":{"usage":{"input_tokens":2,"cache_read_input_tokens":1}}}` + "\n\n"),
							[]byte("event: message_delta\ndata: " + `{"type":"message_delta","usage":{"output_tokens":3}}` + "\n\n"),
							[]byte("event: message_stop\ndata: " + `{"type":"message_stop"}` + "\n\n"),
						}
					} else {
						chunks = [][]byte{
							[]byte("data: " + `{"choices":[{"delta":{"content":"hi"}}]}` + "\n\n"),
							[]byte("data: " + `{"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":3,"prompt_tokens_details":{"cached_tokens":1}}}` + "\n\n"),
							[]byte("data: [DONE]\n\n"),
						}
					}
				}
				server := NewStreamingServer(nil, &mockDirector{}, parsing.NewParserRegistry([]fwkrh.Parser{
					openai.NewOpenAIParser(), anthropic.NewAnthropicParser(),
				}, logr.Discard()), 0)
				reqCtx := &RequestContext{
					IncomingModelName: "model", TargetModelName: "model", apiSurface: apiType.Surface(),
					RequestReceivedTimestamp: time.Now().Add(-time.Second), ModelServerStreaming: streaming,
					Request:  &Request{Headers: map[string]string{":path": apiType.Path()}},
					Response: &Response{Headers: map[string]string{reqcommon.HeaderContentType: contentType}},
				}
				ctx := logutil.NewTestLoggerIntoContext(context.Background())
				size := 0
				for i, chunk := range chunks {
					last := complete && i == len(chunks)-1
					if last {
						reqCtx.ResponseCompleteTimestamp = time.Now()
					}
					server.HandleResponseBody(ctx, reqCtx, chunk, last)
					size += len(chunk)
				}
				labels := map[string]string{"api_surface": apiType.String()}
				for name, sum := range map[string]float64{
					"llm_d_epp_request_input_tokens": 3, "llm_d_epp_request_output_tokens": 3,
					"llm_d_epp_request_cached_tokens": 1, "llm_d_epp_response_size_bytes": float64(size),
				} {
					if complete {
						histogram := findHistogramMetric(t, name, labels)
						require.Equal(t, uint64(1), histogram.GetSampleCount(), name)
						require.Equal(t, sum, histogram.GetSampleSum(), name)
					} else {
						require.Zero(t, histogramSampleCount(t, name, labels), name)
					}
				}
				wantCount := uint64(0)
				if complete {
					wantCount = 1
				}
				for _, name := range []string{"llm_d_epp_request_ntpot_seconds", "llm_d_epp_request_ttft_seconds"} {
					require.Equal(t, wantCount, histogramSampleCount(t, name, labels), name)
				}
				if !streaming {
					wantCount = 0
				}
				require.Equal(t, wantCount, histogramSampleCount(t, "llm_d_epp_request_streaming_tpot_seconds", labels))
				wantITL := uint64(0)
				if streaming {
					wantITL = uint64(len(chunks) - 1)
				}
				require.Equal(t, wantITL, histogramSampleCount(t, "llm_d_epp_request_streaming_itl_seconds", labels))
			})
		}
	}
}

func TestHandleResponseBodyModelStreaming_TokenAccumulation(t *testing.T) {
	t.Parallel()

	type chunkStream struct {
		body        []byte
		endOfStream bool
	}

	tests := []struct {
		name      string
		chunks    []chunkStream
		wantUsage fwkrequest.Usage
	}{
		{
			name: "Standard: Usage and DONE in same chunk",
			chunks: []chunkStream{
				{body: []byte(`data: {"usage":{"prompt_tokens":5,"completion_tokens":10,"total_tokens":15}}` + "\n" + `data: [DONE]`), endOfStream: true},
			},
			wantUsage: fwkrequest.Usage{PromptTokens: 5, CompletionTokens: 10, TotalTokens: 15},
		},
		{
			name: "Split: Usage in Chunk 1, DONE in Chunk 2",
			chunks: []chunkStream{
				// Chunk 1: Usage data arrives
				{body: []byte(`data: {"usage":{"prompt_tokens":5,"completion_tokens":10,"total_tokens":15}}` + "\n"), endOfStream: false},
				// Chunk 2: Stream termination. Should NOT overwrite the usage from Chunk 1.
				{body: []byte(`data: [DONE]`), endOfStream: true},
			},
			wantUsage: fwkrequest.Usage{PromptTokens: 5, CompletionTokens: 10, TotalTokens: 15},
		},
		{
			name: "Fragmented: Content -> Usage -> DONE",
			chunks: []chunkStream{
				{body: []byte(`data: {"choices":[{"text":"Hello"}]}` + "\n"), endOfStream: false},
				{body: []byte(`data: {"usage":{"prompt_tokens":5,"completion_tokens":10,"total_tokens":15}}` + "\n"), endOfStream: false},
				{body: []byte(`data: [DONE]`), endOfStream: true},
			},
			wantUsage: fwkrequest.Usage{PromptTokens: 5, CompletionTokens: 10, TotalTokens: 15},
		},
		{
			name: "Split mid-event: usage line cut across chunks",
			chunks: []chunkStream{
				{body: []byte(`data: {"choices":[{"text":"Hello"}]}` + "\n" + `data: {"usage":{"prompt_tok`), endOfStream: false},
				{body: []byte(`ens":5,"completion_tokens":10,"total_tokens":15}}` + "\n"), endOfStream: false},
				{body: []byte(`data: [DONE]`), endOfStream: true},
			},
			wantUsage: fwkrequest.Usage{PromptTokens: 5, CompletionTokens: 10, TotalTokens: 15},
		},
		{
			name: "Split mid-event: usage line ends at end of stream without newline",
			chunks: []chunkStream{
				{body: []byte(`data: {"usage":{"prompt_tokens":5,`), endOfStream: false},
				{body: []byte(`"completion_tokens":10,"total_tokens":15}}`), endOfStream: true},
			},
			wantUsage: fwkrequest.Usage{PromptTokens: 5, CompletionTokens: 10, TotalTokens: 15},
		},
		{
			name: "No Usage Data",
			chunks: []chunkStream{
				{body: []byte(`data: {"choices":[{"text":"Hello"}]}` + "\n"), endOfStream: false},
				{body: []byte(`data: [DONE]`), endOfStream: true},
			},
			wantUsage: fwkrequest.Usage{}, // Zero values
		},
		{
			name: "Inclusive prompt_tokens with cached_tokens only on second usage chunk",
			chunks: []chunkStream{
				{body: []byte(`data: {"usage":{"prompt_tokens":100,"completion_tokens":1,"total_tokens":101,"prompt_tokens_details":null}}` + "\n"), endOfStream: false},
				{body: []byte(`data: {"usage":{"prompt_tokens":100,"completion_tokens":10,"total_tokens":110,"prompt_tokens_details":{"cached_tokens":64}}}` + "\n" + `data: [DONE]`), endOfStream: true},
			},
			wantUsage: fwkrequest.Usage{
				PromptTokens:       100,
				CompletionTokens:   10,
				TotalTokens:        110,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 64},
			},
		},
		{
			name: "Inclusive prompt_tokens with cached_tokens only on first usage chunk",
			chunks: []chunkStream{
				{body: []byte(`data: {"usage":{"prompt_tokens":100,"completion_tokens":1,"total_tokens":101,"prompt_tokens_details":{"cached_tokens":64}}}` + "\n"), endOfStream: false},
				{body: []byte(`data: {"usage":{"prompt_tokens":100,"completion_tokens":10,"total_tokens":110,"prompt_tokens_details":{"cached_tokens":0}}}` + "\n" + `data: [DONE]`), endOfStream: true},
			},
			wantUsage: fwkrequest.Usage{
				PromptTokens:       100,
				CompletionTokens:   10,
				TotalTokens:        110,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 64},
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			server := &StreamingServer{
				parserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
				director:       &mockDirector{},
			}
			reqCtx := &RequestContext{
				Response: &Response{
					Headers: map[string]string{
						"content-type": "text/event-stream",
					},
				},
				SchedulingRequest: &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
			}

			for _, chunk := range tc.chunks {
				server.HandleResponseBody(context.Background(), reqCtx, chunk.body, chunk.endOfStream)
			}

			assert.Equal(t, tc.wantUsage, reqCtx.Usage, "Usage data should match expected accumulation")
		})
	}
}

// recordingDirector records the end-of-stream flag of every response body call.
type recordingDirector struct {
	mockDirector
	bodyCalls []bool
}

func (d *recordingDirector) HandleResponseBody(_ context.Context, reqCtx *RequestContext, endOfStream bool) *RequestContext {
	d.bodyCalls = append(d.bodyCalls, endOfStream)
	return reqCtx
}

func TestHandleResponseBodyBatchPrefill(t *testing.T) {
	parser := openai.NewOpenAIParser()
	result, err := parser.ParseRequest(t.Context(), []byte(`{"prompt":["x","y"],"stream":true,"n":2}`), map[string]string{":path": "/v1/completions"})
	require.NoError(t, err)
	server := &StreamingServer{director: &recordingDirector{}}
	req := &RequestContext{
		Parser:              parser,
		Response:            &Response{Headers: map[string]string{"content-type": "text/event-stream"}},
		SchedulingRequest:   &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
		observeBatchPrefill: result.ObserveBatchPrefill,
	}
	for _, tc := range []struct {
		chunk    string
		progress fwkrh.BatchPrefillProgress
	}{
		{"data: {\"choices\":[{\"index\":1,\"text\":\"a\"}]}\n\n", fwkrh.BatchPrefillPending},
		{"data: {\"choices\":[{\"index\":0,\"text\":\"b\"}]}\n\ndata: {\"cho", fwkrh.BatchPrefillPending},
		{"ices\":[{\"index\":2,\"text\":\"c\"}]}\r\n\r\n", fwkrh.BatchPrefillDone},
		{"data: {\"choices\":[{\"index\":3,\"text\":\"d\"}]}\n\n", fwkrh.BatchPrefillReported},
	} {
		server.HandleResponseBody(t.Context(), req, []byte(tc.chunk), false)
		require.Equal(t, tc.progress, req.TakeBatchPrefillProgress(false))
	}
	require.Nil(t, req.observeBatchPrefill)
	require.EqualValues(t, 4, req.StreamedEvents)
}

func TestBatchPrefillDisconnect(t *testing.T) {
	req := &RequestContext{observeBatchPrefill: func([]byte) bool { return false }}
	require.Equal(t, fwkrh.BatchPrefillDone, req.TakeBatchPrefillProgress(true))
	require.Nil(t, req.observeBatchPrefill)
}

// TestHandleResponseBodySkipsEmptyIntermediateChunks covers body frames that
// carry no bytes: the plugins see a chunk only when it delivers bytes, so the
// first chunk they see is the first response byte, and they always see the
// end of the stream.
func TestHandleResponseBodySkipsEmptyIntermediateChunks(t *testing.T) {
	type frame struct {
		body        []byte
		endOfStream bool
	}
	tests := []struct {
		name          string
		chunks        []frame
		wantBodyCalls []bool
	}{
		{
			name: "empty_frames_around_data",
			chunks: []frame{
				{body: nil},
				{body: []byte(streamingBodyWithUsage)},
				{body: []byte{}},
				{body: nil, endOfStream: true},
			},
			wantBodyCalls: []bool{false, true},
		},
		{
			name: "only_empty_frames_before_end",
			chunks: []frame{
				{body: nil},
				{body: []byte{}},
				{body: []byte(streamingBodyWithUsage), endOfStream: true},
			},
			wantBodyCalls: []bool{true},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			director := &recordingDirector{}
			server := &StreamingServer{
				parserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
				director:       director,
			}
			reqCtx := &RequestContext{
				Response:          &Response{Headers: map[string]string{"content-type": "text/event-stream"}},
				SchedulingRequest: &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
			}
			reqCtx.ModelServerStreaming = true

			for _, chunk := range tc.chunks {
				server.HandleResponseBody(t.Context(), reqCtx, chunk.body, chunk.endOfStream)
			}

			assert.Equal(t, tc.wantBodyCalls, director.bodyCalls)
			assert.Equal(t, 10, reqCtx.Usage.CompletionTokens, "the empty chunks do not change the parsed usage")
		})
	}
}

// Cache read and cache creation counts reported by message_start must survive
// a later message_delta delivered in a separate HTTP body chunk, including when
// Envoy sends end of stream as a separate final frame.
func TestHandleResponseBodyAnthropicCacheReadAcrossChunks(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name         string
		messageStart string
		messageDelta string
		want         fwkrequest.Usage
	}{
		{
			name:         "delta placeholder zero keeps cache read in prompt and total tokens",
			messageStart: `{"type":"message_start","message":{"usage":{"input_tokens":30,"cache_read_input_tokens":2000}}}`,
			messageDelta: `{"type":"message_delta","usage":{"input_tokens":30,"output_tokens":15,"cache_read_input_tokens":0}}`,
			want: fwkrequest.Usage{
				PromptTokens:       2030,
				CompletionTokens:   15,
				TotalTokens:        2045,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 2000},
			},
		},
		{
			name:         "delta omitting cache fields keeps cache read and creation in prompt and total tokens",
			messageStart: `{"type":"message_start","message":{"usage":{"input_tokens":30,"cache_read_input_tokens":2000,"cache_creation_input_tokens":100}}}`,
			messageDelta: `{"type":"message_delta","usage":{"input_tokens":30,"output_tokens":15}}`,
			want: fwkrequest.Usage{
				PromptTokens:       2130,
				CompletionTokens:   15,
				TotalTokens:        2145,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 2000},
			},
		},
		{
			name:         "delta increasing input tokens below start plus cache creation",
			messageStart: `{"type":"message_start","message":{"usage":{"input_tokens":30,"cache_read_input_tokens":2000,"cache_creation_input_tokens":100}}}`,
			messageDelta: `{"type":"message_delta","usage":{"input_tokens":80,"output_tokens":15}}`,
			want: fwkrequest.Usage{
				PromptTokens:       2180,
				CompletionTokens:   15,
				TotalTokens:        2195,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 2000},
			},
		},
		{
			name:         "delta superseding input tokens keeps earlier cache read",
			messageStart: `{"type":"message_start","message":{"usage":{"input_tokens":2679,"cache_read_input_tokens":800}}}`,
			messageDelta: `{"type":"message_delta","usage":{"input_tokens":10682,"output_tokens":510,"cache_read_input_tokens":0}}`,
			want: fwkrequest.Usage{
				PromptTokens:       11482,
				CompletionTokens:   510,
				TotalTokens:        11992,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 800},
			},
		},
		{
			name:         "delta superseding input tokens with cache creation",
			messageStart: `{"type":"message_start","message":{"usage":{"input_tokens":2679,"cache_read_input_tokens":800,"cache_creation_input_tokens":500}}}`,
			messageDelta: `{"type":"message_delta","usage":{"input_tokens":10682,"output_tokens":510,"cache_read_input_tokens":0}}`,
			want: fwkrequest.Usage{
				PromptTokens:       11982,
				CompletionTokens:   510,
				TotalTokens:        12492,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 800},
			},
		},
		{
			name:         "delta with output tokens only",
			messageStart: `{"type":"message_start","message":{"usage":{"input_tokens":30,"cache_read_input_tokens":2000,"cache_creation_input_tokens":100}}}`,
			messageDelta: `{"type":"message_delta","usage":{"output_tokens":15}}`,
			want: fwkrequest.Usage{
				PromptTokens:       2130,
				CompletionTokens:   15,
				TotalTokens:        2145,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 2000},
			},
		},
		{
			name:         "delta updating input tokens keeps earlier cache buckets in the total",
			messageStart: `{"type":"message_start","message":{"usage":{"input_tokens":25,"cache_read_input_tokens":2000,"cache_creation_input_tokens":100}}}`,
			messageDelta: `{"type":"message_delta","usage":{"input_tokens":30,"output_tokens":15,"cache_read_input_tokens":0}}`,
			want: fwkrequest.Usage{
				PromptTokens:       2130,
				CompletionTokens:   15,
				TotalTokens:        2145,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 2000},
			},
		},
		{
			name:         "explicit cache miss on start with output tokens only on delta",
			messageStart: `{"type":"message_start","message":{"usage":{"input_tokens":25,"cache_read_input_tokens":0}}}`,
			messageDelta: `{"type":"message_delta","usage":{"output_tokens":15}}`,
			want: fwkrequest.Usage{
				PromptTokens:       25,
				CompletionTokens:   15,
				TotalTokens:        40,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 0},
			},
		},
	}

	stop := "event: message_stop\ndata: " + `{"type":"message_stop"}` + "\n\n"
	blockDelta := "event: content_block_delta\ndata: " + `{"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}` + "\n\n"
	layouts := []struct {
		name   string
		chunks func(start, delta string) []string
	}{
		{"message_delta in final frame", func(start, delta string) []string { return []string{start, blockDelta, delta + stop} }},
		{"message_stop final frame", func(start, delta string) []string { return []string{start, delta, stop} }},
		{"empty final frame", func(start, delta string) []string { return []string{start, delta, ""} }},
	}

	for _, tc := range tests {
		for _, layout := range layouts {
			t.Run(tc.name+"/"+layout.name, func(t *testing.T) {
				server := &StreamingServer{
					parserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{anthropic.NewAnthropicParser()}, logr.Discard()),
					director:       &mockDirector{},
				}
				reqCtx := &RequestContext{
					Response: &Response{
						Headers: map[string]string{reqcommon.HeaderContentType: reqcommon.MediaTypeEventStream},
					},
					Request:           &Request{Headers: map[string]string{":path": reqcommon.APITypeMessages.Path()}},
					SchedulingRequest: &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
				}

				chunks := layout.chunks(
					"event: message_start\ndata: "+tc.messageStart+"\n\n",
					"event: message_delta\ndata: "+tc.messageDelta+"\n\n",
				)
				for i, chunk := range chunks {
					server.HandleResponseBody(t.Context(), reqCtx, []byte(chunk), i == len(chunks)-1)
				}

				assert.Equal(t, tc.want, reqCtx.Usage)
			})
		}
	}
}

// With sampling_params.n above 1 SGLang streams each sample under its own index
// and reports only that sample's completion tokens on its final event, so the
// samples must be summed across chunks rather than merged last-wins.
func TestHandleResponseBodySGLangParallelSamplingAcrossChunks(t *testing.T) {
	t.Parallel()

	sse := func(index int, completion int, finished bool) string {
		finish := "null"
		if finished {
			finish = `{"type":"stop"}`
		}
		return fmt.Sprintf(`data: {"text":"x","index":%d,"meta_info":{"prompt_tokens":10,"completion_tokens":%d,"cached_tokens":4,"finish_reason":%s}}`+"\n\n",
			index, completion, finish)
	}
	grpcFrame := func(index uint32, completion uint64, finished bool) string {
		meta := &sglangapiv1.GenerateMetaInfo{PromptTokens: 10, CompletionTokens: completion, CachedTokens: 4}
		if finished {
			meta.FinishReason = &sglangapiv1.FinishReason{Kind: &sglangapiv1.FinishReason_Length{
				Length: &sglangapiv1.FinishLength{Length: proto.Uint64(completion)},
			}}
		}
		framed, err := grpcframe.MarshalProto(&sglangapiv1.GenerateStreamItem{Item: &sglangapiv1.GenerateStreamItem_Frame{
			Frame: &sglangapiv1.GenerateResponse{Text: "x", Index: proto.Uint32(index), MetaInfo: meta},
		}})
		require.NoError(t, err)
		return string(framed)
	}

	tests := []struct {
		name        string
		parser      fwkrh.Parser
		path        string
		contentType string
		chunks      []string
		want        fwkrequest.Usage
	}{
		{
			name:        "http samples finishing in separate chunks",
			parser:      sglanghttp.NewSGLangHTTPParser(),
			path:        "/generate",
			contentType: reqcommon.MediaTypeEventStream,
			chunks: []string{
				sse(0, 1, false) + sse(1, 1, false),
				sse(1, 5, true),
				sse(0, 2, false),
				sse(0, 3, true) + "data: [DONE]\n\n",
			},
			want: fwkrequest.Usage{PromptTokens: 10, CompletionTokens: 8, TotalTokens: 18,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 4}},
		},
		{
			name:        "http samples finishing in one chunk",
			parser:      sglanghttp.NewSGLangHTTPParser(),
			path:        "/generate",
			contentType: reqcommon.MediaTypeEventStream,
			chunks: []string{
				sse(0, 1, false) + sse(1, 1, false) + sse(2, 1, false),
				sse(2, 4, true) + sse(0, 3, true) + sse(1, 6, true) + "data: [DONE]\n\n",
			},
			want: fwkrequest.Usage{PromptTokens: 10, CompletionTokens: 13, TotalTokens: 23,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 4}},
		},
		{
			name:        "http single sample without index",
			parser:      sglanghttp.NewSGLangHTTPParser(),
			path:        "/generate",
			contentType: reqcommon.MediaTypeEventStream,
			chunks: []string{
				`data: {"text":"he","meta_info":{"prompt_tokens":10,"completion_tokens":2,"finish_reason":null}}` + "\n\n",
				`data: {"text":"hello","meta_info":{"prompt_tokens":10,"completion_tokens":5,"finish_reason":{"type":"stop"}}}` + "\n\n",
				"data: [DONE]\n\n",
			},
			want: fwkrequest.Usage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15},
		},
		{
			name:        "grpc samples finishing in separate chunks",
			parser:      sglanggrpc.NewSGLangGRPCParser(),
			path:        sglangapiv1.SglangService_Generate_FullMethodName,
			contentType: grpcframe.MediaType + "+proto",
			chunks: []string{
				grpcFrame(0, 1, false) + grpcFrame(1, 1, false),
				grpcFrame(0, 3, true),
				grpcFrame(1, 7, true),
				"",
			},
			want: fwkrequest.Usage{PromptTokens: 10, CompletionTokens: 10, TotalTokens: 20,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 4}},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			server := &StreamingServer{
				parserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{tc.parser}, logr.Discard()),
				director:       &mockDirector{},
			}
			reqCtx := &RequestContext{
				Request:              &Request{Headers: map[string]string{":path": tc.path}},
				Response:             &Response{Headers: map[string]string{reqcommon.HeaderContentType: tc.contentType}},
				SchedulingRequest:    &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
				ModelServerStreaming: true,
			}
			for i, chunk := range tc.chunks {
				server.HandleResponseBody(t.Context(), reqCtx, []byte(chunk), i == len(tc.chunks)-1)
			}
			assert.Equal(t, tc.want, reqCtx.Usage)
		})
	}
}

// A large response.completed event split across chunks must still yield usage.
func TestHandleResponseBodyModelStreaming_LargeResponsesCompletedSplit(t *testing.T) {
	t.Parallel()

	stream := "event: response.output_text.delta\n" +
		`data: {"type":"response.output_text.delta","delta":"hi"}` + "\n\n" +
		"event: response.completed\n" +
		`data: {"type":"response.completed","response":{"instructions":"` + strings.Repeat("x", 200_000) +
		`","usage":{"input_tokens":290000,"output_tokens":900,"total_tokens":290900}}}` + "\n\n"
	want := fwkrequest.Usage{PromptTokens: 290000, CompletionTokens: 900, TotalTokens: 290900}

	for _, chunkSize := range []int{len(stream), 65536, 16384, 1000} {
		t.Run(strconv.Itoa(chunkSize), func(t *testing.T) {
			server := &StreamingServer{
				parserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
				director:       &mockDirector{},
			}
			reqCtx := &RequestContext{
				Response:          &Response{Headers: map[string]string{"content-type": "text/event-stream"}},
				SchedulingRequest: &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
			}
			for i := 0; i < len(stream); i += chunkSize {
				end := min(i+chunkSize, len(stream))
				server.HandleResponseBody(context.Background(), reqCtx, []byte(stream[i:end]), end == len(stream))
			}
			assert.Equal(t, want.PromptTokens, reqCtx.Usage.PromptTokens)
			assert.Equal(t, want.CompletionTokens, reqCtx.Usage.CompletionTokens)
			assert.Equal(t, 2, reqCtx.StreamedEvents)
		})
	}
}

// A chat completions stream as vLLM sends it with include_usage set, and as the
// client receives it once the usage-only frame is removed.
const (
	usageStreamContent = "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"}}]}\n\n" +
		"data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"
	usageStreamFrame = "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2,\"total_tokens\":7}}\n\n"
	usageStreamDone  = "data: [DONE]\n\n"
	usageStream      = usageStreamContent + usageStreamFrame + usageStreamDone
	usageStreamWant  = usageStreamContent + usageStreamDone
)

// filterChunks runs chunks through one usage frame filter, ending the stream on the last.
func filterChunks(chunks ...string) string {
	var f usageFrameFilter
	var out strings.Builder
	for i, chunk := range chunks {
		out.Write(f.filter([]byte(chunk), i == len(chunks)-1))
	}
	return out.String()
}

func TestUsageFrameFilter(t *testing.T) {
	t.Parallel()

	crlf := strings.ReplaceAll(usageStream, "\n", "\r\n")
	crlfWant := strings.ReplaceAll(usageStreamWant, "\n", "\r\n")
	for _, tc := range []struct{ name, stream, want string }{
		{"LF", usageStream, usageStreamWant},
		{"CRLF", crlf, crlfWant},
	} {
		t.Run(tc.name+" split at every offset", func(t *testing.T) {
			for i := 0; i <= len(tc.stream); i++ {
				require.Equal(t, tc.want, filterChunks(tc.stream[:i], tc.stream[i:]), "split at %d", i)
			}
		})
		t.Run(tc.name+" one byte per chunk", func(t *testing.T) {
			chunks := make([]string, len(tc.stream))
			for i := range tc.stream {
				chunks[i] = tc.stream[i : i+1]
			}
			require.Equal(t, tc.want, filterChunks(chunks...))
		})
	}

	tests := []struct {
		name   string
		chunks []string
		want   string
	}{
		{
			name:   "usage beside choices is the stream's own",
			chunks: []string{"data: {\"choices\":[{\"delta\":{}}],\"usage\":{\"prompt_tokens\":5}}\n\n" + usageStreamDone},
			want:   "data: {\"choices\":[{\"delta\":{}}],\"usage\":{\"prompt_tokens\":5}}\n\n" + usageStreamDone,
		},
		{
			name:   "unterminated usage frame at end of stream",
			chunks: []string{usageStreamContent, strings.TrimRight(usageStreamFrame, "\n")},
			want:   usageStreamContent,
		},
		{
			name:   "line after the frame is kept when it is not blank",
			chunks: []string{strings.TrimSuffix(usageStreamFrame, "\n") + usageStreamDone},
			want:   usageStreamDone,
		},
		{
			name:   "stream without a usage frame",
			chunks: []string{usageStreamContent, usageStreamDone},
			want:   usageStreamContent + usageStreamDone,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			require.Equal(t, tc.want, filterChunks(tc.chunks...))
		})
	}
}

func TestUsageFrameFilterHoldsOnlyAPartialLine(t *testing.T) {
	t.Parallel()

	var f usageFrameFilter
	chunk := []byte(usageStreamContent)
	out := f.filter(chunk, false)
	require.Equal(t, usageStreamContent, string(out))
	require.Same(t, &chunk[0], &out[0], "a chunk with nothing to drop is forwarded without a copy")

	require.Empty(t, f.filter([]byte(usageStreamDone[:7]), false), "a partial line waits for its end")
	require.Equal(t, usageStreamDone, string(f.filter([]byte(usageStreamDone[7:]), false)))
}

func TestUsageFrameFilterForwardsLongLineEarly(t *testing.T) {
	t.Parallel()

	var f usageFrameFilter
	head := "data: " + strings.Repeat("x", maxUsageFrameBytes)
	require.Equal(t, head, string(f.filter([]byte(head), false)), "a line longer than any usage frame is not held")
	require.Equal(t, "y", string(f.filter([]byte("y"), false)))
	require.Equal(t, "z\n\n"+usageStreamDone, string(f.filter([]byte("z\n\n"+usageStreamFrame+usageStreamDone), true)))
}

// A line held across many chunks must not be re-copied on every chunk: the
// held buffer keeps its spare capacity, so allocations stay logarithmic in the
// number of chunks rather than one per chunk.
func TestUsageFrameFilterHoldsLineWithoutCopyingPerChunk(t *testing.T) {
	const chunks = 200
	piece := []byte("xxxxxxxxxxxxxxxxxxxx")
	allocs := testing.AllocsPerRun(5, func() {
		var f usageFrameFilter
		for range chunks {
			f.filter(piece, false)
		}
	})
	require.Less(t, allocs, float64(chunks/4), "a held line was re-copied on every chunk")
}

func TestDropRequestedUsageFrame(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		name        string
		requested   bool
		contentType string
		want        string
	}{
		{"requested on an event stream", true, "text/event-stream; charset=utf-8", usageStreamWant},
		{"not requested", false, "text/event-stream", usageStream},
		{"requested on a JSON reply", true, "application/json", usageStream},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reqCtx := &RequestContext{
				StreamUsageRequested: tc.requested,
				Response:             &Response{Headers: map[string]string{reqcommon.HeaderContentType: tc.contentType}},
			}
			require.Equal(t, tc.want, string(reqCtx.dropRequestedUsageFrame([]byte(usageStream), true)))
		})
	}
}

func TestCompleteSSELines(t *testing.T) {
	t.Parallel()

	oversized := strings.Repeat("x", maxSSELineBytes)
	tests := []struct {
		name   string
		chunks []string
		want   []string // parser input per chunk
	}{
		{
			name:   "partial line carried to the next chunk",
			chunks: []string{"a\nb", "c", "d\ne", "f"},
			want:   []string{"a\n", "", "bcd\n", "ef"},
		},
		{
			name:   "final chunk returned whole with the carry",
			chunks: []string{"a\nb", "c\nd"},
			want:   []string{"a\n", "bc\nd"},
		},
		{
			name:   "oversized line dropped up to its newline",
			chunks: []string{"a\n" + oversized, "x", "tail\nb\n", "c"},
			want:   []string{"a\n", "", "b\n", "c"},
		},
		{
			name:   "oversized tail in one chunk dropped up to its newline",
			chunks: []string{"a\n" + oversized + "x", "tail\nb\n", "c"},
			want:   []string{"a\n", "b\n", "c"},
		},
		{
			name:   "oversized complete line dropped without skipping the next chunk",
			chunks: []string{"a\n" + oversized + "x\n", "b\n"},
			want:   []string{"a\n", "b\n"},
		},
		{
			name:   "short lines over the cap in total kept",
			chunks: []string{strings.Repeat(strings.Repeat("y", 1023)+"\n", 5000), "b\n"},
			want:   []string{strings.Repeat(strings.Repeat("y", 1023)+"\n", 5000), "b\n"},
		},
		{
			name:   "oversized last line at end of stream dropped",
			chunks: []string{"a\n" + oversized, "x"},
			want:   []string{"a\n", ""},
		},
		{
			name:   "oversized tail of the final chunk dropped",
			chunks: []string{"a\n", "b\n" + oversized + "x"},
			want:   []string{"a\n", "b\n"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			reqCtx := &RequestContext{}
			for i, chunk := range tc.chunks {
				got := completeSSELines(context.Background(), reqCtx, []byte(chunk), i == len(tc.chunks)-1)
				assert.Equal(t, tc.want[i], string(got), "chunk %d", i)
			}
		})
	}
}

// The Anthropic streaming format reports prompt tokens in message_start and completion
// tokens in a message_delta that reaches the EPP in a later chunk.
func TestHandleResponseBodyModelStreaming_AnthropicUsageAccumulation(t *testing.T) {
	eppmetrics.Register()
	eppmetrics.Reset()
	t.Cleanup(eppmetrics.Reset)

	chunks := [][]byte{
		[]byte(`event: message_start` + "\n" + `data: {"type":"message_start","message":{"usage":{"input_tokens":1000,"cache_read_input_tokens":800}}}` + "\n\n"),
		[]byte(`event: content_block_delta` + "\n" + `data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Hello"}}` + "\n\n"),
		[]byte(`event: message_delta` + "\n" + `data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":200}}` + "\n\n"),
		[]byte(`event: message_stop` + "\n" + `data: {"type":"message_stop"}`),
	}

	server := &StreamingServer{
		parserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{anthropic.NewAnthropicParser()}, logr.Discard()),
		director:       &mockDirector{},
	}
	reqCtx := &RequestContext{
		IncomingModelName: "incoming-model",
		TargetModelName:   "target-model",
		apiSurface:        reqcommon.APITypeMessages.Surface(),
		Request: &Request{
			Headers: map[string]string{
				":path": "/v1/messages",
			},
		},
		Response: &Response{
			Headers: map[string]string{
				"content-type": "text/event-stream",
			},
		},
		SchedulingRequest: &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
	}

	ctx := logutil.NewTestLoggerIntoContext(context.Background())
	for i, chunk := range chunks {
		server.HandleResponseBody(ctx, reqCtx, chunk, i == len(chunks)-1)
	}

	// 1000 uncached plus 800 read from the cache.
	wantUsage := fwkrequest.Usage{
		PromptTokens:       1800,
		CompletionTokens:   200,
		TotalTokens:        2000,
		PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 800},
	}
	assert.Equal(t, wantUsage, reqCtx.Usage, "message_delta must not discard the usage reported by message_start")

	labels := map[string]string{
		"model_name":        "incoming-model",
		"target_model_name": "target-model",
		"fairness_id":       reqcommon.DefaultFairnessID,
		"priority":          "0",
		"api_surface":       reqcommon.APITypeMessages.String(),
	}
	// Each token count belongs to one request, so accumulating usage across chunks must not
	// turn into a second observation on the chunk that completes it.
	inputTokens := findHistogramMetric(t, "llm_d_epp_request_input_tokens", labels)
	require.Equal(t, uint64(1), inputTokens.GetSampleCount())
	require.Equal(t, float64(1800), inputTokens.GetSampleSum())

	cachedTokens := findHistogramMetric(t, "llm_d_epp_request_cached_tokens", labels)
	require.Equal(t, uint64(1), cachedTokens.GetSampleCount())
	require.Equal(t, float64(800), cachedTokens.GetSampleSum())

	outputTokens := findHistogramMetric(t, "llm_d_epp_request_output_tokens", labels)
	require.Equal(t, uint64(1), outputTokens.GetSampleCount())
	require.Equal(t, float64(200), outputTokens.GetSampleSum())
}

// Both message_start and message_delta can carry the cumulative input and cache
// counts. The counts belong to one request and must reach the histograms once.
func TestHandleResponseBodyModelStreaming_AnthropicCumulativeUsage(t *testing.T) {
	eppmetrics.Register()
	eppmetrics.Reset()
	t.Cleanup(eppmetrics.Reset)

	chunks := [][]byte{
		[]byte(`event: message_start` + "\n" + `data: {"type":"message_start","message":{"usage":{"input_tokens":1000,"cache_read_input_tokens":800}}}` + "\n\n"),
		[]byte(`event: content_block_delta` + "\n" + `data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Hello"}}` + "\n\n"),
		[]byte(`event: message_delta` + "\n" + `data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":1000,"cache_read_input_tokens":800,"output_tokens":200}}` + "\n\n"),
		[]byte(`event: message_stop` + "\n" + `data: {"type":"message_stop"}`),
	}

	server := &StreamingServer{
		parserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{anthropic.NewAnthropicParser()}, logr.Discard()),
		director:       &mockDirector{},
	}
	reqCtx := &RequestContext{
		IncomingModelName: "incoming-model",
		TargetModelName:   "target-model",
		apiSurface:        reqcommon.APITypeMessages.Surface(),
		Request: &Request{
			Headers: map[string]string{
				":path": "/v1/messages",
			},
		},
		Response: &Response{
			Headers: map[string]string{
				"content-type": "text/event-stream",
			},
		},
		SchedulingRequest: &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
	}

	ctx := logutil.NewTestLoggerIntoContext(context.Background())
	for i, chunk := range chunks {
		server.HandleResponseBody(ctx, reqCtx, chunk, i == len(chunks)-1)
	}

	wantUsage := fwkrequest.Usage{
		PromptTokens:       1800,
		CompletionTokens:   200,
		TotalTokens:        2000,
		PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 800},
	}
	assert.Equal(t, wantUsage, reqCtx.Usage)

	labels := map[string]string{
		"model_name":        "incoming-model",
		"target_model_name": "target-model",
		"fairness_id":       reqcommon.DefaultFairnessID,
		"priority":          "0",
		"api_surface":       reqcommon.APITypeMessages.String(),
	}
	inputTokens := findHistogramMetric(t, "llm_d_epp_request_input_tokens", labels)
	require.Equal(t, uint64(1), inputTokens.GetSampleCount())
	require.Equal(t, float64(1800), inputTokens.GetSampleSum())

	cachedTokens := findHistogramMetric(t, "llm_d_epp_request_cached_tokens", labels)
	require.Equal(t, uint64(1), cachedTokens.GetSampleCount())
	require.Equal(t, float64(800), cachedTokens.GetSampleSum())

	outputTokens := findHistogramMetric(t, "llm_d_epp_request_output_tokens", labels)
	require.Equal(t, uint64(1), outputTokens.GetSampleCount())
	require.Equal(t, float64(200), outputTokens.GetSampleSum())
}

// A stream that never reaches end of stream records no token counts. The usage
// parsed so far still accumulates on the request context for the response record.
func TestHandleResponseBodyModelStreaming_IncompleteStreamRecordsNoTokens(t *testing.T) {
	eppmetrics.Register()
	eppmetrics.Reset()
	t.Cleanup(eppmetrics.Reset)

	chunks := [][]byte{
		[]byte(`event: message_start` + "\n" + `data: {"type":"message_start","message":{"usage":{"input_tokens":1000,"cache_read_input_tokens":800}}}` + "\n\n"),
		[]byte(`event: content_block_delta` + "\n" + `data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Hello"}}` + "\n\n"),
	}

	server := &StreamingServer{
		parserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{anthropic.NewAnthropicParser()}, logr.Discard()),
		director:       &mockDirector{},
	}
	reqCtx := &RequestContext{
		IncomingModelName: "incoming-model",
		TargetModelName:   "target-model",
		Request: &Request{
			Headers: map[string]string{
				":path": "/v1/messages",
			},
		},
		Response: &Response{
			Headers: map[string]string{
				"content-type": "text/event-stream",
			},
		},
		SchedulingRequest: &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
	}

	ctx := logutil.NewTestLoggerIntoContext(context.Background())
	for _, chunk := range chunks {
		server.HandleResponseBody(ctx, reqCtx, chunk, false)
	}

	assert.Equal(t, 1800, reqCtx.Usage.PromptTokens)

	labels := map[string]string{
		"model_name":        "incoming-model",
		"target_model_name": "target-model",
		"fairness_id":       reqcommon.DefaultFairnessID,
		"priority":          "0",
	}
	assert.Zero(t, histogramSampleCount(t, "llm_d_epp_request_input_tokens", labels))
	assert.Zero(t, histogramSampleCount(t, "llm_d_epp_request_cached_tokens", labels))
	assert.Zero(t, histogramSampleCount(t, "llm_d_epp_request_output_tokens", labels))
}

func TestHandleResponseBodyRecordsUsageAndTTFTOnRequestSpan(t *testing.T) {
	usageChunk := `data: {"usage":{"prompt_tokens":100,"completion_tokens":10,"total_tokens":110,"prompt_tokens_details":{"cached_tokens":64}}}` + "\n"
	tests := []struct {
		name      string
		chunks    []string
		streaming bool
		endStream bool
		wantTTFT  bool
		want      map[attribute.Key]attribute.Value
	}{
		{
			name:      "usage with cached tokens",
			chunks:    []string{`data: {"choices":[{"text":"Hello"}]}` + "\n", usageChunk + `data: [DONE]`},
			streaming: true,
			endStream: true,
			wantTTFT:  true,
			want: map[attribute.Key]attribute.Value{
				semconv.GenAIUsageInputTokensKey:          attribute.IntValue(100),
				semconv.GenAIUsageOutputTokensKey:         attribute.IntValue(10),
				semconv.GenAIUsageCacheReadInputTokensKey: attribute.IntValue(64),
			},
		},
		{
			name:      "no usage reported",
			chunks:    []string{`data: {"choices":[{"text":"Hello"}]}` + "\n", `data: [DONE]`},
			streaming: true,
			endStream: true,
			wantTTFT:  true,
			want:      map[attribute.Key]attribute.Value{},
		},
		{
			name:      "usage without cache details",
			chunks:    []string{`data: {"usage":{"prompt_tokens":100,"completion_tokens":10,"total_tokens":110}}` + "\n" + `data: [DONE]`},
			streaming: true,
			endStream: true,
			wantTTFT:  true,
			want: map[attribute.Key]attribute.Value{
				semconv.GenAIUsageInputTokensKey:  attribute.IntValue(100),
				semconv.GenAIUsageOutputTokensKey: attribute.IntValue(10),
			},
		},
		{
			name:      "zero cached tokens reported",
			chunks:    []string{`data: {"usage":{"prompt_tokens":100,"completion_tokens":10,"total_tokens":110,"prompt_tokens_details":{"cached_tokens":0}}}` + "\n" + `data: [DONE]`},
			streaming: true,
			endStream: true,
			wantTTFT:  true,
			want: map[attribute.Key]attribute.Value{
				semconv.GenAIUsageInputTokensKey:          attribute.IntValue(100),
				semconv.GenAIUsageOutputTokensKey:         attribute.IntValue(10),
				semconv.GenAIUsageCacheReadInputTokensKey: attribute.IntValue(0),
			},
		},
		{
			name:      "stream does not reach its end",
			chunks:    []string{usageChunk},
			streaming: true,
			endStream: false,
			want:      map[attribute.Key]attribute.Value{},
		},
		{
			name:      "stream ends without body bytes",
			chunks:    []string{""},
			streaming: true,
			endStream: true,
			want:      map[attribute.Key]attribute.Value{},
		},
		{
			// The first chunk of a non-streaming response is the whole response.
			name:      "non-streaming response",
			chunks:    []string{`{"choices":[{"text":"Hello"}],"usage":{"prompt_tokens":100,"completion_tokens":10,"total_tokens":110}}`},
			endStream: true,
			want: map[attribute.Key]attribute.Value{
				semconv.GenAIUsageInputTokensKey:  attribute.IntValue(100),
				semconv.GenAIUsageOutputTokensKey: attribute.IntValue(10),
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			recorder := tracetest.NewSpanRecorder()
			provider := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder))
			t.Cleanup(func() { require.NoError(t, provider.Shutdown(context.Background())) })
			ctx, span := provider.Tracer("test").Start(context.Background(), "request")

			server := &StreamingServer{
				parserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
				director:       &mockDirector{},
			}
			contentType := "application/json"
			if tc.streaming {
				contentType = "text/event-stream"
			}
			reqCtx := &RequestContext{
				RequestReceivedTimestamp: time.Now().Add(-time.Second),
				ModelServerStreaming:     tc.streaming,
				Response: &Response{
					Headers: map[string]string{"content-type": contentType},
				},
				SchedulingRequest: &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
			}
			for i, chunk := range tc.chunks {
				server.HandleResponseBody(ctx, reqCtx, []byte(chunk), tc.endStream && i == len(tc.chunks)-1)
			}
			span.End()

			require.Len(t, recorder.Ended(), 1)
			got := map[attribute.Key]attribute.Value{}
			var ttft attribute.Value
			for _, kv := range recorder.Ended()[0].Attributes() {
				if kv.Key == semconv.LLMDEPPTTFTMsKey {
					ttft = kv.Value
					continue
				}
				got[kv.Key] = kv.Value
			}
			assert.Equal(t, tc.want, got)
			if tc.wantTTFT {
				wantTTFT := float64(reqCtx.FirstTokenTimestamp.Sub(reqCtx.RequestReceivedTimestamp)) / float64(time.Millisecond)
				assert.Equal(t, attribute.FLOAT64, ttft.Type())
				assert.InDelta(t, wantTTFT, ttft.AsFloat64(), 1e-6)
			} else {
				assert.Equal(t, attribute.EMPTY, ttft.Type(), "unexpected TTFT")
			}
		})
	}
}

func TestGenerateResponseHeaders_Sanitization(t *testing.T) {
	server := &StreamingServer{}
	reqCtx := &RequestContext{
		Response: &Response{
			Headers: map[string]string{
				"x-backend-server":              "vllm-v0.6.3",                 // should passthrough
				metadata.ObjectiveKey:           "sensitive-objective-id",      // should be stripped
				metadata.OldObjectiveKey:        "old-sensitive-objective-id",  // should be stripped
				metadata.DestinationEndpointKey: "10.2.0.5:8080",               // should be stripped
				"content-length":                "500",                         // should be stripped
				"x-llm-d-peer-topology":         "host=node12,zone=us-east1-a", // stamped by topology-stamp-handler, must reach the coordinator
				errcommon.RetryAfterHeaderKey:   "5",                           // upstream model-server Retry-After must pass through unchanged
			},
		},
	}

	results := server.generateResponseHeaders(reqCtx)

	gotHeaders := make(map[string]string)
	for _, h := range results {
		gotHeaders[h.Header.Key] = string(h.Header.RawValue)
	}

	assert.Contains(t, gotHeaders, "x-backend-server")
	assert.Contains(t, gotHeaders, "x-went-into-resp-headers")
	assert.NotContains(t, gotHeaders, metadata.ObjectiveKey)
	assert.NotContains(t, gotHeaders, metadata.OldObjectiveKey)
	assert.NotContains(t, gotHeaders, metadata.DestinationEndpointKey)
	assert.NotContains(t, gotHeaders, "content-length")
	assert.Equal(t, "host=node12,zone=us-east1-a", gotHeaders["x-llm-d-peer-topology"])
	assert.Equal(t, "5", gotHeaders[errcommon.RetryAfterHeaderKey])
}

func TestGenerateResponseHeaders_FlowQueueDuration(t *testing.T) {
	server := &StreamingServer{}

	tests := []struct {
		name      string
		admitted  bool
		duration  time.Duration
		wantValue string
		wantEmit  bool
	}{
		{
			name:     "not admitted omits header",
			admitted: false,
			wantEmit: false,
		},
		{
			name:      "admitted with zero wait emits 0",
			admitted:  true,
			duration:  500 * time.Microsecond,
			wantValue: "0",
			wantEmit:  true,
		},
		{
			name:      "admitted with measurable wait emits milliseconds",
			admitted:  true,
			duration:  1500 * time.Millisecond,
			wantValue: "1500",
			wantEmit:  true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			reqCtx := &RequestContext{
				FlowControlAdmitted:      tc.admitted,
				FlowControlQueueDuration: tc.duration,
				Response:                 &Response{Headers: map[string]string{}},
			}

			gotHeaders := make(map[string]string)
			for _, h := range server.generateResponseHeaders(reqCtx) {
				gotHeaders[h.Header.Key] = string(h.Header.RawValue)
			}

			if tc.wantEmit {
				assert.Equal(t, tc.wantValue, gotHeaders[metadata.FlowQueueDurationHeaderKey])
			} else {
				assert.NotContains(t, gotHeaders, metadata.FlowQueueDurationHeaderKey)
			}
		})
	}
}

func TestRewriteModelName(t *testing.T) {
	tests := []struct {
		name          string
		body          string
		targetModel   string
		incomingModel string
		want          string
		wantMutated   bool
	}{
		{
			name:          "non-streaming response with model rewrite",
			body:          `{"id":"cmpl-123","model":"vllm-backend-01","choices":[]}`,
			targetModel:   "vllm-backend-01",
			incomingModel: "gpt-4-proxy",
			want:          `{"id":"cmpl-123","model":"gpt-4-proxy","choices":[]}`,
			wantMutated:   true,
		},
		{
			name:          "streaming SSE chunk with model rewrite",
			body:          `data: {"id":"cmpl-123","model":"vllm-backend-01","choices":[]}` + "\n\n",
			targetModel:   "vllm-backend-01",
			incomingModel: "gpt-4-proxy",
			want:          `data: {"id":"cmpl-123","model":"gpt-4-proxy","choices":[]}` + "\n\n",
			wantMutated:   true,
		},
		{
			name:          "no rewrite when names are the same",
			body:          `{"model":"same-model"}`,
			targetModel:   "same-model",
			incomingModel: "same-model",
			want:          `{"model":"same-model"}`,
			wantMutated:   false,
		},
		{
			name:          "no rewrite when target is empty",
			body:          `{"model":"some-model"}`,
			targetModel:   "",
			incomingModel: "gpt-4-proxy",
			want:          `{"model":"some-model"}`,
			wantMutated:   false,
		},
		{
			name:          "no rewrite when incoming is empty",
			body:          `{"model":"some-model"}`,
			targetModel:   "some-model",
			incomingModel: "",
			want:          `{"model":"some-model"}`,
			wantMutated:   false,
		},
		{
			name:          "model field with space after colon",
			body:          `{"model": "vllm-backend-01"}`,
			targetModel:   "vllm-backend-01",
			incomingModel: "gpt-4-proxy",
			want:          `{"model": "gpt-4-proxy"}`,
			wantMutated:   true,
		},
		{
			name:          "body without model field is unchanged",
			body:          `{"id":"cmpl-123","choices":[]}`,
			targetModel:   "vllm-backend-01",
			incomingModel: "gpt-4-proxy",
			want:          `{"id":"cmpl-123","choices":[]}`,
			wantMutated:   false,
		},
		{
			name:          "DONE marker is not affected",
			body:          "data: [DONE]\n",
			targetModel:   "vllm-backend-01",
			incomingModel: "gpt-4-proxy",
			want:          "data: [DONE]\n",
			wantMutated:   false,
		},
		{
			name:          "empty body is unchanged",
			body:          "",
			targetModel:   "vllm-backend-01",
			incomingModel: "gpt-4-proxy",
			want:          "",
			wantMutated:   false,
		},
		{
			name:          "equal-length model rewrite in place",
			body:          `data: {"id":"cmpl-1","model":"vllm-backend-01","choices":[]}` + "\n\n",
			targetModel:   "vllm-backend-01",
			incomingModel: "public-model-01",
			want:          `data: {"id":"cmpl-1","model":"public-model-01","choices":[]}` + "\n\n",
			wantMutated:   true,
		},
		{
			name:          "equal-length multiple occurrences in one chunk",
			body:          `data: {"model":"vllm-backend-01"}` + "\n\n" + `data: {"model":"vllm-backend-01"}` + "\n\n",
			targetModel:   "vllm-backend-01",
			incomingModel: "public-model-01",
			want:          `data: {"model":"public-model-01"}` + "\n\n" + `data: {"model":"public-model-01"}` + "\n\n",
			wantMutated:   true,
		},
		{
			name:          "shorter replacement multiple occurrences in one chunk",
			body:          `data: {"model":"meta-llama/Llama-3.1-8B-Instruct"}` + "\n\n" + `data: {"model":"meta-llama/Llama-3.1-8B-Instruct"}` + "\n\n",
			targetModel:   "meta-llama/Llama-3.1-8B-Instruct",
			incomingModel: "llama-8b",
			want:          `data: {"model":"llama-8b"}` + "\n\n" + `data: {"model":"llama-8b"}` + "\n\n",
			wantMutated:   true,
		},
		{
			name:          "longer replacement multiple occurrences in one chunk",
			body:          `data: {"model":"llama-8b"}` + "\n\n" + `data: {"model":"llama-8b"}` + "\n\n",
			targetModel:   "llama-8b",
			incomingModel: "meta-llama/Llama-3.1-8B-Instruct",
			want:          `data: {"model":"meta-llama/Llama-3.1-8B-Instruct"}` + "\n\n" + `data: {"model":"meta-llama/Llama-3.1-8B-Instruct"}` + "\n\n",
			wantMutated:   true,
		},
		{
			name:          "spaced model field multiple occurrences",
			body:          `data: {"model": "vllm-backend-01"}` + "\n\n" + `data: {"model": "vllm-backend-01"}` + "\n\n",
			targetModel:   "vllm-backend-01",
			incomingModel: "gpt-4-proxy",
			want:          `data: {"model": "gpt-4-proxy"}` + "\n\n" + `data: {"model": "gpt-4-proxy"}` + "\n\n",
			wantMutated:   true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			reqCtx := &RequestContext{
				TargetModelName:   tc.targetModel,
				IncomingModelName: tc.incomingModel,
			}
			got, mutated := reqCtx.rewriteModelName([]byte(tc.body))
			assert.Equal(t, tc.want, string(got))
			assert.Equal(t, tc.wantMutated, mutated)
		})
	}
}

func TestRewriteModelName_ReusesStateAcrossChunks(t *testing.T) {
	reqCtx := &RequestContext{
		TargetModelName:   "vllm-backend-01",
		IncomingModelName: "gpt-4-proxy",
	}

	chunks := []struct {
		in          string
		want        string
		wantMutated bool
	}{
		{
			in:          `data: {"id":"1","model":"vllm-backend-01","choices":[{"delta":{"content":"a"}}]}` + "\n\n",
			want:        `data: {"id":"1","model":"gpt-4-proxy","choices":[{"delta":{"content":"a"}}]}` + "\n\n",
			wantMutated: true,
		},
		{
			in:          `data: {"id":"2","model":"vllm-backend-01","choices":[{"delta":{"content":"longer text payload in chunk two"}}]}` + "\n\n",
			want:        `data: {"id":"2","model":"gpt-4-proxy","choices":[{"delta":{"content":"longer text payload in chunk two"}}]}` + "\n\n",
			wantMutated: true,
		},
		{
			in:          "data: [DONE]\n\n",
			want:        "data: [DONE]\n\n",
			wantMutated: false,
		},
	}
	for _, chunk := range chunks {
		got, mutated := reqCtx.rewriteModelName([]byte(chunk.in))
		assert.Equal(t, chunk.want, string(got))
		assert.Equal(t, chunk.wantMutated, mutated)
	}

	// Updating the model names refreshes the cached needles.
	reqCtx.TargetModelName = "model-a"
	reqCtx.IncomingModelName = "model-b"
	in := []byte(`{"model":"model-a"}`)
	got, mutated := reqCtx.rewriteModelName(in)
	assert.True(t, mutated)
	assert.Equal(t, `{"model":"model-b"}`, string(got))
	assert.Equal(t, &in[0], &got[0], "equal-length rewrite should mutate in place")
}

func TestRewriteModelName_Allocs(t *testing.T) {
	equalLenBody := []byte(`data: {"id":"chatcmpl-1","model":"vllm-backend-01","choices":[{"index":0,"delta":{"content":"token"}}],"usage":null}` + "\n\n")
	cases := []struct {
		name          string
		body          []byte
		targetModel   string
		incomingModel string
		contentType   string
		wantMutated   bool
	}{
		{
			name:          "equal_length",
			body:          equalLenBody,
			targetModel:   "vllm-backend-01",
			incomingModel: "public-model-01",
			wantMutated:   true,
		},
		{
			name:          "shorter",
			body:          []byte(`data: {"id":"chatcmpl-1","model":"meta-llama/Llama-3.1-8B-Instruct","choices":[{"index":0,"delta":{"content":"token"}}],"usage":null}` + "\n\n"),
			targetModel:   "meta-llama/Llama-3.1-8B-Instruct",
			incomingModel: "llama-8b",
			wantMutated:   true,
		},
		{
			name:          "longer",
			body:          []byte(`data: {"id":"chatcmpl-1","model":"llama-8b","choices":[{"index":0,"delta":{"content":"token"}}],"usage":null}` + "\n\n"),
			targetModel:   "llama-8b",
			incomingModel: "meta-llama/Llama-3.1-8B-Instruct",
			wantMutated:   true,
		},
		{
			name:          "spaced",
			body:          []byte(`data: {"id": "chatcmpl-1", "model": "meta-llama/Llama-3.1-8B-Instruct", "choices": [{"delta": {"content": "token"}}]}` + "\n\n"),
			targetModel:   "meta-llama/Llama-3.1-8B-Instruct",
			incomingModel: "llama-8b",
			wantMutated:   true,
		},
		{
			name:          "no_match",
			body:          []byte("data: [DONE]\n\n"),
			targetModel:   "meta-llama/Llama-3.1-8B-Instruct",
			incomingModel: "llama-8b",
			wantMutated:   false,
		},
		{
			name:          "same_model",
			body:          []byte(`data: {"id":"chatcmpl-1","model":"meta-llama/Llama-3.1-8B-Instruct","choices":[]}` + "\n\n"),
			targetModel:   "meta-llama/Llama-3.1-8B-Instruct",
			incomingModel: "meta-llama/Llama-3.1-8B-Instruct",
			wantMutated:   false,
		},
		{
			name:          "content_type_json_with_charset",
			body:          equalLenBody,
			targetModel:   "vllm-backend-01",
			incomingModel: "public-model-01",
			contentType:   "application/json; charset=utf-8",
			wantMutated:   true,
		},
		{
			name:          "content_type_uppercase_json",
			body:          equalLenBody,
			targetModel:   "vllm-backend-01",
			incomingModel: "public-model-01",
			contentType:   "APPLICATION/JSON",
			wantMutated:   true,
		},
		{
			name:          "content_type_event_stream",
			body:          equalLenBody,
			targetModel:   "vllm-backend-01",
			incomingModel: "public-model-01",
			contentType:   "text/event-stream; charset=utf-8",
			wantMutated:   true,
		},
		{
			name:          "content_type_uppercase_problem_json",
			body:          equalLenBody,
			targetModel:   "vllm-backend-01",
			incomingModel: "public-model-01",
			contentType:   "Application/Problem+JSON",
			wantMutated:   true,
		},
		{
			name:          "content_type_grpc_skipped",
			body:          equalLenBody,
			targetModel:   "vllm-backend-01",
			incomingModel: "public-model-01",
			contentType:   grpcframe.MediaType,
			wantMutated:   false,
		},
		{
			name:          "content_type_uppercase_grpc_skipped",
			body:          equalLenBody,
			targetModel:   "vllm-backend-01",
			incomingModel: "public-model-01",
			contentType:   "APPLICATION/GRPC+PROTO",
			wantMutated:   false,
		},
		{
			name:          "content_type_uppercase_audio_skipped",
			body:          equalLenBody,
			targetModel:   "vllm-backend-01",
			incomingModel: "public-model-01",
			contentType:   "Audio/PCM",
			wantMutated:   false,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			reqCtx := &RequestContext{
				TargetModelName:   tc.targetModel,
				IncomingModelName: tc.incomingModel,
			}
			if tc.contentType != "" {
				reqCtx.Response = &Response{Headers: map[string]string{reqcommon.HeaderContentType: tc.contentType}}
			}
			work := make([]byte, len(tc.body))
			copy(work, tc.body)
			_, mutated := reqCtx.rewriteModelName(work)
			require.Equal(t, tc.wantMutated, mutated)

			allocs := testing.AllocsPerRun(100, func() {
				copy(work, tc.body)
				_, _ = reqCtx.rewriteModelName(work)
			})
			assert.Zero(t, allocs, "steady-state chunk rewrite should not allocate")
		})
	}

	t.Run("first_chunk_with_precomputed_needles", func(t *testing.T) {
		body := []byte(`data: {"id":"chatcmpl-1","model":"llama-8b","choices":[{"delta":{"content":"token"}}]}` + "\n\n")
		var rewriter modelNameRewriter
		rewriter.init("llama-8b", "meta-llama/Llama-3.1-8B-Instruct")
		allocs := testing.AllocsPerRun(100, func() {
			rewriter.buf = nil
			_, _ = rewriter.rewrite(body, "llama-8b", "meta-llama/Llama-3.1-8B-Instruct")
		})
		assert.LessOrEqual(t, allocs, float64(1), "first differing-length chunk should allocate at most the output buffer")
	})
}

func TestRewriteModelName_ContentTypes(t *testing.T) {
	t.Parallel()
	const (
		target   = "llama-canary"
		incoming = "llama"
		body     = `{"model":"llama-canary"}`
		rewrote  = `{"model":"llama"}`
	)

	type headerCase struct {
		name       string
		reqCT      string
		respCT     string
		respEnc    string
		grpcStatus string
	}
	newReqCtx := func(tc headerCase) *RequestContext {
		respHeaders := map[string]string{reqcommon.HeaderContentType: tc.respCT}
		if tc.respEnc != "" {
			respHeaders["content-encoding"] = tc.respEnc
		}
		reqCtx := &RequestContext{
			TargetModelName:    target,
			IncomingModelName:  incoming,
			ResponseGRPCStatus: tc.grpcStatus,
			Response:           &Response{Headers: respHeaders},
		}
		if tc.reqCT != "" {
			reqCtx.Request = &Request{Headers: map[string]string{reqcommon.HeaderContentType: tc.reqCT}}
		}
		return reqCtx
	}

	rewritable := []headerCase{
		{name: "empty_content_type", respCT: ""},
		{name: "empty_resp_on_json_request", reqCT: reqcommon.ContentTypeJSON, respCT: ""},
		{name: "application_json", respCT: reqcommon.ContentTypeJSON},
		{name: "application_json_charset", respCT: "application/json; charset=utf-8"},
		{name: "application_json_whitespace", respCT: " application/json ; charset=utf-8"},
		{name: "application_json_uppercase", respCT: "APPLICATION/JSON"},
		{name: "application_json_identity_encoding", respCT: reqcommon.ContentTypeJSON, respEnc: "identity"},
		{name: "text_event_stream", respCT: reqcommon.MediaTypeEventStream},
		{name: "text_event_stream_charset", respCT: "text/event-stream; charset=utf-8"},
		{name: "problem_json", respCT: "application/problem+json"},
		{name: "problem_json_uppercase_suffix", respCT: "application/problem+JSON"},
		{name: "vnd_json_with_param", respCT: "application/vnd.api+json; charset=utf-8"},
	}

	for _, tc := range rewritable {
		t.Run("rewrites_"+tc.name, func(t *testing.T) {
			t.Parallel()
			reqCtx := newReqCtx(tc)

			got, mutated := reqCtx.rewriteModelName([]byte(body))
			assert.True(t, mutated)
			assert.Equal(t, rewrote, string(got))

			streamed := reqCtx.rewriteStreamedModelName([]byte(body+`"`), false)
			assert.Equal(t, rewrote, string(streamed))
			assert.Equal(t, `"`, string(reqCtx.modelNameRewriteCarry))
		})
	}

	skipped := []headerCase{
		{name: "grpc", respCT: grpcframe.MediaType},
		{name: "grpc_proto", respCT: grpcframe.MediaType + "+proto"},
		{name: "grpc_json", respCT: grpcframe.MediaType + "+json"},
		{name: "grpc_json_with_param", respCT: "application/grpc+json; charset=utf-8"},
		{name: "grpc_uppercase", respCT: "APPLICATION/GRPC"},
		{name: "grpc_web_json", respCT: "application/grpc-web+json"},
		{name: "grpc_web_text_json", respCT: "application/grpc-web-text+json"},
		{name: "connect_json", respCT: "application/connect+json"},
		{name: "empty_resp_on_grpc_request", reqCT: grpcframe.MediaType, respCT: ""},
		{name: "empty_resp_with_grpc_status", respCT: "", grpcStatus: grpcframe.StatusOK},
		{name: "json_with_gzip_encoding", respCT: reqcommon.ContentTypeJSON, respEnc: "gzip"},
		{name: "event_stream_with_br_encoding", respCT: reqcommon.MediaTypeEventStream, respEnc: "br"},
		{name: "malformed_empty_subtype_json", respCT: "application/+json"},
		{name: "malformed_bare_plus_json", respCT: "+json"},
		{name: "malformed_empty_type_json", respCT: "/a+json"},
		{name: "audio_mpeg", respCT: "audio/mpeg"},
		{name: "video_mp4", respCT: "video/mp4"},
		{name: "octet_stream", respCT: "application/octet-stream"},
		{name: "text_plain", respCT: "text/plain; charset=utf-8"},
		{name: "text_vtt", respCT: "text/vtt"},
		{name: "subrip", respCT: "application/x-subrip"},
	}

	for _, tc := range skipped {
		t.Run("skips_"+tc.name, func(t *testing.T) {
			t.Parallel()
			reqCtx := newReqCtx(tc)

			got, mutated := reqCtx.rewriteModelName([]byte(body))
			assert.False(t, mutated)
			assert.Equal(t, body, string(got))

			chunk := []byte(body + `"`)
			streamed := reqCtx.rewriteStreamedModelName(chunk, false)
			assert.Equal(t, string(chunk), string(streamed))
			assert.Empty(t, reqCtx.modelNameRewriteCarry)
		})
	}
}

// TestRewriteStreamedModelName drives one streamed response through the rewrite chunk by
// chunk. An occurrence that straddles a chunk boundary is rewritten once it completes,
// and only the bytes that could still become an occurrence are held back, so the test
// asserts each chunk's output rather than the concatenated stream.
func TestRewriteStreamedModelName(t *testing.T) {
	tests := []struct {
		name          string
		targetModel   string
		incomingModel string
		chunks        []string
		want          []string
	}{
		{
			name:          "compact encoding in one chunk",
			targetModel:   "llama-canary",
			incomingModel: "llama",
			chunks:        []string{`{"model":"llama-canary","x":1}`},
			want:          []string{`{"model":"llama","x":1}`},
		},
		{
			name:          "spaced encoding in one chunk",
			targetModel:   "llama-canary",
			incomingModel: "llama",
			chunks:        []string{`{"model": "llama-canary","x":1}`},
			want:          []string{`{"model": "llama","x":1}`},
		},
		{
			name:          "compact occurrence split inside the model name",
			targetModel:   "llama-canary",
			incomingModel: "llama",
			chunks:        []string{`{"model":"llama-`, `canary","x":1}`},
			want:          []string{`{`, `"model":"llama","x":1}`},
		},
		{
			name:          "spaced occurrence split inside the model name",
			targetModel:   "llama-canary",
			incomingModel: "llama",
			chunks:        []string{`{"model": "llama-`, `canary","x":1}`},
			want:          []string{`{`, `"model": "llama","x":1}`},
		},
		{
			name:          "carry held across two boundaries",
			targetModel:   "llama-canary",
			incomingModel: "llama",
			chunks:        []string{`{"model":`, `"llama-`, `canary","x":1}`},
			want:          []string{`{`, ``, `"model":"llama","x":1}`},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			reqCtx := &RequestContext{TargetModelName: tc.targetModel, IncomingModelName: tc.incomingModel}
			got := make([]string, len(tc.chunks))
			for i, chunk := range tc.chunks {
				got[i] = string(reqCtx.rewriteStreamedModelName([]byte(chunk), i == len(tc.chunks)-1))
			}
			assert.Equal(t, tc.want, got)
		})
	}

	t.Run("one-byte chunks", func(t *testing.T) {
		const body = `{"model":"llama-canary"}`
		reqCtx := &RequestContext{TargetModelName: "llama-canary", IncomingModelName: "llama"}

		got := make([]string, 0, len(body))
		for i := 0; i < len(body); i++ {
			got = append(got, string(reqCtx.rewriteStreamedModelName([]byte{body[i]}, i == len(body)-1)))
		}

		// The opening brace passes through; the occurrence is then held one byte at a time
		// until its closing quote arrives, which rewrites it and releases all but the
		// quote; the next chunk joins that quote with the closing brace.
		want := append([]string{"{"}, make([]string, len(`"model":"llama-canary`))...)
		want = append(want, `"model":"llama`, `"}`)
		assert.Equal(t, want, got)
	})
}

type modelRewritingDirector struct {
	mockDirector
	incomingModel string
	targetModel   string
}

func (d *modelRewritingDirector) HandleRequest(ctx context.Context, reqCtx *RequestContext, body *fwkrequest.InferenceRequestBody) (*RequestContext, error) {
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
			require.NoError(t, NewStreamingServer(nil, director, registry, 0).Process(srv))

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

func BenchmarkRewriteModelName(b *testing.B) {
	cases := []struct {
		name          string
		body          []byte
		targetModel   string
		incomingModel string
	}{
		{
			name:          "equal_length",
			body:          []byte(`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1740002445,"model":"vllm-backend-01","choices":[{"index":0,"delta":{"content":"token"},"logprobs":null,"finish_reason":null}],"usage":null}` + "\n\n"),
			targetModel:   "vllm-backend-01",
			incomingModel: "public-model-01",
		},
		{
			name:          "shorter",
			body:          []byte(`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1740002445,"model":"meta-llama/Llama-3.1-8B-Instruct","choices":[{"index":0,"delta":{"content":"token"},"logprobs":null,"finish_reason":null}],"usage":null}` + "\n\n"),
			targetModel:   "meta-llama/Llama-3.1-8B-Instruct",
			incomingModel: "llama-8b",
		},
		{
			name:          "longer",
			body:          []byte(`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1740002445,"model":"llama-8b","choices":[{"index":0,"delta":{"content":"token"},"logprobs":null,"finish_reason":null}],"usage":null}` + "\n\n"),
			targetModel:   "llama-8b",
			incomingModel: "meta-llama/Llama-3.1-8B-Instruct",
		},
		{
			name:          "spaced",
			body:          []byte(`data: {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1740002445, "model": "vllm-backend-01", "choices": [{"index": 0, "delta": {"content": "token"}}], "usage": null}` + "\n\n"),
			targetModel:   "vllm-backend-01",
			incomingModel: "gpt-4-proxy",
		},
		{
			name:          "no_match",
			body:          []byte("data: [DONE]\n\n"),
			targetModel:   "vllm-backend-01",
			incomingModel: "gpt-4-proxy",
		},
	}

	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			reqCtx := &RequestContext{
				TargetModelName:   tc.targetModel,
				IncomingModelName: tc.incomingModel,
			}
			work := make([]byte, len(tc.body))
			copy(work, tc.body)
			_, _ = reqCtx.rewriteModelName(work)

			b.ReportAllocs()
			for b.Loop() {
				copy(work, tc.body)
				_, _ = reqCtx.rewriteModelName(work)
			}
		})
	}
}

func TestResponseSizeAccumulation(t *testing.T) {
	ctx := logutil.NewTestLoggerIntoContext(context.Background())

	tests := []struct {
		name             string
		chunks           [][]byte
		wantResponseSize int
	}{
		{
			name:             "single chunk",
			chunks:           [][]byte{[]byte("hello world")},
			wantResponseSize: 11,
		},
		{
			name:             "multiple chunks",
			chunks:           [][]byte{[]byte("chunk1"), []byte("chunk2"), []byte("chunk3")},
			wantResponseSize: 18,
		},
		{
			name:             "empty chunk",
			chunks:           [][]byte{[]byte("")},
			wantResponseSize: 0,
		},
		{
			name:             "mixed chunks with empty",
			chunks:           [][]byte{[]byte("data"), []byte(""), []byte("more")},
			wantResponseSize: 8,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server := &StreamingServer{
				parserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
				director:       &mockDirector{},
			}
			reqCtx := &RequestContext{
				Response: &Response{
					Headers: map[string]string{},
				},
				SchedulingRequest: &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
			}
			for i, chunk := range tt.chunks {
				endOfStream := i == len(tt.chunks)-1
				server.HandleResponseBody(ctx, reqCtx, chunk, endOfStream)
			}
			assert.Equal(t, tt.wantResponseSize, reqCtx.ResponseSize)
		})
	}
}

func TestStreamedEventAccumulation(t *testing.T) {
	ctx := logutil.NewTestLoggerIntoContext(context.Background())

	tests := []struct {
		name               string
		headers            map[string]string
		chunks             [][]byte
		wantStreamedEvents int
	}{
		{
			name:    "events accumulate across chunks",
			headers: map[string]string{"content-type": "text/event-stream"},
			chunks: [][]byte{
				[]byte(`data: {"choices":[{"text":"He"}]}` + "\n" + `data: {"choices":[{"text":"llo"}]}` + "\n"),
				[]byte(`data: {"choices":[{"text":"!"}]}` + "\n" + `data: [DONE]`),
			},
			wantStreamedEvents: 3,
		},
		{
			name:               "a truncated stream keeps the count it reached",
			headers:            map[string]string{"content-type": "text/event-stream"},
			chunks:             [][]byte{[]byte(`data: {"choices":[{"text":"He"}]}` + "\n")},
			wantStreamedEvents: 1,
		},
		{
			name:    "an event cut after the prefix at a chunk boundary counts once",
			headers: map[string]string{"content-type": "text/event-stream"},
			chunks: [][]byte{
				[]byte(`data: {"choices":[{"text":"He"}]}` + "\n" + `data: {"cho`),
				[]byte(`ices":[{"text":"llo"}]}` + "\n" + `data: [DONE]`),
			},
			wantStreamedEvents: 2,
		},
		{
			name:               "a non-streamed response counts nothing",
			headers:            map[string]string{"content-type": "application/json"},
			chunks:             [][]byte{[]byte(body)},
			wantStreamedEvents: 0,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server := &StreamingServer{
				parserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
				director:       &mockDirector{},
			}
			reqCtx := &RequestContext{
				Response:          &Response{Headers: tt.headers},
				SchedulingRequest: &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
			}
			for i, chunk := range tt.chunks {
				server.HandleResponseBody(ctx, reqCtx, chunk, i == len(tt.chunks)-1)
			}
			assert.Equal(t, tt.wantStreamedEvents, reqCtx.StreamedEvents)
		})
	}
}

// TestGenerateResponseBodyResponses_DynamicMetadata verifies that DynamicMetadata is attached
// to the last ProcessingResponse chunk and not to earlier chunks. This is a regression test for
// the bug where the metadata was computed by plugins but silently dropped before reaching Envoy.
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
			name:            "metadata attached to last chunk when provided",
			body:            []byte(`{"result":"ok"}`),
			dynamicMetadata: meta,
			wantMetaOnLast:  true,
		},
		{
			name:            "no metadata when nil",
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

			// Earlier chunks must never carry metadata.
			for i, r := range responses[:len(responses)-1] {
				assert.Nil(t, r.DynamicMetadata, "chunk %d should not have DynamicMetadata", i)
			}
		})
	}
}

// BenchmarkObserveToolCallingResponse includes span creation, response observation,
// deferred response finalization, detector cleanup, and span completion. Providers
// have no exporters; the benchmark measures local work for one complete response.
func BenchmarkObserveToolCallingResponse(b *testing.B) {
	ctx := context.Background()
	recording := sdktrace.NewTracerProvider(sdktrace.WithSampler(sdktrace.AlwaysSample()))
	unsampled := sdktrace.NewTracerProvider(sdktrace.WithSampler(sdktrace.NeverSample()))
	b.Cleanup(func() {
		if err := recording.Shutdown(ctx); err != nil {
			b.Fatal(err)
		}
		if err := unsampled.Shutdown(ctx); err != nil {
			b.Fatal(err)
		}
	})

	for _, size := range []int{1024, 64 * 1024} {
		padding := strings.Repeat("x", size)
		for _, api := range []struct {
			surface reqcommon.APIType
			json    string
			sse     string
		}{
			{
				surface: reqcommon.APITypeChatCompletions,
				json:    `{"choices":[{"message":{"content":"` + padding + `","tool_calls":[{"id":"call_1","type":"function","function":{"name":"sentinel_name","arguments":"{}"}}]}}]}`,
				sse:     "data: " + `{"choices":[{"delta":{"content":"` + padding + `"}}]}` + "\n\ndata: " + `{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"sentinel_name","arguments":"{}"}}]}}]}` + "\n\n",
			},
			{
				surface: reqcommon.APITypeMessages,
				json:    `{"content":[{"type":"text","text":"` + padding + `"},{"type":"tool_use","id":"call_1","name":"sentinel_name","input":{}}]}`,
				sse:     "event: content_block_delta\ndata: " + `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"` + padding + `"}}` + "\n\nevent: content_block_start\ndata: " + `{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"call_1","name":"sentinel_name","input":{}}}` + "\n\n",
			},
		} {
			for _, mode := range []struct {
				name        string
				body        []byte
				eventStream bool
			}{
				{name: "JSON", body: []byte(api.json)},
				{name: "SSE", body: []byte(api.sse), eventStream: true},
			} {
				chunks := [][]byte{mode.body}
				if mode.eventStream {
					chunks = nil
					for offset := 0; offset < len(mode.body); offset += 128 {
						chunks = append(chunks, mode.body[offset:min(offset+128, len(mode.body))])
					}
				}
				detector, err := toolcalling.NewResponseDetector(api.surface, mode.eventStream)
				if err != nil {
					b.Fatal(err)
				}
				for i, chunk := range chunks {
					if found := detector.Observe(chunk, i == len(chunks)-1); i == len(chunks)-1 && !found {
						b.Fatal("benchmark response must contain a detectable tool call")
					}
				}
				for _, tracing := range []struct {
					name     string
					provider trace.TracerProvider
				}{
					{name: "disabled", provider: noop.NewTracerProvider()},
					{name: "unsampled", provider: unsampled},
					{name: "recording", provider: recording},
				} {
					for _, toolRequest := range []bool{false, true} {
						request := "non_tool"
						if toolRequest {
							request = "tool"
						}
						b.Run(fmt.Sprintf("%s/%s/%d/%s/%s", api.surface, mode.name, size, tracing.name, request), func(b *testing.B) {
							tracer := tracing.provider.Tracer("benchmark")
							b.ReportAllocs()
							for b.Loop() {
								_, span := tracer.Start(ctx, "request")
								reqCtx := &RequestContext{
									toolCallingSurface:             api.surface,
									toolCallingRequest:             toolRequest,
									toolCallingResponseEventStream: mode.eventStream,
								}
								for i, chunk := range chunks {
									reqCtx.observeToolCallingResponse(chunk, i == len(chunks)-1, false, span)
									reqCtx.observeToolCallingResponse(chunk, i == len(chunks)-1, true, span)
								}
								reqCtx.responseComplete, reqCtx.toolCallingForwardedComplete = true, true
								reqCtx.recordToolCallingResponse(span)
								reqCtx.clearToolCallingResponseDetectors()
								span.End()
							}
						})
					}
				}
			}
		}
	}
}

// TestUsageFinalEventWins asserts the recorded usage is the final usage event
// of the stream, even when an ext_proc boundary falls inside a usage line.
func TestUsageFinalEventWins(t *testing.T) {
	hdr := map[string]string{"content-type": "text/event-stream"}
	usageLine := func(c int) string {
		return fmt.Sprintf("data: {\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":%d,\"total_tokens\":%d}}\n", c, 5+c)
	}

	server := &StreamingServer{
		parserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
		director:       &mockDirector{},
	}
	reqCtx := &RequestContext{
		Response:          &Response{Headers: hdr},
		SchedulingRequest: &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
	}
	chunks := []string{
		usageLine(1) + `data: {"usage":{"prompt_tokens":5,"completion_to`,
		`kens":2,"total_tokens":7}}` + "\n" + usageLine(3),
	}
	for i, c := range chunks {
		server.HandleResponseBody(context.Background(), reqCtx, []byte(c), i == len(chunks)-1)
	}

	assert.Equal(t, 3, reqCtx.Usage.CompletionTokens, "the final usage event must win")
	assert.Equal(t, 8, reqCtx.Usage.TotalTokens)
}

// TestCapAppliesToWholeLine asserts maxSSELineBytes bounds every line,
// not only the one carried across chunks.
func TestCapAppliesToWholeLine(t *testing.T) {
	t.Run("oversized line complete in one chunk", func(t *testing.T) {
		reqCtx := &RequestContext{}
		got := completeSSELines(context.Background(), reqCtx,
			[]byte(strings.Repeat("x", maxSSELineBytes+1)+"\n"), false)
		assert.Empty(t, got, "a line over the cap must be dropped")
	})

	t.Run("oversized line closed by a later chunk", func(t *testing.T) {
		reqCtx := &RequestContext{}
		completeSSELines(context.Background(), reqCtx, []byte(strings.Repeat("x", maxSSELineBytes-10)), false)
		got := completeSSELines(context.Background(), reqCtx, []byte(strings.Repeat("y", 100)+"\n"), false)
		assert.Empty(t, got, "a line over the cap must be dropped")
	})
}

func TestRequestContextLifecycleAccessors(t *testing.T) {
	first := time.Unix(100, 0)
	complete := time.Unix(105, 0)
	reqCtx := &RequestContext{
		FirstTokenTimestamp:       first,
		ResponseCompleteTimestamp: complete,
		ModelServerStreaming:      true,
	}
	assert.Equal(t, first, reqCtx.FirstTokenTimestamp)
	assert.Equal(t, complete, reqCtx.ResponseCompleteTimestamp)
	assert.True(t, reqCtx.ModelServerStreaming)
}

func TestHandleResponseBody_GRPCFrameCarryAndOversizedSkip(t *testing.T) {
	ctx := logutil.NewTestLoggerIntoContext(context.Background())

	frame1, err := grpcframe.MarshalProto(&sglangapiv1.GenerateStreamItem{
		Item: &sglangapiv1.GenerateStreamItem_Frame{
			Frame: &sglangapiv1.GenerateResponse{
				Text: "Hi",
				MetaInfo: &sglangapiv1.GenerateMetaInfo{
					PromptTokens:     15,
					CompletionTokens: 2,
					CachedTokens:     9,
				},
			},
		},
	})
	require.NoError(t, err)

	frame2, err := grpcframe.MarshalProto(&sglangapiv1.GenerateStreamItem{
		Item: &sglangapiv1.GenerateStreamItem_Frame{
			Frame: &sglangapiv1.GenerateResponse{
				Text: "Hello",
				MetaInfo: &sglangapiv1.GenerateMetaInfo{
					PromptTokens:     15,
					CompletionTokens: 6,
					CachedTokens:     9,
					FinishReason: &sglangapiv1.FinishReason{
						Kind: &sglangapiv1.FinishReason_Length{
							Length: &sglangapiv1.FinishLength{Length: proto.Uint64(6)},
						},
					},
				},
			},
		},
	})
	require.NoError(t, err)

	t.Run("frames split across header and payload boundaries", func(t *testing.T) {
		server := &StreamingServer{
			parserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{sglanggrpc.NewSGLangGRPCParser()}, logr.Discard()),
			director:       &mockDirector{},
		}
		combined := append(append([]byte{}, frame1...), frame2...)
		reqCtx := &RequestContext{
			Request:              &Request{Headers: map[string]string{":path": sglangapiv1.SglangService_Generate_FullMethodName}},
			Response:             &Response{Headers: map[string]string{reqcommon.HeaderContentType: grpcframe.MediaType + "+proto"}},
			SchedulingRequest:    &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
			ModelServerStreaming: true,
		}
		// Cut inside the 5-byte header of frame1, then inside frame2's payload, then finish on trailer.
		cut1 := 3
		cut2 := len(frame1) + 4
		server.HandleResponseBody(ctx, reqCtx, combined[:cut1], false)
		assert.Equal(t, 0, reqCtx.StreamedEvents)
		server.HandleResponseBody(ctx, reqCtx, combined[cut1:cut2], false)
		assert.Equal(t, 1, reqCtx.StreamedEvents)
		server.HandleResponseBody(ctx, reqCtx, combined[cut2:], false)
		assert.Equal(t, 2, reqCtx.StreamedEvents)
		server.HandleResponseBody(ctx, reqCtx, nil, true)

		assert.Equal(t, fwkrequest.Usage{
			PromptTokens:     15,
			CompletionTokens: 6,
			TotalTokens:      21,
			PromptTokenDetails: &fwkrequest.PromptTokenDetails{
				CachedTokens: 9,
			},
		}, reqCtx.Usage)
	})

	t.Run("oversized frame skipped without buffering while preserving subsequent terminal frame", func(t *testing.T) {
		server := &StreamingServer{
			parserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{sglanggrpc.NewSGLangGRPCParser()}, logr.Discard()),
			director:       &mockDirector{},
		}
		reqCtx := &RequestContext{
			Request:              &Request{Headers: map[string]string{":path": sglangapiv1.SglangService_Generate_FullMethodName}},
			Response:             &Response{Headers: map[string]string{reqcommon.HeaderContentType: grpcframe.MediaType}},
			SchedulingRequest:    &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
			ModelServerStreaming: true,
		}
		oversizedLen := uint32(maxGRPCFrameBytes + 32)
		headerAndHead := make([]byte, grpcframe.HeaderLen+16)
		binary.BigEndian.PutUint32(headerAndHead[1:grpcframe.HeaderLen], oversizedLen)

		// First chunk: valid frame1 followed by start of oversized frame.
		server.HandleResponseBody(ctx, reqCtx, append(append([]byte{}, frame1...), headerAndHead...), false)
		assert.Equal(t, 1, reqCtx.StreamedEvents)
		assert.Empty(t, reqCtx.grpcFrameCarry)
		assert.Equal(t, uint64(oversizedLen)-16, reqCtx.grpcFrameSkipRemaining)

		// Second chunk: rest of oversized frame followed by valid terminal frame2.
		secondChunk := append(bytes.Repeat([]byte{0}, int(oversizedLen)-16), frame2...)
		server.HandleResponseBody(ctx, reqCtx, secondChunk, false)
		server.HandleResponseBody(ctx, reqCtx, nil, true)

		assert.Equal(t, 2, reqCtx.StreamedEvents)
		assert.Equal(t, 6, reqCtx.Usage.CompletionTokens)
		assert.Equal(t, 15, reqCtx.Usage.PromptTokens)
	})
}

// The vllm.Inference stream splits usage across frames: prompt_info on the
// start frame and finish_info on the final one. The handler keeps the start
// frame's prompt count when later chunks report none, and leaves the cached
// token details unset until finish_info arrives. The oversized-frame path is
// engine-agnostic and TestHandleResponseBody_GRPCFrameCarryAndOversizedSkip
// covers it.
func TestHandleResponseBody_VllmInferenceSplitFrames(t *testing.T) {
	ctx := logutil.NewTestLoggerIntoContext(context.Background())
	cached9 := uint32(9)
	startFrame := grpctest.Frame(t, &vllmpb.GenerateResponse{
		PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 15},
	})
	deltaFrame := grpctest.Frame(t, &vllmpb.GenerateResponse{
		Outputs: &vllmpb.SequenceOutput{Text: "hey", NumTokens: 1},
	})
	endFrame := grpctest.Frame(t, &vllmpb.GenerateResponse{
		Outputs: &vllmpb.SequenceOutput{
			Text:      "lo",
			NumTokens: 1,
			FinishInfo: &vllmpb.FinishInfo{
				NumOutputTokens: 6,
				FinishReason:    vllmpb.FinishInfo_STOP,
				NumCachedTokens: &cached9,
			},
		},
	})

	server := &StreamingServer{
		parserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{vllminference.NewVllmInferenceParser()}, logr.Discard()),
		director:       &mockDirector{},
	}
	combined := slices.Concat(startFrame, deltaFrame, endFrame)
	reqCtx := &RequestContext{
		Request:              &Request{Headers: map[string]string{":path": vllmpb.Inference_GenerateStream_FullMethodName}},
		Response:             &Response{Headers: map[string]string{reqcommon.HeaderContentType: grpcframe.MediaType}},
		SchedulingRequest:    &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
		ModelServerStreaming: true,
	}

	// Cut inside deltaFrame's header, then inside endFrame's header.
	cut1 := len(startFrame) + 2
	cut2 := len(startFrame) + len(deltaFrame) + 3
	server.HandleResponseBody(ctx, reqCtx, combined[:cut1], false)
	assert.Equal(t, 0, reqCtx.StreamedEvents)
	assert.Equal(t, 15, reqCtx.Usage.PromptTokens)
	assert.Nil(t, reqCtx.Usage.PromptTokenDetails)

	server.HandleResponseBody(ctx, reqCtx, combined[cut1:cut2], false)
	assert.Equal(t, 1, reqCtx.StreamedEvents)

	server.HandleResponseBody(ctx, reqCtx, combined[cut2:], false)
	server.HandleResponseBody(ctx, reqCtx, nil, true)
	assert.Equal(t, 2, reqCtx.StreamedEvents)
	assert.Equal(t, fwkrequest.Usage{
		PromptTokens:     15,
		CompletionTokens: 6,
		TotalTokens:      21,
		PromptTokenDetails: &fwkrequest.PromptTokenDetails{
			CachedTokens: 9,
		},
	}, reqCtx.Usage)
}

// TestGenerateResponseHeaderResponseStripsFailedStage covers the failed-stage
// marker on the response header mutation: the client never sees it, and the
// mutation of a response that carried none stays unchanged.
func TestGenerateResponseHeaderResponseStripsFailedStage(t *testing.T) {
	server := &StreamingServer{}
	setValue := func(mutation *extProcPb.HeaderMutation, key string) (string, bool) {
		for _, header := range mutation.GetSetHeaders() {
			if header.GetHeader().GetKey() == key {
				return string(header.GetHeader().GetRawValue()), true
			}
		}
		return "", false
	}

	withMarker := &RequestContext{Response: &Response{Headers: map[string]string{
		routing.FailedStageHeader: routing.StagePrefill,
		"content-type":            "application/json",
	}}}
	mutation := server.generateResponseHeaderResponse(withMarker).
		GetResponseHeaders().GetResponse().GetHeaderMutation()
	require.Equal(t, []string{routing.FailedStageHeader}, mutation.GetRemoveHeaders())
	_, present := setValue(mutation, routing.FailedStageHeader)
	assert.False(t, present, "the marker must not be re-set")
	value, present := setValue(mutation, "content-type")
	require.True(t, present)
	assert.Equal(t, "application/json", value)

	withoutMarker := &RequestContext{Response: &Response{Headers: map[string]string{
		"content-type": "application/json",
	}}}
	mutation = server.generateResponseHeaderResponse(withoutMarker).
		GetResponseHeaders().GetResponse().GetHeaderMutation()
	assert.Empty(t, mutation.GetRemoveHeaders())
	value, present = setValue(mutation, "content-type")
	require.True(t, present)
	assert.Equal(t, "application/json", value)
}

func TestHandleResponseBodyCompletion(t *testing.T) {
	ctx := logutil.NewTestLoggerIntoContext(context.Background())
	completionBody := []byte(`{"object":"text_completion","choices":[{"index":0,"text":"hello","finish_reason":"stop"}]}`)
	tests := []struct {
		name        string
		statusCode  string
		endOfStream bool
		want        *fwkrh.Completion
	}{
		{name: "200 response", endOfStream: true, want: &fwkrh.Completion{Text: "hello", FinishReason: "stop"}},
		{name: "error status", statusCode: errcommon.ModelServerError, endOfStream: true},
		{name: "before end of stream"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			server := &StreamingServer{
				parserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
				director:       &mockDirector{},
			}
			reqCtx := &RequestContext{
				Response:           &Response{},
				SchedulingRequest:  &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
				responseStatusCode: test.statusCode,
			}
			server.HandleResponseBody(ctx, reqCtx, completionBody, test.endOfStream)
			if diff := cmp.Diff(test.want, reqCtx.Completion); diff != "" {
				t.Errorf("Completion mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// BenchmarkHandleResponseBody_Streaming measures StreamingServer.HandleResponseBody
// across a 64-chunk OpenAI SSE stream: 62 content chunks carrying "usage":null,
// one final usage chunk, and the [DONE] terminator.
func BenchmarkHandleResponseBody_Streaming(b *testing.B) {
	eppmetrics.Register()
	eppmetrics.Reset()

	const contentChunks = 62
	contentChunk := []byte("data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1740002445,\"model\":\"meta-llama/Llama-3.1-8B-Instruct\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"token\"},\"logprobs\":null,\"finish_reason\":null}],\"usage\":null}\n\n")
	usageChunk := []byte("data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1740002445,\"model\":\"meta-llama/Llama-3.1-8B-Instruct\",\"choices\":[],\"usage\":{\"prompt_tokens\":128,\"completion_tokens\":62,\"total_tokens\":190}}\n\n")
	doneChunk := []byte("data: [DONE]\n\n")

	logger := crzap.New(crzap.Level(uberzap.NewAtomicLevelAt(zapcore.InfoLevel)))
	ctx := log.IntoContext(context.Background(), logger)
	server := &StreamingServer{
		parserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
		director:       &mockDirector{},
	}
	reqHeaders := map[string]string{":path": reqcommon.PathChatCompletions}
	respHeaders := map[string]string{reqcommon.HeaderContentType: reqcommon.MediaTypeEventStream}
	schedReq := &fwksched.InferenceRequest{FairnessID: "tenant-a"}
	received := time.Now().Add(-time.Second)

	runStream := func(priority int) {
		reqCtx := &RequestContext{
			IncomingModelName:        "meta-llama/Llama-3.1-8B-Instruct",
			TargetModelName:          "meta-llama/Llama-3.1-8B-Instruct",
			Priority:                 priority,
			RequestReceivedTimestamp: received,
			apiSurface:               reqcommon.APITypeChatCompletions.Surface(),
			ModelServerStreaming:     true,
			Request:                  &Request{Headers: reqHeaders},
			Response:                 &Response{Headers: respHeaders},
			SchedulingRequest:        schedReq,
		}
		for range contentChunks {
			server.HandleResponseBody(ctx, reqCtx, contentChunk, false)
		}
		server.HandleResponseBody(ctx, reqCtx, usageChunk, false)
		reqCtx.ResponseCompleteTimestamp = time.Now().Add(time.Millisecond)
		server.HandleResponseBody(ctx, reqCtx, doneChunk, true)
	}

	for _, tc := range []struct {
		name     string
		priority int
	}{
		{name: "priority_0", priority: 0},
		{name: "priority_1000", priority: 1000},
	} {
		b.Run("serial_"+tc.name, func(b *testing.B) {
			eppmetrics.Reset()
			b.ReportAllocs()
			for b.Loop() {
				runStream(tc.priority)
			}
		})

		b.Run("parallel_"+tc.name, func(b *testing.B) {
			eppmetrics.Reset()
			b.ReportAllocs()
			b.ResetTimer()
			b.RunParallel(func(pb *testing.PB) {
				for pb.Next() {
					runStream(tc.priority)
				}
			})
		})
	}
}

func TestHandleResponseBody_StreamingMetricsAndReset(t *testing.T) {
	eppmetrics.Register()
	eppmetrics.Reset()
	t.Cleanup(eppmetrics.Reset)

	tp := sdktrace.NewTracerProvider(sdktrace.WithSampler(sdktrace.AlwaysSample()))
	t.Cleanup(func() { require.NoError(t, tp.Shutdown(context.Background())) })

	server := &StreamingServer{
		parserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
		director:       &mockDirector{},
	}
	chunks := [][]byte{
		[]byte("data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}],\"usage\":null}\n\n"),
		[]byte("data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"delta\":{\"content\":\" there\"}}],\"usage\":null}\n\n"),
		[]byte("data: {\"id\":\"chatcmpl-1\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2,\"total_tokens\":12}}\n\n"),
		[]byte("data: [DONE]\n\n"),
	}
	itlLabels := map[string]string{
		"model_name":        "model-a",
		"target_model_name": "target-a",
		"fairness_id":       "tenant-a",
		"priority":          "1000",
		"api_surface":       reqcommon.APITypeChatCompletions.String(),
	}
	parserLabels := map[string]string{
		"extension_point": fwkrh.ResponseParsingExtensionPoint,
		"plugin_type":     openai.OpenAIParserType,
		"plugin_name":     openai.OpenAIParserType,
	}

	runRequest := func() trace.SpanContext {
		ctx := logutil.NewTestLoggerIntoContext(t.Context())
		ctx, span := tp.Tracer("handlers-test").Start(ctx, "request")
		defer span.End()

		received := time.Now().Add(-time.Second)
		reqCtx := &RequestContext{
			IncomingModelName:        "model-a",
			TargetModelName:          "target-a",
			Priority:                 1000,
			RequestReceivedTimestamp: received,
			apiSurface:               reqcommon.APITypeChatCompletions.Surface(),
			ModelServerStreaming:     true,
			Request:                  &Request{Headers: map[string]string{":path": reqcommon.PathChatCompletions}},
			Response:                 &Response{Headers: map[string]string{reqcommon.HeaderContentType: reqcommon.MediaTypeEventStream}},
			SchedulingRequest:        &fwksched.InferenceRequest{FairnessID: "tenant-a"},
		}
		for i, chunk := range chunks {
			eos := i == len(chunks)-1
			if eos {
				reqCtx.ResponseCompleteTimestamp = time.Now().Add(time.Millisecond)
			}
			server.HandleResponseBody(ctx, reqCtx, chunk, eos)
		}
		return span.SpanContext()
	}

	assertStreamMetrics := func(wantSpan trace.SpanContext) {
		t.Helper()
		itlHist := findHistogramMetric(t, "llm_d_epp_request_streaming_itl_seconds", itlLabels)
		require.Equal(t, uint64(len(chunks)-1), itlHist.GetSampleCount())
		require.Equal(t, uint64(len(chunks)), histogramSampleCount(t, "llm_d_epp_plugin_duration_seconds", parserLabels))

		var foundExemplar bool
		for _, bucket := range itlHist.GetBucket() {
			if bucket.Exemplar == nil {
				continue
			}
			labels := make(map[string]string, len(bucket.Exemplar.GetLabel()))
			for _, l := range bucket.Exemplar.GetLabel() {
				labels[l.GetName()] = l.GetValue()
			}
			require.Equal(t, wantSpan.TraceID().String(), labels[metricsutil.ExemplarTraceIDLabel])
			require.Equal(t, wantSpan.SpanID().String(), labels[metricsutil.ExemplarSpanIDLabel])
			foundExemplar = true
		}
		require.True(t, foundExemplar, "sampled streaming request must attach a trace exemplar to ITL")
	}

	assertStreamMetrics(runRequest())

	// Resetting collectors between requests on the same StreamingServer must
	// resolve fresh observers on the next request.
	eppmetrics.Reset()
	assertStreamMetrics(runRequest())

	// A single-chunk stream has no inter-token interval and must not create an ITL series.
	eppmetrics.Reset()
	singleCtx := &RequestContext{
		IncomingModelName:         "model-a",
		TargetModelName:           "target-a",
		Priority:                  1000,
		RequestReceivedTimestamp:  time.Now().Add(-time.Second),
		ResponseCompleteTimestamp: time.Now().Add(time.Millisecond),
		apiSurface:                reqcommon.APITypeChatCompletions.Surface(),
		ModelServerStreaming:      true,
		Request:                   &Request{Headers: map[string]string{":path": reqcommon.PathChatCompletions}},
		Response:                  &Response{Headers: map[string]string{reqcommon.HeaderContentType: reqcommon.MediaTypeEventStream}},
		SchedulingRequest:         &fwksched.InferenceRequest{FairnessID: "tenant-a"},
	}
	server.HandleResponseBody(logutil.NewTestLoggerIntoContext(t.Context()), singleCtx, chunks[2], true)
	require.Nil(t, singleCtx.itlObserver)
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	for _, family := range families {
		if family.GetName() != "llm_d_epp_request_streaming_itl_seconds" {
			continue
		}
		for _, metric := range family.GetMetric() {
			require.False(t, metricHasLabels(metric, itlLabels), "single-chunk stream must not create an ITL series")
		}
	}
}

func TestHandleResponseBody_StreamingChunkAllocs(t *testing.T) {
	eppmetrics.Register()
	eppmetrics.Reset()
	t.Cleanup(eppmetrics.Reset)

	// Use logr.Discard to isolate handler, parser, and metric allocations from
	// third-party logger implementation details.
	ctx := log.IntoContext(t.Context(), logr.Discard())
	server := &StreamingServer{
		parserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
		director:       &mockDirector{},
	}
	chunk := []byte("data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1740002445,\"model\":\"meta-llama/Llama-3.1-8B-Instruct\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"token\"},\"logprobs\":null,\"finish_reason\":null}],\"usage\":null}\n\n")
	reqCtx := &RequestContext{
		IncomingModelName:    "meta-llama/Llama-3.1-8B-Instruct",
		TargetModelName:      "meta-llama/Llama-3.1-8B-Instruct",
		Priority:             1000,
		apiSurface:           reqcommon.APITypeChatCompletions.Surface(),
		ModelServerStreaming: true,
		Request:              &Request{Headers: map[string]string{":path": reqcommon.PathChatCompletions}},
		Response:             &Response{Headers: map[string]string{reqcommon.HeaderContentType: reqcommon.MediaTypeEventStream}},
		SchedulingRequest:    &fwksched.InferenceRequest{FairnessID: "tenant-a"},
	}

	// Warm the first two chunks so parser and per-request metric observers are resolved.
	server.HandleResponseBody(ctx, reqCtx, chunk, false)
	server.HandleResponseBody(ctx, reqCtx, chunk, false)

	// Steady-state intermediate chunk allocates only the ParsedResponse struct (1 alloc).
	// Reintroducing per-chunk extractFairnessAndPriority (Priority >= 100) or JSON
	// unmarshal on "usage":null increases this count and fails the ceiling.
	const maxAllocsPerChunk = 1
	allocs := testing.AllocsPerRun(100, func() {
		server.HandleResponseBody(ctx, reqCtx, chunk, false)
	})
	if allocs > maxAllocsPerChunk {
		t.Errorf("steady-state streaming chunk allocations regressed: got %.1f, ceiling %d", allocs, maxAllocsPerChunk)
	}
}

func TestGenerateResponseHeaderResponse_EmitsOnlyChangedHeaders(t *testing.T) {
	ctx := log.IntoContext(t.Context(), logr.Discard())
	server := &StreamingServer{director: &mockDirector{}}
	reqCtx := &RequestContext{
		Request:  &Request{},
		Response: &Response{},
	}
	envoyResp := &extProcPb.ProcessingRequest_ResponseHeaders{
		ResponseHeaders: &extProcPb.HttpHeaders{
			Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
				{Key: ":status", RawValue: []byte("200")},
				{Key: "content-type", RawValue: []byte("application/json")},
				{Key: "x-backend-server", RawValue: []byte("vllm")},
				{Key: "x-rewritten", RawValue: []byte("old")},
				{Key: routing.FailedStageHeader, RawValue: []byte(routing.StagePrefill)},
			}},
		},
	}

	reqCtx = server.HandleResponseHeaders(ctx, reqCtx, envoyResp)
	reqCtx.Response.Headers["x-rewritten"] = "new"
	reqCtx.Response.Headers["x-llm-d-peer-topology"] = "host=node12"

	mutation := server.generateResponseHeaderResponse(reqCtx).
		GetResponseHeaders().GetResponse().GetHeaderMutation()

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
}

func TestGenerateResponseHeaderResponse_DuplicateAndRepopulate(t *testing.T) {
	t.Run("duplicate inbound response header is re-emitted so Envoy collapses it", func(t *testing.T) {
		ctx := log.IntoContext(t.Context(), logr.Discard())
		server := &StreamingServer{director: &mockDirector{}}
		reqCtx := &RequestContext{
			Request:  &Request{},
			Response: &Response{},
		}
		envoyResp := &extProcPb.ProcessingRequest_ResponseHeaders{
			ResponseHeaders: &extProcPb.HttpHeaders{
				Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
					{Key: ":status", RawValue: []byte("200")},
					{Key: "x-dup", RawValue: []byte("first")},
					{Key: "x-dup", RawValue: []byte("second")},
					{Key: "x-unique", RawValue: []byte("stay")},
				}},
			},
		}

		reqCtx = server.HandleResponseHeaders(ctx, reqCtx, envoyResp)
		mutation := server.generateResponseHeaderResponse(reqCtx).
			GetResponseHeaders().GetResponse().GetHeaderMutation()

		gotSet := make(map[string]string, len(mutation.GetSetHeaders()))
		for _, h := range mutation.GetSetHeaders() {
			gotSet[h.GetHeader().GetKey()] = string(h.GetHeader().GetRawValue())
		}

		assert.Equal(t, "second", gotSet["x-dup"], "duplicate inbound response header must be re-emitted")
		assert.NotContains(t, gotSet, "x-unique")
	})

	t.Run("repopulating clears previous frame headers and first grpc-status wins even when empty", func(t *testing.T) {
		r := &Response{}
		first := &extProcPb.ProcessingRequest_ResponseHeaders{
			ResponseHeaders: &extProcPb.HttpHeaders{
				Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
					{Key: ":status", RawValue: []byte("100")},
					{Key: "x-first-only", RawValue: []byte("stale")},
				}},
			},
		}
		r.populateFromEnvoyHeaders(first, logr.Discard())
		assert.Equal(t, "stale", r.Headers["x-first-only"])

		r.inboundPopulated = false
		second := &extProcPb.ProcessingRequest_ResponseHeaders{
			ResponseHeaders: &extProcPb.HttpHeaders{
				Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
					{Key: ":status", RawValue: []byte("200")},
					{Key: "grpc-status", RawValue: []byte("")},
					{Key: "grpc-status", RawValue: []byte("13")},
				}},
			},
		}
		meta := r.populateFromEnvoyHeaders(second, logr.Discard())
		assert.NotContains(t, r.Headers, "x-first-only", "stale header from earlier frame must be cleared")
		assert.Empty(t, meta.grpcStatus, "empty first grpc-status must win over a later value")
	})
}

func TestGenerateResponseHeaderResponse_ConstantAllocsForUnchangedHeaders(t *testing.T) {
	ctx := log.IntoContext(t.Context(), logr.Discard())
	measure := func(count int) float64 {
		server := &StreamingServer{director: &mockDirector{}}
		reqCtx := &RequestContext{
			Request:  &Request{},
			Response: &Response{},
		}
		reqCtx = server.HandleResponseHeaders(ctx, reqCtx, buildBenchEnvoyResponseHeaders(count))
		return testing.AllocsPerRun(50, func() {
			_ = server.generateResponseHeaderResponse(reqCtx)
		})
	}

	allocs15 := measure(15)
	allocs40 := measure(40)
	assert.Equal(t, allocs15, allocs40,
		"unchanged upstream headers must not scale generateResponseHeaderResponse allocations (15 headers: %.1f, 40 headers: %.1f)",
		allocs15, allocs40)
}
