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

package handlers

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"regexp"
	"testing"

	configPb "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	envoyTypePb "github.com/envoyproxy/go-control-plane/envoy/type/v3"
	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"
	otelcodes "go.opentelemetry.io/otel/codes"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace/noop"
	"google.golang.org/grpc/codes"
	"google.golang.org/protobuf/proto"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/anthropic"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/sglanggrpc"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/sglanghttp"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllminference"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

type apiSurfaceDirector struct {
	mockDirector
	rewritePath string
}

func (d *apiSurfaceDirector) HandleRequest(_ context.Context, reqCtx *requestcontrol.RequestContext, _ *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	reqCtx.IncomingModelName = "m"
	reqCtx.TargetModelName = "m"
	if d.rewritePath != "" {
		reqCtx.Request.Headers[":path"] = d.rewritePath
	}
	return reqCtx, nil
}

func TestProcessRequestMetricsByAPISurface(t *testing.T) {
	useTracerProvider(t, noop.NewTracerProvider())
	for _, tt := range []struct {
		name, path, body, surface, rewritePath, status string
		wantRequests, wantErrors, wantLatency          float64
		interrupted                                    bool
	}{
		{name: "plain messages", path: reqcommon.PathMessages, body: `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`, surface: "messages", wantRequests: 1, wantLatency: 1},
		{name: "plain chat", path: reqcommon.PathChatCompletions, body: `{"model":"m","messages":[{"role":"user","content":"hi"}]}`, surface: "chat_completions", wantRequests: 1, wantLatency: 1},
		{name: "rewritten messages path", path: reqcommon.PathMessages, body: `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`, surface: "messages", rewritePath: reqcommon.PathChatCompletions, wantRequests: 1, wantLatency: 1},
		{name: "messages backend error", path: reqcommon.PathMessages, body: `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`, surface: "messages", status: "502", wantRequests: 1, wantErrors: 1, wantLatency: 1},
		{name: "messages interrupted response", path: reqcommon.PathMessages, body: `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`, surface: "messages", interrupted: true, wantRequests: 1},
		{name: "malformed messages", path: reqcommon.PathMessages, body: `{"model":`, surface: "messages", wantErrors: 1},
		{name: "unknown path", path: "/v1/embeddings", body: `{}`, surface: "unknown", wantErrors: 1},
		{name: "missing path", body: `{`, surface: "unknown", wantErrors: 1},
	} {
		t.Run(tt.name, func(t *testing.T) {
			eppmetrics.Register()
			eppmetrics.Reset()
			t.Cleanup(eppmetrics.Reset)
			reqs := []*extProcPb.ProcessingRequest{
				newRequestHeaders(map[string]string{":path": tt.path}),
				{Request: &extProcPb.ProcessingRequest_RequestBody{RequestBody: &extProcPb.HttpBody{Body: []byte(tt.body), EndOfStream: true}}},
			}
			if tt.wantRequests != 0 {
				responseStatus := tt.status
				if responseStatus == "" {
					responseStatus = "200"
				}
				reqs = append(reqs,
					&extProcPb.ProcessingRequest{Request: &extProcPb.ProcessingRequest_ResponseHeaders{ResponseHeaders: &extProcPb.HttpHeaders{
						Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{{Key: ":status", RawValue: []byte(responseStatus)}, {Key: "content-type", RawValue: []byte("application/json")}}},
					}}},
					&extProcPb.ProcessingRequest{Request: &extProcPb.ProcessingRequest_ResponseBody{ResponseBody: &extProcPb.HttpBody{
						Body: []byte(`{"model":"m","content":[{"type":"text","text":"hi"}],"usage":{"input_tokens":2,"output_tokens":1}}`), EndOfStream: !tt.interrupted,
					}}},
				)
			}
			registry := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser(), anthropic.NewAnthropicParser()}, logr.Discard())
			srv := &scriptedProcessServer{ctx: context.Background(), reqs: reqs}
			require.NoError(t, newTestStreamingServer(engine.Dependencies{Director: &apiSurfaceDirector{rewritePath: tt.rewritePath}, ParserRegistry: registry}).Process(srv))

			want := map[string]float64{
				"llm_d_epp_request_total": tt.wantRequests, "llm_d_epp_request_error_total": tt.wantErrors,
				"llm_d_epp_request_duration_seconds":             tt.wantLatency,
				"llm_d_epp_request_size_bytes":                   tt.wantRequests,
				"llm_d_epp_response_size_bytes":                  tt.wantLatency,
				"llm_d_epp_request_running":                      tt.wantRequests,
				"llm_d_epp_request_processing_duration_seconds":  1,
				"llm_d_epp_response_processing_duration_seconds": tt.wantRequests,
			}
			got := make(map[string]float64)
			families, err := ctrlmetrics.Registry.Gather()
			require.NoError(t, err)
			for _, family := range families {
				if _, ok := want[family.GetName()]; !ok {
					continue
				}
				for _, metric := range family.GetMetric() {
					require.True(t, metricHasLabels(metric, map[string]string{"api_surface": tt.surface}), "wrong API attribution for %s", family.GetName())
					switch {
					case metric.GetCounter() != nil:
						got[family.GetName()] += metric.GetCounter().GetValue()
					case metric.GetGauge() != nil:
						require.Zero(t, metric.GetGauge().GetValue(), "running requests must be released")
						got[family.GetName()]++
					default:
						got[family.GetName()] += float64(metric.GetHistogram().GetSampleCount())
					}
				}
			}
			for name, count := range want {
				require.Equal(t, count, got[name], name)
			}
		})
	}
}

func TestProcessCountsModelServerErrorFromResponseStatus(t *testing.T) {
	tests := []struct {
		name      string
		header    *configPb.HeaderValue
		wantCount float64
	}{
		{name: "Envoy pseudo-header with an error status", header: &configPb.HeaderValue{Key: ":status", RawValue: []byte("502")}, wantCount: 1},
		{name: "Envoy pseudo-header with 200", header: &configPb.HeaderValue{Key: ":status", RawValue: []byte("200")}, wantCount: 0},
		{name: "plain status header with an error status", header: &configPb.HeaderValue{Key: "status", RawValue: []byte("502")}, wantCount: 1},
		{name: "pseudo-header in Value with an error status", header: &configPb.HeaderValue{Key: ":status", Value: "502"}, wantCount: 1},
		{name: "pseudo-header in Value with 200", header: &configPb.HeaderValue{Key: ":status", Value: "200"}, wantCount: 0},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			eppmetrics.Register()
			eppmetrics.Reset()
			t.Cleanup(eppmetrics.Reset)

			srv := &replayProcessServer{
				ctx: logutil.NewTestLoggerIntoContext(context.Background()),
				reqs: []*extProcPb.ProcessingRequest{{
					Request: &extProcPb.ProcessingRequest_ResponseHeaders{
						ResponseHeaders: &extProcPb.HttpHeaders{
							Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{tt.header}},
						},
					},
				}},
			}
			registry := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard())

			require.NoError(t, newTestStreamingServer(engine.Dependencies{Director: &mockDirector{}, ParserRegistry: registry}).Process(srv))

			require.Equal(t, tt.wantCount, requestErrorCount(t, errcommon.ModelServerError))
		})
	}
}

// A 5xx is a model server error, a 4xx a client error, and any other status
// completes the request.
func TestProcessClassifiesModelServerStatus(t *testing.T) {
	tests := []struct {
		status   string
		wantCode string
	}{
		{status: "200"},
		{status: "201"},
		{status: "202"},
		{status: "400", wantCode: errcommon.ModelServerClientError},
		{status: "404", wantCode: errcommon.ModelServerClientError},
		{status: "429", wantCode: errcommon.ModelServerClientError},
		{status: "500", wantCode: errcommon.ModelServerError},
		{status: "503", wantCode: errcommon.ModelServerError},
	}

	for _, tt := range tests {
		t.Run(tt.status, func(t *testing.T) {
			eppmetrics.Register()
			eppmetrics.Reset()
			t.Cleanup(eppmetrics.Reset)
			recorder := tracetest.NewSpanRecorder()
			useTracerProvider(t, sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder)))

			srv := &replayProcessServer{
				ctx:  logutil.NewTestLoggerIntoContext(context.Background()),
				reqs: append(outcomeRequest("/v1/completions", outcomeTestBody), outcomeResponse(tt.status)...),
			}
			registry := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard())

			require.NoError(t, newTestStreamingServer(engine.Dependencies{Director: &mockDirector{}, ParserRegistry: registry}).Process(srv))

			wantOutcome, wantSpanStatus := "completed", otelcodes.Unset
			if tt.wantCode != "" {
				wantOutcome, wantSpanStatus = "failed", otelcodes.Error
			}
			require.Equal(t, map[[2]string]float64{{wantOutcome, tt.wantCode}: 1}, requestOutcomes(t))
			for _, code := range []string{errcommon.ModelServerError, errcommon.ModelServerClientError} {
				want := 0.0
				if code == tt.wantCode {
					want = 1
				}
				require.Equal(t, want, requestErrorCount(t, code), code)
			}
			var requestSpans []sdktrace.ReadOnlySpan
			for _, span := range recorder.Ended() {
				if span.Name() == "request" {
					requestSpans = append(requestSpans, span)
				}
			}
			require.Len(t, requestSpans, 1)
			require.Equal(t, wantSpanStatus, requestSpans[0].Status().Code)
		})
	}
}

// A gRPC failure is counted like the HTTP status its grpc-status maps to,
// both when the status arrives in the trailers of a streamed response and
// when a trailers-only response carries it in its headers.
func TestProcessClassifiesGRPCStatus(t *testing.T) {
	tests := []struct {
		name        string
		reqs        []*extProcPb.ProcessingRequest
		wantCode    string
		wantOutcome string
	}{
		{
			name:        "unavailable in trailers",
			reqs:        append(outcomeRequest("/v1/completions", outcomeTestBody), outcomeGRPCResponse("14")...),
			wantCode:    errcommon.ModelServerError,
			wantOutcome: "failed",
		},
		{
			name:        "unavailable in a trailers-only response",
			reqs:        append(outcomeRequest("/v1/completions", outcomeTestBody), outcomeGRPCTrailersOnlyResponse("14")...),
			wantCode:    errcommon.ModelServerError,
			wantOutcome: "failed",
		},
		{
			name:        "invalid argument in a trailers-only response",
			reqs:        append(outcomeRequest("/v1/completions", outcomeTestBody), outcomeGRPCTrailersOnlyResponse("3")...),
			wantCode:    errcommon.ModelServerClientError,
			wantOutcome: "failed",
		},
		{
			name:        "OK in trailers",
			reqs:        append(outcomeRequest("/v1/completions", outcomeTestBody), outcomeGRPCResponse(grpcframe.StatusOK)...),
			wantOutcome: "completed",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			eppmetrics.Register()
			eppmetrics.Reset()
			t.Cleanup(eppmetrics.Reset)
			recorder := tracetest.NewSpanRecorder()
			useTracerProvider(t, sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder)))

			srv := &replayProcessServer{ctx: logutil.NewTestLoggerIntoContext(context.Background()), reqs: tt.reqs}
			registry := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard())

			require.NoError(t, newTestStreamingServer(engine.Dependencies{Director: &mockDirector{}, ParserRegistry: registry}).Process(srv))

			require.Equal(t, map[[2]string]float64{{tt.wantOutcome, tt.wantCode}: 1}, requestOutcomes(t))
			for _, code := range []string{errcommon.ModelServerError, errcommon.ModelServerClientError} {
				want := 0.0
				if code == tt.wantCode {
					want = 1
				}
				require.Equal(t, want, requestErrorCount(t, code), code)
			}
			wantSpanStatus := otelcodes.Unset
			if tt.wantCode != "" {
				wantSpanStatus = otelcodes.Error
			}
			for _, span := range recorder.Ended() {
				if span.Name() == "request" {
					require.Equal(t, wantSpanStatus, span.Status().Code)
				}
			}
		})
	}
}

// streamStatusDirector takes the stream flag from the request body and records
// the stream error status the director sees at the end of the stream.
type streamStatusDirector struct {
	mockDirector
	endStatus int
}

func (d *streamStatusDirector) HandleRequest(ctx context.Context, reqCtx *requestcontrol.RequestContext, body *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	d.stream = body != nil && body.Stream
	return d.mockDirector.HandleRequest(ctx, reqCtx, body)
}

func (d *streamStatusDirector) HandleResponseBody(_ context.Context, reqCtx *requestcontrol.RequestContext, endOfStream bool) *requestcontrol.RequestContext {
	if endOfStream {
		d.endStatus = reqCtx.ResponseStreamErrorStatus
	}
	return reqCtx
}

func outcomeEventStreamResponse(status string, chunks ...string) []*extProcPb.ProcessingRequest {
	reqs := make([]*extProcPb.ProcessingRequest, 0, 1+len(chunks))
	reqs = append(reqs, &extProcPb.ProcessingRequest{Request: &extProcPb.ProcessingRequest_ResponseHeaders{
		ResponseHeaders: &extProcPb.HttpHeaders{Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
			{Key: ":status", RawValue: []byte(status)},
			{Key: "content-type", RawValue: []byte("text/event-stream; charset=utf-8")},
		}}},
	}})
	for i, chunk := range chunks {
		reqs = append(reqs, &extProcPb.ProcessingRequest{Request: &extProcPb.ProcessingRequest_ResponseBody{
			ResponseBody: &extProcPb.HttpBody{Body: []byte(chunk), EndOfStream: i == len(chunks)-1},
		}})
	}
	return reqs
}

func outcomeGRPCStreamResponse(grpcStatus string, chunks ...[]byte) []*extProcPb.ProcessingRequest {
	reqs := make([]*extProcPb.ProcessingRequest, 0, 2+len(chunks))
	reqs = append(reqs, &extProcPb.ProcessingRequest{Request: &extProcPb.ProcessingRequest_ResponseHeaders{
		ResponseHeaders: &extProcPb.HttpHeaders{Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
			{Key: ":status", RawValue: []byte("200")},
			{Key: "content-type", RawValue: []byte(grpcframe.MediaType)},
		}}},
	}})
	for _, chunk := range chunks {
		reqs = append(reqs, &extProcPb.ProcessingRequest{Request: &extProcPb.ProcessingRequest_ResponseBody{
			ResponseBody: &extProcPb.HttpBody{Body: chunk},
		}})
	}
	return append(reqs, &extProcPb.ProcessingRequest{Request: &extProcPb.ProcessingRequest_ResponseTrailers{
		ResponseTrailers: &extProcPb.HttpTrailers{Trailers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
			{Key: grpcframe.HeaderStatus, RawValue: []byte(grpcStatus)},
		}}},
	}})
}

// A model server that fails after it sent the 200 headers of a streamed
// response reports the failure in an error event, or on SGLang's gRPC route
// in an error item. The request is counted like a response that carried that
// status, and the director sees the status at the end of the stream.
func TestProcessClassifiesStreamErrorEvent(t *testing.T) {
	const (
		roleChunk = `data: {"id":"c1","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}` + "\n\n"
		vllmError = `data: {"error":{"message":"Internal server error","type":"InternalServerError","param":null,"code":500}}` + "\n\n"
		done      = "data: [DONE]\n\n"
		chatBody  = `{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}`
		msgBody   = `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],"stream":true}`
		// The chunk SGLang 1.0.0 streams for a request that finds the waiting queue full.
		sglAbort = `data: {"text":"","output_ids":[],"meta_info":{"id":"r","finish_reason":{"type":"abort","status_code":503,"message":"The request queue is full."},"completion_tokens":0}}` + "\n\n"
	)
	sglGRPCReq := string(grpctest.Frame(t, &sglangapiv1.GenerateRequest{
		InputIds: &sglangapiv1.TokenIdsOrList{Value: &sglangapiv1.TokenIdsOrList_One{One: &sglangapiv1.TokenIds{Ids: []int64{1, 2, 3}}}},
		Stream:   proto.Bool(true),
	}))
	sglGRPCFrame := grpctest.Frame(t, &sglangapiv1.GenerateStreamItem{Item: &sglangapiv1.GenerateStreamItem_Frame{Frame: &sglangapiv1.GenerateResponse{
		Text: "hi",
		MetaInfo: &sglangapiv1.GenerateMetaInfo{PromptTokens: 3, CompletionTokens: 1,
			FinishReason: &sglangapiv1.FinishReason{Kind: &sglangapiv1.FinishReason_Length{Length: &sglangapiv1.FinishLength{Length: proto.Uint64(1)}}}},
	}}})
	sglGRPCError := func(code uint32, index *uint32) []byte {
		return grpctest.Frame(t, &sglangapiv1.GenerateStreamItem{Item: &sglangapiv1.GenerateStreamItem_Error{Error: &sglangapiv1.GenerateStreamError{
			Error: &sglangapiv1.ErrorBody{Code: code, Message: "kv transfer failed"},
			Index: index,
		}}})
	}
	kvError := sglGRPCError(502, nil)
	sglGRPCBufferedReq := string(grpctest.Frame(t, &sglangapiv1.GenerateRequest{
		InputIds: &sglangapiv1.TokenIdsOrList{Value: &sglangapiv1.TokenIdsOrList_One{One: &sglangapiv1.TokenIds{Ids: []int64{1, 2, 3}}}},
	}))
	emptyError := grpctest.Frame(t, &sglangapiv1.GenerateStreamItem{Item: &sglangapiv1.GenerateStreamItem_Error{Error: &sglangapiv1.GenerateStreamError{}}})
	vllmGRPCReq := string(grpctest.Frame(t, &vllmpb.GenerateRequest{
		Model:  "m",
		Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 2, 3}}},
	}))
	vllmGRPCFrame := grpctest.Frame(t, &vllmpb.GenerateResponse{Outputs: &vllmpb.SequenceOutput{Text: "hi", NumTokens: 1}})
	tests := []struct {
		name            string
		reqs            []*extProcPb.ProcessingRequest
		wantCode        string
		wantOutcome     string
		wantDirectorEnd int
	}{
		{
			name:            "vllm_chat_error_event",
			reqs:            append(outcomeRequest(reqcommon.PathChatCompletions, chatBody), outcomeEventStreamResponse("200", roleChunk, vllmError+done)...),
			wantCode:        errcommon.ModelServerError,
			wantOutcome:     "failed",
			wantDirectorEnd: 500,
		},
		{
			name:            "error_event_split_across_chunks",
			reqs:            append(outcomeRequest(reqcommon.PathChatCompletions, chatBody), outcomeEventStreamResponse("200", roleChunk+vllmError[:30], vllmError[30:], done)...),
			wantCode:        errcommon.ModelServerError,
			wantOutcome:     "failed",
			wantDirectorEnd: 500,
		},
		{
			name:            "completions_client_error_event",
			reqs:            append(outcomeRequest("/v1/completions", outcomeTestBody), outcomeEventStreamResponse("200", `data: {"error":{"message":"m","type":"BadRequestError","code":400}}`+"\n\n"+done)...),
			wantCode:        errcommon.ModelServerClientError,
			wantOutcome:     "failed",
			wantDirectorEnd: 400,
		},
		{
			name:            "messages_error_event",
			reqs:            append(outcomeRequest(reqcommon.PathMessages, msgBody), outcomeEventStreamResponse("200", "event: error\n"+`data: {"type":"error","error":{"type":"api_error","message":"Internal server error"}}`+"\n\n")...),
			wantCode:        errcommon.ModelServerError,
			wantOutcome:     "failed",
			wantDirectorEnd: 500,
		},
		{
			name:        "error_status_keeps_its_own_code",
			reqs:        append(outcomeRequest(reqcommon.PathChatCompletions, chatBody), outcomeEventStreamResponse("429", vllmError)...),
			wantCode:    errcommon.ModelServerClientError,
			wantOutcome: "failed",
		},
		{
			name:            "sglang_generate_error_event",
			reqs:            append(outcomeRequest(reqcommon.PathSGLangGenerate, `{"text":"hi","stream":true}`), outcomeEventStreamResponse("200", `data: {"error":{"message":"m"}}`+"\n\n"+done)...),
			wantCode:        errcommon.ModelServerError,
			wantOutcome:     "failed",
			wantDirectorEnd: 500,
		},
		{
			name:            "sglang_generate_abort",
			reqs:            append(outcomeRequest(reqcommon.PathSGLangGenerate, `{"text":"hi","stream":true}`), outcomeEventStreamResponse("200", sglAbort, done)...),
			wantCode:        errcommon.ModelServerError,
			wantOutcome:     "failed",
			wantDirectorEnd: 503,
		},
		{
			name:        "sglang_abort_chunk_on_another_route",
			reqs:        append(outcomeRequest(reqcommon.PathChatCompletions, chatBody), outcomeEventStreamResponse("200", sglAbort, done)...),
			wantOutcome: "completed",
		},
		{
			name:            "sglang_grpc_error_item",
			reqs:            append(outcomeRequest(sglangapiv1.SglangService_Generate_FullMethodName, sglGRPCReq), outcomeGRPCStreamResponse(grpcframe.StatusOK, kvError)...),
			wantCode:        errcommon.ModelServerError,
			wantOutcome:     "failed",
			wantDirectorEnd: 502,
		},
		{
			name:            "sglang_grpc_client_error_item",
			reqs:            append(outcomeRequest(sglangapiv1.SglangService_Generate_FullMethodName, sglGRPCReq), outcomeGRPCStreamResponse(grpcframe.StatusOK, sglGRPCError(400, nil))...),
			wantCode:        errcommon.ModelServerClientError,
			wantOutcome:     "failed",
			wantDirectorEnd: 400,
		},
		{
			name:            "sglang_grpc_error_item_without_code",
			reqs:            append(outcomeRequest(sglangapiv1.SglangService_Generate_FullMethodName, sglGRPCReq), outcomeGRPCStreamResponse(grpcframe.StatusOK, sglGRPCError(0, nil))...),
			wantCode:        errcommon.ModelServerError,
			wantOutcome:     "failed",
			wantDirectorEnd: 500,
		},
		{
			name:            "sglang_grpc_error_item_with_error_trailers",
			reqs:            append(outcomeRequest(sglangapiv1.SglangService_Generate_FullMethodName, sglGRPCReq), outcomeGRPCStreamResponse("13", kvError)...),
			wantCode:        errcommon.ModelServerError,
			wantOutcome:     "failed",
			wantDirectorEnd: 502,
		},
		{
			name:            "sglang_grpc_client_error_item_with_error_trailers",
			reqs:            append(outcomeRequest(sglangapiv1.SglangService_Generate_FullMethodName, sglGRPCReq), outcomeGRPCStreamResponse("13", sglGRPCError(400, nil))...),
			wantCode:        errcommon.ModelServerClientError,
			wantOutcome:     "failed",
			wantDirectorEnd: 400,
		},
		{
			name:            "sglang_grpc_error_item_after_output",
			reqs:            append(outcomeRequest(sglangapiv1.SglangService_Generate_FullMethodName, sglGRPCReq), outcomeGRPCStreamResponse(grpcframe.StatusOK, sglGRPCFrame, kvError)...),
			wantCode:        errcommon.ModelServerError,
			wantOutcome:     "failed",
			wantDirectorEnd: 502,
		},
		{
			name:            "sglang_grpc_error_item_split_across_chunks",
			reqs:            append(outcomeRequest(sglangapiv1.SglangService_Generate_FullMethodName, sglGRPCReq), outcomeGRPCStreamResponse(grpcframe.StatusOK, kvError[:3], kvError[3:])...),
			wantCode:        errcommon.ModelServerError,
			wantOutcome:     "failed",
			wantDirectorEnd: 502,
		},
		{
			name:        "sglang_grpc_indexed_error_item",
			reqs:        append(outcomeRequest(sglangapiv1.SglangService_Generate_FullMethodName, sglGRPCReq), outcomeGRPCStreamResponse(grpcframe.StatusOK, sglGRPCError(502, proto.Uint32(1)), sglGRPCFrame)...),
			wantOutcome: "completed",
		},
		{
			name:        "sglang_grpc_error_item_with_index_0",
			reqs:        append(outcomeRequest(sglangapiv1.SglangService_Generate_FullMethodName, sglGRPCReq), outcomeGRPCStreamResponse(grpcframe.StatusOK, sglGRPCError(502, proto.Uint32(0)), sglGRPCFrame)...),
			wantOutcome: "completed",
		},
		{
			name:            "sglang_grpc_empty_error_item",
			reqs:            append(outcomeRequest(sglangapiv1.SglangService_Generate_FullMethodName, sglGRPCReq), outcomeGRPCStreamResponse(grpcframe.StatusOK, emptyError)...),
			wantCode:        errcommon.ModelServerError,
			wantOutcome:     "failed",
			wantDirectorEnd: 500,
		},
		{
			name:            "sglang_grpc_buffered_error_item",
			reqs:            append(outcomeRequest(sglangapiv1.SglangService_Generate_FullMethodName, sglGRPCBufferedReq), outcomeGRPCStreamResponse(grpcframe.StatusOK, kvError)...),
			wantCode:        errcommon.ModelServerError,
			wantOutcome:     "failed",
			wantDirectorEnd: 502,
		},
		{
			name:            "sglang_grpc_buffered_client_error_item_with_error_trailers",
			reqs:            append(outcomeRequest(sglangapiv1.SglangService_Generate_FullMethodName, sglGRPCBufferedReq), outcomeGRPCStreamResponse("13", sglGRPCError(400, nil))...),
			wantCode:        errcommon.ModelServerClientError,
			wantOutcome:     "failed",
			wantDirectorEnd: 400,
		},
		{
			name:        "sglang_grpc_buffered_error_trailers_without_error_item",
			reqs:        append(outcomeRequest(sglangapiv1.SglangService_Generate_FullMethodName, sglGRPCBufferedReq), outcomeGRPCStreamResponse("13", sglGRPCFrame)...),
			wantCode:    errcommon.ModelServerError,
			wantOutcome: "failed",
		},
		{
			name:        "sglang_grpc_stream_without_error_item",
			reqs:        append(outcomeRequest(sglangapiv1.SglangService_Generate_FullMethodName, sglGRPCReq), outcomeGRPCStreamResponse(grpcframe.StatusOK, sglGRPCFrame)...),
			wantOutcome: "completed",
		},
		{
			name:        "vllm_grpc_frame",
			reqs:        append(outcomeRequest(vllmpb.Inference_GenerateStream_FullMethodName, vllmGRPCReq), outcomeGRPCStreamResponse(grpcframe.StatusOK, vllmGRPCFrame)...),
			wantOutcome: "completed",
		},
		{
			name:        "stream_without_error_event",
			reqs:        append(outcomeRequest(reqcommon.PathChatCompletions, chatBody), outcomeEventStreamResponse("200", roleChunk, done)...),
			wantOutcome: "completed",
		},
		{
			name: "generated_error_token",
			reqs: append(outcomeRequest(reqcommon.PathChatCompletions, chatBody), outcomeEventStreamResponse("200",
				`data: {"id":"c1","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{"content":"error"},"finish_reason":null}]}`+"\n\n", done)...),
			wantOutcome: "completed",
		},
		{
			name: "responses_lifecycle_null_error",
			reqs: append(outcomeRequest(reqcommon.PathResponses, `{"model":"m","input":"hi","stream":true}`), outcomeEventStreamResponse("200",
				"event: response.created\n"+`data: {"type":"response.created","response":{"id":"r","status":"in_progress","error":null}}`+"\n\n",
				"event: response.completed\n"+`data: {"type":"response.completed","response":{"id":"r","status":"completed","error":null}}`+"\n\n")...),
			wantOutcome: "completed",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			eppmetrics.Register()
			eppmetrics.Reset()
			t.Cleanup(eppmetrics.Reset)

			srv := &replayProcessServer{ctx: logutil.NewTestLoggerIntoContext(context.Background()), reqs: tt.reqs}
			registry := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser(), anthropic.NewAnthropicParser(), sglanghttp.NewSGLangHTTPParser(),
				sglanggrpc.NewSGLangGRPCParser(), vllminference.NewVllmInferenceParser()}, logr.Discard())
			director := &streamStatusDirector{}

			require.NoError(t, newTestStreamingServer(engine.Dependencies{Director: director, ParserRegistry: registry}).Process(srv))

			require.Equal(t, map[[2]string]float64{{tt.wantOutcome, tt.wantCode}: 1}, requestOutcomes(t))
			for _, code := range []string{errcommon.ModelServerError, errcommon.ModelServerClientError} {
				want := 0.0
				if code == tt.wantCode {
					want = 1
				}
				require.Equal(t, want, requestErrorCount(t, code), code)
			}
			require.Equal(t, tt.wantDirectorEnd, director.endStatus)
		})
	}
}

// A request evicted after dispatch is answered with one 429 reply and must be
// counted like any other failed request.
func TestProcessCountsEvictionAsRequestError(t *testing.T) {
	const evictedMessage = "request evicted by flow control"
	generatedID := regexp.MustCompile(`^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$`)
	eppmetrics.Register()

	for _, tt := range []struct {
		name        string
		requestID   string
		reason      errcommon.RequestDroppedReason
		wantMessage string // empty: the reply names the EPP's own request ID
	}{
		// The registry reports no reason when the entry is already gone.
		{
			name:        "valid_request_id_with_reason",
			requestID:   "req-evicted",
			reason:      errcommon.RequestDroppedReasonEvicted,
			wantMessage: evictedMessage + " (request_id: req-evicted)",
		},
		{
			name:        "valid_request_id_without_reason",
			requestID:   "req-evicted",
			wantMessage: evictedMessage + " (request_id: req-evicted)",
		},
		{
			name:      "invalid_request_id_with_reason",
			requestID: "req evicted!",
			reason:    errcommon.RequestDroppedReasonEvicted,
		},
		{
			name:      "invalid_request_id_without_reason",
			requestID: "req evicted!",
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			eppmetrics.Reset()
			t.Cleanup(eppmetrics.Reset)

			ctx, cancel := context.WithCancel(logutil.NewTestLoggerIntoContext(context.Background()))
			t.Cleanup(cancel)
			lookup := &closedEvictLookup{reason: tt.reason}
			srv := &blockingReplayProcessServer{replayProcessServer: replayProcessServer{
				ctx: ctx,
				reqs: []*extProcPb.ProcessingRequest{
					newRequestHeaders(map[string]string{":path": "/v1/completions", "x-request-id": tt.requestID}),
					{Request: &extProcPb.ProcessingRequest_RequestBody{
						RequestBody: &extProcPb.HttpBody{Body: []byte(`{"model":"m","prompt":"hi"}`), EndOfStream: true},
					}},
				},
			}}
			server := newTestStreamingServer(engine.Dependencies{
				Director:       &mockDirector{},
				ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
				EvictionLookup: lookup,
			})

			require.NoError(t, server.Process(srv))

			var replies []*extProcPb.ImmediateResponse
			for _, resp := range srv.sentResponses {
				if reply := resp.GetImmediateResponse(); reply != nil {
					replies = append(replies, reply)
				}
			}
			require.Len(t, replies, 1)
			reply := replies[0]
			require.Same(t, reply, srv.sentResponses[len(srv.sentResponses)-1].GetImmediateResponse())
			require.Equal(t, envoyTypePb.StatusCode_TooManyRequests, reply.GetStatus().GetCode())
			require.Equal(t, uint32(codes.ResourceExhausted), reply.GetGrpcStatus().GetStatus())

			wantHeaders := map[string]string{reqcommon.HeaderContentType: reqcommon.ContentTypeJSON}
			if tt.reason != "" {
				wantHeaders[errcommon.RequestDroppedReasonHeaderKey] = string(tt.reason)
			}
			gotHeaders := map[string]string{}
			for _, header := range reply.GetHeaders().GetSetHeaders() {
				require.NotContains(t, gotHeaders, header.GetHeader().GetKey())
				gotHeaders[header.GetHeader().GetKey()] = string(header.GetHeader().GetRawValue())
			}
			require.Equal(t, wantHeaders, gotHeaders)

			var body struct {
				Error struct {
					Message string `json:"message"`
					Type    string `json:"type"`
					Code    int    `json:"code"`
				} `json:"error"`
			}
			decoder := json.NewDecoder(bytes.NewReader(reply.GetBody()))
			decoder.DisallowUnknownFields()
			require.NoError(t, decoder.Decode(&body))
			require.Equal(t, "rate_limit_error", body.Error.Type)
			require.Equal(t, http.StatusTooManyRequests, body.Error.Code)
			wantMessage := tt.wantMessage
			if wantMessage == "" {
				// The eviction is bound under the EPP's request ID.
				require.Regexp(t, generatedID, lookup.boundID)
				wantMessage = evictedMessage + " (request_id: " + lookup.boundID + ")"
			}
			require.Equal(t, wantMessage, body.Error.Message)

			require.Equal(t, 1.0, requestErrorCount(t, errcommon.ResourceExhausted))
		})
	}
}

// blockingReplayProcessServer replays its requests, then blocks like an open stream.
type blockingReplayProcessServer struct {
	replayProcessServer
}

func (m *blockingReplayProcessServer) Recv() (*extProcPb.ProcessingRequest, error) {
	if len(m.reqs) == 0 {
		<-m.ctx.Done()
		return nil, m.ctx.Err()
	}
	return m.replayProcessServer.Recv()
}

// closedEvictLookup evicts every request as soon as it is dispatched and
// reports reason for it.
type closedEvictLookup struct {
	reason  errcommon.RequestDroppedReason
	boundID string // the request ID the eviction was bound under
}

func (l *closedEvictLookup) BindCancel(requestID string, cancel func()) {
	l.boundID = requestID
	cancel()
}

func (l *closedEvictLookup) GetReason(string) errcommon.RequestDroppedReason {
	return l.reason
}

func (*closedEvictLookup) Deregister(string) {}

// requestErrorCount sums llm_d_epp_request_error_total over every series with the given error code.
func requestErrorCount(t *testing.T, code string) float64 {
	t.Helper()
	return counterSum(t, "llm_d_epp_request_error_total", map[string]string{"error_code": code})
}

// counterSum sums the counter name over every series that has the given labels.
func counterSum(t *testing.T, name string, labels map[string]string) float64 {
	t.Helper()

	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	var total float64
	for _, family := range families {
		if family.GetName() != name {
			continue
		}
		for _, metric := range family.GetMetric() {
			if metricHasLabels(metric, labels) {
				total += metric.GetCounter().GetValue()
			}
		}
	}
	return total
}
