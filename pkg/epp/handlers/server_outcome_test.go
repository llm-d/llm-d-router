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
	"context"
	"errors"
	"net/http"
	"strings"
	"testing"

	"cloud.google.com/go/aiplatform/apiv1beta1/aiplatformpb"
	configPb "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	envoyTypePb "github.com/envoyproxy/go-control-plane/envoy/type/v3"
	"github.com/go-logr/logr"
	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/require"
	otelcodes "go.opentelemetry.io/otel/codes"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"google.golang.org/genproto/googleapis/api/httpbody"
	"google.golang.org/grpc/codes"
	"google.golang.org/protobuf/proto"
	"sigs.k8s.io/controller-runtime/pkg/log"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/passthrough"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/sglanghttp"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vertexai"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

const outcomeTestBody = `{"model":"m","prompt":"hi"}`

func outcomeRequest(path, body string) []*extProcPb.ProcessingRequest {
	return []*extProcPb.ProcessingRequest{
		newRequestHeaders(map[string]string{":path": path, "x-request-id": "req-outcome"}),
		{Request: &extProcPb.ProcessingRequest_RequestBody{
			RequestBody: &extProcPb.HttpBody{Body: []byte(body), EndOfStream: true},
		}},
	}
}

func outcomeResponse(status string) []*extProcPb.ProcessingRequest {
	return []*extProcPb.ProcessingRequest{
		{Request: &extProcPb.ProcessingRequest_ResponseHeaders{
			ResponseHeaders: &extProcPb.HttpHeaders{Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
				{Key: ":status", RawValue: []byte(status)},
			}}},
		}},
		{Request: &extProcPb.ProcessingRequest_ResponseBody{
			ResponseBody: &extProcPb.HttpBody{Body: []byte(`{}`), EndOfStream: true},
		}},
	}
}

func outcomeGRPCResponse(grpcStatus string) []*extProcPb.ProcessingRequest {
	return []*extProcPb.ProcessingRequest{
		{Request: &extProcPb.ProcessingRequest_ResponseHeaders{
			ResponseHeaders: &extProcPb.HttpHeaders{Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
				{Key: ":status", RawValue: []byte("200")},
			}}},
		}},
		{Request: &extProcPb.ProcessingRequest_ResponseTrailers{
			ResponseTrailers: &extProcPb.HttpTrailers{Trailers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
				{Key: grpcframe.HeaderStatus, RawValue: []byte(grpcStatus)},
			}}},
		}},
	}
}

// outcomeGRPCTrailersOnlyResponse is a gRPC response that failed before
// streaming a frame: its grpc-status is the only HEADERS frame's, and the
// stream ends without a body or trailers.
func outcomeGRPCTrailersOnlyResponse(grpcStatus string) []*extProcPb.ProcessingRequest {
	return []*extProcPb.ProcessingRequest{
		{Request: &extProcPb.ProcessingRequest_ResponseHeaders{
			ResponseHeaders: &extProcPb.HttpHeaders{Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
				{Key: ":status", RawValue: []byte("200")},
				{Key: "content-type", RawValue: []byte(grpcframe.MediaType)},
				{Key: grpcframe.HeaderStatus, RawValue: []byte(grpcStatus)},
			}}},
		}},
	}
}

func droppedError(code string, reason errcommon.RequestDroppedReason) errcommon.Error {
	return errcommon.Error{
		Code:    code,
		Msg:     "dropped",
		Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(reason)},
	}
}

func TestProcessRecordsRequestOutcome(t *testing.T) {
	tests := []struct {
		name        string
		reqs        []*extProcPb.ProcessingRequest
		directorErr error
		wantOutcome string
		wantReason  string
	}{
		{
			name:        "model server answers 200",
			reqs:        append(outcomeRequest("/v1/completions", outcomeTestBody), outcomeResponse("200")...),
			wantOutcome: "completed",
		},
		{
			name:        "model server answers 502",
			reqs:        append(outcomeRequest("/v1/completions", outcomeTestBody), outcomeResponse("502")...),
			wantOutcome: "failed",
			wantReason:  errcommon.ModelServerError,
		},
		{
			name:        "gRPC error in trailers after 200",
			reqs:        append(outcomeRequest("/v1/completions", outcomeTestBody), outcomeGRPCResponse("13")...),
			wantOutcome: "failed",
			wantReason:  errcommon.ModelServerError,
		},
		{
			name:        "gRPC error in trailers after 200 counts a client error for an invalid argument",
			reqs:        append(outcomeRequest("/v1/completions", outcomeTestBody), outcomeGRPCResponse("3")...),
			wantOutcome: "failed",
			wantReason:  errcommon.ModelServerClientError,
		},
		{
			name:        "gRPC OK in trailers",
			reqs:        append(outcomeRequest("/v1/completions", outcomeTestBody), outcomeGRPCResponse(grpcframe.StatusOK)...),
			wantOutcome: "completed",
		},
		{
			name:        "gRPC trailers-only unavailable",
			reqs:        append(outcomeRequest("/v1/completions", outcomeTestBody), outcomeGRPCTrailersOnlyResponse("14")...),
			wantOutcome: "failed",
			wantReason:  errcommon.ModelServerError,
		},
		{
			name:        "gRPC trailers-only invalid argument",
			reqs:        append(outcomeRequest("/v1/completions", outcomeTestBody), outcomeGRPCTrailersOnlyResponse("3")...),
			wantOutcome: "failed",
			wantReason:  errcommon.ModelServerClientError,
		},
		{
			name:        "admission sheds the request",
			reqs:        outcomeRequest("/v1/completions", outcomeTestBody),
			directorErr: droppedError(errcommon.ResourceExhausted, errcommon.RequestDroppedReasonSaturated),
			wantOutcome: "rejected",
			wantReason:  string(errcommon.RequestDroppedReasonSaturated),
		},
		{
			name:        "client leaves while queued",
			reqs:        outcomeRequest("/v1/completions", outcomeTestBody),
			directorErr: droppedError(errcommon.ServiceUnavailable, errcommon.RequestDroppedReasonContextCancelled),
			wantOutcome: "cancelled",
			wantReason:  string(errcommon.RequestDroppedReasonContextCancelled),
		},
		{
			name:        "scheduling fails without a dropped reason",
			reqs:        outcomeRequest("/v1/completions", outcomeTestBody),
			directorErr: errcommon.Error{Code: errcommon.ServiceUnavailable, Msg: "no endpoints"},
			wantOutcome: "failed",
			wantReason:  errcommon.ServiceUnavailable,
		},
		{
			name:        "malformed body",
			reqs:        outcomeRequest("/v1/completions", `{`),
			wantOutcome: "failed",
			wantReason:  errcommon.BadRequest,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			eppmetrics.Register()
			eppmetrics.Reset()
			t.Cleanup(eppmetrics.Reset)

			srv := &replayProcessServer{ctx: logutil.NewTestLoggerIntoContext(context.Background()), reqs: tt.reqs}
			director := &rejectingDirector{err: tt.directorErr}
			server := newTestStreamingServer(engine.Dependencies{
				Director:       director,
				ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
			})

			require.NoError(t, server.Process(srv))

			require.Equal(t, map[[2]string]float64{{tt.wantOutcome, tt.wantReason}: 1}, requestOutcomes(t))
		})
	}
}

// answeringDirector picks a pod and then answers the caller with status answer and, when
// set, reason. It records the cause of the end-of-stream cleanup.
type answeringDirector struct {
	mockDirector
	answer int
	reason string
	err    error
	causes []fwkrh.TerminationCause
}

func (d *answeringDirector) HandleRequest(_ context.Context, reqCtx *requestcontrol.RequestContext, _ *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	reqCtx.TargetPod = &fwkdl.EndpointMetadata{Address: "10.0.3.7", Port: "8000"}
	reqCtx.AnswerStatus = d.answer
	reqCtx.AnswerReason = d.reason
	return reqCtx, d.err
}

func (d *answeringDirector) HandleResponseBody(_ context.Context, reqCtx *requestcontrol.RequestContext, endOfStream bool) *requestcontrol.RequestContext {
	if endOfStream {
		d.causes = append(d.causes, reqCtx.TerminationCause)
	}
	return reqCtx
}

// An answer reaches the caller with its status, the FAILED_PRECONDITION gRPC status and no
// headers or body. It ends as deferred
// with the answer's reason, with no error count, no Error span status and no error log line, and the picked pod's
// per-request state is released with the answered cause. An answer lost to a cancelled stream
// ends as cancelled, and an answer that cannot be sent is a failure.
func TestProcessAnswersWithoutForwarding(t *testing.T) {
	tests := []struct {
		name           string
		director       *answeringDirector
		sendErr        error
		cancelOnSend   bool
		wantOutcome    [2]string
		wantErrors     float64
		wantSpanStatus otelcodes.Code
		wantErrorLogs  int
		wantInfoLogs   int
		wantCause      fwkrh.TerminationCause
	}{
		{
			name:           "answer with a reason",
			director:       &answeringDirector{answer: http.StatusNoContent, reason: requestcontrol.AnswerReasonCacheMiss},
			wantOutcome:    [2]string{"deferred", "cache_miss"},
			wantSpanStatus: otelcodes.Unset,
			wantInfoLogs:   1,
			wantCause:      fwkrh.TerminationCauseAnswered,
		},
		{
			name:           "answer without a reason",
			director:       &answeringDirector{answer: http.StatusNoContent},
			wantOutcome:    [2]string{"deferred", ""},
			wantSpanStatus: otelcodes.Unset,
			wantInfoLogs:   1,
			wantCause:      fwkrh.TerminationCauseAnswered,
		},
		{
			name:           "the reason of an answer lost to a cancelled stream is not recorded",
			director:       &answeringDirector{answer: http.StatusNoContent, reason: requestcontrol.AnswerReasonCacheMiss},
			sendErr:        errors.New("stream closed"),
			cancelOnSend:   true,
			wantOutcome:    [2]string{"cancelled", ""},
			wantSpanStatus: otelcodes.Unset,
			wantCause:      fwkrh.TerminationCauseClientDisconnect,
		},
		{
			name:           "answer lost to a cancelled stream",
			director:       &answeringDirector{answer: http.StatusNoContent},
			sendErr:        errors.New("stream closed"),
			cancelOnSend:   true,
			wantOutcome:    [2]string{"cancelled", ""},
			wantSpanStatus: otelcodes.Unset,
			wantCause:      fwkrh.TerminationCauseClientDisconnect,
		},
		{
			name:           "answer that cannot be sent",
			director:       &answeringDirector{answer: http.StatusNoContent},
			sendErr:        errors.New("stream closed"),
			wantOutcome:    [2]string{"failed", errcommon.Unknown},
			wantErrors:     1,
			wantSpanStatus: otelcodes.Error,
			wantErrorLogs:  1,
			wantCause:      fwkrh.TerminationCauseError,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			eppmetrics.Register()
			eppmetrics.Reset()
			t.Cleanup(eppmetrics.Reset)
			exporter := tracetest.NewInMemoryExporter()
			provider := sdktrace.NewTracerProvider(sdktrace.WithSyncer(exporter), sdktrace.WithSampler(sdktrace.AlwaysSample()))
			useTracerProvider(t, provider)
			t.Cleanup(func() { require.NoError(t, provider.Shutdown(context.Background())) })

			var errorLines, infoLines []string
			capture := funcr.New(func(prefix, args string) {
				if strings.Contains(args, `"error"=`) {
					errorLines = append(errorLines, prefix+" "+args)
				} else if strings.Contains(args, "Answered request without forwarding") {
					infoLines = append(infoLines, prefix+" "+args)
				}
			}, funcr.Options{Verbosity: logutil.DEFAULT})

			ctx, cancel := context.WithCancel(log.IntoContext(context.Background(), capture))
			t.Cleanup(cancel)
			srv := &replayProcessServer{
				ctx:     ctx,
				reqs:    outcomeRequest("/v1/completions", outcomeTestBody),
				sendErr: tt.sendErr,
			}
			if tt.cancelOnSend {
				srv.cancelOnSend = cancel
			}
			server := newTestStreamingServer(engine.Dependencies{
				Director:       tt.director,
				ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
			})

			err := server.Process(srv)
			require.Equal(t, tt.sendErr != nil, err != nil, "Process error: %v", err)

			require.Len(t, srv.sentResponses, 1)
			immediate := srv.sentResponses[0].GetImmediateResponse()
			require.Equal(t, envoyTypePb.StatusCode_NoContent, immediate.GetStatus().GetCode())
			require.Equal(t, uint32(codes.FailedPrecondition), immediate.GetGrpcStatus().GetStatus())
			require.Empty(t, immediate.GetBody())
			require.Empty(t, immediate.GetHeaders().GetSetHeaders())

			require.Equal(t, map[[2]string]float64{tt.wantOutcome: 1}, requestOutcomes(t))
			require.InDelta(t, tt.wantErrors, requestErrorCount(t, tt.wantOutcome[1]), 1e-9)
			require.InDelta(t, 0.0, counterSum(t, "llm_d_epp_request_total", nil), 1e-9, "an undispatched request is not in request_total")
			require.Len(t, errorLines, tt.wantErrorLogs, "error log lines: %v", errorLines)
			require.Len(t, infoLines, tt.wantInfoLogs, "info log lines: %v", infoLines)
			require.Equal(t, []fwkrh.TerminationCause{tt.wantCause}, tt.director.causes)

			var requestSpans tracetest.SpanStubs
			for _, span := range exporter.GetSpans() {
				if span.Name == "request" {
					requestSpans = append(requestSpans, span)
				}
			}
			require.Len(t, requestSpans, 1)
			require.Equal(t, tt.wantSpanStatus, requestSpans[0].Status.Code)
		})
	}
}

// The client disconnects after the request was dispatched and before any response.
func TestProcessRecordsCancelledOutcome(t *testing.T) {
	eppmetrics.Register()
	eppmetrics.Reset()
	t.Cleanup(eppmetrics.Reset)

	ctx, cancel := context.WithCancel(logutil.NewTestLoggerIntoContext(context.Background()))
	t.Cleanup(cancel)
	srv := &replayProcessServer{ctx: ctx, reqs: outcomeRequest("/v1/completions", outcomeTestBody)}
	server := newTestStreamingServer(engine.Dependencies{
		Director:       &cancellingDirector{cancel: cancel},
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
	})

	// Process returns whichever of the stream error or the context error it sees first.
	_ = server.Process(srv)

	require.Equal(t, map[[2]string]float64{{"cancelled", ""}: 1}, requestOutcomes(t))
}

// disconnectingProcessServer cancels the stream context once every message is consumed, as a
// client disconnect does.
type disconnectingProcessServer struct {
	replayProcessServer
	disconnect context.CancelFunc
}

func (m *disconnectingProcessServer) Recv() (*extProcPb.ProcessingRequest, error) {
	if len(m.reqs) == 0 && m.disconnect != nil {
		m.disconnect()
		return nil, m.ctx.Err()
	}
	return m.replayProcessServer.Recv()
}

func TestProcessRecordsOutcomeOnRequestSpan(t *testing.T) {
	const (
		streamBody = `{"model":"m","prompt":"hi","stream":true}`
		fileBody   = "--b\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nm\r\n" +
			"--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\nx\r\n--b--\r\n"
		formBody = "--b\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nm\r\n" +
			"--b\r\nContent-Disposition: form-data; name=\"stream\"\r\n\r\ntrue\r\n" +
			"--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\nx\r\n--b--\r\n"
		batchBody = `{"model":"m","text":["a","b"],"stream":false}`
		sseChunk  = "data: {\"choices\":[{\"text\":\"a\"}]}\n\n"
		sseError  = "data: {\"error\":{\"message\":\"boom\",\"code\":500}}\n\n"
		sseDone   = "data: [DONE]\n\n"
	)
	headers := func(status, contentType string, endOfStream bool) *extProcPb.ProcessingRequest {
		return &extProcPb.ProcessingRequest{Request: &extProcPb.ProcessingRequest_ResponseHeaders{
			ResponseHeaders: &extProcPb.HttpHeaders{EndOfStream: endOfStream, Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
				{Key: ":status", RawValue: []byte(status)},
				{Key: "content-type", RawValue: []byte(contentType)},
			}}},
		}}
	}
	chunk := func(body string, endOfStream bool) *extProcPb.ProcessingRequest {
		return &extProcPb.ProcessingRequest{Request: &extProcPb.ProcessingRequest_ResponseBody{
			ResponseBody: &extProcPb.HttpBody{Body: []byte(body), EndOfStream: endOfStream},
		}}
	}
	sseHeaders := headers("200", "text/event-stream", false)
	jsonHeaders := headers("200", "application/json", false)

	const vertexPath = "/google.cloud.aiplatform.v1beta1.PredictionService/"
	frame := func(msg proto.Message) string {
		framed, err := grpcframe.MarshalProto(msg)
		require.NoError(t, err)
		return string(framed)
	}
	vertexHeaders := headers("200", grpcframe.MediaType, false)
	vertexBody := &httpbody.HttpBody{Data: []byte(`{"model":"m","input":"hi"}`)}
	vertexStreamBody := &httpbody.HttpBody{Data: []byte(`{"model":"m","input":"hi","stream":true}`)}
	vertexNoStreamBody := &httpbody.HttpBody{Data: []byte(`{"model":"m","input":"hi","stream":false}`)}
	vertexResponse := frame(&httpbody.HttpBody{ContentType: "application/json", Data: []byte(`{}`)})

	rejected := droppedError(errcommon.ResourceExhausted, errcommon.RequestDroppedReasonSaturated)
	tests := []struct {
		name            string
		parser          fwkrh.Parser
		path            string
		contentType     string
		body            string
		rejectErr       error
		responses       []*extProcPb.ProcessingRequest
		headersOnly     bool
		disconnect      bool
		cancelInRouting bool
		wantOutcome     string
		wantCode        otelcodes.Code
		wantDescription string
		wantStream      any
	}{
		{
			name:        "completed_stream",
			body:        streamBody,
			responses:   []*extProcPb.ProcessingRequest{sseHeaders, chunk(sseChunk, false), chunk(sseDone, true)},
			wantOutcome: "completed",
			wantCode:    otelcodes.Unset,
			wantStream:  true,
		},
		{
			name:        "completed_buffered_response",
			body:        outcomeTestBody,
			responses:   []*extProcPb.ProcessingRequest{jsonHeaders, chunk(`{}`, true)},
			wantOutcome: "completed",
			wantCode:    otelcodes.Unset,
			wantStream:  false,
		},
		{
			name:        "disconnect_after_completed_stream",
			body:        streamBody,
			responses:   []*extProcPb.ProcessingRequest{sseHeaders, chunk(sseChunk, false), chunk(sseDone, true)},
			disconnect:  true,
			wantOutcome: "completed",
			wantCode:    otelcodes.Unset,
			wantStream:  true,
		},
		{
			name:        "header_only_response",
			body:        outcomeTestBody,
			responses:   []*extProcPb.ProcessingRequest{headers("200", "application/json", true)},
			wantOutcome: "failed",
			wantCode:    otelcodes.Unset,
			wantStream:  false,
		},
		{
			name:        "disconnect_after_header_only_response",
			body:        outcomeTestBody,
			responses:   []*extProcPb.ProcessingRequest{headers("200", "application/json", true)},
			disconnect:  true,
			wantOutcome: "cancelled",
			wantCode:    otelcodes.Unset,
			wantStream:  false,
		},
		{
			name:            "header_only_error_response",
			body:            outcomeTestBody,
			responses:       []*extProcPb.ProcessingRequest{headers("503", "application/json", true)},
			wantOutcome:     "failed",
			wantCode:        otelcodes.Error,
			wantDescription: errcommon.ModelServerError,
			wantStream:      false,
		},
		{
			name:            "error_response_with_body",
			body:            outcomeTestBody,
			responses:       []*extProcPb.ProcessingRequest{headers("503", "application/json", false), chunk(`{}`, true)},
			wantOutcome:     "failed",
			wantCode:        otelcodes.Error,
			wantDescription: errcommon.ModelServerError,
			wantStream:      false,
		},
		{
			// The router records no outcome for a request whose body never arrives.
			name:        "disconnect_before_request_body",
			headersOnly: true,
			disconnect:  true,
			wantCode:    otelcodes.Unset,
			wantStream:  nil,
		},
		{
			name:            "disconnect_during_routing",
			body:            streamBody,
			cancelInRouting: true,
			wantOutcome:     "cancelled",
			wantCode:        otelcodes.Error,
			wantDescription: "cancelled",
			wantStream:      true,
		},
		{
			name:            "disconnect_before_response",
			body:            streamBody,
			disconnect:      true,
			wantOutcome:     "cancelled",
			wantCode:        otelcodes.Error,
			wantDescription: "cancelled",
			wantStream:      true,
		},
		{
			name:            "disconnect_mid_stream",
			body:            streamBody,
			responses:       []*extProcPb.ProcessingRequest{sseHeaders, chunk(sseChunk, false)},
			disconnect:      true,
			wantOutcome:     "cancelled",
			wantCode:        otelcodes.Error,
			wantDescription: "cancelled",
			wantStream:      true,
		},
		{
			name:            "stream_cut_off",
			body:            streamBody,
			responses:       []*extProcPb.ProcessingRequest{sseHeaders, chunk(sseChunk, false)},
			wantOutcome:     "failed",
			wantCode:        otelcodes.Error,
			wantDescription: "failed",
			wantStream:      true,
		},
		{
			name:            "buffered_response_cut_off",
			body:            outcomeTestBody,
			responses:       []*extProcPb.ProcessingRequest{jsonHeaders, chunk(`{`, false)},
			wantOutcome:     "failed",
			wantCode:        otelcodes.Error,
			wantDescription: "failed",
			wantStream:      false,
		},
		{
			name:            "error_event_in_stream",
			body:            streamBody,
			responses:       []*extProcPb.ProcessingRequest{sseHeaders, chunk(sseChunk, false), chunk(sseError, true)},
			wantOutcome:     "failed",
			wantCode:        otelcodes.Error,
			wantDescription: errcommon.ModelServerError,
			wantStream:      true,
		},
		{
			name:        "unparsed_request",
			parser:      passthrough.NewPassthroughParser(),
			body:        streamBody,
			responses:   []*extProcPb.ProcessingRequest{sseHeaders, chunk(sseChunk, false), chunk(sseDone, true)},
			wantOutcome: "completed",
			wantCode:    otelcodes.Unset,
			wantStream:  nil,
		},
		{
			name:        "opaque_request_with_known_stream_mode",
			parser:      rawStreamParser{passthrough.NewPassthroughParser()},
			body:        streamBody,
			responses:   []*extProcPb.ProcessingRequest{sseHeaders, chunk(sseChunk, false), chunk(sseDone, true)},
			wantOutcome: "completed",
			wantCode:    otelcodes.Unset,
			wantStream:  true,
		},
		{
			name:        "batched_request_with_opaque_response",
			parser:      sglanghttp.NewSGLangHTTPParser(),
			path:        "/generate",
			body:        batchBody,
			responses:   []*extProcPb.ProcessingRequest{jsonHeaders, chunk(`[]`, true)},
			wantOutcome: "completed",
			wantCode:    otelcodes.Unset,
			wantStream:  false,
		},
		{
			name:        "multipart_stream_request",
			path:        "/v1/audio/transcriptions",
			contentType: "multipart/form-data; boundary=b",
			body:        formBody,
			responses:   []*extProcPb.ProcessingRequest{sseHeaders, chunk(sseChunk, false), chunk(sseDone, true)},
			wantOutcome: "completed",
			wantCode:    otelcodes.Unset,
			wantStream:  true,
		},
		{
			name:        "multipart_request_without_stream_field",
			path:        "/v1/audio/transcriptions",
			contentType: "multipart/form-data; boundary=b",
			body:        fileBody,
			responses:   []*extProcPb.ProcessingRequest{jsonHeaders, chunk(`{}`, true)},
			wantOutcome: "completed",
			wantCode:    otelcodes.Unset,
			wantStream:  false,
		},
		{
			name:        "vertex_stream_method_without_stream_field",
			parser:      vertexai.NewVertexAIParser(),
			path:        vertexPath + "StreamRawPredict",
			contentType: grpcframe.MediaType,
			body:        frame(&aiplatformpb.StreamRawPredictRequest{HttpBody: vertexBody}),
			responses:   []*extProcPb.ProcessingRequest{vertexHeaders, chunk(vertexResponse, true)},
			wantOutcome: "completed",
			wantCode:    otelcodes.Unset,
			wantStream:  nil,
		},
		{
			name:        "vertex_stream_method_with_stream_false",
			parser:      vertexai.NewVertexAIParser(),
			path:        vertexPath + "StreamRawPredict",
			contentType: grpcframe.MediaType,
			body:        frame(&aiplatformpb.StreamRawPredictRequest{HttpBody: vertexNoStreamBody}),
			responses:   []*extProcPb.ProcessingRequest{vertexHeaders, chunk(vertexResponse, true)},
			wantOutcome: "completed",
			wantCode:    otelcodes.Unset,
			wantStream:  nil,
		},
		{
			name:        "vertex_stream_method_with_stream_field",
			parser:      vertexai.NewVertexAIParser(),
			path:        vertexPath + "StreamRawPredict",
			contentType: grpcframe.MediaType,
			body:        frame(&aiplatformpb.StreamRawPredictRequest{HttpBody: vertexStreamBody}),
			responses:   []*extProcPb.ProcessingRequest{vertexHeaders, chunk(vertexResponse, true)},
			wantOutcome: "completed",
			wantCode:    otelcodes.Unset,
			wantStream:  true,
		},
		{
			name:        "vertex_unary_method",
			parser:      vertexai.NewVertexAIParser(),
			path:        vertexPath + "RawPredict",
			contentType: grpcframe.MediaType,
			body:        frame(&aiplatformpb.RawPredictRequest{HttpBody: vertexBody}),
			responses:   []*extProcPb.ProcessingRequest{vertexHeaders, chunk(vertexResponse, true)},
			wantOutcome: "completed",
			wantCode:    otelcodes.Unset,
			wantStream:  false,
		},
		{
			name:       "render_request_skips_response",
			path:       "/v1/completions/render",
			body:       outcomeTestBody,
			wantCode:   otelcodes.Unset,
			wantStream: nil,
		},
		{
			name:            "rejected_stream",
			body:            streamBody,
			rejectErr:       rejected,
			wantOutcome:     "rejected",
			wantCode:        otelcodes.Error,
			wantDescription: rejected.Error(),
			wantStream:      true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			eppmetrics.Register()
			eppmetrics.Reset()
			t.Cleanup(eppmetrics.Reset)
			recorder := tracetest.NewSpanRecorder()
			tp := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder), sdktrace.WithSampler(sdktrace.AlwaysSample()))
			t.Cleanup(func() { _ = tp.Shutdown(context.Background()) })
			useTracerProvider(t, tp)

			ctx, cancel := context.WithCancel(logutil.NewTestLoggerIntoContext(t.Context()))
			t.Cleanup(cancel)
			path := tt.path
			if path == "" {
				path = "/v1/completions"
			}
			reqs := outcomeRequest(path, tt.body)
			if tt.contentType != "" {
				reqs[0] = newRequestHeaders(map[string]string{":path": path, "content-type": tt.contentType})
			}
			if tt.headersOnly {
				reqs = reqs[:1]
			}
			srv := &disconnectingProcessServer{replayProcessServer: replayProcessServer{
				ctx:  ctx,
				reqs: append(reqs, tt.responses...),
			}}
			if tt.disconnect {
				srv.disconnect = cancel
			}
			parser := tt.parser
			if parser == nil {
				parser = openai.NewOpenAIParser()
			}
			var director engine.Director = &answeringDirector{err: tt.rejectErr}
			if tt.cancelInRouting {
				director = &cancellingDirector{cancel: cancel}
			}
			server := newTestStreamingServer(engine.Dependencies{
				Director:       director,
				ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{parser}, logr.Discard()),
			})

			// After a disconnect, Process returns whichever of the stream error or the context error it sees first.
			if err := server.Process(srv); !tt.disconnect && !tt.cancelInRouting {
				require.NoError(t, err)
			}

			var outcome string
			for labels := range requestOutcomes(t) {
				require.Empty(t, outcome)
				outcome = labels[0]
			}
			require.Equal(t, tt.wantOutcome, outcome)
			var spans []sdktrace.ReadOnlySpan
			for _, span := range recorder.Ended() {
				if span.Name() == "request" {
					spans = append(spans, span)
				}
			}
			require.Len(t, spans, 1)
			require.Equal(t, sdktrace.Status{Code: tt.wantCode, Description: tt.wantDescription}, spans[0].Status())
			var stream any
			for _, attr := range spans[0].Attributes() {
				if attr.Key == semconv.GenAIRequestStreamKey {
					stream = attr.Value.AsInterface()
				}
			}
			require.Equal(t, tt.wantStream, stream)
		})
	}
}

// rawStreamParser reads the stream mode of a raw payload whose response stays opaque.
type rawStreamParser struct{ *passthrough.PassthroughParser }

func (p rawStreamParser) ParseRequest(ctx context.Context, body []byte, headers map[string]string) (*fwkrh.ParseResult, error) {
	result, err := p.PassthroughParser.ParseRequest(ctx, body, headers)
	if err == nil {
		result.Body.Stream = true
	}
	return result, err
}

// A rejected request is attributed to the tenant and priority admission saw, so per-tenant
// rejections are visible.
func TestProcessLabelsOutcomeWithFairnessAndPriority(t *testing.T) {
	eppmetrics.Register()
	eppmetrics.Reset()
	t.Cleanup(eppmetrics.Reset)

	srv := &replayProcessServer{ctx: logutil.NewTestLoggerIntoContext(context.Background()), reqs: outcomeRequest("/v1/completions", outcomeTestBody)}
	director := &attributingDirector{fairnessID: "team-a", priority: -1, err: droppedError(errcommon.ResourceExhausted, errcommon.RequestDroppedReasonSaturated)}
	server := newTestStreamingServer(engine.Dependencies{
		Director:       director,
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
	})

	require.NoError(t, server.Process(srv))

	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	var labels map[string]string
	for _, family := range families {
		if family.GetName() == "llm_d_epp_request_outcome_total" {
			require.Len(t, family.GetMetric(), 1)
			labels = map[string]string{}
			for _, label := range family.GetMetric()[0].GetLabel() {
				labels[label.GetName()] = label.GetValue()
			}
		}
	}
	require.Equal(t, "team-a", labels["fairness_id"])
	require.Equal(t, "-1", labels["priority"])
	require.Equal(t, "completions", labels["api_surface"])
	require.Equal(t, "rejected", labels["outcome"])
}

// Requests whose ending the EPP does not observe are left out.
func TestProcessSkipsOutcomeWhenEndingIsNotObserved(t *testing.T) {
	tests := []struct {
		name string
		reqs []*extProcPb.ProcessingRequest
	}{
		{name: "route skips response processing", reqs: outcomeRequest("/v1/completions/render", outcomeTestBody)},
		{name: "stream ends before the body", reqs: outcomeRequest("/v1/completions", outcomeTestBody)[:1]},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			eppmetrics.Register()
			eppmetrics.Reset()
			t.Cleanup(eppmetrics.Reset)

			srv := &replayProcessServer{ctx: logutil.NewTestLoggerIntoContext(context.Background()), reqs: tt.reqs}
			server := newTestStreamingServer(engine.Dependencies{
				Director:       &mockDirector{},
				ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
			})

			require.NoError(t, server.Process(srv))

			require.Empty(t, requestOutcomes(t))
		})
	}
}

// cancellingDirector schedules the request, then the client goes away.
type cancellingDirector struct {
	mockDirector
	cancel context.CancelFunc
}

func (d *cancellingDirector) HandleRequest(_ context.Context, reqCtx *requestcontrol.RequestContext, _ *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	d.cancel()
	return reqCtx, nil
}

// attributingDirector resolves the tenant and priority, then admission rejects the request.
type attributingDirector struct {
	mockDirector
	fairnessID string
	priority   int
	err        error
}

func (d *attributingDirector) HandleRequest(_ context.Context, reqCtx *requestcontrol.RequestContext, _ *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	reqCtx.SchedulingRequest = &fwksched.InferenceRequest{FairnessID: d.fairnessID}
	reqCtx.Priority = d.priority
	return reqCtx, d.err
}

// requestOutcomes returns llm_d_epp_request_outcome_total keyed by {outcome, reason}.
func requestOutcomes(t *testing.T) map[[2]string]float64 {
	t.Helper()

	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	got := map[[2]string]float64{}
	for _, family := range families {
		if family.GetName() != "llm_d_epp_request_outcome_total" {
			continue
		}
		for _, metric := range family.GetMetric() {
			var key [2]string
			for _, label := range metric.GetLabel() {
				switch label.GetName() {
				case "outcome":
					key[0] = label.GetValue()
				case "reason":
					key[1] = label.GetValue()
				}
			}
			got[key] += metric.GetCounter().GetValue()
		}
	}
	return got
}
