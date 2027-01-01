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

	configPb "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	envoyTypePb "github.com/envoyproxy/go-control-plane/envoy/type/v3"
	"github.com/go-logr/logr"
	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/require"
	otelcodes "go.opentelemetry.io/otel/codes"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"google.golang.org/grpc/codes"
	"sigs.k8s.io/controller-runtime/pkg/log"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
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
	causes []fwkrh.TerminationCause
}

func (d *answeringDirector) HandleRequest(_ context.Context, reqCtx *requestcontrol.RequestContext, _ *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	reqCtx.TargetPod = &fwkdl.EndpointMetadata{Address: "10.0.3.7", Port: "8000"}
	reqCtx.AnswerStatus = d.answer
	reqCtx.AnswerReason = d.reason
	return reqCtx, nil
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

type panickingDirector struct {
	mockDirector
	panicOnRequest     bool
	panicOnResponseEnd bool
	budget             *engine.RequestBodyBudget
	usedAtRequestPanic int64
}

func (d *panickingDirector) HandleRequest(ctx context.Context, reqCtx *requestcontrol.RequestContext, body *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	if d.panicOnRequest {
		if d.budget != nil {
			d.usedAtRequestPanic = d.budget.UsedBytes()
		}
		panic("director request boom")
	}
	return d.mockDirector.HandleRequest(ctx, reqCtx, body)
}

func (d *panickingDirector) HandleResponseBody(_ context.Context, reqCtx *requestcontrol.RequestContext, endOfStream bool) *requestcontrol.RequestContext {
	if d.panicOnResponseEnd && endOfStream {
		panic("director response boom")
	}
	return reqCtx
}

func TestProcessRecordsFailedOutcomeOnPanic(t *testing.T) {
	tests := []struct {
		name     string
		reqs     []*extProcPb.ProcessingRequest
		director *panickingDirector
	}{
		{
			name:     "during_request",
			reqs:     outcomeRequest("/v1/completions", outcomeTestBody),
			director: &panickingDirector{panicOnRequest: true},
		},
		{
			name:     "after_response_complete",
			reqs:     append(outcomeRequest("/v1/completions", outcomeTestBody), outcomeResponse("200")...),
			director: &panickingDirector{panicOnResponseEnd: true},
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

			srv := &replayProcessServer{
				ctx:  logutil.NewTestLoggerIntoContext(context.Background()),
				reqs: tt.reqs,
			}
			server := newBudgetTestServer(tt.director, int64(len(outcomeTestBody)))
			tt.director.budget = server.requestBodyBudget

			// Process does not recover panics itself; it records Internal before Session.Close unwinds.
			require.Panics(t, func() { _ = server.Process(srv) })
			if tt.director.panicOnRequest {
				require.EqualValues(t, len(outcomeTestBody), tt.director.usedAtRequestPanic)
			}
			require.Zero(t, server.requestBodyBudget.UsedBytes())

			require.Equal(t, map[[2]string]float64{{"failed", errcommon.Internal}: 1}, requestOutcomes(t))
			require.InDelta(t, 1.0, requestErrorCount(t, errcommon.Internal), 1e-9)

			var requestSpans tracetest.SpanStubs
			for _, span := range exporter.GetSpans() {
				if span.Name == "request" {
					requestSpans = append(requestSpans, span)
				}
			}
			require.Len(t, requestSpans, 1)
			require.Equal(t, otelcodes.Error, requestSpans[0].Status.Code)
		})
	}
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
