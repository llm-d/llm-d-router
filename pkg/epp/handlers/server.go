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
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"

	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/go-logr/logr"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"k8s.io/apimachinery/pkg/util/sets"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/envoy"
	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

// EvictChannelLookup binds eviction cancellation hooks for in-flight requests.
type EvictChannelLookup = engine.EvictionLookup

// Director drives request scheduling and response lifecycle hooks.
type Director = engine.Director

// Datastore provides read access to the InferencePool and its endpoints.
type Datastore = engine.Datastore

func NewStreamingServer(datastore Datastore, director Director, parserRegistry *parsing.ParserRegistry, maxPoolBufferSize int) *StreamingServer {
	return &StreamingServer{
		director:          director,
		datastore:         datastore,
		parserRegistry:    parserRegistry,
		maxPoolBufferSize: maxPoolBufferSize,
		bufferPool: sync.Pool{
			New: func() any {
				return new(bytes.Buffer)
			},
		},
	}
}

// NewStreamingServerWithEngine creates an ext_proc server backed by eng.
// Session dependencies, body size limits, the shared request-body budget, and
// its metric provider come from eng. Returning ExternalProcessorServer keeps
// callers from invoking legacy StreamingServer setters that would be ignored
// or replace the shared budget.
func NewStreamingServerWithEngine(eng *engine.Engine, maxPoolBufferSize int, requestBodyTimeout time.Duration) extProcPb.ExternalProcessorServer {
	s := &StreamingServer{
		engine:             eng,
		maxPoolBufferSize:  maxPoolBufferSize,
		requestBodyTimeout: requestBodyTimeout,
		bufferPool: sync.Pool{
			New: func() any {
				return new(bytes.Buffer)
			},
		},
	}
	if eng != nil {
		s.maxRequestBodySize = eng.MaxRequestBodySize()
		s.requestBodyBudget = eng.RequestBodyBudget()
	}
	return s
}

// SetEvictChannelLookup sets the eviction lookup for eviction support.
func (s *StreamingServer) SetEvictChannelLookup(lookup EvictChannelLookup) {
	s.evictionLookup = lookup
}

// SetTraceBaggageKeys sets the W3C Baggage keys whose entries are recorded as
// attributes on the request span. Empty by default, which records none.
func (s *StreamingServer) SetTraceBaggageKeys(keys []string) {
	s.traceBaggageKeys = nil
	for _, key := range keys {
		if key = strings.TrimSpace(key); key != "" {
			s.traceBaggageKeys = append(s.traceBaggageKeys, key)
		}
	}
}

// SetEmitEndpointScores controls whether the per-endpoint scheduler scores are emitted in the
// request-path dynamic metadata under metadata.DestinationEndpointScoresKey. Off by default.
func (s *StreamingServer) SetEmitEndpointScores(enabled bool) {
	s.emitEndpointScores = enabled
}

// SetToolCallingTelemetryEnabled controls tool-specific request and response observations.
func (s *StreamingServer) SetToolCallingTelemetryEnabled(enabled bool) {
	s.toolCallingTelemetryEnabled = enabled
}

// SetMaxRequestBodySize caps the request body in bytes. A larger body is answered with 413.
// Zero disables the cap.
func (s *StreamingServer) SetMaxRequestBodySize(n int) {
	s.maxRequestBodySize = n
}

// SetRequestBodyMemoryLimit caps total buffered request body bytes across concurrent streams.
// Zero disables the shared budget.
func (s *StreamingServer) SetRequestBodyMemoryLimit(limit int64) {
	s.requestBodyBudget = engine.NewRequestBodyBudget(limit)
	if s.requestBodyBudget != nil {
		metrics.SetRequestBodyBufferedBytesProvider(s.requestBodyBudget.UsedBytes)
	} else {
		metrics.SetRequestBodyBufferedBytesProvider(nil)
	}
}

// SetRequestBodyTimeout rejects a request with 408 when the full request body does not arrive
// within d, releasing any buffered bytes it holds. Zero disables the timeout.
func (s *StreamingServer) SetRequestBodyTimeout(d time.Duration) {
	s.requestBodyTimeout = d
}

// SetResponders sets the plugins that may answer a request instead of routing it. They are
// asked in the given order.
func (s *StreamingServer) SetResponders(responders []fwkrh.Responder) {
	s.responders = responders
}

// SetForwardInputControlHeaders makes the server forward the client's
// input-control headers to the chosen endpoint.
func (s *StreamingServer) SetForwardInputControlHeaders(forward bool) {
	s.forwardInputControlHeaders = forward
}

// StreamingServer implements the Envoy external processing server as a thin
// adapter over engine.Session.
type StreamingServer struct {
	engine                      *engine.Engine
	datastore                   Datastore
	director                    Director
	parserRegistry              *parsing.ParserRegistry
	evictionLookup              EvictChannelLookup
	bufferPool                  sync.Pool
	maxPoolBufferSize           int
	emitEndpointScores          bool
	toolCallingTelemetryEnabled bool
	traceBaggageKeys            []string
	maxRequestBodySize          int
	requestBodyBudget           *engine.RequestBodyBudget
	requestBodyTimeout          time.Duration
	responders                  []fwkrh.Responder
	forwardInputControlHeaders  bool
}

func (s *StreamingServer) newSession(ctx context.Context) *engine.Session {
	if s.engine != nil {
		return s.engine.NewSession(ctx)
	}
	return engine.NewSession(ctx, s.sessionDeps())
}

func (s *StreamingServer) sessionDeps() engine.SessionDeps {
	return engine.SessionDeps{
		Datastore:                   s.datastore,
		Director:                    s.director,
		ParserRegistry:              s.parserRegistry,
		EvictionLookup:              s.evictionLookup,
		Responders:                  s.responders,
		TraceBaggageKeys:            s.traceBaggageKeys,
		SpanKind:                    trace.SpanKindServer,
		EmitEndpointScores:          s.emitEndpointScores,
		ToolCallingTelemetryEnabled: s.toolCallingTelemetryEnabled,
		ForwardInputControlHeaders:  s.forwardInputControlHeaders,
	}
}

// RequestContext holds per-request state for callers invoking HandleRequestHeaders,
// HandleResponseHeaders, or HandleResponseBody directly outside Process.
type RequestContext struct {
	requestcontrol.RequestContext
	streamState
	session     *engine.Session
	reqInbound  inboundRequest
	respInbound inboundResponse
}

func (r *RequestContext) ensureSession(ctx context.Context, s *StreamingServer) *engine.Session {
	if r.session == nil {
		r.session = s.newSession(ctx)
	}
	r.session.RequestContext = r.RequestContext
	return r.session
}

func (r *RequestContext) updateStateAndSendIfNeeded(srv extProcPb.ExternalProcessor_ProcessServer, logger logr.Logger, _ trace.Span) error {
	return r.sendIfNeeded(srv, r.session, logger)
}

type streamState struct {
	requestState    streamRequestState
	reqHeaderResp   *extProcPb.ProcessingResponse
	reqBodyResp     []*extProcPb.ProcessingResponse
	respHeaderResp  *extProcPb.ProcessingResponse
	respBodyResp    []*extProcPb.ProcessingResponse
	respTrailerResp *extProcPb.ProcessingResponse
	localResp       *extProcPb.ProcessingResponse
}

// inboundRequest is what the handler records about the request headers frame it
// received from Envoy.
type inboundRequest struct {
	headers          map[string]string
	duplicates       sets.Set[string]
	populated        bool
	webSocketUpgrade bool
	grpcContentType  bool
	grpcTETrailers   bool
	traceHeaders     http.Header
}

// inboundResponse is what the handler records about the response headers frame
// it received from Envoy.
type inboundResponse struct {
	headers    map[string]string
	duplicates sets.Set[string]
	populated  bool
}

type streamRequestState int

const (
	requestReceived streamRequestState = iota
	headerRequestResponseComplete
	bodyRequestResponsesComplete
	responseReceived
	headerResponseResponseComplete
	bodyResponseResponsesComplete
	requestResponseProcessingSkipped
	requestAnsweredLocal
)

type recvResult struct {
	req *extProcPb.ProcessingRequest
	err error
}

func sendImmediateResponse(ctx context.Context, srv extProcPb.ExternalProcessor_ProcessServer, logger logr.Logger, resp *extProcPb.ProcessingResponse) error {
	if err := srv.Send(resp); err != nil {
		if ctx.Err() == context.Canceled {
			logger.V(logutil.DEBUG).Info("Request stream cancelled while sending response")
			return ctx.Err()
		}
		logger.Error(err, "Send failed")
		return status.Errorf(codes.Unknown, "failed to send response back to Envoy: %v", err)
	}
	return nil
}

func grpcStatusFromTrailers(trailers *extProcPb.HttpTrailers) string {
	for _, header := range trailers.GetTrailers().GetHeaders() {
		if header.GetKey() == grpcframe.HeaderStatus {
			return envoy.GetHeaderValue(header)
		}
	}
	return ""
}

func (s *StreamingServer) putBuffer(buf *bytes.Buffer) {
	buf.Reset()
	if s.poolKeeps(buf) {
		s.bufferPool.Put(buf)
	}
}

func (s *StreamingServer) poolKeeps(buf *bytes.Buffer) bool {
	return s.maxPoolBufferSize == 0 || buf.Cap() <= s.maxPoolBufferSize
}

func (s *StreamingServer) Process(srv extProcPb.ExternalProcessor_ProcessServer) error {
	ctx := srv.Context()
	logger := log.FromContext(ctx)
	loggerTrace := logger.V(logutil.TRACE)
	loggerTrace.Info("Processing")

	sess := s.newSession(ctx)

	var buf *bytes.Buffer
	defer func() {
		if buf != nil {
			s.putBuffer(buf)
		}
	}()
	var reserved int64
	var reservation *engine.RequestBodyReservation
	releaseBody := func() {
		if reservation != nil {
			reservation.Release()
			reservation = nil
		}
		if reserved > 0 && s.requestBodyBudget != nil {
			s.requestBodyBudget.Release(reserved)
			reserved = 0
		}
	}
	defer releaseBody()
	// Close runs before releaseBody and putBuffer so cleanup hooks keep the body reserved.
	defer sess.Close(ctx)

	var bodyTimer *time.Timer
	var bodyTimeoutC <-chan time.Time
	if s.requestBodyTimeout > 0 {
		bodyTimer = time.NewTimer(s.requestBodyTimeout)
		bodyTimeoutC = bodyTimer.C
	}
	stopBodyTimer := func() {
		if bodyTimer != nil {
			bodyTimer.Stop()
			bodyTimer = nil
		}
		bodyTimeoutC = nil
	}
	defer stopBodyTimer()

	var st streamState
	var respBodyMode engine.BodyMode
	var headersReceived bool
	var requestEnded bool

	// An unbuffered handoff bounds in-flight decoded chunks to one per stream so
	// bursts of large uploads cannot pile up ahead of budget checks.
	recvCh := make(chan recvResult)
	readerDone := make(chan struct{})
	defer close(readerDone)
	streamDone := srv.Context().Done()
	go func() {
		for {
			req, err := srv.Recv()
			select {
			case recvCh <- recvResult{req: req, err: err}:
			case <-readerDone:
				return
			case <-streamDone:
				return
			}
			if err != nil {
				return
			}
		}
	}()

	sessDone := sess.Context().Done()

	for {
		var req *extProcPb.ProcessingRequest
		var recvErr error

		select {
		case result := <-recvCh:
			req = result.req
			recvErr = result.err
		case <-bodyTimeoutC:
			stopBodyTimer()
			err := errcommon.Error{
				Code: errcommon.RequestTimeout,
				Msg:  fmt.Sprintf("request body not received within %s", s.requestBodyTimeout),
			}
			sess.RecordError(err)
			return sendRequestError(ctx, srv, sess, logger, err)
		case <-sessDone:
			if reply := sess.EvictionReply(); reply != nil {
				return srv.Send(localReplyToImmediateResponse(reply))
			}
			if ctx.Err() != nil {
				return ctx.Err()
			}
			sessDone = nil
			continue
		case <-ctx.Done():
			return ctx.Err()
		}

		if recvErr == io.EOF || status.Code(recvErr) == codes.Canceled {
			return nil
		}
		if recvErr != nil {
			return status.Errorf(codes.Unknown, "cannot receive stream request: %v", recvErr)
		}

		switch req.GetRequest() {
		case (*extProcPb.ProcessingRequest_RequestHeaders)(nil), (*extProcPb.ProcessingRequest_RequestBody)(nil),
			(*extProcPb.ProcessingRequest_RequestTrailers)(nil), (*extProcPb.ProcessingRequest_ResponseHeaders)(nil),
			(*extProcPb.ProcessingRequest_ResponseBody)(nil), (*extProcPb.ProcessingRequest_ResponseTrailers)(nil):
			return status.Error(codes.InvalidArgument, "missing ext-proc request message")
		}

		var err error
		switch v := req.GetRequest().(type) {
		case *extProcPb.ProcessingRequest_RequestHeaders:
			if headersReceived || requestEnded || buf != nil {
				err = errcommon.Error{Code: errcommon.BadRequest, Msg: "unexpected request headers"}
				sess.RecordError(err)
				break
			}
			headersReceived = true
			if v.RequestHeaders.GetEndOfStream() {
				requestEnded = true
				stopBodyTimer()
			}
			var reqIn inboundRequest
			reqIn.populate(nil, v)
			hdrCtx := tracing.ExtractGRPCMetadata(ctx)
			var action engine.HeaderAction
			action, err = sess.OnRequestHeaders(hdrCtx, reqIn.toEngineInput(v.RequestHeaders.GetEndOfStream()))
			if callCtx := sess.CallContext(); callCtx != nil {
				ctx = callCtx
				logger = log.FromContext(ctx)
				loggerTrace = logger.V(logutil.TRACE)
			}
			if err != nil {
				break
			}
			if action.NeedBody {
				if err = s.checkRequestBodyHeaderLimits(sess.Request.Headers); err != nil {
					sess.RecordError(err)
					break
				}
			} else if action.Decision != nil {
				applyHeaderDecision(&st, action.Decision)
			}
		case *extProcPb.ProcessingRequest_RequestBody, *extProcPb.ProcessingRequest_RequestTrailers:
			if requestEnded {
				err = errcommon.Error{Code: errcommon.BadRequest, Msg: "unexpected request message after end of body"}
				sess.RecordError(err)
				break
			}
			// Request trailers end the body: Envoy then sends the last body chunk without EndOfStream.
			trailers := req.GetRequestTrailers() != nil
			chunk := req.GetRequestBody().GetBody()
			loggerTrace.Info("Incoming body chunk", "EoS", req.GetRequestBody().GetEndOfStream(), "trailers", trailers)
			if buf == nil {
				buf = s.bufferPool.Get().(*bytes.Buffer)
				buf.Reset()
			}
			if s.maxRequestBodySize > 0 && len(chunk) > s.maxRequestBodySize-buf.Len() {
				err = errcommon.Error{
					Code: errcommon.PayloadTooLarge,
					Msg:  fmt.Sprintf("request body exceeds the %d-byte limit", s.maxRequestBodySize),
				}
				sess.RecordError(err)
				break
			}
			if s.requestBodyBudget != nil && len(chunk) > 0 {
				if !s.requestBodyBudget.TryReserve(int64(len(chunk))) {
					err = engine.RejectRequestBodyBudget()
					sess.RecordError(err)
					break
				}
				reserved += int64(len(chunk))
			}
			buf.Write(chunk)
			if rb := req.GetRequestBody(); rb != nil {
				rb.Body = nil
			}

			if req.GetRequestBody().GetEndOfStream() || trailers {
				requestEnded = true
				stopBodyTimer()
				loggerTrace.Info("decoding")
				inboundBody := buf.Bytes()
				var rawBody []byte
				if !s.poolKeeps(buf) {
					rawBody = inboundBody
					buf = nil
				} else {
					rawBody = make([]byte, len(inboundBody))
					copy(rawBody, inboundBody)
				}

				bodyCtx := ctx
				if reserved > 0 && s.requestBodyBudget != nil {
					reservation = s.requestBodyBudget.NewReservation(reserved)
					reserved = 0
					bodyCtx = fwkrequest.WithRequestBodyRetention(bodyCtx, reservation.Retain)
				}
				var decision engine.RoutingDecision
				if buf != nil {
					decision, err = sess.OnRequestBodyWithBaseline(bodyCtx, rawBody, inboundBody, envoy.ExtractMetadataValues(req))
					// Keep buf out of the pool while the tool-calling snapshot references inboundBody.
					if sess.HasInboundToolSnapshot() {
						buf.Reset()
					} else {
						s.putBuffer(buf)
						buf = nil
					}
				} else {
					decision, err = sess.OnRequestBody(bodyCtx, rawBody, envoy.ExtractMetadataValues(req))
				}
				if err != nil {
					break
				}
				if decision.Kind == engine.DecisionLocalReply {
					resp := localReplyToImmediateResponse(decision.LocalReply)
					if sendErr := sendImmediateResponse(ctx, srv, logger, resp); sendErr != nil {
						if !errors.Is(sendErr, context.Canceled) {
							sess.RecordError(sendErr)
						}
						return sendErr
					}
					sess.MarkAnswered()
					logger.V(logutil.DEFAULT).Info("Answered request without forwarding", "status", sess.AnswerStatus, "reason", sess.AnswerReason)
					return nil
				}
				st.reqHeaderResp = decisionToRequestHeaderResponse(&decision)
				bodyToSend := decision.MutatedBody
				if bodyToSend == nil {
					bodyToSend = rawBody
				}
				st.reqBodyResp = envoy.GenerateRequestBodyResponses(bodyToSend, !trailers)
				if trailers {
					st.reqBodyResp = append(st.reqBodyResp, &extProcPb.ProcessingResponse{
						Response: &extProcPb.ProcessingResponse_RequestTrailers{RequestTrailers: &extProcPb.TrailersResponse{}},
					})
				}
				if decision.SkipResponseProcessing {
					st.requestState = requestResponseProcessingSkipped
				}
			}
		case *extProcPb.ProcessingRequest_ResponseHeaders:
			var respIn inboundResponse
			meta := respIn.populate(nil, v, loggerTrace)
			action := sess.OnResponseHeaders(ctx, engine.ResponseHeadersInput{
				Headers:       respIn.headers,
				Duplicates:    respIn.duplicates,
				GRPCStatus:    meta.grpcStatus,
				HasGRPCStatus: meta.hasGRPCStatus,
				Metadata:      envoy.ExtractMetadataValues(req),
				EndOfStream:   v.ResponseHeaders.GetEndOfStream(),
			})
			respBodyMode = action.BodyMode
			st.requestState = responseReceived
			st.respHeaderResp = actionToResponseHeaderResponse(action)
		case *extProcPb.ProcessingRequest_ResponseBody:
			endOfStream := v.ResponseBody.GetEndOfStream()
			out, dynMeta := sess.OnResponseBodyChunk(ctx, v.ResponseBody.GetBody(), endOfStream)
			if respBodyMode == engine.BodyModeStream || respBodyMode == engine.BodyModeOpaque || endOfStream {
				st.respBodyResp = generateResponseBodyResponses(out, endOfStream, dynMeta)
			}
		case *extProcPb.ProcessingRequest_ResponseTrailers:
			var trailers map[string]string
			if gs := grpcStatusFromTrailers(v.ResponseTrailers); gs != "" {
				trailers = map[string]string{grpcframe.HeaderStatus: gs}
			}
			sess.OnResponseTrailers(ctx, trailers)
			wasComplete := sess.ResponseComplete()
			out, dynMeta := sess.OnResponseBodyChunk(ctx, nil, true)
			if !wasComplete {
				if respBodyMode != engine.BodyModeStream || len(out) > 0 {
					st.respBodyResp = generateResponseBodyResponses(out, false, dynMeta)
				}
			}
			st.respTrailerResp = &extProcPb.ProcessingResponse{
				Response: &extProcPb.ProcessingResponse_ResponseTrailers{
					ResponseTrailers: &extProcPb.TrailersResponse{},
				},
			}
			if !wasComplete && len(st.respBodyResp) == 0 && dynMeta != nil {
				st.respTrailerResp.DynamicMetadata = dynMeta
			}
		default:
			return status.Error(codes.InvalidArgument, "missing ext-proc request message")
		}

		if err != nil {
			return sendRequestError(ctx, srv, sess, logger, err)
		}
		loggerTrace.Info("checking", "request state", st.requestState)
		if sendErr := st.sendIfNeeded(srv, sess, logger); sendErr != nil {
			return sendErr
		}
		if st.requestState == bodyRequestResponsesComplete {
			releaseBody()
		}
		if st.requestState == requestResponseProcessingSkipped {
			logger.V(logutil.DEFAULT).Info("EPP skipped response interception, routed request",
				"targetEndpoint", sess.TargetEndpoint,
				"targetModel", sess.TargetModelName)
			return nil
		}
		if st.requestState == requestAnsweredLocal {
			return nil
		}
	}
}

func sendRequestError(ctx context.Context, srv extProcPb.ExternalProcessor_ProcessServer, sess *engine.Session, logger logr.Logger, requestErr error) error {
	if ctx.Err() == context.Canceled {
		logger.V(logutil.DEBUG).Info("Request stream cancelled")
		return ctx.Err()
	}
	logger.Error(requestErr, "Failed to process request")
	resp, err := envoy.BuildErrResponse(requestErr, sess.APIType(), sess.RequestID())
	if err != nil {
		return err
	}
	return sendImmediateResponse(ctx, srv, logger, resp)
}

// sendIfNeeded sends queued responses in FULL_DUPLEX_STREAMING order: Header -> Body -> Trailer.
func (st *streamState) sendIfNeeded(srv extProcPb.ExternalProcessor_ProcessServer, sess *engine.Session, logger logr.Logger) error {
	loggerTrace := logger.V(logutil.TRACE)

	if st.requestState == requestResponseProcessingSkipped {
		if st.reqHeaderResp != nil {
			if err := srv.Send(st.reqHeaderResp); err != nil {
				logger.Error(err, "error sending response")
				return status.Errorf(codes.Unknown, "failed to send response back to Envoy: %v", err)
			}
		}
		for _, response := range st.reqBodyResp {
			if err := srv.Send(response); err != nil {
				logger.Error(err, "error sending response")
				return status.Errorf(codes.Unknown, "failed to send response back to Envoy: %v", err)
			}
		}
		return nil
	}

	if st.requestState == requestAnsweredLocal {
		loggerTrace.Info("Sending ImmediateResponse for locally-answered request", "obj", st.localResp)
		return srv.Send(st.localResp)
	}

	if st.requestState == requestReceived && st.reqHeaderResp != nil {
		loggerTrace.Info("Sending request header response", "obj", st.reqHeaderResp)
		if err := srv.Send(st.reqHeaderResp); err != nil {
			logger.Error(err, "error sending response")
			return status.Errorf(codes.Unknown, "failed to send response back to Envoy: %v", err)
		}
		st.requestState = headerRequestResponseComplete
	}
	if st.requestState == headerRequestResponseComplete && len(st.reqBodyResp) > 0 {
		loggerTrace.Info("Sending request body response(s)")
		for _, response := range st.reqBodyResp {
			if err := srv.Send(response); err != nil {
				return status.Errorf(codes.Unknown, "failed to send response back to Envoy: %v", err)
			}
		}
		if sess != nil {
			logger.V(logutil.DEFAULT).Info("EPP sent request body response(s) to proxy", "modelName", sess.IncomingModelName, "targetModelName", sess.TargetModelName)
			sess.MarkRequestSent()
		}
		st.requestState = bodyRequestResponsesComplete
		st.reqBodyResp = nil
	}
	if st.requestState == responseReceived && st.respHeaderResp != nil {
		loggerTrace.Info("Sending response header response", "obj", st.respHeaderResp)
		if err := srv.Send(st.respHeaderResp); err != nil {
			return status.Errorf(codes.Unknown, "failed to send response back to Envoy: %v", err)
		}
		st.requestState = headerResponseResponseComplete
		if sess != nil && sess.ResponseComplete() {
			sess.MarkForwardedResponseComplete()
		}
	}
	if st.requestState == headerResponseResponseComplete {
		loggerTrace.Info("Sending response body response(s)")
		for _, response := range st.respBodyResp {
			if err := srv.Send(response); err != nil {
				return status.Errorf(codes.Unknown, "failed to send response back to Envoy: %v", err)
			}
			if sess != nil {
				body := response.GetResponseBody().GetResponse().GetBodyMutation().GetStreamedResponse()
				sess.ObserveForwardedResponse(body.GetBody(), body.GetEndOfStream())
				if body.GetEndOfStream() {
					sess.MarkForwardedResponseComplete()
				}
			}
		}
		if sess != nil && sess.ResponseComplete() {
			logger.V(logutil.DEFAULT).Info("EPP sent response body back to proxy")
			st.requestState = bodyResponseResponsesComplete
		}
		st.respBodyResp = nil
	}
	if st.requestState == bodyResponseResponsesComplete && st.respTrailerResp != nil {
		if sess != nil {
			sess.ObserveForwardedResponse(nil, true)
		}
		if err := srv.Send(st.respTrailerResp); err != nil {
			return status.Errorf(codes.Unknown, "failed to send response back to Envoy: %v", err)
		}
		if sess != nil {
			sess.MarkForwardedResponseComplete()
		}
		logger.V(logutil.DEBUG).Info("EPP sent trailer back to proxy")
	}
	return nil
}
