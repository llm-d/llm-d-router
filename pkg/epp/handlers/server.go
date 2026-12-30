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
	"sync"
	"time"

	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/go-logr/logr"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/types/known/structpb"
	"k8s.io/apimachinery/pkg/util/sets"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/envoy"
	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
)

// Director drives request scheduling and response lifecycle hooks.
type Director = engine.Director

// NewStreamingServerWithEngine creates an ext_proc server backed by eng.
// Session dependencies, body size limits, the shared request-body budget, and
// its metric provider come from eng.
func NewStreamingServerWithEngine(eng *engine.Engine, maxPoolBufferSize int, requestBodyTimeout time.Duration) extProcPb.ExternalProcessorServer {
	return newStreamingServerWithEngine(eng, maxPoolBufferSize, requestBodyTimeout)
}

func newStreamingServerWithEngine(eng *engine.Engine, maxPoolBufferSize int, requestBodyTimeout time.Duration) *StreamingServer {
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
		s.requestBodyBudget = eng.RequestBodyBudget()
	}
	return s
}

// joinChunks copies chunks into a single contiguous slice of size bytes.
func joinChunks(chunks [][]byte, size int) []byte {
	body := make([]byte, size)
	off := 0
	for _, chunk := range chunks {
		off += copy(body[off:], chunk)
	}
	return body
}

// maxBufferedChunks bounds the per-chunk references collected before a request
// body switches to the pooled bytes.Buffer. Normal gRPC frames are large, so
// only uploads split into hundreds of tiny chunks reach it; bounding them keeps
// slice headers from outgrowing the body itself.
const maxBufferedChunks = 512

// StreamingServer implements the Envoy external processing server as a thin
// adapter over engine.Session.
type StreamingServer struct {
	engine             *engine.Engine
	bufferPool         sync.Pool
	maxPoolBufferSize  int
	requestBodyBudget  *engine.RequestBodyBudget
	requestBodyTimeout time.Duration
}

func (s *StreamingServer) newSession(ctx context.Context) *engine.Session {
	if s.engine != nil {
		return s.engine.NewSession(ctx)
	}
	return engine.NewSession(ctx, engine.SessionDeps{SpanKind: trace.SpanKindServer})
}

type streamState struct {
	requestState    streamRequestState
	reqHeaderResp   *extProcPb.ProcessingResponse
	reqBodyResp     []*extProcPb.ProcessingResponse
	respHeaderResp  *extProcPb.ProcessingResponse
	respBodySingle  *extProcPb.ProcessingResponse
	respBodyResp    []*extProcPb.ProcessingResponse
	responseBody    responseBodyEnvelope
	respTrailerResp *extProcPb.ProcessingResponse
	localResp       *extProcPb.ProcessingResponse
}

// queueResponseBody stages the response body frames for the next sendIfNeeded.
// A chunk that fits in one frame reuses the stream's envelope; larger chunks
// are split into freshly allocated frames.
func (st *streamState) queueResponseBody(body []byte, endOfStream bool, dynamicMetadata *structpb.Struct) {
	if len(body) <= envoy.BodyByteLimit {
		st.respBodySingle = st.responseBody.message(body, endOfStream, dynamicMetadata)
		st.respBodyResp = nil
		return
	}
	st.respBodySingle = nil
	st.respBodyResp = generateResponseBodyResponses(body, endOfStream, dynamicMetadata)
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
	// ctrl marks a wake-up sent by the watcher when the response stream's
	// cancellation context closes.
	ctrl bool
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
	// Tool-calling telemetry compares the forwarded body with an unmodified
	// baseline, so those streams keep a separate copy of the collected chunks.
	needsBaseline := sess.NeedsRequestBodyBaseline()

	var buf *bytes.Buffer
	defer func() {
		if buf != nil {
			s.putBuffer(buf)
		}
	}()
	// Request body chunks are collected as references and assembled once at end
	// of stream, instead of growing a contiguous bytes.Buffer as chunks arrive.
	// The inline array keeps the usual few-chunk stream allocation-free.
	var chunkScratch [8][]byte
	chunks := chunkScratch[:0]
	var chunksSize int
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
	go func() {
		for {
			req, err := srv.Recv()
			msg := recvResult{req: req, err: err}
			// A slot that is free takes the frame without a select; otherwise
			// wait for the slot or for Process to return. A canceled stream
			// surfaces through Recv itself.
			select {
			case recvCh <- msg:
			default:
				select {
				case recvCh <- msg:
				case <-readerDone:
					return
				}
			}
			if err != nil {
				return
			}
		}
	}()

	ctxDone := ctx.Done()
	// stopCh is the one cancellation channel watched while the stream is
	// idle: the caller context until response processing starts, then the
	// eviction-aware session context, which is derived from the caller
	// context and so also closes with it.
	stopCh := ctxDone
	evictionWatched := false
	// Once response processing starts, cancellation is delivered through
	// recvCh by the watcher below, so the hot loop blocks on a plain receive
	// instead of going through the multi-way select for every frame.
	watchedReceive := false
	// stopStream handles stopCh or a watcher wake-up. It reports whether the
	// stream ends and with what error; otherwise ctxDone alone is still watched.
	stopStream := func() (bool, error) {
		if evictionWatched {
			if reply := sess.EvictionReply(); reply != nil {
				return true, srv.Send(localReplyToImmediateResponse(reply))
			}
			if ctx.Err() != nil {
				return true, ctx.Err()
			}
			evictionWatched = false
			stopCh = ctxDone
			return false, nil
		}
		return true, ctx.Err()
	}

	for {
		var result recvResult
		if watchedReceive {
			result = <-recvCh
			if result.ctrl {
				if stop, err := stopStream(); stop {
					return err
				}
				continue
			}
		} else {
			// A frame that is already waiting is taken without the multi-way
			// select; only an idle stream waits on the timer and cancellation.
			select {
			case result = <-recvCh:
			default:
				select {
				case result = <-recvCh:
				case <-bodyTimeoutC:
					stopBodyTimer()
					err := errcommon.Error{
						Code: errcommon.RequestTimeout,
						Msg:  fmt.Sprintf("request body not received within %s", s.requestBodyTimeout),
					}
					sess.RecordError(err)
					return sendRequestError(ctx, srv, sess, logger, err)
				case <-stopCh:
					if stop, err := stopStream(); stop {
						return err
					}
					continue
				}
			}
		}
		req := result.req
		recvErr := result.err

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
			reqIn.populate(v)
			hdrCtx := tracing.ExtractGRPCMetadata(ctx)
			var action engine.HeaderAction
			action, err = sess.OnRequestHeaders(hdrCtx, reqIn.toEngineInput(v.RequestHeaders.GetEndOfStream()))
			if callCtx := sess.CallContext(); callCtx != nil {
				ctx = callCtx
				ctxDone = ctx.Done()
				if !evictionWatched {
					stopCh = ctxDone
				}
				logger = sess.Logger()
				loggerTrace = logger.V(logutil.TRACE)
			}
			if err != nil {
				break
			}
			if action.NeedBody {
				if err = s.engine.CheckRequestBodyHeaderLimits(sess.Request.Headers); err != nil {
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
			if loggerTrace.Enabled() {
				loggerTrace.Info("Incoming body chunk", "EoS", req.GetRequestBody().GetEndOfStream(), "trailers", trailers)
			}
			buffered := chunksSize
			if buf != nil {
				buffered = buf.Len()
			}
			var added int64
			if added, err = s.engine.ReserveRequestBodyChunk(buffered, len(chunk)); err != nil {
				sess.RecordError(err)
				break
			}
			reserved += added
			if buf == nil {
				chunks = append(chunks, chunk)
				chunksSize += len(chunk)
				if len(chunks) > maxBufferedChunks {
					// Many tiny chunks: continue in the pooled buffer so the
					// slice headers stay bounded.
					buf = s.bufferPool.Get().(*bytes.Buffer)
					buf.Reset()
					for _, c := range chunks {
						buf.Write(c)
					}
					clear(chunks)
					chunks = nil
					chunksSize = 0
				}
			} else {
				buf.Write(chunk)
			}
			if rb := req.GetRequestBody(); rb != nil {
				rb.Body = nil
			}

			if req.GetRequestBody().GetEndOfStream() || trailers {
				requestEnded = true
				stopBodyTimer()
				loggerTrace.Info("decoding")
				var inboundBody []byte
				var baseline []byte
				var rawBody []byte
				if buf != nil {
					// Parsers may return strings that point into rawBody without
					// copying, so rawBody must not go back to the pool or be modified
					// while the request is live: an oversized buffer leaves the pool,
					// and a pooled buffer is copied.
					inboundBody = buf.Bytes()
					if !s.poolKeeps(buf) {
						rawBody = inboundBody
						buf = nil
					} else {
						rawBody = make([]byte, len(inboundBody))
						copy(rawBody, inboundBody)
					}
				} else {
					switch len(chunks) {
					case 0:
						rawBody = []byte{}
					case 1:
						if needsBaseline {
							// Keep the chunk as the unmodified baseline; the
							// request gets its own copy to mutate or release.
							baseline = chunks[0]
							rawBody = bytes.Clone(chunks[0])
						} else {
							rawBody = chunks[0]
						}
					default:
						rawBody = joinChunks(chunks, chunksSize)
						if needsBaseline {
							baseline = joinChunks(chunks, chunksSize)
						}
					}
					if baseline != nil {
						inboundBody = baseline
					} else {
						inboundBody = rawBody
					}
					clear(chunks)
					chunks = nil
				}

				bodyCtx := ctx
				if reserved > 0 && s.requestBodyBudget != nil {
					reservation = s.requestBodyBudget.NewReservation(reserved)
					reserved = 0
					bodyCtx = fwkrequest.WithRequestBodyRetention(bodyCtx, reservation.Retain)
				}
				var decision engine.RoutingDecision
				switch {
				case buf != nil:
					decision, err = sess.OnRequestBodyWithBaseline(bodyCtx, rawBody, inboundBody, envoy.ExtractMetadataValues(req))
					// Nothing the request phase leaves behind references inboundBody:
					// the tool-calling snapshot keeps rawBody, which is a copy.
					s.putBuffer(buf)
					buf = nil
				case baseline != nil:
					decision, err = sess.OnRequestBodyWithBaseline(bodyCtx, rawBody, baseline, envoy.ExtractMetadataValues(req))
				default:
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
				if !decision.SkipResponseProcessing {
					stopCh = sess.Context().Done()
					evictionWatched = true
					watchedReceive = true
					go func() {
						select {
						case <-stopCh:
						case <-readerDone:
							return
						}
						select {
						case recvCh <- recvResult{ctrl: true}:
						case <-readerDone:
							return
						}
						// After an eviction with no reply the caller context
						// is still watched, as before.
						select {
						case <-ctxDone:
							select {
							case recvCh <- recvResult{ctrl: true}:
							case <-readerDone:
							}
						case <-readerDone:
						}
					}()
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
			meta := respIn.populate(v, loggerTrace)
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
				st.queueResponseBody(out, endOfStream, dynMeta)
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
					st.queueResponseBody(out, false, dynMeta)
				}
			}
			st.respTrailerResp = &extProcPb.ProcessingResponse{
				Response: &extProcPb.ProcessingResponse_ResponseTrailers{
					ResponseTrailers: &extProcPb.TrailersResponse{},
				},
			}
			if !wasComplete && st.respBodySingle == nil && len(st.respBodyResp) == 0 && dynMeta != nil {
				st.respTrailerResp.DynamicMetadata = dynMeta
			}
		default:
			return status.Error(codes.InvalidArgument, "missing ext-proc request message")
		}

		if err != nil {
			return sendRequestError(ctx, srv, sess, logger, err)
		}
		if loggerTrace.Enabled() {
			loggerTrace.Info("checking", "request state", st.requestState)
		}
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
	appendCorrelationHeaders(sess, resp.GetImmediateResponse())
	return sendImmediateResponse(ctx, srv, logger, resp)
}

// appendCorrelationHeaders adds the session's correlation headers to a reply the
// engine did not build. BuildErrResponse sets the content type and the error's
// own headers, neither of which is a correlation header, so appending cannot
// leave the client with two values under one key.
func appendCorrelationHeaders(sess *engine.Session, imm *extProcPb.ImmediateResponse) {
	requestID, traceparent := sess.CorrelationHeaders()
	if imm == nil || (requestID == "" && traceparent == "") {
		return
	}
	set := make(map[string]string, 2)
	if requestID != "" {
		set[reqcommon.RequestIDHeaderKey] = requestID
	}
	if traceparent != "" {
		set[reqcommon.TraceparentHeaderKey] = traceparent
	}
	if imm.Headers == nil {
		imm.Headers = &extProcPb.HeaderMutation{}
	}
	imm.Headers.SetHeaders = append(imm.Headers.SetHeaders, envoy.GenerateHeadersMutation(set)...)
}

func sendResponseBody(srv extProcPb.ExternalProcessor_ProcessServer, sess *engine.Session, response *extProcPb.ProcessingResponse) error {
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
	return nil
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
		if loggerTrace.Enabled() {
			loggerTrace.Info("Sending ImmediateResponse for locally-answered request", "obj", st.localResp)
		}
		return srv.Send(st.localResp)
	}

	if st.requestState == requestReceived && st.reqHeaderResp != nil {
		if loggerTrace.Enabled() {
			loggerTrace.Info("Sending request header response", "obj", st.reqHeaderResp)
		}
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
		if loggerTrace.Enabled() {
			loggerTrace.Info("Sending response header response", "obj", st.respHeaderResp)
		}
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
		if st.respBodySingle != nil {
			if err := sendResponseBody(srv, sess, st.respBodySingle); err != nil {
				return err
			}
			st.respBodySingle = nil
		}
		for _, response := range st.respBodyResp {
			if err := sendResponseBody(srv, sess, response); err != nil {
				return err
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
