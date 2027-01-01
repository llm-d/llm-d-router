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

package server

import (
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"time"

	"github.com/go-logr/logr"
	"github.com/google/uuid"
	"go.opentelemetry.io/otel/trace"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/log"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"

	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
)

func (s *Server) handleInference(w http.ResponseWriter, r *http.Request) {
	s.serveInference(w, r, nil)
}

func (s *Server) serveInference(w http.ResponseWriter, r *http.Request, callback *sglangCallback) {
	public := callback == nil
	receivedAt := time.Now()
	cw := newCountingResponseWriter(w)
	route := inferenceRoute(r.URL.Path)
	apiType := reqcommon.DetectAPIType(r.URL.Path)
	// model is the raw name from the request body, or "" when the client
	// omitted it. Metric emitters normalize "" to ModelUnknown via
	// boundModel; the pipeline sees the raw value so upstream requests
	// carry what the client actually sent.
	var model string
	// inflightModel tracks the request_running label under which this
	// request currently counts. The gauge is incremented at entry (before
	// body read) so slow uploads and 413/parse rejections are visible in
	// "requests being processed"; after JSON parse the label is swapped
	// from "unknown" to the parsed model when they differ.
	inflightModel := ""
	if public {
		coordmetrics.IncRequestRunning(inflightModel)
	}
	recordRequestError := func(code string) {
		if public {
			coordmetrics.IncRequestErrorTotal(model, code)
		}
	}
	// body is declared before the defer so RecordRequestSize can observe its
	// final length even when an early validation branch returns. Read
	// failures land here with the partial length; 413/invalid-JSON/null
	// branches land here with the full length. Success lands here with the
	// parsed model.
	var body []byte
	var parseDuration time.Duration
	var stream bool
	var reqCtx *pipeline.RequestContext
	var viaLoopback bool
	var logger logr.Logger
	defer func() {
		if !public {
			return
		}
		r := recover()
		if viaLoopback && r == http.ErrAbortHandler {
			// ReverseProxy aborts a partial response without calling ErrorHandler.
			logger.Error(http.ErrAbortHandler, "frontend response interrupted", "status", cw.status, "bytesWritten", cw.BytesWritten())
			recordRequestError(coordmetrics.ErrorCodeUpstreamTransport)
		} else if r != nil {
			// A pipeline panic bypasses the err-branch call to IncRequestErrorTotal
			// below; recovering here records the panic under error_code=internal
			// and re-panics so chi Recoverer at the server edge still answers 500.
			recordRequestError(coordmetrics.ErrorCodeInternal)
		}
		coordmetrics.IncRequestTotal(model)
		coordmetrics.RecordRequestDuration(model, time.Since(receivedAt))
		if firstByteAt := cw.FirstByteAt(); stream && !firstByteAt.IsZero() {
			coordmetrics.RecordRequestTTFT(model, firstByteAt.Sub(receivedAt))
		}
		coordmetrics.RecordRequestSize(model, len(body))
		stepDuration := time.Duration(0)
		if reqCtx != nil {
			stepDuration = reqCtx.StepDuration
		}
		coordmetrics.RecordOrchestrationOverhead(route, time.Since(receivedAt)-parseDuration-stepDuration)
		coordmetrics.RecordResponseSize(stream, cw.BytesWritten())
		coordmetrics.DecRequestRunning(inflightModel)
		if r != nil {
			panic(r)
		}
	}()

	parseStart := time.Now()
	// parseDuration measures the parse phase only: body read + JSON
	// unmarshal. The deferred capture covers every early-return branch
	// inside the phase, so a future branch cannot forget to record it.
	// parseDone is set once the phase completes so the defer stops
	// re-measuring — otherwise parseDuration would absorb the pipeline
	// execution time and drive orchestration_overhead to zero.
	parseDone := false
	defer func() {
		if !parseDone {
			parseDuration = time.Since(parseStart)
		}
	}()

	client := joinedRequest(r.Context())
	var requestID, clientRequestID string
	var requestIDReplaced bool
	if client != nil {
		requestID = client.requestID
	} else {
		requestID = r.Header.Get(reqcommon.RequestIDHeaderKey)
		clientRequestID = requestID
		requestIDReplaced = !reqcommon.ValidRequestID(requestID)
		if requestIDReplaced {
			requestID = uuid.New().String()
		}
	}

	reqLog := serverLog.WithValues(reqcommon.RequestIDHeaderKey, requestID)
	// msg can echo client-supplied field names and values, so only the status
	// is logged.
	reject := func(status int, msg string) {
		reqLog.V(logutil.DEFAULT).Info("request rejected", "status", status, "route", route)
		rejectInference(reqLog, cw, apiType, status, reqcommon.WithRequestID(msg, requestID))
	}

	var err error
	maxBytes := s.maxRequestBodySize * config.BytesPerMB
	body, err = readRequestBody(r.Body, r.ContentLength, maxBytes)
	if err != nil {
		recordRequestError(coordmetrics.ErrorCodeBadRequest)
		reject(http.StatusBadRequest, reqcommon.ReadRequestBodyErrorMessage)
		return
	}
	if int64(len(body)) > maxBytes {
		recordRequestError(coordmetrics.ErrorCodeBadRequest)
		reject(http.StatusRequestEntityTooLarge, "request body too large")
		return
	}

	parsed, err := decodeRequestBody(body)
	if err != nil {
		recordRequestError(coordmetrics.ErrorCodeBadRequest)
		reject(http.StatusBadRequest, "invalid JSON body")
		return
	}
	if m, ok := parsed["model"].(string); ok && m != "" {
		model = m
	}

	// Not every step rebuilds the body, so client copies of router-owned
	// fields are dropped once here unless the coordinator trusts its caller.
	textRoute := reqcommon.IsExternalTextRoute(apiType, parsed[reqcommon.FieldPrompt])
	var droppedFields []string
	if s.bodyFieldsSanitizationPolicy != reqcommon.BodyFieldsSanitizationPolicyTrustCaller {
		if textRoute {
			if found := reqcommon.FindExternalTextFields(parsed); len(found) > 0 {
				if s.bodyFieldsSanitizationPolicy == reqcommon.BodyFieldsSanitizationPolicyReject {
					coordmetrics.IncBodyFieldsSanitized(route, metricsutil.SanitizeActionRejected)
					recordRequestError(coordmetrics.ErrorCodeBadRequest)
					// Field names only: the values are client-controlled.
					reqLog.V(logutil.DEFAULT).Info("rejected client-supplied fields", "route", route, "fields", found)
					reject(http.StatusBadRequest, fmt.Sprintf("client-supplied field %q is not allowed on %s", found[0], route))
					return
				}
				droppedFields = reqcommon.StripExternalTextFields(parsed)
				coordmetrics.IncBodyFieldsSanitized(route, metricsutil.SanitizeActionStripped)
			}
		} else {
			// A token route keeps the client token IDs. kv_transfer_params,
			// ec_transfer_params, and the SGLang bootstrap fields tell a model
			// server which pod to pull KV blocks or encoder outputs from, so only
			// the connectors and the EPP may write them. A vLLM worker also reads
			// the transfer params from vllm_xargs and from sampling_params.
			droppedFields = reqcommon.StripTransferParams(parsed)
		}
	}
	if len(droppedFields) > 0 {
		// OriginalBody must not keep the dropped fields either.
		sanitizedBody, err := reqcommon.MarshalRequestBody(parsed)
		if err != nil {
			recordRequestError(coordmetrics.ErrorCodeInternal)
			reject(http.StatusInternalServerError, "failed to sanitize request body")
			return
		}
		body = sanitizedBody
	}
	parseDuration = time.Since(parseStart)
	parseDone = true

	stream, err = reqcommon.StreamRequested(parsed)
	if err != nil {
		recordRequestError(coordmetrics.ErrorCodeBadRequest)
		reject(http.StatusBadRequest, err.Error())
		return
	}
	if public && model != inflightModel {
		coordmetrics.DecRequestRunning(inflightModel)
		coordmetrics.IncRequestRunning(model)
		inflightModel = model
	}

	// DetectAPIType gates this so the check follows the same classification
	// every pipeline step uses. Any other path it reads as Responses reaches
	// the passthrough catch-all, which never parses a body.
	// docs/api-routing.md lists the paths and methods each API serves.
	if apiType == reqcommon.APITypeResponses {
		// The router serves only stateless Responses requests, disaggregated
		// or not; the rest is resolved upstream of it. err names a field from
		// a fixed list, so echoing it reflects no client-controlled content.
		if err := reqcommon.RejectStatefulResponsesFields(parsed); err != nil {
			recordRequestError(coordmetrics.ErrorCodeBadRequest)
			reject(http.StatusBadRequest, err.Error())
			return
		}
	}

	var headers http.Header
	if client != nil {
		headers = s.callbackHeaders(client, r.Header)
	} else {
		headers = r.Header.Clone()
	}
	pipeline.StripInternalHeaders(headers)
	pipeline.StripHopByHopHeaders(headers)
	// SGLang prefers this header over routed_dp_rank, so both use the same trust policy.
	if s.bodyFieldsSanitizationPolicy != reqcommon.BodyFieldsSanitizationPolicyTrustCaller {
		headers.Del(routing.DataParallelRankHeader)
	}

	reqCtx = &pipeline.RequestContext{
		RequestID:        requestID,
		OriginalPath:     r.URL.Path,
		OriginalHeaders:  headers,
		OriginalBody:     body,
		Body:             parsed,
		Model:            model,
		Stream:           stream,
		Route:            route,
		KVTransferParams: make(map[string]any),
		ResponseWriter:   cw,
		ParseDuration:    parseDuration,
	}

	defer reqCtx.ClosePrefillStream()
	if apiType == reqcommon.APITypeVLLMGenerate && s.workerProtocol == config.WorkerProtocolGRPC {
		converted, convErr := prepareVLLMGenerateFromHTTP(parsed, requestID)
		if convErr != nil {
			recordRequestError(coordmetrics.ErrorCodeBadRequest)
			reject(http.StatusBadRequest, convErr.Error())
			return
		}
		if converted.droppedTransferParams {
			droppedFields = append(droppedFields, reqcommon.FieldECTransferParams)
		}
		reqCtx.GRPC = &pipeline.VLLMGRPCRequest{
			Req: converted.req,
			HTTP: &pipeline.HTTPGenerateReply{
				IncludeUsage:    converted.includeUsage,
				ReturnTokenIDs:  converted.returnTokenIDs,
				OutputMode:      converted.outputMode,
				ClientRequestID: converted.clientRequestID,
			},
		}
	}

	logger = ctrl.Log.WithName("handler").WithValues(reqcommon.RequestIDHeaderKey, reqCtx.RequestID)
	ctx := log.IntoContext(r.Context(), logger)
	ctx = tracing.LoggerWithSpanContext(ctx, trace.SpanFromContext(ctx))

	if requestIDReplaced && clientRequestID != "" {
		// Log the rejected length, never the raw value, to avoid reflecting
		// attacker-controlled content into the log.
		logger.V(logutil.DEFAULT).Info("replaced invalid client request ID", "rejectedLength", len(clientRequestID))
	}
	if len(droppedFields) > 0 {
		// Field names only: the values are client-controlled, and
		// kv_transfer_params carries a host, a port and a request id.
		logger.V(logutil.DEFAULT).Info("dropped client-supplied fields", "route", route, "fields", droppedFields)
	}

	// A request with media parts goes through the frontend only when
	// server.loopback.forward_media lists all of its modalities.
	var modalities []reqcommon.Modality
	if s.frontendProxy != nil && textRoute {
		modalities = steps.MediaModalities(reqCtx)
		viaLoopback = len(modalities) == 0 || s.forwardsModalities(modalities)
	}
	// The media is fetched before the max_inflight slot is taken, so a slow
	// media host does not hold a slot of the frontend.
	forwardBody := [][]byte{reqCtx.OriginalBody}
	if viaLoopback && len(modalities) > 0 {
		forwardBody, err = s.prefetchMedia(ctx, reqCtx)
		if err != nil {
			if pipeline.IsClientCancellation(ctx, err) {
				logger.V(logutil.VERBOSE).Info("media prefetch aborted: client cancelled", "error", err)
				return
			}
			status, msg, code := classifyMediaPrefetchError(err, requestID)
			logger.Error(err, "media prefetch before loopback forward failed", "status", status)
			recordRequestError(code)
			rejectInference(logger, cw, apiType, status, msg)
			return
		}
	}
	received := []any{"path", r.URL.Path, "model", model, "stream", stream}
	frontendRequestID := requestID
	var slot *renderSlot
	if viaLoopback {
		slot = s.renderSlots.acquire()
		if slot == nil {
			logger.V(logutil.DEFAULT).Info("rejected request at the frontend in-flight limit", received...)
			recordRequestError(coordmetrics.ErrorCodeOverloaded)
			cw.Header().Set(reqcommon.RequestIDHeaderKey, requestID)
			cw.Header().Set(errcommon.RetryAfterHeaderKey, renderRetryAfterSeconds)
			rejectInference(logger, cw, apiType, http.StatusServiceUnavailable, reqcommon.WithRequestID("too many requests in flight", requestID))
			return
		}
		defer slot.release()
	}
	// The vLLM frontend sends no x-request-id on its callbacks, so they cannot be joined.
	if viaLoopback && s.loopback.Engine == config.LoopbackEngineSGLang {
		correlationID, release := s.forwarded.add(ctx, reqCtx, slot)
		defer release()
		frontendRequestID = correlationID
		received = append(received, "correlationID", correlationID)
	}
	logger.V(logutil.DEFAULT).Info("received request", received...)

	if viaLoopback {
		s.forwardToFrontend(ctx, r, reqCtx, frontendRequestID, forwardBody)
		if cw.transportErr != nil {
			if ctx.Err() != nil {
				return
			}
			logger.Error(cw.transportErr, "frontend request failed")
			recordRequestError(coordmetrics.ErrorCodeUpstreamTransport)
			rejectInference(logger, cw, apiType, http.StatusBadGateway, reqcommon.InternalErrorMessage(requestID))
		} else if cw.status >= http.StatusBadRequest {
			err := &pipeline.UpstreamError{Step: "frontend", StatusCode: cw.status}
			logger.Error(err, "frontend request failed")
			recordRequestError(coordmetrics.ClassifyErrorCode(err, pipeline.ClassifyOpts))
		}
		return
	}

	if callback != nil {
		err = callback.execute(ctx, cw, reqCtx)
	} else {
		err = s.pipeline.Execute(ctx, reqCtx)
	}
	if err != nil {
		if pipeline.IsClientCancellation(ctx, err) {
			logger.V(logutil.VERBOSE).Info("pipeline aborted: client cancelled", "error", err)
			return
		}
		logger.Error(err, "pipeline execution failed")
		recordRequestError(coordmetrics.ClassifyErrorCode(err, pipeline.ClassifyOpts))
		var streamed *pipeline.UpstreamStreamedError
		var written *pipeline.ResponseWrittenError
		if errors.As(err, &streamed) || errors.As(err, &written) {
			// Response bytes were already streamed to the client (or 502
			// written by the reverse proxy's ErrorHandler, or an error
			// response written by the step); do not overwrite.
			return
		}
		status, msg := classifyPipelineError(err, reqCtx.RequestID)
		rejectInference(logger, cw, apiType, status, msg)
	}
}

// inferenceRoute maps an inbound path onto the bounded route label used by
// orchestration_overhead_seconds.
func inferenceRoute(path string) string {
	if gr, ok := lookupGRPCRoute(path); ok {
		return gr.route
	}
	switch path {
	case reqcommon.PathChatCompletions:
		return coordmetrics.RouteChatCompletions
	case reqcommon.PathCompletions:
		return coordmetrics.RouteCompletions
	case reqcommon.PathResponses:
		return coordmetrics.RouteResponses
	case reqcommon.PathMessages:
		return coordmetrics.RouteMessages
	case reqcommon.PathVLLMGenerate, reqcommon.PathSGLangGenerate:
		return coordmetrics.RouteGenerate
	default:
		return coordmetrics.RouteUnknown
	}
}

// inspectedRequestFields lists the top-level request fields the handler and
// the pipeline steps read as Go values; see reqcommon.DecodeRequestBody for why
// every other field stays raw. The steps that read messages or input decode
// them on use (promptItems).
var inspectedRequestFields = map[string]struct{}{
	reqcommon.FieldModel:          {},
	reqcommon.FieldStream:         {},
	"prompt":                      {},
	"token_ids":                   {},
	reqcommon.FieldSamplingParams: {},
	"features":                    {},
}

// readBodyInitialCap bounds the first buffer allocated from a client-declared
// Content-Length. A stalled upload then cannot reserve up to maxRequestBodySize
// before sending bytes. The extra byte lets an exact 1 MB body hit EOF without
// growing.
const readBodyInitialCap = config.BytesPerMB + 1

// readRequestBody reads at most maxBytes+1 bytes from r. When contentLength is
// positive and at most maxBytes, it pre-sizes the buffer up to
// readBodyInitialCap and grows toward contentLength+1 as bytes arrive. When a
// read fails, it returns the bytes read before the error.
func readRequestBody(r io.Reader, contentLength, maxBytes int64) ([]byte, error) {
	limit := maxBytes + 1
	if contentLength <= 0 || contentLength > maxBytes || maxBytes >= int64(math.MaxInt) {
		return io.ReadAll(io.LimitReader(r, limit))
	}

	lr := io.LimitedReader{R: r, N: limit}
	target := contentLength + 1
	buf := make([]byte, 0, min(target, readBodyInitialCap))
	for {
		if len(buf) == cap(buf) {
			growBy := min(int64(cap(buf)), limit-int64(cap(buf)))
			nextCap := int64(cap(buf)) + growBy
			if int64(len(buf)) < target {
				nextCap = min(nextCap, target)
			}
			grown := make([]byte, len(buf), nextCap)
			copy(grown, buf)
			buf = grown
		}
		n, err := lr.Read(buf[len(buf):cap(buf)])
		buf = buf[:len(buf)+n]
		if err != nil {
			if errors.Is(err, io.EOF) {
				return buf, nil
			}
			return buf, err
		}
		if int64(len(buf)) == limit {
			return buf, nil
		}
	}
}

// decodeRequestBody parses a JSON object body, applying inspectedRequestFields.
func decodeRequestBody(raw []byte) (map[string]any, error) {
	return reqcommon.DecodeRequestBody(raw, inspectedRequestFields)
}

// classifyPipelineError maps a pipeline error to a client-facing status and
// message. Invalid client input is 400. An upstream 4xx is forwarded with its
// status and message (the request was the root cause). An upstream service that
// answered 503, or that no connection could reach (pipeline.ErrServiceUnavailable),
// is 503. Any other upstream status, and every other error, is a 502 gateway fault.
func classifyPipelineError(err error, requestID string) (int, string) {
	if errors.Is(err, pipeline.ErrBadRequest) {
		return http.StatusBadRequest, reqcommon.WithRequestID("bad request", requestID)
	}
	var upstream *pipeline.UpstreamError
	if !errors.As(err, &upstream) {
		return http.StatusBadGateway, reqcommon.InternalErrorMessage(requestID)
	}
	if upstream.StatusCode == http.StatusServiceUnavailable || errors.Is(err, pipeline.ErrServiceUnavailable) {
		return http.StatusServiceUnavailable, reqcommon.WithRequestID(upstream.Step+" service unavailable", requestID)
	}
	if upstream.StatusCode >= http.StatusBadRequest && upstream.StatusCode < http.StatusInternalServerError {
		return upstream.StatusCode, upstreamRejectionMessage(upstream, requestID)
	}
	return http.StatusBadGateway, reqcommon.InternalErrorMessage(requestID)
}

// upstreamRejectionMessage returns the message of an upstream 4xx's JSON error
// envelope, which describes the client's own input, or the step and status
// when the body has none.
func upstreamRejectionMessage(upstream *pipeline.UpstreamError, requestID string) string {
	if msg := reqcommon.APIErrorMessage([]byte(upstream.Body)); msg != "" {
		return reqcommon.WithRequestID(msg, requestID)
	}
	return reqcommon.WithRequestID(fmt.Sprintf("%s rejected the request: HTTP %d", upstream.Step, upstream.StatusCode), requestID)
}

func (s *Server) handleHealth(w http.ResponseWriter, _ *http.Request) {
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte("ok"))
}

func (s *Server) handleReady(w http.ResponseWriter, r *http.Request) {
	if s.draining.Load() {
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = w.Write([]byte("draining"))
		return
	}
	for _, check := range s.readinessChecks {
		if err := check(); err != nil {
			log.FromContext(r.Context()).V(logutil.DEFAULT).Info("not ready", "error", err)
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = w.Write([]byte("not ready"))
			return
		}
	}
	s.handleHealth(w, r)
}

// rejectInference answers a rejected inference request with the error envelope
// of its API and logs a failure to write it.
func rejectInference(logger logr.Logger, w http.ResponseWriter, apiType reqcommon.APIType, status int, msg string) {
	if err := reqcommon.WriteAPIError(w, apiType, status, msg); err != nil {
		logger.Error(err, "failed to write error response")
	}
}
