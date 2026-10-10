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

package proxy

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"net"
	"net/http"
	"slices"
	"strconv"
	"sync/atomic"
	"time"

	"github.com/go-logr/logr"
	"github.com/google/uuid"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/trace"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/common/usage"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
	"github.com/llm-d/llm-d-router/pkg/sidecar/metrics"
)

// MoRI-IO WRITE-mode kv_transfer_params fields, populated by the sidecar
// so the prefill engine can push KV to decode via RDMA Write.
const (
	requestFieldRemoteNotifyPort = "remote_notify_port"
	requestFieldRemoteDPRank     = "remote_dp_rank"
	// requestFieldRemoteDPRankOverride tells the decode-side connector to use
	// the sidecar's remote_dp_rank verbatim rather than recomputing its own hash.
	requestFieldRemoteDPRankOverride = "remote_dp_rank_override"
	requestFieldRemoteHandshakePort  = "remote_handshake_port"
)

func newNIXLV2RequestID() (string, error) {
	id, err := uuid.NewUUID()
	if err != nil {
		return "", err
	}
	return id.String(), nil
}

// nixlRequestID returns the request ID for the upstream x-request-id header,
// logs, and spans, and a transfer key from nixlRequestIDFn for the MoRI-IO
// transfer_id and the DP rank pick. The request ID is the valid inbound
// x-request-id, or the transfer key when there is none. The transfer key is
// never client-chosen because vLLM's MoRI-IO connector maps each transfer_id
// to one in-flight request without a duplicate check.
func (s *Server) nixlRequestID(r *http.Request) (requestID, transferKey string, err error) {
	transferKey, err = s.nixlRequestIDFn()
	if err != nil {
		return "", "", err
	}
	requestID = transferKey
	if id := r.Header.Get(reqcommon.RequestIDHeaderKey); reqcommon.ValidRequestID(id) {
		requestID = id
	}
	if s.config.MoRIIOWriteMode {
		log.FromContext(r.Context()).V(logging.DEBUG).Info("MoRI-IO transfer ID",
			"request_id", requestID, "transfer_id", moriioTransferID(transferKey))
	}
	return requestID, transferKey, nil
}

// moriioTransferID returns the transfer_id for a transfer key. MoRI-IO requires
// the "tx" prefix for message routing.
func moriioTransferID(transferKey string) string {
	return "tx" + transferKey
}

// nixlSerialLeg adapts one wire format (JSON or vLLM gRPC) to the serial NIXLv2 flow.
type nixlSerialLeg interface {
	report(ctx context.Context)
	preparePrefill(w http.ResponseWriter, r *http.Request, uuidStr string, prefillKV map[string]any) (setReq func(*http.Request), bodyLen int, observeSpan func(trace.Span), ok bool)
	shouldRetryPrefill(pw *bufferedResponseWriter) bool
	extractPrefill(w http.ResponseWriter, r *http.Request, uuidStr string, pw *bufferedResponseWriter, prefillErr error, prefillSpan trace.Span) (pKVTransferParams any, cachedTokens, createdCacheTokens *int, ok bool)
	streamingEnabled(r *http.Request) bool
	prepareDecode(w http.ResponseWriter, r *http.Request, dreq *http.Request, uuidStr string, pKVTransferParams any) (
		wrapWriter func(dst http.ResponseWriter, cachedTokens, createdCacheTokens *int, streaming bool) (http.ResponseWriter, func() error),
		observeSpan func(trace.Span),
		dispatch func(decodeWriter http.ResponseWriter, dreq *http.Request),
		bodyLen int,
		ok bool,
	)
}

type prefillResponse struct {
	KVTransferParams any `json:"kv_transfer_params"`
	Usage            any `json:"usage"`
}

type httpNIXLSerialLeg struct {
	s          *Server
	body       map[string]any
	apiType    reqcommon.APIType
	toolFields *toolCallingRequest
}

func (l *httpNIXLSerialLeg) report(ctx context.Context) {
	l.toolFields.report(ctx)
}

func (l *httpNIXLSerialLeg) preparePrefill(w http.ResponseWriter, r *http.Request, _ string, prefillKV map[string]any) (func(*http.Request), int, func(trace.Span), bool) {
	// Keeps the client's body intact for the decode request below.
	prefillRequest := maps.Clone(l.body)
	prefillRequest[reqcommon.FieldKVTransferParams] = prefillKV
	// The EPP may forward the rendered prompt as kv_transfer_params.prompt_token_ids;
	// both hops replace kv_transfer_params, so carry the IDs or both pods re-tokenize.
	setPromptTokenIDs(prefillKV, l.s.clientPromptTokenIDs(l.body))
	reqcommon.CapSingleToken(prefillRequest, l.apiType)

	pbody, err := json.Marshal(prefillRequest)
	if err != nil {
		if err := errorJSONInvalid(w, r, err); err != nil {
			log.FromContext(r.Context()).Error(err, "failed to send error response to client")
		}
		return nil, 0, nil, false
	}
	return func(preq *http.Request) {
			setRequestBody(preq, pbody)
		}, len(pbody), func(span trace.Span) {
			l.toolFields.compareValidatedDispatchedForSpan(pbody, span)
		}, true
}

func (l *httpNIXLSerialLeg) shouldRetryPrefill(pw *bufferedResponseWriter) bool {
	return isHTTPError(pw.statusCode) && isRetryableStatus(pw.statusCode)
}

func (l *httpNIXLSerialLeg) extractPrefill(w http.ResponseWriter, r *http.Request, uuidStr string, pw *bufferedResponseWriter, prefillErr error, prefillSpan trace.Span) (any, *int, *int, bool) {
	logger := log.FromContext(r.Context())
	if prefillErr == nil && isHTTPError(pw.statusCode) {
		observeStageError(r.Context(), routing.StagePrefill)
		logger.Error(fmt.Errorf("prefill returned %d", pw.statusCode), "prefill request failed",
			"request_id", uuidStr,
			logBodyBytesKey, pw.buffer.Len())
		prefillSpan.SetStatus(codes.Error, "prefill request failed")
		prefillSpan.End()

		for key, values := range pw.Header() {
			for _, v := range values {
				w.Header().Add(key, v)
			}
		}
		w.WriteHeader(pw.statusCode)
		if _, writeErr := w.Write(pw.bodyBytes()); writeErr != nil {
			logger.Error(writeErr, "failed to send error response to client")
		}
		return nil, nil, nil, false
	}

	var prefillerResponse prefillResponse
	if prefillErr == nil {
		if err := json.Unmarshal(pw.bodyBytes(), &prefillerResponse); err != nil {
			prefillErr = fmt.Errorf("invalid prefill response: %w", err)
		}
	}
	if prefillErr != nil {
		observeStageError(r.Context(), routing.StagePrefill)
		logger.Error(jsonErrorForLog(prefillErr), "prefill request failed",
			"request_id", uuidStr,
			"status", pw.statusCode,
			logBodyBytesKey, pw.buffer.Len())
		prefillSpan.SetStatus(codes.Error, "prefill request failed")
		prefillSpan.End()
		if err := errorBadGateway(w, r); err != nil {
			logger.Error(err, "failed to send error response to client")
		}
		return nil, nil, nil, false
	}
	prefillSpan.End()

	pKVTransferParams := prefillerResponse.KVTransferParams
	if pKVTransferParams == nil {
		logger.Info("warning: missing 'kv_transfer_params' field in prefiller response")
	}
	// The prefill counts correct the ones decode reports only when prefill
	// measured the prompt cache and decode reuses the blocks it transferred.
	// Without transfer params nothing moved, so decode recomputes the prompt and
	// the counts it reports are its own measurements. A usage block whose
	// details carry no number measured nothing: vLLM without
	// --enable-prompt-tokens-details sends no details however many tokens were
	// cached, so the decode response keeps the usage its worker sent.
	pUsage := prefillerResponse.Usage
	pKVParams, _ := pKVTransferParams.(map[string]any)

	if trace := logger.V(logging.TRACE); trace.Enabled() {
		// A count is logged only when it was measured, so a logged zero is a
		// measured zero rather than an absent measurement.
		pCachedTokens, pCreatedCacheTokens := usage.CacheCounts(pUsage)
		fields := []any{
			"kvTransferParamsPresent", pKVTransferParams != nil,
			"hasCachedTokens", pCachedTokens != nil,
			"hasCreatedCacheTokens", pCreatedCacheTokens != nil,
		}
		if pCachedTokens != nil {
			fields = append(fields, "cachedTokens", *pCachedTokens)
		}
		if pCreatedCacheTokens != nil {
			fields = append(fields, "createdCacheTokens", *pCreatedCacheTokens)
		}
		trace.Info("received prefiller response", fields...)
	}
	cachedTokens, createdCacheTokens := prefillCounts(pUsage, pKVParams)
	return pKVTransferParams, cachedTokens, createdCacheTokens, true
}

func (l *httpNIXLSerialLeg) streamingEnabled(_ *http.Request) bool {
	streaming, _ := l.body[reqcommon.FieldStream].(bool)
	return streaming
}

func (l *httpNIXLSerialLeg) prepareDecode(
	w http.ResponseWriter,
	r *http.Request,
	dreq *http.Request,
	_ string,
	pKVTransferParams any,
) (
	func(http.ResponseWriter, *int, *int, bool) (http.ResponseWriter, func() error),
	func(trace.Span),
	func(http.ResponseWriter, *http.Request),
	int,
	bool,
) {
	// Decode behind a prefiller has no ECConnector; the prefill stage consumed the encoder cache.
	delete(l.body, reqcommon.FieldECTransferParams)
	promptTokenIDs := l.s.clientPromptTokenIDs(l.body)
	if dKVParams, ok := pKVTransferParams.(map[string]any); ok {
		setPromptTokenIDs(dKVParams, promptTokenIDs)
	} else if pKVTransferParams == nil && promptTokenIDs != nil {
		// The prefill response omitted kv_transfer_params (the decode-recompute
		// fallback): still carry the client's forwarded prompt_token_ids so the
		// decode worker can skip re-tokenizing the long prompt. vLLM pops the
		// key and treats the emptied map as falsy, so no empty KV metadata
		// reaches the connector.
		pKVTransferParams = map[string]any{reqcommon.FieldPromptTokenIDs: promptTokenIDs}
	}
	l.body[reqcommon.FieldKVTransferParams] = pKVTransferParams

	dbody, err := json.Marshal(l.body)
	if err != nil {
		if err := errorJSONInvalid(w, r, err); err != nil {
			log.FromContext(r.Context()).Error(err, "failed to send error response to client")
		}
		return nil, nil, nil, 0, false
	}
	setRequestBody(dreq, dbody)
	return decodeResponseWriter,
		func(span trace.Span) {
			l.toolFields.compareValidatedDispatchedForSpan(dbody, span)
		},
		func(decodeWriter http.ResponseWriter, dreq *http.Request) {
			l.s.dispatchDecode(decodeWriter, dreq, l.body, dbody, l.toolFields)
		},
		len(dbody),
		true
}

func (s *Server) handleNIXLV2(w http.ResponseWriter, r *http.Request, prefillPodHostPort string, p2p p2pRouting, apiType reqcommon.APIType) {
	logger := log.FromContext(r.Context())
	logger.V(logging.DEBUG).Info("running NIXL protocol V2", "url", prefillPodHostPort, "api", apiType.String())

	original, body, ok := s.requestBody(r, w, p2p)
	if !ok {
		return
	}
	source := p2p.pullSource(logger)
	// Telemetry failure must not change routing or reject an inference request.
	toolFields, _ := captureInferenceToolCallingRequest(r, apiType, original)

	uuidStr, transferKey, err := s.nixlRequestID(r)
	if err != nil {
		logger.Error(err, "failed to generate request ID")
		if err := errorBadGateway(w, r); err != nil {
			logger.Error(err, "failed to send error response to client")
		}
		return
	}

	// Parallel-dispatch path synthesises decode's kv_transfer_params from config
	// instead of the prefill response. The serial path below is unchanged when off.
	if s.config.MoRIIOParallelDispatch && s.config.MoRIIOWriteMode {
		// Reuse the client snapshot when the parallel helper creates its request state.
		r = r.WithContext(context.WithValue(r.Context(), toolCallingBaselineKey, toolFields))
		s.runNIXLProtocolV2WriteParallel(w, r, original, body, uuidStr, transferKey, prefillPodHostPort, source, apiType)
		return
	}

	leg := &httpNIXLSerialLeg{
		s:          s,
		body:       body,
		apiType:    apiType,
		toolFields: toolFields,
	}
	// A cached NIXL push identity tells the decode request everything it needs
	// about the prefill pod, so both requests can go out at once instead of one
	// after the other.
	if identity, parallel := s.nixlPushParallelIdentity(r.Context(), prefillPodHostPort); parallel {
		prefillStart := time.Now()
		if s.runNIXLV2PushParallel(w, r, uuidStr, prefillPodHostPort, source, identity, leg) {
			return
		}
		recordNIXLPushDispatch(r.Context(), metrics.NIXLPushReasonPrefillRetry)
		// The parallel dispatch counts as the first prefill attempt, for
		// --prefill-max-retries and for the prefill duration.
		s.runNIXLV2SerialFrom(w, r, uuidStr, transferKey, prefillPodHostPort, source, leg, 1, prefillStart)
		return
	}

	s.runNIXLV2Serial(w, r, uuidStr, transferKey, prefillPodHostPort, source, leg)
}

func (s *Server) runNIXLV2Serial(
	w http.ResponseWriter,
	r *http.Request,
	uuidStr, transferKey, prefillPodHostPort string,
	source *kvSource,
	leg nixlSerialLeg,
) {
	s.runNIXLV2SerialFrom(w, r, uuidStr, transferKey, prefillPodHostPort, source, leg, 0, time.Now())
}

// runNIXLV2SerialFrom is runNIXLV2Serial for a request whose first
// firstAttempt prefill attempts ran elsewhere and whose prefill stage started
// at prefillStart. Those attempts count against --prefill-max-retries.
func (s *Server) runNIXLV2SerialFrom(
	w http.ResponseWriter,
	r *http.Request,
	uuidStr, transferKey, prefillPodHostPort string,
	source *kvSource,
	leg nixlSerialLeg,
	firstAttempt int, prefillStart time.Time,
) {
	defer leg.report(r.Context())
	logger := log.FromContext(r.Context())
	tracer := tracing.Tracer(tracerScope)
	ctx := r.Context()

	// prefill and decode are sequential stages of forward_request, so both
	// spans start from the request context and come out as siblings.
	pCtx, prefillSpan := tracer.Start(ctx, "prefill",
		trace.WithSpanKind(trace.SpanKindInternal),
	)
	prefillSpan.SetAttributes(
		semconv.LLMDPDProxyRequestID(uuidStr),
		semconv.LLMDPDProxyPrefillTarget(prefillPodHostPort),
		semconv.LLMDPDProxyConnector(constants.KVConnectorNIXLV2),
	)

	preq := r.Clone(pCtx)
	setPrefillDPRank(preq)
	preq.Header.Set(reqcommon.RequestIDHeaderKey, uuidStr)

	// KV metadata uses global ranks; HTTP dispatch uses pod-local ranks.
	globalDPRank, localDPRank := pickDPRanks(
		transferKey,
		s.config.MoRIIODPSize,
		s.config.MoRIIODPSizeLocal,
	)
	if s.config.MoRIIODPSize > 1 {
		preq.Header.Set(routing.DataParallelRankHeader, strconv.Itoa(localDPRank))
	} else {
		// The sidecar picks no rank, so the KV metadata names the rank the
		// prefill request carries.
		globalDPRank = prefillDPRank(preq)
	}

	prefillKV := s.buildNIXLV2SerialPrefillKVParams(ctx, transferKey, globalDPRank, source)
	// transfer_id of the current prefill attempt in NIXL push mode, else empty.
	var pushTransferID string
	if s.config.NIXLPushMode {
		pushTransferID = newTransferID()
		prefillKV[requestFieldTransferID] = pushTransferID
	}
	setPrefillReq, pbodyLen, observePrefillSpan, ok := leg.preparePrefill(w, r, uuidStr, prefillKV)
	if !ok {
		prefillSpan.End()
		return
	}

	prefillHandler, err := s.prefillerProxyHandler(prefillPodHostPort)
	if err != nil {
		logger.Error(err, "failed to create prefill handler")
		prefillSpan.SetStatus(codes.Error, "failed to create prefill handler")
		prefillSpan.End()
		if err := errorBadGateway(w, r); err != nil {
			logger.Error(err, "failed to send error response to client")
		}
		return
	}

	logger.V(logging.DEBUG).Info("sending prefill request", "to", prefillPodHostPort)
	// Guarded: stringifying the body allocates a copy per request even when
	// TRACE is disabled.
	if trace := logger.V(logging.TRACE); trace.Enabled() {
		trace.Info("Prefill request", logBodyBytesKey, pbodyLen)
	}
	if observePrefillSpan != nil {
		observePrefillSpan(prefillSpan)
	}

	// Retry on transient 5xx (502/503/504) or trailers-only gRPC Unavailable:
	// these failures are common when the prefill pod's accept queue overflows
	// under load. A response that already streamed body bytes is not retried,
	// because prefill already ran.
	var pw *bufferedResponseWriter
	var prefillErr error
	var prefillTimedOut, clientGone bool
retryLoop:
	for attempt := firstAttempt; ; attempt++ {
		pw = &bufferedResponseWriter{}
		// A timed-out attempt that got no response carries the prefill proxy's
		// 502, or gRPC Unavailable, so it is retried like one.
		prefillTimedOut, prefillErr = s.servePrefillAttempt(prefillHandler, pw, preq, setPrefillReq)
		clientGone = preq.Context().Err() != nil
		if clientGone || errors.Is(prefillErr, errPrefillResponseTooLarge) ||
			!leg.shouldRetryPrefill(pw) || attempt >= s.config.PrefillMaxRetries {
			break
		}
		logger.Info("retrying prefill request",
			"attempt", attempt+1,
			"target", prefillPodHostPort,
			"request_id", uuidStr,
			"previous_code", pw.statusCode,
			"timed_out", prefillTimedOut)
		select {
		case <-time.After(s.config.PrefillRetryBackoff):
		case <-preq.Context().Done():
			break retryLoop
		}

		// A failed attempt may still finish on P, so each attempt gets its own
		// transfer_id and D pairs only with the attempt that succeeded.
		if pushTransferID != "" {
			pushTransferID = newTransferID()
			prefillKV[requestFieldTransferID] = pushTransferID
			if setPrefillReq, _, _, ok = leg.preparePrefill(w, r, uuidStr, prefillKV); !ok {
				prefillSpan.End()
				return
			}
		}
	}

	prefillDuration := time.Since(prefillStart)
	observeStageDuration(r.Context(), routing.StagePrefill, prefillDuration)
	prefillSpan.SetAttributes(
		semconv.LLMDPDProxyPrefillStatusCode(pw.statusCode),
		semconv.LLMDPDProxyPrefillDurationMs(float64(prefillDuration.Milliseconds())),
	)

	// A client that disconnects during an attempt fails it without a prefill
	// failure: the prefill proxy answers 502, or gRPC Unavailable, itself before
	// the response headers and aborts the body copy after them.
	if clientGone && (prefillErr != nil || prefillAttemptFailed(pw)) {
		logger.Info("client disconnected during prefill", "request_id", uuidStr)
		prefillSpan.End()
		return
	}

	if prefillTimedOut {
		observeStageError(r.Context(), routing.StagePrefill)
		logger.Error(context.DeadlineExceeded, "prefill request timed out",
			"request_id", uuidStr,
			"timeout", s.config.PrefillTimeout.String())
		prefillSpan.SetStatus(codes.Error, "prefill request timed out")
		prefillSpan.End()
		if err := s.sendPrefillTimeout(w, r); err != nil {
			logger.Error(err, "failed to send error response to client")
		}
		return
	}

	pKVTransferParams, pCachedTokens, pCreatedCacheTokens, ok := leg.extractPrefill(w, r, uuidStr, pw, prefillErr, prefillSpan)
	if !ok {
		return
	}

	if s.config.NIXLPushMode {
		s.storeNIXLPushIdentity(ctx, prefillPodHostPort, pKVTransferParams)
	}

	s.runNIXLV2SerialDecode(w, r, uuidStr, transferKey, prefillPodHostPort, globalDPRank, localDPRank,
		pKVTransferParams, pCachedTokens, pCreatedCacheTokens, pushTransferID, prefillStart, prefillDuration, leg)
}

// runNIXLV2SerialDecode is the decode stage of a serial NIXLv2 dispatch. It
// sends decode pKVTransferParams, the kv_transfer_params of the prefill
// response, with a non-empty pushTransferID added, and writes decode's response
// to w. transferKey, prefillPodHostPort and the DP ranks are used only in
// MoRI-IO WRITE mode.
func (s *Server) runNIXLV2SerialDecode(
	w http.ResponseWriter, r *http.Request,
	uuidStr, transferKey, prefillPodHostPort string, globalDPRank, localDPRank int,
	pKVTransferParams any, pCachedTokens, pCreatedCacheTokens *int,
	pushTransferID string, prefillStart time.Time, prefillDuration time.Duration,
	leg nixlSerialLeg,
) {
	logger := log.FromContext(r.Context())
	ctx := r.Context()
	dCtx, decodeSpan := tracing.Tracer(tracerScope).Start(ctx, "decode",
		trace.WithSpanKind(trace.SpanKindInternal),
	)
	defer decodeSpan.End()

	streamingEnabled := leg.streamingEnabled(r)
	decodeSpan.SetAttributes(
		semconv.LLMDPDProxyRequestID(uuidStr),
		semconv.LLMDPDProxyConnector(constants.KVConnectorNIXLV2),
		semconv.LLMDPDProxyDecodeStreaming(streamingEnabled),
	)
	decodeStart := time.Now()

	dreq := r.Clone(withDecodeHeaderTimeout(dCtx, s.decodeHeaderTimeoutFor(r, streamingEnabled)))
	dreq.Header.Set(reqcommon.RequestIDHeaderKey, uuidStr)

	decodeLocalRank, err := s.prepareNIXLV2SerialDecodeKVParams(ctx, logger, pKVTransferParams, uuidStr, transferKey, prefillPodHostPort, globalDPRank, localDPRank)
	if err != nil {
		logger.Error(err, "failed to route MoRI-IO decode notify", "request_id", uuidStr)
		if err := errorBadGateway(w, r); err != nil {
			logger.Error(err, "failed to send error response to client")
		}
		return
	}
	if decodeLocalRank != "" {
		dreq.Header.Set(routing.DataParallelRankHeader, decodeLocalRank)
	}
	// P's response carries no transfer_id.
	if dKVParams, ok := pKVTransferParams.(map[string]any); ok && pushTransferID != "" {
		dKVParams[requestFieldTransferID] = pushTransferID
	}

	wrapDecodeWriter, observeDecodeSpan, dispatchDecode, dbodyLen, ok := leg.prepareDecode(w, r, dreq, uuidStr, pKVTransferParams)
	if !ok {
		return
	}

	if trace := logger.V(logging.TRACE); trace.Enabled() {
		trace.Info("sending request to decoder", logBodyBytesKey, dbodyLen)
	}
	statusWriter, decodeStatus := captureResponseStatus(w)
	decodeWriter, finalizeDecodeWriter := wrapDecodeWriter(statusWriter, pCachedTokens, pCreatedCacheTokens, streamingEnabled)
	decodeReturned := false
	defer recordDecodeAbort(r.Context(), &decodeReturned, decodeStart)
	dataParallelUsed := s.forwardDataParallel && s.dataParallelHandler(decodeWriter, dreq, func() {
		if observeDecodeSpan != nil {
			observeDecodeSpan(decodeSpan)
		}
	})
	decodeSpan.SetAttributes(semconv.LLMDPDProxyDecodeDataParallel(dataParallelUsed))

	if !dataParallelUsed {
		if s.config.DecoderURL != nil {
			logger.V(logging.DEBUG).Info("sending request to decoder", "to", s.config.DecoderURL.Host)
			decodeSpan.SetAttributes(semconv.LLMDPDProxyDecodeTarget(s.config.DecoderURL.Host))
		}
		dispatchDecode(decodeWriter, dreq)
	}
	decodeReturned = true
	if err := finalizeDecodeWriter(); err != nil {
		observeStageDuration(r.Context(), routing.StageDecode, time.Since(decodeStart))
		observeStageError(r.Context(), routing.StageDecode)
		logger.Error(err, "failed to flush cached token response writer")
		decodeSpan.SetStatus(codes.Error, "failed to flush cached token response writer")
		return
	}

	decodeDuration := time.Since(decodeStart)
	observeStageDuration(r.Context(), routing.StageDecode, decodeDuration)
	if decodeStatus.failed() {
		observeStageError(r.Context(), routing.StageDecode)
		decodeSpan.SetStatus(codes.Error, "decode request failed")
	}
	decodeSpan.SetAttributes(semconv.LLMDPDProxyDecodeDurationMs(float64(decodeDuration.Milliseconds())))
	recordSequentialPDTimingAttrs(ctx, decodeSpan, prefillStart, prefillDuration, decodeStart, decodeDuration)
}

// servePrefill bounds HTTP and gRPC prefill and encoder responses.
// It returns the body-copy failure in place of the reverse proxy's
// http.ErrAbortHandler panic.
func servePrefill(h http.Handler, pw *bufferedResponseWriter, r *http.Request) (err error) {
	pw.bodyLimit = reqcommon.MaxPrefillResponseBytes
	defer func() {
		if rec := recover(); rec != nil {
			if rec != http.ErrAbortHandler {
				panic(rec)
			}
			err = errPrefillAborted
		}
		if pw.overflowed {
			err = errPrefillResponseTooLarge
		}
	}()
	h.ServeHTTP(pw, r)
	return nil
}

// servePrefillAttempt sends one prefill attempt, its body set by setReq,
// bounded by Config.PrefillTimeout when it is set. timedOut reports whether the
// timeout ended the attempt before a complete response arrived.
func (s *Server) servePrefillAttempt(h http.Handler, pw *bufferedResponseWriter, preq *http.Request, setReq func(*http.Request)) (timedOut bool, err error) {
	ctx := preq.Context()
	attempt := preq
	if s.config.PrefillTimeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, s.config.PrefillTimeout)
		defer cancel()
		attempt = preq.WithContext(ctx)
	}
	setReq(attempt)
	err = servePrefill(h, pw, attempt)
	timedOut = errors.Is(ctx.Err(), context.DeadlineExceeded) &&
		preq.Context().Err() == nil &&
		(err != nil || prefillAttemptFailed(pw))
	return timedOut, err
}

// sendPrefillTimeout writes the 504 for a prefill that Config.PrefillTimeout ended.
func (s *Server) sendPrefillTimeout(w http.ResponseWriter, r *http.Request) error {
	return sendError(w, r, http.StatusGatewayTimeout, "prefill request timed out after "+s.config.PrefillTimeout.String())
}

// prefillAttemptFailed reports whether pw holds an error response. The prefill
// proxy answers a gRPC request it could not complete with a gRPC error status
// over HTTP 200.
func prefillAttemptFailed(pw *bufferedResponseWriter) bool {
	return isHTTPError(pw.statusCode) || grpcframe.HasErrorStatus(pw.headers)
}

// prefillCounts returns the counts the prefill leg measured for a handoff
// that moved blocks: nil when the leg measured none or the handoff moved
// nothing, in which case decode recomputes the prompt and the counts it
// reports are its own measurements.
func prefillCounts(pUsage any, pKVParams map[string]any) (cachedTokens, createdCacheTokens *int) {
	if len(pKVParams) == 0 {
		return nil, nil
	}
	return usage.CacheCounts(pUsage)
}

// decodeResponseWriter returns the writer the decode response is streamed
// through, and the function that flushes whatever it buffered. Without a
// prefill count to apply the client gets the decode worker's bytes untouched.
func decodeResponseWriter(w http.ResponseWriter, cachedTokens, createdCacheTokens *int, streaming bool) (http.ResponseWriter, func() error) {
	if cachedTokens == nil && createdCacheTokens == nil {
		return w, func() error { return nil }
	}
	return usage.NewResponseWriter(w, usage.Options{
		CachedTokens:       cachedTokens,
		CreatedCacheTokens: createdCacheTokens,
	}, streaming)
}

// nixlParallelLeg adapts one wire format (JSON or vLLM gRPC) to MoRI-IO parallel dispatch.
type nixlParallelLeg interface {
	preparePrefill(preq *http.Request, span trace.Span) int
	prepareDecode(dreq *http.Request) int
	observeDecodeSpan(span trace.Span)
	checkPrefill(pw *bufferedResponseWriter) (failed bool, err error)
	decodeWriter(w http.ResponseWriter, dreq *http.Request, uuidStr string, pw *bufferedResponseWriter) (http.ResponseWriter, func() error)
	relayPrefillFailure(w http.ResponseWriter, r *http.Request, uuidStr string, pw *bufferedResponseWriter, err error)
}

type httpNIXLParallelLeg struct {
	pbody      []byte
	dbody      []byte
	streaming  bool
	toolFields *toolCallingRequest
}

func (l *httpNIXLParallelLeg) preparePrefill(preq *http.Request, span trace.Span) int {
	setRequestBody(preq, l.pbody)
	l.toolFields.compareValidatedDispatchedForSpan(l.pbody, span)
	return len(l.pbody)
}

func (l *httpNIXLParallelLeg) prepareDecode(dreq *http.Request) int {
	setRequestBody(dreq, l.dbody)
	return len(l.dbody)
}

func (l *httpNIXLParallelLeg) observeDecodeSpan(span trace.Span) {
	l.toolFields.compareValidatedDispatchedForSpan(l.dbody, span)
}

func (l *httpNIXLParallelLeg) checkPrefill(pw *bufferedResponseWriter) (bool, error) {
	return isHTTPError(pw.statusCode), nil
}

func (l *httpNIXLParallelLeg) decodeWriter(w http.ResponseWriter, dreq *http.Request, uuidStr string, prefillResp *bufferedResponseWriter) (http.ResponseWriter, func() error) {
	// Rewrite decode's usage with the prefill cache counts, as in serial dispatch.
	var prefillerResponse prefillResponse
	if err := json.Unmarshal(prefillResp.bodyBytes(), &prefillerResponse); err != nil {
		log.FromContext(dreq.Context()).Error(jsonErrorForLog(err), "concurrent-dispatch: failed to parse prefill response", "request_id", uuidStr)
	}
	pUsage := prefillerResponse.Usage
	pKVParams, _ := prefillerResponse.KVTransferParams.(map[string]any)
	cachedTokens, createdCacheTokens := prefillCounts(pUsage, pKVParams)
	return decodeResponseWriter(w, cachedTokens, createdCacheTokens, l.streaming)
}

func (l *httpNIXLParallelLeg) relayPrefillFailure(w http.ResponseWriter, r *http.Request, uuidStr string, prefillResp *bufferedResponseWriter, prefillErr error) {
	logger := log.FromContext(r.Context())
	if errors.Is(prefillErr, errPrefillResponseTooLarge) {
		if err := errorBadGateway(w, r); err != nil {
			logger.Error(err, "failed to send prefill error to client (concurrent-dispatch)")
		}
		return
	}
	status := http.StatusBadGateway
	if prefillResp != nil {
		status = prefillResp.statusCode
		for key, values := range prefillResp.Header() {
			for _, v := range values {
				w.Header().Add(key, v)
			}
		}
	}
	bodyBytes := 0
	if prefillResp != nil {
		bodyBytes = prefillResp.buffer.Len()
	}
	logger.Info("concurrent-dispatch: prefill failed; returning prefill error and aborting decode",
		"request_id", uuidStr, "p_status", status, logBodyBytesKey, bodyBytes)
	w.WriteHeader(status)
	if prefillResp != nil {
		if _, writeErr := w.Write(prefillResp.bodyBytes()); writeErr != nil {
			logger.Error(writeErr, "failed to send prefill error to client (concurrent-dispatch)")
		}
	}
}

// runNIXLProtocolV2WriteParallel is the MoRI-IO WRITE-mode concurrent-dispatch
// path: it builds both the prefill and decode bodies up front (synthesising
// decode's kv_transfer_params from config and prefillPodHostPort) and fires the
// two upstream calls in parallel so decode's block allocation overlaps prefill.
func (s *Server) runNIXLProtocolV2WriteParallel(
	w http.ResponseWriter, r *http.Request, original []byte,
	body map[string]any, uuidStr, transferKey, prefillPodHostPort string, source *kvSource,
	apiType reqcommon.APIType,
) {
	toolFields, _ := captureInferenceToolCallingRequest(r, apiType, original)
	defer toolFields.report(r.Context())

	logger := log.FromContext(r.Context())
	logger.V(logging.DEBUG).Info("running NIXL protocol V2 (concurrent dispatch)",
		"url", prefillPodHostPort, "request_id", uuidStr)

	dpRank, prefillKV, decodeKV := s.buildNIXLV2ParallelKVParams(r, uuidStr, transferKey, prefillPodHostPort, source)
	leg, ok := s.newHTTPNIXLParallelLeg(w, r, body, apiType, prefillKV, decodeKV, toolFields)
	if !ok {
		return
	}
	s.executeNIXLV2WriteParallel(w, r, uuidStr, prefillPodHostPort, dpRank, leg, nil)
}

// newHTTPNIXLParallelLeg encodes the prefill and decode requests of a parallel
// dispatch from the client's body, which it leaves unchanged. On failure it
// answers the client and reports false.
func (s *Server) newHTTPNIXLParallelLeg(
	w http.ResponseWriter, r *http.Request, body map[string]any, apiType reqcommon.APIType,
	prefillKV, decodeKV map[string]any, toolFields *toolCallingRequest,
) (*httpNIXLParallelLeg, bool) {
	logger := log.FromContext(r.Context())

	prefillRequest := maps.Clone(body)
	// The EPP may forward the rendered prompt as kv_transfer_params.prompt_token_ids;
	// both hops replace kv_transfer_params, so carry the IDs or both pods re-tokenize.
	promptTokenIDs := s.clientPromptTokenIDs(body)
	prefillRequest[reqcommon.FieldKVTransferParams] = prefillKV
	setPromptTokenIDs(prefillKV, promptTokenIDs)
	reqcommon.CapSingleToken(prefillRequest, apiType)

	pbody, err := json.Marshal(prefillRequest)
	if err != nil {
		if err := errorJSONInvalid(w, r, err); err != nil {
			logger.Error(err, "failed to send error response to client (concurrent-dispatch marshal P)")
		}
		return nil, false
	}

	decodeRequest := maps.Clone(body)
	// Decode behind a prefiller has no ECConnector; the prefill stage consumed the encoder cache.
	delete(decodeRequest, reqcommon.FieldECTransferParams)
	decodeRequest[reqcommon.FieldKVTransferParams] = decodeKV
	setPromptTokenIDs(decodeKV, promptTokenIDs)

	dbody, err := json.Marshal(decodeRequest)
	if err != nil {
		if err := errorJSONInvalid(w, r, err); err != nil {
			logger.Error(err, "failed to send error response to client (concurrent-dispatch marshal D)")
		}
		return nil, false
	}

	streamingEnabled, _ := body[reqcommon.FieldStream].(bool)
	return &httpNIXLParallelLeg{
		pbody:      pbody,
		dbody:      dbody,
		streaming:  streamingEnabled,
		toolFields: toolFields,
	}, true
}

// nixlParallelHooks adds steps to executeNIXLV2WriteParallel. MoRI-IO WRITE
// mode passes nil.
type nixlParallelHooks interface {
	// waitTimeout bounds the wait for prefill's outcome. message answers the
	// client with a 504 when it runs out.
	waitTimeout() (timeout time.Duration, message string)
	// mustResendDecode is called with a successful prefill response before
	// decode's response is committed. When it reports true, the dispatch
	// cancels decode, drops its response and calls resendDecode once decode
	// returned.
	mustResendDecode(ctx context.Context, pw *bufferedResponseWriter) bool
	// resendDecode sends decode again and writes its response to w.
	// prefillStart and prefillDuration time the prefill of the dispatch.
	resendDecode(w http.ResponseWriter, prefillStart time.Time, prefillDuration time.Duration)
	// retryPrefill reports whether a failed prefill response is retried on the
	// serial path instead of being relayed to the client.
	retryPrefill(pw *bufferedResponseWriter) bool
	// finish runs once the dispatch has answered the client. failed reports a
	// prefill failure relayed to the client, a timeout or a failed decode.
	finish(ctx context.Context, failed bool)
}

// executeNIXLV2WriteParallel sends the prefill and decode requests of leg at
// once. It reports whether it answered the client; it does not when hooks
// retry prefill on the serial path.
func (s *Server) executeNIXLV2WriteParallel(
	w http.ResponseWriter, r *http.Request,
	uuidStr, prefillPodHostPort string, dpRank int,
	leg nixlParallelLeg, hooks nixlParallelHooks,
) bool {
	logger := log.FromContext(r.Context())
	tracer := tracing.Tracer()
	parentCtx := r.Context()
	requestStartedAt := time.Now()

	// ---------- Fire prefill + decode in parallel ----------
	prefillHandler, err := s.prefillerProxyHandler(prefillPodHostPort)
	if err != nil {
		logger.Error(err, "failed to create prefill handler (concurrent-dispatch)")
		if err := errorBadGateway(w, r); err != nil {
			logger.Error(err, "failed to send error response to client (concurrent-dispatch P handler init)")
		}
		return true
	}

	// Fire prefill and decode concurrently, but DEFER committing decode's
	// response to the client until prefill's outcome is known (the commit
	// point). Both requests share a cancelable context so a failed or hung prefill
	// aborts decode's in-flight request / KV wait immediately instead of
	// letting it hang, and decode's output is buffered so a failed prefill can
	// never surface a bogus 200 to the client.
	dispatchCtx, cancel := context.WithCancel(parentCtx)
	defer cancel()

	pCtx, prefillSpan := tracer.Start(dispatchCtx, "prefill",
		trace.WithSpanKind(trace.SpanKindInternal),
	)
	prefillSpan.SetAttributes(
		semconv.LLMDPDProxyRequestID(uuidStr),
		semconv.LLMDPDProxyPrefillTarget(prefillPodHostPort),
		semconv.LLMDPDProxyConnector("nixlv2"),
		semconv.LLMDPDProxyParallelDispatch(true),
	)
	preq := r.Clone(pCtx)
	setPrefillDPRank(preq)
	preq.Header.Set(reqcommon.RequestIDHeaderKey, uuidStr)
	if s.config.MoRIIODPSize > 1 {
		preq.Header.Set(routing.DataParallelRankHeader, strconv.Itoa(dpRank))
	}
	pbodyLen := leg.preparePrefill(preq, prefillSpan)

	dCtx, decodeSpan := tracer.Start(dispatchCtx, "decode",
		trace.WithSpanKind(trace.SpanKindInternal),
	)
	defer decodeSpan.End()
	decodeSpan.SetAttributes(
		semconv.LLMDPDProxyRequestID(uuidStr),
		semconv.LLMDPDProxyConnector("nixlv2"),
		semconv.LLMDPDProxyParallelDispatch(true),
	)
	dreq := r.Clone(dCtx)
	dreq.Header.Set(reqcommon.RequestIDHeaderKey, uuidStr)
	if s.config.MoRIIODPSize > 1 {
		dreq.Header.Set(routing.DataParallelRankHeader, strconv.Itoa(dpRank))
	}
	dbodyLen := leg.prepareDecode(dreq)

	if trace := logger.V(logging.TRACE); trace.Enabled() {
		trace.Info("concurrent-dispatch prefill request body", logBodyBytesKey, pbodyLen)
		trace.Info("concurrent-dispatch decode request body", logBodyBytesKey, dbodyLen)
	}

	// Decode writes into a deferred writer that buffers everything until we
	// commit() (prefill succeeded -> flush + stream on) or abort() (prefill
	// failed -> discard); it never writes to the client directly.
	dcw := newDeferredCommitWriter()
	var finalizeDecodeWriter func() error

	// Prefill goroutine: body is buffered so it can be returned to the client
	// verbatim on failure. On ANY non-2xx status (transport errors surface as
	// 502 from the reverse proxy) it cancels the shared context so decode's
	// KV wait aborts immediately.
	var prefillResp *bufferedResponseWriter
	var prefillFailed bool
	var prefillErr error
	// Written by the prefill goroutine, read after prefillDone is closed.
	var prefillDuration time.Duration
	var prefillSampled bool
	prefillDone := make(chan struct{})
	prefillStartedAt := time.Now()
	go func() {
		defer close(prefillDone)
		defer prefillSpan.End()
		pw := &bufferedResponseWriter{}
		prefillErr = servePrefill(prefillHandler, pw, preq)
		if errors.Is(prefillErr, errPrefillAborted) {
			if pCtx.Err() == nil {
				prefillSpan.SetStatus(codes.Error, "prefill handler aborted")
				cancel()
				log.FromContext(pCtx).Error(nil, "concurrent-dispatch prefill handler aborted", "request_id", uuidStr)
			}
			return
		}
		prefillFailed = prefillErr != nil
		if !prefillFailed {
			prefillResp = pw
			prefillFailed, prefillErr = leg.checkPrefill(pw)
		}
		prefillDuration = time.Since(prefillStartedAt)
		// The serial path samples the prefill stage of a request it retries.
		if !prefillFailed || pCtx.Err() != nil || hooks == nil || !hooks.retryPrefill(pw) {
			observeStageDuration(r.Context(), routing.StagePrefill, prefillDuration)
			prefillSampled = true
		}
		prefillSpan.SetAttributes(
			semconv.LLMDPDProxyPrefillStatusCode(pw.statusCode),
			semconv.LLMDPDProxyPrefillDurationMs(float64(prefillDuration.Milliseconds())),
		)
		if prefillFailed && pCtx.Err() == nil {
			prefillSpan.SetStatus(codes.Error, "prefill request failed")
			cancel() // KV will never arrive -> abort decode instead of hanging
			if errors.Is(prefillErr, errPrefillResponseTooLarge) {
				log.FromContext(pCtx).Error(prefillErr, "concurrent-dispatch prefill response rejected",
					"request_id", uuidStr)
				return
			}
			log.FromContext(pCtx).Error(prefillErr, "concurrent-dispatch prefill returned error status",
				"status", pw.statusCode, "request_id", uuidStr, logBodyBytesKey, pw.buffer.Len())
		}
	}()

	// Decode goroutine: buffers into dcw. dataParallelHandler may steal the
	// request and dispatch to another data-parallel replica; preserve that
	// semantics but still route through the deferred writer.
	decodeDone := make(chan struct{})
	decodeStartedAt := time.Now()
	// Swallowing the abort here keeps the process alive but hides the failure
	// from the client, so record it and replay it on the request goroutine.
	var decodeAborted atomic.Bool
	// Set when decode is cancelled to be sent again.
	var decodeResent atomic.Bool
	// Written by the decode goroutine, read after decodeDone is closed.
	var decodeDuration time.Duration
	go func() {
		defer close(decodeDone)
		defer func() { decodeDuration = time.Since(decodeStartedAt) }()
		// Same recover: abort this request, do not kill the process.
		defer func() {
			if rec := recover(); rec != nil {
				if rec != http.ErrAbortHandler {
					panic(rec)
				}
				decodeSpan.SetStatus(codes.Error, "decode handler aborted")
				decodeAborted.Store(true)
				dcw.abort()
				if decodeResent.Load() {
					log.FromContext(dCtx).V(logging.DEBUG).Info("concurrent-dispatch decode handler aborted after it was cancelled to be sent again",
						"request_id", uuidStr)
					return
				}
				log.FromContext(dCtx).Error(nil, "concurrent-dispatch decode handler aborted",
					"request_id", uuidStr)
			}
		}()
		// The request goroutine reads the aggregate only after decodeDone closes.
		dataParallelUsed := s.forwardDataParallel && s.dataParallelHandler(dcw, dreq, func() {
			leg.observeDecodeSpan(decodeSpan)
		})
		decodeSpan.SetAttributes(semconv.LLMDPDProxyDecodeDataParallel(dataParallelUsed))
		if !dataParallelUsed {
			decodeSpan.SetAttributes(semconv.LLMDPDProxyDecodeTarget(s.config.DecoderURL.Host))
			leg.observeDecodeSpan(decodeSpan)
			s.decoderProxy.ServeHTTP(dcw, dreq)
		}
		decodeSpan.SetAttributes(semconv.LLMDPDProxyDecodeDurationMs(float64(time.Since(decodeStartedAt).Milliseconds())))
	}()

	// Commit point: wait for prefill's outcome, bounded by a KV-wait backstop
	// so a hung/unreachable prefill cannot make decode wait for KV forever.
	waitTimeout := s.config.MoRIIOParallelDecodeWaitTimeout
	if waitTimeout <= 0 {
		waitTimeout = defaultMoRIIOParallelDecodeWaitTimeout
	}
	timeoutMessage := "decode aborted: prefill did not complete within the MoRI-IO parallel-dispatch KV-wait timeout"
	if hooks != nil {
		waitTimeout, timeoutMessage = hooks.waitTimeout()
	}
	timer := time.NewTimer(waitTimeout)
	defer timer.Stop()

	// Set once this goroutine has written a terminal response of its own, so an
	// aborted decode cannot write a second status over it.
	clientResponded := false
	// Set when the KV-wait timer fired; decode then ran for the full timeout.
	decodeTimedOut := false
	// Set when prefill failed or timed out or when decode failed.
	dispatchFailed := false
	// Set when the failed prefill is retried on the serial path.
	retrySerially := false

	for decodeFinished := decodeDone; ; {
		select {
		case <-decodeFinished:
			if dispatchCtx.Err() != nil || !decodeAborted.Load() && !dcw.failed() {
				// Prefill can cancel decode before prefillDone closes.
				// A successful decode also waits for prefill's outcome.
				decodeFinished = nil
				continue
			}
			cancel()
			if !decodeAborted.Load() {
				dcw.commit(w)
			}
			<-prefillDone
		case <-prefillDone:
			if prefillResp != nil && !prefillFailed {
				if hooks != nil && hooks.mustResendDecode(parentCtx, prefillResp) {
					// Decode registered with an engine that did not run this
					// prefill, so no KV is written into its blocks once it is
					// cancelled.
					decodeResent.Store(true)
					cancel()
					dcw.abort()
					clientResponded = true
					break
				}
				decodeWriter, finalize := leg.decodeWriter(w, dreq, uuidStr, prefillResp)
				finalizeDecodeWriter = finalize
				if !dcw.commit(decodeWriter) {
					logger.Error(nil, "concurrent-dispatch: decode aborted before prefill-success commit",
						"request_id", uuidStr)
				}
				break
			}
			// Prefill failed: abort decode, then retry on the serial path or
			// return the prefill error verbatim.
			cancel()
			dcw.abort()
			if hooks != nil && hooks.retryPrefill(prefillResp) {
				logger.Info("retrying prefill request",
					"attempt", 1,
					"target", prefillPodHostPort,
					"request_id", uuidStr,
					"previous_code", prefillResp.statusCode)
				select {
				case <-time.After(s.config.PrefillRetryBackoff):
					retrySerially = true
				case <-parentCtx.Done():
				}
				if retrySerially {
					break
				}
			}
			observeStageError(r.Context(), routing.StagePrefill)
			dispatchFailed = true
			clientResponded = true
			leg.relayPrefillFailure(w, r, uuidStr, prefillResp, prefillErr)
		case <-timer.C:
			// Prefill did not resolve within the backstop window: cancel both requests
			// and fail rather than hang waiting for KV that may never arrive.
			cancel()
			dcw.abort()
			// Counted here rather than from prefill's own outcome: the cancelled
			// prefill may still come back 2xx if it completed as the timer fired.
			observeStageError(r.Context(), routing.StagePrefill)
			decodeTimedOut = true
			dispatchFailed = true
			logger.Error(nil, "concurrent-dispatch: prefill did not complete within KV-wait timeout; aborting",
				"request_id", uuidStr, "timeout", waitTimeout.String())
			clientResponded = true
			if writeErr := sendError(w, r, http.StatusGatewayTimeout, timeoutMessage); writeErr != nil {
				logger.Error(writeErr, "failed to send timeout error to client (concurrent-dispatch)")
			}
			<-prefillDone // let the cancelled prefill goroutine finish to avoid a leak
		}
		break
	}
	// The prefill goroutine leaves a failure that hooks retry unsampled, which
	// the serial path samples when it retries.
	if !retrySerially && prefillResp != nil && !prefillSampled {
		observeStageDuration(r.Context(), routing.StagePrefill, prefillDuration)
	}

	// Wait for decode to finish (streamed on success, or promptly aborted) so
	// we never leak the decode goroutine or its response body.
	<-decodeDone
	if retrySerially {
		return false
	}
	// Flush buffered trailers before finalizeDecodeWriter so the gRPC cached-token
	// finish path sees any decode error trailer instead of writing Unavailable
	// alongside it.
	dcw.flushTrailers()
	if decodeResent.Load() {
		// The resent decode request gets its own span.
		decodeSpan.End()
		hooks.resendDecode(w, prefillStartedAt, prefillDuration)
	}
	var finalizeErr error
	if finalizeDecodeWriter != nil && !decodeAborted.Load() {
		if finalizeErr = finalizeDecodeWriter(); finalizeErr != nil {
			logger.Error(finalizeErr, "failed to flush cached token response writer (concurrent-dispatch)",
				"request_id", uuidStr)
		}
	}

	// Decode errors are attributed only when the commit point let decode's
	// response reach the client. When the commit point wrote the response
	// itself (prefill error or KV-wait timeout), decode's output was discarded
	// and the failure is counted as a prefill error. Decode duration is also
	// sampled on the KV-wait timeout, where decode waited the full timeout.
	if !clientResponded {
		observeStageDuration(r.Context(), routing.StageDecode, decodeDuration)
		if decodeAborted.Load() || dcw.failed() || finalizeErr != nil {
			observeStageError(r.Context(), routing.StageDecode)
			dispatchFailed = true
		}
	} else if decodeTimedOut {
		observeStageDuration(r.Context(), routing.StageDecode, decodeDuration)
	}
	if hooks != nil {
		hooks.finish(parentCtx, dispatchFailed)
	}

	if currentSpan := trace.SpanFromContext(parentCtx); currentSpan.SpanContext().IsValid() {
		var totalDuration time.Duration
		if requestStartValue := parentCtx.Value(requestStartTimeKey); requestStartValue != nil {
			if requestStart, ok := requestStartValue.(time.Time); ok {
				totalDuration = time.Since(requestStart)
			}
		}
		currentSpan.SetAttributes(
			semconv.LLMDPDProxyTotalDurationMs(float64(totalDuration.Milliseconds())),
			semconv.LLMDPDProxyParallelWindowMs(float64(time.Since(requestStartedAt).Milliseconds())),
			semconv.LLMDPDProxyParallelDispatch(true),
		)
	}
	// Replay the decode abort here, on the request goroutine, so it reaches the
	// client the way it does on the strictly-serial path. Skipped when the
	// commit point already wrote the prefill error or the KV-wait timeout,
	// which own the response.
	if decodeAborted.Load() && !clientResponded {
		if dcw.responseStarted() {
			// Decode's response is already on the wire, so the status cannot be
			// changed; net/http recovers this and drops the connection, leaving
			// the client a truncated stream rather than a clean terminator.
			panic(http.ErrAbortHandler)
		}
		// Nothing was relayed, so the response is still ours to write. Returning
		// without one would let net/http synthesise an empty 200.
		if err := errorBadGateway(w, r); err != nil {
			logger.Error(err, "failed to send decode abort error to client (concurrent-dispatch)")
		}
	}
	return true
}

func (s *Server) buildNIXLV2SerialPrefillKVParams(ctx context.Context, transferKey string, globalDPRank int, source *kvSource) map[string]any {
	var pkv map[string]any
	if s.config.MoRIIOWriteMode {
		transferID := moriioTransferID(transferKey)
		pkv = map[string]any{
			reqcommon.FieldDoRemoteDecode:    true,
			reqcommon.FieldDoRemotePrefill:   false,
			reqcommon.FieldRemoteEngineID:    nil,
			reqcommon.FieldRemoteBlockIDs:    nil,
			reqcommon.FieldRemoteHost:        s.currentDecodePodIP(ctx),
			reqcommon.FieldRemotePort:        nil,
			requestFieldRemoteNotifyPort:     s.config.MoRIIODecodeNotifyPort,
			requestFieldRemoteDPRank:         globalDPRank,
			requestFieldRemoteDPRankOverride: true,
			requestFieldRemoteHandshakePort:  s.config.MoRIIODecodeHandshakePort,
			requestFieldTransferID:           transferID,
			"tp_size":                        s.config.MoRIIOTPSize,
			"remote_dp_size":                 s.config.MoRIIODPSize,
		}
		if decodeHosts := s.currentDecodeHosts(ctx); len(decodeHosts) > 0 {
			hosts := make([]any, len(decodeHosts))
			for i, h := range decodeHosts {
				hosts[i] = h
			}
			pkv["remote_hosts"] = hosts
			if s.config.MoRIIODPSizeLocal > 0 {
				pkv["remote_dp_size_local"] = s.config.MoRIIODPSizeLocal
			}
		}
	} else {
		pkv = map[string]any{
			reqcommon.FieldDoRemoteDecode:  true,
			reqcommon.FieldDoRemotePrefill: false,
			reqcommon.FieldRemoteEngineID:  nil,
			reqcommon.FieldRemoteBlockIDs:  nil,
			reqcommon.FieldRemoteHost:      nil,
			reqcommon.FieldRemotePort:      nil,
		}
	}
	addP2PPullToPrefill(pkv, source)
	return pkv
}

func (s *Server) prepareNIXLV2SerialDecodeKVParams(
	ctx context.Context,
	logger logr.Logger,
	pKVTransferParams any,
	uuidStr, transferKey, prefillPodHostPort string,
	globalDPRank, localDPRank int,
) (string, error) {
	if !s.config.MoRIIOWriteMode {
		return "", nil
	}
	decodeDPRank, usedReturned := resolveDecodeDPRank(pKVTransferParams, globalDPRank, s.config.MoRIIODPSize)
	if pkv, ok := pKVTransferParams.(map[string]any); ok {
		if !usedReturned && s.config.MoRIIODPSizeLocal > 0 && s.config.MoRIIODPSize > s.config.MoRIIODPSizeLocal {
			prefillHost := s.resolver().resolveOne(ctx, routing.ExtractHost(prefillPodHostPort))
			podIndex := slices.Index(s.currentRemoteHosts(ctx), prefillHost)
			if podIndex < 0 {
				return "", fmt.Errorf("cannot determine prefill pod index for %q", prefillHost)
			}
			decodeDPRank = podIndex*s.config.MoRIIODPSizeLocal + localDPRank
		}
		if rv, present := pkv[requestFieldRemoteDPRank]; present && !usedReturned {
			logger.Info("prefill returned invalid/out-of-range remote_dp_rank; using fallback DP rank",
				"request_id", uuidStr, "returned", rv,
				"dp_size", s.config.MoRIIODPSize, "rank", decodeDPRank)
		}
		pkv[requestFieldRemoteDPRank] = decodeDPRank
		pkv[requestFieldRemoteDPRankOverride] = true
		// vLLM's decode worker notifies prefill only when its global rank equals
		// remote_dp_rank or is_request_leader is set, and the two ranks can differ.
		pkv["is_request_leader"] = true
		if _, present := pkv[requestFieldTransferID]; !present {
			pkv[requestFieldTransferID] = moriioTransferID(transferKey)
		}
		if _, present := pkv[requestFieldRemoteNotifyPort]; !present {
			pkv[requestFieldRemoteNotifyPort] = s.config.MoRIIODecodeNotifyPort
		}
		if _, present := pkv[requestFieldRemoteHandshakePort]; !present {
			pkv[requestFieldRemoteHandshakePort] = s.config.MoRIIODecodeHandshakePort
		}
		if _, present := pkv["remote_dp_size"]; !present {
			pkv["remote_dp_size"] = s.config.MoRIIODPSize
		}
		if remoteHosts := s.currentRemoteHosts(ctx); len(remoteHosts) > 0 {
			if _, present := pkv["remote_hosts"]; !present {
				hosts := make([]any, len(remoteHosts))
				for i, h := range remoteHosts {
					hosts[i] = h
				}
				pkv["remote_hosts"] = hosts
			}
			if s.config.MoRIIODPSizeLocal > 0 {
				if _, present := pkv["remote_dp_size_local"]; !present {
					pkv["remote_dp_size_local"] = s.config.MoRIIODPSizeLocal
				}
			}
		}
	}
	if s.config.MoRIIODPSize > 1 {
		decodeLocalDPRank := foldDPRankToLocal(
			decodeDPRank,
			s.config.MoRIIODPSize,
			s.config.MoRIIODPSizeLocal,
		)
		return strconv.Itoa(decodeLocalDPRank), nil
	}
	return "", nil
}

func (s *Server) buildNIXLV2ParallelKVParams(
	r *http.Request,
	uuidStr, transferKey, prefillPodHostPort string,
	source *kvSource,
) (dpRank int, prefillKV, decodeKV map[string]any) {
	ctx := r.Context()
	transferID := moriioTransferID(transferKey)
	dpLocal := s.config.MoRIIODPSizeLocal
	if dpLocal <= 0 {
		dpLocal = s.config.MoRIIODPSize
	}
	if dpLocal <= 0 {
		dpLocal = 1
	}
	if s.config.MoRIIODPSize > 1 {
		_, dpRank = pickDPRanks(
			transferKey,
			s.config.MoRIIODPSize,
			s.config.MoRIIODPSizeLocal,
		)
	} else {
		// The sidecar picks no rank, so the KV metadata names the rank the
		// prefill request carries.
		dpRank = prefillDPRank(r)
	}

	decodePodIP := s.currentDecodePodIP(ctx)
	decodeHosts := s.currentDecodeHosts(ctx)

	prefillKV = map[string]any{
		reqcommon.FieldDoRemoteDecode:    true,
		reqcommon.FieldDoRemotePrefill:   false,
		reqcommon.FieldRemoteEngineID:    nil,
		reqcommon.FieldRemoteBlockIDs:    nil,
		reqcommon.FieldRemoteHost:        decodePodIP,
		reqcommon.FieldRemotePort:        nil,
		requestFieldRemoteNotifyPort:     s.config.MoRIIODecodeNotifyPort,
		requestFieldRemoteDPRank:         dpRank,
		requestFieldRemoteDPRankOverride: true,
		requestFieldRemoteHandshakePort:  s.config.MoRIIODecodeHandshakePort,
		requestFieldTransferID:           transferID,
		"tp_size":                        s.config.MoRIIOTPSize,
		"remote_dp_size":                 s.config.MoRIIODPSize,
	}
	if len(decodeHosts) > 0 {
		hosts := make([]any, len(decodeHosts))
		for i, h := range decodeHosts {
			hosts[i] = h
		}
		prefillKV["remote_hosts"] = hosts
		if s.config.MoRIIODPSizeLocal > 0 {
			prefillKV["remote_dp_size_local"] = s.config.MoRIIODPSizeLocal
		}
	}
	addP2PPullToPrefill(prefillKV, source)

	prefillHost := routing.ExtractHost(prefillPodHostPort)
	remoteHosts := s.currentRemoteHosts(ctx)

	decodeKV = map[string]any{
		reqcommon.FieldDoRemotePrefill:   true,
		reqcommon.FieldDoRemoteDecode:    false,
		reqcommon.FieldRemoteEngineID:    net.JoinHostPort(prefillHost, strconv.Itoa(s.config.MoRIIOPrefillHandshakePort)),
		reqcommon.FieldRemoteBlockIDs:    []any{},
		reqcommon.FieldRemoteHost:        prefillHost,
		reqcommon.FieldRemotePort:        s.config.MoRIIOPrefillHandshakePort,
		requestFieldRemoteNotifyPort:     s.config.MoRIIOPrefillNotifyPort,
		requestFieldRemoteDPRank:         dpRank,
		requestFieldRemoteDPRankOverride: true,
		requestFieldRemoteHandshakePort:  s.config.MoRIIOPrefillHandshakePort,
		requestFieldTransferID:           transferID,
		"tp_size":                        s.config.MoRIIOTPSize,
		"remote_dp_size":                 dpLocal,
		"is_request_leader":              true,
		"remote_request_id":              uuidStr,
	}
	if len(remoteHosts) > 0 {
		decodeKV["remote_hosts"] = []any{prefillHost}
		if s.config.MoRIIODPSizeLocal > 0 {
			decodeKV["remote_dp_size_local"] = s.config.MoRIIODPSizeLocal
		}
	}
	return dpRank, prefillKV, decodeKV
}

// nixlPushPrefillTimeoutMessage answers a parallel NIXL push dispatch that ran
// into --nixl-push-prefill-timeout.
const nixlPushPrefillTimeoutMessage = "prefill did not respond within the NIXL push prefill timeout"

// nixlPushParallelIdentity returns the cached NIXL push identity of the
// prefill endpoint when the request can send its prefill and decode requests
// at once. On a cache miss the serial path runs and learns the identity. In
// NIXL push mode it records the reason for the dispatch mode.
//
// The identity belongs to the vLLM engine that answered. An endpoint with
// several data-parallel ranks behind one HTTP port answers from a different
// engine per request, so its cached identity often does not match and decode
// is sent again.
// TODO: key the identity by data-parallel rank and pin the prefill request to
// it with x-data-parallel-rank, once ranks behind one endpoint can be routed to.
func (s *Server) nixlPushParallelIdentity(ctx context.Context, prefillPodHostPort string) (nixlPushIdentity, bool) {
	if !s.config.NIXLPushMode {
		return nixlPushIdentity{}, false
	}
	identity, ok := s.nixlPushIdentities.get(prefillPodHostPort)
	if !ok {
		recordNIXLPushDispatch(ctx, metrics.NIXLPushReasonCacheMiss)
		return nixlPushIdentity{}, false
	}
	recordNIXLPushDispatch(ctx, metrics.NIXLPushReasonCacheHit)
	return identity, true
}

// recordNIXLPushDispatch counts a NIXL push dispatch and sets its reason on the
// request span, where the reason of a later dispatch of the same request
// replaces it.
func recordNIXLPushDispatch(ctx context.Context, reason string) {
	metrics.RecordNIXLPushDispatch(reason)
	trace.SpanFromContext(ctx).SetAttributes(semconv.LLMDPDProxyNIXLPushDispatchReason(reason))
}

// nixlPushDecodeKVParams returns the kv_transfer_params of a decode request
// sent together with its prefill request. Decode sets remote_block_ids itself
// and reads remote_num_tokens as optional, so neither is sent.
func nixlPushDecodeKVParams(identity nixlPushIdentity, requestID, transferID string) map[string]any {
	kv := identity.kvTransferParams()
	kv[reqcommon.FieldDoRemotePrefill] = true
	kv[reqcommon.FieldDoRemoteDecode] = false
	kv[reqcommon.FieldRemoteRequestID] = requestID
	kv[requestFieldTransferID] = transferID
	return kv
}

// runNIXLV2PushParallel is the NIXL push dispatch for a prefill endpoint with a
// cached identity. It sends the prefill request of the serial path and a decode
// request whose kv_transfer_params it builds from identity at once, through
// executeNIXLV2WriteParallel, so decode registers its KV blocks while prefill
// runs. Decode's response reaches the client only after a successful prefill
// response that carries identity. A successful prefill response with another
// identity cancels decode and sends it again the way the serial path does. It
// reports whether it answered the client. It does not when prefill answers a
// retryable status and --prefill-max-retries allows another attempt; the
// caller then retries on the serial path.
func (s *Server) runNIXLV2PushParallel(
	w http.ResponseWriter, r *http.Request,
	uuidStr, prefillPodHostPort string, source *kvSource,
	identity nixlPushIdentity, leg *httpNIXLSerialLeg,
) bool {
	// The serial path reports the tool-calling fields of a request it retries.
	retried := false
	defer func() {
		if !retried {
			leg.report(r.Context())
		}
	}()
	log.FromContext(r.Context()).V(logging.DEBUG).Info("running NIXL protocol V2 (NIXL push concurrent dispatch)",
		"url", prefillPodHostPort, "request_id", uuidStr)

	transferID := newTransferID()
	prefillKV := s.buildNIXLV2SerialPrefillKVParams(r.Context(), uuidStr, 0, source)
	prefillKV[requestFieldTransferID] = transferID
	parallelLeg, ok := s.newHTTPNIXLParallelLeg(w, r, leg.body, leg.apiType,
		prefillKV, nixlPushDecodeKVParams(identity, uuidStr, transferID), leg.toolFields)
	if !ok {
		return true
	}
	retried = !s.executeNIXLV2WriteParallel(w, r, uuidStr, prefillPodHostPort, 0, parallelLeg, &nixlPushParallel{
		s:                  s,
		r:                  r,
		uuidStr:            uuidStr,
		prefillPodHostPort: prefillPodHostPort,
		transferID:         transferID,
		identity:           identity,
		leg:                leg,
	})
	return !retried
}

// nixlPushParallel implements nixlParallelHooks for a NIXL push dispatch to a
// prefill endpoint with a cached identity.
type nixlPushParallel struct {
	s                  *Server
	r                  *http.Request
	uuidStr            string
	prefillPodHostPort string
	transferID         string
	// identity is the cached identity the decode request was built from.
	identity nixlPushIdentity
	// leg sends decode again on the serial path.
	leg *httpNIXLSerialLeg
	// resendWith is the parsed prefill response decode is sent again with.
	resendWith map[string]any
}

func (p *nixlPushParallel) waitTimeout() (time.Duration, string) {
	timeout := p.s.config.NIXLPushPrefillTimeout
	if timeout <= 0 {
		timeout = defaultNIXLPushPrefillTimeout
	}
	return timeout, nixlPushPrefillTimeoutMessage
}

// mustResendDecode refreshes the cached identity from the prefill response and
// reports whether prefill ran on another engine than the one decode was sent
// to. A response that does not parse leaves the cached identity.
func (p *nixlPushParallel) mustResendDecode(ctx context.Context, pw *bufferedResponseWriter) bool {
	var prefillerResponse map[string]any
	if err := json.Unmarshal(pw.bodyBytes(), &prefillerResponse); err != nil {
		log.FromContext(ctx).V(logging.DEBUG).Info("concurrent-dispatch: prefill response does not parse; keeping the cached NIXL push identity",
			"request_id", p.uuidStr)
		return false
	}
	// Decode registered with the cached engine. If another engine ran the
	// prefill, decode waits for KV that never comes, so it is sent again.
	if p.s.nixlPushIdentityMatches(ctx, p.prefillPodHostPort, p.identity, prefillerResponse) {
		return false
	}
	p.resendWith = prefillerResponse
	metrics.RecordNIXLPushIdentityMismatch()
	log.FromContext(ctx).Info("concurrent-dispatch: prefill response does not carry the NIXL push identity decode was given; sending decode again",
		"request_id", p.uuidStr, "target", p.prefillPodHostPort)
	return true
}

// resendDecode sends decode the kv_transfer_params of the prefill response the
// way the serial path does, with the transfer_id of the dispatch.
func (p *nixlPushParallel) resendDecode(w http.ResponseWriter, prefillStart time.Time, prefillDuration time.Duration) {
	pKVTransferParams := p.resendWith[reqcommon.FieldKVTransferParams]
	pKVParams, _ := pKVTransferParams.(map[string]any)
	pCachedTokens, pCreatedCacheTokens := prefillCounts(p.resendWith[reqcommon.FieldUsage], pKVParams)
	// The transfer key and DP ranks are MoRI-IO only, which push mode rejects.
	p.s.runNIXLV2SerialDecode(w, p.r, p.uuidStr, "", p.prefillPodHostPort, 0, 0, pKVTransferParams,
		pCachedTokens, pCreatedCacheTokens, p.transferID, prefillStart, prefillDuration, p.leg)
}

// retryPrefill reports whether --prefill-max-retries allows another attempt for
// a prefill that answered a retryable status. Such a status reports an
// overloaded or unreachable prefill endpoint, not a changed identity, so the
// cached identity stays.
func (p *nixlPushParallel) retryPrefill(pw *bufferedResponseWriter) bool {
	return pw != nil && p.leg.shouldRetryPrefill(pw) && p.s.config.PrefillMaxRetries > 0
}

// finish drops the cached identity after a failed dispatch and records on the
// request span whether decode was sent again. A stale identity can cause the
// failure, so the next request to this endpoint runs serially and learns the
// identity again. A client that went away says nothing about the identity.
func (p *nixlPushParallel) finish(ctx context.Context, failed bool) {
	if failed && ctx.Err() == nil && p.s.nixlPushIdentities.dropIfMatches(p.prefillPodHostPort, p.identity) {
		metrics.RecordNIXLPushIdentityDrop()
		log.FromContext(ctx).V(logging.TRACE).Info("dropped NIXL push identity",
			"target", p.prefillPodHostPort, "request_id", p.uuidStr)
	}
	trace.SpanFromContext(ctx).SetAttributes(semconv.LLMDPDProxyNIXLPushIdentityMismatch(p.resendWith != nil))
}
