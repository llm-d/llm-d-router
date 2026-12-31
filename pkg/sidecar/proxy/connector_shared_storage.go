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
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"net/http"
	"strings"
	"time"

	"github.com/go-logr/logr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
)

const finishReasonCacheThreshold = "cache_threshold"

func (s *Server) handleSharedStorage(w http.ResponseWriter, r *http.Request, prefillPodHostPort string, apiType reqcommon.APIType) {
	logger := log.FromContext(r.Context())
	logger.V(logging.DEBUG).Info("running Shared Storage protocol", "url", prefillPodHostPort)

	original, body, ok := s.readJSONBody(r, w)
	if !ok {
		return
	}
	if deleteBeamSearchKVParams(body, apiType) {
		var err error
		if original, err = json.Marshal(body); err != nil {
			if err := errorJSONInvalid(w, r, err); err != nil {
				logger.Error(err, "failed to send error response to client")
			}
			return
		}
	}
	toolFields, _ := captureInferenceToolCallingRequest(r, apiType, original)
	defer toolFields.report(r.Context())

	// The decode-first attempt and the decode after prefill both wait for the
	// decoder's response headers under the same timeout.
	streaming, _ := body[reqcommon.FieldStream].(bool)
	decodeCtx := withDecodeHeaderTimeout(r.Context(), s.decodeHeaderTimeoutFor(r, streaming))

	// If "cache_hit_threshold" is present in the request, we try to decode first. The decode node must meet the cache hit threshold in order to execute.
	// If the decode node is below the threshold, it won't process the request and return a "cache_threshold" finish reason. In that case,
	// we fall back to P/D disaggregation: perform prefill and then decode.
	// For more information refer to the RFC https://github.com/vllm-project/vllm/issues/24256
	// After an encoder ran, skip decode-first: runPDPipeline sends cache_hit_threshold=0, which a decoder
	// never rejects, and prefill must run to consume the encoder cache.
	_, hasCacheHitThreshold := body[reqcommon.FieldCacheHitThreshold]
	if encodeRan, _ := r.Context().Value(encodeRanKey).(bool); hasCacheHitThreshold && !encodeRan {
		logger.V(logging.DEBUG).Info("cache_hit_threshold field found in the request, trying to decode first")
		decodeReq := cloneRequestWithBody(decodeCtx, r, original)
		attemptStart := time.Now()
		attemptWriter, attemptStatus := captureResponseStatus(w)
		attemptReturned := false
		defer recordDecodeAbort(r.Context(), &attemptReturned, attemptStart)
		_, _ = toolFields.compareValidatedDispatched(original)
		needsPrefill, err := s.tryDecode(attemptWriter, decodeReq, body)
		attemptReturned = true
		// An attempt that falls back to prefill is not sampled; the decode after
		// prefill is this request's decode stage.
		if !needsPrefill {
			observeStageDuration(r.Context(), routing.StageDecode, time.Since(attemptStart))
			if err != nil || attemptStatus.failed() {
				observeStageError(r.Context(), routing.StageDecode)
			}
		}
		if err != nil {
			return
		}
		if !needsPrefill {
			logger.V(logging.DEBUG).Info("decode succeeded without prefill")
			return
		}
		logger.V(logging.DEBUG).Info("decode failed due to failing to meet the cache hit threshold")
	}

	// we clone the completion request to avoid modifying the original request
	prefillRequest := maps.Clone(body)
	cachedTokens, createdCacheTokens, err := s.prefill(w, r, prefillPodHostPort, prefillRequest, apiType, toolFields)
	if err != nil {
		// prefill already logged a client disconnect; it is not a prefill failure.
		if r.Context().Err() == nil {
			logger.Error(err, "prefill failed")
		}
		return
	}

	logger.V(logging.DEBUG).Info("forwarding to decoder after prefill")
	body[reqcommon.FieldCacheHitThreshold] = 0
	// Only prefill reads the encoder cache; decode gets KV from prefill and a decoder without an ECConnector warns on the field.
	delete(body, reqcommon.FieldECTransferParams)
	decodeRequestBody, err := json.Marshal(body)
	if err != nil {
		if err := errorJSONInvalid(w, r, err); err != nil {
			logger.Error(err, "failed to send Invalid JSON error response to client")
		}
		return
	}

	decodeReq := cloneRequestWithBody(decodeCtx, r, decodeRequestBody)
	decodeStart := time.Now()
	decodeWriter, decodeStatus := captureResponseStatus(w)
	decodeReturned := false
	defer recordDecodeAbort(r.Context(), &decodeReturned, decodeStart)
	_, _ = toolFields.compareValidatedDispatched(decodeRequestBody)
	// Decode loads the prompt blocks prefill stored, so its own counts report
	// the loaded prompt as cached. The prefill counts are the ones that measured
	// the prompt cache, as on the P2P connector and the coordinator.
	rewriter, finalize := decodeResponseWriter(decodeWriter, cachedTokens, createdCacheTokens, streaming)
	s.decoderProxy.ServeHTTP(rewriter, decodeReq)
	// A failed flush is a failed write to the client, which the status writer
	// records, so the decode error is counted below.
	if err := finalize(); err != nil {
		logger.Error(err, "failed to flush cached token response writer")
	}
	decodeReturned = true
	observeStageDuration(r.Context(), routing.StageDecode, time.Since(decodeStart))
	if decodeStatus.failed() {
		observeStageError(r.Context(), routing.StageDecode)
	}
}

// tryDecode attempts to decode and returns whether prefill is needed.
func (s *Server) tryDecode(w http.ResponseWriter, r *http.Request, body map[string]any) (bool, error) {
	if isStreaming, _ := body[reqcommon.FieldStream].(bool); isStreaming {
		if flusher, ok := w.(flushableResponseWriter); ok {
			bw := newResponseWriterWithBuffer(flusher)
			return s.tryDecodeStreaming(bw, r)
		}
	}
	return s.tryDecodeBuffered(w, r)
}

// tryDecodeBuffered handles non-streaming decode attempts.
// It buffers the entire response before inspecting it.
func (s *Server) tryDecodeBuffered(w http.ResponseWriter, r *http.Request) (bool, error) {
	logger := log.FromContext(r.Context())
	dw := &bufferedResponseWriter{}
	s.decoderProxy.ServeHTTP(dw, r)

	if isHTTPError(dw.statusCode) {
		maps.Copy(w.Header(), dw.headers)
		w.WriteHeader(dw.statusCode)
		if dw.buffer.Len() > 0 {
			WriteAll(w, dw.buffer.Bytes())
		}

		err := errors.New("decode request failed")
		logger.Error(err, "unexpected status code", "code", dw.statusCode)

		return false, err
	}

	// Parse response to check finish_reason
	var response map[string]any
	if err := json.Unmarshal(dw.buffer.Bytes(), &response); err != nil {
		logger.Error(jsonErrorForLog(err), "failed to unmarshal decode response", logBodyBytesKey, dw.buffer.Len())

		if err := errorInternalServerError(w, r, err); err != nil {
			logger.Error(err, "failed to send error response to client")
		}
		return false, err
	}

	// Check for cache_threshold finish reason
	if s.hasCacheThresholdFinishReason(response) {
		return true, nil
	}

	// Decode succeeded, write response to client
	maps.Copy(w.Header(), dw.headers)
	WriteAll(w, dw.buffer.Bytes())

	return false, nil
}

// tryDecodeStreaming handles streaming decode attempts.
// It buffers the initial response to check for cache_threshold, then switches
// to direct streaming mode if decode succeeds.
func (s *Server) tryDecodeStreaming(w *responseWriterWithBuffer, r *http.Request) (bool, error) {
	logger := log.FromContext(r.Context())
	// Derive a child context so discarding this attempt (on cache_threshold or
	// a client flush failure) cancels the upstream decode without cancelling r.
	decodeCtx, cancelDecode := context.WithCancel(r.Context())
	defer cancelDecode()

	// Run ServeHTTP in a goroutine so we can inspect the initial choice to determine if we need to prefill.
	done := make(chan struct{})
	// Written by the decode goroutine, read after done is closed.
	var aborted bool
	go func() {
		defer close(done)
		// net/http only recovers http.ErrAbortHandler on the request goroutine.
		defer func() {
			if rec := recover(); rec != nil {
				if rec != http.ErrAbortHandler {
					panic(rec)
				}
				aborted = true
			}
		}()
		s.decoderProxy.ServeHTTP(w, r.WithContext(decodeCtx))
	}()

	// Wait for either:
	// - firstChunkReady(): the initial SSE events are available for inspection
	// - done: request completed (possibly with no body, e.g., error response)
	select {
	case <-w.firstChunkReady():
	case <-done:
		logger.V(logging.DEBUG).Info("decode attempt completed during inspection")
	}

	statusCode := w.getStatusCode()
	if isHTTPError(statusCode) {
		// A status of 0 means the decoder never called WriteHeader or Write.
		// Flushing that would commit an empty 200. Leave it unwritten so the
		// abort below drops the connection instead.
		var flushErr error
		if statusCode != 0 {
			flushErr = w.flushBufferAndGoDirect()
			if flushErr != nil {
				logger.Error(flushErr, "failed to flush buffer to client")
				cancelDecode()
			}
		}
		// The decode goroutine may still be writing. Wait for it, then replay
		// the abort here. net/http only recovers http.ErrAbortHandler on the
		// request goroutine.
		<-done
		if flushErr != nil {
			return false, flushErr
		}
		if aborted {
			panic(http.ErrAbortHandler)
		}
		return false, fmt.Errorf("decode request failed with status code: %d", statusCode)
	}

	// Check buffered SSE content for cache_threshold finish reason.
	if s.checkBufferedResponseForCacheThreshold(logger, w.buffered()) {
		logger.V(logging.DEBUG).Info("finish reason cache_threshold detected, needs prefill")
		cancelDecode()
		<-done
		return true, nil
	}

	// No cache_threshold finish reason found, flush buffer and switch to direct mode
	// to let the rest of the response stream through.
	logger.V(logging.DEBUG).Info("first response for request shows success without cache_threshold finish reason")
	if err := w.flushBufferAndGoDirect(); err != nil {
		logger.Error(err, "failed to flush buffer to client and switch to direct mode")
		cancelDecode()
		<-done
		return false, err
	}
	<-done
	if aborted {
		// Replay the abort on the request goroutine, where net/http recovers it
		// and drops the connection.
		panic(http.ErrAbortHandler)
	}
	return false, nil
}

// hasCacheThresholdFinishReason checks if a parsed response contains cache_threshold finish reason.
func (s *Server) hasCacheThresholdFinishReason(response map[string]any) bool {
	if stop, ok := response["stop_reason"].(string); ok && stop == finishReasonCacheThreshold {
		return true
	}
	if delta, ok := response["delta"].(map[string]any); ok {
		if stop, ok := delta["stop_reason"].(string); ok && stop == finishReasonCacheThreshold {
			return true
		}
	}

	choices, ok := response[reqcommon.FieldChoices].([]any)
	if !ok || len(choices) == 0 {
		return false
	}

	for _, raw := range choices {
		choice, ok := raw.(map[string]any)
		if !ok {
			continue
		}
		finishReason, ok := choice[reqcommon.FieldFinishReason].(string)
		if ok && finishReason == finishReasonCacheThreshold {
			return true
		}
	}
	return false
}

// checkBufferedResponseForCacheThreshold checks the buffered SSE response for cache_threshold finish reason.
// This is only called for streaming responses, so data is always in SSE format.
func (s *Server) checkBufferedResponseForCacheThreshold(logger logr.Logger, data string) bool {
	var event []byte
	checkEvent := func() bool {
		if len(bytes.TrimSpace(event)) == 0 || reqcommon.SSEIsDone(event) {
			return false
		}
		var response map[string]any
		if err := json.Unmarshal(event, &response); err != nil {
			logger.V(logging.DEBUG).Info("skipping malformed SSE event", logBodyBytesKey, len(event))
			return false
		}
		return s.hasCacheThresholdFinishReason(response)
	}

	// A blank line dispatches one event. Its data fields form a single payload.
	for line := range strings.SplitSeq(data, "\n") {
		line = strings.TrimSuffix(line, "\r")
		if line == "" {
			if checkEvent() {
				return true
			}
			event = event[:0]
		} else if payload, ok := reqcommon.SSEDataPayload([]byte(line)); ok {
			event = append(event, payload...)
			event = append(event, '\n')
		}
	}
	return checkEvent()
}

// prefill routes a request to a prefill node. On success it returns the
// prefill pod's cache counts (see prefillCacheCounts).
func (s *Server) prefill(w http.ResponseWriter, r *http.Request, prefillPodHostPort string, body map[string]any, apiType reqcommon.APIType, toolFields *toolCallingRequest) (cachedTokens, createdCacheTokens *int, err error) {
	logger := log.FromContext(r.Context())
	// Prepare prefill request
	reqcommon.CapSingleToken(body, apiType)
	body[reqcommon.FieldCacheHitThreshold] = 0

	pbody, err := json.Marshal(body)
	if err != nil {
		if err := errorJSONInvalid(w, r, err); err != nil {
			logger.Error(err, "failed to send Invalid JSON error response to client")
		}
		return nil, nil, err
	}
	preq := cloneRequestWithBody(r.Context(), r, pbody)
	setPrefillDPRank(preq)

	prefillHandler, err := s.prefillerProxyHandler(prefillPodHostPort)
	if err != nil {
		logger.Error(err, "failed to create prefill handler")
		if err := errorBadGateway(w, r); err != nil {
			logger.Error(err, "failed to send Bad Gateway error response to client")
		}
		return nil, nil, err
	}

	// send prefill request
	logger.V(logging.DEBUG).Info("sending prefill request", "to", prefillPodHostPort)
	pw := &bufferedResponseWriter{}
	prefillStart := time.Now()
	_, _ = toolFields.compareValidatedDispatched(pbody)
	prefillErr := servePrefill(prefillHandler, pw, preq)
	observeStageDuration(r.Context(), routing.StagePrefill, time.Since(prefillStart))

	// A client that disconnects during prefill fails it without a prefill
	// failure: the prefill proxy answers 502 itself before the response headers
	// and aborts the body copy after them.
	if ctxErr := preq.Context().Err(); ctxErr != nil && (prefillErr != nil || isHTTPError(pw.statusCode)) {
		logger.V(logging.DEFAULT).Info("client disconnected during prefill")
		if prefillErr != nil {
			return nil, nil, prefillErr
		}
		return nil, nil, ctxErr
	}
	if prefillErr != nil {
		observeStageError(r.Context(), routing.StagePrefill)
		logger.Error(prefillErr, "prefill request failed", "status", pw.statusCode)
		if err := errorBadGateway(w, r); err != nil {
			logger.Error(err, "failed to send Bad Gateway error response to client")
		}
		return nil, nil, prefillErr
	}

	if isHTTPError(pw.statusCode) {
		observeStageError(r.Context(), routing.StagePrefill)
		logger.Error(nil, "prefill request failed", "code", pw.statusCode)
		maps.Copy(w.Header(), pw.headers)
		w.WriteHeader(pw.statusCode)
		if pw.buffer.Len() > 0 {
			WriteAll(w, pw.buffer.Bytes())
		}
		return nil, nil, fmt.Errorf("prefill request failed with status code: %d", pw.statusCode)
	}

	logger.V(logging.DEBUG).Info("prefill completed successfully")
	cachedTokens, createdCacheTokens = prefillCacheCounts(logger, pw.bodyBytes())
	return cachedTokens, createdCacheTokens, nil
}
