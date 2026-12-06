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

package proxy

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strconv"
	"sync/atomic"
	"time"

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
)

const (
	requestFieldTransferID = "transfer_id"
)

// setPrefillDPRank sets the prefill request's data-parallel rank to the one the
// EPP picked on the prefill worker, removes it when only the decode worker is a
// rank endpoint, or leaves it unchanged when neither pool uses rank endpoints.
func setPrefillDPRank(preq *http.Request) {
	rank, ok := preq.Context().Value(prefillDPRankKey).(string)
	if !ok {
		return
	}
	if rank == "" {
		preq.Header.Del(routing.DataParallelRankHeader)
		return
	}
	preq.Header.Set(routing.DataParallelRankHeader, rank)
}

// prefillDPRank returns the data-parallel rank setPrefillDPRank leaves on the
// prefill request built from r, or 0 when that request carries no valid rank.
func prefillDPRank(r *http.Request) int {
	rank := r.Header.Get(routing.DataParallelRankHeader)
	if v, ok := r.Context().Value(prefillDPRankKey).(string); ok {
		rank = v
	}
	n, err := strconv.Atoi(rank)
	if err != nil || n < 0 {
		return 0
	}
	return n
}

// concurrentPrefillGrace limits how long prefill may continue after a
// successful decode returns. A variable so tests can shorten it.
var concurrentPrefillGrace = 30 * time.Second

// prefillCachedTokenCount holds the prompt-cache hit count a prefill response
// reported. The decode response may be written before prefill completes, so
// readers get false until it is known.
type prefillCachedTokenCount struct {
	// value is the count plus one, so the zero value means unknown and a
	// measured zero stays distinguishable.
	value atomic.Int64
}

func (p *prefillCachedTokenCount) set(count int) { p.value.Store(int64(count) + 1) }

func (p *prefillCachedTokenCount) get() (int, bool) {
	v := p.value.Load()
	return int(v - 1), v != 0
}

// record stores the cached-token count of a completed prefill response, if it
// carries one.
func (p *prefillCachedTokenCount) record(resp *bufferedResponseWriter) {
	if count, ok := prefillCachedTokens(resp); ok {
		p.set(count)
	}
}

// prefillCachedTokens returns the cached-token count of a completed prefill
// response, and false when it carries none.
func prefillCachedTokens(resp *bufferedResponseWriter) (int, bool) {
	if isHTTPError(resp.statusCode) {
		return 0, false
	}
	var body struct {
		Usage any `json:"usage"`
	}
	if err := json.Unmarshal(resp.bodyBytes(), &body); err != nil {
		return 0, false
	}
	return usage.CachedTokens(body.Usage)
}

// runConcurrentPD fires the prefill and decode requests of a concurrent-dispatch
// P/D protocol (Mooncake, SGLang) in parallel: prefill runs in a goroutine
// and its response is discarded (only status and duration are recorded on
// its span), while decode runs on the calling goroutine and streams its
// response to w. connector is recorded on both spans to identify the
// protocol.
func (s *Server) runConcurrentPD(
	w http.ResponseWriter,
	r *http.Request,
	prefillBody, decodeBody []byte,
	prefillHost, connector string,
	streaming bool,
	prepareRequests func(prefillReq, decodeReq *http.Request),
	toolFields *toolCallingRequest,
) {
	s.runConcurrentPDWithUsage(w, r, prefillBody, decodeBody, prefillHost, connector, streaming, prepareRequests, toolFields, false)
}

// runConcurrentPDWithUsage is runConcurrentPD with an option to report the
// prefill worker's cached-token count in the decode response. Decode counts the
// KV blocks it received from prefill as its own cache hits, so without the
// rewrite the client sees almost the whole prompt as cached. A streamed response
// is held until prefill completes, so the count is applied whenever prefill
// reported one. A non-streamed response is applied only when prefill has
// completed by the time decode's response is finished.
func (s *Server) runConcurrentPDWithUsage(
	w http.ResponseWriter,
	r *http.Request,
	prefillBody, decodeBody []byte,
	prefillHost, connector string,
	streaming bool,
	// prepareRequests lets a connector mutate the cloned requests before dispatch,
	// e.g. Mooncake sets a DP-rank header so prefill lands on the same rank decode reads from.
	prepareRequests func(prefillReq, decodeReq *http.Request),
	toolFields *toolCallingRequest,
	rewriteCachedTokens bool,
) {
	defer toolFields.report(r.Context())
	// Hold streaming decode output until prefill's outcome is known.
	// The writer's commit/abort methods serialize concurrent decode writes.
	var deferred *deferredCommitWriter
	var prefillResult chan *bufferedResponseWriter
	clientWriter := w
	if streaming {
		deferred = newDeferredCommitWriter()
		defer deferred.abort()
		prefillResult = make(chan *bufferedResponseWriter, 1)
		clientWriter = deferred
	}
	tracer := tracing.Tracer(tracerScope)
	ctx, cancelDecode := context.WithCancelCause(r.Context())
	defer cancelDecode(nil)

	// WithoutCancel for prefill so it isn't aborted when the decode response finishes first.
	prefillCtx, cancelPrefill := context.WithCancel(context.WithoutCancel(ctx))
	// Client disconnect aborts prefill too. Stop on return: net/http also cancels
	// r.Context() once the handler finishes, which must not abort prefill.
	defer context.AfterFunc(r.Context(), cancelPrefill)()
	prefillReq := cloneRequestWithBody(prefillCtx, r, prefillBody)
	setPrefillDPRank(prefillReq)
	decodeReq := cloneRequestWithBody(ctx, r, decodeBody)
	if prepareRequests != nil {
		prepareRequests(prefillReq, decodeReq)
	}

	// Prefill runs in a goroutine: response is discarded (status/duration only).
	// Decode runs on the calling goroutine: writes the actual response back via w.
	// Both spans start from the request context so they come out as siblings, and
	// each outbound request carries its own stage span.
	_, prefillSpan := tracer.Start(ctx, "prefill",
		trace.WithSpanKind(trace.SpanKindInternal),
	)
	prefillReq = prefillReq.WithContext(trace.ContextWithSpan(prefillReq.Context(), prefillSpan))
	prefillSpan.SetAttributes(
		semconv.LLMDPDProxyPrefillTarget(prefillHost),
		semconv.LLMDPDProxyConnector(connector),
		semconv.LLMDPDProxyPrefillAsync(true),
	)
	// Lets a consumer of the span (for example the scheduler, which cannot see the prefill response) tie it to the
	// request it routed. The nixlv2 connector sets the same attribute on its own prefill span.
	if requestID := r.Header.Get(reqcommon.RequestIDHeaderKey); requestID != "" {
		prefillSpan.SetAttributes(semconv.LLMDPDProxyRequestID(requestID))
	}
	prefillStart := time.Now()
	var prefillCached prefillCachedTokenCount
	// streamUsageFinish flushes the usage writer the prefill goroutine commits a
	// streamed response through; unset when there is none.
	var streamUsageFinish atomic.Pointer[func() error]
	defer func() {
		if finish := streamUsageFinish.Load(); finish != nil {
			_ = (*finish)()
		}
	}()

	prefillHandler, err := s.prefillerProxyHandler(prefillHost)
	if err != nil {
		prefillSpan.SetStatus(codes.Error, "failed to create prefill handler")
		prefillSpan.End()
		log.FromContext(r.Context()).Error(err, "failed to create prefill handler")
		cancelPrefill()
		if err := errorBadGateway(w, r); err != nil {
			log.FromContext(r.Context()).Error(err, "failed to send error response to client")
		}
		return
	}

	// Aggregate before starting the worker so reporting does not wait for prefill.
	toolFields.compareDispatchedForSpan(prefillBody, prefillSpan)
	prefillDone := make(chan struct{})
	go func() {
		defer close(prefillDone)
		defer cancelPrefill()
		defer prefillSpan.End()
		if streaming {
			defer close(prefillResult)
		}
		failPrefill := func(relay *bufferedResponseWriter) {
			if streaming {
				if !deferred.abort() {
					return
				}
				if relay == nil || relay.statusCode == 0 {
					relay = &bufferedResponseWriter{}
					_ = errorBadGateway(relay, prefillReq)
				}
			}
			observeStageError(r.Context(), routing.StagePrefill)
			prefillSpan.SetStatus(codes.Error, "prefill request failed")
			cancelDecode(&prefillFailedError{response: relay})
			if streaming {
				prefillResult <- relay
			}
		}
		defer func() {
			if rec := recover(); rec != nil {
				if rec != http.ErrAbortHandler {
					log.FromContext(prefillCtx).Error(fmt.Errorf("prefill handler panicked (%T)", rec), "panic in prefill request")
				}
				if streaming && prefillCtx.Err() == nil {
					failPrefill(nil)
				}
			}
		}()
		pw := &bufferedResponseWriter{}
		// A prefill timeout also fails decode, which otherwise waits for this
		// prefill's KV until the engine's own KV-wait timeout.
		prefillTimedOut, prefillErr := s.servePrefillAttempt(prefillHandler, pw, prefillReq, func(*http.Request) {})
		prefillDuration := time.Since(prefillStart)
		prefillSpan.SetAttributes(
			semconv.LLMDPDProxyPrefillStatusCode(pw.statusCode),
			semconv.LLMDPDProxyPrefillDurationMs(float64(prefillDuration.Milliseconds())),
		)
		// Record prefill before committing headers so the stage marker sees it.
		observeStageDuration(r.Context(), routing.StagePrefill, prefillDuration)
		if prefillCtx.Err() == nil {
			if prefillTimedOut {
				log.FromContext(prefillCtx).Error(context.DeadlineExceeded, "concurrent-dispatch prefill request timed out",
					"connector", connector, "timeout", s.config.PrefillTimeout.String())
				relay := &bufferedResponseWriter{}
				_ = s.sendPrefillTimeout(relay, prefillReq)
				failPrefill(relay)
			} else if failed, relay := s.concurrentPrefillFailed(prefillReq, pw, prefillErr); failed {
				failPrefill(relay)
			} else if streaming {
				if prefillErr != nil {
					failPrefill(nil)
				} else {
					// Prefill is done, so the count is known: decode's held output
					// reaches the client through a writer that applies it.
					dst := w
					if count, ok := prefillCachedTokens(pw); rewriteCachedTokens && ok {
						var finish func() error
						dst, finish = usage.NewCachedTokensResponseWriter(w, count, true)
						streamUsageFinish.Store(&finish)
					}
					if deferred.commit(dst) {
						prefillResult <- nil
					}
				}
			}
		}
		if rewriteCachedTokens && !streaming {
			prefillCached.record(pw)
		}
		log.FromContext(prefillCtx).V(logging.DEBUG).Info("concurrent-dispatch prefill request completed", "connector", connector, "status", pw.statusCode)
	}()

	// Decode Stage
	dCtx, decodeSpan := tracer.Start(ctx, "decode",
		trace.WithSpanKind(trace.SpanKindInternal),
	)
	defer decodeSpan.End()

	decodeSpan.SetAttributes(
		semconv.LLMDPDProxyConnector(connector),
		semconv.LLMDPDProxyDecodeConcurrentWithPrefill(true),
	)
	decodeStart := time.Now()

	decodeReq = decodeReq.WithContext(dCtx)
	decodeWriter, decodeStatus := captureResponseStatus(clientWriter)
	if rewriteCachedTokens && !streaming {
		var finishUsage func() error
		decodeWriter, finishUsage = usage.NewResponseWriter(decodeWriter, usage.Options{CachedTokensFn: prefillCached.get}, false)
		defer func() { _ = finishUsage() }()
	}
	decodeFailed := func() bool {
		return decodeStatus.failed() ||
			(deferred != nil && deferred.responseStarted() && deferred.failed()) ||
			grpcframe.HasErrorStatus(decodeWriter.Header())
	}
	decodeReturned := false
	defer recordDecodeAbort(r.Context(), &decodeReturned, decodeStart)
	defer func() {
		if prefillCtx.Err() != nil || !decodeReturned || decodeFailed() {
			// The request is over once decode has failed; a prefill still running
			// would compute KV nobody consumes. Wait for prefill to stop, so the
			// request's summary line includes the prefill stage.
			cancelPrefill()
			<-prefillDone
			return
		}
		// Without Config.PrefillTimeout, prefill has no deadline of its own; one
		// that never responds would hold the goroutine and connection indefinitely.
		// Not awaited: the client's response must not wait on the prefill response.
		graceTimer := time.AfterFunc(concurrentPrefillGrace, func() {
			log.FromContext(prefillCtx).Error(nil, "concurrent-dispatch prefill did not complete within the grace period after decode; cancelled",
				"connector", connector)
			cancelPrefill()
		})
		context.AfterFunc(prefillCtx, func() { graceTimer.Stop() })
	}()
	toolFields.compareDispatchedForSpan(decodeBody, decodeSpan)
	if deferred != nil {
		// ReverseProxy may panic with ErrAbortHandler if prefill cancels
		// after decode emitted buffered 200 headers. The prefill response
		// is still relayable because those headers have not reached the client.
		func() {
			defer func() {
				if rec := recover(); rec != nil {
					var prefillFailure *prefillFailedError
					if rec != http.ErrAbortHandler || !errors.As(context.Cause(ctx), &prefillFailure) {
						panic(rec)
					}
				}
			}()
			s.decoderProxy.ServeHTTP(decodeWriter, decodeReq)
		}()
	} else {
		s.decoderProxy.ServeHTTP(decodeWriter, decodeReq)
	}
	decodeReturned = true
	if streaming {
		// Decode errors can end the request without waiting for prefill.
		if decodeStatus.statusCode >= http.StatusBadRequest && deferred.commit(w) {
			cancelPrefill()
		} else if !deferred.responseStarted() {
			relayPrefillResult := func(pw *bufferedResponseWriter, ok bool) {
				if r.Context().Err() != nil || deferred.responseStarted() {
					return
				}
				if !ok {
					deferred.abort()
					observeStageError(r.Context(), routing.StagePrefill)
					_ = errorBadGateway(w, r)
					return
				}
				if pw == nil {
					return
				}
				for key, values := range pw.headers {
					w.Header()[key] = append([]string(nil), values...)
				}
				w.WriteHeader(pw.statusCode)
				_, _ = w.Write(pw.bodyBytes())
			}
			timer := time.NewTimer(concurrentPrefillGrace)
			defer timer.Stop()
			select {
			case pw, ok := <-prefillResult:
				relayPrefillResult(pw, ok)
			case <-r.Context().Done():
				deferred.abort()
				cancelPrefill()
			case <-timer.C:
				if deferred.abort() {
					cancelPrefill()
					if r.Context().Err() == nil {
						observeStageError(r.Context(), routing.StagePrefill)
						_ = sendError(w, r, http.StatusGatewayTimeout, "prefill did not complete before stream commit deadline")
					}
				} else if !deferred.responseStarted() {
					// Prefill already claimed the failure and will publish its response.
					pw, ok := <-prefillResult
					relayPrefillResult(pw, ok)
				}
			}
		}
	}

	decodeDuration := time.Since(decodeStart)
	observeStageDuration(r.Context(), routing.StageDecode, decodeDuration)
	if decodeFailed() {
		observeStageError(r.Context(), routing.StageDecode)
		decodeSpan.SetStatus(codes.Error, "decode request failed")
	}
	decodeSpan.SetAttributes(
		semconv.LLMDPDProxyDecodeDurationMs(float64(decodeDuration.Milliseconds())),
		semconv.LLMDPDProxyDecodeTarget(s.config.DecoderURL.Host),
	)

	// End-to-end P/D timing. True TTFT captures time from gateway request start
	// to decode start; prefill duration is tracked in the async prefill span.
	// Set on the decode span explicitly, since ctx is the forward_request context.
	if decodeSpan.SpanContext().IsValid() {
		var totalDuration time.Duration
		var trueTTFT time.Duration
		if requestStartValue := ctx.Value(requestStartTimeKey); requestStartValue != nil {
			if requestStart, ok := requestStartValue.(time.Time); ok {
				totalDuration = time.Since(requestStart)
				trueTTFT = decodeStart.Sub(requestStart)
			}
		}

		decodeSpan.SetAttributes(
			semconv.LLMDPDProxyTotalDurationMs(float64(totalDuration.Milliseconds())),
			semconv.LLMDPDProxyTrueTTFTMs(float64(trueTTFT.Milliseconds())),
			semconv.LLMDPDProxyDecodeDurationMsSummary(float64(decodeDuration.Milliseconds())),
			semconv.LLMDPDProxyConcurrentPD(true),
		)
	}
}

// prefillFailedError is the cause a concurrent decode request is cancelled
// with when prefill fails. The decoder proxy returns its response to the client.
type prefillFailedError struct {
	response *bufferedResponseWriter
}

func (s *Server) concurrentPrefillFailed(prefillReq *http.Request, pw *bufferedResponseWriter, prefillErr error) (bool, *bufferedResponseWriter) {
	if isHTTPError(pw.statusCode) || grpcframe.HasErrorStatus(pw.headers) {
		return true, pw
	}
	if !isVLLMGRPCRequest(prefillReq) {
		return false, nil
	}
	if _, err := extractVLLMPrefillFinishInfo(pw, prefillErr); err != nil {
		log.FromContext(prefillReq.Context()).Error(err, "concurrent-dispatch gRPC prefill stream incomplete")
		synth := &bufferedResponseWriter{}
		_ = errorBadGateway(synth, prefillReq)
		return true, synth
	}
	return false, nil
}

// recordSequentialPDTimingAttrs records end-to-end sequential P/D timing
// attributes on decodeSpan. True TTFT measures gateway request start to decode
// start, including scheduling, prefill, and coordination overhead.
func recordSequentialPDTimingAttrs(
	ctx context.Context,
	decodeSpan trace.Span,
	prefillStart time.Time,
	prefillDuration time.Duration,
	decodeStart time.Time,
	decodeDuration time.Duration,
) {
	if !decodeSpan.SpanContext().IsValid() {
		return
	}
	var totalDuration, trueTTFT time.Duration
	if requestStartValue := ctx.Value(requestStartTimeKey); requestStartValue != nil {
		if requestStart, ok := requestStartValue.(time.Time); ok {
			totalDuration = time.Since(requestStart)
			trueTTFT = decodeStart.Sub(requestStart)
		}
	}
	coordinatorOverhead := decodeStart.Sub(prefillStart.Add(prefillDuration))
	decodeSpan.SetAttributes(
		semconv.LLMDPDProxyTotalDurationMs(float64(totalDuration.Milliseconds())),
		semconv.LLMDPDProxyTrueTTFTMs(float64(trueTTFT.Milliseconds())),
		semconv.LLMDPDProxyPrefillDurationMsSummary(float64(prefillDuration.Milliseconds())),
		semconv.LLMDPDProxyDecodeDurationMsSummary(float64(decodeDuration.Milliseconds())),
		semconv.LLMDPDProxyCoordinatorOverheadMs(float64(coordinatorOverhead.Milliseconds())),
		semconv.LLMDPDProxyConcurrentPD(false),
	)
}

func (e *prefillFailedError) Error() string {
	if grpcframe.HasErrorStatus(e.response.headers) {
		code, _ := grpcframe.Status(e.response.headers)
		return fmt.Sprintf("prefill returned %d (grpc-status %s)", e.response.statusCode, code)
	}
	return fmt.Sprintf("prefill returned %d", e.response.statusCode)
}

// recordDecodeAbort records decode duration and a decode error when decode
// dispatch did not return normally. The reverse proxy panics with
// http.ErrAbortHandler when a stream breaks after headers were sent (client
// disconnect, load balancer timeout), which skips the metrics recorded after
// dispatch. Deferred without recover, so the panic still propagates.
func recordDecodeAbort(ctx context.Context, returned *bool, start time.Time) {
	if !*returned {
		observeStageDuration(ctx, routing.StageDecode, time.Since(start))
		observeStageError(ctx, routing.StageDecode)
	}
}
