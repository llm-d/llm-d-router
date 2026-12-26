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
	"net/http"
	"time"

	"go.opentelemetry.io/otel/trace"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/sidecar/metrics"
)

const nixlPushPrefillTimeoutMessage = "prefill did not respond within the NIXL push prefill timeout"

// Only an endpoint with one known engine supports parallel dispatch.
func (s *Server) nixlPushParallelIdentity(ctx context.Context, key string) (nixlPushIdentity, bool) {
	if !s.config.NIXLPushMode {
		return nixlPushIdentity{}, false
	}
	identity, ok, multipleEngines := s.nixlPushIdentities.get(key)
	if multipleEngines {
		recordNIXLPushDispatch(ctx, metrics.NIXLPushReasonMultipleEngines)
		return nixlPushIdentity{}, false
	}
	if !ok {
		recordNIXLPushDispatch(ctx, metrics.NIXLPushReasonCacheMiss)
		return nixlPushIdentity{}, false
	}
	recordNIXLPushDispatch(ctx, metrics.NIXLPushReasonCacheHit)
	return identity, true
}

// A retry records both dispatches. The span shows the last one.
func recordNIXLPushDispatch(ctx context.Context, reason string) {
	metrics.RecordNIXLPushDispatch(reason)
	trace.SpanFromContext(ctx).SetAttributes(semconv.LLMDPDProxyNIXLPushDispatchReason(reason))
}

// Decode sets remote_block_ids itself and does not need remote_num_tokens.
func nixlPushDecodeKVParams(identity nixlPushIdentity, requestID, transferID string) map[string]any {
	kv := identity.kvTransferParams()
	kv[reqcommon.FieldDoRemotePrefill] = true
	kv[reqcommon.FieldDoRemoteDecode] = false
	kv[reqcommon.FieldRemoteRequestID] = requestID
	kv[requestFieldTransferID] = transferID
	return kv
}

// Start decode while prefill runs so it can register its KV blocks.
// Return false if prefill needs a serial retry.
func (s *Server) runNIXLV2PushParallel(
	w http.ResponseWriter, r *http.Request,
	uuidStr, prefillPodHostPort, cacheKey string, source *kvSource,
	identity nixlPushIdentity, leg *httpNIXLSerialLeg,
) bool {
	log.FromContext(r.Context()).V(logging.DEBUG).Info("running NIXL protocol V2 (NIXL push concurrent dispatch)",
		"url", prefillPodHostPort, "request_id", uuidStr)

	transferID := newTransferID()
	// The transfer key and DP rank are MoRI-IO only.
	prefillKV := s.buildNIXLV2SerialPrefillKVParams(r.Context(), "", 0, source)
	prefillKV[requestFieldTransferID] = transferID
	parallelLeg, ok := s.newHTTPNIXLParallelLeg(w, r, leg.body, leg.apiType,
		prefillKV, nixlPushDecodeKVParams(identity, uuidStr, transferID), leg.toolFields)
	if !ok {
		return true
	}
	push := &nixlPushParallel{
		s:                  s,
		r:                  r,
		uuidStr:            uuidStr,
		prefillPodHostPort: prefillPodHostPort,
		cacheKey:           cacheKey,
		transferID:         transferID,
		identity:           identity,
		leg:                leg,
	}
	parallelLeg.pushPrefill = &push.prefill
	return s.executeNIXLV2WriteParallel(w, r, uuidStr, prefillPodHostPort, 0, parallelLeg, push)
}

type nixlPushParallel struct {
	s                  *Server
	r                  *http.Request
	uuidStr            string
	prefillPodHostPort string
	cacheKey           string
	transferID         string
	identity           nixlPushIdentity
	leg                *httpNIXLSerialLeg
	prefill            prefillResponse
}

func (p *nixlPushParallel) servePrefill(h http.Handler, pw *bufferedResponseWriter, preq *http.Request) (bool, error) {
	return p.s.servePrefillAttempt(h, pw, preq, func(*http.Request) {})
}

func (p *nixlPushParallel) waitTimeout() (time.Duration, string) {
	timeout := p.s.config.NIXLPushPrefillTimeout
	if timeout <= 0 {
		timeout = defaultNIXLPushPrefillTimeout
	}
	return timeout, nixlPushPrefillTimeoutMessage
}

// Decode waits for KV from the cached engine. If another engine ran prefill,
// cancel decode and send it again with the actual transfer parameters.
func (p *nixlPushParallel) mustResendDecode(ctx context.Context) bool {
	answered, ok := p.s.storeNIXLPushIdentity(ctx, p.cacheKey, p.prefill.KVTransferParams)
	if ok && answered == p.identity {
		return false
	}
	metrics.RecordNIXLPushIdentityMismatch()
	log.FromContext(ctx).Info("prefill identity changed or missing, resending decode",
		"request_id", p.uuidStr, "target", p.prefillPodHostPort)
	return true
}

func (p *nixlPushParallel) resendDecode(w http.ResponseWriter, prefillStart time.Time, prefillDuration time.Duration) {
	pCachedTokens, pCreatedCacheTokens := p.prefill.cacheCounts()
	// The transfer key and DP ranks are MoRI-IO only.
	p.s.runNIXLV2SerialDecode(w, p.r, p.uuidStr, "", p.prefillPodHostPort, 0, 0, p.prefill.KVTransferParams,
		pCachedTokens, pCreatedCacheTokens, p.transferID, prefillStart, prefillDuration, p.leg)
}

func (p *nixlPushParallel) retryPrefill(pw *bufferedResponseWriter) bool {
	return p.s.config.PrefillMaxRetries > 0 && p.leg.shouldRetryPrefill(pw)
}

// A disconnect or a 4xx gives no reason to drop the cached identity.
func (p *nixlPushParallel) finish(ctx context.Context, failed, resent bool) {
	if failed && ctx.Err() == nil && p.s.nixlPushIdentities.dropIfMatches(p.cacheKey, p.identity) {
		metrics.RecordNIXLPushIdentityDrop()
		log.FromContext(ctx).V(logging.TRACE).Info("dropped NIXL push identity",
			"target", p.prefillPodHostPort, "request_id", p.uuidStr)
	}
	trace.SpanFromContext(ctx).SetAttributes(semconv.LLMDPDProxyNIXLPushIdentityMismatch(resent))
}
