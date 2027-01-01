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

package selfcalibratinglatency

import (
	"context"
	"strconv"
	"strings"
	"time"

	k8stypes "k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrlatency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/latency"
	attrloadsnapshot "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/loadsnapshot"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

// maxBacklogDecaySeconds caps scrape-age backlog decay so an overloaded
// endpoint experiencing multi-second scrape failures cannot decay its queue
// to zero and attract a thundering herd.
const maxBacklogDecaySeconds = 2.0

type endpointQueueEstimate struct {
	endpointID      k8stypes.NamespacedName
	unqueued        bool
	promptTokens    int
	cachedTokens    int
	queueComputeMs  float64
	predictedTTFTMs float64
}

type produceEstimates []endpointQueueEstimate

func (e produceEstimates) Clone() fwkplugin.StateData {
	if e == nil {
		return nil
	}
	cp := make(produceEstimates, len(e))
	copy(cp, e)
	return cp
}

type dispatchInfo struct {
	endpointID      k8stypes.NamespacedName
	dispatchedAt    time.Time
	unqueued        bool
	promptTokens    int
	cachedTokens    int
	queueComputeMs  float64
	predictedTTFTMs float64
}

func (d *dispatchInfo) Clone() fwkplugin.StateData {
	if d == nil {
		return nil
	}
	cp := *d
	return &cp
}

// Produce computes analytical TTFT predictions for all scraped prefill-capable
// candidate endpoints and writes LatencyPredictionInfo attributes.
func (p *Producer) Produce(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) error {
	if request == nil || len(endpoints) == 0 {
		return nil
	}
	if err := ctx.Err(); err != nil {
		return err
	}

	now := p.nowFn()
	promptTokens := promptTokenCount(request)
	ttftSLOMs, hasSLO := p.resolveSLOTTFTMs(request)
	var elapsedMs float64
	if !request.ReceivedTimestamp.IsZero() {
		if d := now.Sub(request.ReceivedTimestamp); d > 0 {
			elapsedMs = float64(d) / float64(time.Millisecond)
		}
	}

	epMapPtr := p.liveEndpointsSnap.Load()
	var epMap map[k8stypes.NamespacedName]*endpointCalibrator
	if epMapPtr != nil {
		epMap = *epMapPtr
	}
	fleet := p.fleetSnap.Load()
	fleetCMax := p.cfg.initialThroughputTokPerSec
	var fleetRReq float64
	fleetTPrep := p.cfg.initialFixedOverheadMs
	var linearOverhead linearOverheadModel
	if fleet != nil {
		fleetCMax = fleet.p85ThroughputTokPerSec
		fleetRReq = fleet.p85RequestRatePerSec
		fleetTPrep = fleet.medianFixedOverheadMs
		linearOverhead = fleet.linearOverhead
	}

	slot := fwkdl.NewSlot[*attrlatency.LatencyPredictionInfo](p.latencyPredictionInfoDataKey)
	var estimates produceEstimates
	if request.RequestID != "" {
		estimates = make(produceEstimates, 0, len(endpoints))
	}
	debugLogger := log.FromContext(ctx).V(logutil.DEBUG)
	debugEnabled := debugLogger.Enabled()
	decayCapSec := min(2.0*p.cfg.calibrationInterval.Seconds(), maxBacklogDecaySeconds)

	for _, ep := range endpoints {
		if ep == nil || ep.GetMetadata() == nil {
			continue
		}
		if !p.isPrefillCapable(ep.GetMetadata()) {
			continue
		}
		snap, _ := attrloadsnapshot.Peek(ep, p.loadSnapshotDataKey)
		tel := readEndpointTelemetry(ep.GetMetrics(), snap, now, p.cfg)
		if !tel.valid {
			continue
		}

		epID := ep.GetMetadata().ID
		cMax := fleetCMax
		rReq := fleetRReq
		tPrepMs := fleetTPrep
		avgUncachedPerReq := defaultAvgUncachedTokensPerReq

		if ec, ok := epMap[epID]; ok {
			// Cold endpoints without own T_prep observations inherit fleetTPrep.
			tPrepMs = ec.loadTPrepMs(fleetTPrep)
			if snap := ec.published.Load(); snap != nil {
				cMax = snap.cMaxTokPerSec
				rReq = snap.rReqPerSec
				avgUncachedPerReq = snap.avgUncachedPerReq
			}
		}

		cachedTokens := readCachedPromptTokens(ep, p.prefixMatchDataKey, promptTokens)
		reqUncached := max(0.0, float64(promptTokens-cachedTokens))

		cEff := max(p.cfg.minThroughputTokPerSec, cMax*p.cfg.throughputSafetyFactor)
		blocked := p.isEndpointBlocked(tel)
		var decayAgeSec float64
		if !blocked {
			decayAgeSec = clampFloat(now.Sub(tel.observedAt).Seconds(), 0, decayCapSec)
		}
		backlogTokens := p.estimateBacklogTokens(ep, tel, avgUncachedPerReq, cEff, decayAgeSec)

		// Additive stage decomposition:
		// TTFT = base_overhead + length_overhead + queue_wait + self_compute.
		// Dual-bottleneck pure-FIFO queue wait captures both token-compute
		// saturation and request-rate saturation. Additional physical stages
		// (for example external cache prefetch, multimodal encoding, P->D KV
		// transfer, or decode first-step time) can be added as orthogonal terms
		// and subtracted from T_prep residuals when engine counters are available.
		tokenQueueSec := backlogTokens / cEff
		var reqRateQueueSec float64
		if rReq > 0 && tel.waitingReqs > 0 {
			rReqEff := max(p.cfg.minRequestRatePerSec, rReq*p.cfg.throughputSafetyFactor)
			remainingWaitingReqs := max(0.0, float64(tel.waitingReqs)-decayAgeSec*rReqEff)
			reqRateQueueSec = remainingWaitingReqs / rReqEff
		}
		queueWaitSec := max(tokenQueueSec, reqRateQueueSec)
		selfComputeSec := reqUncached / cEff
		queueComputeMs := (queueWaitSec + selfComputeSec) * 1000.0
		baseOverheadMs := tPrepMs
		var lengthOverheadMs float64
		if linearOverhead.active {
			baseOverheadMs = linearOverhead.baseMs
			lengthOverheadMs = linearOverhead.lengthTermMs(promptTokens, cachedTokens)
		}
		predictedTTFTMs := baseOverheadMs + lengthOverheadMs + queueComputeMs

		var ttftHeadroom float64
		var ttftValid bool
		var outcome predictionOutcome
		if hasSLO {
			ttftHeadroom = ttftSLOMs - elapsedMs - predictedTTFTMs
			ttftValid = ttftHeadroom >= 0
			if ttftValid {
				outcome = outcomeWithinSLO
			} else {
				outcome = outcomeExceedsSLO
			}
		} else {
			ttftHeadroom = -predictedTTFTMs
			ttftValid = false
			outcome = outcomeNoSLO
		}

		dispatched := max(0, tel.runningReqs) + max(0, tel.waitingReqs)
		if tel.hasBootstrapQueue && tel.bootstrapQueueReqs > 0 {
			dispatched += tel.bootstrapQueueReqs
		}
		if p.cfg.inFlightBlindWindowWeight > 0 {
			if inFlight, ok := readInFlightLoad(ep, p.inFlightLoadDataKey); ok && int(inFlight.Requests) > dispatched {
				dispatched = int(inFlight.Requests)
			}
		}

		// Check cancellation before mutating attributes.
		if err := ctx.Err(); err != nil {
			return err
		}

		// TPOT is marked neutral (valid=true, headroom=0, tpot=0) because this
		// producer models prefill TTFT only; slo-headroom-tier-filter evaluates
		// TTFTHeadroom() >= 0 && TPOTHeadroom() >= 0.
		info := attrlatency.NewLatencyPredictionInfo(
			ttftValid,
			true,
			ttftHeadroom,
			0,
			predictedTTFTMs,
			0,
			dispatched,
		)
		slot.Put(ep, info)

		p.metrics.predictions[tel.origin][outcome].Inc()
		p.metrics.predictedTTFT.Observe(predictedTTFTMs / 1000.0)

		if request.RequestID != "" {
			estimates = append(estimates, endpointQueueEstimate{
				endpointID:      epID,
				unqueued:        !blocked && tel.waitingReqs == 0 && queueWaitSec == 0,
				promptTokens:    promptTokens,
				cachedTokens:    cachedTokens,
				queueComputeMs:  queueComputeMs,
				predictedTTFTMs: predictedTTFTMs,
			})
		}

		if debugEnabled {
			debugLogger.Info("Predicted TTFT analytically",
				"endpoint", epID.String(),
				"origin", tel.origin.String(),
				"promptTokens", promptTokens,
				"cachedTokens", cachedTokens,
				"backlogTokens", backlogTokens,
				"cMaxTokPerSec", cMax,
				"rReqPerSec", rReq,
				"tPrepMs", baseOverheadMs,
				"lengthOverheadMs", lengthOverheadMs,
				"predictedTTFTMs", predictedTTFTMs,
				"ttftHeadroomMs", ttftHeadroom)
		}
	}

	if err := ctx.Err(); err != nil {
		return err
	}
	if request.RequestID != "" && len(estimates) > 0 && p.pluginState != nil {
		p.pluginState.Write(request.RequestID, produceEstimatesStateKey, estimates)
	}
	return nil
}

// PreRequest pins the winning prefill-capable endpoint and dispatch timestamp
// when Produce emitted an estimate for that endpoint, and immediately releases
// the per-candidate produceEstimates slice from PluginState.
func (p *Producer) PreRequest(_ context.Context, request *fwksched.InferenceRequest, result *fwksched.SchedulingResult) error {
	if request == nil || request.RequestID == "" || p.pluginState == nil {
		return nil
	}

	estimates, err := fwkplugin.ReadPluginStateKey[produceEstimates](p.pluginState, request.RequestID, produceEstimatesStateKey)
	p.pluginState.DeleteKey(request.RequestID, produceEstimatesStateKey)
	if err != nil || result == nil {
		return nil
	}

	target := selectPrefillTarget(result)
	if target == nil || target.GetMetadata() == nil {
		return nil
	}
	epID := target.GetMetadata().ID

	for _, est := range estimates {
		if est.endpointID == epID {
			p.pluginState.Write(request.RequestID, dispatchStateKey, &dispatchInfo{
				endpointID:      epID,
				dispatchedAt:    p.nowFn(),
				unqueued:        est.unqueued,
				promptTokens:    est.promptTokens,
				cachedTokens:    est.cachedTokens,
				queueComputeMs:  est.queueComputeMs,
				predictedTTFTMs: est.predictedTTFTMs,
			})
			break
		}
	}
	return nil
}

// RequestAbandoned implements fwkrh.RequestAbandoned to release per-request
// state for requests rejected by admission or failed during scheduling before
// reaching PreRequest or ResponseBody.
func (p *Producer) RequestAbandoned(_ context.Context, request *fwksched.InferenceRequest) {
	if request == nil || request.RequestID == "" || p.pluginState == nil {
		return
	}
	p.pluginState.Delete(request.RequestID)
}

// ResponseBodyEndOfStreamOnly implements fwkrh.ResponseBodyEndOfStreamOnly so
// Director keeps streaming requests on the zero-queue EOS fast path instead of
// spawning an async per-chunk worker goroutine.
func (p *Producer) ResponseBodyEndOfStreamOnly() bool { return true }

// ResponseBody records absolute TTFT prediction error at end of stream using
// the framework's synchronous FirstTokenTimestamp, updates online T_prep when
// dispatched to an unqueued, unblocked endpoint (waitingReqs == 0,
// queueWaitSec == 0, and neither KV-starved nor bootstrap-saturated), and
// releases per-request state. Running at EndOfStream also ensures SSE
// in-stream error statuses and gRPC trailer statuses have been merged onto
// response.Headers before response.IsErrorResponse() is evaluated.
func (p *Producer) ResponseBody(_ context.Context, request *fwksched.InferenceRequest, response *fwkrh.Response, _ *fwkdl.EndpointMetadata) {
	if request == nil || response == nil || request.RequestID == "" || p.pluginState == nil {
		return
	}
	if !response.EndOfStream {
		return
	}

	dispatch, err := fwkplugin.ReadPluginStateKey[*dispatchInfo](p.pluginState, request.RequestID, dispatchStateKey)
	p.pluginState.Delete(request.RequestID)
	if err != nil || dispatch == nil {
		return
	}
	if !response.Streaming || response.FirstTokenTimestamp.IsZero() {
		return
	}
	if response.IsErrorResponse() || (response.TerminationCause != "" && response.TerminationCause != fwkrh.TerminationCauseNatural) {
		return
	}

	observedTTFTMs := float64(response.FirstTokenTimestamp.Sub(dispatch.dispatchedAt)) / float64(time.Millisecond)
	if observedTTFTMs <= 0 {
		return
	}
	if dispatch.predictedTTFTMs > 0 {
		diffSec := (observedTTFTMs - dispatch.predictedTTFTMs) / 1000.0
		if diffSec < 0 {
			p.metrics.ttftErrorOver.Observe(-diffSec)
		} else {
			p.metrics.ttftErrorUnder.Observe(diffSec)
		}
	}
	// Guard T_prep against queue and stall noise by updating only from requests
	// dispatched to unblocked endpoints when both waitingReqs and estimated
	// queue wait were zero. Keep per-endpoint T_prep on the full constant-model
	// residual so narrow-span deactivation of fleet linearOverhead falls back
	// smoothly without an underprediction cliff.
	if dispatch.unqueued {
		tPrepResidualMs := observedTTFTMs - dispatch.queueComputeMs
		if epMapPtr := p.liveEndpointsSnap.Load(); epMapPtr != nil {
			if ec, ok := (*epMapPtr)[dispatch.endpointID]; ok {
				ec.observeTPrepResidual(tPrepResidualMs, p.cfg)
			}
		}
		p.recordOverheadSample(dispatch.promptTokens, dispatch.cachedTokens, observedTTFTMs)
	}
}

func (p *Producer) isEndpointBlocked(tel endpointTelemetry) bool {
	if tel.kvCacheUsage >= p.cfg.kvCacheStarvationThreshold {
		return true
	}
	if p.cfg.bootstrapSaturatedThreshold > 0 && tel.hasBootstrapQueue && tel.bootstrapQueueReqs >= p.cfg.bootstrapSaturatedThreshold {
		return true
	}
	return false
}

func (p *Producer) estimateBacklogTokens(
	ep fwksched.Endpoint,
	tel endpointTelemetry,
	avgUncachedPerReq float64,
	cEff float64,
	decayAgeSec float64,
) float64 {
	drained := decayAgeSec * cEff
	var engineEstimate float64
	if tel.hasExactWaitingTokens {
		engineEstimate = max(0.0, tel.exactBacklogTokens()-drained)
	} else {
		engineEstimate = max(0.0, float64(max(0, tel.waitingReqs))*avgUncachedPerReq-drained)
	}

	if p.cfg.inFlightBlindWindowWeight > 0 {
		if inFlight, ok := readInFlightLoad(ep, p.inFlightLoadDataKey); ok && inFlight.Tokens > 0 {
			inFlightEstimate := float64(inFlight.Tokens) * p.cfg.inFlightBlindWindowWeight
			if inFlightEstimate > engineEstimate {
				return inFlightEstimate
			}
		}
	}
	return engineEstimate
}

func (p *Producer) resolveSLOTTFTMs(request *fwksched.InferenceRequest) (float64, bool) {
	if request != nil && len(request.Headers) > 0 {
		if raw, ok := metadata.GetLowerCaseHeaderValue(request.Headers, metadata.TTFTSLOHeaderKey); ok && raw != "" {
			v, err := strconv.ParseFloat(strings.TrimSpace(raw), 64)
			if err == nil && metadata.IsFiniteFloat(v) && v > 0 {
				return v, true
			}
		}
	}
	if p.cfg.hasDefaultSLOTTFT {
		return p.cfg.defaultSLOTTFTMs, true
	}
	return 0, false
}

func selectPrefillTarget(result *fwksched.SchedulingResult) fwksched.Endpoint {
	if prefill := result.PrefillProfile(); prefill != nil && len(prefill.TargetEndpoints) > 0 {
		return prefill.TargetEndpoints[0]
	}
	return result.PrimaryEndpoint()
}

func promptTokenCount(request *fwksched.InferenceRequest) int {
	if request == nil || request.Body == nil || request.Body.TokenizedRequest == nil {
		return 0
	}
	total := 0
	for _, prompt := range request.Body.TokenizedRequest.Prompts {
		total += len(prompt.TokenIDs)
	}
	return total
}

func readCachedPromptTokens(ep fwksched.Endpoint, key fwkplugin.DataKey, promptTokens int) int {
	if promptTokens <= 0 {
		return 0
	}
	raw, ok := attrprefix.PeekAttribute(ep, key)
	if !ok || raw == nil {
		return 0
	}
	info, ok := raw.(*attrprefix.PrefixCacheMatchInfo)
	if !ok || info == nil {
		return 0
	}
	cached := info.ConfirmedCachedBlockCount() * info.BlockSizeTokens()
	if cached < 0 {
		return 0
	}
	if cached > promptTokens {
		return promptTokens
	}
	return cached
}

func readInFlightLoad(ep fwksched.Endpoint, key fwkplugin.DataKey) (*attrconcurrency.InFlightLoad, bool) {
	raw, ok := attrprefix.PeekAttribute(ep, key)
	if !ok || raw == nil {
		return nil, false
	}
	load, ok := raw.(*attrconcurrency.InFlightLoad)
	return load, ok && load != nil
}
