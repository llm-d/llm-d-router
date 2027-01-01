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

package inflightload

import (
	"context"
	"fmt"
	"math"
	"sync/atomic"
	"time"

	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
)

// TTFTPredictionMetricsConfig enables TTFT prediction accuracy metrics: for each
// streamed request, the producer compares the observed time to first token with
// the TTFT predicted at dispatch from the target endpoint's in-flight load.
// Enabling it records metrics only and does not alter counters or routing.
type TTFTPredictionMetricsConfig struct {
	// PeakPrefillThroughput is the prefill throughput R, in tokens per second,
	// used by the inflight and inflight_plus_request estimators. Use the same
	// value as prefix-cache-affinity-filter's peakPrefillThroughput to measure
	// the estimate that filter acts on. Must be finite and > 0.
	PeakPrefillThroughput float64 `json:"peakPrefillThroughput"`
}

func (c *TTFTPredictionMetricsConfig) validate() error {
	if c == nil {
		return nil
	}
	if !(c.PeakPrefillThroughput > 0) || math.IsInf(c.PeakPrefillThroughput, 0) {
		return fmt.Errorf("ttftPredictionMetrics.peakPrefillThroughput must be a finite value > 0, got %v", c.PeakPrefillThroughput)
	}
	return nil
}

// Estimator label values for TTFT prediction metrics.
const (
	// estimatorInFlight is InFlightLoad.Tokens / R, the endpoint's in-flight
	// tokens before this request was added.
	estimatorInFlight = "inflight"
	// estimatorInFlightPlusRequest is (InFlightLoad.Tokens + u) / R, including
	// the request's own uncached prompt tokens.
	estimatorInFlightPlusRequest = "inflight_plus_request"
)

// ttftPredictionStateKey holds a request's ttftDispatch in PluginState.
const ttftPredictionStateKey fwkplugin.StateKey = "ttft-prediction"

// ttftDispatch records target load, request sizing, and predicted cached prefix
// tokens captured at PreRequest for comparison on the first streamed response
// chunk and at response completion.
type ttftDispatch struct {
	endpointID string
	// inFlightTokens is the endpoint's in-flight token count before this request
	// was added.
	inFlightTokens int64
	// uncachedPromptTokens is the request's prompt tokens not cached on the
	// endpoint (u). Estimated output tokens are excluded.
	uncachedPromptTokens int64
	// predictedCachedTokens is in the prefix producer's tokenized units.
	predictedCachedTokens int64
	promptTokens          int64
	dispatchedAt          time.Time
	// ttftObserved ensures TTFT is recorded at most once on the first chunk
	// while retaining ttftDispatch until EndOfStream for the cached-token check.
	ttftObserved atomic.Bool
}

// Clone implements [fwkplugin.StateData].
func (d *ttftDispatch) Clone() fwkplugin.StateData {
	if d == nil {
		return nil
	}
	cp := &ttftDispatch{
		endpointID:            d.endpointID,
		inFlightTokens:        d.inFlightTokens,
		uncachedPromptTokens:  d.uncachedPromptTokens,
		predictedCachedTokens: d.predictedCachedTokens,
		promptTokens:          d.promptTokens,
		dispatchedAt:          d.dispatchedAt,
	}
	cp.ttftObserved.Store(d.ttftObserved.Load())
	return cp
}

// preAddNonEngineTokens returns the target endpoint's in-flight token count
// immediately before this request's tokens were added when engine-load
// reconciliation is disabled or unanchored:
//   - when CrossReplicaSyncer is active, the race-free localPreAdd plus the
//     peer-only token aggregate (never subtracting live local state from a
//     combined local+peer read);
//   - otherwise, localPreAdd from tokenTracker.add.
func (p *InFlightLoadProducer) preAddNonEngineTokens(ctx context.Context, eid string, localPreAdd int64) int64 {
	if !p.syncCrossReplicaState || p.handle == nil {
		return localPreAdd
	}
	rawSyncer := p.handle.CrossReplicaSyncer()
	if rawSyncer == nil {
		return localPreAdd
	}
	return localPreAdd + p.peerTokens(ctx, rawSyncer, eid)
}

// peerTokens reads peer replicas' in-flight tokens for eid without reading
// local tokenTracker state. Production syncers (P2PSyncer, RedisSyncer)
// implement datalayer.CrossReplicaPeerReader so PeerSnapshot returns the
// cached peer-only aggregate directly; when PeerSnapshot reports no cached
// snapshot (ok == false), there are no peer tokens to add. For syncers that
// only implement datalayer.CrossReplicaSyncer, it calls Get with a zero-local
// CrossReplicaSpec.Read so the syncer combines only peer state.
func (p *InFlightLoadProducer) peerTokens(ctx context.Context, rawSyncer fwkplugin.Plugin, eid string) int64 {
	spec := p.peerReadSpec()
	if reader, ok := rawSyncer.(datalayer.CrossReplicaPeerReader); ok {
		peer, _, ok := reader.PeerSnapshot(spec, eid)
		if !ok {
			return 0
		}
		if load, ok := peer.(*attrconcurrency.InFlightLoad); ok && load != nil {
			return nonNeg(load.Tokens)
		}
		return 0
	}
	if syncer, ok := rawSyncer.(datalayer.CrossReplicaSyncer); ok {
		if ctx == nil {
			ctx = context.Background()
		}
		peer, ok, err := syncer.Get(ctx, spec, eid)
		if err != nil || !ok {
			return 0
		}
		if load, ok := peer.(*attrconcurrency.InFlightLoad); ok && load != nil {
			return nonNeg(load.Tokens)
		}
	}
	return 0
}

// predictedCachedTokens uses the producer's estimate to account for partial
// blocks in each prompt. Block-only matches use the unweighted block count.
func predictedCachedTokens(endpoint fwksched.Endpoint, prefixMatchInfoKey fwkplugin.DataKey) int64 {
	if endpoint == nil {
		return 0
	}
	raw, ok := endpoint.Get(prefixMatchInfoKey)
	if !ok {
		return 0
	}
	info, ok := raw.(*attrprefix.PrefixCacheMatchInfo)
	if !ok || info == nil || info.BlockSizeTokens() <= 0 {
		return 0
	}
	if info.HasCachedTokens() {
		return nonNeg(int64(info.CachedTokens()))
	}
	return nonNeg(int64(info.CachedBlockCount()) * int64(info.BlockSizeTokens()))
}

// recordTTFTDispatch stores the primary target's load and the request's size at
// dispatch. preAddTokens is the endpoint's in-flight token count before this
// request's contribution was added.
func (p *InFlightLoadProducer) recordTTFTDispatch(request *fwksched.InferenceRequest, endpoint fwksched.Endpoint,
	preAddTokens, inputTokens int64,
) {
	eid := endpoint.GetMetadata().ID.String()
	d := &ttftDispatch{
		endpointID:            eid,
		inFlightTokens:        nonNeg(preAddTokens),
		uncachedPromptTokens:  uncachedInputTokens(endpoint, inputTokens, p.prefixMatchInfoDK),
		predictedCachedTokens: predictedCachedTokens(endpoint, p.prefixMatchInfoDK),
		promptTokens:          nonNeg(inputTokens),
		dispatchedAt:          p.now(),
	}
	p.PluginState.Write(request.RequestID, ttftPredictionStateKey, d)
}

// observeTTFT records TTFT prediction metrics on the first chunk of a streamed
// response, at most once per request. Single-chunk responses (endOfStream true)
// are skipped because non-streaming latency includes the full decode; the
// dispatch state stays in PluginState until EndOfStream so observeCachedTokens
// can still run.
func (p *InFlightLoadProducer) observeTTFT(ctx context.Context, requestID string, endOfStream bool) {
	dispatch, err := fwkplugin.ReadPluginStateKey[*ttftDispatch](p.PluginState, requestID, ttftPredictionStateKey)
	if err != nil {
		return
	}
	if !dispatch.ttftObserved.CompareAndSwap(false, true) {
		return
	}
	if endOfStream {
		return
	}

	observed := p.now().Sub(dispatch.dispatchedAt).Seconds()
	if observed < 0 {
		observed = 0
	}
	r := p.ttftPrediction.PeakPrefillThroughput
	promptBucket := promptTokensBucket(dispatch.promptTokens)
	estimators := [2]struct {
		name      string
		predicted float64
	}{
		{estimatorInFlight, float64(dispatch.inFlightTokens) / r},
		{estimatorInFlightPlusRequest, float64(dispatch.inFlightTokens+dispatch.uncachedPromptTokens) / r},
	}

	ttftObserved.WithLabelValues(p.typedName.Name).Observe(observed)
	for _, est := range estimators {
		ttftPredicted.WithLabelValues(p.typedName.Name, est.name).Observe(est.predicted)
		ttftPredictionError.WithLabelValues(p.typedName.Name, est.name, promptBucket).Observe(observed - est.predicted)
		// A zero prediction (idle endpoint under inflight) has no ratio; the
		// predicted histogram still counts it.
		if est.predicted > 0 {
			ttftPredictionRatio.WithLabelValues(p.typedName.Name, est.name, promptBucket).Observe(observed / est.predicted)
		}
	}

	if debugLogger := log.FromContext(ctx).V(logutil.DEBUG); debugLogger.Enabled() {
		debugLogger.Info("ttft-prediction",
			"requestID", requestID,
			"endpoint", dispatch.endpointID,
			"observedSeconds", observed,
			"predictedInFlightSeconds", estimators[0].predicted,
			"predictedInFlightPlusRequestSeconds", estimators[1].predicted,
			"inFlightTokens", dispatch.inFlightTokens,
			"uncachedPromptTokens", dispatch.uncachedPromptTokens,
			"promptTokens", dispatch.promptTokens,
		)
	}
}

// promptTokensBucket bounds the prompt-length label: lower bounds 0, 512, 2k,
// 8k, and 32k tokens.
func promptTokensBucket(promptTokens int64) string {
	switch {
	case promptTokens < 512:
		return "lt512"
	case promptTokens < 2048:
		return "512-2k"
	case promptTokens < 8192:
		return "2k-8k"
	case promptTokens < 32768:
		return "8k-32k"
	default:
		return "ge32k"
	}
}

// cachedTokensMatchTolerance is the maximum token difference between predicted
// and engine-reported cached tokens still classified as a match. Engines report
// whole KV blocks (for example, 16 tokens in vLLM) and never cache the prompt's
// last token, while approximate prefix producers round to larger block sizes.
const cachedTokensMatchTolerance = 64

// observeCachedTokens compares the cached prefix predicted at dispatch with the
// engine's count from final usage, once per request. Requests without
// prompt_tokens_details are skipped.
func (p *InFlightLoadProducer) observeCachedTokens(ctx context.Context, requestID string, usage fwkrequest.Usage) {
	dispatch, err := fwkplugin.ReadPluginStateKey[*ttftDispatch](p.PluginState, requestID, ttftPredictionStateKey)
	if err != nil {
		return
	}
	p.PluginState.DeleteKey(requestID, ttftPredictionStateKey)
	if usage.PromptTokenDetails == nil || usage.PromptTokens <= 0 {
		return
	}
	prompt := int64(usage.PromptTokens)
	actual := min(nonNeg(int64(usage.PromptTokenDetails.CachedTokens)), prompt)
	predicted := min(nonNeg(dispatch.predictedCachedTokens), prompt)
	promptBucket := promptTokensBucket(prompt)
	outcome := cachedTokensOutcome(predicted, actual)

	cachedTokensPromptTotal.WithLabelValues(p.typedName.Name, promptBucket).Add(float64(prompt))
	cachedTokensPredictedTotal.WithLabelValues(p.typedName.Name, promptBucket).Add(float64(predicted))
	cachedTokensActualTotal.WithLabelValues(p.typedName.Name, promptBucket).Add(float64(actual))
	cachedFractionError.WithLabelValues(p.typedName.Name, promptBucket).Observe(float64(predicted-actual) / float64(prompt))
	cachedTokensOutcomes.WithLabelValues(p.typedName.Name, promptBucket, outcome).Inc()

	if debugLogger := log.FromContext(ctx).V(logutil.DEBUG); debugLogger.Enabled() {
		debugLogger.Info("cached-tokens-check",
			"requestID", requestID,
			"promptTokens", prompt,
			"predictedCachedTokens", predicted,
			"actualCachedTokens", actual,
			"outcome", outcome,
		)
	}
}

// cachedTokensOutcome classifies a cached-token prediction against the engine's count.
func cachedTokensOutcome(predicted, actual int64) string {
	switch {
	case predicted > actual+cachedTokensMatchTolerance:
		return "over"
	case predicted < actual-cachedTokensMatchTolerance:
		return "under"
	default:
		return "match"
	}
}

// ttftPredictionEnabled reports whether TTFT prediction metrics are configured.
func (p *InFlightLoadProducer) ttftPredictionEnabled() bool {
	return p.ttftPrediction != nil
}
