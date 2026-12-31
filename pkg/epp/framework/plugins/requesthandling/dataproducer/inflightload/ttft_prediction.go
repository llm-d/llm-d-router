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
	"errors"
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
	"github.com/llm-d/llm-d-router/pkg/kvcache"
)

// TTFTPredictionMetricsConfig enables TTFT prediction accuracy metrics: for each
// streamed request, the producer compares the observed time to first token with
// the TTFT predicted at dispatch. Enabling it records metrics only and does not
// alter counters or routing.
type TTFTPredictionMetricsConfig struct {
	// PeakPrefillThroughput is the prefill throughput R, in tokens per second,
	// used by the inflight and inflight_plus_request estimators. Must be finite
	// and > 0 unless ttftEstimator is also configured (in which case 0 omits
	// the throughput-based estimators and records pwl_ledger only).
	PeakPrefillThroughput float64 `json:"peakPrefillThroughput,omitempty"`
}

func (c *TTFTPredictionMetricsConfig) validate(hasEstimator bool) error {
	if c == nil {
		return nil
	}
	if math.IsNaN(c.PeakPrefillThroughput) || math.IsInf(c.PeakPrefillThroughput, 0) || c.PeakPrefillThroughput < 0 {
		return fmt.Errorf("ttftPredictionMetrics.peakPrefillThroughput must be a finite value >= 0, got %v", c.PeakPrefillThroughput)
	}
	if !hasEstimator && c.PeakPrefillThroughput == 0 {
		return fmt.Errorf("ttftPredictionMetrics.peakPrefillThroughput must be > 0 when ttftEstimator is unset, got %v", c.PeakPrefillThroughput)
	}
	return nil
}

// TTFTEstimatorConfig enables the progress-aware prefill TTFT estimator backed
// by a piecewise-linear cost curve and per-endpoint prefill ledgers.
type TTFTEstimatorConfig struct {
	// PrefillCostCurve is the piecewise-linear prefill cost curve tau(u, c)
	// fitted offline from calibration sweeps. Required when ttftEstimator is set.
	PrefillCostCurve *PrefillCostCurveConfig `json:"prefillCostCurve"`
	// StartTime selects what the TTFT estimator uses as the earliest start of a
	// pending prefill:
	//   - "dispatch" (default): dispatch time, raised to the first chunk of
	//     earlier requests when they arrive;
	//   - "engineQueue": also reconciles against each endpoint's scraped engine
	//     running and waiting counts.
	StartTime string `json:"startTime,omitempty"`
	// EngineStepTokens is the model server's per-step token budget
	// (vLLM max_num_batched_tokens). Overdue entries and entries ahead of a
	// first chunk are held at one step (tau of this many tokens) from done.
	// Defaults to 2048; must be >= 0.
	EngineStepTokens int64 `json:"engineStepTokens,omitempty"`
	// MaxScrapeAgeMs is the maximum scrape age, in ms, accepted by startTime
	// engineQueue. Defaults to 250; must be >= 0.
	MaxScrapeAgeMs int64 `json:"maxScrapeAgeMs,omitempty"`
	// TransitDelayMs is the dispatch-to-engine transit delay, in ms. Under
	// startTime engineQueue, requests dispatched within this window before a
	// scrape are not classified against that scrape. Defaults to 0; must be >= 0.
	TransitDelayMs int64 `json:"transitDelayMs,omitempty"`
	// RestoreMs is the time, in ms, to bring a cached prefix from outside GPU
	// memory (for example, CPU RAM) back into GPU memory. Charged once per
	// request on an endpoint whose confirmed cached prefix includes non-GPU
	// blocks. Defaults to 0; must be finite and >= 0.
	RestoreMs float64 `json:"restoreMs,omitempty"`
	// HandoffMs is the fixed latency, in ms, from the step that computes a
	// request's last prompt token to its first response byte (for example, KV
	// transfer in disaggregated Prefill/Decode serving). Added to each
	// request's predicted TTFT without multiplying across the serial prefill
	// queue. Defaults to 0; must be finite and >= 0.
	HandoffMs float64 `json:"handoffMs,omitempty"`
	// Scoreboard, when set, extends the per-endpoint ledger with sequence-slot
	// concurrency modeling, below-cap decode contention, and KV-pressure
	// steering.
	Scoreboard *ScoreboardConfig `json:"scoreboard,omitempty"`
	// PublishEstimatedTTFT, when true, publishes an EstimatedTTFT attribute
	// (in seconds) on each candidate endpoint during Produce for scorers such
	// as token-load-scorer (with scoreBy: estimatedTTFT).
	PublishEstimatedTTFT bool `json:"publishEstimatedTTFT,omitempty"`
	// PublishLatencyPredictionInfo, when true, publishes the same estimate as a
	// LatencyPredictionInfo attribute under this producer's name so
	// latency-scorer and prefix-cache-affinity-filter (with
	// ttftSource: latencyPredictor) can consume it.
	PublishLatencyPredictionInfo bool `json:"publishLatencyPredictionInfo,omitempty"`
}

// Values of TTFTEstimatorConfig.StartTime.
const (
	StartTimeDispatch    = "dispatch"
	StartTimeEngineQueue = "engineQueue"
)

const (
	defaultEngineStepTokens = 2048
	defaultMaxScrapeAge     = 250 * time.Millisecond
)

func (c *TTFTEstimatorConfig) validate() error {
	if c == nil {
		return nil
	}
	if c.PrefillCostCurve == nil {
		return errors.New("ttftEstimator.prefillCostCurve is required")
	}
	if err := c.PrefillCostCurve.validate(); err != nil {
		return fmt.Errorf("ttftEstimator.prefillCostCurve: %w", err)
	}
	switch c.StartTime {
	case "", StartTimeDispatch, StartTimeEngineQueue:
	default:
		return fmt.Errorf("ttftEstimator.startTime must be %q or %q, got %q",
			StartTimeDispatch, StartTimeEngineQueue, c.StartTime)
	}
	if c.EngineStepTokens < 0 || c.MaxScrapeAgeMs < 0 || c.TransitDelayMs < 0 {
		return fmt.Errorf("ttftEstimator engineStepTokens, maxScrapeAgeMs, and transitDelayMs must be >= 0, got %d, %d, and %d",
			c.EngineStepTokens, c.MaxScrapeAgeMs, c.TransitDelayMs)
	}
	if !finiteNonNeg(c.RestoreMs) {
		return fmt.Errorf("ttftEstimator.restoreMs must be a finite value >= 0, got %v", c.RestoreMs)
	}
	if !finiteNonNeg(c.HandoffMs) {
		return fmt.Errorf("ttftEstimator.handoffMs must be a finite value >= 0, got %v", c.HandoffMs)
	}
	if err := c.Scoreboard.validate(); err != nil {
		return fmt.Errorf("ttftEstimator: %w", err)
	}
	if c.Scoreboard != nil && c.Scoreboard.ObserveSlots && c.StartTime != StartTimeEngineQueue {
		return errors.New("ttftEstimator.scoreboard.observeSlots requires ttftEstimator.startTime engineQueue")
	}
	if c.Scoreboard != nil && c.Scoreboard.KVHighWater > 0 && c.StartTime != StartTimeEngineQueue {
		return errors.New("ttftEstimator.scoreboard.kvHighWater requires ttftEstimator.startTime engineQueue")
	}
	return nil
}

// PrefillCostCurveConfig is a convex piecewise-linear prefill cost curve:
//
//	tau(u, c) = overhead + secondsPerToken*u + sum_j slopeIncrements[j]*max(0, u - knots[j])
//	            + cachedContextSecondsPerTokenPair*u*c + cachedSecondsPerToken*c
//
// where u is the request's uncached prompt tokens and c is its cached prefix
// tokens on the endpoint. Non-negative slope increments keep tau non-decreasing
// and convex in u; the u*c term models attention of uncached tokens over the
// cached prefix; the c term models per-token request handling and tokenization
// work that prefix caching does not eliminate.
type PrefillCostCurveConfig struct {
	// OverheadSeconds is the fixed per-request cost. Must be finite and >= 0.
	OverheadSeconds float64 `json:"overheadSeconds"`
	// SecondsPerToken is the marginal cost of an uncached token below the first
	// knot. Must be finite and > 0.
	SecondsPerToken float64 `json:"secondsPerToken"`
	// Knots are the uncached-token counts where slope increases, strictly
	// ascending and > 0. May be empty for a linear curve.
	Knots []int64 `json:"knots,omitempty"`
	// SlopeIncrements[j] is added to the slope past Knots[j], in seconds per
	// token. Same length as Knots; each must be finite and >= 0.
	SlopeIncrements []float64 `json:"slopeIncrements,omitempty"`
	// CachedContextSecondsPerTokenPair is the cost per (uncached token x cached
	// prefix token) pair. Must be finite and >= 0.
	CachedContextSecondsPerTokenPair float64 `json:"cachedContextSecondsPerTokenPair,omitempty"`
	// CachedSecondsPerToken is the per-cached-token cost that prefix caching
	// does not eliminate (for example, prompt reception and lookup). Must be
	// finite and >= 0.
	CachedSecondsPerToken float64 `json:"cachedSecondsPerToken,omitempty"`
}

func finiteNonNeg(v float64) bool { return v >= 0 && !math.IsInf(v, 0) }

func (c *PrefillCostCurveConfig) validate() error {
	if c == nil {
		return nil
	}
	if !finiteNonNeg(c.OverheadSeconds) {
		return fmt.Errorf("overheadSeconds must be a finite value >= 0, got %v", c.OverheadSeconds)
	}
	if !(c.SecondsPerToken > 0) || math.IsInf(c.SecondsPerToken, 0) {
		return fmt.Errorf("secondsPerToken must be a finite value > 0, got %v", c.SecondsPerToken)
	}
	if len(c.Knots) != len(c.SlopeIncrements) {
		return fmt.Errorf("knots and slopeIncrements must have the same length, got %d and %d", len(c.Knots), len(c.SlopeIncrements))
	}
	for j, k := range c.Knots {
		if k <= 0 || (j > 0 && k <= c.Knots[j-1]) {
			return fmt.Errorf("knots must be > 0 and strictly ascending, got %v", c.Knots)
		}
		if !finiteNonNeg(c.SlopeIncrements[j]) {
			return fmt.Errorf("slopeIncrements must be finite values >= 0, got %v", c.SlopeIncrements)
		}
	}
	if !finiteNonNeg(c.CachedContextSecondsPerTokenPair) {
		return fmt.Errorf("cachedContextSecondsPerTokenPair must be a finite value >= 0, got %v", c.CachedContextSecondsPerTokenPair)
	}
	if !finiteNonNeg(c.CachedSecondsPerToken) {
		return fmt.Errorf("cachedSecondsPerToken must be a finite value >= 0, got %v", c.CachedSecondsPerToken)
	}
	return nil
}

// Seconds evaluates tau(u, c). Returns 0 when u <= 0.
func (c *PrefillCostCurveConfig) Seconds(uncachedTokens, cachedTokens int64) float64 {
	if uncachedTokens <= 0 {
		return 0
	}
	u := float64(uncachedTokens)
	t := c.OverheadSeconds + c.SecondsPerToken*u
	for j, k := range c.Knots {
		if uncachedTokens <= k {
			break
		}
		t += c.SlopeIncrements[j] * (u - float64(k))
	}
	cached := float64(nonNeg(cachedTokens))
	return t + c.CachedContextSecondsPerTokenPair*u*cached + c.CachedSecondsPerToken*cached
}

// Estimator label values for TTFT prediction metrics.
const (
	// estimatorInFlight is InFlightLoad.Tokens / R, the endpoint's in-flight
	// tokens before this request was added.
	estimatorInFlight = "inflight"
	// estimatorInFlightPlusRequest is (InFlightLoad.Tokens + u) / R, including
	// the request's own uncached prompt tokens.
	estimatorInFlightPlusRequest = "inflight_plus_request"
	// estimatorPWLLedger is the TTFT estimator's remaining prefill time from
	// the endpoint's ttftLedger plus the request's own tau(u, c).
	estimatorPWLLedger = "pwl_ledger"
)

// prefillLedgerStateKey holds a request's prefillLedgerEntry in PluginState.
const prefillLedgerStateKey fwkplugin.StateKey = "ttft-estimator-prefill-ledger"

// prefillLedgerEntry links a dispatched request to the exact ttftLedger
// instance it was added to so eviction (disconnect, error, or janitor reap)
// removes it even across an endpoint flap.
type prefillLedgerEntry struct {
	ledger    *ttftLedger
	requestID string
}

var _ fwkplugin.EvictableStateData = (*prefillLedgerEntry)(nil)

// Clone implements [fwkplugin.StateData].
func (e *prefillLedgerEntry) Clone() fwkplugin.StateData {
	if e == nil {
		return nil
	}
	cp := *e
	return &cp
}

// OnEvicted implements [fwkplugin.EvictableStateData].
func (e *prefillLedgerEntry) OnEvicted(_ string, _ fwkplugin.StateKey) {
	if e.ledger != nil {
		e.ledger.remove(e.requestID)
	}
}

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
	// pwlLedgerBacklogSeconds and pwlOwnSeconds are the pwl_ledger estimator's
	// backlog and own prefill cost when ttftEstimator is configured.
	pwlLedgerBacklogSeconds float64
	pwlOwnSeconds           float64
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
		endpointID:              d.endpointID,
		inFlightTokens:          d.inFlightTokens,
		uncachedPromptTokens:    d.uncachedPromptTokens,
		predictedCachedTokens:   d.predictedCachedTokens,
		promptTokens:            d.promptTokens,
		dispatchedAt:            d.dispatchedAt,
		pwlLedgerBacklogSeconds: d.pwlLedgerBacklogSeconds,
		pwlOwnSeconds:           d.pwlOwnSeconds,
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

// pwlTokens returns the (u, c) pair charged under the prefill cost curve from
// uncached and total prompt tokens. Serving engines always compute at least the
// prompt's final token, so a non-empty prompt reported as fully cached still
// charges u = 1 plus overhead and cached-token cost.
func pwlTokens(uncachedPromptTokens, promptTokens int64) (uncached, cached int64) {
	uncached = nonNeg(uncachedPromptTokens)
	promptTokens = nonNeg(promptTokens)
	if uncached <= 0 && promptTokens > 0 {
		uncached = 1
	}
	cached = nonNeg(promptTokens - uncached)
	return uncached, cached
}

// hasOffGPUConfirmedPrefix reports whether endpoint carries tier-attributed
// PrefixCacheMatchInfo with confirmed cached blocks outside GPU memory.
func hasOffGPUConfirmedPrefix(endpoint fwksched.Endpoint, prefixMatchInfoKey fwkplugin.DataKey) bool {
	raw, ok := attrprefix.PeekAttribute(endpoint, prefixMatchInfoKey)
	if !ok {
		return false
	}
	info, ok := raw.(*attrprefix.PrefixCacheMatchInfo)
	if !ok || info == nil || !info.HasTierData() {
		return false
	}
	gpuBlocks, _ := info.CachedBlocksForTier(kvcache.GPUTier)
	return info.ConfirmedCachedBlockCount() > gpuBlocks
}

// prefillWorkSeconds returns the serial prefill work on endpoint: tau(u, c)
// plus restoreMs when confirmed cached prefix blocks sit outside GPU memory.
func (p *InFlightLoadProducer) prefillWorkSeconds(endpoint fwksched.Endpoint, uncachedPrompt, promptTokens int64) float64 {
	uncached, cached := pwlTokens(uncachedPrompt, promptTokens)
	work := p.ttftEstimator.PrefillCostCurve.Seconds(uncached, cached)
	if p.ttftEstimator.RestoreMs > 0 && promptTokens > 0 && hasOffGPUConfirmedPrefix(endpoint, p.prefixMatchInfoDK) {
		work += p.ttftEstimator.RestoreMs / 1000
	}
	return work
}

// handoffSeconds returns the post-prefill handoff latency (for example, P/D KV
// transfer) for a non-empty prompt, in seconds.
func (p *InFlightLoadProducer) handoffSeconds(promptTokens int64) float64 {
	if p.ttftEstimator.HandoffMs > 0 && promptTokens > 0 {
		return p.ttftEstimator.HandoffMs / 1000
	}
	return 0
}

// ledgerSeconds returns the endpoint's remaining prefill time from its ledger.
func (p *InFlightLoadProducer) ledgerSeconds(endpointID string) float64 {
	if l := p.ledgers.peek(endpointID); l != nil {
		return l.backlog(p.now()).Seconds()
	}
	return 0
}

// estimatedTTFT returns the TTFT estimate along with the request's own
// unloaded cost (tau(u, c) plus any off-GPU restore and P/D handoff) and the
// endpoint's active decoding count.
func (p *InFlightLoadProducer) estimatedTTFT(endpoint fwksched.Endpoint, inputTokens int64) attrconcurrency.EstimatedTTFT {
	eid := endpoint.GetMetadata().ID.String()
	uncachedPrompt := uncachedInputTokens(endpoint, inputTokens, p.prefixMatchInfoDK)
	promptTokens := nonNeg(inputTokens)
	workSeconds := p.prefillWorkSeconds(endpoint, uncachedPrompt, promptTokens)
	handoff := p.handoffSeconds(promptTokens)
	own := workSeconds + handoff
	if p.scoreboard != nil {
		work := time.Duration(workSeconds * float64(time.Second))
		proj := p.ledgers.get(eid).project(p.now(), work)
		return attrconcurrency.EstimatedTTFT{
			Seconds:    proj.ttft.Seconds() + handoff,
			OwnSeconds: own,
			Decoding:   proj.decoding,
		}
	}
	return attrconcurrency.EstimatedTTFT{
		Seconds:    p.ledgerSeconds(eid) + own,
		OwnSeconds: own,
	}
}

// estimatedTTFTSeconds returns the TTFT estimate for a request with
// inputTokens prompt tokens on endpoint: remaining prefill time from the ledger
// plus the request's own tau(u, c) (and any off-GPU restore), or the
// scoreboard's sequence-slot projection when scoreboard is configured, plus any
// post-prefill handoff latency.
func (p *InFlightLoadProducer) estimatedTTFTSeconds(endpoint fwksched.Endpoint, inputTokens int64) float64 {
	return p.estimatedTTFT(endpoint, inputTokens).Seconds
}

// predictedOutputTokens returns the token estimator's output length for
// request, clamped to at least 1.
func (p *InFlightLoadProducer) predictedOutputTokens(request *fwksched.InferenceRequest) float64 {
	return float64(max(p.tokenEstimator.EstimateOutputFromRequest(request), 1))
}

// clientMaxOutputTokens returns the client's positive max_tokens cap, or 0
// when unset.
func clientMaxOutputTokens(request *fwksched.InferenceRequest) float64 {
	if request == nil || request.Body == nil || request.Body.MaxOutputTokens == nil || *request.Body.MaxOutputTokens <= 0 {
		return 0
	}
	return float64(*request.Body.MaxOutputTokens)
}

// decodeSlotStateKey holds a request's decodeSlotEntry in PluginState.
const decodeSlotStateKey fwkplugin.StateKey = "ttft-estimator-decode-slot"

// decodeSlotEntry releases a request's sequence slot in its exact ledger on
// end of stream, disconnect, or janitor eviction, and tracks its geometric
// watermark for intermediate streaming TPOT updates.
type decodeSlotEntry struct {
	ledger     *ttftLedger
	requestID  string
	nextSample atomic.Int64
}

var _ fwkplugin.EvictableStateData = (*decodeSlotEntry)(nil)

// Clone implements [fwkplugin.StateData].
func (e *decodeSlotEntry) Clone() fwkplugin.StateData {
	if e == nil {
		return nil
	}
	cp := &decodeSlotEntry{
		ledger:    e.ledger,
		requestID: e.requestID,
	}
	cp.nextSample.Store(e.nextSample.Load())
	return cp
}

// OnEvicted implements [fwkplugin.EvictableStateData].
func (e *decodeSlotEntry) OnEvicted(_ string, _ fwkplugin.StateKey) {
	if e.ledger != nil {
		e.ledger.endDecode(e.requestID)
	}
}

// observeDecodeProgress folds an intermediate streaming TPOT sample at
// geometric event watermarks (16, 32, 64, ...) once at least
// minStreamingTPOTElapsed has elapsed since the first chunk, so poolTPOT
// converges quickly on cold long-decode surges without per-chunk ledger lock
// contention.
func (p *InFlightLoadProducer) observeDecodeProgress(requestID string, streamedEvents int) {
	if p.scoreboard == nil || streamedEvents < initialStreamingTPOTSampleEvents {
		return
	}
	e, err := fwkplugin.ReadPluginStateKey[*decodeSlotEntry](p.PluginState, requestID, decodeSlotStateKey)
	if err != nil || e.ledger == nil {
		return
	}
	next := e.nextSample.Load()
	if next <= 0 || int64(streamedEvents) < next {
		return
	}
	now := p.now()
	first, active, ok := e.ledger.decodeInfo(requestID)
	if !ok || now.Sub(first) < minStreamingTPOTElapsed {
		return
	}
	newNext := next
	for newNext <= int64(streamedEvents) {
		newNext *= 2
	}
	if !e.nextSample.CompareAndSwap(next, newNext) {
		return
	}
	p.scoreboard.observeTPOTWithActive(first, now, streamedEvents, active)
}

// observeDecodeEnd folds a completed request's decode rate and active batch
// size into the pool-wide TPOT EMAs before PluginState.Delete releases its slot.
func (p *InFlightLoadProducer) observeDecodeEnd(requestID string, completionTokens int) {
	if p.scoreboard == nil {
		return
	}
	e, err := fwkplugin.ReadPluginStateKey[*decodeSlotEntry](p.PluginState, requestID, decodeSlotStateKey)
	if err != nil || e.ledger == nil {
		return
	}
	if first, active, ok := e.ledger.decodeInfo(requestID); ok {
		p.scoreboard.observeTPOTWithActive(first, p.now(), completionTokens, active)
	}
}

// reconcileEngineQueue applies the endpoint's latest scraped queue and KV-cache
// metrics to its ledger when startTime is engineQueue. Scrapes older than
// maxScrapeAge or already applied are skipped.
func (p *InFlightLoadProducer) reconcileEngineQueue(endpoint fwksched.Endpoint) {
	if !p.engineQueue || p.ttftEstimator == nil {
		return
	}
	m := endpoint.GetMetrics()
	if !m.Updated() {
		return
	}
	now := p.now()
	if now.Sub(m.UpdateTime) > p.maxScrapeAge {
		engineQueueScrapes.WithLabelValues(p.typedName.Name, "stale").Inc()
		return
	}
	eid := endpoint.GetMetadata().ID.String()
	l := p.ledgers.get(eid)
	// When scoreboard tracking is active, pass decoding = -1 so reconcileWithKV
	// reads len(l.decoding) atomically under l.mu instead of subtracting across
	// separate locks.
	decoding := -1
	if p.scoreboard == nil {
		decoding = int(nonNeg(p.requestTracker.get(eid) - int64(l.len())))
	}
	if !l.reconcileWithKV(m.UpdateTime, m.WaitingQueueSize, m.RunningRequestsSize, decoding, m.KVCacheUsagePercent, p.transitDelay, now) {
		return
	}
	engineQueueScrapes.WithLabelValues(p.typedName.Name, "applied").Inc()
	name, namespace := splitNamespacedName(eid)
	engineQueueExternalWaiting.WithLabelValues(name, namespace, p.typedName.Name).Set(float64(l.queueState().external))
}

// recordTTFTDispatch updates the endpoint's prefill ledger (when ttftEstimator
// is configured) and records dispatch-time prediction inputs (when
// ttftPredictionMetrics is configured). preAddTokens is the endpoint's
// in-flight token count before this request's contribution was added.
func (p *InFlightLoadProducer) recordTTFTDispatch(request *fwksched.InferenceRequest, endpoint fwksched.Endpoint,
	preAddTokens, inputTokens int64,
) {
	eid := endpoint.GetMetadata().ID.String()
	now := p.now()
	uncachedPrompt := uncachedInputTokens(endpoint, inputTokens, p.prefixMatchInfoDK)
	promptTokens := nonNeg(inputTokens)

	var pwlLedgerBacklog, pwlOwn float64
	if p.ttftEstimator != nil {
		workSeconds := p.prefillWorkSeconds(endpoint, uncachedPrompt, promptTokens)
		pwlOwn = workSeconds + p.handoffSeconds(promptTokens)
		ownNanos := time.Duration(workSeconds * float64(time.Second))
		ledger := p.ledgers.get(eid)
		if p.scoreboard != nil {
			out := p.predictedOutputTokens(request)
			pwlLedgerBacklog = (ledger.project(now, ownNanos).ttft - ownNanos).Seconds()
			ledger.addWithOutputCap(request.RequestID, now, ownNanos, out, clientMaxOutputTokens(request))
			slotEntry := &decodeSlotEntry{
				ledger:    ledger,
				requestID: request.RequestID,
			}
			slotEntry.nextSample.Store(initialStreamingTPOTSampleEvents)
			p.PluginState.Write(request.RequestID, decodeSlotStateKey, slotEntry)
		} else {
			pwlLedgerBacklog = ledger.add(request.RequestID, now, ownNanos).Seconds()
		}
		p.PluginState.Write(request.RequestID, prefillLedgerStateKey, &prefillLedgerEntry{
			ledger:    ledger,
			requestID: request.RequestID,
		})
	}

	if p.ttftPrediction != nil {
		d := &ttftDispatch{
			endpointID:              eid,
			inFlightTokens:          nonNeg(preAddTokens),
			uncachedPromptTokens:    uncachedPrompt,
			predictedCachedTokens:   predictedCachedTokens(endpoint, p.prefixMatchInfoDK),
			promptTokens:            promptTokens,
			dispatchedAt:            now,
			pwlLedgerBacklogSeconds: pwlLedgerBacklog,
			pwlOwnSeconds:           pwlOwn,
		}
		p.PluginState.Write(request.RequestID, ttftPredictionStateKey, d)
	}
}

// observeTTFT updates the prefill ledger on the first response chunk and
// records TTFT prediction metrics when enabled.
//
// For non-streaming responses (endOfStream && !streaming), ResponseBody fires
// once at end of decode rather than first token, so the ledger entry is removed
// without shifting queued prefill floors or advancing lastFirstToken.
func (p *InFlightLoadProducer) observeTTFT(ctx context.Context, requestID string, endOfStream, streaming bool) {
	now := p.now()
	if p.ttftEstimator != nil {
		if entry, err := fwkplugin.ReadPluginStateKey[*prefillLedgerEntry](p.PluginState, requestID, prefillLedgerStateKey); err == nil && entry.ledger != nil {
			if endOfStream && !streaming {
				entry.ledger.remove(requestID)
			} else {
				entry.ledger.firstToken(requestID, now)
			}
			p.PluginState.DeleteKey(requestID, prefillLedgerStateKey)
		}
	}

	if p.ttftPrediction == nil {
		return
	}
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

	observed := now.Sub(dispatch.dispatchedAt).Seconds()
	if observed < 0 {
		observed = 0
	}
	promptBucket := promptTokensBucket(dispatch.promptTokens)
	var (
		estBuf [3]struct {
			name      string
			predicted float64
		}
		estimators              = estBuf[:0]
		predInFlight            float64
		predInFlightPlusRequest float64
		predPWLLedger           float64
	)
	if r := p.ttftPrediction.PeakPrefillThroughput; r > 0 {
		predInFlight = float64(dispatch.inFlightTokens) / r
		predInFlightPlusRequest = float64(dispatch.inFlightTokens+dispatch.uncachedPromptTokens) / r
		estimators = append(estimators,
			struct {
				name      string
				predicted float64
			}{estimatorInFlight, predInFlight},
			struct {
				name      string
				predicted float64
			}{estimatorInFlightPlusRequest, predInFlightPlusRequest},
		)
	}
	if p.ttftEstimator != nil {
		predPWLLedger = dispatch.pwlLedgerBacklogSeconds + dispatch.pwlOwnSeconds
		estimators = append(estimators, struct {
			name      string
			predicted float64
		}{estimatorPWLLedger, predPWLLedger})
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
			"predictedInFlightSeconds", predInFlight,
			"predictedInFlightPlusRequestSeconds", predInFlightPlusRequest,
			"predictedPWLLedgerSeconds", predPWLLedger,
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

// ttftTrackingEnabled reports whether either TTFT prediction metrics or the
// TTFT estimator is configured.
func (p *InFlightLoadProducer) ttftTrackingEnabled() bool {
	return p.ttftPrediction != nil || p.ttftEstimator != nil
}
