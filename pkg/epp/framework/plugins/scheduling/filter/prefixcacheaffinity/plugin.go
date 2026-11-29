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

// Package prefixcacheaffinity provides a probabilistic filter that narrows
// candidates to "sticky" endpoints (those with high prefix cache scores).
// Can be instantiated multiple times with different thresholds (e.g., 0.99
// for global gate, 0.80 for within-tier gate).
package prefixcacheaffinity

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand"

	"go.opentelemetry.io/otel/trace"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrlatency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/latency"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	schedplugins "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling"
)

const (
	PluginType = "prefix-cache-affinity-filter"
)

var (
	_ fwksched.Filter  = &Plugin{}
	_ fwkrh.PreRequest = &pairedPlugin{}
)

// TTFTSource selects the per-endpoint TTFT signal used by the load gate. The
// choice also determines which producer attribute the filter consumes.
type TTFTSource string

// TTFTEstimate selects the method of estimation for the TTFT per-endpoint with
// the prefillThroughput source.
type TTFTEstimate string

const (
	// TTFTSourceLatencyPredictor reads predicted TTFT from LatencyPredictionInfo
	// (produced by the predicted-latency-producer).
	TTFTSourceLatencyPredictor TTFTSource = "latencyPredictor"
	// TTFTSourcePrefillThroughput estimates TTFT from in-flight tokens and
	// PeakPrefillThroughput, reading InFlightLoad (produced by the
	// in-flight-load-producer).
	TTFTSourcePrefillThroughput TTFTSource = "prefillThroughput"
	// TTFTSourceEstimatedTTFT reads EstimatedTTFT (produced by the
	// inflight-load-producer when ttftEstimator.publishEstimatedTTFT is true),
	// enabling pairwise cache-savings, decode-externality, and queue-wait
	// relative gating.
	TTFTSourceEstimatedTTFT TTFTSource = "estimatedTTFT"
)

const (
	// TTFTEstimateBackLog estimates TTFT only from the endpoint's current load (InFlightLoad).
	TTFTEstimateBackLog TTFTEstimate = "backlog"
	// TTFTEstimateFull estimates TTFT from the endpoint's current load (InFlightLoad) plus the
	// request impact (uncachedRequestTokens).
	TTFTEstimateFull TTFTEstimate = "full"
)

// minCompletionsPerSecond is the lowest completion rate assumed for an endpoint
// with queued requests, so that an endpoint that finished nothing in the
// inflight-load-producer's window still gets a finite queue wait.
const minCompletionsPerSecond = 1.0 / 30

type Config struct {
	// AffinityThreshold is the prefix cache score threshold. Endpoints with
	// score >= this value are considered "sticky" (prompt is cached). Default: 0.80.
	AffinityThreshold float64 `json:"affinityThreshold,omitempty"`

	// AffinityMargin, when > 0, anchors the sticky cutoff within this margin of
	// the best endpoint's prefix cache score whenever at least one endpoint
	// meets AffinityThreshold:
	//   effectiveThreshold = max(affinityThreshold, maxScore - affinityMargin)
	// Lower-hit partial matches (for example, a shared system-prompt sibling
	// when a full-history endpoint exists) are demoted out of the sticky set so
	// the TTFT load gate evaluates them. Range: [0, 1]. Default: 0.
	AffinityMargin float64 `json:"affinityMargin,omitempty"`

	// ExplorationProbability is the probability of skipping the gate entirely,
	// keeping all endpoints for exploration. Range: [0, 1]. Default: 0.
	ExplorationProbability float64 `json:"explorationProbability,omitempty"`

	// MaxTTFTPenaltyMs is the max TTFT penalty (ms) before breaking stickiness.
	// If the best sticky endpoint's TTFT exceeds the best non-sticky endpoint's
	// TTFT by more than this value, all endpoints are kept. Set to 0 to always
	// stick (unless MaxTTFTRelativePenalty is set). Default: 5000.
	MaxTTFTPenaltyMs float64 `json:"maxTTFTPenaltyMs,omitempty"`

	// MaxTTFTRelativePenalty, when > 0, scales the TTFT penalty threshold with
	// the non-sticky endpoint's queue wait (when own prefill time is available
	// via EstimatedTTFT) or total TTFT otherwise:
	//   effectiveMaxPenalty = max(maxTTFTPenaltyMs, maxTTFTRelativePenalty * waitMs)
	// Keeps a tight floor when an unloaded sibling exists while preventing
	// prefix-cache thrashing on small prediction noise when all endpoints are
	// symmetrically queued. Must be finite and >= 0; 0 (default) disables it.
	MaxTTFTRelativePenalty float64 `json:"maxTTFTRelativePenalty,omitempty"`

	// CacheSavingsPenaltyFactor (beta), when > 0, requires breaking stickiness
	// from best sticky endpoint s* to a non-sticky endpoint n to beat
	//   (beta + alpha * B_n) * max(own(n) - own(s*), 0)
	// where own is the request's unloaded prefill time from EstimatedTTFT and
	// B_n is the active decoding batch size on endpoint n. Evaluated pairwise
	// per non-sticky endpoint so passing partial-hit siblings do not leak
	// failing cold endpoints. Must be finite and >= 0; 0 (default) disables it.
	CacheSavingsPenaltyFactor float64 `json:"cacheSavingsPenaltyFactor,omitempty"`

	// DecodeExternalityFactor (alpha), when > 0, prices the decode-stall
	// externality imposed on the B_n active decoding sequences on non-sticky
	// endpoint n when spilling uncached prefill work Delta_tau = max(own(n) -
	// own(s*), 0) onto it. Must be finite and >= 0; 0 (default) disables it.
	DecodeExternalityFactor float64 `json:"decodeExternalityFactor,omitempty"`

	// TTFTSource selects where the load gate reads per-endpoint TTFT from.
	// TTFTSourcePrefillThroughput (default) estimates it from in-flight tokens and
	// PeakPrefillThroughput; TTFTSourceLatencyPredictor reads predicted TTFT from
	// the latency predictor; TTFTSourceEstimatedTTFT reads EstimatedTTFT from
	// inflight-load-producer.
	TTFTSource TTFTSource `json:"ttftSource,omitempty"`

	// PeakPrefillThroughput is the peak prefill throughput in tokens/sec, used to
	// estimate TTFT from in-flight tokens when TTFTSource is prefillThroughput:
	//   TTFT_ms = inFlightTokens / PeakPrefillThroughput * 1000
	// (tokens / (tokens/sec) * 1000 = ms). Default: 15928.
	PeakPrefillThroughput float64 `json:"peakPrefillThroughput,omitempty"`

	// TTFTEstimate selects how to compute the TTFT when the source is set to prefillThroughput.
	// TTFTEstimateFull (default) accounts for inFlightTokens, the request's uncached tokens,
	// and queue wait; TTFTEstimateBackLog accounts only for inFlightTokens.
	TTFTEstimate TTFTEstimate `json:"ttftEstimate,omitempty"`

	// MaxNumSeqs is the model server's limit on running requests (vLLM
	// max_num_seqs). With TTFTEstimateFull, a value > 0 adds the wait for a
	// running slot for the EPP's in-flight requests beyond it; 0 leaves it out.
	MaxNumSeqs int `json:"maxNumSeqs,omitempty"`

	// QueueWaitKVCacheThreshold is the KV cache usage, in [0, 1], at or above which
	// an endpoint's waiting requests wait for KV cache. With TTFTEstimateFull, a
	// value > 0 adds their wait to the estimate; 0 leaves it out. Default: 0.95.
	QueueWaitKVCacheThreshold float64 `json:"queueWaitKVCacheThreshold,omitempty"`

	// MaxColdKVCacheUsage is the KV cache usage ceiling, in [0, 1], for non-sticky
	// endpoints considered by the TTFT load gate. Non-sticky endpoints at or above
	// this usage are excluded from spillover; when none remain below it, stickiness
	// is kept. Set to 0 to disable. Default: 0.85.
	MaxColdKVCacheUsage float64 `json:"maxColdKVCacheUsage,omitempty"`

	PrefixMatchInfoProducerName       string `json:"prefixMatchInfoProducerName,omitempty"`
	LatencyPredictionInfoProducerName string `json:"latencyPredictionInfoProducerName,omitempty"`
	InFlightLoadProducerName          string `json:"inFlightLoadProducerName,omitempty"`

	// P2PSourceProducerName names the p2p-source-producer whose decision for
	// each request is paired with this filter's outcome in
	// llm_d_epp_prefix_cache_affinity_filter_p2p_decisions_total. Empty disables
	// the pairing.
	P2PSourceProducerName string `json:"p2pSourceProducerName,omitempty"`
}

var DefaultConfig = Config{
	AffinityThreshold:      0.80,
	ExplorationProbability: 0,
	MaxTTFTPenaltyMs:       5000,
	TTFTSource:             TTFTSourcePrefillThroughput,

	// Calibrated for Qwen 32B on 2x H100 80GB (TP=2), vLLM 0.19; see README.
	PeakPrefillThroughput:     15928,
	TTFTEstimate:              TTFTEstimateFull,
	QueueWaitKVCacheThreshold: 0.95,
	MaxColdKVCacheUsage:       0.85,
}

type Plugin struct {
	typedName                    fwkplugin.TypedName
	config                       Config
	prefixMatchDataKey           fwkplugin.DataKey
	latencyPredictionInfoDataKey fwkplugin.DataKey
	inFlightLoadDataKey          fwkplugin.DataKey
	estimatedTTFTDataKey         fwkplugin.DataKey
	outcomeDataKey               fwkplugin.DataKey
	p2pDecisionDataKey           fwkplugin.DataKey
	uncachedRequestDataKey       fwkplugin.DataKey
}

// pairedPlugin is the filter with p2pSourceProducerName set. Only it implements
// PreRequest, so an unpaired filter adds no per-request hook.
type pairedPlugin struct {
	*Plugin
}

func outcomeKey(name string) fwkplugin.DataKey {
	return fwkplugin.NewDataKey("affinity-outcome", PluginType).WithNonEmptyProducerName(name)
}

// Decision returns the affinity decision for a named filter in the profile.
func Decision(request *fwksched.InferenceRequest, name string) string {
	outcome, _ := fwksched.ReadRequestAttribute[affinityOutcome](request, outcomeKey(name))
	return string(outcome)
}

type affinityOutcome string

func Factory(name string, rawParameters *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
	config := DefaultConfig
	if rawParameters != nil {
		if err := rawParameters.Decode(&config); err != nil {
			return nil, fmt.Errorf("failed to unmarshal config: %w", err)
		}
	}
	if err := config.validate(); err != nil {
		return nil, fmt.Errorf("invalid config: %w", err)
	}
	if handle != nil {
		if err := registerMetrics(handle.Metrics()); err != nil {
			return nil, err
		}
	}
	p := &Plugin{
		typedName:                    fwkplugin.TypedName{Type: PluginType, Name: name},
		config:                       config,
		prefixMatchDataKey:           attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(config.PrefixMatchInfoProducerName),
		latencyPredictionInfoDataKey: attrlatency.LatencyPredictionInfoDataKey.WithNonEmptyProducerName(config.LatencyPredictionInfoProducerName),
		inFlightLoadDataKey:          attrconcurrency.InFlightLoadDataKey.WithNonEmptyProducerName(config.InFlightLoadProducerName),
		estimatedTTFTDataKey:         attrconcurrency.EstimatedTTFTDataKey.WithNonEmptyProducerName(config.InFlightLoadProducerName),
		outcomeDataKey:               outcomeKey(name),
		p2pDecisionDataKey:           attrprefix.P2PSourceDecisionDataKey.WithNonEmptyProducerName(config.P2PSourceProducerName),
		uncachedRequestDataKey:       attrconcurrency.UncachedRequestTokensDataKey.WithNonEmptyProducerName(config.InFlightLoadProducerName),
	}
	if p.pairsP2P() {
		return &pairedPlugin{Plugin: p}, nil
	}
	return p, nil
}

func (c *Config) validate() error {
	if c.AffinityThreshold < 0 || c.AffinityThreshold > 1.0 {
		return fmt.Errorf("affinityThreshold must be in [0, 1], got %f", c.AffinityThreshold)
	}
	if c.AffinityMargin < 0 || c.AffinityMargin > 1.0 || math.IsNaN(c.AffinityMargin) {
		return fmt.Errorf("affinityMargin must be in [0, 1], got %f", c.AffinityMargin)
	}
	if c.ExplorationProbability < 0 || c.ExplorationProbability > 1.0 {
		return fmt.Errorf("explorationProbability must be in [0, 1], got %f", c.ExplorationProbability)
	}
	if c.MaxTTFTPenaltyMs < 0 {
		return fmt.Errorf("maxTTFTPenaltyMs must be >= 0, got %f", c.MaxTTFTPenaltyMs)
	}
	if c.MaxTTFTRelativePenalty < 0 || math.IsNaN(c.MaxTTFTRelativePenalty) || math.IsInf(c.MaxTTFTRelativePenalty, 0) {
		return fmt.Errorf("maxTTFTRelativePenalty must be finite and >= 0, got %f", c.MaxTTFTRelativePenalty)
	}
	if c.CacheSavingsPenaltyFactor < 0 || math.IsNaN(c.CacheSavingsPenaltyFactor) || math.IsInf(c.CacheSavingsPenaltyFactor, 0) {
		return fmt.Errorf("cacheSavingsPenaltyFactor must be finite and >= 0, got %f", c.CacheSavingsPenaltyFactor)
	}
	if c.DecodeExternalityFactor < 0 || math.IsNaN(c.DecodeExternalityFactor) || math.IsInf(c.DecodeExternalityFactor, 0) {
		return fmt.Errorf("decodeExternalityFactor must be finite and >= 0, got %f", c.DecodeExternalityFactor)
	}
	if c.PeakPrefillThroughput < 0 {
		return fmt.Errorf("peakPrefillThroughput must be >= 0, got %f", c.PeakPrefillThroughput)
	}
	switch c.TTFTSource {
	case TTFTSourceLatencyPredictor, TTFTSourcePrefillThroughput, TTFTSourceEstimatedTTFT:
	default:
		return fmt.Errorf("ttftSource must be %q, %q, or %q, got %q", TTFTSourceLatencyPredictor, TTFTSourcePrefillThroughput, TTFTSourceEstimatedTTFT, c.TTFTSource)
	}
	switch c.TTFTEstimate {
	case TTFTEstimateBackLog, TTFTEstimateFull:
	default:
		return fmt.Errorf("ttftEstimate must be %q or %q, got %q", TTFTEstimateBackLog, TTFTEstimateFull, c.TTFTEstimate)
	}
	if c.MaxNumSeqs < 0 {
		return fmt.Errorf("maxNumSeqs must be >= 0, got %d", c.MaxNumSeqs)
	}
	if c.QueueWaitKVCacheThreshold < 0 || c.QueueWaitKVCacheThreshold > 1.0 {
		return fmt.Errorf("queueWaitKVCacheThreshold must be in [0, 1], got %f", c.QueueWaitKVCacheThreshold)
	}
	if c.MaxColdKVCacheUsage < 0 || c.MaxColdKVCacheUsage > 1.0 {
		return fmt.Errorf("maxColdKVCacheUsage must be in [0, 1], got %f", c.MaxColdKVCacheUsage)
	}
	if c.TTFTSource == TTFTSourcePrefillThroughput && c.loadGateEnabled() && c.PeakPrefillThroughput == 0 {
		return errors.New("peakPrefillThroughput must be > 0 when ttftSource is prefillThroughput")
	}
	return nil
}

func (c *Config) loadGateEnabled() bool {
	return c.MaxTTFTPenaltyMs > 0 || c.MaxTTFTRelativePenalty > 0 || c.cacheCostGateEnabled()
}

func (c *Config) cacheCostGateEnabled() bool {
	return c.CacheSavingsPenaltyFactor > 0 || c.DecodeExternalityFactor > 0
}

func (c *Config) usesEstimatedTTFT() bool {
	return c.TTFTSource == TTFTSourceEstimatedTTFT
}

// usesLatencyPredictor reports whether the load gate sources TTFT from the
// latency predictor. Throughput is the default; only an explicit
// latencyPredictor selects the predictor.
func (c *Config) usesLatencyPredictor() bool {
	return c.TTFTSource == TTFTSourceLatencyPredictor
}

func (c *Config) usesFullEstimate() bool {
	return c.TTFTEstimate == TTFTEstimateFull
}

func (p *Plugin) TypedName() fwkplugin.TypedName {
	return p.typedName
}

func (p *Plugin) Filter(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	logger := log.FromContext(ctx)

	_, span := tracing.Tracer(schedplugins.TracerScope).Start(ctx, "filter_prefix_cache_affinity",
		trace.WithSpanKind(trace.SpanKindInternal),
	)
	defer span.End()

	span.SetAttributes(
		semconv.LLMDEPPFilterCandidateEndpoints(len(endpoints)),
		semconv.LLMDEPPFilterAffinityThreshold(p.config.AffinityThreshold),
	)
	if request != nil {
		if request.TargetModel != "" {
			span.SetAttributes(semconv.GenAIRequestModel(request.TargetModel))
		}
		if clientRequestID := request.Headers[reqcommon.RequestIDHeaderKey]; clientRequestID != "" {
			span.SetAttributes(semconv.GenAIRequestID(clientRequestID))
		}
	}

	if len(endpoints) <= 1 || p.config.AffinityThreshold <= 0 {
		p.decide(request, span, outcomeNotApplicable)
		return endpoints
	}

	// Exploration: skip the gate with configured probability.
	if rand.Float64() < p.config.ExplorationProbability { //#nosec G404 -- exploration sampling, not security-sensitive
		logger.V(logutil.DEBUG).Info("PrefixCacheAffinityFilter: exploration skip, keeping all",
			"affinityThreshold", p.config.AffinityThreshold, "total", len(endpoints))
		p.decide(request, span, outcomeExploration)
		return endpoints
	}

	// Find sticky and non-sticky endpoints. When AffinityMargin > 0 and at least
	// one endpoint meets AffinityThreshold, raise the sticky cutoff to
	// max(AffinityThreshold, maxScore - AffinityMargin) so lower-hit partial
	// matches are evaluated by the TTFT load gate.
	scores := make([]float64, len(endpoints))
	maxScore := 0.0
	for i, ep := range endpoints {
		scores[i] = p.prefixCacheScore(ep)
		if scores[i] > maxScore {
			maxScore = scores[i]
		}
	}
	effectiveThreshold := p.config.AffinityThreshold
	if p.config.AffinityMargin > 0 && maxScore >= effectiveThreshold {
		if marginThreshold := maxScore - p.config.AffinityMargin; marginThreshold > effectiveThreshold {
			effectiveThreshold = marginThreshold
		}
	}

	var sticky, nonSticky []fwksched.Endpoint
	for i, ep := range endpoints {
		if scores[i] >= effectiveThreshold {
			sticky = append(sticky, ep)
		} else {
			nonSticky = append(nonSticky, ep)
		}
	}

	span.SetAttributes(semconv.LLMDEPPFilterStickyEndpoints(len(sticky)))

	// No sticky endpoints found, keep all.
	if len(sticky) == 0 {
		logger.V(logutil.DEBUG).Info("PrefixCacheAffinityFilter: no sticky endpoints",
			"affinityThreshold", p.config.AffinityThreshold, "total", len(endpoints))
		p.decide(request, span, OutcomeNoMatch)
		return endpoints
	}

	// TTFT load gate: break stickiness if sticky endpoints are too slow.
	if p.config.loadGateEnabled() && len(nonSticky) > 0 {
		eligibleNonSticky := p.eligibleColdTargets(nonSticky)
		guarded := len(eligibleNonSticky) == 0
		targets := eligibleNonSticky
		if guarded {
			// Every non-sticky endpoint is at or above MaxColdKVCacheUsage, so the
			// sticky set is kept. Evaluate the gate against all non-sticky endpoints
			// to record when it would otherwise have broken stickiness.
			targets = nonSticky
		}
		if p.config.usesEstimatedTTFT() || p.config.cacheCostGateEnabled() {
			bestSticky, minNonStickyTTFT, passed, stickyOk, nonStickyOk := p.evalPairwiseGate(sticky, targets)
			if !stickyOk || !nonStickyOk {
				if !guarded {
					logger.V(logutil.DEBUG).Info("PrefixCacheAffinityFilter: TTFT load gate skipped, missing signal",
						"stickyObserved", stickyOk, "nonStickyObserved", nonStickyOk)
					p.decide(request, span, outcomeMissingSignal)
					return endpoints
				}
			} else {
				recordTTFTPenalty(span, bestSticky.ttftMs, minNonStickyTTFT, bestSticky.ttftMs-minNonStickyTTFT)
				if len(passed) > 0 {
					if guarded {
						logger.V(logutil.DEBUG).Info("PrefixCacheAffinityFilter: TTFT load gate break suppressed by maxColdKVCacheUsage",
							"bestStickyTTFT", bestSticky.ttftMs, "bestNonStickyTTFT", minNonStickyTTFT,
							"penalty", bestSticky.ttftMs-minNonStickyTTFT, "passedNonSticky", len(passed))
						p.decide(request, span, outcomeColdTargetGuard)
						return sticky
					}
					logger.V(logutil.DEBUG).Info("PrefixCacheAffinityFilter: pairwise TTFT load gate broken",
						"bestStickyTTFT", bestSticky.ttftMs, "bestNonStickyTTFT", minNonStickyTTFT,
						"sticky", len(sticky), "passedNonSticky", len(passed), "total", len(endpoints))
					p.decide(request, span, OutcomeLoadOverride)
					result := make([]fwksched.Endpoint, 0, len(sticky)+len(passed))
					result = append(result, sticky...)
					result = append(result, passed...)
					return result
				}
			}
		} else {
			bestStickyTTFT, stickyOk := p.bestTTFT(sticky)
			bestNonStickyTTFT, nonStickyOk := p.bestTTFT(targets)
			if !stickyOk || !nonStickyOk {
				if !guarded {
					logger.V(logutil.DEBUG).Info("PrefixCacheAffinityFilter: TTFT load gate skipped, missing signal",
						"stickyObserved", stickyOk, "nonStickyObserved", nonStickyOk)
					p.decide(request, span, outcomeMissingSignal)
					return endpoints
				}
			} else {
				penalty := bestStickyTTFT - bestNonStickyTTFT
				recordTTFTPenalty(span, bestStickyTTFT, bestNonStickyTTFT, penalty)
				maxPenalty := p.scalarMaxPenalty(bestNonStickyTTFT)
				if penalty > maxPenalty {
					if guarded {
						logger.V(logutil.DEBUG).Info("PrefixCacheAffinityFilter: TTFT load gate break suppressed by maxColdKVCacheUsage",
							"bestStickyTTFT", bestStickyTTFT, "bestNonStickyTTFT", bestNonStickyTTFT,
							"penalty", penalty, "maxPenalty", maxPenalty)
						p.decide(request, span, outcomeColdTargetGuard)
						return sticky
					}
					logger.V(logutil.DEBUG).Info("PrefixCacheAffinityFilter: TTFT load gate broken",
						"bestStickyTTFT", bestStickyTTFT, "bestNonStickyTTFT", bestNonStickyTTFT,
						"penalty", penalty, "maxPenalty", maxPenalty)
					p.decide(request, span, OutcomeLoadOverride)
					if len(eligibleNonSticky) == len(nonSticky) {
						return endpoints
					}
					kept := make([]fwksched.Endpoint, 0, len(sticky)+len(eligibleNonSticky))
					kept = append(kept, sticky...)
					kept = append(kept, eligibleNonSticky...)
					return kept
				}
			}
		}
	}

	logger.V(logutil.DEBUG).Info("PrefixCacheAffinityFilter: narrowed to sticky",
		"affinityThreshold", p.config.AffinityThreshold, "effectiveThreshold", effectiveThreshold,
		"sticky", len(sticky), "total", len(endpoints))
	p.decide(request, span, OutcomeSticky)
	return sticky
}

// decide records the outcome. A repeat call for the same
// request (the instance runs in several scheduling profiles) stores
// outcomeMultiple.
func (p *Plugin) decide(request *fwksched.InferenceRequest, span trace.Span, outcome string) {
	recordDecision(p.typedName.Name, outcome)
	span.SetAttributes(semconv.LLMDEPPFilterDecision(outcome))
	if request == nil {
		return
	}
	if _, decided := fwksched.ReadRequestAttribute[affinityOutcome](request, p.outcomeDataKey); decided {
		outcome = outcomeMultiple
	}
	request.PutAttribute(p.outcomeDataKey, affinityOutcome(outcome))
}

func (p *Plugin) pairsP2P() bool {
	return p.config.P2PSourceProducerName != ""
}

func (p *Plugin) Consumes() fwkplugin.DataDependencies {
	required := map[fwkplugin.DataKey]any{
		p.prefixMatchDataKey: attrprefix.PrefixCacheMatchInfo{},
	}
	var optional map[fwkplugin.DataKey]any
	if p.config.loadGateEnabled() {
		switch p.config.TTFTSource {
		case TTFTSourceEstimatedTTFT:
			required[p.estimatedTTFTDataKey] = attrconcurrency.EstimatedTTFT{}
		case TTFTSourceLatencyPredictor:
			required[p.latencyPredictionInfoDataKey] = attrlatency.LatencyPredictionInfo{}
			if p.config.cacheCostGateEnabled() {
				if optional == nil {
					optional = make(map[fwkplugin.DataKey]any, 1)
				}
				optional[p.estimatedTTFTDataKey] = attrconcurrency.EstimatedTTFT{}
			}
		default:
			required[p.inFlightLoadDataKey] = attrconcurrency.InFlightLoad{}
			if p.config.usesFullEstimate() {
				required[p.uncachedRequestDataKey] = attrconcurrency.UncachedRequestTokens{}
				if p.config.QueueWaitKVCacheThreshold > 0 {
					optional = map[fwkplugin.DataKey]any{attrmetrics.DeferredQueueSizeDataKey: attrmetrics.ScalarMetricValue(0)}
				}
			}
			if p.config.cacheCostGateEnabled() {
				if optional == nil {
					optional = make(map[fwkplugin.DataKey]any, 1)
				}
				optional[p.estimatedTTFTDataKey] = attrconcurrency.EstimatedTTFT{}
			}
		}
	}
	return fwkplugin.DataDependencies{Required: required, Optional: optional}
}

// Consumes adds the p2p-source-producer's decision as optional: the filter
// routes the same without that producer, and the declared read orders the
// producer's PreRequest before this one.
func (p *pairedPlugin) Consumes() fwkplugin.DataDependencies {
	deps := p.Plugin.Consumes()
	if deps.Optional == nil {
		deps.Optional = make(map[fwkplugin.DataKey]any, 1)
	}
	deps.Optional[p.p2pDecisionDataKey] = attrprefix.P2PSourceDecision{}
	return deps
}

// Produces declares the decision for each filter instance.
func (p *Plugin) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{p.outcomeDataKey: affinityOutcome("")}
}

// PreRequest pairs the outcome Filter stored for the request with the
// p2p-source-producer's decision. A request this instance did not filter is
// not counted.
func (p *pairedPlugin) PreRequest(_ context.Context, request *fwksched.InferenceRequest, _ *fwksched.SchedulingResult) error {
	if request == nil {
		return nil
	}
	outcome, ok := fwksched.ReadRequestAttribute[affinityOutcome](request, p.outcomeDataKey)
	if !ok {
		return nil
	}
	decision, ok := fwksched.ReadRequestAttribute[attrprefix.P2PSourceDecision](request, p.p2pDecisionDataKey)
	if !ok {
		decision = attrprefix.P2PSourceDecision{Outcome: p2pOutcomeUnreported}
	}
	recordP2PDecision(p.typedName.Name, decision.EndpointRole, string(outcome), decision.Outcome)
	return nil
}

// prefixCacheScore is the share of the prompt's blocks cached on ep, without
// tier weights. MatchBlocks is a weighted sum rounded down, which would keep a
// prompt cached entirely in a lower tier below the threshold; the weights rank
// endpoints in the scorers that run after the filter.
func (p *Plugin) prefixCacheScore(ep fwksched.Endpoint) float64 {
	if raw, ok := ep.Get(p.prefixMatchDataKey); ok {
		info := raw.(*attrprefix.PrefixCacheMatchInfo)
		if info.TotalBlocks() > 0 {
			score := float64(info.CachedBlockCount()) / float64(info.TotalBlocks())
			if !math.IsNaN(score) {
				return score
			}
		}
	}
	return 0
}

// recordTTFTPenalty sets the penalty and the two estimates it is the difference of.
func recordTTFTPenalty(span trace.Span, sticky, nonSticky, penalty float64) {
	if !span.IsRecording() {
		return
	}
	span.SetAttributes(
		semconv.LLMDEPPFilterStickyTTFTMs(sticky),
		semconv.LLMDEPPFilterNonStickyTTFTMs(nonSticky),
		semconv.LLMDEPPFilterTTFTPenaltyMs(penalty),
	)
}

// eligibleColdTargets returns non-sticky endpoints with KV cache usage below
// MaxColdKVCacheUsage. Endpoints without scraped metrics remain eligible.
func (p *Plugin) eligibleColdTargets(nonSticky []fwksched.Endpoint) []fwksched.Endpoint {
	if p.config.MaxColdKVCacheUsage <= 0 {
		return nonSticky
	}
	var eligible []fwksched.Endpoint
	filtered := false
	for i, ep := range nonSticky {
		if metrics := ep.GetMetrics(); metrics != nil && metrics.KVCacheUsagePercent >= p.config.MaxColdKVCacheUsage {
			if !filtered {
				filtered = true
				if i > 0 {
					eligible = make([]fwksched.Endpoint, i, len(nonSticky)-1)
					copy(eligible, nonSticky[:i])
				}
			}
			continue
		}
		if filtered {
			eligible = append(eligible, ep)
		}
	}
	if !filtered {
		return nonSticky
	}
	return eligible
}

type ttftSignal struct {
	ttftMs   float64
	ownMs    float64
	decoding int
	hasOwn   bool
}

// evalPairwiseGate finds the best sticky signal and checks each target
// non-sticky endpoint against the pairwise TTFT and cache-cost thresholds.
func (p *Plugin) evalPairwiseGate(sticky, targets []fwksched.Endpoint) (ttftSignal, float64, []fwksched.Endpoint, bool, bool) {
	bestSticky, stickyOk := p.bestSignal(sticky)
	if !stickyOk {
		return ttftSignal{}, 0, nil, false, false
	}
	minNonStickyTTFT := math.MaxFloat64
	nonStickyOk := false
	var passed []fwksched.Endpoint
	for _, ep := range targets {
		sig, ok := p.endpointSignal(ep)
		if !ok {
			continue
		}
		nonStickyOk = true
		if sig.ttftMs < minNonStickyTTFT {
			minNonStickyTTFT = sig.ttftMs
		}
		if bestSticky.ttftMs-sig.ttftMs > p.pairwiseMaxPenalty(bestSticky, sig) {
			passed = append(passed, ep)
		}
	}
	return bestSticky, minNonStickyTTFT, passed, true, nonStickyOk
}

// pairwiseMaxPenalty returns the effective TTFT penalty threshold (ms) for
// breaking stickiness from bestSticky to non-sticky endpoint sig.
func (p *Plugin) pairwiseMaxPenalty(bestSticky, sig ttftSignal) float64 {
	maxPenalty := p.config.MaxTTFTPenaltyMs
	relBase := math.Max(sig.ttftMs, 0)
	if sig.hasOwn {
		relBase = math.Max(sig.ttftMs-sig.ownMs, 0)
	}
	if relPenalty := p.config.MaxTTFTRelativePenalty * relBase; relPenalty > maxPenalty {
		maxPenalty = relPenalty
	}
	if p.config.cacheCostGateEnabled() && sig.hasOwn && bestSticky.hasOwn {
		deltaTauMs := math.Max(sig.ownMs-bestSticky.ownMs, 0)
		cachePenalty := (p.config.CacheSavingsPenaltyFactor + p.config.DecodeExternalityFactor*float64(max(sig.decoding, 0))) * deltaTauMs
		if cachePenalty > maxPenalty {
			maxPenalty = cachePenalty
		}
	}
	return maxPenalty
}

// scalarMaxPenalty returns the effective TTFT penalty threshold (ms) for the
// scalar load gate given the lowest non-sticky TTFT.
func (p *Plugin) scalarMaxPenalty(bestNonStickyTTFT float64) float64 {
	maxPenalty := p.config.MaxTTFTPenaltyMs
	if relPenalty := p.config.MaxTTFTRelativePenalty * math.Max(bestNonStickyTTFT, 0); relPenalty > maxPenalty {
		maxPenalty = relPenalty
	}
	return maxPenalty
}

// bestSignal returns the lowest-TTFT signal across endpoints.
func (p *Plugin) bestSignal(endpoints []fwksched.Endpoint) (ttftSignal, bool) {
	best := ttftSignal{ttftMs: math.MaxFloat64}
	found := false
	for _, ep := range endpoints {
		if sig, ok := p.endpointSignal(ep); ok && sig.ttftMs < best.ttftMs {
			best = sig
			found = true
		}
	}
	return best, found
}

// endpointSignal returns the endpoint's TTFT signal (ms), along with own
// unloaded prefill time (ms) and active decoding count when EstimatedTTFT is
// available.
func (p *Plugin) endpointSignal(ep fwksched.Endpoint) (ttftSignal, bool) {
	if p.config.usesEstimatedTTFT() {
		est, ok := p.estimatedTTFT(ep)
		if !ok {
			return ttftSignal{}, false
		}
		return ttftSignal{
			ttftMs:   est.Seconds * 1000,
			ownMs:    est.OwnSeconds * 1000,
			decoding: est.Decoding,
			hasOwn:   true,
		}, true
	}
	ttftMs, ok := p.endpointTTFT(ep)
	if !ok || math.IsNaN(ttftMs) || math.IsInf(ttftMs, 0) {
		return ttftSignal{}, false
	}
	sig := ttftSignal{ttftMs: ttftMs}
	if est, ok := p.estimatedTTFT(ep); ok {
		sig.ownMs = est.OwnSeconds * 1000
		sig.decoding = est.Decoding
		sig.hasOwn = true
	}
	return sig, true
}

func (p *Plugin) estimatedTTFT(ep fwksched.Endpoint) (*attrconcurrency.EstimatedTTFT, bool) {
	if raw, ok := ep.Get(p.estimatedTTFTDataKey); ok {
		if est, ok := raw.(*attrconcurrency.EstimatedTTFT); ok && est != nil &&
			!math.IsNaN(est.Seconds) && !math.IsInf(est.Seconds, 0) &&
			!math.IsNaN(est.OwnSeconds) && !math.IsInf(est.OwnSeconds, 0) {
			return est, true
		}
	}
	return nil, false
}

// bestTTFT returns the lowest per-endpoint TTFT (ms) across endpoints.
func (p *Plugin) bestTTFT(endpoints []fwksched.Endpoint) (float64, bool) {
	best := math.MaxFloat64
	found := false
	for _, ep := range endpoints {
		if ttft, ok := p.endpointTTFT(ep); ok && ttft < best {
			best = ttft
			found = true
		}
	}
	return best, found
}

// endpointTTFT returns the predicted TTFT (ms) for an endpoint, either from the
// latency predictor or estimated from in-flight tokens and peak prefill
// throughput. Endpoints missing the required attribute contribute no signal:
// the function returns false and the endpoint is excluded from the bestTTFT calculation.
func (p *Plugin) endpointTTFT(ep fwksched.Endpoint) (float64, bool) {
	if p.config.usesLatencyPredictor() {
		if raw, ok := ep.Get(p.latencyPredictionInfoDataKey); ok {
			info := raw.(*attrlatency.LatencyPredictionInfo)
			return info.TTFT(), true
		}
		return math.MaxFloat64, false
	}
	load, ok := p.inFlightLoad(ep)
	if !ok {
		return 0, false
	}
	if !p.config.usesFullEstimate() {
		return float64(load.Tokens) / p.config.PeakPrefillThroughput * 1000, true
	}
	uncachedTokens, ok := p.uncachedRequestTokens(ep)
	if !ok {
		return 0, false
	}
	queued := p.queuedRequests(ep, load)
	tokens := float64(load.Tokens)
	if queued > 0 && load.PendingRequests > 0 {
		// The queued requests' prefill comes after their wait, which the queue
		// term already covers. Their tokens are taken as the average pending share.
		tokens *= float64(max(load.PendingRequests-queued, 0)) / float64(load.PendingRequests)
	}
	ttft := (tokens + float64(uncachedTokens)) / p.config.PeakPrefillThroughput * 1000
	return ttft + queueWaitMs(load, queued), true
}

// queueWaitMs returns the time (ms) for queued requests to be admitted at the
// endpoint's completion rate. The filter reads CompletionsPerSecond only here.
func queueWaitMs(load *attrconcurrency.InFlightLoad, queued int64) float64 {
	if queued <= 0 {
		return 0
	}
	rate := max(load.CompletionsPerSecond, minCompletionsPerSecond)
	return float64(queued) / rate * 1000
}

// queuedRequests returns the number of requests on the endpoint that wait to be
// admitted: the EPP's in-flight requests beyond MaxNumSeqs, or, when KV cache
// usage is at or above QueueWaitKVCacheThreshold, the model server's waiting
// queue if that is larger. Requests waiting for prefill token budget are not
// counted, since their tokens are part of the in-flight tokens.
func (p *Plugin) queuedRequests(ep fwksched.Endpoint, load *attrconcurrency.InFlightLoad) int64 {
	var queued int64
	if p.config.MaxNumSeqs > 0 {
		queued = max(load.Requests-int64(p.config.MaxNumSeqs), 0)
	}
	if p.config.QueueWaitKVCacheThreshold > 0 {
		if metrics := ep.GetMetrics(); metrics != nil && metrics.KVCacheUsagePercent >= p.config.QueueWaitKVCacheThreshold {
			queued = max(queued, int64(attrmetrics.EffectiveWaitingQueueSize(metrics.WaitingQueueSize, ep)))
		}
	}
	return queued
}

// inFlightLoad returns an endpoint's in-flight load. If the attribute is absent,
// it returns ok=false so the caller can treat the signal as missing.
func (p *Plugin) inFlightLoad(ep fwksched.Endpoint) (*attrconcurrency.InFlightLoad, bool) {
	if raw, ok := ep.Get(p.inFlightLoadDataKey); ok {
		if load, ok := raw.(*attrconcurrency.InFlightLoad); ok && load != nil {
			return load, true
		}
	}
	return nil, false
}

// uncachedRequestTokens returns the number of tokens from the current request
// that this endpoint would need to prefill from scratch. If the attribute is
// absent, it returns ok=false so the caller can treat the signal as missing.
func (p *Plugin) uncachedRequestTokens(ep fwksched.Endpoint) (int64, bool) {
	if raw, ok := ep.Get(p.uncachedRequestDataKey); ok {
		if uncached, ok := raw.(*attrconcurrency.UncachedRequestTokens); ok && uncached != nil {
			return uncached.Tokens, true
		}
	}
	return 0, false
}
