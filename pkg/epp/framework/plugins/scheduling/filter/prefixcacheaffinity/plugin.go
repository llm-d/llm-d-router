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
	"slices"

	"go.opentelemetry.io/otel/trace"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrenginecapacity "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/enginecapacity"
	attrlatency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/latency"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	schedplugins "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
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
	// TTFTSourcePrefillSteps estimates TTFT from the PrefillSteps profile of an
	// engine that prefills in steps, reading InFlightLoad and
	// UncachedRequestTokens (produced by the in-flight-load-producer).
	TTFTSourcePrefillSteps TTFTSource = "prefillSteps"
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

	// ExplorationProbability is the probability of skipping the gate entirely,
	// keeping all endpoints for exploration. Range: [0, 1]. Default: 0.
	ExplorationProbability float64 `json:"explorationProbability,omitempty"`

	// MaxTTFTPenaltyMs is the max TTFT penalty (ms) before breaking stickiness.
	// If the best sticky endpoint's TTFT exceeds the best non-sticky endpoint's
	// TTFT by more than this value, all endpoints are kept. Set to 0 to always
	// stick. Default: 5000.
	MaxTTFTPenaltyMs float64 `json:"maxTTFTPenaltyMs,omitempty"`

	// TTFTSource selects where the load gate reads per-endpoint TTFT from.
	// TTFTSourcePrefillThroughput (default) estimates it from in-flight tokens and
	// PeakPrefillThroughput; TTFTSourcePrefillSteps estimates it from PrefillSteps;
	// TTFTSourceLatencyPredictor reads predicted TTFT from the latency predictor.
	TTFTSource TTFTSource `json:"ttftSource,omitempty"`

	// PrefillSteps is the engine profile used when TTFTSource is prefillSteps.
	PrefillSteps *PrefillSteps `json:"prefillSteps,omitempty"`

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
	// endpoints that take over from sticky ones, by the TTFT load gate or for a full
	// queue. Non-sticky endpoints at or above this usage are excluded from spillover;
	// when none remain below it, stickiness is kept. Set to 0 to disable. Default: 0.85.
	MaxColdKVCacheUsage float64 `json:"maxColdKVCacheUsage,omitempty"`

	PrefixMatchInfoProducerName       string `json:"prefixMatchInfoProducerName,omitempty"`
	LatencyPredictionInfoProducerName string `json:"latencyPredictionInfoProducerName,omitempty"`
	InFlightLoadProducerName          string `json:"inFlightLoadProducerName,omitempty"`

	// EngineCapacityExtractorName names the engine-capacity-extractor whose
	// EngineCapacity holds the queue cap of each engine. Empty reads the
	// instance with the default name.
	EngineCapacityExtractorName string `json:"engineCapacityExtractorName,omitempty"`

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
	outcomeDataKey               fwkplugin.DataKey
	p2pDecisionDataKey           fwkplugin.DataKey
	uncachedRequestDataKey       fwkplugin.DataKey
	engineCapacityDataKey        fwkplugin.DataKey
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
		outcomeDataKey:               outcomeKey(name),
		p2pDecisionDataKey:           attrprefix.P2PSourceDecisionDataKey.WithNonEmptyProducerName(config.P2PSourceProducerName),
		uncachedRequestDataKey:       attrconcurrency.UncachedRequestTokensDataKey.WithNonEmptyProducerName(config.InFlightLoadProducerName),
		engineCapacityDataKey:        attrenginecapacity.EngineCapacityAttributeKey.WithNonEmptyProducerName(config.EngineCapacityExtractorName),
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
	if c.ExplorationProbability < 0 || c.ExplorationProbability > 1.0 {
		return fmt.Errorf("explorationProbability must be in [0, 1], got %f", c.ExplorationProbability)
	}
	if c.MaxTTFTPenaltyMs < 0 {
		return fmt.Errorf("maxTTFTPenaltyMs must be >= 0, got %f", c.MaxTTFTPenaltyMs)
	}
	if c.PeakPrefillThroughput < 0 {
		return fmt.Errorf("peakPrefillThroughput must be >= 0, got %f", c.PeakPrefillThroughput)
	}
	switch c.TTFTSource {
	case TTFTSourceLatencyPredictor, TTFTSourcePrefillThroughput:
		if c.PrefillSteps != nil {
			return fmt.Errorf("prefillSteps cannot be set when ttftSource is %q", c.TTFTSource)
		}
	case TTFTSourcePrefillSteps:
		if err := c.PrefillSteps.validate(); err != nil {
			return err
		}
	default:
		return fmt.Errorf("ttftSource must be %q, %q or %q, got %q", TTFTSourceLatencyPredictor, TTFTSourcePrefillThroughput, TTFTSourcePrefillSteps, c.TTFTSource)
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
	if c.TTFTSource == TTFTSourcePrefillThroughput && c.MaxTTFTPenaltyMs > 0 && c.PeakPrefillThroughput == 0 {
		return errors.New("peakPrefillThroughput must be > 0 when ttftSource is prefillThroughput")
	}
	return nil
}

// usesLatencyPredictor reports whether the load gate sources TTFT from the
// latency predictor. Throughput is the default; only an explicit
// latencyPredictor selects the predictor.
func (c *Config) usesLatencyPredictor() bool {
	return c.TTFTSource == TTFTSourceLatencyPredictor
}

func (c *Config) usesPrefillSteps() bool {
	return c.TTFTSource == TTFTSourcePrefillSteps
}

func (c *Config) usesFullEstimate() bool {
	return c.TTFTEstimate == TTFTEstimateFull
}

// needsUncachedTokens reports whether the estimate counts the request's own
// uncached tokens. The step estimate always does.
func (c *Config) needsUncachedTokens() bool {
	return c.usesFullEstimate() || c.usesPrefillSteps()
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

	// Find sticky and non-sticky endpoints.
	var sticky, nonSticky []fwksched.Endpoint
	for _, ep := range endpoints {
		if p.prefixCacheScore(ep) >= p.config.AffinityThreshold {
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

	// An engine rejects the request when its waiting queue is full.
	stickyTrimmed := false
	if withRoom := without(sticky, p.atQueueCap); len(withRoom) < len(sticky) {
		if len(withRoom) == 0 {
			// A result that shares nonSticky's array would move that array to the heap on every call.
			var targets []fwksched.Endpoint
			for _, ep := range nonSticky {
				if !p.coldKVFull(ep) && !p.atQueueCap(ep) {
					targets = append(targets, ep)
				}
			}
			logger.V(logutil.DEBUG).Info("PrefixCacheAffinityFilter: every sticky endpoint is at its queue cap",
				"sticky", len(sticky), "targets", len(targets), "total", len(endpoints))
			if len(targets) == 0 {
				p.decide(request, span, outcomeColdTargetGuard)
				return sticky
			}
			p.decide(request, span, outcomeQueueCapOverride)
			return targets
		}
		// The full endpoints are no candidates for the rest of the decision either.
		sticky = withRoom
		stickyTrimmed = true
	}

	// TTFT load gate: break stickiness if sticky endpoints are too slow.
	if p.config.MaxTTFTPenaltyMs > 0 && len(nonSticky) > 0 {
		eligibleNonSticky := p.eligibleColdTargets(nonSticky)
		if len(eligibleNonSticky) > 0 {
			bestStickyTTFT, stickyOk := p.bestTTFT(sticky)
			bestNonStickyTTFT, nonStickyOk := p.bestTTFT(eligibleNonSticky)
			if !stickyOk || !nonStickyOk {
				logger.V(logutil.DEBUG).Info("PrefixCacheAffinityFilter: TTFT load gate skipped, missing signal",
					"stickyObserved", stickyOk, "nonStickyObserved", nonStickyOk)
				p.decide(request, span, outcomeMissingSignal)
				if stickyTrimmed {
					return slices.Concat(sticky, nonSticky)
				}
				return endpoints
			}
			penalty := bestStickyTTFT - bestNonStickyTTFT
			recordTTFTPenalty(span, bestStickyTTFT, bestNonStickyTTFT, penalty)
			if penalty > p.config.MaxTTFTPenaltyMs {
				logger.V(logutil.DEBUG).Info("PrefixCacheAffinityFilter: TTFT load gate broken",
					"bestStickyTTFT", bestStickyTTFT, "bestNonStickyTTFT", bestNonStickyTTFT,
					"penalty", penalty, "maxPenalty", p.config.MaxTTFTPenaltyMs)
				p.decide(request, span, OutcomeLoadOverride)
				if !stickyTrimmed && len(eligibleNonSticky) == len(nonSticky) {
					return endpoints
				}
				kept := make([]fwksched.Endpoint, 0, len(sticky)+len(eligibleNonSticky))
				kept = append(kept, sticky...)
				kept = append(kept, eligibleNonSticky...)
				return kept
			}
		} else {
			// Every non-sticky endpoint is at or above MaxColdKVCacheUsage, so the
			// sticky set is kept. Record when the gate would otherwise have broken it.
			bestStickyTTFT, stickyOk := p.bestTTFT(sticky)
			bestNonStickyTTFT, nonStickyOk := p.bestTTFT(nonSticky)
			if stickyOk && nonStickyOk {
				penalty := bestStickyTTFT - bestNonStickyTTFT
				recordTTFTPenalty(span, bestStickyTTFT, bestNonStickyTTFT, penalty)
				if penalty > p.config.MaxTTFTPenaltyMs {
					logger.V(logutil.DEBUG).Info("PrefixCacheAffinityFilter: TTFT load gate break suppressed by maxColdKVCacheUsage",
						"bestStickyTTFT", bestStickyTTFT, "bestNonStickyTTFT", bestNonStickyTTFT,
						"penalty", penalty, "maxPenalty", p.config.MaxTTFTPenaltyMs)
					p.decide(request, span, outcomeColdTargetGuard)
					return sticky
				}
			}
		}
	}

	logger.V(logutil.DEBUG).Info("PrefixCacheAffinityFilter: narrowed to sticky",
		"affinityThreshold", p.config.AffinityThreshold, "sticky", len(sticky), "total", len(endpoints))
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
	optional := map[fwkplugin.DataKey]any{
		p.engineCapacityDataKey: attrenginecapacity.EngineCapacity{},
	}
	if p.config.MaxTTFTPenaltyMs > 0 {
		if p.config.usesLatencyPredictor() {
			required[p.latencyPredictionInfoDataKey] = attrlatency.LatencyPredictionInfo{}
		} else {
			required[p.inFlightLoadDataKey] = attrconcurrency.InFlightLoad{}
			if p.config.needsUncachedTokens() {
				required[p.uncachedRequestDataKey] = attrconcurrency.UncachedRequestTokens{}
			}
			if p.config.usesFullEstimate() && p.config.QueueWaitKVCacheThreshold > 0 {
				optional[attrmetrics.DeferredQueueSizeDataKey] = attrmetrics.ScalarMetricValue(0)
			}
		}
	}
	if _, ok := required[p.inFlightLoadDataKey]; !ok {
		optional[p.inFlightLoadDataKey] = attrconcurrency.InFlightLoad{}
	}
	return fwkplugin.DataDependencies{Required: required, Optional: optional}
}

// Consumes adds the p2p-source-producer's decision as optional: the filter
// routes the same without that producer, and the declared read orders the
// producer's PreRequest before this one.
func (p *pairedPlugin) Consumes() fwkplugin.DataDependencies {
	deps := p.Plugin.Consumes()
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
	if raw, ok := peekAttribute(ep, p.prefixMatchDataKey); ok {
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

// without returns the endpoints for which drop is false, and the slice itself when that is all of them.
func without(endpoints []fwksched.Endpoint, drop func(fwksched.Endpoint) bool) []fwksched.Endpoint {
	var kept []fwksched.Endpoint
	filtered := false
	for i, ep := range endpoints {
		if drop(ep) {
			if !filtered {
				filtered = true
				if i > 0 {
					kept = make([]fwksched.Endpoint, i, len(endpoints)-1)
					copy(kept, endpoints[:i])
				}
			}
			continue
		}
		if filtered {
			kept = append(kept, ep)
		}
	}
	if !filtered {
		return endpoints
	}
	return kept
}

// atQueueCap reports whether the waiting queue of the endpoint's engine is full except for a fifth of
// its places, and for at least one place when it has several. An engine rejects a request that finds
// the queue full, and InFlightLoad misses the requests that are being placed at the same moment: it
// counts a request from PreRequest on. The result is false when the engine's cap is unknown.
func (p *Plugin) atQueueCap(ep fwksched.Endpoint) bool {
	raw, _ := peekAttribute(ep, p.engineCapacityDataKey)
	capacity, _ := raw.(*attrenginecapacity.EngineCapacity)
	if capacity == nil || capacity.MaxQueuedRequests == nil {
		return false
	}
	limit := *capacity.MaxQueuedRequests
	if limit > 1 {
		limit -= max(limit/5, 1)
	}
	var waiting, running int64
	if metrics := ep.GetMetrics(); metrics != nil {
		waiting, running = int64(metrics.WaitingQueueSize), int64(metrics.RunningRequestsSize)
	}
	slots := running
	if waiting == 0 && capacity.MaxNumSeqs != nil {
		// Nothing waited at the last scrape, so the requests sent since then take the free slots first.
		slots = max(slots, *capacity.MaxNumSeqs)
	}
	if waiting >= limit && running >= slots {
		// Full by the scrape alone, so the in-flight requests need no lookup.
		return true
	}
	load, ok := p.inFlightLoad(ep)
	return ok && load.Requests-slots >= limit
}

// coldKVFull reports whether the endpoint's KV cache usage is at or above MaxColdKVCacheUsage. It is
// false for an endpoint without scraped metrics.
func (p *Plugin) coldKVFull(ep fwksched.Endpoint) bool {
	if p.config.MaxColdKVCacheUsage <= 0 {
		return false
	}
	metrics := ep.GetMetrics()
	return metrics != nil && metrics.KVCacheUsagePercent >= p.config.MaxColdKVCacheUsage
}

// eligibleColdTargets returns non-sticky endpoints with KV cache usage below
// MaxColdKVCacheUsage. Endpoints without scraped metrics remain eligible.
func (p *Plugin) eligibleColdTargets(nonSticky []fwksched.Endpoint) []fwksched.Endpoint {
	return without(nonSticky, p.coldKVFull)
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
// latency predictor or estimated from in-flight load with peak prefill
// throughput or the step profile. Endpoints missing the required attribute contribute no signal:
// the function returns false and the endpoint is excluded from the bestTTFT calculation.
func (p *Plugin) endpointTTFT(ep fwksched.Endpoint) (float64, bool) {
	if p.config.usesLatencyPredictor() {
		if raw, ok := peekAttribute(ep, p.latencyPredictionInfoDataKey); ok {
			info := raw.(*attrlatency.LatencyPredictionInfo)
			return info.TTFT(), true
		}
		return math.MaxFloat64, false
	}
	load, ok := p.inFlightLoad(ep)
	if !ok {
		return 0, false
	}
	if !p.config.needsUncachedTokens() {
		return float64(load.Tokens) / p.config.PeakPrefillThroughput * 1000, true
	}
	uncachedTokens, ok := p.uncachedRequestTokens(ep)
	if !ok {
		return 0, false
	}
	var queued int64
	if p.config.usesFullEstimate() {
		queued = p.queuedRequests(ep, load)
	}
	if p.config.usesPrefillSteps() {
		steps := p.config.PrefillSteps
		var cached, outsideGPU int64
		if steps.RestoreMs > 0 || steps.ReadMicrosecondsPerToken > 0 {
			cached, outsideGPU = p.cachedRequestTokens(ep)
		}
		var restoreMs float64
		if outsideGPU > 0 {
			restoreMs = steps.RestoreMs
		}
		// The queued requests are charged their wait instead of a request's share of a step.
		pending := max(load.PendingRequests-queued, 0)
		return steps.ttftMs(pending, uncachedTokens, cached, restoreMs) + queueWaitMs(load, queued), true
	}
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

type attributePeeker interface {
	Peek(fwkplugin.DataKey) (fwkdl.Cloneable, bool)
}

// peekAttribute reads an attribute without cloning it. The filter must not change the result.
func peekAttribute(ep fwksched.Endpoint, key fwkplugin.DataKey) (fwkdl.Cloneable, bool) {
	if peeker, ok := ep.(attributePeeker); ok {
		return peeker.Peek(key)
	}
	return ep.Get(key)
}

// inFlightLoad returns an endpoint's in-flight load. If the attribute is absent,
// it returns ok=false so the caller can treat the signal as missing.
func (p *Plugin) inFlightLoad(ep fwksched.Endpoint) (*attrconcurrency.InFlightLoad, bool) {
	if raw, ok := peekAttribute(ep, p.inFlightLoadDataKey); ok {
		if load, ok := raw.(*attrconcurrency.InFlightLoad); ok && load != nil {
			return load, true
		}
	}
	return nil, false
}

// cachedRequestTokens returns the number of the request's prompt tokens the
// endpoint holds in its cache, and how many of those it holds outside GPU
// memory. Both are 0 when the endpoint has no prefix match info, and the
// second is 0 when the producer supplies no tier data.
func (p *Plugin) cachedRequestTokens(ep fwksched.Endpoint) (cached, outsideGPU int64) {
	raw, ok := peekAttribute(ep, p.prefixMatchDataKey)
	if !ok {
		return 0, 0
	}
	info, ok := raw.(*attrprefix.PrefixCacheMatchInfo)
	if !ok || info == nil {
		return 0, 0
	}
	blockSize := int64(info.BlockSizeTokens())
	cached = int64(info.CachedBlockCount()) * blockSize
	if byTier := info.CachedBlocksByTier(); byTier != nil {
		outsideGPU = max(int64(info.ConfirmedCachedBlockCount()-byTier[kvcache.GPUTier])*blockSize, 0)
	}
	return cached, outsideGPU
}

// uncachedRequestTokens returns the number of tokens from the current request
// that this endpoint would need to prefill from scratch. If the attribute is
// absent, it returns ok=false so the caller can treat the signal as missing.
func (p *Plugin) uncachedRequestTokens(ep fwksched.Endpoint) (int64, bool) {
	if raw, ok := peekAttribute(ep, p.uncachedRequestDataKey); ok {
		if uncached, ok := raw.(*attrconcurrency.UncachedRequestTokens); ok && uncached != nil {
			return uncached.Tokens, true
		}
	}
	return 0, false
}
