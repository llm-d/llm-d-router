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

// Package tierttft implements tier-ttft-scorer. The scorer estimates the time
// to first token (TTFT) of a request on each candidate endpoint and gives
// each endpoint a score in inverse proportion to its estimate.
//
//	TTFT(p) = C + load(p) + sum over tiers t of H_t(p) * b / B_t
//
// C is a fixed cost of a request that no endpoint choice changes. It keeps
// the ratio of two estimates meaningful when the other terms are near 0.
//
// load(p) is the estimate of prefix-cache-affinity-filter with ttftSource
// prefillThroughput and ttftEstimate full: the prefill of the tokens in
// flight on p and of the uncached tokens of the request, plus the wait of
// the requests that the model server has not admitted. Its inputs are the
// InFlightLoad attribute and the metrics of the endpoint.
//
// The last term is the time to load the cached prefix. H_t(p) is the
// number of tokens that p loads from tier t, from
// PrefixCacheMatchInfo.CachedBlocksByTier. b is the KV size of one token in
// bytes and B_t is the bandwidth of tier t in bytes per second. The scorer
// has no tier name in its code: a tier is a key of bandwidthBytesPerSec.
package tierttft

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"sort"
	"time"

	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
)

// PluginType is the plugin type name in EndpointPickerConfig.
const PluginType = "tier-ttft-scorer"

const (
	defaultQueueWaitKVCacheThreshold = 0.95
	defaultTieBand                   = 0.05
	defaultBudgetSeconds             = 0.0008
	defaultFixedSeconds              = 0.03

	// minCompletionsPerSecond is the lowest completion rate assumed for an
	// endpoint with queued requests, the same value as in
	// prefix-cache-affinity-filter.
	minCompletionsPerSecond = 1.0 / 30
)

// Config is the parameters block of the plugin. KVBytesPerToken,
// PeakPrefillThroughput and BandwidthBytesPerSec depend on the model and the
// hardware and are required.
type Config struct {
	// PrefixMatchInfoProducerName is the precise-prefix-cache-producer
	// instance that publishes CachedBlocksByTier. Required.
	PrefixMatchInfoProducerName string `json:"prefixMatchInfoProducerName"`
	// InFlightLoadProducerName is the inflight-load-producer instance. Empty
	// selects the default one.
	InFlightLoadProducerName string `json:"inFlightLoadProducerName,omitempty"`
	// KVBytesPerToken is b, the KV size of one token in bytes. Required.
	KVBytesPerToken float64 `json:"kvBytesPerToken"`
	// BandwidthBytesPerSec is B_t, the load speed of each tier in bytes per
	// second. The keys are tier names of CachedBlocksByTier. The gpu tier is
	// the cache of the engine and has no load time. The tokens of a tier
	// without an entry count as uncached. One entry or more is required.
	BandwidthBytesPerSec map[string]float64 `json:"bandwidthBytesPerSec"`
	// PeakPrefillThroughput is the prefill speed of an endpoint in tokens
	// per second. Required. Use the value of prefix-cache-affinity-filter.
	PeakPrefillThroughput float64 `json:"peakPrefillThroughput"`
	// MaxNumSeqs is the limit of the model server on running requests (vLLM
	// --max-num-seqs). A value above 0 adds the wait for a running slot.
	MaxNumSeqs int `json:"maxNumSeqs,omitempty"`
	// QueueWaitKVCacheThreshold is the KV cache usage in [0, 1] at or above
	// which the waiting queue of the model server counts as queued requests.
	// 0 turns this off. Unset: 0.95.
	QueueWaitKVCacheThreshold *float64 `json:"queueWaitKVCacheThreshold,omitempty"`
	// FixedSeconds is C, the cost of a request that no endpoint choice
	// changes: the hops through the EPP and the proxy and the first decode
	// step. Without it, an idle endpoint that has the full prompt in GPU
	// memory has an estimate of 0 and all other endpoints get score 0.
	// Unset: 0.03.
	FixedSeconds *float64 `json:"fixedSeconds,omitempty"`
	// TieBand: endpoints within this fraction of the lowest estimate get the
	// same score. Unset: 0.05.
	TieBand *float64 `json:"tieBand,omitempty"`
	// BudgetSeconds is the scoring time above which the decision is counted
	// as over budget. The scores are kept. Default 0.0008.
	BudgetSeconds float64 `json:"budgetSeconds,omitempty"`
}

func (c *Config) defaults() error {
	if c.PrefixMatchInfoProducerName == "" {
		return errors.New("prefixMatchInfoProducerName is required")
	}
	if !(c.KVBytesPerToken > 0) {
		return errors.New("kvBytesPerToken is required and must be > 0")
	}
	if len(c.BandwidthBytesPerSec) == 0 {
		return errors.New("bandwidthBytesPerSec needs one tier or more")
	}
	for tier, v := range c.BandwidthBytesPerSec {
		if !(v > 0) || math.IsInf(v, 0) {
			return fmt.Errorf("bandwidthBytesPerSec[%s] must be > 0", tier)
		}
	}
	if !(c.PeakPrefillThroughput > 0) || math.IsInf(c.PeakPrefillThroughput, 0) {
		return errors.New("peakPrefillThroughput is required and must be > 0")
	}
	if c.MaxNumSeqs < 0 {
		return fmt.Errorf("maxNumSeqs must be >= 0, got %d", c.MaxNumSeqs)
	}
	if c.QueueWaitKVCacheThreshold == nil {
		v := defaultQueueWaitKVCacheThreshold
		c.QueueWaitKVCacheThreshold = &v
	}
	if v := *c.QueueWaitKVCacheThreshold; !(v >= 0 && v <= 1) {
		return errors.New("queueWaitKVCacheThreshold must be in 0..1")
	}
	if c.FixedSeconds == nil {
		v := defaultFixedSeconds
		c.FixedSeconds = &v
	}
	if v := *c.FixedSeconds; !(v >= 0) || math.IsInf(v, 0) {
		return errors.New("fixedSeconds must be >= 0")
	}
	if c.TieBand == nil {
		v := defaultTieBand
		c.TieBand = &v
	}
	if v := *c.TieBand; !(v >= 0) || math.IsInf(v, 0) {
		return errors.New("tieBand must be >= 0")
	}
	if c.BudgetSeconds == 0 {
		c.BudgetSeconds = defaultBudgetSeconds
	}
	if !(c.BudgetSeconds > 0) {
		return errors.New("budgetSeconds must be > 0")
	}
	return nil
}

// Scorer is the plugin. It keeps no state between requests.
type Scorer struct {
	typedName   plugin.TypedName
	cfg         Config
	tieBand     float64
	kvThreshold float64
	fixed       float64
	// tierOrder is the tiers that have a bandwidth, the fastest first.
	tierOrder  []string
	prefixDK   plugin.DataKey
	loadDK     plugin.DataKey
	log        logr.Logger
	metrics    *metrics
	now        func() time.Time
	budgetSecs float64
}

var _ fwksched.Scorer = &Scorer{}

// Factory builds the plugin from its parameters.
func Factory(name string, decoder *json.Decoder, handle plugin.Handle) (plugin.Plugin, error) {
	var cfg Config
	if decoder != nil {
		if err := decoder.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("%s parameters: %w", PluginType, err)
		}
	}
	return New(handle.Context(), name, cfg, handle.Metrics())
}

// New builds a scorer.
func New(ctx context.Context, name string, cfg Config, reg prometheus.Registerer) (*Scorer, error) {
	if err := cfg.defaults(); err != nil {
		return nil, err
	}
	m, err := newMetrics(reg, name)
	if err != nil {
		return nil, err
	}
	return &Scorer{
		typedName:   plugin.TypedName{Type: PluginType, Name: name},
		cfg:         cfg,
		tieBand:     *cfg.TieBand,
		kvThreshold: *cfg.QueueWaitKVCacheThreshold,
		fixed:       *cfg.FixedSeconds,
		tierOrder:   tierOrder(cfg.BandwidthBytesPerSec),
		prefixDK:    attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(cfg.PrefixMatchInfoProducerName),
		loadDK:      attrconcurrency.InFlightLoadDataKey.WithNonEmptyProducerName(cfg.InFlightLoadProducerName),
		log:         log.FromContext(ctx).WithName(PluginType),
		metrics:     m,
		now:         time.Now,
		budgetSecs:  cfg.BudgetSeconds,
	}, nil
}

// TypedName implements plugin.Plugin.
func (s *Scorer) TypedName() plugin.TypedName { return s.typedName }

// Category implements Scorer. The estimate has the cache and the load of
// each endpoint, so the scorer is between affinity and distribution.
func (s *Scorer) Category() fwksched.ScorerCategory { return fwksched.Balance }

// Consumes declares the prefix attribute and the in-flight load.
func (s *Scorer) Consumes() plugin.DataDependencies {
	deps := plugin.DataDependencies{Required: map[plugin.DataKey]any{
		s.prefixDK: attrprefix.PrefixCacheMatchInfo{},
		s.loadDK:   attrconcurrency.InFlightLoad{},
	}}
	if s.kvThreshold > 0 {
		deps.Optional = map[plugin.DataKey]any{attrmetrics.DeferredQueueSizeDataKey: attrmetrics.ScalarMetricValue(0)}
	}
	return deps
}

// tierOrder returns the tiers that have a bandwidth, the fastest first. Tiers
// with the same bandwidth are in the order of their names.
func tierOrder(bandwidth map[string]float64) []string {
	tiers := make([]string, 0, len(bandwidth))
	for tier := range bandwidth {
		if tier != kvcache.GPUTier {
			tiers = append(tiers, tier)
		}
	}
	sort.Slice(tiers, func(i, j int) bool {
		if bandwidth[tiers[i]] != bandwidth[tiers[j]] {
			return bandwidth[tiers[i]] > bandwidth[tiers[j]]
		}
		return tiers[i] < tiers[j]
	})
	return tiers
}

// estimate is the TTFT estimate of one endpoint, in seconds.
type estimate struct {
	ttft     float64
	load     float64 // prefill backlog, own prefill and queue wait
	fetch    float64 // load time of the cached prefix
	uncached int     // tokens of the request that the endpoint must prefill
}

// fetchAndUncached returns the load time of the cached prefix of info and the
// number of prompt tokens that stay uncached. Each value of
// CachedBlocksByTier is a prefix from the first block. The engine reads a
// token from the fastest tier that has it, so a tier gives the tokens between
// the end of the faster tiers and its own end.
func (s *Scorer) fetchAndUncached(info *attrprefix.PrefixCacheMatchInfo) (fetch float64, uncached int) {
	if info == nil {
		return 0, 0
	}
	size := info.BlockSizeTokens()
	prompt := info.TotalBlocks() * size
	byTier := info.CachedBlocksByTier()
	covered := min(byTier[kvcache.GPUTier]*size, prompt)
	for _, tier := range s.tierOrder {
		end := min(byTier[tier]*size, prompt)
		if end > covered {
			fetch += float64(end-covered) * s.cfg.KVBytesPerToken / s.cfg.BandwidthBytesPerSec[tier]
			covered = end
		}
	}
	return fetch, prompt - covered
}

// queued returns the number of requests on the endpoint that wait for
// admission: the in-flight requests above MaxNumSeqs, or the waiting queue of
// the model server when its KV cache usage is at or above the threshold and
// that queue is larger.
func (s *Scorer) queued(ep fwksched.Endpoint, load *attrconcurrency.InFlightLoad) int64 {
	var queued int64
	if s.cfg.MaxNumSeqs > 0 {
		queued = max(load.Requests-int64(s.cfg.MaxNumSeqs), 0)
	}
	if s.kvThreshold > 0 {
		if m := ep.GetMetrics(); m != nil && m.KVCacheUsagePercent >= s.kvThreshold {
			queued = max(queued, int64(attrmetrics.EffectiveWaitingQueueSize(m.WaitingQueueSize, ep)))
		}
	}
	return queued
}

// loadSeconds is the estimate of prefix-cache-affinity-filter (ttftSource
// prefillThroughput, ttftEstimate full), in seconds: the prefill of the
// tokens in flight and of the uncached tokens of the request, plus the wait
// of the queued requests at the completion rate of the endpoint. The prefill
// of the queued requests comes after their wait, so their share of the tokens
// in flight is left out.
func (s *Scorer) loadSeconds(ep fwksched.Endpoint, uncached int) float64 {
	var load *attrconcurrency.InFlightLoad
	if v, ok := ep.Get(s.loadDK); ok {
		load, _ = v.(*attrconcurrency.InFlightLoad)
	}
	if load == nil {
		return float64(uncached) / s.cfg.PeakPrefillThroughput
	}
	queued := s.queued(ep, load)
	tokens := float64(load.Tokens)
	if queued > 0 && load.PendingRequests > 0 {
		tokens *= float64(max(load.PendingRequests-queued, 0)) / float64(load.PendingRequests)
	}
	seconds := (tokens + float64(uncached)) / s.cfg.PeakPrefillThroughput
	if queued > 0 {
		seconds += float64(queued) / max(load.CompletionsPerSecond, minCompletionsPerSecond)
	}
	return seconds
}

func (s *Scorer) estimateFor(ep fwksched.Endpoint, info *attrprefix.PrefixCacheMatchInfo) estimate {
	fetch, uncached := s.fetchAndUncached(info)
	load := s.loadSeconds(ep, uncached)
	return estimate{ttft: s.fixed + load + fetch, load: load, fetch: fetch, uncached: uncached}
}

// Score implements Scorer. The endpoint with the lowest estimate and the
// endpoints within tieBand of it get score 1. Each other endpoint gets the
// lowest estimate divided by its own estimate.
func (s *Scorer) Score(ctx context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	start := s.now()
	scores := make(map[fwksched.Endpoint]float64, len(endpoints))
	ests := make(map[fwksched.Endpoint]estimate, len(endpoints))
	havePrompt, haveTiers := false, false
	for _, ep := range endpoints {
		var info *attrprefix.PrefixCacheMatchInfo
		if v, ok := ep.Get(s.prefixDK); ok {
			info, _ = v.(*attrprefix.PrefixCacheMatchInfo)
		}
		if info != nil {
			havePrompt = havePrompt || info.TotalBlocks() > 0
			haveTiers = haveTiers || info.CachedBlocksByTier() != nil
		}
		ests[ep] = s.estimateFor(ep, info)
	}
	if !havePrompt {
		// No endpoint has the prompt length: there is nothing to estimate.
		for _, ep := range endpoints {
			scores[ep] = 0
		}
		s.metrics.decisions.WithLabelValues(resultNeutral).Inc()
		return scores
	}
	best := math.Inf(1)
	for _, e := range ests {
		best = min(best, e.ttft)
	}
	for ep, e := range ests {
		if e.ttft <= best*(1+s.tieBand) || e.ttft <= 0 {
			scores[ep] = 1
		} else {
			scores[ep] = best / e.ttft
		}
	}
	elapsed := s.now().Sub(start).Seconds()
	s.metrics.scoreSeconds.Observe(elapsed)
	result := resultScored
	switch {
	case elapsed > s.budgetSecs:
		log.FromContext(ctx).V(logging.DEBUG).Info("TTFT scoring over budget", "seconds", elapsed, "endpoints", len(endpoints))
		result = resultOverBudget
	case !haveTiers:
		result = resultNoTiers
	}
	s.metrics.decisions.WithLabelValues(result).Inc()
	return scores
}
