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

// Package lmcachettft implements lmcache-ttft-scorer. The scorer estimates
// the time to first token (TTFT) of a request on each candidate endpoint and
// gives each endpoint a score in inverse proportion to its estimate.
//
//	TTFT(p) = C + W(p) + sum_t H_t(p) * b / B_t + (N - sum_t H_t(p)) / R
//
// N is the prompt length in tokens. H_t(p) is the number of tokens that p
// loads from tier t: the GPU prefix comes from the precise prefix-cache
// producer and costs nothing, the l1, l2 and p2p tiers come from the
// residency producer. b is the KV size of one token in bytes, B_t the
// bandwidth of tier t in bytes per second and R the prefill speed in tokens
// per second.
//
// C is the cost of a request that no endpoint choice changes. W(p) is the
// queue wait on p: the prefill compute of the requests of this EPP in
// prefill on p, plus a cost k for each request of this EPP on p that has no
// last token. When the waiting queue of the engine gives a larger value
// (requests from other EPP replicas), W(p) is the queue length times the
// mean prefill compute plus k. For a request that fetches, W(p) also
// includes the fetch load on the node of p times nodeFetchWeight, because
// the endpoints of a node share one LMCache server. The fetch load is the
// larger of the fetch seconds this EPP has in flight on the node and the
// retrieves that the LMCache server reports in flight times the mean fetch
// time.
//
// C and k are exponential moving averages. Their samples are the measured
// TTFT of streaming requests that needed no fetch: a request with nothing
// ahead gives a sample of C (TTFT minus prefill compute), a request with
// requests ahead gives a sample of k (the residual for each request ahead).
package lmcachettft

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"sort"
	"sync"
	"time"

	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrlmcache "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/lmcache"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	attrtopology "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/topology"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
)

// PluginType is the plugin type name in EndpointPickerConfig.
const PluginType = "lmcache-ttft-scorer"

// Modes.
const (
	ModeTTFT      = "ttft"
	ModeFetchOnly = "fetch-only"
)

// Config is the parameters block of the plugin. KVBytesPerToken,
// PrefillTokensPerSec and the l1 and l2 entries of BandwidthBytesPerSec
// depend on the model and the hardware and are required.
type Config struct {
	// Mode is ttft (queue wait included) or fetch-only.
	Mode string `json:"mode"`
	// ResidencyProducerName is the lmcache-residency-producer instance name.
	ResidencyProducerName string `json:"residencyProducerName"`
	// PrefixMatchInfoProducerName is the precise-prefix-cache-producer
	// instance name; its gpu tier is the GPU prefix. Empty: no GPU tier.
	PrefixMatchInfoProducerName string `json:"prefixMatchInfoProducerName"`
	// KVBytesPerToken is b, the KV size of one token in bytes. Required.
	KVBytesPerToken float64 `json:"kvBytesPerToken"`
	// BandwidthBytesPerSec is B_t for each tier, in bytes per second: l1,
	// l2, p2p, and l2:<backend> for one L2 adapter. l1 and l2 are required.
	// The tokens from the first chunk on a tier without an entry count as
	// uncached.
	BandwidthBytesPerSec map[string]float64 `json:"bandwidthBytesPerSec"`
	// PrefillTokensPerSec is R, in tokens per second. Required.
	PrefillTokensPerSec float64 `json:"prefillTokensPerSec"`
	// FixedSeconds is C: the per-request cost that no placement saves (the
	// scheduling step, the first decode step, the EPP and proxy hops). It
	// keeps the score ratio and the tie band meaningful when the variable
	// part is a few milliseconds. Default 0.03. A negative value is invalid.
	FixedSeconds float64 `json:"fixedSeconds"`
	// LearnFixedSeconds updates C from the measured TTFT of each streaming
	// request that had no fetch, no request ahead and no queue wait (an
	// exponential moving average of TTFT minus prefill compute, weight
	// 0.02, floor 1 ms, cap 2 s). Unset: true. FixedSeconds is then the
	// seed.
	LearnFixedSeconds *bool `json:"learnFixedSeconds"`
	// MeanComputeSeconds seeds the prefill compute assumed for each request
	// other EPP replicas sent, counted through num_requests_waiting. 0
	// learns it from this EPP's own decisions.
	MeanComputeSeconds float64 `json:"meanComputeSeconds"`
	// MeanUncachedTokens is the same in prefill tokens (seconds = tokens /
	// prefillTokensPerSec). Used when the two above are 0.
	MeanUncachedTokens float64 `json:"meanUncachedTokens"`
	// MeanFetchSeconds seeds the fetch time assumed for each retrieve an MP
	// server reports in flight (the observed node load, which the residency
	// producer polls when serverMetricsPort is set). 0 learns it from this
	// EPP's own fetching requests.
	MeanFetchSeconds float64 `json:"meanFetchSeconds"`
	// NodeFetchWeight is the part of the fetch load on the pod's node that
	// is charged as queue wait to a request that fetches: the seconds of
	// fetch in flight on the node times this weight. 1 charges every
	// second in flight. 0 turns the term off. Unset: 0.2. A negative value
	// is invalid.
	NodeFetchWeight *float64 `json:"nodeFetchWeight"`
	// PerRequestSeconds is k: the cost charged for every request ahead on a
	// pod, not yet finished from this EPP or waiting in the engine, on top
	// of its prefill compute. Default 0.04. A negative value is invalid.
	PerRequestSeconds float64 `json:"perRequestSeconds"`
	// LearnPerRequestSeconds updates k from the measured TTFT of each
	// streaming request that had no fetch and had requests ahead of it (an
	// exponential moving average of the residual per request ahead, weight
	// 0.02, floor MinPerRequestSeconds, cap 2 s). Unset: true.
	// PerRequestSeconds is then the seed.
	LearnPerRequestSeconds *bool `json:"learnPerRequestSeconds"`
	// MinPerRequestSeconds is the floor of the learned k, so a period of
	// low load cannot remove the load term. Unset: 0.01.
	MinPerRequestSeconds *float64 `json:"minPerRequestSeconds"`
	// IncompleteL1Weight is the probability an L1 placement of a server
	// that lost events is still there (0..1). Unset: 0.5.
	IncompleteL1Weight *float64 `json:"incompleteL1Weight"`
	// BudgetSeconds is the scoring time after which the decision is counted
	// as over budget. The scores are kept. Default 0.0008.
	BudgetSeconds float64 `json:"budgetSeconds"`
	// TieBand: pods within this fraction of the best TTFT get the same
	// score. Unset: 0.05.
	TieBand *float64 `json:"tieBand"`
	// InflightTTL bounds how long a request counts on its pod without its
	// last token, as a leak guard. Set it above the longest response time.
	// Default 2m.
	InflightTTL string `json:"inflightTTL"`
	// TopologyProducerName selects the topology-extractor instance that gives
	// the node of each endpoint, for the node fetch load. Only the plugin
	// type tier-ttft-scorer reads it. Empty selects the default one.
	TopologyProducerName string `json:"topologyProducerName,omitempty"`

	// tierMode is true for the plugin type tier-ttft-scorer.
	tierMode bool
}

// defaultNodeFetchWeight is the part of the node fetch load charged as queue
// wait when nodeFetchWeight is unset.
const defaultNodeFetchWeight = 0.2

func (c *Config) defaults() error {
	if c.Mode == "" {
		c.Mode = ModeTTFT
	}
	if c.Mode != ModeTTFT && c.Mode != ModeFetchOnly {
		return fmt.Errorf("mode %q: want %s or %s", c.Mode, ModeTTFT, ModeFetchOnly)
	}
	if c.ResidencyProducerName == "" {
		c.ResidencyProducerName = attrlmcache.ResidencyProducerType
	}
	if c.KVBytesPerToken <= 0 {
		return errors.New("kvBytesPerToken is required and must be > 0")
	}
	if c.tierMode {
		if c.PrefixMatchInfoProducerName == "" {
			return errors.New("prefixMatchInfoProducerName is required")
		}
		if len(c.BandwidthBytesPerSec) == 0 {
			return errors.New("bandwidthBytesPerSec needs one tier or more")
		}
	} else {
		for _, tier := range []string{attrlmcache.TierL1, attrlmcache.TierL2} {
			if _, ok := c.BandwidthBytesPerSec[tier]; !ok {
				return fmt.Errorf("bandwidthBytesPerSec[%s] is required", tier)
			}
		}
	}
	for k, v := range c.BandwidthBytesPerSec {
		if v <= 0 {
			return fmt.Errorf("bandwidthBytesPerSec[%s] must be > 0", k)
		}
	}
	if c.PrefillTokensPerSec <= 0 {
		return errors.New("prefillTokensPerSec is required and must be > 0")
	}
	if c.FixedSeconds == 0 {
		c.FixedSeconds = 0.03
	}
	if c.FixedSeconds < 0 {
		return errors.New("fixedSeconds must be >= 0")
	}
	if c.LearnFixedSeconds == nil {
		l := true
		c.LearnFixedSeconds = &l
	}
	if c.MeanComputeSeconds < 0 || c.MeanUncachedTokens < 0 {
		return errors.New("meanComputeSeconds and meanUncachedTokens must be >= 0")
	}
	if c.MeanComputeSeconds == 0 && c.MeanUncachedTokens > 0 {
		c.MeanComputeSeconds = c.MeanUncachedTokens / c.PrefillTokensPerSec
	}
	if c.MeanFetchSeconds < 0 {
		return errors.New("meanFetchSeconds must be >= 0")
	}
	if c.NodeFetchWeight == nil {
		w := defaultNodeFetchWeight
		c.NodeFetchWeight = &w
	}
	if *c.NodeFetchWeight < 0 || math.IsNaN(*c.NodeFetchWeight) || math.IsInf(*c.NodeFetchWeight, 0) {
		return errors.New("nodeFetchWeight must be >= 0")
	}
	if c.PerRequestSeconds < 0 {
		return errors.New("perRequestSeconds must be >= 0")
	}
	if c.PerRequestSeconds == 0 {
		c.PerRequestSeconds = 0.04
	}
	if c.LearnPerRequestSeconds == nil {
		l := true
		c.LearnPerRequestSeconds = &l
	}
	if c.MinPerRequestSeconds == nil {
		m := 0.01
		c.MinPerRequestSeconds = &m
	}
	if *c.MinPerRequestSeconds < 0 || *c.MinPerRequestSeconds > maxLearnedSeconds {
		return fmt.Errorf("minPerRequestSeconds must be in 0..%v", maxLearnedSeconds)
	}
	if c.IncompleteL1Weight == nil {
		w := 0.5
		c.IncompleteL1Weight = &w
	}
	if *c.IncompleteL1Weight < 0 || *c.IncompleteL1Weight > 1 {
		return errors.New("incompleteL1Weight must be in 0..1")
	}
	if c.BudgetSeconds == 0 {
		c.BudgetSeconds = 0.0008
	}
	if c.BudgetSeconds < 0 {
		return errors.New("budgetSeconds must be >= 0")
	}
	if c.TieBand == nil {
		b := 0.05
		c.TieBand = &b
	}
	if *c.TieBand < 0 {
		return errors.New("tieBand must be >= 0")
	}
	if c.InflightTTL == "" {
		c.InflightTTL = "2m"
	}
	return nil
}

// Scorer is the plugin.
type Scorer struct {
	typedName   plugin.TypedName
	cfg         Config
	tieBand     float64
	l1Weight    float64
	nodeFetchW  float64 // the part of the node fetch load charged to a request that fetches
	ttl         time.Duration
	residencyDK plugin.DataKey
	prefixDK    plugin.DataKey
	usePrefix   bool
	// tierMode: the tiers come from PrefixCacheMatchInfo.CachedBlocksByTier
	// and no ResidencyMatchInfo is read. tierOrder is the tiers that have a
	// bandwidth, the fastest first. topoKey gives the node of an endpoint.
	tierMode  bool
	tierOrder []string
	topoKey   plugin.DataKey
	log       logr.Logger
	metrics   *metrics
	now       func() time.Time

	inflight *inflightTable
	// pending holds, per scored request, each endpoint's estimate from
	// Score to PreRequest. Entries that never reach PreRequest (a request
	// that fails between scheduling and dispatch) are swept after the TTL.
	mu        sync.Mutex
	pending   map[string]pendingScore
	meanCmp   float64 // learned mean prefill compute per request, seconds
	meanFch   float64 // learned mean fetch time of a request that fetches, seconds
	fixed     float64 // C: cost per request that no placement saves, seconds (configured or learned)
	learnC    bool
	perReq    float64 // k: cost per request ahead, seconds (configured or learned)
	learnK    bool
	minPerReq float64
	acc       accuracy
	lastSweep time.Time
}

// accuracy compares the estimate of the selected endpoint with the TTFT
// measured on the first token. The means are exponential moving averages
// (weight 0.02).
type accuracy struct {
	N          int64   `json:"n"`
	Under      int64   `json:"under"` // measured TTFT above the estimate
	MeanError  float64 `json:"meanErrorSeconds"`
	MeanAbsErr float64 `json:"meanAbsErrorSeconds"`
	MeanActual float64 `json:"meanActualSeconds"`
	MeanEst    float64 `json:"meanEstimateSeconds"`
}

type pendingScore struct {
	at   time.Time
	byEp map[string]pendingEstimate // endpointID -> estimate
}

type pendingEstimate struct {
	node     string // the LMCache server the endpoint fetches through
	uncached int
	compute  float64 // uncached / R
	fetch    float64
	wait     float64
	ttft     float64
}

var (
	_ fwksched.Scorer               = &Scorer{}
	_ fwkrh.PreRequest              = &Scorer{}
	_ fwkrh.ResponseHeaderProcessor = &Scorer{}
	_ fwkrh.ResponseBodyProcessor   = &Scorer{}
	_ plugin.StateDumper            = &Scorer{}
)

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
	ttl, err := time.ParseDuration(cfg.InflightTTL)
	if err != nil {
		return nil, fmt.Errorf("inflightTTL: %w", err)
	}
	if ttl <= 0 {
		return nil, errors.New("inflightTTL must be > 0")
	}
	m, err := newMetrics(reg, name)
	if err != nil {
		return nil, err
	}
	pluginType := PluginType
	if cfg.tierMode {
		pluginType = TierPluginType
	}
	s := &Scorer{
		typedName:   plugin.TypedName{Type: pluginType, Name: name},
		tierMode:    cfg.tierMode,
		tierOrder:   tierOrder(cfg.BandwidthBytesPerSec),
		topoKey:     attrtopology.TopologyAttributeKey.WithNonEmptyProducerName(cfg.TopologyProducerName),
		cfg:         cfg,
		tieBand:     *cfg.TieBand,
		l1Weight:    *cfg.IncompleteL1Weight,
		nodeFetchW:  *cfg.NodeFetchWeight,
		ttl:         ttl,
		residencyDK: attrlmcache.ResidencyDataKey.WithNonEmptyProducerName(cfg.ResidencyProducerName),
		usePrefix:   cfg.PrefixMatchInfoProducerName != "",
		log:         log.FromContext(ctx).WithName(PluginType),
		metrics:     m,
		now:         time.Now,
		inflight:    newInflightTable(ttl),
		pending:     map[string]pendingScore{},
		meanCmp:     cfg.MeanComputeSeconds,
		meanFch:     cfg.MeanFetchSeconds,
		fixed:       cfg.FixedSeconds,
		learnC:      *cfg.LearnFixedSeconds,
		perReq:      cfg.PerRequestSeconds,
		learnK:      *cfg.LearnPerRequestSeconds,
		minPerReq:   *cfg.MinPerRequestSeconds,
	}
	s.metrics.fixed.Set(s.fixed)
	s.metrics.perRequest.Set(s.perReq)
	if s.usePrefix {
		s.prefixDK = attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(cfg.PrefixMatchInfoProducerName)
	}
	s.log.Info("LMCache TTFT scorer configured", "mode", cfg.Mode, "kvBytesPerToken", cfg.KVBytesPerToken, "bandwidth", cfg.BandwidthBytesPerSec, "prefillTokensPerSec", cfg.PrefillTokensPerSec, "fixedSeconds", cfg.FixedSeconds, "learnFixedSeconds", s.learnC, "perRequestSeconds", cfg.PerRequestSeconds, "learnPerRequestSeconds", s.learnK, "minPerRequestSeconds", s.minPerReq, "budget", cfg.BudgetSeconds, "tieBand", s.tieBand, "gpuTier", s.usePrefix)
	return s, nil
}

// TypedName implements plugin.Plugin.
func (s *Scorer) TypedName() plugin.TypedName { return s.typedName }

// Category implements Scorer.
func (s *Scorer) Category() fwksched.ScorerCategory { return fwksched.Affinity }

// Produces declares nothing on endpoints.
func (s *Scorer) Produces() map[plugin.DataKey]any { return map[plugin.DataKey]any{} }

// Consumes declares the residency and (optional) precise prefix attributes.
func (s *Scorer) Consumes() plugin.DataDependencies {
	if s.tierMode {
		return plugin.DataDependencies{
			Required: map[plugin.DataKey]any{s.prefixDK: attrprefix.PrefixCacheMatchInfo{}},
			Optional: map[plugin.DataKey]any{s.topoKey: attrtopology.Topology{}},
		}
	}
	req := map[plugin.DataKey]any{s.residencyDK: attrlmcache.ResidencyMatchInfo{}}
	opt := map[plugin.DataKey]any{}
	if s.usePrefix {
		opt[s.prefixDK] = attrprefix.PrefixCacheMatchInfo{}
	}
	return plugin.DataDependencies{Required: req, Optional: opt}
}

// estimate is the TTFT model for one pod.
type estimate struct {
	ttft        float64
	wait        float64
	fetch       float64
	compute     float64 // prefill of the uncached rest, seconds
	service     float64 // fetch + compute: what the pod works on this request
	loadTokens  int     // tokens the engine loads from LMCache tiers plus the GPU prefix
	gpuTokens   int
	uncached    int
	unknown     bool
	fetchByTier map[string]float64
	// The parts of the result, kept for the decision log: the prompt length
	// the estimate used; the two sides of the queue wait and the node fetch
	// load that was added to it; the learned values that were read.
	promptTokens  int
	waitOwn       float64 // in-flight prefill compute + in-flight requests x k
	waitOther     float64 // waiting x (mean compute + k)
	waitNodeFetch float64 // node fetch load x nodeFetchWeight, when this request fetches
	fixed         float64
	perRequest    float64
	meanCompute   float64
}

func (s *Scorer) bandwidth(tier, backend string) float64 {
	if tier == attrlmcache.TierL2 && backend != "" {
		if b, ok := s.cfg.BandwidthBytesPerSec[tier+":"+backend]; ok {
			return b
		}
	}
	return s.cfg.BandwidthBytesPerSec[tier]
}

// estimateFor computes TTFT(p). gpuTokens is the GPU prefix from the
// precise producer; res the LMCache prefix; waiting the pod's queue
// length; inflightCompute the prefill seconds this EPP already queued on
// the pod and inflightCount the requests of this EPP not yet finished on
// it, in prefill or in decode; nodeFetch the fetch seconds in flight on the
// pod's node, before nodeFetchWeight.
//
// The engine loads the whole prefix LMCache holds beyond the GPU prefix
// (the LMCache connector asks for every hit token past vLLM's own hit,
// which is aligned to the KV block), so the estimate charges all of it; the
// chunk that straddles the GPU prefix is charged for its part past it.
func (s *Scorer) estimateFor(res *attrlmcache.ResidencyMatchInfo, gpuTokens, promptTokens, waiting int, inflightCompute float64, inflightCount int, nodeFetch float64) estimate {
	var segs []segment
	incomplete, unknown := false, false
	if res != nil && !res.Unknown && !res.NoData {
		segs, incomplete = segmentsFromChunks(res), res.Incomplete
	} else if res == nil || res.Unknown {
		unknown = true
	}
	return s.estimateSegments(segs, unknown, incomplete, gpuTokens, promptTokens, waiting, inflightCompute, inflightCount, nodeFetch)
}

// estimateSegments computes TTFT(p) from the cached prefix as segments: each
// segment is a range of prompt tokens that the engine loads from one tier.
// The segments are in prompt order and do not overlap.
func (s *Scorer) estimateSegments(segs []segment, unknown, incomplete bool, gpuTokens, promptTokens, waiting int, inflightCompute float64, inflightCount int, nodeFetch float64) estimate {
	R := s.cfg.PrefillTokensPerSec
	b := s.cfg.KVBytesPerToken
	e := estimate{gpuTokens: gpuTokens, promptTokens: promptTokens, fetchByTier: map[string]float64{}, unknown: unknown}
	if gpuTokens > promptTokens {
		gpuTokens = promptTokens
	}
	recomputePerToken := 1 / R
	load := gpuTokens
	for _, seg := range segs {
		end := seg.end
		if end <= gpuTokens {
			continue // already in the GPU
		}
		start := seg.start
		if start < gpuTokens {
			start = gpuTokens
		}
		if end > promptTokens {
			end = promptTokens
		}
		n := end - start
		if n <= 0 {
			continue
		}
		bw := s.bandwidth(seg.tier, seg.backend)
		if bw <= 0 {
			break // no bandwidth for the tier: the tokens from here count as uncached
		}
		cost := float64(n) * b / bw
		if seg.tier == attrlmcache.TierL1 && incomplete {
			cost = s.l1Weight*cost + (1-s.l1Weight)*float64(n)*recomputePerToken
		}
		e.fetch += cost
		e.fetchByTier[seg.tier] += cost
		load = end
	}
	e.loadTokens = load
	e.uncached = promptTokens - load
	e.compute = float64(e.uncached) * recomputePerToken
	e.service = e.fetch + e.compute
	if s.cfg.Mode == ModeTTFT {
		e.perRequest = s.perRequest()
		e.meanCompute = s.meanCompute()
		e.waitOther = float64(waiting) * (e.meanCompute + e.perRequest)
		e.waitOwn = inflightCompute + float64(inflightCount)*e.perRequest
		e.wait = e.waitOwn
		if e.waitOther > e.wait {
			e.wait = e.waitOther
		}
		if e.fetch > 0 {
			e.waitNodeFetch = s.nodeFetchW * nodeFetch
			e.wait += e.waitNodeFetch
		}
	}
	e.fixed = s.fixedSeconds()
	e.ttft = e.fixed + e.wait + e.service
	return e
}

func (s *Scorer) meanCompute() float64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.meanCmp
}

func (s *Scorer) learnCompute(seconds float64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.cfg.MeanComputeSeconds > 0 {
		return // fixed by configuration
	}
	if s.meanCmp == 0 {
		s.meanCmp = seconds
	} else {
		s.meanCmp = 0.95*s.meanCmp + 0.05*seconds
	}
}

func (s *Scorer) meanFetch() float64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.meanFch
}

// learnFetch updates the mean fetch time from a request that fetches.
func (s *Scorer) learnFetch(seconds float64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.cfg.MeanFetchSeconds > 0 {
		return // fixed by configuration
	}
	if s.meanFch == 0 {
		s.meanFch = seconds
	} else {
		s.meanFch = 0.95*s.meanFch + 0.05*seconds
	}
}

// maxLearnedSeconds caps the learned C and k.
const maxLearnedSeconds = 2.0

// minFixedSeconds is the floor of the learned C: the score is a ratio of
// estimates, so C must stay above zero.
const minFixedSeconds = 0.001

// learnWeight is the weight of one sample in the moving averages of C and k.
const learnWeight = 0.02

// fixedSeconds is C, the cost per request that no placement saves.
func (s *Scorer) fixedSeconds() float64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.fixed
}

// learnFixed moves C toward one sample: the measured TTFT minus the prefill
// compute of a request that had no fetch, nothing ahead and no queue wait.
// All of that time is cost that no placement saves.
func (s *Scorer) learnFixed(sample float64) {
	s.mu.Lock()
	if !s.learnC {
		s.mu.Unlock()
		return
	}
	c := s.fixed + learnWeight*(sample-s.fixed)
	if c < minFixedSeconds {
		c = minFixedSeconds
	}
	if c > maxLearnedSeconds {
		c = maxLearnedSeconds
	}
	s.fixed = c
	s.mu.Unlock()
	s.metrics.fixed.Set(c)
}

// learn updates C or k from the measured TTFT of one streaming request. A
// request that fetched teaches neither: the error of its fetch estimate
// cannot be told from the error of C or k.
func (s *Scorer) learn(e inflightEntry, actual float64) {
	if e.fetch > 0 {
		return
	}
	switch {
	case e.ahead > 0:
		s.learnPerRequest(actual-e.ttft, e.ahead)
	case e.wait == 0:
		s.learnFixed(actual - e.compute)
	}
}

// perRequest is k, the cost charged per request ahead.
func (s *Scorer) perRequest() float64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.perReq
}

func (s *Scorer) setPerRequest(k float64) {
	s.mu.Lock()
	s.perReq = k
	s.mu.Unlock()
	s.metrics.perRequest.Set(k)
}

// learnPerRequest moves k by the residual (measured minus estimated TTFT)
// per request that was ahead at dispatch: the estimate already charged k
// for each of them, so the residual over their number is the error of k.
// This is an exponential moving average of the k each request implies. A
// request with nothing ahead says nothing about k.
func (s *Scorer) learnPerRequest(residual float64, ahead int) {
	s.mu.Lock()
	if ahead <= 0 || !s.learnK {
		s.mu.Unlock()
		return
	}
	k := s.perReq + learnWeight*residual/float64(ahead)
	if k < s.minPerReq {
		k = s.minPerReq
	}
	if k > maxLearnedSeconds {
		k = maxLearnedSeconds
	}
	s.perReq = k
	s.mu.Unlock()
	s.metrics.perRequest.Set(k)
}

// observeAccuracy records one measured TTFT against the estimate the
// request was dispatched on.
func (s *Scorer) observeAccuracy(actual, est float64) {
	err := actual - est
	s.metrics.estimateError.Observe(err)
	s.mu.Lock()
	defer s.mu.Unlock()
	a := &s.acc
	a.N++
	if err > 0 {
		a.Under++
	}
	abs := err
	if abs < 0 {
		abs = -abs
	}
	if a.N == 1 {
		a.MeanError, a.MeanAbsErr, a.MeanActual, a.MeanEst = err, abs, actual, est
		return
	}
	const w = 0.02
	a.MeanError += w * (err - a.MeanError)
	a.MeanAbsErr += w * (abs - a.MeanAbsErr)
	a.MeanActual += w * (actual - a.MeanActual)
	a.MeanEst += w * (est - a.MeanEst)
}

// Score implements Scorer.
func (s *Scorer) Score(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	start := s.now()
	scores := make(map[fwksched.Endpoint]float64, len(endpoints))
	neutral := func(reason string) map[fwksched.Endpoint]float64 {
		for _, ep := range endpoints {
			scores[ep] = 0
		}
		s.metrics.decisions.WithLabelValues(reason).Inc()
		return scores
	}
	ests := make(map[fwksched.Endpoint]estimate, len(endpoints))
	nodes := make(map[string]string, len(endpoints))
	haveData := false
	promptTokens := 0
	for _, ep := range endpoints {
		if s.tierMode {
			var info *attrprefix.PrefixCacheMatchInfo
			if v, ok := ep.Get(s.prefixDK); ok {
				info, _ = v.(*attrprefix.PrefixCacheMatchInfo)
			}
			gpu, segs := s.segmentsFromTiers(info)
			if info != nil {
				if promptTokens == 0 {
					promptTokens = info.TotalBlocks() * info.BlockSizeTokens()
				}
				if info.CachedBlocksByTier() != nil {
					haveData = true
				}
			}
			waiting := 0
			if m := ep.GetMetrics(); m != nil {
				waiting = m.WaitingQueueSize
			}
			id := endpointID(ep)
			node := s.nodeOf(ep)
			load := s.inflight.load(id, start)
			ests[ep] = s.estimateSegments(segs, false, false, gpu, promptTokens, waiting, load.Compute, load.Count, s.inflight.fetchOnNode(node, start))
			nodes[id] = node
			continue
		}
		var res *attrlmcache.ResidencyMatchInfo
		if v, ok := ep.Get(s.residencyDK); ok {
			res, _ = v.(*attrlmcache.ResidencyMatchInfo)
		}
		gpu := 0
		if s.usePrefix {
			if v, ok := ep.Get(s.prefixDK); ok {
				if info, ok := v.(*attrprefix.PrefixCacheMatchInfo); ok && info != nil {
					gpu = info.CachedBlocksByTier()[kvcache.GPUTier] * info.BlockSizeTokens()
					if promptTokens == 0 {
						promptTokens = info.TotalBlocks() * info.BlockSizeTokens()
					}
				}
			}
		}
		if res != nil {
			if res.PromptTokens > 0 {
				promptTokens = res.PromptTokens
			}
			if !res.NoData {
				haveData = true
			}
		}
		waiting := 0
		m := ep.GetMetrics()
		if m != nil {
			waiting = m.WaitingQueueSize
		}
		id := endpointID(ep)
		node := ""
		if res != nil {
			node = res.Server
		}
		nodeFetch := s.inflight.fetchOnNode(node, start)
		if res != nil && res.ServerRetrieves > 0 {
			// The count of the LMCache server also covers requests from
			// other EPP replicas and other pools on the node.
			if observed := float64(res.ServerRetrieves) * s.meanFetch(); observed > nodeFetch {
				nodeFetch = observed
			}
		}
		load := s.inflight.load(id, start)
		est := s.estimateFor(res, gpu, promptTokens, waiting, load.Compute, load.Count, nodeFetch)
		ests[ep] = est
		nodes[id] = node
	}
	// Without a prompt length there is nothing to estimate. Without residency
	// data (no snapshot and no stream yet) the estimates still hold the GPU
	// prefix and the queue wait, so the scorer ranks the pods by these.
	if promptTokens == 0 {
		return neutral("neutral_no_data")
	}
	best := math.Inf(1)
	for _, e := range ests {
		if e.ttft < best {
			best = e.ttft
		}
	}
	byEp := make(map[string]pendingEstimate, len(endpoints))
	for ep, e := range ests {
		switch {
		case e.ttft <= best*(1+s.tieBand):
			scores[ep] = 1
		case e.ttft > 0:
			scores[ep] = best / e.ttft
		default:
			scores[ep] = 1
		}
		id := endpointID(ep)
		byEp[id] = pendingEstimate{node: nodes[id], uncached: e.uncached, compute: e.compute, fetch: e.fetch, wait: e.wait, ttft: e.ttft}
	}
	if request != nil && request.RequestID != "" {
		s.mu.Lock()
		s.pending[request.RequestID] = pendingScore{at: start, byEp: byEp}
		n := len(s.pending)
		s.mu.Unlock()
		if n > pendingSweepAbove {
			s.sweepPending(start)
		}
	}
	elapsed := s.now().Sub(start).Seconds()
	s.metrics.scoreSeconds.Observe(elapsed)
	outcome := "scored"
	if !haveData {
		outcome = "scored_no_residency"
	}
	if elapsed > s.cfg.BudgetSeconds {
		s.log.V(logging.DEBUG).Info("TTFT scoring over budget", "seconds", elapsed, "endpoints", len(endpoints))
		outcome = "scored_over_budget"
	}
	s.metrics.decisions.WithLabelValues(outcome).Inc()
	return scores
}

// pendingSweepAbove is the pending-map size above which Score sweeps old
// entries itself, so a run of failed dispatches cannot grow it without
// bound between responses.
const pendingSweepAbove = 1024

// sweepPending drops pending estimates older than the TTL, at most once
// per ttl/4.
func (s *Scorer) sweepPending(now time.Time) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if now.Sub(s.lastSweep) < s.ttl/4 {
		return
	}
	s.lastSweep = now
	for id, p := range s.pending {
		if now.Sub(p.at) > s.ttl {
			delete(s.pending, id)
		}
	}
}

// PreRequest adds the selected pod's prefill compute and its node's fetch
// for this request to the in-flight table before the next request is
// scored.
func (s *Scorer) PreRequest(ctx context.Context, request *fwksched.InferenceRequest, result *fwksched.SchedulingResult) error {
	if request == nil || result == nil {
		return nil
	}
	target := result.PrimaryEndpoint()
	if target == nil {
		return nil
	}
	s.mu.Lock()
	p, ok := s.pending[request.RequestID]
	delete(s.pending, request.RequestID)
	s.mu.Unlock()
	id := endpointID(target)
	if !ok {
		return nil
	}
	est := p.byEp[id]
	now := s.now()
	until := now.Add(s.ttl)
	stream := request.Body == nil || request.Body.Stream
	if !stream {
		// The first body chunk of a non-streaming response is the whole
		// response, after decoding; its prefill counts for its service time.
		until = now.Add(time.Duration((s.fixedSeconds() + est.fetch + est.compute + s.perRequest()) * float64(time.Second)))
	}
	ahead := s.inflight.load(id, now).Count
	s.inflight.put(request.RequestID, inflightEntry{endpoint: id, node: est.node, tokens: est.uncached, compute: est.compute, fetch: est.fetch, ttft: est.ttft, wait: est.wait, ahead: ahead, stream: stream, at: now, until: until})
	s.learnCompute(est.compute)
	if est.fetch > 0 {
		s.learnFetch(est.fetch)
	}
	s.observeInflight(now)
	return nil
}

func (s *Scorer) observeInflight(now time.Time) {
	t := s.inflight.total(now)
	s.metrics.inflightRequests.Set(float64(t.Count))
}

// ResponseHeader is a no-op for the in-flight table: vLLM sends the
// headers of a streaming response when it accepts the request, before
// prefill. The first body chunk is the first token.
func (s *Scorer) ResponseHeader(ctx context.Context, request *fwksched.InferenceRequest, response *fwkrh.Response, target *fwkdl.EndpointMetadata) {
}

// ResponseBody ends the request's prefill phase in the in-flight table on
// its first chunk (the first token of a stream; the whole body otherwise)
// and removes the request on the last one, also when the request was
// aborted before any body.
func (s *Scorer) ResponseBody(ctx context.Context, request *fwksched.InferenceRequest, response *fwkrh.Response, target *fwkdl.EndpointMetadata) {
	if request == nil {
		return
	}
	now := s.now()
	e, isFirst, ok := s.inflight.firstChunk(request.RequestID)
	if isFirst && response != nil && e.stream && e.ttft > 0 {
		// The first body chunk of a stream is the first token.
		actual := now.Sub(e.at).Seconds()
		s.observeAccuracy(actual, e.ttft)
		s.learn(e, actual)
	}
	last := response == nil || response.EndOfStream
	if last {
		s.inflight.remove(request.RequestID)
	}
	if ok {
		s.observeInflight(now)
	}
	if last {
		s.mu.Lock()
		delete(s.pending, request.RequestID)
		s.mu.Unlock()
		s.inflight.expire(now)
		s.sweepPending(now)
	}
}

// maxDumpEndpoints caps the endpoints that DumpState lists.
const maxDumpEndpoints = 64

// DumpState reports the learned costs, the estimate accuracy and the
// in-flight load of at most maxDumpEndpoints endpoints.
func (s *Scorer) DumpState() (json.RawMessage, error) {
	now := s.now()
	inflight := s.inflight.snapshot(now)
	endpoints := len(inflight)
	if endpoints > maxDumpEndpoints {
		keys := make([]string, 0, endpoints)
		for k := range inflight {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys[maxDumpEndpoints:] {
			delete(inflight, k)
		}
	}
	s.mu.Lock()
	pending := len(s.pending)
	mean, meanF, c, k, acc := s.meanCmp, s.meanFch, s.fixed, s.perReq, s.acc
	s.mu.Unlock()
	state := map[string]any{
		"mode":               s.cfg.Mode,
		"fixedSeconds":       c,
		"inflight":           inflight,
		"inflightEndpoints":  endpoints,
		"maxEndpoints":       maxDumpEndpoints,
		"inflightTotal":      s.inflight.total(now),
		"pendingScores":      pending,
		"meanComputeSeconds": mean,
		"meanFetchSeconds":   meanF,
		"nodeFetchWeight":    s.nodeFetchW,
		"perRequestSeconds":  k,
		"accuracy":           acc,
	}
	return json.Marshal(state)
}

func endpointID(ep fwksched.Endpoint) string {
	if md := ep.GetMetadata(); md != nil {
		return md.ID.String()
	}
	return ep.String()
}
