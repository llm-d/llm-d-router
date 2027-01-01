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

// Package lengthadaptiveload implements the LengthAdaptiveLoadScorer plugin for
// llm-d-router, applying DualPath's Section 6.1 dynamic token-cap decode
// scheduling rule (arXiv:2602.21548) to balance active request concurrency and
// KV cache token load across decode endpoints.
package lengthadaptiveload

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"strconv"
	"sync"
	"sync/atomic"

	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
)

const (
	// LengthAdaptiveLoadScorerType is the registered plugin type name.
	LengthAdaptiveLoadScorerType = "length-adaptive-load-scorer"

	// DefaultMaxTokenCapacityLabel is the default pod label key used to read
	// per-endpoint KV cache token capacity in heterogeneous pools.
	DefaultMaxTokenCapacityLabel = "llm-d.ai/max-kv-tokens" //#nosec G101 -- pod label key, not a credential

	defaultTokenCapFactor = 1.05

	// Disjoint score bands enforce DualPath's strict tier priority under
	// MaxScorePicker: Category 2 [0.6, 1.0] > Category 1 [0.2, 0.5] > over-HBM [0.0, 0.1].
	cat2ScoreMax  = 1.0
	cat2ScoreSpan = 0.4
	cat1ScoreMax  = 0.5
	cat1ScoreSpan = 0.3
	overScoreMax  = 0.1
	overScoreSpan = 0.1

	stackEndpointLimit = 128
)

type scoreTier uint8

const (
	tierOverHBM scoreTier = iota
	tierCat1
	tierCat2
	numTiers
)

func (t scoreTier) String() string {
	switch t {
	case tierCat2:
		return "category2"
	case tierCat1:
		return "category1"
	default:
		return "over_hbm"
	}
}

// Parameters holds the configuration for LengthAdaptiveLoadScorer.
type Parameters struct {
	// TokenCapFactor sets the slack multiplier applied to the projected cluster
	// mean token load when computing DualPath's dynamic token cap Z.
	// Default: 1.05
	TokenCapFactor float64 `json:"tokenCapFactor,omitempty"`

	// MaxTokenCapacity sets the per-endpoint KV cache token budget used for HBM
	// feasibility checks. When 0, capacity is derived from scraped engine metrics
	// (KvCacheMaxTokenCapacity or CacheBlockSize * CacheNumBlocks); if
	// unavailable, HBM filtering is disabled.
	// Default: 0
	MaxTokenCapacity int `json:"maxTokenCapacity,omitempty"`

	// MaxTokenCapacityLabel is the pod label key checked first for per-endpoint
	// KV token capacity before falling back to MaxTokenCapacity and scraped
	// engine metrics.
	// Default: "llm-d.ai/max-kv-tokens"
	MaxTokenCapacityLabel string `json:"maxTokenCapacityLabel,omitempty"`

	// InFlightLoadProducerName optionally specifies a named
	// inflight-load-producer instance.
	InFlightLoadProducerName string `json:"inFlightLoadProducerName,omitempty"`
}

// compile-time type assertions
var (
	_ fwksched.Scorer             = &LengthAdaptiveLoadScorer{}
	_ fwkplugin.ConsumerPlugin    = &LengthAdaptiveLoadScorer{}
	_ fwkrh.PreRequest            = &LengthAdaptiveLoadScorer{}
	_ fwkrh.ResponseBodyProcessor = &LengthAdaptiveLoadScorer{}
)

// decodeTokenEntry retains a request's prompt KV token footprint on its decode
// endpoint until EndOfStream or eviction because inflight-load-producer
// releases decode prompt tokens at StartOfStream.
type decodeTokenEntry struct {
	tokens  atomic.Int64
	counter *atomic.Int64
}

var _ fwkplugin.EvictableStateData = (*decodeTokenEntry)(nil)

func (e *decodeTokenEntry) Clone() fwkplugin.StateData {
	if e == nil {
		return nil
	}
	clone := &decodeTokenEntry{counter: e.counter}
	clone.tokens.Store(e.tokens.Load())
	return clone
}

func (e *decodeTokenEntry) OnEvicted(_ string, _ fwkplugin.StateKey) {
	if t := e.tokens.Swap(0); t != 0 && e.counter != nil {
		for {
			cur := e.counter.Load()
			next := max(cur-t, 0)
			if e.counter.CompareAndSwap(cur, next) {
				break
			}
		}
	}
}

// LengthAdaptiveLoadScorer scores decode endpoints using DualPath Section 6.1:
// endpoints staying within the dynamic token cap Z are ranked by minimum active
// requests, while endpoints above Z fall back to minimum resident KV tokens.
type LengthAdaptiveLoadScorer struct {
	typedName           fwkplugin.TypedName
	params              Parameters
	inFlightLoadDataKey fwkplugin.DataKey
	pluginState         *fwkplugin.PluginState
	decodeTokensMu      sync.RWMutex
	decodeTokens        map[string]*atomic.Int64
}

// Factory constructs a LengthAdaptiveLoadScorer instance from JSON parameters.
func Factory(name string, rawParameters *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
	params := Parameters{
		TokenCapFactor:        defaultTokenCapFactor,
		MaxTokenCapacityLabel: DefaultMaxTokenCapacityLabel,
	}
	if rawParameters != nil {
		if err := rawParameters.Decode(&params); err != nil {
			return nil, fmt.Errorf("failed to parse parameters of %q scorer: %w", LengthAdaptiveLoadScorerType, err)
		}
	}
	if params.TokenCapFactor <= 0 || math.IsNaN(params.TokenCapFactor) || math.IsInf(params.TokenCapFactor, 0) {
		return nil, fmt.Errorf("invalid tokenCapFactor %v for %q scorer: must be finite and > 0", params.TokenCapFactor, LengthAdaptiveLoadScorerType)
	}
	if params.MaxTokenCapacity < 0 {
		return nil, fmt.Errorf("invalid maxTokenCapacity %d for %q scorer: must be >= 0", params.MaxTokenCapacity, LengthAdaptiveLoadScorerType)
	}
	ctx := context.Background()
	if handle != nil && handle.Context() != nil {
		ctx = handle.Context()
	}
	scorer := NewLengthAdaptiveLoadScorer(&params).WithName(name)
	scorer.pluginState = fwkplugin.NewPluginState(ctx)
	return scorer, nil
}

// NewLengthAdaptiveLoadScorer initializes a new LengthAdaptiveLoadScorer with validated parameters.
func NewLengthAdaptiveLoadScorer(params *Parameters) *LengthAdaptiveLoadScorer {
	cfg := Parameters{
		TokenCapFactor:        defaultTokenCapFactor,
		MaxTokenCapacityLabel: DefaultMaxTokenCapacityLabel,
	}
	if params != nil {
		if params.TokenCapFactor > 0 && !math.IsNaN(params.TokenCapFactor) && !math.IsInf(params.TokenCapFactor, 0) {
			cfg.TokenCapFactor = params.TokenCapFactor
		}
		if params.MaxTokenCapacity > 0 {
			cfg.MaxTokenCapacity = params.MaxTokenCapacity
		}
		if params.MaxTokenCapacityLabel != "" {
			cfg.MaxTokenCapacityLabel = params.MaxTokenCapacityLabel
		}
		cfg.InFlightLoadProducerName = params.InFlightLoadProducerName
	}

	return &LengthAdaptiveLoadScorer{
		typedName:           fwkplugin.TypedName{Type: LengthAdaptiveLoadScorerType, Name: LengthAdaptiveLoadScorerType},
		params:              cfg,
		inFlightLoadDataKey: attrconcurrency.InFlightLoadDataKey.WithNonEmptyProducerName(cfg.InFlightLoadProducerName),
		pluginState:         fwkplugin.NewPluginState(context.Background()),
		decodeTokens:        make(map[string]*atomic.Int64),
	}
}

// TypedName returns the type and name tuple of this plugin instance.
func (s *LengthAdaptiveLoadScorer) TypedName() fwkplugin.TypedName {
	return s.typedName
}

// WithName sets the instance name of the scorer.
func (s *LengthAdaptiveLoadScorer) WithName(name string) *LengthAdaptiveLoadScorer {
	if name != "" {
		s.typedName.Name = name
	}
	return s
}

// Category returns the preference the scorer applies when scoring candidate endpoints.
func (s *LengthAdaptiveLoadScorer) Category() fwksched.ScorerCategory {
	return fwksched.Distribution
}

// Consumes declares the request and endpoint data keys consumed by this scorer.
func (s *LengthAdaptiveLoadScorer) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{
		Required: map[fwkplugin.DataKey]any{
			tokenizer.TokenizedPromptDataKey: fwkrequest.TokenizedRequest{},
			s.inFlightLoadDataKey:            attrconcurrency.InFlightLoad{},
		},
	}
}

func estimateRequestTokens(request *fwksched.InferenceRequest) int {
	if request != nil && request.Body != nil && request.Body.TokenizedRequest != nil {
		if n := request.Body.TokenizedRequest.TokenCount(); n > 0 {
			return n
		}
	}
	if request != nil && request.RequestSizeBytes > 0 {
		return request.RequestSizeBytes / fwkrequest.BytesPerToken
	}
	return 0
}

type inflightPodLoad struct {
	Requests int
	Tokens   int
}

func (s *LengthAdaptiveLoadScorer) getOrCreateDecodeCounter(endpointID string) *atomic.Int64 {
	s.decodeTokensMu.RLock()
	c, ok := s.decodeTokens[endpointID]
	s.decodeTokensMu.RUnlock()
	if ok {
		return c
	}
	s.decodeTokensMu.Lock()
	defer s.decodeTokensMu.Unlock()
	if c, ok = s.decodeTokens[endpointID]; ok {
		return c
	}
	c = &atomic.Int64{}
	s.decodeTokens[endpointID] = c
	return c
}

func (s *LengthAdaptiveLoadScorer) getDecodeTokens(endpointID string) int {
	if endpointID == "" {
		return 0
	}
	s.decodeTokensMu.RLock()
	c, ok := s.decodeTokens[endpointID]
	s.decodeTokensMu.RUnlock()
	if !ok || c == nil {
		return 0
	}
	return int(max(c.Load(), 0))
}

// PreRequest records the scheduled request's prompt KV token footprint on the
// primary (decode) endpoint until EndOfStream.
func (s *LengthAdaptiveLoadScorer) PreRequest(
	ctx context.Context,
	request *fwksched.InferenceRequest,
	result *fwksched.SchedulingResult,
) error {
	if result == nil || request == nil || request.RequestID == "" || s.pluginState == nil {
		return nil
	}
	endpoint := result.PrimaryEndpoint()
	if endpoint == nil || endpoint.GetMetadata() == nil {
		return nil
	}
	eid := endpoint.GetMetadata().ID.String()
	if eid == "" {
		return nil
	}
	reqTokens := int64(estimateRequestTokens(request))
	if reqTokens <= 0 {
		return nil
	}
	counter := s.getOrCreateDecodeCounter(eid)
	counter.Add(reqTokens)
	entry := &decodeTokenEntry{counter: counter}
	entry.tokens.Store(reqTokens)
	s.pluginState.Write(request.RequestID, fwkplugin.StateKey(eid+"|"+result.PrimaryProfileName+"|decode_tokens"), entry)
	s.pluginState.BindLiveness(ctx, request.RequestID)
	return nil
}

// ResponseBody keeps the decode KV token footprint alive during streaming,
// hands off liveness from stream context to per-chunk Touch at StartOfStream,
// and releases tokens at EndOfStream.
func (s *LengthAdaptiveLoadScorer) ResponseBody(
	_ context.Context,
	request *fwksched.InferenceRequest,
	resp *fwkrh.Response,
	_ *datalayer.EndpointMetadata,
) {
	if request == nil || resp == nil || request.RequestID == "" || s.pluginState == nil {
		return
	}
	if resp.EndOfStream {
		s.pluginState.Delete(request.RequestID)
		return
	}
	// Refresh access time before unbinding so a concurrent janitor sweep cannot
	// reap the first chunk when prefill exceeded the staleness threshold.
	s.pluginState.Touch(request.RequestID)
	if resp.StartOfStream {
		s.pluginState.UnbindLiveness(request.RequestID)
	}
}

func (s *LengthAdaptiveLoadScorer) readInflightPodLoad(endpoint fwksched.Endpoint) inflightPodLoad {
	var load inflightPodLoad
	if endpoint == nil {
		return load
	}
	if val, ok := endpoint.Get(s.inFlightLoadDataKey); ok {
		if fl, ok := val.(*attrconcurrency.InFlightLoad); ok && fl != nil {
			load.Requests = max(int(fl.Requests), 0)
			load.Tokens = max(int(fl.Tokens), 0)
		}
	}
	if md := endpoint.GetMetadata(); md != nil {
		if tracked := s.getDecodeTokens(md.ID.String()); tracked > load.Tokens {
			load.Tokens = tracked
		}
	}
	return load
}

// resolveMaxTokenCapacity looks up an endpoint's HBM KV token budget in three
// tiers: pod label override, explicit plugin parameter, and scraped engine
// metrics. Returning 0 disables the HBM feasibility check for that endpoint.
func (s *LengthAdaptiveLoadScorer) resolveMaxTokenCapacity(endpoint fwksched.Endpoint) int {
	if endpoint == nil {
		return s.params.MaxTokenCapacity
	}
	if s.params.MaxTokenCapacityLabel != "" {
		if md := endpoint.GetMetadata(); md != nil && len(md.Labels) > 0 {
			if raw, ok := md.Labels[s.params.MaxTokenCapacityLabel]; ok {
				if v, err := strconv.Atoi(raw); err == nil && v > 0 {
					return v
				}
			}
		}
	}
	if s.params.MaxTokenCapacity > 0 {
		return s.params.MaxTokenCapacity
	}
	if m := endpoint.GetMetrics(); m != nil {
		if m.KvCacheMaxTokenCapacity > 0 {
			return m.KvCacheMaxTokenCapacity
		}
		if m.CacheBlockSize > 0 && m.CacheNumBlocks > 0 {
			return m.CacheBlockSize * m.CacheNumBlocks
		}
	}
	return 0
}

type endpointState struct {
	requests    int
	tokens      int
	maxCapacity int
	tier        scoreTier
}

type tierBounds struct {
	count  int
	minSeq int
	maxSeq int
	minTok int
	maxTok int
}

func (b *tierBounds) observe(seq, tok int) {
	if b.count == 0 {
		b.minSeq = seq
		b.maxSeq = seq
		b.minTok = tok
		b.maxTok = tok
		b.count = 1
		return
	}
	if seq < b.minSeq {
		b.minSeq = seq
	}
	if seq > b.maxSeq {
		b.maxSeq = seq
	}
	if tok < b.minTok {
		b.minTok = tok
	}
	if tok > b.maxTok {
		b.maxTok = tok
	}
	b.count++
}

// scoreBand maps (primary, secondary) lexicographically into
// [bandMax-bandSpan, bandMax] where smaller values score higher. Scaling
// secondaryNorm by 0.5 ensures any 1-unit improvement in primary strictly
// outranks the entire secondary range.
func scoreBand(primary, minPrimary, maxPrimary, secondary, minSecondary, maxSecondary int, bandMax, bandSpan float64) float64 {
	secondaryNorm := 0.0
	if maxSecondary > minSecondary {
		secondaryNorm = float64(secondary-minSecondary) / float64(maxSecondary-minSecondary)
	}
	rank := (float64(primary-minPrimary) + 0.5*secondaryNorm) / (float64(maxPrimary-minPrimary) + 0.5)
	return bandMax - bandSpan*rank
}

// Score scores candidate endpoints in [0.0, 1.0] using DualPath Section 6.1.
func (s *LengthAdaptiveLoadScorer) Score(
	ctx context.Context,
	request *fwksched.InferenceRequest,
	endpoints []fwksched.Endpoint,
) map[fwksched.Endpoint]float64 {
	scores := make(map[fwksched.Endpoint]float64, len(endpoints))
	if len(endpoints) == 0 {
		return scores
	}

	reqTokens := estimateRequestTokens(request)

	var stackStates [stackEndpointLimit]endpointState
	var states []endpointState
	if len(endpoints) <= stackEndpointLimit {
		states = stackStates[:len(endpoints)]
	} else {
		states = make([]endpointState, len(endpoints))
	}

	totalTokens := int64(reqTokens)
	for i, endpoint := range endpoints {
		load := s.readInflightPodLoad(endpoint)
		states[i] = endpointState{
			requests:    load.Requests,
			tokens:      load.Tokens,
			maxCapacity: s.resolveMaxTokenCapacity(endpoint),
		}
		totalTokens += int64(load.Tokens)
	}

	tokenCap := s.params.TokenCapFactor * (float64(totalTokens) / float64(len(endpoints)))

	var bounds [numTiers]tierBounds
	for i := range states {
		st := &states[i]
		projected := int64(st.tokens) + int64(reqTokens)
		switch {
		case st.maxCapacity > 0 && projected > int64(st.maxCapacity):
			st.tier = tierOverHBM
		case float64(projected) <= tokenCap:
			st.tier = tierCat2
		default:
			st.tier = tierCat1
		}
		bounds[st.tier].observe(st.requests, st.tokens)
	}

	debugLogger := log.FromContext(ctx).V(logging.DEBUG)
	debugEnabled := debugLogger.Enabled()

	for i, endpoint := range endpoints {
		st := states[i]
		b := bounds[st.tier]
		var score float64
		switch st.tier {
		case tierCat2:
			score = scoreBand(st.requests, b.minSeq, b.maxSeq, st.tokens, b.minTok, b.maxTok, cat2ScoreMax, cat2ScoreSpan)
		case tierCat1:
			score = scoreBand(st.tokens, b.minTok, b.maxTok, st.requests, b.minSeq, b.maxSeq, cat1ScoreMax, cat1ScoreSpan)
		default:
			score = scoreBand(st.tokens, b.minTok, b.maxTok, st.requests, b.minSeq, b.maxSeq, overScoreMax, overScoreSpan)
		}
		scores[endpoint] = score

		if debugEnabled {
			endpointID := ""
			if md := endpoint.GetMetadata(); md != nil {
				endpointID = md.ID.String()
			}
			debugLogger.Info("LengthAdaptiveLoadScorer scoring",
				"endpoint", endpointID,
				"reqTokens", reqTokens,
				"tokenCap", tokenCap,
				"tier", st.tier.String(),
				"inFlightRequests", st.requests,
				"inFlightTokens", st.tokens,
				"maxTokenCapacity", st.maxCapacity,
				"score", score,
			)
		}
	}

	return scores
}
