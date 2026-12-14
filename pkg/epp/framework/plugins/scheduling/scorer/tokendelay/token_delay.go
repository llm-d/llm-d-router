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

// Package tokendelay provides a stateless scheduling scorer that ranks
// candidate endpoints by marginal prefill and queuing delay measured in
// equivalent uncached prefill tokens. See README.md for configuration examples
// and the scoring derivation.
package tokendelay

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"strconv"

	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	extractormetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/metrics"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
)

const (
	// TokenDelayScorerType is the registered plugin type name.
	TokenDelayScorerType = "token-delay-scorer" //#nosec G101 -- plugin type name, not a credential

	// DefaultMaxNumSeqsLabel is the default endpoint metadata label carrying a
	// per-endpoint positive integer max_num_seqs capacity.
	DefaultMaxNumSeqsLabel = "llm-d.ai/max-num-seqs"

	// headroomRate is ln(headroomCeiling), anchoring kappa(z) = 1000^(1 - z)
	// at kappa(1) = 1 (one reserve unit of free headroom) and kappa(0) = 1000.
	headroomRate = 6.907755278982137

	// headroomCeiling is exp(headroomRate), the finite saturation ceiling at z = 0.
	headroomCeiling = 1000.0

	// secantEpsilon guards the finite-jump secant denominator against
	// cancellation when z_0 and z_1 coincide (for example, at full saturation
	// or when capacity is unreported).
	secantEpsilon = 1e-12
)

// Config holds the runtime configuration for TokenDelayScorer.
type Config struct {
	// InFlightLoadProducerName selects a named inflight-load-producer instance.
	// Empty uses the default producer.
	InFlightLoadProducerName string `json:"inFlightLoadProducerName,omitempty"`

	// MaxNumSeqs sets the pool-default sequence-slot limit when > 0 (0 leaves
	// unlabeled endpoints unthrottled by the slot barrier). Per-endpoint values
	// read via MaxNumSeqsLabel override this default.
	MaxNumSeqs int `json:"maxNumSeqs,omitempty"`

	// MaxNumSeqsLabel names the endpoint metadata label carrying a per-endpoint
	// positive integer sequence-slot limit. TokenDelayScorerFactory defaults
	// this to DefaultMaxNumSeqsLabel ("llm-d.ai/max-num-seqs") when omitted;
	// set to "" or null explicitly to disable label lookup. Endpoints without
	// the label fall back to MaxNumSeqs (a no-op when MaxNumSeqs is 0).
	MaxNumSeqsLabel string `json:"maxNumSeqsLabel,omitempty"`

	// PeakPrefillThroughputLabel optionally names an endpoint metadata label
	// carrying static prefill speed (a key in PeakPrefillThroughputByLabel when
	// that map is set, or a positive float string when the map is empty).
	// Unmatched endpoints fall back to the slowest matched tier in the
	// candidate set, or equal weighting when no endpoint matches.
	PeakPrefillThroughputLabel string `json:"peakPrefillThroughputLabel,omitempty"`

	// PeakPrefillThroughputByLabel optionally maps PeakPrefillThroughputLabel
	// values (for example, GPU SKU names) to positive finite prefill speeds.
	// Only relative ratios between candidates affect scores.
	PeakPrefillThroughputByLabel map[string]float64 `json:"peakPrefillThroughputByLabel,omitempty"`
}

// DefaultConfig returns the default TokenDelayScorer configuration, matching
// TokenDelayScorerFactory when no parameters are supplied.
func DefaultConfig() Config {
	return Config{
		MaxNumSeqsLabel: DefaultMaxNumSeqsLabel,
	}
}

// rawConfig mirrors Config with a pointer MaxNumSeqsLabel so JSON decoding
// distinguishes an omitted field (uses DefaultMaxNumSeqsLabel) from an
// explicit "" or null (disables label lookup).
type rawConfig struct {
	InFlightLoadProducerName     string             `json:"inFlightLoadProducerName,omitempty"`
	MaxNumSeqs                   int                `json:"maxNumSeqs,omitempty"`
	MaxNumSeqsLabel              *string            `json:"maxNumSeqsLabel,omitempty"`
	PeakPrefillThroughputLabel   string             `json:"peakPrefillThroughputLabel,omitempty"`
	PeakPrefillThroughputByLabel map[string]float64 `json:"peakPrefillThroughputByLabel,omitempty"`
}

func (c Config) validate() error {
	if c.MaxNumSeqs < 0 {
		return fmt.Errorf("maxNumSeqs must be non-negative, got %d", c.MaxNumSeqs)
	}
	if len(c.PeakPrefillThroughputByLabel) > 0 && c.PeakPrefillThroughputLabel == "" {
		return errors.New("peakPrefillThroughputByLabel requires peakPrefillThroughputLabel to be set")
	}
	for k, v := range c.PeakPrefillThroughputByLabel {
		if !(v > 0) || math.IsInf(v, 0) {
			return fmt.Errorf("peakPrefillThroughputByLabel[%q] must be a finite value > 0, got %v", k, v)
		}
	}
	return nil
}

var (
	_ fwksched.Scorer          = &TokenDelayScorer{}
	_ fwkplugin.ConsumerPlugin = &TokenDelayScorer{}
)

// TokenDelayScorer ranks candidate endpoints by minimizing marginal token
// delay across prefix-cache misses, in-flight prefill backlog, co-resident
// decode contention, KV cache headroom, optional sequence-slot headroom, and
// optional static per-endpoint prefill speed. See README.md for the formula
// and derivation.
type TokenDelayScorer struct {
	typedName                    fwkplugin.TypedName
	inFlightLoadDataKey          fwkplugin.DataKey
	uncachedRequestTokensDataKey fwkplugin.DataKey
	maxNumSeqs                   int
	maxNumSeqsLabel              string
	throughputLabel              string
	throughputByLabel            map[string]float64
}

// TokenDelayScorerFactory decodes and validates JSON parameters on top of
// DefaultConfig. See Config.MaxNumSeqsLabel for omitted versus empty handling.
func TokenDelayScorerFactory(name string, params *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	cfg := DefaultConfig()
	if params != nil {
		defaultLabel := DefaultMaxNumSeqsLabel
		raw := rawConfig{MaxNumSeqsLabel: &defaultLabel}
		if err := params.Decode(&raw); err != nil && !errors.Is(err, io.EOF) {
			return nil, fmt.Errorf("failed to unmarshal token delay scorer config: %w", err)
		}
		cfg = Config{
			InFlightLoadProducerName:     raw.InFlightLoadProducerName,
			MaxNumSeqs:                   raw.MaxNumSeqs,
			PeakPrefillThroughputLabel:   raw.PeakPrefillThroughputLabel,
			PeakPrefillThroughputByLabel: raw.PeakPrefillThroughputByLabel,
		}
		if raw.MaxNumSeqsLabel != nil {
			cfg.MaxNumSeqsLabel = *raw.MaxNumSeqsLabel
		}
	}
	if err := cfg.validate(); err != nil {
		return nil, fmt.Errorf("invalid token delay scorer config: %w", err)
	}
	return NewTokenDelayScorer(name, cfg), nil
}

// NewTokenDelayScorer constructs a TokenDelayScorer directly without factory
// validation. Pass DefaultConfig to match TokenDelayScorerFactory defaults; a
// zero Config leaves MaxNumSeqsLabel empty and disables label lookup. Negative
// MaxNumSeqs values clamp to 0, and non-positive or non-finite throughput map
// entries are ignored during scoring.
func NewTokenDelayScorer(name string, cfg Config) *TokenDelayScorer {
	var byLabel map[string]float64
	if len(cfg.PeakPrefillThroughputByLabel) > 0 {
		byLabel = maps.Clone(cfg.PeakPrefillThroughputByLabel)
	}
	return &TokenDelayScorer{
		typedName:                    fwkplugin.TypedName{Type: TokenDelayScorerType, Name: name},
		inFlightLoadDataKey:          attrconcurrency.InFlightLoadDataKey.WithNonEmptyProducerName(cfg.InFlightLoadProducerName),
		uncachedRequestTokensDataKey: attrconcurrency.UncachedRequestTokensDataKey.WithNonEmptyProducerName(cfg.InFlightLoadProducerName),
		maxNumSeqs:                   max(0, cfg.MaxNumSeqs),
		maxNumSeqsLabel:              cfg.MaxNumSeqsLabel,
		throughputLabel:              cfg.PeakPrefillThroughputLabel,
		throughputByLabel:            byLabel,
	}
}

// TypedName returns the type and name tuple of this plugin instance.
func (s *TokenDelayScorer) TypedName() fwkplugin.TypedName {
	return s.typedName
}

// Category returns Distribution so the scorer balances load, KV headroom, and
// sequence slots while preserving prefix cache affinity in one continuous objective.
func (s *TokenDelayScorer) Category() fwksched.ScorerCategory {
	return fwksched.Distribution
}

// Consumes declares required in-flight load and core engine metrics so startup
// validates data-layer wiring (runtime unupdated scrapes still degrade cleanly
// via Metrics.Updated()), plus optional TokenizedRequest for prompt scale.
func (s *TokenDelayScorer) Consumes() fwkplugin.DataDependencies {
	req := map[fwkplugin.DataKey]any{
		s.inFlightLoadDataKey:          attrconcurrency.InFlightLoad{},
		s.uncachedRequestTokensDataKey: attrconcurrency.UncachedRequestTokens{},
		attrmetrics.ScalarMetricDataKey(extractormetrics.KVCacheUsagePercentKey): attrmetrics.ScalarMetricValue(0),
		attrmetrics.ScalarMetricDataKey(extractormetrics.RunningRequestsSizeKey): attrmetrics.ScalarMetricValue(0),
	}
	if s.maxNumSeqs > 0 || s.maxNumSeqsLabel != "" {
		req[attrmetrics.ScalarMetricDataKey(extractormetrics.WaitingQueueSizeKey)] = attrmetrics.ScalarMetricValue(0)
	}
	return fwkplugin.DataDependencies{
		Required: req,
		Optional: map[fwkplugin.DataKey]any{
			tokenproducer.TokenizedPromptDataKey: fwkrequest.TokenizedRequest{},
		},
	}
}

type endpointEval struct {
	uTokens  float64
	fPeak    float64
	hasFPeak bool
	load     float64
}

type endpointDebug struct {
	qTokens        float64
	nRun           float64
	nTotal         int64
	maxSeqs        int
	metricsUpdated bool
	piRaw          float64
	z0             float64
	z1             float64
	lambdaKV       float64
	lambdaSlot     float64
	fScale         float64
}

// Score ranks candidate endpoints in (0, 1], giving the lowest-cost endpoint
// 1.0 and scaling scores relative to the request prompt length so a saturated
// outlier does not compress margins between healthy endpoints.
func (s *TokenDelayScorer) Score(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	scores := make(map[fwksched.Endpoint]float64, len(endpoints))
	if len(endpoints) == 0 {
		return scores
	}

	evals := make([]endpointEval, len(endpoints))
	maxUncached := 1.0
	minFPeak := math.Inf(1)
	maxFPeak := 0.0
	for i, ep := range endpoints {
		if ep == nil {
			continue
		}
		uTokens := s.uncachedTokens(ep)
		fPeak, hasFPeak := s.endpointThroughput(ep)
		evals[i] = endpointEval{uTokens: uTokens, fPeak: fPeak, hasFPeak: hasFPeak}
		maxUncached = max(maxUncached, uTokens)
		if hasFPeak {
			minFPeak = min(minFPeak, fPeak)
			maxFPeak = max(maxFPeak, fPeak)
		}
	}

	// TokenizedPromptDataKey in Consumes().Optional orders token-producer so it
	// populates request.Body.TokenizedRequest in place.
	var promptTokens int
	if request != nil && request.Body != nil {
		promptTokens = request.Body.TokenizedRequest.TokenCount()
	}
	promptScale := max(maxUncached, float64(promptTokens))

	debugLogger := log.FromContext(ctx).V(logutil.DEBUG)
	debugEnabled := debugLogger.Enabled()
	var debugInfo []endpointDebug
	if debugEnabled {
		debugInfo = make([]endpointDebug, len(endpoints))
	}

	minLoad := math.Inf(1)
	for i, ep := range endpoints {
		if ep == nil {
			continue
		}
		fScale := throughputScale(evals[i].fPeak, evals[i].hasFPeak, minFPeak, maxFPeak)
		load, dbg := s.evaluateEndpoint(ep, evals[i].uTokens, fScale, promptScale)
		evals[i].load = load
		if debugEnabled {
			debugInfo[i] = dbg
		}
		minLoad = min(minLoad, load)
	}

	if math.IsInf(minLoad, 1) {
		return scores
	}

	for i, ep := range endpoints {
		if ep == nil {
			continue
		}
		ev := evals[i]
		score := (minLoad + promptScale) / (ev.load + promptScale)
		scores[ep] = score

		if debugEnabled {
			d := debugInfo[i]
			endpointID := ""
			if md := ep.GetMetadata(); md != nil {
				endpointID = md.ID.String()
			}
			debugLogger.Info("TokenDelayScorer scoring",
				"endpoint", endpointID,
				"qTokens", d.qTokens,
				"uTokens", ev.uTokens,
				"promptScale", promptScale,
				"nRun", d.nRun,
				"nTotal", d.nTotal,
				"maxSeqs", d.maxSeqs,
				"metricsUpdated", d.metricsUpdated,
				"piRaw", d.piRaw,
				"z0", d.z0,
				"z1", d.z1,
				"lambdaKV", d.lambdaKV,
				"lambdaSlot", d.lambdaSlot,
				"fScale", d.fScale,
				"load", ev.load,
				"score", score,
			)
		}
	}

	return scores
}

func (s *TokenDelayScorer) uncachedTokens(ep fwksched.Endpoint) float64 {
	// Every admitted autoregressive request runs at least one token step and
	// allocates at least one output KV token, even on a full-prompt hit.
	if val, ok := ep.Get(s.uncachedRequestTokensDataKey); ok {
		if uncached, ok := val.(*attrconcurrency.UncachedRequestTokens); ok && uncached != nil && uncached.Tokens > 1 {
			return float64(uncached.Tokens)
		}
	}
	return 1.0
}

func (s *TokenDelayScorer) inFlightLoad(ep fwksched.Endpoint) (qTokens float64, inflightReqs int64) {
	if val, ok := ep.Get(s.inFlightLoadDataKey); ok {
		if load, ok := val.(*attrconcurrency.InFlightLoad); ok && load != nil {
			if load.Tokens > 0 {
				qTokens = float64(load.Tokens)
			}
			if load.Requests > 0 {
				inflightReqs = load.Requests
			}
		}
	}
	return qTokens, inflightReqs
}

func throughputScale(fPeak float64, hasFPeak bool, minFPeak, maxFPeak float64) float64 {
	if maxFPeak <= 0 {
		return 1.0
	}
	if hasFPeak {
		return fPeak / maxFPeak
	}
	// Conservatively treat unlabeled or unmapped endpoints like the slowest
	// matched tier so scaling stays invariant to throughput units.
	return minFPeak / maxFPeak
}

func (s *TokenDelayScorer) evaluateEndpoint(ep fwksched.Endpoint, uTokens, fScale, promptScale float64) (float64, endpointDebug) {
	qTokens, inflightReqs := s.inFlightLoad(ep)

	// Keep locally tracked inflightReqs even before the first metrics scrape;
	// KV and running counts stay 0 until metricsUpdated is true.
	var nRun, piRaw, z0, z1, lambdaKV float64
	nTotal := inflightReqs
	m := ep.GetMetrics()
	metricsUpdated := m.Updated()
	if metricsUpdated {
		if m.RunningRequestsSize > 0 {
			nRun = float64(m.RunningRequestsSize)
		}
		// Take max rather than summing so in-flight counts cover scrape lag
		// without double-counting requests already reflected in scraped gauges.
		scrapedTotal := int64(max(0, m.RunningRequestsSize)) + int64(max(0, m.WaitingQueueSize))
		nTotal = max(nTotal, scrapedTotal)
		piRaw, z0, z1, lambdaKV = kvHeadroomMultiplier(m, nRun, uTokens, promptScale)
	}

	var lambdaSlot float64
	maxSeqs := s.endpointMaxNumSeqs(ep)
	if maxSeqs > 0 {
		lambdaSlot = slotHeadroomMultiplier(int64(maxSeqs), nTotal)
	}

	// qTokens is queued ahead of this request and stalls nRun active decoders
	// regardless of where this request lands, so only this request's own
	// uTokens incurs the (1 + nRun) marginal decode-stall multiplier.
	load := (qTokens + (1.0+nRun+lambdaKV)*uTokens + lambdaSlot*promptScale) / fScale
	return load, endpointDebug{
		qTokens:        qTokens,
		nRun:           nRun,
		nTotal:         nTotal,
		maxSeqs:        maxSeqs,
		metricsUpdated: metricsUpdated,
		piRaw:          piRaw,
		z0:             z0,
		z1:             z1,
		lambdaKV:       lambdaKV,
		lambdaSlot:     lambdaSlot,
		fScale:         fScale,
	}
}

// endpointMaxNumSeqs resolves the endpoint's slot limit; missing, malformed,
// or non-positive label values fall back to MaxNumSeqs without failing Score.
func (s *TokenDelayScorer) endpointMaxNumSeqs(ep fwksched.Endpoint) int {
	if s.maxNumSeqsLabel != "" {
		if md := ep.GetMetadata(); md != nil {
			if raw, ok := md.Labels[s.maxNumSeqsLabel]; ok {
				if parsed, err := strconv.Atoi(raw); err == nil && parsed > 0 {
					return parsed
				}
			}
		}
	}
	return s.maxNumSeqs
}

// endpointThroughput resolves an endpoint's static prefill speed. When
// throughputByLabel is non-empty, unmapped values (including numeric strings)
// do not fall back to raw float parsing.
func (s *TokenDelayScorer) endpointThroughput(ep fwksched.Endpoint) (float64, bool) {
	if s.throughputLabel == "" {
		return 0.0, false
	}
	md := ep.GetMetadata()
	if md == nil {
		return 0.0, false
	}
	raw, ok := md.Labels[s.throughputLabel]
	if !ok || raw == "" {
		return 0.0, false
	}
	if len(s.throughputByLabel) > 0 {
		if v, ok := s.throughputByLabel[raw]; ok && v > 0 && !math.IsInf(v, 0) {
			return v, true
		}
		return 0.0, false
	}
	if parsed, err := strconv.ParseFloat(raw, 64); err == nil && parsed > 0 && !math.IsInf(parsed, 0) {
		return parsed, true
	}
	return 0.0, false
}

// kvHeadroomMultiplier prices KV pressure over the free-runway drop [z1, z0]
// caused by allocating uTokens. The reserve M_e / sqrt(max(1, nRun)) is floored
// at one block and one prompt so small caches stay bounded; when capacity is
// unreported (hKV == 0), capacity cancels to the point margin sqrt(n)*(1-pi)/pi.
func kvHeadroomMultiplier(m *fwkdl.Metrics, nRun, uTokens, promptScale float64) (piRaw, z0, z1, lambdaKV float64) {
	piRaw = clamp01(m.KVCacheUsagePercent)
	sqrtN := math.Sqrt(max(1.0, nRun))

	hKV, blockSize := kvCapacityAndBlockSize(m)
	if hKV > 0 {
		mActive := piRaw * hKV
		hFree := hKV * (1.0 - piRaw)
		reserve := max(blockSize, max(promptScale, mActive/sqrtN))
		z0 = hFree / reserve
		z1 = max(0.0, hFree-uTokens) / reserve
	} else {
		zSigma := math.Inf(1)
		if piRaw > 0 {
			zSigma = sqrtN * (1.0 - piRaw) / piRaw
		}
		z0, z1 = zSigma, zSigma
	}

	return piRaw, z0, z1, expSecant(headroomRate, z0, z1)
}

// slotHeadroomMultiplier returns the exact secant average of the exponential
// headroom barrier over one discrete sequence slot, continuing linearly past
// zero free slots so overloaded endpoints stay ordered by slot backlog.
func slotHeadroomMultiplier(maxSeqs, nTotal int64) float64 {
	if nTotal >= maxSeqs {
		return headroomCeiling * (1.0 + headroomRate*(float64(nTotal-maxSeqs)+0.5))
	}
	d := float64(maxSeqs - nTotal)
	return expSecant(headroomRate, d, d-1.0)
}

// expSecant returns the exact secant average of exp(rate * (1 - z)) on [z1, z0].
// Factoring out exp(rate * (1 - z1)) and using Expm1 avoids cancellation when
// d is small and avoids underflow issues when z0 is much larger than z1.
func expSecant(rate, z0, z1 float64) float64 {
	if math.IsInf(z0, 1) {
		return 0.0
	}
	if d := rate * (z0 - z1); d > secantEpsilon {
		return math.Exp(rate*(1.0-z1)) * (-math.Expm1(-d)) / d
	}
	return math.Exp(rate * (1.0 - z0))
}

// kvCapacityAndBlockSize returns the endpoint's KV token capacity and physical
// block size. Standard engines report GPU HBM capacity via CacheBlockSize *
// CacheNumBlocks; offload-only or partial telemetry falls back to
// KvCacheMaxTokenCapacity and finally zero (using the capacity-free margin).
func kvCapacityAndBlockSize(m *fwkdl.Metrics) (hKV, blockSize float64) {
	if m.CacheBlockSize > 0 && m.CacheNumBlocks > 0 {
		return float64(m.CacheBlockSize) * float64(m.CacheNumBlocks), float64(m.CacheBlockSize)
	}
	if m.KvCacheMaxTokenCapacity > 0 {
		return float64(m.KvCacheMaxTokenCapacity), 1.0
	}
	return 0.0, 1.0
}

func clamp01(v float64) float64 {
	if math.IsNaN(v) {
		return 0.0
	}
	return min(max(v, 0.0), 1.0)
}
