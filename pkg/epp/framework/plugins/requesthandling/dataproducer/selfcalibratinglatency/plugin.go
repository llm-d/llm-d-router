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

// Package selfcalibratinglatency implements an in-process analytical TTFT
// latency data producer. It calibrates per-endpoint prefill compute throughput
// (C_max), request service rate (R_req), and fixed non-compute overhead
// (T_prep) online from optional pushed LoadSnapshot attributes (preferring
// fresh Slot-2 frames) and scraped Endpoint.GetMetrics() scalars plus optional
// InFlightLoad attributes, and publishes LatencyPredictionInfo for downstream
// SLO filters, scorers, and admitters.
package selfcalibratinglatency

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	k8stypes "k8s.io/apimachinery/pkg/types"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrlatency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/latency"
	attrloadsnapshot "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/loadsnapshot"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

const (
	// PluginType is the registered plugin type name.
	PluginType = "self-calibrating-latency-producer"

	produceEstimatesStateKey = fwkplugin.StateKey("produce-estimates")
	dispatchStateKey         = fwkplugin.StateKey("dispatch")
)

var (
	_ fwkplugin.Plugin                  = (*Producer)(nil)
	_ fwkplugin.ProducerPlugin          = (*Producer)(nil)
	_ fwkplugin.ConsumerPlugin          = (*Producer)(nil)
	_ fwkplugin.StateDumper             = (*Producer)(nil)
	_ fwkrh.DataProducer                = (*Producer)(nil)
	_ fwkrh.PreRequest                  = (*Producer)(nil)
	_ fwkrh.ResponseBodyProcessor       = (*Producer)(nil)
	_ fwkrh.ResponseBodyEndOfStreamOnly = (*Producer)(nil)
	_ fwkrh.RequestAbandoned            = (*Producer)(nil)
	_ fwkdl.EndpointExtractor           = (*Producer)(nil)
	_ fwkdl.Registrant                  = (*Producer)(nil)
)

// Producer predicts per-endpoint TTFT analytically using online-calibrated
// prefill throughput (C_max), request service rate (R_req), and fixed
// non-compute overhead (T_prep).
type Producer struct {
	typedName   fwkplugin.TypedName
	cfg         resolvedConfig
	pluginState *fwkplugin.PluginState

	latencyPredictionInfoDataKey fwkplugin.DataKey
	prefixMatchDataKey           fwkplugin.DataKey
	inFlightLoadDataKey          fwkplugin.DataKey
	loadSnapshotDataKey          fwkplugin.DataKey
	prefillCapableRoles          map[string]struct{}

	// epMu serializes lifecycle mutations (EventAddOrUpdate / EventDelete) on
	// endpoints. The request hot path never acquires epMu; it reads the
	// copy-on-write snapshot liveEndpointsSnap lock-free.
	epMu              sync.Mutex
	endpoints         map[k8stypes.NamespacedName]*endpointCalibrator
	liveEndpointsSnap atomic.Pointer[map[k8stypes.NamespacedName]*endpointCalibrator]

	// overheadMu guards the bounded fleet-wide raw unqueued TTFT sample ring
	// used to separate fixed base overhead from linear per-token overhead.
	// ResponseBody acquires overheadMu via TryLock so streaming callbacks never
	// block on background calibration; all sorting and Theil-Sen fitting runs
	// outside the lock in CalibrateOnce.
	overheadMu         sync.Mutex
	overheadSamples    overheadSampleRing
	overheadNewSamples int
	overheadHasFitted  bool
	overheadLastCMax   float64
	overheadModel      linearOverheadModel

	fleetSnap atomic.Pointer[fleetCalibration]
	metrics   boundMetrics
	nowFn     func() time.Time
}

// Factory constructs a self-calibrating-latency-producer plugin instance and
// starts its background calibration loop tied to handle.Context().
func Factory(name string, rawParameters *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
	if handle == nil {
		return nil, errors.New("plugin handle is required")
	}
	ctx := handle.Context()
	if ctx == nil {
		ctx = context.Background()
	}

	var cfg Config
	if rawParameters != nil {
		if err := rawParameters.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("failed to parse parameters for plugin %q: %w", name, err)
		}
	}

	p, err := NewProducer(ctx, name, cfg)
	if err != nil {
		return nil, fmt.Errorf("invalid parameters for plugin %q: %w", name, err)
	}
	if err := registerMetrics(handle.Metrics()); err != nil {
		return nil, err
	}
	p.startCalibrationLoop(ctx)
	return p, nil
}

// NewProducer constructs a Producer without starting its background goroutine.
// Tests can drive calibration deterministically via CalibrateOnce.
func NewProducer(ctx context.Context, name string, cfg Config) (*Producer, error) {
	resolved, err := cfg.resolve()
	if err != nil {
		return nil, err
	}
	return newProducerWithResolved(ctx, name, resolved), nil
}

func newProducerWithResolved(ctx context.Context, name string, resolved resolvedConfig) *Producer {
	if ctx == nil {
		ctx = context.Background()
	}
	if name == "" {
		name = PluginType
	}

	p := &Producer{
		typedName:                    fwkplugin.TypedName{Type: PluginType, Name: name},
		cfg:                          resolved,
		pluginState:                  fwkplugin.NewPluginState(ctx),
		latencyPredictionInfoDataKey: attrlatency.LatencyPredictionInfoDataKey.WithNonEmptyProducerName(name),
		prefixMatchDataKey:           attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(resolved.prefixMatchInfoProducerName),
		inFlightLoadDataKey:          attrconcurrency.InFlightLoadDataKey.WithNonEmptyProducerName(resolved.inFlightLoadProducerName),
		loadSnapshotDataKey:          attrloadsnapshot.LoadSnapshotDataKey.WithNonEmptyProducerName(resolved.loadSnapshotProducerName),
		prefillCapableRoles:          bylabel.PrefillCapableRoles(),
		endpoints:                    make(map[k8stypes.NamespacedName]*endpointCalibrator),
		overheadSamples:              newOverheadSampleRing(),
		metrics:                      newBoundMetrics(name),
		nowFn:                        time.Now,
	}

	empty := make(map[k8stypes.NamespacedName]*endpointCalibrator)
	p.liveEndpointsSnap.Store(&empty)
	p.fleetSnap.Store(&fleetCalibration{
		p85ThroughputTokPerSec: resolved.initialThroughputTokPerSec,
		medianFixedOverheadMs:  resolved.initialFixedOverheadMs,
	})
	return p
}

// TypedName implements fwkplugin.Plugin.
func (p *Producer) TypedName() fwkplugin.TypedName { return p.typedName }

// Produces declares the LatencyPredictionInfo attribute written on each
// prefill-capable endpoint.
func (p *Producer) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{
		p.latencyPredictionInfoDataKey: attrlatency.LatencyPredictionInfo{},
	}
}

// Consumes declares TokenizedPrompt as Required (establishing DAG ordering
// after token-producer), prefix match and pushed LoadSnapshot as Optional, and
// in-flight load as Optional only when InFlightBlindWindowWeight > 0.
func (p *Producer) Consumes() fwkplugin.DataDependencies {
	optional := map[fwkplugin.DataKey]any{
		p.prefixMatchDataKey:  attrprefix.PrefixCacheMatchInfo{},
		p.loadSnapshotDataKey: attrloadsnapshot.LoadSnapshot{},
	}
	if p.cfg.inFlightBlindWindowWeight > 0 {
		optional[p.inFlightLoadDataKey] = attrconcurrency.InFlightLoad{}
	}
	return fwkplugin.DataDependencies{
		Required: map[fwkplugin.DataKey]any{
			tokenproducer.TokenizedPromptDataKey: fwkrequest.TokenizedRequest{},
		},
		Optional: optional,
	}
}

// RegisterDependencies subscribes to endpoint lifecycle events so the producer
// tracks live endpoints and cleans up deleted endpoints.
func (p *Producer) RegisterDependencies(r fwkdl.Registrar) error {
	return r.Register(fwkdl.PendingRegistration{
		Owner:      p.TypedName(),
		SourceType: sourcenotifications.EndpointNotificationSourceType,
		Extractor:  p,
		DefaultSource: sourcenotifications.NewEndpointDataSource(
			sourcenotifications.EndpointNotificationSourceType,
			sourcenotifications.EndpointNotificationSourceType,
		),
	})
}

// Extract tracks endpoint additions, replacements, and deletions. Each
// endpointCalibrator holds an immutable endpoint reference; when a Pod is
// recreated under the same ID with a new Endpoint instance, a fresh calibrator
// replaces the old entry via copy-on-write snapshot publication. EventDelete
// checks endpoint pointer identity so a delayed delete cannot evict a recreated
// endpoint.
func (p *Producer) Extract(_ context.Context, event fwkdl.EndpointEvent) error {
	if event.Endpoint == nil || event.Endpoint.GetMetadata() == nil {
		return nil
	}
	id := event.Endpoint.GetMetadata().ID

	p.epMu.Lock()
	defer p.epMu.Unlock()

	switch event.Type {
	case fwkdl.EventAddOrUpdate:
		if cur, exists := p.endpoints[id]; exists && cur.endpoint == event.Endpoint {
			return nil
		}
		p.endpoints[id] = newEndpointCalibrator(event.Endpoint, p.cfg)
		p.publishEndpointMapLocked()

	case fwkdl.EventDelete:
		cur, exists := p.endpoints[id]
		if !exists || cur.endpoint != event.Endpoint {
			return nil
		}
		delete(p.endpoints, id)
		p.publishEndpointMapLocked()
	}
	return nil
}

func (p *Producer) publishEndpointMapLocked() {
	snap := make(map[k8stypes.NamespacedName]*endpointCalibrator, len(p.endpoints))
	for id, ec := range p.endpoints {
		snap[id] = ec
	}
	p.liveEndpointsSnap.Store(&snap)
}

func (p *Producer) startCalibrationLoop(ctx context.Context) {
	go func() {
		ticker := time.NewTicker(p.cfg.calibrationInterval)
		defer ticker.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-ticker.C:
				p.CalibrateOnce()
			}
		}
	}()
}

// CalibrateOnce runs a single background calibration pass across all tracked
// prefill-capable endpoints, updating per-endpoint and fleet-wide atomic
// snapshots.
func (p *Producer) CalibrateOnce() {
	now := p.nowFn()
	epMapPtr := p.liveEndpointsSnap.Load()
	if epMapPtr == nil {
		return
	}
	epMap := *epMapPtr

	type evalResult struct {
		ec      *endpointCalibrator
		outcome ingestOutcome
	}

	results := make([]evalResult, 0, len(epMap))
	ownTokCMaxs := make([]float64, 0, len(epMap))
	ownReqP85s := make([]float64, 0, len(epMap))
	observedTPreps := make([]float64, 0, len(epMap))
	var scratch []float64

	for _, ec := range epMap {
		if ec.endpoint == nil || !p.isPrefillCapable(ec.endpoint.GetMetadata()) {
			continue
		}
		snap, _ := peekLoadSnapshotFromAttrs(ec.endpoint.GetAttributes(), p.loadSnapshotDataKey)
		tel := readEndpointTelemetry(ec.endpoint.GetMetrics(), snap, now, p.cfg)
		outcome, nextScratch := ec.ingestTelemetry(tel, p.cfg, scratch)
		scratch = nextScratch
		results = append(results, evalResult{ec: ec, outcome: outcome})
		if outcome.tokCalibrated && outcome.ownTokCMax >= p.cfg.minThroughputTokPerSec {
			ownTokCMaxs = append(ownTokCMaxs, outcome.ownTokCMax)
		}
		if outcome.reqCalibrated && outcome.ownReqP85 >= p.cfg.minRequestRatePerSec {
			ownReqP85s = append(ownReqP85s, outcome.ownReqP85)
		}
		if tPrep, observed := ec.tryLoadTPrepMs(); observed {
			observedTPreps = append(observedTPreps, tPrep)
		}
	}

	fleetTokP85 := p.cfg.initialThroughputTokPerSec
	if len(ownTokCMaxs) > 0 {
		fleetTokP85 = max(p.cfg.minThroughputTokPerSec, percentile(ownTokCMaxs, throughputQuantile))
	}
	var fleetReqP85 float64
	if len(ownReqP85s) > 0 {
		fleetReqP85 = max(p.cfg.minRequestRatePerSec, percentile(ownReqP85s, throughputQuantile))
	}
	fleetTPrep := p.cfg.initialFixedOverheadMs
	if len(observedTPreps) > 0 {
		fleetTPrep = percentile(observedTPreps, 0.50)
	}

	calibratedCount := 0
	for _, r := range results {
		cMax := fleetTokP85
		if r.outcome.tokCalibrated {
			cMax = max(p.cfg.minThroughputTokPerSec, r.outcome.ownTokCMax)
			calibratedCount++
		}
		rReq := fleetReqP85
		if r.outcome.reqCalibrated {
			rReq = max(p.cfg.minRequestRatePerSec, r.outcome.ownReqP85)
		}
		r.ec.publish(cMax, r.outcome.tokCalibrated, rReq, p.cfg)
	}

	var ratio float64
	if len(results) > 0 {
		ratio = float64(calibratedCount) / float64(len(results))
	}
	linearOverhead := p.refreshLinearOverhead(fleetTokP85, calibratedCount > 0)
	effectiveFleetBaseMs := fleetTPrep
	if linearOverhead.active {
		effectiveFleetBaseMs = linearOverhead.baseMs
	}
	p.fleetSnap.Store(&fleetCalibration{
		p85ThroughputTokPerSec: fleetTokP85,
		p85RequestRatePerSec:   fleetReqP85,
		medianFixedOverheadMs:  effectiveFleetBaseMs,
		linearOverhead:         linearOverhead,
		calibratedRatio:        ratio,
	})

	p.metrics.fleetThroughput.Set(fleetTokP85)
	p.metrics.fleetRequestRate.Set(fleetReqP85)
	p.metrics.fleetFixedOverhead.Set(effectiveFleetBaseMs / 1000.0)
	p.metrics.calibratedRatio.Set(ratio)
}

func (p *Producer) recordOverheadSample(promptTokens, cachedTokens int, observedTTFTMs float64) {
	if promptTokens <= 0 || observedTTFTMs <= 0 || math.IsNaN(observedTTFTMs) || math.IsInf(observedTTFTMs, 0) {
		return
	}
	clampedCached := min(max(0, cachedTokens), promptTokens)
	uncached := promptTokens - clampedCached
	if !p.overheadMu.TryLock() {
		return
	}
	p.overheadSamples.push(overheadSample{
		promptTokens:   float64(promptTokens),
		uncachedTokens: float64(uncached),
		cachedTokens:   float64(clampedCached),
		observedTTFTMs: observedTTFTMs,
	})
	p.overheadNewSamples++
	p.overheadMu.Unlock()
}

func (p *Producer) refreshLinearOverhead(fleetTokP85 float64, hasCalibratedCMax bool) linearOverheadModel {
	if !hasCalibratedCMax || fleetTokP85 <= 0 {
		p.overheadMu.Lock()
		p.overheadModel = linearOverheadModel{}
		p.overheadHasFitted = false
		p.overheadLastCMax = 0
		p.overheadMu.Unlock()
		return linearOverheadModel{}
	}

	p.overheadMu.Lock()
	if p.overheadSamples.count < minOverheadFitSamples {
		model := p.overheadModel
		p.overheadMu.Unlock()
		return model
	}
	cMaxShifted := p.overheadLastCMax <= 0 ||
		math.Abs(fleetTokP85-p.overheadLastCMax)/p.overheadLastCMax >= overheadRefitCMaxRelDelta
	needSamples := 1
	if p.overheadHasFitted {
		needSamples = overheadRefitMinNewSamples
	}
	if !cMaxShifted && p.overheadNewSamples < needSamples {
		model := p.overheadModel
		p.overheadMu.Unlock()
		return model
	}
	samples := p.overheadSamples.snapshot()
	prevModel := p.overheadModel
	p.overheadNewSamples = 0
	p.overheadMu.Unlock()

	model := fitLinearOverhead(samples, fleetTokP85, p.cfg.minFixedOverheadMs, p.cfg.maxFixedOverheadMs, prevModel)
	if model.active && prevModel.active && model.axis == prevModel.axis && !cMaxShifted {
		model.baseMs = clampFloat(
			overheadDampingAlpha*model.baseMs+(1-overheadDampingAlpha)*prevModel.baseMs,
			p.cfg.minFixedOverheadMs, p.cfg.maxFixedOverheadMs,
		)
		model.perTokenMs = clampFloat(
			overheadDampingAlpha*model.perTokenMs+(1-overheadDampingAlpha)*prevModel.perTokenMs,
			0, maxPerTokenOverheadMs,
		)
	}

	p.overheadMu.Lock()
	p.overheadModel = model
	p.overheadHasFitted = true
	p.overheadLastCMax = fleetTokP85
	p.overheadMu.Unlock()
	return model
}

func (p *Producer) isPrefillCapable(md *fwkdl.EndpointMetadata) bool {
	if md == nil {
		return false
	}
	role, defined := md.Labels[p.cfg.endpointRoleLabel]
	if !defined || role == "" {
		// Aggregated (non-disaggregated) endpoints carry no role label.
		return true
	}
	_, ok := p.prefillCapableRoles[role]
	return ok
}

type producerDebugState struct {
	FleetThroughputTokPerS  float64                  `json:"fleetThroughputTokPerSec"`
	FleetRequestRatePerSec  float64                  `json:"fleetRequestRatePerSec"`
	FleetFixedOverheadMs    float64                  `json:"fleetFixedOverheadMs"`
	FleetPerTokenOverheadUs float64                  `json:"fleetPerTokenOverheadUs,omitempty"`
	FleetOverheadSlopeAxis  string                   `json:"fleetOverheadSlopeAxis,omitempty"`
	CalibratedEndpointRatio float64                  `json:"calibratedEndpointRatio"`
	Endpoints               []endpointDebugStateInfo `json:"endpoints"`
	TotalEndpoints          int                      `json:"totalEndpoints"`
	MaxEndpoints            int                      `json:"maxEndpoints"`
	Truncated               bool                     `json:"truncated"`
}

type endpointDebugStateInfo struct {
	Endpoint          string  `json:"endpoint"`
	Origin            string  `json:"origin,omitempty"`
	Calibrated        bool    `json:"calibrated"`
	SampleCount       int     `json:"sampleCount"`
	CMaxTokPerSec     float64 `json:"cMaxTokPerSec"`
	RReqPerSec        float64 `json:"rReqPerSec"`
	ReqRateSamples    int     `json:"reqRateSamples"`
	TPrepMs           float64 `json:"tPrepMs"`
	TPrepObservations int64   `json:"tPrepObservations"`
	AvgUncachedPerReq float64 `json:"avgUncachedPerReq"`
}

// DumpState implements fwkplugin.StateDumper for /debug/plugins/state.
func (p *Producer) DumpState() (json.RawMessage, error) {
	fleet := p.fleetSnap.Load()
	dump := producerDebugState{
		MaxEndpoints: fwkplugin.MaxDebugDumpEndpoints,
	}
	fleetTPrep := p.cfg.initialFixedOverheadMs
	if fleet != nil {
		dump.FleetThroughputTokPerS = fleet.p85ThroughputTokPerSec
		dump.FleetRequestRatePerSec = fleet.p85RequestRatePerSec
		dump.FleetFixedOverheadMs = fleet.medianFixedOverheadMs
		if fleet.linearOverhead.active {
			dump.FleetPerTokenOverheadUs = fleet.linearOverhead.perTokenMs * 1000.0
			dump.FleetOverheadSlopeAxis = fleet.linearOverhead.axis.String()
		}
		dump.CalibratedEndpointRatio = fleet.calibratedRatio
		fleetTPrep = fleet.medianFixedOverheadMs
	}

	epMapPtr := p.liveEndpointsSnap.Load()
	if epMapPtr != nil {
		epMap := *epMapPtr
		dump.Endpoints = make([]endpointDebugStateInfo, 0, len(epMap))
		for id, ec := range epMap {
			if ec.endpoint == nil || !p.isPrefillCapable(ec.endpoint.GetMetadata()) {
				continue
			}
			entry := endpointDebugStateInfo{
				Endpoint:          id.String(),
				TPrepMs:           ec.loadTPrepMs(fleetTPrep),
				TPrepObservations: ec.tPrepObsCount.Load(),
			}
			if snap := ec.published.Load(); snap != nil {
				entry.Origin = snap.lastOrigin
				entry.Calibrated = snap.calibrated
				entry.SampleCount = snap.sampleCount
				entry.CMaxTokPerSec = snap.cMaxTokPerSec
				entry.RReqPerSec = snap.rReqPerSec
				entry.ReqRateSamples = snap.reqRateSamples
				entry.AvgUncachedPerReq = snap.avgUncachedPerReq
			}
			dump.Endpoints = append(dump.Endpoints, entry)
		}
	}

	dump.TotalEndpoints = len(dump.Endpoints)
	slices.SortFunc(dump.Endpoints, func(a, b endpointDebugStateInfo) int {
		return cmp.Compare(a.Endpoint, b.Endpoint)
	})
	if len(dump.Endpoints) > fwkplugin.MaxDebugDumpEndpoints {
		dump.Endpoints = dump.Endpoints[:fwkplugin.MaxDebugDumpEndpoints]
		dump.Truncated = true
	}
	return json.Marshal(dump)
}
