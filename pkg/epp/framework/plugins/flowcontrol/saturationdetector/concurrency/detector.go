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
// Package concurrency implements a synchronous saturation detector and scheduling filter for LLM
// routing. It consumes in-flight requests and tokens data from the Endpoint's AttributeMap
// to provide instantaneous backpressure and protect endpoints from sudden traffic bursts.
//
// For detailed architectural trade-offs and configuration, see the package README.
package concurrency

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"sync"
	"sync/atomic"

	"github.com/go-logr/logr"
	"k8s.io/apimachinery/pkg/labels"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrenginecapacity "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/enginecapacity"
	inflightloadconstants "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload/constants"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

const (
	ConcurrencyDetectorType = "concurrency-detector"
)

// ConcurrencyDetectorFactory instantiates the detector plugin using the provided JSON parameters.
func ConcurrencyDetectorFactory(
	name string,
	params *json.Decoder,
	handle fwkplugin.Handle,
) (fwkplugin.Plugin, error) {
	var apiCfg apiConfig
	if params != nil {
		if err := params.Decode(&apiCfg); err != nil {
			return nil, fmt.Errorf("failed to unmarshal concurrency detector config: %w", err)
		}
	}
	cfg, err := buildConfig(&apiCfg)
	if err != nil {
		return nil, err
	}
	d := newDetector(name, *cfg, log.FromContext(handle.Context()))
	d.handle = handle
	return d, nil
}

var (
	_ fwksched.Filter                        = &detector{}
	_ flowcontrol.SaturationDetector         = &detector{}
	_ flowcontrol.DispatchReservationTracker = &detector{}
	_ flowcontrol.EndpointCapacityReporter   = &detector{}
	_ flowcontrol.PeerDemandConsumer         = &detector{}
	_ flowcontrol.ReservationBoundedDetector = &detector{}
	_ flowcontrol.StageHoldTracker           = &detector{}
)

// detector implements a saturation detector and scheduling filter based on active request concurrency.
type detector struct {
	config                       config
	typedName                    fwkplugin.TypedName
	logger                       logr.Logger
	inFlightLoadDataKey          fwkplugin.DataKey
	uncachedRequestTokensDataKey fwkplugin.DataKey
	engineCapacityDataKey        fwkplugin.DataKey
	claims                       *stageClaims
	// transitionMu keeps Saturation out of a WithLoadTransition call.
	transitionMu sync.RWMutex
	peers        atomic.Pointer[peerSource]
	handle       fwkplugin.Handle
	// warnedConfigFallback records that the built-in-default fallback has already been
	// logged, so the warning is emitted once per detector.
	warnedConfigFallback atomic.Bool
	// warnedEngineLimits holds the distinct engine limits that warnEngineLimit has logged. The slice
	// is replaced and never changed, so Filter reads it without a lock or an allocation.
	warnedEngineLimits atomic.Pointer[[]int64]

	// The fields below serve dynamicBudget; see budget.go.
	inFlightLoadProducerName string
	observedReplicas         atomic.Int64
	appliedReplicas          atomic.Int64
	localLoad                atomic.Pointer[localLoadSource]
	replicaCountMissing      atomic.Bool
}

type peerSource struct{ flowcontrol.PeerDemand }

// newDetector creates a new instance of the Concurrency Detector.
func newDetector(name string, cfg config, logger logr.Logger) *detector {
	typedName := fwkplugin.TypedName{
		Type: ConcurrencyDetectorType,
		Name: name,
	}

	pluginLogger := logger.WithName(typedName.String())
	pluginLogger.V(logutil.DEFAULT).Info("Creating new ConcurrencyDetector",
		"mode", cfg.mode,
		"maxConcurrency", cfg.maxConcurrency,
		"maxTokenConcurrency", cfg.maxTokenConcurrency,
		"headroom", cfg.headroom,
		"failOpen", !cfg.failClosed,
		"endpointOverrides", len(cfg.endpointOverrides),
		"engineCapacityExtractorName", cfg.engineCapacityExtractorName,
		"dynamicBudget", cfg.dynamicBudget)

	if cfg.headroom > 1.0 {
		pluginLogger.Info("Unusually high headroom configured; verify value is a fraction, not a percentage",
			"headroom", cfg.headroom,
			"effectiveBurst", fmt.Sprintf("%.0f%%", cfg.headroom*100))
	}
	// A selector that matches no pod fails silently to the pool-level values, so the resolved
	// selectors are logged for comparison against the pod labels.
	for i, o := range cfg.endpointOverrides {
		pluginLogger.Info("Endpoint override",
			"index", i,
			"selector", o.selector.String(),
			"maxConcurrency", o.maxConcurrency,
			"maxTokenConcurrency", o.maxTokenConcurrency)
	}

	producerName := cfg.inFlightLoadProducerName
	if producerName == "" {
		producerName = inflightloadconstants.InFlightLoadProducerType
	}
	return &detector{
		config:                       cfg,
		typedName:                    typedName,
		logger:                       pluginLogger,
		inFlightLoadDataKey:          attrconcurrency.InFlightLoadDataKey.WithNonEmptyProducerName(cfg.inFlightLoadProducerName),
		uncachedRequestTokensDataKey: attrconcurrency.UncachedRequestTokensDataKey.WithNonEmptyProducerName(cfg.inFlightLoadProducerName),
		engineCapacityDataKey:        attrenginecapacity.EngineCapacityAttributeKey.WithNonEmptyProducerName(cfg.engineCapacityExtractorName),
		inFlightLoadProducerName:     producerName,
		claims:                       newStageClaims(),
	}
}

// loadFor returns the in-flight load the detector compares against an endpoint's capacity.
// When local is non-nil (dynamicBudget is dividing), the request count is this replica's own,
// because the request capacity is only this replica's share; tokens keep the attribute value.
// Until a replica count is known, local is nil and the aggregate attribute is used with the
// full limit.
func (d *detector) loadFor(meta *datalayer.EndpointMetadata, m datalayer.AttributeMap, local datalayer.LocalInFlightLoadReader) attrconcurrency.InFlightLoad {
	if local != nil && meta != nil {
		requests, _ := local.LocalInFlightLoad(meta.ID.String())
		if d.config.mode == modeRequests {
			return attrconcurrency.InFlightLoad{Requests: requests}
		}
		return attrconcurrency.InFlightLoad{Requests: requests, Tokens: d.getLoad(m).Tokens}
	}
	return *d.getLoad(m)
}

// requestCapacityFor returns capacityFor with the request capacity divided across replicas
// when dynamicBudget is dividing. replicas is ignored otherwise.
func (d *detector) requestCapacityFor(meta *datalayer.EndpointMetadata, attrs datalayer.AttributeMap, replicas int, divide bool) (requests, tokens int64) {
	engine := d.engineCapacity(attrs)
	capacity, tokens, _, _ := d.resolveCapacity(meta, engine)
	requests, sharing := capacity, 1
	if d.config.dynamicBudget && divide && capacity > 0 {
		requests, sharing = d.requestShare(capacity, replicas), replicas
	}
	if engine != nil {
		d.warnEngineLimit(meta, engine, capacity, requests, sharing)
	}
	return requests, tokens
}

// TypedName returns the type and name tuple of this plugin instance.
func (d *detector) TypedName() fwkplugin.TypedName {
	return d.typedName
}

func (d *detector) Consumes() fwkplugin.DataDependencies {
	required := map[fwkplugin.DataKey]any{
		d.inFlightLoadDataKey: attrconcurrency.InFlightLoad{},
	}
	if d.config.mode == modeTokens || d.config.mode == modeHybrid {
		required[d.uncachedRequestTokensDataKey] = attrconcurrency.UncachedRequestTokens{}
	}
	return fwkplugin.DataDependencies{
		Required: required,
		// The engine capacity attribute exists only when an engine-capacity-extractor is
		// configured; without it every endpoint resolves to the configured capacity.
		Optional: map[fwkplugin.DataKey]any{
			d.engineCapacityDataKey: attrenginecapacity.EngineCapacity{},
		},
	}
}

// capacityFor returns the request and token capacity of an endpoint and the source each
// limit resolved from. Each limit follows the same resolution chain: a matching endpoint
// override entry that sets the limit, else the operator-configured pool-level value, else
// the engine-derived value from the endpoint's EngineCapacity attribute, else the built-in
// default. Leaving maxConcurrency and maxTokenConcurrency unset makes the engine-derived
// value authoritative for endpoints whose engine limits are discoverable.
func (d *detector) capacityFor(meta *datalayer.EndpointMetadata, attrs datalayer.AttributeMap) (requests, tokens int64, reqSource, tokSource flowcontrol.CapacitySource) {
	return d.resolveCapacity(meta, d.engineCapacity(attrs))
}

// engineCapacity returns the endpoint's EngineCapacity attribute, or nil without one.
func (d *detector) engineCapacity(attrs datalayer.AttributeMap) *attrenginecapacity.EngineCapacity {
	if attrs == nil {
		return nil
	}
	val, ok := attrs.Get(d.engineCapacityDataKey)
	if !ok {
		return nil
	}
	engine, _ := val.(*attrenginecapacity.EngineCapacity)
	return engine
}

// resolveCapacity is capacityFor with the engine's limits, or nil, already read.
func (d *detector) resolveCapacity(meta *datalayer.EndpointMetadata, engine *attrenginecapacity.EngineCapacity) (requests, tokens int64, reqSource, tokSource flowcontrol.CapacitySource) {
	var override *endpointOverride
	if meta != nil && len(d.config.endpointOverrides) > 0 {
		set := labels.Set(meta.Labels)
		for i := range d.config.endpointOverrides {
			if d.config.endpointOverrides[i].selector.Matches(set) {
				override = &d.config.endpointOverrides[i]
				break
			}
		}
	}

	var overrideSeqs, overrideTokens *int64
	if override != nil {
		overrideSeqs, overrideTokens = override.maxConcurrency, override.maxTokenConcurrency
	}
	// Engine-derived capacity applies to the request limit only.
	var engineSeqs *int64
	if engine != nil {
		engineSeqs = engine.MaxNumSeqs
	}
	requests, reqSource = resolveLimit(overrideSeqs, d.config.explicitMaxConcurrency, engineSeqs, d.config.maxConcurrency)
	tokens, tokSource = resolveLimit(overrideTokens, d.config.explicitMaxTokenConcurrency, nil, d.config.maxTokenConcurrency)

	// A limit that resolved from the built-in default means neither an override nor the
	// operator configured it.
	d.warnConfigFallback(meta,
		overrideSeqs == nil && d.config.explicitMaxConcurrency == nil && engineSeqs == nil,
		overrideTokens == nil && d.config.explicitMaxTokenConcurrency == nil,
		requests, tokens)
	return requests, tokens, reqSource, tokSource
}

// warnEngineLimit logs that Filter admits more requests to the endpoint than its engine accepts:
// the ones it runs and the ones that can wait. It logs once for each distinct number of requests that
// an engine accepts. capacity is the endpoint's request capacity, and share the part of it that each
// of the replicas enforces.
func (d *detector) warnEngineLimit(meta *datalayer.EndpointMetadata, engine *attrenginecapacity.EngineCapacity, capacity, share int64, replicas int) {
	d.warnEngineLimitAt(meta, engine, capacity, totalBurstLimit(share, d.config.headroom, replicas), replicas)
}

func totalBurstLimit(share int64, headroom float64, replicas int) int64 {
	limit := burstLimit(share, headroom)
	// A large share or headroom takes burstLimit past the range of int64, where the conversion of
	// the float can turn negative.
	if (share > 0 && limit <= 0) || limit > math.MaxInt64/int64(replicas) {
		return math.MaxInt64
	}
	return limit * int64(replicas)
}

func saturatingAdd(a, b int64) int64 {
	if b > 0 && a > math.MaxInt64-b {
		return math.MaxInt64
	}
	return a + b
}

func saturatingMul(a, b int64) int64 {
	if a > 0 && b > 0 && a > math.MaxInt64/b {
		return math.MaxInt64
	}
	return a * b
}

func (d *detector) warnContinuationEngineLimit(e fwksched.Endpoint, allowance int64, replicas int, divide bool, local datalayer.LocalInFlightLoadReader) {
	engine := d.engineCapacity(e)
	if engine == nil {
		return
	}
	meta := e.GetMetadata()
	capacity, _, _, _ := d.resolveCapacity(meta, engine)
	share, sharing := capacity, 1
	if d.config.dynamicBudget && divide && capacity > 0 {
		share, sharing = d.requestShare(capacity, replicas), replicas
	}
	effective := saturatingAdd(totalBurstLimit(share, d.config.headroom, sharing), saturatingMul(allowance, int64(sharing)))
	postLoad := saturatingAdd(d.loadFor(meta, e, local).Requests, 1)
	if divide {
		postLoad = max(postLoad, saturatingAdd(d.getLoad(e).Requests, 1))
	}
	d.warnEngineLimitAt(meta, engine, capacity, max(effective, postLoad), sharing)
}

func (d *detector) warnEngineLimitAt(meta *datalayer.EndpointMetadata, engine *attrenginecapacity.EngineCapacity, capacity, limit int64, replicas int) {
	if d.config.mode == modeTokens || meta == nil || engine.MaxNumSeqs == nil || engine.MaxQueuedRequests == nil {
		return
	}
	if *engine.MaxNumSeqs < 0 || *engine.MaxQueuedRequests < 0 {
		return
	}
	if limit-*engine.MaxNumSeqs <= *engine.MaxQueuedRequests {
		return
	}
	// The engine accepts fewer requests than limit, so the sum cannot overflow.
	accepted := *engine.MaxNumSeqs + *engine.MaxQueuedRequests
	for {
		warned := d.warnedEngineLimits.Load()
		if warned != nil && slices.Contains(*warned, accepted) {
			return
		}
		next := []int64{accepted}
		if warned != nil {
			next = append(next, *warned...)
		}
		if d.warnedEngineLimits.CompareAndSwap(warned, &next) {
			break
		}
	}
	d.logger.Info("Request limit is above the requests the engine accepts, so requests can go to an endpoint that rejects them; "+
		"lower maxConcurrency or headroom, set endpointOverrides for this endpoint, or raise the engine's queue cap",
		"endpoint", meta.ID.String(),
		"requestLimit", limit,
		"maxConcurrency", capacity,
		"headroom", d.config.headroom,
		"replicas", replicas,
		"engineMaxNumSeqs", *engine.MaxNumSeqs,
		"engineQueueCap", *engine.MaxQueuedRequests)
}

// warnConfigFallback logs one warning the first time a limit the active mode evaluates resolves
// from the built-in default, naming the endpoint that triggered it.
func (d *detector) warnConfigFallback(meta *datalayer.EndpointMetadata, reqDefaulted, tokDefaulted bool, requests, tokens int64) {
	reqFallback := d.config.mode != modeTokens && reqDefaulted
	tokFallback := d.config.mode != modeRequests && tokDefaulted
	if (!reqFallback && !tokFallback) || meta == nil {
		return
	}
	if !d.warnedConfigFallback.CompareAndSwap(false, true) {
		return
	}
	d.logger.V(logutil.DEFAULT).Info(
		"Endpoint capacity resolved from the built-in default; no override matched, no capacity was configured, and the engine's limits are unknown",
		"endpoint", meta.ID.String(),
		"maxConcurrency", requests,
		"maxTokenConcurrency", tokens,
	)
}

// resolveLimit applies the capacity resolution chain to one limit: the matching override
// entry's value when it sets the limit, else the operator-configured pool-level value, else
// the engine-derived value, else the built-in default.
func resolveLimit(override, explicit, engine *int64, poolDefault int64) (int64, flowcontrol.CapacitySource) {
	switch {
	case override != nil:
		return *override, flowcontrol.CapacitySourceOverride
	case explicit != nil:
		return *explicit, flowcontrol.CapacitySourceConfig
	case engine != nil:
		return *engine, flowcontrol.CapacitySourceEngine
	default:
		return poolDefault, flowcontrol.CapacitySourceDefault
	}
}

func (d *detector) getLoad(m datalayer.AttributeMap) *attrconcurrency.InFlightLoad {
	if val, ok := m.Get(d.inFlightLoadDataKey); ok {
		if load, ok := val.(*attrconcurrency.InFlightLoad); ok {
			return load
		}
	}

	return &attrconcurrency.InFlightLoad{}
}

// ReserveDispatch accounts for a request in the interval after flow-control dispatch and before
// the in-flight load producer publishes it through PreRequest.
func (d *detector) ReserveDispatch(requestID string) bool {
	return d.claims.update(requestID, func(r *claim) bool {
		changed := !r.dispatched
		r.dispatched = true
		return changed
	})
}

// SetPeerDemand implements flowcontrol.PeerDemandConsumer. Requests a peer replica released from its queue and
// has not placed yet count as pending dispatches, since no endpoint shows them until the peer places them.
func (d *detector) SetPeerDemand(peers flowcontrol.PeerDemand) {
	if peers == nil || d.inFlightLoadIsLocal() {
		d.peers.Store(nil)
		return
	}
	d.peers.Store(&peerSource{peers})
}

// inFlightLoadIsLocal reports whether the in-flight load producer opted out of cross-replica sync. Its counts then
// hold no request a peer placed, so a request a peer has not placed yet does not count either.
func (d *detector) inFlightLoadIsLocal() bool {
	if d.handle == nil {
		return false
	}
	name := d.config.inFlightLoadProducerName
	if name == "" {
		name = inflightloadconstants.InFlightLoadProducerType
	}
	producer, ok := d.handle.Plugin(name).(datalayer.CrossReplicaContributor)
	return ok && producer.CrossReplicaState().SyncDisabled
}

// ReleaseDispatch removes a dispatch reservation. Duplicate and unknown releases are no-ops.
func (d *detector) ReleaseDispatch(requestID string) bool {
	return d.claims.update(requestID, func(r *claim) bool {
		changed := r.dispatched
		r.dispatched = false
		return changed
	})
}

// ReservationsBoundSaturation is true only in requests mode: tokens mode ignores dispatch
// reservations, and hybrid mode evaluates token and per-endpoint ratios that reservations do not
// update.
func (d *detector) ReservationsBoundSaturation() bool {
	return d.config.mode == modeRequests
}

// getIncomingTokens returns the uncached tokens the current request would add to the endpoint.
func (d *detector) getIncomingTokens(m datalayer.AttributeMap) int64 {
	if val, ok := m.Get(d.uncachedRequestTokensDataKey); ok {
		if tokens, ok := val.(*attrconcurrency.UncachedRequestTokens); ok && tokens.Tokens > 0 {
			return tokens.Tokens
		}
	}
	return 0
}

// Saturation calculates the saturation level of the pool.
//
// In "requests" mode it returns an aggregate signal, evaluated as:
//
//	Saturation = Total Inflight / Total Capacity.
//
// In "tokens" mode each endpoint's in-flight token count is capped at its token
// capacity before summing, so a single oversized request admitted onto an idle
// endpoint cannot saturate the pool while other endpoints have token capacity.
//
// In "hybrid" mode saturation is the largest of three terms: the per-endpoint
// max(requestRatio, clampedTokenRatio) averaged across endpoints, the aggregate
// request ratio (including pending dispatches) and the clamped aggregate token
// ratio. Evaluating each endpoint independently ensures an endpoint saturated on
// either dimension is reflected in the pool signal; the aggregate ratios cover
// endpoints whose capacity exceeds the average.
//
// The inflight counts are read from the InFlightLoad attribute, which the
// InFlightLoadProducer increments at dispatch and decrements on request
// completion, so the signal already reflects completions with no scrape lag.
func (d *detector) Saturation(ctx context.Context, endpoints []datalayer.Endpoint) float64 {
	d.transitionMu.RLock()
	defer d.transitionMu.RUnlock()
	stage := flowcontrol.SaturationStageFromContext(ctx)
	if len(endpoints) == 0 {
		d.recordCapacity(stage, 0, 0)
		if d.config.dynamicBudget && d.appliedReplicas.Load() > 0 {
			metrics.RecordFlowControlLocalInflightRequests(d.typedName.Name, stage, 0)
		}
		return 1.0
	}

	replicas := 1
	divide := false
	var local datalayer.LocalInFlightLoadReader
	if d.config.dynamicBudget {
		replicas, divide = d.budgetDivision()
		if divide {
			local = d.resolveLocalLoadReader()
		}
	}
	// A request gets its endpoint load before it gives up its claim. Reading the claims before the
	// loads therefore never misses a request that moves between the two reads.
	claimed, runAhead := d.claims.on(stage, flowcontrol.StageHoldsExcluded(ctx))
	// Rounded down, so the shares of all replicas together stay within the limit.
	runAhead /= int64(replicas)
	if runAhead > 0 && flowcontrol.RunAheadExcluded(ctx) {
		runAhead = 0
	}
	n := float64(len(endpoints))
	// Valid endpoint overrides can sum to more than MaxInt64.
	var reqInflight, reqCapacity, tokInflight, tokCapacity float64
	var endpointCount int
	var hybridSatSum float64
	for _, e := range endpoints {
		if e == nil {
			continue
		}

		endpointCount++
		meta := e.GetMetadata()
		reqCap, tokCap := d.requestCapacityFor(meta, e.GetAttributes(), replicas, divide)
		reqCapacity += float64(reqCap)
		tokCapacity += float64(tokCap)

		if meta == nil {
			continue
		}

		load := d.loadFor(meta, e.GetAttributes(), local)
		reqInflight += float64(load.Requests)
		// Cap each endpoint's token contribution at its capacity so an oversized
		// request on one endpoint does not mask available token capacity on peers.
		clampedTokens := min(load.Tokens, tokCap)
		tokInflight += float64(clampedTokens)
		var reqRatio float64
		switch {
		case reqCap <= 0:
			reqRatio = ratio(float64(load.Requests), 0)
		case runAhead == 0:
			reqRatio = ratio(float64(load.Requests), float64(reqCap))
		default:
			reqRatio = ratio(float64(load.Requests)*n, float64(reqCap)*n+float64(runAhead))
		}
		hybridSatSum += max(
			reqRatio,
			ratio(float64(clampedTokens), float64(tokCap)),
		)
	}
	d.recordCapacity(stage, metricCount(reqCapacity), metricCount(tokCapacity))
	if divide {
		metrics.RecordFlowControlLocalInflightRequests(d.typedName.Name, stage, metricCount(reqInflight))
	}
	if d.config.mode == modeTokens {
		// Token saturation counts no dispatches, so it skips the peer view.
		return ratio(tokInflight, tokCapacity)
	}
	if reqCapacity > 0 { // a stage without capacity stays saturated
		reqCapacity += float64(runAhead)
	}
	reqInflight += float64(claimed)
	// When the request capacity is this replica's share, peer dispatches, like peer
	// in-flight requests, do not count against it.
	if peers := d.peers.Load(); peers != nil && !divide {
		if dispatching, ok := peers.DispatchingRequests(); ok {
			// Any count at or above capacity saturates the pool, so the bound changes no decision.
			reqInflight += min(float64(dispatching), reqCapacity)
		}
	}

	switch d.config.mode {
	case modeHybrid:
		if endpointCount == 0 {
			return 1.0
		}
		// The aggregate ratios cover endpoints whose capacity exceeds the average, and the
		// request ratio also counts pending dispatches. With uniform capacities the token
		// ratio never exceeds the per-endpoint average.
		return max(
			hybridSatSum/float64(endpointCount),
			ratio(reqInflight, reqCapacity),
			ratio(tokInflight, tokCapacity),
		)
	default:
		return ratio(reqInflight, reqCapacity)
	}
}

// recordCapacity exports the aggregate capacity in the unit(s) the configured mode evaluates.
func (d *detector) recordCapacity(stage string, reqCapacity, tokCapacity int64) {
	if d.config.mode != modeTokens {
		metrics.RecordFlowControlDetectorCapacity(d.typedName.Name, stage, "requests", reqCapacity)
	}
	if d.config.mode != modeRequests {
		metrics.RecordFlowControlDetectorCapacity(d.typedName.Name, stage, "tokens", tokCapacity)
	}
}

// EndpointCapacity implements flowcontrol.EndpointCapacityReporter: the sum of the resolved
// request and token capacity of the given endpoints, bucketed by the source each limit
// resolved from. Every source is present in the returned maps, so consumers can record a
// zero for a source no endpoint resolved from. The engine source can only be nonzero for the
// request unit: the token limit never resolves from the engine.
func (d *detector) EndpointCapacity(endpoints []datalayer.Endpoint) (map[flowcontrol.CapacitySource]int64, map[flowcontrol.CapacitySource]int64) {
	requests := newCapacityBySource()
	tokens := newCapacityBySource()
	for _, e := range endpoints {
		if e == nil {
			continue
		}
		reqCap, tokCap, reqSource, tokSource := d.capacityFor(e.GetMetadata(), e.GetAttributes())
		requests[reqSource] += reqCap
		tokens[tokSource] += tokCap
	}
	return requests, tokens
}

// newCapacityBySource returns a map with every capacity source present at zero.
func newCapacityBySource() map[flowcontrol.CapacitySource]int64 {
	return map[flowcontrol.CapacitySource]int64{
		flowcontrol.CapacitySourceOverride: 0,
		flowcontrol.CapacitySourceEngine:   0,
		flowcontrol.CapacitySourceConfig:   0,
		flowcontrol.CapacitySourceDefault:  0,
	}
}

// The metric recorders take int64 even when the pool total exceeds that range.
func metricCount(total float64) int64 {
	if total >= math.MaxInt64 {
		return math.MaxInt64
	}
	return int64(total)
}

// ratio computes inflight/capacity, failing closed (1.0) when capacity is zero.
func ratio(inflight, capacity float64) float64 {
	if capacity == 0 {
		return 1.0
	}
	return inflight / capacity
}

// Filter blocks traffic to specific endpoints that would exceed their safety limits.
//
// It applies a relaxed limit (Capacity * (1 + Headroom)) to allow for scheduling flexibility and burst tolerance.
// In "tokens" and "hybrid" mode the endpoint's token load includes the uncached tokens this request would add
// to it, so an endpoint is dropped when admitting the request would take it over the limit. An endpoint with no
// in-flight tokens always passes the token check: it is the best placement the pool can offer a request that
// is larger than the limit. In "hybrid" mode an endpoint is also dropped when its request load reaches the limit.
// If all endpoints are filtered out, the filter fails open and returns all endpoints, unless FailOpen is false.
func (d *detector) Filter(
	ctx context.Context,
	_ *fwksched.InferenceRequest,
	endpoints []fwksched.Endpoint,
) []fwksched.Endpoint {
	// Pre-allocate assuming most endpoints will pass the filter to minimize allocations.
	filtered := make([]fwksched.Endpoint, 0, len(endpoints))

	// A later decode-filter can discard every candidate that passed the ordinary limit.
	continuation := flowcontrol.IsAdmittedDecodeContinuation(ctx)
	eligible := func(e fwksched.Endpoint) bool {
		if e == nil || !continuation {
			return e != nil
		}
		_, decode := bylabel.EndpointServesStages(e.GetMetadata())
		return decode
	}

	countIncoming := d.config.mode == modeTokens || d.config.mode == modeHybrid
	replicas := 1
	divide := false
	var local datalayer.LocalInFlightLoadReader
	if d.config.dynamicBudget {
		replicas, divide = d.budgetDivision()
		if divide {
			local = d.resolveLocalLoadReader()
		}
	}

	for _, e := range endpoints {
		if !eligible(e) {
			continue
		}
		reqCap, tokCap := d.requestCapacityFor(e.GetMetadata(), e, replicas, divide)
		reqLimit := burstLimit(reqCap, d.config.headroom)
		tokLimit := burstLimit(tokCap, d.config.headroom)
		load := d.loadFor(e.GetMetadata(), e, local)
		var incomingTokens int64
		if countIncoming {
			incomingTokens = d.getIncomingTokens(e)
		}

		if d.admits(load, incomingTokens, reqLimit, tokLimit) {
			filtered = append(filtered, e)
		}
	}
	if len(filtered) == 0 && d.config.failClosed && d.config.mode != modeTokens && continuation {
		d.claims.mu.Lock()
		limit, active := d.claims.runAhead[flowcontrol.SaturationStageDecode]
		d.claims.mu.Unlock()
		if active {
			// Prefer every endpoint within the extra allowance. Otherwise keep the least loaded ties.
			best, allowance := int64(math.MaxInt64), limit/int64(replicas)
			for _, e := range endpoints {
				if !eligible(e) {
					continue
				}
				req, tok := d.requestCapacityFor(e.GetMetadata(), e, replicas, divide)
				load := d.loadFor(e.GetMetadata(), e, local)
				if req <= 0 || d.config.mode == modeHybrid && !tokensFit(load.Tokens, d.getIncomingTokens(e), burstLimit(tok, d.config.headroom)) {
					continue
				}
				rank := load.Requests
				if rank-allowance < burstLimit(req, d.config.headroom) {
					rank = -1
				}
				if rank < best {
					best, filtered = rank, filtered[:0]
				}
				if rank == best {
					filtered = append(filtered, e)
				}
			}
			for _, e := range filtered {
				d.warnContinuationEngineLimit(e, allowance, replicas, divide, local)
			}
		}
	}
	if len(filtered) == 0 && !d.config.failClosed {
		for _, e := range endpoints {
			if eligible(e) {
				filtered = append(filtered, e)
			}
		}
		if len(filtered) > 0 {
			metrics.RecordConcurrencyDetectorFilterFailOpen(d.typedName.Name)
		}
	}
	return filtered
}

// FailsOpen reports whether Filter returns every endpoint when all are over
// their limit, which hides from a caller that no endpoint has room.
func (d *detector) FailsOpen() bool {
	return !d.config.failClosed
}

// burstLimit returns capacity * (1 + headroom) rounded down. float64 stores a headroom such as 0.15
// slightly low, so 100 * 1.15 evaluates to 114.99999999999999. The float64 error of the product is
// below 1e-15 of its value, so a product within 1e-14 of its value from an integer is taken as that
// integer, and any larger fraction is rounded down.
func burstLimit(capacity int64, headroom float64) int64 {
	limit := float64(capacity) * (1.0 + headroom)
	if rounded := math.Round(limit); math.Abs(limit-rounded) <= 1e-14*limit {
		return int64(rounded)
	}
	return int64(limit)
}

func tokensFit(loadTokens, incomingTokens, tokLimit int64) bool {
	return tokLimit > 0 && loadTokens < tokLimit && (loadTokens == 0 || incomingTokens <= tokLimit-loadTokens)
}

// admits reports whether an endpoint can take the request within its safety limit for the active mode.
// An endpoint must be below each limit, and its token load plus the request's tokens must fit within
// the token limit unless the endpoint has no in-flight tokens.
func (d *detector) admits(load attrconcurrency.InFlightLoad, incomingTokens, reqLimit, tokLimit int64) bool {
	switch d.config.mode {
	case modeTokens:
		return tokensFit(load.Tokens, incomingTokens, tokLimit)
	case modeHybrid:
		return load.Requests < reqLimit && tokensFit(load.Tokens, incomingTokens, tokLimit)
	default:
		return load.Requests < reqLimit
	}
}
