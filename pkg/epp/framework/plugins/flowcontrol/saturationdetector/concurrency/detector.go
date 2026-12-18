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
	return newDetector(name, *cfg, log.FromContext(handle.Context())), nil
}

var (
	_ fwksched.Filter                        = &detector{}
	_ flowcontrol.SaturationDetector         = &detector{}
	_ flowcontrol.DispatchReservationTracker = &detector{}
	_ flowcontrol.PeerDemandConsumer         = &detector{}
	_ flowcontrol.ReservationBoundedDetector = &detector{}
)

// detector implements a saturation detector and scheduling filter based on active request concurrency.
type detector struct {
	config                       config
	typedName                    fwkplugin.TypedName
	inFlightLoadDataKey          fwkplugin.DataKey
	uncachedRequestTokensDataKey fwkplugin.DataKey
	dispatchReservations         sync.Map
	pendingDispatches            atomic.Int64
	peers                        atomic.Pointer[peerSource]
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
		"endpointOverrides", len(cfg.endpointOverrides))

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

	return &detector{
		config:                       cfg,
		typedName:                    typedName,
		inFlightLoadDataKey:          attrconcurrency.InFlightLoadDataKey.WithNonEmptyProducerName(cfg.inFlightLoadProducerName),
		uncachedRequestTokensDataKey: attrconcurrency.UncachedRequestTokensDataKey.WithNonEmptyProducerName(cfg.inFlightLoadProducerName),
	}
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
	}
}

// capacityFor returns the request and token capacity of an endpoint: the first endpoint
// override whose selector matches the endpoint's labels, or the pool-level values.
func (d *detector) capacityFor(meta *datalayer.EndpointMetadata) (requests, tokens int64) {
	if meta != nil && len(d.config.endpointOverrides) > 0 {
		set := labels.Set(meta.Labels)
		for _, o := range d.config.endpointOverrides {
			if o.selector.Matches(set) {
				return o.maxConcurrency, o.maxTokenConcurrency
			}
		}
	}
	return d.config.maxConcurrency, d.config.maxTokenConcurrency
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
	if requestID == "" {
		return false
	}
	if _, loaded := d.dispatchReservations.LoadOrStore(requestID, struct{}{}); loaded {
		return false
	}
	d.pendingDispatches.Add(1)
	return true
}

// SetPeerDemand implements flowcontrol.PeerDemandConsumer. Requests a peer replica released from its queue and
// has not placed yet count as pending dispatches, since no endpoint shows them until the peer places them.
func (d *detector) SetPeerDemand(peers flowcontrol.PeerDemand) {
	if peers == nil {
		d.peers.Store(nil)
		return
	}
	d.peers.Store(&peerSource{peers})
}

// ReleaseDispatch removes a dispatch reservation. Duplicate and unknown releases are no-ops.
func (d *detector) ReleaseDispatch(requestID string) bool {
	if requestID == "" {
		return false
	}
	if _, loaded := d.dispatchReservations.LoadAndDelete(requestID); !loaded {
		return false
	}
	d.pendingDispatches.Add(-1)
	return true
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
	stage := flowcontrol.SaturationStageFromContext(ctx)
	if len(endpoints) == 0 {
		d.recordCapacity(stage, 0, 0)
		return 1.0
	}

	var reqInflight, reqCapacity, tokInflight, tokCapacity int64
	var endpointCount int
	var hybridSatSum float64
	for _, e := range endpoints {
		if e == nil {
			continue
		}

		endpointCount++
		meta := e.GetMetadata()
		reqCap, tokCap := d.capacityFor(meta)
		reqCapacity += reqCap
		tokCapacity += tokCap

		if meta == nil {
			continue
		}

		load := d.getLoad(e.GetAttributes())
		reqInflight += load.Requests
		// Cap each endpoint's token contribution at its capacity so an oversized
		// request on one endpoint does not mask available token capacity on peers.
		clampedTokens := min(load.Tokens, tokCap)
		tokInflight += clampedTokens
		hybridSatSum += max(
			ratio(load.Requests, reqCap),
			ratio(clampedTokens, tokCap),
		)
	}
	d.recordCapacity(stage, reqCapacity, tokCapacity)
	if d.config.mode == modeTokens {
		// Token saturation counts no dispatches, so it skips the peer view.
		return ratio(tokInflight, tokCapacity)
	}
	pendingDispatches := d.pendingRequests(reqCapacity)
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
			ratio(reqInflight+pendingDispatches, reqCapacity),
			ratio(tokInflight, tokCapacity),
		)
	default:
		return ratio(reqInflight+pendingDispatches, reqCapacity)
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

// ratio computes inflight/capacity, failing closed (1.0) when capacity is zero.
func ratio(inflight, capacity int64) float64 {
	if capacity == 0 {
		return 1.0
	}
	return float64(inflight) / float64(capacity)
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
	_ context.Context,
	_ *fwksched.InferenceRequest,
	endpoints []fwksched.Endpoint,
) []fwksched.Endpoint {
	// Pre-allocate assuming most endpoints will pass the filter to minimize allocations.
	filtered := make([]fwksched.Endpoint, 0, len(endpoints))

	countIncoming := d.config.mode == modeTokens || d.config.mode == modeHybrid

	for _, e := range endpoints {
		if e == nil {
			continue
		}
		reqCap, tokCap := d.capacityFor(e.GetMetadata())
		reqLimit := burstLimit(reqCap, d.config.headroom)
		tokLimit := burstLimit(tokCap, d.config.headroom)
		load := d.getLoad(e)
		var incomingTokens int64
		if countIncoming {
			incomingTokens = d.getIncomingTokens(e)
		}

		if d.admits(load, incomingTokens, reqLimit, tokLimit) {
			filtered = append(filtered, e)
		}
	}
	if len(filtered) == 0 && !d.config.failClosed {
		for _, e := range endpoints {
			if e != nil {
				filtered = append(filtered, e)
			}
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

// admits reports whether an endpoint can take the request within its safety limit for the active mode.
// An endpoint must be below each limit, and its token load plus the request's tokens must fit within
// the token limit unless the endpoint has no in-flight tokens.
func (d *detector) admits(load *attrconcurrency.InFlightLoad, incomingTokens, reqLimit, tokLimit int64) bool {
	tokensFit := load.Tokens < tokLimit && (load.Tokens == 0 || load.Tokens+incomingTokens <= tokLimit)
	switch d.config.mode {
	case modeTokens:
		return tokensFit
	case modeHybrid:
		return load.Requests < reqLimit && tokensFit
	default:
		return load.Requests < reqLimit
	}
}

func (d *detector) pendingRequests(reqCapacity int64) int64 {
	pendingDispatches := d.pendingDispatches.Load()
	if peers := d.peers.Load(); peers != nil {
		if dispatching, ok := peers.DispatchingRequests(); ok {
			// Any count at or above capacity saturates the pool, so the bound changes no decision.
			pendingDispatches += int64(min(dispatching, uint64(reqCapacity))) //#nosec G115 -- reqCapacity is a non-negative sum and bounds the value
		}
	}

	return pendingDispatches
}

// ProjectedAdmissionProducer names the producer that estimates per-endpoint costs.
func (d *detector) ProjectedAdmissionProducer() string {
	if !d.config.projectedAdmission {
		return ""
	}
	return d.config.inFlightLoadProducerName
}

// The picker can choose any eligible endpoint until it publishes a single target.
// Keep only the estimates, so the reservation never retains a request or its snapshots.
type dispatchCost map[datalayer.ID]int64

func (d *detector) SetDispatchCost(requestID string, candidates []fwksched.Endpoint) {
	value, ok := d.dispatchReservations.Load(requestID)
	if !ok {
		return
	}
	cost := make(dispatchCost, len(candidates))
	for _, ep := range candidates {
		id := ep.GetMetadata().ID
		if previous, ok := value.(*dispatchCost); ok {
			// A picker may return a scoped endpoint. Use the estimate checked at dispatch.
			tokens, found := (*previous)[id]
			if !found {
				return
			}
			cost[id] = tokens
		} else {
			cost[id] = d.getIncomingTokens(ep)
		}
	}
	// Never restore an entry released by cancellation.
	d.dispatchReservations.CompareAndSwap(requestID, value, &cost)
}

type pendingLoad struct {
	placed, possible attrconcurrency.InFlightLoad
}

// Read reservations before live load. If PreRequest publishes during the scan,
// the two may briefly overlap, but a release cannot hide the charge from both.
func (d *detector) pendingCosts() (map[datalayer.ID]pendingLoad, float64) {
	var loads map[datalayer.ID]pendingLoad
	var pressure float64
	d.dispatchReservations.Range(func(_, value any) bool {
		cost, ok := value.(*dispatchCost)
		if !ok {
			return true
		}
		if loads == nil {
			loads = make(map[datalayer.ID]pendingLoad)
		}
		var largest int64
		for id, tokens := range *cost {
			load := loads[id]
			if len(*cost) == 1 {
				load.placed.Requests++
				load.placed.Tokens += tokens
			} else {
				load.possible.Requests++
				load.possible.Tokens += tokens
				largest = max(largest, tokens)
			}
			loads[id] = load
		}
		// An undecided request can consume headroom on any candidate, but only
		// one placement contributes to the pool. Bound its largest hybrid increment.
		if len(*cost) > 1 {
			pressure += max(ratio(1, d.config.maxConcurrency), ratio(largest, d.config.maxTokenConcurrency))
		}
		return true
	})
	return loads, pressure
}

// EligibleForDispatch applies the strict guard and the projected hybrid ceiling
// to each possible placement. For uniform capacity the mean of the maxima
// dominates both aggregate ratios. Peer dispatches also consume request slots.
func (d *detector) EligibleForDispatch(pool []datalayer.Endpoint, candidates []fwksched.Endpoint, ceiling float64) []fwksched.Endpoint {
	reqCap, tokCap := d.config.maxConcurrency, d.config.maxTokenConcurrency
	pressure := func(req, tok int64) float64 { return max(ratio(req, reqCap), ratio(tok, tokCap)) }
	requests := int64(1) + d.pendingRequests(int64(len(pool))*reqCap)
	pending, sum := d.pendingCosts()
	// The snapshot identity also rejects a prepared target that was replaced
	// while its request waited.
	loads := make(map[*datalayer.EndpointMetadata]attrconcurrency.InFlightLoad, len(pool))
	for _, e := range pool {
		if e == nil || e.GetMetadata() == nil {
			continue
		}
		meta := e.GetMetadata()
		raw, _ := e.GetAttributes().Get(d.inFlightLoadDataKey)
		load, ok := raw.(*attrconcurrency.InFlightLoad)
		if !ok || load == nil {
			return nil
		}
		requests += load.Requests
		placed := pending[meta.ID].placed
		placed.Requests += load.Requests
		placed.Tokens += load.Tokens
		loads[meta] = placed
		sum += pressure(placed.Requests, placed.Tokens)
	}
	capacity := int64(len(loads)) * reqCap
	if ratio(requests, capacity) > ceiling {
		return nil
	}
	reqLimit := burstLimit(reqCap, d.config.headroom)
	tokLimit := burstLimit(tokCap, d.config.headroom)
	var fits []fwksched.Endpoint
	for _, ep := range candidates {
		load, ok := loads[ep.GetMetadata()]
		if !ok {
			continue
		}
		raw, _ := ep.Get(d.uncachedRequestTokensDataKey)
		estimate, ok := raw.(*attrconcurrency.UncachedRequestTokens)
		if !ok || estimate == nil || estimate.Tokens < 0 {
			continue
		}
		incoming := estimate.Tokens
		worst := pending[ep.GetMetadata().ID].possible
		worst.Requests += load.Requests
		worst.Tokens += load.Tokens
		if !d.admits(&worst, incoming, reqLimit, tokLimit) {
			continue
		}
		projected := sum - pressure(load.Requests, load.Tokens) + pressure(load.Requests+1, load.Tokens+incoming)
		if projected <= ceiling*float64(len(loads)) {
			fits = append(fits, ep)
		}
	}
	return fits
}
