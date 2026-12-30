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

// Package latencyobserver measures each request's time-to-first-token and
// completed streaming request's time-per-output-token per endpoint, and
// publishes the latency curves.
//
// It spans two layers because neither can do the job alone: request-control
// hooks are the only place traffic is visible, while the attribute the scorer
// reads is a datalayer concept. The summary is published through a
// DynamicAttribute attached once per endpoint, as inflight-load-producer does.
package latencyobserver

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"sync"
	"sync/atomic"
	"time"

	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrlatency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/latency"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
	observerconstants "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/latencyobserver/constants"
)

const (
	// LatencyObserverProducerType is the plugin type of this producer.
	LatencyObserverProducerType = observerconstants.LatencyObserverProducerType

	// dispatchStateKey names the per-request record written in PreRequest and
	// read back when the first response chunk arrives.
	dispatchStateKey = fwkplugin.StateKey("dispatch")

	// inflightStateKey names the per-request in-flight readings Produce takes
	// for every candidate, which PreRequest narrows to the winner.
	inflightStateKey = fwkplugin.StateKey("inflight-at-dispatch")
)

var (
	_ fwkplugin.StateDumper    = &Observer{}
	_ fwkplugin.ProducerPlugin = &Observer{}
	_ fwkplugin.ConsumerPlugin = &Observer{}
	_ fwkdl.EndpointExtractor  = (*Observer)(nil)
	_ fwkdl.Registrant         = &Observer{}
	_ fwkdl.PollingDispatcher  = &Observer{}
)

// Config holds the observer's parameters; durations are time.ParseDuration
// strings, e.g. "1s". See README.md for what each one does.
type Config struct {
	// Which inflight-load-producer to read. Empty uses the default producer.
	InFlightLoadProducerName string `json:"inFlightLoadProducerName,omitempty"`

	IntervalDuration string `json:"intervalDuration,omitempty"`

	// DecayHalfLife sets how long an observation takes to lose half its weight,
	// so the curve follows current behaviour instead of all history. It must come
	// from the measured per-endpoint request rate: a percentile needs observations,
	// and too short a half-life leaves every bucket below MinObservations.
	DecayHalfLife string `json:"decayHalfLife,omitempty"`

	// The load ceilings the bucket edges are generated from, by doubling from
	// zero. They bound the axis, not the traffic: tokensInFlightCeiling of 65536
	// yields the edges 0, 1k, 2k, ... 64k, and requestsInFlightCeiling of 64 the
	// edges 0, 1, 2, ... 64.
	TokensInFlightCeiling   int64 `json:"tokensInFlightCeiling,omitempty"`
	RequestsInFlightCeiling int64 `json:"requestsInFlightCeiling,omitempty"`

	// Decayed observation mass the merged view needs before it is published, so a
	// percentile over a handful of samples is withheld rather than reported.
	MinObservations float64 `json:"minObservations,omitempty"`

	// Decayed mass one load bucket needs. Buckets divide the same traffic, so a
	// window that calibrates as a whole can still leave every bucket too sparse:
	// this is lower than MinObservations because a bucket makes a narrower claim.
	MinBucketObservations float64 `json:"minBucketObservations,omitempty"`

	// Relative error bound of the published percentiles. Lower is more accurate
	// and costs more bins per bucket; must satisfy 0 < accuracy < 1.
	RelativeAccuracy float64 `json:"relativeAccuracy,omitempty"`
}

// DefaultConfig is decoded over by the factory.
//
// Up to about 0.55 requests/s per endpoint, a 2m half-life holds about as much as
// the last three minutes of traffic; faster than that, it holds more than 100
// observations.
var DefaultConfig = Config{
	IntervalDuration:        "1s",
	DecayHalfLife:           "2m",
	TokensInFlightCeiling:   65536,
	RequestsInFlightCeiling: 64,
	MinObservations:         10,
	MinBucketObservations:   5,
	RelativeAccuracy:        defaultRelativeAccuracy,
}

// resolvedConfig is Config after parsing and validation.
type resolvedConfig struct {
	interval              time.Duration
	halfLife              time.Duration
	tokenEdges            []int64
	requestEdges          []int64
	minObservations       float64
	minBucketObservations float64
	relativeAccuracy      float64
}

func (c Config) resolve() (resolvedConfig, error) {
	var out resolvedConfig
	var err error

	if out.interval, err = positiveDuration("intervalDuration", c.IntervalDuration); err != nil {
		return out, err
	}
	halfLife, err := positiveDuration("decayHalfLife", c.DecayHalfLife)
	if err != nil {
		return out, err
	}
	out.halfLife = halfLife

	switch {
	// A ceiling below the first edge collapses the axis to a single bucket, which
	// publishes no curve at all: reject it rather than degrade silently.
	case c.TokensInFlightCeiling < tokenEdgeStep:
		return out, fmt.Errorf("tokensInFlightCeiling must be >= %d, got %d", tokenEdgeStep, c.TokensInFlightCeiling)
	case c.RequestsInFlightCeiling < requestEdgeStep:
		return out, fmt.Errorf("requestsInFlightCeiling must be >= %d, got %d", requestEdgeStep, c.RequestsInFlightCeiling)
	case c.MinObservations <= 0:
		return out, fmt.Errorf("minObservations must be > 0, got %v", c.MinObservations)
	case c.MinBucketObservations <= 0:
		return out, fmt.Errorf("minBucketObservations must be > 0, got %v", c.MinBucketObservations)
	// A bucket pruned before it could be published would never contribute, so its
	// threshold has to clear the prune floor.
	case c.MinBucketObservations < pruneBelow:
		return out, fmt.Errorf("minBucketObservations must be >= %v, got %v", pruneBelow, c.MinBucketObservations)
	case c.MinBucketObservations > c.MinObservations:
		return out, fmt.Errorf("minBucketObservations (%v) must be <= minObservations (%v)",
			c.MinBucketObservations, c.MinObservations)
	case c.RelativeAccuracy <= 0 || c.RelativeAccuracy >= 1:
		return out, fmt.Errorf("relativeAccuracy must satisfy 0 < accuracy < 1, got %v", c.RelativeAccuracy)
	}

	out.tokenEdges = geometricEdges(tokenEdgeStep, c.TokensInFlightCeiling)
	out.requestEdges = geometricEdges(requestEdgeStep, c.RequestsInFlightCeiling)
	out.minObservations = c.MinObservations
	out.minBucketObservations = c.MinBucketObservations
	out.relativeAccuracy = c.RelativeAccuracy
	return out, nil
}

func positiveDuration(field, raw string) (time.Duration, error) {
	d, err := time.ParseDuration(raw)
	if err != nil {
		return 0, fmt.Errorf("invalid %s %q: %w", field, raw, err)
	}
	if d <= 0 {
		return 0, fmt.Errorf("%s must be > 0, got %v", field, d)
	}
	return d, nil
}

// Observer records per-endpoint TTFT and TPOT observations. It is a
// process-lifetime singleton serving every request, so all shared state is
// guarded.
type Observer struct {
	typedName   fwkplugin.TypedName
	PluginState *fwkplugin.PluginState
	cfg         resolvedConfig

	// One published key per metric and load axis.
	percentilesByRequestsDataKey     fwkplugin.DataKey
	percentilesByTokensDataKey       fwkplugin.DataKey
	tpotPercentilesByRequestsDataKey fwkplugin.DataKey
	tpotPercentilesByTokensDataKey   fwkplugin.DataKey
	inFlightLoadDataKey              fwkplugin.DataKey // the live in-flight signal it reads

	// mu guards the map itself. Per-endpoint mutation takes that endpoint's own
	// lock, so a slow update never blocks another endpoint. Lock order is always
	// mu then endpointState.mu; nothing acquires them the other way round.
	mu    sync.RWMutex
	state map[string]*endpointState
}

// endpointState is one endpoint's observation state: TTFT and TPOT observations,
// each summarised along both load axes.
type endpointState struct {
	mu sync.Mutex

	byRequests *loadWindow
	byTokens   *loadWindow

	// Time per output token, one observation per completed streaming request,
	// bucketed along the same two axes.
	tpotByRequests *loadWindow
	tpotByTokens   *loadWindow

	observations           int64
	lastTTFT               float64
	tpotObservations       int64
	lastTPOT               float64
	lastInflightAtDispatch loadAtDispatch
	// lastDecay is when the windows last aged, so the decay factor follows the
	// time elapsed rather than the number of flushes.
	lastDecay time.Time

	// Read by the scorer through the DynamicAttribute closure. Nil until the
	// first flush, which reads as cold.
	publishedByRequests atomic.Pointer[attrlatency.LoadBuckets]
	publishedByTokens   atomic.Pointer[attrlatency.LoadBuckets]

	tpotPublishedByRequests atomic.Pointer[attrlatency.LoadBuckets]
	tpotPublishedByTokens   atomic.Pointer[attrlatency.LoadBuckets]
}

// LatencyObserverFactory builds an Observer. The recompute is driven by the
// datalayer once the observer is listed under dataLayer.sources; see README.md.
func LatencyObserverFactory(name string, rawParameters *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
	if handle == nil {
		return nil, errors.New("plugin handle is required")
	}
	ctx := handle.Context()
	if ctx == nil {
		ctx = context.Background()
	}

	cfg := DefaultConfig
	if rawParameters != nil {
		if err := rawParameters.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("failed to parse parameters for plugin %q: %w", name, err)
		}
	}

	observer, err := NewObserver(ctx, name, cfg)
	if err != nil {
		return nil, fmt.Errorf("invalid parameters for plugin %q: %w", name, err)
	}
	return observer, nil
}

// NewObserver initializes an Observer whose per-request state is bound to ctx.
func NewObserver(ctx context.Context, name string, cfg Config) (*Observer, error) {
	resolved, err := cfg.resolve()
	if err != nil {
		return nil, err
	}
	return &Observer{
		typedName:                        fwkplugin.TypedName{Type: LatencyObserverProducerType, Name: name},
		PluginState:                      fwkplugin.NewPluginState(ctx),
		cfg:                              resolved,
		percentilesByRequestsDataKey:     attrlatency.TTFTPercentilesByRequestsDataKey.WithNonEmptyProducerName(name),
		percentilesByTokensDataKey:       attrlatency.TTFTPercentilesByTokensDataKey.WithNonEmptyProducerName(name),
		tpotPercentilesByRequestsDataKey: attrlatency.TPOTPercentilesByRequestsDataKey.WithNonEmptyProducerName(name),
		tpotPercentilesByTokensDataKey:   attrlatency.TPOTPercentilesByTokensDataKey.WithNonEmptyProducerName(name),
		inFlightLoadDataKey:              attrconcurrency.InFlightLoadDataKey.WithNonEmptyProducerName(cfg.InFlightLoadProducerName),
		state:                            map[string]*endpointState{},
	}, nil
}

func (p *Observer) TypedName() fwkplugin.TypedName { return p.typedName }

// RegisterDependencies asks for endpoint lifecycle events, so the observer can
// allocate per-endpoint state and attach its published attribute. The source is
// auto-created when the config omits it.
func (p *Observer) RegisterDependencies(r fwkdl.Registrar) error {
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

// Extract handles endpoint lifecycle events. On add it attaches a
// DynamicAttribute whose closure resolves to the latest snapshot, so the
// attribute map is written exactly once per endpoint and each flush only swaps
// the pointer behind it.
//
// A delete racing the add of a recreated endpoint of the same name can discard
// fresh state; that endpoint then reads cold and re-calibrates, costing
// observations while the published values stay correct.
func (p *Observer) Extract(ctx context.Context, event fwkdl.EndpointEvent) error {
	if event.Endpoint == nil || event.Endpoint.GetMetadata() == nil {
		return nil
	}
	id := event.Endpoint.GetMetadata().ID.String()
	logger := log.FromContext(ctx).V(logutil.DEFAULT)

	switch event.Type {
	case fwkdl.EventDelete:
		p.mu.Lock()
		delete(p.state, id)
		p.mu.Unlock()
		logger.Info("Dropped latency observations for deleted endpoint", "endpoint", id)

	case fwkdl.EventAddOrUpdate:
		state := p.stateFor(id)
		fwkdl.NewSlot[*fwkdl.DynamicAttribute](p.percentilesByRequestsDataKey).Put(event.Endpoint.GetAttributes(), &fwkdl.DynamicAttribute{
			Get: func() fwkdl.Cloneable { return cloneableOrNil(state.publishedByRequests.Load()) },
		})
		fwkdl.NewSlot[*fwkdl.DynamicAttribute](p.percentilesByTokensDataKey).Put(event.Endpoint.GetAttributes(), &fwkdl.DynamicAttribute{
			Get: func() fwkdl.Cloneable { return cloneableOrNil(state.publishedByTokens.Load()) },
		})
		fwkdl.NewSlot[*fwkdl.DynamicAttribute](p.tpotPercentilesByRequestsDataKey).Put(event.Endpoint.GetAttributes(), &fwkdl.DynamicAttribute{
			Get: func() fwkdl.Cloneable { return cloneableOrNil(state.tpotPublishedByRequests.Load()) },
		})
		fwkdl.NewSlot[*fwkdl.DynamicAttribute](p.tpotPercentilesByTokensDataKey).Put(event.Endpoint.GetAttributes(), &fwkdl.DynamicAttribute{
			Get: func() fwkdl.Cloneable { return cloneableOrNil(state.tpotPublishedByTokens.Load()) },
		})
		logger.Info("Attached percentiles attributes", "endpoints", id,
			"ttftByRequests", p.percentilesByRequestsDataKey.String(),
			"ttftByTokens", p.percentilesByTokensDataKey.String(),
			"tpotByRequests", p.tpotPercentilesByRequestsDataKey.String(),
			"tpotByTokens", p.tpotPercentilesByTokensDataKey.String())
	}
	return nil
}

// cloneableOrNil keeps an absent snapshot absent, so an endpoint with no snapshot
// reads as cold. Returning a nil *LoadBuckets as a Cloneable would give a
// non-nil interface holding a nil pointer, which reads as present to every
// caller that checks the boolean.
func cloneableOrNil(snapshot *attrlatency.LoadBuckets) fwkdl.Cloneable {
	var out fwkdl.Cloneable
	if snapshot != nil {
		out = snapshot
	}
	return out
}

// stateFor returns the endpoint's state, creating it if absent.
func (p *Observer) stateFor(endpointID string) *endpointState {
	p.mu.RLock()
	state, ok := p.state[endpointID]
	p.mu.RUnlock()
	if ok {
		return state
	}

	p.mu.Lock()
	defer p.mu.Unlock()
	if state, ok = p.state[endpointID]; ok {
		return state
	}
	state = &endpointState{
		byRequests:     newLoadWindow(p.cfg.requestEdges, p.cfg.relativeAccuracy),
		byTokens:       newLoadWindow(p.cfg.tokenEdges, p.cfg.relativeAccuracy),
		tpotByRequests: newLoadWindow(p.cfg.requestEdges, p.cfg.relativeAccuracy),
		tpotByTokens:   newLoadWindow(p.cfg.tokenEdges, p.cfg.relativeAccuracy),
	}
	p.state[endpointID] = state
	return state
}

// lookup returns the endpoint's state, or false once the endpoint has been
// deleted. Only the add event creates state: a deleted endpoint's requests
// still in flight deliver their first chunk after the delete, and recreating
// the state for them would leave an entry no later event removes.
func (p *Observer) lookup(endpointID string) (*endpointState, bool) {
	p.mu.RLock()
	defer p.mu.RUnlock()
	state, ok := p.state[endpointID]
	return state, ok
}

// record stores one TTFT observation for an endpoint and reports whether the
// endpoint is still tracked. The value enters both load windows: they summarise
// the same observation along different axes.
func (p *Observer) record(ctx context.Context, endpointID string, ttftSeconds float64, load loadAtDispatch) bool {
	state, ok := p.lookup(endpointID)
	if !ok {
		return false
	}
	state.mu.Lock()
	defer state.mu.Unlock()
	if err := state.byRequests.add(load.requests, ttftSeconds); err != nil {
		log.FromContext(ctx).Error(err, "Recording TTFT observation", "endpoint", endpointID, "axis", attrlatency.LoadAxisRequests)
	}
	if err := state.byTokens.add(load.tokens, ttftSeconds); err != nil {
		log.FromContext(ctx).Error(err, "Recording TTFT observation", "endpoint", endpointID, "axis", attrlatency.LoadAxisTokens)
	}
	state.lastTTFT, state.lastInflightAtDispatch = ttftSeconds, load
	state.observations++
	return true
}

// recordTpot stores one completed request's time-per-output-token observation in
// both load windows.
func (p *Observer) recordTpot(ctx context.Context, endpointID string, tpotSeconds float64, load loadAtDispatch) bool {
	state, ok := p.lookup(endpointID)
	if !ok {
		return false
	}
	state.mu.Lock()
	defer state.mu.Unlock()
	if err := state.tpotByRequests.add(load.requests, tpotSeconds); err != nil {
		log.FromContext(ctx).Error(err, "Recording TPOT observation", "endpoint", endpointID, "axis", attrlatency.LoadAxisRequests)
	}
	if err := state.tpotByTokens.add(load.tokens, tpotSeconds); err != nil {
		log.FromContext(ctx).Error(err, "Recording TPOT observation", "endpoint", endpointID, "axis", attrlatency.LoadAxisTokens)
	}
	state.lastTPOT = tpotSeconds
	state.tpotObservations++
	return true
}

type observerDebugState struct {
	Endpoints      []endpointDebugState `json:"endpoints"`
	TotalEndpoints int                  `json:"totalEndpoints"`
	MaxEndpoints   int                  `json:"maxEndpoints"`
	Truncated      bool                 `json:"truncated"`
}

type endpointDebugState struct {
	Endpoint             string  `json:"endpoint"`
	LastTTFTSeconds      float64 `json:"lastTtftSeconds"`
	LastInflightRequests int64   `json:"lastInflightRequests"`
	LastInflightTokens   int64   `json:"lastInflightTokens"`
	Observations         int64   `json:"observations"`
	RequestBuckets       int     `json:"requestBuckets"`
	TokenBuckets         int     `json:"tokenBuckets"`
	RequestMass          float64 `json:"requestMass"`
	TokenMass            float64 `json:"tokenMass"`
	TPOTObservations     int64   `json:"tpotObservations"`
	LastTPOTSeconds      float64 `json:"lastTpotSeconds"`
	TPOTRequestBuckets   int     `json:"tpotRequestBuckets"`
	TPOTTokenBuckets     int     `json:"tpotTokenBuckets"`
	TPOTRequestMass      float64 `json:"tpotRequestMass"`
	TPOTTokenMass        float64 `json:"tpotTokenMass"`
}

// DumpState implements [fwkplugin.StateDumper] for /debug/plugins/state.
// Endpoints are snapshotted under their own locks, so values are not from a
// single instant: best-effort visibility beats a global lock contending with
// the observation path.
func (p *Observer) DumpState() (json.RawMessage, error) {
	return json.Marshal(p.snapshotDebugState())
}

func (p *Observer) snapshotDebugState() observerDebugState {
	p.mu.RLock()
	dump := observerDebugState{
		Endpoints:    make([]endpointDebugState, 0, len(p.state)),
		MaxEndpoints: fwkplugin.MaxDebugDumpEndpoints,
	}
	for id, state := range p.state {
		state.mu.Lock()
		entry := endpointDebugState{
			Endpoint:             id,
			LastTTFTSeconds:      state.lastTTFT,
			LastInflightRequests: state.lastInflightAtDispatch.requests,
			LastInflightTokens:   state.lastInflightAtDispatch.tokens,
			Observations:         state.observations,
			// Mass is read under the lock: the buckets it sums mutate on every
			// record and decay.
			RequestMass:      state.byRequests.mass(),
			TokenMass:        state.byTokens.mass(),
			TPOTObservations: state.tpotObservations,
			LastTPOTSeconds:  state.lastTPOT,
			TPOTRequestMass:  state.tpotByRequests.mass(),
			TPOTTokenMass:    state.tpotByTokens.mass(),
		}
		state.mu.Unlock()
		if snapshot := state.publishedByRequests.Load(); snapshot != nil {
			entry.RequestBuckets = len(snapshot.Buckets)
		}
		if snapshot := state.publishedByTokens.Load(); snapshot != nil {
			entry.TokenBuckets = len(snapshot.Buckets)
		}
		if snapshot := state.tpotPublishedByRequests.Load(); snapshot != nil {
			entry.TPOTRequestBuckets = len(snapshot.Buckets)
		}
		if snapshot := state.tpotPublishedByTokens.Load(); snapshot != nil {
			entry.TPOTTokenBuckets = len(snapshot.Buckets)
		}
		dump.Endpoints = append(dump.Endpoints, entry)
	}
	p.mu.RUnlock()

	dump.TotalEndpoints = len(dump.Endpoints)
	sort.SliceStable(dump.Endpoints, func(i, j int) bool {
		if dump.Endpoints[i].Observations != dump.Endpoints[j].Observations {
			return dump.Endpoints[i].Observations > dump.Endpoints[j].Observations
		}
		return dump.Endpoints[i].Endpoint < dump.Endpoints[j].Endpoint
	})
	if len(dump.Endpoints) > fwkplugin.MaxDebugDumpEndpoints {
		dump.Endpoints = dump.Endpoints[:fwkplugin.MaxDebugDumpEndpoints]
		dump.Truncated = true
	}
	return dump
}
