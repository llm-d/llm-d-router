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

// Package specaccept extracts a windowed speculative-decoding acceptance rate
// from cumulative Prometheus counters and publishes it as a DynamicAttribute.
package specaccept

import (
	"container/list"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	dto "github.com/prometheus/client_model/go"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	attrspecaccept "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/specaccept"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
)

const (
	sweepInterval    = time.Minute
	minIdleRetention = 10 * time.Minute
	maxRetiredAttrs  = 4096
)

var (
	_                       fwkplugin.Plugin                                          = (*Extractor)(nil)
	_                       fwkplugin.ProducerPlugin                                  = (*Extractor)(nil)
	_                       fwkdl.PollingExtractor[sourcemetrics.PrometheusMetricMap] = (*Extractor)(nil)
	_                       sourcemetrics.FamilyReader                                = (*Extractor)(nil)
	_                       fwkdl.Registrant                                          = (*Extractor)(nil)
	_                       fwkdl.EndpointExtractor                                   = (*endpointLifecycleHandler)(nil)
	nextExtractorInstanceID atomic.Uint64
)

type retiredEntry struct {
	owner     ownerID
	retiredAt time.Time
}

// Extractor derives the windowed speculative-decoding acceptance rate from
// cumulative counters scraped by metrics-data-source.
type Extractor struct {
	typedName           fwkplugin.TypedName
	dk, ownerKey        fwkplugin.DataKey
	dynamicSlot         *fwkdl.Slot[*fwkdl.DynamicAttribute]
	cfg                 config
	idleTTL             time.Duration
	now                 func() time.Time
	missingMetricLogged atomic.Bool

	// mu guards states, liveOwner, nextGen, lastSweep, and retirement LRU; acquire before endpointState.mu.
	mu             sync.RWMutex
	states         map[fwkdl.ID]*endpointState
	liveOwner      map[fwkdl.ID]ownerID
	nextGen        uint64
	lastSweep      time.Time
	retiredByOwner map[ownerID]*list.Element
	retiredOrder   *list.List
}

// Factory instantiates a spec-accept-rate-extractor plugin from JSON parameters.
func Factory(name string, rawParameters *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
	cfg, err := decodeAndValidateConfig(rawParameters)
	if err != nil {
		return nil, err
	}
	ext := newExtractor(name, cfg, time.Now)
	ctx := context.Background()
	if handle != nil && handle.Context() != nil {
		ctx = handle.Context()
	}
	log.FromContext(ctx).Info("Created spec-accept-rate-extractor", "name", ext.typedName.Name, "acceptedTokensMetric", cfg.acceptedSpec.name, "draftTokensMetric", cfg.draftSpec.name, "minDraftTokensPerUpdate", cfg.minDraftTokensPerUpdate, "staleAfter", cfg.staleAfter.String(), "minSinceBootDrafts", cfg.minSinceBootDrafts, "ewmaAlpha", cfg.ewmaAlpha, "rankLabelName", cfg.rankLabelName, "filterByRank", cfg.filterByRank)
	return ext, nil
}

func newExtractor(name string, cfg config, now func() time.Time) *Extractor {
	if name == "" {
		name = attrspecaccept.SpecAcceptRateExtractorType
	}
	if now == nil {
		now = time.Now
	}
	dk := attrspecaccept.SpecAcceptRateWindowDataKey.WithNonEmptyProducerName(name)
	idleTTL := time.Duration(math.MaxInt64)
	if cfg.staleAfter < time.Duration(math.MaxInt64/10) {
		idleTTL = max(minIdleRetention, 10*cfg.staleAfter)
	}
	return &Extractor{
		typedName: fwkplugin.TypedName{Type: attrspecaccept.SpecAcceptRateExtractorType, Name: name},
		dk:        dk, ownerKey: fwkplugin.NewDataKey(fmt.Sprintf("\x00specaccept-owner-%d", nextExtractorInstanceID.Add(1)), name),
		dynamicSlot: fwkdl.NewSlot[*fwkdl.DynamicAttribute](dk), cfg: cfg, idleTTL: idleTTL, now: now,
		states: make(map[fwkdl.ID]*endpointState), liveOwner: make(map[fwkdl.ID]ownerID),
		retiredByOwner: make(map[ownerID]*list.Element), retiredOrder: list.New(),
	}
}

func (e *Extractor) TypedName() fwkplugin.TypedName { return e.typedName }

// RequiresSingleSource signals Runtime.Configure that one stateful instance
// cannot mix counter streams from multiple polling sources.
func (*Extractor) RequiresSingleSource() bool { return true }

// Produces declares SpecAcceptRateWindow as ScalarMetricValue for registry validation.
func (e *Extractor) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{e.dk: attrmetrics.ScalarMetricValue(0)}
}

// MetricFamilies declares both counter families as optional extras on metrics-data-source.
func (e *Extractor) MetricFamilies() []string {
	return []string{e.cfg.acceptedSpec.name, e.cfg.draftSpec.name}
}

// RegisterDependencies subscribes to endpoint lifecycle events to drop tracked state.
func (e *Extractor) RegisterDependencies(r fwkdl.Registrar) error {
	srcType := sourcenotifications.EndpointNotificationSourceType
	return r.Register(fwkdl.PendingRegistration{
		Owner: e.typedName, SourceType: srcType, Extractor: &endpointLifecycleHandler{ext: e},
		DefaultSource: sourcenotifications.NewEndpointDataSource(srcType, srcType),
	})
}

// Extract updates the endpoint's windowed acceptance rate and lazily binds its DynamicAttribute.
func (e *Extractor) Extract(ctx context.Context, in fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]) error {
	ep := in.Endpoint
	if ctx.Err() != nil || ep == nil {
		return nil
	}
	idBefore, keyBefore := e.metaIdentity(ep.GetMetadata())
	var rankLabel, rankVal string
	if keyBefore.rankFilterActive {
		rankLabel, rankVal = e.cfg.rankLabelName, strconv.Itoa(keyBefore.rankIndex)
	}
	accepted, accFound, accErr := sumSeries(e.cfg.acceptedSpec, in.Payload, rankLabel, rankVal)
	draft, draftFound, draftErr := sumSeries(e.cfg.draftSpec, in.Payload, rankLabel, rankVal)
	if accErr != nil || draftErr != nil {
		return errors.Join(accErr, draftErr)
	}
	if !accFound || !draftFound {
		e.logMissingMetrics(ctx, idBefore, accFound, draftFound)
		return nil
	}
	localNow := e.now()
	ts := in.ScrapeTime
	if ts.IsZero() || ts.After(localNow) {
		ts = localNow
	}
	entry, attrs, bindable := e.acquireState(ctx, ep, idBefore, keyBefore, ts, localNow)
	if entry == nil {
		return nil
	}
	if tr, phase, pendingDraft, pub, ok := e.observeAndBind(ctx, entry, ep, idBefore, keyBefore, attrs, bindable, ts, localNow, accepted, draft); ok && tr != transitionNoop {
		if trace := log.FromContext(ctx).V(logutil.TRACE); trace.Enabled() {
			var rate any = "unset"
			if pub != nil {
				rate = pub.value
			}
			trace.Info("Updated speculative-decoding acceptance rate state", "endpoint", idBefore.String(), "transition", tr.String(), "phase", phase.String(), "pendingDraft", pendingDraft, "rate", rate)
		}
	}
	return nil
}

func (e *Extractor) logMissingMetrics(ctx context.Context, id fwkdl.ID, accFound, draftFound bool) {
	if logger := log.FromContext(ctx); e.missingMetricLogged.CompareAndSwap(false, true) {
		if def := logger.V(logutil.DEFAULT); def.Enabled() {
			def.Info("Speculative-decoding counter family absent or unmatched; suppressing further logs at this verbosity", "endpoint", id.String(), "acceptedMetric", e.cfg.acceptedSpec.name, "acceptedFound", accFound, "draftMetric", e.cfg.draftSpec.name, "draftFound", draftFound)
		}
	} else if trace := logger.V(logutil.TRACE); trace.Enabled() {
		trace.Info("Skipping speculative-decoding extraction for missing counter family", "endpoint", id.String(), "acceptedFound", accFound, "draftFound", draftFound)
	}
}

func (e *Extractor) metaIdentity(meta *fwkdl.EndpointMetadata) (fwkdl.ID, metaIdentity) {
	if meta == nil {
		return fwkdl.ID{}, metaIdentity{}
	}
	active := e.cfg.rankLabelName != "" && (meta.RankByHeader || e.cfg.filterByRank)
	rankIdx := 0
	if active {
		rankIdx = meta.RankIndex
	}
	return meta.ID, metaIdentity{address: meta.Address, port: meta.Port, metricsHost: meta.MetricsHost, rankFilterActive: active, rankIndex: rankIdx}
}

// resolveOwnerLocked identifies *fwkdl.Attributes by pointer without extra keys,
// and uses a per-instance ownerKey token on custom writable maps (read-only when
// stamp is false). Wrapping a retired custom overlay shares base keys and is unsupported.
func (e *Extractor) resolveOwnerLocked(attrs fwkdl.AttributeMap, stamp bool) (ownerID, bool) {
	if attrs == nil {
		return ownerID{}, false
	}
	if concrete, ok := attrs.(*fwkdl.Attributes); ok {
		return ownerID{ptr: concrete}, concrete != nil
	}
	if raw, ok := attrs.Get(e.ownerKey); ok {
		if tok, isTok := raw.(genToken); isTok && tok.gen != 0 {
			return ownerID{customGen: tok.gen}, true
		}
	}
	if !stamp {
		return ownerID{}, false
	}
	e.nextGen++
	tok := genToken{gen: e.nextGen}
	attrs.Put(e.ownerKey, tok)
	if raw, ok := attrs.Get(e.ownerKey); ok && raw == tok {
		return ownerID{customGen: tok.gen}, true
	}
	return ownerID{}, false
}

func (e *Extractor) isRetiredLocked(owner ownerID) bool {
	_, retired := e.retiredByOwner[owner]
	return owner.valid() && retired
}

func (e *Extractor) retireMismatchLocked(cur *endpointState, newOwner ownerID, now time.Time) {
	e.retireLocked(cur)
	if cur.owner.valid() && cur.owner != newOwner {
		e.recordRetiredLocked(cur.owner, now)
	}
}

func (e *Extractor) acquireState(ctx context.Context, ep fwkdl.Endpoint, idBefore fwkdl.ID, keyBefore metaIdentity, ts, localNow time.Time) (*endpointState, fwkdl.AttributeMap, bool) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.sweepLocked(localNow)
	if ctx.Err() != nil {
		return nil, nil, false
	}
	if idAfter, keyAfter := e.metaIdentity(ep.GetMetadata()); idAfter != idBefore || keyAfter != keyBefore {
		return nil, nil, false
	}
	attrs := ep.GetAttributes()
	owner, bindable := e.resolveOwnerLocked(attrs, true)
	if e.isRetiredLocked(owner) {
		return nil, nil, false
	}
	if live, ok := e.liveOwner[idBefore]; ok && live != owner {
		return nil, nil, false
	}
	if cur, ok := e.states[idBefore]; ok {
		if cur.owner == owner && cur.meta == keyBefore {
			return cur, attrs, bindable
		}
		if curScrape := cur.lastScrapeUnixNano.Load(); cur.owner != owner && curScrape > 0 && ts.UnixNano() < curScrape {
			return nil, nil, false
		}
		e.retireMismatchLocked(cur, owner, localNow)
	}
	fresh := &endpointState{meta: keyBefore, owner: owner}
	fresh.lastSeenUnixNano.Store(localNow.UnixNano())
	e.states[idBefore] = fresh
	return fresh, attrs, bindable
}

func (e *Extractor) observeAndBind(ctx context.Context, entry *endpointState, ep fwkdl.Endpoint, idBefore fwkdl.ID, keyBefore metaIdentity,
	attrs fwkdl.AttributeMap, bindable bool, ts, localNow time.Time, accepted, draft float64,
) (stateTransition, windowPhase, float64, *publishedRate, bool) {
	entry.mu.Lock()
	defer entry.mu.Unlock()
	if ctx.Err() != nil || entry.retired {
		return transitionNoop, phaseCold, 0, nil, false
	}
	if idNow, keyNow := e.metaIdentity(ep.GetMetadata()); idNow != idBefore || keyNow != keyBefore {
		return transitionNoop, phaseCold, 0, nil, false
	}
	tr := entry.observe(ts, accepted, draft, e.cfg)
	if tr != transitionOutOfOrder {
		entry.lastSeenUnixNano.Store(localNow.UnixNano())
		entry.lastScrapeUnixNano.Store(ts.UnixNano())
	}
	if bindable && !entry.attrBound.Load() {
		e.dynamicSlot.Put(attrs, &fwkdl.DynamicAttribute{Get: func() fwkdl.Cloneable { return entry.read(e.now, e.cfg.staleAfter) }})
		entry.attrBound.Store(true)
	}
	return tr, entry.phase, entry.pendingDraft, entry.published.Load(), true
}

func (e *Extractor) retireLocked(st *endpointState) {
	st.mu.Lock()
	defer st.mu.Unlock()
	st.retired = true
	st.published.Store(nil)
}

func (e *Extractor) removeRetiredElemLocked(elem *list.Element) {
	delete(e.retiredByOwner, elem.Value.(*retiredEntry).owner)
	e.retiredOrder.Remove(elem)
}

func (e *Extractor) pruneExpiredRetiredLocked(now time.Time) {
	for front := e.retiredOrder.Front(); front != nil && now.Sub(front.Value.(*retiredEntry).retiredAt) > e.idleTTL; front = e.retiredOrder.Front() {
		e.removeRetiredElemLocked(front)
	}
}

func (e *Extractor) recordRetiredLocked(owner ownerID, now time.Time) {
	if elem, exists := e.retiredByOwner[owner]; exists {
		elem.Value.(*retiredEntry).retiredAt = now
		e.retiredOrder.MoveToBack(elem)
		return
	}
	e.pruneExpiredRetiredLocked(now)
	if e.retiredOrder.Len() >= maxRetiredAttrs {
		e.removeRetiredElemLocked(e.retiredOrder.Front())
	}
	e.retiredByOwner[owner] = e.retiredOrder.PushBack(&retiredEntry{owner: owner, retiredAt: now})
}

func (e *Extractor) sweepLocked(localNow time.Time) {
	if e.lastSweep.IsZero() || localNow.Sub(e.lastSweep) < sweepInterval {
		if e.lastSweep.IsZero() {
			e.lastSweep = localNow
		}
		return
	}
	e.lastSweep = localNow
	for k, st := range e.states {
		if last := st.lastSeenUnixNano.Load(); last > 0 && localNow.Sub(time.Unix(0, last)) > e.idleTTL {
			e.retireLocked(st)
			delete(e.states, k)
			if live, ok := e.liveOwner[k]; ok && live == st.owner {
				delete(e.liveOwner, k)
			}
		}
	}
	e.pruneExpiredRetiredLocked(localNow)
}

type endpointLifecycleHandler struct{ ext *Extractor }

func (h *endpointLifecycleHandler) TypedName() fwkplugin.TypedName {
	tn := h.ext.typedName
	tn.Name += "/endpoint"
	return tn
}

func (h *endpointLifecycleHandler) Extract(_ context.Context, event fwkdl.EndpointEvent) error {
	if event.Endpoint == nil {
		return nil
	}
	localNow := h.ext.now()
	h.ext.mu.Lock()
	defer h.ext.mu.Unlock()
	h.ext.sweepLocked(localNow)
	meta := event.Endpoint.GetMetadata()
	if meta == nil {
		return nil
	}
	id, metaKey := h.ext.metaIdentity(meta)
	owner, ok := h.ext.resolveOwnerLocked(event.Endpoint.GetAttributes(), event.Type == fwkdl.EventAddOrUpdate)
	if event.Type == fwkdl.EventDelete {
		if ok {
			h.ext.recordRetiredLocked(owner, localNow)
			if live, exists := h.ext.liveOwner[id]; exists && live == owner {
				delete(h.ext.liveOwner, id)
			}
			if cur, exists := h.ext.states[id]; exists && cur.owner == owner {
				h.ext.retireLocked(cur)
				delete(h.ext.states, id)
			}
		}
		return nil
	}
	if event.Type != fwkdl.EventAddOrUpdate || !ok || h.ext.isRetiredLocked(owner) {
		return nil
	}
	if prev, exists := h.ext.liveOwner[id]; exists && prev.valid() && prev != owner {
		h.ext.recordRetiredLocked(prev, localNow)
	}
	h.ext.liveOwner[id] = owner
	if cur, exists := h.ext.states[id]; exists && (cur.owner != owner || cur.meta != metaKey) {
		h.ext.retireMismatchLocked(cur, owner, localNow)
		delete(h.ext.states, id)
	}
	return nil
}

func isFiniteNonNeg(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) && v >= 0 }

func sumSeries(spec *metricSpec, families sourcemetrics.PrometheusMetricMap, rankLabel, rankVal string) (value float64, found bool, err error) {
	family, exists := families[spec.name]
	if !exists || len(family.GetMetric()) == 0 {
		return 0, false, nil
	}
	switch family.GetType() {
	case dto.MetricType_COUNTER, dto.MetricType_GAUGE, dto.MetricType_UNTYPED:
	default:
		return 0, false, fmt.Errorf("unsupported metric type %v for %q", family.GetType(), spec.name)
	}
	var total float64
	matched := 0
	for _, metric := range family.GetMetric() {
		if rankLabel != "" {
			if v, ok := labelValue(metric.GetLabel(), rankLabel); ok && v != rankVal {
				continue
			}
		}
		if !spec.labelsMatch(metric.GetLabel()) {
			continue
		}
		var sample float64
		switch {
		case metric != nil && metric.GetCounter() != nil:
			sample = metric.GetCounter().GetValue()
		case metric != nil && metric.GetGauge() != nil:
			sample = metric.GetGauge().GetValue()
		case metric != nil && metric.GetUntyped() != nil:
			sample = metric.GetUntyped().GetValue()
		default:
			return 0, false, fmt.Errorf("missing numeric value in metric %q", spec.name)
		}
		if !isFiniteNonNeg(sample) {
			return 0, false, fmt.Errorf("invalid counter value %v for %q", sample, spec.name)
		}
		total += sample
		matched++
	}
	if matched == 0 {
		return 0, false, nil
	}
	if !isFiniteNonNeg(total) {
		return 0, false, fmt.Errorf("overflow summing counter values for %q: %v", spec.name, total)
	}
	return total, true, nil
}
