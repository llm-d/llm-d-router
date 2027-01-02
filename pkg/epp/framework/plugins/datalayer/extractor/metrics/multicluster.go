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

package metrics

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"maps"
	"math"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	dto "github.com/prometheus/client_model/go"

	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/types"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
)

const (
	// MultiClusterMetricsExtractorType reads only a pool's aggregate metrics, not engine metrics.
	MultiClusterMetricsExtractorType = "multicluster-metrics-extractor"

	defaultKVCacheUtilizationMetric = "llm_d_epp_average_kv_cache_utilization"
	defaultQueueSizeMetric          = "llm_d_epp_average_queue_size"
	defaultFlowControlQueueMetric   = "llm_d_epp_flow_control_queue_size"
	defaultFlowControlWaitMetric    = "llm_d_epp_flow_control_request_queue_duration_seconds"
	defaultReadyEndpointsMetric     = "llm_d_epp_ready_endpoints"

	// A pool whose EPP replicas share flow control state exports it summed over
	// the replicas, so every replica's scrape reads the whole pool.
	replicasQueueMetric        = "llm_d_epp_flow_control_replicas_queue_size"
	replicasWaitMetric         = "llm_d_epp_flow_control_replicas_recent_wait_seconds"
	replicasLastDispatchMetric = "llm_d_epp_flow_control_replicas_last_dispatch_timestamp_seconds"

	// predictedWaitMinBusy is the holding time in the window a dispatch rate needs.
	predictedWaitMinBusy = 2 * time.Second

	// readyEndpointsHold is how long a new ready-pod count must hold before it
	// applies. A drop to 0 applies at once: the cluster has nothing to serve.
	// Coming back from 0 only needs readyFromZeroHold, so a recovered cluster
	// is not left out for minutes. A count that stops being reported keeps its
	// value for readyEndpointsHold, so one bad scrape moves nothing.
	readyEndpointsHold = 5 * time.Minute
	readyFromZeroHold  = 30 * time.Second

	// endpointStateTTL drops the history of an endpoint not scraped this long.
	endpointStateTTL = 10 * time.Minute

	// readyNotReported is written when a pool stops reporting ready pods, so a
	// stale count does not keep weighting it; the hub then weighs it as one.
	readyNotReported = -1.0
)

// A band's wait counts the requests dispatched and those that left the queue
// without a dispatch after waiting: their TTL expired, or the client gave up
// first (a long TTL); cancels count only when they raise the mean
// (types.RecentWaitTotals). A band where most leave that way and a few dispatch fast
// still shows a long wait. Only a dispatch is progress. Fast rejections would
// hide a saturated band, so they do not count.
var (
	dispatchedOutcome = types.QueueOutcomeDispatched.String()
	cancelledOutcome  = types.QueueOutcomeEvictedContextCancelled.String()
	waitedOutcomes    = map[string]bool{
		types.QueueOutcomeEvictedTTL.String():              true,
		types.QueueOutcomeEvictedContextCancelled.String(): true,
	}
)

type multiClusterMetricsExtractorParams struct {
	KVCacheUtilizationMetric string `json:"kvCacheUtilizationMetric"`
	QueueSizeMetric          string `json:"queueSizeMetric"`
	// FlowControlQueueMetric (gauge) and FlowControlWaitMetric (histogram) are
	// the pool's flow-control families, read per priority. Optional in the payload.
	FlowControlQueueMetric string `json:"flowControlQueueMetric"`
	FlowControlWaitMetric  string `json:"flowControlWaitMetric"`
	// ReadyEndpointsMetric (gauge) is the pool's ready model-server pods.
	// Optional in the payload.
	ReadyEndpointsMetric string `json:"readyEndpointsMetric"`
}

type poolMetric struct {
	spec *Spec
	slot *fwkdl.Slot[attrmetrics.ScalarMetricValue]
}

// MultiClusterMetricsExtractor writes a pool's aggregate KV-cache utilization and queue
// size to the attributes the multicluster scorers read. The stock per-pod fields are empty
// on a cluster-endpoint.
type MultiClusterMetricsExtractor struct {
	typedName              fwkplugin.TypedName
	metrics                []poolMetric
	flowControlQueueFamily string
	flowControlWaitFamily  string
	readySpec              *Spec
	flowControlSlot        *fwkdl.Slot[attrmetrics.MultiClusterFlowControl]
	readyEndpointsSlot     *fwkdl.Slot[attrmetrics.ScalarMetricValue]
	metricsUpdatedAtSlot   *fwkdl.Slot[attrmetrics.ScalarMetricValue]
	now                    func() time.Time

	mu sync.Mutex
	// waits keeps, per endpoint, the wait histogram's series and per-priority
	// history, to turn cumulative counters into recent waits.
	waits map[string]*poolWaits
	// replicas keeps, per pool, the per-priority state built from the replicas gauges.
	replicas map[string]map[int]*replicasBand
	// ready keeps, per endpoint, the applied and pending ready-pod counts.
	ready map[string]*readyCount
	// seen is when each endpoint was last scraped; state of an endpoint not
	// scraped for endpointStateTTL (a removed cluster) is dropped.
	seen      map[string]float64
	lastPrune float64
}

// readyCount is a pool's ready-pod count as applied, and a different count
// seen since pendingSince that applies once it held for readyEndpointsHold.
type readyCount struct {
	applied, pending, pendingSince float64
	// missingSince is when the count stopped being reported; 0 while reported.
	missingSince float64
}

// poolWaits is one pool's flow-control wait state.
type poolWaits struct {
	// series holds each wait series' last totals, keyed by its full label set,
	// so a series that disappears (an idle flow deleted) drops out instead of
	// reading as a counter reset of its priority.
	series map[string]waitSample
	// bands holds, per priority, running totals built from per-series growth.
	bands map[int]*waitHistory
	// partialSince is when scrapes started reporting the held family without
	// the wait family; 0 while both or neither are reported.
	partialSince float64
}

// waitHistory holds a band's running totals at recent scrapes, oldest first,
// and when a request of the band last left the queue.
type waitHistory struct {
	samples      []waitSample
	lastProgress float64
	// held is the band's held count at the previous scrape: a band that starts
	// holding again starts its stall clock then, not at its last departure.
	held float64
	// ratedAt and ratedHeld are from the last scrape with the wait family, whose dispatches span since then.
	ratedAt, ratedHeld float64
}

// replicasBand is one band's state built from the replicas gauges.
type replicasBand struct {
	lastProgress, held float64
	// lastDispatch is the replicas' last dispatch time at the previous scrape.
	lastDispatch float64
}

type waitSample struct {
	at, sum, count float64
	// cancelledSum and cancelledCount are the part of sum and count cancelled by clients; 0 on per-series samples.
	cancelledSum, cancelledCount float64
	// dispatched is the part of count that was dispatched; set only on growth.
	dispatched float64
	// busy totals the time the band held requests, busyDispatched its dispatches meanwhile.
	busy, busyDispatched float64
	// drained is the dispatched growth of series diffed against their previous scrape.
	drained float64
}

func NewMultiClusterMetricsExtractor(name string, params *multiClusterMetricsExtractorParams) (*MultiClusterMetricsExtractor, error) {
	if params == nil {
		params = &multiClusterMetricsExtractorParams{}
	}
	kvSpec, err := parseStringToSpec(cmp.Or(params.KVCacheUtilizationMetric, defaultKVCacheUtilizationMetric))
	if err != nil {
		return nil, fmt.Errorf("kv-cache utilization metric: %w", err)
	}
	queueSpec, err := parseStringToSpec(cmp.Or(params.QueueSizeMetric, defaultQueueSizeMetric))
	if err != nil {
		return nil, fmt.Errorf("queue size metric: %w", err)
	}
	readySpec, err := parseStringToSpec(cmp.Or(params.ReadyEndpointsMetric, defaultReadyEndpointsMetric))
	if err != nil {
		return nil, fmt.Errorf("ready endpoints metric: %w", err)
	}
	return &MultiClusterMetricsExtractor{
		typedName: fwkplugin.TypedName{Type: MultiClusterMetricsExtractorType, Name: name},
		metrics: []poolMetric{
			{spec: kvSpec, slot: fwkdl.NewSlot[attrmetrics.ScalarMetricValue](attrmetrics.MultiClusterKVCacheUtilizationDataKey)},
			{spec: queueSpec, slot: fwkdl.NewSlot[attrmetrics.ScalarMetricValue](attrmetrics.MultiClusterQueueSizeDataKey)},
		},
		flowControlQueueFamily: cmp.Or(params.FlowControlQueueMetric, defaultFlowControlQueueMetric),
		flowControlWaitFamily:  cmp.Or(params.FlowControlWaitMetric, defaultFlowControlWaitMetric),
		readySpec:              readySpec,
		flowControlSlot:        fwkdl.NewSlot[attrmetrics.MultiClusterFlowControl](attrmetrics.MultiClusterFlowControlDataKey),
		readyEndpointsSlot:     fwkdl.NewSlot[attrmetrics.ScalarMetricValue](attrmetrics.MultiClusterReadyEndpointsDataKey),
		metricsUpdatedAtSlot:   fwkdl.NewSlot[attrmetrics.ScalarMetricValue](attrmetrics.MultiClusterMetricsUpdatedAtDataKey),
		now:                    time.Now,
		waits:                  map[string]*poolWaits{},
		replicas:               map[string]map[int]*replicasBand{},
		ready:                  map[string]*readyCount{},
		seen:                   map[string]float64{},
	}, nil
}

func (e *MultiClusterMetricsExtractor) TypedName() fwkplugin.TypedName {
	return e.typedName
}

// Extract writes each pool aggregate to its attribute. A missing metric is reported
// but does not stop the others.
func (e *MultiClusterMetricsExtractor) Extract(_ context.Context, in fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]) error {
	ep := in.Endpoint
	e.prune(endpointID(ep))
	var errs []error
	for _, m := range e.metrics {
		v, err := m.spec.aggregateMetric(in.Payload, aggregateMax, rankFilter{}) // the fullest pool
		if err != nil {
			errs = append(errs, fmt.Errorf("%s: %w", m.slot.DataKey(), err))
			continue
		}
		m.slot.Put(ep.GetAttributes(), attrmetrics.ScalarMetricValue(v))
	}
	// Flow control is optional on a pool: missing families are not an error.
	// The attribute stays unset on a pool that never reported them, and is
	// emptied on one whose flows were all deleted, so old bands do not linger.
	if bands := e.flowControl(ep, in.Payload); bands != nil {
		e.flowControlSlot.Put(ep.GetAttributes(), bands)
	}
	// Ready pods are optional too: a pool that never reported them gets no
	// attribute, one that stopped gets readyNotReported; the hub weighs both as one.
	if ready, ok := e.readyEndpoints(ep, in.Payload); ok {
		e.readyEndpointsSlot.Put(ep.GetAttributes(), attrmetrics.ScalarMetricValue(ready))
	}
	// One missing aggregate must not mark a cluster down for good; an empty scrape does.
	if len(errs) < len(e.metrics) {
		e.metricsUpdatedAtSlot.Put(ep.GetAttributes(), attrmetrics.ScalarMetricValue(float64(e.now().UnixNano())/1e9))
	}
	return errors.Join(errs...)
}

// flowControl builds the pool's per-priority flow-control bands: requests held
// now, and from the wait histogram's growth over the last types.RecentWaitWindow,
// the mean wait of the requests that left, the predicted wait and when a request
// of the band last left. It returns nil when the pool reports neither family and never did.
func (e *MultiClusterMetricsExtractor) flowControl(ep fwkdl.Endpoint, payload sourcemetrics.PrometheusMetricMap) attrmetrics.MultiClusterFlowControl {
	heldFamily, waitFamily := payload[e.flowControlQueueFamily], payload[e.flowControlWaitFamily]
	id := endpointID(ep)
	pools := splitByPool(heldFamily, waitFamily,
		payload[replicasQueueMetric], payload[replicasWaitMetric], payload[replicasLastDispatchMetric])
	// A pool seen before but not in this scrape still runs, so its bands expire.
	e.mu.Lock()
	for _, keys := range []iter.Seq[string]{maps.Keys(e.waits), maps.Keys(e.replicas)} {
		for key := range keys {
			if name, ok := strings.CutPrefix(key, id+poolKeySep); ok && pools[name] == nil {
				pools[name] = &poolFamilies{held: emptyLike(heldFamily), wait: emptyLike(waitFamily)}
			}
		}
	}
	e.mu.Unlock()
	// The cluster is as full as its fullest pool (P/D: prefill and decode EPPs).
	var bands attrmetrics.MultiClusterFlowControl
	for _, name := range slices.Sorted(maps.Keys(pools)) {
		f := pools[name]
		bands = mergeBands(bands, e.poolFlowControl(id+poolKeySep+name, f))
	}
	return bands
}

const poolKeySep = "\x00"

// poolFamilies are one pool's flow-control series; the replicas ones are set only when its EPP replicas share them.
type poolFamilies struct{ held, wait, replicasHeld, replicasWait, replicasLast *dto.MetricFamily }

func emptyLike(f *dto.MetricFamily) *dto.MetricFamily {
	if f == nil {
		return nil
	}
	return &dto.MetricFamily{Name: f.Name, Help: f.Help, Type: f.Type, Unit: f.Unit}
}

// poolOf names a series' pool: its metrics path when the cluster lists several, else its inference_pool.
func poolOf(metric *dto.Metric) string {
	if path, ok := labelOf(metric, sourcemetrics.MetricsPathSeriesLabel); ok {
		return path
	}
	name, _ := labelOf(metric, "inference_pool")
	return name
}

// splitByPool groups the flow-control series by pool.
func splitByPool(held, wait, replicasHeld, replicasWait, replicasLast *dto.MetricFamily) map[string]*poolFamilies {
	pools := map[string]*poolFamilies{}
	add := func(family *dto.MetricFamily, pick func(*poolFamilies) **dto.MetricFamily) {
		for _, metric := range family.GetMetric() {
			name := poolOf(metric)
			f := pools[name]
			if f == nil {
				f = &poolFamilies{}
				pools[name] = f
			}
			dst := pick(f)
			if *dst == nil {
				*dst = &dto.MetricFamily{Name: family.Name, Help: family.Help, Type: family.Type, Unit: family.Unit}
			}
			(*dst).Metric = append((*dst).Metric, metric)
		}
	}
	add(held, func(f *poolFamilies) **dto.MetricFamily { return &f.held })
	add(wait, func(f *poolFamilies) **dto.MetricFamily { return &f.wait })
	add(replicasHeld, func(f *poolFamilies) **dto.MetricFamily { return &f.replicasHeld })
	add(replicasWait, func(f *poolFamilies) **dto.MetricFamily { return &f.replicasWait })
	add(replicasLast, func(f *poolFamilies) **dto.MetricFamily { return &f.replicasLast })
	for _, f := range pools {
		if f.held == nil {
			f.held = emptyLike(held)
		}
		if f.wait == nil {
			f.wait = emptyLike(wait)
		}
	}
	return pools
}

// mergeBands keeps the worse of two pools per priority: longer waits, oldest progress of a holding pool.
func mergeBands(bands, other attrmetrics.MultiClusterFlowControl) attrmetrics.MultiClusterFlowControl {
	if bands == nil {
		return other
	}
	for p, b := range other {
		a, ok := bands[p]
		if !ok {
			bands[p] = b
			continue
		}
		m := attrmetrics.FlowControlBand{Held: a.Held + b.Held, RecentWait: max(a.RecentWait, b.RecentWait),
			PredictedWait: max(a.PredictedWait, b.PredictedWait)}
		switch {
		case a.Held > 0 && b.Held > 0:
			m.LastProgress = min(a.LastProgress, b.LastProgress)
		case a.Held > 0:
			m.LastProgress = a.LastProgress
		case b.Held > 0:
			m.LastProgress = b.LastProgress
		default:
			m.LastProgress = max(a.LastProgress, b.LastProgress)
		}
		bands[p] = m
	}
	return bands
}

// poolFlowControl builds one pool's bands. When its EPP replicas export the replicas gauges, the bands come
// from them, so any replica's scrape reads the whole pool. The gauges carry no dispatch count, so the
// predicted wait stays the scraped replica's own (its held over its drain rate), close to the pool's
// while the replicas share the load.
func (e *MultiClusterMetricsExtractor) poolFlowControl(id string, f *poolFamilies) attrmetrics.MultiClusterFlowControl {
	e.mu.Lock()
	defer e.mu.Unlock()
	own := e.histogramFlowControl(id, f.held, f.wait)
	shared := e.replicasFlowControl(id, f.replicasHeld, f.replicasWait, f.replicasLast)
	if shared == nil {
		// The registry omits a family with no series, so the pool's last band went away: clear
		// the bands from the gauges instead of keeping them.
		if e.replicas[id] != nil && own == nil {
			own = attrmetrics.MultiClusterFlowControl{}
		}
		delete(e.replicas, id)
		return own
	}
	for p, band := range shared {
		band.PredictedWait = own[p].PredictedWait
		shared[p] = band
	}
	return shared
}

// histogramFlowControl builds one pool's bands from the scraped replica's own families. Callers hold e.mu.
func (e *MultiClusterMetricsExtractor) histogramFlowControl(id string,
	heldFamily, waitFamily *dto.MetricFamily) attrmetrics.MultiClusterFlowControl {
	pool := e.waits[id]
	if heldFamily == nil && waitFamily == nil && pool == nil {
		return nil
	}
	// On the first scrape of a pool nothing is known about the past: existing
	// series are a baseline. Later, a new series started from zero, so all of
	// its totals are growth.
	tracked := pool != nil
	if pool == nil {
		pool = &poolWaits{bands: map[int]*waitHistory{}}
		e.waits[id] = pool
	}

	held := map[int]float64{}
	for _, metric := range heldFamily.GetMetric() {
		if p, ok := priorityOf(metric); ok {
			held[p] += extractValue(metric)
		}
	}
	// Growth per priority, summed over series diffed one by one.
	growth := map[int]waitSample{}
	series := map[string]waitSample{}
	for _, metric := range waitFamily.GetMetric() {
		p, ok := priorityOf(metric)
		if !ok || metric.GetHistogram() == nil {
			continue
		}
		outcome, labeled := labelOf(metric, "outcome")
		if labeled && outcome != dispatchedOutcome && !waitedOutcomes[outcome] {
			continue
		}
		key := seriesKey(metric)
		cur := waitSample{sum: metric.GetHistogram().GetSampleSum(), count: float64(metric.GetHistogram().GetSampleCount())}
		series[key] = cur
		var d waitSample
		diffed := false
		prev, seen := pool.series[key]
		switch {
		case !seen && !tracked:
		case !seen || cur.count < prev.count: // new series, or reset (pool EPP restarted)
			d = cur
		default:
			d = waitSample{sum: cur.sum - prev.sum, count: cur.count - prev.count}
			diffed = true
		}
		g := growth[p]
		g.sum += d.sum
		g.count += d.count
		if outcome == cancelledOutcome {
			g.cancelledSum += d.sum
			g.cancelledCount += d.count
		}
		if !waitedOutcomes[outcome] {
			g.dispatched += d.count
			if diffed {
				g.drained += d.count
			}
		}
		growth[p] = g
	}
	// A scrape that lost only the wait family says nothing about its series:
	// keep their baseline, or their lifetime totals would read as recent. If
	// that lasts a whole window, the series are gone and their bands expire.
	nowSec := float64(e.now().UnixNano()) / 1e9
	partial := waitFamily == nil && heldFamily != nil
	switch {
	case !partial:
		pool.partialSince = 0
	case pool.partialSince == 0:
		pool.partialSince = nowSec
	case nowSec-pool.partialSince > types.RecentWaitWindow.Seconds():
		partial = false
	}
	// The baseline is replaced only when the wait family is reported. Without
	// it (alone or with the held family), a series that comes back with its
	// counters intact is diffed against its last totals, not read as new.
	if waitFamily != nil {
		pool.series = series
	}

	now := float64(e.now().UnixNano()) / 1e9
	window := types.RecentWaitWindow.Seconds()
	// A priority is active while it has a wait series or holds requests. An
	// idle one is forgotten, so its next request does not inherit an old last
	// progress and look stalled.
	active := map[int]bool{}
	for p := range growth {
		active[p] = true
	}
	for p, n := range held {
		if n > 0 {
			active[p] = true
		}
	}
	if partial {
		for p := range pool.bands {
			active[p] = true
		}
	}
	for p := range pool.bands {
		if !active[p] {
			delete(pool.bands, p)
		}
	}
	bands := attrmetrics.MultiClusterFlowControl{}
	for p := range active {
		h := pool.bands[p]
		if h == nil {
			// A new band starts from zero with progress now: a held-only band
			// has had no departure yet, and a new series' totals are growth.
			h = &waitHistory{samples: []waitSample{{at: now}}, lastProgress: now, ratedAt: now}
			pool.bands[p] = h
		}
		bands[p] = h.add(growth[p], held[p], now, window, waitFamily != nil)
	}
	return bands
}

// replicasFlowControl builds the bands from the replicas gauges, or returns nil
// when the pool does not export them. A band progresses when the replicas'
// last dispatch time changes, as seen by this clock, or when it starts holding.
// Callers hold e.mu.
func (e *MultiClusterMetricsExtractor) replicasFlowControl(id string, heldFamily, waitFamily, lastFamily *dto.MetricFamily) attrmetrics.MultiClusterFlowControl {
	if heldFamily == nil || waitFamily == nil || lastFamily == nil {
		return nil
	}
	byPriority := func(family *dto.MetricFamily) map[int]float64 {
		values := map[int]float64{}
		for _, metric := range family.GetMetric() {
			if p, ok := priorityOf(metric); ok {
				values[p] = extractValue(metric)
			}
		}
		return values
	}
	held, wait, last := byPriority(heldFamily), byPriority(waitFamily), byPriority(lastFamily)
	pool := e.replicas[id]
	if pool == nil {
		pool = map[int]*replicasBand{}
		e.replicas[id] = pool
	}
	now := float64(e.now().UnixNano()) / 1e9
	bands := attrmetrics.MultiClusterFlowControl{}
	for p := range held {
		b := pool[p]
		if b == nil {
			b = &replicasBand{lastProgress: now, lastDispatch: last[p]}
			pool[p] = b
		}
		// Only a later dispatch is progress: the aggregate goes back in time
		// when the replica that dispatched last goes away.
		if last[p] > b.lastDispatch || (held[p] > 0 && b.held == 0) {
			b.lastProgress = now
		}
		// Kept monotonic: scrapes can alternate between replicas that see different aggregates.
		b.held, b.lastDispatch = held[p], max(b.lastDispatch, last[p])
		bands[p] = attrmetrics.FlowControlBand{Held: held[p], RecentWait: wait[p], LastProgress: b.lastProgress}
	}
	for p := range pool {
		if _, ok := bands[p]; !ok {
			delete(pool, p)
		}
	}
	return bands
}

// add records a scrape's growth in the history and returns the band; rated: the scrape had the wait family.
func (h *waitHistory) add(g waitSample, held, now, window float64, rated bool) attrmetrics.FlowControlBand {
	last := h.samples[len(h.samples)-1]
	if g.dispatched > 0 || (held > 0 && h.held == 0) {
		h.lastProgress = now
	}
	cur := waitSample{at: now, sum: last.sum + g.sum, count: last.count + g.count, busy: last.busy, busyDispatched: last.busyDispatched,
		cancelledSum: last.cancelledSum + g.cancelledSum, cancelledCount: last.cancelledCount + g.cancelledCount}
	// A band holding requests is saturated: its dispatches are the drain rate.
	if rated {
		if h.ratedHeld > 0 {
			cur.busy += now - h.ratedAt
			cur.busyDispatched += g.drained
		}
		h.ratedAt, h.ratedHeld = now, held
	}
	h.held = held
	h.samples = append(h.samples, cur)
	// Keep one sample at or before the window start as the baseline.
	for len(h.samples) > 2 && h.samples[1].at <= now-window {
		h.samples = h.samples[1:]
	}
	band := attrmetrics.FlowControlBand{Held: held, LastProgress: h.lastProgress}
	base := h.samples[0]
	if sum, count := types.RecentWaitTotals(cur.sum-base.sum, cur.count-base.count,
		cur.cancelledSum-base.cancelledSum, cur.cancelledCount-base.cancelledCount); count > 0 {
		band.RecentWait = sum / count
	}
	// No dispatch, no rate: the stall rule covers that band.
	if busy, n := cur.busy-base.busy, cur.busyDispatched-base.busyDispatched; held > 0 && n > 0 && busy >= predictedWaitMinBusy.Seconds() {
		band.PredictedWait = held * busy / n
	}
	return band
}

// seriesKey identifies a series by its full label set.
func seriesKey(metric *dto.Metric) string {
	labels := make([]string, 0, len(metric.GetLabel()))
	for _, label := range metric.GetLabel() {
		labels = append(labels, label.GetName()+"="+label.GetValue())
	}
	sort.Strings(labels)
	return strings.Join(labels, "\xff")
}

// readyAcrossPools returns the smallest pool's ready-pod count: a P/D cluster serves only as many requests as its smaller pool.
func (e *MultiClusterMetricsExtractor) readyAcrossPools(payload sourcemetrics.PrometheusMetricMap) (float64, error) {
	family := payload[e.readySpec.Name]
	pools := map[string]*dto.MetricFamily{}
	for _, metric := range family.GetMetric() {
		name := poolOf(metric)
		if pools[name] == nil {
			pools[name] = emptyLike(family)
		}
		pools[name].Metric = append(pools[name].Metric, metric)
	}
	if len(pools) <= 1 {
		return e.readySpec.aggregateMetric(payload, aggregateSum, rankFilter{})
	}
	least := math.Inf(1)
	for _, f := range pools {
		n, err := e.readySpec.aggregateMetric(sourcemetrics.PrometheusMetricMap{e.readySpec.Name: f}, aggregateSum, rankFilter{})
		if err != nil {
			continue // not this spec's series
		}
		least = math.Min(least, n)
	}
	if math.IsInf(least, 1) {
		return e.readySpec.aggregateMetric(payload, aggregateSum, rankFilter{})
	}
	return least, nil
}

// readyEndpoints returns the pool's ready-pod count to apply: the first one
// seen, then a new count only once it held for readyEndpointsHold (from 0:
// readyFromZeroHold), except a drop to 0, which applies at once.
func (e *MultiClusterMetricsExtractor) readyEndpoints(ep fwkdl.Endpoint, payload sourcemetrics.PrometheusMetricMap) (float64, bool) {
	id := endpointID(ep)
	seen, err := e.readyAcrossPools(payload)
	e.mu.Lock()
	defer e.mu.Unlock()
	now := float64(e.now().UnixNano()) / 1e9
	r := e.ready[id]
	if err != nil {
		switch {
		case r == nil:
			return 0, false
		case r.missingSince == 0:
			r.missingSince = now
		case now-r.missingSince >= readyEndpointsHold.Seconds():
			delete(e.ready, id)
			return readyNotReported, true
		}
		return r.applied, true
	}
	hold := readyEndpointsHold.Seconds()
	switch {
	case r == nil:
		r = &readyCount{applied: seen, pending: seen}
		e.ready[id] = r
	case r.applied == 0:
		hold = readyFromZeroHold.Seconds()
	}
	r.missingSince = 0
	switch {
	case seen == r.applied || seen == 0:
		r.applied, r.pending = seen, seen
	case seen != r.pending:
		r.pending, r.pendingSince = seen, now
	case now-r.pendingSince >= hold:
		r.applied = seen
	}
	return r.applied, true
}

// prune records that id was scraped now and, at most once a minute, drops the
// state of endpoints not scraped for endpointStateTTL.
func (e *MultiClusterMetricsExtractor) prune(id string) {
	now := float64(e.now().UnixNano()) / 1e9
	e.mu.Lock()
	defer e.mu.Unlock()
	e.seen[id] = now
	if now-e.lastPrune < 60 {
		return
	}
	e.lastPrune = now
	for other, at := range e.seen {
		if now-at > endpointStateTTL.Seconds() {
			delete(e.seen, other)
			delete(e.ready, other)
			for key := range e.waits {
				if key == other || strings.HasPrefix(key, other+poolKeySep) {
					delete(e.waits, key)
				}
			}
			for key := range e.replicas {
				if strings.HasPrefix(key, other+poolKeySep) {
					delete(e.replicas, key)
				}
			}
		}
	}
}

func endpointID(ep fwkdl.Endpoint) string {
	if meta := ep.GetMetadata(); meta != nil {
		return meta.ID.String()
	}
	return ""
}

// labelOf reads a series' label.
func labelOf(metric *dto.Metric, name string) (string, bool) {
	for _, label := range metric.GetLabel() {
		if label.GetName() == name {
			return label.GetValue(), true
		}
	}
	return "", false
}

// priorityOf reads a series' priority label.
func priorityOf(metric *dto.Metric) (int, bool) {
	for _, label := range metric.GetLabel() {
		if label.GetName() == "priority" {
			p, err := strconv.Atoi(label.GetValue())
			return p, err == nil
		}
	}
	return 0, false
}

var _ sourcemetrics.FamilyReader = &MultiClusterMetricsExtractor{}

// MetricFamilies lists the pool aggregate families.
func (e *MultiClusterMetricsExtractor) MetricFamilies() []string {
	names := make([]string, 0, len(e.metrics)+6)
	for _, m := range e.metrics {
		names = append(names, m.spec.Name)
	}
	return append(names, e.flowControlQueueFamily, e.flowControlWaitFamily, e.readySpec.Name,
		replicasQueueMetric, replicasWaitMetric, replicasLastDispatchMetric)
}

var _ fwkplugin.ProducerPlugin = &MultiClusterMetricsExtractor{}

// Produces advertises the pool attributes so the dependency graph can verify a
// scorer's required key has a producer.
func (e *MultiClusterMetricsExtractor) Produces() map[fwkplugin.DataKey]any {
	out := make(map[fwkplugin.DataKey]any, len(e.metrics)+1)
	for _, m := range e.metrics {
		out[m.slot.DataKey()] = attrmetrics.ScalarMetricValue(0)
	}
	out[attrmetrics.MultiClusterMetricsUpdatedAtDataKey] = attrmetrics.ScalarMetricValue(0)
	out[attrmetrics.MultiClusterFlowControlDataKey] = attrmetrics.MultiClusterFlowControl{}
	out[attrmetrics.MultiClusterReadyEndpointsDataKey] = attrmetrics.ScalarMetricValue(0)
	return out
}

// MultiClusterMetricsExtractorFactory instantiates the extractor from configuration.
func MultiClusterMetricsExtractorFactory(name string, parameters *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	params := &multiClusterMetricsExtractorParams{}
	if parameters != nil {
		if err := parameters.Decode(params); err != nil {
			return nil, err
		}
	}
	return NewMultiClusterMetricsExtractor(name, params)
}
