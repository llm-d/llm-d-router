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
// Package utilization implements a reactive saturation detector and scheduling filter for LLM
// routing. It evaluates endpoint telemetry (queue depth and KV cache memory utilization) using a
// roofline model to determine physical system saturation and apply proportional backpressure.
//
// For detailed architectural trade-offs and configuration, see the package README.
package utilization

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"github.com/go-logr/logr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrenginecapacity "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/enginecapacity"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

const (
	// UtilizationDetectorType is the unique identifier for this plugin.
	UtilizationDetectorType = "utilization-detector"

	// staleWarnInterval bounds how often the detector logs about endpoints with missing or stale
	// metrics. Saturation is evaluated every dispatch cycle (~1ms), so the condition must be logged
	// on a time budget, never per evaluation.
	staleWarnInterval = 30 * time.Second

	// queueCapCheckWindow is how long a check of the engine queue caps stays due once it starts (see
	// queueCapCheckDue).
	queueCapCheckWindow = 100 * time.Millisecond
)

// UtilizationDetectorFactory instantiates the detector plugin using the provided JSON parameters.
func UtilizationDetectorFactory(
	name string,
	params *json.Decoder,
	handle fwkplugin.Handle,
) (fwkplugin.Plugin, error) {
	var apiCfg apiConfig
	if params != nil {
		if err := params.Decode(&apiCfg); err != nil {
			return nil, fmt.Errorf("failed to unmarshal utilization detector config: %w", err)
		}
	}
	cfg, err := buildConfig(&apiCfg)
	if err != nil {
		return nil, err
	}
	logger := log.FromContext(handle.Context())
	if refresh := handle.RefreshMetricsInterval(); refresh > cfg.MetricsStalenessThreshold {
		logger.Info("Warning: refresh-metrics-interval exceeds metricsStalenessThreshold; "+
			"metrics will be stale between polls",
			"detector", name,
			"refreshMetricsInterval", refresh.String(),
			"metricsStalenessThreshold", cfg.MetricsStalenessThreshold.String())
	}
	return NewDetector(name, *cfg, logger), nil
}

var (
	_ fwksched.Filter                        = &Detector{}
	_ flowcontrol.SaturationDetector         = &Detector{}
	_ flowcontrol.DispatchReservationTracker = &Detector{}
	_ flowcontrol.PeerDemandConsumer         = &Detector{}
	_ flowcontrol.MetricsStalenessReporter   = &Detector{}
	_ fwkplugin.ConsumerPlugin               = &Detector{}
)

// Detector determines system saturation based on metrics of the given candidate pods.
type Detector struct {
	config                Config
	typedName             fwkplugin.TypedName
	inFlightLoadDataKey   fwkplugin.DataKey
	engineCapacityDataKey fwkplugin.DataKey
	queueThresholdKey     fwkplugin.DataKey
	kvThresholdKey        fwkplugin.DataKey
	logger                logr.Logger

	// loggedThresholdFallback limits fallback logging to once per detector without tracking endpoints.
	loggedThresholdFallback atomic.Bool

	// lastStaleWarnNanos is the wall-clock time (UnixNano) of the most recent stale-metrics log,
	// accessed atomically because Saturation may be called concurrently.
	lastStaleWarnNanos atomic.Int64

	// lastKVCapacityWarnNanos is the wall-clock time (UnixNano) of the most recent log about a
	// projected KV cache growth that is not applied.
	lastKVCapacityWarnNanos atomic.Int64

	// lastTermLogNanos is the wall-clock time (UnixNano) of the most recent log of the terms of a
	// saturation at or above 1.0, for the unpartitioned pool, the prefill stage and the decode
	// stage.
	lastTermLogNanos [3]atomic.Int64

	// lastQueueCapCheckNanos is the wall-clock time (UnixNano) at which the most recent check of the
	// engine queue caps started.
	lastQueueCapCheckNanos atomic.Int64

	// loggedQueueCaps holds the engine queue caps logged by warnQueueCap. It has one entry for each
	// distinct cap, so endpoint churn does not grow it.
	loggedQueueCaps sync.Map

	// dispatchReservations holds the requests flow control released that PreRequest has not
	// published, guarded by dispatchMu. pendingDispatches is their count, which Saturation reads
	// without the lock.
	dispatchMu           sync.Mutex
	dispatchReservations map[string]struct{}
	pendingDispatches    atomic.Int64

	// peers reports the requests the other EPP replicas released that are not on an endpoint yet.
	// It is nil unless flowControl.crossReplica publishes band demand.
	peers atomic.Pointer[peerSource]
}

type peerSource struct{ flowcontrol.PeerDemand }

// ReserveDispatch counts a request from its release by flow control. Neither the scrape nor the
// in-flight credit covers it until PreRequest has run.
func (d *Detector) ReserveDispatch(requestID string) bool {
	if requestID == "" {
		return false
	}
	d.dispatchMu.Lock()
	if _, loaded := d.dispatchReservations[requestID]; loaded {
		d.dispatchMu.Unlock()
		return false
	}
	if d.dispatchReservations == nil {
		d.dispatchReservations = make(map[string]struct{})
	}
	d.dispatchReservations[requestID] = struct{}{}
	d.pendingDispatches.Add(1)
	d.dispatchMu.Unlock()
	return true
}

// ReleaseDispatch removes a dispatch reservation. Duplicate and unknown releases are no-ops.
func (d *Detector) ReleaseDispatch(requestID string) bool {
	if requestID == "" {
		return false
	}
	d.dispatchMu.Lock()
	if _, loaded := d.dispatchReservations[requestID]; !loaded {
		d.dispatchMu.Unlock()
		return false
	}
	delete(d.dispatchReservations, requestID)
	d.pendingDispatches.Add(-1)
	d.dispatchMu.Unlock()
	return true
}

// SetPeerDemand implements flowcontrol.PeerDemandConsumer. A request a peer replica released and
// has not placed yet is in no engine metric either, so Saturation counts it with the reservations.
func (d *Detector) SetPeerDemand(peers flowcontrol.PeerDemand) {
	if peers == nil {
		d.peers.Store(nil)
		return
	}
	d.peers.Store(&peerSource{peers})
}

// NewDetector creates a new instance of the Utilization Detector.
// The config provides the thresholds for determining saturation.
func NewDetector(name string, cfg Config, logger logr.Logger) *Detector {
	typedName := fwkplugin.TypedName{
		Type: UtilizationDetectorType,
		Name: name,
	}

	pluginLogger := logger.WithName(typedName.String())
	pluginLogger.V(logutil.DEFAULT).Info("Creating new UtilizationDetector",
		"queueDepthThreshold", cfg.QueueDepthThreshold,
		"kvCacheUtilThreshold", cfg.KVCacheUtilThreshold,
		"metricsStalenessThreshold", cfg.MetricsStalenessThreshold.String(),
		"stalenessPolicy", cfg.StalenessPolicy,
		"headroom", cfg.Headroom)

	if cfg.Headroom > 1.0 {
		pluginLogger.Info("Unusually high headroom configured; verify value is a fraction, not a percentage",
			"headroom", cfg.Headroom,
			"effectiveBurst", fmt.Sprintf("%.0f%%", cfg.Headroom*100))
	}

	return &Detector{
		config:                cfg,
		typedName:             typedName,
		inFlightLoadDataKey:   attrconcurrency.InFlightLoadDataKey.WithNonEmptyProducerName(cfg.InFlightLoadProducerName),
		engineCapacityDataKey: attrenginecapacity.EngineCapacityAttributeKey.WithNonEmptyProducerName(cfg.EngineCapacityExtractorName),
		queueThresholdKey:     attrmetrics.ScalarMetricDataKey(cfg.QueueDepthThresholdAttribute),
		kvThresholdKey:        attrmetrics.ScalarMetricDataKey(cfg.KVCacheUtilThresholdAttribute),
		logger:                pluginLogger,
	}
}

// Consumes declares InFlightLoad as an optional dependency: it supplies the
// scrape-lag compensation and the projected KV cache growth in Saturation and Filter, but the
// detector still functions on scraped metrics and dispatch reservations when no
// inflight-load-producer is configured.
// DeferredQueueSize is optional too: only engine configs with a deferredRequestsSpec publish it.
// EngineCapacity is read by warnQueueCap when an engine-capacity-extractor is configured.
func (d *Detector) Consumes() fwkplugin.DataDependencies {
	optional := map[fwkplugin.DataKey]any{
		d.inFlightLoadDataKey:                attrconcurrency.InFlightLoad{},
		attrmetrics.DeferredQueueSizeDataKey: attrmetrics.ScalarMetricValue(0),
		d.engineCapacityDataKey:              attrenginecapacity.EngineCapacity{},
	}
	if d.config.QueueDepthThresholdAttribute != "" {
		optional[d.queueThresholdKey] = attrmetrics.ScalarMetricValue(0)
	}
	if d.config.KVCacheUtilThresholdAttribute != "" {
		optional[d.kvThresholdKey] = attrmetrics.ScalarMetricValue(0)
	}
	return fwkplugin.DataDependencies{Optional: optional}
}

// inFlightLoad returns the endpoint's InFlightLoad attribute, or nil when the endpoint carries
// none.
func (d *Detector) inFlightLoad(attrs datalayer.AttributeMap) *attrconcurrency.InFlightLoad {
	if attrs == nil {
		return nil
	}
	if val, ok := attrs.Get(d.inFlightLoadDataKey); ok {
		if load, ok := val.(*attrconcurrency.InFlightLoad); ok {
			return load
		}
	}
	return nil
}

// queueDepth returns the scraped waiting queue less DeferredQueueSize (see
// attrmetrics.EffectiveWaitingQueueSize), plus the in-flight requests the
// scrape does not yet reflect (see Saturation).
func queueDepth(m *datalayer.Metrics, attrs datalayer.AttributeMap, load *attrconcurrency.InFlightLoad) float64 {
	if attrs == nil {
		return float64(m.WaitingQueueSize)
	}
	queued := attrmetrics.EffectiveWaitingQueueSize(m.WaitingQueueSize, attrs)
	if load != nil {
		queued += float64(max(0, load.Requests-int64(m.WaitingQueueSize)-int64(m.RunningRequestsSize)))
	}
	return queued
}

// projectedKVCacheUsage returns the share of its KV cache the endpoint needs if its running
// requests decode to their output limits (see Saturation). It is zero when the
// inflight-load-producer projects no growth or the endpoint reports no cache capacity.
func (d *Detector) projectedKVCacheUsage(m *datalayer.Metrics, load *attrconcurrency.InFlightLoad) float64 {
	if load == nil || load.KVGrowthTokens <= 0 {
		return 0
	}
	if m.CacheBlockSize <= 0 || m.CacheNumBlocks <= 0 {
		d.maybeLogMissingKVCapacity()
		return 0
	}
	return m.KVCacheUsagePercent + float64(load.KVGrowthTokens)/(float64(m.CacheBlockSize)*float64(m.CacheNumBlocks))
}

// maybeLogMissingKVCapacity logs at most once per staleWarnInterval that a projected KV cache
// growth is not applied.
func (d *Detector) maybeLogMissingKVCapacity() {
	now := time.Now().UnixNano()
	last := d.lastKVCapacityWarnNanos.Load()
	if now-last < int64(staleWarnInterval) || !d.lastKVCapacityWarnNanos.CompareAndSwap(last, now) {
		return
	}
	d.logger.V(logutil.DEFAULT).Info(
		"Projected KV cache growth is not applied: an endpoint reports no KV cache capacity; " +
			"check that the metrics mapping scrapes the cache block size and block count")
}

// TypedName returns the type and name tuple of this plugin instance.
func (d *Detector) TypedName() fwkplugin.TypedName {
	return d.typedName
}

// MetricsStalenessThreshold returns how old an endpoint's metrics can be before the detector
// treats them as stale.
func (d *Detector) MetricsStalenessThreshold() time.Duration {
	return d.config.MetricsStalenessThreshold
}

// Saturation calculates the saturation level of the pool.
//
// With no pending dispatches it returns an aggregate saturation signal where:
//
//	Saturation = Average(PodSaturationScore)
//
// For each pod, the score is determined by the most constrained resource (Compute or Memory):
//
//	PodScore = Max(WaitingQueue / QueueThreshold, KVCacheUsage / KVCacheThreshold, ProjectedKVCacheUsage)
//
// WaitingQueue is WaitingQueueSize less the DeferredQueueSize attribute when the extractor
// publishes one.
//
// A pending dispatch is a request that flow control released, on this EPP replica or a peer, and
// PreRequest has not published yet. Each one adds one request to the queues of the pods Filter
// keeps. A pod whose KV term is above its queue ratio can take requests before its score rises, so
// only the pending dispatches beyond that room raise the saturation. When Filter would exclude
// every pod it returns them all, and the pending dispatches then count against every pod that is
// scored from metrics.
//
// Pods with missing or stale metrics contribute 1.0 under the saturated policy, or are excluded
// from the average under the ignore policy. Under the hold policy they are excluded too, except that
// while no pod has fresh metrics, each is scored with its last ones for a bounded time.
//
// # Scrape-lag compensation
//
// WaitingQueueSize is scraped on a poller (default 50ms) while the flow
// controller's dispatch loop runs at ~1ms, so between two scrapes the queue term
// is stale-low and the gate would let the controller over-dispatch. When an
// inflight-load-producer is configured, the detector corrects for this using the
// producer's per-endpoint in-flight request count, which is incremented in
// PreRequest and decremented on request completion (so it already accounts for
// requests that returned since the last scrape). The lag is the tracked
// in-flight requests the scrape does not yet reflect:
//
//	credit = max(0, InFlightRequests - (WaitingQueueSize + RunningRequestsSize))
//
// The credit corrects each endpoint's score before aggregation. It is added
// only to the queue-depth term (the fast, controllable signal); the KV-cache
// term is left as measured. Endpoints without the attribute contribute zero
// credit and fall back to the scraped queue depth. See the package README for
// the assumptions the compensation rests on.
//
// # Projected KV cache growth
//
// When the inflight-load-producer publishes KVGrowthTokens, the score also
// covers the blocks the running requests can still take as they decode:
//
//	ProjectedKVCacheUsage = KVCacheUsage + KVGrowthTokens / (CacheBlockSize * CacheNumBlocks)
//
// The term reaches 1.0 when the projected need equals the cache capacity;
// KVCacheThreshold applies to the measured usage only.
func (d *Detector) Saturation(ctx context.Context, candidates []datalayer.Endpoint) float64 {
	stage := flowcontrol.SaturationStageFromContext(ctx)
	if len(candidates) == 0 {
		// No candidates means no stale endpoints. Keeping the gauge current here prevents a stale
		// reading from a previous evaluation misattributing an empty-pool stall to a metrics
		// collection failure.
		metrics.RecordFlowControlStaleEndpoints(d.typedName.Name, stage, 0)
		return 1.0
	}

	// The director releases a reservation after PreRequest has published the request's endpoint
	// load. Reading the reservations before the endpoints counts a request whose reservation is
	// released during this evaluation at least once.
	pending := d.pendingDispatches.Load()
	if peers := d.peers.Load(); peers != nil {
		if dispatching, ok := peers.DispatchingRequests(); ok {
			// queueDepthThreshold x endpoints pending requests saturate the pool on their own, so
			// the bound changes no dispatch decision. A product that overflows int is not applied,
			// and limit keeps the sum within int64.
			limit := math.MaxInt64 - max(0, pending)
			// Endpoint attributes can publish thresholds above the configured one, so only the
			// overflow bound applies when the detector reads them.
			if d.config.QueueDepthThresholdAttribute == "" && d.config.QueueDepthThreshold <= math.MaxInt/len(candidates) {
				limit = min(limit, int64(d.config.QueueDepthThreshold*len(candidates)))
			}
			pending += int64(min(dispatching, uint64(limit))) //#nosec G115 -- limit is in [0, MaxInt64 - max(0, pending)]
		}
	}
	queueThreshold := float64(d.config.QueueDepthThreshold)
	var qLimit, kvLimit float64
	if pending > 0 {
		qLimit, kvLimit = d.routingLimits()
	}

	var totalScore, queueScore, kvScore, projectedScore, staleScore float64
	var staleCount, excluded, measured, atQueueThreshold, atKVThreshold, atProjectedCapacity int
	// With pending dispatches, routableQueueDepth sums the queues the pending requests can join,
	// and blockedKVScore and blockedProjectedScore sum the KV terms of the endpoints Filter
	// excludes for a KV term above their queue ratio.
	var routableQueueDepth, blockedQueueDepth, blockedKVScore, blockedProjectedScore float64
	var hasRoutableEndpoint bool
	// Next to fresh endpoints, the last scores of pods that stopped answering would show room that
	// the live pods do not have, and hold the gate open.
	hold := d.config.StalenessPolicy == StalenessHold &&
		!slices.ContainsFunc(candidates, func(e datalayer.Endpoint) bool { return d.fresh(e.GetMetrics()) })
	var routableQueueRatio, blockedQueueRatio, freshQueueThresholdSum, uniformQueueThreshold float64
	var routableQueueThresholdSum, uniformRoutableQueueThreshold float64
	var freshCount, routableCount int
	heterogeneous := false
	for _, e := range candidates {
		podMetrics := e.GetMetrics()

		stale := !d.fresh(podMetrics)
		if stale {
			staleCount++
			if d.config.StalenessPolicy != StalenessIgnore && d.config.StalenessPolicy != StalenessHold {
				// An endpoint whose metrics are missing or stale scores as fully saturated. A
				// fleet-wide metrics collection failure therefore halts dispatch entirely rather
				// than admitting blind; the gauge and the rate-limited log below exist so
				// operators can tell that stall apart from genuine overload (which typically
				// scores above 1.0).
				totalScore += 1.0
				staleScore += 1.0
				continue
			}
			if !hold || !d.held(podMetrics) {
				excluded++
				continue
			}
		}
		measured++

		attrs := e.GetAttributes()
		load := d.inFlightLoad(attrs)
		depth := queueDepth(podMetrics, attrs, load)
		endpointQueueThreshold, endpointKVThreshold := d.endpointThresholds(attrs)
		qRatio := depth / endpointQueueThreshold
		kvRatio := podMetrics.KVCacheUsagePercent / endpointKVThreshold
		projected := d.projectedKVCacheUsage(podMetrics, load)

		// Roofline Analysis: The pod is saturated if either resource is exhausted.
		totalScore += max(qRatio, kvRatio, projected)
		switch {
		case qRatio >= kvRatio && qRatio >= projected:
			queueScore += qRatio
		case kvRatio >= projected:
			kvScore += kvRatio
		default:
			projectedScore += projected
		}
		if qRatio >= 1.0 {
			atQueueThreshold++
		}
		if kvRatio >= 1.0 {
			atKVThreshold++
		}
		if projected >= 1.0 {
			atProjectedCapacity++
		}
		if pending > 0 {
			if freshCount == 0 {
				uniformQueueThreshold = endpointQueueThreshold
			} else if endpointQueueThreshold != uniformQueueThreshold {
				heterogeneous = true
			}
			freshCount++
			freshQueueThresholdSum += endpointQueueThreshold
			endpointQLimit, endpointKVLimit := qLimit, kvLimit
			if d.hasThresholdAttributes() {
				endpointQLimit, endpointKVLimit = d.routingLimitsFor(endpointQueueThreshold, endpointKVThreshold)
			}
			routable := !stale &&
				withinRoutingLimits(depth, podMetrics.KVCacheUsagePercent, projected, endpointQLimit, endpointKVLimit)
			if routable {
				if routableCount == 0 {
					uniformRoutableQueueThreshold = endpointQueueThreshold
				}
				routableCount++
				routableQueueThresholdSum += endpointQueueThreshold
			}
			hasRoutableEndpoint = hasRoutableEndpoint || routable
			switch {
			case routable || qRatio >= max(kvRatio, projected):
				routableQueueDepth += depth
				routableQueueRatio += qRatio
			case kvRatio >= projected:
				blockedKVScore += kvRatio
				blockedQueueDepth += depth
				blockedQueueRatio += qRatio
			default:
				blockedProjectedScore += projected
				blockedQueueDepth += depth
				blockedQueueRatio += qRatio
			}
		}
	}

	if pending > 0 && measured > 0 {
		if !hasRoutableEndpoint {
			// Filter returns the original candidates when it would exclude them all, so the pending
			// requests can join any of these queues.
			routableQueueDepth += blockedQueueDepth
			routableQueueRatio += blockedQueueRatio
			blockedKVScore, blockedProjectedScore = 0, 0
		}
		// Pending requests go only to endpoints Filter keeps, unless Filter would exclude every
		// endpoint and fails open.
		thresholdSum, thresholdCount := freshQueueThresholdSum, freshCount
		if routableCount > 0 {
			thresholdSum, thresholdCount = routableQueueThresholdSum, routableCount
			uniformQueueThreshold = uniformRoutableQueueThreshold
		}
		// Depths are summed before the division because summed per-endpoint ratios can round below
		// 1.0 for a pool at its threshold, which lets one more request through.
		pendingThreshold := queueThreshold
		if d.config.QueueDepthThresholdAttribute != "" {
			pendingThreshold = uniformQueueThreshold
		}
		pendingQueueScore := (routableQueueDepth + float64(pending)) / pendingThreshold
		if heterogeneous {
			// Pending requests spread in proportion to the queue thresholds of the endpoints that
			// can take them.
			pendingQueueScore = routableQueueRatio + float64(pending)/(thresholdSum/float64(thresholdCount))
		}
		if withPending := staleScore + blockedKVScore + blockedProjectedScore + pendingQueueScore; withPending > totalScore {
			totalScore = withPending
			queueScore, kvScore, projectedScore = pendingQueueScore, blockedKVScore, blockedProjectedScore
		}
	}

	metrics.RecordFlowControlStaleEndpoints(d.typedName.Name, stage, staleCount)
	if staleCount > 0 {
		d.maybeLogStaleEndpoints(staleCount, len(candidates))
	}

	// Excluded endpoints are out of the average. If every candidate is excluded the pool scores
	// 0.0 and dispatch continues, consistent with Filter's fail-open fallback.
	scored := float64(len(candidates) - excluded)
	if scored == 0 {
		return 0.0
	}

	saturation := totalScore / scored
	if saturation >= 1.0 {
		if v := d.logger.V(logutil.DEFAULT); v.Enabled() && d.termLogDue(stage) {
			// queueDepth, kvCache, projectedKVCache and staleMetrics add up to the saturation.
			// Two pools can log the same four values with different terms at their limits, which
			// the three counts tell apart.
			v.Info("Saturation is at or above 1.0",
				"stage", stage,
				"endpoints", len(candidates),
				"saturation", saturation,
				"queueDepth", queueScore/scored,
				"kvCache", kvScore/scored,
				"projectedKVCache", projectedScore/scored,
				"staleMetrics", staleScore/scored,
				"endpointsAtQueueDepthThreshold", atQueueThreshold,
				"endpointsAtKVCacheThreshold", atKVThreshold,
				"endpointsAtProjectedKVCacheCapacity", atProjectedCapacity)
		}
	}
	return saturation
}

// fresh reports whether an endpoint has metrics within the staleness threshold.
func (d *Detector) fresh(podMetrics *datalayer.Metrics) bool {
	return podMetrics != nil && time.Since(podMetrics.UpdateTime) <= d.config.MetricsStalenessThreshold
}

// held reports whether stale metrics are recent enough for the hold policy to score them. The
// in-flight credit goes on counting the requests that were dispatched since the last scrape, so the
// queue term follows new load during a hold.
func (d *Detector) held(podMetrics *datalayer.Metrics) bool {
	return podMetrics != nil && !podMetrics.UpdateTime.IsZero() &&
		time.Since(podMetrics.UpdateTime) <= d.config.MetricsStalenessThreshold+d.config.StalenessHoldDuration
}

// termLogDue reports whether staleWarnInterval has passed since the last log of saturation terms
// for the stage, and records the current time when it has.
func (d *Detector) termLogDue(stage string) bool {
	last := &d.lastTermLogNanos[0]
	switch stage {
	case flowcontrol.SaturationStagePrefill:
		last = &d.lastTermLogNanos[1]
	case flowcontrol.SaturationStageDecode:
		last = &d.lastTermLogNanos[2]
	}
	now := time.Now().UnixNano()
	prev := last.Load()
	return now-prev >= int64(staleWarnInterval) && last.CompareAndSwap(prev, now)
}

// maybeLogStaleEndpoints logs the stale-metrics condition at most once per staleWarnInterval.
func (d *Detector) maybeLogStaleEndpoints(staleCount, total int) {
	now := time.Now().UnixNano()
	last := d.lastStaleWarnNanos.Load()
	if now-last < int64(staleWarnInterval) {
		return
	}
	if !d.lastStaleWarnNanos.CompareAndSwap(last, now) {
		return // Another goroutine logged concurrently.
	}
	d.logger.V(logutil.DEFAULT).Info(
		"Endpoints with missing or stale metrics observed; "+
			"if dispatch is stalled, check model-server metrics collection (scrape path, port, TLS, auth)",
		"staleEndpoints", staleCount,
		"totalEndpoints", total,
		"stalenessPolicy", d.config.StalenessPolicy,
		"metricsStalenessThreshold", d.config.MetricsStalenessThreshold.String())
}

// queueLimit returns threshold * (1 + headroom). float64 stores a headroom such as 0.1 slightly
// high, so 100 * 1.1 evaluates to 110.00000000000001. The float64 error of the product is below
// 1e-15 of its value, so a product within 1e-14 of its value from an integer is taken as that
// integer, and any other product is kept as is.
func queueLimit(threshold float64, headroom float64) float64 {
	limit := threshold * (1.0 + headroom)
	if rounded := math.Round(limit); math.Abs(limit-rounded) <= 1e-14*limit {
		return rounded
	}
	return limit
}

// routingLimits returns the queue depth and the KV cache usage at which Filter excludes an endpoint.
func (d *Detector) routingLimits() (qLimit, kvLimit float64) {
	return d.routingLimitsFor(float64(d.config.QueueDepthThreshold), d.config.KVCacheUtilThreshold)
}

// withinRoutingLimits reports whether Filter keeps an endpoint with these readings.
func withinRoutingLimits(queueDepth, kvUsage, projectedKVUsage, qLimit, kvLimit float64) bool {
	return queueDepth < qLimit && kvUsage < kvLimit && projectedKVUsage < 1.0
}

// queueCapCheckDue reports whether Filter compares the engine queue caps with its limit now. A check
// starts staleWarnInterval after the last one and stays due for queueCapCheckWindow, which covers
// every profile of a request. The prefill and decode profiles share the detector, and if one call
// used up the check, the profile that runs first would take nearly all of them.
func (d *Detector) queueCapCheckDue(now time.Time) bool {
	last := d.lastQueueCapCheckNanos.Load()
	elapsed := now.UnixNano() - last
	return elapsed < int64(queueCapCheckWindow) ||
		elapsed >= int64(staleWarnInterval) && d.lastQueueCapCheckNanos.CompareAndSwap(last, now.UnixNano())
}

// warnQueueCap logs that the endpoint's engine rejects requests at a queue depth that Filter still
// accepts. It logs once for each distinct cap.
func (d *Detector) warnQueueCap(endpoint fwksched.Endpoint, qLimit, queueThreshold float64) {
	if d.config.QueueDepthThresholdAttribute != "" {
		queueThreshold, _ = d.endpointThresholds(endpoint)
		qLimit = queueLimit(queueThreshold, d.config.Headroom)
	}
	capacity, ok := datalayer.ReadAttribute[*attrenginecapacity.EngineCapacity](endpoint,
		d.engineCapacityDataKey)
	if !ok || capacity.MaxQueuedRequests == nil || float64(*capacity.MaxQueuedRequests) >= qLimit {
		return
	}
	if _, logged := d.loggedQueueCaps.LoadOrStore(*capacity.MaxQueuedRequests, struct{}{}); logged {
		return
	}
	d.logger.Info("Queue depth limit is above the engine's queue cap, so requests can go to an endpoint that rejects them; "+
		"lower queueDepthThreshold or headroom, or raise the engine's cap",
		"endpoint", endpoint.GetMetadata().GetNamespacedName().String(),
		"engineQueueCap", *capacity.MaxQueuedRequests,
		"queueDepthLimit", qLimit,
		"queueDepthThreshold", queueThreshold,
		"headroom", d.config.Headroom)
}

// Filter blocks traffic to specific pods that are physically saturated or exceeding their safety limits.
//
// It applies a relaxed limit (Threshold * (1 + Headroom)) to allow for scheduling flexibility and burst tolerance.
// The KV cache limit is capped at 1.0.
// The queue depth includes the same scrape-lag compensation as Saturation, and an endpoint whose
// projected KV cache usage reaches 1.0 is blocked.
func (d *Detector) Filter(
	_ context.Context,
	_ *fwksched.InferenceRequest,
	endpoints []fwksched.Endpoint,
) []fwksched.Endpoint {
	qLimit, kvLimit := d.routingLimits()

	now := time.Now()
	if len(endpoints) > 0 && d.queueCapCheckDue(now) {
		for _, endpoint := range endpoints {
			d.warnQueueCap(endpoint, qLimit, float64(d.config.QueueDepthThreshold))
		}
	}

	// Pre-allocate assuming most endpoints will pass the filter to minimize allocations.
	filtered := make([]fwksched.Endpoint, 0, len(endpoints))

	for _, endpoint := range endpoints {
		podMetrics := endpoint.GetMetrics()
		if podMetrics == nil || now.Sub(podMetrics.UpdateTime) > d.config.MetricsStalenessThreshold {
			continue
		}

		load := d.inFlightLoad(endpoint)
		endpointQLimit, endpointKVLimit := qLimit, kvLimit
		if d.hasThresholdAttributes() {
			endpointQLimit, endpointKVLimit = d.routingLimitsFor(d.endpointThresholds(endpoint))
		}
		if withinRoutingLimits(queueDepth(podMetrics, endpoint, load), podMetrics.KVCacheUsagePercent,
			d.projectedKVCacheUsage(podMetrics, load), endpointQLimit, endpointKVLimit) {
			filtered = append(filtered, endpoint)
		}
	}
	if len(filtered) == 0 {
		if len(endpoints) > 0 {
			metrics.RecordUtilizationDetectorFilterFailOpen(d.typedName.Name)
		}
		return endpoints
	}
	return filtered
}

// FailsOpen reports that Filter returns every endpoint when all are over their
// limit or stale, which hides from a caller that no endpoint has room.
func (d *Detector) FailsOpen() bool {
	return true
}
