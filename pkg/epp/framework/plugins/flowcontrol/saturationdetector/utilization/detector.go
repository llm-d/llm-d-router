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

	// reservationAverageWeight is the share one release contributes to reservationAverage.
	// The average follows a change in load within about 16 releases.
	reservationAverageWeight = 1.0 / 16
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
	_ fwkplugin.ConsumerPlugin               = &Detector{}
)

// Detector determines system saturation based on metrics of the given candidate pods.
type Detector struct {
	config              Config
	typedName           fwkplugin.TypedName
	inFlightLoadDataKey fwkplugin.DataKey
	logger              logr.Logger

	// lastStaleWarnNanos is the wall-clock time (UnixNano) of the most recent stale-metrics log,
	// accessed atomically because Saturation may be called concurrently.
	lastStaleWarnNanos atomic.Int64

	// dispatchReservations holds requests released by flow control and awaiting PreRequest.
	reservationMu        sync.Mutex
	dispatchReservations map[string]struct{}
	// reservationAverage is the number of reservations left when one is released, averaged
	// over recent releases. In a steady stream each placement is matched by a completion at
	// an engine, so this many reservations do not lengthen the engine queues.
	reservationAverage float64
	// lastRelease is when a reservation was last released.
	lastRelease time.Time
	// lastSaturated is when Saturation last read 1.0 or more from endpoints with fresh metrics.
	lastSaturated time.Time
}

// ReserveDispatch counts a request from its release by flow control. Neither the scrape nor the
// in-flight credit covers it until PreRequest has run.
func (d *Detector) ReserveDispatch(requestID string) bool {
	if requestID == "" {
		return false
	}
	d.reservationMu.Lock()
	defer d.reservationMu.Unlock()
	if _, exists := d.dispatchReservations[requestID]; exists {
		return false
	}
	if d.dispatchReservations == nil {
		d.dispatchReservations = make(map[string]struct{})
	}
	if len(d.dispatchReservations) == 0 && time.Since(d.lastRelease) > d.config.MetricsStalenessThreshold &&
		time.Since(d.lastSaturated) > d.config.MetricsStalenessThreshold {
		// Nothing has been in placement, and the pool has read below saturation, since before the
		// oldest fresh scrape. No steady stream of placements is running or held at the gate, so
		// this reservation starts a new one.
		d.reservationAverage = 0
	}
	d.dispatchReservations[requestID] = struct{}{}
	return true
}

// ReleaseDispatch removes a dispatch reservation. Duplicate and unknown releases are no-ops.
func (d *Detector) ReleaseDispatch(requestID string) bool {
	if requestID == "" {
		return false
	}
	d.reservationMu.Lock()
	defer d.reservationMu.Unlock()
	if _, exists := d.dispatchReservations[requestID]; !exists {
		return false
	}
	delete(d.dispatchReservations, requestID)
	d.lastRelease = time.Now()
	d.reservationAverage += (float64(len(d.dispatchReservations)) - d.reservationAverage) * reservationAverageWeight
	return true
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
		config:              cfg,
		typedName:           typedName,
		inFlightLoadDataKey: attrconcurrency.InFlightLoadDataKey.WithNonEmptyProducerName(cfg.InFlightLoadProducerName),
		logger:              pluginLogger,
	}
}

// Consumes declares InFlightLoad as an optional dependency: it supplies the
// scrape-lag compensation in Saturation and Filter. Without a producer, Saturation
// still counts pending dispatches and both methods use scraped endpoint metrics.
// Only engine configs with a deferredRequestsSpec publish DeferredQueueSize.
func (d *Detector) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{
		Optional: map[fwkplugin.DataKey]any{
			d.inFlightLoadDataKey:                attrconcurrency.InFlightLoad{},
			attrmetrics.DeferredQueueSizeDataKey: attrmetrics.ScalarMetricValue(0),
		},
	}
}

// queueDepth returns the scraped waiting queue less DeferredQueueSize (see
// attrmetrics.EffectiveWaitingQueueSize), plus the in-flight requests the
// scrape does not yet reflect (see Saturation).
func (d *Detector) queueDepth(m *datalayer.Metrics, attrs datalayer.AttributeMap) float64 {
	if attrs == nil {
		return float64(m.WaitingQueueSize)
	}
	queued := attrmetrics.EffectiveWaitingQueueSize(m.WaitingQueueSize, attrs)
	if val, ok := attrs.Get(d.inFlightLoadDataKey); ok {
		if load, ok := val.(*attrconcurrency.InFlightLoad); ok {
			queued += float64(max(0, load.Requests-int64(m.WaitingQueueSize)-int64(m.RunningRequestsSize)))
		}
	}
	return queued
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
// For each pod, the score is determined by the most constrained resource (Compute or Memory):
//
//	PodScore = Max(WaitingQueue / QueueThreshold, KVCacheUsage / KVCacheThreshold)
//
// WaitingQueue is WaitingQueueSize less the DeferredQueueSize attribute when the extractor
// publishes one.
//
// Each dispatch reservation above reservationAverage adds one request to the pool's estimated
// queue. On a routing candidate whose KV ratio exceeds its queue ratio, queued work can fit
// below the existing KV score. Only counted reservations beyond that difference across routing
// candidates raise the sum of pod scores. If no endpoint passes the routing limits, Filter
// returns the original pool and all fresh endpoints are considered for placement.
//
// Pods with missing or stale metrics contribute 1.0 under the saturated policy, or are excluded
// from the average under the ignore policy.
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
func (d *Detector) Saturation(ctx context.Context, candidates []datalayer.Endpoint) float64 {
	saturation, fresh := d.saturation(ctx, candidates)
	if fresh > 0 && saturation >= 1.0 {
		// While this reading holds dispatch, the engines are full and keep completing requests,
		// so the reservation average still applies when dispatch resumes. A reading with no fresh
		// endpoint holds dispatch without measuring an engine.
		d.reservationMu.Lock()
		d.lastSaturated = time.Now()
		d.reservationMu.Unlock()
	}
	return saturation
}

// saturation returns the pool's saturation and the number of candidates with fresh metrics.
func (d *Detector) saturation(ctx context.Context, candidates []datalayer.Endpoint) (float64, int) {
	stage := flowcontrol.SaturationStageFromContext(ctx)
	if len(candidates) == 0 {
		// No candidates means no stale endpoints. Keeping the gauge current here prevents a stale
		// reading from a previous evaluation misattributing an empty-pool stall to a metrics
		// collection failure.
		metrics.RecordFlowControlStaleEndpoints(d.typedName.Name, stage, 0)
		return 1.0, 0
	}

	// The director releases a reservation after PreRequest has published the request's endpoint
	// load. Sampling reservations first keeps a request released during this evaluation in at
	// least one of the two counts.
	d.reservationMu.Lock()
	pending := max(0, len(d.dispatchReservations)-int(d.reservationAverage))
	d.reservationMu.Unlock()
	queueThreshold := float64(d.config.QueueDepthThreshold)
	var totalScore, queueDepthSum, excludedKVQueueDepth, excludedKVScore float64
	var hasEligibleEndpoint bool
	staleCount := 0
	for _, e := range candidates {
		podMetrics := e.GetMetrics()

		if podMetrics == nil || time.Since(podMetrics.UpdateTime) > d.config.MetricsStalenessThreshold {
			staleCount++
			continue
		}

		queueDepth := d.queueDepth(podMetrics, e.GetAttributes())
		qRatio := queueDepth / queueThreshold
		kvRatio := podMetrics.KVCacheUsagePercent / d.config.KVCacheUtilThreshold

		// Roofline Analysis: The pod is saturated if either resource is exhausted.
		score := max(qRatio, kvRatio)
		totalScore += score
		if pending > 0 {
			eligible := d.withinRoutingLimits(queueDepth, podMetrics.KVCacheUsagePercent)
			hasEligibleEndpoint = hasEligibleEndpoint || eligible
			if !eligible && kvRatio > qRatio {
				excludedKVScore += kvRatio
				excludedKVQueueDepth += queueDepth
			} else {
				queueDepthSum += queueDepth
			}
		}
	}

	if pending > 0 && staleCount < len(candidates) {
		if !hasEligibleEndpoint {
			// Filter returns the original candidates when all would be excluded.
			queueDepthSum += excludedKVQueueDepth
			excludedKVScore = 0
		}
		// Sum queue units before dividing so a full queue reaches the dispatch ceiling exactly.
		queueRatio := (queueDepthSum + float64(pending)) / queueThreshold
		totalScore = max(totalScore, excludedKVScore+queueRatio)
	}

	metrics.RecordFlowControlStaleEndpoints(d.typedName.Name, stage, staleCount)
	if staleCount > 0 {
		d.maybeLogStaleEndpoints(staleCount, len(candidates))
	}

	// Under ignore, stale endpoints are out of the average; if every candidate is stale the pool
	// scores 0.0 and dispatch continues, consistent with Filter's fail-open fallback.
	fresh := len(candidates) - staleCount
	if d.config.StalenessPolicy == StalenessIgnore {
		if fresh == 0 {
			return 0.0, 0
		}
		return totalScore / float64(fresh), fresh
	}

	// Saturated: an endpoint whose metrics are missing or stale scores as fully saturated. A
	// fleet-wide metrics collection failure therefore halts dispatch entirely rather than
	// admitting blind; the gauge and the rate-limited log above exist so operators can tell that
	// stall apart from genuine overload (which typically scores above 1.0).
	return (totalScore + float64(staleCount)) / float64(len(candidates)), fresh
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
func queueLimit(threshold int, headroom float64) float64 {
	limit := float64(threshold) * (1.0 + headroom)
	if rounded := math.Round(limit); math.Abs(limit-rounded) <= 1e-14*limit {
		return rounded
	}
	return limit
}

func (d *Detector) withinRoutingLimits(queueDepth, kvUsage float64) bool {
	return queueDepth < queueLimit(d.config.QueueDepthThreshold, d.config.Headroom) &&
		kvUsage < min(1.0, d.config.KVCacheUtilThreshold*(1.0+d.config.Headroom))
}

// Filter blocks traffic to specific pods that are physically saturated or exceeding their safety limits.
//
// It applies a relaxed limit (Threshold * (1 + Headroom)) to allow for scheduling flexibility and burst tolerance.
// The KV cache limit is capped at 1.0.
// The queue depth includes the same scrape-lag compensation as Saturation.
func (d *Detector) Filter(
	_ context.Context,
	_ *fwksched.InferenceRequest,
	endpoints []fwksched.Endpoint,
) []fwksched.Endpoint {
	// Pre-allocate assuming most endpoints will pass the filter to minimize allocations.
	filtered := make([]fwksched.Endpoint, 0, len(endpoints))

	for _, endpoint := range endpoints {
		podMetrics := endpoint.GetMetrics()
		if podMetrics == nil || time.Since(podMetrics.UpdateTime) > d.config.MetricsStalenessThreshold {
			continue
		}

		if d.withinRoutingLimits(d.queueDepth(podMetrics, endpoint), podMetrics.KVCacheUsagePercent) {
			filtered = append(filtered, endpoint)
		}
	}
	if len(filtered) == 0 {
		return endpoints
	}
	return filtered
}

// FailsOpen reports that Filter returns every endpoint when all are over their
// limit or stale, which hides from a caller that no endpoint has room.
func (d *Detector) FailsOpen() bool {
	return true
}
