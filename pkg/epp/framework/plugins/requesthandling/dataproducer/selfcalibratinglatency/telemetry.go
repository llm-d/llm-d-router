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

package selfcalibratinglatency

import (
	"math"
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrloadsnapshot "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/loadsnapshot"
)

type telemetryOrigin uint8

const (
	telemetryOriginMetrics telemetryOrigin = iota
	telemetryOriginLoads
	telemetryOriginPush
	telemetryOriginCount
)

func (o telemetryOrigin) String() string {
	switch o {
	case telemetryOriginPush:
		return "load_snapshot"
	case telemetryOriginLoads:
		return "metrics_loads"
	default:
		return "metrics"
	}
}

// endpointTelemetry is a stack-allocated view of an endpoint's latest scraped
// load and prefill progress scalars read from Endpoint.GetMetrics().
type endpointTelemetry struct {
	valid      bool
	origin     telemetryOrigin
	observedAt time.Time

	waitingReqs  int
	runningReqs  int
	kvCacheUsage float64

	// Same-scrape Slot-1 watermarks preserved even when a fresher Slot-2
	// LoadSnapshot overlays waitingReqs/kvCacheUsage for Produce, so Slot-1
	// wall-clock admissibility checks stay aligned with Slot-1 counters.
	hasMetricsWatermarks bool
	metricsWaitingReqs   int
	metricsKVCacheUsage  float64

	// Exact waiting uncached prompt token backlog (for example SGLang /v1/loads).
	hasExactWaitingTokens    bool
	waitingUncachedTokens    float64
	unreceivedUncachedTokens float64

	// Exact engine busy-time throughput counters (for example SGLang ZMQ LoadStat or /v1/loads).
	hasExactBusyCounters       bool
	busyCountersFromPush       bool
	totalPrefillUncachedTokens float64
	totalPrefillBusyMicros     float64
	busyCounterTime            time.Time

	// Real-time uncached prefill compute counter (for example SGLang /metrics).
	hasComputeCounter  bool
	computeTokensTotal float64
	computeCounterTime time.Time

	// Cumulative prompt and cached token counters (for example vLLM /metrics).
	hasPromptCounters bool
	hasCachedTokens   bool
	promptTokensTotal float64
	cachedTokensTotal float64
	promptCounterTime time.Time

	// Cumulative completed (departure / first-token) prefill requests for R_req and avgUncachedPerReq.
	hasRequestCounter  bool
	requestTotal       float64
	requestCounterTime time.Time

	// Disaggregated prefill bootstrap queue depth for anti-dilution guarding.
	hasBootstrapQueue  bool
	bootstrapQueueReqs int
}

func (t endpointTelemetry) exactBacklogTokens() float64 {
	v := t.waitingUncachedTokens + t.unreceivedUncachedTokens
	if v < 0 {
		return 0
	}
	return v
}

// readEndpointTelemetry extracts a normalized telemetry view without
// allocating on the hot path. When a pushed Slot-2 LoadSnapshot is fresh
// (within both its own StalenessTTL and cfg.maxTelemetryAge), its watermarks,
// waiting uncached token backlog, and exact prefill busy-time counters take
// precedence while Slot-1-only complementary signals (such as disaggregated
// bootstrap queue depth) are still merged when fresh. When the push snapshot
// is absent or stale, telemetry falls back to Slot-1 metrics.
func readEndpointTelemetry(m *fwkdl.Metrics, snap *attrloadsnapshot.LoadSnapshot, now time.Time, cfg resolvedConfig) endpointTelemetry {
	out := readMetricsTelemetry(m, now, cfg)
	if !loadSnapshotFresh(snap, now, cfg.maxTelemetryAge) {
		return out
	}

	out.valid = true
	out.origin = telemetryOriginPush
	out.observedAt = snap.ObservedAt
	if snap.Has(attrloadsnapshot.FieldWaitingReqs) {
		out.waitingReqs = int(clampInt64(snap.WaitingReqs, 0, math.MaxInt32))
	}
	if snap.Has(attrloadsnapshot.FieldRunningReqs) {
		out.runningReqs = int(clampInt64(snap.RunningReqs, 0, math.MaxInt32))
	}
	if snap.Has(attrloadsnapshot.FieldKVCacheUsage) {
		out.kvCacheUsage = clampFloat(snap.KVCacheUsage, 0, 1)
	}

	// Queue backlog gauges belong to the fresher push frame: never mix stale
	// Slot-1 waiting/unreceived token gauges with a newer Slot-2 queue state.
	out.hasExactWaitingTokens = false
	out.waitingUncachedTokens = 0
	out.unreceivedUncachedTokens = 0
	if snap.Has(attrloadsnapshot.FieldWaitingUncachedTokens) {
		out.hasExactWaitingTokens = true
		out.waitingUncachedTokens = float64(max(int64(0), snap.WaitingUncachedTokens))
	}

	// Exact engine prefill busy-time counters from the same push frame.
	// Slot-1 wall-clock counters (if also scraped) remain populated so
	// ingestWallClockLocked keeps their baselines current while
	// !tel.hasExactBusyCounters prevents wall-clock samples from entering
	// tokRateSamples; fallback after a long push run then starts from a clean
	// single-interval window instead of a diluted multi-minute average.
	if snap.Has(attrloadsnapshot.FieldTotalPrefillUncachedTokens | attrloadsnapshot.FieldTotalPrefillBusyMicros) {
		out.hasExactBusyCounters = true
		out.busyCountersFromPush = true
		out.totalPrefillUncachedTokens = float64(max(int64(0), snap.TotalPrefillUncachedTokens))
		out.totalPrefillBusyMicros = float64(max(int64(0), snap.TotalPrefillBusyMicros))
		out.busyCounterTime = snap.ObservedAt
	}

	return out
}

func readMetricsTelemetry(m *fwkdl.Metrics, now time.Time, cfg resolvedConfig) endpointTelemetry {
	if m == nil || !m.Updated() {
		return endpointTelemetry{}
	}
	maxAge := cfg.maxTelemetryAge
	if maxAge > 0 && now.Sub(m.UpdateTime) > maxAge {
		return endpointTelemetry{}
	}

	keys := cfg.keys
	out := endpointTelemetry{
		valid:                true,
		origin:               telemetryOriginMetrics,
		observedAt:           m.UpdateTime,
		waitingReqs:          m.WaitingQueueSize,
		runningReqs:          m.RunningRequestsSize,
		kvCacheUsage:         m.KVCacheUsagePercent,
		hasMetricsWatermarks: true,
		metricsWaitingReqs:   m.WaitingQueueSize,
		metricsKVCacheUsage:  m.KVCacheUsagePercent,
	}

	// Exact waiting uncached prompt tokens (for example SGLang /v1/loads).
	if s, ok := m.CustomScalarSample(keys.WaitingUncachedTokens); ok && freshAt(s, now, maxAge) {
		out.hasExactWaitingTokens = true
		out.waitingUncachedTokens = max(0.0, s.Value)
		out.origin = telemetryOriginLoads
	}
	if s, ok := m.CustomScalarSample(keys.UnreceivedUncachedTokens); ok && freshAt(s, now, maxAge) {
		out.hasExactWaitingTokens = true
		out.unreceivedUncachedTokens = max(0.0, s.Value)
		out.origin = telemetryOriginLoads
	}

	// Exact engine busy-time throughput counters (require same scrape batch).
	tokS, hasTok := m.CustomScalarSample(keys.UncachedTokensTotal)
	busyS, hasBusy := m.CustomScalarSample(keys.BusyMicrosTotal)
	if hasTok && hasBusy && freshAt(tokS, now, maxAge) && freshAt(busyS, now, maxAge) && tokS.ScrapeTime.Equal(busyS.ScrapeTime) {
		out.hasExactBusyCounters = true
		out.totalPrefillUncachedTokens = tokS.Value
		out.totalPrefillBusyMicros = busyS.Value
		out.busyCounterTime = tokS.ScrapeTime
		out.origin = telemetryOriginLoads
	}

	// Real-time uncached prefill compute counter (for example SGLang /metrics).
	if s, ok := m.CustomScalarSample(keys.RealtimeComputeTokensTotal); ok && freshAt(s, now, maxAge) {
		out.hasComputeCounter = true
		out.computeTokensTotal = s.Value
		out.computeCounterTime = s.ScrapeTime
	}

	// Prompt and cached token counters (require matching scrape time for cached).
	if ps, ok := m.CustomScalarSample(keys.PromptTokensTotal); ok && freshAt(ps, now, maxAge) {
		out.hasPromptCounters = true
		out.promptTokensTotal = ps.Value
		out.promptCounterTime = ps.ScrapeTime
		if cs, okC := m.CustomScalarSample(keys.CachedPromptTokensTotal); okC && freshAt(cs, now, maxAge) && cs.ScrapeTime.Equal(ps.ScrapeTime) {
			out.hasCachedTokens = true
			out.cachedTokensTotal = cs.Value
		}
	}

	// Request counter for R_req and avgUncachedPerReq calibration.
	if rs, ok := m.CustomScalarSample(keys.CompletedRequestsTotal); ok && freshAt(rs, now, maxAge) {
		out.hasRequestCounter = true
		out.requestTotal = rs.Value
		out.requestCounterTime = rs.ScrapeTime
	}

	if bs, ok := m.CustomScalarSample(keys.BootstrapQueueRequests); ok && freshAt(bs, now, maxAge) {
		out.hasBootstrapQueue = true
		out.bootstrapQueueReqs = int(clampFloat(bs.Value, 0, math.MaxInt32))
	}

	return out
}

func freshAt(s fwkdl.ScalarSample, now time.Time, maxAge time.Duration) bool {
	if s.ScrapeTime.IsZero() || math.IsNaN(s.Value) || math.IsInf(s.Value, 0) {
		return false
	}
	if maxAge <= 0 {
		return true
	}
	return now.Sub(s.ScrapeTime) <= maxAge
}

func loadSnapshotFresh(snap *attrloadsnapshot.LoadSnapshot, now time.Time, maxAge time.Duration) bool {
	if !snap.FreshAt(now) {
		return false
	}
	return maxAge <= 0 || snap.FreshWithin(now, maxAge)
}

func peekLoadSnapshotFromAttrs(attrs fwkdl.AttributeMap, key fwkplugin.DataKey) (*attrloadsnapshot.LoadSnapshot, bool) {
	if attrs == nil {
		return nil, false
	}
	type peeker interface {
		Peek(fwkplugin.DataKey) (fwkdl.Cloneable, bool)
	}
	var raw fwkdl.Cloneable
	var ok bool
	if pk, hasPeek := attrs.(peeker); hasPeek {
		raw, ok = pk.Peek(key)
	} else {
		raw, ok = attrs.Get(key)
	}
	if !ok || raw == nil {
		return nil, false
	}
	snap, ok := raw.(*attrloadsnapshot.LoadSnapshot)
	return snap, ok && snap != nil
}

func clampInt64(v, lo, hi int64) int64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}
