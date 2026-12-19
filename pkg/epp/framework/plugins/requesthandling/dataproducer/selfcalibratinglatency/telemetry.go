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
)

type telemetryOrigin uint8

const (
	telemetryOriginMetrics telemetryOrigin = iota
	telemetryOriginLoads
	telemetryOriginCount
)

func (o telemetryOrigin) String() string {
	if o == telemetryOriginLoads {
		return "metrics_loads"
	}
	return "metrics"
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

	// Exact waiting uncached prompt token backlog (for example SGLang /v1/loads).
	hasExactWaitingTokens    bool
	waitingUncachedTokens    float64
	unreceivedUncachedTokens float64

	// Exact engine busy-time throughput counters (for example SGLang /v1/loads).
	hasExactBusyCounters       bool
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

// readEndpointTelemetry extracts a normalized telemetry view from m without
// allocating on the hot path.
func readEndpointTelemetry(m *fwkdl.Metrics, now time.Time, cfg resolvedConfig) endpointTelemetry {
	if m == nil || !m.Updated() {
		return endpointTelemetry{}
	}
	maxAge := cfg.maxTelemetryAge
	if maxAge > 0 && now.Sub(m.UpdateTime) > maxAge {
		return endpointTelemetry{}
	}

	keys := cfg.keys
	out := endpointTelemetry{
		valid:        true,
		origin:       telemetryOriginMetrics,
		observedAt:   m.UpdateTime,
		waitingReqs:  m.WaitingQueueSize,
		runningReqs:  m.RunningRequestsSize,
		kvCacheUsage: m.KVCacheUsagePercent,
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
		out.bootstrapQueueReqs = int(bs.Value)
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
