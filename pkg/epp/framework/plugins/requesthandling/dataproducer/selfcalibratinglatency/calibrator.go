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
	"slices"
	"sync"
	"sync/atomic"
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

const (
	minCounterDeltaSeconds = 0.05
	// minBusyMicrosDelta requires at least 1 ms of accumulated engine busy time
	// before computing an instantaneous busy-time rate, filtering microsecond jitter.
	minBusyMicrosDelta = 1000.0

	minAvgUncachedPerReq = 64.0
	maxAvgUncachedPerReq = 131072.0
	avgTokPerReqEMAAlpha = 0.20
	throughputQuantile   = 0.85

	// Asymmetric C_max stabilization: upward throughput discoveries track
	// immediately, while downward shifts are damped on each newly admitted
	// throughput sample so transient dips cannot collapse C_max while sustained
	// workload shifts (for example long-context O(L^2) attention) still converge.
	cMaxDownwardDampAlpha = 0.20
)

// calibratedSnapshot is an immutable, lock-free snapshot of an endpoint's
// calibrated prefill compute and request-rate parameters, published via
// atomic.Pointer.
type calibratedSnapshot struct {
	// cMaxTokPerSec is the calibrated peak prefill compute rate (uncached tokens/sec).
	cMaxTokPerSec float64
	// calibrated reports whether this endpoint has enough own C_max samples
	// rather than inheriting the fleet-wide P85.
	calibrated bool
	// sampleCount is the number of accepted throughput samples in the ring buffer.
	sampleCount int

	// rReqPerSec is the calibrated prefill request service rate (requests/sec),
	// or 0 when no request-rate samples or prior are available.
	rReqPerSec     float64
	reqRateSamples int

	// avgUncachedPerReq is the online EMA of uncached prompt tokens per request.
	avgUncachedPerReq float64
	// lastOrigin names the telemetry origin last observed ("load_snapshot", "metrics_loads", "metrics").
	lastOrigin string
}

// fleetCalibration is an immutable fleet-wide fallback snapshot published via
// atomic.Pointer so cold or newly added endpoints inherit fleet P85 immediately.
type fleetCalibration struct {
	p85ThroughputTokPerSec float64
	p85RequestRatePerSec   float64
	medianFixedOverheadMs  float64
	linearOverhead         linearOverheadModel
	calibratedRatio        float64
}

type sampleRing struct {
	buf   []float64
	head  int
	count int
}

func newSampleRing(capacity int) sampleRing {
	return sampleRing{buf: make([]float64, capacity)}
}

func (r *sampleRing) push(v float64) {
	r.buf[r.head] = v
	r.head = (r.head + 1) % len(r.buf)
	if r.count < len(r.buf) {
		r.count++
	}
}

func (r *sampleRing) percentile(q float64, scratch []float64) (float64, []float64) {
	if r.count == 0 {
		return 0, scratch
	}
	scratch = append(scratch[:0], r.buf[:r.count]...)
	return percentile(scratch, q), scratch
}

// endpointCalibrator tracks counter deltas and sliding-window throughput and
// request-rate samples for one endpoint. Background ticks mutate it under mu;
// the request hot path reads only the immutable endpoint reference and atomic
// fields (published, tPrepMsBits).
type endpointCalibrator struct {
	endpoint fwkdl.Endpoint // immutable after construction

	// mu guards counter baselines, damping state, and sample ring buffers.
	// Only touched by the periodic calibration loop.
	mu sync.Mutex

	hasPrevBusy       bool
	prevUncachedTotal float64
	prevBusyMicros    float64
	prevBusyTime      time.Time

	hasPrevCompute   bool
	prevComputeTotal float64
	prevComputeTime  time.Time

	hasPrevPrompt   bool
	hasPrevCached   bool
	prevPromptTotal float64
	prevCachedTotal float64
	prevPromptTime  time.Time

	hasPrevReqs   bool
	prevReqsTotal float64
	prevReqsTime  time.Time

	// Bounded ring buffers for C_max (tok/s) and R_req (req/s) P85 estimation.
	tokRateSamples sampleRing
	reqRateSamples sampleRing

	// Asymmetric stabilization state for own C_max (updated only when a new
	// throughput sample enters tokRateSamples, independent of tick cadence).
	hasStabilizedOwnCMax bool
	stabilizedOwnCMax    float64

	avgUncachedPerReq float64
	lastOrigin        telemetryOrigin

	// Hot-path lock-free state. tPrepMsBits holds NaN until the first streaming
	// observation arrives so first-sample initialization and subsequent EMA
	// updates share one atomic CAS loop without race windows.
	published     atomic.Pointer[calibratedSnapshot]
	tPrepMsBits   atomic.Uint64
	tPrepObsCount atomic.Int64
}

func newEndpointCalibrator(ep fwkdl.Endpoint, cfg resolvedConfig) *endpointCalibrator {
	ec := &endpointCalibrator{
		endpoint:          ep,
		tokRateSamples:    newSampleRing(cfg.calibrationWindowSize),
		reqRateSamples:    newSampleRing(cfg.calibrationWindowSize),
		avgUncachedPerReq: defaultAvgUncachedTokensPerReq,
	}
	ec.tPrepMsBits.Store(math.Float64bits(math.NaN()))
	return ec
}

func (ec *endpointCalibrator) tryLoadTPrepMs() (float64, bool) {
	v := math.Float64frombits(ec.tPrepMsBits.Load())
	if math.IsNaN(v) {
		return 0, false
	}
	return v, true
}

func (ec *endpointCalibrator) loadTPrepMs(defaultMs float64) float64 {
	if v, ok := ec.tryLoadTPrepMs(); ok {
		return v
	}
	return defaultMs
}

// observeTPrepResidual updates the per-endpoint fixed overhead T_prep using a
// single wait-free atomic CAS loop covering both first-sample initialization
// (from the NaN sentinel) and subsequent EMA updates.
func (ec *endpointCalibrator) observeTPrepResidual(residualMs float64, cfg resolvedConfig) {
	if math.IsNaN(residualMs) || math.IsInf(residualMs, 0) {
		return
	}
	clamped := clampFloat(residualMs, cfg.minFixedOverheadMs, cfg.maxFixedOverheadMs)
	ec.tPrepObsCount.Add(1)

	alpha := cfg.fixedOverheadEMAAlpha
	for {
		oldBits := ec.tPrepMsBits.Load()
		oldVal := math.Float64frombits(oldBits)
		var nextVal float64
		if math.IsNaN(oldVal) {
			nextVal = clamped
		} else {
			nextVal = clampFloat(alpha*clamped+(1-alpha)*oldVal, cfg.minFixedOverheadMs, cfg.maxFixedOverheadMs)
		}
		if ec.tPrepMsBits.CompareAndSwap(oldBits, math.Float64bits(nextVal)) {
			return
		}
	}
}

type ingestOutcome struct {
	ownTokCMax    float64
	tokCalibrated bool
	ownReqP85     float64
	reqCalibrated bool
}

type counterWindow struct {
	uncachedTokens float64
	busySec        float64
	start          time.Time
	end            time.Time
	newTokSample   bool
}

// ingestTelemetry advances counter baselines for one calibration tick and
// updates the stabilized C_max, R_req ring buffer, and avgUncachedPerReq EMA.
func (ec *endpointCalibrator) ingestTelemetry(tel endpointTelemetry, cfg resolvedConfig, scratch []float64) (ingestOutcome, []float64) {
	ec.mu.Lock()
	defer ec.mu.Unlock()

	if !tel.valid {
		return ec.currentOutcomeLocked(cfg, false, scratch)
	}
	ec.lastOrigin = tel.origin

	busyWin := ec.ingestBusyTimeLocked(tel, cfg)
	wallWin := ec.ingestWallClockLocked(tel, cfg)

	activeWin := wallWin
	if tel.hasExactBusyCounters && !tel.busyCountersFromPush {
		activeWin = busyWin
	}
	ec.ingestRequestCounterLocked(tel, cfg, activeWin)

	return ec.currentOutcomeLocked(cfg, busyWin.newTokSample || wallWin.newTokSample, scratch)
}

// ingestBusyTimeLocked updates exact engine busy-time throughput (Path A).
func (ec *endpointCalibrator) ingestBusyTimeLocked(tel endpointTelemetry, cfg resolvedConfig) counterWindow {
	if !tel.hasExactBusyCounters {
		return counterWindow{}
	}
	if !ec.hasPrevBusy {
		ec.hasPrevBusy = true
		ec.prevUncachedTotal = tel.totalPrefillUncachedTokens
		ec.prevBusyMicros = tel.totalPrefillBusyMicros
		ec.prevBusyTime = tel.busyCounterTime
		return counterWindow{}
	}
	if !tel.busyCounterTime.After(ec.prevBusyTime) {
		return counterWindow{}
	}

	dTok := tel.totalPrefillUncachedTokens - ec.prevUncachedTotal
	dBusyUs := tel.totalPrefillBusyMicros - ec.prevBusyMicros
	if dTok < 0 || dBusyUs < 0 {
		// Counter reset after engine restart; re-anchor cleanly.
		ec.prevUncachedTotal = tel.totalPrefillUncachedTokens
		ec.prevBusyMicros = tel.totalPrefillBusyMicros
		ec.prevBusyTime = tel.busyCounterTime
		return counterWindow{}
	}
	if dBusyUs < minBusyMicrosDelta {
		// Retain baseline so sub-millisecond intervals accumulate across ticks.
		return counterWindow{}
	}

	// Record busySec and window bounds even when dTok == 0 (100% cache-hit
	// short-request bursts) so R_req measures active request service rate over
	// the exact same interval.
	win := counterWindow{
		busySec: dBusyUs * 1e-6,
		start:   ec.prevBusyTime,
		end:     tel.busyCounterTime,
	}
	if dTok > 0 {
		win.uncachedTokens = dTok
		instRate := dTok / win.busySec
		if instRate >= cfg.minThroughputTokPerSec && !math.IsInf(instRate, 0) && !math.IsNaN(instRate) {
			ec.tokRateSamples.push(instRate)
			win.newTokSample = true
		}
	}
	ec.prevUncachedTotal = tel.totalPrefillUncachedTokens
	ec.prevBusyMicros = tel.totalPrefillBusyMicros
	ec.prevBusyTime = tel.busyCounterTime
	return win
}

// ingestWallClockLocked updates wall-clock throughput from /metrics counters
// (Path B), gated by saturation and anti-dilution guards.
func (ec *endpointCalibrator) ingestWallClockLocked(tel endpointTelemetry, cfg resolvedConfig) counterWindow {
	var win counterWindow
	var wallDt float64

	if tel.hasComputeCounter {
		if !ec.hasPrevCompute {
			ec.hasPrevCompute = true
			ec.prevComputeTotal = tel.computeTokensTotal
			ec.prevComputeTime = tel.computeCounterTime
		} else if tel.computeCounterTime.After(ec.prevComputeTime) {
			dTok := tel.computeTokensTotal - ec.prevComputeTotal
			dt := tel.computeCounterTime.Sub(ec.prevComputeTime).Seconds()
			if dTok < 0 {
				ec.prevComputeTotal = tel.computeTokensTotal
				ec.prevComputeTime = tel.computeCounterTime
			} else if dt >= minCounterDeltaSeconds {
				win.uncachedTokens = dTok
				win.start = ec.prevComputeTime
				win.end = tel.computeCounterTime
				wallDt = dt
				ec.prevComputeTotal = tel.computeTokensTotal
				ec.prevComputeTime = tel.computeCounterTime
			}
		}
	}

	if tel.hasPromptCounters {
		switch {
		case ec.hasPrevCached && !tel.hasCachedTokens:
			// Transient scrape omission of CachedPromptTokensTotal; skip tick
			// without overwriting prevCachedTotal with 0.
		case !ec.hasPrevPrompt:
			ec.hasPrevPrompt = true
			ec.hasPrevCached = tel.hasCachedTokens
			ec.prevPromptTotal = tel.promptTokensTotal
			ec.prevCachedTotal = tel.cachedTokensTotal
			ec.prevPromptTime = tel.promptCounterTime
		case !ec.hasPrevCached && tel.hasCachedTokens:
			// Engine began emitting CachedPromptTokensTotal; re-anchor cleanly.
			ec.hasPrevCached = true
			ec.prevPromptTotal = tel.promptTokensTotal
			ec.prevCachedTotal = tel.cachedTokensTotal
			ec.prevPromptTime = tel.promptCounterTime
		case tel.promptCounterTime.After(ec.prevPromptTime):
			dPrompt := tel.promptTokensTotal - ec.prevPromptTotal
			var dCached float64
			if ec.hasPrevCached {
				dCached = tel.cachedTokensTotal - ec.prevCachedTotal
			}
			dt := tel.promptCounterTime.Sub(ec.prevPromptTime).Seconds()
			if dPrompt < 0 || dCached < 0 {
				ec.prevPromptTotal = tel.promptTokensTotal
				ec.prevCachedTotal = tel.cachedTokensTotal
				ec.prevPromptTime = tel.promptCounterTime
			} else if dt >= minCounterDeltaSeconds {
				if dPrompt > 0 && wallDt == 0 {
					win.uncachedTokens = max(0.0, dPrompt-dCached)
					win.start = ec.prevPromptTime
					win.end = tel.promptCounterTime
					wallDt = dt
				}
				ec.prevPromptTotal = tel.promptTokensTotal
				ec.prevCachedTotal = tel.cachedTokensTotal
				ec.prevPromptTime = tel.promptCounterTime
			}
		}
	}

	if !tel.hasExactBusyCounters && win.uncachedTokens > 0 && wallDt >= minCounterDeltaSeconds && isWallClockSampleAdmissible(tel, cfg) {
		instRate := win.uncachedTokens / wallDt
		if instRate >= cfg.minThroughputTokPerSec && !math.IsInf(instRate, 0) && !math.IsNaN(instRate) {
			ec.tokRateSamples.push(instRate)
			win.newTokSample = true
		}
	}
	return win
}

// ingestRequestCounterLocked updates online R_req (requests/sec) and
// avgUncachedPerReq. When exact busy counters come from the same Slot-1 scrape
// as the request counter, R_req stays aligned with Path A's exact [start, end]
// interval. When exact busy counters come from a separate Slot-2 ZMQ push
// stream (whose ObservedAt never equals Slot-1 ScrapeTime), R_req calibrates
// independently on the saturated wall-clock path below.
func (ec *endpointCalibrator) ingestRequestCounterLocked(tel endpointTelemetry, cfg resolvedConfig, win counterWindow) {
	if !tel.hasRequestCounter {
		return
	}
	if !ec.hasPrevReqs {
		ec.hasPrevReqs = true
		ec.prevReqsTotal = tel.requestTotal
		ec.prevReqsTime = tel.requestCounterTime
		return
	}
	if !tel.requestCounterTime.After(ec.prevReqsTime) {
		return
	}

	dReqs := tel.requestTotal - ec.prevReqsTotal
	if dReqs < 0 {
		ec.prevReqsTotal = tel.requestTotal
		ec.prevReqsTime = tel.requestCounterTime
		return
	}

	if tel.hasExactBusyCounters && !tel.busyCountersFromPush {
		if win.busySec <= 0 {
			return
		}
		if ec.prevReqsTime.Equal(win.start) && tel.requestCounterTime.Equal(win.end) {
			if dReqs > 0 {
				if win.uncachedTokens > 0 {
					perReq := clampFloat(win.uncachedTokens/dReqs, minAvgUncachedPerReq, maxAvgUncachedPerReq)
					ec.avgUncachedPerReq = avgTokPerReqEMAAlpha*perReq + (1-avgTokPerReqEMAAlpha)*ec.avgUncachedPerReq
				}
				reqRate := dReqs / win.busySec
				if reqRate >= cfg.minRequestRatePerSec && !math.IsInf(reqRate, 0) && !math.IsNaN(reqRate) {
					ec.reqRateSamples.push(reqRate)
				}
			}
			ec.prevReqsTotal = tel.requestTotal
			ec.prevReqsTime = tel.requestCounterTime
		} else if !tel.requestCounterTime.Before(win.end) {
			// Windows drifted (for example independent reset or partial scrape);
			// re-anchor cleanly without emitting a mismatched ratio.
			ec.prevReqsTotal = tel.requestTotal
			ec.prevReqsTime = tel.requestCounterTime
		}
		return
	}

	dt := tel.requestCounterTime.Sub(ec.prevReqsTime).Seconds()
	if dt < minCounterDeltaSeconds {
		return
	}
	if dReqs > 0 {
		if win.uncachedTokens > 0 && ec.prevReqsTime.Equal(win.start) && tel.requestCounterTime.Equal(win.end) {
			perReq := clampFloat(win.uncachedTokens/dReqs, minAvgUncachedPerReq, maxAvgUncachedPerReq)
			ec.avgUncachedPerReq = avgTokPerReqEMAAlpha*perReq + (1-avgTokPerReqEMAAlpha)*ec.avgUncachedPerReq
		}
		if isWallClockSampleAdmissible(tel, cfg) {
			reqRate := dReqs / dt
			if reqRate >= cfg.minRequestRatePerSec && !math.IsInf(reqRate, 0) && !math.IsNaN(reqRate) {
				ec.reqRateSamples.push(reqRate)
			}
		}
	}
	ec.prevReqsTotal = tel.requestTotal
	ec.prevReqsTime = tel.requestCounterTime
}

func (ec *endpointCalibrator) currentOutcomeLocked(cfg resolvedConfig, newTokSample bool, scratch []float64) (ingestOutcome, []float64) {
	var out ingestOutcome
	if ec.tokRateSamples.count >= cfg.minSamplesForCalibration {
		if !ec.hasStabilizedOwnCMax || newTokSample {
			var rawP85 float64
			rawP85, scratch = ec.tokRateSamples.percentile(throughputQuantile, scratch)
			rawP85 = max(cfg.minThroughputTokPerSec, rawP85)
			if !ec.hasStabilizedOwnCMax || rawP85 >= ec.stabilizedOwnCMax {
				ec.stabilizedOwnCMax = rawP85
				ec.hasStabilizedOwnCMax = true
			} else {
				damped := cMaxDownwardDampAlpha*rawP85 + (1-cMaxDownwardDampAlpha)*ec.stabilizedOwnCMax
				ec.stabilizedOwnCMax = max(cfg.minThroughputTokPerSec, damped)
			}
		}
		out.ownTokCMax = ec.stabilizedOwnCMax
		out.tokCalibrated = true
	}
	if ec.reqRateSamples.count >= cfg.minSamplesForCalibration {
		out.ownReqP85, scratch = ec.reqRateSamples.percentile(throughputQuantile, scratch)
		out.reqCalibrated = true
	}
	return out, scratch
}

// isWallClockSampleAdmissible protects wall-clock C_max and R_req estimation
// against dilution during non-queued/idle intervals, KV-cache eviction
// starvation, or disaggregated bootstrap-handshake stalls.
// On mixed-serving /metrics endpoints (such as vLLM), runningReqs includes
// decode-only requests even when prefill compute is mostly idle, so wall-clock
// calibration requires an active waiting queue (waitingReqs >= 1).
func isWallClockSampleAdmissible(tel endpointTelemetry, cfg resolvedConfig) bool {
	waitingReqs := tel.waitingReqs
	kvCacheUsage := tel.kvCacheUsage
	if tel.hasMetricsWatermarks {
		waitingReqs = tel.metricsWaitingReqs
		kvCacheUsage = tel.metricsKVCacheUsage
	}
	if waitingReqs < 1 {
		return false
	}
	if kvCacheUsage >= cfg.kvCacheStarvationThreshold {
		return false
	}
	if cfg.bootstrapSaturatedThreshold > 0 && tel.hasBootstrapQueue && tel.bootstrapQueueReqs >= cfg.bootstrapSaturatedThreshold {
		return false
	}
	return true
}

func (ec *endpointCalibrator) publish(cMax float64, tokCalibrated bool, rReq float64, cfg resolvedConfig) {
	ec.mu.Lock()
	snap := &calibratedSnapshot{
		cMaxTokPerSec:     max(cfg.minThroughputTokPerSec, cMax),
		calibrated:        tokCalibrated,
		sampleCount:       ec.tokRateSamples.count,
		rReqPerSec:        rReq,
		reqRateSamples:    ec.reqRateSamples.count,
		avgUncachedPerReq: ec.avgUncachedPerReq,
		lastOrigin:        ec.lastOrigin.String(),
	}
	ec.mu.Unlock()
	ec.published.Store(snap)
}

// percentile sorts vals in place and returns the q-th quantile (q in [0, 1])
// using linear interpolation.
func percentile(vals []float64, q float64) float64 {
	if len(vals) == 0 {
		return 0
	}
	slices.Sort(vals)
	if len(vals) == 1 {
		return vals[0]
	}
	idx := q * float64(len(vals)-1)
	lo := int(math.Floor(idx))
	hi := int(math.Ceil(idx))
	if lo == hi {
		return vals[lo]
	}
	frac := idx - float64(lo)
	return vals[lo]*(1-frac) + vals[hi]*frac
}
