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
	"cmp"
	"math"
	"slices"
)

const (
	// maxOverheadSamples bounds the fleet-wide raw unqueued TTFT sample ring
	// used to separate fixed overhead from linear per-token overhead.
	maxOverheadSamples = 256
	// minOverheadFitSamples requires enough unqueued samples before enabling
	// Theil-Sen slope decomposition; below this threshold the producer uses
	// per-endpoint T_prep EMA for fast single-sample warmup.
	minOverheadFitSamples = 8
	// maxOverheadFitPoints caps the sorted strided subset used for pairwise
	// slope calculation (at most 64*63/2 = 2016 pairs per background refit).
	maxOverheadFitPoints = 64
	// minOverheadTokenSpan requires pairs to span at least 4K tokens so small
	// timer jitter does not amplify into noisy per-token slopes.
	minOverheadTokenSpan = 4096.0
	// minOverheadSlopePairs requires at least 6 wide-span pairs before
	// accepting a slope estimate.
	minOverheadSlopePairs = 6
	// maxPerTokenOverheadMs caps the fitted slope at 100 us/token (10s / 100K)
	// to bound extreme outliers while covering KV read and P->D transfer costs.
	maxPerTokenOverheadMs = 0.10

	// Residual admissibility bounds (milliseconds) applied after subtracting
	// uncached / C_max. Retaining moderately negative residuals (down to
	// -500 ms) avoids upward truncation bias on noisy samples while rejecting
	// severe mismatch caused by stale throughput baselines.
	minOverheadResidualMs = -500.0
	maxOverheadResidualMs = 15000.0

	// Capped MAE error ceiling (ms) for model comparison: caps severe stall
	// outliers at 2000ms equally for constant and linear models while keeping
	// minority long-context tails (even 5-10% of traffic) fully visible.
	overheadErrorCapMs = 2000.0

	// Activation/retention hysteresis thresholds preventing boundary chatter.
	overheadActivateRatio     = 0.90
	overheadActivateMinGainMs = 5.0
	overheadRetainRatio       = 0.95
	overheadRetainMinGainMs   = 2.0
	overheadAxisSwitchRatio   = 0.95

	// Steady-state refit gating and smoothing: after initial calibration, wait
	// for at least 8 new samples (unless C_max shifted by >= 2%) and damp
	// same-axis updates with alpha=0.25 to prevent tick-to-tick sawtooth.
	overheadRefitMinNewSamples = 8
	overheadRefitCMaxRelDelta  = 0.02
	overheadDampingAlpha       = 0.25
)

// overheadSlopeAxis identifies which token count drives the fitted linear
// non-compute overhead slope.
type overheadSlopeAxis uint8

const (
	_ overheadSlopeAxis = iota
	// overheadAxisPrompt applies the slope to total prompt tokens (uncached +
	// cached), typical when C_max comes from exact prefill busy-time counters
	// that exclude tokenization, prompt read, or disaggregated KV transfer.
	overheadAxisPrompt
	// overheadAxisCached applies the slope to cached prefix tokens only,
	// typical when wall-clock C_max already absorbs per-uncached-token read
	// time while leaving cached-prefix read time unmodeled.
	overheadAxisCached
)

func (a overheadSlopeAxis) String() string {
	switch a {
	case overheadAxisPrompt:
		return "prompt"
	case overheadAxisCached:
		return "cached"
	default:
		return "none"
	}
}

type overheadSample struct {
	promptTokens   float64
	uncachedTokens float64
	cachedTokens   float64
	observedTTFTMs float64
}

type overheadSampleRing struct {
	buf   []overheadSample
	head  int
	count int
}

func newOverheadSampleRing() overheadSampleRing {
	return overheadSampleRing{buf: make([]overheadSample, maxOverheadSamples)}
}

func (r *overheadSampleRing) push(s overheadSample) {
	if len(r.buf) == 0 {
		return
	}
	r.buf[r.head] = s
	r.head = (r.head + 1) % len(r.buf)
	if r.count < len(r.buf) {
		r.count++
	}
}

func (r *overheadSampleRing) snapshot() []overheadSample {
	if r.count == 0 {
		return nil
	}
	out := make([]overheadSample, r.count)
	copy(out, r.buf[:r.count])
	return out
}

// linearOverheadModel is an immutable fleet-wide decomposition of non-compute
// unqueued TTFT overhead into a fixed base term plus a non-negative per-token
// slope along either promptTokens or cachedTokens.
type linearOverheadModel struct {
	active     bool
	axis       overheadSlopeAxis
	baseMs     float64
	perTokenMs float64
}

func (m linearOverheadModel) lengthTermMs(promptTokens, cachedTokens int) float64 {
	if !m.active || m.perTokenMs <= 0 {
		return 0
	}
	switch m.axis {
	case overheadAxisPrompt:
		if promptTokens > 0 {
			return m.perTokenMs * float64(promptTokens)
		}
	case overheadAxisCached:
		if cachedTokens > 0 {
			return m.perTokenMs * float64(cachedTokens)
		}
	}
	return 0
}

type residualPoint struct {
	tokens     float64
	residualMs float64
}

type axisFit struct {
	baseMs     float64
	perTokenMs float64
	cappedErr  float64
	hasSlope   bool
}

// fitLinearOverhead decomposes unqueued TTFT residuals (observedTTFTMs -
// uncachedTokens/cMaxTokPerSec*1000) into baseMs + perTokenMs * tokens using
// an outlier-resistant Theil-Sen pairwise median slope estimator. It evaluates
// both the prompt-token axis and the cached-token axis with outlier-capped MAE
// and hysteresis against prev so neither minority long-context tails nor boundary
// noise causes false activation or tick-to-tick chatter.
func fitLinearOverhead(samples []overheadSample, cMaxTokPerSec, minBaseMs, maxBaseMs float64, prev linearOverheadModel) linearOverheadModel {
	if cMaxTokPerSec <= 0 || math.IsNaN(cMaxTokPerSec) || math.IsInf(cMaxTokPerSec, 0) || len(samples) < minOverheadFitSamples {
		return linearOverheadModel{}
	}

	promptPts := make([]residualPoint, 0, len(samples))
	cachedPts := make([]residualPoint, 0, len(samples))
	residuals := make([]float64, 0, len(samples))

	for _, s := range samples {
		if s.promptTokens <= 0 || s.uncachedTokens < 0 || s.cachedTokens < 0 || s.observedTTFTMs <= 0 {
			continue
		}
		if math.IsNaN(s.observedTTFTMs) || math.IsInf(s.observedTTFTMs, 0) {
			continue
		}
		res := s.observedTTFTMs - (s.uncachedTokens/cMaxTokPerSec)*1000.0
		if res < minOverheadResidualMs || res > maxOverheadResidualMs {
			continue
		}
		promptPts = append(promptPts, residualPoint{tokens: s.promptTokens, residualMs: res})
		cachedPts = append(cachedPts, residualPoint{tokens: s.cachedTokens, residualMs: res})
		residuals = append(residuals, res)
	}
	if len(residuals) < minOverheadFitSamples {
		return linearOverheadModel{}
	}

	base0 := clampFloat(percentile(residuals, 0.50), minBaseMs, maxBaseMs)
	constErr := cappedMAE(promptPts, base0, 0)

	promptFit := fitTheilSen1D(promptPts, minBaseMs, maxBaseMs)
	cachedFit := fitTheilSen1D(cachedPts, minBaseMs, maxBaseMs)

	// Share retention hysteresis across both candidate axes once the linear
	// model is already active so a borderline drift on the previous axis
	// transitions to the still-valid alternate axis instead of abruptly
	// collapsing back to constant T_prep.
	promptValid := isImprovedSlopeFit(promptFit, constErr, prev.active)
	cachedValid := isImprovedSlopeFit(cachedFit, constErr, prev.active)

	switch {
	case promptValid && cachedValid:
		// Apply axis-switch hysteresis when already active so nearly tied axes
		// (for example very high prefix-cache hit rates) do not oscillate.
		if prev.active && prev.axis == overheadAxisCached && promptFit.cappedErr >= cachedFit.cappedErr*overheadAxisSwitchRatio {
			return linearOverheadModel{
				active:     true,
				axis:       overheadAxisCached,
				baseMs:     cachedFit.baseMs,
				perTokenMs: cachedFit.perTokenMs,
			}
		}
		if prev.active && prev.axis == overheadAxisPrompt && cachedFit.cappedErr >= promptFit.cappedErr*overheadAxisSwitchRatio {
			return linearOverheadModel{
				active:     true,
				axis:       overheadAxisPrompt,
				baseMs:     promptFit.baseMs,
				perTokenMs: promptFit.perTokenMs,
			}
		}
		if promptFit.cappedErr <= cachedFit.cappedErr {
			return linearOverheadModel{
				active:     true,
				axis:       overheadAxisPrompt,
				baseMs:     promptFit.baseMs,
				perTokenMs: promptFit.perTokenMs,
			}
		}
		return linearOverheadModel{
			active:     true,
			axis:       overheadAxisCached,
			baseMs:     cachedFit.baseMs,
			perTokenMs: cachedFit.perTokenMs,
		}
	case promptValid:
		return linearOverheadModel{
			active:     true,
			axis:       overheadAxisPrompt,
			baseMs:     promptFit.baseMs,
			perTokenMs: promptFit.perTokenMs,
		}
	case cachedValid:
		return linearOverheadModel{
			active:     true,
			axis:       overheadAxisCached,
			baseMs:     cachedFit.baseMs,
			perTokenMs: cachedFit.perTokenMs,
		}
	default:
		return linearOverheadModel{}
	}
}

func isImprovedSlopeFit(fit axisFit, constErr float64, wasActive bool) bool {
	if !fit.hasSlope || fit.perTokenMs <= 0 || constErr <= 0 {
		return false
	}
	ratio := overheadActivateRatio
	minGain := overheadActivateMinGainMs
	if wasActive {
		ratio = overheadRetainRatio
		minGain = overheadRetainMinGainMs
	}
	return fit.cappedErr < constErr*ratio && (constErr-fit.cappedErr) >= minGain
}

func fitTheilSen1D(pts []residualPoint, minBaseMs, maxBaseMs float64) axisFit {
	if len(pts) < minOverheadFitSamples {
		return axisFit{}
	}
	slices.SortFunc(pts, func(a, b residualPoint) int {
		if c := cmp.Compare(a.tokens, b.tokens); c != 0 {
			return c
		}
		return cmp.Compare(a.residualMs, b.residualMs)
	})

	fitPts := pts
	if len(pts) > maxOverheadFitPoints {
		fitPts = make([]residualPoint, maxOverheadFitPoints)
		last := len(pts) - 1
		for i := range maxOverheadFitPoints {
			idx := (i * last) / (maxOverheadFitPoints - 1)
			fitPts[i] = pts[idx]
		}
	}

	slopes := make([]float64, 0, len(fitPts)*(len(fitPts)-1)/2)
	for i := range fitPts {
		for j := i + 1; j < len(fitPts); j++ {
			if span := fitPts[j].tokens - fitPts[i].tokens; span >= minOverheadTokenSpan {
				slopes = append(slopes, (fitPts[j].residualMs-fitPts[i].residualMs)/span)
			}
		}
	}
	if len(slopes) < minOverheadSlopePairs {
		return axisFit{}
	}

	perTokenMs := clampFloat(percentile(slopes, 0.50), 0, maxPerTokenOverheadMs)
	intercepts := make([]float64, len(pts))
	for i, pt := range pts {
		intercepts[i] = pt.residualMs - perTokenMs*pt.tokens
	}
	baseMs := clampFloat(percentile(intercepts, 0.50), minBaseMs, maxBaseMs)

	return axisFit{
		baseMs:     baseMs,
		perTokenMs: perTokenMs,
		cappedErr:  cappedMAE(pts, baseMs, perTokenMs),
		hasSlope:   true,
	}
}

// cappedMAE computes the mean absolute prediction error with per-sample errors
// capped at overheadErrorCapMs so severe stall outliers cannot dominate while
// minority long-context tails remain fully visible.
func cappedMAE(pts []residualPoint, baseMs, perTokenMs float64) float64 {
	if len(pts) == 0 {
		return 0
	}
	var sum float64
	for _, pt := range pts {
		err := math.Abs(pt.residualMs - (baseMs + perTokenMs*pt.tokens))
		if err > overheadErrorCapMs {
			err = overheadErrorCapMs
		}
		sum += err
	}
	return sum / float64(len(pts))
}
