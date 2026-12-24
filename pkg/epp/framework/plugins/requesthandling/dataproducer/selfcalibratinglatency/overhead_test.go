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
	"encoding/json"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrlatency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/latency"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
)

func TestFitLinearOverheadPromptAxisExactCompute(t *testing.T) {
	// Pure-compute C_max = 25,000 tok/s excludes per-prompt overhead of
	// 10 us/token (0.010 ms/tok) and fixed base of 200 ms.
	const (
		cMax   = 25000.0
		baseMs = 200.0
		slope  = 0.010 // 10 us/tok on total prompt tokens
	)
	specs := [][2]float64{
		{4000, 4000},
		{12000, 12000},
		{30000, 30000},
		{60000, 60000},
		{100000, 100000},
		{32000, 2000},
		{64000, 2000},
		{96000, 4000},
	}
	samples := make([]overheadSample, 0, len(specs))
	for _, sp := range specs {
		prompt, uncached := sp[0], sp[1]
		cached := prompt - uncached
		ttft := baseMs + slope*prompt + (uncached/cMax)*1000.0
		samples = append(samples, overheadSample{
			promptTokens:   prompt,
			uncachedTokens: uncached,
			cachedTokens:   cached,
			observedTTFTMs: ttft,
		})
	}

	model := fitLinearOverhead(samples, cMax, 10.0, 2000.0, linearOverheadModel{})
	require.True(t, model.active)
	assert.Equal(t, overheadAxisPrompt, model.axis)
	assert.InDelta(t, baseMs, model.baseMs, 1.0)
	assert.InDelta(t, slope, model.perTokenMs, 0.0005)
	assert.InDelta(t, 960.0, model.lengthTermMs(96000, 92000), 10.0)
}

func TestFitLinearOverheadCachedAxisWallClock(t *testing.T) {
	// Wall-clock C_max = 20,000 tok/s (50 us/tok) already absorbs per-uncached
	// read cost; only cached prefix read (10 us/cached token) remains in the
	// unqueued residual alongside fixed base 350 ms.
	const (
		cMax   = 20000.0
		baseMs = 350.0
		slope  = 0.010 // 10 us/cached tok
	)
	specs := [][2]float64{
		{8000, 8000},
		{16000, 16000},
		{32000, 32000},
		{64000, 64000},
		{100000, 100000},
		{36000, 3000},
		{48000, 3000},
		{96000, 3000},
	}
	samples := make([]overheadSample, 0, len(specs))
	for _, sp := range specs {
		prompt, uncached := sp[0], sp[1]
		cached := prompt - uncached
		ttft := baseMs + slope*cached + (uncached/cMax)*1000.0
		samples = append(samples, overheadSample{
			promptTokens:   prompt,
			uncachedTokens: uncached,
			cachedTokens:   cached,
			observedTTFTMs: ttft,
		})
	}

	model := fitLinearOverhead(samples, cMax, 10.0, 2000.0, linearOverheadModel{})
	require.True(t, model.active)
	assert.Equal(t, overheadAxisCached, model.axis)
	assert.InDelta(t, baseMs, model.baseMs, 1.0)
	assert.InDelta(t, slope, model.perTokenMs, 0.0005)
	assert.InDelta(t, 0.0, model.lengthTermMs(64000, 0), 1e-6)
	assert.InDelta(t, 930.0, model.lengthTermMs(96000, 93000), 10.0)
}

func TestFitLinearOverheadSkewed9010BimodalWithOutliers(t *testing.T) {
	// 90% short prompts (4K) + 10% long prompts (64K) with 5% severe 10s
	// stall outliers. Outlier-capped MAE must keep the 10% long-context tail
	// visible (unlike top-15% trimming) while neutralizing 10s stalls.
	const (
		cMax   = 40000.0
		baseMs = 250.0
		slope  = 0.006 // 6 us/prompt tok
	)
	samples := make([]overheadSample, 0, 200)
	for i := range 200 {
		prompt := 4000.0
		if i < 20 {
			prompt = 64000.0
		}
		ttft := baseMs + slope*prompt + (prompt/cMax)*1000.0
		if i%20 == 0 {
			ttft += 10000.0 // 5% extreme outliers
		}
		samples = append(samples, overheadSample{
			promptTokens:   prompt,
			uncachedTokens: prompt,
			cachedTokens:   0,
			observedTTFTMs: ttft,
		})
	}

	model := fitLinearOverhead(samples, cMax, 10.0, 2000.0, linearOverheadModel{})
	require.True(t, model.active)
	assert.Equal(t, overheadAxisPrompt, model.axis)
	assert.InDelta(t, baseMs, model.baseMs, 5.0)
	assert.InDelta(t, slope, model.perTokenMs, 0.0005)
}

func TestFitLinearOverheadGuardsZeroSlopeAndNarrowSpan(t *testing.T) {
	const cMax = 20000.0

	// Narrow span (< 4096 tokens): must stay inactive.
	narrow := make([]overheadSample, 0, 16)
	for i := range 16 {
		p := float64(1000 + i*100)
		narrow = append(narrow, overheadSample{
			promptTokens:   p,
			uncachedTokens: p,
			observedTTFTMs: 120.0 + (p/cMax)*1000.0 + 0.01*p,
		})
	}
	assert.False(t, fitLinearOverhead(narrow, cMax, 10.0, 2000.0, linearOverheadModel{}).active)

	// Wide span with constant base + deterministic oscillation (no true slope):
	// must stay inactive so per-endpoint T_prep EMA is preserved without spurious slope.
	flat := make([]overheadSample, 0, 20)
	for i := range 20 {
		p := float64(2000 + i*4000)
		jitter := 3.0
		if i%2 == 1 {
			jitter = -3.0
		}
		flat = append(flat, overheadSample{
			promptTokens:   p,
			uncachedTokens: p,
			observedTTFTMs: 150.0 + jitter + (p/cMax)*1000.0,
		})
	}
	assert.False(t, fitLinearOverhead(flat, cMax, 10.0, 2000.0, linearOverheadModel{}).active)
}

func TestFitLinearOverheadHysteresisAndAxisStability(t *testing.T) {
	// Verify activation vs retention hysteresis on a marginal improvement band
	// (cappedErr/constErr = 0.92, gain = 4ms: below 0.95 retain bar but above
	// 0.90 activate bar).
	marginalFit := axisFit{
		baseMs:     100.0,
		perTokenMs: 0.002,
		cappedErr:  46.0,
		hasSlope:   true,
	}
	assert.False(t, isImprovedSlopeFit(marginalFit, 50.0, false), "marginal 8% / 4ms gain must not cold-activate")
	assert.True(t, isImprovedSlopeFit(marginalFit, 50.0, true), "marginal 8% / 4ms gain must be retained when already active")

	// Verify axis-switch hysteresis when nearly all prompts are heavily cached
	// (~98% hit) so prompt and cached axes have nearly identical capped MAE.
	const cMax = 25000.0
	samples := make([]overheadSample, 0, 12)
	for i := range 12 {
		prompt := float64(10000 + i*8000)
		cached := prompt - 500.0
		ttft := 200.0 + 0.010*prompt + (500.0/cMax)*1000.0
		samples = append(samples, overheadSample{
			promptTokens:   prompt,
			uncachedTokens: 500.0,
			cachedTokens:   cached,
			observedTTFTMs: ttft,
		})
	}
	prevCached := linearOverheadModel{active: true, axis: overheadAxisCached, baseMs: 205.0, perTokenMs: 0.010}
	got := fitLinearOverhead(samples, cMax, 10.0, 2000.0, prevCached)
	require.True(t, got.active)
	assert.Equal(t, overheadAxisCached, got.axis, "axis-switch hysteresis must avoid ping-pong when axes tie within 5%")

	// Verify cross-axis retention: when the model is already active on cached
	// and cached loses its slope while prompt still sits in the retention band
	// (0.90 <= err/constErr < 0.95), fitLinearOverhead must transition to prompt
	// rather than abruptly dropping back to constant T_prep, while cold start
	// (prev.active == false) must still reject the same marginal band.
	jitterCycle := [...]float64{-500.0, 0.0, 500.0, 0.0}
	crossAxisSamples := make([]overheadSample, 0, 16)
	for i := range 16 {
		prompt := float64(10000 + i*10000)
		var cached float64
		if i < 8 {
			cached = prompt * 0.8
		}
		uncached := prompt - cached
		res := 700.0 + 0.001*prompt + jitterCycle[i%len(jitterCycle)]
		crossAxisSamples = append(crossAxisSamples, overheadSample{
			promptTokens:   prompt,
			uncachedTokens: uncached,
			cachedTokens:   cached,
			observedTTFTMs: res + (uncached/cMax)*1000.0,
		})
	}
	cold := fitLinearOverhead(crossAxisSamples, cMax, 10.0, 2000.0, linearOverheadModel{})
	assert.False(t, cold.active, "marginal [0.90, 0.95) band must not cold-activate")

	retained := fitLinearOverhead(crossAxisSamples, cMax, 10.0, 2000.0, prevCached)
	require.True(t, retained.active, "active model must share retention hysteresis across axes instead of deactivating")
	assert.Equal(t, overheadAxisPrompt, retained.axis, "must transition smoothly to the alternate axis still within the retention band")
}

func TestProducerLinearOverheadWaitsForCalibratedCMax(t *testing.T) {
	// Real model runs at 5,000 tok/s with ZERO per-token overhead, while the
	// cold-start prior defaults to 10,000 tok/s. Before any endpoint calibrates
	// C_max, the producer must NOT fit a bogus +100 us/tok slope from the
	// underestimated compute subtraction and blow up predictions on heavily
	// cached long prompts.
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	p := newTestProducer(t, "scl-uncal", Config{
		InitialPrefillThroughputTokPerSec: 10000,
		ThroughputSafetyFactor:            1.0,
	}, nil)
	p.nowFn = func() time.Time { return now }

	epDL := makeTestEndpoint("prefill-a", nil)
	updateEndpointScalars(epDL, now, 0, 0, 0.1, map[string]float64{
		DefaultWaitingUncachedTokensKey: 0,
	})
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: epDL}))

	const (
		trueCMax   = 5000.0
		trueBaseMs = 200.0
		blockSize  = 100
	)
	for i := range 12 {
		promptLen := 4000 + i*6000
		ep := toSchedEndpoint(epDL)
		res := &fwksched.SchedulingResult{
			PrimaryProfileName: "default",
			ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{ep}}},
		}
		req := makeTokenizedRequest(fmt.Sprintf("cold-%d", i), promptLen, nil)
		require.NoError(t, p.Produce(t.Context(), req, []fwksched.Endpoint{ep}))
		require.NoError(t, p.PreRequest(t.Context(), req, res))

		trueTTFTMs := trueBaseMs + (float64(promptLen)/trueCMax)*1000.0
		p.ResponseBody(t.Context(), req, &fwkrh.Response{
			EndOfStream:         true,
			Streaming:           true,
			FirstTokenTimestamp: now.Add(time.Duration(trueTTFTMs * float64(time.Millisecond))),
			Headers:             map[string]string{reqcommon.PseudoHeaderStatus: "200"},
		}, ep.GetMetadata())
	}

	p.CalibrateOnce()
	assert.False(t, p.fleetSnap.Load().linearOverhead.active, "linear overhead must remain inactive until C_max is calibrated")

	// A 100K, 99% cached prompt (1K uncached) must NOT suffer a 10,000ms+ fake-slope blowup.
	epProbe := toSchedEndpoint(epDL)
	fwkdl.NewSlot[*attrprefix.PrefixCacheMatchInfo](attrprefix.PrefixCacheMatchInfoDataKey).Put(
		epProbe,
		attrprefix.NewPrefixCacheMatchInfo(990, 1000, blockSize),
	)
	probeReq := makeTokenizedRequest("probe-99-cached", 100000, nil)
	require.NoError(t, p.Produce(t.Context(), probeReq, []fwksched.Endpoint{epProbe}))
	rawInfo, ok := epProbe.Get(p.latencyPredictionInfoDataKey)
	require.True(t, ok)
	info := rawInfo.(*attrlatency.LatencyPredictionInfo)
	assert.Less(t, info.TTFT(), 2500.0, "uncalibrated prior must not produce a fake-slope blowup on cached long prompts")
}

func TestProducerLinearOverheadEndToEndAndCMaxRefit(t *testing.T) {
	// Start with an underestimated cold-start C_max prior (10,000 tok/s) while
	// the real endpoint runs at 25,000 tok/s pure compute + 300ms fixed base +
	// 10 us/prompt-token non-compute overhead. After collecting unqueued
	// responses and calibrating C_max via exact busy-time counters, CalibrateOnce
	// must automatically refit the stored raw samples, respect the batch refit
	// gate on steady ticks, and emit accurate TTFT predictions for heavily
	// cached long prompts.
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	p := newTestProducer(t, "scl-overhead", Config{
		InitialPrefillThroughputTokPerSec: 10000,
		ThroughputSafetyFactor:            1.0,
	}, nil)
	p.nowFn = func() time.Time { return now }

	epDL := makeTestEndpoint("prefill-a", nil)
	updateEndpointScalars(epDL, now, 0, 0, 0.1, map[string]float64{
		DefaultWaitingUncachedTokensKey: 0,
		DefaultUncachedTokensTotalKey:   0,
		DefaultBusyMicrosTotalKey:       0,
	})
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: epDL}))

	const (
		trueCMax   = 25000.0
		trueBaseMs = 300.0
		trueSlope  = 0.010 // 10 us/prompt tok
		blockSize  = 100
	)
	workload := [][2]int{
		{4000, 0},
		{12000, 0},
		{24000, 0},
		{48000, 0},
		{80000, 0},
		{32000, 28000},
		{64000, 60000},
		{96000, 92000},
	}

	for i, w := range workload {
		promptLen, cachedLen := w[0], w[1]
		uncached := promptLen - cachedLen
		ep := toSchedEndpoint(epDL)
		if cachedLen > 0 {
			fwkdl.NewSlot[*attrprefix.PrefixCacheMatchInfo](attrprefix.PrefixCacheMatchInfoDataKey).Put(
				ep,
				attrprefix.NewPrefixCacheMatchInfo(cachedLen/blockSize, promptLen/blockSize, blockSize),
			)
		}
		res := &fwksched.SchedulingResult{
			PrimaryProfileName: "default",
			ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{ep}}},
		}
		req := makeTokenizedRequest(fmt.Sprintf("req-%d", i), promptLen, nil)
		require.NoError(t, p.Produce(t.Context(), req, []fwksched.Endpoint{ep}))
		require.NoError(t, p.PreRequest(t.Context(), req, res))

		trueTTFTMs := trueBaseMs + trueSlope*float64(promptLen) + (float64(uncached)/trueCMax)*1000.0
		firstTok := now.Add(time.Duration(trueTTFTMs * float64(time.Millisecond)))
		p.ResponseBody(t.Context(), req, &fwkrh.Response{
			EndOfStream:         true,
			Streaming:           true,
			FirstTokenTimestamp: firstTok,
			Headers:             map[string]string{reqcommon.PseudoHeaderStatus: "200"},
		}, ep.GetMetadata())
	}

	// Calibrate C_max to 25,000 tok/s via exact busy-time counters without sending
	// any additional streaming requests.
	for step := 1; step <= 6; step++ {
		now = now.Add(time.Second)
		updateEndpointScalars(epDL, now, 0, 0, 0.1, map[string]float64{
			DefaultWaitingUncachedTokensKey: 0,
			DefaultUncachedTokensTotalKey:   float64(step) * trueCMax,
			DefaultBusyMicrosTotalKey:       float64(step) * 1_000_000,
		})
		p.CalibrateOnce()
	}

	fleet := p.fleetSnap.Load()
	require.NotNil(t, fleet)
	require.True(t, fleet.linearOverhead.active, "C_max convergence must trigger automatic refit of stored raw overhead samples")
	assert.Equal(t, overheadAxisPrompt, fleet.linearOverhead.axis)
	assert.InDelta(t, trueBaseMs, fleet.linearOverhead.baseMs, 2.0)
	assert.InDelta(t, trueSlope, fleet.linearOverhead.perTokenMs, 0.0005)

	// Verify batch refit gate: 1 stray sample must NOT trigger an immediate refit.
	p.recordOverheadSample(50000, 0, 1200.0)
	p.CalibrateOnce()
	p.overheadMu.Lock()
	pendingAfterOne := p.overheadNewSamples
	p.overheadMu.Unlock()
	assert.Equal(t, 1, pendingAfterOne, "steady-state refit must wait for batch threshold")

	// Predict a new heavily cached 90K prompt (87K cached, 3K uncached):
	// expected = 300ms + 900ms + 120ms = 1320ms.
	epPred := toSchedEndpoint(epDL)
	fwkdl.NewSlot[*attrprefix.PrefixCacheMatchInfo](attrprefix.PrefixCacheMatchInfoDataKey).Put(
		epPred,
		attrprefix.NewPrefixCacheMatchInfo(870, 900, blockSize),
	)
	probeReq := makeTokenizedRequest("probe-cached", 90000, nil)
	require.NoError(t, p.Produce(t.Context(), probeReq, []fwksched.Endpoint{epPred}))
	rawInfo, ok := epPred.Get(p.latencyPredictionInfoDataKey)
	require.True(t, ok)
	info := rawInfo.(*attrlatency.LatencyPredictionInfo)
	assert.InDelta(t, 1320.0, info.TTFT(), 15.0)

	// Verify DumpState surfaces the calibrated per-token overhead and axis.
	rawState, err := p.DumpState()
	require.NoError(t, err)
	var state producerDebugState
	require.NoError(t, json.Unmarshal(rawState, &state))
	assert.InDelta(t, trueBaseMs, state.FleetFixedOverheadMs, 2.0)
	assert.InDelta(t, 10.0, state.FleetPerTokenOverheadUs, 0.5)
	assert.Equal(t, "prompt", state.FleetOverheadSlopeAxis)
}

func TestProducerLinearOverheadDeactivationNoCliff(t *testing.T) {
	// Activate linear overhead on wide-span traffic (4K..96K), then transition
	// to homogeneous 64K prompts until the 256-sample ring becomes narrow-span
	// and linearOverhead deactivates. Because per-endpoint T_prep tracks the
	// unsubtracted constant-model residual, fallback must stay near ~940ms
	// rather than plunging to baseMs (~300ms).
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	p := newTestProducer(t, "scl-cliff", Config{
		InitialPrefillThroughputTokPerSec: 25000,
		ThroughputSafetyFactor:            1.0,
	}, nil)
	p.nowFn = func() time.Time { return now }

	epDL := makeTestEndpoint("prefill-a", nil)
	updateEndpointScalars(epDL, now, 0, 0, 0.1, map[string]float64{
		DefaultWaitingUncachedTokensKey: 0,
		DefaultUncachedTokensTotalKey:   0,
		DefaultBusyMicrosTotalKey:       0,
	})
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: epDL}))

	const (
		trueCMax   = 25000.0
		trueBaseMs = 300.0
		trueSlope  = 0.010 // 64K -> +640ms -> total non-compute overhead = 940ms
	)
	for step := 1; step <= 6; step++ {
		now = now.Add(time.Second)
		updateEndpointScalars(epDL, now, 0, 0, 0.1, map[string]float64{
			DefaultWaitingUncachedTokensKey: 0,
			DefaultUncachedTokensTotalKey:   float64(step) * trueCMax,
			DefaultBusyMicrosTotalKey:       float64(step) * 1_000_000,
		})
		p.CalibrateOnce()
	}

	sendUnqueued := func(id string, promptLen int) {
		ep := toSchedEndpoint(epDL)
		res := &fwksched.SchedulingResult{
			PrimaryProfileName: "default",
			ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{ep}}},
		}
		req := makeTokenizedRequest(id, promptLen, nil)
		require.NoError(t, p.Produce(t.Context(), req, []fwksched.Endpoint{ep}))
		require.NoError(t, p.PreRequest(t.Context(), req, res))
		ttftMs := trueBaseMs + trueSlope*float64(promptLen) + (float64(promptLen)/trueCMax)*1000.0
		p.ResponseBody(t.Context(), req, &fwkrh.Response{
			EndOfStream:         true,
			Streaming:           true,
			FirstTokenTimestamp: now.Add(time.Duration(ttftMs * float64(time.Millisecond))),
			Headers:             map[string]string{reqcommon.PseudoHeaderStatus: "200"},
		}, ep.GetMetadata())
	}

	// Phase 1: wide-span traffic activates linearOverhead.
	for i, l := range []int{4000, 12000, 24000, 36000, 48000, 64000, 80000, 96000} {
		sendUnqueued(fmt.Sprintf("wide-%d", i), l)
	}
	p.CalibrateOnce()
	require.True(t, p.fleetSnap.Load().linearOverhead.active)

	// Phase 2: homogeneous 64K batch fills the 256-sample ring -> deactivates.
	for i := range maxOverheadSamples {
		sendUnqueued(fmt.Sprintf("batch-%d", i), 64000)
	}
	p.CalibrateOnce()
	require.False(t, p.fleetSnap.Load().linearOverhead.active)

	// Next 64K prediction should remain ~3500ms (940ms overhead + 2560ms compute),
	// NOT drop off a cliff to ~2860ms (300ms + 2560ms).
	epCheck := toSchedEndpoint(epDL)
	reqCheck := makeTokenizedRequest("check-64k", 64000, nil)
	require.NoError(t, p.Produce(t.Context(), reqCheck, []fwksched.Endpoint{epCheck}))
	rawInfo, ok := epCheck.Get(p.latencyPredictionInfoDataKey)
	require.True(t, ok)
	info := rawInfo.(*attrlatency.LatencyPredictionInfo)
	assert.InDelta(t, 3500.0, info.TTFT(), 30.0)
}

func TestProducerLinearOverheadConcurrentRace(t *testing.T) {
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	p := newTestProducer(t, "scl-race", Config{
		InitialPrefillThroughputTokPerSec: 20000,
		ThroughputSafetyFactor:            1.0,
	}, nil)
	p.nowFn = func() time.Time { return now }

	epDL := makeTestEndpoint("prefill-a", nil)
	updateEndpointScalars(epDL, now, 0, 0, 0.1, map[string]float64{
		DefaultWaitingUncachedTokensKey: 0,
		DefaultUncachedTokensTotalKey:   0,
		DefaultBusyMicrosTotalKey:       0,
	})
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: epDL}))
	for step := 1; step <= 6; step++ {
		now = now.Add(time.Second)
		updateEndpointScalars(epDL, now, 0, 0, 0.1, map[string]float64{
			DefaultWaitingUncachedTokensKey: 0,
			DefaultUncachedTokensTotalKey:   float64(step) * 20000,
			DefaultBusyMicrosTotalKey:       float64(step) * 1_000_000,
		})
		p.CalibrateOnce()
	}

	var wg sync.WaitGroup
	for g := range 4 {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			for i := range 40 {
				promptLen := 4000 + (i%5)*12000
				ep := toSchedEndpoint(epDL)
				res := &fwksched.SchedulingResult{
					PrimaryProfileName: "default",
					ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{ep}}},
				}
				req := makeTokenizedRequest(fmt.Sprintf("w%d-r%d", worker, i), promptLen, nil)
				_ = p.Produce(t.Context(), req, []fwksched.Endpoint{ep})
				_ = p.PreRequest(t.Context(), req, res)
				ttftMs := 200.0 + 0.010*float64(promptLen) + float64(promptLen)/20.0
				p.ResponseBody(t.Context(), req, &fwkrh.Response{
					EndOfStream:         true,
					Streaming:           true,
					FirstTokenTimestamp: now.Add(time.Duration(ttftMs * float64(time.Millisecond))),
					Headers:             map[string]string{reqcommon.PseudoHeaderStatus: "200"},
				}, ep.GetMetadata())
			}
		}(g)
	}
	wg.Add(1)
	go func() {
		defer wg.Done()
		for range 40 {
			p.CalibrateOnce()
		}
	}()
	wg.Wait()
}

func BenchmarkProduceWithLinearOverheadParallel(b *testing.B) {
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	p, err := NewProducer(b.Context(), "bench-scl", Config{
		InitialPrefillThroughputTokPerSec: 25000,
		ThroughputSafetyFactor:            0.90,
	})
	require.NoError(b, err)
	p.nowFn = func() time.Time { return now }

	const numEndpoints = 1000
	epDLs := make([]fwkdl.Endpoint, 0, numEndpoints)
	for i := range numEndpoints {
		epDL := makeTestEndpoint(fmt.Sprintf("prefill-%04d", i), nil)
		updateEndpointScalars(epDL, now, i%3, 1, 0.25, map[string]float64{
			DefaultWaitingUncachedTokensKey: float64((i % 5) * 1024),
			DefaultUncachedTokensTotalKey:   0,
			DefaultBusyMicrosTotalKey:       0,
		})
		require.NoError(b, p.Extract(b.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: epDL}))
		epDLs = append(epDLs, epDL)
	}

	// Calibrate C_max via 6 busy-time steps on endpoint 0 so the fleet
	// calibration gate admits linearOverhead.
	for step := 1; step <= 6; step++ {
		now = now.Add(time.Second)
		updateEndpointScalars(epDLs[0], now, 0, 1, 0.25, map[string]float64{
			DefaultWaitingUncachedTokensKey: 0,
			DefaultUncachedTokensTotalKey:   float64(step) * 25000,
			DefaultBusyMicrosTotalKey:       float64(step) * 1_000_000,
		})
		p.CalibrateOnce()
	}

	endpoints := make([]fwksched.Endpoint, 0, numEndpoints)
	for i, epDL := range epDLs {
		updateEndpointScalars(epDL, now, i%3, 1, 0.25, map[string]float64{
			DefaultWaitingUncachedTokensKey: float64((i % 5) * 1024),
		})
		endpoints = append(endpoints, toSchedEndpoint(epDL))
	}

	for _, sp := range [][2]int{{4000, 0}, {16000, 0}, {32000, 0}, {64000, 0}, {96000, 0}, {40000, 36000}, {80000, 76000}, {100000, 96000}} {
		uncached := sp[0] - sp[1]
		ttft := 250.0 + 0.010*float64(sp[0]) + (float64(uncached)/25000.0)*1000.0
		p.recordOverheadSample(sp[0], sp[1], ttft)
	}
	p.CalibrateOnce()
	require.True(b, p.fleetSnap.Load().linearOverhead.active)

	req := makeTokenizedRequest("", 32768, nil)

	b.ReportAllocs()
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			if err := p.Produce(b.Context(), req, endpoints); err != nil {
				b.Fatal(err)
			}
		}
	})
}
