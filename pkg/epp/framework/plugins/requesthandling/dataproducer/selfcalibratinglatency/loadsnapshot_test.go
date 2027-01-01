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
	"sync/atomic"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrlatency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/latency"
	attrloadsnapshot "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/loadsnapshot"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

func attachDynamicLoadSnapshot(ep fwkdl.Endpoint, key fwkplugin.DataKey, ptr *atomic.Pointer[attrloadsnapshot.LoadSnapshot]) {
	slot := fwkdl.NewSlot[*fwkdl.DynamicAttribute](key)
	slot.Put(ep.GetAttributes(), &fwkdl.DynamicAttribute{
		Get: func() fwkdl.Cloneable {
			s := ptr.Load()
			if s == nil {
				return nil
			}
			return s
		},
	})
}

func TestLoadSnapshotPreferredAndFallbackToMetrics(t *testing.T) {
	base := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	now := base

	p, err := NewProducer(t.Context(), "scl-push", Config{
		DefaultSLOTTFT: &metav1.Duration{Duration: 2 * time.Second},
	})
	require.NoError(t, err)
	p.nowFn = func() time.Time { return now }

	epDL := makeTestEndpoint("prefill-push-0", map[string]string{bylabel.RoleLabel: bylabel.RolePrefill})
	var snapPtr atomic.Pointer[attrloadsnapshot.LoadSnapshot]
	attachDynamicLoadSnapshot(epDL, attrloadsnapshot.LoadSnapshotDataKey, &snapPtr)
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: epDL}))

	// Seed Slot-1 HTTP metrics with older backlog (waiting=1, uncached=2000, unreceived=5000)
	// plus P/D bootstrap queue depth (2) and a wall-clock compute counter that must NOT
	// mix into exact busy-time C_max samples while fresh Slot-2 counters are active.
	updateEndpointScalars(epDL, base, 1, 1, 0.20, map[string]float64{
		DefaultWaitingUncachedTokensKey:                2000,
		DefaultUnreceivedUncachedTokensKey:             5000,
		DefaultRealtimeComputeTokensTotalKey:           1000,
		attrmetrics.SGLangPrefillBootstrapQueueReqsKey: 2,
	})

	// Feed 6 fresh 18-field LoadSnapshot frames at 20,000 uncached tok/s
	// (20,000 tokens per 1.0s busy_us = 1,000,000 us) to calibrate own C_max.
	for step := 0; step <= 5; step++ {
		now = base.Add(time.Duration(step) * 500 * time.Millisecond)
		snapPtr.Store(&attrloadsnapshot.LoadSnapshot{
			ObservedAt:                 now,
			StalenessTTL:               3 * time.Second,
			Sequence:                   uint64(step + 1),
			Present:                    attrloadsnapshot.FieldRunningReqs | attrloadsnapshot.FieldWaitingReqs | attrloadsnapshot.FieldKVCacheUsage | attrloadsnapshot.FieldWaitingUncachedTokens | attrloadsnapshot.FieldTotalPrefillUncachedTokens | attrloadsnapshot.FieldTotalPrefillBusyMicros,
			RunningReqs:                2,
			WaitingReqs:                3,
			KVCacheUsage:               0.45,
			WaitingUncachedTokens:      18000,
			TotalPrefillUncachedTokens: int64(step) * 20000,
			TotalPrefillBusyMicros:     int64(step) * 1_000_000,
		})
		p.CalibrateOnce()
	}

	// Verify calibration converged to 20,000 tok/s from Slot-2 push frames and
	// DumpState reports origin="load_snapshot".
	rawDump, err := p.DumpState()
	require.NoError(t, err)
	var dump producerDebugState
	require.NoError(t, json.Unmarshal(rawDump, &dump))
	require.Len(t, dump.Endpoints, 1)
	assert.Equal(t, "load_snapshot", dump.Endpoints[0].Origin)
	assert.True(t, dump.Endpoints[0].Calibrated)
	assert.InDelta(t, 20000.0, dump.Endpoints[0].CMaxTokPerSec, 1.0)

	// Produce must prefer fresh Slot-2 backlog (18,000 tokens, NOT Slot-1's 2000+5000),
	// keep Slot-1's complementary bootstrapQueueReqs (+2) in DispatchedRequestCount,
	// and increment predictions_total{source="load_snapshot"}.
	schedEP := toSchedEndpoint(epDL)
	req := makeTokenizedRequest("req-push-1", 1800, nil)
	beforePushMetric := testutil.ToFloat64(p.metrics.predictions[telemetryOriginPush][outcomeWithinSLO])
	require.NoError(t, p.Produce(t.Context(), req, []fwksched.Endpoint{schedEP}))

	rawInfo, ok := schedEP.Get(p.latencyPredictionInfoDataKey)
	require.True(t, ok)
	info := rawInfo.(*attrlatency.LatencyPredictionInfo)
	// C_eff = 20000 * 0.9 = 18000 tok/s.
	// backlog = 18000 -> 1000ms; self_compute = 1800 -> 100ms; T_prep = 50ms => 1150ms.
	assert.InDelta(t, 1150.0, info.TTFT(), 1.0)
	// dispatched = running(2) + waiting(3) + Slot-1 bootstrap(2) = 7.
	assert.Equal(t, 7, info.DispatchedRequestCount())
	assert.InDelta(t, beforePushMetric+1, testutil.ToFloat64(p.metrics.predictions[telemetryOriginPush][outcomeWithinSLO]), 1e-9)

	// Advance past LoadSnapshot StalenessTTL (3s) while keeping Slot-1 metrics fresh:
	// Produce must fall back to Slot-1 (metrics_loads, backlog = 2000+5000 = 7000).
	now = now.Add(4 * time.Second)
	updateEndpointScalars(epDL, now, 1, 1, 0.20, map[string]float64{
		DefaultWaitingUncachedTokensKey:                2000,
		DefaultUnreceivedUncachedTokensKey:             5000,
		attrmetrics.SGLangPrefillBootstrapQueueReqsKey: 0,
	})
	beforeLoadsMetric := testutil.ToFloat64(p.metrics.predictions[telemetryOriginLoads][outcomeWithinSLO])
	schedEPFallback := toSchedEndpoint(epDL)
	require.NoError(t, p.Produce(t.Context(), makeTokenizedRequest("req-fallback-1", 1800, nil), []fwksched.Endpoint{schedEPFallback}))

	rawFallback, ok := schedEPFallback.Get(p.latencyPredictionInfoDataKey)
	require.True(t, ok)
	fbInfo := rawFallback.(*attrlatency.LatencyPredictionInfo)
	// backlog = 7000 / 18000 = 388.89ms; self_compute = 100ms; T_prep = 50ms => ~538.89ms.
	assert.InDelta(t, 538.89, fbInfo.TTFT(), 1.0)
	assert.Equal(t, 2, fbInfo.DispatchedRequestCount())
	assert.InDelta(t, beforeLoadsMetric+1, testutil.ToFloat64(p.metrics.predictions[telemetryOriginLoads][outcomeWithinSLO]), 1e-9)
}

func TestLoadSnapshotStandaloneAndMinimalSixFieldPrefix(t *testing.T) {
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)

	p, err := NewProducer(t.Context(), "scl-push-custom", Config{
		LoadSnapshotProducerName: "custom-push-source",
		DefaultSLOTTFT:           &metav1.Duration{Duration: 2 * time.Second},
	})
	require.NoError(t, err)
	p.nowFn = func() time.Time { return now }

	customKey := attrloadsnapshot.LoadSnapshotDataKey.WithNonEmptyProducerName("custom-push-source")
	assert.Contains(t, p.Consumes().Optional, customKey)

	// 1) Pure push endpoint whose Slot-1 Endpoint.Metrics has never been updated
	// must still produce valid predictions directly from Slot-2 LoadSnapshot.
	purePushDL := makeTestEndpoint("pure-push-0", nil)
	var purePtr atomic.Pointer[attrloadsnapshot.LoadSnapshot]
	purePtr.Store(&attrloadsnapshot.LoadSnapshot{
		ObservedAt:            now,
		StalenessTTL:          3 * time.Second,
		Present:               attrloadsnapshot.FieldRunningReqs | attrloadsnapshot.FieldWaitingReqs | attrloadsnapshot.FieldKVCacheUsage | attrloadsnapshot.FieldWaitingUncachedTokens,
		RunningReqs:           1,
		WaitingReqs:           2,
		KVCacheUsage:          0.30,
		WaitingUncachedTokens: 9000,
	})
	attachDynamicLoadSnapshot(purePushDL, customKey, &purePtr)
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: purePushDL}))

	schedPure := toSchedEndpoint(purePushDL)
	require.NoError(t, p.Produce(t.Context(), makeTokenizedRequest("req-pure-push", 900, nil), []fwksched.Endpoint{schedPure}))
	rawPure, ok := schedPure.Get(p.latencyPredictionInfoDataKey)
	require.True(t, ok)
	pureInfo := rawPure.(*attrlatency.LatencyPredictionInfo)
	// Cold default C_eff = 10000 * 0.9 = 9000 tok/s -> backlog 1000ms + compute 100ms + T_prep 50ms = 1150ms.
	assert.InDelta(t, 1150.0, pureInfo.TTFT(), 1.0)
	assert.Equal(t, 3, pureInfo.DispatchedRequestCount())

	// 2) Minimal 6-field LoadSnapshot (no FieldWaitingUncachedTokens) reporting WaitingReqs=0
	// must clear stale Slot-1 waitingUncachedTokens instead of leaking an older HTTP queue gauge.
	sixFieldDL := makeTestEndpoint("six-field-0", nil)
	updateEndpointScalars(sixFieldDL, now.Add(-4*time.Second), 5, 1, 0.50, map[string]float64{
		DefaultWaitingUncachedTokensKey:    50000,
		DefaultUnreceivedUncachedTokensKey: 25000,
	})
	var sixPtr atomic.Pointer[attrloadsnapshot.LoadSnapshot]
	sixPtr.Store(&attrloadsnapshot.LoadSnapshot{
		ObservedAt:   now,
		StalenessTTL: 3 * time.Second,
		Present:      attrloadsnapshot.FieldRunningReqs | attrloadsnapshot.FieldWaitingReqs | attrloadsnapshot.FieldKVCacheUsage,
		RunningReqs:  1,
		WaitingReqs:  0,
		KVCacheUsage: 0.25,
	})
	attachDynamicLoadSnapshot(sixFieldDL, customKey, &sixPtr)

	tel := readEndpointTelemetry(sixFieldDL.GetMetrics(), sixPtr.Load(), now, p.cfg)
	assert.True(t, tel.valid)
	assert.Equal(t, telemetryOriginPush, tel.origin)
	assert.Equal(t, 0, tel.waitingReqs)
	assert.False(t, tel.hasExactWaitingTokens, "6-field push frame must not inherit stale Slot-1 waiting token gauges")
	assert.Zero(t, tel.exactBacklogTokens())
}

func TestLoadSnapshotPushAndSlot1RequestCounterCalibrateBothCMaxAndRReq(t *testing.T) {
	base := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	now := base

	p, err := NewProducer(t.Context(), "scl-push-rreq", Config{
		DefaultSLOTTFT: &metav1.Duration{Duration: 2 * time.Second},
	})
	require.NoError(t, err)
	p.nowFn = func() time.Time { return now }

	epDL := makeTestEndpoint("prefill-push-rreq", map[string]string{bylabel.RoleLabel: bylabel.RolePrefill})
	var snapPtr atomic.Pointer[attrloadsnapshot.LoadSnapshot]
	attachDynamicLoadSnapshot(epDL, attrloadsnapshot.LoadSnapshotDataKey, &snapPtr)
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: epDL}))

	// Slot-2 ZMQ push arrives on 100ms-offset timestamps (ObservedAt) while
	// Slot-1 HTTP /metrics carries CompletedRequestsTotal on distinct ScrapeTime
	// timestamps (1s cadence). Both C_max (via exact push busy-time) and R_req
	// (via saturated wall-clock request counter) must converge together.
	for step := 0; step <= 5; step++ {
		scrapeAt := base.Add(time.Duration(step) * time.Second)
		pushAt := scrapeAt.Add(150 * time.Millisecond)
		now = pushAt

		updateEndpointScalars(epDL, scrapeAt, 2, 2, 0.40, map[string]float64{
			DefaultRealtimeComputeTokensTotalKey: float64(step * 40000), // 4000 uncached tok/req at 10 req/s
			DefaultCompletedRequestsTotalKey:     float64(step * 10),    // 10 req/s
		})
		snapPtr.Store(&attrloadsnapshot.LoadSnapshot{
			ObservedAt:                 pushAt,
			StalenessTTL:               3 * time.Second,
			Sequence:                   uint64(step + 1),
			Present:                    attrloadsnapshot.FieldRunningReqs | attrloadsnapshot.FieldWaitingReqs | attrloadsnapshot.FieldKVCacheUsage | attrloadsnapshot.FieldWaitingUncachedTokens | attrloadsnapshot.FieldTotalPrefillUncachedTokens | attrloadsnapshot.FieldTotalPrefillBusyMicros,
			RunningReqs:                2,
			WaitingReqs:                2,
			KVCacheUsage:               0.40,
			WaitingUncachedTokens:      4000,
			TotalPrefillUncachedTokens: int64(step) * 25000,
			TotalPrefillBusyMicros:     int64(step) * 1_000_000, // 25,000 tok/s
		})
		p.CalibrateOnce()
	}

	rawDump, err := p.DumpState()
	require.NoError(t, err)
	var dump producerDebugState
	require.NoError(t, json.Unmarshal(rawDump, &dump))
	require.Len(t, dump.Endpoints, 1)
	assert.Equal(t, "load_snapshot", dump.Endpoints[0].Origin)
	assert.True(t, dump.Endpoints[0].Calibrated)
	assert.InDelta(t, 25000.0, dump.Endpoints[0].CMaxTokPerSec, 1.0)
	assert.Equal(t, 5, dump.Endpoints[0].ReqRateSamples)
	assert.InDelta(t, 10.0, dump.Endpoints[0].RReqPerSec, 0.01)
	assert.Greater(t, dump.Endpoints[0].AvgUncachedPerReq, 3000.0, "Slot-1 avgUncachedPerReq must stay updated via wallWin during ZMQ push")
}

func TestLoadSnapshotDisconnectFallbackDoesNotDiluteWallClockCMax(t *testing.T) {
	base := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	now := base

	p, err := NewProducer(t.Context(), "scl-push-wall-baseline", Config{
		DefaultSLOTTFT: &metav1.Duration{Duration: 2 * time.Second},
	})
	require.NoError(t, err)
	p.nowFn = func() time.Time { return now }

	epDL := makeTestEndpoint("prefill-push-disconnect", map[string]string{bylabel.RoleLabel: bylabel.RolePrefill})
	var snapPtr atomic.Pointer[attrloadsnapshot.LoadSnapshot]
	attachDynamicLoadSnapshot(epDL, attrloadsnapshot.LoadSnapshotDataKey, &snapPtr)
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: epDL}))

	// Establish initial Slot-1 wall-clock baseline before ZMQ push starts.
	updateEndpointScalars(epDL, base, 0, 0, 0.10, map[string]float64{
		DefaultRealtimeComputeTokensTotalKey: 1000,
	})
	p.CalibrateOnce()

	// Run ZMQ push for 10 minutes with mostly idle wall-clock intervals (only 60,000
	// tokens total over 600s = 100 tok/s average wall-clock rate), while active bursts
	// run at 20,000 tok/s exact busy-time. Slot-1 compute counter must keep advancing
	// its baseline silently without inserting wall-clock samples during push.
	for step := 1; step <= 6; step++ {
		now = base.Add(time.Duration(step) * 100 * time.Second)
		updateEndpointScalars(epDL, now, 1, 1, 0.30, map[string]float64{
			DefaultRealtimeComputeTokensTotalKey: float64(1000 + step*10000),
		})
		snapPtr.Store(&attrloadsnapshot.LoadSnapshot{
			ObservedAt:                 now,
			StalenessTTL:               3 * time.Second,
			Sequence:                   uint64(step),
			Present:                    attrloadsnapshot.FieldRunningReqs | attrloadsnapshot.FieldWaitingReqs | attrloadsnapshot.FieldKVCacheUsage | attrloadsnapshot.FieldWaitingUncachedTokens | attrloadsnapshot.FieldTotalPrefillUncachedTokens | attrloadsnapshot.FieldTotalPrefillBusyMicros,
			RunningReqs:                1,
			WaitingReqs:                1,
			KVCacheUsage:               0.30,
			WaitingUncachedTokens:      2000,
			TotalPrefillUncachedTokens: int64(step) * 20000,
			TotalPrefillBusyMicros:     int64(step) * 1_000_000, // 20,000 tok/s
		})
		p.CalibrateOnce()
	}

	ec := (*p.liveEndpointsSnap.Load())[epDL.GetMetadata().ID]
	assert.Equal(t, 5, ec.tokRateSamples.count, "wall-clock samples must not enter tokRateSamples while push busy counters are active")

	// ZMQ push disconnects (4s past StalenessTTL) and Slot-1 /metrics delivers a
	// fresh 4s saturated window at 20,000 tok/s (80,000 tokens over 4s).
	// If prevComputeTotal had been frozen at base (1000), dt would be 604s and
	// instRate would be (141000-1000)/604 = 231 tok/s instead of 20,000 tok/s.
	now = now.Add(4 * time.Second)
	updateEndpointScalars(epDL, now, 2, 2, 0.40, map[string]float64{
		DefaultRealtimeComputeTokensTotalKey: float64(1000 + 6*10000 + 80000),
	})
	p.CalibrateOnce()

	assert.Equal(t, 6, ec.tokRateSamples.count, "fallback saturated window should add one clean wall-clock sample")
	lastSample := ec.tokRateSamples.buf[(ec.tokRateSamples.head-1+len(ec.tokRateSamples.buf))%len(ec.tokRateSamples.buf)]
	assert.InDelta(t, 20000.0, lastSample, 1.0, "fallback wall-clock sample must use fresh baseline rather than diluted push-era average")
}

func TestLoadSnapshotFutureBurstDoesNotAdmitIdleSlot1WallClockWindow(t *testing.T) {
	base := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	now := base

	p, err := NewProducer(t.Context(), "scl-dual-clock-guard", Config{
		DefaultSLOTTFT: &metav1.Duration{Duration: 2 * time.Second},
	})
	require.NoError(t, err)
	p.nowFn = func() time.Time { return now }

	epDL := makeTestEndpoint("prefill-dual-clock", map[string]string{bylabel.RoleLabel: bylabel.RolePrefill})
	var snapPtr atomic.Pointer[attrloadsnapshot.LoadSnapshot]
	attachDynamicLoadSnapshot(epDL, attrloadsnapshot.LoadSnapshotDataKey, &snapPtr)
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: epDL}))

	// t=0s: initial idle Slot-1 scrape baseline.
	updateEndpointScalars(epDL, base, 0, 0, 0.10, map[string]float64{
		DefaultRealtimeComputeTokensTotalKey: 1000,
		DefaultCompletedRequestsTotalKey:     10,
	})
	p.CalibrateOnce()

	// t=5.0s: Slot-1 scrape shows an IDLE 5s window (WaitingQueueSize=0, only 2 reqs -> 0.4 req/s,
	// 2500 tokens -> 500 tok/s).
	// t=5.1s: a sudden burst arrives on Slot-2 (minimal 6-field push with WaitingReqs=5).
	// CalibrateOnce at t=5.2s must NOT let the t=5.1s Slot-2 burst admit the idle [0s, 5s] Slot-1 window.
	scrapeAt := base.Add(5 * time.Second)
	pushAt := scrapeAt.Add(100 * time.Millisecond)
	now = scrapeAt.Add(200 * time.Millisecond)

	updateEndpointScalars(epDL, scrapeAt, 0, 0, 0.10, map[string]float64{
		DefaultRealtimeComputeTokensTotalKey: 3500,
		DefaultCompletedRequestsTotalKey:     12,
	})
	snapPtr.Store(&attrloadsnapshot.LoadSnapshot{
		ObservedAt:   pushAt,
		StalenessTTL: 3 * time.Second,
		Sequence:     1,
		Present:      attrloadsnapshot.FieldRunningReqs | attrloadsnapshot.FieldWaitingReqs | attrloadsnapshot.FieldKVCacheUsage,
		RunningReqs:  2,
		WaitingReqs:  5,
		KVCacheUsage: 0.40,
	})
	p.CalibrateOnce()

	ec := (*p.liveEndpointsSnap.Load())[epDL.GetMetadata().ID]
	assert.Zero(t, ec.tokRateSamples.count, "future Slot-2 burst must not admit an idle Slot-1 wall-clock C_max window")
	assert.Zero(t, ec.reqRateSamples.count, "future Slot-2 burst must not admit an idle Slot-1 wall-clock R_req window")
}
