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
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

func makeTestEndpoint(name string, labels map[string]string) fwkdl.Endpoint {
	return fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:      k8stypes.NamespacedName{Namespace: "default", Name: name},
		Address: name + ":8000",
		Labels:  labels,
	}, nil)
}

func updateEndpointScalars(ep fwkdl.Endpoint, ts time.Time, waiting, running int, kv float64, custom map[string]float64) {
	u := fwkdl.NewScalarSampleUpdate(ep.GetMetrics().ScalarSamples, "test", ts, len(custom))
	u.Observe(fwkdl.ScalarFieldWaitingQueueSize, float64(waiting))
	u.Observe(fwkdl.ScalarFieldRunningRequestsSize, float64(running))
	u.Observe(fwkdl.ScalarFieldKVCacheUsagePercent, kv)
	for k, v := range custom {
		u.ObserveCustom(k, v)
	}
	ep.UpdateMetrics(&fwkdl.Metrics{
		WaitingQueueSize:    waiting,
		RunningRequestsSize: running,
		KVCacheUsagePercent: kv,
		UpdateTime:          ts,
		ScalarSamples:       u.Result(),
	})
}

func newTestProducer(t *testing.T, name string, cfg Config, tweak func(*resolvedConfig)) *Producer {
	t.Helper()
	resolved, err := cfg.resolve()
	require.NoError(t, err)
	if tweak != nil {
		tweak(&resolved)
	}
	return newProducerWithResolved(t.Context(), name, resolved)
}

func TestCalibratorExactBusyTimeAndFleetInheritance(t *testing.T) {
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	p := newTestProducer(t, "scl", Config{
		InitialPrefillThroughputTokPerSec: 10000,
	}, func(rc *resolvedConfig) {
		rc.minSamplesForCalibration = 3
	})
	p.nowFn = func() time.Time { return now }

	warmEP := makeTestEndpoint("prefill-warm", map[string]string{bylabel.RoleLabel: bylabel.RolePrefill})
	coldEP := makeTestEndpoint("prefill-cold", map[string]string{bylabel.RoleLabel: bylabel.RolePrefill})
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: warmEP}))
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: coldEP}))

	// 4 ticks on warmEP: 20,000 uncached tokens / 0.5s busy = 40,000 tok/s, 10 completed reqs / 0.5s busy = 20 req/s.
	for i := 0; i <= 4; i++ {
		now = now.Add(time.Second)
		updateEndpointScalars(warmEP, now, 0, 1, 0.2, map[string]float64{
			DefaultUncachedTokensTotalKey:    float64(i * 20000),
			DefaultBusyMicrosTotalKey:        float64(i * 500000),
			DefaultCompletedRequestsTotalKey: float64(i * 10),
		})
		updateEndpointScalars(coldEP, now, 0, 0, 0.1, nil)
		p.CalibrateOnce()
	}

	epMap := *p.liveEndpointsSnap.Load()
	warmSnap := epMap[warmEP.GetMetadata().ID].published.Load()
	coldSnap := epMap[coldEP.GetMetadata().ID].published.Load()
	require.NotNil(t, warmSnap)
	require.NotNil(t, coldSnap)

	assert.True(t, warmSnap.calibrated)
	assert.InDelta(t, 40000.0, warmSnap.cMaxTokPerSec, 1.0)
	assert.InDelta(t, 20.0, warmSnap.rReqPerSec, 0.1)

	// Cold pod inherits both fleet C_max P85 and fleet R_req P85.
	assert.False(t, coldSnap.calibrated)
	assert.InDelta(t, 40000.0, coldSnap.cMaxTokPerSec, 1.0)
	assert.InDelta(t, 20.0, coldSnap.rReqPerSec, 0.1)
}

func TestCalibratorFullCacheHitBurstCalibratesRequestRate(t *testing.T) {
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	p := newTestProducer(t, "scl", Config{}, func(rc *resolvedConfig) {
		rc.minSamplesForCalibration = 2
	})
	p.nowFn = func() time.Time { return now }

	ep := makeTestEndpoint("prefill-hit", nil)
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))

	// 100% cache hit burst: dTok == 0 while dBusyUs == 250,000 us (0.25s) and dReqs == 5 -> R_req = 20 req/s.
	for i := 0; i <= 2; i++ {
		now = now.Add(time.Second)
		updateEndpointScalars(ep, now, 0, 1, 0.2, map[string]float64{
			DefaultUncachedTokensTotalKey:    50000,
			DefaultBusyMicrosTotalKey:        float64(i * 250000),
			DefaultCompletedRequestsTotalKey: float64(i * 5),
		})
		p.CalibrateOnce()
	}

	snap := (*p.liveEndpointsSnap.Load())[ep.GetMetadata().ID].published.Load()
	require.NotNil(t, snap)
	assert.Equal(t, 2, snap.reqRateSamples)
	assert.InDelta(t, 20.0, snap.rReqPerSec, 0.1)
}

func TestCalibratorShortIntervalsAccumulateInsteadOfDropping(t *testing.T) {
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	p := newTestProducer(t, "scl", Config{}, func(rc *resolvedConfig) {
		rc.minSamplesForCalibration = 2
	})
	p.nowFn = func() time.Time { return now }

	epBusy := makeTestEndpoint("ep-busy", nil)
	epWall := makeTestEndpoint("ep-wall", nil)
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: epBusy}))
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: epWall}))

	updateEndpointScalars(epBusy, now, 1, 1, 0.2, map[string]float64{
		DefaultUncachedTokensTotalKey: 1000,
		DefaultBusyMicrosTotalKey:     10000,
	})
	updateEndpointScalars(epWall, now, 1, 1, 0.2, map[string]float64{
		DefaultRealtimeComputeTokensTotalKey: 1000,
	})
	p.CalibrateOnce()

	for i := 1; i <= 6; i++ {
		now = now.Add(30 * time.Millisecond)
		updateEndpointScalars(epBusy, now, 1, 1, 0.2, map[string]float64{
			DefaultUncachedTokensTotalKey: float64(1000 + i*16),
			DefaultBusyMicrosTotalKey:     float64(10000 + i*400),
		})
		updateEndpointScalars(epWall, now, 1, 1, 0.2, map[string]float64{
			DefaultRealtimeComputeTokensTotalKey: float64(1000 + i*900),
		})
		p.CalibrateOnce()
	}

	epMap := *p.liveEndpointsSnap.Load()
	busySnap := epMap[epBusy.GetMetadata().ID].published.Load()
	wallSnap := epMap[epWall.GetMetadata().ID].published.Load()
	require.NotNil(t, busySnap)
	require.NotNil(t, wallSnap)

	assert.True(t, busySnap.calibrated)
	assert.InDelta(t, 40000.0, busySnap.cMaxTokPerSec, 1.0)
	assert.True(t, wallSnap.calibrated)
	assert.InDelta(t, 30000.0, wallSnap.cMaxTokPerSec, 1.0)
}

func TestCalibratorAsymmetricCMaxStabilization(t *testing.T) {
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	p := newTestProducer(t, "scl", Config{}, func(rc *resolvedConfig) {
		rc.calibrationWindowSize = 3
		rc.minSamplesForCalibration = 2
	})
	p.nowFn = func() time.Time { return now }

	ep := makeTestEndpoint("prefill-asym", nil)
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))

	tok, busy := 0.0, 0.0
	updateEndpointScalars(ep, now, 0, 1, 0.2, map[string]float64{
		DefaultUncachedTokensTotalKey: tok,
		DefaultBusyMicrosTotalKey:     busy,
	})
	p.CalibrateOnce()

	for range 3 {
		now = now.Add(time.Second)
		tok += 40000
		busy += 1000000
		updateEndpointScalars(ep, now, 0, 1, 0.2, map[string]float64{
			DefaultUncachedTokensTotalKey: tok,
			DefaultBusyMicrosTotalKey:     busy,
		})
		p.CalibrateOnce()
	}
	snapPeak := (*p.liveEndpointsSnap.Load())[ep.GetMetadata().ID].published.Load()
	require.InDelta(t, 40000.0, snapPeak.cMaxTokPerSec, 1.0)

	for range 3 {
		now = now.Add(time.Second)
		tok += 10000
		busy += 1000000
		updateEndpointScalars(ep, now, 0, 1, 0.2, map[string]float64{
			DefaultUncachedTokensTotalKey: tok,
			DefaultBusyMicrosTotalKey:     busy,
		})
		p.CalibrateOnce()
	}
	snapAfterDrop := (*p.liveEndpointsSnap.Load())[ep.GetMetadata().ID].published.Load()
	assert.Greater(t, snapAfterDrop.cMaxTokPerSec, 30000.0)
	assert.InDelta(t, snapAfterDrop.cMaxTokPerSec, p.fleetSnap.Load().p85ThroughputTokPerSec, 1e-6)

	for range 5 {
		now = now.Add(time.Second)
		updateEndpointScalars(ep, now, 0, 0, 0.1, map[string]float64{
			DefaultUncachedTokensTotalKey: tok,
			DefaultBusyMicrosTotalKey:     busy,
		})
		p.CalibrateOnce()
	}
	snapAfterIdle := (*p.liveEndpointsSnap.Load())[ep.GetMetadata().ID].published.Load()
	assert.InDelta(t, snapAfterDrop.cMaxTokPerSec, snapAfterIdle.cMaxTokPerSec, 1e-6, "idle ticks must not decay C_max")

	for range 25 {
		now = now.Add(time.Second)
		tok += 10000
		busy += 1000000
		updateEndpointScalars(ep, now, 0, 1, 0.2, map[string]float64{
			DefaultUncachedTokensTotalKey: tok,
			DefaultBusyMicrosTotalKey:     busy,
		})
		p.CalibrateOnce()
	}
	snapConverged := (*p.liveEndpointsSnap.Load())[ep.GetMetadata().ID].published.Load()
	assert.InDelta(t, 10000.0, snapConverged.cMaxTokPerSec, 200.0)
}

func TestCalibratorExactBusySubMillisecondDoesNotMisalignRequestRate(t *testing.T) {
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	p := newTestProducer(t, "scl", Config{}, func(rc *resolvedConfig) {
		rc.minSamplesForCalibration = 1
	})
	p.nowFn = func() time.Time { return now }

	ep := makeTestEndpoint("prefill-subms", nil)
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))

	updateEndpointScalars(ep, now, 0, 1, 0.2, map[string]float64{
		DefaultUncachedTokensTotalKey:    0,
		DefaultBusyMicrosTotalKey:        0,
		DefaultCompletedRequestsTotalKey: 0,
	})
	p.CalibrateOnce()

	now = now.Add(500 * time.Millisecond)
	updateEndpointScalars(ep, now, 0, 1, 0.2, map[string]float64{
		DefaultUncachedTokensTotalKey:    128,
		DefaultBusyMicrosTotalKey:        600,
		DefaultCompletedRequestsTotalKey: 1,
	})
	p.CalibrateOnce()

	snapMid := (*p.liveEndpointsSnap.Load())[ep.GetMetadata().ID].published.Load()
	require.NotNil(t, snapMid)
	assert.Equal(t, 0, snapMid.reqRateSamples, "sub-ms busy tick must not emit wall-clock R_req sample")

	now = now.Add(500 * time.Millisecond)
	updateEndpointScalars(ep, now, 0, 1, 0.2, map[string]float64{
		DefaultUncachedTokensTotalKey:    256,
		DefaultBusyMicrosTotalKey:        1200,
		DefaultCompletedRequestsTotalKey: 2,
	})
	p.CalibrateOnce()

	snap := (*p.liveEndpointsSnap.Load())[ep.GetMetadata().ID].published.Load()
	require.NotNil(t, snap)
	assert.Equal(t, 1, snap.reqRateSamples)
	assert.InDelta(t, 2.0/0.0012, snap.rReqPerSec, 1.0)
}

func TestCalibratorVLLMWithoutPrefixCachingCalibratesFromPromptTokens(t *testing.T) {
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	p := newTestProducer(t, "scl", Config{}, func(rc *resolvedConfig) {
		rc.minSamplesForCalibration = 2
	})
	p.nowFn = func() time.Time { return now }

	ep := makeTestEndpoint("vllm-no-apc", nil)
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))

	for i := 0; i <= 2; i++ {
		now = now.Add(time.Second)
		updateEndpointScalars(ep, now, 1, 1, 0.3, map[string]float64{
			DefaultPromptTokensTotalKey: float64(10000 + i*15000),
		})
		p.CalibrateOnce()
	}

	snap := (*p.liveEndpointsSnap.Load())[ep.GetMetadata().ID].published.Load()
	require.NotNil(t, snap)
	assert.True(t, snap.calibrated)
	assert.InDelta(t, 15000.0, snap.cMaxTokPerSec, 1.0)
}

func TestCalibratorVLLMPromptCountersAndMissingCachedGuard(t *testing.T) {
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	p := newTestProducer(t, "scl", Config{}, func(rc *resolvedConfig) {
		rc.minSamplesForCalibration = 2
	})
	p.nowFn = func() time.Time { return now }

	ep := makeTestEndpoint("vllm-ep", nil)
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))

	updateEndpointScalars(ep, now, 1, 1, 0.3, map[string]float64{
		DefaultPromptTokensTotalKey:       100000,
		DefaultCachedPromptTokensTotalKey: 20000,
	})
	p.CalibrateOnce()

	now = now.Add(time.Second)
	updateEndpointScalars(ep, now, 1, 1, 0.3, map[string]float64{
		DefaultPromptTokensTotalKey:       125000,
		DefaultCachedPromptTokensTotalKey: 25000,
	})
	p.CalibrateOnce()

	now = now.Add(time.Second)
	updateEndpointScalars(ep, now, 1, 1, 0.3, map[string]float64{
		DefaultPromptTokensTotalKey: 135000,
	})
	p.CalibrateOnce()

	now = now.Add(time.Second)
	updateEndpointScalars(ep, now, 1, 1, 0.3, map[string]float64{
		DefaultPromptTokensTotalKey:       175000,
		DefaultCachedPromptTokensTotalKey: 35000,
	})
	p.CalibrateOnce()

	snap := (*p.liveEndpointsSnap.Load())[ep.GetMetadata().ID].published.Load()
	require.NotNil(t, snap)
	assert.True(t, snap.calibrated)
	assert.Equal(t, 2, snap.sampleCount)
	assert.InDelta(t, 20000.0, snap.cMaxTokPerSec, 1.0)
}

func TestCalibratorWallClockAntiDilutionGuards(t *testing.T) {
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	p := newTestProducer(t, "scl", Config{
		InitialPrefillThroughputTokPerSec: 10000,
	}, func(rc *resolvedConfig) {
		rc.minSamplesForCalibration = 3
		rc.bootstrapSaturatedThreshold = 4
		rc.kvCacheStarvationThreshold = 0.95
	})
	p.nowFn = func() time.Time { return now }

	ep := makeTestEndpoint("prefill-a", map[string]string{bylabel.RoleLabel: bylabel.RolePrefill})
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))

	tok := 0.0
	updateEndpointScalars(ep, now, 1, 1, 0.3, map[string]float64{
		DefaultRealtimeComputeTokensTotalKey:           tok,
		attrmetrics.SGLangPrefillBootstrapQueueReqsKey: 0,
	})
	p.CalibrateOnce()

	for range 3 {
		now = now.Add(time.Second)
		tok += 30000
		updateEndpointScalars(ep, now, 2, 1, 0.4, map[string]float64{
			DefaultRealtimeComputeTokensTotalKey:           tok,
			attrmetrics.SGLangPrefillBootstrapQueueReqsKey: 1,
		})
		p.CalibrateOnce()
	}

	now = now.Add(time.Second)
	tok += 2000
	updateEndpointScalars(ep, now, 3, 1, 0.97, map[string]float64{
		DefaultRealtimeComputeTokensTotalKey:           tok,
		attrmetrics.SGLangPrefillBootstrapQueueReqsKey: 0,
	})
	p.CalibrateOnce()

	now = now.Add(time.Second)
	tok += 2000
	updateEndpointScalars(ep, now, 3, 1, 0.4, map[string]float64{
		DefaultRealtimeComputeTokensTotalKey:           tok,
		attrmetrics.SGLangPrefillBootstrapQueueReqsKey: 6,
	})
	p.CalibrateOnce()

	now = now.Add(time.Second)
	tok += 1000
	updateEndpointScalars(ep, now, 0, 2, 0.2, map[string]float64{
		DefaultRealtimeComputeTokensTotalKey:           tok,
		attrmetrics.SGLangPrefillBootstrapQueueReqsKey: 0,
	})
	p.CalibrateOnce()

	now = now.Add(time.Second)
	tok += 1000
	updateEndpointScalars(ep, now, 0, 0, 0.2, map[string]float64{
		DefaultRealtimeComputeTokensTotalKey:           tok,
		attrmetrics.SGLangPrefillBootstrapQueueReqsKey: 0,
	})
	p.CalibrateOnce()

	snap := (*p.liveEndpointsSnap.Load())[ep.GetMetadata().ID].published.Load()
	require.NotNil(t, snap)
	assert.True(t, snap.calibrated)
	assert.Equal(t, 3, snap.sampleCount)
	assert.InDelta(t, 30000.0, snap.cMaxTokPerSec, 1.0)
}

func TestCalibratorCounterResetRecovery(t *testing.T) {
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	p := newTestProducer(t, "scl", Config{}, func(rc *resolvedConfig) {
		rc.minSamplesForCalibration = 2
	})
	p.nowFn = func() time.Time { return now }

	ep := makeTestEndpoint("prefill-restart", nil)
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))

	steps := []struct{ tok, busyUs float64 }{
		{100000, 5000000},
		{120000, 5500000},
		{5000, 100000},
		{25000, 600000},
	}
	for _, st := range steps {
		now = now.Add(time.Second)
		updateEndpointScalars(ep, now, 0, 1, 0.2, map[string]float64{
			DefaultUncachedTokensTotalKey: st.tok,
			DefaultBusyMicrosTotalKey:     st.busyUs,
		})
		p.CalibrateOnce()
	}

	snap := (*p.liveEndpointsSnap.Load())[ep.GetMetadata().ID].published.Load()
	require.NotNil(t, snap)
	assert.True(t, snap.calibrated)
	assert.Equal(t, 2, snap.sampleCount)
	assert.InDelta(t, 40000.0, snap.cMaxTokPerSec, 1.0)
}

func TestExtractEventDeleteAndRecreatedPodResetsState(t *testing.T) {
	p := newTestProducer(t, "scl", Config{}, func(rc *resolvedConfig) {
		rc.initialFixedOverheadMs = 40.0
	})

	oldEP := makeTestEndpoint("pod-recreated", nil)
	newEP := makeTestEndpoint("pod-recreated", nil)

	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: oldEP}))
	oldEC := (*p.liveEndpointsSnap.Load())[oldEP.GetMetadata().ID]
	oldEC.observeTPrepResidual(150.0, p.cfg)
	require.InDelta(t, 150.0, oldEC.loadTPrepMs(40.0), 1e-6)

	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: newEP}))
	newEC := (*p.liveEndpointsSnap.Load())[newEP.GetMetadata().ID]
	assert.NotSame(t, oldEC, newEC)
	assert.Same(t, newEP, newEC.endpoint)
	assert.InDelta(t, 40.0, newEC.loadTPrepMs(40.0), 1e-6, "recreated pod must not inherit stale T_prep")

	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: oldEP}))
	ec, exists := (*p.liveEndpointsSnap.Load())[newEP.GetMetadata().ID]
	require.True(t, exists)
	assert.Same(t, newEP, ec.endpoint)

	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: newEP}))
	_, exists = (*p.liveEndpointsSnap.Load())[newEP.GetMetadata().ID]
	assert.False(t, exists)
}
