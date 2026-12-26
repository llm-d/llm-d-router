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
	"context"
	"encoding/json"
	"fmt"
	"math"
	"sync"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	k8stypes "k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrlatency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/latency"
	attrloadsnapshot "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/loadsnapshot"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

func makeTokenizedRequest(reqID string, promptLen int, headers map[string]string) *fwksched.InferenceRequest {
	ids := make([]uint32, promptLen)
	for i := range ids {
		ids[i] = uint32(i + 1)
	}
	return &fwksched.InferenceRequest{
		RequestID: reqID,
		Headers:   headers,
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: fwkrequest.NewTokenizedRequest([][]uint32{ids}),
		},
	}
}

func toSchedEndpoint(ep fwkdl.Endpoint) fwksched.Endpoint {
	return fwksched.NewEndpoint(ep.GetMetadata(), ep.GetMetrics(), ep.GetAttributes())
}

type recordingRegistrar struct {
	regs []fwkdl.PendingRegistration
}

func (r *recordingRegistrar) Register(reg fwkdl.PendingRegistration) error {
	r.regs = append(r.regs, reg)
	return nil
}

func TestProduceAnalyticalPredictionRolePrefixAndReceivedTimestamp(t *testing.T) {
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	p := newTestProducer(t, "scl", Config{
		InitialPrefillThroughputTokPerSec: 10000,
		ThroughputSafetyFactor:            1.0,
		DefaultSLOTTFT:                    &metav1.Duration{Duration: 500 * time.Millisecond},
	}, nil)
	p.nowFn = func() time.Time { return now }

	// Prefill pod A: 1,000 waiting uncached tokens + 50% prefix hit on 2,000-token prompt -> 1,000 uncached req tokens.
	// Predicted TTFT = 50ms + (1000 + 1000)/10000 * 1000ms = 250ms.
	// With ReceivedTimestamp 100ms in the past: headroom = 500 - 100 - 250 = +150ms.
	prefillADL := makeTestEndpoint("prefill-a", map[string]string{bylabel.RoleLabel: bylabel.RolePrefill})
	updateEndpointScalars(prefillADL, now, 1, 1, 0.2, map[string]float64{
		DefaultWaitingUncachedTokensKey: 1000,
	})
	prefillA := toSchedEndpoint(prefillADL)
	fwkdl.NewSlot[*attrprefix.PrefixCacheMatchInfo](attrprefix.PrefixCacheMatchInfoDataKey).Put(
		prefillA,
		attrprefix.NewPrefixCacheMatchInfo(10, 20, 100),
	)

	// Prefill pod B: 8,000 waiting uncached tokens, 0 hit -> TTFT = 1050ms, headroom = 500 - 100 - 1050 = -650ms.
	prefillBDL := makeTestEndpoint("prefill-b", map[string]string{bylabel.RoleLabel: bylabel.RolePrefill})
	updateEndpointScalars(prefillBDL, now, 4, 1, 0.5, map[string]float64{
		DefaultWaitingUncachedTokensKey: 8000,
	})
	prefillB := toSchedEndpoint(prefillBDL)

	decodeOnlyDL := makeTestEndpoint("decode-a", map[string]string{bylabel.RoleLabel: bylabel.RoleDecode})
	updateEndpointScalars(decodeOnlyDL, now, 0, 2, 0.3, nil)
	decodeOnly := toSchedEndpoint(decodeOnlyDL)

	unscraped := toSchedEndpoint(makeTestEndpoint("prefill-cold", map[string]string{bylabel.RoleLabel: bylabel.RolePrefill}))

	req := makeTokenizedRequest("req-1", 2000, nil)
	req.ReceivedTimestamp = now.Add(-100 * time.Millisecond)

	candidates := []fwksched.Endpoint{prefillA, prefillB, decodeOnly, unscraped}
	require.NoError(t, p.Produce(t.Context(), req, candidates))

	key := p.latencyPredictionInfoDataKey

	rawA, ok := prefillA.Get(key)
	require.True(t, ok)
	infoA := rawA.(*attrlatency.LatencyPredictionInfo)
	assert.InDelta(t, 250.0, infoA.TTFT(), 1e-6)
	assert.InDelta(t, 150.0, infoA.TTFTHeadroom(), 1e-6)
	assert.True(t, infoA.TTFTValid())
	assert.True(t, infoA.TPOTValid())
	assert.Equal(t, 0.0, infoA.TPOTHeadroom())

	rawB, ok := prefillB.Get(key)
	require.True(t, ok)
	infoB := rawB.(*attrlatency.LatencyPredictionInfo)
	assert.InDelta(t, 1050.0, infoB.TTFT(), 1e-6)
	assert.InDelta(t, -650.0, infoB.TTFTHeadroom(), 1e-6)
	assert.False(t, infoB.TTFTValid())

	_, okDecode := decodeOnly.Get(key)
	assert.False(t, okDecode)
	_, okUnscraped := unscraped.Get(key)
	assert.False(t, okUnscraped)
}

func TestProduceScrapeAgeBacklogDecay(t *testing.T) {
	scrapeTime := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)

	t.Run("normal_decay_within_cap", func(t *testing.T) {
		now := scrapeTime.Add(500 * time.Millisecond)
		p := newTestProducer(t, "scl", Config{
			InitialPrefillThroughputTokPerSec: 10000,
			ThroughputSafetyFactor:            1.0,
		}, func(rc *resolvedConfig) {
			rc.initialFixedOverheadMs = 0
			rc.minFixedOverheadMs = 0
		})
		p.nowFn = func() time.Time { return now }

		epDL := makeTestEndpoint("prefill-decay", nil)
		updateEndpointScalars(epDL, scrapeTime, 8, 1, 0.3, map[string]float64{
			DefaultWaitingUncachedTokensKey: 8000,
		})
		ep := toSchedEndpoint(epDL)

		req := makeTokenizedRequest("req-decay", 1000, map[string]string{metadata.TTFTSLOHeaderKey: "500"})
		require.NoError(t, p.Produce(t.Context(), req, []fwksched.Endpoint{ep}))

		raw, ok := ep.Get(p.latencyPredictionInfoDataKey)
		require.True(t, ok)
		info := raw.(*attrlatency.LatencyPredictionInfo)
		assert.InDelta(t, 400.0, info.TTFT(), 1e-6)
		assert.True(t, info.TTFTValid())
	})

	t.Run("capped_on_multi_second_scrape_stall", func(t *testing.T) {
		now := scrapeTime.Add(8 * time.Second)
		p := newTestProducer(t, "scl", Config{
			CalibrationInterval:               &metav1.Duration{Duration: 500 * time.Millisecond},
			InitialPrefillThroughputTokPerSec: 10000,
			ThroughputSafetyFactor:            1.0,
		}, func(rc *resolvedConfig) {
			rc.initialFixedOverheadMs = 0
			rc.minFixedOverheadMs = 0
		})
		p.nowFn = func() time.Time { return now }

		epDL := makeTestEndpoint("prefill-stalled", nil)
		updateEndpointScalars(epDL, scrapeTime, 5, 1, 0.4, map[string]float64{
			DefaultWaitingUncachedTokensKey: 50000,
		})
		ep := toSchedEndpoint(epDL)

		require.NoError(t, p.Produce(t.Context(), makeTokenizedRequest("req-stalled", 1000, nil), []fwksched.Endpoint{ep}))
		raw, ok := ep.Get(p.latencyPredictionInfoDataKey)
		require.True(t, ok)
		info := raw.(*attrlatency.LatencyPredictionInfo)
		assert.InDelta(t, 4100.0, info.TTFT(), 1e-6)
	})

	t.Run("skipped_when_kv_starved_or_bootstrap_blocked", func(t *testing.T) {
		now := scrapeTime.Add(500 * time.Millisecond)
		p := newTestProducer(t, "scl", Config{
			InitialPrefillThroughputTokPerSec: 10000,
			ThroughputSafetyFactor:            1.0,
		}, func(rc *resolvedConfig) {
			rc.initialFixedOverheadMs = 0
			rc.minFixedOverheadMs = 0
		})
		p.nowFn = func() time.Time { return now }

		kvStarvedDL := makeTestEndpoint("prefill-kv", nil)
		updateEndpointScalars(kvStarvedDL, scrapeTime, 2, 1, 0.98, map[string]float64{
			DefaultWaitingUncachedTokensKey: 8000,
		})
		bootBlockedDL := makeTestEndpoint("prefill-boot", nil)
		updateEndpointScalars(bootBlockedDL, scrapeTime, 2, 1, 0.40, map[string]float64{
			DefaultWaitingUncachedTokensKey:                8000,
			attrmetrics.SGLangPrefillBootstrapQueueReqsKey: 5,
		})
		kvEP, bootEP := toSchedEndpoint(kvStarvedDL), toSchedEndpoint(bootBlockedDL)

		require.NoError(t, p.Produce(t.Context(), makeTokenizedRequest("req-blocked", 1000, nil), []fwksched.Endpoint{kvEP, bootEP}))
		for _, ep := range []fwksched.Endpoint{kvEP, bootEP} {
			raw, ok := ep.Get(p.latencyPredictionInfoDataKey)
			require.True(t, ok)
			info := raw.(*attrlatency.LatencyPredictionInfo)
			assert.InDelta(t, 900.0, info.TTFT(), 1e-6)
		}
	})
}

func TestFleetTPrepColdPodInheritanceWithoutDilution(t *testing.T) {
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	p := newTestProducer(t, "scl", Config{
		InitialPrefillThroughputTokPerSec: 10000,
		ThroughputSafetyFactor:            1.0,
	}, nil)
	p.nowFn = func() time.Time { return now }

	warmDL := makeTestEndpoint("prefill-warm", nil)
	updateEndpointScalars(warmDL, now, 0, 0, 0.1, map[string]float64{DefaultWaitingUncachedTokensKey: 0})
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: warmDL}))
	(*p.liveEndpointsSnap.Load())[warmDL.GetMetadata().ID].observeTPrepResidual(180.0, p.cfg)

	coldDLs := make([]fwkdl.Endpoint, 0, 5)
	for i := range 5 {
		coldDL := makeTestEndpoint(fmt.Sprintf("prefill-cold-%d", i), nil)
		updateEndpointScalars(coldDL, now, 0, 0, 0.1, map[string]float64{DefaultWaitingUncachedTokensKey: 0})
		require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: coldDL}))
		coldDLs = append(coldDLs, coldDL)
	}

	p.CalibrateOnce()
	assert.InDelta(t, 180.0, p.fleetSnap.Load().medianFixedOverheadMs, 1e-6)

	coldEP := toSchedEndpoint(coldDLs[0])
	require.NoError(t, p.Produce(t.Context(), makeTokenizedRequest("req-cold", 1000, nil), []fwksched.Endpoint{coldEP}))
	raw, ok := coldEP.Get(p.latencyPredictionInfoDataKey)
	require.True(t, ok)
	info := raw.(*attrlatency.LatencyPredictionInfo)
	assert.InDelta(t, 280.0, info.TTFT(), 1e-6)
}

func TestProduceDualBottleneckRequestRateQueue(t *testing.T) {
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	p := newTestProducer(t, "scl", Config{
		InitialPrefillThroughputTokPerSec: 100000,
		ThroughputSafetyFactor:            1.0,
		DefaultSLOTTFT:                    &metav1.Duration{Duration: 500 * time.Millisecond},
	}, func(rc *resolvedConfig) {
		rc.minSamplesForCalibration = 2
		rc.initialFixedOverheadMs = 0
		rc.minFixedOverheadMs = 0
	})
	p.nowFn = func() time.Time { return now }

	epDL := makeTestEndpoint("prefill-short-burst", map[string]string{bylabel.RoleLabel: bylabel.RolePrefill})
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: epDL}))

	for i := 0; i <= 2; i++ {
		now = now.Add(time.Second)
		updateEndpointScalars(epDL, now, 1, 1, 0.2, map[string]float64{
			DefaultUncachedTokensTotalKey:    float64(i * 100000),
			DefaultBusyMicrosTotalKey:        float64(i * 1000000),
			DefaultCompletedRequestsTotalKey: float64(i * 10),
		})
		p.CalibrateOnce()
	}

	updateEndpointScalars(epDL, now, 10, 1, 0.2, map[string]float64{
		DefaultWaitingUncachedTokensKey: 500,
	})
	ep := toSchedEndpoint(epDL)

	req := makeTokenizedRequest("req-short", 1000, nil)
	require.NoError(t, p.Produce(t.Context(), req, []fwksched.Endpoint{ep}))

	raw, ok := ep.Get(p.latencyPredictionInfoDataKey)
	require.True(t, ok)
	info := raw.(*attrlatency.LatencyPredictionInfo)
	assert.InDelta(t, 1010.0, info.TTFT(), 1.0)
	assert.False(t, info.TTFTValid())
}

func TestProduceInFlightBlindWindowComplement(t *testing.T) {
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)

	t.Run("disabled_by_default", func(t *testing.T) {
		p := newTestProducer(t, "scl-default", Config{
			InitialPrefillThroughputTokPerSec: 10000,
			ThroughputSafetyFactor:            1.0,
		}, func(rc *resolvedConfig) {
			rc.initialFixedOverheadMs = 0
			rc.minFixedOverheadMs = 0
		})
		p.nowFn = func() time.Time { return now }

		assert.NotContains(t, p.Consumes().Optional, attrconcurrency.InFlightLoadDataKey)

		epDL := makeTestEndpoint("vllm-ep", nil)
		updateEndpointScalars(epDL, now, 0, 1, 0.25, nil)
		ep := toSchedEndpoint(epDL)
		fwkdl.NewSlot[*attrconcurrency.InFlightLoad](attrconcurrency.InFlightLoadDataKey).Put(ep, &attrconcurrency.InFlightLoad{
			Tokens:   4000,
			Requests: 2,
		})

		req := makeTokenizedRequest("req-default", 1000, map[string]string{metadata.TTFTSLOHeaderKey: "400"})
		require.NoError(t, p.Produce(t.Context(), req, []fwksched.Endpoint{ep}))

		raw, ok := ep.Get(p.latencyPredictionInfoDataKey)
		require.True(t, ok)
		info := raw.(*attrlatency.LatencyPredictionInfo)
		assert.InDelta(t, 100.0, info.TTFT(), 1e-6)
		assert.True(t, info.TTFTValid())
	})

	t.Run("enabled_applies_uniformly_across_vllm_and_sglang_loads", func(t *testing.T) {
		p := newTestProducer(t, "scl-blind", Config{
			InitialPrefillThroughputTokPerSec: 10000,
			ThroughputSafetyFactor:            1.0,
			InFlightBlindWindowWeight:         1.0,
		}, func(rc *resolvedConfig) {
			rc.initialFixedOverheadMs = 0
			rc.minFixedOverheadMs = 0
		})
		p.nowFn = func() time.Time { return now }

		assert.Contains(t, p.Consumes().Optional, attrconcurrency.InFlightLoadDataKey)

		vllmDL := makeTestEndpoint("vllm-ep", nil)
		updateEndpointScalars(vllmDL, now, 0, 1, 0.25, nil)
		vllmEP := toSchedEndpoint(vllmDL)
		fwkdl.NewSlot[*attrconcurrency.InFlightLoad](attrconcurrency.InFlightLoadDataKey).Put(vllmEP, &attrconcurrency.InFlightLoad{
			Tokens:   4000,
			Requests: 2,
		})

		sglangDL := makeTestEndpoint("sglang-ep", nil)
		updateEndpointScalars(sglangDL, now, 0, 1, 0.25, map[string]float64{
			DefaultWaitingUncachedTokensKey: 500,
		})
		sglangEP := toSchedEndpoint(sglangDL)
		fwkdl.NewSlot[*attrconcurrency.InFlightLoad](attrconcurrency.InFlightLoadDataKey).Put(sglangEP, &attrconcurrency.InFlightLoad{
			Tokens:   4000,
			Requests: 2,
		})

		req := makeTokenizedRequest("req-blind", 1000, map[string]string{metadata.TTFTSLOHeaderKey: "400"})
		require.NoError(t, p.Produce(t.Context(), req, []fwksched.Endpoint{vllmEP, sglangEP}))

		for _, ep := range []fwksched.Endpoint{vllmEP, sglangEP} {
			raw, ok := ep.Get(p.latencyPredictionInfoDataKey)
			require.True(t, ok)
			info := raw.(*attrlatency.LatencyPredictionInfo)
			assert.InDelta(t, 500.0, info.TTFT(), 1e-6)
			assert.False(t, info.TTFTValid())
			assert.Equal(t, 2, info.DispatchedRequestCount())
		}
	})
}

func TestProduceSkipsStaleTelemetry(t *testing.T) {
	now := time.Date(2026, 6, 1, 12, 0, 30, 0, time.UTC)
	p, err := NewProducer(t.Context(), "scl", Config{
		MaxTelemetryAge: &metav1.Duration{Duration: 5 * time.Second},
	})
	require.NoError(t, err)
	p.nowFn = func() time.Time { return now }

	staleEP := makeTestEndpoint("stale-ep", nil)
	updateEndpointScalars(staleEP, now.Add(-10*time.Second), 0, 1, 0.2, nil)
	ep := toSchedEndpoint(staleEP)

	require.NoError(t, p.Produce(t.Context(), makeTokenizedRequest("req-stale", 512, nil), []fwksched.Endpoint{ep}))
	_, ok := ep.Get(p.latencyPredictionInfoDataKey)
	assert.False(t, ok)
}

func TestResponseBodyTPrepLowQueueGuardEMAAndNonStreaming(t *testing.T) {
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	p := newTestProducer(t, "scl", Config{
		InitialPrefillThroughputTokPerSec: 10000,
		ThroughputSafetyFactor:            1.0,
	}, func(rc *resolvedConfig) {
		rc.fixedOverheadEMAAlpha = 0.5
	})
	p.nowFn = func() time.Time { return now }

	epDL := makeTestEndpoint("prefill-a", nil)
	updateEndpointScalars(epDL, now, 0, 0, 0.1, map[string]float64{
		DefaultWaitingUncachedTokensKey: 0,
	})
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: epDL}))
	ep := toSchedEndpoint(epDL)
	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{ep}}},
	}

	assert.True(t, p.ResponseBodyEndOfStreamOnly())

	// Request 1 (unqueued, streaming): queueComputeMs = 100ms, observed = 220ms -> initializes T_prep = 120ms.
	req1 := makeTokenizedRequest("req-1", 1000, nil)
	require.NoError(t, p.Produce(t.Context(), req1, []fwksched.Endpoint{ep}))
	require.NoError(t, p.PreRequest(t.Context(), req1, res))
	_, estErr := fwkplugin.ReadPluginStateKey[produceEstimates](p.pluginState, req1.RequestID, produceEstimatesStateKey)
	assert.Error(t, estErr)

	firstTok1 := now.Add(220 * time.Millisecond)
	now = now.Add(500 * time.Millisecond)
	// Non-EOS callbacks are ignored; TTFT uses synchronous FirstTokenTimestamp at EOS.
	p.ResponseBody(t.Context(), req1, &fwkrh.Response{StartOfStream: true, EndOfStream: false}, ep.GetMetadata())
	p.ResponseBody(t.Context(), req1, &fwkrh.Response{
		EndOfStream:         true,
		Streaming:           true,
		FirstTokenTimestamp: firstTok1,
		Headers:             map[string]string{reqcommon.PseudoHeaderStatus: "200"},
	}, ep.GetMetadata())
	_, dispErr := fwkplugin.ReadPluginStateKey[*dispatchInfo](p.pluginState, req1.RequestID, dispatchStateKey)
	assert.Error(t, dispErr)

	ec := (*p.liveEndpointsSnap.Load())[ep.GetMetadata().ID]
	assert.Equal(t, int64(1), ec.tPrepObsCount.Load())
	assert.InDelta(t, 120.0, ec.loadTPrepMs(50.0), 1e-6)

	// Request 2 (unqueued, single-chunk streaming): residual = 160ms -> EMA(0.5) = 140ms.
	updateEndpointScalars(epDL, now, 0, 0, 0.1, map[string]float64{DefaultWaitingUncachedTokensKey: 0})
	ep = toSchedEndpoint(epDL)
	res.ProfileResults["default"].TargetEndpoints = []fwksched.Endpoint{ep}
	req2 := makeTokenizedRequest("req-2", 1000, nil)
	require.NoError(t, p.Produce(t.Context(), req2, []fwksched.Endpoint{ep}))
	require.NoError(t, p.PreRequest(t.Context(), req2, res))
	firstTok2 := now.Add(260 * time.Millisecond)
	now = firstTok2
	p.ResponseBody(t.Context(), req2, &fwkrh.Response{
		StartOfStream:       true,
		EndOfStream:         true,
		Streaming:           true,
		FirstTokenTimestamp: firstTok2,
		Headers:             map[string]string{reqcommon.PseudoHeaderStatus: "200"},
	}, ep.GetMetadata())
	assert.Equal(t, int64(2), ec.tPrepObsCount.Load())
	assert.InDelta(t, 140.0, ec.loadTPrepMs(50.0), 1e-6)

	// Request 2b (non-2xx fast error / SSE merged error): must NOT contaminate T_prep.
	updateEndpointScalars(epDL, now, 0, 0, 0.1, map[string]float64{DefaultWaitingUncachedTokensKey: 0})
	ep = toSchedEndpoint(epDL)
	res.ProfileResults["default"].TargetEndpoints = []fwksched.Endpoint{ep}
	reqErr := makeTokenizedRequest("req-429", 1000, nil)
	require.NoError(t, p.Produce(t.Context(), reqErr, []fwksched.Endpoint{ep}))
	require.NoError(t, p.PreRequest(t.Context(), reqErr, res))
	firstTokErr := now.Add(2 * time.Millisecond)
	now = firstTokErr
	p.ResponseBody(t.Context(), reqErr, &fwkrh.Response{
		EndOfStream:         true,
		Streaming:           true,
		FirstTokenTimestamp: firstTokErr,
		Headers:             map[string]string{reqcommon.PseudoHeaderStatus: "429"},
	}, ep.GetMetadata())
	assert.Equal(t, int64(2), ec.tPrepObsCount.Load())
	assert.InDelta(t, 140.0, ec.loadTPrepMs(50.0), 1e-6)

	// Request 2c (gRPC trailer error merged at EOS): must NOT contaminate T_prep.
	reqGRPC := makeTokenizedRequest("req-grpc-err", 1000, nil)
	require.NoError(t, p.Produce(t.Context(), reqGRPC, []fwksched.Endpoint{ep}))
	require.NoError(t, p.PreRequest(t.Context(), reqGRPC, res))
	firstTokGRPC := now.Add(5 * time.Millisecond)
	now = firstTokGRPC
	p.ResponseBody(t.Context(), reqGRPC, &fwkrh.Response{
		EndOfStream:         true,
		Streaming:           true,
		FirstTokenTimestamp: firstTokGRPC,
		Headers: map[string]string{
			reqcommon.PseudoHeaderStatus: "200",
			grpcframe.HeaderStatus:       "14",
		},
	}, ep.GetMetadata())
	assert.Equal(t, int64(2), ec.tPrepObsCount.Load())
	assert.InDelta(t, 140.0, ec.loadTPrepMs(50.0), 1e-6)

	// Request 3 (non-streaming): must NOT update T_prep.
	updateEndpointScalars(epDL, now, 0, 0, 0.1, map[string]float64{DefaultWaitingUncachedTokensKey: 0})
	ep = toSchedEndpoint(epDL)
	res.ProfileResults["default"].TargetEndpoints = []fwksched.Endpoint{ep}
	req3 := makeTokenizedRequest("req-3", 1000, nil)
	require.NoError(t, p.Produce(t.Context(), req3, []fwksched.Endpoint{ep}))
	require.NoError(t, p.PreRequest(t.Context(), req3, res))
	firstTok3 := now.Add(900 * time.Millisecond)
	now = firstTok3
	p.ResponseBody(t.Context(), req3, &fwkrh.Response{
		StartOfStream:       true,
		EndOfStream:         true,
		Streaming:           false,
		FirstTokenTimestamp: firstTok3,
	}, ep.GetMetadata())
	assert.Equal(t, int64(2), ec.tPrepObsCount.Load())

	// Request 4 (queued: waitingReqs > 0): must NOT contaminate T_prep.
	updateEndpointScalars(epDL, now, 5, 1, 0.5, map[string]float64{DefaultWaitingUncachedTokensKey: 4000})
	ep = toSchedEndpoint(epDL)
	res.ProfileResults["default"].TargetEndpoints = []fwksched.Endpoint{ep}
	req4 := makeTokenizedRequest("req-4", 1000, nil)
	require.NoError(t, p.Produce(t.Context(), req4, []fwksched.Endpoint{ep}))
	require.NoError(t, p.PreRequest(t.Context(), req4, res))
	firstTok4 := now.Add(1500 * time.Millisecond)
	now = firstTok4
	p.ResponseBody(t.Context(), req4, &fwkrh.Response{
		EndOfStream:         true,
		Streaming:           true,
		FirstTokenTimestamp: firstTok4,
		Headers:             map[string]string{reqcommon.PseudoHeaderStatus: "200"},
	}, ep.GetMetadata())
	assert.Equal(t, int64(2), ec.tPrepObsCount.Load())
	assert.InDelta(t, 140.0, ec.loadTPrepMs(50.0), 1e-6)

	// Request 5 (PreRequest target absent from Produce estimates): must NOT write dispatchInfo.
	req5 := makeTokenizedRequest("req-miss", 1000, nil)
	require.NoError(t, p.PreRequest(t.Context(), req5, res))
	firstTok5 := now.Add(1800 * time.Millisecond)
	now = firstTok5
	p.ResponseBody(t.Context(), req5, &fwkrh.Response{
		EndOfStream:         true,
		Streaming:           true,
		FirstTokenTimestamp: firstTok5,
	}, ep.GetMetadata())
	assert.Equal(t, int64(2), ec.tPrepObsCount.Load())
	assert.InDelta(t, 140.0, ec.loadTPrepMs(50.0), 1e-6)

	rawState, err := p.DumpState()
	require.NoError(t, err)
	var state producerDebugState
	require.NoError(t, json.Unmarshal(rawState, &state))
	assert.Equal(t, 1, state.TotalEndpoints)
}

func TestRequestAbandonedReleasesPluginState(t *testing.T) {
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	p, err := NewProducer(t.Context(), "scl", Config{})
	require.NoError(t, err)
	p.nowFn = func() time.Time { return now }

	epDL := makeTestEndpoint("prefill-a", nil)
	updateEndpointScalars(epDL, now, 0, 0, 0.1, nil)
	ep := toSchedEndpoint(epDL)

	req := makeTokenizedRequest("req-abandoned", 512, nil)
	require.NoError(t, p.Produce(t.Context(), req, []fwksched.Endpoint{ep}))
	_, err = fwkplugin.ReadPluginStateKey[produceEstimates](p.pluginState, req.RequestID, produceEstimatesStateKey)
	require.NoError(t, err)

	p.RequestAbandoned(t.Context(), req)
	_, err = fwkplugin.ReadPluginStateKey[produceEstimates](p.pluginState, req.RequestID, produceEstimatesStateKey)
	assert.Error(t, err)
}

func TestConcurrentLifecycleCalibrationAndRequestHotPath(t *testing.T) {
	p := newTestProducer(t, "scl-race", Config{
		DefaultSLOTTFT: &metav1.Duration{Duration: time.Second},
	}, func(rc *resolvedConfig) {
		rc.minSamplesForCalibration = 2
	})

	var wg sync.WaitGroup
	ctx := t.Context()

	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := range 60 {
			ep := makeTestEndpoint(fmt.Sprintf("pod-%d", i%4), map[string]string{bylabel.RoleLabel: bylabel.RolePrefill})
			updateEndpointScalars(ep, time.Now(), i%3, 1, 0.3, map[string]float64{
				DefaultWaitingUncachedTokensKey:  float64((i % 5) * 256),
				DefaultUncachedTokensTotalKey:    float64(i * 5000),
				DefaultBusyMicrosTotalKey:        float64(i * 250000),
				DefaultCompletedRequestsTotalKey: float64(i * 2),
			})
			_ = p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep})
			if i%5 == 0 {
				_ = p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: ep})
			}
		}
	}()

	wg.Add(1)
	go func() {
		defer wg.Done()
		for range 60 {
			p.CalibrateOnce()
			_, _ = p.DumpState()
		}
	}()

	for g := range 4 {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			for i := range 50 {
				epDL := makeTestEndpoint(fmt.Sprintf("pod-%d", i%4), map[string]string{bylabel.RoleLabel: bylabel.RolePrefill})
				updateEndpointScalars(epDL, time.Now(), 0, 1, 0.2, map[string]float64{DefaultWaitingUncachedTokensKey: 512})
				ep := toSchedEndpoint(epDL)
				req := makeTokenizedRequest(fmt.Sprintf("w%d-r%d", worker, i), 512, nil)
				_ = p.Produce(ctx, req, []fwksched.Endpoint{ep})
				if i%3 == 0 {
					p.RequestAbandoned(ctx, req)
					continue
				}
				res := &fwksched.SchedulingResult{
					PrimaryProfileName: "default",
					ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{ep}}},
				}
				_ = p.PreRequest(ctx, req, res)
				p.ResponseBody(ctx, req, &fwkrh.Response{
					EndOfStream:         true,
					Streaming:           true,
					FirstTokenTimestamp: time.Now().Add(50 * time.Millisecond),
				}, ep.GetMetadata())
			}
		}(g)
	}

	wg.Wait()
}

func TestProduceRespectsCancelledContext(t *testing.T) {
	p, err := NewProducer(t.Context(), "scl", Config{})
	require.NoError(t, err)

	epDL := makeTestEndpoint("prefill-a", nil)
	updateEndpointScalars(epDL, time.Now(), 0, 0, 0.1, nil)
	ep := toSchedEndpoint(epDL)

	ctx, cancel := context.WithCancel(t.Context())
	cancel()

	err = p.Produce(ctx, makeTokenizedRequest("req-cancelled", 512, nil), []fwksched.Endpoint{ep})
	require.ErrorIs(t, err, context.Canceled)
	_, ok := ep.Get(p.latencyPredictionInfoDataKey)
	assert.False(t, ok)
}

func TestFactoryProducesConsumesRegisterDependenciesAndMetrics(t *testing.T) {
	reg := prometheus.NewRegistry()
	handle := fwkplugin.NewEppHandle(t.Context(), nil, fwkplugin.WithMetricsRecorder(reg))

	raw := json.RawMessage(`{"defaultSLOTTFT":"1500ms","calibrationInterval":"1s"}`)
	pl, err := Factory("my-scl", fwkplugin.StrictDecoder(raw), handle)
	require.NoError(t, err)
	p, ok := pl.(*Producer)
	require.True(t, ok)

	assert.Equal(t, fwkplugin.TypedName{Type: PluginType, Name: "my-scl"}, p.TypedName())
	assert.Contains(t, p.Produces(), attrlatency.LatencyPredictionInfoDataKey.WithNonEmptyProducerName("my-scl"))

	deps := p.Consumes()
	assert.Contains(t, deps.Required, tokenproducer.TokenizedPromptDataKey)
	assert.Contains(t, deps.Optional, attrprefix.PrefixCacheMatchInfoDataKey)
	assert.Contains(t, deps.Optional, attrloadsnapshot.LoadSnapshotDataKey)
	assert.NotContains(t, deps.Optional, attrconcurrency.InFlightLoadDataKey)

	registrar := &recordingRegistrar{}
	require.NoError(t, p.RegisterDependencies(registrar))
	require.Len(t, registrar.regs, 1)
	assert.Equal(t, sourcenotifications.EndpointNotificationSourceType, registrar.regs[0].SourceType)
	assert.Same(t, p, registrar.regs[0].Extractor)

	_, err = Factory("my-scl-2", fwkplugin.StrictDecoder(raw), handle)
	require.NoError(t, err)

	p.CalibrateOnce()
	families, err := reg.Gather()
	require.NoError(t, err)
	names := make(map[string]bool, len(families))
	for _, mf := range families {
		names[mf.GetName()] = true
	}
	assert.True(t, names["llm_d_epp_self_calibrating_latency_fleet_throughput_tokens_per_second"])
	assert.True(t, names["llm_d_epp_self_calibrating_latency_fleet_request_rate_per_second"])
	assert.True(t, names["llm_d_epp_self_calibrating_latency_fleet_fixed_overhead_seconds"])
	assert.True(t, names["llm_d_epp_self_calibrating_latency_calibrated_endpoints_ratio"])
}

func TestConfigValidationAndNoSLORanking(t *testing.T) {
	invalidConfigs := []struct {
		name string
		cfg  Config
	}{
		{name: "safety_factor_above_one", cfg: Config{ThroughputSafetyFactor: 1.5}},
		{name: "initial_throughput_below_min", cfg: Config{InitialPrefillThroughputTokPerSec: 100}},
		{name: "inflight_weight_above_one", cfg: Config{InFlightBlindWindowWeight: 1.5}},
		{name: "negative_default_slo", cfg: Config{DefaultSLOTTFT: &metav1.Duration{Duration: -time.Second}}},
	}
	for _, tc := range invalidConfigs {
		t.Run(tc.name, func(t *testing.T) {
			_, err := NewProducer(t.Context(), "invalid", tc.cfg)
			require.Error(t, err)
		})
	}

	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	p := newTestProducer(t, "no-slo", Config{
		InitialPrefillThroughputTokPerSec: 10000,
		ThroughputSafetyFactor:            1.0,
	}, nil)
	p.nowFn = func() time.Time { return now }

	ep1DL := makeTestEndpoint("ep-1", nil)
	updateEndpointScalars(ep1DL, now, 0, 0, 0.1, map[string]float64{DefaultWaitingUncachedTokensKey: 500})
	ep2DL := makeTestEndpoint("ep-2", nil)
	updateEndpointScalars(ep2DL, now, 2, 1, 0.3, map[string]float64{DefaultWaitingUncachedTokensKey: 5000})
	ep1, ep2 := toSchedEndpoint(ep1DL), toSchedEndpoint(ep2DL)

	require.NoError(t, p.Produce(t.Context(), makeTokenizedRequest("req-no-slo", 1000, nil), []fwksched.Endpoint{ep1, ep2}))
	raw1, ok1 := ep1.Get(p.latencyPredictionInfoDataKey)
	raw2, ok2 := ep2.Get(p.latencyPredictionInfoDataKey)
	require.True(t, ok1 && ok2)
	info1 := raw1.(*attrlatency.LatencyPredictionInfo)
	info2 := raw2.(*attrlatency.LatencyPredictionInfo)
	assert.False(t, info1.TTFTValid())
	assert.Greater(t, info1.TTFTHeadroom(), info2.TTFTHeadroom())
}

func TestProduceDispatchedCountNaNAndDumpStateExcludesDecode(t *testing.T) {
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	p := newTestProducer(t, "guards", Config{
		InitialPrefillThroughputTokPerSec: 10000,
		ThroughputSafetyFactor:            1.0,
		InFlightBlindWindowWeight:         1.0,
	}, nil)
	p.nowFn = func() time.Time { return now }

	// 1) Stalled endpoint with running=0, waiting=20, bootstrap=3 must NOT report
	// DispatchedRequestCount=0 (which latency-scorer treats as idle), and NaN
	// custom scalar samples must be ignored rather than propagating NaN TTFT.
	stalledDL := makeTestEndpoint("prefill-stalled", map[string]string{bylabel.RoleLabel: bylabel.RolePrefill})
	updateEndpointScalars(stalledDL, now, 20, 0, 0.96, map[string]float64{
		DefaultWaitingUncachedTokensKey:                math.NaN(),
		attrmetrics.SGLangPrefillBootstrapQueueReqsKey: 3,
	})
	decodeDL := makeTestEndpoint("decode-only", map[string]string{bylabel.RoleLabel: bylabel.RoleDecode})
	updateEndpointScalars(decodeDL, now, 0, 4, 0.2, nil)
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: stalledDL}))
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: decodeDL}))

	stalledEP := toSchedEndpoint(stalledDL)
	require.NoError(t, p.Produce(t.Context(), makeTokenizedRequest("req-stalled", 1000, nil), []fwksched.Endpoint{stalledEP}))
	raw, ok := stalledEP.Get(p.latencyPredictionInfoDataKey)
	require.True(t, ok)
	info := raw.(*attrlatency.LatencyPredictionInfo)
	assert.False(t, math.IsNaN(info.TTFT()))
	assert.Equal(t, 23, info.DispatchedRequestCount())

	// 2) DumpState must exclude decode-only endpoints.
	rawDump, err := p.DumpState()
	require.NoError(t, err)
	assert.Contains(t, string(rawDump), "prefill-stalled")
	assert.NotContains(t, string(rawDump), "decode-only")

	// 3) Blind-window InFlightLoad burst with waitingReqs=0 has queueWaitSec > 0
	// and must NOT contaminate T_prep.
	burstDL := makeTestEndpoint("prefill-burst", map[string]string{bylabel.RoleLabel: bylabel.RolePrefill})
	updateEndpointScalars(burstDL, now, 0, 1, 0.2, nil)
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: burstDL}))
	burstEP := toSchedEndpoint(burstDL)
	fwkdl.NewSlot[*attrconcurrency.InFlightLoad](attrconcurrency.InFlightLoadDataKey).Put(burstEP, &attrconcurrency.InFlightLoad{
		Tokens:   5000,
		Requests: 2,
	})
	burstReq := makeTokenizedRequest("req-burst", 1000, nil)
	require.NoError(t, p.Produce(t.Context(), burstReq, []fwksched.Endpoint{burstEP}))
	require.NoError(t, p.PreRequest(t.Context(), burstReq, &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{burstEP}},
		},
	}))
	p.ResponseBody(t.Context(), burstReq, &fwkrh.Response{
		EndOfStream:         true,
		Streaming:           true,
		FirstTokenTimestamp: now.Add(900 * time.Millisecond),
		Headers:             map[string]string{reqcommon.PseudoHeaderStatus: "200"},
	}, burstDL.GetMetadata())

	ec := (*p.liveEndpointsSnap.Load())[burstDL.GetMetadata().ID]
	assert.Zero(t, ec.tPrepObsCount.Load())
}

func TestBlockedEndpointSkipsTPrepAndClampsExtremeBootstrapQueue(t *testing.T) {
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	p := newTestProducer(t, "scl", Config{
		InitialPrefillThroughputTokPerSec: 10000,
		ThroughputSafetyFactor:            1.0,
	}, nil)
	p.nowFn = func() time.Time { return now }

	// 1) KV-starved endpoint with waitingReqs=0 and backlog=0 must NOT update T_prep.
	kvDL := makeTestEndpoint("prefill-kv-blocked", map[string]string{bylabel.RoleLabel: bylabel.RolePrefill})
	updateEndpointScalars(kvDL, now, 0, 1, 0.98, map[string]float64{
		DefaultWaitingUncachedTokensKey: 0,
	})
	// 2) Bootstrap-saturated endpoint with huge float64 (1e20) must clamp to MaxInt32
	// rather than overflowing to MinInt64, stay blocked, and NOT update T_prep.
	bootDL := makeTestEndpoint("prefill-boot-overflow", map[string]string{bylabel.RoleLabel: bylabel.RolePrefill})
	updateEndpointScalars(bootDL, now, 0, 1, 0.30, map[string]float64{
		DefaultWaitingUncachedTokensKey:                0,
		attrmetrics.SGLangPrefillBootstrapQueueReqsKey: 1e20,
	})
	// 3) Negative bootstrapQueueReqs must clamp cleanly to 0.
	negDL := makeTestEndpoint("prefill-boot-neg", map[string]string{bylabel.RoleLabel: bylabel.RolePrefill})
	updateEndpointScalars(negDL, now, 0, 1, 0.30, map[string]float64{
		DefaultWaitingUncachedTokensKey:                0,
		attrmetrics.SGLangPrefillBootstrapQueueReqsKey: -5,
	})

	for _, dl := range []fwkdl.Endpoint{kvDL, bootDL, negDL} {
		require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: dl}))
	}

	// Verify extreme float clamping in telemetry directly.
	bootTel := readEndpointTelemetry(bootDL.GetMetrics(), nil, now, p.cfg)
	assert.True(t, bootTel.hasBootstrapQueue)
	assert.Equal(t, math.MaxInt32, bootTel.bootstrapQueueReqs)
	assert.True(t, p.isEndpointBlocked(bootTel))

	negTel := readEndpointTelemetry(negDL.GetMetrics(), nil, now, p.cfg)
	assert.True(t, negTel.hasBootstrapQueue)
	assert.Equal(t, 0, negTel.bootstrapQueueReqs)
	assert.False(t, p.isEndpointBlocked(negTel))

	// Dispatch slow streaming responses to both blocked endpoints: neither may contaminate T_prep.
	for i, dl := range []fwkdl.Endpoint{kvDL, bootDL} {
		ep := toSchedEndpoint(dl)
		req := makeTokenizedRequest(fmt.Sprintf("req-blocked-%d", i), 1000, nil)
		p.nowFn = func() time.Time { return now }
		require.NoError(t, p.Produce(t.Context(), req, []fwksched.Endpoint{ep}))
		require.NoError(t, p.PreRequest(t.Context(), req, &fwksched.SchedulingResult{
			PrimaryProfileName: "default",
			ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{ep}}},
		}))
		p.ResponseBody(t.Context(), req, &fwkrh.Response{
			EndOfStream:         true,
			Streaming:           true,
			FirstTokenTimestamp: now.Add(2500 * time.Millisecond),
			Headers:             map[string]string{reqcommon.PseudoHeaderStatus: "200"},
		}, dl.GetMetadata())

		ec := (*p.liveEndpointsSnap.Load())[dl.GetMetadata().ID]
		assert.Zero(t, ec.tPrepObsCount.Load(), "blocked endpoint %s must not update T_prep", dl.GetMetadata().ID.Name)
	}
}

func BenchmarkProduceParallel200Endpoints(b *testing.B) {
	now := time.Now()
	p, err := NewProducer(b.Context(), "scl", Config{
		DefaultSLOTTFT: &metav1.Duration{Duration: 2 * time.Second},
	})
	if err != nil {
		b.Fatal(err)
	}
	p.nowFn = func() time.Time { return now }

	endpoints := make([]fwksched.Endpoint, 200)
	for i := range endpoints {
		epDL := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID:      k8stypes.NamespacedName{Namespace: "default", Name: fmt.Sprintf("prefill-%03d", i)},
			Address: fmt.Sprintf("10.0.0.%d:8000", i%250+1),
			Labels:  map[string]string{bylabel.RoleLabel: bylabel.RolePrefill},
		}, nil)
		updateEndpointScalars(epDL, now, i%5, 2, 0.3, map[string]float64{
			DefaultWaitingUncachedTokensKey:  float64((i % 8) * 1024),
			DefaultUncachedTokensTotalKey:    100000,
			DefaultBusyMicrosTotalKey:        2500000,
			DefaultCompletedRequestsTotalKey: 50,
		})
		_ = p.Extract(b.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: epDL})
		endpoints[i] = toSchedEndpoint(epDL)
	}
	p.CalibrateOnce()

	req := makeTokenizedRequest("", 2048, nil)
	ctx := b.Context()

	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		localEndpoints := make([]fwksched.Endpoint, len(endpoints))
		for i, ep := range endpoints {
			localEndpoints[i] = fwksched.NewEndpoint(ep.GetMetadata(), ep.GetMetrics(), fwkdl.NewAttributes())
		}
		for pb.Next() {
			if err := p.Produce(ctx, req, localEndpoints); err != nil {
				b.Error(err)
				return
			}
		}
	})
}
