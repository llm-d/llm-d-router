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

package predictiveautoscale

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"testing"
	"time"

	"github.com/go-logr/logr"
	promtestutil "github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	datagraph "github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

func makeEndpointParts(name, role string, running, waiting int, kvUsage float64) (*fwkdl.EndpointMetadata, *fwkdl.Metrics) {
	meta := &fwkdl.EndpointMetadata{
		ID:   types.NamespacedName{Namespace: "ns", Name: name},
		Name: name,
		Labels: map[string]string{
			bylabel.RoleLabel: role,
		},
	}
	metrics := fwkdl.NewMetrics()
	metrics.RunningRequestsSize = running
	metrics.WaitingQueueSize = waiting
	metrics.KVCacheUsagePercent = kvUsage
	metrics.UpdateTime = time.Now()
	return meta, metrics
}

func makeEndpoint(name string, running, waiting int, kvUsage float64) fwksched.Endpoint {
	meta, metrics := makeEndpointParts(name, bylabel.RoleDecode, running, waiting, kvUsage)
	return fwksched.NewEndpoint(meta, metrics, nil)
}

func makeDLEndpoint(name string, kvUsage float64) fwkdl.Endpoint {
	meta, metrics := makeEndpointParts(name, bylabel.RoleDecode, 0, 0, kvUsage)
	return fwkdl.NewEndpoint(meta, metrics)
}

func makeRequestWithPriority(id string, promptTokens int, priority int) *fwksched.InferenceRequest {
	tokens := make([]uint32, promptTokens)
	return &fwksched.InferenceRequest{
		RequestID: id,
		Objectives: fwksched.RequestObjectives{
			Priority: priority,
		},
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: fwkrequest.NewTokenizedRequest([][]uint32{tokens}),
			Stream:           true,
		},
	}
}

func makeRequest(id string, promptTokens int) *fwksched.InferenceRequest {
	return makeRequestWithPriority(id, promptTokens, 0)
}

func newTestProducer(t *testing.T, cfg Config) (*Producer, *time.Time) {
	t.Helper()
	now := time.Date(2026, 12, 1, 12, 0, 0, 0, time.UTC)
	p, err := NewProducer(t.Context(), "predictive-autoscale-test", cfg)
	require.NoError(t, err)
	p.nowFn = func() time.Time { return now }
	return p, &now
}

func TestColocatedWorkConservationAndThreeWall(t *testing.T) {
	cfg := DefaultConfig()
	cfg.InitialEta = 0.80
	cfg.PeakPrefillThroughput = 10000.0 // 500 tok -> 0.05s + 0.01s base = 0.06s
	cfg.PrefillBaseSeconds = 0.01
	cfg.DefaultPromptTokens = 500.0
	cfg.DefaultOutputTokens = 100.0
	cfg.DefaultOutputCV2 = 0.0
	cfg.MaxNumSeqs = 64
	cfg.KVCacheTokenBudget = 100000.0
	cfg.KVReserveFraction = 0.10
	cfg.TargetTPOTSeconds = 0.05
	cfg.TPOTBaseSeconds = 0.01
	cfg.TPOTStepSlope = 0.002
	cfg.TPOTMemSlope = 0.0 // n_TPOT = (0.05-0.01)/0.002 = 20

	p, now := newTestProducer(t, cfg)
	ep := makeDLEndpoint("vllm-0", 0.1)
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))

	// Inject 10 req/s over 20s window (200 arrivals).
	for i := 0; i < 200; i++ {
		*now = now.Add(100 * time.Millisecond)
		require.NoError(t, p.Produce(t.Context(), makeRequest(fmt.Sprintf("r-%d", i), 500), nil))
	}

	snap := p.Evaluate(*now)
	dec := snap.Roles["colocated"]
	// n_eff = 20 (tpot wall), E[t_pf] = 0.06, E[t_dec] = 100 * 0.05 = 5.0.
	// Work conservation: X_max = 20 / (20*0.06 + 5.0) = 20 / 6.2 = 3.2258 req/s.
	require.InDelta(t, 20.0, dec.EffConcurrency, 0.01)
	require.Equal(t, "tpot", dec.BindingWall)
	require.InDelta(t, 20.0/6.2, dec.CapacityRPS, 0.05)
	// Unclamped fractional required replicas = 10.0 / (0.8 * (20/6.2)) = 3.875.
	require.InDelta(t, 10.0/(0.8*(20.0/6.2)), dec.RequiredReplicas["all"], 1e-4)
}

func TestMultiEPPSummationIsAdditive(t *testing.T) {
	cfg := DefaultConfig()
	cfg.InitialEta = 0.80
	cfg.PeakPrefillThroughput = 10000.0
	cfg.PrefillBaseSeconds = 0.01
	cfg.DefaultPromptTokens = 500.0
	cfg.DefaultOutputTokens = 100.0
	cfg.DefaultOutputCV2 = 0.0
	cfg.MaxNumSeqs = 64
	cfg.KVCacheTokenBudget = 100000.0
	cfg.KVReserveFraction = 0.10
	cfg.TargetTPOTSeconds = 0.05
	cfg.TPOTBaseSeconds = 0.01
	cfg.TPOTStepSlope = 0.002
	cfg.TPOTMemSlope = 0.0

	p1, now1 := newTestProducer(t, cfg)
	p2, now2 := newTestProducer(t, cfg)
	ep1 := makeDLEndpoint("vllm-0", 0.1)
	ep2 := makeDLEndpoint("vllm-1", 0.2)
	require.NoError(t, p1.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep1}))
	require.NoError(t, p2.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep2}))

	// Idle EPPs export 0 required replicas so multi-EPP sum does not overcount.
	require.Zero(t, p1.Evaluate(*now1).Roles["colocated"].RequiredReplicas["all"])
	require.Zero(t, p2.Evaluate(*now2).Roles["colocated"].RequiredReplicas["all"])

	// Split 10 req/s (200 arrivals over 20s) evenly across 2 EPPs (5 req/s each).
	for i := 0; i < 100; i++ {
		*now1 = now1.Add(200 * time.Millisecond)
		*now2 = now2.Add(200 * time.Millisecond)
		require.NoError(t, p1.Produce(t.Context(), makeRequest(fmt.Sprintf("p1-%d", i), 500), nil))
		require.NoError(t, p2.Produce(t.Context(), makeRequest(fmt.Sprintf("p2-%d", i), 500), nil))
	}

	s1 := p1.Evaluate(*now1).Roles["colocated"]
	s2 := p2.Evaluate(*now2).Roles["colocated"]
	expectedTotal := 10.0 / (0.8 * (20.0 / 6.2))
	require.InDelta(t, expectedTotal, s1.RequiredReplicas["all"]+s2.RequiredReplicas["all"], 1e-4)
	require.InDelta(t, 10.0, s1.DemandRPS["all"]+s2.DemandRPS["all"], 1e-4)
}

func TestUncensoredReasoningShockDetectsBeforeCompletion(t *testing.T) {
	cfg := DefaultConfig()
	cfg.UncensoredResidency = true
	cfg.DefaultPromptTokens = 512.0
	cfg.DefaultOutputTokens = 64.0
	cfg.DefaultOutputCV2 = 0.0
	cfg.KVCacheTokenBudget = 40000.0
	cfg.KVReserveFraction = 0.10
	cfg.MaxNumSeqs = 64
	cfg.TargetTPOTSeconds = 0.05
	cfg.TPOTBaseSeconds = 0.02
	cfg.TPOTStepSlope = 0.0005
	cfg.TPOTMemSlope = 0.0

	p, now := newTestProducer(t, cfg)
	ep := makeEndpoint("vllm-0", 10, 0, 0.3)
	dlEP := makeDLEndpoint("vllm-0", 0.3)
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: dlEP}))

	// Establish short-chat completed history (64 output tokens).
	for i := 0; i < 20; i++ {
		req := makeRequest(fmt.Sprintf("short-%d", i), 512)
		require.NoError(t, p.Produce(t.Context(), req, nil))
		sched := &fwksched.SchedulingResult{
			PrimaryProfileName: "default",
			ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{ep}}},
		}
		require.NoError(t, p.PreRequest(t.Context(), req, sched))
		*now = now.Add(100 * time.Millisecond)
		p.ResponseBody(t.Context(), req, &fwkrh.Response{RequestID: req.RequestID, StartOfStream: true, StreamedEvents: 1}, ep.GetMetadata())
		*now = now.Add(1280 * time.Millisecond)
		p.ResponseBody(t.Context(), req, &fwkrh.Response{
			RequestID:        req.RequestID,
			EndOfStream:      true,
			TerminationCause: fwkrh.TerminationCauseNatural,
			Usage:            fwkrequest.Usage{CompletionTokens: 64},
		}, ep.GetMetadata())
	}
	baseSnap := p.Evaluate(*now)
	baseCap := baseSnap.Roles["colocated"].CapacityRPS
	baseOut := baseSnap.Roles["colocated"].UncensoredOutTokens
	require.InDelta(t, 64.0, baseOut, 5.0)

	// Sudden reasoning shock: 10 active requests have streamed 400 tokens and none have completed yet.
	for i := 0; i < 10; i++ {
		req := makeRequest(fmt.Sprintf("reason-%d", i), 512)
		require.NoError(t, p.Produce(t.Context(), req, nil))
		sched := &fwksched.SchedulingResult{
			PrimaryProfileName: "default",
			ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{ep}}},
		}
		require.NoError(t, p.PreRequest(t.Context(), req, sched))
		*now = now.Add(100 * time.Millisecond)
		p.ResponseBody(t.Context(), req, &fwkrh.Response{RequestID: req.RequestID, StartOfStream: true, StreamedEvents: 1}, ep.GetMetadata())
		p.ResponseBody(t.Context(), req, &fwkrh.Response{RequestID: req.RequestID, StreamedEvents: 400}, ep.GetMetadata())
	}

	shockSnap := p.Evaluate(*now)
	require.GreaterOrEqual(t, shockSnap.Roles["colocated"].UncensoredOutTokens, 550.0, "uncensored output estimate must react before completions")
	require.Less(t, shockSnap.Roles["colocated"].CapacityRPS, baseCap*0.4, "per-replica RPS capacity must drop sharply on reasoning shock")
}

func TestUncensoredResidencyExcludesPreFirstTokenRequestsFromLiveOut(t *testing.T) {
	cfg := DefaultConfig()
	cfg.DemandWindow = "20s"
	cfg.UncensoredResidency = true
	cfg.DefaultOutputTokens = 64.0
	cfg.TPOTBaseSeconds = 0.02

	p, now := newTestProducer(t, cfg)
	ep := makeEndpoint("vllm-wait-0", 10, 0, 0.3)
	dlEP := makeDLEndpoint("vllm-wait-0", 0.3)
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: dlEP}))

	sched := &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{ep}}},
	}

	// Dispatch 20 requests that are still waiting for their first token (prefill congestion).
	reqs := make([]*fwksched.InferenceRequest, 20)
	for i := range reqs {
		req := makeRequest(fmt.Sprintf("prefill-wait-%d", i), 512)
		reqs[i] = req
		require.NoError(t, p.Produce(t.Context(), req, nil))
		require.NoError(t, p.PreRequest(t.Context(), req, sched))
	}

	// With admittedRPS = 20 / 20s = 1.0, counting pre-first-token requests would compute
	// liveOut = (20 / 1.0) / 0.02 = 1000 -> 750 tokens. Excluding them keeps the 64-token baseline.
	waitSnap := p.Evaluate(*now)
	require.InDelta(t, 64.0, waitSnap.Roles["colocated"].UncensoredOutTokens, 1e-6,
		"requests awaiting first token must not inflate uncensored output tokens")

	// Once those requests receive their first token and enter decode, the Little's Law floor engages.
	for _, req := range reqs {
		p.ResponseBody(t.Context(), req, &fwkrh.Response{
			RequestID:      req.RequestID,
			StartOfStream:  true,
			StreamedEvents: 1,
		}, ep.GetMetadata())
	}
	decodeSnap := p.Evaluate(*now)
	require.GreaterOrEqual(t, decodeSnap.Roles["colocated"].UncensoredOutTokens, 700.0,
		"decoding requests past first token should engage the Little's Law floor")
}

func TestUncensoredResidencyDefaultOffAndRenewalUnbiased(t *testing.T) {
	// 1) Default config leaves UncensoredResidency disabled.
	cfgOff := DefaultConfig()
	require.False(t, cfgOff.UncensoredResidency)
	cfgOff.DefaultOutputTokens = 100.0
	cfgOff.DefaultOutputCV2 = 0.0
	pOff, nowOff := newTestProducer(t, cfgOff)
	ep := makeEndpoint("vllm-0", 10, 0, 0.3)
	dlEP := makeDLEndpoint("vllm-0", 0.3)
	require.NoError(t, pOff.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: dlEP}))
	sched := &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{ep}}},
	}
	for i := 0; i < 5; i++ {
		req := makeRequest(fmt.Sprintf("off-%d", i), 512)
		require.NoError(t, pOff.Produce(t.Context(), req, nil))
		require.NoError(t, pOff.PreRequest(t.Context(), req, sched))
		pOff.ResponseBody(t.Context(), req, &fwkrh.Response{RequestID: req.RequestID, StartOfStream: true, StreamedEvents: 1}, ep.GetMetadata())
		pOff.ResponseBody(t.Context(), req, &fwkrh.Response{RequestID: req.RequestID, StreamedEvents: 400}, ep.GetMetadata())
	}
	require.InDelta(t, 100.0, pOff.Evaluate(*nowOff).Roles["colocated"].UncensoredOutTokens, 1e-6)

	// 2) Steady-state length-bias check across deterministic, blended, exponential,
	// and heavy bimodal (raw CV^2 > 4.0) completion mixes with realistic spread
	// active ages. Renewal theory gives E[A] = ((1 + rawCV2)/2)*E[L], so
	// (2/(1+rawCV2))*meanActive stays unbiased at E[L]=100 and does not corrupt CV^2.
	for _, tc := range []struct {
		name        string
		shortCount  int
		shortTokens int
		longTokens  int
		wantCV2     float64
		activeAges  []int
	}{
		{
			name:        "deterministic_cv2_0",
			shortCount:  50,
			shortTokens: 100,
			longTokens:  100,
			wantCV2:     0.0,
			activeAges:  []int{10, 30, 50, 70, 90}, // mean 50 = 0.5*(1+0)*100
		},
		{
			name:        "blend_cv2_0p55",
			shortCount:  25,
			shortTokens: 26,
			longTokens:  174, // rawCV2 = 0.5476
			wantCV2:     0.5476,
			activeAges:  []int{15, 45, 77, 105, 145}, // mean 77.4 ~= 0.5*(1+0.5476)*100
		},
		{
			name:        "exponential_cv2_1",
			shortCount:  40,
			shortTokens: 50,
			longTokens:  300, // rawCV2 = 1.0
			wantCV2:     1.0,
			activeAges:  []int{20, 60, 100, 140, 180}, // mean 100 = 0.5*(1+1)*100
		},
		{
			name:        "heavy_bimodal_raw_cv2_7p36",
			shortCount:  46,
			shortTokens: 20,
			longTokens:  1020, // rawCV2 = 7.36 (> clamped 4.0)
			wantCV2:     4.0,
			activeAges:  []int{20, 150, 418, 650, 852}, // mean 418 = 0.5*(1+7.36)*100
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := DefaultConfig()
			cfg.DemandWindow = "20s"
			cfg.UncensoredResidency = true
			cfg.DefaultOutputTokens = 100.0
			cfg.DefaultOutputCV2 = 0.0
			cfg.TPOTBaseSeconds = 0.02
			p, now := newTestProducer(t, cfg)
			require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: dlEP}))

			// Record 50 completions over 15s (steady ~3.3 req/s arrival rate, 0.02s/tok TPOT)
			// with strictly monotonic timestamps.
			for i := 0; i < 50; i++ {
				outTok := tc.longTokens
				if i < tc.shortCount {
					outTok = tc.shortTokens
				}
				req := makeRequest(fmt.Sprintf("%s-done-%d", tc.name, i), 512)
				require.NoError(t, p.Produce(t.Context(), req, nil))
				require.NoError(t, p.PreRequest(t.Context(), req, sched))
				firstAt := now.Add(-time.Duration(outTok-1) * 20 * time.Millisecond)
				p.ResponseBody(t.Context(), req, &fwkrh.Response{
					RequestID:           req.RequestID,
					StartOfStream:       true,
					StreamedEvents:      1,
					FirstTokenTimestamp: firstAt,
				}, ep.GetMetadata())
				p.ResponseBody(t.Context(), req, &fwkrh.Response{
					RequestID:           req.RequestID,
					EndOfStream:         true,
					TerminationCause:    fwkrh.TerminationCauseNatural,
					FirstTokenTimestamp: firstAt,
					Usage:               fwkrequest.Usage{CompletionTokens: outTok},
				}, ep.GetMetadata())
				*now = now.Add(300 * time.Millisecond)
			}

			// Add 5 active streams with realistic spread-out ages matching steady-state E[A].
			for i, age := range tc.activeAges {
				req := makeRequest(fmt.Sprintf("%s-act-%d", tc.name, i), 512)
				require.NoError(t, p.Produce(t.Context(), req, nil))
				require.NoError(t, p.PreRequest(t.Context(), req, sched))
				p.ResponseBody(t.Context(), req, &fwkrh.Response{RequestID: req.RequestID, StartOfStream: true, StreamedEvents: 1}, ep.GetMetadata())
				p.ResponseBody(t.Context(), req, &fwkrh.Response{RequestID: req.RequestID, StreamedEvents: age}, ep.GetMetadata())
			}

			snap := p.Evaluate(*now)
			require.InDelta(t, 100.0, snap.Roles["colocated"].UncensoredOutTokens, 0.5)
			require.InDelta(t, tc.wantCV2, snap.Roles["colocated"].OutputCV2, 1e-3,
				"active stream ages must not overwrite completion CV^2")
		})
	}

	// 3) Single/2-request outlier guard: fewer than 3 active streams must not trigger
	// the uncensored active-stream floor.
	t.Run("outlier_guard_requires_3_active", func(t *testing.T) {
		cfg := DefaultConfig()
		cfg.UncensoredResidency = true
		cfg.DefaultOutputTokens = 100.0
		cfg.DefaultOutputCV2 = 0.0
		p, now := newTestProducer(t, cfg)
		require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: dlEP}))
		for i := 0; i < 2; i++ {
			req := makeRequest(fmt.Sprintf("outlier-%d", i), 512)
			require.NoError(t, p.Produce(t.Context(), req, nil))
			require.NoError(t, p.PreRequest(t.Context(), req, sched))
			p.ResponseBody(t.Context(), req, &fwkrh.Response{RequestID: req.RequestID, StartOfStream: true, StreamedEvents: 1}, ep.GetMetadata())
			p.ResponseBody(t.Context(), req, &fwkrh.Response{RequestID: req.RequestID, StreamedEvents: 1000}, ep.GetMetadata())
		}
		snap := p.Evaluate(*now)
		require.InDelta(t, 100.0, snap.Roles["colocated"].UncensoredOutTokens, 1e-6)
	})
}

func TestPrioritySlicing(t *testing.T) {
	cfg := DefaultConfig()
	cfg.InitialEta = 0.80
	cfg.PeakPrefillThroughput = 10000.0
	cfg.DefaultPromptTokens = 500.0
	cfg.DefaultOutputTokens = 100.0
	cfg.MaxNumSeqs = 20
	cfg.TargetTPOTSeconds = 0.05
	cfg.TPOTBaseSeconds = 0.01
	cfg.TPOTStepSlope = 0.002
	cfg.TPOTMemSlope = 0.0

	p, now := newTestProducer(t, cfg)
	ep := makeDLEndpoint("vllm-0", 0.1)
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))

	// 2 req/s critical + 8 req/s sheddable over 20s (including flow-control shed requests via RequestAbandoned).
	for i := 0; i < 40; i++ {
		require.NoError(t, p.Produce(t.Context(), makeRequestWithPriority(fmt.Sprintf("c-%d", i), 500, 10), nil))
	}
	for i := 0; i < 160; i++ {
		p.RequestAbandoned(t.Context(), makeRequestWithPriority(fmt.Sprintf("s-%d", i), 500, -1))
	}

	snap := p.Evaluate(*now)
	require.InDelta(t, 10.0, snap.Roles["colocated"].DemandRPS["all"], 0.01)
	require.InDelta(t, 2.0, snap.Roles["colocated"].DemandRPS["critical"], 0.01)
	require.InDelta(t, 8.0, snap.Roles["colocated"].DemandRPS["sheddable"], 0.01)
	require.Greater(t, snap.Roles["colocated"].RequiredReplicas["all"], snap.Roles["colocated"].RequiredReplicas["critical"])
	require.InDelta(t,
		snap.Roles["colocated"].RequiredReplicas["all"],
		snap.Roles["colocated"].RequiredReplicas["critical"]+snap.Roles["colocated"].RequiredReplicas["sheddable"],
		1e-6,
	)

	// Custom threshold: priority 0 becomes sheddable and priority >= 10 stays critical;
	// idle scopes report 0 required replicas.
	customCfg := cfg
	customCfg.CriticalPriorityThreshold = 10
	pCustom, nowCustom := newTestProducer(t, customCfg)
	require.NoError(t, pCustom.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
	idle := pCustom.Evaluate(*nowCustom)
	require.Zero(t, idle.Roles["colocated"].RequiredReplicas["critical"])
	require.Zero(t, idle.Roles["colocated"].RequiredReplicas["sheddable"])
	for i := 0; i < 20; i++ {
		require.NoError(t, pCustom.Produce(t.Context(), makeRequestWithPriority(fmt.Sprintf("hi-%d", i), 500, 10), nil))
		require.NoError(t, pCustom.Produce(t.Context(), makeRequestWithPriority(fmt.Sprintf("lo-%d", i), 500, 0), nil))
	}
	customSnap := pCustom.Evaluate(*nowCustom)
	require.InDelta(t, 1.0, customSnap.Roles["colocated"].DemandRPS["critical"], 0.01)
	require.InDelta(t, 1.0, customSnap.Roles["colocated"].DemandRPS["sheddable"], 0.01)
}

func TestFactoryMetricsRegistrationAndDAGScoping(t *testing.T) {
	ctx := t.Context()

	cfg := DefaultConfig()
	cfg.PoolName = "core-test-pool"
	cfg.InitialEta = 0.80
	cfg.TargetTTFTSeconds = 1.0
	raw, err := json.Marshal(cfg)
	require.NoError(t, err)

	handle := testutils.NewTestHandle(ctx)
	plug, err := Factory("predictive-autoscaler-producer", json.NewDecoder(bytes.NewReader(raw)), handle)
	require.NoError(t, err)
	p := plug.(*Producer)

	// Verify DAG scoping allows reading declared attributes without violations.
	datagraph.RegisterScopeSpecs([]fwkplugin.Plugin{p})
	ep := makeEndpoint("vllm-0", 2, 5, 0.4)
	req := makeRequest("r1", 256)
	scopedReq, scopedEps, violations := datagraph.ScopeInvocation(logr.Discard(), fwkrh.DataProducerExtensionPoint, p, req, []fwksched.Endpoint{ep})
	require.NoError(t, p.Produce(ctx, scopedReq, scopedEps))
	require.NoError(t, violations.Write())

	snap := p.Evaluate(time.Now())
	got := promtestutil.ToFloat64(etaGauge.WithLabelValues("core-test-pool", "colocated"))
	require.InDelta(t, snap.Roles["colocated"].Eta, got, 1e-9)
	ts := promtestutil.ToFloat64(updatedTimestampGauge.WithLabelValues("core-test-pool", "colocated"))
	require.False(t, math.IsNaN(ts))
	require.Greater(t, ts, 1e9)

	dump, err := p.DumpState()
	require.NoError(t, err)
	require.Contains(t, string(dump), "colocated")
}

func TestProduceHonorsCanceledContext(t *testing.T) {
	p, now := newTestProducer(t, DefaultConfig())
	ctx, cancel := context.WithCancel(t.Context())
	cancel()

	err := p.Produce(ctx, makeRequest("canceled-1", 512), nil)
	require.ErrorIs(t, err, context.Canceled)

	snap := p.Evaluate(*now)
	require.Zero(t, snap.Roles["colocated"].DemandRPS["all"])
}

func TestConfigValidationErrors(t *testing.T) {
	tests := []struct {
		name   string
		mutate func(*Config)
	}{
		{name: "zero_evaluation_interval", mutate: func(c *Config) { c.EvaluationInterval = "0s" }},
		{name: "invalid_eta", mutate: func(c *Config) { c.InitialEta = 0 }},
		{name: "negative_tpot_step_slope", mutate: func(c *Config) { c.TPOTStepSlope = -0.001 }},
		{name: "zero_default_prompt_tokens", mutate: func(c *Config) { c.DefaultPromptTokens = 0 }},
		{name: "kv_reserve_gte_one", mutate: func(c *Config) { c.KVReserveFraction = 1.0 }},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg := DefaultConfig()
			tc.mutate(&cfg)
			_, err := NewProducer(t.Context(), "test-invalid", cfg)
			require.Error(t, err)
		})
	}
}

func TestRequestAbandonedCountsEmptyRequestID(t *testing.T) {
	cfg := DefaultConfig()
	cfg.DemandWindow = "20s"
	p, now := newTestProducer(t, cfg)
	ep := makeDLEndpoint("vllm-0", 0.1)
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))

	for i := 0; i < 40; i++ {
		p.RequestAbandoned(t.Context(), makeRequest("", 500))
	}
	snap := p.Evaluate(*now)
	require.InDelta(t, 2.0, snap.Roles["colocated"].DemandRPS["all"], 0.01)
}

func TestProduceReusesUncachedRequestTokensDataKey(t *testing.T) {
	cfg := DefaultConfig()
	cfg.DemandWindow = "20s"
	p, now := newTestProducer(t, cfg)
	ep := makeDLEndpoint("vllm-0", 0.1)
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))

	schedEp := fwksched.NewEndpoint(ep.GetMetadata(), ep.GetMetrics(), ep.GetAttributes())
	schedEp.Put(attrconcurrency.UncachedRequestTokensDataKey, &attrconcurrency.UncachedRequestTokens{Tokens: 120})
	req := makeRequest("req-uncached-1", 1000)
	require.NoError(t, p.Produce(t.Context(), req, []fwksched.Endpoint{schedEp}))
	require.NoError(t, p.PreRequest(t.Context(), req, &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{schedEp}},
		},
	}))

	snap := p.Evaluate(*now)
	require.InDelta(t, 120.0, snap.Roles["colocated"].MeanUncachedTokens, 1e-6)
}
