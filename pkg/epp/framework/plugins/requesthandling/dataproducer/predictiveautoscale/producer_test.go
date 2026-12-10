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
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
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

func makeDLEndpoint(name, role string, running, waiting int, kvUsage float64) fwkdl.Endpoint {
	meta, metrics := makeEndpointParts(name, role, running, waiting, kvUsage)
	return fwkdl.NewEndpoint(meta, metrics)
}

func makeRequestWithPriority(id string, promptTokens int, priority int, priorityHeader string) *fwksched.InferenceRequest {
	tokens := make([]uint32, promptTokens)
	headers := map[string]string{}
	if priorityHeader != "" {
		headers["x-llm-d-priority"] = priorityHeader
	}
	return &fwksched.InferenceRequest{
		RequestID: id,
		Headers:   headers,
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
	return makeRequestWithPriority(id, promptTokens, 0, "")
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
	cfg.PersistenceDuration = "0s"
	cfg.MinReplicas = 1
	cfg.MaxReplicas = 16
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
	ep := makeDLEndpoint("vllm-0", bylabel.RoleDecode, 0, 0, 0.1)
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
	// Required = ceil(10.0 / (0.8 * 3.2258)) = ceil(3.875) = 4.
	require.Equal(t, 4, dec.RequiredReplicas["all"])
}

func TestPersistenceFilterMicroBurstVsSustainedSurge(t *testing.T) {
	cfg := DefaultConfig()
	cfg.DemandWindow = "20s"
	cfg.PersistenceDuration = "65s"
	cfg.MinReplicas = 1
	cfg.MaxReplicas = 12
	cfg.InitialEta = 0.80
	cfg.PeakPrefillThroughput = 10000.0
	cfg.PrefillBaseSeconds = 0.01
	cfg.DefaultPromptTokens = 500.0
	cfg.DefaultOutputTokens = 100.0
	cfg.DefaultOutputCV2 = 0.0
	cfg.MaxNumSeqs = 64
	cfg.TargetTPOTSeconds = 0.05
	cfg.TPOTBaseSeconds = 0.01
	cfg.TPOTStepSlope = 0.002
	cfg.TPOTMemSlope = 0.0

	p, now := newTestProducer(t, cfg)
	ep := makeDLEndpoint("vllm-1", bylabel.RoleDecode, 0, 0, 0.1)
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))

	// 1) 45-second micro-burst at 10 req/s (needs 4 replicas raw, ends before 65s persistence).
	for sec := 0; sec < 45; sec++ {
		for j := 0; j < 10; j++ {
			require.NoError(t, p.Produce(t.Context(), makeRequest(fmt.Sprintf("b-%d-%d", sec, j), 500), nil))
		}
		*now = now.Add(time.Second)
		if sec%5 == 0 {
			snap := p.Evaluate(*now)
			require.Equal(t, 1, snap.Roles["colocated"].RequiredReplicas["all"], "micro-burst at %ds must not trigger scale-up", sec)
		}
	}
	// Drop back to 1 req/s for 25s so demand window drains before persistence threshold.
	for sec := 0; sec < 25; sec++ {
		require.NoError(t, p.Produce(t.Context(), makeRequest(fmt.Sprintf("cool-%d", sec), 500), nil))
		*now = now.Add(time.Second)
		if sec%5 == 0 {
			snap := p.Evaluate(*now)
			require.Equal(t, 1, snap.Roles["colocated"].RequiredReplicas["all"], "cool-down at +%ds must stay at 1", sec)
		}
	}

	// 2) Sustained 90-second surge at 10 req/s jumps in one step to 4 replicas after 65s.
	jumped := false
	for sec := 0; sec < 110; sec++ {
		for j := 0; j < 10; j++ {
			require.NoError(t, p.Produce(t.Context(), makeRequest(fmt.Sprintf("s-%d-%d", sec, j), 500), nil))
		}
		*now = now.Add(time.Second)
		if sec%5 == 0 {
			snap := p.Evaluate(*now)
			if snap.Roles["colocated"].RequiredReplicas["all"] == 4 {
				jumped = true
			}
		}
	}
	require.True(t, jumped, "sustained surge must jump directly to 4 replicas")
}

func TestPersistenceFilterImmuneToBaselinePreArming(t *testing.T) {
	cfg := DefaultConfig()
	cfg.PersistenceDuration = "65s"
	cfg.MinReplicas = 1
	cfg.MaxReplicas = 8
	resolved, err := cfg.resolve("prearm-test")
	require.NoError(t, err)
	m := newEngineModel(resolved)
	now := time.Date(2026, 12, 1, 12, 0, 0, 0, time.UTC)

	// Baseline ticks slightly above 1 (raw=2) for 90s must NOT pre-arm a 40s burst to 6.
	for s := 0; s < 90; s += 5 {
		got := m.applyPersistenceFilter(now.Add(time.Duration(s)*time.Second), "colocated:all", 2, 1)
		if s < 65 {
			require.Equal(t, 1, got)
		} else {
			require.Equal(t, 2, got)
		}
	}
	// 40s burst to raw=6: trailing 65s minimum stays <= 2!
	for s := 90; s < 130; s += 5 {
		got := m.applyPersistenceFilter(now.Add(time.Duration(s)*time.Second), "colocated:all", 6, 1)
		require.LessOrEqual(t, got, 2, "40s burst must never bypass 65s persistence via pre-arming")
	}
	// Sustained 75s surge at raw=6 finally elevates trailing min to 6.
	for s := 130; s <= 170; s += 5 {
		got := m.applyPersistenceFilter(now.Add(time.Duration(s)*time.Second), "colocated:all", 6, 1)
		if s >= 160 {
			require.Equal(t, 6, got)
		}
	}
}

func TestPersistenceFilterWithRealTickerJitter(t *testing.T) {
	cfg := DefaultConfig()
	cfg.PersistenceDuration = "30s"
	cfg.MinReplicas = 2
	cfg.MaxReplicas = 6
	resolved, err := cfg.resolve("jitter-test")
	require.NoError(t, err)
	m := newEngineModel(resolved)

	// Simulate real time.Ticker jitter (+2ms per 5s tick) so the boundary sample
	// is pruned on every tick; sustained raw=5 must still confirm after 30s.
	ts := time.Date(2026, 12, 1, 12, 0, 0, 0, time.UTC)
	confirmed := false
	for i := 0; i < 15; i++ {
		got := m.applyPersistenceFilter(ts, "colocated:all", 5, 2)
		if i < 6 {
			require.Equal(t, 2, got)
		} else if got == 5 {
			confirmed = true
		}
		ts = ts.Add(5*time.Second + 2*time.Millisecond)
	}
	require.True(t, confirmed, "jittered 5s ticks must still confirm scale-up after 30s persistence")
}

func TestPersistenceFilterRetainsLatestSampleAtOrBeforeCutoff(t *testing.T) {
	cfg := DefaultConfig()
	cfg.PersistenceDuration = "65s"
	cfg.MinReplicas = 1
	cfg.MaxReplicas = 8
	resolved, err := cfg.resolve("cutoff-sample-test")
	require.NoError(t, err)
	now := time.Date(2026, 12, 1, 12, 0, 0, 0, time.UTC)

	t.Run("stepped_targets_return_window_min_at_75s", func(t *testing.T) {
		m := newEngineModel(resolved)
		raws := []int{2, 2, 2, 2, 6, 6}
		want := []int{1, 1, 1, 1, 1, 2}
		for i, raw := range raws {
			ts := now.Add(time.Duration(i*15) * time.Second)
			got := m.applyPersistenceFilter(ts, "colocated:all", raw, 1)
			require.Equal(t, want[i], got, "t=%ds", i*15)
		}
		// At t=120s cutoff=55s still sees (45s, 2); at t=135s cutoff=70s sees (60s, 6).
		require.Equal(t, 2, m.applyPersistenceFilter(now.Add(120*time.Second), "colocated:all", 6, 1))
		require.Equal(t, 6, m.applyPersistenceFilter(now.Add(135*time.Second), "colocated:all", 6, 1))
	})

	t.Run("60s_burst_on_15s_ticks_blocked_by_65s_persistence", func(t *testing.T) {
		m := newEngineModel(resolved)
		raws := []int{1, 6, 6, 6, 6, 6}
		for i, raw := range raws {
			ts := now.Add(time.Duration(i*15) * time.Second)
			got := m.applyPersistenceFilter(ts, "colocated:all", raw, 1)
			require.Equal(t, 1, got, "60s burst must not fire at t=%ds with 65s persistence", i*15)
		}
	})
}

func TestUncensoredReasoningShockDetectsBeforeCompletion(t *testing.T) {
	cfg := DefaultConfig()
	cfg.PersistenceDuration = "0s"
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
	dlEP := makeDLEndpoint("vllm-0", bylabel.RoleDecode, 10, 0, 0.3)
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
	cfg.PersistenceDuration = "0s"
	cfg.DefaultOutputTokens = 64.0
	cfg.TPOTBaseSeconds = 0.02

	p, now := newTestProducer(t, cfg)
	ep := makeEndpoint("vllm-wait-0", 10, 0, 0.3)
	dlEP := makeDLEndpoint("vllm-wait-0", bylabel.RoleDecode, 10, 0, 0.3)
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

func TestPDDisaggPrefillAntiWindup(t *testing.T) {
	cfg := DefaultConfig()
	cfg.Mode = "pd"
	cfg.PersistenceDuration = "0s"
	cfg.MinReplicas = 1
	cfg.MaxReplicas = 8
	cfg.InitialEta = 0.80
	cfg.PeakPrefillThroughput = 5000.0
	cfg.PrefillBaseSeconds = 0.01
	cfg.DefaultPromptTokens = 1000.0 // E[t_pf] = 0.21s -> X_pf ~ 4.76 req/s
	cfg.DefaultOutputTokens = 256.0  // E[t_dec] ~ 12.8s
	cfg.MaxNumSeqs = 16              // X_dec ~ 1.25 req/s
	cfg.TargetTPOTSeconds = 0.05
	cfg.TPOTBaseSeconds = 0.02
	cfg.TPOTStepSlope = 0.001
	cfg.TPOTMemSlope = 0.0

	p, now := newTestProducer(t, cfg)
	prefEP := makeDLEndpoint("pref-0", bylabel.RolePrefill, 2, 0, 0.1)
	// Single ready decode pod saturated at 0.92 KV cache while demand requires 6 decode pods.
	decEP := makeDLEndpoint("dec-0", bylabel.RoleDecode, 16, 8, 0.92)
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: prefEP}))
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: decEP}))

	// High demand: 10 req/s over 20s -> raw prefill wants ceil(10 / (0.8*4.76)) = 3, raw decode wants 8.
	for i := 0; i < 200; i++ {
		*now = now.Add(100 * time.Millisecond)
		require.NoError(t, p.Produce(t.Context(), makeRequest(fmt.Sprintf("pd-%d", i), 1000), nil))
	}

	snap := p.Evaluate(*now)
	require.Equal(t, 8, snap.Roles["decode"].RequiredReplicas["all"])
	require.True(t, snap.Roles["prefill"].AntiWindupActive, "prefill anti-windup must activate while decode is backpressured/cold-starting")
	require.Less(t, snap.Roles["prefill"].RequiredReplicas["all"], snap.Roles["prefill"].RawRequiredReplicas["all"], "prefill must be capped below raw target")
	require.Equal(t, 1, snap.Roles["prefill"].RequiredReplicas["all"])
}

func TestPrioritySlicing(t *testing.T) {
	cfg := DefaultConfig()
	cfg.PersistenceDuration = "0s"
	cfg.MinReplicas = 1
	cfg.MaxReplicas = 16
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
	ep := makeDLEndpoint("vllm-0", bylabel.RoleDecode, 0, 0, 0.1)
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))

	// 2 req/s critical + 8 req/s sheddable over 20s (including flow-control shed requests via RequestAbandoned).
	for i := 0; i < 40; i++ {
		require.NoError(t, p.Produce(t.Context(), makeRequestWithPriority(fmt.Sprintf("c-%d", i), 500, 10, "critical"), nil))
	}
	for i := 0; i < 160; i++ {
		p.RequestAbandoned(t.Context(), makeRequestWithPriority(fmt.Sprintf("s-%d", i), 500, -1, "sheddable"))
	}

	snap := p.Evaluate(*now)
	require.InDelta(t, 10.0, snap.Roles["colocated"].DemandRPS["all"], 0.01)
	require.InDelta(t, 2.0, snap.Roles["colocated"].DemandRPS["critical"], 0.01)
	require.InDelta(t, 8.0, snap.Roles["colocated"].DemandRPS["sheddable"], 0.01)
	require.Greater(t, snap.Roles["colocated"].RequiredReplicas["all"], snap.Roles["colocated"].RequiredReplicas["critical"])
}

func TestColdReplicaWarmupDiscount(t *testing.T) {
	cfg := DefaultConfig()
	cfg.PersistenceDuration = "0s"
	cfg.WarmupDuration = "120s"
	cfg.ColdReplicaCapacityFactor = 0.5
	cfg.MinReplicas = 1
	cfg.MaxReplicas = 16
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
	// Add 2 freshly started cold endpoints.
	ep0 := makeDLEndpoint("vllm-0", bylabel.RoleDecode, 0, 0, 0.1)
	ep1 := makeDLEndpoint("vllm-1", bylabel.RoleDecode, 0, 0, 0.1)
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep0}))
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep1}))

	// 10 req/s over 20s -> with 2 cold pods at 0.5 factor, coldPenalty = 1.0 extra replica.
	for i := 0; i < 200; i++ {
		require.NoError(t, p.Produce(t.Context(), makeRequest(fmt.Sprintf("cold-%d", i), 500), nil))
	}
	coldSnap := p.Evaluate(*now)
	require.Equal(t, 2, coldSnap.Roles["colocated"].ColdEndpoints)
	coldReqAll := coldSnap.Roles["colocated"].RequiredReplicas["all"]

	// Advance past warmup (keep same arrival rate fresh).
	*now = now.Add(150 * time.Second)
	for i := 0; i < 200; i++ {
		require.NoError(t, p.Produce(t.Context(), makeRequest(fmt.Sprintf("warm-%d", i), 500), nil))
	}
	warmSnap := p.Evaluate(*now)
	require.Equal(t, 0, warmSnap.Roles["colocated"].ColdEndpoints)
	require.Equal(t, coldReqAll-1, warmSnap.Roles["colocated"].RequiredReplicas["all"])
}

func TestAIMDEtaControlLoop(t *testing.T) {
	cfg := DefaultConfig()
	cfg.PoolName = "aimd-test-pool"
	cfg.EnableAIMDEta = true
	cfg.InitialEta = 0.80
	cfg.MinEta = 0.50
	cfg.MaxEta = 0.95
	cfg.TargetTTFTSeconds = 1.0
	cfg.PersistenceDuration = "0s"

	p, now := newTestProducer(t, cfg)
	ep := makeDLEndpoint("vllm-0", bylabel.RoleDecode, 2, 5, 0.4)
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))

	// Trigger arrivals (>0.05 req/s) + waiting queue > 1 -> AIMD lowers eta multiplicatively.
	for i := 0; i < 4; i++ {
		require.NoError(t, p.Produce(t.Context(), makeRequest(fmt.Sprintf("aimd-%d", i), 256), nil))
	}
	snap := p.Evaluate(*now)
	require.Less(t, snap.Roles["colocated"].Eta, 0.80)
	require.GreaterOrEqual(t, snap.Roles["colocated"].Eta, cfg.MinEta)
}

func TestOnlinePrefillCalibration(t *testing.T) {
	cfg := DefaultConfig()
	cfg.OnlinePrefillCalibration = true
	cfg.PeakPrefillThroughput = 10000.0
	cfg.PrefillBaseSeconds = 0.01
	cfg.PersistenceDuration = "0s"

	p, now := newTestProducer(t, cfg)
	ep := makeEndpoint("vllm-0", 1, 0, 0.1)
	sched := &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{ep}}},
	}

	// Simulate low-load requests where 1000 uncached tokens take 0.06s (0.05s net -> 20,000 tok/s > 10,000 prior).
	for i := 0; i < 10; i++ {
		req := makeRequest(fmt.Sprintf("cal-%d", i), 1000)
		require.NoError(t, p.Produce(t.Context(), req, []fwksched.Endpoint{ep}))
		require.NoError(t, p.PreRequest(t.Context(), req, sched))
		*now = now.Add(60 * time.Millisecond)
		p.ResponseBody(t.Context(), req, &fwkrh.Response{RequestID: req.RequestID, StartOfStream: true, StreamedEvents: 1}, ep.GetMetadata())
		*now = now.Add(50 * time.Millisecond)
		p.ResponseBody(t.Context(), req, &fwkrh.Response{
			RequestID:        req.RequestID,
			EndOfStream:      true,
			TerminationCause: fwkrh.TerminationCauseNatural,
			Usage:            fwkrequest.Usage{CompletionTokens: 10},
		}, ep.GetMetadata())
	}

	snap := p.Evaluate(*now)
	// Initial prefill time at 10,000 tok/s for 1000 tok is 0.01 + 0.10 = 0.11s.
	// Online EWMA calibration should pull effective V_P upward, reducing prefillTimeSeconds < 0.10s.
	require.Less(t, snap.Roles["colocated"].PrefillTimeSeconds, 0.10)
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
		{name: "invalid_mode", mutate: func(c *Config) { c.Mode = "invalid" }},
		{name: "zero_evaluation_interval", mutate: func(c *Config) { c.EvaluationInterval = "0s" }},
		{name: "negative_persistence", mutate: func(c *Config) { c.PersistenceDuration = "-5s" }},
		{name: "min_gt_max_replicas", mutate: func(c *Config) { c.MinReplicas = 5; c.MaxReplicas = 2 }},
		{name: "negative_headroom_rps", mutate: func(c *Config) { c.HeadroomRPS = -1.0 }},
		{name: "negative_tpot_step_slope", mutate: func(c *Config) { c.TPOTStepSlope = -0.001 }},
		{name: "zero_default_prompt_tokens", mutate: func(c *Config) { c.DefaultPromptTokens = 0 }},
		{name: "kv_reserve_gte_one", mutate: func(c *Config) { c.KVReserveFraction = 1.0 }},
		{name: "invalid_uncached_token_source", mutate: func(c *Config) { c.UncachedTokenSource = "bogus" }},
		{name: "negative_vllm_blend_weight", mutate: func(c *Config) { c.VLLMUncachedBlendWeight = -0.1 }},
		{name: "gt_one_vllm_blend_weight", mutate: func(c *Config) { c.VLLMUncachedBlendWeight = 1.1 }},
		{name: "zero_vllm_uncached_window", mutate: func(c *Config) { c.VLLMUncachedWindow = "0s" }},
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
	ep := makeDLEndpoint("vllm-0", "decode", 0, 0, 0.1)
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
	ep := makeDLEndpoint("vllm-0", "decode", 0, 0, 0.1)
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

func TestComputeUncachedTokensClampsPartialColdBlock(t *testing.T) {
	ep := makeEndpoint("ep-1", 0, 0, 0)
	// Simulate approx-prefix-cache-producer indexing 2 blocks of 64 tokens
	// (128 indexed tokens) for a 100-token cold prompt (0 cached blocks).
	// Upstream llm-d-router#5123: uncached tokens must not exceed promptTokens.
	key := attrprefix.PrefixCacheMatchInfoDataKey
	ep.Put(key, attrprefix.NewPrefixCacheMatchInfo(0, 2, 64))
	got := computeUncachedTokens(ep, 100, attrconcurrency.UncachedRequestTokensDataKey, key)
	require.Equal(t, int64(100), got)

	// Partial hit: 1 of 2 blocks cached (64 cached), 64 uncached <= 100.
	ep.Put(key, attrprefix.NewPrefixCacheMatchInfo(1, 2, 64))
	got = computeUncachedTokens(ep, 100, attrconcurrency.UncachedRequestTokensDataKey, key)
	require.Equal(t, int64(64), got)
}

func makeDLEndpointWithCustomMetrics(name, role string, scrapeTime time.Time, custom map[string]float64) fwkdl.Endpoint {
	meta, metrics := makeEndpointParts(name, role, 1, 0, 0.2)
	metrics.UpdateTime = scrapeTime
	upd := fwkdl.NewScalarSampleUpdate(nil, "test-origin", scrapeTime, len(custom))
	for k, v := range custom {
		upd.ObserveCustom(k, v)
	}
	metrics.ScalarSamples = upd.Result()
	return fwkdl.NewEndpoint(meta, metrics)
}

func TestVLLMUncachedTokenSourcesAndBlending(t *testing.T) {
	// Prompt = 1000 tokens; approx prefix cache reports 800 uncached (0.80 fraction).
	// vLLM exact counters report 200 local_compute / 1000 prompt_tokens (0.20 fraction).
	// Expected effective meanUncached:
	//   - "approx":     800
	//   - "vllm_exact": 200
	//   - "blend" 0.5:  500
	cases := []struct {
		source       string
		weight       float64
		wantUncached float64
	}{
		{source: "approx", weight: 0.5, wantUncached: 800.0},
		{source: "vllm_exact", weight: 0.5, wantUncached: 200.0},
		{source: "blend", weight: 0.5, wantUncached: 500.0},
		{source: "blend", weight: 0.25, wantUncached: 650.0},
	}
	for _, tc := range cases {
		t.Run(fmt.Sprintf("%s_w%.2f", tc.source, tc.weight), func(t *testing.T) {
			cfg := DefaultConfig()
			cfg.PersistenceDuration = "0s"
			cfg.UncachedTokenSource = tc.source
			cfg.VLLMUncachedBlendWeight = tc.weight
			cfg.VLLMUncachedWindow = "60s"

			p, now := newTestProducer(t, cfg)
			// Establish baseline scrape at t=0.
			ep0 := makeDLEndpointWithCustomMetrics("vllm-0", bylabel.RoleDecode, *now, map[string]float64{
				vllmAttrPromptLocalCompute: 1000,
				vllmAttrPromptTokensTotal:  5000,
			})
			require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep0}))

			// Admit a request with 1000 prompt tokens and 800 approx uncached.
			p.mu.Lock()
			p.model.recordAdmitted(*now, 1000, 800)
			p.mu.Unlock()

			// Before second scrape (no delta yet), all modes fall back to approx (800).
			snap0 := p.Evaluate(*now)
			require.False(t, snap0.Roles["colocated"].HasVLLMUncached)
			require.InDelta(t, 800.0, snap0.Roles["colocated"].MeanUncachedTokens, 1e-6)

			// Second scrape at t=+5s: +200 local_compute, +1000 prompt_tokens_total -> f_vllm = 0.20.
			*now = now.Add(5 * time.Second)
			ep1 := makeDLEndpointWithCustomMetrics("vllm-0", bylabel.RoleDecode, *now, map[string]float64{
				vllmAttrPromptLocalCompute: 1200,
				vllmAttrPromptTokensTotal:  6000,
			})
			require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep1}))

			// Duplicate scrape with same timestamp must not double-count.
			require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep1}))

			snap1 := p.Evaluate(*now)
			dec := snap1.Roles["colocated"]
			require.True(t, dec.HasVLLMUncached)
			require.InDelta(t, 0.20, dec.VLLMUncachedFraction, 1e-6)
			require.InDelta(t, 0.80, dec.ApproxUncachedFraction, 1e-6)
			require.InDelta(t, tc.wantUncached, dec.MeanUncachedTokens, 1e-6)
		})
	}
}

func TestVLLMUncachedPrefixCacheFallbackAndCounterReset(t *testing.T) {
	cfg := DefaultConfig()
	cfg.PersistenceDuration = "0s"
	cfg.UncachedTokenSource = "vllm_exact"
	cfg.VLLMUncachedWindow = "60s"

	p, now := newTestProducer(t, cfg)
	// Older vLLM (e.g., vllm-tpu:v0.32.0) emits prefix_cache_hits/queries without local_compute.
	ep0 := makeDLEndpointWithCustomMetrics("vllm-tpu-0", bylabel.RoleDecode, *now, map[string]float64{
		vllmAttrPrefixCacheHits:    500,
		vllmAttrPrefixCacheQueries: 1000,
	})
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep0}))

	p.mu.Lock()
	p.model.recordAdmitted(*now, 1000, 900)
	p.mu.Unlock()

	// Next scrape: +750 hits out of +1000 queries -> uncached fraction = 0.25 -> 250 tokens.
	*now = now.Add(5 * time.Second)
	ep1 := makeDLEndpointWithCustomMetrics("vllm-tpu-0", bylabel.RoleDecode, *now, map[string]float64{
		vllmAttrPrefixCacheHits:    1250,
		vllmAttrPrefixCacheQueries: 2000,
	})
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep1}))

	snap := p.Evaluate(*now)
	require.True(t, snap.Roles["colocated"].HasVLLMUncached)
	require.InDelta(t, 0.25, snap.Roles["colocated"].VLLMUncachedFraction, 1e-6)
	require.InDelta(t, 250.0, snap.Roles["colocated"].MeanUncachedTokens, 1e-6)

	// Simulate pod counter reset (curr < prev): hits=100, queries=200 -> adds +100 hits, +200 queries.
	// Cumulative window: 850 hits / 1200 queries -> uncached = 350/1200.
	*now = now.Add(5 * time.Second)
	ep2 := makeDLEndpointWithCustomMetrics("vllm-tpu-0", bylabel.RoleDecode, *now, map[string]float64{
		vllmAttrPrefixCacheHits:    100,
		vllmAttrPrefixCacheQueries: 200,
	})
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep2}))

	snap2 := p.Evaluate(*now)
	require.InDelta(t, 350.0/1200.0, snap2.Roles["colocated"].VLLMUncachedFraction, 1e-6)
}

func TestVLLMUncachedPDPrefillRoleFilter(t *testing.T) {
	cfg := DefaultConfig()
	cfg.Mode = "pd"
	cfg.PersistenceDuration = "0s"
	cfg.UncachedTokenSource = "vllm_exact"

	p, now := newTestProducer(t, cfg)
	p.mu.Lock()
	p.model.recordAdmitted(*now, 1000, 900)
	p.mu.Unlock()

	// Baseline both prefill and decode pods.
	pref0 := makeDLEndpointWithCustomMetrics("pref-0", bylabel.RolePrefill, *now, map[string]float64{
		vllmAttrPromptLocalCompute: 100,
		vllmAttrPromptTokensTotal:  1000,
	})
	dec0 := makeDLEndpointWithCustomMetrics("dec-0", bylabel.RoleDecode, *now, map[string]float64{
		vllmAttrPromptLocalCompute: 100,
		vllmAttrPromptTokensTotal:  1000,
	})
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: pref0}))
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: dec0}))

	// Advance decode pod with 100% uncached (should be ignored in P/D mode),
	// and prefill pod with 30% uncached (should be used).
	*now = now.Add(5 * time.Second)
	pref1 := makeDLEndpointWithCustomMetrics("pref-0", bylabel.RolePrefill, *now, map[string]float64{
		vllmAttrPromptLocalCompute: 400,
		vllmAttrPromptTokensTotal:  2000,
	})
	dec1 := makeDLEndpointWithCustomMetrics("dec-0", bylabel.RoleDecode, *now, map[string]float64{
		vllmAttrPromptLocalCompute: 1100,
		vllmAttrPromptTokensTotal:  2000,
	})
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: pref1}))
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: dec1}))

	snap := p.Evaluate(*now)
	require.True(t, snap.Roles["prefill"].HasVLLMUncached)
	require.InDelta(t, 0.30, snap.Roles["prefill"].VLLMUncachedFraction, 1e-6)
	require.InDelta(t, 300.0, snap.Roles["prefill"].MeanUncachedTokens, 1e-6)
}
