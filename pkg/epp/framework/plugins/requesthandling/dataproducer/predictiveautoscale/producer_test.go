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

func makeRequest(id string, promptTokens int) *fwksched.InferenceRequest {
	tokens := make([]uint32, promptTokens)
	return &fwksched.InferenceRequest{
		RequestID: id,
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: fwkrequest.NewTokenizedRequest([][]uint32{tokens}),
			Stream:           true,
		},
	}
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
