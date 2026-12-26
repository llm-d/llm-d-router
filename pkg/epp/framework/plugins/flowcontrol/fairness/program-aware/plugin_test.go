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

package programaware

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/go-logr/logr"
	promtestutil "github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkfcmocks "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/sessionstate"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/agentidentity"
)

func decoder(s string) *json.Decoder { return json.NewDecoder(strings.NewReader(s)) }

func TestFactory_DefaultConfig(t *testing.T) {
	p, err := ProgramAwarePluginFactory("test", nil, nil)
	require.NoError(t, err)
	require.NotNil(t, p)
}

func TestFactory_LASConfig(t *testing.T) {
	cfg := `{"strategy":"las","lasWeightService":0.7,"lasWeightHeadWait":0.3,"lasHalfLifeSeconds":60}`
	p, err := ProgramAwarePluginFactory("test", decoder(cfg), nil)
	require.NoError(t, err)
	require.NotNil(t, p)
}

func TestFactory_UnknownStrategy(t *testing.T) {
	_, err := ProgramAwarePluginFactory("test", decoder(`{"strategy":"wfq"}`), nil)
	require.Error(t, err)
}

func TestFactory_InvalidConfig(t *testing.T) {
	cases := map[string]struct {
		cfg     string
		wantErr string
	}{
		"negative ttl":       {cfg: `{"evictionTtlSeconds":-1}`},
		"zero sweep":         {cfg: `{"evictionSweepSeconds":0}`},
		"sweep under 1ns":    {cfg: `{"evictionSweepSeconds":1e-10}`, wantErr: "evictionSweepSeconds 1e-10 is too small to represent as a duration"},
		"sweep too long":     {cfg: `{"evictionSweepSeconds":1e10}`, wantErr: "evictionSweepSeconds 1e+10 exceeds the representable duration"},
		"ttl under 1ns":      {cfg: `{"evictionTtlSeconds":1e-10}`, wantErr: "evictionTtlSeconds 1e-10 is too small to represent as a duration"},
		"ttl too long":       {cfg: `{"evictionTtlSeconds":1e10}`, wantErr: "evictionTtlSeconds 1e+10 exceeds the representable duration"},
		"negative weight":    {cfg: `{"lasWeightService":-0.1}`},
		"negative half life": {cfg: `{"lasHalfLifeSeconds":-1}`},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			_, err := ProgramAwarePluginFactory("test", decoder(tc.cfg), nil)
			require.Error(t, err)
			if tc.wantErr != "" {
				require.ErrorContains(t, err, tc.wantErr)
			}
		})
	}
}

// TestFactory_RejectsUnknownKeys pins that a config key the plugin does not recognize fails
// startup. Decay is parameterized by lasHalfLifeSeconds alone, so a config setting lasDecayFactor
// names a parameter the plugin does not accept, and the operator hears about it.
func TestFactory_RejectsUnknownKeys(t *testing.T) {
	_, err := ProgramAwarePluginFactory("test", plugin.StrictDecoder([]byte(`{"lasDecayFactor":0.99997}`)), nil)
	require.ErrorContains(t, err, "lasDecayFactor")
}

func TestPick_NilBand(t *testing.T) {
	p := &ProgramAwarePlugin{}
	got, err := p.Pick(context.Background(), nil)
	require.NoError(t, err)
	assert.Nil(t, got)
}

func TestPick_AllQueuesEmpty(t *testing.T) {
	band := &fwkfcmocks.MockPriorityBandAccessor{
		PriorityV: 0,
		IterateQueuesFunc: func(cb func(flowcontrol.FlowQueueAccessor) bool) {
			cb(&fwkfcmocks.MockFlowQueueAccessor{LenV: 0, FlowKeyV: flowcontrol.FlowKey{ID: "p1"}})
			cb(&fwkfcmocks.MockFlowQueueAccessor{LenV: 0, FlowKeyV: flowcontrol.FlowKey{ID: "p2"}})
		},
	}
	p := &ProgramAwarePlugin{}
	got, err := p.Pick(context.Background(), band)
	require.NoError(t, err)
	assert.Nil(t, got)
}

func TestPick_SingleNonEmptyQueue_StashesEnqueueTime(t *testing.T) {
	enqueue := time.Now().Add(-100 * time.Millisecond)
	req := &fwksched.InferenceRequest{FairnessID: "alpha"}
	item := &fwkfcmocks.MockQueueItemAccessor{
		EnqueueTimeV:     enqueue,
		OriginalRequestV: &fwkfcmocks.MockFlowControlRequest{InferenceRequestV: req},
	}
	queue := &fwkfcmocks.MockFlowQueueAccessor{
		LenV:     1,
		FlowKeyV: flowcontrol.FlowKey{ID: "alpha"},
		PeekV:    item,
	}
	band := &fwkfcmocks.MockPriorityBandAccessor{
		IterateQueuesFunc: func(cb func(flowcontrol.FlowQueueAccessor) bool) { cb(queue) },
	}

	p := &ProgramAwarePlugin{}
	got, err := p.Pick(context.Background(), band)
	require.NoError(t, err)
	assert.Equal(t, queue, got)

	stashed, ok := fwksched.ReadRequestAttribute[time.Time](req, enqueueTimeAttributeKey)
	require.True(t, ok)
	assert.Equal(t, enqueue, stashed)
}

// TestPick_ComposedFlowID_StashesEnqueueTime drives the plugin end to end with
// a composed "<tenant>/<session>" flow ID: the ID is an opaque per-session key,
// so per-program metrics and the enqueue-time handoff are keyed by the full ID.
func TestPick_ComposedFlowID_StashesEnqueueTime(t *testing.T) {
	enqueue := time.Now().Add(-100 * time.Millisecond)
	req := &fwksched.InferenceRequest{FairnessID: "tenant-a/sess-1"}
	item := &fwkfcmocks.MockQueueItemAccessor{
		EnqueueTimeV:     enqueue,
		OriginalRequestV: &fwkfcmocks.MockFlowControlRequest{InferenceRequestV: req},
	}
	queue := &fwkfcmocks.MockFlowQueueAccessor{
		LenV:     1,
		FlowKeyV: flowcontrol.FlowKey{ID: "tenant-a/sess-1"},
		PeekV:    item,
	}
	band := &fwkfcmocks.MockPriorityBandAccessor{
		IterateQueuesFunc: func(cb func(flowcontrol.FlowQueueAccessor) bool) { cb(queue) },
	}

	p := &ProgramAwarePlugin{}
	got, err := p.Pick(context.Background(), band)
	require.NoError(t, err)
	assert.Equal(t, queue, got)

	stashed, ok := fwksched.ReadRequestAttribute[time.Time](req, enqueueTimeAttributeKey)
	require.True(t, ok)
	assert.Equal(t, enqueue, stashed)
}

// TestPick_IdleProgramServiceDecaysWithoutVisits is the end-to-end regression for idle-service
// freeze under the band accessor's skip-empty iteration: an idle program's queue is never visited,
// so its decay must not depend on visits. After idling, its decayed service must let it outrank a
// fresh low-service competitor.
func TestPick_IdleProgramServiceDecaysWithoutVisits(t *testing.T) {
	strategy, err := newStrategy(Config{
		Strategy:           "las",
		LASWeightService:   1.0,
		LASWeightHeadWait:  0.0,
		LASHalfLifeSeconds: 1,
	}, nil)
	require.NoError(t, err)
	las, ok := strategy.(*LASStrategy)
	require.True(t, ok)
	p := &ProgramAwarePlugin{strategy: strategy}
	now := time.Now()

	// "heavy" accrued lots of service, then idled 10 half-lives without any Pick visiting it;
	// "light" completed a small request just now.
	heavy := las.getOrCreateState("heavy")
	heavy.attainedService = 1000
	heavy.decayAnchor = now.Add(-10 * time.Second)
	light := las.getOrCreateState("light")
	light.attainedService = 10
	light.decayAnchor = now

	// Both become active; the band visits only these two non-empty queues.
	queues := []*fwkfcmocks.MockFlowQueueAccessor{
		{LenV: 1, FlowKeyV: flowcontrol.FlowKey{ID: "heavy"}, PeekV: &fwkfcmocks.MockQueueItemAccessor{EnqueueTimeV: now}},
		{LenV: 1, FlowKeyV: flowcontrol.FlowKey{ID: "light"}, PeekV: &fwkfcmocks.MockQueueItemAccessor{EnqueueTimeV: now}},
	}
	band := &fwkfcmocks.MockPriorityBandAccessor{
		IterateQueuesFunc: func(cb func(flowcontrol.FlowQueueAccessor) bool) {
			for _, q := range queues {
				if !cb(q) {
					return
				}
			}
		},
	}

	got, err := p.Pick(context.Background(), band)
	require.NoError(t, err)
	require.NotNil(t, got)
	assert.Equal(t, "heavy", got.FlowKey().ID,
		"heavy's service must have decayed to ~1 while idle, below light's 10")
}

func TestPreRequest_RecordsWaitTime(t *testing.T) {
	enqueue := time.Now().Add(-50 * time.Millisecond)
	req := &fwksched.InferenceRequest{FairnessID: "alpha"}
	req.PutAttribute(enqueueTimeAttributeKey, enqueue)

	p := &ProgramAwarePlugin{}
	require.NoError(t, p.PreRequest(context.Background(), req, nil))

	w := p.getOrCreateWaitStats("alpha")
	avg, count, _ := w.snapshot()
	assert.Equal(t, int64(1), count)
	assert.Greater(t, avg, 0.0)
}

// The director hands PreRequest a request confined to the plugin's
// declarations, so the enqueue time Pick stashed must be readable through it.
func TestPreRequest_ReadsEnqueueTimeThroughScope(t *testing.T) {
	req := &fwksched.InferenceRequest{FairnessID: "alpha"}
	req.PutAttribute(enqueueTimeAttributeKey, time.Now().Add(-50*time.Millisecond))

	p := &ProgramAwarePlugin{name: "scoped-program-aware"}
	datalayer.RegisterScopeSpecs([]plugin.Plugin{p})
	scoped, violations := datalayer.ScopeRequest(logr.Discard(), fwkrh.PreRequestExtensionPoint, p, req)
	require.NoError(t, p.PreRequest(context.Background(), scoped, nil))
	require.NoError(t, violations.Write())

	w := p.getOrCreateWaitStats("alpha")
	avg, count, _ := w.snapshot()
	assert.Equal(t, int64(1), count)
	assert.Greater(t, avg, 0.0)
}

func TestPreRequest_NoEnqueueAttribute_SkipsWaitStats(t *testing.T) {
	req := &fwksched.InferenceRequest{FairnessID: "alpha"}
	p := &ProgramAwarePlugin{}
	require.NoError(t, p.PreRequest(context.Background(), req, nil))

	_, ok := p.waitStats.Load("alpha")
	assert.False(t, ok, "requests without an enqueue time must not allocate wait stats")
}

func TestPreRequest_NoFairnessID_FallsBackToDefault(t *testing.T) {
	req := &fwksched.InferenceRequest{}
	req.PutAttribute(enqueueTimeAttributeKey, time.Now().Add(-10*time.Millisecond))
	p := &ProgramAwarePlugin{}
	require.NoError(t, p.PreRequest(context.Background(), req, nil))

	got, ok := p.waitStats.Load(reqcommon.DefaultFairnessID)
	require.True(t, ok, "default fairness ID entry should be created")
	w, ok := got.(*waitStats)
	require.True(t, ok)
	_, count, _ := w.snapshot()
	assert.Equal(t, int64(1), count)
}

func TestResponseBody_FinalChunkOnly(t *testing.T) {
	req := &fwksched.InferenceRequest{FairnessID: "alpha"}
	p, err := ProgramAwarePluginFactory("test", decoder(`{"strategy":"las","lasHalfLifeSeconds":0,"evictionTtlSeconds":0}`), nil)
	require.NoError(t, err)
	pa := p.(*ProgramAwarePlugin)
	las := pa.strategy.(*LASStrategy)

	// Intermediate chunk: attained service unchanged.
	pa.ResponseBody(context.Background(), req, &fwkrh.Response{EndOfStream: false, StreamedEvents: 10}, nil)
	_, exists := las.state.Load("alpha")
	assert.False(t, exists)

	// Final chunk: attained service accumulated.
	resp := &fwkrh.Response{EndOfStream: true}
	resp.Usage.PromptTokens = 10
	resp.Usage.CompletionTokens = 5
	pa.ResponseBody(context.Background(), req, resp, nil)
	assert.Equal(t, 20.0, las.getOrCreateState("alpha").Service(time.Now(), 0))
}

func TestResponseBody_NilSafe(t *testing.T) {
	p := &ProgramAwarePlugin{}
	p.ResponseBody(context.Background(), nil, &fwkrh.Response{EndOfStream: true}, nil)
	p.ResponseBody(context.Background(), &fwksched.InferenceRequest{}, nil, nil)
}

func TestEvictIdle_RemovesStaleAndKeepsRecent(t *testing.T) {
	raw, err := ProgramAwarePluginFactory("test", decoder(`{"strategy":"las","lasHalfLifeSeconds":0,"evictionTtlSeconds":0}`), nil)
	require.NoError(t, err)
	p := raw.(*ProgramAwarePlugin)
	las := p.strategy.(*LASStrategy)

	now := time.Now()
	staleWait := p.getOrCreateWaitStats("stale")
	staleWait.recordWait(now.Add(-11*time.Second), now.Add(-10*time.Second))
	las.getOrCreateState("stale").AddService(100, now.Add(-10*time.Second), 0)

	freshWait := p.getOrCreateWaitStats("fresh")
	freshWait.recordWait(now.Add(-time.Second), now)
	las.getOrCreateState("fresh").AddService(100, now, 0)

	p.evictIdle(time.Second)

	_, staleWaitExists := p.waitStats.Load("stale")
	_, staleLASExists := las.state.Load("stale")
	assert.False(t, staleWaitExists)
	assert.False(t, staleLASExists)

	_, freshWaitExists := p.waitStats.Load("fresh")
	_, freshLASExists := las.state.Load("fresh")
	assert.True(t, freshWaitExists)
	assert.True(t, freshLASExists)
}

// newCappedPlugin returns a plugin whose per-program gauges share a fairness ID label cap of
// limit. The gauges start empty and the default cap is restored after the test.
func newCappedPlugin(t *testing.T, limit int) *ProgramAwarePlugin {
	t.Helper()
	metricsutil.SetFairnessIDLabelLimit(limit)
	t.Cleanup(func() {
		metricsutil.SetFairnessIDLabelLimit(metricsutil.DefaultFairnessIDLabelLimit)
	})

	p, err := ProgramAwarePluginFactory("test", nil, nil)
	require.NoError(t, err)
	return p.(*ProgramAwarePlugin)
}

// program_id carries the fairness ID, so it shares the fairness ID label cap. Programs past the
// cap get no series: a set-value gauge cannot merge them into one overflow series.
func TestMetrics_ProgramIDCardinalityBounded(t *testing.T) {
	const testCap = 3
	pa := newCappedPlugin(t, testCap)
	ctx := context.Background()

	for i := 0; i < 100; i++ {
		req := &fwksched.InferenceRequest{FairnessID: fmt.Sprintf("program-%d", i)}
		req.PutAttribute(enqueueTimeAttributeKey, time.Now().Add(-10*time.Millisecond))
		require.NoError(t, pa.PreRequest(ctx, req, nil))
		pa.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)
	}

	require.Equal(t, testCap, promtestutil.CollectAndCount(pa.avgWaitTimeMs),
		"100 distinct program IDs must leave only the cap's series, with no overflow series")
	require.Equal(t, testCap, promtestutil.CollectAndCount(pa.strategy.(*LASStrategy).attainedServiceTokens),
		"the attained service gauge must be bounded identically")

	// Eviction deletes an admitted program's series by its ID; a capped-out program has none.
	past := time.Now().Add(-2 * time.Second)
	rawWait, ok := pa.waitStats.Load("program-0")
	require.True(t, ok)
	w0 := rawWait.(*waitStats)
	w0.mu.Lock()
	w0.lastActiveAt = past
	w0.mu.Unlock()
	las := pa.strategy.(*LASStrategy)
	st0 := las.getOrCreateState("program-0")
	st0.mu.Lock()
	st0.decayAnchor = past
	st0.mu.Unlock()

	pa.evictIdle(time.Second)
	require.Equal(t, testCap-1, promtestutil.CollectAndCount(pa.avgWaitTimeMs))
	require.Equal(t, testCap-1, promtestutil.CollectAndCount(las.attainedServiceTokens))
}

// A program whose fairness ID equals the overflow value is a real program while the cap has room,
// so it keeps its series.
func TestMetrics_ProgramNamedLikeOverflowValueIsReported(t *testing.T) {
	pa := newCappedPlugin(t, 3)
	ctx := context.Background()

	req := &fwksched.InferenceRequest{FairnessID: metricsutil.OverflowValue}
	req.PutAttribute(enqueueTimeAttributeKey, time.Now().Add(-10*time.Millisecond))
	require.NoError(t, pa.PreRequest(ctx, req, nil))
	pa.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)

	require.Equal(t, 1, promtestutil.CollectAndCount(pa.avgWaitTimeMs))
	require.Equal(t, 1, promtestutil.CollectAndCount(pa.strategy.(*LASStrategy).attainedServiceTokens))
}

func TestComputeFairnessIndex_EqualWaits(t *testing.T) {
	p := &ProgramAwarePlugin{}
	now := time.Now()
	for _, id := range []string{"a", "b", "c"} {
		w := p.getOrCreateWaitStats(id)
		w.recordWait(now.Add(-100*time.Millisecond), now)
	}
	got := p.computeFairnessIndex()
	assert.InDelta(t, 1.0, got, 0.05)
}

func TestComputeFairnessIndex_SingleProgram(t *testing.T) {
	p := &ProgramAwarePlugin{}
	now := time.Now()
	w := p.getOrCreateWaitStats("a")
	w.recordWait(now.Add(-50*time.Millisecond), now)
	assert.Equal(t, 1.0, p.computeFairnessIndex())
}

func TestComputeFairnessIndex_NoData(t *testing.T) {
	p := &ProgramAwarePlugin{}
	assert.Equal(t, 1.0, p.computeFairnessIndex())
}

func TestComputeFairnessIndex_SkewedWaits(t *testing.T) {
	p := &ProgramAwarePlugin{}
	now := time.Now()
	a := p.getOrCreateWaitStats("a")
	b := p.getOrCreateWaitStats("b")
	a.recordWait(now.Add(-10*time.Millisecond), now)
	b.recordWait(now.Add(-1000*time.Millisecond), now)
	got := p.computeFairnessIndex()
	assert.Less(t, got, 0.9, "skewed waits should produce sub-1.0 fairness")
}

func TestGetOrCreateWaitStats_Idempotent(t *testing.T) {
	p := &ProgramAwarePlugin{}
	a := p.getOrCreateWaitStats("alpha")
	b := p.getOrCreateWaitStats("alpha")
	assert.Same(t, a, b)
}

func TestDumpState(t *testing.T) {
	p := &ProgramAwarePlugin{}
	now := time.Now()
	p.getOrCreateWaitStats("prog-a").recordWait(now.Add(-10*time.Millisecond), now)
	p.getOrCreateWaitStats("prog-b").recordWait(now.Add(-20*time.Millisecond), now)

	payload, err := p.DumpState()
	require.NoError(t, err)

	var state fairnessDumpState
	require.NoError(t, json.Unmarshal(payload, &state))
	assert.Equal(t, 2, state.TotalPrograms)
	assert.GreaterOrEqual(t, state.FairnessIndex, 0.0)
	assert.LessOrEqual(t, state.FairnessIndex, 1.0)
}

func TestDumpStateOmitsProgramIDs(t *testing.T) {
	p := &ProgramAwarePlugin{}
	now := time.Now()
	// Program IDs come from a user-controlled header and must never be dumped.
	p.getOrCreateWaitStats("secret-tenant-xyz").recordWait(now.Add(-5*time.Millisecond), now)

	payload, err := p.DumpState()
	require.NoError(t, err)
	assert.NotContains(t, string(payload), "secret-tenant-xyz")
}

func TestDumpStateEmpty(t *testing.T) {
	p := &ProgramAwarePlugin{}

	payload, err := p.DumpState()
	require.NoError(t, err)
	assert.True(t, json.Valid(payload))

	var state fairnessDumpState
	require.NoError(t, json.Unmarshal(payload, &state))
	assert.Equal(t, 0, state.TotalPrograms)
	// With no programs the policy is trivially fair.
	assert.Equal(t, 1.0, state.FairnessIndex)
}

func TestNewStrategy_TurnPriority(t *testing.T) {
	strategy, err := newStrategy(Config{
		Strategy:                      "turn-priority",
		TurnPriorityTimeWeight:        0.25,
		TurnPriorityInactivitySeconds: 120,
	}, nil)
	require.NoError(t, err)

	tp, ok := strategy.(*turnPriorityStrategy)
	require.True(t, ok)
	assert.Equal(t, "turn-priority", tp.Name())
	assert.Equal(t, 0.25, tp.timeWeight)
	assert.Equal(t, 120.0, tp.inactivitySeconds)
}

func TestNewStrategy_UnknownRejected(t *testing.T) {
	_, err := newStrategy(Config{Strategy: "nope"}, nil)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "turn-priority")
}

func TestConfigValidate_TurnPriority(t *testing.T) {
	tests := []struct {
		name    string
		mutate  func(*Config)
		wantErr string
	}{
		{"defaults", func(*Config) {}, ""},
		{"weight zero", func(c *Config) { c.TurnPriorityTimeWeight = 0 }, ""},
		{"weight one", func(c *Config) { c.TurnPriorityTimeWeight = 1 }, ""},
		{"weight negative", func(c *Config) { c.TurnPriorityTimeWeight = -0.1 }, "turnPriorityTimeWeight"},
		{"weight above one", func(c *Config) { c.TurnPriorityTimeWeight = 1.5 }, ""},
		{"inactivity zero", func(c *Config) { c.TurnPriorityInactivitySeconds = 0 }, ""},
		{"inactivity negative", func(c *Config) { c.TurnPriorityInactivitySeconds = -1 }, "turnPriorityInactivitySeconds"},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg := DefaultConfig()
			tc.mutate(&cfg)
			err := cfg.validate()
			if tc.wantErr == "" {
				require.NoError(t, err)
				return
			}
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.wantErr)
		})
	}
}

func TestDataDependencies_TurnPriorityConsumesSessionStateOptionally(t *testing.T) {
	fairness, err := ProgramAwarePluginFactory(ProgramAwarePluginType, decoder(`{"strategy":"turn-priority"}`), nil)
	require.NoError(t, err)

	ordered, err := datalayer.ValidateAndOrderDataDependencies([]plugin.Plugin{fairness})
	require.NoError(t, err, "the policy must load without session-state-producer")
	assert.Equal(t, []string{fairness.TypedName().String()}, ordered)

	identity, err := agentidentity.PluginFactory(agentidentity.PluginType, nil, nil)
	require.NoError(t, err)
	producer, err := sessionstate.Factory(sessionstate.SessionStateProducerType, nil, nil)
	require.NoError(t, err)
	ordered, err = datalayer.ValidateAndOrderDataDependencies([]plugin.Plugin{fairness, producer, identity})
	require.NoError(t, err, "the policy consumes session state published before flow control")
	assert.Equal(t, []string{
		identity.TypedName().String(),
		producer.TypedName().String(),
		fairness.TypedName().String(),
	}, ordered)
}

func TestDataDependencies_LASConsumesNothing(t *testing.T) {
	fairness, err := ProgramAwarePluginFactory(ProgramAwarePluginType, nil, nil)
	require.NoError(t, err)

	deps := fairness.(plugin.ConsumerPlugin).Consumes()
	assert.Empty(t, deps.Required)
	assert.Empty(t, deps.Optional)
}

func TestDataDependencies_TurnPriorityConsumesNamedSessionStateProducer(t *testing.T) {
	fairness, err := ProgramAwarePluginFactory(ProgramAwarePluginType,
		decoder(`{"strategy":"turn-priority","sessionStateProducerName":"sessions"}`), nil)
	require.NoError(t, err)
	identity, err := agentidentity.PluginFactory(agentidentity.PluginType, nil, nil)
	require.NoError(t, err)
	producer, err := sessionstate.Factory("sessions", nil, nil)
	require.NoError(t, err)

	ordered, err := datalayer.ValidateAndOrderDataDependencies([]plugin.Plugin{fairness, producer, identity})
	require.NoError(t, err)
	assert.Equal(t, []string{
		identity.TypedName().String(),
		producer.TypedName().String(),
		fairness.TypedName().String(),
	}, ordered)
}

// A program keeps its wait stats and attained service while a request is in
// flight, however long it runs, and is evicted a TTL after it completes.
func TestEvictIdle_RetainsProgramWithRequestInFlight(t *testing.T) {
	const ttl = time.Second
	raw, err := ProgramAwarePluginFactory("test",
		decoder(`{"strategy":"las","lasHalfLifeSeconds":0,"evictionTtlSeconds":0}`), nil)
	require.NoError(t, err)
	p := raw.(*ProgramAwarePlugin)
	las := p.strategy.(*LASStrategy)
	age := func(d time.Duration) {
		past := time.Now().Add(-d)
		p.getOrCreateWaitStats("alpha").touch(past)
		st := las.getOrCreateState("alpha")
		st.mu.Lock()
		st.decayAnchor = past
		st.mu.Unlock()
	}
	dispatch := func() *fwksched.InferenceRequest {
		req := &fwksched.InferenceRequest{FairnessID: "alpha"}
		req.PutAttribute(enqueueTimeAttributeKey, time.Now().Add(-10*time.Millisecond))
		require.NoError(t, p.PreRequest(t.Context(), req, nil))
		return req
	}
	resp := &fwkrh.Response{EndOfStream: true}
	resp.Usage.PromptTokens = 10_000

	p.ResponseBody(t.Context(), dispatch(), resp, nil)
	long, short := dispatch(), dispatch()
	p.ResponseBody(t.Context(), short, resp, nil)
	age(10 * ttl)
	p.evictIdle(ttl)

	_, ok := p.waitStats.Load("alpha")
	assert.True(t, ok, "wait stats")
	assert.Equal(t, 20_000.0, las.getOrCreateState("alpha").Service(time.Now(), 0))

	age(10 * ttl)
	p.ResponseBody(t.Context(), long, resp, nil)
	p.evictIdle(ttl)
	_, ok = p.waitStats.Load("alpha")
	assert.True(t, ok, "completing a request counts as activity")

	age(10 * ttl)
	p.evictIdle(ttl)
	_, ok = p.waitStats.Load("alpha")
	assert.False(t, ok)
	_, ok = las.state.Load("alpha")
	assert.False(t, ok)
}

func TestDumpState_CountsInFlightRequests(t *testing.T) {
	p := &ProgramAwarePlugin{}
	inFlight := func() int64 {
		payload, err := p.DumpState()
		require.NoError(t, err)
		var state fairnessDumpState
		require.NoError(t, json.Unmarshal(payload, &state))
		return state.TotalInFlight
	}
	a, b := &fwksched.InferenceRequest{FairnessID: "a"}, &fwksched.InferenceRequest{FairnessID: "b"}
	require.NoError(t, p.PreRequest(t.Context(), a, nil))
	require.NoError(t, p.PreRequest(t.Context(), b, nil))
	assert.Equal(t, int64(2), inFlight())
	p.ResponseBody(t.Context(), a, &fwkrh.Response{EndOfStream: true}, nil)
	assert.Equal(t, int64(1), inFlight())
}
