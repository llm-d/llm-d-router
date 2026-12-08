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

package asyncbroker

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/go-chi/chi/v5"
	"github.com/llm-d/llm-d-async/api"
	"github.com/prometheus/client_golang/prometheus"
	dto "github.com/prometheus/client_model/go"
	"github.com/redis/go-redis/v9"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

func newMirrorTestStep(t *testing.T, mirrorOverrides map[string]any, stepOverrides map[string]any) (*Step, *redis.Client, *redis.Client) {
	t.Helper()
	primaryMR := miniredis.RunT(t)
	shadowMR := miniredis.RunT(t)

	mirrorCfg := map[string]any{
		"redis_url": "redis://" + shadowMR.Addr(),
		"routes": []any{
			map[string]any{"model": "test-model", "tenant": "team-a", "queue": "shadow-team-a", "tier": "interactive"},
			map[string]any{"queue": "shadow-default", "tier": "batch"},
		},
		"headers": map[string]any{
			"x-llm-d-pool":               "shadow",
			"x-llm-d-model-name-rewrite": "test-model-v2",
		},
	}
	for k, v := range mirrorOverrides {
		mirrorCfg[k] = v
	}

	params := map[string]any{
		"redis_url":        "redis://" + primaryMR.Addr(),
		"wakeup_mode":      "poll",
		"default_queue":    "primary-default",
		"routes":           []any{map[string]any{"tenant": "team-a", "queue": "primary-team-queue", "tier": "interactive"}},
		"mirroring_config": []any{mirrorCfg},
	}
	for k, v := range stepOverrides {
		params[k] = v
	}

	rawStep, err := New(nil, params)
	require.NoError(t, err)
	step := rawStep.(*Step)
	t.Cleanup(func() { _ = step.Close() })

	primaryRDB := redis.NewClient(&redis.Options{Addr: primaryMR.Addr()})
	shadowRDB := redis.NewClient(&redis.Options{Addr: shadowMR.Addr()})
	t.Cleanup(func() {
		_ = primaryRDB.Close()
		_ = shadowRDB.Close()
	})
	return step, primaryRDB, shadowRDB
}

func pushShadowResultFor(t *testing.T, shadowRDB *redis.Client, tenant, reqID, payload string) {
	t.Helper()
	msg, err := json.Marshal(api.ResultMessage{
		ID:         envelopeID(tenant, reqID),
		StatusCode: http.StatusOK,
		Payload:    payload,
	})
	require.NoError(t, err)
	require.NoError(t, shadowRDB.LPush(t.Context(), defaultShadowResultsKey, string(msg)).Err())
}

func readEvalRecord(t *testing.T, rdb *redis.Client, evalQueue, tenant, reqID string) EvalRecord {
	t.Helper()
	entryKey := envelopeID(tenant, reqID)
	var raw string
	require.Eventually(t, func() bool {
		val, err := rdb.HGet(t.Context(), evalQueue, entryKey).Result()
		if err == nil && val != "" {
			raw = val
			return true
		}
		return false
	}, 3*time.Second, 20*time.Millisecond, "timed out waiting for %s in %s", entryKey, evalQueue)

	var rec EvalRecord
	require.NoError(t, json.Unmarshal([]byte(raw), &rec))
	return rec
}

func counterMetricValue(t *testing.T, reg *prometheus.Registry, name string, wantLabels map[string]string) float64 {
	t.Helper()
	mfs, err := reg.Gather()
	require.NoError(t, err)
	for _, mf := range mfs {
		if mf.GetName() != name {
			continue
		}
		for _, m := range mf.GetMetric() {
			if labelsMatch(m.GetLabel(), wantLabels) {
				return m.GetCounter().GetValue()
			}
		}
	}
	return 0
}

func labelsMatch(got []*dto.LabelPair, want map[string]string) bool {
	if len(got) != len(want) {
		return false
	}
	for _, lp := range got {
		if want[lp.GetName()] != lp.GetValue() {
			return false
		}
	}
	return true
}

func TestMirroringConfigValidationAndViperLoad(t *testing.T) {
	primaryMR := miniredis.RunT(t)
	shadowMR := miniredis.RunT(t)

	// Verify snake_case mirroring_config array survives Viper YAML loading.
	cfgYAML := `
server:
  listen_addr: ":8080"
gateway:
  address: "http://localhost:8000"
pipeline:
  steps:
    - type: async-broker
      params:
        redis_url: "redis://` + primaryMR.Addr() + `"
        wakeup_mode: poll
        eval_queue: "eval:primary-v1"
        mirroring_config:
          - redis_url: "redis://` + shadowMR.Addr() + `"
            eval_queue: "eval:shadow-v2"
            traffic_fraction: 0.5
            wait_for_response: true
            timeout_seconds: 120
            routes:
              - model: "qwen"
                tenant: "gold"
                queue: "shadow-gold"
                tier: "interactive"
            headers:
              x-llm-d-pool: "shadow"
              x-llm-d-model-name-rewrite: "qwen-v2"
    - type: decode
`
	tmpPath := filepath.Join(t.TempDir(), "coordinator.yaml")
	require.NoError(t, os.WriteFile(tmpPath, []byte(cfgYAML), 0o600))

	loaded, err := config.Load(tmpPath)
	require.NoError(t, err)
	require.Len(t, loaded.Pipeline.Steps, 2)

	rawStep, err := New(nil, loaded.Pipeline.Steps[0].Params)
	require.NoError(t, err)
	step := rawStep.(*Step)
	defer func() { _ = step.Close() }()

	require.Len(t, step.cfg.MirroringConfig, 1)
	m := step.cfg.MirroringConfig[0]
	assert.Equal(t, "eval:primary-v1", step.cfg.EvalQueue)
	assert.Equal(t, "eval:shadow-v2", m.EvalQueue)
	assert.InDelta(t, 0.5, m.trafficFraction(), 1e-9)
	assert.True(t, m.WaitForResponse)
	assert.Equal(t, int64(120), m.TimeoutSeconds)
	assert.Equal(t, "shadow", m.Headers["x-llm-d-pool"])
	assert.Equal(t, "qwen-v2", m.targetModel("qwen"))
	q, tier := m.route("qwen", "gold")
	assert.Equal(t, "shadow-gold", q)
	assert.Equal(t, "interactive", tier)

	// Validation error cases
	invalidCases := []struct {
		name      string
		mirrorCfg []any
		wantErr   string
	}{
		{
			name:      "missing shadow redis_url",
			mirrorCfg: []any{map[string]any{"traffic_fraction": 1.0}},
			wantErr:   "mirroring_config[0].redis_url is required",
		},
		{
			name:      "shadow shares primary redis_url",
			mirrorCfg: []any{map[string]any{"redis_url": "redis://" + primaryMR.Addr()}},
			wantErr:   "must not share the same Redis database as primary redis_url",
		},
		{
			name: "two mirrors share the same redis_url",
			mirrorCfg: []any{
				map[string]any{"redis_url": "redis://" + shadowMR.Addr(), "eval_queue": "eval:s1"},
				map[string]any{"redis_url": "redis://" + shadowMR.Addr(), "eval_queue": "eval:s2"},
			},
			wantErr: "must not share the same Redis database as mirroring_config[0].redis_url",
		},
		{
			name:      "traffic_fraction > 1",
			mirrorCfg: []any{map[string]any{"redis_url": "redis://" + shadowMR.Addr(), "traffic_fraction": 1.5}},
			wantErr:   "traffic_fraction",
		},
		{
			name:      "traffic_fraction < 0",
			mirrorCfg: []any{map[string]any{"redis_url": "redis://" + shadowMR.Addr(), "traffic_fraction": -0.1}},
			wantErr:   "traffic_fraction",
		},
		{
			name:      "negative timeout_seconds",
			mirrorCfg: []any{map[string]any{"redis_url": "redis://" + shadowMR.Addr(), "timeout_seconds": -5}},
			wantErr:   "timeout_seconds",
		},
		{
			name: "banned mode header in mirroring headers",
			mirrorCfg: []any{map[string]any{
				"redis_url": "redis://" + shadowMR.Addr(),
				"headers":   map[string]any{"x-llm-d-async-mode": "wait"},
			}},
			wantErr: "mirroring_config[0].headers",
		},
	}
	for _, tc := range invalidCases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := New(nil, map[string]any{
				"redis_url":        "redis://" + primaryMR.Addr(),
				"wakeup_mode":      "poll",
				"mirroring_config": tc.mirrorCfg,
			})
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.wantErr)
		})
	}
}

type stubDecodeStep struct {
	status int
	body   string
}

func (s *stubDecodeStep) Name() string { return "decode" }
func (s *stubDecodeStep) Execute(_ context.Context, reqCtx *pipeline.RequestContext) error {
	reqCtx.ResponseWriter.Header().Set("Content-Type", "application/json")
	reqCtx.ResponseWriter.WriteHeader(s.status)
	_, err := reqCtx.ResponseWriter.Write([]byte(s.body))
	return err
}

func TestMirroringPassthroughNonStreamingAndStreamingSkip(t *testing.T) {
	coordmetrics.Reset()
	reg := prometheus.NewRegistry()
	require.NoError(t, coordmetrics.Register(reg))

	step, primaryRDB, shadowRDB := newMirrorTestStep(t, nil, nil)
	pipe := pipeline.New([]pipeline.Step{
		step,
		&stubDecodeStep{status: http.StatusOK, body: `{"id":"primary-1","choices":[{"text":"old-model-answer"}]}`},
	})

	// 1. Non-streaming passthrough mirrors asynchronously and stores both responses keyed by <tenant>:<request_id>.
	reqCtx, rec := asyncReqCtx(t, `{"model":"test-model","prompt":"hello"}`, map[string]string{
		defaultModeHeader:   "passthrough",
		defaultTenantHeader: "team-a",
	})
	reqCtx.RequestID = "req-pass-1"

	require.NoError(t, pipe.Execute(t.Context(), reqCtx))
	assert.Equal(t, http.StatusOK, rec.Code)
	assert.Contains(t, rec.Body.String(), "old-model-answer")

	// Verify shadow queue asynchronously received the mirrored request with routing headers and same x-request-id.
	var members []string
	require.Eventually(t, func() bool {
		var err error
		members, err = shadowRDB.ZRange(t.Context(), "shadow-team-a", 0, -1).Result()
		return err == nil && len(members) == 1
	}, 2*time.Second, 20*time.Millisecond)

	var shadowEnv struct {
		Data api.RequestMessage `json:"data"`
	}
	require.NoError(t, json.Unmarshal([]byte(members[0]), &shadowEnv))
	assert.Equal(t, envelopeID("team-a", "req-pass-1"), shadowEnv.Data.ID)
	assert.Equal(t, "req-pass-1", shadowEnv.Data.Headers["x-request-id"])
	assert.Equal(t, "shadow", shadowEnv.Data.Headers["x-llm-d-pool"])
	assert.Equal(t, "test-model-v2", shadowEnv.Data.Headers["x-llm-d-model-name-rewrite"])

	// Simulate shadow llm-d-async completing and pushing to shadow-results.
	pushShadowResultFor(t, shadowRDB, "team-a", "req-pass-1", `{"id":"shadow-1","choices":[{"text":"new-model-answer"}]}`)

	primaryEval := readEvalRecord(t, primaryRDB, defaultPrimaryEvalQueue, "team-a", "req-pass-1")
	shadowEval := readEvalRecord(t, primaryRDB, defaultShadowEvalQueue, "team-a", "req-pass-1")
	assert.Equal(t, "primary", primaryEval.Pool)
	assert.Equal(t, "test-model", primaryEval.Model)
	assert.Equal(t, "test-model", primaryEval.TargetModel)
	assert.JSONEq(t, `{"model":"test-model","prompt":"hello"}`, primaryEval.RequestPayload)
	assert.Contains(t, primaryEval.Payload, "old-model-answer")

	assert.Equal(t, "shadow", shadowEval.Pool)
	assert.Equal(t, "test-model", shadowEval.Model)
	assert.Equal(t, "test-model-v2", shadowEval.TargetModel)
	assert.JSONEq(t, `{"model":"test-model","prompt":"hello"}`, shadowEval.RequestPayload)
	assert.Contains(t, shadowEval.Payload, "new-model-answer")

	// Verify shadow-results list was popped empty by ReceiveResult.
	require.Eventually(t, func() bool {
		n, err := shadowRDB.LLen(t.Context(), defaultShadowResultsKey).Result()
		return err == nil && n == 0
	}, 2*time.Second, 20*time.Millisecond)

	// 2. Streaming passthrough skips mirroring completely.
	streamCtx, streamRec := asyncReqCtx(t, `{"model":"test-model","prompt":"hello","stream":true}`, map[string]string{
		defaultModeHeader:   "passthrough",
		defaultTenantHeader: "team-a",
	})
	streamCtx.RequestID = "req-stream-skip"
	require.NoError(t, pipe.Execute(t.Context(), streamCtx))
	assert.Equal(t, http.StatusOK, streamRec.Code)

	membersAfter, err := shadowRDB.ZRange(t.Context(), "shadow-team-a", 0, -1).Result()
	require.NoError(t, err)
	assert.Len(t, membersAfter, 1, "streaming passthrough must not enqueue to shadow")

	assert.InDelta(t, 1.0, counterMetricValue(t, reg, "llm_d_coordinator_mirror_requests_total", map[string]string{
		"model_name": "test-model", "mode": "passthrough", "status": "mirrored",
	}), 1e-9)
	assert.InDelta(t, 1.0, counterMetricValue(t, reg, "llm_d_coordinator_mirror_requests_total", map[string]string{
		"model_name": "test-model", "mode": "passthrough", "status": "skipped_streaming",
	}), 1e-9)
}

func TestMirroringEnqueueAndFetchNoDoubleCount(t *testing.T) {
	coordmetrics.Reset()
	reg := prometheus.NewRegistry()
	require.NoError(t, coordmetrics.Register(reg))

	step, primaryRDB, shadowRDB := newMirrorTestStep(t, nil, nil)
	r := chi.NewRouter()
	step.RegisterRoutes(r)

	reqCtx, rec := asyncReqCtx(t, `{"model":"test-model","prompt":"batch-item"}`, map[string]string{
		defaultModeHeader:   "enqueue",
		defaultTenantHeader: "team-a",
	})
	reqCtx.RequestID = "req-enq-1"

	err := step.Execute(t.Context(), reqCtx)
	require.True(t, errors.Is(err, pipeline.ErrPipelineDone))
	require.Equal(t, http.StatusAccepted, rec.Code)

	// Both primary and shadow queues receive envelopes with identical x-request-id.
	pMembers, err := primaryRDB.ZRange(t.Context(), "primary-team-queue", 0, -1).Result()
	require.NoError(t, err)
	require.Len(t, pMembers, 1)
	require.Eventually(t, func() bool {
		sMembers, err := shadowRDB.ZRange(t.Context(), "shadow-team-a", 0, -1).Result()
		return err == nil && len(sMembers) == 1
	}, 2*time.Second, 20*time.Millisecond)

	// Deliver primary and shadow results.
	pRes, err := json.Marshal(api.ResultMessage{StatusCode: 200, Payload: `{"choices":[{"text":"primary-enq"}]}`})
	require.NoError(t, err)
	require.NoError(t, primaryRDB.LPush(t.Context(), resultKey("team-a", "req-enq-1"), string(pRes)).Err())
	pushShadowResultFor(t, shadowRDB, "team-a", "req-enq-1", `{"choices":[{"text":"shadow-enq"}]}`)

	// Client fetches /v1/requests/req-enq-1 and receives ONLY the primary response.
	fetchReq := httptest.NewRequest(http.MethodGet, "/v1/requests/req-enq-1", nil)
	fetchReq.Header.Set(defaultTenantHeader, "team-a")
	fetchRec := httptest.NewRecorder()
	r.ServeHTTP(fetchRec, fetchReq)
	assert.Equal(t, http.StatusOK, fetchRec.Code)
	assert.Contains(t, fetchRec.Body.String(), "primary-enq")

	// Both durable evaluation queues hold their respective responses keyed by team-a:req-enq-1.
	pEval := readEvalRecord(t, primaryRDB, defaultPrimaryEvalQueue, "team-a", "req-enq-1")
	sEval := readEvalRecord(t, primaryRDB, defaultShadowEvalQueue, "team-a", "req-enq-1")
	assert.JSONEq(t, `{"model":"test-model","prompt":"batch-item"}`, pEval.RequestPayload)
	assert.Contains(t, pEval.Payload, "primary-enq")
	assert.JSONEq(t, `{"model":"test-model","prompt":"batch-item"}`, sEval.RequestPayload)
	assert.Contains(t, sEval.Payload, "shadow-enq")

	// Wait past a sweeper tick and verify primary was counted exactly once (no double-count between fetch & sweeper).
	time.Sleep(primarySweepInterval + 100*time.Millisecond)
	assert.InDelta(t, 1.0, counterMetricValue(t, reg, "llm_d_coordinator_mirror_results_stored_total", map[string]string{
		"pool": "primary", "status": "success",
	}), 1e-9)
}

func TestMirroringWaitWithAndWithoutWaitForResponse(t *testing.T) {
	t.Run("wait_for_response=false returns immediately on primary completion", func(t *testing.T) {
		step, primaryRDB, shadowRDB := newMirrorTestStep(t, map[string]any{"wait_for_response": false}, nil)
		reqCtx, rec := asyncReqCtx(t, `{"model":"test-model","prompt":"wait-fast"}`, map[string]string{
			defaultModeHeader:   "wait",
			defaultTenantHeader: "team-a",
		})
		reqCtx.RequestID = "req-wait-nowait"

		// Pre-populate primary result; shadow has NOT completed yet.
		pRes, err := json.Marshal(api.ResultMessage{StatusCode: 200, Payload: `{"choices":[{"text":"primary-fast"}]}`})
		require.NoError(t, err)
		require.NoError(t, primaryRDB.LPush(t.Context(), resultKey("team-a", "req-wait-nowait"), string(pRes)).Err())

		start := time.Now()
		err = step.Execute(t.Context(), reqCtx)
		require.True(t, errors.Is(err, pipeline.ErrPipelineDone))
		assert.Less(t, time.Since(start), 500*time.Millisecond)
		assert.Equal(t, http.StatusOK, rec.Code)
		assert.Contains(t, rec.Body.String(), "primary-fast")

		// Wait for async submit worker to write metadata before shadow finishes.
		require.Eventually(t, func() bool {
			n, err := primaryRDB.Exists(t.Context(), mirrorMetaKey(envelopeID("team-a", "req-wait-nowait"))).Result()
			return err == nil && n == 1
		}, 2*time.Second, 20*time.Millisecond)

		pushShadowResultFor(t, shadowRDB, "team-a", "req-wait-nowait", `{"choices":[{"text":"shadow-later"}]}`)
		pEval := readEvalRecord(t, primaryRDB, defaultPrimaryEvalQueue, "team-a", "req-wait-nowait")
		sEval := readEvalRecord(t, primaryRDB, defaultShadowEvalQueue, "team-a", "req-wait-nowait")
		assert.JSONEq(t, `{"model":"test-model","prompt":"wait-fast"}`, pEval.RequestPayload)
		assert.Contains(t, pEval.Payload, "primary-fast")
		assert.JSONEq(t, `{"model":"test-model","prompt":"wait-fast"}`, sEval.RequestPayload)
		assert.Contains(t, sEval.Payload, "shadow-later")
	})

	t.Run("wait_for_response=true holds until shadow result arrives then returns primary response", func(t *testing.T) {
		coordmetrics.Reset()
		reg := prometheus.NewRegistry()
		require.NoError(t, coordmetrics.Register(reg))

		step, primaryRDB, shadowRDB := newMirrorTestStep(t, map[string]any{"wait_for_response": true}, nil)
		reqCtx, rec := asyncReqCtx(t, `{"model":"test-model","prompt":"wait-both"}`, map[string]string{
			defaultModeHeader:   "wait",
			defaultTenantHeader: "team-a",
		})
		reqCtx.RequestID = "req-wait-both"

		pRes, err := json.Marshal(api.ResultMessage{StatusCode: 200, Payload: `{"choices":[{"text":"primary-held"}]}`})
		require.NoError(t, err)
		require.NoError(t, primaryRDB.LPush(t.Context(), resultKey("team-a", "req-wait-both"), string(pRes)).Err())

		go func() {
			time.Sleep(300 * time.Millisecond)
			pushShadowResultFor(t, shadowRDB, "team-a", "req-wait-both", `{"choices":[{"text":"shadow-held"}]}`)
		}()

		start := time.Now()
		err = step.Execute(t.Context(), reqCtx)
		elapsed := time.Since(start)
		require.True(t, errors.Is(err, pipeline.ErrPipelineDone))
		assert.GreaterOrEqual(t, elapsed, 250*time.Millisecond)
		assert.Equal(t, http.StatusOK, rec.Code)
		assert.Contains(t, rec.Body.String(), "primary-held")
		assert.NotContains(t, rec.Body.String(), "shadow-held")

		pEval := readEvalRecord(t, primaryRDB, defaultPrimaryEvalQueue, "team-a", "req-wait-both")
		sEval := readEvalRecord(t, primaryRDB, defaultShadowEvalQueue, "team-a", "req-wait-both")
		assert.JSONEq(t, `{"model":"test-model","prompt":"wait-both"}`, pEval.RequestPayload)
		assert.JSONEq(t, `{"model":"test-model","prompt":"wait-both"}`, sEval.RequestPayload)
		assert.Contains(t, sEval.Payload, "shadow-held")
		assert.InDelta(t, 1.0, counterMetricValue(t, reg, "llm_d_coordinator_mirror_wait_outcomes_total", map[string]string{
			"outcome": "completed",
		}), 1e-9)
	})

	t.Run("wait_for_response=true still returns primary response when shadow times out", func(t *testing.T) {
		coordmetrics.Reset()
		reg := prometheus.NewRegistry()
		require.NoError(t, coordmetrics.Register(reg))

		step, primaryRDB, _ := newMirrorTestStep(
			t,
			map[string]any{"wait_for_response": true},
			map[string]any{"timeouts": map[string]any{"wait": map[string]any{"default_seconds": 1}}},
		)
		reqCtx, rec := asyncReqCtx(t, `{"model":"test-model","prompt":"wait-shadow-timeout"}`, map[string]string{
			defaultModeHeader:   "wait",
			defaultTenantHeader: "team-a",
		})
		reqCtx.RequestID = "req-wait-timeout"

		pRes, err := json.Marshal(api.ResultMessage{StatusCode: 200, Payload: `{"choices":[{"text":"primary-survived-shadow-timeout"}]}`})
		require.NoError(t, err)
		require.NoError(t, primaryRDB.LPush(t.Context(), resultKey("team-a", "req-wait-timeout"), string(pRes)).Err())

		err = step.Execute(t.Context(), reqCtx)
		require.True(t, errors.Is(err, pipeline.ErrPipelineDone))
		assert.Equal(t, http.StatusOK, rec.Code)
		assert.Contains(t, rec.Body.String(), "primary-survived-shadow-timeout")
		assert.InDelta(t, 1.0, counterMetricValue(t, reg, "llm_d_coordinator_mirror_wait_outcomes_total", map[string]string{
			"outcome": "timeout",
		}), 1e-9)
	})
}

func TestMirroringTrafficFractionZeroSkipsAll(t *testing.T) {
	coordmetrics.Reset()
	reg := prometheus.NewRegistry()
	require.NoError(t, coordmetrics.Register(reg))

	step, _, shadowRDB := newMirrorTestStep(t, map[string]any{"traffic_fraction": 0.0}, nil)
	reqCtx, rec := asyncReqCtx(t, `{"model":"test-model","prompt":"no-mirror"}`, map[string]string{
		defaultModeHeader:   "enqueue",
		defaultTenantHeader: "team-a",
	})
	reqCtx.RequestID = "req-frac-zero"

	err := step.Execute(t.Context(), reqCtx)
	require.True(t, errors.Is(err, pipeline.ErrPipelineDone))
	assert.Equal(t, http.StatusAccepted, rec.Code)

	sMembers, err := shadowRDB.ZRange(t.Context(), "shadow-team-a", 0, -1).Result()
	require.NoError(t, err)
	assert.Empty(t, sMembers)
	assert.InDelta(t, 1.0, counterMetricValue(t, reg, "llm_d_coordinator_mirror_requests_total", map[string]string{
		"model_name": "test-model", "mode": "enqueue", "status": "skipped_sampling",
	}), 1e-9)
}

func TestMirroringMultiTargetAndTenantIsolation(t *testing.T) {
	primaryMR := miniredis.RunT(t)
	shadow1MR := miniredis.RunT(t)
	shadow2MR := miniredis.RunT(t)

	rawStep, err := New(nil, map[string]any{
		"redis_url":   "redis://" + primaryMR.Addr(),
		"wakeup_mode": "poll",
		"mirroring_config": []any{
			map[string]any{
				"redis_url":  "redis://" + shadow1MR.Addr(),
				"eval_queue": "eval:shadow-a",
				"headers": map[string]any{
					"x-llm-d-pool":               "shadow-a",
					"x-llm-d-model-name-rewrite": "model-cand-a",
				},
			},
			map[string]any{
				"redis_url":  "redis://" + shadow2MR.Addr(),
				"eval_queue": "eval:shadow-b",
				"headers": map[string]any{
					"x-llm-d-pool":               "shadow-b",
					"x-llm-d-model-name-rewrite": "model-cand-b",
				},
			},
		},
	})
	require.NoError(t, err)
	step := rawStep.(*Step)
	t.Cleanup(func() { _ = step.Close() })

	primaryRDB := redis.NewClient(&redis.Options{Addr: primaryMR.Addr()})
	shadow1RDB := redis.NewClient(&redis.Options{Addr: shadow1MR.Addr()})
	shadow2RDB := redis.NewClient(&redis.Options{Addr: shadow2MR.Addr()})
	t.Cleanup(func() {
		_ = primaryRDB.Close()
		_ = shadow1RDB.Close()
		_ = shadow2RDB.Close()
	})

	pipe := pipeline.New([]pipeline.Step{
		step,
		&stubDecodeStep{status: http.StatusOK, body: `{"choices":[{"text":"primary-ok"}]}`},
	})

	// Two different tenants send the exact same x-request-id.
	for _, tc := range []struct {
		tenant string
		prompt string
	}{
		{tenant: "team-a", prompt: "secret-a"},
		{tenant: "team-b", prompt: "secret-b"},
	} {
		reqCtx, rec := asyncReqCtx(t, `{"model":"base-model","prompt":"`+tc.prompt+`"}`, map[string]string{
			defaultModeHeader:   "passthrough",
			defaultTenantHeader: tc.tenant,
		})
		reqCtx.RequestID = "shared-req-id"
		require.NoError(t, pipe.Execute(t.Context(), reqCtx))
		assert.Equal(t, http.StatusOK, rec.Code)

		require.Eventually(t, func() bool {
			n, err := primaryRDB.Exists(t.Context(), mirrorMetaKey(envelopeID(tc.tenant, "shared-req-id"))).Result()
			return err == nil && n == 1
		}, 2*time.Second, 20*time.Millisecond)

		pushShadowResultFor(t, shadow1RDB, tc.tenant, "shared-req-id", `{"choices":[{"text":"cand-a-`+tc.tenant+`"}]}`)
		pushShadowResultFor(t, shadow2RDB, tc.tenant, "shared-req-id", `{"choices":[{"text":"cand-b-`+tc.tenant+`"}]}`)
	}

	// Verify both tenants kept isolated prompts and answers across primary + both shadow eval queues.
	for _, tc := range []struct {
		tenant string
		prompt string
	}{
		{tenant: "team-a", prompt: "secret-a"},
		{tenant: "team-b", prompt: "secret-b"},
	} {
		pRec := readEvalRecord(t, primaryRDB, defaultPrimaryEvalQueue, tc.tenant, "shared-req-id")
		assert.Contains(t, pRec.RequestPayload, tc.prompt)

		s1Rec := readEvalRecord(t, primaryRDB, "eval:shadow-a", tc.tenant, "shared-req-id")
		assert.Equal(t, "model-cand-a", s1Rec.TargetModel)
		assert.Contains(t, s1Rec.RequestPayload, tc.prompt)
		assert.Contains(t, s1Rec.Payload, "cand-a-"+tc.tenant)

		s2Rec := readEvalRecord(t, primaryRDB, "eval:shadow-b", tc.tenant, "shared-req-id")
		assert.Equal(t, "model-cand-b", s2Rec.TargetModel)
		assert.Contains(t, s2Rec.RequestPayload, tc.prompt)
		assert.Contains(t, s2Rec.Payload, "cand-b-"+tc.tenant)
	}
}

func TestMirroringCrossReplicaMetadataRecovery(t *testing.T) {
	primaryMR := miniredis.RunT(t)
	shadowMR := miniredis.RunT(t)

	makeReplica := func() *Step {
		raw, err := New(nil, map[string]any{
			"redis_url":   "redis://" + primaryMR.Addr(),
			"wakeup_mode": "poll",
			"mirroring_config": []any{map[string]any{
				"redis_url": "redis://" + shadowMR.Addr(),
				"headers":   map[string]any{"x-llm-d-model-name-rewrite": "v2-model"},
			}},
		})
		require.NoError(t, err)
		return raw.(*Step)
	}

	// Replica A mirrors the request, then shuts down before shadow completes.
	replicaA := makeReplica()
	pipeA := pipeline.New([]pipeline.Step{
		replicaA,
		&stubDecodeStep{status: http.StatusOK, body: `{"choices":[{"text":"primary-a"}]}`},
	})
	reqCtx, _ := asyncReqCtx(t, `{"model":"v1-model","prompt":"cross-replica-prompt"}`, map[string]string{
		defaultModeHeader:   "passthrough",
		defaultTenantHeader: "team-a",
	})
	reqCtx.RequestID = "req-xreplica-1"
	require.NoError(t, pipeA.Execute(t.Context(), reqCtx))

	primaryRDB := redis.NewClient(&redis.Options{Addr: primaryMR.Addr()})
	shadowRDB := redis.NewClient(&redis.Options{Addr: shadowMR.Addr()})
	t.Cleanup(func() {
		_ = primaryRDB.Close()
		_ = shadowRDB.Close()
	})
	require.Eventually(t, func() bool {
		n, err := primaryRDB.Exists(t.Context(), mirrorMetaKey(envelopeID("team-a", "req-xreplica-1"))).Result()
		return err == nil && n == 1
	}, 2*time.Second, 20*time.Millisecond)
	require.NoError(t, replicaA.Close())

	// Replica B starts fresh and claims the shadow result; it recovers full metadata from Redis.
	replicaB := makeReplica()
	t.Cleanup(func() { _ = replicaB.Close() })
	pushShadowResultFor(t, shadowRDB, "team-a", "req-xreplica-1", `{"choices":[{"text":"shadow-b"}]}`)

	sEval := readEvalRecord(t, primaryRDB, defaultShadowEvalQueue, "team-a", "req-xreplica-1")
	assert.Equal(t, "v1-model", sEval.Model)
	assert.Equal(t, "v2-model", sEval.TargetModel)
	assert.Equal(t, "passthrough", sEval.Mode)
	assert.JSONEq(t, `{"model":"v1-model","prompt":"cross-replica-prompt"}`, sEval.RequestPayload)
	assert.Contains(t, sEval.Payload, "shadow-b")
}

type memoryEvalTransport struct {
	mu                sync.Mutex
	records           map[string]map[string]EvalRecord
	lookupUnsupported bool
	closed            atomic.Bool
}

func newMemoryEvalTransport(lookupUnsupported bool) *memoryEvalTransport {
	return &memoryEvalTransport{
		records:           make(map[string]map[string]EvalRecord),
		lookupUnsupported: lookupUnsupported,
	}
}

func (m *memoryEvalTransport) store(_ context.Context, queue, entryKey string, rec EvalRecord) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.records[queue] == nil {
		m.records[queue] = make(map[string]EvalRecord)
	}
	m.records[queue][entryKey] = rec
	return nil
}

func (m *memoryEvalTransport) exists(_ context.Context, queue, entryKey string) (bool, error) {
	if m.lookupUnsupported {
		return false, errEvalLookupUnsupported
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	_, ok := m.records[queue][entryKey]
	return ok, nil
}

func (m *memoryEvalTransport) close() error {
	m.closed.Store(true)
	return nil
}

func (m *memoryEvalTransport) get(queue, tenant, requestID string) (EvalRecord, bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	rec, ok := m.records[queue][envelopeID(tenant, requestID)]
	return rec, ok
}

func TestEvalTransportPluggableCustomAndDedicatedRedis(t *testing.T) {
	t.Run("dedicated redis eval_transport bounds max_entries and applies ttl_seconds", func(t *testing.T) {
		coordmetrics.Reset()
		reg := prometheus.NewRegistry()
		require.NoError(t, coordmetrics.Register(reg))

		evalMR := miniredis.RunT(t)
		evalRDB := redis.NewClient(&redis.Options{Addr: evalMR.Addr()})
		t.Cleanup(func() { _ = evalRDB.Close() })

		step, primaryRDB, shadowRDB := newMirrorTestStep(t, nil, map[string]any{
			"eval_transport": map[string]any{
				"type": evalTransportTypeRedis,
				"params": map[string]any{
					"redis_url":   "redis://" + evalMR.Addr(),
					"max_entries": 2,
					"ttl_seconds": 3600,
				},
			},
		})
		pipe := pipeline.New([]pipeline.Step{
			step,
			&stubDecodeStep{status: http.StatusOK, body: `{"choices":[{"text":"primary-dedicated"}]}`},
		})

		for _, id := range []string{"req-dedicated-1", "req-dedicated-2", "req-dedicated-3"} {
			reqCtx, rec := asyncReqCtx(t, `{"model":"test-model","prompt":"`+id+`"}`, map[string]string{
				defaultModeHeader:   "passthrough",
				defaultTenantHeader: "team-a",
			})
			reqCtx.RequestID = id
			require.NoError(t, pipe.Execute(t.Context(), reqCtx))
			assert.Equal(t, http.StatusOK, rec.Code)
			// Wait for each async write to complete in order so max_entries=2 deterministically evicts req-dedicated-1.
			_ = readEvalRecord(t, evalRDB, defaultPrimaryEvalQueue, "team-a", id)
		}

		// Wait for the 3rd primary record to land; max_entries=2 evicts req-dedicated-1.
		pEval := readEvalRecord(t, evalRDB, defaultPrimaryEvalQueue, "team-a", "req-dedicated-3")
		assert.JSONEq(t, `{"model":"test-model","prompt":"req-dedicated-3"}`, pEval.RequestPayload)

		require.Eventually(t, func() bool {
			n, err := evalRDB.HLen(t.Context(), defaultPrimaryEvalQueue).Result()
			return err == nil && n == 2
		}, 2*time.Second, 20*time.Millisecond)

		evicted, err := evalRDB.HExists(t.Context(), defaultPrimaryEvalQueue, envelopeID("team-a", "req-dedicated-1")).Result()
		require.NoError(t, err)
		assert.False(t, evicted, "oldest entry must be evicted when max_entries is exceeded")
		assert.InDelta(t, 1.0, counterMetricValue(t, reg, "llm_d_coordinator_mirror_eval_evicted_total", map[string]string{
			"pool": "primary",
		}), 1e-9)

		ttl, err := evalRDB.TTL(t.Context(), defaultPrimaryEvalQueue).Result()
		require.NoError(t, err)
		assert.Greater(t, ttl, time.Duration(0))

		// Verify shadow also lands in dedicated Redis and primary broker Redis is untouched.
		pushShadowResultFor(t, shadowRDB, "team-a", "req-dedicated-3", `{"choices":[{"text":"shadow-dedicated"}]}`)
		sEval := readEvalRecord(t, evalRDB, defaultShadowEvalQueue, "team-a", "req-dedicated-3")
		assert.Contains(t, sEval.Payload, "shadow-dedicated")

		existsInPrimary, err := primaryRDB.HExists(t.Context(), defaultPrimaryEvalQueue, envelopeID("team-a", "req-dedicated-3")).Result()
		require.NoError(t, err)
		assert.False(t, existsInPrimary)
	})

	t.Run("custom registered evalTransport replaces Redis and supports write-only wait_for_response", func(t *testing.T) {
		const transportName = "test-custom-memory-writeonly"
		var created *memoryEvalTransport
		var gotTag string
		registerEvalTransport(transportName, func(params map[string]any, _ evalTransportDeps) (evalTransport, error) {
			if tag, ok := params["tag"].(string); ok {
				gotTag = tag
			}
			created = newMemoryEvalTransport(true)
			return created, nil
		})
		t.Cleanup(func() {
			evalTransportMu.Lock()
			delete(evalTransportRegistry, transportName)
			evalTransportMu.Unlock()
		})

		step, primaryRDB, shadowRDB := newMirrorTestStep(
			t,
			map[string]any{"wait_for_response": true},
			map[string]any{
				"eval_transport": map[string]any{
					"type":   transportName,
					"params": map[string]any{"tag": "custom-v1"},
				},
			},
		)
		require.NotNil(t, created)
		assert.Equal(t, "custom-v1", gotTag)

		reqCtx, rec := asyncReqCtx(t, `{"model":"test-model","prompt":"custom-transport"}`, map[string]string{
			defaultModeHeader:   "wait",
			defaultTenantHeader: "team-a",
		})
		reqCtx.RequestID = "req-custom-1"

		pRes, err := json.Marshal(api.ResultMessage{StatusCode: 200, Payload: `{"choices":[{"text":"primary-custom"}]}`})
		require.NoError(t, err)
		require.NoError(t, primaryRDB.LPush(t.Context(), resultKey("team-a", "req-custom-1"), string(pRes)).Err())

		go func() {
			time.Sleep(150 * time.Millisecond)
			pushShadowResultFor(t, shadowRDB, "team-a", "req-custom-1", `{"choices":[{"text":"shadow-custom"}]}`)
		}()

		err = step.Execute(t.Context(), reqCtx)
		require.True(t, errors.Is(err, pipeline.ErrPipelineDone))
		assert.Equal(t, http.StatusOK, rec.Code)
		assert.Contains(t, rec.Body.String(), "primary-custom")

		require.Eventually(t, func() bool {
			pEval, ok := created.get(defaultPrimaryEvalQueue, "team-a", "req-custom-1")
			return ok && pEval.RequestPayload != ""
		}, 2*time.Second, 20*time.Millisecond)

		pEval, ok := created.get(defaultPrimaryEvalQueue, "team-a", "req-custom-1")
		require.True(t, ok)
		assert.JSONEq(t, `{"model":"test-model","prompt":"custom-transport"}`, pEval.RequestPayload)
		assert.Contains(t, pEval.Payload, "primary-custom")

		sEval, ok := created.get(defaultShadowEvalQueue, "team-a", "req-custom-1")
		require.True(t, ok)
		assert.JSONEq(t, `{"model":"test-model","prompt":"custom-transport"}`, sEval.RequestPayload)
		assert.Contains(t, sEval.Payload, "shadow-custom")

		// Verify Pipeline.Close() closes Step and its custom evalTransport.
		pipe := pipeline.New([]pipeline.Step{step})
		require.NoError(t, pipe.Close())
		assert.True(t, created.closed.Load())
	})

	t.Run("unknown eval_transport type is rejected", func(t *testing.T) {
		primaryMR := miniredis.RunT(t)
		shadowMR := miniredis.RunT(t)
		_, err := New(nil, map[string]any{
			"redis_url":   "redis://" + primaryMR.Addr(),
			"wakeup_mode": "poll",
			"eval_transport": map[string]any{
				"type": "nonexistent-transport",
			},
			"mirroring_config": []any{map[string]any{
				"redis_url": "redis://" + shadowMR.Addr(),
			}},
		})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "unknown eval_transport.type")
		assert.Contains(t, err.Error(), evalTransportTypeRedis)
	})
}

func TestMirroringCloseDrainsQueuedJobs(t *testing.T) {
	step, primaryRDB, shadowRDB := newMirrorTestStep(t, nil, nil)
	pipe := pipeline.New([]pipeline.Step{
		step,
		&stubDecodeStep{status: http.StatusOK, body: `{"choices":[{"text":"drain-primary"}]}`},
	})

	reqCtx, rec := asyncReqCtx(t, `{"model":"test-model","prompt":"drain-me"}`, map[string]string{
		defaultModeHeader:   "passthrough",
		defaultTenantHeader: "team-a",
	})
	reqCtx.RequestID = "req-drain-1"

	require.NoError(t, pipe.Execute(t.Context(), reqCtx))
	assert.Equal(t, http.StatusOK, rec.Code)

	// Immediately close; close() must drain submitCh and evalWriteCh before returning.
	require.NoError(t, step.Close())

	// Primary eval record and shadow queue submission must both be persisted.
	raw, err := primaryRDB.HGet(t.Context(), defaultPrimaryEvalQueue, envelopeID("team-a", "req-drain-1")).Result()
	require.NoError(t, err)
	assert.Contains(t, raw, "drain-primary")
	assert.Contains(t, raw, "drain-me")

	sMembers, err := shadowRDB.ZRange(t.Context(), "shadow-team-a", 0, -1).Result()
	require.NoError(t, err)
	assert.Len(t, sMembers, 1)
}

func TestMirroringDeleteRemovesPendingAndSweeperPagesPastStalled(t *testing.T) {
	step, primaryRDB, _ := newMirrorTestStep(t, nil, nil)
	r := chi.NewRouter()
	step.RegisterRoutes(r)

	// 1. DELETE /v1/requests/{id} removes the entry from mirror:primary:pending.
	reqCtx, rec := asyncReqCtx(t, `{"model":"test-model","prompt":"cancel-me"}`, map[string]string{
		defaultModeHeader:   "enqueue",
		defaultTenantHeader: "team-a",
	})
	reqCtx.RequestID = "req-cancel-1"
	err := step.Execute(t.Context(), reqCtx)
	require.True(t, errors.Is(err, pipeline.ErrPipelineDone))
	require.Equal(t, http.StatusAccepted, rec.Code)

	cancelKey := envelopeID("team-a", "req-cancel-1")
	require.Eventually(t, func() bool {
		_, err := primaryRDB.ZScore(t.Context(), mirrorPrimaryPendingKey, cancelKey).Result()
		return err == nil
	}, 2*time.Second, 20*time.Millisecond)

	delReq := httptest.NewRequest(http.MethodDelete, "/v1/requests/req-cancel-1", nil)
	delReq.Header.Set(defaultTenantHeader, "team-a")
	delRec := httptest.NewRecorder()
	r.ServeHTTP(delRec, delReq)
	assert.Equal(t, http.StatusNoContent, delRec.Code)

	_, err = primaryRDB.ZScore(t.Context(), mirrorPrimaryPendingKey, cancelKey).Result()
	assert.ErrorIs(t, err, redis.Nil, "DELETE must remove entry from mirror:primary:pending")

	// 2. Seed >primarySweepBatchSize stalled entries at the front of mirror:primary:pending
	//    and one ready entry behind them; sweeper must page past stalled entries and record it.
	baseScore := float64(time.Now().Add(30 * time.Minute).Unix())
	for i := range primarySweepBatchSize + 5 {
		require.NoError(t, primaryRDB.ZAdd(t.Context(), mirrorPrimaryPendingKey, redis.Z{
			Score:  baseScore + float64(i),
			Member: envelopeID("team-a", "stalled-"+strconv.Itoa(i)),
		}).Err())
	}
	readyID := "req-behind-stalled"
	readyKey := envelopeID("team-a", readyID)
	require.NoError(t, primaryRDB.ZAdd(t.Context(), mirrorPrimaryPendingKey, redis.Z{
		Score:  baseScore + float64(primarySweepBatchSize+50),
		Member: readyKey,
	}).Err())
	metaRaw, err := json.Marshal(mirroredReqMeta{
		Tenant:         "team-a",
		Model:          "test-model",
		Mode:           asyncModeEnqueue,
		RequestPayload: `{"model":"test-model","prompt":"behind-stalled"}`,
	})
	require.NoError(t, err)
	require.NoError(t, primaryRDB.Set(t.Context(), mirrorMetaKey(readyKey), metaRaw, time.Hour).Err())
	pRes, err := json.Marshal(api.ResultMessage{StatusCode: http.StatusOK, Payload: `{"choices":[{"text":"swept-page-2"}]}`})
	require.NoError(t, err)
	require.NoError(t, primaryRDB.LPush(t.Context(), resultKey("team-a", readyID), string(pRes)).Err())

	pEval := readEvalRecord(t, primaryRDB, defaultPrimaryEvalQueue, "team-a", readyID)
	assert.JSONEq(t, `{"model":"test-model","prompt":"behind-stalled"}`, pEval.RequestPayload)
	assert.Contains(t, pEval.Payload, "swept-page-2")
}

func TestMirroringPerModelFiltering(t *testing.T) {
	primaryMR := miniredis.RunT(t)
	qwenShadowMR := miniredis.RunT(t)
	gemmaShadowMR := miniredis.RunT(t)

	// Empty model entry in models list must be rejected.
	_, err := New(nil, map[string]any{
		"redis_url":   "redis://" + primaryMR.Addr(),
		"wakeup_mode": "poll",
		"mirroring_config": []any{map[string]any{
			"redis_url": "redis://" + qwenShadowMR.Addr(),
			"models":    []any{""},
		}},
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "mirroring_config[0].models[0]")

	rawStep, err := New(nil, map[string]any{
		"redis_url":   "redis://" + primaryMR.Addr(),
		"wakeup_mode": "poll",
		"mirroring_config": []any{
			map[string]any{
				"redis_url":  "redis://" + qwenShadowMR.Addr(),
				"models":     []any{"qwen"},
				"eval_queue": "eval:qwen-v2",
				"headers":    map[string]any{"x-llm-d-model-name-rewrite": "qwen-v2"},
			},
			map[string]any{
				"redis_url":  "redis://" + gemmaShadowMR.Addr(),
				"models":     []any{"gemma"},
				"eval_queue": "eval:gemma-v2",
				"headers":    map[string]any{"x-llm-d-model-name-rewrite": "gemma-v2"},
			},
		},
	})
	require.NoError(t, err)
	step := rawStep.(*Step)
	t.Cleanup(func() { _ = step.Close() })

	qwenRDB := redis.NewClient(&redis.Options{Addr: qwenShadowMR.Addr()})
	gemmaRDB := redis.NewClient(&redis.Options{Addr: gemmaShadowMR.Addr()})
	t.Cleanup(func() {
		_ = qwenRDB.Close()
		_ = gemmaRDB.Close()
	})

	pipe := pipeline.New([]pipeline.Step{
		step,
		&stubDecodeStep{status: http.StatusOK, body: `{"choices":[{"text":"ok"}]}`},
	})

	for _, tc := range []struct {
		id    string
		model string
	}{
		{id: "req-qwen", model: "qwen"},
		{id: "req-gemma", model: "gemma"},
		{id: "req-llama", model: "llama"},
	} {
		reqCtx, rec := asyncReqCtx(t, `{"model":"`+tc.model+`","prompt":"hi"}`, map[string]string{
			defaultModeHeader:   "passthrough",
			defaultTenantHeader: "team-a",
		})
		reqCtx.RequestID = tc.id
		require.NoError(t, pipe.Execute(t.Context(), reqCtx))
		assert.Equal(t, http.StatusOK, rec.Code)
	}

	require.NoError(t, step.Close())

	qwenMembers, err := qwenRDB.ZRange(t.Context(), defaultShadowQueue, 0, -1).Result()
	require.NoError(t, err)
	require.Len(t, qwenMembers, 1, "only qwen requests must be mirrored to qwen shadow")
	assert.Contains(t, qwenMembers[0], "req-qwen")

	gemmaMembers, err := gemmaRDB.ZRange(t.Context(), defaultShadowQueue, 0, -1).Result()
	require.NoError(t, err)
	require.Len(t, gemmaMembers, 1, "only gemma requests must be mirrored to gemma shadow")
	assert.Contains(t, gemmaMembers[0], "req-gemma")
}
