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
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/go-chi/chi/v5"
	"github.com/go-logr/logr"
	"github.com/llm-d/llm-d-async/api"
	"github.com/llm-d/llm-d-async/producer"
	"github.com/prometheus/client_golang/prometheus"
	dto "github.com/prometheus/client_model/go"
	"github.com/redis/go-redis/v9"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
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

func counterMetricValue(t require.TestingT, reg *prometheus.Registry, name string, wantLabels map[string]string) float64 {
	if h, ok := t.(interface{ Helper() }); ok {
		h.Helper()
	}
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
            timeout_seconds: 120
            routes:
              - mode: "enqueue"
                queue: "shadow-background"
                tier: "batch"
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
	assert.Equal(t, int64(120), m.TimeoutSeconds)
	assert.Equal(t, "shadow", m.Headers["x-llm-d-pool"])
	assert.Equal(t, "qwen-v2", m.targetModel("qwen"))
	q, tier := m.route(asyncModeWait, "qwen", "gold")
	assert.Equal(t, "shadow-gold", q)
	assert.Equal(t, "interactive", tier)
	q, tier = m.route(asyncModeEnqueue, "qwen", "gold")
	assert.Equal(t, "shadow-background", q)
	assert.Equal(t, "batch", tier)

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
			name: "route with unknown mode",
			mirrorCfg: []any{map[string]any{
				"redis_url": "redis://" + shadowMR.Addr(),
				"routes":    []any{map[string]any{"mode": "Enqueue"}},
			}},
			wantErr: `mirroring_config[0].routes[0].mode must be passthrough, enqueue, or wait, got "Enqueue"`,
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
	assert.Empty(t, shadowEval.RequestPayload, "shadow record must omit request_payload (joined by request_id)")
	assert.Contains(t, shadowEval.Payload, "new-model-answer")

	// Verify passthrough never writes the prompt into primary Redis (neither mirror:meta nor mirror:primary:req).
	metaRaw, err := primaryRDB.Get(t.Context(), mirrorMetaKey(envelopeID("team-a", "req-pass-1"))).Result()
	require.NoError(t, err)
	assert.NotContains(t, metaRaw, `"prompt":"hello"`)
	var storedMeta mirroredReqMeta
	require.NoError(t, json.Unmarshal([]byte(metaRaw), &storedMeta))
	assert.Greater(t, storedMeta.EnqueuedAtUnixMs, int64(1_000_000_000_000), "enqueue timestamp must use millisecond precision")
	reqKeyExists, err := primaryRDB.Exists(t.Context(), mirrorPrimaryReqKey(envelopeID("team-a", "req-pass-1"))).Result()
	require.NoError(t, err)
	assert.Equal(t, int64(0), reqKeyExists, "passthrough must not store mirror:primary:req")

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

	require.NoError(t, step.Close())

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

	step, primaryRDB, shadowRDB := newMirrorTestStep(t, nil, map[string]any{
		"fetch_grace_seconds": 0,
	})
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

	entryKey := envelopeID("team-a", "req-enq-1")
	// Pending entry and bounded prompt key must already exist in primary Redis before 202 returned.
	_, err = primaryRDB.ZScore(t.Context(), mirrorPrimaryPendingKey, entryKey).Result()
	require.NoError(t, err, "mirror:primary:pending must be written before 202 returns")
	reqKeyExists, err := primaryRDB.Exists(t.Context(), mirrorPrimaryReqKey(entryKey)).Result()
	require.NoError(t, err)
	assert.Equal(t, int64(1), reqKeyExists, "mirror:primary:req must exist while enqueue request is pending")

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

	// Client fetches /v1/requests/req-enq-1 (with fetch_grace_seconds=0) and receives ONLY the primary response.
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
	assert.Empty(t, sEval.RequestPayload)
	assert.Contains(t, sEval.Payload, "shadow-enq")

	// Temporary enqueue prompt key must be deleted once primary eval record is claimed.
	reqKeyExists, err = primaryRDB.Exists(t.Context(), mirrorPrimaryReqKey(entryKey)).Result()
	require.NoError(t, err)
	assert.Equal(t, int64(0), reqKeyExists, "mirror:primary:req must be deleted on fetch claim")

	// Run a sweeper pass and verify primary was counted exactly once (no double-count between fetch & sweeper).
	step.mirrors.sweepPrimaryPendingOnce(t.Context())
	require.NoError(t, step.Close())
	assert.InDelta(t, 1.0, counterMetricValue(t, reg, "llm_d_coordinator_mirror_results_stored_total", map[string]string{
		"pool": "primary", "status": "success",
	}), 1e-9)
}

func TestMirroringWaitModeReturnsOnPrimaryCompletion(t *testing.T) {
	step, primaryRDB, shadowRDB := newMirrorTestStep(t, nil, nil)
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
	assert.Empty(t, sEval.RequestPayload)
	assert.Contains(t, sEval.Payload, "shadow-later")

	// Wait mode completion must never write a temporary prompt key to primary Redis.
	reqKeyExists, err := primaryRDB.Exists(t.Context(), mirrorPrimaryReqKey(envelopeID("team-a", "req-wait-nowait"))).Result()
	require.NoError(t, err)
	assert.Equal(t, int64(0), reqKeyExists)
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
		assert.Empty(t, s1Rec.RequestPayload)
		assert.Contains(t, s1Rec.Payload, "cand-a-"+tc.tenant)

		s2Rec := readEvalRecord(t, primaryRDB, "eval:shadow-b", tc.tenant, "shared-req-id")
		assert.Equal(t, "model-cand-b", s2Rec.TargetModel)
		assert.Empty(t, s2Rec.RequestPayload)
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
	assert.Empty(t, sEval.RequestPayload)
	assert.Contains(t, sEval.Payload, "shadow-b")
}

type memoryEvalTransport struct {
	mu      sync.Mutex
	records map[string]map[string]EvalRecord
	closed  atomic.Bool
}

func newMemoryEvalTransport() *memoryEvalTransport {
	return &memoryEvalTransport{
		records: make(map[string]map[string]EvalRecord),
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

func (m *memoryEvalTransport) close() error {
	m.closed.Store(true)
	return nil
}

func (m *memoryEvalTransport) get(queue, entryKey string) (EvalRecord, bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	rec, ok := m.records[queue][entryKey]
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
		require.EventuallyWithT(t, func(c *assert.CollectT) {
			assert.InDelta(c, 1.0, counterMetricValue(c, reg, "llm_d_coordinator_mirror_eval_evicted_total", map[string]string{
				"pool": "primary",
			}), 1e-9)
		}, 2*time.Second, 20*time.Millisecond)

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

	t.Run("injected_eval_transport_replaces_redis", func(t *testing.T) {
		primaryMR := miniredis.RunT(t)
		shadowMR := miniredis.RunT(t)

		primaryRDB := redis.NewClient(&redis.Options{Addr: primaryMR.Addr()})
		shadowRDB := redis.NewClient(&redis.Options{Addr: shadowMR.Addr()})
		t.Cleanup(func() {
			_ = primaryRDB.Close()
			_ = shadowRDB.Close()
		})

		cfg, err := parseAsyncBrokerConfig(map[string]any{
			"redis_url":     "redis://" + primaryMR.Addr(),
			"wakeup_mode":   "poll",
			"default_queue": "primary-default",
			"mirroring_config": []any{map[string]any{
				"redis_url": "redis://" + shadowMR.Addr(),
			}},
		})
		require.NoError(t, err)

		prod, err := producer.NewRedisSortedSetProducer(producer.RedisSortedSetConfig{
			RequestQueueName: cfg.DefaultQueue,
			ResultQueueName:  resultKeyPrefix + "unrouted",
		}, producer.WithRedisClient(primaryRDB))
		require.NoError(t, err)

		created := newMemoryEvalTransport()
		logger := logr.Discard()
		mirrors, err := newMirrorManager(cfg.MirroringConfig, cfg.EvalQueue, created, primaryRDB, logger)
		require.NoError(t, err)

		step := &Step{
			cfg:           cfg,
			rdb:           primaryRDB,
			sub:           prod,
			quota:         &asyncQuotaClassifier{rdb: primaryRDB, cfg: cfg.Quota, logger: logger},
			evalTransport: created,
			mirrors:       mirrors,
			logger:        logger,
		}
		t.Cleanup(func() { _ = step.Close() })

		reqCtx, rec := asyncReqCtx(t, `{"model":"test-model","prompt":"custom-transport"}`, map[string]string{
			defaultModeHeader:   "wait",
			defaultTenantHeader: "team-a",
		})
		reqCtx.RequestID = "req-custom-1"

		pRes, err := json.Marshal(api.ResultMessage{StatusCode: 200, Payload: `{"choices":[{"text":"primary-custom"}]}`})
		require.NoError(t, err)
		require.NoError(t, primaryRDB.LPush(t.Context(), resultKey("team-a", "req-custom-1"), string(pRes)).Err())

		err = step.Execute(t.Context(), reqCtx)
		require.True(t, errors.Is(err, pipeline.ErrPipelineDone))
		assert.Equal(t, http.StatusOK, rec.Code)
		assert.Contains(t, rec.Body.String(), "primary-custom")

		require.Eventually(t, func() bool {
			n, err := primaryRDB.Exists(t.Context(), mirrorMetaKey(envelopeID("team-a", "req-custom-1"))).Result()
			return err == nil && n == 1
		}, 2*time.Second, 20*time.Millisecond)
		pushShadowResultFor(t, shadowRDB, "team-a", "req-custom-1", `{"choices":[{"text":"shadow-custom"}]}`)

		entryKey := envelopeID("team-a", "req-custom-1")
		require.Eventually(t, func() bool {
			_, pOK := created.get(defaultPrimaryEvalQueue, entryKey)
			_, sOK := created.get(defaultShadowEvalQueue, entryKey)
			return pOK && sOK
		}, 2*time.Second, 20*time.Millisecond)

		pEval, ok := created.get(defaultPrimaryEvalQueue, entryKey)
		require.True(t, ok)
		assert.JSONEq(t, `{"model":"test-model","prompt":"custom-transport"}`, pEval.RequestPayload)
		assert.Contains(t, pEval.Payload, "primary-custom")

		sEval, ok := created.get(defaultShadowEvalQueue, entryKey)
		require.True(t, ok)
		assert.Empty(t, sEval.RequestPayload)
		assert.Contains(t, sEval.Payload, "shadow-custom")

		// Verify Pipeline.Close() closes Step and its evalTransport.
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
	_, err = primaryRDB.ZScore(t.Context(), mirrorPrimaryPendingKey, cancelKey).Result()
	require.NoError(t, err)
	exists, err := primaryRDB.Exists(t.Context(), mirrorPrimaryReqKey(cancelKey)).Result()
	require.NoError(t, err)
	assert.Equal(t, int64(1), exists)

	delReq := httptest.NewRequest(http.MethodDelete, "/v1/requests/req-cancel-1", nil)
	delReq.Header.Set(defaultTenantHeader, "team-a")
	delRec := httptest.NewRecorder()
	r.ServeHTTP(delRec, delReq)
	assert.Equal(t, http.StatusNoContent, delRec.Code)

	_, err = primaryRDB.ZScore(t.Context(), mirrorPrimaryPendingKey, cancelKey).Result()
	assert.ErrorIs(t, err, redis.Nil, "DELETE must remove entry from mirror:primary:pending")
	exists, err = primaryRDB.Exists(t.Context(), mirrorPrimaryReqKey(cancelKey)).Result()
	require.NoError(t, err)
	assert.Equal(t, int64(0), exists, "DELETE must remove mirror:primary:req")

	// 2. Expired pending entries are removed together with their temporary prompt keys.
	expiredKey := envelopeID("team-a", "req-expired-1")
	require.NoError(t, primaryRDB.ZAdd(t.Context(), mirrorPrimaryPendingKey, redis.Z{
		Score:  float64(time.Now().Add(-time.Minute).Unix()),
		Member: expiredKey,
	}).Err())
	require.NoError(t, primaryRDB.Set(t.Context(), mirrorPrimaryReqKey(expiredKey), `{"prompt":"expired"}`, time.Hour).Err())

	// 3. Seed >primarySweepBatchSize stalled entries at the front of mirror:primary:pending
	//    and one ready entry behind them; rolling-cursor sweeper advances one batch per tick
	//    and records the ready entry on tick 2 while deleting its temporary prompt key.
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
		Tenant: "team-a",
		Model:  "test-model",
		Mode:   asyncModeEnqueue,
	})
	require.NoError(t, err)
	require.NoError(t, primaryRDB.Set(t.Context(), mirrorMetaKey(readyKey), metaRaw, time.Hour).Err())
	require.NoError(t, primaryRDB.Set(t.Context(), mirrorPrimaryReqKey(readyKey), `{"model":"test-model","prompt":"behind-stalled"}`, time.Hour).Err())
	pRes, err := json.Marshal(api.ResultMessage{StatusCode: http.StatusOK, Payload: `{"choices":[{"text":"swept-page-2"}]}`})
	require.NoError(t, err)
	require.NoError(t, primaryRDB.LPush(t.Context(), resultKey("team-a", readyID), string(pRes)).Err())

	// Tick 1: cleans expired entry + sweeps first primarySweepBatchSize stalled entries (does not reach readyKey yet).
	step.mirrors.sweepPrimaryPendingOnce(t.Context())
	exists, err = primaryRDB.Exists(t.Context(), mirrorPrimaryReqKey(expiredKey)).Result()
	require.NoError(t, err)
	assert.Equal(t, int64(0), exists, "expired pending entry prompt key must be deleted")
	existsInEval, err := primaryRDB.HExists(t.Context(), defaultPrimaryEvalQueue, readyKey).Result()
	require.NoError(t, err)
	assert.False(t, existsInEval, "single bounded tick must not scan past first batch")

	// Tick 2: rolling cursor sweeps second batch, records readyKey, deletes its prompt key, and wraps offset back to 0.
	step.mirrors.sweepPrimaryPendingOnce(t.Context())
	pEval := readEvalRecord(t, primaryRDB, defaultPrimaryEvalQueue, "team-a", readyID)
	assert.JSONEq(t, `{"model":"test-model","prompt":"behind-stalled"}`, pEval.RequestPayload)
	assert.Contains(t, pEval.Payload, "swept-page-2")
	exists, err = primaryRDB.Exists(t.Context(), mirrorPrimaryReqKey(readyKey)).Result()
	require.NoError(t, err)
	assert.Equal(t, int64(0), exists, "swept pending entry prompt key must be deleted")
	step.mirrors.sweepMu.Lock()
	assert.Equal(t, int64(0), step.mirrors.sweepOffset, "rolling cursor must wrap back to 0 at end of pending set")
	step.mirrors.sweepMu.Unlock()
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

func TestMirroringPassthroughOversizeResponseSkipsEval(t *testing.T) {
	coordmetrics.Reset()
	reg := prometheus.NewRegistry()
	require.NoError(t, coordmetrics.Register(reg))

	oversizeBody := `{"choices":[{"text":"` + strings.Repeat("a", maxMirrorPayloadBytes+64) + `"}]}`
	step, primaryRDB, _ := newMirrorTestStep(t, nil, nil)
	pipe := pipeline.New([]pipeline.Step{
		step,
		&stubDecodeStep{status: http.StatusOK, body: oversizeBody},
	})

	reqCtx, rec := asyncReqCtx(t, `{"model":"test-model","prompt":"oversize-reply"}`, map[string]string{
		defaultModeHeader:   "passthrough",
		defaultTenantHeader: "team-a",
	})
	reqCtx.RequestID = "req-oversize-resp"

	require.NoError(t, pipe.Execute(t.Context(), reqCtx))
	assert.Equal(t, http.StatusOK, rec.Code)
	assert.Equal(t, len(oversizeBody), rec.Body.Len(), "live client response must not be truncated")

	require.NoError(t, step.Close())

	exists, err := primaryRDB.HExists(t.Context(), defaultPrimaryEvalQueue, envelopeID("team-a", "req-oversize-resp")).Result()
	require.NoError(t, err)
	assert.False(t, exists, "oversize passthrough response must skip eval recording")
	assert.InDelta(t, 1.0, counterMetricValue(t, reg, "llm_d_coordinator_mirror_results_stored_total", map[string]string{
		"pool": "primary", "status": "skipped_oversize",
	}), 1e-9)
}

// A passthrough reply that is cut off mid-body reaches the client as a partial
// 200. It is not the primary model's answer, so it must not be recorded as one.
func TestMirroringPassthroughIncompleteResponseSkipsEval(t *testing.T) {
	const partial = `{"id":"primary-1","choices":[{"text":"half an ans`
	for _, tc := range []struct {
		name         string
		clientLeaves bool
	}{
		{name: "upstream cuts the body"},
		{name: "client leaves mid-body", clientLeaves: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			coordmetrics.Reset()
			reg := prometheus.NewRegistry()
			require.NoError(t, coordmetrics.Register(reg))

			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				// The server notices the coordinator hanging up only once the
				// request body has been read.
				_, _ = io.Copy(io.Discard, r.Body)
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, partial)
				w.(http.Flusher).Flush()
				if tc.clientLeaves {
					<-r.Context().Done()
				}
				panic(http.ErrAbortHandler)
			}))
			defer upstream.Close()

			step, primaryRDB, _ := newMirrorTestStep(t, nil, nil)
			decode, err := steps.NewDecodeStep(gateway.New(config.GatewayConfig{Address: upstream.URL}), map[string]any{})
			require.NoError(t, err)
			pipe := pipeline.New([]pipeline.Step{step, decode})

			reqCtx, _ := asyncReqCtx(t, `{"model":"test-model","prompt":"hello"}`, map[string]string{
				defaultModeHeader:   "passthrough",
				defaultTenantHeader: "team-a",
			})
			reqCtx.RequestID = "req-cut"
			handled := make(chan struct{})
			frontend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				defer close(handled)
				reqCtx.ResponseWriter = w
				_ = pipe.Execute(r.Context(), reqCtx)
			}))
			defer frontend.Close()

			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			req, err := http.NewRequestWithContext(ctx, http.MethodPost, frontend.URL, nil)
			require.NoError(t, err)
			resp, err := http.DefaultClient.Do(req)
			require.NoError(t, err)
			defer resp.Body.Close()
			require.Equal(t, http.StatusOK, resp.StatusCode)
			if tc.clientLeaves {
				_, err = io.ReadFull(resp.Body, make([]byte, len(partial)))
				require.NoError(t, err)
				cancel()
			} else {
				_, err = io.ReadAll(resp.Body)
				require.ErrorIs(t, err, io.ErrUnexpectedEOF)
			}
			<-handled
			require.NoError(t, step.Close())

			exists, err := primaryRDB.HExists(t.Context(), defaultPrimaryEvalQueue, envelopeID("team-a", "req-cut")).Result()
			require.NoError(t, err)
			assert.False(t, exists, "a cut-off passthrough response must skip eval recording")
			assert.InDelta(t, 1.0, counterMetricValue(t, reg, "llm_d_coordinator_mirror_results_stored_total", map[string]string{
				"pool": "primary", "status": "skipped_incomplete",
			}), 1e-9)
		})
	}
}

type cancelOnSubmitter struct {
	inner  asyncSubmitter
	cancel context.CancelFunc
}

func (c *cancelOnSubmitter) SubmitRequest(ctx context.Context, req api.Request) error {
	err := c.inner.SubmitRequest(ctx, req)
	c.cancel()
	return err
}

func (c *cancelOnSubmitter) CancelRequests(ctx context.Context, requestIDs []string) error {
	return c.inner.CancelRequests(ctx, requestIDs)
}

func TestMirroringEnqueueDisconnectedClientDoesNotMirror(t *testing.T) {
	step, primaryRDB, shadowRDB := newMirrorTestStep(t, nil, nil)

	reqCtx, _ := asyncReqCtx(t, `{"model":"test-model","prompt":"disconnect-enq"}`, map[string]string{
		defaultModeHeader:   "enqueue",
		defaultTenantHeader: "team-a",
	})
	reqCtx.RequestID = "req-enq-disc"

	reqRunCtx, cancel := context.WithCancel(t.Context())
	defer cancel()
	step.sub = &cancelOnSubmitter{inner: step.sub, cancel: cancel}

	err := step.Execute(reqRunCtx, reqCtx)
	require.ErrorIs(t, err, context.Canceled)

	require.NoError(t, step.Close())

	sMembers, err := shadowRDB.ZRange(t.Context(), "shadow-team-a", 0, -1).Result()
	require.NoError(t, err)
	assert.Empty(t, sMembers, "disconnected enqueue request must not mirror to shadow")

	entryKey := envelopeID("team-a", "req-enq-disc")
	_, err = primaryRDB.ZScore(t.Context(), mirrorPrimaryPendingKey, entryKey).Result()
	assert.ErrorIs(t, err, redis.Nil, "disconnected enqueue request must not leave mirror:primary:pending entry")
	exists, err := primaryRDB.Exists(t.Context(), mirrorPrimaryReqKey(entryKey)).Result()
	require.NoError(t, err)
	assert.Equal(t, int64(0), exists)
}

func TestMirroringEnqueueOversizePromptSkipsTempKeyAndRecordsResult(t *testing.T) {
	step, primaryRDB, _ := newMirrorTestStep(t, nil, map[string]any{
		"fetch_grace_seconds": 0,
	})
	r := chi.NewRouter()
	step.RegisterRoutes(r)

	bigPrompt := `{"model":"test-model","prompt":"` + strings.Repeat("p", maxMirrorPayloadBytes+64) + `"}`
	reqCtx, rec := asyncReqCtx(t, bigPrompt, map[string]string{
		defaultModeHeader:   "enqueue",
		defaultTenantHeader: "team-a",
	})
	reqCtx.RequestID = "req-enq-big-prompt"

	err := step.Execute(t.Context(), reqCtx)
	require.True(t, errors.Is(err, pipeline.ErrPipelineDone))
	require.Equal(t, http.StatusAccepted, rec.Code)

	entryKey := envelopeID("team-a", "req-enq-big-prompt")
	_, err = primaryRDB.ZScore(t.Context(), mirrorPrimaryPendingKey, entryKey).Result()
	require.NoError(t, err)
	exists, err := primaryRDB.Exists(t.Context(), mirrorPrimaryReqKey(entryKey)).Result()
	require.NoError(t, err)
	assert.Equal(t, int64(0), exists, "enqueue prompt exceeding cap must not be written to primary Redis")

	pRes, err := json.Marshal(api.ResultMessage{StatusCode: http.StatusOK, Payload: `{"choices":[{"text":"big-prompt-ok"}]}`})
	require.NoError(t, err)
	require.NoError(t, primaryRDB.LPush(t.Context(), resultKey("team-a", "req-enq-big-prompt"), string(pRes)).Err())

	fetchReq := httptest.NewRequest(http.MethodGet, "/v1/requests/req-enq-big-prompt", nil)
	fetchReq.Header.Set(defaultTenantHeader, "team-a")
	fetchRec := httptest.NewRecorder()
	r.ServeHTTP(fetchRec, fetchReq)
	assert.Equal(t, http.StatusOK, fetchRec.Code)

	pEval := readEvalRecord(t, primaryRDB, defaultPrimaryEvalQueue, "team-a", "req-enq-big-prompt")
	assert.Empty(t, pEval.RequestPayload)
	assert.Contains(t, pEval.Payload, "big-prompt-ok")
}

func TestMirroringWaitCapFallbackStoresAndDeletesTempPrompt(t *testing.T) {
	step, primaryRDB, _ := newMirrorTestStep(t, nil, map[string]any{
		"wait_cap_seconds":    1,
		"fetch_grace_seconds": 0,
	})
	r := chi.NewRouter()
	step.RegisterRoutes(r)

	reqCtx, rec := asyncReqCtx(t, `{"model":"test-model","prompt":"wait-cap-prompt"}`, map[string]string{
		defaultModeHeader:   "wait",
		defaultTenantHeader: "team-a",
	})
	reqCtx.RequestID = "req-wait-cap"

	err := step.Execute(t.Context(), reqCtx)
	require.True(t, errors.Is(err, pipeline.ErrPipelineDone))
	require.Equal(t, http.StatusAccepted, rec.Code)

	entryKey := envelopeID("team-a", "req-wait-cap")
	_, err = primaryRDB.ZScore(t.Context(), mirrorPrimaryPendingKey, entryKey).Result()
	require.NoError(t, err, "wait-cap fallback must register mirror:primary:pending before returning 202")
	exists, err := primaryRDB.Exists(t.Context(), mirrorPrimaryReqKey(entryKey)).Result()
	require.NoError(t, err)
	assert.Equal(t, int64(1), exists, "wait-cap fallback must store bounded prompt for fetch/sweeper")

	pRes, err := json.Marshal(api.ResultMessage{StatusCode: http.StatusOK, Payload: `{"choices":[{"text":"wait-cap-done"}]}`})
	require.NoError(t, err)
	require.NoError(t, primaryRDB.LPush(t.Context(), resultKey("team-a", "req-wait-cap"), string(pRes)).Err())

	fetchReq := httptest.NewRequest(http.MethodGet, "/v1/requests/req-wait-cap", nil)
	fetchReq.Header.Set(defaultTenantHeader, "team-a")
	fetchRec := httptest.NewRecorder()
	r.ServeHTTP(fetchRec, fetchReq)
	assert.Equal(t, http.StatusOK, fetchRec.Code)

	pEval := readEvalRecord(t, primaryRDB, defaultPrimaryEvalQueue, "team-a", "req-wait-cap")
	assert.JSONEq(t, `{"model":"test-model","prompt":"wait-cap-prompt"}`, pEval.RequestPayload)
	assert.Contains(t, pEval.Payload, "wait-cap-done")

	exists, err = primaryRDB.Exists(t.Context(), mirrorPrimaryReqKey(entryKey)).Result()
	require.NoError(t, err)
	assert.Equal(t, int64(0), exists, "wait-cap temporary prompt key must be deleted after claim")
}

type blockingEvalTransport struct {
	started  chan struct{}
	canceled atomic.Bool
}

func (b *blockingEvalTransport) store(ctx context.Context, _, _ string, _ EvalRecord) error {
	select {
	case <-b.started:
	default:
		close(b.started)
	}
	<-ctx.Done()
	b.canceled.Store(true)
	return ctx.Err()
}

func (b *blockingEvalTransport) close() error { return nil }

func TestMirroringCloseCancelsHungEvalWrite(t *testing.T) {
	primaryMR := miniredis.RunT(t)
	shadowMR := miniredis.RunT(t)
	primaryRDB := redis.NewClient(&redis.Options{Addr: primaryMR.Addr()})
	t.Cleanup(func() { _ = primaryRDB.Close() })

	cfg, err := parseAsyncBrokerConfig(map[string]any{
		"redis_url":   "redis://" + primaryMR.Addr(),
		"wakeup_mode": "poll",
		"mirroring_config": []any{map[string]any{
			"redis_url": "redis://" + shadowMR.Addr(),
		}},
	})
	require.NoError(t, err)

	blocking := &blockingEvalTransport{started: make(chan struct{})}
	mirrors, err := newMirrorManager(cfg.MirroringConfig, cfg.EvalQueue, blocking, primaryRDB, logr.Discard())
	require.NoError(t, err)
	mirrors.drainTimeout = 50 * time.Millisecond

	mirrors.enqueuePrimaryEval("team-a:req-hung", EvalRecord{
		RequestID:  "req-hung",
		StatusCode: http.StatusOK,
	})
	select {
	case <-blocking.started:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for eval write worker to start store")
	}

	start := time.Now()
	require.NoError(t, mirrors.close())
	assert.True(t, blocking.canceled.Load(), "close() must cancel hung evalTransport.store via worker ctx")
	assert.Less(t, time.Since(start), time.Second, "close() must not wait for evalStoreTimeout (5s) after drainTimeout expires")
}

func histogramSampleCount(t *testing.T, reg *prometheus.Registry, name string, wantLabels map[string]string) uint64 {
	t.Helper()
	mfs, err := reg.Gather()
	require.NoError(t, err)
	for _, mf := range mfs {
		if mf.GetName() != name {
			continue
		}
		for _, m := range mf.GetMetric() {
			if labelsMatch(m.GetLabel(), wantLabels) {
				return m.GetHistogram().GetSampleCount()
			}
		}
	}
	return 0
}

type scriptedShadowProducer struct {
	deliveries []*producer.ResultDelivery
	idx        int
	cancelAt   int
	cancel     context.CancelFunc
	acked      int
}

func (p *scriptedShadowProducer) SubmitRequest(context.Context, api.Request) error { return nil }
func (p *scriptedShadowProducer) CancelRequests(context.Context, []string) error   { return nil }

func (p *scriptedShadowProducer) ReceiveResult(ctx context.Context) (*producer.ResultDelivery, error) {
	if p.idx >= len(p.deliveries) {
		p.cancel()
		return nil, ctx.Err()
	}
	d := p.deliveries[p.idx]
	p.idx++
	if p.idx == p.cancelAt && p.cancel != nil {
		p.cancel()
	}
	return d, nil
}

func (p *scriptedShadowProducer) AckResult(_ context.Context, _ *producer.ResultDelivery) error {
	p.acked++
	return nil
}

func TestMirroringCollectorLoadsMetaOnShutdownCancel(t *testing.T) {
	primaryMR := miniredis.RunT(t)
	primaryRDB := redis.NewClient(&redis.Options{Addr: primaryMR.Addr()})
	t.Cleanup(func() { _ = primaryRDB.Close() })

	entryKey := envelopeID("team-a", "req-shutdown-meta")
	metaRaw, err := json.Marshal(mirroredReqMeta{
		Tenant:           "team-a",
		Model:            "v1-model",
		Mode:             asyncModePassthrough,
		EnqueuedAtUnixMs: time.Now().Add(-50 * time.Millisecond).UnixMilli(),
	})
	require.NoError(t, err)
	require.NoError(t, primaryRDB.Set(t.Context(), mirrorMetaKey(entryKey), metaRaw, time.Hour).Err())

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	prod := &scriptedShadowProducer{
		deliveries: []*producer.ResultDelivery{{
			Result: &api.ResultMessage{
				ID:         entryKey,
				StatusCode: http.StatusOK,
				Payload:    `{"choices":[{"text":"shadow-shutdown"}]}`,
			},
		}},
		cancelAt: 1, // cancel bgCtx immediately as ReceiveResult returns the delivery
		cancel:   cancel,
	}
	mem := newMemoryEvalTransport()
	target := &mirrorTarget{
		cfg: asyncMirroringConfig{
			EvalQueue: defaultShadowEvalQueue,
			Headers:   map[string]string{"x-llm-d-model-name-rewrite": "v2-model"},
		},
		evalTransport: mem,
		primaryRDB:    primaryRDB,
		prod:          prod,
		logger:        logr.Discard(),
	}

	target.collectShadowResults(ctx)

	rec, ok := mem.get(defaultShadowEvalQueue, entryKey)
	require.True(t, ok, "already-popped shadow delivery must be stored on shutdown")
	assert.Equal(t, "v1-model", rec.Model, "loadMirrorMeta must succeed even after bgCtx is cancelled")
	assert.Equal(t, "v2-model", rec.TargetModel)
	assert.Equal(t, "passthrough", rec.Mode)
	assert.Equal(t, 1, prod.acked)
}

type failOnceEvalTransport struct {
	inner    *memoryEvalTransport
	attempts int
}

func (f *failOnceEvalTransport) store(ctx context.Context, queue, entryKey string, rec EvalRecord) error {
	f.attempts++
	if f.attempts == 1 {
		return errors.New("eval store unavailable")
	}
	return f.inner.store(ctx, queue, entryKey, rec)
}

func (f *failOnceEvalTransport) close() error { return f.inner.close() }

func TestMirroringCollectorRecordsDurationOnlyAfterStoreSuccess(t *testing.T) {
	coordmetrics.Reset()
	reg := prometheus.NewRegistry()
	require.NoError(t, coordmetrics.Register(reg))

	primaryMR := miniredis.RunT(t)
	primaryRDB := redis.NewClient(&redis.Options{Addr: primaryMR.Addr()})
	t.Cleanup(func() { _ = primaryRDB.Close() })

	entryKey := envelopeID("team-a", "req-retry-dur")
	metaRaw, err := json.Marshal(mirroredReqMeta{
		Tenant:           "team-a",
		Model:            "retry-model",
		Mode:             asyncModePassthrough,
		EnqueuedAtUnixMs: time.Now().Add(-100 * time.Millisecond).UnixMilli(),
	})
	require.NoError(t, err)
	require.NoError(t, primaryRDB.Set(t.Context(), mirrorMetaKey(entryKey), metaRaw, time.Hour).Err())

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	delivery := &producer.ResultDelivery{
		Result: &api.ResultMessage{
			ID:         entryKey,
			StatusCode: http.StatusOK,
			Payload:    `{"choices":[{"text":"shadow-retry"}]}`,
		},
	}
	prod := &scriptedShadowProducer{
		deliveries: []*producer.ResultDelivery{delivery, delivery},
		cancel:     cancel,
	}
	transport := &failOnceEvalTransport{inner: newMemoryEvalTransport()}
	target := &mirrorTarget{
		cfg:           asyncMirroringConfig{EvalQueue: defaultShadowEvalQueue},
		evalTransport: transport,
		primaryRDB:    primaryRDB,
		prod:          prod,
		logger:        logr.Discard(),
	}

	target.collectShadowResults(ctx)

	assert.Equal(t, 2, transport.attempts)
	assert.Equal(t, 1, prod.acked)
	assert.Equal(t, uint64(1), histogramSampleCount(t, reg, "llm_d_coordinator_mirror_shadow_duration_seconds", map[string]string{
		"model_name": "retry-model",
	}), "shadow duration must only be recorded after evalTransport.store succeeds")
	assert.InDelta(t, 1.0, counterMetricValue(t, reg, "llm_d_coordinator_mirror_results_stored_total", map[string]string{
		"pool": "shadow", "status": "store_error",
	}), 1e-9)
	assert.InDelta(t, 1.0, counterMetricValue(t, reg, "llm_d_coordinator_mirror_results_stored_total", map[string]string{
		"pool": "shadow", "status": "success",
	}), 1e-9)
}

func TestMirroringSweeperSkipsClaimWhenEvalWriteQueueFull(t *testing.T) {
	coordmetrics.Reset()
	reg := prometheus.NewRegistry()
	require.NoError(t, coordmetrics.Register(reg))

	primaryMR := miniredis.RunT(t)
	primaryRDB := redis.NewClient(&redis.Options{Addr: primaryMR.Addr()})
	t.Cleanup(func() { _ = primaryRDB.Close() })

	seedPending := func(reqID string, scoreOffset int) string {
		eid := envelopeID("team-a", reqID)
		require.NoError(t, primaryRDB.ZAdd(t.Context(), mirrorPrimaryPendingKey, redis.Z{
			Score:  float64(time.Now().Add(30*time.Minute).Unix() + int64(scoreOffset)),
			Member: eid,
		}).Err())
		metaRaw, err := json.Marshal(mirroredReqMeta{Tenant: "team-a", Model: "test-model", Mode: asyncModeEnqueue})
		require.NoError(t, err)
		require.NoError(t, primaryRDB.Set(t.Context(), mirrorMetaKey(eid), metaRaw, time.Hour).Err())
		require.NoError(t, primaryRDB.Set(t.Context(), mirrorPrimaryReqKey(eid), `{"prompt":"`+reqID+`"}`, time.Hour).Err())
		pRes, err := json.Marshal(api.ResultMessage{StatusCode: http.StatusOK, Payload: `{"text":"` + reqID + `"}`})
		require.NoError(t, err)
		require.NoError(t, primaryRDB.LPush(t.Context(), resultKey("team-a", reqID), string(pRes)).Err())
		return eid
	}

	eid1 := seedPending("req-full-1", 1)
	eid2 := seedPending("req-full-2", 2)

	m := &mirrorManager{
		primaryRDB:       primaryRDB,
		primaryEvalQueue: defaultPrimaryEvalQueue,
		evalWriteCh:      make(chan evalWriteJob, 1),
		logger:           logr.Discard(),
	}
	// Saturate evalWriteCh before sweeping.
	m.evalWriteCh <- evalWriteJob{entryKey: "dummy"}

	m.sweepPrimaryPendingOnce(t.Context())
	for _, eid := range []string{eid1, eid2} {
		_, err := primaryRDB.ZScore(t.Context(), mirrorPrimaryPendingKey, eid).Result()
		require.NoError(t, err, "saturated sweeper must not ZRem pending entry %s", eid)
		exists, err := primaryRDB.Exists(t.Context(), mirrorPrimaryReqKey(eid)).Result()
		require.NoError(t, err)
		assert.Equal(t, int64(1), exists, "saturated sweeper must preserve mirror:primary:req for %s", eid)
	}
	assert.InDelta(t, 0.0, counterMetricValue(t, reg, "llm_d_coordinator_mirror_results_stored_total", map[string]string{
		"pool": "primary", "status": "store_error",
	}), 1e-9)

	// Free 1 slot: sweeper claims eid1, hits cap mid-batch, and leaves eid2 intact.
	<-m.evalWriteCh
	m.sweepPrimaryPendingOnce(t.Context())

	_, err := primaryRDB.ZScore(t.Context(), mirrorPrimaryPendingKey, eid1).Result()
	assert.ErrorIs(t, err, redis.Nil, "eid1 must be claimed when a slot is available")
	_, err = primaryRDB.ZScore(t.Context(), mirrorPrimaryPendingKey, eid2).Result()
	require.NoError(t, err, "eid2 must remain pending once evalWriteCh fills mid-batch")
	exists, err := primaryRDB.Exists(t.Context(), mirrorPrimaryReqKey(eid2)).Result()
	require.NoError(t, err)
	assert.Equal(t, int64(1), exists, "eid2 temp prompt must remain intact until claimed")

	// Drain eid1 and sweep again: eid2 is now claimed.
	job1 := <-m.evalWriteCh
	assert.Equal(t, eid1, job1.entryKey)
	assert.Contains(t, job1.rec.RequestPayload, "req-full-1")

	m.sweepPrimaryPendingOnce(t.Context())
	job2 := <-m.evalWriteCh
	assert.Equal(t, eid2, job2.entryKey)
	assert.Contains(t, job2.rec.RequestPayload, "req-full-2")
}

func TestMirroringPassthroughAndWaitOversizePromptOmitsRequestPayload(t *testing.T) {
	step, primaryRDB, _ := newMirrorTestStep(t, nil, nil)
	pipe := pipeline.New([]pipeline.Step{
		step,
		&stubDecodeStep{status: http.StatusOK, body: `{"choices":[{"text":"ok-pass"}]}`},
	})

	bigPrompt := `{"model":"test-model","prompt":"` + strings.Repeat("q", maxMirrorPayloadBytes+64) + `"}`

	// 1. Passthrough mode omits oversize request_payload while still recording primary response.
	passCtx, passRec := asyncReqCtx(t, bigPrompt, map[string]string{
		defaultModeHeader:   "passthrough",
		defaultTenantHeader: "team-a",
	})
	passCtx.RequestID = "req-pass-big-prompt"
	require.NoError(t, pipe.Execute(t.Context(), passCtx))
	assert.Equal(t, http.StatusOK, passRec.Code)

	passEval := readEvalRecord(t, primaryRDB, defaultPrimaryEvalQueue, "team-a", "req-pass-big-prompt")
	assert.Empty(t, passEval.RequestPayload, "oversize passthrough prompt must be omitted from eval:primary")
	assert.Contains(t, passEval.Payload, "ok-pass")

	// 2. Wait mode omits oversize request_payload while still recording primary response.
	waitCtx, waitRec := asyncReqCtx(t, bigPrompt, map[string]string{
		defaultModeHeader:   "wait",
		defaultTenantHeader: "team-a",
	})
	waitCtx.RequestID = "req-wait-big-prompt"
	pRes, err := json.Marshal(api.ResultMessage{StatusCode: http.StatusOK, Payload: `{"choices":[{"text":"ok-wait"}]}`})
	require.NoError(t, err)
	require.NoError(t, primaryRDB.LPush(t.Context(), resultKey("team-a", "req-wait-big-prompt"), string(pRes)).Err())

	err = step.Execute(t.Context(), waitCtx)
	require.True(t, errors.Is(err, pipeline.ErrPipelineDone))
	assert.Equal(t, http.StatusOK, waitRec.Code)

	waitEval := readEvalRecord(t, primaryRDB, defaultPrimaryEvalQueue, "team-a", "req-wait-big-prompt")
	assert.Empty(t, waitEval.RequestPayload, "oversize wait prompt must be omitted from eval:primary")
	assert.Contains(t, waitEval.Payload, "ok-wait")
}

func TestMirroringEnqueueFullSubmitQueueSkipsPrimaryPendingWrite(t *testing.T) {
	coordmetrics.Reset()
	reg := prometheus.NewRegistry()
	require.NoError(t, coordmetrics.Register(reg))

	primaryMR := miniredis.RunT(t)
	primaryRDB := redis.NewClient(&redis.Options{Addr: primaryMR.Addr()})
	t.Cleanup(func() { _ = primaryRDB.Close() })

	cfg, err := parseAsyncBrokerConfig(map[string]any{
		"redis_url":     "redis://" + primaryMR.Addr(),
		"wakeup_mode":   "poll",
		"default_queue": "primary-default",
	})
	require.NoError(t, err)
	prod, err := producer.NewRedisSortedSetProducer(producer.RedisSortedSetConfig{
		RequestQueueName: cfg.DefaultQueue,
		ResultQueueName:  resultKeyPrefix + "unrouted",
	}, producer.WithRedisClient(primaryRDB))
	require.NoError(t, err)

	fullSubmitCh := make(chan mirrorSubmitJob, 1)
	fullSubmitCh <- mirrorSubmitJob{reqID: "already-full"}

	logger := logr.Discard()
	step := &Step{
		cfg:   cfg,
		rdb:   primaryRDB,
		sub:   prod,
		quota: &asyncQuotaClassifier{rdb: primaryRDB, cfg: cfg.Quota, logger: logger},
		mirrors: &mirrorManager{
			targets:    []*mirrorTarget{{cfg: asyncMirroringConfig{}}},
			primaryRDB: primaryRDB,
			submitCh:   fullSubmitCh,
			logger:     logger,
		},
		logger: logger,
	}

	reqCtx, rec := asyncReqCtx(t, `{"model":"test-model","prompt":"saturated"}`, map[string]string{
		defaultModeHeader:   "enqueue",
		defaultTenantHeader: "team-a",
	})
	reqCtx.RequestID = "req-full-submit"

	err = step.Execute(t.Context(), reqCtx)
	require.True(t, errors.Is(err, pipeline.ErrPipelineDone))
	assert.Equal(t, http.StatusAccepted, rec.Code)

	entryKey := envelopeID("team-a", "req-full-submit")
	_, err = primaryRDB.ZScore(t.Context(), mirrorPrimaryPendingKey, entryKey).Result()
	assert.ErrorIs(t, err, redis.Nil, "full submitCh must drop before writing mirror:primary:pending")
	for _, key := range []string{mirrorMetaKey(entryKey), mirrorPrimaryReqKey(entryKey)} {
		exists, err := primaryRDB.Exists(t.Context(), key).Result()
		require.NoError(t, err)
		assert.Equal(t, int64(0), exists, "full submitCh must drop before writing %s", key)
	}
	assert.InDelta(t, 1.0, counterMetricValue(t, reg, "llm_d_coordinator_mirror_requests_total", map[string]string{
		"model_name": "test-model", "mode": "enqueue", "status": "enqueue_error",
	}), 1e-9)
}
