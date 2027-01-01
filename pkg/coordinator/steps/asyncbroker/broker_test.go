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
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/go-chi/chi/v5"
	"github.com/go-logr/logr"
	"github.com/go-logr/logr/funcr"
	"github.com/llm-d/llm-d-async/api"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/redis/go-redis/v9"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/metrics/metricstest"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"

	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

// newAsyncTestStep builds the step through its factory against a miniredis,
// with poll wake-up for determinism. extra merges over the base params.
func newAsyncTestStep(t *testing.T, extra map[string]any) (*Step, *redis.Client) {
	t.Helper()
	mr := miniredis.RunT(t)
	params := map[string]any{
		"redis_url":   "redis://" + mr.Addr(),
		"wakeup_mode": "poll",
		"routes": []any{
			map[string]any{"model": "test-model", "queue": "team-default-queue", "tier": "interactive"},
		},
		"objectives": map[string]any{
			"interactive": map[string]any{"reserved": "interactive-reserved", "overflow": "interactive-overflow"},
		},
		"quota": map[string]any{"limits": map[string]any{"limited-team": 1}},
	}
	for k, v := range extra {
		params[k] = v
	}
	step, err := New(nil, params)
	require.NoError(t, err)
	rdb := redis.NewClient(&redis.Options{Addr: mr.Addr()})
	t.Cleanup(func() { _ = rdb.Close() })
	return step.(*Step), rdb
}

// asyncReqCtx builds a RequestContext the way the coordinator server does.
func asyncReqCtx(t *testing.T, body string, headers map[string]string) (*pipeline.RequestContext, *httptest.ResponseRecorder) {
	t.Helper()
	var parsed map[string]any
	require.NoError(t, json.Unmarshal([]byte(body), &parsed))
	model, _ := parsed["model"].(string)
	stream, _ := parsed["stream"].(bool)
	h := http.Header{}
	for k, v := range headers {
		h.Set(k, v)
	}
	rec := httptest.NewRecorder()
	return &pipeline.RequestContext{
		RequestID:        "req-test-1",
		OriginalPath:     "/v1/chat/completions",
		OriginalHeaders:  h,
		OriginalBody:     []byte(body),
		Body:             parsed,
		Model:            model,
		Stream:           stream,
		KVTransferParams: map[string]any{},
		ResponseWriter:   rec,
	}, rec
}

func TestAsyncBrokerConfigValidation(t *testing.T) {
	mr := miniredis.RunT(t)
	base := func() map[string]any {
		return map[string]any{"redis_url": "redis://" + mr.Addr()}
	}
	tests := []struct {
		name    string
		mutate  func(map[string]any)
		wantErr string
	}{
		{
			name:    "missing redis_url",
			mutate:  func(p map[string]any) { delete(p, "redis_url") },
			wantErr: "redis_url is required",
		},
		{
			name:    "setting that only other steps read",
			mutate:  func(p map[string]any) { p[steps.ParamKVConnector] = "kv-nixl" },
			wantErr: `unknown field "kv_connector"`,
		},
		{
			name:    "bad wakeup_mode",
			mutate:  func(p map[string]any) { p["wakeup_mode"] = "sometimes" },
			wantErr: "wakeup_mode",
		},
		{
			name:    "unknown param key",
			mutate:  func(p map[string]any) { p["bogus_key"] = true },
			wantErr: "bogus_key",
		},
		{
			name:    "forward_headers must not include the mode header",
			mutate:  func(p map[string]any) { p["forward_headers"] = []any{"x-llm-d-async-mode"} },
			wantErr: "forward_headers",
		},
		{
			name:    "forward_headers must not include the fairness header",
			mutate:  func(p map[string]any) { p["forward_headers"] = []any{"x-llm-d-inference-fairness-id"} },
			wantErr: "forward_headers",
		},
		{
			name: "timeouts keyed by unknown mode",
			mutate: func(p map[string]any) {
				p["timeouts"] = map[string]any{"passthrough": map[string]any{"max_seconds": 5}}
			},
			wantErr: "timeouts",
		},
		{
			name:    "negative wait_cap_seconds",
			mutate:  func(p map[string]any) { p["wait_cap_seconds"] = -1 },
			wantErr: "wait_cap_seconds",
		},
		{
			name: "negative timeout seconds",
			mutate: func(p map[string]any) {
				p["timeouts"] = map[string]any{"wait": map[string]any{"default_seconds": -5}}
			},
			wantErr: "timeouts.wait",
		},
		{
			name: "route_with_unknown_mode",
			mutate: func(p map[string]any) {
				p["routes"] = []any{map[string]any{"queue": "q"}, map[string]any{"mode": "async", "queue": "q"}}
			},
			wantErr: `routes[1].mode must be passthrough, enqueue, or wait, got "async"`,
		},
		{
			name: "negative quota window",
			mutate: func(p map[string]any) {
				p["quota"] = map[string]any{"window_seconds": -60}
			},
			wantErr: "quota.window_seconds",
		},
		{
			name: "negative quota limit",
			mutate: func(p map[string]any) {
				p["quota"] = map[string]any{"limits": map[string]any{"team-a": -1}}
			},
			wantErr: "quota.limits.team-a",
		},
		{
			name: "quota limits differing only in case",
			mutate: func(p map[string]any) {
				p["quota"] = map[string]any{"limits": map[string]any{"TeamA": 1, "teama": 2}}
			},
			wantErr: "differ only in case",
		},
		{
			name: "objectives differing only in case",
			mutate: func(p map[string]any) {
				p["objectives"] = map[string]any{
					"Gold": map[string]any{"reserved": "a"},
					"gold": map[string]any{"reserved": "b"},
				}
			},
			wantErr: "differ only in case",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			params := base()
			tc.mutate(params)
			_, err := New(nil, params)
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.wantErr)
		})
	}
}

func TestAsyncBrokerNoModeHeaderIsNoOp(t *testing.T) {
	step, rdb := newAsyncTestStep(t, nil)
	reqCtx, rec := asyncReqCtx(t, `{"model":"test-model"}`, map[string]string{
		defaultTenantHeader:             "team-a",
		"x-llm-d-inference-fairness-id": "spoofed",
	})

	require.NoError(t, step.Execute(t.Context(), reqCtx))

	// Untouched: no response written, headers preserved verbatim (including
	// a client-supplied fairness header, which is gateway-baseline behavior
	// for requests that did not opt in), nothing in Redis.
	assert.Empty(t, rec.Body.String())
	assert.Equal(t, "spoofed", reqCtx.OriginalHeaders.Get("x-llm-d-inference-fairness-id"))
	keys, err := rdb.Keys(t.Context(), "*").Result()
	require.NoError(t, err)
	assert.Empty(t, keys)
}

func TestAsyncBrokerSGLangGRPCGenerateIsNoOp(t *testing.T) {
	for _, mode := range []string{"passthrough", "enqueue", "wait", "sideways"} {
		t.Run(mode, func(t *testing.T) {
			step, rdb := newAsyncTestStep(t, nil)
			rec := httptest.NewRecorder()
			reqCtx := &pipeline.RequestContext{
				RequestID:       "req-grpc-1",
				OriginalPath:    sglangapiv1.SglangService_Generate_FullMethodName,
				OriginalHeaders: http.Header{http.CanonicalHeaderKey(defaultModeHeader): {mode}},
				GRPC:            &pipeline.SGLangGRPCRequest{Payload: []byte{}},
				Stream:          true,
				ResponseWriter:  rec,
			}

			require.NoError(t, step.Execute(t.Context(), reqCtx))

			// No JSON error on the gRPC stream and nothing in Redis.
			assert.Empty(t, rec.Body.String())
			assert.Empty(t, rec.Header())
			keys, err := rdb.Keys(t.Context(), "*").Result()
			require.NoError(t, err)
			assert.Empty(t, keys)
		})
	}
}

func TestAsyncBrokerRejections(t *testing.T) {
	tests := []struct {
		name    string
		body    string
		headers map[string]string
		wantMsg string
	}{
		{
			name:    "unknown mode",
			body:    `{"model":"test-model"}`,
			headers: map[string]string{defaultModeHeader: "sideways"},
			wantMsg: "unknown " + defaultModeHeader + " value",
		},
		{
			name:    "stream in queued mode",
			body:    `{"model":"test-model","stream":true}`,
			headers: map[string]string{defaultModeHeader: "enqueue"},
			wantMsg: "stream is only supported in passthrough mode",
		},
		{
			name:    "missing model",
			body:    `{"messages":[]}`,
			headers: map[string]string{defaultModeHeader: "enqueue"},
			wantMsg: "model is required",
		},
		{
			name:    "tenant with colon",
			body:    `{"model":"test-model"}`,
			headers: map[string]string{defaultModeHeader: "enqueue", defaultTenantHeader: "a:b"},
			wantMsg: "must not contain",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			step, _ := newAsyncTestStep(t, nil)
			reqCtx, rec := asyncReqCtx(t, tc.body, tc.headers)
			err := step.Execute(t.Context(), reqCtx)
			require.Error(t, err)
			require.False(t, errors.Is(err, pipeline.ErrPipelineDone), "want a step error, got %v", err)
			assert.Equal(t, coordmetrics.ErrorCodeBadRequest, coordmetrics.ClassifyErrorCode(err, pipeline.ClassifyOpts))
			assert.Equal(t, http.StatusBadRequest, rec.Code)
			assert.Contains(t, rec.Body.String(), tc.wantMsg)
		})
	}
}

func TestAsyncBrokerEnqueue(t *testing.T) {
	step, rdb := newAsyncTestStep(t, nil)
	reqCtx, rec := asyncReqCtx(t, `{"model":"test-model","messages":[{"role":"user","content":"hi"}]}`,
		map[string]string{
			defaultModeHeader:     "enqueue",
			defaultTenantHeader:   "team-a",
			defaultTimeoutHeader:  "120",
			"x-llm-d-slo-ttft-ms": "800",
			"traceparent":         "00-abc-def-01",
		})

	err := step.Execute(t.Context(), reqCtx)
	require.True(t, errors.Is(err, pipeline.ErrPipelineDone))
	require.Equal(t, http.StatusAccepted, rec.Code, rec.Body.String())

	var resp map[string]string
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))
	assert.Equal(t, "req-test-1", resp["id"])
	assert.Equal(t, "pending", resp["status"])
	assert.Equal(t, "req-test-1", rec.Header().Get("x-request-id"))

	// The envelope landed on the routed queue with per-request result key,
	// endpoint, tenant metadata, and the forwarded SLO header but never the
	// mode header.
	members, err := rdb.ZRange(t.Context(), "team-default-queue", 0, -1).Result()
	require.NoError(t, err)
	require.Len(t, members, 1)
	var envelope struct {
		Internal struct {
			ResultQueueName string `json:"result_queue_name"`
		} `json:"internal"`
		Data api.RequestMessage `json:"data"`
	}
	require.NoError(t, json.Unmarshal([]byte(members[0]), &envelope))
	assert.Equal(t, resultKey("team-a", "req-test-1"), envelope.Internal.ResultQueueName)
	assert.Equal(t, envelopeID("team-a", "req-test-1"), envelope.Data.ID)
	assert.Equal(t, "/v1/chat/completions", envelope.Data.Endpoint)
	assert.Equal(t, "team-a", envelope.Data.Metadata["userid"])
	assert.Equal(t, "00-abc-def-01", envelope.Data.Metadata["traceparent"])
	var payload map[string]any
	require.NoError(t, json.Unmarshal(envelope.Data.Payload, &payload))
	assert.Equal(t, "test-model", payload["model"])
	assert.Equal(t, "test-model", envelope.Data.Model)
	assert.Equal(t, "800", envelope.Data.Headers["x-llm-d-slo-ttft-ms"])
	for k := range envelope.Data.Headers {
		assert.NotEqual(t, "x-llm-d-async-mode", strings.ToLower(k))
	}
	assert.InDelta(t, time.Now().Add(120*time.Second).Unix(), envelope.Data.Deadline, 5)

	// Pending marker: the producer's active-token key exists, tenant scoped.
	exists, err := rdb.Exists(t.Context(), api.RequestActiveTokenKey(envelopeID("team-a", "req-test-1"))).Result()
	require.NoError(t, err)
	assert.Equal(t, int64(1), exists)
}

func TestAsyncBrokerEnqueueFailure(t *testing.T) {
	reg := metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
	step, _ := newAsyncTestStep(t, nil)
	require.NoError(t, step.rdb.Close())
	reqCtx, rec := asyncReqCtx(t, `{"model":"test-model"}`,
		map[string]string{defaultModeHeader: "enqueue", defaultTenantHeader: "team-a"})

	err := step.Execute(t.Context(), reqCtx)
	require.Error(t, err)
	require.False(t, errors.Is(err, pipeline.ErrPipelineDone), "want a step error, got %v", err)
	assert.Equal(t, coordmetrics.ErrorCodeUpstreamTransport, coordmetrics.ClassifyErrorCode(err, pipeline.ClassifyOpts))
	assert.Equal(t, http.StatusServiceUnavailable, rec.Code)
	assert.Contains(t, rec.Body.String(), "ENQUEUE_FAILED")
	assert.InDelta(t, 1.0, upstreamRequestCount(t, reg, coordmetrics.UpstreamAsyncBroker), 1e-9)
}

// A departed client ends the step with the context error on both the enqueue
// and the hold path.
func TestAsyncBrokerClientGone(t *testing.T) {
	t.Run("enqueue", func(t *testing.T) {
		step, _ := newAsyncTestStep(t, nil)
		require.NoError(t, step.rdb.Close())
		reqCtx, rec := asyncReqCtx(t, `{"model":"test-model"}`,
			map[string]string{defaultModeHeader: "enqueue", defaultTenantHeader: "team-a"})
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		var logged []string
		logger := funcr.New(func(_, args string) { logged = append(logged, args) }, funcr.Options{})

		err := step.Execute(log.IntoContext(ctx, logger), reqCtx)
		require.ErrorIs(t, err, context.Canceled)
		assert.Empty(t, rec.Body.String(), "nothing is written to a departed client")
		for _, line := range logged {
			assert.NotContains(t, line, "failed to enqueue request")
			assert.NotContains(t, line, "failed to cancel abandoned request")
		}
	})
	t.Run("wait", func(t *testing.T) {
		step, _ := newAsyncTestStep(t, nil)
		reqCtx, rec := asyncReqCtx(t, `{"model":"test-model"}`,
			map[string]string{defaultModeHeader: "wait", defaultTenantHeader: "team-a"})
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		step.sub = cancelAfterSubmit{asyncSubmitter: step.sub, cancel: cancel}

		err := step.Execute(ctx, reqCtx)
		require.ErrorIs(t, err, context.Canceled)
		assert.Empty(t, rec.Body.String(), "nothing is written to a departed client")
	})
	t.Run("enqueue with a generated id cancels the queued request", func(t *testing.T) {
		// The client never sees the generated id, so a request it cannot
		// fetch or delete must not be left for a worker to dispatch.
		step, rdb := newAsyncTestStep(t, nil)
		reqCtx, rec := asyncReqCtx(t, `{"model":"test-model"}`,
			map[string]string{defaultModeHeader: "enqueue", defaultTenantHeader: "team-a"})
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		step.sub = cancelAfterSubmit{asyncSubmitter: step.sub, cancel: cancel}

		err := step.Execute(ctx, reqCtx)
		require.ErrorIs(t, err, context.Canceled)
		assert.Empty(t, rec.Body.String(), "nothing is written to a departed client")

		eid := envelopeID("team-a", reqCtx.RequestID)
		exists, err := rdb.Exists(t.Context(), api.RequestCancellationKey(eid)).Result()
		require.NoError(t, err)
		assert.Equal(t, int64(1), exists, "the abandoned request should be marked cancelled before dispatch")
	})
	t.Run("enqueue with a client-chosen id cancels the queued request", func(t *testing.T) {
		// A gateway can mint the id for a client that sent none, so the step
		// cannot know the client holds it. A client that chose it re-POSTs
		// the id to revive the still-queued request.
		step, rdb := newAsyncTestStep(t, nil)
		reqCtx, rec := asyncReqCtx(t, `{"model":"test-model"}`,
			map[string]string{
				defaultModeHeader:            "enqueue",
				defaultTenantHeader:          "team-a",
				reqcommon.RequestIDHeaderKey: "client-job",
			})
		reqCtx.RequestID = "client-job"
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		step.sub = cancelAfterSubmit{asyncSubmitter: step.sub, cancel: cancel}

		err := step.Execute(ctx, reqCtx)
		require.ErrorIs(t, err, context.Canceled)
		assert.Empty(t, rec.Body.String(), "nothing is written to a departed client")

		eid := envelopeID("team-a", "client-job")
		exists, err := rdb.Exists(t.Context(), api.RequestCancellationKey(eid)).Result()
		require.NoError(t, err)
		assert.Equal(t, int64(1), exists, "the abandoned request should be marked cancelled before dispatch")
	})
}

// cancelAfterSubmit ends the request context once the enqueue has succeeded,
// so the client is gone when the hold begins. A non-nil err replaces the
// submit's success, as for a reply lost after Redis ran the enqueue.
type cancelAfterSubmit struct {
	asyncSubmitter
	cancel context.CancelFunc
	err    error
}

func (s cancelAfterSubmit) SubmitRequest(ctx context.Context, req api.Request) error {
	err := s.asyncSubmitter.SubmitRequest(ctx, req)
	s.cancel()
	if err == nil {
		err = s.err
	}
	return err
}

// A client gone during the submit is cancelled pre-dispatch in both queued
// modes, whatever the id's origin, including a failed submit that reached Redis.
func TestAsyncBrokerCancelsAbandonedSubmit(t *testing.T) {
	tests := []struct {
		name      string
		mode      string
		clientID  string
		submitErr error
	}{
		{name: "enqueue, generated id", mode: "enqueue"},
		{name: "enqueue, client-chosen id", mode: "enqueue", clientID: "req-test-1"},
		{name: "enqueue, failed submit", mode: "enqueue", submitErr: context.Canceled},
		{name: "enqueue, client-chosen id, failed submit", mode: "enqueue", clientID: "req-test-1", submitErr: context.Canceled},
		{name: "wait, client-chosen id", mode: "wait", clientID: "req-test-1"},
		{name: "wait, failed submit", mode: "wait", submitErr: context.Canceled},
		{name: "wait, client-chosen id, failed submit", mode: "wait", clientID: "req-test-1", submitErr: context.Canceled},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			step, rdb := newAsyncTestStep(t, nil)
			headers := map[string]string{defaultModeHeader: tc.mode, defaultTenantHeader: "team-a"}
			if tc.clientID != "" {
				headers["X-Request-Id"] = tc.clientID
			}
			reqCtx, rec := asyncReqCtx(t, `{"model":"test-model"}`, headers)
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			step.sub = cancelAfterSubmit{asyncSubmitter: step.sub, cancel: cancel, err: tc.submitErr}

			err := step.Execute(ctx, reqCtx)
			require.ErrorIs(t, err, context.Canceled)
			assert.Empty(t, rec.Body.String(), "nothing is written to a departed client")
			cancelled, err := rdb.Exists(t.Context(), api.RequestCancellationKey(envelopeID("team-a", "req-test-1"))).Result()
			require.NoError(t, err)
			assert.Equal(t, int64(1), cancelled)
		})
	}
}

func upstreamRequestCount(t *testing.T, reg *prometheus.Registry, upstream string) float64 {
	t.Helper()
	mfs, err := reg.Gather()
	require.NoError(t, err)
	for _, mf := range mfs {
		if mf.GetName() != "llm_d_coordinator_upstream_request_total" {
			continue
		}
		for _, m := range mf.GetMetric() {
			for _, l := range m.GetLabel() {
				if l.GetName() == "upstream" && l.GetValue() == upstream {
					return m.GetCounter().GetValue()
				}
			}
		}
	}
	return 0
}

func TestAsyncBrokerWaitDeliversResult(t *testing.T) {
	step, rdb := newAsyncTestStep(t, nil)
	reqCtx, rec := asyncReqCtx(t, `{"model":"test-model"}`,
		map[string]string{defaultModeHeader: "wait", defaultTenantHeader: "team-a"})

	// Pre-load the result so the wait loop's first check finds it.
	res, err := json.Marshal(api.ResultMessage{StatusCode: 200, Payload: `{"object":"chat.completion"}`})
	require.NoError(t, err)
	key := resultKey("team-a", "req-test-1")
	require.NoError(t, rdb.LPush(t.Context(), key, string(res)).Err())
	require.NoError(t, rdb.Expire(t.Context(), key, time.Hour).Err())

	err = step.Execute(t.Context(), reqCtx)
	require.True(t, errors.Is(err, pipeline.ErrPipelineDone))
	assert.Equal(t, http.StatusOK, rec.Code)
	assert.Contains(t, rec.Body.String(), "chat.completion")

	// Delivery shrinks the mailbox to the grace window, which other attached
	// waiters and retries read within.
	ttl, err := rdb.TTL(t.Context(), key).Result()
	require.NoError(t, err)
	assert.Equal(t, resultFetchGraceTTL, ttl)
}

func TestAsyncBrokerWaitDeliversStoredError(t *testing.T) {
	tests := []struct {
		name       string
		res        api.ResultMessage
		wantStatus int
		wantBody   string
		wantCode   string
	}{
		{
			name:       "upstream 4xx",
			res:        api.ResultMessage{StatusCode: http.StatusNotFound, Payload: `{"error":"model not found"}`},
			wantStatus: http.StatusNotFound,
			wantBody:   "model not found",
			wantCode:   coordmetrics.ErrorCodeUpstream4xx,
		},
		{
			name:       "upstream 5xx",
			res:        api.ResultMessage{StatusCode: http.StatusInternalServerError, Payload: `{"error":"worker failed"}`},
			wantStatus: http.StatusInternalServerError,
			wantBody:   "worker failed",
			wantCode:   coordmetrics.ErrorCodeUpstream5xx,
		},
		{
			name:       "malformed status",
			res:        api.ResultMessage{StatusCode: 42, Payload: `{}`},
			wantStatus: http.StatusBadGateway,
			wantBody:   "MALFORMED_RESULT",
			wantCode:   coordmetrics.ErrorCodeUpstream5xx,
		},
		{
			name:       "gate dropped",
			res:        api.ResultMessage{ErrorCode: api.ErrCodeGateDropped, ErrorMessage: "dropped"},
			wantStatus: http.StatusTooManyRequests,
			wantBody:   api.ErrCodeGateDropped,
			wantCode:   coordmetrics.ErrorCodeUpstream4xx,
		},
		{
			name:       "deadline exceeded",
			res:        api.ResultMessage{ErrorCode: api.ErrCodeDeadlineExceeded, ErrorMessage: "too slow"},
			wantStatus: http.StatusGatewayTimeout,
			wantBody:   api.ErrCodeDeadlineExceeded,
			wantCode:   coordmetrics.ErrorCodeUpstream5xx,
		},
		{
			name:       "invalid request",
			res:        api.ResultMessage{ErrorCode: api.ErrCodeInvalidRequest, ErrorMessage: "bad payload"},
			wantStatus: http.StatusBadRequest,
			wantBody:   api.ErrCodeInvalidRequest,
			wantCode:   coordmetrics.ErrorCodeUpstream4xx,
		},
		{
			name:       "cancelled",
			res:        api.ResultMessage{ErrorCode: api.ErrCodeCancelled, ErrorMessage: "cancelled"},
			wantStatus: 499,
			wantBody:   api.ErrCodeCancelled,
			wantCode:   coordmetrics.ErrorCodeUpstream4xx,
		},
		{
			name:       "inference error",
			res:        api.ResultMessage{ErrorCode: api.ErrCodeInferenceError, ErrorMessage: "worker crashed"},
			wantStatus: http.StatusBadGateway,
			wantBody:   api.ErrCodeInferenceError,
			wantCode:   coordmetrics.ErrorCodeUpstream5xx,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			step, rdb := newAsyncTestStep(t, nil)
			reqCtx, rec := asyncReqCtx(t, `{"model":"test-model"}`,
				map[string]string{defaultModeHeader: "wait", defaultTenantHeader: "team-a"})
			res, err := json.Marshal(tc.res)
			require.NoError(t, err)
			require.NoError(t, rdb.LPush(t.Context(), resultKey("team-a", "req-test-1"), string(res)).Err())

			err = step.Execute(t.Context(), reqCtx)
			require.Error(t, err)
			require.False(t, errors.Is(err, pipeline.ErrPipelineDone), "want a step error, got %v", err)
			assert.Equal(t, tc.wantCode, coordmetrics.ClassifyErrorCode(err, pipeline.ClassifyOpts))
			assert.Equal(t, tc.wantStatus, rec.Code)
			assert.Contains(t, rec.Body.String(), tc.wantBody)

			// The first delivery of an error leaves it the wait floor.
			ttl, err := rdb.TTL(t.Context(), resultKey("team-a", "req-test-1")).Result()
			require.NoError(t, err)
			assert.Equal(t, 5*time.Second, ttl)
		})
	}
}

func TestAsyncBrokerWaitCapFallsBackToPending(t *testing.T) {
	step, _ := newAsyncTestStep(t, map[string]any{"wait_cap_seconds": 1})
	reqCtx, rec := asyncReqCtx(t, `{"model":"test-model"}`,
		map[string]string{defaultModeHeader: "wait", defaultTenantHeader: "team-a"})

	start := time.Now()
	err := step.Execute(t.Context(), reqCtx)
	require.True(t, errors.Is(err, pipeline.ErrPipelineDone))
	assert.GreaterOrEqual(t, time.Since(start), time.Second)
	assert.Equal(t, http.StatusAccepted, rec.Code)
	assert.Contains(t, rec.Body.String(), "pending")
}

func TestAsyncBrokerWaitDeadlineAnswersTimeout(t *testing.T) {
	step, _ := newAsyncTestStep(t, map[string]any{
		"timeouts": map[string]any{"wait": map[string]any{"default_seconds": 1}},
	})
	reqCtx, rec := asyncReqCtx(t, `{"model":"test-model"}`,
		map[string]string{defaultModeHeader: "wait", defaultTenantHeader: "team-a"})

	start := time.Now()
	err := step.Execute(t.Context(), reqCtx)
	require.Error(t, err)
	require.False(t, errors.Is(err, pipeline.ErrPipelineDone), "want a step error, got %v", err)
	assert.Equal(t, coordmetrics.ErrorCodeUpstream5xx, coordmetrics.ClassifyErrorCode(err, pipeline.ClassifyOpts))
	assert.GreaterOrEqual(t, time.Since(start), time.Second)
	assert.Equal(t, http.StatusGatewayTimeout, rec.Code)
	assert.Contains(t, rec.Body.String(), api.ErrCodeDeadlineExceeded)
}

// TestAsyncBrokerWaitHugeCapAnswersTimeout checks that a wait_cap_seconds too
// large for a time.Duration does not wrap negative and end the hold at once
// with a 202: the request deadline is shorter, so the hold must end in a 504.
func TestAsyncBrokerWaitHugeCapAnswersTimeout(t *testing.T) {
	step, _ := newAsyncTestStep(t, map[string]any{
		"wait_cap_seconds": int64(math.MaxInt64),
		"timeouts":         map[string]any{"wait": map[string]any{"default_seconds": 1}},
	})
	reqCtx, rec := asyncReqCtx(t, `{"model":"test-model"}`,
		map[string]string{defaultModeHeader: "wait", defaultTenantHeader: "team-a"})

	start := time.Now()
	err := step.Execute(t.Context(), reqCtx)
	require.Error(t, err)
	require.False(t, errors.Is(err, pipeline.ErrPipelineDone), "want a step error, got %v", err)
	assert.GreaterOrEqual(t, time.Since(start), time.Second)
	assert.Equal(t, http.StatusGatewayTimeout, rec.Code)
	assert.Contains(t, rec.Body.String(), api.ErrCodeDeadlineExceeded)
}

func TestAsyncBrokerDeadlineClamping(t *testing.T) {
	readDeadline := func(t *testing.T, rdb *redis.Client) int64 {
		t.Helper()
		members, err := rdb.ZRange(t.Context(), "team-default-queue", 0, -1).Result()
		require.NoError(t, err)
		require.Len(t, members, 1)
		var envelope struct {
			Data api.RequestMessage `json:"data"`
		}
		require.NoError(t, json.Unmarshal([]byte(members[0]), &envelope))
		return envelope.Data.Deadline
	}
	headers := map[string]string{
		defaultModeHeader:    "enqueue",
		defaultTenantHeader:  "team-a",
		defaultTimeoutHeader: "1000000",
	}

	t.Run("unclamped when no max configured", func(t *testing.T) {
		step, rdb := newAsyncTestStep(t, nil)
		reqCtx, rec := asyncReqCtx(t, `{"model":"test-model"}`, headers)
		require.True(t, errors.Is(step.Execute(t.Context(), reqCtx), pipeline.ErrPipelineDone))
		require.Equal(t, http.StatusAccepted, rec.Code, rec.Body.String())
		assert.InDelta(t, time.Now().Add(1000000*time.Second).Unix(), readDeadline(t, rdb), 5)
	})

	t.Run("clamped when max configured", func(t *testing.T) {
		step, rdb := newAsyncTestStep(t, map[string]any{
			"timeouts": map[string]any{"enqueue": map[string]any{"max_seconds": 300}},
		})
		reqCtx, rec := asyncReqCtx(t, `{"model":"test-model"}`, headers)
		require.True(t, errors.Is(step.Execute(t.Context(), reqCtx), pipeline.ErrPipelineDone))
		require.Equal(t, http.StatusAccepted, rec.Code, rec.Body.String())
		assert.InDelta(t, time.Now().Add(300*time.Second).Unix(), readDeadline(t, rdb), 5)
	})

	t.Run("partial entry keeps the per-mode default", func(t *testing.T) {
		// An entry setting only max_seconds must not disturb the enqueue
		// default of one hour: each bound falls back independently.
		step, rdb := newAsyncTestStep(t, map[string]any{
			"timeouts": map[string]any{"enqueue": map[string]any{"max_seconds": 7200}},
		})
		reqCtx, rec := asyncReqCtx(t, `{"model":"test-model"}`, map[string]string{
			defaultModeHeader:   "enqueue",
			defaultTenantHeader: "team-a",
		})
		require.True(t, errors.Is(step.Execute(t.Context(), reqCtx), pipeline.ErrPipelineDone))
		require.Equal(t, http.StatusAccepted, rec.Code, rec.Body.String())
		assert.InDelta(t, time.Now().Add(3600*time.Second).Unix(), readDeadline(t, rdb), 5)
	})

	t.Run("wait max defaults to one hour", func(t *testing.T) {
		cfg := &asyncBrokerConfig{}
		assert.Equal(t, int64(defaultWaitMaxSecs), cfg.timeoutBounds(asyncModeWait).MaxSeconds)
		// A default configured above the fallback max raises the max with it.
		cfg.Timeouts = map[string]asyncTimeoutBounds{"wait": {DefaultSeconds: 7200}}
		assert.Equal(t, int64(7200), cfg.timeoutBounds(asyncModeWait).MaxSeconds)
		// Enqueue stays unclamped.
		assert.Equal(t, int64(0), cfg.timeoutBounds(asyncModeEnqueue).MaxSeconds)
	})
}

func TestAsyncBrokerPassthroughStampsAndClassifies(t *testing.T) {
	step, _ := newAsyncTestStep(t, nil)

	// First request for the limited tenant: reserved, client-supplied
	// identity headers replaced, pipeline continues (nil error). The request
	// context stays open so the quota slot is held.
	ctx1, cancel1 := context.WithCancel(t.Context())
	reqCtx1, rec1 := asyncReqCtx(t, `{"model":"test-model"}`, map[string]string{
		defaultModeHeader:               "passthrough",
		defaultTenantHeader:             "limited-team",
		"x-llm-d-inference-objective":   "self-assigned",
		"x-llm-d-inference-fairness-id": "spoofed",
	})
	require.NoError(t, step.Execute(ctx1, reqCtx1))
	assert.Empty(t, rec1.Body.String())
	assert.Equal(t, "interactive-reserved", reqCtx1.OriginalHeaders.Get("x-llm-d-inference-objective"))
	assert.Equal(t, "limited-team", reqCtx1.OriginalHeaders.Get("x-llm-d-inference-fairness-id"))

	// Second concurrent request exceeds the reserved limit of 1: overflow.
	reqCtx2, _ := asyncReqCtx(t, `{"model":"test-model"}`, map[string]string{
		defaultModeHeader:   "passthrough",
		defaultTenantHeader: "limited-team",
	})
	require.NoError(t, step.Execute(t.Context(), reqCtx2))
	assert.Equal(t, "interactive-overflow", reqCtx2.OriginalHeaders.Get("x-llm-d-inference-objective"))

	// Releasing the first request frees the slot for a later one.
	cancel1()
	require.Eventually(t, func() bool {
		reqCtx3, _ := asyncReqCtx(t, `{"model":"test-model"}`, map[string]string{
			defaultModeHeader:   "passthrough",
			defaultTenantHeader: "limited-team",
		})
		ctx3, cancel3 := context.WithCancel(t.Context())
		defer cancel3()
		if err := step.Execute(ctx3, reqCtx3); err != nil {
			return false
		}
		return reqCtx3.OriginalHeaders.Get("x-llm-d-inference-objective") == "interactive-reserved"
	}, 2*time.Second, 50*time.Millisecond)

	// An unlimited tenant is always reserved and never touches counters.
	reqCtx4, _ := asyncReqCtx(t, `{"model":"test-model"}`, map[string]string{
		defaultModeHeader:   "passthrough",
		defaultTenantHeader: "team-free",
	})
	require.NoError(t, step.Execute(t.Context(), reqCtx4))
	assert.Equal(t, "interactive-reserved", reqCtx4.OriginalHeaders.Get("x-llm-d-inference-objective"))
	assert.Equal(t, "team-free", reqCtx4.OriginalHeaders.Get("x-llm-d-inference-fairness-id"))
}

// TestAsyncBrokerPassthroughNamesFromConfigFile loads the step params through
// config.Load, as the coordinator does. The loader lowercases map keys, so
// tenant names under quota.limits and tier names under objectives must still
// match a mixed-case tenant header and tier.
func TestAsyncBrokerPassthroughNamesFromConfigFile(t *testing.T) {
	tests := []struct {
		name   string
		tier   string
		tenant string
	}{
		{name: "lowercase_names", tier: "gold", tenant: "teama"},
		{name: "mixed_case_names", tier: "Gold", tenant: "TeamA"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mr := miniredis.RunT(t)
			body := `pipeline:
  steps:
    - type: async-broker
      params:
        redis_url: redis://` + mr.Addr() + `
        wakeup_mode: poll
        default_tier: ` + tt.tier + `
        objectives:
          ` + tt.tier + `:
            reserved: gold-reserved
            overflow: gold-overflow
        quota:
          limits:
            ` + tt.tenant + `: 1
`
			path := filepath.Join(t.TempDir(), "coordinator.yaml")
			require.NoError(t, os.WriteFile(path, []byte(body), 0o600))
			cfg, err := config.Load(path)
			require.NoError(t, err)
			step, err := New(nil, cfg.Pipeline.Steps[0].Params)
			require.NoError(t, err)

			// The first request takes the tenant's only reserved slot and
			// holds it until ctx1 is canceled. The counter key keeps the
			// tenant as sent, so it matches the AP's redis-quota gate key.
			ctx1, cancel1 := context.WithCancel(t.Context())
			defer cancel1()
			reqCtx1, _ := asyncReqCtx(t, `{"model":"test-model"}`, map[string]string{
				defaultModeHeader:   "passthrough",
				defaultTenantHeader: tt.tenant,
			})
			require.NoError(t, step.Execute(ctx1, reqCtx1))
			assert.Equal(t, "gold-reserved", reqCtx1.OriginalHeaders.Get("x-llm-d-inference-objective"),
				"tier %q must get its configured reserved objective", tt.tier)
			count, err := mr.Get("quota:userid:" + tt.tenant)
			require.NoError(t, err, "tenant %q's reserved slot must be counted in Redis", tt.tenant)
			assert.Equal(t, "1", count)

			// A second concurrent request exceeds the limit of 1.
			reqCtx2, _ := asyncReqCtx(t, `{"model":"test-model"}`, map[string]string{
				defaultModeHeader:   "passthrough",
				defaultTenantHeader: tt.tenant,
			})
			require.NoError(t, step.Execute(t.Context(), reqCtx2))
			assert.Equal(t, "gold-overflow", reqCtx2.OriginalHeaders.Get("x-llm-d-inference-objective"),
				"tenant %q's quota limit of 1 must be enforced", tt.tenant)
		})
	}
}

// TestAsyncBrokerRouteMode checks that deferred requests can have a queue of
// their own while waiting ones for the same model use another.
func TestAsyncBrokerRouteMode(t *testing.T) {
	tests := []struct {
		mode          string
		wantQueue     string
		wantObjective string
	}{
		{mode: "enqueue", wantQueue: "background"},
		{mode: "wait", wantQueue: "interactive"},
		{mode: "passthrough", wantObjective: "live-reserved"},
	}
	for _, tc := range tests {
		t.Run(tc.mode, func(t *testing.T) {
			step, rdb := newAsyncTestStep(t, map[string]any{
				"routes": []any{
					map[string]any{"mode": "enqueue", "queue": "background"},
					map[string]any{"mode": "passthrough", "tier": "live"},
					map[string]any{"model": "test-model", "queue": "interactive"},
				},
				"objectives":       map[string]any{"live": map[string]any{"reserved": "live-reserved"}},
				"default_queue":    "fallback",
				"wait_cap_seconds": 1,
			})
			reqCtx, _ := asyncReqCtx(t, `{"model":"test-model"}`, map[string]string{
				defaultModeHeader: tc.mode, defaultTenantHeader: "team-a",
			})

			if err := step.Execute(t.Context(), reqCtx); err != nil {
				require.ErrorIs(t, err, pipeline.ErrPipelineDone)
			}

			for _, queue := range []string{"background", "interactive", "fallback"} {
				n, err := rdb.ZCard(t.Context(), queue).Result()
				require.NoError(t, err)
				assert.Equal(t, queue == tc.wantQueue, n == 1, "queue %s has %d requests", queue, n)
			}
			assert.Equal(t, tc.wantObjective, reqCtx.OriginalHeaders.Get("x-llm-d-inference-objective"))
		})
	}
}

func TestAsyncBrokerRoutes(t *testing.T) {
	step, rdb := newAsyncTestStep(t, nil)
	r := chi.NewRouter()
	step.RegisterRoutes(r)

	do := func(method, path, tenant string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(method, path, nil)
		if tenant != "" {
			req.Header.Set(defaultTenantHeader, tenant)
		}
		rec := httptest.NewRecorder()
		r.ServeHTTP(rec, req)
		return rec
	}

	// Unknown id: gone.
	rec := do(http.MethodGet, "/v1/requests/nope", "team-a")
	assert.Equal(t, http.StatusGone, rec.Code)

	// Pending: active token exists, no result yet.
	require.NoError(t, rdb.Set(t.Context(), api.RequestActiveTokenKey(envelopeID("team-a", "pending-id")), "1", 0).Err())
	rec = do(http.MethodGet, "/v1/requests/pending-id", "team-a")
	assert.Equal(t, http.StatusAccepted, rec.Code)

	// The pending check is tenant scoped: the wrong tenant cannot learn
	// that the id exists.
	rec = do(http.MethodGet, "/v1/requests/pending-id", "team-b")
	assert.Equal(t, http.StatusGone, rec.Code)

	// Ready: delivered verbatim, and the mailbox TTL shrinks to the grace
	// window instead of the original TTL.
	res, err := json.Marshal(api.ResultMessage{StatusCode: 200, Payload: `{"done":true}`})
	require.NoError(t, err)
	key := resultKey("team-a", "ready-id")
	require.NoError(t, rdb.LPush(t.Context(), key, string(res)).Err())
	require.NoError(t, rdb.Expire(t.Context(), key, time.Hour).Err())
	rec = do(http.MethodGet, "/v1/requests/ready-id", "team-a")
	require.Equal(t, http.StatusOK, rec.Code)
	assert.Contains(t, rec.Body.String(), "done")
	ttl, err := rdb.TTL(t.Context(), key).Result()
	require.NoError(t, err)
	assert.LessOrEqual(t, ttl, resultFetchGraceTTL)

	// Wrong tenant finds nothing.
	rec = do(http.MethodGet, "/v1/requests/ready-id", "team-b")
	assert.Equal(t, http.StatusGone, rec.Code)

	// Delete is tenant scoped too: the wrong tenant cannot reclaim the result.
	rec = do(http.MethodDelete, "/v1/requests/ready-id", "team-b")
	assert.Equal(t, http.StatusNoContent, rec.Code)
	exists, err := rdb.Exists(t.Context(), key).Result()
	require.NoError(t, err)
	assert.Equal(t, int64(1), exists)

	// The read routes apply the enqueue path's tenant and id validation.
	rec = do(http.MethodGet, "/v1/requests/bad*id", "team-a")
	assert.Equal(t, http.StatusBadRequest, rec.Code)
	rec = do(http.MethodGet, "/v1/requests/ready-id", "team:a")
	assert.Equal(t, http.StatusBadRequest, rec.Code)
	rec = do(http.MethodDelete, "/v1/requests/ready-id", "team:a")
	assert.Equal(t, http.StatusBadRequest, rec.Code)

	// A stored result with a status outside the valid HTTP range answers 502
	// instead of panicking in WriteHeader.
	badRes, err := json.Marshal(api.ResultMessage{StatusCode: 42, Payload: `{}`})
	require.NoError(t, err)
	require.NoError(t, rdb.LPush(t.Context(), resultKey("team-a", "corrupt-id"), string(badRes)).Err())
	rec = do(http.MethodGet, "/v1/requests/corrupt-id", "team-a")
	assert.Equal(t, http.StatusBadGateway, rec.Code)
	assert.Contains(t, rec.Body.String(), "MALFORMED_RESULT")

	// Delete reclaims immediately.
	rec = do(http.MethodDelete, "/v1/requests/ready-id", "team-a")
	assert.Equal(t, http.StatusNoContent, rec.Code)
	exists, err = rdb.Exists(t.Context(), key).Result()
	require.NoError(t, err)
	assert.Equal(t, int64(0), exists)

	// Deleting a still queued request stamps its cancellation marker (the
	// cancel script copies the active token, so only in-flight ids cancel).
	rec = do(http.MethodDelete, "/v1/requests/pending-id", "team-a")
	assert.Equal(t, http.StatusNoContent, rec.Code)
	cancelled, err := rdb.Exists(t.Context(), api.RequestCancellationKey(envelopeID("team-a", "pending-id"))).Result()
	require.NoError(t, err)
	assert.Equal(t, int64(1), cancelled)

	// Result error codes map onto client statuses.
	res, err = json.Marshal(api.ResultMessage{ErrorCode: api.ErrCodeDeadlineExceeded, ErrorMessage: "too slow"})
	require.NoError(t, err)
	require.NoError(t, rdb.LPush(t.Context(), resultKey("team-a", "late-id"), string(res)).Err())
	rec = do(http.MethodGet, "/v1/requests/late-id", "team-a")
	assert.Equal(t, http.StatusGatewayTimeout, rec.Code)
	assert.Contains(t, rec.Body.String(), api.ErrCodeDeadlineExceeded)
}

func TestAsyncBrokerFetchGraceConfig(t *testing.T) {
	seed := func(t *testing.T, rdb *redis.Client, id string) string {
		t.Helper()
		res, err := json.Marshal(api.ResultMessage{StatusCode: 200, Payload: `{"done":true}`})
		require.NoError(t, err)
		key := resultKey("team-a", id)
		require.NoError(t, rdb.LPush(t.Context(), key, string(res)).Err())
		require.NoError(t, rdb.Expire(t.Context(), key, time.Hour).Err())
		return key
	}
	fetch := func(t *testing.T, step *Step, id string) {
		t.Helper()
		r := chi.NewRouter()
		step.RegisterRoutes(r)
		req := httptest.NewRequest(http.MethodGet, "/v1/requests/"+id, nil)
		req.Header.Set(defaultTenantHeader, "team-a")
		rec := httptest.NewRecorder()
		r.ServeHTTP(rec, req)
		require.Equal(t, http.StatusOK, rec.Code)
	}

	t.Run("custom grace shrinks the mailbox TTL", func(t *testing.T) {
		step, rdb := newAsyncTestStep(t, map[string]any{"fetch_grace_seconds": 5})
		key := seed(t, rdb, "grace-id")
		fetch(t, step, "grace-id")
		ttl, err := rdb.TTL(t.Context(), key).Result()
		require.NoError(t, err)
		assert.Greater(t, ttl, time.Duration(0))
		assert.LessOrEqual(t, ttl, 5*time.Second)
	})

	t.Run("zero grace deletes on delivery", func(t *testing.T) {
		step, rdb := newAsyncTestStep(t, map[string]any{"fetch_grace_seconds": 0})
		key := seed(t, rdb, "eager-id")
		fetch(t, step, "eager-id")
		exists, err := rdb.Exists(t.Context(), key).Result()
		require.NoError(t, err)
		assert.Equal(t, int64(0), exists)
	})
}

var errClientGone = errors.New("client gone")

// failingWriter records the status it is given and fails every body write, as
// a connection dropped mid-response does.
type failingWriter struct {
	header http.Header
	status int
}

func newFailingWriter() *failingWriter { return &failingWriter{header: http.Header{}} }

func (f *failingWriter) Header() http.Header        { return f.header }
func (f *failingWriter) WriteHeader(statusCode int) { f.status = statusCode }
func (f *failingWriter) Write([]byte) (int, error)  { return 0, errClientGone }

func TestWriteResultReportsWriteFailure(t *testing.T) {
	cases := map[string]api.ResultMessage{
		"upstream payload":       {StatusCode: 200, Payload: `{"done":true}`},
		"invalid stored status":  {StatusCode: 42, Payload: `{}`},
		"gate dropped":           {ErrorCode: api.ErrCodeGateDropped, ErrorMessage: "dropped"},
		"deadline exceeded":      {ErrorCode: api.ErrCodeDeadlineExceeded, ErrorMessage: "late"},
		"invalid request":        {ErrorCode: api.ErrCodeInvalidRequest, ErrorMessage: "bad"},
		"cancelled":              {ErrorCode: api.ErrCodeCancelled, ErrorMessage: "cancelled"},
		"unmapped producer code": {ErrorCode: "SOMETHING_ELSE", ErrorMessage: "failed"},
	}
	for name, res := range cases {
		t.Run(name, func(t *testing.T) {
			_, writeErr := writeResult(newFailingWriter(), &res)
			assert.ErrorIs(t, writeErr, errClientGone)
		})
	}
}

// TestAsyncBrokerUndeliveredErrorResultIsRetained covers a stored error
// result whose body write fails: it must stay fetchable by id.
func TestAsyncBrokerUndeliveredErrorResultIsRetained(t *testing.T) {
	seed := func(t *testing.T, rdb *redis.Client, id string) string {
		t.Helper()
		res, err := json.Marshal(api.ResultMessage{ErrorCode: api.ErrCodeGateDropped, ErrorMessage: "dropped"})
		require.NoError(t, err)
		key := resultKey("team-a", id)
		require.NoError(t, rdb.LPush(t.Context(), key, string(res)).Err())
		require.NoError(t, rdb.Expire(t.Context(), key, time.Hour).Err())
		return key
	}
	assertRetained := func(t *testing.T, rdb *redis.Client, key string) {
		t.Helper()
		exists, err := rdb.Exists(t.Context(), key).Result()
		require.NoError(t, err)
		assert.Equal(t, int64(1), exists)
	}

	t.Run("held wait", func(t *testing.T) {
		step, rdb := newAsyncTestStep(t, nil)
		reqCtx, _ := asyncReqCtx(t, `{"model":"test-model"}`,
			map[string]string{defaultModeHeader: "wait", defaultTenantHeader: "team-a"})
		w := newFailingWriter()
		reqCtx.ResponseWriter = w
		key := seed(t, rdb, "req-test-1")

		err := step.Execute(t.Context(), reqCtx)
		assert.Equal(t, coordmetrics.ErrorCodeUpstream4xx, coordmetrics.ClassifyErrorCode(err, pipeline.ClassifyOpts))
		assert.Equal(t, http.StatusTooManyRequests, w.status)
		assertRetained(t, rdb, key)
		// An undelivered result keeps its full TTL.
		ttl, err := rdb.TTL(t.Context(), key).Result()
		require.NoError(t, err)
		assert.Equal(t, time.Hour, ttl)
	})

	t.Run("fetch with zero grace", func(t *testing.T) {
		step, rdb := newAsyncTestStep(t, map[string]any{"fetch_grace_seconds": 0})
		key := seed(t, rdb, "eager-id")
		r := chi.NewRouter()
		step.RegisterRoutes(r)
		req := httptest.NewRequest(http.MethodGet, "/v1/requests/eager-id", nil)
		req.Header.Set(defaultTenantHeader, "team-a")

		w := newFailingWriter()
		r.ServeHTTP(w, req)
		assert.Equal(t, http.StatusTooManyRequests, w.status)
		assertRetained(t, rdb, key)
	})

	t.Run("fetch with grace", func(t *testing.T) {
		step, rdb := newAsyncTestStep(t, map[string]any{"fetch_grace_seconds": 5})
		key := seed(t, rdb, "grace-id")
		r := chi.NewRouter()
		step.RegisterRoutes(r)
		req := httptest.NewRequest(http.MethodGet, "/v1/requests/grace-id", nil)
		req.Header.Set(defaultTenantHeader, "team-a")

		w := newFailingWriter()
		r.ServeHTTP(w, req)
		assert.Equal(t, http.StatusTooManyRequests, w.status)
		ttl, err := rdb.TTL(t.Context(), key).Result()
		require.NoError(t, err)
		assert.Greater(t, ttl, 5*time.Second)
	})
}

// TestAsyncQuotaFailsOpen covers the Redis-error branch: a limited tenant is
// classified reserved (with the error surfaced) when the quota check cannot
// run, so an outage never blocks live traffic.
func TestAsyncQuotaFailsOpen(t *testing.T) {
	mr := miniredis.RunT(t)
	rdb := redis.NewClient(&redis.Options{Addr: mr.Addr()})
	t.Cleanup(func() { _ = rdb.Close() })
	q := &asyncQuotaClassifier{
		rdb: rdb,
		cfg: asyncQuotaConfig{
			Prefix: "quota:", Attribute: "userid",
			Limits: map[string]int{"team-a": 1}, WindowSeconds: 60,
		},
		logger: logr.Discard(),
	}
	mr.Close()

	class, release, err := q.classify(t.Context(), "team-a")
	require.Error(t, err)
	assert.Equal(t, asyncClassificationReserved, class)
	assert.Nil(t, release)
}

// TestAsyncBrokerRetryReattaches covers re-POSTs of a client-chosen id: a
// live copy is reattached to, a cancelled but still queued copy is revived,
// a cancelled tombstone routes to a fresh enqueue, and a stored result is
// delivered to a wait retry. None of them enqueue a duplicate.
func TestAsyncBrokerRetryReattaches(t *testing.T) {
	const queue = "team-default-queue"
	post := func(t *testing.T, step *Step, mode, id string) *httptest.ResponseRecorder {
		t.Helper()
		reqCtx, rec := asyncReqCtx(t, `{"model":"test-model"}`, map[string]string{
			defaultModeHeader: mode, defaultTenantHeader: "team-a", "X-Request-Id": id,
		})
		reqCtx.RequestID = id
		err := step.Execute(t.Context(), reqCtx)
		require.True(t, errors.Is(err, pipeline.ErrPipelineDone))
		return rec
	}
	queueLen := func(t *testing.T, rdb *redis.Client) int64 {
		t.Helper()
		n, err := rdb.ZCard(t.Context(), queue).Result()
		require.NoError(t, err)
		return n
	}

	t.Run("live id is not re-enqueued", func(t *testing.T) {
		step, rdb := newAsyncTestStep(t, nil)
		post(t, step, "enqueue", "job-r1")
		rec := post(t, step, "enqueue", "job-r1")
		require.Equal(t, http.StatusAccepted, rec.Code, rec.Body.String())
		assert.Equal(t, int64(1), queueLen(t, rdb))
	})

	t.Run("cancelled queued copy is revived", func(t *testing.T) {
		step, rdb := newAsyncTestStep(t, nil)
		post(t, step, "enqueue", "job-r2")
		eid := envelopeID("team-a", "job-r2")
		require.NoError(t, step.sub.CancelRequests(t.Context(), []string{eid}))
		rec := post(t, step, "enqueue", "job-r2")
		require.Equal(t, http.StatusAccepted, rec.Code, rec.Body.String())
		exists, err := rdb.Exists(t.Context(), api.RequestCancellationKey(eid)).Result()
		require.NoError(t, err)
		assert.Equal(t, int64(0), exists, "retry should clear the cancel marker")
		assert.Equal(t, int64(1), queueLen(t, rdb))
	})

	t.Run("aborted retry leaves the live request queued", func(t *testing.T) {
		step, rdb := newAsyncTestStep(t, nil)
		post(t, step, "enqueue", "job-r6")
		reqCtx, rec := asyncReqCtx(t, `{"model":"test-model"}`, map[string]string{
			defaultModeHeader: "enqueue", defaultTenantHeader: "team-a", "X-Request-Id": "job-r6",
		})
		reqCtx.RequestID = "job-r6"
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		var logged []string
		logger := funcr.New(func(_, args string) { logged = append(logged, args) }, funcr.Options{})

		err := step.Execute(log.IntoContext(ctx, logger), reqCtx)
		require.ErrorIs(t, err, context.Canceled)
		assert.Empty(t, rec.Body.String(), "nothing is written to a departed client")
		for _, line := range logged {
			assert.NotContains(t, line, "retry state lookup failed")
		}
		exists, err := rdb.Exists(t.Context(), api.RequestCancellationKey(envelopeID("team-a", "job-r6"))).Result()
		require.NoError(t, err)
		assert.Equal(t, int64(0), exists, "the live request must not be cancelled")
		assert.Equal(t, int64(1), queueLen(t, rdb))
	})

	t.Run("cancelled tombstone runs fresh", func(t *testing.T) {
		step, rdb := newAsyncTestStep(t, nil)
		res, err := json.Marshal(api.ResultMessage{ErrorCode: api.ErrCodeCancelled, ErrorMessage: "cancelled"})
		require.NoError(t, err)
		key := resultKey("team-a", "job-r3")
		require.NoError(t, rdb.LPush(t.Context(), key, string(res)).Err())
		rec := post(t, step, "enqueue", "job-r3")
		require.Equal(t, http.StatusAccepted, rec.Code, rec.Body.String())
		exists, err := rdb.Exists(t.Context(), key).Result()
		require.NoError(t, err)
		assert.Equal(t, int64(0), exists, "retry should clear the tombstone")
		assert.Equal(t, int64(1), queueLen(t, rdb))
	})

	t.Run("wait retry delivers a stored error", func(t *testing.T) {
		step, rdb := newAsyncTestStep(t, nil)
		res, err := json.Marshal(api.ResultMessage{StatusCode: http.StatusInternalServerError, Payload: `{"error":"worker failed"}`})
		require.NoError(t, err)
		require.NoError(t, rdb.LPush(t.Context(), resultKey("team-a", "job-r5"), string(res)).Err())
		reqCtx, rec := asyncReqCtx(t, `{"model":"test-model"}`, map[string]string{
			defaultModeHeader: "wait", defaultTenantHeader: "team-a", "X-Request-Id": "job-r5",
		})
		reqCtx.RequestID = "job-r5"
		err = step.Execute(t.Context(), reqCtx)
		require.Error(t, err)
		require.False(t, errors.Is(err, pipeline.ErrPipelineDone), "want a step error, got %v", err)
		assert.Equal(t, coordmetrics.ErrorCodeUpstream5xx, coordmetrics.ClassifyErrorCode(err, pipeline.ClassifyOpts))
		require.Equal(t, http.StatusInternalServerError, rec.Code, rec.Body.String())
		assert.Equal(t, int64(0), queueLen(t, rdb), "no enqueue for a completed request")
	})

	t.Run("wait retry delivers the stored result", func(t *testing.T) {
		step, rdb := newAsyncTestStep(t, nil)
		res, err := json.Marshal(api.ResultMessage{StatusCode: 200, Payload: `{"object":"chat.completion"}`})
		require.NoError(t, err)
		require.NoError(t, rdb.LPush(t.Context(), resultKey("team-a", "job-r4"), string(res)).Err())
		rec := post(t, step, "wait", "job-r4")
		require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
		assert.Contains(t, rec.Body.String(), "chat.completion")
		assert.Equal(t, int64(0), queueLen(t, rdb), "no enqueue for a completed request")
	})
}

// TestAsyncBrokerConfigHugeSecondsDoNotOverflow checks that very large
// fetch_grace_seconds and wait_cap_seconds values are clamped instead of
// wrapping to a negative time.Duration.
func TestAsyncBrokerConfigHugeSecondsDoNotOverflow(t *testing.T) {
	huge := int64(math.MaxInt64)
	cfg := &asyncBrokerConfig{FetchGraceSeconds: &huge, WaitCapSeconds: huge}

	assert.Equal(t, time.Duration(maxTimeoutSeconds)*time.Second, cfg.fetchGrace())
	assert.Equal(t, cfg.fetchGrace(), cfg.waitGrace())
	assert.Equal(t, time.Duration(maxTimeoutSeconds)*time.Second, cfg.waitCap())

	assert.Equal(t, time.Duration(0), (&asyncBrokerConfig{}).waitCap())
	assert.Equal(t, 30*time.Second, (&asyncBrokerConfig{WaitCapSeconds: 30}).waitCap())
}
