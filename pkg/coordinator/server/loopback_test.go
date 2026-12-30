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

package server

import (
	"bytes"
	"context"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	promtestutil "github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc/health/grpc_health_v1"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
)

func TestGenerationCallbackMetrics(t *testing.T) {
	reg := newMetricsRegistry(t)
	step := &capturingStep{}
	srv := newLoopbackServer(t, loopbackConfig("127.0.0.1:8000"), step)
	handler := srv.callbackServer.Handler
	for _, path := range []string{vllmpb.Inference_Generate_FullMethodName, vllmpb.Inference_GenerateStream_FullMethodName} {
		req := httptest.NewRequest(http.MethodPost, path, bytes.NewReader(grpctest.Frame(t, &vllmpb.GenerateRequest{Model: "m"})))
		handler.ServeHTTP(httptest.NewRecorder(), req)
		require.NotNil(t, step.captured)
		require.Equal(t, path, step.captured.OriginalPath)
	}
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, vllmpb.Inference_Generate_FullMethodName, nil))
	require.True(t, grpcframe.HasErrorStatus(rec.Header()))
	require.Zero(t, seriesCount(t, reg, "llm_d_coordinator_request_error_total"))
	require.Zero(t, seriesCount(t, reg, "llm_d_coordinator_request_duration_seconds"))
}

// The vLLM frontend uses Watch on vllm.Inference for /health_generate.
func TestGenerationHandlerHealthWatch(t *testing.T) {
	srv := newLoopbackServer(t, loopbackConfig("127.0.0.1:8000"))
	generation := grpctest.NewH2CServer(t, srv.callbackServer.Handler)
	client := grpc_health_v1.NewHealthClient(grpctest.Dial(t, generation.Listener.Addr().String()))
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	for _, tc := range []struct {
		service string
		want    grpc_health_v1.HealthCheckResponse_ServingStatus
	}{
		{vllmpb.Inference_ServiceDesc.ServiceName, grpc_health_v1.HealthCheckResponse_SERVING},
		{"other.Service", grpc_health_v1.HealthCheckResponse_SERVICE_UNKNOWN},
	} {
		watch, err := client.Watch(ctx, &grpc_health_v1.HealthCheckRequest{Service: tc.service})
		require.NoError(t, err)
		resp, err := watch.Recv()
		require.NoError(t, err)
		require.Equal(t, tc.want, resp.GetStatus(), "service %s", tc.service)
	}
}

func loopbackConfig(frontend string) config.ServerConfig {
	return config.ServerConfig{Loopback: config.FrontendLoopbackConfig{
		Engine: "vllm", FrontendAddr: frontend, CallbackAddr: "127.0.0.1:8081",
	}}
}

func newLoopbackServer(t *testing.T, cfg config.ServerConfig, steps ...pipeline.Step) *Server {
	t.Helper()
	// server.loopback requires at least one pipeline step. Supply a placeholder
	// when the test exercises only the frontend proxy or callback listener.
	if len(steps) == 0 {
		steps = []pipeline.Step{stubStep{name: "decode"}}
	}
	protocol := config.WorkerProtocolGRPC
	if cfg.Loopback.Engine == config.LoopbackEngineSGLang {
		protocol = config.WorkerProtocolHTTP
	}
	gw := gateway.New(config.GatewayConfig{Address: stubGatewayURL})
	srv, err := New(cfg, pipeline.New(steps), gw, WithWorkerProtocol(protocol))
	require.NoError(t, err)
	t.Cleanup(func() {
		_ = srv.httpServer.Close()
		_ = srv.callbackServer.Close()
	})
	return srv
}

func TestNew_RejectsInvalidLoopback(t *testing.T) {
	gw := gateway.NewWithTransport(nil, stubGatewayURL)
	for _, tc := range []struct {
		name, engine, frontend, callback, protocol, wantErr string
	}{
		{"missing_callback", "vllm", "127.0.0.1:8000", "", "grpc", "callback_addr"},
		{"missing_engine", "", "127.0.0.1:8000", "127.0.0.1:8081", "grpc", "loopback.engine"},
		{"unknown_engine", "unknown", "127.0.0.1:8000", "127.0.0.1:8081", "grpc", "loopback.engine"},
		{"remote_frontend", "vllm", "192.0.2.1:8000", "127.0.0.1:8081", "grpc", "frontend_addr"},
		{"public_callback", "vllm", "127.0.0.1:8000", "0.0.0.0:8081", "grpc", "callback_addr"},
		{"zero_port", "vllm", "127.0.0.1:0", "127.0.0.1:8081", "grpc", "frontend_addr"},
		{"same_port", "vllm", "127.0.0.1:8000", "127.0.0.1:8000", "grpc", "distinct"},
		{"frontend_on_metrics_port", "vllm", "127.0.0.1:9090", "127.0.0.1:8081", "grpc", "metrics_port"},
		{"http_workers", "vllm", "127.0.0.1:8000", "127.0.0.1:8081", "http", "worker_protocol"},
		{"no_steps", "vllm", "127.0.0.1:8000", "127.0.0.1:8081", "grpc", "pipeline step"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := config.ServerConfig{
				Loopback:    config.FrontendLoopbackConfig{Engine: tc.engine, FrontendAddr: tc.frontend, CallbackAddr: tc.callback},
				ListenAddr:  ":8080",
				MetricsPort: 9090,
			}
			_, err := New(cfg, pipeline.New(nil), gw, WithWorkerProtocol(tc.protocol))
			require.ErrorContains(t, err, tc.wantErr)
		})
	}
}

func TestNew_RejectsNegativeLoopbackMaxInflight(t *testing.T) {
	cfg := loopbackConfig("127.0.0.1:8000")
	cfg.Loopback.MaxInflight = -1
	_, err := New(cfg, pipeline.New(nil), gateway.NewWithTransport(nil, stubGatewayURL), WithWorkerProtocol(config.WorkerProtocolGRPC))
	require.ErrorContains(t, err, "max_inflight")
}

func TestNew_LoopbackPublicListener(t *testing.T) {
	gw := gateway.NewWithTransport(nil, stubGatewayURL)
	for _, tc := range []struct {
		name, listenAddr string
		conflict         bool
	}{
		{"wildcard", ":8080", true},
		{"ipv4_wildcard", "0.0.0.0:8080", true},
		{"same_loopback_address", "127.0.0.1:8080", true},
		{"other_interface", "192.0.2.1:8080", false},
		{"other_port", ":8082", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := loopbackConfig("127.0.0.1:8080")
			cfg.ListenAddr = tc.listenAddr
			_, err := New(cfg, pipeline.New([]pipeline.Step{stubStep{name: "decode"}}), gw, WithWorkerProtocol(config.WorkerProtocolGRPC))
			if tc.conflict {
				require.ErrorContains(t, err, "server.listen_addr")
				return
			}
			require.NoError(t, err)
		})
	}
}

func TestLoopbackDispatch(t *testing.T) {
	for _, tc := range []struct {
		name, path, body string
		forward          bool
	}{
		{"chat", reqcommon.PathChatCompletions, `{"messages":[{"role":"user","content":"hi"}]}`, true},
		{"messages_text_named_image", reqcommon.PathMessages, `{"messages":[{"role":"user","content":[{"type":"text","text":"image"}]}]}`, true},
		{"responses", reqcommon.PathResponses, `{"input":"hi"}`, true},
		{"text", reqcommon.PathCompletions, `{"prompt":"hi"}`, true},
		{"batch", reqcommon.PathCompletions, `{"prompt":["hi","hello"]}`, true},
		{"tokens", reqcommon.PathCompletions, `{"prompt":[1,2]}`, false},
		{"batch_tokens", reqcommon.PathCompletions, `{"prompt":[[1,2],[3]]}`, false},
		{"generate", reqcommon.PathVLLMGenerate, `{"model":"m","token_ids":[1,2]}`, false},
		{"vllm_grpc_generate", vllmpb.Inference_Generate_FullMethodName, string(grpctest.Frame(t, &vllmpb.GenerateRequest{Model: "m"})), false},
		{"vllm_grpc_generate_stream", vllmpb.Inference_GenerateStream_FullMethodName, string(grpctest.Frame(t, &vllmpb.GenerateRequest{Model: "m"})), false},
		{"sglang_grpc_generate", sglangapiv1.SglangService_Generate_FullMethodName, string(grpctest.Frame(t, &sglangapiv1.GenerateRequest{})), false},
		{"chat_image", reqcommon.PathChatCompletions, `{"messages":[{"role":"user","content":[{"image_url":"https://example.org/i"}]}]}`, false},
		{"messages_image", reqcommon.PathMessages, `{"messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":"https://example.org/i"}}]}]}`, false},
		{"responses_audio", reqcommon.PathResponses, `{"input":[{"role":"user","content":[{"type":"input_audio"}]}]}`, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			frontend, capture := newCapturingUpstream(t, http.StatusCreated, "frontend")
			step := &capturingStep{}
			srv := newLoopbackServer(t, loopbackConfig(frontend.Listener.Addr().String()), step)
			rec := httptest.NewRecorder()
			srv.httpServer.Handler.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, tc.path+"?a=1&bad=%zz", strings.NewReader(tc.body)))
			method, path, query, headers, body := capture.get()
			if !tc.forward {
				require.Empty(t, method)
				require.NotNil(t, step.captured)
				require.Equal(t, tc.path, step.captured.OriginalPath)
				return
			}
			require.Nil(t, step.captured)
			require.Equal(t, http.StatusCreated, rec.Code)
			require.Equal(t, "frontend", rec.Body.String())
			require.Equal(t, tc.path, path)
			require.Equal(t, "a=1", query)
			require.Equal(t, "identity", headers.Get("Accept-Encoding"))
			require.Equal(t, tc.body, string(body))
		})
	}
}

// POST /generate has no pipeline route under vLLM loopback, so it reaches the
// gateway.
func TestLoopbackVLLMPassesSGLangGenerateThrough(t *testing.T) {
	frontend, frontendCapture := newCapturingUpstream(t, http.StatusOK, "frontend")
	upstream, gatewayCapture := newCapturingUpstream(t, http.StatusOK, "gateway")
	step := &capturingStep{}
	srv, err := New(loopbackConfig(frontend.Listener.Addr().String()), pipeline.New([]pipeline.Step{step}),
		gateway.New(config.GatewayConfig{Address: upstream.URL}), WithWorkerProtocol(config.WorkerProtocolGRPC))
	require.NoError(t, err)

	rec := doPassthrough(t, srv, httptest.NewRequest(http.MethodPost, reqcommon.PathSGLangGenerate, strings.NewReader(`{"input_ids":[1]}`)))

	require.Equal(t, "gateway", rec.Body.String())
	_, path, _, _, _ := gatewayCapture.get()
	require.Equal(t, reqcommon.PathSGLangGenerate, path)
	method, _, _, _, _ := frontendCapture.get()
	require.Empty(t, method)
	require.Nil(t, step.captured)
}

const loopbackRouterFields = `"prompt_token_ids":[1],"prompt_render_fingerprint":"a","render_fingerprint":"b","kv_transfer_params":{},"ec_transfer_params":{},"input_ids":[1],` +
	`"bootstrap_host":"h","bootstrap_port":1,"bootstrap_room":1,"routed_dp_rank":1,"data_parallel_rank":1,"disagg_prefill_dp_rank":1`

func TestLoopbackIngress(t *testing.T) {
	for _, engine := range []string{config.LoopbackEngineVLLM, config.LoopbackEngineSGLang} {
		for _, tc := range []struct {
			name             string
			path, body, want string
			route            string
		}{
			{"strip_chat", reqcommon.PathChatCompletions, `{"model":"m",` + loopbackRouterFields + `}`, `{"model":"m"}`, coordmetrics.RouteChatCompletions},
			{"strip_completions", reqcommon.PathCompletions, `{"prompt":"hi",` + loopbackRouterFields + `}`, `{"prompt":"hi"}`, coordmetrics.RouteCompletions},
			{"strip_messages", reqcommon.PathMessages, `{"model":"m",` + loopbackRouterFields + `}`, `{"model":"m"}`, coordmetrics.RouteMessages},
			{"strip_responses", reqcommon.PathResponses, `{"input":"hi",` + loopbackRouterFields + `}`, `{"input":"hi"}`, coordmetrics.RouteResponses},
		} {
			t.Run(engine+"_"+tc.name, func(t *testing.T) {
				reg := newMetricsRegistry(t)
				requireLoopbackForwards(t, engine, reqcommon.BodyFieldsSanitizationPolicyStrip, tc.path, tc.body, tc.want)
				labels := map[string]string{"route": tc.route, "action": metricsutil.SanitizeActionStripped}
				require.Equal(t, 1.0, promtestutil.ToFloat64(mustCounter(t, reg, bodyFieldsSanitizedMetric, labels)))
			})
		}
	}
}

func TestLoopbackIngressTrustCaller(t *testing.T) {
	const body = `{` + loopbackRouterFields + `}`
	for _, engine := range []string{config.LoopbackEngineVLLM, config.LoopbackEngineSGLang} {
		t.Run(engine, func(t *testing.T) {
			reg := newMetricsRegistry(t)
			requireLoopbackForwards(t, engine, reqcommon.BodyFieldsSanitizationPolicyTrustCaller, reqcommon.PathChatCompletions, body, body)
			require.Zero(t, seriesCount(t, reg, bodyFieldsSanitizedMetric))
		})
	}
}

func requireLoopbackForwards(t *testing.T, engine string, policy reqcommon.BodyFieldsSanitizationPolicy, path, body, want string) {
	t.Helper()
	frontend, capture := newCapturingUpstream(t, http.StatusOK, "")
	cfg := loopbackConfig(frontend.Listener.Addr().String())
	cfg.Loopback.Engine = engine
	cfg.BodyFieldsSanitizationPolicy = policy
	srv := newLoopbackServer(t, cfg)
	req := httptest.NewRequest(http.MethodPost, path+"/", strings.NewReader(body))
	req.Header.Set(reqcommon.RequestIDHeaderKey, "bad id")
	req.Header.Set(reqcommon.EPPProfileHeaderKey, "decode")
	req.Header.Set("Accept-Encoding", "gzip, br")
	req.Header.Set("Connection", "X-Private")
	req.Header.Set("X-Private", "secret")
	rec := httptest.NewRecorder()
	srv.httpServer.Handler.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code)
	_, _, _, headers, got := capture.get()
	require.JSONEq(t, want, string(got))
	require.True(t, reqcommon.ValidRequestID(headers.Get(reqcommon.RequestIDHeaderKey)))
	require.Empty(t, headers.Get(reqcommon.EPPProfileHeaderKey))
	require.Empty(t, headers.Get("X-Private"))
	require.Equal(t, "gzip, br", headers.Get("Accept-Encoding"))
}

func TestLoopbackIngressRejects(t *testing.T) {
	for _, engine := range []string{config.LoopbackEngineVLLM, config.LoopbackEngineSGLang} {
		for _, tc := range []struct {
			name       string
			path, body string
			wantField  string
			route      string
		}{
			{"chat", reqcommon.PathChatCompletions, `{"prompt_token_ids":[1]}`, reqcommon.FieldPromptTokenIDs, coordmetrics.RouteChatCompletions},
			{"completions", reqcommon.PathCompletions, `{"prompt":"hi","kv_transfer_params":{}}`, reqcommon.FieldKVTransferParams, coordmetrics.RouteCompletions},
			{"messages", reqcommon.PathMessages, `{"ec_transfer_params":{}}`, reqcommon.FieldECTransferParams, coordmetrics.RouteMessages},
			{"responses", reqcommon.PathResponses, `{"input":"hi","input_ids":[1]}`, reqcommon.FieldInputIDs, coordmetrics.RouteResponses},
		} {
			t.Run(engine+"_"+tc.name, func(t *testing.T) {
				reg := newMetricsRegistry(t)
				requireLoopbackRejects(t, engine, reqcommon.BodyFieldsSanitizationPolicyReject, tc.path, tc.body, tc.wantField)
				labels := map[string]string{"route": tc.route, "action": metricsutil.SanitizeActionRejected}
				require.Equal(t, 1.0, promtestutil.ToFloat64(mustCounter(t, reg, bodyFieldsSanitizedMetric, labels)))
				require.Equal(t, 1, seriesCount(t, reg, bodyFieldsSanitizedMetric))
			})
		}
	}
}

// The frontend answers Expect with a 1xx response, after which ReverseProxy
// clears the response headers set so far.
func TestLoopbackInformationalResponseKeepsRequestID(t *testing.T) {
	for _, engine := range []string{config.LoopbackEngineVLLM, config.LoopbackEngineSGLang} {
		t.Run(engine, func(t *testing.T) {
			frontend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				assert.Empty(t, r.Header.Get("Expect"))
				_, _ = io.Copy(io.Discard, r.Body)
				w.WriteHeader(http.StatusEarlyHints)
				w.Header().Set(reqcommon.RequestIDHeaderKey, r.Header.Get(reqcommon.RequestIDHeaderKey))
			}))
			t.Cleanup(frontend.Close)
			cfg := loopbackConfig(frontend.Listener.Addr().String())
			protocol := config.WorkerProtocolGRPC
			if engine == config.LoopbackEngineSGLang {
				cfg.Loopback.Engine, protocol = engine, config.WorkerProtocolHTTP
			}
			srv, err := New(cfg, pipeline.New([]pipeline.Step{stubStep{name: "decode"}}),
				gateway.NewWithTransport(&http.Transport{}, stubGatewayURL), WithWorkerProtocol(protocol))
			require.NoError(t, err)

			// httptest.ResponseRecorder records a 1xx as the final status.
			public := httptest.NewServer(srv.httpServer.Handler)
			t.Cleanup(public.Close)

			req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, public.URL+reqcommon.PathChatCompletions, strings.NewReader(`{"model":"m"}`))
			require.NoError(t, err)
			req.Header.Set(reqcommon.RequestIDHeaderKey, "client-id")
			req.Header.Set("Expect", "100-continue")
			resp, err := public.Client().Do(req)
			require.NoError(t, err)
			require.NoError(t, resp.Body.Close())
			require.Equal(t, http.StatusOK, resp.StatusCode)
			require.Equal(t, []string{"client-id"}, resp.Header.Values(reqcommon.RequestIDHeaderKey))
		})
	}
}

func TestLoopbackIngressRejectsStatefulFields(t *testing.T) {
	for _, engine := range []string{config.LoopbackEngineVLLM, config.LoopbackEngineSGLang} {
		for _, tc := range []struct {
			name, body, wantField string
		}{
			{"previous_response_id", `{"previous_response_id":"resp_1"}`, reqcommon.FieldPreviousResponseID},
			{"conversation", `{"input":"hi","conversation":"conv_1"}`, reqcommon.FieldConversation},
			{"background", `{"input":"hi","background":true}`, reqcommon.FieldBackground},
			{"file_id", `{"input":[{"role":"user","content":[{"type":"input_file","file_id":"file_1"}]}]}`, reqcommon.FieldFileID},
		} {
			t.Run(engine+"_"+tc.name, func(t *testing.T) {
				reg := newMetricsRegistry(t)
				requireLoopbackRejects(t, engine, reqcommon.BodyFieldsSanitizationPolicyTrustCaller, reqcommon.PathResponses, tc.body, tc.wantField)
				require.Zero(t, seriesCount(t, reg, bodyFieldsSanitizedMetric))
			})
		}
	}
}

func requireLoopbackRejects(t *testing.T, engine string, policy reqcommon.BodyFieldsSanitizationPolicy, path, body, wantField string) {
	t.Helper()
	frontend, capture := newCapturingUpstream(t, http.StatusOK, "")
	cfg := loopbackConfig(frontend.Listener.Addr().String())
	cfg.Loopback.Engine = engine
	cfg.BodyFieldsSanitizationPolicy = policy
	step := &capturingStep{}
	srv := newLoopbackServer(t, cfg, step)
	rec := httptest.NewRecorder()
	srv.httpServer.Handler.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, path, strings.NewReader(body)))
	require.Equal(t, http.StatusBadRequest, rec.Code)
	require.Contains(t, rec.Body.String(), wantField)
	method, _, _, _, _ := capture.get()
	require.Empty(t, method)
	require.Nil(t, step.captured)
}

func TestLoopbackFrontendErrors(t *testing.T) {
	const frontendBody = `{"error":"busy"}`
	for _, tc := range []struct {
		name     string
		status   int
		closed   bool
		wantBody string
		wantCode string
	}{
		{"frontend_429", http.StatusTooManyRequests, false, frontendBody, coordmetrics.ErrorCodeUpstream4xx},
		{"frontend_502", http.StatusBadGateway, false, frontendBody, coordmetrics.ErrorCodeUpstream5xx},
		{"transport_failure", http.StatusBadGateway, true, `{"error":{"message":"internal error (request_id: req-1)","type":"server_error","code":502}}`, coordmetrics.ErrorCodeUpstreamTransport},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reg := newMetricsRegistry(t)
			frontend, _ := newCapturingUpstream(t, tc.status, frontendBody)
			srv := newLoopbackServer(t, loopbackConfig(frontend.Listener.Addr().String()))
			if tc.closed {
				frontend.Close()
			}
			rec := httptest.NewRecorder()
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathCompletions, strings.NewReader(`{"model":"m","prompt":"hi"}`))
			req.Header.Set(reqcommon.RequestIDHeaderKey, "req-1")
			lines := handlerLogLines(t, func() { srv.httpServer.Handler.ServeHTTP(rec, req) })
			require.Equal(t, tc.status, rec.Code)
			require.Equal(t, []string{"req-1"}, rec.Header().Values(reqcommon.RequestIDHeaderKey))
			require.JSONEq(t, tc.wantBody, rec.Body.String())
			requireFrontendError(t, reg, lines, "req-1", tc.wantCode, "frontend request failed")
		})
	}
}

func requireFrontendError(t *testing.T, reg *prometheus.Registry, lines []string, requestID, code, wantLog string) {
	t.Helper()
	labels := map[string]string{"model_name": "m", "error_code": code}
	require.Equal(t, 1.0, promtestutil.ToFloat64(mustCounter(t, reg, "llm_d_coordinator_request_error_total", labels)))
	require.Equal(t, 1, seriesCount(t, reg, "llm_d_coordinator_request_error_total"))
	for _, line := range lines {
		if strings.Contains(line, wantLog) && strings.Contains(line, requestID) {
			return
		}
	}
	t.Fatalf("missing %q for %s in %v", wantLog, requestID, lines)
}

func TestLoopbackInterruptedResponse(t *testing.T) {
	reg := newMetricsRegistry(t)
	frontend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set(reqcommon.HeaderContentType, "text/event-stream")
		_, _ = io.WriteString(w, "data: start\n\n")
		_ = http.NewResponseController(w).Flush()
		panic(http.ErrAbortHandler)
	}))
	t.Cleanup(frontend.Close)
	srv := newLoopbackServer(t, loopbackConfig(frontend.Listener.Addr().String()))
	public := httptest.NewServer(srv.httpServer.Handler)
	t.Cleanup(public.Close)
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, public.URL+reqcommon.PathCompletions, strings.NewReader(`{"model":"m","prompt":"hi","stream":true}`))
	require.NoError(t, err)
	req.Header.Set(reqcommon.RequestIDHeaderKey, "req-stream")
	lines := handlerLogLines(t, func() {
		resp, err := public.Client().Do(req)
		require.NoError(t, err)
		defer resp.Body.Close()
		body, err := io.ReadAll(resp.Body)
		require.ErrorIs(t, err, io.ErrUnexpectedEOF)
		require.Equal(t, "data: start\n\n", string(body))
	})
	requireFrontendError(t, reg, lines, "req-stream", coordmetrics.ErrorCodeUpstreamTransport, "frontend response interrupted")
}

func TestLoopbackExcludesFrontendTimeFromOverhead(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		reg := newMetricsRegistry(t)
		transport := &http.Transport{DialContext: func(context.Context, string, string) (net.Conn, error) {
			time.Sleep(time.Second)
			return nil, net.ErrClosed
		}}
		gw := gateway.NewWithTransport(transport, stubGatewayURL)
		srv, err := New(loopbackConfig("127.0.0.1:8000"), pipeline.New([]pipeline.Step{stubStep{name: "decode"}}), gw, WithWorkerProtocol(config.WorkerProtocolGRPC))
		require.NoError(t, err)

		require.Equal(t, http.StatusBadGateway, postInference(t, srv).Code)
		require.Equal(t, 1.0, histogramSum(t, reg, "llm_d_coordinator_request_duration_seconds", map[string]string{"model_name": "m"}))
		labels := map[string]string{"route": coordmetrics.RouteChatCompletions}
		require.Equal(t, uint64(1), histogramCount(t, reg, "llm_d_coordinator_orchestration_overhead_seconds", labels))
		require.Zero(t, histogramSum(t, reg, "llm_d_coordinator_orchestration_overhead_seconds", labels))
	})
}

func TestLoopbackClientDisconnect(t *testing.T) {
	reg := newMetricsRegistry(t)
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	cancelled := make(chan struct{})
	frontend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set(reqcommon.HeaderContentType, "text/event-stream")
		_, _ = io.WriteString(w, "data: start\n\n")
		_ = http.NewResponseController(w).Flush()
		select {
		case <-r.Context().Done():
			close(cancelled)
		case <-ctx.Done():
		}
	}))
	t.Cleanup(frontend.Close)
	srv := newLoopbackServer(t, loopbackConfig(frontend.Listener.Addr().String()))
	public := httptest.NewServer(srv.httpServer.Handler)
	t.Cleanup(public.Close)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, public.URL+reqcommon.PathCompletions, strings.NewReader(`{"prompt":"hi","stream":true}`))
	require.NoError(t, err)
	resp, err := public.Client().Do(req)
	require.NoError(t, err)
	require.NoError(t, resp.Body.Close())
	select {
	case <-cancelled:
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	public.Close()
	require.Zero(t, seriesCount(t, reg, "llm_d_coordinator_request_error_total"))
}

func TestLoopbackCancelBeforeHeaders(t *testing.T) {
	reg := newMetricsRegistry(t)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	frontend := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		cancel()
		panic(http.ErrAbortHandler)
	}))
	t.Cleanup(frontend.Close)
	srv := newLoopbackServer(t, loopbackConfig(frontend.Listener.Addr().String()))
	req := httptest.NewRequestWithContext(ctx, http.MethodPost, reqcommon.PathCompletions, strings.NewReader(`{"prompt":"hi"}`))
	rec := httptest.NewRecorder()
	srv.handleInference(rec, req)
	require.ErrorIs(t, ctx.Err(), context.Canceled)
	require.Empty(t, rec.Body.String())
	require.Zero(t, seriesCount(t, reg, "llm_d_coordinator_request_error_total"))
}

func waitLoopback[T any](ctx context.Context, t *testing.T, done <-chan T) (value T) {
	t.Helper()
	select {
	case value = <-done:
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	return value
}

func TestLoopbackListenerFailure(t *testing.T) {
	for _, failed := range []string{"callback", "public"} {
		t.Run(failed, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			public, err := net.Listen("tcp", "127.0.0.1:0")
			require.NoError(t, err)
			callback, err := net.Listen("tcp", "127.0.0.1:0")
			require.NoError(t, err)
			if failed == "public" {
				require.NoError(t, public.Close())
			} else {
				require.NoError(t, callback.Close())
			}
			srv := newLoopbackServer(t, loopbackConfig("127.0.0.1:8000"))
			done := make(chan error, 1)
			go func() { done <- srv.serveWithCallback(ctx, public, callback) }()
			require.ErrorIs(t, waitLoopback(ctx, t, done), net.ErrClosed)
		})
	}
}

func TestLoopbackDrain(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	public, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	callback, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	addr := callback.Addr().String()
	conn := grpctest.Dial(t, addr)
	client := vllmpb.NewInferenceClient(conn)
	proceed := make(chan struct{})
	frontend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set(reqcommon.HeaderContentType, "text/event-stream")
		w.Header().Set(reqcommon.EPPProfileHeaderKey, "decode")
		_, _ = io.WriteString(w, "data: start\n\n")
		_ = http.NewResponseController(w).Flush()
		select {
		case <-proceed:
		case <-r.Context().Done():
			return
		}
		result, err := client.Generate(r.Context(), &vllmpb.GenerateRequest{
			Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{11, 22}}},
		})
		if err != nil {
			t.Errorf("generation callback during shutdown: %v", err)
			return
		}
		_, _ = io.WriteString(w, "data: "+result.GetOutputs().GetText()+"\n\n")
	}))
	t.Cleanup(frontend.Close)
	cfg := loopbackConfig(frontend.Listener.Addr().String())
	cfg.Loopback.CallbackAddr = addr
	worker := grpctest.NewVLLMUpstream(t, grpctest.VLLMUpstreamOptions{})
	decode, err := steps.NewDecodeStep(gateway.New(config.GatewayConfig{Address: worker.URL()}), nil)
	require.NoError(t, err)
	srv := newLoopbackServer(t, cfg, decode)
	done := make(chan error, 1)
	go func() { done <- srv.serveWithCallback(ctx, public, callback) }()
	watch, err := grpc_health_v1.NewHealthClient(conn).Watch(ctx, &grpc_health_v1.HealthCheckRequest{Service: vllmpb.Inference_ServiceDesc.ServiceName})
	require.NoError(t, err)
	_, err = watch.Recv()
	require.NoError(t, err)
	watchDone := make(chan error, 1)
	go func() {
		_, err := watch.Recv()
		watchDone <- err
	}()

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://"+public.Addr().String()+reqcommon.PathCompletions, strings.NewReader(`{"prompt":"hi","stream":true}`))
	require.NoError(t, err)
	resp, err := http.DefaultClient.Do(req)
	require.NoError(t, err)
	defer resp.Body.Close()
	require.Empty(t, resp.Header.Get(reqcommon.EPPProfileHeaderKey))
	first := make([]byte, len("data: start\n\n"))
	_, err = io.ReadFull(resp.Body, first)
	require.NoError(t, err)
	shutdown := make(chan error, 1)
	stopped := make(chan struct{})
	srv.httpServer.RegisterOnShutdown(func() { close(stopped) })
	go func() { shutdown <- srv.Shutdown(ctx) }()
	select {
	case <-stopped:
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	select {
	case err := <-watchDone:
		t.Fatalf("health watch ended before the public request drained: %v", err)
	default:
	}
	close(proceed)
	body, err := io.ReadAll(resp.Body)
	require.NoError(t, err)
	require.Equal(t, "data: ok\n\n", string(body))
	require.NoError(t, waitLoopback(ctx, t, shutdown))
	require.ErrorIs(t, waitLoopback(ctx, t, done), http.ErrServerClosed)
	require.Error(t, waitLoopback(ctx, t, watchDone))
	require.NoError(t, ctx.Err())
}

type loopbackRoundTripFunc func(*http.Request) (*http.Response, error)

func (f loopbackRoundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) {
	return f(r)
}

func TestLoopbackInProcessGatewayRequiresFrontendTransport(t *testing.T) {
	frontend, _ := newCapturingUpstream(t, http.StatusOK, "frontend")
	gw := gateway.NewWithRoundTripper(loopbackRoundTripFunc(func(r *http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: http.StatusOK, Header: make(http.Header), Body: http.NoBody, Request: r}, nil
	}), "http://epp.local")
	cfg := loopbackConfig(frontend.Listener.Addr().String())
	p := pipeline.New([]pipeline.Step{stubStep{name: "decode"}})

	_, err := New(cfg, p, gw, WithWorkerProtocol(config.WorkerProtocolGRPC))
	require.ErrorContains(t, err, "WithFrontendTransport")

	_, err = New(cfg, p, gw, WithWorkerProtocol(config.WorkerProtocolGRPC), WithFrontendTransport(nil))
	require.ErrorContains(t, err, "WithFrontendTransport")
}

func TestLoopbackInProcessGatewayUsesFrontendTransport(t *testing.T) {
	frontend, capture := newCapturingUpstream(t, http.StatusCreated, "frontend")
	var gatewayHits atomic.Int32
	gw := gateway.NewWithRoundTripper(loopbackRoundTripFunc(func(r *http.Request) (*http.Response, error) {
		gatewayHits.Add(1)
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     make(http.Header),
			Body:       io.NopCloser(strings.NewReader("gateway")),
			Request:    r,
		}, nil
	}), "http://epp.local")

	baseTransport := &http.Transport{}
	t.Cleanup(baseTransport.CloseIdleConnections)
	var frontendHits atomic.Int32
	frontendRT := loopbackRoundTripFunc(func(r *http.Request) (*http.Response, error) {
		frontendHits.Add(1)
		return baseTransport.RoundTrip(r)
	})

	srv, err := New(
		loopbackConfig(frontend.Listener.Addr().String()),
		pipeline.New([]pipeline.Step{stubStep{name: "decode"}}),
		gw,
		WithWorkerProtocol(config.WorkerProtocolGRPC),
		WithFrontendTransport(frontendRT),
	)
	require.NoError(t, err)
	t.Cleanup(func() {
		require.NoError(t, srv.Shutdown(context.Background()))
	})

	const body = `{"model":"m","messages":[{"role":"user","content":"hi"}]}`
	rec := httptest.NewRecorder()
	srv.httpServer.Handler.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(body)))

	require.Equal(t, http.StatusCreated, rec.Code)
	require.Equal(t, "frontend", rec.Body.String())
	require.Equal(t, int32(1), frontendHits.Load())
	require.Zero(t, gatewayHits.Load())
	method, path, _, _, gotBody := capture.get()
	require.Equal(t, http.MethodPost, method)
	require.Equal(t, reqcommon.PathChatCompletions, path)
	require.Equal(t, body, string(gotBody))

	// Passthrough requests use the in-process gateway transport.
	passRec := httptest.NewRecorder()
	srv.httpServer.Handler.ServeHTTP(passRec, httptest.NewRequest(http.MethodGet, reqcommon.PathModels, nil))
	require.Equal(t, http.StatusOK, passRec.Code)
	require.Equal(t, "gateway", passRec.Body.String())
	require.Equal(t, int32(1), frontendHits.Load())
	require.Equal(t, int32(1), gatewayHits.Load())
}
