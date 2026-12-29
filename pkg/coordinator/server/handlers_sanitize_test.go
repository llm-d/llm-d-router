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
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	promtestutil "github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/metrics/metricstest"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

const bodyFieldsSanitizedMetric = "llm_d_coordinator_body_fields_sanitized_total"

func TestHandleInference_SanitizesExternalTextRoutes(t *testing.T) {
	cases := []struct {
		name      string
		path      string
		wantRoute string
		baseField string
	}{
		{name: "chat completions", path: reqcommon.PathChatCompletions, wantRoute: coordmetrics.RouteChatCompletions, baseField: `"messages":[{"role":"user","content":"hi"}]`},
		{name: "string completions", path: reqcommon.PathCompletions, wantRoute: coordmetrics.RouteCompletions, baseField: `"prompt":"hello"`},
		{name: "string-array completions", path: reqcommon.PathCompletions, wantRoute: coordmetrics.RouteCompletions, baseField: `"prompt":["hello","world"]`},
		{name: "messages", path: reqcommon.PathMessages, wantRoute: coordmetrics.RouteMessages, baseField: `"messages":[{"role":"user","content":"hi"}]`},
		{name: "responses", path: reqcommon.PathResponses, wantRoute: coordmetrics.RouteResponses, baseField: `"input":"hi"`},
	}

	for _, tc := range cases {
		t.Run(tc.name+"/strips all forbidden fields from Body and OriginalBody", func(t *testing.T) {
			reg := metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
			step := &capturingStep{}
			srv, err := New(config.ServerConfig{}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
			require.NoError(t, err)

			raw := `{"model":"m",` + tc.baseField +
				`,"prompt_token_ids":[1,2,3]` +
				`,"prompt_render_fingerprint":"secret-fp-1"` +
				`,"render_fingerprint":"secret-fp-2"` +
				`,"kv_transfer_params":{"prompt_token_ids":[4,5],"do_remote_prefill":true}` +
				`,"ec_transfer_params":{"image":[]}` +
				`,"kv_hints":{"protocol_version":"0.1","message_id":"m","actions":[]}` +
				`,"input_ids":[6,7]` +
				`,"bootstrap_host":"10.0.0.66","bootstrap_port":8998,"bootstrap_room":7` +
				`,"routed_dp_rank":9,"data_parallel_rank":8,"disagg_prefill_dp_rank":3}`
			req := httptest.NewRequest(http.MethodPost, tc.path, strings.NewReader(raw))
			req.Header.Set(routing.DataParallelRankHeader, "3")
			rec := httptest.NewRecorder()
			lines := handlerLogLines(t, func() {
				srv.handleInference(rec, req)
			})

			require.Equal(t, http.StatusOK, rec.Code)
			require.NotNil(t, step.captured)
			require.Empty(t, step.captured.OriginalHeaders.Values(routing.DataParallelRankHeader))

			var origMap map[string]any
			require.NoError(t, json.Unmarshal(step.captured.OriginalBody, &origMap))
			for _, field := range reqcommon.ExternalTextRouteSanitizedFields {
				require.NotContains(t, step.captured.Body, field, "Body must not retain %s", field)
				require.NotContains(t, origMap, field, "OriginalBody must not retain %s", field)
			}
			for _, field := range []string{reqcommon.FieldBootstrapHost, reqcommon.FieldBootstrapPort, reqcommon.FieldBootstrapRoom} {
				require.NotContains(t, step.captured.Body, field, "Body must not retain %s", field)
				require.NotContains(t, origMap, field, "OriginalBody must not retain %s", field)
			}
			require.Equal(t, "m", step.captured.Body["model"])
			require.Equal(t, "m", origMap["model"])

			for _, line := range lines {
				require.NotContains(t, line, "secret-fp-1", "client field values must not reach logs")
				require.NotContains(t, line, "secret-fp-2", "client field values must not reach logs")
			}

			got := promtestutil.ToFloat64(mustCounter(t, reg, bodyFieldsSanitizedMetric, map[string]string{
				"component": metricsutil.SanitizeComponentCoordinator,
				"route":     tc.wantRoute,
				"action":    metricsutil.SanitizeActionStripped,
			}))
			require.InDelta(t, 1.0, got, 1e-9)
		})

		t.Run(tc.name+"/rejects with 400 when policy is reject", func(t *testing.T) {
			reg := metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
			step := &capturingStep{}
			srv, err := New(config.ServerConfig{BodyFieldsSanitizationPolicy: reqcommon.BodyFieldsSanitizationPolicyReject}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
			require.NoError(t, err)

			raw := `{"model":"m",` + tc.baseField + `,"prompt_token_ids":[1,2,3]}`
			rec := httptest.NewRecorder()
			srv.handleInference(rec, httptest.NewRequest(http.MethodPost, tc.path, strings.NewReader(raw)))

			require.Equal(t, http.StatusBadRequest, rec.Code)
			require.Nil(t, step.captured, "rejected request must not reach pipeline")
			require.Contains(t, rec.Body.String(), reqcommon.FieldPromptTokenIDs)

			got := promtestutil.ToFloat64(mustCounter(t, reg, bodyFieldsSanitizedMetric, map[string]string{
				"component": metricsutil.SanitizeComponentCoordinator,
				"route":     tc.wantRoute,
				"action":    metricsutil.SanitizeActionRejected,
			}))
			require.InDelta(t, 1.0, got, 1e-9)
		})

		t.Run(tc.name+"/preserves fields when policy is trustCaller", func(t *testing.T) {
			reg := metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
			step := &capturingStep{}
			srv, err := New(config.ServerConfig{BodyFieldsSanitizationPolicy: reqcommon.BodyFieldsSanitizationPolicyTrustCaller}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
			require.NoError(t, err)

			raw := `{"model":"m",` + tc.baseField + `,"prompt_token_ids":[1,2,3],"kv_transfer_params":{"do_remote_prefill":true},"kv_hints":{"actions":[]}}`
			req := httptest.NewRequest(http.MethodPost, tc.path, strings.NewReader(raw))
			req.Header.Set(routing.DataParallelRankHeader, "3")
			rec := httptest.NewRecorder()
			srv.handleInference(rec, req)

			require.Equal(t, http.StatusOK, rec.Code)
			require.NotNil(t, step.captured)
			require.Equal(t, "3", step.captured.OriginalHeaders.Get(routing.DataParallelRankHeader))
			require.Contains(t, step.captured.Body, reqcommon.FieldPromptTokenIDs)
			require.Contains(t, step.captured.Body, reqcommon.FieldKVTransferParams)
			require.Contains(t, step.captured.Body, reqcommon.FieldKVHints)
			require.Zero(t, seriesCount(t, reg, bodyFieldsSanitizedMetric))
		})
	}
}

func TestHandleInference_RejectPolicyAlsoRejectsKVTransferParams(t *testing.T) {
	reg := metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
	step := &capturingStep{}
	srv, err := New(config.ServerConfig{BodyFieldsSanitizationPolicy: reqcommon.BodyFieldsSanitizationPolicyReject}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
	require.NoError(t, err)

	raw := `{"model":"m","messages":[{"role":"user","content":"hi"}],"kv_transfer_params":{"do_remote_prefill":true}}`
	rec := httptest.NewRecorder()
	srv.handleInference(rec, httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(raw)))

	require.Equal(t, http.StatusBadRequest, rec.Code)
	require.Nil(t, step.captured)
	got := promtestutil.ToFloat64(mustCounter(t, reg, bodyFieldsSanitizedMetric, map[string]string{
		"component": metricsutil.SanitizeComponentCoordinator,
		"route":     coordmetrics.RouteChatCompletions,
		"action":    metricsutil.SanitizeActionRejected,
	}))
	require.InDelta(t, 1.0, got, 1e-9)
}

// A JSON parser decodes an escaped key and keeps the last of two equal keys.
// The model server does the same, so the handler must match the decoded key and
// must not keep either copy in Body or OriginalBody.
func TestHandleInference_StripsEscapedAndDuplicateKeys(t *testing.T) {
	cases := map[string]string{
		"escaped key":   `"kv_transfer_\u0070arams":{"do_remote_prefill":true}`,
		"duplicate key": `"kv_transfer_params":{"do_remote_prefill":true},"kv_transfer_params":{"do_remote_decode":true}`,
	}
	for name, field := range cases {
		t.Run(name, func(t *testing.T) {
			metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
			step := &capturingStep{}
			srv, err := New(config.ServerConfig{}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
			require.NoError(t, err)

			raw := `{"model":"m","messages":[{"role":"user","content":"hi"}],` + field + `}`
			rec := httptest.NewRecorder()
			srv.handleInference(rec, httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(raw)))

			require.Equal(t, http.StatusOK, rec.Code)
			require.NotNil(t, step.captured)
			require.NotContains(t, step.captured.Body, reqcommon.FieldKVTransferParams)
			require.NotContains(t, string(step.captured.OriginalBody), "do_remote")
		})
	}
}

func TestHandleInference_PreservesClientTokensOnDedicatedTokenRoutes(t *testing.T) {
	cases := []struct {
		name           string
		path           string
		body           string
		preservedField string
	}{
		{
			name:           "vLLM HTTP generate preserves token_ids and prompt_token_ids",
			path:           reqcommon.PathVLLMGenerate,
			body:           `{"model":"m","token_ids":[1,2,3],"prompt_token_ids":[1,2,3],"kv_transfer_params":{"do_remote_prefill":true}}`,
			preservedField: "prompt_token_ids",
		},
		{
			name:           "SGLang HTTP generate preserves input_ids",
			path:           reqcommon.PathSGLangGenerate,
			body:           `{"model":"m","input_ids":[10,20,30],"kv_transfer_params":{"do_remote_prefill":true},"bootstrap_host":"10.0.0.66","bootstrap_port":8998,"bootstrap_room":7,"routed_dp_rank":9,"data_parallel_rank":8,"disagg_prefill_dp_rank":3}`,
			preservedField: "input_ids",
		},
		{
			name:           "token-array completions preserves prompt token array",
			path:           reqcommon.PathCompletions,
			body:           `{"model":"m","prompt":[1,2,3],"kv_transfer_params":{"do_remote_prefill":true},"bootstrap_host":"10.0.0.66","bootstrap_port":8998,"bootstrap_room":7,"routed_dp_rank":9,"data_parallel_rank":8,"disagg_prefill_dp_rank":3}`,
			preservedField: "prompt",
		},
		{
			name:           "batch token-array completions preserves prompt token arrays",
			path:           reqcommon.PathCompletions,
			body:           `{"model":"m","prompt":[[1,2],[3,4]]}`,
			preservedField: "prompt",
		},
	}

	for _, tc := range cases {
		for _, policy := range []reqcommon.BodyFieldsSanitizationPolicy{
			reqcommon.BodyFieldsSanitizationPolicyStrip,
			reqcommon.BodyFieldsSanitizationPolicyReject,
		} {
			t.Run(tc.name+"/"+string(policy), func(t *testing.T) {
				reg := metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
				step := &capturingStep{}
				srv, err := New(config.ServerConfig{BodyFieldsSanitizationPolicy: policy}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
				require.NoError(t, err)

				rec := httptest.NewRecorder()
				srv.handleInference(rec, httptest.NewRequest(http.MethodPost, tc.path, strings.NewReader(tc.body)))

				require.Equal(t, http.StatusOK, rec.Code)
				require.NotNil(t, step.captured)
				require.Contains(t, step.captured.Body, tc.preservedField)
				require.NotContains(t, step.captured.Body, reqcommon.FieldKVTransferParams, "kv_transfer_params is still dropped on token routes")
				for _, field := range []string{reqcommon.FieldBootstrapHost, reqcommon.FieldBootstrapPort, reqcommon.FieldBootstrapRoom, reqcommon.FieldRoutedDPRank, reqcommon.FieldDataParallelRank, reqcommon.FieldDisaggPrefillDPRank} {
					require.NotContains(t, step.captured.Body, field, "SGLang bootstrap and data-parallel rank fields are dropped on token routes")
				}
				require.Zero(t, seriesCount(t, reg, bodyFieldsSanitizedMetric))
			})
		}
	}
}

// A vLLM worker also reads kv_transfer_params and ec_transfer_params from
// vllm_xargs and from sampling_params, so the handler drops those copies with
// the top-level fields.
func TestHandleInference_DropsNestedTransferParams(t *testing.T) {
	const clientKV = `"kv_transfer_params":{"do_remote_prefill":true},"ec_transfer_params":{"image":[]},"kv_cache_report_mode":"full"`
	tests := []struct {
		name     string
		path     string
		body     string
		wantBody string
	}{
		{
			name:     "chat_completions_vllm_xargs",
			path:     reqcommon.PathChatCompletions,
			body:     `{"model":"m","messages":[{"role":"user","content":"hi"}],"vllm_xargs":{` + clientKV + `,"k":"v"}}`,
			wantBody: `{"model":"m","messages":[{"role":"user","content":"hi"}],"vllm_xargs":{"k":"v"}}`,
		},
		{
			name:     "vllm_generate_extra_args",
			path:     reqcommon.PathVLLMGenerate,
			body:     `{"model":"m","token_ids":[1,2,3],"sampling_params":{"max_tokens":4,"extra_args":{` + clientKV + `,"k":"v"}}}`,
			wantBody: `{"model":"m","token_ids":[1,2,3],"sampling_params":{"max_tokens":4,"extra_args":{"k":"v"}}}`,
		},
		{
			name:     "vllm_generate_vllm_xargs",
			path:     reqcommon.PathVLLMGenerate,
			body:     `{"model":"m","token_ids":[1,2,3],"sampling_params":{"max_tokens":4,"vllm_xargs":{` + clientKV + `,"k":"v"}}}`,
			wantBody: `{"model":"m","token_ids":[1,2,3],"sampling_params":{"max_tokens":4,"vllm_xargs":{"k":"v"}}}`,
		},
		{
			name:     "token_array_completions_vllm_xargs",
			path:     reqcommon.PathCompletions,
			body:     `{"model":"m","prompt":[1,2,3],"vllm_xargs":{` + clientKV + `,"k":"v"}}`,
			wantBody: `{"model":"m","prompt":[1,2,3],"vllm_xargs":{"k":"v"}}`,
		},
		{
			name:     "vllm_generate_top_level_ec_transfer_params",
			path:     reqcommon.PathVLLMGenerate,
			body:     `{"model":"m","token_ids":[1,2,3],"ec_transfer_params":{"image":[]}}`,
			wantBody: `{"model":"m","token_ids":[1,2,3]}`,
		},
		{
			name:     "vllm_generate_top_level_kv_hints",
			path:     reqcommon.PathVLLMGenerate,
			body:     `{"model":"m","token_ids":[1,2,3],"kv_hints":{"actions":[]}}`,
			wantBody: `{"model":"m","token_ids":[1,2,3]}`,
		},
		{
			name:     "token_array_completions_top_level_ec_transfer_params",
			path:     reqcommon.PathCompletions,
			body:     `{"model":"m","prompt":[1,2,3],"ec_transfer_params":{"image":[]}}`,
			wantBody: `{"model":"m","prompt":[1,2,3]}`,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
			step := &capturingStep{}
			srv, err := New(config.ServerConfig{}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
			require.NoError(t, err)

			rec := httptest.NewRecorder()
			srv.handleInference(rec, httptest.NewRequest(http.MethodPost, tc.path, strings.NewReader(tc.body)))

			require.Equal(t, http.StatusOK, rec.Code)
			require.NotNil(t, step.captured)
			require.JSONEq(t, tc.wantBody, string(step.captured.OriginalBody))
			body, err := json.Marshal(step.captured.Body)
			require.NoError(t, err)
			require.JSONEq(t, tc.wantBody, string(body))
		})
	}
}

func TestHandleInference_RejectPolicyRejectsNestedKVTransferParams(t *testing.T) {
	metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
	step := &capturingStep{}
	srv, err := New(config.ServerConfig{BodyFieldsSanitizationPolicy: reqcommon.BodyFieldsSanitizationPolicyReject}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
	require.NoError(t, err)

	raw := `{"model":"m","messages":[{"role":"user","content":"hi"}],"vllm_xargs":{"kv_transfer_params":{"do_remote_prefill":true}}}`
	rec := httptest.NewRecorder()
	srv.handleInference(rec, httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(raw)))

	require.Equal(t, http.StatusBadRequest, rec.Code)
	require.Contains(t, rec.Body.String(), "vllm_xargs.kv_transfer_params")
	require.Nil(t, step.captured)
}

func TestHandleInference_RejectPolicyRejectsECTransferParams(t *testing.T) {
	metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
	step := &capturingStep{}
	srv, err := New(config.ServerConfig{BodyFieldsSanitizationPolicy: reqcommon.BodyFieldsSanitizationPolicyReject}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
	require.NoError(t, err)

	raw := `{"model":"m","messages":[{"role":"user","content":"hi"}],"ec_transfer_params":{"image":[]}}`
	rec := httptest.NewRecorder()
	srv.handleInference(rec, httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(raw)))

	require.Equal(t, http.StatusBadRequest, rec.Code)
	require.Contains(t, rec.Body.String(), reqcommon.FieldECTransferParams)
	require.Nil(t, step.captured)
}

func TestHandleInference_RejectPolicyRejectsBootstrapPort(t *testing.T) {
	reg := metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
	step := &capturingStep{}
	srv, err := New(config.ServerConfig{BodyFieldsSanitizationPolicy: reqcommon.BodyFieldsSanitizationPolicyReject}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
	require.NoError(t, err)

	raw := `{"model":"m","messages":[{"role":"user","content":"hi"}],"bootstrap_port":8998}`
	rec := httptest.NewRecorder()
	srv.handleInference(rec, httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(raw)))

	require.Equal(t, http.StatusBadRequest, rec.Code)
	require.Contains(t, rec.Body.String(), reqcommon.FieldBootstrapPort)
	require.Nil(t, step.captured)
	got := promtestutil.ToFloat64(mustCounter(t, reg, bodyFieldsSanitizedMetric, map[string]string{
		"component": metricsutil.SanitizeComponentCoordinator,
		"route":     coordmetrics.RouteChatCompletions,
		"action":    metricsutil.SanitizeActionRejected,
	}))
	require.InDelta(t, 1.0, got, 1e-9)
}

func TestHandleInference_RejectPolicyRejectsKVCacheReportMode(t *testing.T) {
	metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
	step := &capturingStep{}
	srv, err := New(config.ServerConfig{BodyFieldsSanitizationPolicy: reqcommon.BodyFieldsSanitizationPolicyReject}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
	require.NoError(t, err)

	raw := `{"model":"m","messages":[{"role":"user","content":"hi"}],"vllm_xargs":{"kv_cache_report_mode":"full"}}`
	rec := httptest.NewRecorder()
	srv.handleInference(rec, httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(raw)))

	require.Equal(t, http.StatusBadRequest, rec.Code)
	require.Contains(t, rec.Body.String(), "vllm_xargs.kv_cache_report_mode")
	require.Nil(t, step.captured)
}

func TestNew_RejectsInvalidBodyFieldsSanitizationPolicy(t *testing.T) {
	_, err := New(config.ServerConfig{BodyFieldsSanitizationPolicy: "invalid"}, pipeline.New(nil), gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
	require.Error(t, err)
	require.Contains(t, err.Error(), "bodyFieldsSanitizationPolicy")
}
