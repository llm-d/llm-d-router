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
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	promtestutil "github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
)

func TestHandleInference_DroppedConnectionRecordsTransportError(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		if conn, _, err := http.NewResponseController(w).Hijack(); err == nil {
			_ = conn.Close()
		}
	}))
	t.Cleanup(upstream.Close)

	for _, tc := range []struct {
		name    string
		step    string
		newStep func(*gateway.Client, map[string]any) (pipeline.Step, error)
		params  map[string]any
		path    string
		body    string
	}{
		{
			name:    "render",
			step:    steps.RenderStepName,
			newStep: steps.NewRenderStep,
			params:  map[string]any{"address": upstream.URL},
			path:    reqcommon.PathChatCompletions,
			body:    `{"model":"m","messages":[{"role":"user","content":"hi"}]}`,
		},
		{
			name:    "sglang_http_prefill",
			step:    steps.PrefillStepName,
			newStep: steps.NewPrefillStep,
			params:  map[string]any{steps.ParamKVConnector: kv.SGLang},
			path:    reqcommon.PathSGLangGenerate,
			body:    `{"model":"m","input_ids":[1]}`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reg := newMetricsRegistry(t)
			gw := gateway.New(config.GatewayConfig{Address: upstream.URL})
			step, err := tc.newStep(gw, tc.params)
			require.NoError(t, err)
			// /generate runs the pipeline only when it ends in prefill and decode.
			decode, err := steps.NewDecodeStep(gw, map[string]any{steps.ParamKVConnector: kv.SGLang})
			require.NoError(t, err)
			srv, err := New(config.ServerConfig{}, pipeline.New([]pipeline.Step{step, decode}), gw)
			require.NoError(t, err)

			rec := httptest.NewRecorder()
			srv.httpServer.Handler.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, tc.path, strings.NewReader(tc.body)))

			require.Equal(t, http.StatusBadGateway, rec.Code, rec.Body.String())
			require.InDelta(t, 1.0, promtestutil.ToFloat64(mustCounter(t, reg, "llm_d_coordinator_step_errors_total",
				map[string]string{"step": tc.step, "error_code": coordmetrics.ErrorCodeUpstreamTransport})), 1e-9)
			require.InDelta(t, 1.0, promtestutil.ToFloat64(mustCounter(t, reg, "llm_d_coordinator_request_error_total",
				map[string]string{"model_name": "m", "error_code": coordmetrics.ErrorCodeUpstreamTransport})), 1e-9)
		})
	}
}
