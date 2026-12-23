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
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline/builder"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
)

func TestSGLangPrefillStreamFailureCancelsDecode(t *testing.T) {
	for _, tc := range []struct {
		name, event   string
		status        int
		decodeHeaders bool
	}{
		{"truncated_prefill", "", 502, false},
		{"prefill_error_event", `{"error":{"message":"prefill failed"}}`, 502, false},
		{"prefill_error_after_decode_headers", `{"error":{"message":"prefill failed"}}`, 200, true},
		{"bad_request", `{"error":{"code":400}}`, 400, false},
		{"unprocessable", `{"error":{"code":422}}`, 422, false},
		{"unavailable", `{"error":{"code":503}}`, 502, false},
		{"abort_400", `{"meta_info":{"finish_reason":{"type":"abort","status_code":400}}}`, 400, false},
		{"abort_503", `{"meta_info":{"finish_reason":{"type":"abort","status_code":503}}}`, 502, false},
		{"abort_400_after_headers", `{"meta_info":{"finish_reason":{"type":"abort","status_code":400}}}`, 200, true},
		{"abort_503_after_headers", `{"meta_info":{"finish_reason":{"type":"abort","status_code":503}}}`, 200, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			testSGLangPrefillStreamFailure(t, tc.event, tc.status, tc.decodeHeaders)
		})
	}
}

func testSGLangPrefillStreamFailure(t *testing.T, event string, status int, decodeHeaders bool) {
	t.Helper()
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	decodeStarted := make(chan struct{})
	decodeCancelled := make(chan struct{})
	failPrefill := make(chan struct{})
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Header.Get(reqcommon.EPPProfileHeaderKey) {
		case gateway.PhasePrefill:
			w.Header().Set(routing.PrefillEndpointHeader, "192.0.2.1:30000")
			w.Header().Set("Content-Type", "text/event-stream")
			if event == "" {
				w.Header().Set("Content-Length", "100")
			}
			w.WriteHeader(http.StatusOK)
			if err := http.NewResponseController(w).Flush(); err != nil {
				t.Errorf("flushing prefill headers: %v", err)
				return
			}
			select {
			case <-failPrefill:
				if event != "" {
					_, _ = io.WriteString(w, "data: "+event+"\n\ndata: [DONE]\n\n")
				}
			case <-ctx.Done():
			}
		case gateway.PhaseDecode:
			_, _ = io.Copy(io.Discard, r.Body)
			if decodeHeaders {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.WriteString(w, "data: {}\n\n")
				if err := http.NewResponseController(w).Flush(); err != nil {
					t.Errorf("flushing decode headers: %v", err)
				}
			}
			close(decodeStarted)
			select {
			case <-r.Context().Done():
				close(decodeCancelled)
			case <-ctx.Done():
			}
		default:
			t.Error("unexpected worker phase")
			w.WriteHeader(http.StatusBadRequest)
		}
	}))
	t.Cleanup(worker.Close)

	gw := gateway.New(config.GatewayConfig{Address: worker.URL})
	p, err := builder.Build(&config.Config{Pipeline: config.PipelineConfig{KVConnector: kv.SGLang, Steps: []config.StepConfig{
		{Type: steps.PrefillStepName}, {Type: steps.DecodeStepName},
	}}}, gw)
	require.NoError(t, err)
	srv, err := New(config.ServerConfig{}, p, gw)
	require.NoError(t, err)
	server := httptest.NewServer(srv.httpServer.Handler)
	t.Cleanup(server.Close)

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, server.URL+reqcommon.PathSGLangGenerate,
		strings.NewReader(`{"input_ids":[1,2]}`))
	require.NoError(t, err)
	if !decodeHeaders {
		go func() {
			select {
			case <-decodeStarted:
				close(failPrefill)
			case <-ctx.Done():
			}
		}()
	}
	resp, err := server.Client().Do(req)
	require.NoError(t, err)
	defer resp.Body.Close()
	require.Equal(t, status, resp.StatusCode)
	if decodeHeaders {
		close(failPrefill)
		body, err := io.ReadAll(resp.Body)
		require.ErrorIs(t, err, io.ErrUnexpectedEOF)
		require.Contains(t, string(body), "data: {}")
	}

	select {
	case <-decodeCancelled:
	case <-ctx.Done():
		t.Fatal("decode request was not cancelled")
	}
	require.NoError(t, ctx.Err())
	select {
	case <-failPrefill:
	default:
		t.Fatal("server failed before the prefill worker interrupted decode")
	}
}

type sglangWorkerTransport struct {
	paths  []string
	phases []string
	bodies []map[string]any
}

func (w *sglangWorkerTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	defer r.Body.Close()
	var body map[string]any
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		return nil, err
	}
	phase := r.Header.Get(reqcommon.EPPProfileHeaderKey)
	w.paths = append(w.paths, r.URL.Path)
	w.phases = append(w.phases, phase)
	w.bodies = append(w.bodies, body)
	rec := httptest.NewRecorder()
	switch {
	case phase == gateway.PhasePrefill && r.URL.Path == reqcommon.PathCompletions:
		_, _ = io.WriteString(rec, `{"kv_transfer_params":{"bootstrap_room":42}}`)
	case phase == gateway.PhasePrefill:
		rec.Header().Set(routing.PrefillEndpointHeader, "192.0.2.1:30000")
		rec.Header().Set(routing.PrefillDataParallelRankHeader, "2")
		rec.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(rec, "data: [DONE]\n\n")
	default:
		_, _ = io.WriteString(rec, `{"text":"ok"}`)
	}
	return rec.Result(), nil
}

func TestSGLangGenerateAdmission(t *testing.T) {
	reg := newMetricsRegistry(t)
	for _, tc := range []struct {
		name, body    string
		limit, status int
	}{
		{"over_limit", `{"input_ids":[1,2,3]}`, 2, 400},
		{"empty", `{"input_ids":[]}`, 2, 400},
		{"null_text", `{"model":"m","text":null,"input_ids":[1]}`, 2, 200},
		{"unlimited_empty", `{"model":"m","input_ids":[]}`, 0, 200},
		{"unlimited_text", `{"model":"m","text":"hello"}`, 0, 200},
		{"unlimited_batch", `{"model":"m","input_ids":[[1],[2,3]]}`, 0, 200},
		{"unlimited", `{"model":"m","input_ids":[1,2,3]}`, 0, 200},
		{"batch", `{"input_ids":[[1,2,3]]}`, 2, 400},
		{"text", `{"text":"hello"}`, 2, 400},
		{"mixed_text", `{"text":"hello","input_ids":[1]}`, 2, 400},
		{"embeddings", `{"input_embeds":[[1]],"input_ids":[1]}`, 2, 400},
		{"at_limit", `{"model":"m","input_ids":[1,2]}`, 2, 200},
	} {
		t.Run(tc.name, func(t *testing.T) {
			worker := &sglangWorkerTransport{}
			transport := &http.Transport{}
			transport.RegisterProtocol("http", worker)
			gw := gateway.NewWithTransport(transport, stubGatewayURL)
			cfg := &config.Config{Pipeline: config.PipelineConfig{KVConnector: kv.SGLang, Steps: []config.StepConfig{
				{Type: steps.RenderStepName, Params: map[string]any{"max_total_tokens": tc.limit, "address": stubGatewayURL}},
				{Type: steps.PrefillStepName}, {Type: steps.DecodeStepName},
			}}}
			p, err := builder.Build(cfg, gw)
			require.NoError(t, err)
			srv, err := New(cfg.Server, p, gw)
			require.NoError(t, err)
			handler := srv.httpServer.Handler
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathSGLangGenerate, strings.NewReader(tc.body))
			rec := httptest.NewRecorder()
			handler.ServeHTTP(rec, req)
			require.Equal(t, tc.status, rec.Code, rec.Body.String())
			if tc.status == 400 {
				require.Empty(t, worker.phases)
				return
			}
			require.Equal(t, []string{gateway.PhasePrefill, gateway.PhaseDecode}, worker.phases)
			require.Equal(t, "127.0.0.1", worker.bodies[0]["bootstrap_host"])
			require.Equal(t, "192.0.2.1", worker.bodies[1]["bootstrap_host"])
			require.Equal(t, float64(2), worker.bodies[1]["disagg_prefill_dp_rank"])
		})
	}
	require.Equal(t, uint64(5), histogramCount(t, reg, "llm_d_coordinator_request_input_tokens", map[string]string{"model_name": "m"}))
	require.Equal(t, 9.0, histogramSum(t, reg, "llm_d_coordinator_request_input_tokens", map[string]string{"model_name": "m"}))
}

func TestSGLangGenerateRouting(t *testing.T) {
	prefill := config.StepConfig{Type: steps.PrefillStepName}
	decode := config.StepConfig{Type: steps.DecodeStepName}
	media := config.StepConfig{Type: steps.ReplaceMediaURLsStepName}
	for _, tc := range []struct {
		name     string
		protocol string
		steps    []config.StepConfig
		phases   []string
	}{
		{"http", config.WorkerProtocolHTTP, []config.StepConfig{prefill, decode}, []string{gateway.PhasePrefill, gateway.PhaseDecode}},
		{"default_http_with_prefix", "", []config.StepConfig{media, prefill, decode}, []string{gateway.PhasePrefill, gateway.PhaseDecode}},
		{"non_adjacent", "", []config.StepConfig{prefill, media, decode}, []string{gateway.PhaseDecode}},
		{"non_terminal", "", []config.StepConfig{prefill, decode, media}, []string{gateway.PhaseDecode}},
		{"grpc", config.WorkerProtocolGRPC, []config.StepConfig{prefill, decode}, []string{gateway.PhaseDecode}},
		{"decode_only", "", []config.StepConfig{decode}, []string{gateway.PhaseDecode}},
		{"duplicate_prefill", "", []config.StepConfig{prefill, prefill, decode}, []string{gateway.PhaseDecode}},
		{"duplicate_decode", "", []config.StepConfig{decode, prefill, decode}, []string{gateway.PhaseDecode}},
		{"connector_override", "", []config.StepConfig{prefill, {Type: steps.DecodeStepName, Params: map[string]any{steps.ParamKVConnector: kv.SharedStorage}}}, []string{gateway.PhaseDecode}},
		{"conditional_decode", "", []config.StepConfig{{Type: steps.ConditionalDecodeStepName}, prefill, decode}, []string{gateway.PhaseDecode}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			worker := &sglangWorkerTransport{}
			transport := &http.Transport{}
			transport.RegisterProtocol("http", worker)
			gw := gateway.NewWithTransport(transport, stubGatewayURL)
			cfg := &config.Config{Pipeline: config.PipelineConfig{WorkerProtocol: tc.protocol, KVConnector: kv.SGLang, Steps: tc.steps}}
			p, err := builder.Build(cfg, gw)
			require.NoError(t, err)
			t.Cleanup(func() { require.NoError(t, p.Close()) })
			srv, err := New(cfg.Server, p, gw, WithWorkerProtocol(tc.protocol))
			require.NoError(t, err)
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathSGLangGenerate, strings.NewReader(`{"model":"m","input_ids":[1]}`))
			rec := httptest.NewRecorder()
			srv.httpServer.Handler.ServeHTTP(rec, req)
			require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
			require.Equal(t, tc.phases, worker.phases)
			for _, path := range worker.paths {
				require.Equal(t, reqcommon.PathSGLangGenerate, path)
			}
		})
	}
}
