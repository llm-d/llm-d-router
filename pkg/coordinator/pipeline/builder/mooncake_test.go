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

package builder

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"

	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
)

// The worker addresses and engine ID a fixture gateway reports back through
// the handoff metadata.
const (
	mooncakeWorkerA = "10.0.0.2:8000"
	mooncakeWorkerB = "10.0.0.3:8000"
	mooncakeEngineA = "engine-a"
)

// mooncakeFixture is one request driven through the built pipeline against a
// fixture gateway that answers the prefill and decode phases.
type mooncakeFixture struct {
	name, endpoint, servedEndpoint, engineID string
	port                                     int
	// choices and mediaPartType are set on the request body to exercise the
	// admission check; nil leaves the field out.
	choices, mediaPartType any
	stream                 bool
	includeMetadata        bool
	prefillFailure         bool
	invalidBody            bool
	cancel                 bool
}

// run builds the Mooncake pipeline against a fixture gateway, executes one
// request, and returns the pipeline with its step parameters recorded for the
// assertions of the surrounding test.
type mooncakeRun struct {
	t           *testing.T
	fixture     mooncakeFixture
	pipeline    *pipeline.Pipeline
	req         *pipeline.RequestContext
	rec         *httptest.ResponseRecorder
	prefill     map[string]any
	decode      map[string]any
	decodeCalls int
	err         error
}

func runMooncakeRequest(t *testing.T, tc mooncakeFixture) *mooncakeRun {
	t.Helper()
	ctx := t.Context()
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	headers := mooncakePrefillHeaders(ctx, t, tc.endpoint, tc.servedEndpoint, tc.engineID, tc.port, tc.includeMetadata)

	var mu sync.Mutex
	run := &mooncakeRun{t: t, fixture: tc}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get(routing.MooncakePrefillHandoffHeader) != "" {
			t.Error("coordinator forwarded the handoff response header to a worker")
		}
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("read fixture request: %v", err)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		params, _ := body[reqcommon.FieldKVTransferParams].(map[string]any)
		mu.Lock()
		switch r.Header.Get(reqcommon.EPPProfileHeaderKey) {
		case gateway.PhasePrefill:
			run.prefill = params
			mu.Unlock()
			if tc.prefillFailure {
				w.WriteHeader(http.StatusBadGateway)
				return
			}
			if tc.cancel {
				cancel()
				return
			}
			for key, values := range headers {
				for _, value := range values {
					w.Header().Add(key, value)
				}
			}
			if tc.invalidBody {
				_, _ = fmt.Fprint(w, "invalid JSON")
				return
			}
			_, _ = fmt.Fprint(w, `{}`)
		case gateway.PhaseDecode:
			run.decode = params
			run.decodeCalls++
			mu.Unlock()
			w.Header().Set(routing.MooncakePrefillHandoffHeader, "internal")
			if tc.stream {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = fmt.Fprint(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"done\"}}]}\n\ndata: [DONE]\n\n")
			} else {
				w.Header().Set("Content-Type", "application/json")
				_, _ = fmt.Fprint(w, `{"choices":[{"index":0,"message":{"role":"assistant","content":"done"}}]}`)
			}
		default:
			mu.Unlock()
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	t.Cleanup(srv.Close)

	cfg := &config.Config{Pipeline: mooncakePipelineConfig()}
	p, err := Build(cfg, gateway.New(config.GatewayConfig{Address: srv.URL}))
	require.NoError(t, err)
	rec := httptest.NewRecorder()
	req := &pipeline.RequestContext{
		RequestID:    "test-mooncake",
		OriginalPath: reqcommon.PathChatCompletions,
		Model:        "m",
		Stream:       tc.stream,
		Body: map[string]any{
			"model": "m", "stream": tc.stream,
			"messages": []any{map[string]any{"role": "user", "content": "hello"}},
		},
		OriginalHeaders: http.Header{http.CanonicalHeaderKey(routing.MooncakePrefillHandoffHeader): {"ignored"}},
		ResponseWriter:  rec,
	}
	if tc.choices != nil {
		req.Body[reqcommon.FieldN] = tc.choices
	}
	if tc.mediaPartType != nil {
		req.Body["messages"] = []any{map[string]any{"role": "user", "content": []any{
			map[string]any{"type": tc.mediaPartType},
		}}}
	}
	run.err = p.Execute(ctx, req)
	run.pipeline, run.req, run.rec = p, req, rec
	return run
}

// TestMooncakeHTTPPipelineServesSupportedRequests covers the requests the
// handoff carries: one completion, text-only content, and both streamed and
// non-streamed decode replies.
func TestMooncakeHTTPPipelineServesSupportedRequests(t *testing.T) {
	seenIDs := map[string]bool{}
	for _, tc := range []struct {
		mooncakeFixture
		wantBootstrap string
	}{
		{mooncakeFixture{name: "unary", endpoint: mooncakeWorkerA, servedEndpoint: mooncakeWorkerA,
			engineID: mooncakeEngineA, port: 8998, includeMetadata: true}, "http://10.0.0.2:8998"},
		{mooncakeFixture{name: "streaming", endpoint: mooncakeWorkerB, servedEndpoint: mooncakeWorkerB,
			engineID: "engine-b", port: 8999, includeMetadata: true, stream: true}, "http://10.0.0.3:8999"},
		{mooncakeFixture{name: "one_completion", endpoint: mooncakeWorkerA, servedEndpoint: mooncakeWorkerA,
			engineID: mooncakeEngineA, port: 8998, includeMetadata: true, choices: 1}, "http://10.0.0.2:8998"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			run := runMooncakeRequest(t, tc.mooncakeFixture)
			require.NoError(t, run.err)

			id, _ := run.prefill[reqcommon.FieldTransferID].(string)
			require.NotEmpty(t, id)
			require.False(t, seenIDs[id], "transfer IDs must be unique per request")
			seenIDs[id] = true
			require.Equal(t, false, run.prefill[reqcommon.FieldDoRemotePrefill])
			require.Equal(t, true, run.prefill[reqcommon.FieldDoRemoteDecode])
			require.Equal(t, map[string]any{
				reqcommon.FieldDoRemotePrefill: true, reqcommon.FieldDoRemoteDecode: false,
				reqcommon.FieldTransferID: id, reqcommon.FieldRemoteEngineID: tc.engineID,
				reqcommon.FieldRemoteBootstrapAddr: tc.wantBootstrap,
			}, run.decode)
			require.Equal(t, 1, run.decodeCalls)
			require.Contains(t, run.rec.Body.String(), "done")
			require.Empty(t, run.rec.Header().Get(routing.MooncakePrefillHandoffHeader))
			require.Error(t, run.pipeline.Steps()[1].Execute(t.Context(), run.req), "handoff may not be prepared twice")
		})
	}
}

// TestMooncakeHTTPPipelineRejectsUnsupportedRequests covers the requests the
// handoff cannot carry. Each must fail before the decode phase, which is the
// only phase that would consume a prepared handoff.
func TestMooncakeHTTPPipelineRejectsUnsupportedRequests(t *testing.T) {
	for _, tc := range []mooncakeFixture{
		{name: "missing_metadata", endpoint: mooncakeWorkerA, servedEndpoint: mooncakeWorkerA},
		{name: "different_served_endpoint", endpoint: mooncakeWorkerA, servedEndpoint: mooncakeWorkerB,
			engineID: mooncakeEngineA, port: 8998, includeMetadata: true},
		{name: "invalid_bootstrap_port", endpoint: mooncakeWorkerA, servedEndpoint: mooncakeWorkerA,
			engineID: mooncakeEngineA, includeMetadata: true},
		{name: "prefill_failure", endpoint: mooncakeWorkerA, servedEndpoint: mooncakeWorkerA,
			engineID: mooncakeEngineA, port: 8998, includeMetadata: true, prefillFailure: true},
		{name: "invalid_prefill_body", endpoint: mooncakeWorkerA, servedEndpoint: mooncakeWorkerA,
			engineID: mooncakeEngineA, port: 8998, includeMetadata: true, invalidBody: true},
		{name: "prefill_cancellation", endpoint: mooncakeWorkerA, servedEndpoint: mooncakeWorkerA,
			engineID: mooncakeEngineA, port: 8998, includeMetadata: true, cancel: true},
		{name: "multiple_completions", endpoint: mooncakeWorkerA, servedEndpoint: mooncakeWorkerA,
			engineID: mooncakeEngineA, port: 8998, includeMetadata: true, choices: 2},
		{name: "quoted_completion_count", endpoint: mooncakeWorkerA, servedEndpoint: mooncakeWorkerA,
			engineID: mooncakeEngineA, port: 8998, includeMetadata: true, choices: "2"},
		{name: "fractional_completion_count", endpoint: mooncakeWorkerA, servedEndpoint: mooncakeWorkerA,
			engineID: mooncakeEngineA, port: 8998, includeMetadata: true, choices: 2.5},
		{name: "zero_completions", endpoint: mooncakeWorkerA, servedEndpoint: mooncakeWorkerA,
			engineID: mooncakeEngineA, port: 8998, includeMetadata: true, choices: 0},
		{name: "image_embeds_part", endpoint: mooncakeWorkerA, servedEndpoint: mooncakeWorkerA,
			engineID: mooncakeEngineA, port: 8998, includeMetadata: true, mediaPartType: reqcommon.PartTypeImageEmbeds},
		{name: "audio_embeds_part", endpoint: mooncakeWorkerA, servedEndpoint: mooncakeWorkerA,
			engineID: mooncakeEngineA, port: 8998, includeMetadata: true, mediaPartType: reqcommon.PartTypeAudioEmbeds},
		{name: "video_embeds_part", endpoint: mooncakeWorkerA, servedEndpoint: mooncakeWorkerA,
			engineID: mooncakeEngineA, port: 8998, includeMetadata: true, mediaPartType: reqcommon.PartTypeVideoEmbeds},
		{name: "image_url_part", endpoint: mooncakeWorkerA, servedEndpoint: mooncakeWorkerA,
			engineID: mooncakeEngineA, port: 8998, includeMetadata: true, mediaPartType: reqcommon.PartTypeImageURL},
	} {
		t.Run(tc.name, func(t *testing.T) {
			run := runMooncakeRequest(t, tc)
			require.Error(t, run.err)
			require.Zero(t, run.decodeCalls)
			require.Nil(t, run.req.MooncakeHandoff)
			require.Empty(t, run.decode, "a rejected request must not prepare decode")
		})
	}
}

// TestBuildRejectsMooncakePipelineConfig covers configurations the Mooncake
// connector cannot serve. Each row changes one field of mooncakePipelineConfig
// and asserts the reason Build reports, so a configuration error stays covered
// even if the builder stops validating before it builds.
func TestBuildRejectsMooncakePipelineConfig(t *testing.T) {
	gwClient := gateway.New(config.GatewayConfig{Address: "http://gateway.invalid"})
	for _, tc := range []struct {
		name    string
		steps   []config.StepConfig
		params  map[string]any
		tokens  bool
		proto   string
		force   bool
		wantErr string
	}{
		{name: "decode_only", steps: []config.StepConfig{{Type: steps.DecodeStepName}},
			wantErr: kv.Mooncake + " requires pipeline steps prefill, decode in order"},
		{name: "different_decode_connector",
			params:  map[string]any{steps.ParamKVConnector: kv.NIXL},
			wantErr: kv.Mooncake + " requires the same connector on prefill and decode"},
		{name: "conditional_decode",
			steps: []config.StepConfig{
				{Type: steps.ConditionalDecodeStepName},
				{Type: steps.PrefillStepName},
				{Type: steps.DecodeStepName},
			},
			wantErr: kv.Mooncake + " requires pipeline steps prefill, decode in order"},
		{name: "step_level_force_stream", params: map[string]any{steps.ParamForceStream: true},
			wantErr: kv.Mooncake + " does not support force_stream or forward_prompt_token_ids"},
		{name: "pipeline_level_force_stream", force: true,
			wantErr: kv.Mooncake + " does not support force_stream"},
		{name: "forward_token_ids", params: map[string]any{steps.ParamForwardPromptTokenIDs: true},
			wantErr: kv.Mooncake + " does not support force_stream or forward_prompt_token_ids"},
		{name: "tokens_in", tokens: true,
			wantErr: kv.Mooncake + " requires HTTP workers and worker_format=passthrough"},
		{name: "grpc_workers", proto: config.WorkerProtocolGRPC,
			wantErr: kv.Mooncake + " requires HTTP workers and worker_format=passthrough"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := mooncakePipelineConfig()
			if tc.steps != nil {
				cfg.Steps = tc.steps
			}
			if tc.params != nil {
				cfg.Steps[1].Params = tc.params
			}
			if tc.tokens {
				cfg.WorkerFormat = config.WorkerFormatTokens
			}
			if tc.proto != "" {
				cfg.WorkerProtocol = tc.proto
			}
			cfg.ForceStream = tc.force
			p, err := Build(&config.Config{Pipeline: cfg}, gwClient)
			require.Nil(t, p)
			require.EqualError(t, err, tc.wantErr)
		})
	}
}
