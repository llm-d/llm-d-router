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
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/ec"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps/asyncbroker"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps/eppsplit"
)

func TestValidatePipeline(t *testing.T) {
	render := config.StepConfig{Type: steps.RenderStepName}
	decode := config.StepConfig{Type: steps.DecodeStepName}
	broker := config.StepConfig{Type: asyncbroker.StepName}
	split := config.StepConfig{Type: eppsplit.StepName}
	forward := map[string]any{steps.ParamForwardPromptTokenIDs: true}
	forwardDecode := config.StepConfig{Type: steps.DecodeStepName, Params: forward}
	forwardCondDecode := config.StepConfig{Type: steps.ConditionalDecodeStepName, Params: forward}
	forwardPrefill := config.StepConfig{Type: steps.PrefillStepName, Params: forward}
	tokensPrefill := config.StepConfig{Type: steps.PrefillStepName, Params: map[string]any{config.ParamWorkerFormat: config.WorkerFormatTokens}}
	legacyTokensEncode := config.StepConfig{Type: steps.EncodeStepName, Params: map[string]any{config.ParamUseOpenAIFormat: false}}
	legacyFalse := false
	legacyTrue := true

	tests := []struct {
		name    string
		cfg     config.PipelineConfig
		wantErr bool
	}{
		{
			name:    "passthrough format needs no render",
			cfg:     config.PipelineConfig{WorkerFormat: config.WorkerFormatPassthrough, Steps: []config.StepConfig{decode}},
			wantErr: false,
		},
		{
			name:    "unset worker_format defaults to passthrough",
			cfg:     config.PipelineConfig{Steps: []config.StepConfig{decode}},
			wantErr: false,
		},
		{
			name:    "tokens-in with render",
			cfg:     config.PipelineConfig{WorkerFormat: config.WorkerFormatTokens, Steps: []config.StepConfig{render, decode}},
			wantErr: false,
		},
		{
			name:    "tokens-in without render is rejected",
			cfg:     config.PipelineConfig{WorkerFormat: config.WorkerFormatTokens, Steps: []config.StepConfig{decode}},
			wantErr: true,
		},
		{
			name:    "invalid worker_format is rejected",
			cfg:     config.PipelineConfig{WorkerFormat: "openai", Steps: []config.StepConfig{decode}},
			wantErr: true,
		},
		{
			name:    "deprecated use_openai_format false without render is rejected",
			cfg:     config.PipelineConfig{UseOpenAIFormat: &legacyFalse, Steps: []config.StepConfig{decode}}, //nolint:staticcheck // SA1019: exercising backward-compat path on purpose.
			wantErr: true,
		},
		{
			name:    "deprecated use_openai_format false with render is accepted",
			cfg:     config.PipelineConfig{UseOpenAIFormat: &legacyFalse, Steps: []config.StepConfig{render, decode}}, //nolint:staticcheck // SA1019: exercising backward-compat path on purpose.
			wantErr: false,
		},
		{
			name:    "both worker_format and deprecated use_openai_format is rejected",
			cfg:     config.PipelineConfig{WorkerFormat: config.WorkerFormatPassthrough, UseOpenAIFormat: &legacyTrue, Steps: []config.StepConfig{decode}}, //nolint:staticcheck // SA1019: exercising backward-compat path on purpose.
			wantErr: true,
		},
		{
			name:    "step_level_tokens_without_render_is_rejected",
			cfg:     config.PipelineConfig{WorkerFormat: config.WorkerFormatPassthrough, Steps: []config.StepConfig{tokensPrefill, decode}},
			wantErr: true,
		},
		{
			name:    "step_level_legacy_false_without_render_is_rejected",
			cfg:     config.PipelineConfig{WorkerFormat: config.WorkerFormatPassthrough, Steps: []config.StepConfig{legacyTokensEncode, decode}},
			wantErr: true,
		},
		{
			name:    "step_level_tokens_with_render_is_accepted",
			cfg:     config.PipelineConfig{WorkerFormat: config.WorkerFormatPassthrough, Steps: []config.StepConfig{render, tokensPrefill, decode}},
			wantErr: false,
		},
		{
			name:    "forward_prompt_token_ids with render",
			cfg:     config.PipelineConfig{WorkerFormat: config.WorkerFormatPassthrough, Steps: []config.StepConfig{render, forwardCondDecode, forwardPrefill, forwardDecode}},
			wantErr: false,
		},
		{
			name:    "forward_prompt_token_ids on decode without render is rejected",
			cfg:     config.PipelineConfig{WorkerFormat: config.WorkerFormatPassthrough, Steps: []config.StepConfig{forwardDecode}},
			wantErr: true,
		},
		{
			name:    "forward_prompt_token_ids on conditional-decode without render is rejected",
			cfg:     config.PipelineConfig{WorkerFormat: config.WorkerFormatPassthrough, Steps: []config.StepConfig{forwardCondDecode, decode}},
			wantErr: true,
		},
		{
			name:    "forward_prompt_token_ids_on_prefill_without_render_is_rejected",
			cfg:     config.PipelineConfig{WorkerFormat: config.WorkerFormatPassthrough, Steps: []config.StepConfig{forwardPrefill, decode}},
			wantErr: true,
		},
		{
			name: "forward_prompt_token_ids false without render",
			cfg: config.PipelineConfig{WorkerFormat: config.WorkerFormatPassthrough, Steps: []config.StepConfig{
				{Type: steps.DecodeStepName, Params: map[string]any{steps.ParamForwardPromptTokenIDs: false}},
			}},
			wantErr: false,
		},
		{
			name:    "grpc worker protocol still requires render when worker_format is tokens",
			cfg:     config.PipelineConfig{WorkerProtocol: config.WorkerProtocolGRPC, WorkerFormat: config.WorkerFormatTokens, Steps: []config.StepConfig{decode}},
			wantErr: true,
		},
		{
			name:    "grpc worker protocol with worker_format tokens and render is accepted",
			cfg:     config.PipelineConfig{WorkerProtocol: config.WorkerProtocolGRPC, WorkerFormat: config.WorkerFormatTokens, Steps: []config.StepConfig{render, decode}},
			wantErr: false,
		},
		{
			name:    "invalid worker_protocol is rejected",
			cfg:     config.PipelineConfig{WorkerProtocol: "ws", WorkerFormat: config.WorkerFormatPassthrough, Steps: []config.StepConfig{decode}},
			wantErr: true,
		},
		{
			name:    "max_step_reruns is accepted",
			cfg:     config.PipelineConfig{WorkerFormat: config.WorkerFormatPassthrough, MaxStepReruns: 2, Steps: []config.StepConfig{decode}},
			wantErr: false,
		},
		{
			name:    "negative max_step_reruns is rejected",
			cfg:     config.PipelineConfig{WorkerFormat: config.WorkerFormatPassthrough, MaxStepReruns: -1, Steps: []config.StepConfig{decode}},
			wantErr: true,
		},
		{
			name:    "negative_decode_header_timeout_is_rejected",
			cfg:     config.PipelineConfig{WorkerFormat: config.WorkerFormatPassthrough, DecodeHeaderTimeout: -time.Second, Steps: []config.StepConfig{decode}},
			wantErr: true,
		},
		{
			name:    "async-broker first is accepted",
			cfg:     config.PipelineConfig{WorkerFormat: config.WorkerFormatPassthrough, Steps: []config.StepConfig{broker, decode}},
			wantErr: false,
		},
		{
			name:    "async-broker after another step is rejected",
			cfg:     config.PipelineConfig{WorkerFormat: config.WorkerFormatPassthrough, Steps: []config.StepConfig{decode, broker}},
			wantErr: true,
		},
		{
			name:    "epp_split_after_async_broker_is_accepted",
			cfg:     config.PipelineConfig{WorkerFormat: config.WorkerFormatPassthrough, Steps: []config.StepConfig{broker, split, decode}},
			wantErr: false,
		},
		{
			name:    "epp_split_after_render_is_rejected",
			cfg:     config.PipelineConfig{WorkerFormat: config.WorkerFormatPassthrough, Steps: []config.StepConfig{render, split, decode}},
			wantErr: true,
		},
		{
			name:    "epp_split_after_async_broker_and_render_is_rejected",
			cfg:     config.PipelineConfig{WorkerFormat: config.WorkerFormatPassthrough, Steps: []config.StepConfig{broker, render, split, decode}},
			wantErr: true,
		},
		{
			name:    "kv_none_without_prefill_is_accepted",
			cfg:     config.PipelineConfig{KVConnector: kv.None, Steps: []config.StepConfig{render, decode}},
			wantErr: false,
		},
		{
			name:    "kv_none_pipeline_default_with_prefill_is_rejected",
			cfg:     config.PipelineConfig{KVConnector: kv.None, Steps: []config.StepConfig{render, {Type: steps.PrefillStepName}, decode}},
			wantErr: true,
		},
		{
			name:    "kv_none_on_prefill_step_is_rejected",
			cfg:     config.PipelineConfig{Steps: []config.StepConfig{{Type: steps.PrefillStepName, Params: map[string]any{steps.ParamKVConnector: kv.None}}, decode}},
			wantErr: true,
		},
		{
			name:    "kv_none_on_decode_after_prefill_override_is_rejected",
			cfg:     config.PipelineConfig{KVConnector: kv.None, Steps: []config.StepConfig{{Type: steps.PrefillStepName, Params: map[string]any{steps.ParamKVConnector: kv.SharedStorage}}, decode}},
			wantErr: true,
		},
		{
			name:    "kv_none_override_on_decode_with_prefill_is_rejected",
			cfg:     config.PipelineConfig{KVConnector: kv.SharedStorage, Steps: []config.StepConfig{{Type: steps.PrefillStepName}, {Type: steps.DecodeStepName, Params: map[string]any{steps.ParamKVConnector: kv.None}}}},
			wantErr: true,
		},
		{
			name: "kv_none_overridden_on_prefill_and_decode_is_accepted",
			cfg: config.PipelineConfig{KVConnector: kv.None, Steps: []config.StepConfig{
				{Type: steps.PrefillStepName, Params: map[string]any{steps.ParamKVConnector: kv.SharedStorage}},
				{Type: steps.DecodeStepName, Params: map[string]any{steps.ParamKVConnector: kv.SharedStorage}},
			}},
			wantErr: false,
		},
		{
			name:    "pipeline_worker_format_tokens_with_prefill_before_render_is_rejected",
			cfg:     config.PipelineConfig{WorkerFormat: config.WorkerFormatTokens, Steps: []config.StepConfig{{Type: steps.PrefillStepName}, render, decode}},
			wantErr: true,
		},
		{
			name:    "step_worker_format_tokens_before_render_is_rejected",
			cfg:     config.PipelineConfig{Steps: []config.StepConfig{tokensPrefill, render, decode}},
			wantErr: true,
		},
		{
			name:    "deprecated_step_use_openai_format_false_before_render_is_rejected",
			cfg:     config.PipelineConfig{Steps: []config.StepConfig{legacyTokensEncode, render, decode}},
			wantErr: true,
		},
		{
			name:    "forward_prompt_token_ids_on_conditional_decode_before_render_is_rejected",
			cfg:     config.PipelineConfig{Steps: []config.StepConfig{forwardCondDecode, render, decode}},
			wantErr: true,
		},
		{
			name:    "forward_prompt_token_ids_on_prefill_before_render_is_rejected",
			cfg:     config.PipelineConfig{Steps: []config.StepConfig{forwardPrefill, render, decode}},
			wantErr: true,
		},
		{
			name: "passthrough_prefill_override_before_render_with_tokens_pipeline_default_is_accepted",
			cfg: config.PipelineConfig{WorkerFormat: config.WorkerFormatTokens, Steps: []config.StepConfig{
				{Type: steps.PrefillStepName, Params: map[string]any{config.ParamWorkerFormat: config.WorkerFormatPassthrough}},
				render,
				decode,
			}},
			wantErr: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := validatePipeline(tt.cfg)
			if (err != nil) != tt.wantErr {
				t.Fatalf("validatePipeline() error = %v, wantErr %v", err, tt.wantErr)
			}
		})
	}
}

func TestMergePipelineDefaultsDoesNotInjectResponseHeadersIntoSteps(t *testing.T) {
	params := mergePipelineDefaults(steps.DecodeStepName, nil, config.PipelineConfig{
		ForwardResponseHeaders: []string{"x-llm-d-disagg-revision"},
	})
	if _, found := params["forward_response_headers"]; found {
		t.Fatalf("pipeline response headers leaked into step parameters: %v", params)
	}
}

func TestBuildDoesNotInjectWorkerFormatIntoDecodeOrConditionalDecode(t *testing.T) {
	cfg := &config.Config{Pipeline: config.PipelineConfig{
		WorkerFormat: config.WorkerFormatPassthrough,
		Steps: []config.StepConfig{
			{Type: steps.ConditionalDecodeStepName},
			{Type: steps.DecodeStepName},
		},
	}}
	if _, err := Build(cfg, gateway.New(config.GatewayConfig{})); err != nil {
		t.Fatalf("Build() unexpected error: %v", err)
	}
}

// TestBuildPreservesDeprecatedStepFormatOverride verifies that Build does not
// inject worker_format into a step that overrides the format with the legacy
// use_openai_format key, which would otherwise fail as a conflict.
func TestBuildPreservesDeprecatedStepFormatOverride(t *testing.T) {
	cfg := loadYAML(t, "pipeline:\n"+
		"  worker_format: passthrough\n"+
		"  steps:\n"+
		"    - type: render\n"+
		"      params:\n"+
		"        address: http://127.0.0.1:8000\n"+
		"    - type: encode\n"+
		"      params:\n"+
		"        use_openai_format: false\n"+
		"    - type: prefill\n"+
		"      params:\n"+
		"        use_openai_format: false\n"+
		"    - type: decode\n")
	if _, err := Build(cfg, gateway.New(config.GatewayConfig{})); err != nil {
		t.Fatalf("Build() unexpected error: %v", err)
	}
}

// TestBuildRejectsWorkerFormatOverrideInCoordinatorYAML covers a
// coordinator.yaml that sets worker_format or the deprecated use_openai_format
// under decode or conditional-decode params. Build must fail config loading
// rather than build a pipeline that ignores the setting.
func TestBuildRejectsWorkerFormatOverrideInCoordinatorYAML(t *testing.T) {
	cases := []struct {
		name  string
		param string
	}{
		{name: "worker_format", param: "worker_format: tokens"},
		{name: "deprecated_use_openai_format", param: "use_openai_format: false"},
	}
	for _, stepType := range []string{steps.DecodeStepName, steps.ConditionalDecodeStepName} {
		for _, tc := range cases {
			t.Run(stepType+"_"+tc.name, func(t *testing.T) {
				body := "pipeline:\n" +
					"  worker_format: passthrough\n" +
					"  steps:\n" +
					"    - type: " + stepType + "\n" +
					"      params:\n" +
					"        " + tc.param + "\n"
				path := filepath.Join(t.TempDir(), "coordinator.yaml")
				if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
					t.Fatalf("writing fixture: %v", err)
				}

				cfg, err := config.Load(path)
				if err != nil {
					t.Fatalf("Load() error = %v", err)
				}
				if _, err := Build(cfg, gateway.New(config.GatewayConfig{})); err == nil {
					t.Fatalf("Build() expected an error for %q overriding %s", stepType, tc.name)
				}
			})
		}
	}
}

func TestBuildRejectsInvalidForwardResponseHeaders(t *testing.T) {
	cfg := &config.Config{Pipeline: config.PipelineConfig{
		WorkerFormat:           config.WorkerFormatPassthrough,
		ForwardResponseHeaders: []string{"content-type"},
	}}
	if _, err := Build(cfg, nil); err == nil {
		t.Fatal("Build() expected an error for a non-forwardable response header")
	}
}

// loadYAML writes body to a coordinator.yaml in a temp dir and loads it.
func loadYAML(t *testing.T, body string) *config.Config {
	t.Helper()
	path := filepath.Join(t.TempDir(), "coordinator.yaml")
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatalf("writing fixture: %v", err)
	}
	cfg, err := config.Load(path)
	if err != nil {
		t.Fatalf("Load() error = %v", err)
	}
	return cfg
}

// TestBuildForceStreamFromPipelineConfig loads the pipeline-level force-stream
// settings and builds a pipeline whose steps share them; a size that fails
// validation fails Build, with force_stream on or off.
func TestBuildForceStreamFromPipelineConfig(t *testing.T) {
	const pipelineYAML = "pipeline:\n" +
		"  force_stream: %t\n" +
		"  force_stream_buffer_size: %s\n" +
		"  steps:\n" +
		"    - type: " + steps.ConditionalDecodeStepName + "\n" +
		"    - type: " + steps.DecodeStepName + "\n"

	cfg := loadYAML(t, fmt.Sprintf(pipelineYAML, true, "512MiB"))
	if !cfg.Pipeline.ForceStream || cfg.Pipeline.ForceStreamBufferSize != "512MiB" {
		t.Fatalf("pipeline force-stream settings not loaded: %+v", cfg.Pipeline)
	}
	if _, err := Build(cfg, gateway.New(config.GatewayConfig{})); err != nil {
		t.Fatalf("Build() unexpected error: %v", err)
	}

	for _, forceStream := range []bool{true, false} {
		cfg = loadYAML(t, fmt.Sprintf(pipelineYAML, forceStream, "1KiB"))
		if _, err := Build(cfg, gateway.New(config.GatewayConfig{})); err == nil {
			t.Fatalf("Build() expected an error for a buffer below the reply-envelope overhead (force_stream: %t)", forceStream)
		}
	}
}

// TestBuildForceStreamsRequest runs one non-streaming request through the
// pipeline Build returns with pipeline.force_stream set: the step that serves it
// sends the request upstream as a stream, and the client gets one JSON reply.
func TestBuildForceStreamsRequest(t *testing.T) {
	for _, stepTypes := range [][]string{
		{steps.DecodeStepName},
		{steps.ConditionalDecodeStepName, steps.DecodeStepName},
	} {
		t.Run(strings.Join(stepTypes, ","), func(t *testing.T) {
			var (
				mu      sync.Mutex
				streams []any
			)
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var body map[string]any
				_ = json.NewDecoder(r.Body).Decode(&body)
				mu.Lock()
				streams = append(streams, body["stream"])
				mu.Unlock()
				w.Header().Set("Content-Type", "text/event-stream")
				fmt.Fprint(w, `data: {"id":"c","choices":[{"index":0,"delta":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`+"\n\n"+
					"data: [DONE]\n\n")
			}))
			defer server.Close()

			body := "pipeline:\n  force_stream: true\n  steps:\n    - type: " + strings.Join(stepTypes, "\n    - type: ") + "\n"
			p, err := Build(loadYAML(t, body), gateway.New(config.GatewayConfig{Address: server.URL}))
			if err != nil {
				t.Fatalf("Build() error = %v", err)
			}

			recorder := httptest.NewRecorder()
			reqCtx := &pipeline.RequestContext{
				RequestID:        "req-built",
				OriginalPath:     reqcommon.PathChatCompletions,
				Model:            "llama-3",
				KVTransferParams: map[string]any{},
				Body: map[string]any{
					"model": "llama-3", "stream": false, "max_tokens": 16,
					"messages": []any{map[string]any{"role": "user", "content": "hi"}},
				},
				ResponseWriter: recorder,
			}
			if err := p.Execute(context.Background(), reqCtx); err != nil {
				t.Fatalf("Execute() error = %v", err)
			}

			mu.Lock()
			defer mu.Unlock()
			if len(streams) != 1 || streams[0] != true {
				t.Fatalf("upstream stream fields = %v, want one request with stream: true", streams)
			}
			if got := recorder.Header().Get("Content-Type"); got != reqcommon.ContentTypeJSON {
				t.Fatalf("Content-Type = %q, want %q", got, reqcommon.ContentTypeJSON)
			}
			if !strings.Contains(recorder.Body.String(), `"content":"ok"`) {
				t.Fatalf("reply %q does not carry the reassembled content", recorder.Body.String())
			}
		})
	}
}

// TestBuildRejectsStepLevelForceStream covers a coordinator.yaml that sets
// force_stream under a step's params. Build must fail rather than build a
// pipeline that does not force-stream.
func TestBuildRejectsStepLevelForceStream(t *testing.T) {
	for _, stepType := range []string{steps.DecodeStepName, steps.ConditionalDecodeStepName} {
		t.Run(stepType, func(t *testing.T) {
			cfg := loadYAML(t, "pipeline:\n"+
				"  steps:\n"+
				"    - type: "+stepType+"\n"+
				"      params:\n"+
				"        force_stream: true\n")
			if _, err := Build(cfg, gateway.New(config.GatewayConfig{})); err == nil {
				t.Fatalf("Build() expected an error for %q setting force_stream", stepType)
			}
		})
	}
}

// TestBuildRejectsUnknownStepParam covers a misspelled allowed_domains. Ignored,
// it would let the step download from every domain.
func TestBuildRejectsUnknownStepParam(t *testing.T) {
	cfg := loadYAML(t, "pipeline:\n"+
		"  steps:\n"+
		"    - type: replace-media-urls\n"+
		"      params:\n"+
		"        allowed_domain: [example.com]\n")
	_, err := Build(cfg, gateway.New(config.GatewayConfig{}))
	if want := "replace-media-urls: unknown params: allowed_domain"; err == nil || err.Error() != want {
		t.Fatalf("Build() error = %v, want %q", err, want)
	}
}

// TestBuildRejectsPipelineSettingOnStepThatDoesNotReadIt covers keys that other
// steps accept as an override of the pipeline settings.
func TestBuildRejectsPipelineSettingOnStepThatDoesNotReadIt(t *testing.T) {
	for _, tt := range []struct{ name, step, key string }{
		{"render_format", steps.RenderStepName, "worker_format"},
		{"render_kv_connector", steps.RenderStepName, "kv_connector"},
		{"replace_media_urls_format", steps.ReplaceMediaURLsStepName, "worker_format"},
		{"omni_stage_format", steps.OmniStageStepName, "worker_format"},
		{"encode_kv_connector", steps.EncodeStepName, "kv_connector"},
		{"conditional_decode_kv_connector", steps.ConditionalDecodeStepName, "kv_connector"},
		{"conditional_decode_ec_connector", steps.ConditionalDecodeStepName, "ec_connector"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			cfg := &config.Config{Pipeline: config.PipelineConfig{
				Steps: []config.StepConfig{{Type: tt.step, Params: map[string]any{tt.key: "tokens"}}},
			}}
			_, err := Build(cfg, gateway.New(config.GatewayConfig{}))
			if want := tt.step + ": unknown params: " + tt.key; err == nil || err.Error() != want {
				t.Fatalf("Build() error = %v, want %q", err, want)
			}
		})
	}
}

// TestBuildAcceptsPipelineSettingsWithEveryStep covers the steps that do not read
// the pipeline settings: Build leaves them out of their params.
func TestBuildAcceptsPipelineSettingsWithEveryStep(t *testing.T) {
	cfg := loadYAML(t, "pipeline:\n"+
		"  kv_connector: kv-sglang\n"+
		"  kv_connector_params:\n"+
		"    bootstrap_port: 9000\n"+
		"  ec_connector: ec-nixl\n"+
		"  worker_format: tokens\n"+
		"  steps:\n"+
		"    - type: async-broker\n"+
		"      params:\n"+
		"        redis_url: redis://"+miniredis.RunT(t).Addr()+"\n"+
		"    - type: epp-split\n"+
		"    - type: replace-media-urls\n"+
		"    - type: render\n"+
		"    - type: conditional-decode\n"+
		"    - type: encode\n"+
		"    - type: prefill\n"+
		"    - type: decode\n"+
		"    - type: omni-stage\n"+
		"      params:\n"+
		"        stage_id: 0\n"+
		"        profile: thinker\n")
	if _, err := Build(cfg, gateway.New(config.GatewayConfig{})); err != nil {
		t.Fatalf("Build() unexpected error: %v", err)
	}
}

func TestBuildValidatesWorkerProtocolAndRenderRequirement(t *testing.T) {
	noRender := &config.Config{Pipeline: config.PipelineConfig{
		WorkerProtocol: config.WorkerProtocolGRPC,
		WorkerFormat:   config.WorkerFormatTokens,
		Steps:          []config.StepConfig{{Type: steps.DecodeStepName}},
	}}
	if _, err := Build(noRender, gateway.New(config.GatewayConfig{})); err == nil {
		t.Fatal("Build() expected an error when worker_protocol=grpc, worker_format=tokens, and render step is absent")
	}

	withRender := &config.Config{Pipeline: config.PipelineConfig{
		WorkerProtocol: config.WorkerProtocolGRPC,
		WorkerFormat:   config.WorkerFormatTokens,
		Steps: []config.StepConfig{
			{Type: steps.RenderStepName, Params: map[string]any{"address": "http://127.0.0.1:8000"}},
			{Type: steps.DecodeStepName},
		},
	}}
	if _, err := Build(withRender, gateway.New(config.GatewayConfig{})); err != nil {
		t.Fatalf("Build() unexpected error with render step: %v", err)
	}
}

// rerunOnceStep asks for a re-run on its first attempt, then succeeds.
type rerunOnceStep struct{ attempts int }

func (*rerunOnceStep) Name() string { return "rerun-once" }

func (s *rerunOnceStep) Execute(context.Context, *pipeline.RequestContext) error {
	s.attempts++
	if s.attempts > 1 {
		return nil
	}
	return &pipeline.StepRerunError{Step: s.Name(), Cause: errors.New("unavailable")}
}

func TestBuildAppliesMaxStepReruns(t *testing.T) {
	const stepType = "test-rerun-once"
	pipeline.Register(stepType, func(*gateway.Client, map[string]any) (pipeline.Step, error) {
		return &rerunOnceStep{}, nil
	})

	tests := []struct {
		name      string
		maxReruns int
		wantErr   bool
	}{
		{name: "re-runs are off by default", maxReruns: 0, wantErr: true},
		{name: "max_step_reruns reaches the pipeline", maxReruns: 1, wantErr: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := &config.Config{Pipeline: config.PipelineConfig{
				WorkerFormat:  config.WorkerFormatPassthrough,
				MaxStepReruns: tt.maxReruns,
				Steps:         []config.StepConfig{{Type: stepType}},
			}}
			p, err := Build(cfg, nil)
			if err != nil {
				t.Fatalf("Build() unexpected error: %v", err)
			}
			err = p.Execute(context.Background(), &pipeline.RequestContext{})
			if (err != nil) != tt.wantErr {
				t.Fatalf("Execute() error = %v, wantErr %v", err, tt.wantErr)
			}
		})
	}
}

// TestBuild_KVConnectorParams checks pipeline.kv_connector_params from YAML to the
// prefill wire; kv's TestBuild_KVConnectorParams owns the decode matrix.
func TestBuild_KVConnectorParams(t *testing.T) {
	const prefillDecode = `
  steps:
    - type: prefill
    - type: decode
`
	sglang := func(block string) string {
		return "pipeline:\n  kv_connector: kv-sglang\n  kv_connector_params:" + block + "\n" + prefillDecode
	}
	tests := []struct {
		name     string
		yaml     string
		envPort  string
		wantPort int // 0: no bootstrap_port on the prefill request
		wantErr  string
	}{
		{name: "pipeline_bootstrap_port", yaml: sglang("\n    bootstrap_port: 9100"), wantPort: 9100},
		{name: "env_overrides_yaml_port", yaml: sglang("\n    bootstrap_port: 9100"), envPort: "9200", wantPort: 9200},
		{name: "env_port_without_params", yaml: "pipeline:\n  kv_connector: kv-sglang\n" + prefillDecode, envPort: "9200", wantPort: 9200},
		{
			name: "env_port_does_not_apply_to_step_override",
			yaml: "pipeline:\n  kv_connector: kv-nixl\n  steps:\n" +
				"    - type: prefill\n      params: {kv_connector: kv-sglang}\n    - type: decode\n      params: {kv_connector: kv-sglang}\n",
			envPort: "9200", wantPort: 8998,
		},
		{name: "env_port_out_of_range", yaml: sglang("\n    bootstrap_port: 9100"), envPort: "65536", wantErr: "pipeline: kv_connector_params.bootstrap_port must be 1-65535"},
		{name: "default_without_params", yaml: "pipeline:\n  kv_connector: kv-sglang\n" + prefillDecode, wantPort: 8998},
		{name: "null_params_same_as_absent", yaml: sglang(""), wantPort: 8998},
		{name: "empty_params_same_as_absent", yaml: sglang(" {}"), wantPort: 8998},
		{
			name: "step_with_different_connector_gets_no_params",
			yaml: "pipeline:\n  kv_connector: kv-sglang\n  kv_connector_params: {bootstrap_port: 9100}\n  steps:\n" +
				"    - type: prefill\n      params: {kv_connector: kv-nixl}\n    - type: decode\n      params: {kv_connector: kv-nixl}\n",
		},
		{name: "quoted_numeric_port", yaml: sglang("\n    bootstrap_port: \"9100\""), wantPort: 9100},
		{
			name:    "params_with_kv_nixl_rejected",
			yaml:    "pipeline:\n  kv_connector: kv-nixl\n  kv_connector_params:\n    bootstrap_port: 9100\n" + prefillDecode,
			wantErr: "kv-nixl takes no parameters, got [bootstrap_port]",
		},
		{
			// Pipeline params are validated even when no step builds the connector.
			name:    "bad_params_rejected_without_kv_steps",
			yaml:    "pipeline:\n  kv_connector: kv-sglang\n  kv_connector_params:\n    bootstrap_port: 0\n  steps:\n    - type: decode\n      params:\n        kv_connector: kv-nixl\n",
			wantErr: "pipeline: kv_connector_params.bootstrap_port must be 1-65535",
		},
		{
			name:    "step_kv_connector_params_rejected",
			yaml:    "pipeline:\n  kv_connector: kv-sglang\n  steps:\n    - type: prefill\n      params:\n        kv_connector_params: {bootstrap_port: 9200}\n    - type: decode\n",
			wantErr: "prefill: kv_connector_params is not a step parameter; set pipeline.kv_connector_params",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("SGLANG_BOOTSTRAP_PORT", "")
			t.Setenv("COORDINATOR_PIPELINE_KV_CONNECTOR_PARAMS_BOOTSTRAP_PORT", tt.envPort)

			var mu sync.Mutex
			var prefillKV map[string]any
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var body map[string]any
				_ = json.NewDecoder(r.Body).Decode(&body)
				if r.Header.Get(reqcommon.EPPProfileHeaderKey) == gateway.PhasePrefill {
					mu.Lock()
					prefillKV, _ = body[reqcommon.FieldKVTransferParams].(map[string]any)
					mu.Unlock()
				}
				_, _ = w.Write([]byte(`{"choices":[]}`))
			}))
			defer srv.Close()

			p, err := Build(loadYAML(t, tt.yaml), gateway.New(config.GatewayConfig{Address: srv.URL}))
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("Build() error = %v, want it to contain %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("Build(): %v", err)
			}
			reqCtx := &pipeline.RequestContext{
				OriginalPath:     reqcommon.PathChatCompletions,
				Body:             map[string]any{"model": "m", "messages": []any{map[string]any{"role": "user", "content": "hi"}}},
				KVTransferParams: map[string]any{},
				ResponseWriter:   httptest.NewRecorder(),
			}
			if err := p.Execute(t.Context(), reqCtx); err != nil {
				t.Fatalf("Execute: %v", err)
			}

			mu.Lock()
			defer mu.Unlock()
			if prefillKV == nil {
				t.Fatal("prefill request carried no kv_transfer_params")
			}
			got, present := prefillKV["bootstrap_port"]
			switch {
			case tt.wantPort == 0 && present:
				t.Errorf("bootstrap_port = %v, want it absent", got)
			case tt.wantPort != 0 && got != float64(tt.wantPort):
				t.Errorf("bootstrap_port = %v, want %d", got, tt.wantPort)
			}
		})
	}
}

// Missing redis_url makes broker construction fail without contacting Redis.
// An invalid pipeline must fail before the broker constructor runs.
func TestBuildValidatesPipelineBeforeAsyncBroker(t *testing.T) {
	prefill := config.StepConfig{Type: steps.PrefillStepName, Params: map[string]any{steps.ParamKVConnector: kv.NIXL}}
	decode := config.StepConfig{Type: steps.DecodeStepName}
	for _, tc := range []struct {
		name    string
		steps   []config.StepConfig
		headers []string
		wantErr string
	}{
		{name: "incompatible handoff", steps: []config.StepConfig{prefill, decode}, wantErr: "cannot use the transfer params"},
		{name: "unknown step", steps: []config.StepConfig{{Type: "unknown"}}, wantErr: "unknown step type"},
		{name: "invalid header", steps: []config.StepConfig{decode}, headers: []string{""}, wantErr: "forward_response_headers"},
		{name: "valid pipeline checks broker", steps: []config.StepConfig{decode}, wantErr: "redis_url is required"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := &config.Config{Pipeline: config.PipelineConfig{
				Steps:                  append([]config.StepConfig{{Type: asyncbroker.StepName}}, tc.steps...),
				ForwardResponseHeaders: tc.headers,
			}}
			_, err := Build(cfg, gateway.New(config.GatewayConfig{}))
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("Build() error = %v, want it to contain %q", err, tc.wantErr)
			}
		})
	}
}

func TestBuildKeepsAsyncBrokerFirst(t *testing.T) {
	redis := miniredis.RunT(t)
	cfg := &config.Config{Pipeline: config.PipelineConfig{Steps: []config.StepConfig{
		{Type: asyncbroker.StepName, Params: map[string]any{"redis_url": "redis://" + redis.Addr(), "wakeup_mode": "poll"}},
		{Type: steps.PrefillStepName},
		{Type: steps.DecodeStepName},
	}}}
	p, err := Build(cfg, gateway.New(config.GatewayConfig{}))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = p.Close() })
	want := []string{asyncbroker.StepName, steps.PrefillStepName, steps.DecodeStepName}
	if len(p.Steps()) != len(want) {
		t.Fatalf("got %d steps, want %d", len(p.Steps()), len(want))
	}
	for i, step := range p.Steps() {
		if step == nil || step.Name() != want[i] {
			t.Errorf("step %d = %T, want %s", i, step, want[i])
		}
	}
}

func TestBuildChecksConnectorHandoffs(t *testing.T) {
	const enc, pre, dec = steps.EncodeStepName, steps.PrefillStepName, steps.DecodeStepName
	step := func(stepType, param, value string) config.StepConfig {
		return config.StepConfig{Type: stepType, Params: map[string]any{param: value}}
	}
	kvs := func(stepType, name string) config.StepConfig { return step(stepType, steps.ParamKVConnector, name) }
	ecs := func(stepType, name string) config.StepConfig { return step(stepType, steps.ParamECConnector, name) }
	pipe := func(kvName, ecName string, s ...config.StepConfig) config.PipelineConfig {
		return config.PipelineConfig{KVConnector: kvName, ECConnector: ecName, Steps: s}
	}
	grpc := func(p config.PipelineConfig) config.PipelineConfig {
		p.WorkerProtocol = config.WorkerProtocolGRPC
		return p
	}
	kvErr := func(from, to string) []string {
		return []string{`"decode" step with kv_connector=` + to, `"prefill" step with kv_connector=` + from}
	}
	ecErr := func(consumer string) []string {
		return []string{`"` + consumer + `" step with ec_connector=` + ec.SharedStorage, `"encode" step with ec_connector=` + ec.NIXL}
	}
	encode, prefill, decode := config.StepConfig{Type: enc}, config.StepConfig{Type: pre}, config.StepConfig{Type: dec}
	media := config.StepConfig{Type: steps.ReplaceMediaURLsStepName}
	render := config.StepConfig{Type: steps.RenderStepName}

	tests := []struct {
		name     string
		pipeline config.PipelineConfig
		wantErr  []string // empty: Build must succeed
	}{
		{name: "kv_decode_override_differs_from_pipeline", pipeline: pipe(kv.NIXL, "", prefill, kvs(dec, kv.SharedStorage)), wantErr: kvErr(kv.NIXL, kv.SharedStorage)},
		{name: "kv_prefill_override_with_default_decode", pipeline: pipe("", "", kvs(pre, kv.NIXL), decode), wantErr: kvErr(kv.NIXL, kv.SharedStorage)},
		{name: "kv_empty_decode_override_selects_shared_storage", pipeline: pipe(kv.NIXL, "", prefill, kvs(dec, "")), wantErr: kvErr(kv.NIXL, kv.SharedStorage)},
		{name: "kv_nixl_to_offloading", pipeline: pipe("", "", kvs(pre, kv.NIXL), kvs(dec, kv.Offloading)), wantErr: kvErr(kv.NIXL, kv.Offloading)},
		{name: "kv_offloading_to_nixl", pipeline: pipe("", "", kvs(pre, kv.Offloading), kvs(dec, kv.NIXL)), wantErr: kvErr(kv.Offloading, kv.NIXL)},
		{name: "kv_offloading_to_shared_storage", pipeline: pipe("", "", kvs(pre, kv.Offloading), kvs(dec, kv.SharedStorage)), wantErr: kvErr(kv.Offloading, kv.SharedStorage)},
		{name: "kv_offloading_to_sglang", pipeline: pipe("", "", kvs(pre, kv.Offloading), kvs(dec, kv.SGLang)), wantErr: kvErr(kv.Offloading, kv.SGLang)},
		{name: "kv_grpc_sglang_to_shared_storage", pipeline: grpc(pipe("", "", kvs(pre, kv.SGLang), kvs(dec, kv.SharedStorage))), wantErr: kvErr(kv.SGLang, kv.SharedStorage)},
		{name: "kv_grpc_sglang_to_nixl", pipeline: grpc(pipe("", "", kvs(pre, kv.SGLang), kvs(dec, kv.NIXL))), wantErr: kvErr(kv.SGLang, kv.NIXL)},
		{name: "kv_grpc_sglang_to_offloading", pipeline: grpc(pipe("", "", kvs(pre, kv.SGLang), kvs(dec, kv.Offloading))), wantErr: kvErr(kv.SGLang, kv.Offloading)},
		{name: "kv_grpc_nixl_to_sglang", pipeline: grpc(pipe("", "", kvs(pre, kv.NIXL), kvs(dec, kv.SGLang))), wantErr: []string{kv.NIXL, kv.SGLang, config.WorkerProtocolGRPC}},
		{name: "ec_pipeline_nixl_prefill_override", pipeline: pipe("", ec.NIXL, encode, ecs(pre, ec.SharedStorage), decode), wantErr: ecErr(pre)},
		{name: "ec_pipeline_nixl_decode_override", pipeline: pipe("", ec.NIXL, encode, ecs(dec, ec.SharedStorage)), wantErr: ecErr(dec)},
		{name: "ec_second_encode_discards_descriptors", pipeline: pipe("", ec.NIXL, encode, ecs(enc, ec.SharedStorage), prefill, decode), wantErr: []string{enc, ec.NIXL, ec.SharedStorage}},
		{name: "ec_decode_skips_encode_after_prefill", pipeline: pipe("", ec.NIXL, prefill, encode, decode), wantErr: []string{pre, enc, ec.NIXL, dec}},
		{name: "ec_shared_decode_skips_encode_after_prefill", pipeline: pipe("", ec.NIXL, prefill, encode, ecs(dec, ec.SharedStorage)), wantErr: []string{pre, enc, ec.NIXL, dec}},
		{name: "ec_nixl_encode_with_default_prefill", pipeline: pipe("", "", ecs(enc, ec.NIXL), prefill), wantErr: ecErr(pre)},
		{name: "ec_nixl_encode_to_shared_storage_decode", pipeline: pipe("", "", ecs(enc, ec.NIXL), ecs(dec, ec.SharedStorage)), wantErr: ecErr(dec)},
		{name: "kv_step_overrides_agree", pipeline: pipe(kv.SharedStorage, "", kvs(pre, kv.NIXL), kvs(dec, kv.NIXL))},
		{name: "kv_shared_storage_to_nixl", pipeline: pipe("", "", kvs(pre, kv.SharedStorage), kvs(dec, kv.NIXL))},
		{name: "kv_shared_storage_to_offloading", pipeline: pipe("", "", kvs(pre, kv.SharedStorage), kvs(dec, kv.Offloading))},
		{name: "kv_shared_storage_to_sglang", pipeline: pipe("", "", kvs(pre, kv.SharedStorage), kvs(dec, kv.SGLang))},
		{name: "kv_nixl_to_sglang", pipeline: pipe("", "", kvs(pre, kv.NIXL), kvs(dec, kv.SGLang))},
		{name: "kv_offloading_to_offloading", pipeline: pipe("", "", kvs(pre, kv.Offloading), kvs(dec, kv.Offloading))},
		{name: "kv_grpc_sglang_on_both_steps", pipeline: grpc(pipe(kv.SGLang, "", prefill, decode))},
		{name: "sglang_grpc_skips_encode_after_prefill", pipeline: grpc(pipe(kv.SGLang, ec.NIXL, prefill, encode, decode))},
		{name: "sglang_grpc_skips_encode_even_with_render", pipeline: grpc(pipe(kv.SGLang, ec.NIXL, render, prefill, encode, decode))},
		{name: "sglang_chat_media_without_render_loses_late_encode", pipeline: grpc(pipe(kv.SGLang, ec.NIXL, media, prefill, encode, decode)), wantErr: []string{pre, enc, ec.NIXL, dec}},
		{name: "sglang_native_grpc_ignores_http_worker_protocol", pipeline: pipe(kv.SGLang, ec.NIXL, prefill, encode, decode)},
		{name: "sglang_image_chat_loses_late_encode", pipeline: grpc(pipe(kv.SGLang, ec.NIXL, media, render, prefill, encode, decode)), wantErr: []string{pre, enc, ec.NIXL, dec}},
		{name: "sglang_image_chat_prefill_consumes_encode", pipeline: grpc(pipe(kv.SGLang, ec.NIXL, media, render, prefill, encode, prefill, decode))},
		{name: "kv_http_sglang_to_nixl", pipeline: pipe("", "", kvs(pre, kv.SGLang), kvs(dec, kv.NIXL))},
		{name: "kv_http_sglang_to_shared_storage", pipeline: pipe("", "", kvs(pre, kv.SGLang), kvs(dec, kv.SharedStorage))},
		{name: "kv_http_sglang_to_offloading", pipeline: pipe("", "", kvs(pre, kv.SGLang), kvs(dec, kv.Offloading))},
		{name: "kv_decode_before_prefill_has_no_handoff", pipeline: pipe("", "", kvs(dec, kv.SharedStorage), kvs(pre, kv.NIXL))},
		{name: "ec_shared_storage_to_nixl", pipeline: pipe("", "", ecs(enc, ec.SharedStorage), ecs(pre, ec.NIXL))},
		{name: "ec_repeat_same_encoder", pipeline: pipe("", ec.NIXL, encode, encode, prefill, decode)},
		{name: "ec_initial_shared_encoder_has_no_descriptors", pipeline: pipe("", ec.NIXL, ecs(enc, ec.SharedStorage), encode, prefill, decode)},
		{name: "ec_second_prefill_consumes_late_encode", pipeline: pipe("", ec.NIXL, prefill, encode, prefill, decode)},
		{name: "ec_switched_encoder_after_consumption", pipeline: pipe("", ec.NIXL, encode, prefill, ecs(enc, ec.SharedStorage), decode)},
		{name: "ec_late_shared_encoder_has_no_descriptors", pipeline: pipe("", "", prefill, encode, decode)},
		{name: "ec_decode_after_prefill_does_not_read_ec", pipeline: pipe("", ec.NIXL, encode, prefill, ecs(dec, ec.SharedStorage))},
		{name: "ec_nixl_on_encode_and_decode_without_prefill", pipeline: pipe("", ec.NIXL, encode, decode)},
		{name: "pipeline_connectors_agree", pipeline: pipe(kv.SharedStorage, ec.NIXL, encode, prefill, decode)},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := Build(&config.Config{Pipeline: tt.pipeline}, gateway.New(config.GatewayConfig{}))
			if len(tt.wantErr) == 0 {
				if err != nil {
					t.Fatalf("Build() unexpected error: %v", err)
				}
				return
			}
			if err == nil {
				t.Fatalf("Build() error = nil, want it to contain %q", tt.wantErr)
			}
			for _, want := range tt.wantErr {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("Build() error = %v, want it to contain %q", err, want)
				}
			}
		})
	}
}

type sglangStep string

func (s sglangStep) Name() string                                          { return string(s) }
func (sglangStep) KVConnectorName() string                                 { return kv.SGLang }
func (sglangStep) Execute(context.Context, *pipeline.RequestContext) error { return nil }

func TestSupportsSGLangHTTPGenerate(t *testing.T) {
	prefill := sglangStep(steps.PrefillStepName)
	decode := sglangStep(steps.DecodeStepName)
	media := sglangStep(steps.ReplaceMediaURLsStepName)
	broker := sglangStep(asyncbroker.StepName)
	for _, tc := range []struct {
		name  string
		steps []pipeline.Step
		want  bool
	}{
		{"media_prefix", []pipeline.Step{media, prefill, decode}, true},
		{"async_broker", []pipeline.Step{broker, prefill, decode}, false},
		{"non_adjacent", []pipeline.Step{prefill, media, decode}, false},
		{"non_terminal", []pipeline.Step{prefill, decode, media}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := SupportsSGLangHTTPGenerate(tc.steps, config.WorkerProtocolHTTP); got != tc.want {
				t.Fatalf("SupportsSGLangHTTPGenerate() = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestBuildRejectsIncompatibleLoopbackSteps(t *testing.T) {
	for _, step := range []string{asyncbroker.StepName, steps.ConditionalDecodeStepName} {
		t.Run(strings.ReplaceAll(step, "-", "_"), func(t *testing.T) {
			cfg := &config.Config{
				Server: config.ServerConfig{Loopback: config.FrontendLoopbackConfig{
					Engine:       config.LoopbackEngineSGLang,
					FrontendAddr: "127.0.0.1:30000",
					CallbackAddr: "127.0.0.1:8081",
				}},
				Pipeline: config.PipelineConfig{Steps: []config.StepConfig{{Type: step}}},
			}
			_, err := Build(cfg, nil)
			if err == nil || !strings.Contains(err.Error(), "server.loopback.engine") {
				t.Fatalf("Build with Loopback and %s returned %v", step, err)
			}
		})
	}
}

func TestBuildRejectsMissingLoopbackHandoff(t *testing.T) {
	prefill := config.StepConfig{Type: steps.PrefillStepName}
	decode := config.StepConfig{Type: steps.DecodeStepName}
	for _, tt := range []struct {
		name  string
		steps []config.StepConfig
	}{
		{"after_decode", []config.StepConfig{prefill, decode, {Type: steps.RenderStepName, Params: map[string]any{"address": "http://127.0.0.1:8000", "max_total_tokens": 2}}}},
		{"prefill_only", []config.StepConfig{prefill}},
		{"decode_before_prefill", []config.StepConfig{decode, prefill}},
		{"step_between_prefill_and_decode", []config.StepConfig{prefill, {Type: steps.EncodeStepName}, decode}},
		{"decode_before_valid_handoff", []config.StepConfig{decode, prefill, decode}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			cfg := &config.Config{
				Server: config.ServerConfig{Loopback: config.FrontendLoopbackConfig{
					Engine:       config.LoopbackEngineSGLang,
					FrontendAddr: "127.0.0.1:30000",
					CallbackAddr: "127.0.0.1:8081",
				}},
				Pipeline: config.PipelineConfig{KVConnector: kv.SGLang, Steps: tt.steps},
			}
			_, err := Build(cfg, gateway.New(config.GatewayConfig{}))
			if err == nil || !strings.Contains(err.Error(), "server.loopback requires a single") {
				t.Fatalf("Build returned %v, want Loopback handoff error", err)
			}
		})
	}
}

func TestBuildAcceptsSupportedHandoff(t *testing.T) {
	prefill := config.StepConfig{Type: steps.PrefillStepName}
	decode := config.StepConfig{Type: steps.DecodeStepName}
	for _, tt := range []struct {
		name     string
		loopback config.FrontendLoopbackConfig
		steps    []config.StepConfig
	}{
		{
			name: "loopback_prefill_then_decode",
			loopback: config.FrontendLoopbackConfig{
				Engine:       config.LoopbackEngineSGLang,
				FrontendAddr: "127.0.0.1:30000",
				CallbackAddr: "127.0.0.1:8081",
			},
			steps: []config.StepConfig{prefill, decode},
		},
		{name: "non_loopback_prefill_only", steps: []config.StepConfig{prefill}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			cfg := &config.Config{
				Server:   config.ServerConfig{Loopback: tt.loopback},
				Pipeline: config.PipelineConfig{KVConnector: kv.SGLang, Steps: tt.steps},
			}
			if _, err := Build(cfg, gateway.New(config.GatewayConfig{})); err != nil {
				t.Fatalf("Build: %v", err)
			}
		})
	}
}

func TestBuildRejectsEPPSplitInLoopback(t *testing.T) {
	for _, engine := range []string{config.LoopbackEngineVLLM, config.LoopbackEngineSGLang} {
		t.Run(engine, func(t *testing.T) {
			cfg := &config.Config{
				Server: config.ServerConfig{Loopback: config.FrontendLoopbackConfig{
					Engine:       engine,
					FrontendAddr: "127.0.0.1:30000",
					CallbackAddr: "127.0.0.1:8081",
				}},
				Pipeline: config.PipelineConfig{Steps: []config.StepConfig{
					{Type: eppsplit.StepName},
					{Type: steps.DecodeStepName},
				}},
			}
			_, err := Build(cfg, nil)
			if err == nil || !strings.Contains(err.Error(), "server.loopback.engine") {
				t.Fatalf("Build with %s loopback and epp-split returned %v", engine, err)
			}
		})
	}
}

func TestBuildRejectsLoopbackWithNonSGLangPrefillOverride(t *testing.T) {
	cfg := &config.Config{
		Server: config.ServerConfig{Loopback: config.FrontendLoopbackConfig{
			Engine:       config.LoopbackEngineSGLang,
			FrontendAddr: "127.0.0.1:30000",
			CallbackAddr: "127.0.0.1:8081",
		}},
		Pipeline: config.PipelineConfig{
			KVConnector: kv.SGLang,
			Steps: []config.StepConfig{{
				Type:   steps.PrefillStepName,
				Params: map[string]any{steps.ParamKVConnector: kv.NIXL},
			}},
		},
	}
	_, err := Build(cfg, gateway.New(config.GatewayConfig{}))
	if err == nil || !strings.Contains(err.Error(), "server.loopback requires") {
		t.Fatalf("Build with Loopback and a non-SGLang prefill connector returned %v", err)
	}
}
