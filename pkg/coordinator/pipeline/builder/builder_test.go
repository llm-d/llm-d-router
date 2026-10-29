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
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps/asyncbroker"
)

func TestValidatePipeline(t *testing.T) {
	render := config.StepConfig{Type: steps.RenderStepName}
	decode := config.StepConfig{Type: steps.DecodeStepName}
	broker := config.StepConfig{Type: asyncbroker.StepName}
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
			name:    "async-broker first is accepted",
			cfg:     config.PipelineConfig{WorkerFormat: config.WorkerFormatPassthrough, Steps: []config.StepConfig{broker, decode}},
			wantErr: false,
		},
		{
			name:    "async-broker after another step is rejected",
			cfg:     config.PipelineConfig{WorkerFormat: config.WorkerFormatPassthrough, Steps: []config.StepConfig{decode, broker}},
			wantErr: true,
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
	params := mergePipelineDefaults(nil, config.PipelineConfig{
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

// TestBuild_KVConnectorParams loads a coordinator YAML, builds the pipeline and
// runs a request through it, checking the bootstrap_port the prefill pod receives.
func TestBuild_KVConnectorParams(t *testing.T) {
	const prefillDecode = `
  steps:
    - type: prefill
    - type: decode
`
	tests := []struct {
		name     string
		yaml     string
		env      string
		wantPort int // 0: no bootstrap_port on the prefill request
		wantErr  string
	}{
		{
			name:     "pipeline params",
			yaml:     "pipeline:\n  kv_connector: kv-sglang\n  kv_connector_params:\n    bootstrap_port: 9100\n" + prefillDecode,
			wantPort: 9100,
		},
		{
			name: "prefill step params",
			yaml: `pipeline:
  kv_connector: kv-sglang
  steps:
    - type: prefill
      params:
        kv_connector_params:
          bootstrap_port: 9200
    - type: decode
`,
			wantPort: 9200,
		},
		{
			name: "step params replace pipeline params",
			yaml: `pipeline:
  kv_connector: kv-sglang
  kv_connector_params:
    bootstrap_port: 9100
  steps:
    - type: prefill
      params:
        kv_connector_params:
          bootstrap_port: 9200
    - type: decode
`,
			wantPort: 9200,
		},
		{
			name:     "param takes precedence over env",
			yaml:     "pipeline:\n  kv_connector: kv-sglang\n  kv_connector_params:\n    bootstrap_port: 9100\n" + prefillDecode,
			env:      "9300",
			wantPort: 9100,
		},
		{
			name:     "env fallback without params",
			yaml:     "pipeline:\n  kv_connector: kv-sglang\n" + prefillDecode,
			env:      "9300",
			wantPort: 9300,
		},
		{
			name:     "default without params or env",
			yaml:     "pipeline:\n  kv_connector: kv-sglang\n" + prefillDecode,
			wantPort: 8998,
		},
		{
			name:     "invalid env falls back to default",
			yaml:     "pipeline:\n  kv_connector: kv-sglang\n" + prefillDecode,
			env:      "abc",
			wantPort: 8998,
		},
		{
			name: "step repeating the pipeline connector inherits pipeline params",
			yaml: `pipeline:
  kv_connector: kv-sglang
  kv_connector_params:
    bootstrap_port: 9100
  steps:
    - type: prefill
      params:
        kv_connector: kv-sglang
    - type: decode
      params:
        kv_connector: kv-sglang
`,
			wantPort: 9100,
		},
		{
			name: "step with a different connector does not inherit pipeline params",
			yaml: `pipeline:
  kv_connector: kv-sglang
  kv_connector_params:
    bootstrap_port: 9100
  steps:
    - type: prefill
      params:
        kv_connector: kv-nixl
    - type: decode
      params:
        kv_connector: kv-nixl
`,
			wantPort: 0,
		},
		{
			name:    "port zero rejected",
			yaml:    "pipeline:\n  kv_connector: kv-sglang\n  kv_connector_params:\n    bootstrap_port: 0\n" + prefillDecode,
			wantErr: "kv_connector_params",
		},
		{
			name:     "max port accepted",
			yaml:     "pipeline:\n  kv_connector: kv-sglang\n  kv_connector_params:\n    bootstrap_port: 65535\n" + prefillDecode,
			wantPort: 65535,
		},
		{
			name:     "null kv_connector_params is the same as absent",
			yaml:     "pipeline:\n  kv_connector: kv-sglang\n  kv_connector_params:\n" + prefillDecode,
			env:      "9300",
			wantPort: 9300,
		},
		{
			name:     "empty map kv_connector_params is the same as absent",
			yaml:     "pipeline:\n  kv_connector: kv-sglang\n  kv_connector_params: {}\n" + prefillDecode,
			env:      "9300",
			wantPort: 9300,
		},
		{
			name:    "negative port rejected",
			yaml:    "pipeline:\n  kv_connector: kv-sglang\n  kv_connector_params:\n    bootstrap_port: -1\n" + prefillDecode,
			wantErr: "kv_connector_params",
		},
		{
			name:    "port above range rejected",
			yaml:    "pipeline:\n  kv_connector: kv-sglang\n  kv_connector_params:\n    bootstrap_port: 65536\n" + prefillDecode,
			wantErr: "kv_connector_params",
		},
		{
			name:    "non-numeric port rejected",
			yaml:    "pipeline:\n  kv_connector: kv-sglang\n  kv_connector_params:\n    bootstrap_port: abc\n" + prefillDecode,
			wantErr: "kv_connector_params",
		},
		{
			name:    "unknown key rejected",
			yaml:    "pipeline:\n  kv_connector: kv-sglang\n  kv_connector_params:\n    bootstrap_prot: 9100\n" + prefillDecode,
			wantErr: "bootstrap_prot",
		},
		{
			name:    "params on a connector that takes none rejected",
			yaml:    "pipeline:\n  kv_connector: kv-nixl\n  kv_connector_params:\n    bootstrap_port: 9100\n" + prefillDecode,
			wantErr: "kv_connector_params",
		},
		{
			name: "params that are not a map rejected",
			yaml: `pipeline:
  kv_connector: kv-sglang
  steps:
    - type: prefill
      params:
        kv_connector_params: "9100"
    - type: decode
`,
			wantErr: "kv_connector_params",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("SGLANG_BOOTSTRAP_PORT", tt.env)

			var mu sync.Mutex
			var prefillKV map[string]any
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.Header.Get(reqcommon.EPPProfileHeaderKey) {
				case gateway.PhasePrefill:
					body, _ := io.ReadAll(r.Body)
					var parsed map[string]any
					_ = json.Unmarshal(body, &parsed)
					mu.Lock()
					prefillKV, _ = parsed[reqcommon.FieldKVTransferParams].(map[string]any)
					mu.Unlock()
					_ = json.NewEncoder(w).Encode(map[string]any{"kv_transfer_params": map[string]any{}})
				default:
					_ = json.NewEncoder(w).Encode(map[string]any{
						"choices": []map[string]any{{"message": map[string]any{"role": "assistant", "content": "ok"}}},
					})
				}
			}))
			defer srv.Close()

			path := filepath.Join(t.TempDir(), "coordinator.yaml")
			if err := os.WriteFile(path, []byte(tt.yaml), 0o600); err != nil {
				t.Fatal(err)
			}
			cfg, err := config.Load(path)
			if err != nil {
				t.Fatalf("config.Load: %v", err)
			}

			p, err := Build(cfg, gateway.New(config.GatewayConfig{Address: srv.URL}))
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
				RequestID:        "req",
				OriginalPath:     reqcommon.PathChatCompletions,
				Model:            "m",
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
