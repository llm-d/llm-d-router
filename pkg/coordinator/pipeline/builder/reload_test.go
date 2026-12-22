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
	"errors"
	"net/http"
	"testing"

	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps/eppsplit"
)

func reloadConfig(canary int, decodeParams map[string]any, gatewayAddress string) *config.Config {
	return &config.Config{
		Gateway: config.GatewayConfig{Address: gatewayAddress},
		Pipeline: config.PipelineConfig{WorkerFormat: config.WorkerFormatPassthrough, Steps: []config.StepConfig{
			{Type: eppsplit.StepName, Params: map[string]any{"percent": map[string]any{"canary": canary}}},
			{Type: steps.DecodeStepName, Params: decodeParams},
		}},
	}
}

// versionOf runs the pipeline's epp-split step and returns the version it set.
func versionOf(t *testing.T, p *pipeline.Pipeline) string {
	t.Helper()
	reqCtx := &pipeline.RequestContext{OriginalHeaders: http.Header{}}
	if err := p.Steps()[0].Execute(t.Context(), reqCtx); err != nil {
		t.Fatal(err)
	}
	return reqCtx.OriginalHeaders.Get(eppsplit.DefaultHeader)
}

func TestPrepareReload(t *testing.T) {
	current := reloadConfig(0, nil, "http://gw")
	for name, tc := range map[string]struct {
		next        *config.Config
		wantRestart bool
		wantErr     bool
		wantVersion string
	}{
		"reconfigurable_params_apply":         {next: reloadConfig(100, nil, "http://gw"), wantVersion: "canary"},
		"other_step_params_need_restart":      {next: reloadConfig(0, map[string]any{"timeout": "5s"}, "http://gw"), wantRestart: true},
		"mixed_change_applies_nothing":        {next: reloadConfig(100, map[string]any{"timeout": "5s"}, "http://gw"), wantRestart: true},
		"gateway_change_needs_restart":        {next: reloadConfig(100, nil, "http://other"), wantRestart: true},
		"invalid_params_apply_nothing":        {next: reloadConfig(150, nil, "http://gw"), wantErr: true},
		"unchanged_config_is_a_no_op_success": {next: reloadConfig(0, nil, "http://gw"), wantVersion: eppsplit.DefaultVersion},
	} {
		t.Run(name, func(t *testing.T) {
			p, err := Build(current, gateway.New(current.Gateway))
			if err != nil {
				t.Fatal(err)
			}
			apply, err := PrepareReload(p, current, tc.next)
			switch {
			case tc.wantRestart:
				if !errors.Is(err, ErrRestartRequired) {
					t.Fatalf("err = %v, want ErrRestartRequired", err)
				}
			case tc.wantErr:
				if err == nil || errors.Is(err, ErrRestartRequired) {
					t.Fatalf("err = %v, want a validation error", err)
				}
			default:
				if err != nil {
					t.Fatal(err)
				}
				apply()
				if got := versionOf(t, p); got != tc.wantVersion {
					t.Fatalf("version = %q, want %q", got, tc.wantVersion)
				}
				return
			}
			if got := versionOf(t, p); got != eppsplit.DefaultVersion {
				t.Fatalf("a refused reload changed the pipeline: version = %q", got)
			}
		})
	}
}
