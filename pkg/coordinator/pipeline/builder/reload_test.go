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

var (
	reloadSplit = func(canary int) config.StepConfig {
		return config.StepConfig{Type: eppsplit.StepName, Params: map[string]any{"percent": map[string]any{"canary": canary}}}
	}
	reloadDecode = config.StepConfig{Type: steps.DecodeStepName}
)

func reloadConfig(gatewayAddress string, stepCfgs ...config.StepConfig) *config.Config {
	return &config.Config{
		Gateway:  config.GatewayConfig{Address: gatewayAddress},
		Pipeline: config.PipelineConfig{WorkerFormat: config.WorkerFormatPassthrough, Steps: stepCfgs},
	}
}

// buildForReload builds the startup pipeline: epp-split at 0% before decode.
func buildForReload(t *testing.T) (*pipeline.Pipeline, *config.Config) {
	t.Helper()
	startup := reloadConfig("http://gw", reloadSplit(0), reloadDecode)
	p, err := Build(startup, gateway.New(startup.Gateway))
	if err != nil {
		t.Fatal(err)
	}
	return p, startup
}

// versionOf runs the pipeline's epp-split step and returns the version it picked.
func versionOf(t *testing.T, p *pipeline.Pipeline) string {
	t.Helper()
	reqCtx := &pipeline.RequestContext{OriginalHeaders: http.Header{}}
	if err := p.Steps()[0].Execute(t.Context(), reqCtx); err != nil {
		t.Fatal(err)
	}
	return reqCtx.EPPVersion
}

// Each applied reload sets the split the file states, compared with startup
// and not with the last reload, so returning to the startup split applies.
func TestPrepareReloadApplies(t *testing.T) {
	p, startup := buildForReload(t)
	for _, step := range []struct {
		canary int
		want   string
	}{{100, "canary"}, {0, eppsplit.DefaultVersion}, {100, "canary"}} {
		apply, err := PrepareReload(p, startup, reloadConfig("http://gw", reloadSplit(step.canary), reloadDecode))
		if err != nil {
			t.Fatalf("canary %d: %v", step.canary, err)
		}
		apply()
		if got := versionOf(t, p); got != step.want {
			t.Fatalf("canary %d: version = %q, want %q", step.canary, got, step.want)
		}
	}
}

// A refused reload changes nothing. A change outside the params of
// reconfigurable steps is unsupported until a restart; an invalid one is not.
func TestPrepareReloadRefuses(t *testing.T) {
	timeout := config.StepConfig{Type: steps.DecodeStepName, Params: map[string]any{"timeout": "5s"}}
	forward := config.StepConfig{Type: steps.DecodeStepName, Params: map[string]any{steps.ParamForwardPromptTokenIDs: true}}
	for name, tc := range map[string]struct {
		next            *config.Config
		wantUnsupported bool
	}{
		"gateway_changed":           {reloadConfig("http://other", reloadSplit(100), reloadDecode), true},
		"other_step_params_changed": {reloadConfig("http://gw", reloadSplit(100), timeout), true},
		"step_added":                {reloadConfig("http://gw", reloadSplit(100), reloadDecode, reloadDecode), true},
		"step_removed":              {reloadConfig("http://gw", reloadDecode), true},
		"step_type_changed":         {reloadConfig("http://gw", reloadSplit(100), config.StepConfig{Type: steps.ConditionalDecodeStepName}), true},
		"steps_reordered":           {reloadConfig("http://gw", reloadDecode, reloadSplit(100)), true},
		"invalid_split":             {reloadConfig("http://gw", reloadSplit(150), reloadDecode), false},
		"invalid_pipeline":          {reloadConfig("http://gw", reloadSplit(100), forward), false},
	} {
		t.Run(name, func(t *testing.T) {
			p, startup := buildForReload(t)
			_, err := PrepareReload(p, startup, tc.next)
			if err == nil || errors.Is(err, ErrUnsupportedReload) != tc.wantUnsupported {
				t.Fatalf("err = %v, want unsupported %v", err, tc.wantUnsupported)
			}
			if got := versionOf(t, p); got != eppsplit.DefaultVersion {
				t.Fatalf("a refused reload changed the pipeline: version = %q", got)
			}
		})
	}
}
