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

// Package builder assembles a coordinator pipeline from configuration. It lives
// apart from pipeline and steps because it depends on both: steps imports
// pipeline, so this glue cannot live in pipeline without an import cycle.
package builder

import (
	"fmt"

	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps/asyncbroker"
)

// validatePipeline rejects configurations that cannot work before any step runs.
// The async-broker step must intercept requests before any processing step
// touches them (queued bodies are stored verbatim, and passthrough stamping
// must precede routing), so it is only valid in first position. The tokens-in
// format (worker_format=tokens) and forward_prompt_token_ids send token IDs
// that only the render step produces, so both require a render step in the
// pipeline.
func validatePipeline(p config.PipelineConfig) error {
	if err := config.ValidateWorkerProtocol(p.WorkerProtocol); err != nil {
		return err
	}
	workerFormat, err := p.ResolvedWorkerFormat()
	if err != nil {
		return err
	}
	if p.MaxStepReruns < 0 {
		return fmt.Errorf("pipeline.max_step_reruns must not be negative, got %d", p.MaxStepReruns)
	}
	if err := validateMooncakePipeline(p, workerFormat); err != nil {
		return err
	}
	hasRender := false
	for i, s := range p.Steps {
		if s.Type == asyncbroker.StepName && i > 0 {
			return fmt.Errorf("the %q step must be the first pipeline step, found it at position %d", asyncbroker.StepName, i+1)
		}
		if s.Type == steps.RenderStepName {
			hasRender = true
		}
	}
	if hasRender {
		return nil
	}
	if workerFormat == config.WorkerFormatTokens {
		return fmt.Errorf("pipeline.%s=%s requires a %q step (the tokens-in format sends token IDs that render produces)",
			config.ParamWorkerFormat, config.WorkerFormatTokens, steps.RenderStepName)
	}
	for _, s := range p.Steps {
		if usesWorkerFormatParam(s.Type) {
			if f, _ := s.Params[config.ParamWorkerFormat].(string); f == config.WorkerFormatTokens {
				return fmt.Errorf("%s=%s on the %q step requires a %q step (the tokens-in format sends token IDs that render produces)",
					config.ParamWorkerFormat, config.WorkerFormatTokens, s.Type, steps.RenderStepName)
			}
			if legacy, ok := s.Params[config.ParamUseOpenAIFormat].(bool); ok && !legacy {
				return fmt.Errorf("%s=false on the %q step requires a %q step (the tokens-in format sends token IDs that render produces)",
					config.ParamUseOpenAIFormat, s.Type, steps.RenderStepName)
			}
		}
		if forward, _ := s.Params[steps.ParamForwardPromptTokenIDs].(bool); forward {
			return fmt.Errorf("%s on the %q step requires a %q step (it sends token IDs that render produces)", steps.ParamForwardPromptTokenIDs, s.Type, steps.RenderStepName)
		}
	}
	return nil
}

// Mooncake handoffs are single-use and this connector implements the HTTP
// prefill/decode pair only.
func validateMooncakePipeline(p config.PipelineConfig, workerFormat string) error {
	usesMooncake := p.KVConnector == kv.Mooncake
	for _, step := range p.Steps {
		usesMooncake = usesMooncake || mergePipelineDefaults(step.Params, p)[steps.ParamKVConnector] == kv.Mooncake
	}
	if !usesMooncake {
		return nil
	}
	if p.WorkerProtocol == config.WorkerProtocolGRPC || workerFormat == config.WorkerFormatTokens {
		return fmt.Errorf("%s requires HTTP workers and worker_format=passthrough", kv.Mooncake)
	}
	if len(p.Steps) != 2 || p.Steps[0].Type != steps.PrefillStepName || p.Steps[1].Type != steps.DecodeStepName {
		return fmt.Errorf("%s requires pipeline steps prefill, decode in order", kv.Mooncake)
	}
	if p.ForceStream {
		return fmt.Errorf("%s does not support force_stream", kv.Mooncake)
	}
	for _, step := range p.Steps {
		params := mergePipelineDefaults(step.Params, p)
		if params[steps.ParamKVConnector] != kv.Mooncake {
			return fmt.Errorf("%s requires the same connector on prefill and decode", kv.Mooncake)
		}
		if params[steps.ParamForceStream] == true || params[steps.ParamForwardPromptTokenIDs] == true {
			return fmt.Errorf("%s does not support force_stream or forward_prompt_token_ids", kv.Mooncake)
		}
	}
	return nil
}

// usesWorkerFormatParam reports whether stepType reads the worker_format
// parameter (or its deprecated use_openai_format alias). Only encode and
// prefill resolve their body format from it; decode and conditional-decode
// derive it directly from the request's original path and reject both keys
// instead of silently ignoring them.
func usesWorkerFormatParam(stepType string) bool {
	return stepType == steps.EncodeStepName || stepType == steps.PrefillStepName
}

func mergePipelineDefaults(params map[string]any, cfg config.PipelineConfig) map[string]any {
	out := make(map[string]any, len(params))
	for k, v := range params {
		out[k] = v
	}
	if _, ok := out[steps.ParamKVConnector]; !ok && cfg.KVConnector != "" {
		out[steps.ParamKVConnector] = cfg.KVConnector
	}
	if _, ok := out[steps.ParamECConnector]; !ok && cfg.ECConnector != "" {
		out[steps.ParamECConnector] = cfg.ECConnector
	}
	return out
}

// Build validates cfg.Pipeline and constructs its pipeline.
func Build(cfg *config.Config, gwClient *gateway.Client) (*pipeline.Pipeline, error) {
	if err := validatePipeline(cfg.Pipeline); err != nil {
		return nil, err
	}

	workerFormat, err := cfg.Pipeline.ResolvedWorkerFormat()
	if err != nil {
		return nil, err
	}

	pipelineSteps := make([]pipeline.Step, 0, len(cfg.Pipeline.Steps))
	for _, stepCfg := range cfg.Pipeline.Steps {
		params := mergePipelineDefaults(stepCfg.Params, cfg.Pipeline)
		if usesWorkerFormatParam(stepCfg.Type) {
			_, hasFormat := params[config.ParamWorkerFormat]
			_, hasLegacy := params[config.ParamUseOpenAIFormat]
			if !hasFormat && !hasLegacy {
				params[config.ParamWorkerFormat] = workerFormat
			}
		}
		step, err := pipeline.Build(stepCfg.Type, gwClient, params)
		if err != nil {
			return nil, err
		}

		pipelineSteps = append(pipelineSteps, step)
	}
	// The sizes are validated with force_stream off too, so a mistyped size fails
	// config load rather than when the flag is turned on.
	var forceStreamSteps []pipeline.Step
	if cfg.Pipeline.ForceStream {
		forceStreamSteps = pipelineSteps
	}
	if err := steps.EnableForceStream(forceStreamSteps, cfg.Pipeline.ForceStreamBufferSize, cfg.Pipeline.ForceStreamMaxRequestSize); err != nil {
		return nil, fmt.Errorf("pipeline: %w", err)
	}
	p, err := pipeline.NewWithForwardResponseHeaders(pipelineSteps, cfg.Pipeline.ForwardResponseHeaders)
	if err != nil {
		return nil, err
	}
	p.SetMaxStepReruns(cfg.Pipeline.MaxStepReruns)
	return p, nil
}
