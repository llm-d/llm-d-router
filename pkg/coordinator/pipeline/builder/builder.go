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
// that only the render step produces, so both require a preceding render step
// in the pipeline. With a prefill step, a prefill or decode step under kv-none would
// leave prefill's KV unread while decode still reports prefill's cache counts,
// so that pairing is rejected.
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
	if p.DecodeHeaderTimeout < 0 {
		return fmt.Errorf("pipeline.decode_header_timeout must not be negative, got %v", p.DecodeHeaderTimeout)
	}
	// Built once here so a bad map fails even when no step uses the connector.
	if _, err := kv.Build(p.KVConnector, p.KVConnectorParams); err != nil {
		return fmt.Errorf("pipeline: %w", err)
	}
	hasRender, hasPrefill := false, false
	kvNoneStep := ""
	for i, s := range p.Steps {
		if _, ok := s.Params[steps.ParamKVConnectorParams]; ok {
			return fmt.Errorf("%s: %s is not a step parameter; set pipeline.%s", s.Type, steps.ParamKVConnectorParams, steps.ParamKVConnectorParams)
		}
		if s.Type == asyncbroker.StepName && i > 0 {
			return fmt.Errorf("the %q step must be the first pipeline step, found it at position %d", asyncbroker.StepName, i+1)
		}
		switch s.Type {
		case steps.RenderStepName:
			hasRender = true
		case steps.PrefillStepName, steps.DecodeStepName:
			hasPrefill = hasPrefill || s.Type == steps.PrefillStepName
			if name, _ := mergePipelineDefaults(s.Params, p)[steps.ParamKVConnector].(string); name == kv.None && kvNoneStep == "" {
				kvNoneStep = s.Type
			}
		}
	}
	if hasPrefill && kvNoneStep != "" {
		return fmt.Errorf("the %q step cannot use %s=%s in a pipeline with a %q step: no KV moves from prefill to decode",
			kvNoneStep, steps.ParamKVConnector, kv.None, steps.PrefillStepName)
	}
	if !hasRender && workerFormat == config.WorkerFormatTokens {
		return fmt.Errorf("pipeline.%s=%s requires a %q step (the tokens-in format sends token IDs that render produces)",
			config.ParamWorkerFormat, config.WorkerFormatTokens, steps.RenderStepName)
	}
	for _, s := range p.Steps {
		if s.Type == steps.RenderStepName {
			break
		}
		if usesWorkerFormatParam(s.Type) {
			if f, _ := s.Params[config.ParamWorkerFormat].(string); f == config.WorkerFormatTokens {
				return fmt.Errorf("%s=%s on the %q step requires a preceding %q step (the tokens-in format sends token IDs that render produces)",
					config.ParamWorkerFormat, config.WorkerFormatTokens, s.Type, steps.RenderStepName)
			}
			if legacy, ok := s.Params[config.ParamUseOpenAIFormat].(bool); ok && !legacy {
				return fmt.Errorf("%s=false on the %q step requires a preceding %q step (the tokens-in format sends token IDs that render produces)",
					config.ParamUseOpenAIFormat, s.Type, steps.RenderStepName)
			}
			_, hasFormat := s.Params[config.ParamWorkerFormat]
			_, hasLegacy := s.Params[config.ParamUseOpenAIFormat]
			if !hasFormat && !hasLegacy && workerFormat == config.WorkerFormatTokens {
				return fmt.Errorf("pipeline.%s=%s requires a %q step before %q (the tokens-in format sends token IDs that render produces)",
					config.ParamWorkerFormat, config.WorkerFormatTokens, steps.RenderStepName, s.Type)
			}
		}
		if forward, _ := s.Params[steps.ParamForwardPromptTokenIDs].(bool); forward {
			return fmt.Errorf("%s on the %q step requires a preceding %q step (it sends token IDs that render produces)",
				steps.ParamForwardPromptTokenIDs, s.Type, steps.RenderStepName)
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
	// The params belong to the pipeline's connector; a step that overrides
	// kv_connector builds its own connector without them.
	if len(cfg.KVConnectorParams) > 0 && out[steps.ParamKVConnector] == any(cfg.KVConnector) {
		out[steps.ParamKVConnectorParams] = cfg.KVConnectorParams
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
	loopback := cfg.Server.Loopback.Engine == config.LoopbackEngineSGLang
	for _, stepCfg := range cfg.Pipeline.Steps {
		params := mergePipelineDefaults(stepCfg.Params, cfg.Pipeline)
		if loopback {
			switch stepCfg.Type {
			case steps.PrefillStepName, steps.DecodeStepName:
				if params[steps.ParamKVConnector] != kv.SGLang {
					return nil, fmt.Errorf("server.loopback requires %s for the %q step", kv.SGLang, stepCfg.Type)
				}
			case asyncbroker.StepName, steps.ConditionalDecodeStepName:
				return nil, fmt.Errorf("the %q step cannot be used when server.loopback.engine is set", stepCfg.Type)
			}
		}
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
	if loopback {
		if !SupportsSGLangHTTPGenerate(pipelineSteps, cfg.Pipeline.WorkerProtocol) {
			return nil, fmt.Errorf("server.loopback requires a single %q step immediately followed by a single terminal %q step", steps.PrefillStepName, steps.DecodeStepName)
		}
		steps.EnableLoopback(pipelineSteps)
	}
	// The sizes and the delivery are validated with force_stream off too, so a
	// mistyped value fails config load rather than when the flag is turned on.
	var forceStreamSteps []pipeline.Step
	if cfg.Pipeline.ForceStream {
		forceStreamSteps = pipelineSteps
	}
	if err := steps.EnableForceStream(forceStreamSteps, cfg.Pipeline.ForceStreamBufferSize, cfg.Pipeline.ForceStreamMaxRequestSize, cfg.Pipeline.ForceStreamDelivery); err != nil {
		return nil, fmt.Errorf("pipeline: %w", err)
	}
	steps.SetDecodeHeaderTimeout(pipelineSteps, cfg.Pipeline.DecodeHeaderTimeout)
	p, err := pipeline.NewWithForwardResponseHeaders(pipelineSteps, cfg.Pipeline.ForwardResponseHeaders)
	if err != nil {
		return nil, err
	}
	p.SetMaxStepReruns(cfg.Pipeline.MaxStepReruns)
	return p, nil
}

type kvConnectorNamer interface {
	KVConnectorName() string
}

// SupportsSGLangHTTPGenerate reports whether the resolved pipeline can serve native SGLang /generate requests.
func SupportsSGLangHTTPGenerate(pipelineSteps []pipeline.Step, workerProtocol string) bool {
	if workerProtocol == config.WorkerProtocolGRPC || len(pipelineSteps) < 2 {
		return false
	}
	pairStart := len(pipelineSteps) - 2
	for _, step := range pipelineSteps[:pairStart] {
		switch step.Name() {
		case asyncbroker.StepName, steps.ConditionalDecodeStepName, steps.PrefillStepName, steps.DecodeStepName:
			return false
		}
	}
	pair := pipelineSteps[pairStart:]
	if pair[0].Name() != steps.PrefillStepName || pair[1].Name() != steps.DecodeStepName {
		return false
	}
	for _, step := range pair {
		conn, ok := step.(kvConnectorNamer)
		if !ok || conn.KVConnectorName() != kv.SGLang {
			return false
		}
	}
	return true
}
