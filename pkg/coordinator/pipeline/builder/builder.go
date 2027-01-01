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
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/ec"

	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps/asyncbroker"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps/eppsplit"
)

// validatePipeline rejects configurations that cannot work before any step runs.
// The async-broker step must intercept requests before any processing step
// touches them (queued bodies are stored verbatim, and passthrough stamping
// must precede routing), so it is only valid in first position. The tokens-in
// format (worker_format=tokens) and forward_prompt_token_ids send token IDs
// that only the render step produces, so both require a render step in the
// pipeline. With a prefill step, a prefill or decode step under kv-none would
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
	if err := validateMooncakePipeline(p, workerFormat); err != nil {
		return err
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
		// Every gateway hop must carry the version, so no earlier step may
		// call the gateway; async-broker, which must be first, does not.
		if s.Type == eppsplit.StepName && i > 0 && (i > 1 || p.Steps[0].Type != asyncbroker.StepName) {
			return fmt.Errorf("the %q step must be the first pipeline step, or follow %q, found it at position %d", eppsplit.StepName, asyncbroker.StepName, i+1)
		}
		switch s.Type {
		case steps.RenderStepName:
			hasRender = true
		case steps.PrefillStepName, steps.DecodeStepName:
			hasPrefill = hasPrefill || s.Type == steps.PrefillStepName
			if name, _ := mergePipelineDefaults(s.Type, s.Params, p)[steps.ParamKVConnector].(string); name == kv.None && kvNoneStep == "" {
				kvNoneStep = s.Type
			}
		}
	}
	if hasPrefill && kvNoneStep != "" {
		return fmt.Errorf("the %q step cannot use %s=%s in a pipeline with a %q step: no KV moves from prefill to decode",
			kvNoneStep, steps.ParamKVConnector, kv.None, steps.PrefillStepName)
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
		usesMooncake = usesMooncake || mergePipelineDefaults(step.Type, step.Params, p)[steps.ParamKVConnector] == kv.Mooncake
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
		params := mergePipelineDefaults(step.Type, step.Params, p)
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

// mergePipelineDefaults returns a copy of params with the pipeline's connectors
// added where stepType reads them and does not override them.
func mergePipelineDefaults(stepType string, params map[string]any, cfg config.PipelineConfig) map[string]any {
	out := make(map[string]any, len(params))
	for k, v := range params {
		out[k] = v
	}
	if stepType == steps.PrefillStepName || stepType == steps.DecodeStepName {
		if _, ok := out[steps.ParamKVConnector]; !ok && cfg.KVConnector != "" {
			out[steps.ParamKVConnector] = cfg.KVConnector
		}
		// The params belong to the pipeline's connector; a step that overrides
		// kv_connector builds its own connector without them.
		if len(cfg.KVConnectorParams) > 0 && out[steps.ParamKVConnector] == any(cfg.KVConnector) {
			out[steps.ParamKVConnectorParams] = cfg.KVConnectorParams
		}
	}
	if stepType == steps.EncodeStepName || stepType == steps.PrefillStepName || stepType == steps.DecodeStepName {
		if _, ok := out[steps.ParamECConnector]; !ok && cfg.ECConnector != "" {
			out[steps.ParamECConnector] = cfg.ECConnector
		}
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

	pipelineSteps := make([]pipeline.Step, len(cfg.Pipeline.Steps))
	var brokerParams map[string]any
	loopback := cfg.Server.Loopback.Engine == config.LoopbackEngineSGLang
	for i, stepCfg := range cfg.Pipeline.Steps {
		params := mergePipelineDefaults(stepCfg.Type, stepCfg.Params, cfg.Pipeline)
		// Loopback callbacks lack the client headers epp-split keys on.
		if stepCfg.Type == eppsplit.StepName && cfg.Server.Loopback.Engine != "" {
			return nil, fmt.Errorf("the %q step cannot be used when server.loopback.engine is set", stepCfg.Type)
		}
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
		// The broker constructor contacts Redis and can start background
		// work. Reserve its first slot until all pipeline checks pass.
		if stepCfg.Type == asyncbroker.StepName {
			brokerParams = params
			continue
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

		pipelineSteps[i] = step
	}
	if err := validateHandoffs(pipelineSteps, cfg.Pipeline.WorkerProtocol); err != nil {
		return nil, err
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
	if brokerParams != nil {
		broker, err := pipeline.Build(asyncbroker.StepName, gwClient, brokerParams)
		if err != nil {
			return nil, err
		}
		p.Steps()[0] = broker
	}
	p.SetMaxStepReruns(cfg.Pipeline.MaxStepReruns)
	return p, nil
}

// validateHandoffs rejects a pipeline in which a step drops the transfer params
// an earlier step stored for it. It takes built steps, whose connector names
// are resolved.
func validateHandoffs(pipelineSteps []pipeline.Step, workerProtocol string) error {
	encodeEC, prefillKV := "", ""
	// An encode replaces the previous descriptors. Track whether a consumer
	// has used them separately from the connector that produced them.
	pendingEC := false
	hasReplaceMediaURLs := false
	for _, step := range pipelineSteps {
		switch s := step.(type) {
		case *steps.ReplaceMediaURLsStep:
			hasReplaceMediaURLs = true
		case *steps.EncodeStep:
			// Native SGLang gRPC skips encode, and vLLM gRPC cannot pass
			// SGLang prefill. Only replace-media-urls registers media for
			// HTTP encode. The vLLM generate path skips encode too.
			if prefillKV == kv.SGLang && !hasReplaceMediaURLs {
				continue
			}
			if pendingEC && dropsEC(encodeEC, s.ECConnectorName()) {
				return fmt.Errorf("the %q step with %s=%s overwrites unconsumed descriptors from an earlier %q step with %s=%s",
					s.Name(), steps.ParamECConnector, s.ECConnectorName(), s.Name(), steps.ParamECConnector, encodeEC)
			}
			encodeEC = s.ECConnectorName()
			pendingEC = encodeEC == ec.NIXL
		case *steps.PrefillStep:
			if dropsEC(encodeEC, s.ECConnectorName()) {
				return handoffError(steps.ParamECConnector, steps.EncodeStepName, encodeEC, s.Name(), s.ECConnectorName())
			}
			pendingEC = false
			prefillKV = s.KVConnectorName()
		case *steps.DecodeStep:
			// Decode reads ec_transfer_params only when no prefill step ran.
			if prefillKV != "" && pendingEC {
				return fmt.Errorf("the %q step skips descriptors from an %q step with %s=%s after %q",
					s.Name(), steps.EncodeStepName, steps.ParamECConnector, encodeEC, steps.PrefillStepName)
			}
			if prefillKV == "" && dropsEC(encodeEC, s.ECConnectorName()) {
				return handoffError(steps.ParamECConnector, steps.EncodeStepName, encodeEC, s.Name(), s.ECConnectorName())
			}
			pendingEC = false
			if workerProtocol == config.WorkerProtocolGRPC && prefillKV == kv.NIXL && s.KVConnectorName() == kv.SGLang {
				return fmt.Errorf("worker_protocol=%s cannot use %s on %q after %s on %q: vLLM gRPC rejects the decode connector",
					workerProtocol, kv.SGLang, s.Name(), prefillKV, steps.PrefillStepName)
			}
			if dropsKV(prefillKV, s.KVConnectorName(), workerProtocol) {
				return handoffError(steps.ParamKVConnector, steps.PrefillStepName, prefillKV, s.Name(), s.KVConnectorName())
			}
		}
	}
	return nil
}

// dropsKV reports whether a decode connector drops what the prefill connector
// stored. kv-shared-storage stores nothing. kv-sglang forwards the response params
// kv-nixl stores on HTTP worker legs; vLLM gRPC legs reject kv-sglang. With the
// http worker protocol, a kv-sglang prefill loads with other decode connectors
// because that pairing selects passthrough for native /generate. On that pairing,
// chat, completions and vLLM generate requests get no KV handoff, and SGLang gRPC
// requests fail.
func dropsKV(prefill, decode, workerProtocol string) bool {
	switch prefill {
	case kv.NIXL:
		return decode != kv.NIXL && decode != kv.SGLang
	case kv.Offloading:
		return decode != kv.Offloading
	case kv.SGLang:
		return workerProtocol == config.WorkerProtocolGRPC && decode != kv.SGLang
	}
	return false
}

// dropsEC reports whether a consumer drops the encode connector's descriptors.
// Only ec-nixl produces any.
func dropsEC(encode, consumer string) bool {
	return encode == ec.NIXL && consumer != ec.NIXL
}

func handoffError(param, from, fromConnector, to, toConnector string) error {
	return fmt.Errorf("the %q step with %s=%s cannot use the transfer params of the %q step with %s=%s",
		to, param, toConnector, from, param, fromConnector)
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
