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

package steps

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"strings"

	"github.com/go-logr/logr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/common/usage"

	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/ec"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

const PrefillStepName = "prefill"

// EnableLoopback routes token completions through native SGLang prefill.
func EnableLoopback(steps []pipeline.Step) {
	for _, step := range steps {
		if prefill, ok := step.(*PrefillStep); ok {
			prefill.loopbackEnabled = true
		}
	}
}

func init() {
	pipeline.Register(PrefillStepName, NewPrefillStep)
}

type PrefillStep struct {
	loopbackEnabled bool
	workerFormat    string
	forwardTokenIDs bool
	gwClient        *gateway.Client
	kv              kv.Connector
	ec              ec.Connector
}

func NewPrefillStep(gwClient *gateway.Client, params map[string]any) (pipeline.Step, error) {
	if gwClient == nil {
		return nil, errors.New("prefill: gateway client is required")
	}
	if err := rejectUnknownParams(PrefillStepName, params, ParamForwardPromptTokenIDs, ParamKVConnector,
		ParamKVConnectorParams, ParamECConnector, config.ParamWorkerFormat, config.ParamUseOpenAIFormat); err != nil {
		return nil, err
	}
	workerFormat, err := parseWorkerFormat(params)
	if err != nil {
		return nil, fmt.Errorf("prefill: %w", err)
	}
	kvConn, err := buildKVConnector(params)
	if err != nil {
		return nil, fmt.Errorf("prefill: %w", err)
	}
	ecConn, err := buildECConnector(params)
	if err != nil {
		return nil, fmt.Errorf("prefill: %w", err)
	}
	forwardTokenIDs, _, err := paramBool(params, ParamForwardPromptTokenIDs)
	if err != nil {
		return nil, fmt.Errorf("prefill: %w", err)
	}
	if forwardTokenIDs && workerFormat == config.WorkerFormatTokens {
		return nil, fmt.Errorf("prefill: %s requires %s=%s (the tokens-in format sends the token IDs as token_ids)",
			ParamForwardPromptTokenIDs, config.ParamWorkerFormat, config.WorkerFormatPassthrough)
	}
	return &PrefillStep{
		workerFormat:    workerFormat,
		forwardTokenIDs: forwardTokenIDs,
		gwClient:        gwClient,
		kv:              kvConn,
		ec:              ecConn,
	}, nil
}

func (s *PrefillStep) Name() string { return PrefillStepName }

// KVConnectorName returns the resolved KV connector name.
func (s *PrefillStep) KVConnectorName() string { return s.kv.Name() }

// ECConnectorName returns the resolved EC connector name.
func (s *PrefillStep) ECConnectorName() string { return s.ec.Name() }

func (s *PrefillStep) Execute(ctx context.Context, reqCtx *pipeline.RequestContext) error {
	switch g := reqCtx.GRPC.(type) {
	case *pipeline.SGLangGRPCRequest:
		return s.executeSGLangGRPC(ctx, reqCtx, g)
	case *pipeline.VLLMGRPCRequest:
		return s.executeVLLMGRPC(ctx, reqCtx, g)
	}
	logger := log.FromContext(ctx).WithName(PrefillStepName)

	apiType := reqcommon.DetectAPIType(reqCtx.OriginalPath)
	if apiType == reqcommon.APITypeSGLangGenerate {
		return s.executeSGLangHTTP(ctx, logger, reqCtx, maps.Clone(reqCtx.Body))
	}
	if s.loopbackEnabled && apiType == reqcommon.APITypeCompletions && s.kv.Name() == kv.SGLang {
		// The native route sends headers before prefill waits for decode to join.
		body, err := sglangCompletionsPrefillBody(reqCtx)
		if err != nil {
			return err
		}
		return s.executeSGLangHTTP(ctx, logger, reqCtx, body)
	}
	format := resolveFormat(s.workerFormat, reqCtx.OriginalPath)
	body, spans, err := s.buildPrefillBody(ctx, reqCtx, format)
	if err != nil {
		return fmt.Errorf("prefill: %w", err)
	}

	bodySegments, err := reqcommon.MarshalRequestBodySegments(body)
	if err != nil {
		return fmt.Errorf("prefill: marshal: %w", err)
	}

	path := format.Path()
	logger.V(logutil.DEFAULT).Info("sending request", "path", path)

	headers := gatewayHeaders(reqCtx, gateway.PhasePrefill)
	if len(spans) > 0 {
		setMMPlaceholderSpans(logger, s.gwClient, headers, spans)
	}
	resp, err := postToGateway(withPrefillPreTokenizedPrompt(ctx, s.gwClient, reqCtx, body), logger, s.gwClient, gatewayRequest{
		logMsg:   "request body",
		step:     PrefillStepName,
		upstream: coordmetrics.UpstreamPrefill,
		path:     path,
		body:     bodySegments,
		headers:  headers,
	})
	if rerun := rerunOnCallFailure(ctx, s.gwClient, PrefillStepName, reqCtx, err); rerun != nil {
		return rerun
	}
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	var prefillResp prefillResponse
	if err := decodeWorkerMetadata(resp.Body, &prefillResp); err != nil {
		return fmt.Errorf("prefill: decode response: %w", err)
	}
	if s.kv.Name() == kv.NIXL && prefillResp.abortedWithoutHandoff() {
		logger.Info("worker finished prefill as abort without a KV handoff",
			"endpoint", routing.TakeRoutingHeaderValue(resp.Header, routing.PrefillEndpointHeader))
		return prefillAborted(reqCtx)
	}

	reqCtx.PeerTopology = resp.Header.Get(reqcommon.PeerTopologyHeaderKey)
	if reader, ok := s.kv.(kv.PrefillResponseReader); ok {
		if err := reader.ReadPrefillResponse(reqCtx, resp.Header); err != nil {
			return fmt.Errorf("prefill: %w", err)
		}
	}

	reqCtx.KVTransferParams = coerceParamsMap(logger, prefillResp.KVTransferParams, reqcommon.FieldKVTransferParams)
	reqCtx.PrefillRan = true
	// A re-run of this step must not keep the counts of the earlier attempt.
	reqCtx.PrefillCachedTokens = nil
	reqCtx.PrefillCreatedCacheTokens = nil
	cachedTokens, createdCacheTokens := usage.CacheCounts(prefillResp.Usage)
	recordPrefillOutcome(logger, reqCtx, s.kv.Name(), path, cachedTokens, createdCacheTokens)

	reqCtx.CaptureResponseHeaders(resp.Header)

	logger.V(logutil.DEFAULT).Info("complete")
	return nil
}

// SGLang samples the first token on prefill. Mirror the completions adapter's
// split between GenerateReqInput and SamplingParams, which rejects unknown keys.
func sglangCompletionsPrefillBody(reqCtx *pipeline.RequestContext) (map[string]any, error) {
	src := reqCtx.Body
	body := map[string]any{reqcommon.FieldInputIDs: src[reqcommon.FieldPrompt]}
	if len(reqCtx.TokenIDs) > 0 {
		body[reqcommon.FieldInputIDs] = reqCtx.TokenIDs
	}
	copyPrefillCacheFields(body, src)
	for _, key := range []string{"rid", "lora_path", reqcommon.FieldModel, "custom_logit_processor", "extra_key", "session_id"} {
		if value, ok := src[key]; ok {
			body[key] = value
		}
	}
	// Parallel choices reuse the same bootstrap room on the worker.
	if value, ok := reqcommon.FieldValue(src, reqcommon.FieldN); ok {
		if n, err := reqcommon.NonNegativeInt(value); err != nil || n != 1 {
			return nil, fmt.Errorf("prefill: SGLang completions require n=1: %w", pipeline.ErrBadRequest)
		}
	}

	// Decode's OpenAI adapter ignores nested sampling_params and supplies
	// explicit defaults that override worker preferences. Only the one-token
	// minimum falls back to a nested value when min_tokens is absent.
	minimum, hasMinimum := reqcommon.FieldValue(src, reqcommon.FieldMinTokens)
	if value, ok := src[reqcommon.FieldSamplingParams]; ok {
		params, ok := value.(map[string]any)
		if !ok || params == nil {
			return nil, fmt.Errorf("prefill: sampling_params must be an object: %w", pipeline.ErrBadRequest)
		}
		if !hasMinimum {
			minimum, hasMinimum = reqcommon.FieldValue(params, "min_new_tokens")
		}
	}
	sampling := map[string]any{
		"temperature": 1.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0,
		"presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0,
		"no_stop_trim": false, "ignore_eos": false, "skip_special_tokens": true,
		"stop": nil, "stop_token_ids": nil, "stop_regex": nil, "logit_bias": nil,
		"regex": nil, "json_schema": nil, "ebnf": nil, "custom_params": nil,
	}
	for key := range sampling {
		if value, ok := src[key]; ok {
			sampling[key] = value
		}
	}
	if tag, ok := src["structural_tag"]; ok {
		sampling["structural_tag"] = tag
	}
	sampling[reqcommon.FieldN] = 1
	sampling["sampling_seed"] = src["seed"]
	minTokens := 0
	if hasMinimum {
		n, err := reqcommon.NonNegativeInt(minimum)
		if err != nil {
			return nil, fmt.Errorf("prefill: invalid minimum token count: %w", pipeline.ErrBadRequest)
		}
		minTokens = min(n, 1)
	}
	sampling["min_new_tokens"] = minTokens
	if raw, ok := src[reqcommon.FieldResponseFormat].(json.RawMessage); ok {
		var format struct {
			Type       string `json:"type"`
			JSONSchema struct {
				Schema json.RawMessage `json:"schema"`
			} `json:"json_schema"`
		}
		if err := json.Unmarshal(raw, &format); err != nil {
			return nil, fmt.Errorf("prefill: invalid response_format: %w", pipeline.ErrBadRequest)
		}
		switch format.Type {
		case "json_schema":
			if len(format.JSONSchema.Schema) == 0 || string(format.JSONSchema.Schema) == "null" {
				return nil, fmt.Errorf("prefill: missing response_format.json_schema.schema: %w", pipeline.ErrBadRequest)
			}
			sampling["json_schema"] = string(format.JSONSchema.Schema)
		case "json_object":
			sampling["json_schema"] = `{"type":"object"}`
		case "structural_tag":
			sampling["structural_tag"] = string(raw)
		}
	}
	if count := src[reqcommon.FieldLogprobs]; count != nil {
		if raw, ok := count.(json.RawMessage); !ok || string(raw) != "null" {
			body["return_logprob"] = true
			body["top_logprobs_num"] = count
			body["return_text_in_logprobs"] = true
		}
	}
	sampling[reqcommon.FieldMaxNewTokens] = 1
	body[reqcommon.FieldSamplingParams] = sampling
	return body, nil
}

func (s *PrefillStep) executeSGLangHTTP(ctx context.Context, logger logr.Logger, reqCtx *pipeline.RequestContext, body map[string]any) error {
	if s.kv.Name() != kv.SGLang {
		return fmt.Errorf("prefill: SGLang HTTP Generate requires %s connector, got %s", kv.SGLang, s.kv.Name())
	}

	params := s.kv.PreparePrefillKVParams(ctx, reqCtx)
	maps.Copy(body, params)
	// The selected prefill host is available in the response headers. The
	// prefill worker registers its rank with its own bootstrap server.
	body[reqcommon.FieldBootstrapHost] = "127.0.0.1"
	body[reqcommon.FieldStream] = true
	segments, err := reqcommon.MarshalRequestBodySegments(body)
	if err != nil {
		return fmt.Errorf("prefill: marshal: %w", err)
	}

	prefillCtx, cancelPrefill := context.WithCancel(context.WithoutCancel(ctx))
	stopAfter := context.AfterFunc(ctx, cancelPrefill)
	ps := pipeline.NewSGLangPrefillStream(cancelPrefill, stopAfter)
	started := false
	defer func() {
		if !started {
			ps.Close()
		}
	}()

	call := coordmetrics.StartUpstreamCall(coordmetrics.UpstreamPrefill)
	//nolint:bodyclose // the drain goroutine below owns the response body
	resp, err := s.gwClient.PostStreaming(prefillCtx, reqcommon.PathSGLangGenerate, segments, gatewayHeaders(reqCtx, gateway.PhasePrefill))
	call.Done(ctx)
	if err != nil {
		if resp != nil {
			_ = resp.Body.Close()
		}
		return fmt.Errorf("prefill: request: %w", err)
	}
	if err := checkStatus(PrefillStepName, resp); err != nil {
		_ = resp.Body.Close()
		return err
	}
	endpoint := strings.TrimSpace(routing.TakeRoutingHeaderValue(resp.Header, routing.PrefillEndpointHeader))
	if endpoint == "" {
		_ = resp.Body.Close()
		return fmt.Errorf("prefill: response missing %s header", routing.PrefillEndpointHeader)
	}
	params[reqcommon.FieldBootstrapHost] = routing.ExtractHost(endpoint)
	if rank, ok := routing.ParseDataParallelRank(routing.TakeRoutingHeaderValue(resp.Header, routing.PrefillDataParallelRankHeader)); ok {
		params[reqcommon.FieldDisaggPrefillDPRank] = rank
	}
	reqCtx.KVTransferParams = params
	reqCtx.PeerTopology = resp.Header.Get(reqcommon.PeerTopologyHeaderKey)
	reqCtx.CaptureResponseHeaders(resp.Header)

	reqCtx.SGLangHTTPPrefillStream = ps
	reqCtx.PrefillRan = true
	started = true
	go func() {
		defer ps.MarkDone()
		defer ps.Close()
		defer resp.Body.Close()
		if err := drainSGLangPrefill(resp.Body); err != nil && prefillCtx.Err() == nil {
			logger.Error(err, "reading SGLang prefill stream")
			var upstream *pipeline.UpstreamError
			if !errors.As(err, &upstream) {
				upstream = &pipeline.UpstreamError{Step: PrefillStepName}
			}
			ps.Fail(upstream, "", "", "")
		}
	}()
	return nil
}

func drainSGLangPrefill(body io.Reader) error {
	// Prompt logprobs can occupy a single event. Allow up to the gateway's response limit.
	scanner := bufio.NewScanner(body)
	scanner.Buffer(nil, reqcommon.MaxPrefillResponseBytes)
	for scanner.Scan() {
		payload, ok := reqcommon.SSEDataPayload(scanner.Bytes())
		if !ok {
			continue
		}
		if reqcommon.SSEIsDone(payload) {
			_, err := io.Copy(io.Discard, body)
			return err
		}
		status := reqcommon.SSEPayloadErrorStatus(payload)
		if status == 0 {
			status = reqcommon.SGLangGenerateAbortStatus(scanner.Bytes())
		}
		if status != 0 {
			return &pipeline.UpstreamError{Step: PrefillStepName, StatusCode: status}
		}
	}
	if err := scanner.Err(); err != nil {
		var tooLarge *http.MaxBytesError
		if errors.Is(err, bufio.ErrTooLong) || errors.As(err, &tooLarge) {
			return fmt.Errorf("SGLang prefill stream exceeds %d-byte limit: %w", reqcommon.MaxPrefillResponseBytes, err)
		}
		return err
	}
	return errors.New("SGLang prefill stream ended before [DONE]")
}

// recordPrefillOutcome logs a missing kv-nixl handoff and stores prefill's
// prompt-cache counts on reqCtx when decode will reuse prefill's KV blocks.
func recordPrefillOutcome(logger logr.Logger, reqCtx *pipeline.RequestContext, kvName, path string, cachedTokens, createdCacheTokens *int) {
	// kv-nixl always requests a remote-decode handoff, so missing
	// kv_transfer_params.remote_block_ids means decode will recompute the whole prompt. Older
	// engines (< v0.29.0) silently drop top-level transfer params on this route,
	// which is the most common cause. Empty params are not a failure for the
	// other connectors: kv-shared-storage carries no wire fields at all.
	decodeRecomputesPrompt := kvName == kv.NIXL && !reqcommon.NIXLHasRemoteBlockIDs(reqCtx.KVTransferParams)
	if decodeRecomputesPrompt {
		logger.Info("prefill returned no kv_transfer_params.remote_block_ids; decode will recompute the prompt",
			"kvConnector", kvName, "path", path)
	}
	// Only a prefill response that measured the prompt cache, for a request
	// whose blocks decode will reuse, can correct the counts decode reports;
	// see RequestContext.PrefillCachedTokens for what the two states mean.
	if cachedTokens != nil && !decodeRecomputesPrompt {
		reqCtx.PrefillCachedTokens = cachedTokens
	}
	if createdCacheTokens != nil && !decodeRecomputesPrompt {
		reqCtx.PrefillCreatedCacheTokens = createdCacheTokens
	}
}

func (s *PrefillStep) buildPrefillBody(ctx context.Context, reqCtx *pipeline.RequestContext, format reqcommon.APIType) (map[string]any, []reqcommon.MMPlaceholderSpan, error) {
	ecParams, err := s.ec.PreparePrefillECParams(ctx, reqCtx)
	if err != nil {
		return nil, nil, err
	}
	kvParams := s.kv.PreparePrefillKVParams(ctx, reqCtx)

	switch format {
	case reqcommon.APITypeChatCompletions, reqcommon.APITypeResponses, reqcommon.APITypeMessages:
		body := maps.Clone(reqCtx.Body)
		reqcommon.CapSingleToken(body, format)
		if sendsPromptTokenIDs(s.forwardTokenIDs, reqCtx, format) {
			kvParams[reqcommon.FieldPromptTokenIDs] = reqCtx.TokenIDs
		}
		body[reqcommon.FieldKVTransferParams] = kvParams
		if len(ecParams) > 0 {
			body[reqcommon.FieldECTransferParams] = ecParams
		}
		return body, nil, nil

	case reqcommon.APITypeCompletions:
		prompt := reqCtx.Body["prompt"]
		if len(reqCtx.TokenIDs) > 0 {
			prompt = reqCtx.TokenIDs
		}
		body := map[string]any{
			"request_id":                    reqCtx.RequestID,
			"model":                         reqCtx.Model,
			"prompt":                        prompt,
			reqcommon.FieldKVTransferParams: kvParams,
		}
		copyPrefillCacheFields(body, reqCtx.Body)
		copyCompletionsPromptFields(body, reqCtx.Body)
		// Rendered IDs already include the suffix. vLLM rejects suffix with a token prompt.
		if suffix, ok := reqCtx.Body[reqcommon.FieldSuffix]; ok && len(reqCtx.TokenIDs) == 0 {
			body[reqcommon.FieldSuffix] = suffix
		}
		reqcommon.CapSingleToken(body, format)
		// Completions never carries multimodal entries (see render.executeCompletions).
		if len(ecParams) > 0 {
			body[reqcommon.FieldECTransferParams] = ecParams
		}
		return body, nil, nil

	case reqcommon.APITypeVLLMGenerate:
		body := map[string]any{
			"request_id":                    reqCtx.RequestID,
			"token_ids":                     reqCtx.TokenIDs,
			"model":                         reqCtx.Model,
			reqcommon.FieldKVTransferParams: kvParams,
		}
		if len(reqCtx.TokenIDs) == 0 && reqcommon.DetectAPIType(reqCtx.OriginalPath) == reqcommon.APITypeVLLMGenerate {
			copyGeneratePromptFields(body, reqCtx.Body)
		}
		copyPrefillCacheFields(body, reqCtx.Body)
		reqcommon.CapSingleToken(body, format)
		spans, err := s.applyGenerateMMInputs(ctx, reqCtx, ecParams, body)
		if err != nil {
			return nil, nil, err
		}
		if len(ecParams) > 0 {
			body[reqcommon.FieldECTransferParams] = ecParams
		}
		return body, spans, nil

	default:
		// resolveFormat above never returns anything but the formats handled
		// here, so this case is unreachable unless resolveFormat's contract
		// changes.
		return nil, nil, unreachableFormatError(format)
	}
}

// applyGenerateMMInputs sets the multimodal input on a generate prefill body:
// features when the entries carry tensors, or when the tensors were omitted but
// every entry has mm_metadata and EC coverage. An original Generate request can
// also preserve content_parts: current vLLM leaves feature ranges expanded and
// processes the raw parts after the last range. A generated payload that cannot
// use features falls back to content_parts with collapsed token_ids and returns
// their placeholder spans for routing.
func (s *PrefillStep) applyGenerateMMInputs(ctx context.Context, reqCtx *pipeline.RequestContext, ecParams map[string]any, body map[string]any) ([]reqcommon.MMPlaceholderSpan, error) {
	entries := reqCtx.MultimodalEntries
	originalGenerate := reqcommon.DetectAPIType(reqCtx.OriginalPath) == reqcommon.APITypeVLLMGenerate
	if reqCtx.MMPayload == "" {
		// The only consumer of the per-entry mm_metadata/kwargs_data choice;
		// see buildPrefillMMFeatures. A text-only request omits features
		// entirely.
		features, hasFeatures := reqCtx.Body["features"]
		if originalGenerate && hasFeatures {
			body["features"] = features
		} else if features := buildPrefillMMFeatures(entries, ecParams); features != nil {
			body["features"] = features
		}
		if originalGenerate {
			copyGenerateContentParts(body, reqCtx.Body)
		}
		return nil, nil
	}
	withMetadata, err := entriesWithECMetadata(entries, ecParams)
	if err == nil {
		body["features"] = buildPrefillMMFeatures(withMetadata, ecParams)
		return nil, nil
	}
	log.FromContext(ctx).WithName(PrefillStepName).V(logutil.DEFAULT).Info(
		"cannot send features with mm_metadata; sending media as content_parts", "reason", err.Error())
	tokenIDs, spans, err := collapsePlaceholders(reqCtx.TokenIDs, entries)
	if err != nil {
		return nil, err
	}
	parts, err := generateContentParts(reqCtx)
	if err != nil {
		return nil, err
	}
	body["token_ids"] = tokenIDs
	body["content_parts"] = parts
	return spans, nil
}

type prefillResponse struct {
	// KVTransferParams is decoded as any (not map[string]any) so a non-object
	// value does not fail the decode; coerceParamsMap coerces it.
	KVTransferParams any `json:"kv_transfer_params"`
	// Usage is decoded as any for the same reason, and is read by
	// usage.CachedTokens.
	Usage any `json:"usage"`
	// Choices is decoded as any for the same reason, and is read by
	// abortedWithoutHandoff.
	Choices any `json:"choices"`
}

// abortedWithoutHandoff reports whether a choice finished as abort and the
// response has no kv_transfer_params.remote_block_ids. vLLM answers HTTP 200
// for a request it finished as abort, such as one still running at its shutdown
// deadline. Responses and Messages bodies do not report the abort.
func (r prefillResponse) abortedWithoutHandoff() bool {
	if params, _ := r.KVTransferParams.(map[string]any); reqcommon.NIXLHasRemoteBlockIDs(params) {
		return false
	}
	choices, _ := r.Choices.([]any)
	for _, c := range choices {
		if choice, ok := c.(map[string]any); ok && choice[reqcommon.FieldFinishReason] == finishReasonAbort {
			return true
		}
	}
	return false
}

// prefillAborted returns the error for a prefill that the worker finished as
// abort without a KV handoff. While the request has a re-run left, the pipeline
// starts again from encode, or from prefill when encode did not run: the worker
// may have loaded the encoder output, and an encoder is free to drop it after
// that. Without a re-run left, the client gets 503. The cause carries 503, not
// the worker's 200, so the error metrics count an upstream failure.
func prefillAborted(reqCtx *pipeline.RequestContext) error {
	cause := fmt.Errorf("request finished as abort: %w",
		&pipeline.UpstreamError{Step: PrefillStepName, StatusCode: http.StatusServiceUnavailable})
	if reqCtx.CanRerunStep() {
		from, _ := rerunFrom(PrefillStepName, reqCtx.PrefillRan, reqCtx.EncodeFanout > 0)
		return &pipeline.StepRerunError{Step: PrefillStepName, From: from, Cause: cause}
	}
	return fmt.Errorf("prefill: %w", cause)
}

// copyPrefillCacheFields copies the client fields a fresh prefill body needs:
// vLLM salts the prompt's first block hash with cache_salt, so dropping it lets
// unsalted requests reuse the salted prefix, and priority orders the prefill in
// the engine scheduler.
func copyPrefillCacheFields(dst, src map[string]any) {
	for _, field := range []string{reqcommon.FieldCacheSalt, reqcommon.FieldPriority} {
		if v, ok := src[field]; ok {
			dst[field] = v
		}
	}
}

// copyCompletionsPromptFields copies the client fields vLLM uses to turn a
// completions request into prompt tokens. Decode forwards the client body, so a
// prefill without them computes KV for a different token sequence than the one
// decode pulls it for.
//
// truncate_prompt_tokens -1 is the exception. vLLM v0.16 through v0.31 resolve
// it to max_model_len - max_tokens, and prefill runs with max_tokens 1, so
// forwarding it would keep more of an over-long prompt on prefill than decode
// keeps, and decode would silently pull KV for other tokens. Without it, an
// over-long prompt fails at prefill instead. A render step has already
// truncated the prompt with the client's max_tokens, so prefill needs no
// truncation then.
func copyCompletionsPromptFields(dst, src map[string]any) {
	for _, field := range []string{reqcommon.FieldTruncatePromptTokens, reqcommon.FieldTruncationSide, reqcommon.FieldAddSpecialTokens, reqcommon.FieldPromptEmbeds} {
		if v, ok := src[field]; ok {
			dst[field] = v
		}
	}
	if v, _ := reqcommon.FieldValue(src, reqcommon.FieldTruncatePromptTokens); isMinusOne(v) {
		delete(dst, reqcommon.FieldTruncatePromptTokens)
	}
}

// copyGeneratePromptFields copies the client's generate prompt fields. Render
// is the only step that sets RequestContext.TokenIDs and MultimodalEntries for
// generate; without it, prefill sends the prompt fields decode forwards so its
// KV matches.
func copyGeneratePromptFields(dst, src map[string]any) {
	for _, field := range []string{"token_ids", "features"} {
		if v, ok := src[field]; ok {
			dst[field] = v
		}
	}
	copyGenerateContentParts(dst, src)
}

// copyGenerateContentParts copies the client's raw content parts and the
// processor overrides vLLM applies while parsing them.
func copyGenerateContentParts(dst, src map[string]any) {
	parts, ok := src["content_parts"]
	if !ok {
		return
	}
	dst["content_parts"] = parts
	for _, field := range []string{reqcommon.FieldMMProcessorKwargs, reqcommon.FieldMediaIOKwargs} {
		if v, ok := src[field]; ok {
			dst[field] = v
		}
	}
}

// isMinusOne reports whether v is the JSON number -1, decoded as float64 or
// json.Number.
func isMinusOne(v any) bool {
	switch n := v.(type) {
	case float64:
		return n == -1
	case json.Number:
		f, err := n.Float64()
		return err == nil && f == -1
	}
	return false
}
