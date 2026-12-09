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

func init() {
	pipeline.Register(PrefillStepName, NewPrefillStep)
}

type PrefillStep struct {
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
	if apiType == reqcommon.APITypeCompletions && s.kv.Name() == kv.SGLang {
		// The native route sends headers before prefill waits for decode to join.
		prompt := reqCtx.Body[reqcommon.FieldPrompt]
		field := reqcommon.FieldInputIDs
		if len(reqCtx.TokenIDs) > 0 {
			prompt = reqCtx.TokenIDs
		} else if reqcommon.IsExternalTextRoute(reqcommon.APITypeCompletions, prompt) {
			field = reqcommon.FieldText
		}
		body := map[string]any{field: prompt}
		copyPrefillCacheFields(body, reqCtx.Body)
		for _, key := range []string{"rid", "lora_path", reqcommon.FieldModel} {
			if value, ok := reqCtx.Body[key]; ok {
				body[key] = value
			}
		}
		var sampling map[string]json.RawMessage
		if value, ok := reqCtx.Body[reqcommon.FieldSamplingParams]; ok {
			wire, err := json.Marshal(value)
			if err != nil {
				return fmt.Errorf("prefill: marshal sampling params: %w", err)
			}
			if err := json.Unmarshal(wire, &sampling); err != nil {
				return fmt.Errorf("prefill: decode sampling params: %w", err)
			}
		}
		if sampling == nil {
			sampling = make(map[string]json.RawMessage)
		}
		sampling[reqcommon.FieldMaxNewTokens] = json.RawMessage("1")
		delete(sampling, "min_new_tokens")
		body[reqcommon.FieldSamplingParams] = sampling
		return s.executeSGLangHTTP(ctx, logger, reqCtx, body)
	}
	format := resolveFormat(s.workerFormat, reqCtx.OriginalPath)
	body, err := s.buildPrefillBody(ctx, reqCtx, format)
	if err != nil {
		return fmt.Errorf("prefill: %w", err)
	}

	bodySegments, err := reqcommon.MarshalRequestBodySegments(body)
	if err != nil {
		return fmt.Errorf("prefill: marshal: %w", err)
	}

	path := format.Path()
	logger.V(logutil.DEFAULT).Info("sending request", "path", path)

	resp, err := postToGateway(ctx, logger, s.gwClient, gatewayRequest{
		logMsg:   "request body",
		step:     PrefillStepName,
		upstream: coordmetrics.UpstreamPrefill,
		path:     path,
		body:     bodySegments,
		headers:  gatewayHeaders(reqCtx, gateway.PhasePrefill),
	})
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	reqCtx.PeerTopology = resp.Header.Get(reqcommon.PeerTopologyHeaderKey)
	if reader, ok := s.kv.(kv.PrefillResponseReader); ok {
		if err := reader.ReadPrefillResponse(reqCtx, resp.Header); err != nil {
			return fmt.Errorf("prefill: %w", err)
		}
	}

	var prefillResp prefillResponse
	if err := json.NewDecoder(resp.Body).Decode(&prefillResp); err != nil {
		return fmt.Errorf("prefill: decode response: %w", err)
	}

	reqCtx.KVTransferParams = coerceParamsMap(logger, prefillResp.KVTransferParams, reqcommon.FieldKVTransferParams)
	cachedTokens, createdCacheTokens := usage.CacheCounts(prefillResp.Usage)
	recordPrefillOutcome(logger, reqCtx, s.kv.Name(), path, cachedTokens, createdCacheTokens)

	reqCtx.CaptureResponseHeaders(resp.Header)

	logger.V(logutil.DEFAULT).Info("complete")
	return nil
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
	wire, err := reqcommon.MarshalRequestBody(body)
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
	resp, err := s.gwClient.PostStreaming(prefillCtx, reqcommon.PathSGLangGenerate, wire, gatewayHeaders(reqCtx, gateway.PhasePrefill))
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
	started = true
	go func() {
		defer ps.MarkDone()
		defer ps.Close()
		defer resp.Body.Close()
		if err := drainSGLangPrefill(resp.Body); err != nil && prefillCtx.Err() == nil {
			logger.Error(err, "reading SGLang prefill stream")
			ps.Fail(&pipeline.UpstreamError{Step: PrefillStepName}, "", "", "")
		}
	}()
	return nil
}

func drainSGLangPrefill(body io.Reader) error {
	const maxLineBytes = 1 << 20
	scanner := bufio.NewScanner(body)
	scanner.Buffer(nil, maxLineBytes)
	for scanner.Scan() {
		payload, ok := reqcommon.SSEDataPayload(scanner.Bytes())
		if !ok {
			continue
		}
		if strings.TrimSpace(string(payload)) == "[DONE]" {
			_, err := io.Copy(io.Discard, body)
			return err
		}
		if reqcommon.SSEPayloadErrorStatus(payload) != 0 {
			return errors.New("SGLang prefill returned an SSE error")
		}
	}
	if err := scanner.Err(); err != nil {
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
	decodeRecomputesPrompt := kvName == kv.NIXL && !kv.NIXLHasRemoteBlockIDs(reqCtx.KVTransferParams)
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

func (s *PrefillStep) buildPrefillBody(ctx context.Context, reqCtx *pipeline.RequestContext, format reqcommon.APIType) (map[string]any, error) {
	ecParams, err := s.ec.PreparePrefillECParams(ctx, reqCtx)
	if err != nil {
		return nil, err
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
		return body, nil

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
		reqcommon.CapSingleToken(body, format)
		// Completions never carries multimodal entries (see render.executeCompletions).
		if len(ecParams) > 0 {
			body[reqcommon.FieldECTransferParams] = ecParams
		}
		return body, nil

	case reqcommon.APITypeVLLMGenerate:
		body := map[string]any{
			"request_id":                    reqCtx.RequestID,
			"token_ids":                     reqCtx.TokenIDs,
			"model":                         reqCtx.Model,
			reqcommon.FieldKVTransferParams: kvParams,
		}
		copyPrefillCacheFields(body, reqCtx.Body)
		reqcommon.CapSingleToken(body, format)
		if err := s.applyGenerateMMInputs(ctx, reqCtx, ecParams, body); err != nil {
			return nil, err
		}
		if len(ecParams) > 0 {
			body[reqcommon.FieldECTransferParams] = ecParams
		}
		return body, nil

	default:
		// resolveFormat above never returns anything but the formats handled
		// here, so this case is unreachable unless resolveFormat's contract
		// changes.
		return nil, unreachableFormatError(format)
	}
}

// applyGenerateMMInputs sets the multimodal input on a generate prefill body:
// features when the entries carry tensors, or when the tensors were omitted but
// every entry has mm_metadata and EC coverage; otherwise the client's media as
// content_parts with the collapsed token_ids. The two forms are exclusive on
// the wire; see docs/communication.md stage 5.
func (s *PrefillStep) applyGenerateMMInputs(ctx context.Context, reqCtx *pipeline.RequestContext, ecParams map[string]any, body map[string]any) error {
	entries := reqCtx.MultimodalEntries
	if reqCtx.MMPayload == "" {
		// The only consumer of the per-entry mm_metadata/kwargs_data choice;
		// see buildPrefillMMFeatures. A text-only request omits features
		// entirely.
		if features := buildPrefillMMFeatures(entries, ecParams); features != nil {
			body["features"] = features
		}
		return nil
	}
	withMetadata, err := entriesWithECMetadata(entries, ecParams)
	if err == nil {
		body["features"] = buildPrefillMMFeatures(withMetadata, ecParams)
		return nil
	}
	log.FromContext(ctx).WithName(PrefillStepName).V(logutil.DEFAULT).Info(
		"cannot send features with mm_metadata; sending media as content_parts", "reason", err.Error())
	tokenIDs, err := collapsePlaceholders(reqCtx.TokenIDs, entries)
	if err != nil {
		return err
	}
	parts, err := generateContentParts(reqCtx)
	if err != nil {
		return err
	}
	body["token_ids"] = tokenIDs
	body["content_parts"] = parts
	return nil
}

type prefillResponse struct {
	// KVTransferParams is decoded as any (not map[string]any) so a non-object
	// value does not fail the decode; coerceParamsMap coerces it.
	KVTransferParams any `json:"kv_transfer_params"`
	// Usage is decoded as any for the same reason, and is read by
	// usage.CachedTokens.
	Usage any `json:"usage"`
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
