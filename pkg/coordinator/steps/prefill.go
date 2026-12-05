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
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"

	"github.com/go-logr/logr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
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
	if kvConn.Name() == kv.Mooncake && workerFormat == config.WorkerFormatTokens {
		return nil, fmt.Errorf("prefill: %s requires worker_format=passthrough", kv.Mooncake)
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

// ValidateRequest reports whether the connector can carry this request. The
// server runs it before scheduling so an unsupported request is rejected
// without a prefill round trip.
func (s *PrefillStep) ValidateRequest(reqCtx *pipeline.RequestContext) error {
	if s.kv.Name() != kv.Mooncake {
		return nil
	}
	return ValidateMooncakeRequest(reqCtx)
}

func (s *PrefillStep) Execute(ctx context.Context, reqCtx *pipeline.RequestContext) (err error) {
	if s.kv.Name() == kv.Mooncake {
		if err := ValidateMooncakeRequest(reqCtx); err != nil {
			return err
		}
		defer func() {
			if err != nil {
				pipeline.AbandonMooncakeHandoff(reqCtx)
			}
		}()
	}
	switch g := reqCtx.GRPC.(type) {
	case *pipeline.SGLangGRPCRequest:
		return s.executeSGLangGRPC(ctx, reqCtx, g)
	case *pipeline.VLLMGRPCRequest:
		return s.executeVLLMGRPC(ctx, reqCtx, g)
	}
	logger := log.FromContext(ctx).WithName(PrefillStepName)

	format := resolveFormat(s.workerFormat, reqCtx.OriginalPath)
	body, err := s.buildPrefillBody(ctx, reqCtx, format)
	if err != nil {
		return fmt.Errorf("prefill: %w", err)
	}

	bodyBytes, err := json.Marshal(body)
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
		body:     bodyBytes,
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

	reqCtx.KVTransferParams = coerceParamsMap(logger, prefillResp.KVTransferParams, "kv_transfer_params")
	cachedTokens, createdCacheTokens := usage.CacheCounts(prefillResp.Usage)
	recordPrefillOutcome(logger, reqCtx, s.kv.Name(), path, cachedTokens, createdCacheTokens)

	reqCtx.CaptureResponseHeaders(resp.Header)

	logger.V(logutil.DEFAULT).Info("complete")
	return nil
}

// recordPrefillOutcome logs a missing kv-nixl handoff and stores prefill's
// prompt-cache counts on reqCtx when decode will reuse prefill's KV blocks.
func recordPrefillOutcome(logger logr.Logger, reqCtx *pipeline.RequestContext, kvName, path string, cachedTokens, createdCacheTokens *int) {
	// kv-nixl always requests a remote-decode handoff, so missing
	// kv_transfer_params means decode will recompute the whole prompt. Older
	// engines (< v0.29.0) silently drop top-level transfer params on this route,
	// which is the most common cause. Empty params are not a failure for the
	// other connectors: kv-shared-storage carries no wire fields at all.
	decodeRecomputesPrompt := len(reqCtx.KVTransferParams) == 0 && kvName == kv.NIXL
	if decodeRecomputesPrompt {
		logger.Info("prefill returned no kv_transfer_params; decode will recompute the prompt",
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
