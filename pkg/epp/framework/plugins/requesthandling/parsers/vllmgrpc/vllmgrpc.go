/*
Copyright 2025 The Kubernetes Authors.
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

package vllmgrpc

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/go-logr/logr"
	"google.golang.org/protobuf/proto"
	"sigs.k8s.io/controller-runtime/pkg/log"
	v1 "sigs.k8s.io/gateway-api-inference-extension/api/v1"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers"
	pb "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllmgrpc/api/gen"
)

const (
	// VllmGRPCParserType is the plugin type for the vllm.grpc.engine.VllmEngine parser.
	//
	// Deprecated: Use vllminference-parser (vllm.Inference) instead.
	VllmGRPCParserType = "vllmgrpc-parser"

	vllmGeneratePath = "vllm.grpc.engine.VllmEngine/Generate"
	vllmEmbedPath    = "vllm.grpc.engine.VllmEngine/Embed"
)

// compile-time type validation
var _ fwkrh.Parser = &VllmGRPCParser{}

// VllmGRPCParser implements the fwkrh.Parser interface for vLLM gRPC.
type VllmGRPCParser struct {
	typedName fwkplugin.TypedName
}

// NewVllmGRPCParser creates a new VllmGRPCParser.
func NewVllmGRPCParser() *VllmGRPCParser {
	return &VllmGRPCParser{
		typedName: fwkplugin.TypedName{
			Type: VllmGRPCParserType,
			Name: VllmGRPCParserType,
		},
	}
}

// VllmGRPCParserPluginFactory constructs a VllmGRPCParser plugin instance.
//
// Deprecated: Use vllminference.VllmInferenceParserPluginFactory instead.
func VllmGRPCParserPluginFactory(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	return NewVllmGRPCParser().WithName(name), nil
}

func (p *VllmGRPCParser) WithName(name string) *VllmGRPCParser {
	p.typedName.Name = name
	return p
}

// TypedName returns the type and name tuple of this plugin instance.
func (p *VllmGRPCParser) TypedName() fwkplugin.TypedName {
	return p.typedName
}

func (p *VllmGRPCParser) Claims() fwkrh.Claims {
	return fwkrh.Claims{
		Paths: []string{
			vllmGeneratePath,
			vllmEmbedPath,
		},
		Protocols: []v1.AppProtocol{v1.AppProtocolH2C},
	}
}

// ParseRequest parses the gRPC request body and headers and returns an InferenceRequestBody.
func (p *VllmGRPCParser) ParseRequest(ctx context.Context, body []byte, headers map[string]string) (*fwkrh.ParseResult, error) {
	logger := log.FromContext(ctx)

	parsedPayload, err := grpcframe.ParsePayload(body)
	if err != nil {
		return nil, errors.New("invalid or unsupported gRPC payload")
	}

	path := headers[parsers.MethodPathKey]
	switch {
	case strings.HasSuffix(path, vllmEmbedPath):
		var req pb.EmbedRequest
		if err := proto.Unmarshal(parsedPayload, &req); err != nil {
			return nil, fmt.Errorf("unmarshaling EmbedRequest: %w", err)
		}
		extractedBody, err := convertEmbedToInferenceRequestBody(&req)
		if err != nil {
			return nil, err
		}
		logger.V(logutil.TRACE).Info("parsed EmbedRequest")
		return &fwkrh.ParseResult{Body: extractedBody, SkipResponseProcessing: false}, nil

	case strings.HasSuffix(path, vllmGeneratePath):
		var req pb.GenerateRequest
		if err := proto.Unmarshal(parsedPayload, &req); err != nil {
			return nil, fmt.Errorf("unmarshaling GenerateRequest: %w", err)
		}
		extractedBody, err := convertToInferenceRequestBody(&req, logger)
		if err != nil {
			return nil, err
		}
		logger.V(logutil.TRACE).Info("parsed GenerateRequest")
		return &fwkrh.ParseResult{Body: extractedBody, SkipResponseProcessing: false}, nil

	default:
		logger.V(logutil.TRACE).Info("unsupported gRPC path, skipping", "path", headers[parsers.MethodPathKey])
		return &fwkrh.ParseResult{
			Body: &fwkrequest.InferenceRequestBody{
				Payload: fwkrequest.RawPayload(body),
			},
			SkipResponseProcessing: true,
		}, nil
	}
}

// ParseResponse parses the response body and returns a ParsedResponse
func (p *VllmGRPCParser) ParseResponse(ctx context.Context, body []byte, headers map[string]string, endofStream bool) (*fwkrh.ParsedResponse, error) {
	logger := log.FromContext(ctx)

	// The handler calls the parser once more with an empty body when a gRPC
	// stream ends on its trailer. There is no frame to read, so report no usage
	// rather than a parse error that would be logged on every completed stream.
	if len(body) == 0 {
		return &fwkrh.ParsedResponse{}, nil
	}

	resp := &pb.GenerateResponse{}

	// Try to parse as GenerateResponse first. If it fails or the response field is nil,
	// try to parse as EmbedResponse.
	if err := toGenerateResponse(body, resp); err != nil || resp.Response == nil {
		embedResp := &pb.EmbedResponse{}
		if err := toEmbedResponse(body, embedResp); err == nil && (len(embedResp.Embedding) > 0 || embedResp.PromptTokens > 0) {
			logger.V(logutil.DEBUG).Info("parsed EmbedResponse", "promptTokens", embedResp.PromptTokens)
			result := &fwkrh.ParsedResponse{}
			if embedResp.PromptTokens > 0 {
				result.Usage = &fwkrequest.Usage{
					PromptTokens:     int(embedResp.PromptTokens),
					CompletionTokens: 0,
					TotalTokens:      int(embedResp.PromptTokens),
				}
			}
			return result, nil
		}
		return nil, fmt.Errorf("failed to parse gRPC response payload as GenerateResponse or EmbedResponse: %w", err)
	}

	result := &fwkrh.ParsedResponse{}

	switch v := resp.Response.(type) {
	case *pb.GenerateResponse_Chunk:
		logger.V(logutil.DEBUG).Info("parsed GenerateResponse_Chunk", "tokenLength", len(v.Chunk.TokenIds))
		// Only populate Usage if the chunk actually contains token data.
		// Streaming chunks often leave this empty until the final chunk.
		promptToken, completionToken, cachedToken := int(v.Chunk.PromptTokens), int(v.Chunk.CompletionTokens), int(v.Chunk.CachedTokens)
		if promptToken > 0 || completionToken > 0 {
			result.Usage = parsers.NewUsage(promptToken, completionToken, cachedToken)
		}

	case *pb.GenerateResponse_Complete:
		logger.V(logutil.DEBUG).Info("parsed GenerateResponse_Complete", "finishReason", v.Complete.FinishReason)
		// Populate Usage for complete, non-streaming responses.
		promptToken, completionToken, cachedToken := int(v.Complete.PromptTokens), int(v.Complete.CompletionTokens), int(v.Complete.CachedTokens)
		if promptToken > 0 || completionToken > 0 {
			result.Usage = parsers.NewUsage(promptToken, completionToken, cachedToken)
		}

	default:
		return nil, errors.New("unrecognized response type in GenerateResponse")
	}

	return result, nil
}

func toGenerateResponse(payload []byte, resp *pb.GenerateResponse) error {
	parsedPayload, err := grpcframe.ParsePayload(payload)
	if err != nil {
		return err
	}
	return proto.Unmarshal(parsedPayload, resp)
}

func convertToInferenceRequestBody(pbReq *pb.GenerateRequest, logger logr.Logger) (*fwkrequest.InferenceRequestBody, error) {
	var body *fwkrequest.InferenceRequestBody
	switch pbReq.Input.(type) {
	case *pb.GenerateRequest_Text:
		body = &fwkrequest.InferenceRequestBody{
			Completions: &fwkrequest.CompletionsRequest{
				Prompt: fwkrequest.Prompt{Raw: pbReq.GetText()},
			},
			Payload: fwkrequest.PayloadProto{Message: pbReq},
		}
	case *pb.GenerateRequest_Tokenized:
		tokenized := pbReq.GetTokenized()
		if tokenized == nil {
			return nil, errors.New("missing tokenized input")
		}
		inputIDs := tokenized.GetInputIds()
		copiedTokenIDsInt := make([]uint32, len(inputIDs))
		copy(copiedTokenIDsInt, inputIDs)
		body = &fwkrequest.InferenceRequestBody{
			Completions: &fwkrequest.CompletionsRequest{
				Prompt: fwkrequest.Prompt{TokenIDs: [][]uint32{copiedTokenIDsInt}},
			},
			Payload: fwkrequest.PayloadProto{Message: pbReq},
			TokenizedRequest: &fwkrequest.TokenizedRequest{
				Prompts: []fwkrequest.PromptTokens{{
					TokenIDs:           copiedTokenIDsInt,
					MultiModalFeatures: convertMultiModalFeatures(pbReq.GetMmInputs(), logger),
				}},
			},
		}
	default:
		return nil, errors.New("not supported request inputType")
	}
	body.Stream = pbReq.GetStream()
	// Pointer-check so an explicit max_tokens of 0 is preserved (distinct from unset).
	if sp := pbReq.GetSamplingParams(); sp != nil && sp.MaxTokens != nil {
		v := int64(*sp.MaxTokens)
		body.MaxOutputTokens = &v
	}
	return body, nil
}

// convertMultiModalFeatures pairs mm_placeholders with mm_hashes by index.
// Features without a hash stay in the list: multimodal detection (for example
// the E/P/D encode decider) counts them, and their spans still account for
// media tokens. Every cache-key path (tokenizer.ConvertMMFeaturesFromUpstream
// and prefixhash.mmBlockExtra) excludes empty hashes, so they cannot
// contribute a content-blind identity to prefix block keys. A length mismatch
// makes positional pairing ambiguous, so no hash is paired at all.
func convertMultiModalFeatures(mmInputs *pb.MultimodalInputs, logger logr.Logger) []fwkrequest.MultiModalFeature {
	if mmInputs == nil {
		return nil
	}

	placeholders := mmInputs.GetMmPlaceholders()
	hashes := mmInputs.GetMmHashes()
	debugLogger := logger.V(logutil.DEBUG)
	if len(placeholders) == 0 {
		if len(hashes) > 0 {
			debugLogger.Info("mm_hashes without mm_placeholders; dropping multimodal hashes",
				"hashes", len(hashes))
		}
		return nil
	}
	pairHashes := len(hashes) == len(placeholders)
	if len(hashes) > 0 && !pairHashes {
		debugLogger.Info("mm_hashes and mm_placeholders lengths differ; no hash is paired",
			"hashes", len(hashes), "placeholders", len(placeholders))
	}

	features := make([]fwkrequest.MultiModalFeature, 0, len(placeholders))
	debugEnabled := debugLogger.Enabled()
	var hashlessIndices []int
	for i, placeholder := range placeholders {
		hash := ""
		if pairHashes {
			hash = hashes[i]
		}
		if debugEnabled && hash == "" {
			hashlessIndices = append(hashlessIndices, i)
		}

		feature := fwkrequest.MultiModalFeature{
			Modality: reqcommon.ModalityImage,
			Hash:     hash,
		}
		if placeholder != nil {
			feature.Offset = int(placeholder.GetOffset())
			feature.Length = int(placeholder.GetLength())
		}

		features = append(features, feature)
	}
	if len(hashlessIndices) > 0 {
		debugLogger.Info("multimodal placeholders without hashes are excluded from cache keys",
			"count", len(hashlessIndices), "indices", hashlessIndices, "totalFeatures", len(features))
	}

	return features
}

func convertEmbedToInferenceRequestBody(pbReq *pb.EmbedRequest) (*fwkrequest.InferenceRequestBody, error) {
	var body *fwkrequest.InferenceRequestBody
	if pbReq.Tokenized != nil {
		inputIDs := pbReq.GetTokenized().InputIds
		tokenIDs := make([]uint32, len(inputIDs))
		copy(tokenIDs, inputIDs)
		body = &fwkrequest.InferenceRequestBody{
			Embeddings: &fwkrequest.EmbeddingsRequest{
				Input: fwkrequest.EmbeddingsInput{
					TokenIDs: [][]uint32{tokenIDs},
				},
			},
			Payload: fwkrequest.PayloadProto{Message: pbReq},
		}
	} else {
		return nil, errors.New("missing tokenized input in EmbedRequest")
	}
	return body, nil
}

func toEmbedResponse(payload []byte, resp *pb.EmbedResponse) error {
	parsedPayload, err := grpcframe.ParsePayload(payload)
	if err != nil {
		return err
	}
	return proto.Unmarshal(parsedPayload, resp)
}
