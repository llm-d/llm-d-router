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
//
// One body can hold more than one gRPC frame: the handler reassembles frames
// before it calls the parser, and Envoy can deliver several messages in one
// body chunk. Reading only the first frame loses the usage the terminal
// Complete frame carries whenever it shares a body with a preceding chunk, so
// every frame is read and the usage they report is folded together.
func (p *VllmGRPCParser) ParseResponse(ctx context.Context, body []byte, _ map[string]string, _ bool) (*fwkrh.ParsedResponse, error) {
	// The handler calls the parser once more with an empty body when a gRPC
	// stream ends on its trailer. There is no frame to read, so report no usage
	// rather than a parse error that would be logged on every completed stream.
	if len(body) == 0 {
		return &fwkrh.ParsedResponse{}, nil
	}

	debug := log.FromContext(ctx).V(logutil.DEBUG)
	var (
		usage        *fwkrequest.Usage
		finishReason string
		errs         []error
	)
	if err := grpcframe.ForEachPayload(body, func(payload []byte) {
		frameUsage, frameFinishReason, err := parseGenerateOrEmbedFrame(payload, debug)
		if err != nil {
			errs = append(errs, err)
			return
		}
		foldFrameUsage(&usage, frameUsage)
		if frameFinishReason != "" {
			finishReason = frameFinishReason
		}
	}); err != nil {
		errs = append(errs, fmt.Errorf("parsing gRPC response payload: %w", err))
	}
	if usage == nil && finishReason == "" && len(errs) > 0 {
		// No frame was recognized: report the parse failure rather than an
		// empty result, as a single-frame body did before.
		return nil, errors.Join(errs...)
	}
	// A bad frame next to a good one keeps the usage the good one reported and
	// still surfaces the error, so the handler logs it.
	return &fwkrh.ParsedResponse{
		Usage:        usage,
		FinishReason: finishReason,
		HasToolCalls: finishReason == reqcommon.FinishReasonToolCalls,
	}, errors.Join(errs...)
}

// parseGenerateOrEmbedFrame decodes one gRPC message payload into the usage and
// finish reason it reports. It tries GenerateResponse first, then EmbedResponse
// for the embeddings surface.
func parseGenerateOrEmbedFrame(payload []byte, debug logr.Logger) (*fwkrequest.Usage, string, error) {
	resp := &pb.GenerateResponse{}
	genErr := proto.Unmarshal(payload, resp)
	if genErr == nil && resp.Response == nil {
		genErr = errors.New("empty GenerateResponse")
	}

	if genErr == nil {
		switch v := resp.Response.(type) {
		case *pb.GenerateResponse_Chunk:
			if debug.Enabled() {
				debug.Info("parsed GenerateResponse_Chunk", "tokenLength", len(v.Chunk.TokenIds))
			}
			// Streaming chunks often leave the counters empty until the final
			// chunk, so a frame without any is not an error.
			return newFrameUsage(int(v.Chunk.PromptTokens), int(v.Chunk.CompletionTokens), int(v.Chunk.CachedTokens)), "", nil

		case *pb.GenerateResponse_Complete:
			if debug.Enabled() {
				debug.Info("parsed GenerateResponse_Complete", "finishReason", v.Complete.FinishReason)
			}
			return newFrameUsage(int(v.Complete.PromptTokens), int(v.Complete.CompletionTokens), int(v.Complete.CachedTokens)), v.Complete.FinishReason, nil

		default:
			return nil, "", errors.New("unrecognized response type in GenerateResponse")
		}
	}

	embedResp := &pb.EmbedResponse{}
	if err := proto.Unmarshal(payload, embedResp); err == nil &&
		(len(embedResp.Embedding) > 0 || embedResp.PromptTokens > 0) {
		if debug.Enabled() {
			debug.Info("parsed EmbedResponse", "promptTokens", embedResp.PromptTokens)
		}
		// An embedding reports no completion and is not cached, so its cached
		// count stays unknown rather than being reported as zero.
		var usage *fwkrequest.Usage
		if embedResp.PromptTokens > 0 {
			usage = &fwkrequest.Usage{
				PromptTokens: int(embedResp.PromptTokens),
				TotalTokens:  int(embedResp.PromptTokens),
			}
		}
		return usage, "", nil
	}
	return nil, "", fmt.Errorf("failed to parse gRPC response payload as GenerateResponse or EmbedResponse: %w", genErr)
}

// newFrameUsage returns nil when a frame carries no token counts, so a frame
// that only streams a token does not overwrite the counts of an earlier frame.
func newFrameUsage(promptTokens, completionTokens, cachedTokens int) *fwkrequest.Usage {
	if promptTokens <= 0 && completionTokens <= 0 {
		return nil
	}
	return parsers.NewUsage(promptTokens, completionTokens, cachedTokens)
}

// foldFrameUsage folds one frame's usage into acc with the same last-non-zero
// wins semantics the handler applies per chunk (see handlers.mergeUsage): the
// counters are cumulative, so a later non-zero count replaces an earlier one,
// and a zero only fills in a count that is still unknown.
func foldFrameUsage(acc **fwkrequest.Usage, src *fwkrequest.Usage) {
	if src == nil {
		return
	}
	if *acc == nil {
		*acc = src
		return
	}
	if src.PromptTokens != 0 {
		(*acc).PromptTokens = src.PromptTokens
	}
	if src.CompletionTokens != 0 {
		(*acc).CompletionTokens = src.CompletionTokens
	}
	if src.PromptTokenDetails != nil &&
		(src.PromptTokenDetails.CachedTokens != 0 || (*acc).PromptTokenDetails == nil) {
		(*acc).PromptTokenDetails = src.PromptTokenDetails
	}
	(*acc).TotalTokens = (*acc).PromptTokens + (*acc).CompletionTokens
}

func convertToInferenceRequestBody(pbReq *pb.GenerateRequest, logger logr.Logger) (*fwkrequest.InferenceRequestBody, error) {
	var body *fwkrequest.InferenceRequestBody
	switch pbReq.Input.(type) {
	case *pb.GenerateRequest_Text:
		body = &fwkrequest.InferenceRequestBody{
			Completions: &fwkrequest.CompletionsRequest{
				Prompt: fwkrequest.Prompt{Raw: pbReq.GetText()},
			},
			Payload:              fwkrequest.PayloadProto{Message: pbReq},
			HasMedia:             pbReq.GetMmInputs() != nil,
			TruncatePromptTokens: pbReq.GetSamplingParams() != nil && pbReq.GetSamplingParams().TruncatePromptTokens != nil,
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
// and prefixhash.writeMMBlockExtra) excludes empty hashes, so they cannot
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
