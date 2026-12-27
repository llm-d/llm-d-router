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

// Package kservev2 provides a request and response parser for the KServe v2
// gRPC inference API (inference.GRPCInferenceService).
package kservev2

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"slices"
	"strings"

	"sigs.k8s.io/controller-runtime/pkg/log"
	v1 "sigs.k8s.io/gateway-api-inference-extension/api/v1"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/protoscan"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers"
)

const (
	// KServeV2ParserType is the canonical type name used to register the plugin.
	KServeV2ParserType   = "kservev2-parser"
	modelInferPath       = "inference.GRPCInferenceService/ModelInfer"
	modelStreamInferPath = "inference.GRPCInferenceService/ModelStreamInfer"
)

var (
	_ fwkrh.Parser            = &KServeV2Parser{}
	_ fwkrh.ModelNameRewriter = &KServeV2Parser{}

	defaultTensors  = tensorNames{"input_ids", "text_input", "input_lengths", "request_output_len"}
	tensorParamKeys = [numTensorRoles]string{"inputIdsTensor", "textInputTensor", "inputLengthsTensor", "requestOutputLenTensor"}
)

// Parameters configures tensor names inspected by kservev2-parser; empty fields
// default to Triton TensorRT-LLM conventions.
type Parameters struct {
	InputIDsTensor         string `json:"inputIdsTensor,omitempty"`
	TextInputTensor        string `json:"textInputTensor,omitempty"`
	InputLengthsTensor     string `json:"inputLengthsTensor,omitempty"`
	RequestOutputLenTensor string `json:"requestOutputLenTensor,omitempty"`
}

// KServeV2Parser implements fwkrh.Parser and fwkrh.ModelNameRewriter for
// ModelInfer and single-request half-close decoupled ModelStreamInfer RPCs
// (extra client frames on a stream are rejected).
type KServeV2Parser struct {
	typedName fwkplugin.TypedName
	tensors   tensorNames
}

// NewKServeV2Parser creates a KServeV2Parser with default tensor names.
func NewKServeV2Parser() *KServeV2Parser {
	return &KServeV2Parser{typedName: fwkplugin.TypedName{Type: KServeV2ParserType, Name: KServeV2ParserType}, tensors: defaultTensors}
}

// NewKServeV2ParserWithConfig creates a KServeV2Parser with validated tensor
// name overrides.
func NewKServeV2ParserWithConfig(cfg Parameters) (*KServeV2Parser, error) {
	resolved, err := resolveTensorNames(cfg)
	if err != nil {
		return nil, err
	}
	p := NewKServeV2Parser()
	p.tensors = resolved
	return p, nil
}

// KServeV2ParserPluginFactory is the factory function used to register the plugin.
func KServeV2ParserPluginFactory(name string, params *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	var cfg Parameters
	var err error
	if params != nil {
		params.DisallowUnknownFields()
		if err = params.Decode(&cfg); err != nil && !errors.Is(err, io.EOF) {
			return nil, fmt.Errorf("%s: parameters: %w", KServeV2ParserType, err)
		}
		if err = params.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
			if err == nil {
				err = errors.New("trailing JSON data")
			}
			return nil, fmt.Errorf("%s: parameters: %w", KServeV2ParserType, err)
		}
	}
	parser, err := NewKServeV2ParserWithConfig(cfg)
	if err != nil {
		return nil, fmt.Errorf("%s: parameters: %w", KServeV2ParserType, err)
	}
	return parser.WithName(name), nil
}

func resolveTensorNames(cfg Parameters) (tensorNames, error) {
	vals := [numTensorRoles]string{cfg.InputIDsTensor, cfg.TextInputTensor, cfg.InputLengthsTensor, cfg.RequestOutputLenTensor}
	var out tensorNames
	seen := make(map[string]string, numTensorRoles)
	for role, key := range tensorParamKeys {
		name := defaultTensors[role]
		if v := vals[role]; v != "" {
			if trimmed := strings.TrimSpace(v); trimmed == "" {
				return tensorNames{}, fmt.Errorf("%s must not be whitespace-only", key)
			} else if trimmed != v {
				return tensorNames{}, fmt.Errorf("%s must not have leading or trailing whitespace", key)
			}
			name = v
		}
		if prev, dup := seen[name]; dup {
			return tensorNames{}, fmt.Errorf("duplicate tensor name %q configured for %s and %s", name, prev, key)
		}
		seen[name], out[role] = key, name
	}
	return out, nil
}

// TypedName returns the type and name tuple of this plugin instance.
func (p *KServeV2Parser) TypedName() fwkplugin.TypedName { return p.typedName }

// WithName sets the plugin instance name.
func (p *KServeV2Parser) WithName(name string) *KServeV2Parser {
	p.typedName.Name = name
	return p
}

// Claims returns the gRPC method paths and protocol claimed by this parser.
func (p *KServeV2Parser) Claims() fwkrh.Claims {
	return fwkrh.Claims{Paths: []string{modelInferPath, modelStreamInferPath}, Protocols: []v1.AppProtocol{v1.AppProtocolH2C}}
}

// ParseRequest scans a single framed KServe v2 ModelInferRequest at the wire
// level into an InferenceRequestBody.
func (p *KServeV2Parser) ParseRequest(ctx context.Context, body []byte, headers map[string]string) (*fwkrh.ParseResult, error) {
	path := fwkrequest.GetRequestPath(headers)
	var stream bool
	switch {
	case fwkrequest.MatchPathSuffix(path, modelInferPath):
	case fwkrequest.MatchPathSuffix(path, modelStreamInferPath):
		stream = true
	default:
		return nil, fmt.Errorf("unsupported gRPC path: %s", path)
	}
	payload, err := parsers.ParseUnaryFrame(body)
	if err != nil {
		return nil, fmt.Errorf("invalid gRPC model infer request: %w", err)
	}
	parsed, err := scanModelInferRequest(payload, p.tensors)
	if err != nil {
		return nil, err
	}
	extracted := &fwkrequest.InferenceRequestBody{
		Model: parsed.modelName, Generate: &fwkrequest.GenerateRequest{}, Stream: stream,
		RawBody: body, Payload: fwkrequest.PayloadBytes(body),
	}
	if !parsed.batched {
		hasPrompt := false
		switch {
		case parsed.hasInputIDs:
			ids := parsed.inputIDs
			if parsed.hasInputLength {
				if parsed.inputLength > uint64(len(ids)) {
					if dbg := log.FromContext(ctx).V(logutil.DEBUG); dbg.Enabled() {
						dbg.Info("clamping kserve v2 input_lengths to input_ids length", "inputLength", parsed.inputLength, "decodedTokens", len(ids))
					}
					parsed.inputLength = uint64(len(ids))
				}
				ids = ids[:int(parsed.inputLength)] //#nosec G115 -- clamped to len(ids) above
			}
			if len(ids) > 0 {
				extracted.Generate.TokenIDs, extracted.TokenizedRequest, hasPrompt = ids, fwkrequest.NewTokenizedRequest([][]uint32{ids}), true
			}
			if parsed.hasTextInput {
				if dbg := log.FromContext(ctx).V(logutil.DEBUG); dbg.Enabled() {
					dbg.Info("kserve v2 request carries both input_ids and text_input; using input_ids")
				}
			}
		case parsed.hasTextInput && parsed.textInput != "":
			extracted.Generate.Text, hasPrompt = parsed.textInput, true
		}
		if hasPrompt && parsed.hasMaxOut && parsed.maxOutputTokens > 0 {
			maxOut := parsed.maxOutputTokens
			extracted.MaxOutputTokens = &maxOut
		}
	}
	if tr := log.FromContext(ctx).V(logutil.TRACE); tr.Enabled() {
		tr.Info("parsed kserve v2 ModelInferRequest", "stream", stream, "batched", parsed.batched)
	}
	return &fwkrh.ParseResult{Body: extracted, OpaqueResponse: !stream}, nil
}

// RewriteModelName replaces ModelInferRequest.model_name (field 1) in a fresh
// framed gRPC payload without decoding uninspected tensors.
func (p *KServeV2Parser) RewriteModelName(payload fwkrequest.MarshalablePayload, model string) (fwkrequest.MarshalablePayload, error) {
	raw, ok := payload.(fwkrequest.PayloadBytes)
	if !ok {
		return payload, nil
	}
	framed, err := protoscan.ReplaceBytesField(raw, fieldModelInferReqModelName, model)
	if err != nil {
		return nil, fmt.Errorf("rewriting model_name: %w", err)
	}
	if len(framed) > 0 && len(raw) > 0 && &framed[0] == &raw[0] {
		framed = slices.Clone(framed)
	}
	return fwkrequest.PayloadBytes(framed), nil
}

// ParseResponse counts non-error infer_response frames in ModelStreamInfer
// streams (Usage remains nil). Explicit unary ModelInfer headers return nil, nil.
func (p *KServeV2Parser) ParseResponse(_ context.Context, body []byte, headers map[string]string, _ bool) (*fwkrh.ParsedResponse, error) {
	if len(body) == 0 || fwkrequest.MatchPathSuffix(fwkrequest.GetRequestPath(headers), modelInferPath) {
		return nil, nil //nolint:nilnil
	}
	var result *fwkrh.ParsedResponse
	var errs []error
	if err := grpcframe.ForEachPayload(body, func(payload []byte) {
		hasInferResp, hasError, err := scanModelStreamInferResponse(payload)
		if err != nil {
			errs = append(errs, fmt.Errorf("unmarshaling ModelStreamInferResponse: %w", err))
			return
		}
		if result == nil {
			result = &fwkrh.ParsedResponse{}
		}
		if hasInferResp && !hasError {
			result.StreamedEvents++
		}
	}); err != nil {
		errs = append(errs, fmt.Errorf("parsing gRPC response payload: %w", err))
	}
	if result == nil && len(errs) == 0 {
		return nil, nil //nolint:nilnil
	}
	return result, errors.Join(errs...)
}
