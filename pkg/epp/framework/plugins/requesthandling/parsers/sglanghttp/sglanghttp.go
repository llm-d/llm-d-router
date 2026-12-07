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

// Package sglanghttp provides a request parser for SGLang HTTP endpoints that are
// not part of the OpenAI-compatible API surface — specifically
// /generate.
package sglanghttp

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	v1 "sigs.k8s.io/gateway-api-inference-extension/api/v1"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers"
	parserutil "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/util"
)

const (
	// SGLangHTTPParserType is the canonical type name used to register the plugin.
	SGLangHTTPParserType = "sglanghttp-parser"

	// generatePathSuffix is the SGLang native generate API path.
	generatePathSuffix = "generate"
)

// compile-time type validation
var (
	_ fwkrh.Parser            = &SGLangHTTPParser{}
	_ fwkrh.ModelNameRewriter = &SGLangHTTPParser{}
	_ fwkrh.PriorityRewriter  = &SGLangHTTPParser{}
	_ fwkrh.SSEUsageSalvager  = &SGLangHTTPParser{}
)

// SGLangHTTPParser implements fwkrh.Parser for SGLang's native /generate
// endpoint. Pre-tokenized prompts and raw text prompts are supported.
type SGLangHTTPParser struct {
	typedName fwkplugin.TypedName
}

// NewSGLangHTTPParser creates a new SGLangHTTPParser.
func NewSGLangHTTPParser() *SGLangHTTPParser {
	return &SGLangHTTPParser{
		typedName: fwkplugin.TypedName{
			Type: SGLangHTTPParserType,
			Name: SGLangHTTPParserType,
		},
	}
}

// SGLangHTTPParserPluginFactory is the factory function used to register the plugin.
func SGLangHTTPParserPluginFactory(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	return NewSGLangHTTPParser().WithName(name), nil
}

// TypedName returns the type and name tuple of this plugin instance.
func (p *SGLangHTTPParser) TypedName() fwkplugin.TypedName {
	return p.typedName
}

// WithName sets the plugin instance name.
func (p *SGLangHTTPParser) WithName(name string) *SGLangHTTPParser {
	p.typedName.Name = name
	return p
}

func (p *SGLangHTTPParser) Claims() fwkrh.Claims {
	return fwkrh.Claims{
		Paths:     []string{generatePathSuffix},
		Protocols: []v1.AppProtocol{v1.AppProtocolH2C, v1.AppProtocolHTTP},
	}
}

// generateEnvelopeRawFields lists the /generate fields kept as zero-copy slices
// of the request body so token arrays, prompts, and inline media are not copied
// into decoded Go values in PayloadMap.
var generateEnvelopeRawFields = []string{
	"input_ids",
	"text",
	"image_data",
	"video_data",
	"audio_data",
}

type sgLangSamplingParams struct {
	MaxNewTokens *int64 `json:"max_new_tokens"`
}

// ParseRequest handles /generate (including prefixed .../generate paths with an
// optional trailing slash) and rejects other paths.
// It returns a ParseResult containing the decoded InferenceRequestBody.
func (p *SGLangHTTPParser) ParseRequest(_ context.Context, body []byte, headers map[string]string) (*fwkrh.ParseResult, error) {
	if request.MatchPathSuffix(request.GetRequestPath(headers), generatePathSuffix) {
		return p.parseGenerateRequest(body)
	}
	return nil, fmt.Errorf("unsupported path: %s", request.GetRequestPath(headers))
}

// parseGenerateRequest decodes a /generate body into an InferenceRequestBody.
// input_ids or text are required.
func (p *SGLangHTTPParser) parseGenerateRequest(rawBody []byte) (*fwkrh.ParseResult, error) {
	// Keep the full body as a map so model or priority can be injected; when
	// nothing is mutated, WirePayload forwards RawBody unchanged. Large token,
	// text, and media fields stay as raw JSON slices of rawBody.
	bodyMap, err := parserutil.UnmarshalEnvelope(rawBody, generateEnvelopeRawFields...)
	if err != nil {
		return nil, fmt.Errorf("invalid generate request: %w", err)
	}

	inputIDsRaw := rawJSONField(bodyMap, "input_ids")
	textRaw := rawJSONField(bodyMap, "text")
	hasInputIDs := hasJSONValue(inputIDsRaw)
	hasText := hasJSONValue(textRaw)
	if !hasInputIDs && !hasText {
		return nil, errors.New("invalid generate request: input_ids or text must be provided")
	}

	cacheSalt, err := parseCacheSalt("cache_salt", bodyMap["cache_salt"])
	if err != nil {
		return nil, fmt.Errorf("unsupported generate request: %w", err)
	}
	extraKey, err := parseCacheSalt("extra_key", bodyMap["extra_key"])
	if err != nil {
		return nil, fmt.Errorf("unsupported generate request: %w", err)
	}
	cacheSalt, err = parsers.ComposeSGLangCacheSalt(extraKey, cacheSalt)
	if err != nil {
		return nil, fmt.Errorf("invalid generate request: %w", err)
	}

	stream, err := parseStream(bodyMap["stream"])
	if err != nil {
		return nil, fmt.Errorf("invalid generate request: %w", err)
	}

	var tokenIDs []uint32
	var text string
	if hasInputIDs {
		tokenIDs, err = parseInputIDs(inputIDsRaw)
		if err != nil {
			return nil, fmt.Errorf("invalid generate request: %w", err)
		}
	} else {
		text, err = parseText(textRaw)
		if err != nil {
			return nil, fmt.Errorf("invalid generate request: %w", err)
		}
	}

	body := &request.InferenceRequestBody{
		Generate: &request.GenerateRequest{
			TokenIDs:  tokenIDs,
			Text:      text,
			CacheSalt: cacheSalt,
		},
		Payload:         request.PayloadMap(bodyMap),
		RawBody:         rawBody,
		MaxOutputTokens: maxOutputTokens(rawJSONField(bodyMap, "sampling_params")),
		Stream:          stream,
	}
	if model, ok := bodyMap["model"].(string); ok {
		body.Model = model
	}
	return &fwkrh.ParseResult{Body: body, JSONValidated: true, SkipResponseProcessing: false}, nil
}

// RewriteModelName writes the resolved model into the request payload map.
func (p *SGLangHTTPParser) RewriteModelName(payload request.MarshalablePayload, model string) (request.MarshalablePayload, error) {
	m, ok := payload.(request.PayloadMap)
	if !ok {
		return payload, nil
	}
	m["model"] = model
	return m, nil
}

// RewritePriority removes any client-supplied priority from the SGLang /generate
// payload and writes the resolved EPP priority. The director only calls this when
// priority propagation is enabled; see parsers.RewritePriority for the
// cross-backend priority semantics.
func (p *SGLangHTTPParser) RewritePriority(ctx fwkrh.PriorityRewriteContext, payload request.MarshalablePayload, priority int) (request.MarshalablePayload, bool, error) {
	return parsers.RewritePriority(ctx, payload, priority)
}

func rawJSONField(bodyMap map[string]any, key string) json.RawMessage {
	raw, _ := bodyMap[key].(json.RawMessage)
	return raw
}

func hasJSONValue(data json.RawMessage) bool {
	trimmed := bytes.TrimSpace(data)
	return len(trimmed) > 0 && !bytes.Equal(trimmed, []byte("null"))
}

func parseCacheSalt(field string, value any) (string, error) {
	if value == nil {
		return "", nil
	}
	s, ok := value.(string)
	if !ok {
		return "", fmt.Errorf("%s must be a string", field)
	}
	return s, nil
}

func parseStream(value any) (bool, error) {
	if value == nil {
		return false, nil
	}
	b, ok := value.(bool)
	if !ok {
		return false, errors.New("stream must be a boolean")
	}
	return b, nil
}

func parseText(data json.RawMessage) (string, error) {
	var value string
	if err := json.Unmarshal(data, &value); err != nil {
		return "", errors.New("text must be a string")
	}
	if len(value) == 0 {
		return "", errors.New("text cannot be empty")
	}
	return value, nil
}

func parseInputIDs(data json.RawMessage) ([]uint32, error) {
	if ids, ok := request.ParseCanonicalTokenIDs(data); ok {
		return ids, nil
	}

	var ids []uint32
	if err := json.Unmarshal(data, &ids); err != nil {
		return nil, errors.New("input_ids must be an array of uint32 integers")
	}
	if len(ids) == 0 {
		return nil, errors.New("input_ids cannot be empty")
	}
	return ids, nil
}

func maxOutputTokens(data json.RawMessage) *int64 {
	if !hasJSONValue(data) {
		return nil
	}

	var single sgLangSamplingParams
	if err := json.Unmarshal(data, &single); err != nil ||
		single.MaxNewTokens == nil || *single.MaxNewTokens < 0 {
		return nil
	}
	return single.MaxNewTokens
}

type sgLangResponse struct {
	MetaInfo metaInfo `json:"meta_info"`
}

type metaInfo struct {
	FinishReason     json.RawMessage `json:"finish_reason"`
	PromptTokens     *int            `json:"prompt_tokens"`
	CompletionTokens *int            `json:"completion_tokens"`
	CachedTokens     *int            `json:"cached_tokens"`
}

// SSEUsageSalvage recovers the final token counts from an oversized /generate event.
func (*SGLangHTTPParser) SSEUsageSalvage() (string, func([]byte) *request.Usage) {
	return "meta_info", salvageMetaInfo
}

func salvageMetaInfo(obj []byte) *request.Usage {
	var meta metaInfo
	if err := json.Unmarshal(obj, &meta); err != nil || !hasJSONValue(meta.FinishReason) {
		return nil
	}
	return meta.tokenUsage()
}

// ParseResponse extracts token usage and stream event counts from a /generate response.
func (p *SGLangHTTPParser) ParseResponse(_ context.Context, body []byte, headers map[string]string, _ bool) (*fwkrh.ParsedResponse, error) {
	if len(body) == 0 {
		return nil, nil //nolint:nilnil
	}
	if isEventStream(headers) {
		return parseStreamingResponse(body), nil
	}
	usage, err := parseGenerateResponseUsage(body)
	if err != nil {
		return nil, err
	}
	return &fwkrh.ParsedResponse{Usage: usage}, nil
}

// parseGenerateResponseUsage reads usage from a non-streaming /generate
// response. With sampling_params.n above 1, SGLang returns an array with one
// object per sample. The samples share one prompt, so prompt and cached tokens
// are counted once and completion tokens are summed.
func parseGenerateResponseUsage(body []byte) (*request.Usage, error) {
	if trimmed := bytes.TrimSpace(body); len(trimmed) == 0 || trimmed[0] != '[' {
		return parseMetaInfoUsage(body)
	}
	var samples []json.RawMessage
	if err := json.Unmarshal(body, &samples); err != nil {
		return nil, err
	}
	var usage *request.Usage
	for _, sample := range samples {
		u, err := parseMetaInfoUsage(sample)
		if err != nil {
			return nil, err
		}
		if u == nil {
			continue
		}
		if usage == nil {
			usage = u
			continue
		}
		usage.CompletionTokens += u.CompletionTokens
	}
	if usage != nil {
		usage.TotalTokens = usage.PromptTokens + usage.CompletionTokens
	}
	return usage, nil
}

func isEventStream(headers map[string]string) bool {
	for key, value := range headers {
		if strings.EqualFold(key, reqcommon.HeaderContentType) &&
			strings.Contains(strings.ToLower(value), reqcommon.MediaTypeEventStream) {
			return true
		}
	}
	return false
}

// parseStreamingResponse counts SSE data events and reads usage from terminal
// SGLang /generate events. Cross-chunk completion_tokens summing for n > 1
// streaming responses is left to a follow-up.
func parseStreamingResponse(body []byte) *fwkrh.ParsedResponse {
	parsed := &fwkrh.ParsedResponse{}
	for line := range bytes.SplitSeq(body, []byte("\n")) {
		data, ok := reqcommon.SSEDataPayload(bytes.TrimSuffix(line, []byte("\r")))
		if !ok || reqcommon.SSEIsDone(data) {
			continue
		}
		parsed.StreamedEvents++
		var resp sgLangResponse
		if err := json.Unmarshal(data, &resp); err != nil {
			continue
		}
		if hasJSONValue(resp.MetaInfo.FinishReason) {
			if usage := resp.MetaInfo.tokenUsage(); usage != nil {
				parsed.Usage = usage
			}
		}
	}
	return parsed
}

func parseMetaInfoUsage(data []byte) (*request.Usage, error) {
	var resp sgLangResponse
	if err := json.Unmarshal(data, &resp); err != nil {
		return nil, err
	}
	return resp.MetaInfo.tokenUsage(), nil
}

func (m metaInfo) tokenUsage() *request.Usage {
	if m.PromptTokens == nil && m.CompletionTokens == nil {
		return nil
	}
	u := &request.Usage{}
	if m.PromptTokens != nil {
		u.PromptTokens = *m.PromptTokens
	}
	if m.CompletionTokens != nil {
		u.CompletionTokens = *m.CompletionTokens
	}
	u.TotalTokens = u.PromptTokens + u.CompletionTokens
	if m.CachedTokens != nil {
		u.PromptTokenDetails = &request.PromptTokenDetails{CachedTokens: *m.CachedTokens}
	}
	return u
}
