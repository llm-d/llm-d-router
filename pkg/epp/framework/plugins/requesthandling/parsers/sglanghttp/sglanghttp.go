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
	"math"

	"sigs.k8s.io/controller-runtime/pkg/log"
	v1 "sigs.k8s.io/gateway-api-inference-extension/api/v1"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers"
	parserutil "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/util"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/tokenization"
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
// of the request body so token arrays, prompts, inline media, and multimodal
// metadata are not copied into decoded Go values in PayloadMap.
var generateEnvelopeRawFields = []string{
	"input_ids",
	"text",
	"image_data",
	"video_data",
	"audio_data",
	"mm_hashes",
	"mm_routing_labels",
	"mm_placeholders",
}

type sgLangSamplingParams struct {
	MaxNewTokens *int64 `json:"max_new_tokens"`
}

type sgLangPlaceholderRange struct {
	Offset int `json:"offset"`
	Length int `json:"length"`
}

// ParseRequest handles /generate (including prefixed .../generate paths with an
// optional trailing slash) and rejects other paths.
// It returns a ParseResult containing the decoded InferenceRequestBody.
func (p *SGLangHTTPParser) ParseRequest(ctx context.Context, body []byte, headers map[string]string) (*fwkrh.ParseResult, error) {
	if request.MatchPathSuffix(request.GetRequestPath(headers), generatePathSuffix) {
		return p.parseGenerateRequest(ctx, body)
	}
	return nil, fmt.Errorf("unsupported path: %s", request.GetRequestPath(headers))
}

// parseGenerateRequest decodes a /generate body into an InferenceRequestBody.
// input_ids or text are required.
func (p *SGLangHTTPParser) parseGenerateRequest(ctx context.Context, rawBody []byte) (*fwkrh.ParseResult, error) {
	// Keep the full body as a map so model or priority can be injected; when
	// nothing is mutated, WirePayload forwards RawBody unchanged. Large token,
	// text, and media fields stay as raw JSON slices of rawBody.
	bodyMap, tokenIDs, strict, err := decodeGenerateEnvelope(rawBody)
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

	stream, err := parseStream(bodyMap["stream"])
	if err != nil {
		return nil, fmt.Errorf("invalid generate request: %w", err)
	}

	batched, err := checkBatchedPrompts(inputIDsRaw, textRaw, hasInputIDs)
	if err != nil {
		return nil, fmt.Errorf("invalid generate request: %w", err)
	}
	if batched {
		return batchedGenerateResult(bodyMap, rawBody, stream), nil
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

	var text string
	switch {
	case tokenIDs != nil:
	case hasInputIDs:
		tokenIDs, err = parseInputIDs(inputIDsRaw, !strict)
		if err != nil {
			return nil, fmt.Errorf("invalid generate request: %w", err)
		}
	default:
		text, err = parseText(textRaw)
		if err != nil {
			return nil, fmt.Errorf("invalid generate request: %w", err)
		}
	}

	features, hasMedia, err := extractMMFeatures(ctx, bodyMap)
	if err != nil {
		return nil, err
	}

	body := &request.InferenceRequestBody{
		Generate: &request.GenerateRequest{
			TokenIDs:  tokenIDs,
			Text:      text,
			CacheSalt: cacheSalt,
			Features:  features,
		},
		Payload:              request.PayloadMap(bodyMap),
		RawBody:              rawBody,
		MaxOutputTokens:      maxOutputTokens(rawJSONField(bodyMap, "sampling_params")),
		Stream:               stream,
		HasMedia:             hasMedia,
		TruncatePromptTokens: bodyMap[reqcommon.FieldTruncatePromptTokens] != nil,
	}
	if model, ok := bodyMap["model"].(string); ok {
		body.Model = model
	}
	return &fwkrh.ParseResult{Body: body, JSONValidated: true, SkipResponseProcessing: false}, nil
}

// decodeGenerateEnvelope reads the envelope of the body and, in the same scan,
// input_ids. tokenIDs is nil if input_ids is not a flat array of token IDs.
// strict is false if the strict scan refused the body, which then goes through
// parserutil.UnmarshalEnvelope without reading input_ids.
func decodeGenerateEnvelope(rawBody []byte) (bodyMap map[string]any, tokenIDs []uint32, strict bool, err error) {
	bodyMap, strict = parserutil.UnmarshalStrictEnvelopeFunc(rawBody, func(key []byte, i int) (int, bool) {
		if string(key) == reqcommon.FieldInputIDs {
			if ids, end, ok := reqcommon.ScanCanonicalTokenIDs(rawBody, i); ok {
				tokenIDs = ids
				return end, true
			}
		}
		return i, true
	}, generateEnvelopeRawFields...)
	if !strict {
		tokenIDs = nil
		bodyMap, err = parserutil.UnmarshalEnvelope(rawBody, generateEnvelopeRawFields...)
	}
	return bodyMap, tokenIDs, strict, err
}

// batchedGenerateResult keeps a batch in the payload map so the director
// sanitizes and rewrites it. The empty GenerateRequest makes token producers skip it.
func batchedGenerateResult(bodyMap map[string]any, rawBody []byte, stream bool) *fwkrh.ParseResult {
	body := &request.InferenceRequestBody{
		Generate: &request.GenerateRequest{},
		Payload:  request.PayloadMap(bodyMap),
		RawBody:  rawBody,
		Stream:   stream,
	}
	if model, ok := bodyMap["model"].(string); ok {
		body.Model = model
	}
	return &fwkrh.ParseResult{Body: body, JSONValidated: true, OpaqueResponse: true}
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
	if data[0] != '"' {
		return "", errors.New("text must be a string")
	}
	value := reqcommon.DecodeValidJSONString(data, false)
	if len(value) == 0 {
		return "", errors.New("text cannot be empty")
	}
	return value, nil
}

// parseInputIDs decodes a flat input_ids array. tryCanonical is false if the
// caller has already tried reqcommon.ParseCanonicalTokenIDs on it.
func parseInputIDs(data json.RawMessage, tryCanonical bool) ([]uint32, error) {
	// Strict on purpose: the fallback is a []uint32 decode, which refuses every
	// decimal form, and the raw input_ids are forwarded to SGLang either way.
	// Reading "1.0" here would pass on a value the fallback rejects, and would
	// still refuse "1e0", so the two paths would disagree on which decimals a
	// client may send.
	if tryCanonical {
		if ids, ok := reqcommon.ParseCanonicalTokenIDs(data); ok {
			return ids, nil
		}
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

var (
	errBatchedInputIDs = errors.New("batched input_ids must be non-empty arrays of uint32 integers")
	errBatchedText     = errors.New("batched text must be an array of non-empty strings")
)

// checkBatchedPrompts reports whether the prompt field holds a batch: an array
// of token-ID arrays for input_ids, or an array for text. Each prompt is
// validated in place without decoding it.
func checkBatchedPrompts(inputIDs, text json.RawMessage, useInputIDs bool) (bool, error) {
	if useInputIDs {
		if !startsWithNestedArray(inputIDs) {
			return false, nil
		}
		return true, checkBatch(inputIDs, isTokenIDArray, errBatchedInputIDs)
	}
	if bytes.TrimSpace(text)[0] != '[' {
		return false, nil
	}
	return true, checkBatch(text, isNonEmptyString, errBatchedText)
}

func startsWithNestedArray(data json.RawMessage) bool {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 || trimmed[0] != '[' {
		return false
	}
	trimmed = bytes.TrimSpace(trimmed[1:])
	return len(trimmed) > 0 && trimmed[0] == '['
}

func checkBatch(data json.RawMessage, valid func(json.RawMessage) bool, errInvalid error) error {
	count := 0
	ok, err := reqcommon.VisitJSONArrayElements(data, func(elem json.RawMessage) error {
		if !valid(elem) {
			return errInvalid
		}
		count++
		return nil
	})
	if err != nil {
		return err
	}
	if !ok || count == 0 {
		return errInvalid
	}
	return nil
}

// isTokenIDArray reports whether elem is a non-empty array of integers in the
// uint32 range. elem must be valid JSON, so digits are never split by spaces.
func isTokenIDArray(elem json.RawMessage) bool {
	if len(elem) < 2 || elem[0] != '[' {
		return false
	}
	value, digits := uint64(0), 0
	for _, c := range elem[1 : len(elem)-1] {
		switch {
		case c >= '0' && c <= '9':
			value = value*10 + uint64(c-'0')
			if value > math.MaxUint32 {
				return false
			}
			digits++
		case c == ',':
			if digits == 0 {
				return false
			}
			value, digits = 0, 0
		case c == ' ' || c == '\t' || c == '\n' || c == '\r':
		default:
			return false
		}
	}
	return digits > 0
}

func isNonEmptyString(elem json.RawMessage) bool {
	return len(elem) > 2 && elem[0] == '"'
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

func extractMMFeatures(ctx context.Context, bodyMap map[string]any) (*tokenization.MultiModalFeatures, bool, error) {
	imageCount, err := countMediaInputs("image_data", rawJSONField(bodyMap, "image_data"))
	if err != nil {
		return nil, false, err
	}
	videoCount, err := countMediaInputs("video_data", rawJSONField(bodyMap, "video_data"))
	if err != nil {
		return nil, false, err
	}
	audioCount, err := countMediaInputs("audio_data", rawJSONField(bodyMap, "audio_data"))
	if err != nil {
		return nil, false, err
	}

	routingLabels, err := parseStringListField("mm_routing_labels", rawJSONField(bodyMap, "mm_routing_labels"))
	if err != nil {
		return nil, false, err
	}
	mmHashes, err := parseStringListField("mm_hashes", rawJSONField(bodyMap, "mm_hashes"))
	if err != nil {
		return nil, false, err
	}
	flatPlaceholders, mapPlaceholders, err := parseMMPlaceholders(rawJSONField(bodyMap, "mm_placeholders"))
	if err != nil {
		return nil, false, err
	}

	totalMedia := imageCount + videoCount + audioCount
	hasMedia := totalMedia > 0
	if len(routingLabels) > 0 {
		if totalMedia != len(routingLabels) {
			return nil, false, fmt.Errorf("invalid generate request: mm_routing_labels length (%d) does not match media input count (%d)", len(routingLabels), totalMedia)
		}
		if hasAnyNonEmptyString(routingLabels) {
			hashesByModality, placeholdersByModality := groupRoutingLabels(
				ctx, routingLabels, flatPlaceholders, mapPlaceholders, imageCount, videoCount, audioCount,
			)
			return &tokenization.MultiModalFeatures{
				MMHashes:       hashesByModality,
				MMPlaceholders: placeholdersByModality,
			}, hasMedia, nil
		}
	}

	// SGLang reports mm_routing_labels, not mm_hashes, in BlockStored events.
	// Keep mm_hashes without placeholders so encoder-cache affinity reads
	// MMHashes while KV-block hashing skips it.
	if hasAnyNonEmptyString(mmHashes) {
		return &tokenization.MultiModalFeatures{
			MMHashes: groupMMHashes(mmHashes, imageCount, videoCount, audioCount),
		}, hasMedia, nil
	}

	return nil, hasMedia, nil
}

// countMediaInputs counts non-null media entries in place without copying
// inline base64 payloads. Nested arrays at element position are rejected as
// batched inputs.
func countMediaInputs(field string, data json.RawMessage) (int, error) {
	if !hasJSONValue(data) {
		return 0, nil
	}
	trimmed := bytes.TrimSpace(data)
	if trimmed[0] != '[' {
		return 1, nil
	}
	count := 0
	ok, err := reqcommon.VisitJSONArrayElements(trimmed, func(elem json.RawMessage) error {
		if len(elem) > 0 && elem[0] == '[' {
			return fmt.Errorf("unsupported generate request: batched %s is not supported", field)
		}
		if !bytes.Equal(elem, []byte("null")) {
			count++
		}
		return nil
	})
	if err != nil {
		return 0, err
	}
	if !ok {
		return 0, fmt.Errorf("invalid generate request: %s: malformed JSON array", field)
	}
	return count, nil
}

func parseStringListField(field string, data json.RawMessage) ([]string, error) {
	if !hasJSONValue(data) {
		return nil, nil
	}
	trimmed := bytes.TrimSpace(data)
	if trimmed[0] != '[' {
		return nil, fmt.Errorf("invalid generate request: %s must be an array of strings", field)
	}
	values := []string{}
	ok, err := reqcommon.VisitJSONArrayElements(trimmed, func(elem json.RawMessage) error {
		switch elem[0] {
		case '"':
			values = append(values, reqcommon.DecodeValidJSONString(elem, false))
			return nil
		case '[':
			return fmt.Errorf("unsupported generate request: batched %s is not supported", field)
		default:
			return fmt.Errorf("invalid generate request: %s must be an array of strings", field)
		}
	})
	if err != nil {
		return nil, err
	}
	if !ok {
		return nil, fmt.Errorf("invalid generate request: %s must be an array of strings", field)
	}
	return values, nil
}

func parseMMPlaceholders(data json.RawMessage) ([]kvblock.PlaceholderRange, map[string][]kvblock.PlaceholderRange, error) {
	if !hasJSONValue(data) {
		return nil, nil, nil
	}
	trimmed := bytes.TrimSpace(data)
	switch trimmed[0] {
	case '[':
		var wireRanges []sgLangPlaceholderRange
		if err := json.Unmarshal(trimmed, &wireRanges); err != nil {
			return nil, nil, fmt.Errorf("invalid generate request: mm_placeholders: %w", err)
		}
		ranges, err := convertPlaceholderRanges(wireRanges)
		if err != nil {
			return nil, nil, err
		}
		return ranges, nil, nil
	case '{':
		var wireMap map[string][]sgLangPlaceholderRange
		if err := json.Unmarshal(trimmed, &wireMap); err != nil {
			return nil, nil, fmt.Errorf("invalid generate request: mm_placeholders: %w", err)
		}
		out := make(map[string][]kvblock.PlaceholderRange, len(wireMap))
		for modality, wireRanges := range wireMap {
			ranges, err := convertPlaceholderRanges(wireRanges)
			if err != nil {
				return nil, nil, err
			}
			out[modality] = ranges
		}
		return nil, out, nil
	default:
		return nil, nil, errors.New("invalid generate request: mm_placeholders must be an array or object")
	}
}

func convertPlaceholderRanges(wireRanges []sgLangPlaceholderRange) ([]kvblock.PlaceholderRange, error) {
	out := make([]kvblock.PlaceholderRange, len(wireRanges))
	for i, r := range wireRanges {
		if r.Offset < 0 || r.Length <= 0 || r.Offset > math.MaxInt-r.Length {
			return nil, errors.New("invalid generate request: mm_placeholders entries must have non-negative offset and positive length")
		}
		out[i] = kvblock.PlaceholderRange{Offset: r.Offset, Length: r.Length}
	}
	return out, nil
}

// groupRoutingLabels splits SGLang's flat mm_routing_labels list in SGLang's
// modality order (image, video, audio) and pairs matching mm_placeholders.
func groupRoutingLabels(
	ctx context.Context,
	labels []string,
	flatPlaceholders []kvblock.PlaceholderRange,
	mapPlaceholders map[string][]kvblock.PlaceholderRange,
	imageCount, videoCount, audioCount int,
) (map[string][]string, map[string][]kvblock.PlaceholderRange) {
	hashes := make(map[string][]string, 1)
	var placeholders map[string][]kvblock.PlaceholderRange
	pairFlat := len(flatPlaceholders) == len(labels) && len(flatPlaceholders) > 0
	if len(flatPlaceholders) > 0 && !pairFlat {
		log.FromContext(ctx).V(logging.DEBUG).Info("mm_routing_labels and mm_placeholders lengths differ; dropping placeholders",
			"labels", len(labels), "placeholders", len(flatPlaceholders))
	}
	if pairFlat {
		placeholders = make(map[string][]kvblock.PlaceholderRange, 1)
	}

	start := 0
	for _, entry := range []struct {
		modality reqcommon.Modality
		count    int
	}{
		{reqcommon.ModalityImage, imageCount},
		{reqcommon.ModalityVideo, videoCount},
		{reqcommon.ModalityAudio, audioCount},
	} {
		if entry.count == 0 {
			continue
		}
		key := string(entry.modality)
		hashes[key] = labels[start : start+entry.count]
		if pairFlat {
			placeholders[key] = flatPlaceholders[start : start+entry.count]
		}
		start += entry.count
	}

	for modality, ranges := range mapPlaceholders {
		if len(ranges) == 0 {
			continue
		}
		if len(ranges) != len(hashes[modality]) {
			log.FromContext(ctx).V(logging.DEBUG).Info("mm_placeholders modality count differs from mm_routing_labels; dropping modality placeholders",
				"modality", modality, "labels", len(hashes[modality]), "placeholders", len(ranges))
			continue
		}
		if placeholders == nil {
			placeholders = make(map[string][]kvblock.PlaceholderRange, 1)
		}
		placeholders[modality] = ranges
	}
	return hashes, placeholders
}

// groupMMHashes groups SGLang's flat mm_hashes list by modality. When media
// counts match len(mmHashes), hashes split in SGLang's order (image, video,
// audio). Otherwise a single modality is inferred from present media fields.
func groupMMHashes(mmHashes []string, imageCount, videoCount, audioCount int) map[string][]string {
	hashes := make(map[string][]string, 1)
	if total := imageCount + videoCount + audioCount; total > 0 && total == len(mmHashes) {
		start := 0
		for _, entry := range []struct {
			modality reqcommon.Modality
			count    int
		}{
			{reqcommon.ModalityImage, imageCount},
			{reqcommon.ModalityVideo, videoCount},
			{reqcommon.ModalityAudio, audioCount},
		} {
			if entry.count == 0 {
				continue
			}
			hashes[string(entry.modality)] = mmHashes[start : start+entry.count]
			start += entry.count
		}
		return hashes
	}

	modality := reqcommon.ModalityImage
	switch {
	case videoCount > 0 && imageCount == 0 && audioCount == 0:
		modality = reqcommon.ModalityVideo
	case audioCount > 0 && imageCount == 0 && videoCount == 0:
		modality = reqcommon.ModalityAudio
	}
	hashes[string(modality)] = mmHashes
	return hashes
}

func hasAnyNonEmptyString(values []string) bool {
	for _, v := range values {
		if v != "" {
			return true
		}
	}
	return false
}

type sgLangResponse struct {
	// Index is the sample index of a streamed parallel-sampling event, absent
	// (zero) for a single-sample request.
	Index    int      `json:"index"`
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
	if contentType, _ := request.HeaderValue(headers, reqcommon.HeaderContentType); reqcommon.IsEventStream(contentType) {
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

var (
	finishReasonKey = []byte(`"` + reqcommon.FieldFinishReason + `"`)
	jsonNull        = []byte("null")
)

// hasFinishReason reports whether data contains a JSON "finish_reason" property
// with a non-null value. Every occurrence is checked so an earlier
// "finish_reason":null cannot hide a terminal finish_reason later on the line.
func hasFinishReason(data []byte) bool {
	rest := data
	for {
		idx := bytes.Index(rest, finishReasonKey)
		if idx < 0 {
			return false
		}
		rest = trimLeadingJSONSpace(rest[idx+len(finishReasonKey):])
		if len(rest) == 0 || rest[0] != ':' {
			continue
		}
		rest = trimLeadingJSONSpace(rest[1:])
		if len(rest) == 0 {
			return false
		}
		if !bytes.HasPrefix(rest, jsonNull) {
			return true
		}
		rest = rest[len(jsonNull):]
	}
}

func trimLeadingJSONSpace(b []byte) []byte {
	i := 0
	for i < len(b) {
		switch b[i] {
		case ' ', '\t', '\r', '\n':
			i++
		default:
			return b[i:]
		}
	}
	return nil
}

// parseStreamingResponse counts SSE data events and reads usage from terminal
// SGLang /generate events. Usage is that of the first sample that finished in
// the chunk. With sampling_params.n above 1 each sample streams under its own
// index and reports only its own completion count on its final event, so every
// finished sample is also listed in SampleCompletionTokens for the EPP to sum
// across chunks.
func parseStreamingResponse(body []byte) *fwkrh.ParsedResponse {
	parsed := &fwkrh.ParsedResponse{}
	for line := range bytes.SplitSeq(body, []byte("\n")) {
		data, ok := reqcommon.SSEDataPayload(bytes.TrimSuffix(line, []byte("\r")))
		if !ok || reqcommon.SSEIsDone(data) {
			continue
		}
		parsed.StreamedEvents++
		if !hasFinishReason(data) {
			continue
		}
		var event sgLangResponse
		if err := json.Unmarshal(data, &event); err != nil {
			continue
		}
		if !hasJSONValue(event.MetaInfo.FinishReason) {
			continue
		}
		if parsed.Usage == nil {
			parsed.Usage = event.MetaInfo.tokenUsage()
		}
		if event.MetaInfo.CompletionTokens != nil {
			if parsed.SampleCompletionTokens == nil {
				parsed.SampleCompletionTokens = make(map[int]int, 1)
			}
			parsed.SampleCompletionTokens[event.Index] = *event.MetaInfo.CompletionTokens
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
