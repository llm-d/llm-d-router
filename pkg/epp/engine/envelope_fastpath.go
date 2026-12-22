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

package engine

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"strings"
	"time"

	"k8s.io/utils/ptr"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	reqdataprodprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/approximateprefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
	mmproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/multimodal"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/forwardtokens"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/anthropic"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	parserutil "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/util"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/outlenbucket"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/screener/disaggregatedsetrollout"
	rendezvousfilter "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/rendezvous"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// envelopePluginReqs records active plugin constraints on the zero-copy
// envelope-only fast path in Session.onRequestBody. Computed once per Engine.
type envelopePluginReqs struct {
	// disabled is true when an active plugin unconditionally reads decoded
	// protocol structs (ChatCompletions, Messages, Responses, Completions).
	disabled bool
	// vllmTokenProducer is true when token-producer is active with the vllm
	// backend; the fast path is then allowed only when ctx carries a rendered
	// PromptTokens from an upstream in-process render step.
	vllmTokenProducer bool
	// inFlightLoad is true when in-flight-load-producer is active; the fast
	// path falls back for requests carrying fields it reads from typed structs
	// (modalities on chat completions, multi-prompt completions, prompt_embeds).
	inFlightLoad bool
}

type pluginLister interface {
	Plugins() []fwkplugin.Plugin
}

type tokenizerBackendReporter interface {
	Backend() string
}

// resolveEnvelopePluginReqs inspects all plugins reachable through handle and
// director to determine whether envelope-only request parsing is safe.
func resolveEnvelopePluginReqs(handle fwkplugin.HandlePlugins, director Director) envelopePluginReqs {
	var reqs envelopePluginReqs
	classify := func(p fwkplugin.Plugin) {
		if p == nil {
			return
		}
		switch p.TypedName().Type {
		case outlenbucket.PluginType,
			forwardtokens.PluginType,
			mmproducer.ProducerType,
			reqdataprodprefix.ApproxPrefixCachePluginType,
			reqdataprodprefix.MultiClusterPluginType,
			rendezvousfilter.MultiClusterFilterType,
			disaggregatedsetrollout.PluginType:
			reqs.disabled = true
		case tokenizer.PluginType:
			if br, ok := p.(tokenizerBackendReporter); ok && br.Backend() == tokenizer.BackendVLLM {
				reqs.vllmTokenProducer = true
			} else {
				reqs.disabled = true
			}
		case inflightload.InFlightLoadProducerType:
			reqs.inFlightLoad = true
		}
	}
	if handle != nil {
		for _, p := range handle.GetAllPluginsWithNames() {
			classify(p)
		}
	}
	if director != nil {
		lister, ok := director.(pluginLister)
		if !ok {
			reqs.disabled = true
			return reqs
		}
		for _, p := range lister.Plugins() {
			classify(p)
		}
	}
	return reqs
}

var (
	errIneligibleEnvelope = errors.New("ineligible envelope")

	chatEnvelopeRawFields        = []string{reqcommon.FieldPrompt}
	completionsEnvelopeRawFields = []string{reqcommon.FieldPrompt}
	responsesEnvelopeRawFields   = []string{reqcommon.FieldInput, reqcommon.FieldInstructions}
	messagesEnvelopeRawFields    = []string{"system"}
)

func envelopeRawFieldsForAPI(apiType reqcommon.APIType) []string {
	switch apiType {
	case reqcommon.APITypeChatCompletions:
		return chatEnvelopeRawFields
	case reqcommon.APITypeCompletions:
		return completionsEnvelopeRawFields
	case reqcommon.APITypeResponses:
		return responsesEnvelopeRawFields
	case reqcommon.APITypeMessages:
		return messagesEnvelopeRawFields
	default:
		return nil
	}
}

// envelopeAPIType returns the API type when parser is a supported built-in
// JSON parser and path is an eligible inference endpoint. Render endpoints,
// count_tokens, multipart/binary endpoints, embeddings, conversations,
// decisions, and custom Parser plugins return false so they fall back to
// parser.ParseRequest.
func envelopeAPIType(parser fwkrh.Parser, path string) (reqcommon.APIType, bool) {
	switch parser.(type) {
	case *openai.OpenAIParser:
		switch {
		case fwkrequest.MatchPathSuffix(path, "/chat/completions"):
			return reqcommon.APITypeChatCompletions, true
		case fwkrequest.MatchPathSuffix(path, "/completions"):
			return reqcommon.APITypeCompletions, true
		case fwkrequest.MatchPathSuffix(path, "/responses"):
			return reqcommon.APITypeResponses, true
		default:
			return 0, false
		}
	case *anthropic.AnthropicParser:
		if fwkrequest.MatchPathSuffix(path, "/messages") {
			return reqcommon.APITypeMessages, true
		}
		return 0, false
	default:
		return 0, false
	}
}

// tryParseEnvelope attempts the single-pass zero-copy envelope fast path for
// Session.onRequestBody when no active plugin or telemetry mode requires
// decoded typed protocol structs. It keeps large prompt and multimodal payloads
// as zero-copy json.RawMessage slices into rawBody while enforcing the same
// structural invariants as the built-in parsers. Any parse error, type
// mismatch, or ineligible field returns (nil, false) so the caller falls back
// to parser.ParseRequest for identical error messages and edge-case semantics.
func (s *Session) tryParseEnvelope(ctx context.Context, parser fwkrh.Parser, rawBody []byte) (*fwkrh.ParseResult, bool) {
	if parser == nil || s.Request == nil || s.deps.ToolCallingTelemetryEnabled {
		return nil, false
	}
	reqs := s.deps.envelopeReqs
	if reqs.disabled {
		return nil, false
	}
	if reqs.vllmTokenProducer && reqcommon.PreTokenizedPromptFromContext(ctx) == nil {
		return nil, false
	}
	apiType, supported := envelopeAPIType(parser, fwkrequest.GetRequestPath(s.Request.Headers))
	if !supported {
		return nil, false
	}

	before := time.Now()
	bodyMap, err := parserutil.UnmarshalEnvelope(rawBody, envelopeRawFieldsForAPI(apiType)...)
	if err != nil {
		return nil, false
	}
	if !eligibleRawEnvelope(apiType, bodyMap, reqs) {
		return nil, false
	}
	parsedBody, ok := buildEnvelopeInferenceBody(apiType, fwkrequest.PayloadMap(bodyMap), rawBody)
	if !ok {
		return nil, false
	}
	metrics.RecordPluginProcessingLatency(fwkrh.RequestParsingExtensionPoint, parser.TypedName().Type, parser.TypedName().Name, time.Since(before))
	return &fwkrh.ParseResult{
		Body:          parsedBody,
		JSONValidated: true,
	}, true
}

// buildEnvelopeInferenceBody constructs an InferenceRequestBody with PayloadMap
// and all routing-envelope fields populated to match the corresponding built-in
// parser.
func buildEnvelopeInferenceBody(apiType reqcommon.APIType, payload fwkrequest.PayloadMap, rawBody []byte) (*fwkrequest.InferenceRequestBody, bool) {
	stream, err := reqcommon.StreamRequested(payload)
	if err != nil {
		return nil, false
	}
	body := &fwkrequest.InferenceRequestBody{
		Payload: payload,
		RawBody: rawBody,
		Stream:  stream,
	}
	if val, present := reqcommon.FieldValue(payload, reqcommon.FieldModel); present {
		if model, ok := val.(string); ok {
			body.Model = model
		}
	}
	if _, present := reqcommon.FieldValue(payload, reqcommon.FieldTruncatePromptTokens); present {
		body.TruncatePromptTokens = true
	} else if apiType == reqcommon.APITypeResponses && hasResponsesTruncation(payload) {
		body.TruncatePromptTokens = true
	}
	if n, ok := reqcommon.OutputTokenLimit(payload, apiType); ok {
		body.MaxOutputTokens = ptr.To(int64(n))
	}
	return body, true
}

// hasResponsesTruncation matches OpenAIParser's Responses truncation rule:
// any present "truncation" key (including explicit JSON null) other than
// "disabled" counts as automatic truncation.
func hasResponsesTruncation(payload fwkrequest.PayloadMap) bool {
	if _, present := payload["truncation"]; !present {
		return false
	}
	val, nonNull := reqcommon.FieldValue(payload, "truncation")
	if !nonNull {
		return true
	}
	s, ok := val.(string)
	return !ok || s != "disabled"
}

// eligibleRawEnvelope verifies zero-allocation envelope and structural
// invariants matching the built-in OpenAI and Anthropic parsers on raw JSON
// slices returned by parserutil.UnmarshalEnvelope.
func eligibleRawEnvelope(apiType reqcommon.APIType, bodyMap map[string]any, reqs envelopePluginReqs) bool {
	stream, err := reqcommon.StreamRequested(bodyMap)
	if err != nil {
		return false
	}
	if val, present := reqcommon.FieldValue(bodyMap, reqcommon.FieldCacheSalt); present {
		if _, ok := val.(string); !ok {
			return false
		}
	}
	if val, present := reqcommon.FieldValue(bodyMap, reqcommon.FieldModel); present {
		if _, ok := val.(string); !ok {
			return false
		}
	}
	switch apiType {
	case reqcommon.APITypeChatCompletions:
		if reqs.inFlightLoad {
			if _, present := reqcommon.FieldValue(bodyMap, "modalities"); present {
				return false
			}
		}
		if !validJSONObjectArray(bodyMap["messages"], false) {
			return false
		}
		if !validOptionalJSONArray(bodyMap["tools"]) ||
			!validOptionalJSONArray(bodyMap["documents"]) ||
			!validOptionalJSONStringArray(bodyMap["modalities"]) ||
			!validOptionalString(bodyMap["chat_template"]) ||
			!validOptionalBool(bodyMap["return_assistant_tokens_mask"]) ||
			!validOptionalBool(bodyMap["continue_final_message"]) ||
			!validOptionalBool(bodyMap["add_generation_prompt"]) ||
			!validOptionalJSONObject(bodyMap["chat_template_kwargs"]) {
			return false
		}
	case reqcommon.APITypeMessages:
		if !validJSONObjectArray(bodyMap["messages"], false) {
			return false
		}
		if !validOptionalAnthropicSystem(bodyMap["system"]) {
			return false
		}
		if !isNullOrAbsent(bodyMap["tools"]) && !validJSONObjectArray(bodyMap["tools"], true) {
			return false
		}
	case reqcommon.APITypeResponses:
		if !hasNonNullJSONValue(bodyMap[reqcommon.FieldInput]) {
			return false
		}
		if !validOptionalString(bodyMap["previous_response_id"]) {
			return false
		}
		if hasCaseVariantKey(bodyMap, reqcommon.FieldInput) ||
			hasCaseVariantKey(bodyMap, reqcommon.FieldCacheSalt) ||
			hasCaseVariantKey(bodyMap, "previous_response_id") {
			return false
		}
	case reqcommon.APITypeCompletions:
		prompt, ok := bodyMap[reqcommon.FieldPrompt]
		if !ok || !validNonEmptyJSONStringRaw(prompt) {
			return false
		}
		if _, hasEmbeds := bodyMap[reqcommon.FieldPromptEmbeds]; hasEmbeds {
			return false
		}
		if (stream || reqs.inFlightLoad) && isJSONArrayValue(prompt) {
			// Streamed multi-prompt completions need ObserveBatchPrefill, and
			// in-flight-load-producer reads Completions.Prompt element counts.
			return false
		}
		if hasCaseVariantKey(bodyMap, reqcommon.FieldPrompt) ||
			hasCaseVariantKey(bodyMap, reqcommon.FieldCacheSalt) {
			return false
		}
	default:
		return false
	}
	return true
}

func hasNonNullJSONValue(v any) bool {
	if v == nil {
		return false
	}
	if raw, ok := v.(json.RawMessage); ok {
		trimmed := bytes.TrimSpace(raw)
		return len(trimmed) > 0 && !bytes.Equal(trimmed, []byte("null"))
	}
	return true
}

func isJSONArrayValue(v any) bool {
	switch val := v.(type) {
	case []any, []string, []int, []uint32:
		return true
	case json.RawMessage:
		trimmed := bytes.TrimSpace(val)
		return len(trimmed) > 0 && trimmed[0] == '['
	default:
		return false
	}
}

func isNullOrAbsent(v any) bool {
	if v == nil {
		return true
	}
	if raw, ok := v.(json.RawMessage); ok {
		return bytes.Equal(bytes.TrimSpace(raw), []byte("null"))
	}
	return false
}

func validOptionalString(v any) bool {
	if isNullOrAbsent(v) {
		return true
	}
	_, ok := v.(string)
	return ok
}

func validOptionalBool(v any) bool {
	if isNullOrAbsent(v) {
		return true
	}
	_, ok := v.(bool)
	return ok
}

func validOptionalJSONArray(v any) bool {
	if isNullOrAbsent(v) {
		return true
	}
	raw, ok := v.(json.RawMessage)
	if !ok {
		return false
	}
	trimmed := bytes.TrimSpace(raw)
	return len(trimmed) >= 2 && trimmed[0] == '[' && trimmed[len(trimmed)-1] == ']'
}

func validOptionalJSONObject(v any) bool {
	if isNullOrAbsent(v) {
		return true
	}
	raw, ok := v.(json.RawMessage)
	if !ok {
		return false
	}
	trimmed := bytes.TrimSpace(raw)
	return len(trimmed) >= 2 && trimmed[0] == '{' && trimmed[len(trimmed)-1] == '}'
}

func validOptionalJSONStringArray(v any) bool {
	if isNullOrAbsent(v) {
		return true
	}
	raw, ok := v.(json.RawMessage)
	if !ok {
		return false
	}
	valid, err := reqcommon.VisitJSONArrayElements(raw, func(elem json.RawMessage) error {
		trimmed := bytes.TrimSpace(elem)
		if len(trimmed) < 2 || trimmed[0] != '"' {
			return errIneligibleEnvelope
		}
		return nil
	})
	return valid && err == nil
}

func validJSONObjectArray(v any, allowEmpty bool) bool {
	raw, ok := v.(json.RawMessage)
	if !ok {
		return false
	}
	count := 0
	valid, err := reqcommon.VisitJSONArrayElements(raw, func(elem json.RawMessage) error {
		trimmed := bytes.TrimSpace(elem)
		if len(trimmed) == 0 || trimmed[0] != '{' {
			return errIneligibleEnvelope
		}
		count++
		return nil
	})
	return valid && err == nil && (allowEmpty || count > 0)
}

func validOptionalAnthropicSystem(v any) bool {
	if isNullOrAbsent(v) {
		return true
	}
	raw, ok := v.(json.RawMessage)
	if !ok {
		return false
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return false
	}
	if trimmed[0] == '"' {
		return len(trimmed) >= 2 && trimmed[len(trimmed)-1] == '"'
	}
	if trimmed[0] == '[' {
		return validJSONObjectArray(raw, true)
	}
	return false
}

func validNonEmptyJSONStringRaw(v any) bool {
	raw, ok := v.(json.RawMessage)
	if !ok {
		return false
	}
	trimmed := bytes.TrimSpace(raw)
	return len(trimmed) > 2 && trimmed[0] == '"' && trimmed[len(trimmed)-1] == '"'
}

func hasCaseVariantKey(bodyMap map[string]any, exact string) bool {
	for k := range bodyMap {
		if k != exact && strings.EqualFold(k, exact) {
			return true
		}
	}
	return false
}
