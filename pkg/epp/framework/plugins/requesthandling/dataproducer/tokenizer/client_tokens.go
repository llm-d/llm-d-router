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

package tokenizer

import (
	"bytes"
	"context"
	"encoding/json"
	"strings"

	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	parserutil "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/util"
)

// expandedGeneratePrompt returns the prompt of a generate request whose
// token_ids hold one token per media item: the Coordinator sends the media as
// content_parts and describes the collapsed spans in
// x-llm-d-mm-placeholder-spans, which the Director drops unless the caller is
// trusted. Returns nil when there is nothing to expand. A header that does not
// describe token_ids is ignored, and the request is routed on the prompt as sent.
func expandedGeneratePrompt(ctx context.Context, request *scheduling.InferenceRequest) *fwkrequest.TokenizedRequest {
	generate := request.Body.Generate
	if generate == nil || len(generate.TokenIDs) == 0 || generate.Features != nil || !hasContentParts(request.Body) {
		return nil
	}
	value := request.Headers[reqcommon.MMPlaceholderSpansHeaderKey]
	if value == "" {
		return nil
	}
	spans, err := reqcommon.ParseMMPlaceholderSpans(value, len(generate.TokenIDs), maxEstimatedPromptTokens)
	if err != nil {
		log.FromContext(ctx).V(logging.DEFAULT).Info("ignoring "+reqcommon.MMPlaceholderSpansHeaderKey, "reason", err.Error())
		return nil
	}
	return &fwkrequest.TokenizedRequest{
		Prompts:   []fwkrequest.PromptTokens{reqcommon.ExpandMMPlaceholderSpans(generate.TokenIDs, spans)},
		CacheSalt: CacheSaltFromBody(request.Body),
	}
}

// hasContentParts reports whether body carries media as content_parts, which
// only vLLM's HTTP generate API has. A parser can keep the array as raw JSON.
func hasContentParts(body *fwkrequest.InferenceRequestBody) bool {
	payload, _ := body.Payload.(fwkrequest.PayloadMap)
	switch parts := payload["content_parts"].(type) {
	case []any:
		return len(parts) > 0
	case json.RawMessage:
		// The syntax is checked by then, so whatever follows the opening bracket
		// is an element or the closing one.
		elements, isArray := bytes.CutPrefix(bytes.TrimSpace(parts), []byte("["))
		return isArray && !bytes.HasPrefix(bytes.TrimSpace(elements), []byte("]"))
	default:
		return false
	}
}

// clientPromptTokenIDs returns the prompt token IDs a request already carries:
// a token-array completions prompt, a token-array embeddings input, or
// kv_transfer_params.prompt_token_ids on a text-only chat-path request (see
// chatPathTextOnly). Returns nil otherwise, when truncate_prompt_tokens is set
// on completions or embeddings, or when echo or return_prompt_text is set, since
// vLLM then transforms or renders the input instead of using the raw IDs. When
// the request carries IDs that are not used, ignored names the reason.
func clientPromptTokenIDs(body *fwkrequest.InferenceRequestBody) (ids [][]uint32, ignored string) {
	if body.Completions != nil {
		// The completions path reads the prompt; it does not read
		// kv_transfer_params.prompt_token_ids, so a text prompt must be rendered.
		if len(body.Completions.Prompt.TokenIDs) == 0 {
			return nil, ""
		}
		// vLLM truncates the prompt when truncate_prompt_tokens is set, so only a
		// render yields the tokens the engine serves.
		if hasTruncatePromptTokens(body) {
			return nil, "truncate_prompt_tokens is set"
		}
		return body.Completions.Prompt.TokenIDs, ""
	}
	if body.Embeddings != nil {
		if len(body.Embeddings.Input.TokenIDs) == 0 {
			return nil, ""
		}
		if hasTruncatePromptTokens(body) {
			return nil, "truncate_prompt_tokens is set"
		}
		return body.Embeddings.Input.TokenIDs, ""
	}
	payload, ok := body.Payload.(fwkrequest.PayloadMap)
	if !ok {
		return nil, ""
	}
	rawIDs, present := kvPromptTokenIDs(payload)
	switch {
	case !present:
		return nil, ""
	case !chatPathTextOnly(body):
		return nil, "request is outside the chat path or carries media"
	}
	if echo, _ := payload[reqcommon.FieldEcho].(bool); echo {
		return nil, "echo is set"
	}
	// vLLM renders chat completions and Responses requests that set
	// return_prompt_text; Messages requests drop the field on conversion.
	if returnPromptTextEnabled(body, payload) {
		return nil, "return_prompt_text is set"
	}
	if parsed := parseTokenIDList(rawIDs); parsed != nil {
		return [][]uint32{parsed}, ""
	}
	return nil, "malformed or empty"
}

// returnPromptTextEnabled reports whether vLLM renders the request instead of
// reusing kv_transfer_params.prompt_token_ids because the client asked for the
// prompt text. A Chat Completions request parses the field as a pydantic bool,
// so false, 0, and their spellings count as unset; a Responses request carries
// it as an extra field, where any value but false or null counts as set.
// Messages requests drop the field when vLLM converts them.
func returnPromptTextEnabled(body *fwkrequest.InferenceRequestBody, payload fwkrequest.PayloadMap) bool {
	if body.Messages != nil {
		return false
	}
	if body.ChatCompletions != nil {
		value, set := reqcommon.FieldValue(payload, reqcommon.FieldReturnPromptText)
		return set && pydanticBoolSet(value)
	}
	return reqcommon.BoolFieldEnabled(payload, reqcommon.FieldReturnPromptText)
}

// pydanticBoolSet reports whether pydantic reads a boolean field value as true.
// It accepts booleans, 0 and 1, and the true/false spellings in any letter case;
// a value it cannot parse reaches the worker as a request error, so count it as
// set.
func pydanticBoolSet(value any) bool {
	switch v := value.(type) {
	case bool:
		return v
	case float64:
		return v != 0
	case json.Number:
		if f, err := v.Float64(); err == nil {
			return f != 0
		}
	case int:
		return v != 0
	case int64:
		return v != 0
	case string:
		switch strings.ToLower(v) {
		case "0", "off", "f", "false", "n", "no":
			return false
		case "1", "on", "t", "true", "y", "yes":
			return true
		}
	}
	return true
}

// hasTruncatePromptTokens reports whether the request carries a non-null
// truncate_prompt_tokens parameter, either parsed onto InferenceRequestBody or
// present in a PayloadMap.
func hasTruncatePromptTokens(body *fwkrequest.InferenceRequestBody) bool {
	if body.TruncatePromptTokens {
		return true
	}
	payload, ok := body.Payload.(fwkrequest.PayloadMap)
	return ok && payload[reqcommon.FieldTruncatePromptTokens] != nil
}

// kvPromptTokenIDs returns the undecoded kv_transfer_params.prompt_token_ids
// value and whether the field is present.
func kvPromptTokenIDs(payload fwkrequest.PayloadMap) (any, bool) {
	switch v := payload[reqcommon.FieldKVTransferParams].(type) {
	case map[string]any:
		ids, ok := v[reqcommon.FieldPromptTokenIDs]
		return ids, ok
	case json.RawMessage:
		// Decode to raw values so the id array stays as bytes for
		// ParseTokenIDList.
		var params map[string]json.RawMessage
		if err := parserutil.Unmarshal(v, &params); err != nil {
			return nil, false
		}
		ids, ok := params[reqcommon.FieldPromptTokenIDs]
		return ids, ok
	}
	return nil, false
}

// chatPathTextOnly reports whether the request is one vLLM's chat path serves
// (chat completions, Messages, Responses) and carries no media part. vLLM's chat
// path consumes prompt_token_ids in place of templating and tokenizing the
// messages, but renders them when a part carries media, and only a render
// yields the multimodal features downstream plugins read.
func chatPathTextOnly(body *fwkrequest.InferenceRequestBody) bool {
	switch {
	case body.ChatCompletions != nil:
		for _, msg := range body.ChatCompletions.Messages() {
			for _, block := range msg.Content.Structured {
				if !isTextPartType(block.Type) {
					return false
				}
			}
		}
		return true
	case body.Messages != nil:
		for _, msg := range body.Messages.Messages() {
			for _, block := range msg.Content.Structured {
				if _, ok := reqcommon.MessagesBlockModality(block.Type); ok {
					return false
				}
				if block.Type == reqcommon.BlockTypeToolResult {
					for _, nested := range block.ToolResultContent().Structured {
						if _, ok := reqcommon.MessagesBlockModality(nested.Type); ok {
							return false
						}
					}
				}
			}
		}
		return true
	case body.Responses != nil:
		items, _ := body.Responses.Input().([]any)
		hasReasoningText, hasEncryptedContent := false, false
		for _, item := range items {
			itemMap, ok := item.(map[string]any)
			if !ok {
				continue
			}
			// vLLM rejects a reasoning item that carries encrypted_content.
			if hasNonEmptyResponsesField(itemMap["encrypted_content"]) {
				hasEncryptedContent = true
			}
			for _, array := range reqcommon.ItemPartArrays(itemMap, reqcommon.APITypeResponses) {
				for _, part := range array.Parts {
					partMap, ok := part.(map[string]any)
					if !ok {
						continue
					}
					partType, _ := partMap[reqcommon.FieldType].(string)
					// vLLM reads a reasoning item's text without checking the part type,
					// but rejects reasoning_text in a user message.
					if partType == "reasoning_text" && itemMap[reqcommon.FieldType] == responsesItemTypeReasoning {
						hasReasoningText = true
						continue
					}
					if !isTextPartType(partType) {
						return false
					}
				}
			}
		}
		return !hasReasoningText || (!hasEncryptedContent && !responsesNeedsRender(body))
	}
	return false
}

// responsesNeedsRender reports whether vLLM may render a Responses request
// instead of using the client's IDs: it does so to return the prompt text or
// echo, and when the stored turn behind previous_response_id carries media,
// which the request does not show.
func responsesNeedsRender(body *fwkrequest.InferenceRequestBody) bool {
	payload, _ := body.Payload.(fwkrequest.PayloadMap)
	return body.Responses.PreviousResponseID != "" ||
		reqcommon.BoolFieldEnabled(payload, reqcommon.FieldReturnPromptText) ||
		reqcommon.BoolFieldEnabled(payload, reqcommon.FieldEcho)
}

// isTextPartType reports whether a chat or Responses content part of this type
// counts as text for the prompt_token_ids check. The set matches vLLM's
// TEXT_PART_TYPES. The ContentBlock decoder types an untyped part by its media
// field, so an untyped media part is not text here.
func isTextPartType(partType string) bool {
	switch partType {
	case reqcommon.PartTypeText, reqcommon.PartTypeInputText, reqcommon.PartTypeOutputText, reqcommon.PartTypeRefusal, blockTypeThinking:
		return true
	}
	return false
}

// parseTokenIDList converts a prompt_token_ids value to token IDs. The value is
// raw JSON when the envelope kept kv_transfer_params opaque, a decoded list
// whose numbers are json.Number or float64, or a []uint32 a plugin set
// in-process on the payload map. Returns nil for an absent, empty, or malformed value, so
// tokenization proceeds normally.
func parseTokenIDList(value any) []uint32 {
	switch v := value.(type) {
	case []uint32:
		if len(v) > 0 {
			return v
		}
	case json.RawMessage:
		// Reads every number form the decoded paths below read: the
		// canonical integers, whole decimals, and exponents. Returns nil for
		// an empty, trailing, or malformed value, which they refuse too.
		ids, _, _ := reqcommon.ParseTokenIDList(v)
		return ids
	case []any:
		ids, err := reqcommon.ParseTokenIDs(v)
		if err != nil {
			return nil
		}
		if len(ids) > 0 {
			return ids
		}
	}
	return nil
}
