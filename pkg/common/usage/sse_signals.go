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

package usage

import (
	"bytes"
	"encoding/json"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

const fieldItem = "item"

var (
	signalFinishReasonKey          = []byte(`"` + reqcommon.FieldFinishReason + `"`)
	signalStopReasonKey            = []byte(`"` + reqcommon.FieldStopReason + `"`)
	signalToolCallsKey             = []byte(`"` + reqcommon.FieldToolCalls + `"`)
	signalFunctionCallKey          = []byte(`"` + reqcommon.FieldFunctionCall + `"`)
	signalToolUseBytes             = []byte(`"` + reqcommon.BlockTypeToolUse + `"`)
	signalResponsesCompletedBytes  = []byte(`"` + reqcommon.ResponsesEventCompleted + `"`)
	signalResponsesIncompleteBytes = []byte(`"` + reqcommon.ResponsesEventIncomplete + `"`)
	signalResponsesFailedBytes     = []byte(`"` + reqcommon.ResponsesEventFailed + `"`)
	signalJSONNull                 = []byte("null")
)

// ResponsesStatusFinishReason maps an OpenAI Responses API terminal status and
// incomplete_details.reason to the canonical finish reason reported by EPP
// parsers and SSEResponseObserver.
func ResponsesStatusFinishReason(status, incompleteReason string, hasToolCalls bool) string {
	switch status {
	case "completed":
		if hasToolCalls {
			return reqcommon.FinishReasonToolCalls
		}
		return reqcommon.FinishReasonStop
	case "incomplete":
		if incompleteReason == reqcommon.FieldMaxOutputTokens {
			return reqcommon.FinishReasonLength
		}
		if incompleteReason != "" {
			return incompleteReason
		}
		return "incomplete"
	case "failed":
		return "failed"
	default:
		return ""
	}
}

// hasResponseSignalMarker reports whether payload contains any JSON marker
// that can produce a finish reason or tool-call signal. It allocates nothing
// and skips null/empty placeholders ("finish_reason":null, "stop_reason":null,
// "tool_calls":[], "function_call":null) emitted on routine streaming deltas.
func hasResponseSignalMarker(payload []byte) bool {
	return hasNonNullStringField(payload, signalFinishReasonKey) ||
		hasNonNullStringField(payload, signalStopReasonKey) ||
		hasNonEmptyArrayField(payload, signalToolCallsKey) ||
		hasNonNullKeyOrValue(payload, signalFunctionCallKey) ||
		bytes.Contains(payload, signalToolUseBytes) ||
		hasResponsesTerminalMarker(payload)
}

func hasResponsesTerminalMarker(payload []byte) bool {
	return bytes.Contains(payload, signalResponsesCompletedBytes) ||
		bytes.Contains(payload, signalResponsesIncompleteBytes) ||
		bytes.Contains(payload, signalResponsesFailedBytes)
}

// hasNonNullStringField reports whether payload contains a JSON property key
// whose value starts with '"', skipping null values without allocating.
func hasNonNullStringField(payload, key []byte) bool {
	rest := payload
	for {
		idx := bytes.Index(rest, key)
		if idx < 0 {
			return false
		}
		rest = trimLeadingJSONSpace(rest[idx+len(key):])
		if len(rest) == 0 || rest[0] != ':' {
			continue
		}
		rest = trimLeadingJSONSpace(rest[1:])
		if len(rest) > 0 && rest[0] == '"' {
			return true
		}
	}
}

// hasNonEmptyArrayField reports whether payload contains a JSON property key
// whose value starts with '[' followed by something other than ']'.
func hasNonEmptyArrayField(payload, key []byte) bool {
	rest := payload
	for {
		idx := bytes.Index(rest, key)
		if idx < 0 {
			return false
		}
		rest = trimLeadingJSONSpace(rest[idx+len(key):])
		if len(rest) == 0 || rest[0] != ':' {
			continue
		}
		rest = trimLeadingJSONSpace(rest[1:])
		if len(rest) == 0 || rest[0] != '[' {
			continue
		}
		rest = trimLeadingJSONSpace(rest[1:])
		if len(rest) > 0 && rest[0] != ']' {
			return true
		}
	}
}

// hasNonNullKeyOrValue reports whether token appears in payload either as a
// JSON value (for example "type":"function_call") or as a property key whose
// value is not null.
func hasNonNullKeyOrValue(payload, token []byte) bool {
	rest := payload
	for {
		idx := bytes.Index(rest, token)
		if idx < 0 {
			return false
		}
		rest = trimLeadingJSONSpace(rest[idx+len(token):])
		if len(rest) == 0 || rest[0] != ':' {
			return true
		}
		rest = trimLeadingJSONSpace(rest[1:])
		if len(rest) > 0 && !bytes.HasPrefix(rest, signalJSONNull) {
			return true
		}
	}
}

func trimLeadingJSONSpace(b []byte) []byte {
	for len(b) > 0 {
		switch b[0] {
		case ' ', '\t', '\r', '\n':
			b = b[1:]
		default:
			return b
		}
	}
	return b
}

func hasNonNullJSON(raw json.RawMessage) bool {
	trimmed := bytes.TrimSpace(raw)
	return len(trimmed) > 0 && !bytes.Equal(trimmed, signalJSONNull)
}

// extractSSESignals decodes finish-reason and tool-call signals from one SSE
// data JSON payload across OpenAI Chat/Completions, OpenAI Responses, and
// Anthropic Messages streams.
func extractSSESignals(payload []byte) (finishReason string, hasToolCalls bool) {
	var env struct {
		Type         string          `json:"type"`
		Choices      json.RawMessage `json:"choices"`
		Item         json.RawMessage `json:"item"`
		Response     json.RawMessage `json:"response"`
		Delta        json.RawMessage `json:"delta"`
		ContentBlock json.RawMessage `json:"content_block"`
	}
	if err := json.Unmarshal(payload, &env); err != nil {
		return "", false
	}
	return extractRawSSESignals(env.Type, env.Choices, env.Item, env.Response, env.Delta, env.ContentBlock)
}

// extractRawSSESignals reads finish-reason and tool-call signals from raw JSON
// fields of a single SSE data frame.
func extractRawSSESignals(
	eventType string,
	rawChoices, rawItem, rawResponse, rawDelta, rawContentBlock json.RawMessage,
) (finishReason string, hasToolCalls bool) {
	if len(rawChoices) > 0 && hasResponseSignalMarker(rawChoices) {
		var choices []struct {
			Index        int    `json:"index"`
			FinishReason string `json:"finish_reason"`
			Delta        struct {
				ToolCalls    []json.RawMessage `json:"tool_calls"`
				FunctionCall json.RawMessage   `json:"function_call"`
			} `json:"delta"`
		}
		if json.Unmarshal(rawChoices, &choices) == nil {
			for i := range choices {
				ch := &choices[i]
				if ch.Index == 0 && ch.FinishReason != "" {
					finishReason = ch.FinishReason
				}
				if ch.FinishReason == reqcommon.FinishReasonToolCalls ||
					ch.FinishReason == reqcommon.FinishReasonFunctionCall ||
					len(ch.Delta.ToolCalls) > 0 ||
					hasNonNullJSON(ch.Delta.FunctionCall) {
					hasToolCalls = true
				}
			}
		}
	}
	if len(rawItem) > 0 && bytes.Contains(rawItem, signalFunctionCallKey) {
		var item struct {
			Type string `json:"type"`
		}
		if json.Unmarshal(rawItem, &item) == nil && item.Type == reqcommon.ResponsesItemTypeFunctionCall {
			hasToolCalls = true
		}
	}
	if reqcommon.IsResponsesTerminalEvent(eventType) && len(rawResponse) > 0 {
		var resp struct {
			Status            string `json:"status"`
			IncompleteDetails *struct {
				Reason string `json:"reason"`
			} `json:"incomplete_details"`
			Output []struct {
				Type string `json:"type"`
			} `json:"output"`
		}
		if json.Unmarshal(rawResponse, &resp) == nil {
			for i := range resp.Output {
				if resp.Output[i].Type == reqcommon.ResponsesItemTypeFunctionCall {
					hasToolCalls = true
					break
				}
			}
			var incompleteReason string
			if resp.IncompleteDetails != nil {
				incompleteReason = resp.IncompleteDetails.Reason
			}
			if fr := ResponsesStatusFinishReason(resp.Status, incompleteReason, hasToolCalls); fr != "" {
				finishReason = fr
			}
		}
	}
	switch eventType {
	case reqcommon.MessageEventContentBlockStart:
		if len(rawContentBlock) > 0 && bytes.Contains(rawContentBlock, signalToolUseBytes) {
			var block struct {
				Type string `json:"type"`
			}
			if json.Unmarshal(rawContentBlock, &block) == nil && block.Type == reqcommon.BlockTypeToolUse {
				hasToolCalls = true
			}
		}
	case reqcommon.MessageEventDelta:
		if len(rawDelta) > 0 && hasNonNullStringField(rawDelta, signalStopReasonKey) {
			var delta struct {
				StopReason string `json:"stop_reason"`
			}
			if json.Unmarshal(rawDelta, &delta) == nil && delta.StopReason != "" {
				finishReason = delta.StopReason
				if delta.StopReason == reqcommon.StopReasonToolUse {
					hasToolCalls = true
				}
			}
		}
	}
	return finishReason, hasToolCalls
}
