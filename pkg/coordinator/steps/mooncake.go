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
	"bytes"
	"encoding/json"
	"fmt"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// mooncakeMediaPartTypes are the chat content part types that carry media to
// a worker: the request forms a client sends and the embeds forms an encoder
// rewrites them to before prefill.
var mooncakeMediaPartTypes = map[string]bool{
	reqcommon.PartTypeImageURL:    true,
	reqcommon.PartTypeAudioURL:    true,
	reqcommon.PartTypeInputAudio:  true,
	reqcommon.PartTypeVideoURL:    true,
	reqcommon.PartTypeInputImage:  true,
	reqcommon.PartTypeImageEmbeds: true,
	reqcommon.PartTypeAudioEmbeds: true,
	reqcommon.PartTypeVideoEmbeds: true,
}

// ValidateMooncakeRequest reports whether a request can be served over the
// Mooncake handoff at all. The coordinator server calls it before
// scheduling, so a request the handoff cannot carry is rejected instead of
// consuming a prefill slot; the prefill and decode steps call it again for
// callers that drive the pipeline directly.
func ValidateMooncakeRequest(reqCtx *pipeline.RequestContext) error {
	apiType, matched := reqcommon.MatchAPIType(reqCtx.OriginalPath)
	if reqCtx.GRPC != nil || !matched || apiType != reqcommon.APITypeChatCompletions {
		return fmt.Errorf("%w: %s requires HTTP chat completions", pipeline.ErrBadRequest, kv.Mooncake)
	}
	hasMedia, err := mooncakeHasMediaPart(reqCtx.Body)
	if err != nil {
		return fmt.Errorf("%w: %s cannot inspect request messages: %v", pipeline.ErrBadRequest, kv.Mooncake, err)
	}
	if hasMedia || len(reqCtx.MultimodalEntries) > 0 || len(clientMediaParts(reqCtx)) > 0 {
		return fmt.Errorf("%w: %s requires text-only input", pipeline.ErrBadRequest, kv.Mooncake)
	}
	return validateMooncakeChoiceCount(reqCtx.Body, apiType)
}

// validateMooncakeChoiceCount rejects every request whose completion count is
// not exactly one. A supplied n is checked structurally: OutputChoiceCount
// falls back to 1 when n fails to parse, which would let a value the workers
// still honour through the guard.
func validateMooncakeChoiceCount(body map[string]any, apiType reqcommon.APIType) error {
	notOne := fmt.Errorf("%w: %s requires one completion", pipeline.ErrBadRequest, kv.Mooncake)
	if apiType != reqcommon.APITypeChatCompletions {
		return notOne
	}
	value, set := reqcommon.FieldValue(body, reqcommon.FieldN)
	if !set {
		return nil
	}
	n, err := reqcommon.NonNegativeInt(value)
	if err != nil || n != 1 {
		return notOne
	}
	return nil
}

// mooncakeHasMediaPart reports whether any message content part is a media
// part. NormalizeChatPart applies the worker's type inference, while explicit
// types also cover media the request-form helpers do not model, such as
// encoder-produced embeds.
//
// An error means the messages could not be scanned; the request is then
// rejected rather than admitted as text-only.
func mooncakeHasMediaPart(body map[string]any) (bool, error) {
	// The server keeps fields outside inspectedRequestFields as raw JSON, so
	// messages arrives as json.RawMessage; a caller that already parsed it
	// passes []any.
	var messages []any
	switch raw := body[reqcommon.FieldMessages].(type) {
	case nil:
		return false, nil
	case []any:
		messages = raw
	case json.RawMessage:
		decoder := json.NewDecoder(bytes.NewReader(raw))
		// Numbers are kept as json.Number: a value outside float64's range
		// fails the decode and would hide the media next to it.
		decoder.UseNumber()
		if err := decoder.Decode(&messages); err != nil {
			return false, fmt.Errorf("decode %s: %w", reqcommon.FieldMessages, err)
		}
	default:
		return false, fmt.Errorf("%s is %T, want an array", reqcommon.FieldMessages, raw)
	}
	for _, message := range messages {
		entry, ok := message.(map[string]any)
		if !ok {
			continue
		}
		parts, ok := entry["content"].([]any)
		if !ok {
			continue
		}
		for _, part := range parts {
			fields, ok := part.(map[string]any)
			if !ok {
				continue
			}
			partType := reqcommon.NormalizeChatPart(fields)
			if mooncakeMediaPartTypes[partType] {
				return true, nil
			}
		}
	}
	return false, nil
}
