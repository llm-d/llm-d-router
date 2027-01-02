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

package request

import (
	"encoding/json"
	"slices"

	"github.com/google/uuid"
)

// Fields and values of the vLLM kv_hints envelope.
const (
	fieldKVHintsProtocolVersion = "protocol_version"
	fieldKVHintsMessageID       = "message_id"
	fieldKVHintsActions         = "actions"
	fieldKVHintActionID         = "action_id"
	fieldKVHintActionType       = "action_type"
	fieldKVHintActionVersion    = "action_version"
	fieldKVHintPayload          = "payload"
	fieldKVHintScope            = "scope"

	kvHintsProtocolVersion     = "0.1"
	kvHintCPUInvalidate        = "cpu.invalidate"
	kvHintCPUInvalidateVersion = "1.0"
	kvHintScopePromotions      = "promotions"
)

// AddDropPulledCopyHint adds the kv_hints action that makes a vLLM engine drop,
// when the request finishes, the CPU copies the request fetched from a peer or
// another secondary tier. Copies the engine already held, and those it stores
// from the GPU, stay. The action joins the envelope the body already carries,
// or a new one, unless that envelope has it already. It reports false, and
// leaves the body as is, when the body's kv_hints is not an envelope of the
// protocol version the action belongs to.
func AddDropPulledCopyHint(body map[string]any) bool {
	envelope, actions, ok := kvHintsEnvelope(body)
	if !ok {
		return false
	}
	if envelope != nil && !isJSONString(envelope[fieldKVHintsProtocolVersion], kvHintsProtocolVersion) {
		return false
	}
	if slices.ContainsFunc(actions, isDropPulledCopyHint) {
		return true
	}
	if envelope == nil {
		envelope = map[string]any{
			fieldKVHintsProtocolVersion: kvHintsProtocolVersion,
			fieldKVHintsMessageID:       uuid.NewString(),
		}
	}
	envelope[fieldKVHintsActions] = append(actions, map[string]any{
		// The engine ignores an action whose ID repeats in the envelope.
		fieldKVHintActionID:      uuid.NewString(),
		fieldKVHintActionType:    kvHintCPUInvalidate,
		fieldKVHintActionVersion: kvHintCPUInvalidateVersion,
		fieldKVHintPayload:       map[string]any{fieldKVHintScope: kvHintScopePromotions},
	})
	body[FieldKVHints] = envelope
	return true
}

// TakeDropPulledCopyHint removes the actions AddDropPulledCopyHint adds and
// reports whether the body carried one. Other actions stay. An envelope left
// without actions is removed with them.
func TakeDropPulledCopyHint(body map[string]any) bool {
	envelope, actions, ok := kvHintsEnvelope(body)
	if !ok || envelope == nil {
		return false
	}
	kept := make([]any, 0, len(actions))
	for _, action := range actions {
		if !isDropPulledCopyHint(action) {
			kept = append(kept, action)
		}
	}
	if len(kept) == len(actions) {
		return false
	}
	if len(kept) == 0 {
		delete(body, FieldKVHints)
		return true
	}
	envelope[fieldKVHintsActions] = kept
	body[FieldKVHints] = envelope
	return true
}

// kvHintsEnvelope returns a copy of the body's kv_hints object and its actions.
// The envelope is nil when the body carries none. ok is false when the field is
// not an object with an actions list. A json.RawMessage is decoded one level at
// a time, so the values of other actions keep their bytes.
func kvHintsEnvelope(body map[string]any) (envelope map[string]any, actions []any, ok bool) {
	switch hints := body[FieldKVHints].(type) {
	case nil:
		return nil, nil, true
	case map[string]any:
		actions, ok = hints[fieldKVHintsActions].([]any)
		if !ok {
			return nil, nil, false
		}
		envelope = make(map[string]any, len(hints))
		for key, value := range hints {
			envelope[key] = value
		}
		return envelope, actions[:len(actions):len(actions)], true
	case json.RawMessage:
		var fields map[string]json.RawMessage
		if json.Unmarshal(hints, &fields) != nil {
			return nil, nil, false
		}
		if fields == nil {
			return nil, nil, true
		}
		var rawActions []json.RawMessage
		if json.Unmarshal(fields[fieldKVHintsActions], &rawActions) != nil || rawActions == nil {
			return nil, nil, false
		}
		envelope = make(map[string]any, len(fields))
		for key, value := range fields {
			envelope[key] = value
		}
		actions = make([]any, len(rawActions))
		for i, action := range rawActions {
			actions[i] = action
		}
		return envelope, actions, true
	default:
		return nil, nil, false
	}
}

// isJSONString reports whether value, decoded or raw, is the JSON string want.
func isJSONString(value any, want string) bool {
	if raw, ok := value.(json.RawMessage); ok {
		var decoded any
		return json.Unmarshal(raw, &decoded) == nil && decoded == want
	}
	return value == want
}

func isDropPulledCopyHint(action any) bool {
	switch a := action.(type) {
	case map[string]any:
		payload, _ := a[fieldKVHintPayload].(map[string]any)
		return a[fieldKVHintActionType] == kvHintCPUInvalidate && payload[fieldKVHintScope] == kvHintScopePromotions
	case json.RawMessage:
		var decoded struct {
			ActionType string `json:"action_type"`
			Payload    struct {
				Scope any `json:"scope"`
			} `json:"payload"`
		}
		return json.Unmarshal(a, &decoded) == nil &&
			decoded.ActionType == kvHintCPUInvalidate && decoded.Payload.Scope == kvHintScopePromotions
	default:
		return false
	}
}
