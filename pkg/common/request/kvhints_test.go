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
	"testing"

	"github.com/stretchr/testify/require"
)

// kvHintsWire is the envelope a vLLM engine decodes. Every field is required.
type kvHintsWire struct {
	ProtocolVersion string `json:"protocol_version"`
	MessageID       string `json:"message_id"`
	Actions         []struct {
		ActionID      string         `json:"action_id"`
		ActionType    string         `json:"action_type"`
		ActionVersion string         `json:"action_version"`
		Payload       map[string]any `json:"payload"`
	} `json:"actions"`
}

func marshaledHints(t *testing.T, body map[string]any) kvHintsWire {
	t.Helper()
	encoded, err := json.Marshal(body[FieldKVHints])
	require.NoError(t, err)
	var wire kvHintsWire
	require.NoError(t, json.Unmarshal(encoded, &wire))
	return wire
}

func TestAddDropPulledCopyHint(t *testing.T) {
	const retain = `{"action_id":"a1","action_type":"cpu.retain","action_version":"1.0","payload":{"lease_id":"s","ttl_s":12345678901234567890}}`

	t.Run("new_envelope", func(t *testing.T) {
		body := map[string]any{"model": "m"}
		require.True(t, AddDropPulledCopyHint(body))

		wire := marshaledHints(t, body)
		require.Equal(t, "0.1", wire.ProtocolVersion)
		require.NotEmpty(t, wire.MessageID)
		require.Len(t, wire.Actions, 1)
		require.NotEmpty(t, wire.Actions[0].ActionID)
		require.Equal(t, "cpu.invalidate", wire.Actions[0].ActionType)
		require.Equal(t, "1.0", wire.Actions[0].ActionVersion)
		require.Equal(t, map[string]any{"scope": "promotions"}, wire.Actions[0].Payload)
	})

	t.Run("envelope_that_has_the_action", func(t *testing.T) {
		const envelope = `{"protocol_version":"0.1","message_id":"m1","actions":[` + retain +
			`,{"action_id":"a2","action_type":"cpu.invalidate","action_version":"1.0","payload":{"scope":"promotions"}}]}`
		body := map[string]any{FieldKVHints: json.RawMessage(envelope)}
		require.True(t, AddDropPulledCopyHint(body))
		require.Equal(t, map[string]any{FieldKVHints: json.RawMessage(envelope)}, body)
	})

	for name, hints := range map[string]any{
		"raw_envelope": json.RawMessage(`{"protocol_version":"0.1","message_id":"m1","actions":[` + retain + `]}`),
		"decoded_envelope": map[string]any{
			"protocol_version": "0.1", "message_id": "m1", "actions": []any{json.RawMessage(retain)},
		},
	} {
		t.Run(name, func(t *testing.T) {
			body := map[string]any{FieldKVHints: hints}
			before, err := json.Marshal(hints)
			require.NoError(t, err)
			require.True(t, AddDropPulledCopyHint(body))

			wire := marshaledHints(t, body)
			require.Equal(t, "m1", wire.MessageID)
			require.Len(t, wire.Actions, 2)
			require.Equal(t, "cpu.retain", wire.Actions[0].ActionType)
			require.Equal(t, "cpu.invalidate", wire.Actions[1].ActionType)
			require.NotEqual(t, wire.Actions[0].ActionID, wire.Actions[1].ActionID)
			encoded, err := json.Marshal(body)
			require.NoError(t, err)
			require.Contains(t, string(encoded), "12345678901234567890", "other actions keep their bytes")
			after, err := json.Marshal(hints)
			require.NoError(t, err)
			require.Equal(t, string(before), string(after), "the caller's envelope is not edited")

			require.True(t, TakeDropPulledCopyHint(body))
			restored, err := json.Marshal(body[FieldKVHints])
			require.NoError(t, err)
			require.JSONEq(t, string(before), string(restored))
		})
	}

	t.Run("spare_capacity_of_the_caller_slice", func(t *testing.T) {
		actions := append(make([]any, 0, 2), json.RawMessage(retain))
		body := map[string]any{FieldKVHints: map[string]any{"protocol_version": "0.1", "message_id": "m1", "actions": actions}}
		require.True(t, AddDropPulledCopyHint(body))
		require.Nil(t, actions[:2][1])
	})

	for name, hints := range map[string]any{
		"decoded": map[string]any{"protocol_version": "0.1", "message_id": "m1", "actions": []any{}},
		"raw":     json.RawMessage(`{"protocol_version":"0.1","message_id":"m1","actions":[]}`),
	} {
		t.Run("no_actions_yet_"+name, func(t *testing.T) {
			body := map[string]any{FieldKVHints: hints}
			require.False(t, TakeDropPulledCopyHint(body))
			require.True(t, AddDropPulledCopyHint(body))
			wire := marshaledHints(t, body)
			require.Equal(t, "m1", wire.MessageID)
			require.Len(t, wire.Actions, 1)
		})
	}

	// Each action shares one field with the drop action.
	for name, action := range map[string]string{
		"retain_with_the_scope":    `{"action_id":"a1","action_type":"cpu.retain","action_version":"1.0","payload":{"scope":"promotions"}}`,
		"invalidate_of_the_stores": `{"action_id":"a1","action_type":"cpu.invalidate","action_version":"1.0","payload":{"scope":"request"}}`,
	} {
		t.Run(name, func(t *testing.T) {
			var decoded any
			require.NoError(t, json.Unmarshal([]byte(action), &decoded))
			for _, value := range []any{decoded, json.RawMessage(action)} {
				body := map[string]any{FieldKVHints: map[string]any{"protocol_version": "0.1", "message_id": "m1", "actions": []any{value}}}
				require.False(t, TakeDropPulledCopyHint(body))
				require.True(t, AddDropPulledCopyHint(body))
				require.Len(t, marshaledHints(t, body).Actions, 2)
			}
		})
	}

	for name, hints := range map[string]any{
		"string":                     "x",
		"raw_string":                 json.RawMessage(`"x"`),
		"no_actions":                 map[string]any{"message_id": "m1"},
		"raw_no_actions":             json.RawMessage(`{"message_id":"m1"}`),
		"raw_null_actions":           json.RawMessage(`{"actions":null}`),
		"other_protocol_version":     map[string]any{"protocol_version": "0.2", "message_id": "m1", "actions": []any{json.RawMessage(retain)}},
		"raw_other_protocol_version": json.RawMessage(`{"protocol_version":"0.2","message_id":"m1","actions":[` + retain + `]}`),
		"raw_no_protocol_version":    json.RawMessage(`{"message_id":"m1","actions":[` + retain + `]}`),
	} {
		t.Run("left_as_is_"+name, func(t *testing.T) {
			body := map[string]any{FieldKVHints: hints}
			require.False(t, AddDropPulledCopyHint(body))
			require.False(t, TakeDropPulledCopyHint(body))
			require.Equal(t, map[string]any{FieldKVHints: hints}, body)
		})
	}

	t.Run("null_field_is_absent", func(t *testing.T) {
		body := map[string]any{FieldKVHints: json.RawMessage(`null`)}
		require.True(t, AddDropPulledCopyHint(body))
		require.Len(t, marshaledHints(t, body).Actions, 1)
	})
}

func TestTakeDropPulledCopyHint(t *testing.T) {
	t.Run("removes_the_field_with_its_last_action", func(t *testing.T) {
		body := map[string]any{"model": "m"}
		require.True(t, AddDropPulledCopyHint(body))
		encoded, err := json.Marshal(body[FieldKVHints])
		require.NoError(t, err)

		require.True(t, TakeDropPulledCopyHint(body))
		require.Equal(t, map[string]any{"model": "m"}, body)

		raw := map[string]any{"model": "m", FieldKVHints: json.RawMessage(encoded)}
		require.True(t, TakeDropPulledCopyHint(raw))
		require.Equal(t, map[string]any{"model": "m"}, raw)
	})

	t.Run("absent", func(t *testing.T) {
		body := map[string]any{"model": "m"}
		require.False(t, TakeDropPulledCopyHint(body))
		require.Equal(t, map[string]any{"model": "m"}, body)
	})

	t.Run("keeps_other_invalidations", func(t *testing.T) {
		hints := json.RawMessage(`{"protocol_version":"0.1","message_id":"m1","actions":[` +
			`{"action_id":"a","action_type":"cpu.invalidate","action_version":"1.0","payload":{"scope":"request"}},` +
			`{"action_id":"b","action_type":"cpu.invalidate","action_version":"1.0","payload":{"lease_id":"s"}}]}`)
		body := map[string]any{FieldKVHints: hints}
		require.False(t, TakeDropPulledCopyHint(body))
		require.Equal(t, map[string]any{FieldKVHints: hints}, body)
	})
}
