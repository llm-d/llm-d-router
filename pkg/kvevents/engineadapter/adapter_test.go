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

package engineadapter //nolint:testpackage // tests reset the unexported registry

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/vmihailenco/msgpack/v5"

	"github.com/llm-d/llm-d-router/pkg/kvevents"
)

// fakeAdapter stands in for a third engine's adapter with its own topic
// scheme: "<pod>|<model>". It decodes no payload.
type fakeAdapter struct{}

func (fakeAdapter) ParseMessage(msg *kvevents.RawMessage) (string, string, kvevents.EventBatch, error) {
	podID, modelName, _ := strings.Cut(msg.Topic, "|")
	return podID, modelName, kvevents.EventBatch{}, nil
}

func (fakeAdapter) ShardingKey(msg *kvevents.RawMessage) string {
	podID, _, _ := strings.Cut(msg.Topic, "|")
	return podID
}

// registerForTest registers factory under engineType and restores the
// previous registration when the test ends.
func registerForTest(t *testing.T, engineType string, factory Factory) {
	t.Helper()
	previous, registered := registry[engineType]
	Register(engineType, factory)
	t.Cleanup(func() {
		if registered {
			registry[engineType] = previous
		} else {
			delete(registry, engineType)
		}
	})
}

func TestNewAdapter_BuiltInEngines(t *testing.T) {
	for engineType, want := range map[string]kvevents.EngineAdapter{
		"":                        &VLLMAdapter{},
		kvevents.EngineTypeVLLM:   &VLLMAdapter{},
		kvevents.EngineTypeSGLang: &SGLangAdapter{},
	} {
		got, err := NewAdapter(engineType)
		require.NoError(t, err, "engine type %q", engineType)
		assert.IsType(t, want, got, "engine type %q", engineType)
	}
	assert.Equal(t, []string{kvevents.EngineTypeSGLang, kvevents.EngineTypeVLLM}, engineTypes())
}

func TestNewAdapter_RegisteredEngine(t *testing.T) {
	built := 0
	registerForTest(t, "own-format", func() kvevents.EngineAdapter {
		built++
		return &fakeAdapter{}
	})

	first, err := NewAdapter("own-format")
	require.NoError(t, err)
	_, err = NewAdapter("own-format")
	require.NoError(t, err)
	assert.Equal(t, 2, built, "each NewAdapter call builds its own adapter")

	podID, modelName, _, err := first.ParseMessage(&kvevents.RawMessage{Topic: "pod-1|llama-2-7b"})
	require.NoError(t, err)
	assert.Equal(t, "pod-1", podID)
	assert.Equal(t, "llama-2-7b", modelName)
}

func TestNewAdapter_UnsupportedEngine(t *testing.T) {
	_, err := NewAdapter("own-format")
	require.EqualError(t, err, `unsupported engine type: "own-format" (supported: "sglang", "vllm")`)

	registerForTest(t, "own-format", func() kvevents.EngineAdapter { return &fakeAdapter{} })
	_, err = NewAdapter("other-format")
	require.EqualError(t, err, `unsupported engine type: "other-format" (supported: "own-format", "sglang", "vllm")`)
}

func TestRegister_ReplacesEarlierRegistration(t *testing.T) {
	registerForTest(t, kvevents.EngineTypeVLLM, func() kvevents.EngineAdapter { return &fakeAdapter{} })

	got, err := NewAdapter("")
	require.NoError(t, err)
	assert.IsType(t, &fakeAdapter{}, got)
}

// orderedMap encodes key, value pairs as a MessagePack map in slice order.
type orderedMap []any

func (m orderedMap) EncodeMsgpack(enc *msgpack.Encoder) error {
	if err := enc.EncodeMapLen(len(m) / 2); err != nil {
		return err
	}
	return enc.EncodeMulti(m...)
}

func TestParseMessage_SkippedFields(t *testing.T) {
	hashes, tokens := []uint64{1}, []uint32{2}
	lookahead := orderedMap{
		"type", "BlockStored", "block_hashes", hashes, "token_ids", tokens, "block_size", 1,
		"lookahead_token_ids", [][]uint32{{3}},
	}

	for _, tc := range []struct {
		name   string
		engine string
		events []any
		want   map[kvevents.EventField]int
	}{
		{
			name:   "vllm_counts_each_event",
			engine: kvevents.EngineTypeVLLM,
			events: []any{lookahead, lookahead},
			want:   map[kvevents.EventField]int{{Event: kvevents.EventTypeBlockStored, Name: "lookahead_token_ids"}: 2},
		},
		{
			name:   "vllm_field_before_tag",
			engine: kvevents.EngineTypeVLLM,
			events: []any{orderedMap{
				"lookahead_token_ids", [][]uint32{{3}},
				"block_hashes", hashes, "token_ids", tokens, "block_size", 1, "type", "BlockStored",
			}},
			want: map[kvevents.EventField]int{{Event: kvevents.EventTypeBlockStored, Name: "lookahead_token_ids"}: 1},
		},
		{
			name:   "vllm_field_read_only_on_another_event",
			engine: kvevents.EngineTypeVLLM,
			events: []any{
				orderedMap{"session_id", "s", "block_hashes", hashes, "type", "BlockRemoved"},
				orderedMap{"type", "AllBlocksCleared", "medium", "GPU"},
			},
			want: map[kvevents.EventField]int{
				{Event: kvevents.EventTypeBlockRemoved, Name: "session_id"}: 1,
				{Event: kvevents.EventTypeAllBlocksCleared, Name: "medium"}: 1,
			},
		},
		{
			name:   "vllm_nil_value",
			engine: kvevents.EngineTypeVLLM,
			events: []any{orderedMap{"type", "AllBlocksCleared", "medium", nil}},
		},
		{
			name:   "vllm_unknown_tag",
			engine: kvevents.EngineTypeVLLM,
			events: []any{orderedMap{"new_field", 1, "type", "SomethingNew", "other_field", 2}},
		},
		{
			name:   "vllm_array_encoded",
			engine: kvevents.EngineTypeVLLM,
			events: []any{[]any{"AllBlocksCleared", "GPU"}},
		},
		{
			name:   "sglang_ownership",
			engine: kvevents.EngineTypeSGLang,
			events: []any{
				orderedMap{"type", "BlockStored", "block_hashes", hashes, "token_ids", tokens, "block_size", 1, "ownership", "mooncake"},
				orderedMap{"type", "BlockRemoved", "block_hashes", hashes, "ownership", "mooncake"},
			},
			want: map[kvevents.EventField]int{
				{Event: kvevents.EventTypeBlockStored, Name: "ownership"}:  1,
				{Event: kvevents.EventTypeBlockRemoved, Name: "ownership"}: 1,
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			payload, err := msgpack.Marshal([]any{1.0, tc.events, nil})
			require.NoError(t, err)
			adapter, err := NewAdapter(tc.engine)
			require.NoError(t, err)

			_, _, batch, err := adapter.ParseMessage(&kvevents.RawMessage{Topic: "kv@pod-1@m", Payload: payload})
			require.NoError(t, err)
			require.Equal(t, tc.want, batch.SkippedFields)
		})
	}
}
