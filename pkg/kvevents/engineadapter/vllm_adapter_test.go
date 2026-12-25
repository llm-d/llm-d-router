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

package engineadapter //nolint:testpackage // Tests access unexported functions

import (
	"bytes"
	"fmt"
	"io"
	"math"
	"runtime"
	"strings"
	"testing"

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/vmihailenco/msgpack/v5"
	"github.com/vmihailenco/msgpack/v5/msgpcode"
)

// TestVLLMShardingKey tests the sharding key extraction from raw messages.
func TestVLLMShardingKey(t *testing.T) {
	adapter := NewVLLMAdapter()
	assert.Equal(t, "pod-123", adapter.ShardingKey(&kvevents.RawMessage{Topic: "kv@pod-123@llama-2-7b"}))
	assert.Equal(t, "fallback", adapter.ShardingKey(&kvevents.RawMessage{Topic: "fallback"}))
}

func TestVLLMSessionEventFields(t *testing.T) {
	for _, encoding := range []string{"array", "map tag first", "map tag last"} {
		for _, sessionID := range []any{nil, "", "request-42"} {
			t.Run(fmt.Sprintf("%s/session=%v", encoding, sessionID), func(t *testing.T) {
				stored := []any{"BlockStored", []uint64{10, 20}, uint64(5), []uint32{1, 2}, 16,
					nil, "gpu", nil, nil, 2, "full_attention", nil, "LOCAL", "", sessionID,
					[]any{[]uint32{3}}, // One lookahead list for two blocks follows the session fields.
				}
				removed := []any{"BlockRemoved", []uint64{20}, "cpu", 2, "REMOTE", "offloader"}
				var events []any
				if encoding == "array" {
					events = []any{stored, removed}
				} else {
					for i, fields := range [][]any{stored, removed} {
						names := []string{"block_hashes", "parent_block_hash", "token_ids", "block_size", "lora_id", "medium", "lora_name", "extra_keys", "group_idx", "kv_cache_spec_kind", "kv_cache_spec_sliding_window", "locality", "ownership", "session_id", "lookahead_token_ids"}
						if i == 1 {
							names = []string{"block_hashes", "medium", "group_idx", "locality", "ownership"}
						}
						var buf bytes.Buffer
						enc := msgpack.NewEncoder(&buf)
						require.NoError(t, enc.EncodeMapLen(len(fields)))
						if encoding == "map tag first" {
							require.NoError(t, enc.EncodeMulti("type", fields[0]))
						}
						for j, name := range names {
							require.NoError(t, enc.EncodeMulti(name, fields[j+1]))
						}
						if encoding == "map tag last" {
							require.NoError(t, enc.EncodeMulti("type", fields[0]))
						}
						events = append(events, msgpack.RawMessage(buf.Bytes()))
					}
				}
				payload, err := msgpack.Marshal([]any{0.0, events, 3})
				require.NoError(t, err)
				_, _, batch, err := NewVLLMAdapter().ParseMessage(&kvevents.RawMessage{Payload: payload})
				require.NoError(t, err)
				require.Len(t, batch.Events, 2)
				store := batch.Events[0].(*kvevents.BlockStoredEvent)
				if sessionID == nil {
					require.Nil(t, store.SessionID)
				} else {
					require.NotNil(t, store.SessionID)
					require.Equal(t, sessionID, *store.SessionID)
				}
				require.Equal(t, "LOCAL", store.Locality)
				require.Empty(t, store.Ownership)
				require.Equal(t, []uint64{10, 20}, store.BlockHashes)
				require.True(t, store.UnsupportedLookahead)
				require.Nil(t, store.LookaheadToken)
				removal := batch.Events[1].(*kvevents.BlockRemovedEvent)
				require.Equal(t, "REMOTE", removal.Locality)
				require.Equal(t, "offloader", removal.Ownership)
				require.Equal(t, []uint64{20}, removal.BlockHashes)
			})
		}
	}
}

func TestVLLMLookaheadTokenIDs(t *testing.T) {
	u32 := func(v uint32) *uint32 { return &v }
	for name, tc := range map[string]struct {
		tokens      []uint32
		blockSize   int
		hashes      []uint64
		lookahead   any
		want        *uint32
		unsupported bool
	}{
		"absent": {
			tokens: []uint32{1, 2, 3, 4}, blockSize: 2, hashes: []uint64{10, 11}, lookahead: nil,
		},
		"one token per block": {
			tokens: []uint32{1, 2, 3, 4}, blockSize: 2, hashes: []uint64{10, 11},
			lookahead: [][]uint32{{3}, {9}}, want: u32(9),
		},
		"empty lists": {
			tokens: []uint32{1, 2, 3, 4}, blockSize: 2, hashes: []uint64{10, 11},
			lookahead: [][]uint32{{}, {}},
		},
		"two tokens per block": {
			tokens: []uint32{1, 2, 3, 4}, blockSize: 2, hashes: []uint64{10, 11},
			lookahead: [][]uint32{{3, 4}, {9, 8}}, unsupported: true,
		},
		"mixed lengths": {
			tokens: []uint32{1, 2, 3, 4}, blockSize: 2, hashes: []uint64{10, 11},
			lookahead: [][]uint32{{3}, {}}, unsupported: true,
		},
		"list count differs from block count": {
			tokens: []uint32{1, 2, 3, 4}, blockSize: 2, hashes: []uint64{10, 11},
			lookahead: [][]uint32{{9}}, unsupported: true,
		},
		"lookahead is not the next block's first token": {
			tokens: []uint32{1, 2, 3, 4}, blockSize: 2, hashes: []uint64{10, 11},
			lookahead: [][]uint32{{7}, {9}}, unsupported: true,
		},
	} {
		for _, encoding := range []string{"array", "map"} {
			t.Run(name+"/"+encoding, func(t *testing.T) {
				var event any
				if encoding == "array" {
					event = []any{"BlockStored", tc.hashes, nil, tc.tokens, tc.blockSize,
						nil, "gpu", nil, nil, nil, nil, nil, nil, nil, nil, tc.lookahead}
				} else {
					event = map[string]any{"type": "BlockStored", "block_hashes": tc.hashes, "token_ids": tc.tokens,
						"block_size": tc.blockSize, "lookahead_token_ids": tc.lookahead}
				}
				payload, err := msgpack.Marshal([]any{0.0, []any{event}})
				require.NoError(t, err)
				_, _, batch, err := NewVLLMAdapter().ParseMessage(&kvevents.RawMessage{Topic: "kv@pod@m", Payload: payload})
				require.NoError(t, err)
				require.Len(t, batch.Events, 1)
				store := batch.Events[0].(*kvevents.BlockStoredEvent)
				require.Equal(t, tc.want, store.LookaheadToken)
				require.Equal(t, tc.want != nil, store.LookaheadHashed)
				require.Equal(t, tc.unsupported, store.UnsupportedLookahead)
				require.Equal(t, tc.tokens, store.Tokens, "the lookahead token is not a cached position")
			})
		}
	}
}

func TestVLLMLookaheadTokenIDsRejectsMalformedValues(t *testing.T) {
	for name, lookahead := range map[string]any{
		"not an array":       "abc",
		"list is not array":  []any{1},
		"token is not a int": []any{[]any{"x"}},
	} {
		t.Run(name, func(t *testing.T) {
			payload, err := msgpack.Marshal(map[string]any{
				"type": "BlockStored", "block_hashes": []uint64{1}, "token_ids": []uint32{1}, "block_size": 1,
				"lookahead_token_ids": lookahead,
			})
			require.NoError(t, err)
			_, err = decodeVLLMEvent(payload)
			require.ErrorContains(t, err, "lookahead_token_ids")
		})
	}
}

func TestVLLMSessionEventFieldsRejectNonStrings(t *testing.T) {
	for _, name := range []string{"session_id", "locality", "ownership"} {
		t.Run(name, func(t *testing.T) {
			payload, err := msgpack.Marshal(map[string]any{
				"type": "BlockStored", "block_hashes": []uint64{1}, "token_ids": []uint32{1}, "block_size": 1, name: 42,
			})
			require.NoError(t, err)
			_, err = decodeVLLMEvent(payload)
			require.ErrorContains(t, err, name)
		})
	}
}

func TestVLLMClampsOutOfRangeTokenIDs(t *testing.T) {
	for name, tc := range map[string]struct {
		token any
		want  uint32
	}{
		"negative":         {int64(-1), 0},
		"minimum signed":   {int64(math.MinInt64), 0},
		"overflow":         {uint64(math.MaxUint32) + 1, math.MaxUint32},
		"maximum uint32":   {uint64(math.MaxUint32), math.MaxUint32},
		"maximum signed":   {int64(math.MaxInt64), math.MaxUint32},
		"maximum unsigned": {uint64(math.MaxUint64), math.MaxUint32},
	} {
		for _, encoding := range []string{"array", "map tag first", "map tag last"} {
			t.Run(name+"/"+encoding, func(t *testing.T) {
				var payload bytes.Buffer
				enc := msgpack.NewEncoder(&payload)
				if encoding == "array" {
					require.NoError(t, enc.Encode([]any{"BlockStored", []uint64{1}, nil, []any{tc.token}, 1}))
				} else {
					require.NoError(t, enc.EncodeMapLen(4))
					if encoding == "map tag first" {
						require.NoError(t, enc.EncodeString("type"))
						require.NoError(t, enc.EncodeString("BlockStored"))
					}
					for _, field := range []any{"block_hashes", []uint64{1}, "token_ids", []any{tc.token}, "block_size", 1} {
						require.NoError(t, enc.Encode(field))
					}
					if encoding == "map tag last" {
						require.NoError(t, enc.EncodeString("type"))
						require.NoError(t, enc.EncodeString("BlockStored"))
					}
				}
				event, err := decodeVLLMEvent(payload.Bytes())
				require.NoError(t, err)
				require.Equal(t, []uint32{tc.want}, event.(*kvevents.BlockStoredEvent).Tokens)
			})
		}
	}
}

func TestVLLMRejectsMissingRequiredMapFields(t *testing.T) {
	payload, err := msgpack.Marshal([]any{0.0, []any{map[string]any{
		"type":         "BlockStored",
		"block_hashes": []uint64{1},
		"block_size":   1,
	}}})
	require.NoError(t, err)

	_, _, _, err = NewVLLMAdapter().ParseMessage(&kvevents.RawMessage{Topic: "kv@pod-1@m", Payload: payload})
	require.ErrorContains(t, err, `missing required field "token_ids"`)
}

// TestVLLMParseMessage_Valid tests full message parsing through the adapter.
func TestVLLMParseMessage_Valid(t *testing.T) {
	adapter := NewVLLMAdapter()

	blockStoredEvent := []any{
		"BlockStored",
		[]any{uint64(100), uint64(101)},
		uint64(99),
		[]uint32{1, 2, 3},
		16,
		nil,
		"gpu",
		nil,
		nil,
	}

	batch := []any{
		1234567890.0,
		[]any{blockStoredEvent},
		3,
	}
	payload, err := msgpack.Marshal(batch)
	require.NoError(t, err)

	msg := &kvevents.RawMessage{
		Topic:    "kv@pod-1@llama-2-7b",
		Sequence: 42,
		Payload:  payload,
	}

	podID, modelName, eventBatch, err := adapter.ParseMessage(msg)
	require.NoError(t, err)
	assert.Equal(t, "pod-1", podID)
	assert.Equal(t, "llama-2-7b", modelName)
	require.NotNil(t, eventBatch.DataParallelRank)
	assert.Equal(t, 3, *eventBatch.DataParallelRank)
	assert.Len(t, eventBatch.Events, 1)

	blockStored, ok := eventBatch.Events[0].(*kvevents.BlockStoredEvent)
	require.True(t, ok)
	assert.Equal(t, []uint64{100, 101}, blockStored.BlockHashes)
	assert.Equal(t, uint64(99), blockStored.ParentHash)
}

// TestVLLMParseMessage_ModelOnlyTopic tests a per-pod subscription whose
// topic names the model alone.
func TestVLLMParseMessage_ModelOnlyTopic(t *testing.T) {
	payload, err := msgpack.Marshal([]any{
		1234567890.0,
		[]any{[]any{"BlockStored", []any{uint64(100)}, uint64(99), []uint32{1, 2, 3}, 16, nil, "gpu", nil, nil}},
	})
	require.NoError(t, err)

	podID, modelName, _, err := NewVLLMAdapter().ParseMessage(&kvevents.RawMessage{
		Topic:          "kv@llama-2-7b",
		SourceEndpoint: "10.0.0.5:5556",
		Payload:        payload,
	})
	require.NoError(t, err)
	assert.Equal(t, "10.0.0.5:5556", podID)
	assert.Equal(t, "llama-2-7b", modelName)
}

// TestVLLMParseMessage_OwnerLikeModelUnchanged tests that only the SGLang
// adapter strips SGLang's owner suffix; vLLM publishes its topic as configured.
func TestVLLMParseMessage_OwnerLikeModelUnchanged(t *testing.T) {
	const model = "m/owner/9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
	payload, err := msgpack.Marshal([]any{
		1234567890.0,
		[]any{[]any{"BlockStored", []any{uint64(100)}, uint64(99), []uint32{1, 2, 3}, 16, nil, "gpu", nil, nil}},
	})
	require.NoError(t, err)

	podID, modelName, _, err := NewVLLMAdapter().ParseMessage(&kvevents.RawMessage{
		Topic:   "kv@pod-1@" + model,
		Payload: payload,
	})
	require.NoError(t, err)
	assert.Equal(t, "pod-1", podID)
	assert.Equal(t, model, modelName)
}

// TestVLLMParseMessage_BatchExtraTrailingFields tests a batch from a publisher
// that serves snapshots, which appends its publisher_id to every batch.
func TestVLLMParseMessage_BatchExtraTrailingFields(t *testing.T) {
	adapter := NewVLLMAdapter()

	batch := []any{
		1234567890.0,
		[]any{[]any{"AllBlocksCleared"}},
		nil,
		make([]byte, 16), // publisher_id
	}
	payload, err := msgpack.Marshal(batch)
	require.NoError(t, err)

	_, _, eventBatch, err := adapter.ParseMessage(&kvevents.RawMessage{Topic: "kv@pod-1@model", Payload: payload})
	require.NoError(t, err)
	assert.Nil(t, eventBatch.DataParallelRank)
	require.Len(t, eventBatch.Events, 1)
	assert.IsType(t, &kvevents.AllBlocksClearedEvent{}, eventBatch.Events[0])
}

// TestVLLMParseMessage_InvalidPayload tests error handling for invalid msgpack data.
func TestVLLMParseMessage_InvalidPayload(t *testing.T) {
	adapter := NewVLLMAdapter()

	msg := &kvevents.RawMessage{
		Topic:   "kv@pod-1@model",
		Payload: []byte{0xFF, 0xFF, 0xFF},
	}

	_, _, _, err := adapter.ParseMessage(msg)
	assert.Error(t, err)
}

// TestVLLMBlockStored tests decoding a valid BlockStored event without LoRA.
func TestVLLMBlockStored(t *testing.T) {
	adapter := NewVLLMAdapter()

	vllmEvent := []any{
		"BlockStored",
		[]any{uint64(100), uint64(101)},
		uint64(99),
		[]uint32{1, 2, 3},
		16,
		nil,
		"gpu",
		nil,
		nil,
	}

	rawBytes, err := msgpack.Marshal(vllmEvent)
	require.NoError(t, err)

	event, err := adapter.decodeVLLMEvent(rawBytes)
	require.NoError(t, err)
	require.NotNil(t, event)

	blockStored, ok := event.(*kvevents.BlockStoredEvent)
	require.True(t, ok, "expected BlockStoredEvent")
	assert.Equal(t, []uint64{100, 101}, blockStored.BlockHashes)
	assert.Equal(t, uint64(99), blockStored.ParentHash)
	assert.Equal(t, []uint32{1, 2, 3}, blockStored.Tokens)
	assert.Equal(t, "gpu", blockStored.DeviceTier)
	assert.Nil(t, blockStored.LoraID)
	assert.Nil(t, blockStored.LoraName)
	assert.Nil(t, blockStored.ExtraKeys)
}

// TestVLLMBlockStoredSmallIntegerHash verifies that a MessagePack fixed
// integer hash is accepted by the vLLM event decoder.
func TestVLLMBlockStoredSmallIntegerHash(t *testing.T) {
	adapter := NewVLLMAdapter()

	// MessagePack: ["BlockStored", [100], nil, [1], 1, nil, "gpu", nil, nil].
	rawEvent := []byte{
		0x99, // array of 9
		0xab, 'B', 'l', 'o', 'c', 'k', 'S', 't', 'o', 'r', 'e', 'd',
		0x91, 0x64, // block_hashes: [100] (positive fixint)
		0xc0,       // parent_block_hash: nil
		0x91, 0x01, // token_ids: [1]
		0x01, // block_size: 1
		0xc0, // lora_id: nil
		0xa3, 'g', 'p', 'u',
		0xc0, // lora_name: nil
		0xc0, // extra_keys: nil
	}

	event, err := adapter.decodeVLLMEvent(rawEvent)
	require.NoError(t, err)

	blockStored, ok := event.(*kvevents.BlockStoredEvent)
	require.True(t, ok)
	assert.Equal(t, []uint64{100}, blockStored.BlockHashes)
}

// TestVLLMBlockStoredWithLora tests decoding a valid BlockStored event with LoRA.
func TestVLLMBlockStoredWithLora(t *testing.T) {
	adapter := NewVLLMAdapter()

	vllmEvent := []any{
		"BlockStored",
		[]any{uint64(200), uint64(201)},
		uint64(199),
		[]uint32{4, 5, 6},
		32,
		42,
		"gpu",
		"test-lora",
		[]any{[]any{"uuid-A", "salt"}, nil},
	}

	rawBytes, err := msgpack.Marshal(vllmEvent)
	require.NoError(t, err)

	event, err := adapter.decodeVLLMEvent(rawBytes)
	require.NoError(t, err)
	require.NotNil(t, event)

	blockStored, ok := event.(*kvevents.BlockStoredEvent)
	require.True(t, ok, "expected BlockStoredEvent")
	assert.Equal(t, []uint64{200, 201}, blockStored.BlockHashes)
	assert.Equal(t, uint64(199), blockStored.ParentHash)
	assert.Equal(t, []uint32{4, 5, 6}, blockStored.Tokens)
	assert.Equal(t, "gpu", blockStored.DeviceTier)
	require.NotNil(t, blockStored.LoraID)
	assert.Equal(t, 42, *blockStored.LoraID)
	require.NotNil(t, blockStored.LoraName)
	assert.Equal(t, "test-lora", *blockStored.LoraName)
	require.NotNil(t, blockStored.ExtraKeys)
	assert.Equal(t, [][]any{{"uuid-A", "salt"}, nil}, blockStored.ExtraKeys)
}

func TestVLLMBlockStoredWithHMAMetadata(t *testing.T) {
	adapter := NewVLLMAdapter()

	vllmEvent := []any{
		"BlockStored",
		[]any{uint64(700), uint64(701)},
		uint64(699),
		[]uint32{1, 2, 3, 4},
		16,
		nil,
		"gpu",
		nil,
		nil,
		uint64(1),
		"sliding_window",
		128,
	}

	rawBytes, err := msgpack.Marshal(vllmEvent)
	require.NoError(t, err)

	event, err := adapter.decodeVLLMEvent(rawBytes)
	require.NoError(t, err)

	blockStored, ok := event.(*kvevents.BlockStoredEvent)
	require.True(t, ok)
	assert.Equal(t, 16, blockStored.BlockSize)
	require.NotNil(t, blockStored.GroupIdx)
	assert.Equal(t, 1, *blockStored.GroupIdx)
	assert.Equal(t, kvevents.KVCacheSpecKindSlidingWindow, blockStored.KVCacheSpecKind)
	require.NotNil(t, blockStored.KVCacheSpecSlidingWindowSize)
	assert.Equal(t, 128, *blockStored.KVCacheSpecSlidingWindowSize)
}

// TestDecodeVLLMEvent_BlockStoredMissingTrailingFields tests backward compatibility
// when trailing optional fields are absent (older vLLM with omit_defaults=True).
func TestDecodeVLLMEvent_BlockStoredMissingTrailingFields(t *testing.T) {
	adapter := NewVLLMAdapter()

	tests := []struct {
		name       string
		event      []any
		wantLoraID *int
		wantMedium string
		wantLora   *string
	}{
		{
			name: "missing lora_name only",
			event: []any{
				"BlockStored",
				[]any{uint64(300), uint64(301)},
				uint64(299),
				[]uint32{7, 8, 9},
				64,
				123,
				"gpu",
			},
			wantLoraID: intPtr(123),
			wantMedium: "gpu",
			wantLora:   nil,
		},
		{
			name: "missing medium and lora_name",
			event: []any{
				"BlockStored",
				[]any{uint64(300)},
				uint64(299),
				[]uint32{7, 8, 9},
				64,
				42,
			},
			wantLoraID: intPtr(42),
			wantMedium: "",
			wantLora:   nil,
		},
		{
			name: "only required fields",
			event: []any{
				"BlockStored",
				[]any{uint64(300)},
				uint64(299),
				[]uint32{7, 8, 9},
				64,
			},
			wantLoraID: nil,
			wantMedium: "",
			wantLora:   nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rawBytes, err := msgpack.Marshal(tt.event)
			require.NoError(t, err)

			event, err := adapter.decodeVLLMEvent(rawBytes)
			require.NoError(t, err)

			blockStored, ok := event.(*kvevents.BlockStoredEvent)
			require.True(t, ok)
			assert.Equal(t, tt.wantLoraID, blockStored.LoraID)
			assert.Equal(t, tt.wantMedium, blockStored.DeviceTier)
			assert.Equal(t, tt.wantLora, blockStored.LoraName)
		})
	}
}

// TestDecodeVLLMEvent_BlockStoredExtraTrailingFields tests forward compatibility
// when newer vLLM sends fields this consumer doesn't know about.
func TestDecodeVLLMEvent_BlockStoredExtraTrailingFields(t *testing.T) {
	adapter := NewVLLMAdapter()

	// Simulate a future vLLM version with HMA metadata plus another unknown field.
	vllmEvent := []any{
		"BlockStored",
		[]any{uint64(400), uint64(401)},
		uint64(399),
		[]uint32{10, 11, 12},
		16,
		nil,
		"gpu",
		"my-lora",
		[]any{[]any{"my-lora", "salt"}}, // [8] extra_keys
		uint64(0),                       // [9] group_idx
		"full_attention",                // [10] kv_cache_spec_kind
		nil,                             // [11] kv_cache_spec_sliding_window
		nil,                             // [12] locality
		nil,                             // [13] ownership
		nil,                             // [14] session_id
		nil,                             // [15] lookahead_token_ids
		"completely-unknown-field",      // [16] future unknown field
	}

	rawBytes, err := msgpack.Marshal(vllmEvent)
	require.NoError(t, err)

	event, err := adapter.decodeVLLMEvent(rawBytes)
	require.NoError(t, err)

	blockStored, ok := event.(*kvevents.BlockStoredEvent)
	require.True(t, ok)
	assert.Equal(t, []uint64{400, 401}, blockStored.BlockHashes)
	assert.Equal(t, uint64(399), blockStored.ParentHash)
	assert.Equal(t, []uint32{10, 11, 12}, blockStored.Tokens)
	assert.Equal(t, "gpu", blockStored.DeviceTier)
	assert.Nil(t, blockStored.LoraID)
	require.NotNil(t, blockStored.LoraName)
	assert.Equal(t, "my-lora", *blockStored.LoraName)
	require.NotNil(t, blockStored.ExtraKeys)
	assert.Equal(t, [][]any{{"my-lora", kvblock.CacheSaltKey("salt")}}, blockStored.ExtraKeys)
	require.NotNil(t, blockStored.GroupIdx)
	assert.Equal(t, 0, *blockStored.GroupIdx)
	assert.Equal(t, kvevents.KVCacheSpecKindFullAttention, blockStored.KVCacheSpecKind)
}

// TestDecodeVLLMEvent_BlockRemovedExtraTrailingFields tests forward compatibility for BlockRemoved.
func TestDecodeVLLMEvent_BlockRemovedExtraTrailingFields(t *testing.T) {
	adapter := NewVLLMAdapter()

	vllmEvent := []any{
		"BlockRemoved",
		[]any{uint64(500)},
		"cpu",
		uint64(1),        // [3] group_idx
		nil,              // [4] locality
		nil,              // [5] ownership
		"future-field-1", // [6] future unknown field
	}

	rawBytes, err := msgpack.Marshal(vllmEvent)
	require.NoError(t, err)

	event, err := adapter.decodeVLLMEvent(rawBytes)
	require.NoError(t, err)

	blockRemoved, ok := event.(*kvevents.BlockRemovedEvent)
	require.True(t, ok)
	assert.Equal(t, []uint64{500}, blockRemoved.BlockHashes)
	assert.Equal(t, "cpu", blockRemoved.DeviceTier)
	require.NotNil(t, blockRemoved.GroupIdx)
	assert.Equal(t, 1, *blockRemoved.GroupIdx)
}

// TestDecodeVLLMEvent_BlockRemovedMissingMedium tests backward compat for BlockRemoved.
func TestDecodeVLLMEvent_BlockRemovedMissingMedium(t *testing.T) {
	adapter := NewVLLMAdapter()

	vllmEvent := []any{
		"BlockRemoved",
		[]any{uint64(600)},
	}

	rawBytes, err := msgpack.Marshal(vllmEvent)
	require.NoError(t, err)

	event, err := adapter.decodeVLLMEvent(rawBytes)
	require.NoError(t, err)

	blockRemoved, ok := event.(*kvevents.BlockRemovedEvent)
	require.True(t, ok)
	assert.Equal(t, []uint64{600}, blockRemoved.BlockHashes)
	assert.Equal(t, "", blockRemoved.DeviceTier)
	assert.Nil(t, blockRemoved.GroupIdx)
}

func TestDecodeVLLMEvent_BlockStoredInvalidHMAMetadata(t *testing.T) {
	adapter := NewVLLMAdapter()

	tests := []struct {
		name    string
		event   []any
		wantErr string
	}{
		{
			name: "negative group idx",
			event: []any{
				"BlockStored",
				[]any{uint64(700)},
				uint64(699),
				[]uint32{1, 2},
				16,
				nil,
				"gpu",
				nil,
				nil,
				int64(-1),
			},
			wantErr: "group_idx",
		},
		{
			name: "non-string spec kind",
			event: []any{
				"BlockStored",
				[]any{uint64(700)},
				uint64(699),
				[]uint32{1, 2},
				16,
				nil,
				"gpu",
				nil,
				nil,
				uint64(0),
				uint64(123),
			},
			wantErr: "kv_cache_spec_kind",
		},
		{
			name: "non-numeric sliding window",
			event: []any{
				"BlockStored",
				[]any{uint64(700)},
				uint64(699),
				[]uint32{1, 2},
				16,
				nil,
				"gpu",
				nil,
				nil,
				uint64(0),
				"sliding_window",
				"bad-window",
			},
			wantErr: "kv_cache_spec_sliding_window",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rawBytes, err := msgpack.Marshal(tt.event)
			require.NoError(t, err)

			_, err = adapter.decodeVLLMEvent(rawBytes)
			require.Error(t, err)
			assert.Contains(t, err.Error(), tt.wantErr)
		})
	}
}

func TestDecodeVLLMEvent_BlockRemovedInvalidGroupIdx(t *testing.T) {
	adapter := NewVLLMAdapter()

	vllmEvent := []any{
		"BlockRemoved",
		[]any{uint64(700)},
		"gpu",
		int64(-1),
	}

	rawBytes, err := msgpack.Marshal(vllmEvent)
	require.NoError(t, err)

	_, err = adapter.decodeVLLMEvent(rawBytes)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "group_idx")
}

func intPtr(v int) *int {
	return &v
}

func TestVLLMBlockStored_CacheSalt(t *testing.T) {
	image := []any{"img", int8(4)}
	salt := kvblock.CacheSaltKey("salt")
	for _, tt := range []struct {
		name     string
		loraName any
		groupIdx any
		raw      []any
		want     [][]any
	}{
		{name: "text_only", groupIdx: 0, raw: []any{[]any{"salt"}, nil}, want: [][]any{{salt}, nil}},
		{name: "after_an_image", groupIdx: 0, raw: []any{[]any{image, "salt"}, nil}, want: [][]any{{image, salt}, nil}},
		{
			name: "after_the_lora_name", loraName: "adapter", groupIdx: 0,
			raw: []any{[]any{"adapter", "salt"}, []any{"adapter"}}, want: [][]any{{"adapter", salt}, {"adapter"}},
		},
		{
			name: "equal_to_the_lora_name", loraName: "salt", groupIdx: 0,
			raw: []any{[]any{"salt", "salt"}, []any{"salt"}}, want: [][]any{{"salt", salt}, {"salt"}},
		},
		{name: "before_a_prompt_embeds_digest", groupIdx: 1, raw: []any{[]any{"salt", []byte{1}}}, want: [][]any{{salt, []byte{1}}}},
		{name: "no_group_idx_keeps_bare_strings", raw: []any{[]any{"img", "salt"}, nil}, want: [][]any{{"img", "salt"}, nil}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			payload, err := msgpack.Marshal(map[string]any{
				"type": "BlockStored", "block_hashes": []uint64{1}, "token_ids": []uint32{1}, "block_size": 16,
				"lora_name": tt.loraName, "extra_keys": tt.raw, "group_idx": tt.groupIdx,
			})
			require.NoError(t, err)
			event, err := decodeVLLMEvent(payload)
			require.NoError(t, err)
			stored, ok := event.(*kvevents.BlockStoredEvent)
			require.True(t, ok)
			assert.Equal(t, tt.want, stored.ExtraKeys)
		})
	}
}

// TestVLLMBlockStoredInvalidExtraKeys tests invalid extra_keys type.
func TestVLLMBlockStoredInvalidExtraKeys(t *testing.T) {
	adapter := NewVLLMAdapter()

	vllmEvent := []any{
		"BlockStored",
		[]any{uint64(100)},
		uint64(99),
		[]uint32{1, 2},
		16,
		nil,
		"gpu",
		nil,
		[]any{"invalid_string"},
	}

	rawBytes, err := msgpack.Marshal(vllmEvent)
	require.NoError(t, err)

	_, err = adapter.decodeVLLMEvent(rawBytes)
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "extra_keys[0] has invalid type")
}

// TestVLLMBlockRemoved tests decoding a valid BlockRemoved event.
func TestVLLMBlockRemoved(t *testing.T) {
	adapter := NewVLLMAdapter()

	medium := "cpu"
	vllmEvent := []any{
		"BlockRemoved",
		[]any{uint64(200), uint64(201), uint64(202)},
		&medium,
	}

	rawBytes, err := msgpack.Marshal(vllmEvent)
	require.NoError(t, err)

	event, err := adapter.decodeVLLMEvent(rawBytes)
	require.NoError(t, err)
	require.NotNil(t, event)

	blockRemoved, ok := event.(*kvevents.BlockRemovedEvent)
	require.True(t, ok, "expected BlockRemovedEvent")
	assert.Equal(t, []uint64{200, 201, 202}, blockRemoved.BlockHashes)
	assert.Equal(t, "cpu", blockRemoved.DeviceTier)
}

// TestVLLMAllBlocksCleared tests decoding a valid AllBlocksCleared event.
func TestVLLMAllBlocksCleared(t *testing.T) {
	adapter := NewVLLMAdapter()

	vllmEvent := []any{"AllBlocksCleared"}

	rawBytes, err := msgpack.Marshal(vllmEvent)
	require.NoError(t, err)

	event, err := adapter.decodeVLLMEvent(rawBytes)
	require.NoError(t, err)
	require.NotNil(t, event)

	_, ok := event.(*kvevents.AllBlocksClearedEvent)
	require.True(t, ok, "expected AllBlocksClearedEvent")
}

// TestVLLMUnknownTag tests error handling for unknown event tags.
func TestVLLMUnknownTag(t *testing.T) {
	adapter := NewVLLMAdapter()

	vllmEvent := []any{"UnknownEventType", "some", "data"}

	rawBytes, err := msgpack.Marshal(vllmEvent)
	require.NoError(t, err)

	event, err := adapter.decodeVLLMEvent(rawBytes)
	assert.Error(t, err)
	assert.Nil(t, event)
	var unknown *unknownTypedEventTagError
	require.ErrorAs(t, err, &unknown)
	assert.Equal(t, "UnknownEventType", unknown.tag)
}

// TestVLLMMalformedPayload tests error handling for malformed msgpack data.
func TestVLLMMalformedPayload(t *testing.T) {
	adapter := NewVLLMAdapter()

	rawBytes := []byte{0xFF, 0xFF, 0xFF}

	event, err := adapter.decodeVLLMEvent(rawBytes)
	assert.Error(t, err)
	assert.Nil(t, event)
}

// TestVLLMEmptyPayload tests error handling for empty event bytes.
func TestVLLMEmptyPayload(t *testing.T) {
	adapter := NewVLLMAdapter()

	rawBytes := []byte{}

	event, err := adapter.decodeVLLMEvent(rawBytes)
	assert.Error(t, err)
	assert.Nil(t, event)
}

// TestVLLMMissingTag tests error handling for events without a tag.
func TestVLLMMissingTag(t *testing.T) {
	adapter := NewVLLMAdapter()

	vllmEvent := []any{}

	rawBytes, err := msgpack.Marshal(vllmEvent)
	require.NoError(t, err)

	event, err := adapter.decodeVLLMEvent(rawBytes)
	assert.Error(t, err)
	assert.Nil(t, event)
	assert.Contains(t, err.Error(), "malformed tagged union")
}

// TestVLLMEventBatch_NestedArrayEvents tests batch decoding with nested msgpack arrays.
func TestVLLMEventBatch_NestedArrayEvents(t *testing.T) {
	adapter := NewVLLMAdapter()

	blockStoredEvent := []any{
		"BlockStored",
		[]any{uint64(10), uint64(11)},
		uint64(9),
		[]uint32{1, 2, 3},
		16,
		nil,
		"gpu",
		nil,
		nil,
	}

	batch := []any{
		1234567890.0,
		[]any{blockStoredEvent},
		nil,
	}

	payload, err := msgpack.Marshal(batch)
	require.NoError(t, err)

	msg := &kvevents.RawMessage{
		Topic:    "kv@pod-1@model",
		Sequence: 1,
		Payload:  payload,
	}

	_, _, eventBatch, err := adapter.ParseMessage(msg)
	require.NoError(t, err)
	require.Len(t, eventBatch.Events, 1)

	blockStored, ok := eventBatch.Events[0].(*kvevents.BlockStoredEvent)
	require.True(t, ok, "expected BlockStoredEvent")
	assert.Equal(t, []uint64{10, 11}, blockStored.BlockHashes)
	assert.Equal(t, uint64(9), blockStored.ParentHash)
	assert.Equal(t, []uint32{1, 2, 3}, blockStored.Tokens)
	assert.Equal(t, "gpu", blockStored.DeviceTier)
}

// TestVLLMParseMessage_MapEncodedBlockStored verifies the map encoding emitted
// by newer vLLM (vllm-project/vllm#42892 dropped msgspec array_like=True):
// events arrive as field-name maps with the tag under "type".
func TestVLLMParseMessage_MapEncodedBlockStored(t *testing.T) {
	adapter := NewVLLMAdapter()

	groupIdx := 0
	blockStoredEvent := map[string]any{
		"type":              "BlockStored",
		"block_hashes":      []any{uint64(100), uint64(101)},
		"parent_block_hash": uint64(99),
		"token_ids":         []uint32{1, 2, 3},
		"block_size":        16,
		"lora_id":           nil,
		"medium":            "CPU",
		"lora_name":         nil,
		"extra_keys":        nil,
		"group_idx":         groupIdx,
		// kv_cache_spec_* omitted, as with omit_defaults.
	}
	payload, err := msgpack.Marshal([]any{1234567890.0, []any{blockStoredEvent}, nil})
	require.NoError(t, err)

	podID, modelName, eventBatch, err := adapter.ParseMessage(&kvevents.RawMessage{
		Topic:   "kv@pod-1@llama-2-7b",
		Payload: payload,
	})
	require.NoError(t, err)
	assert.Equal(t, "pod-1", podID)
	assert.Equal(t, "llama-2-7b", modelName)
	require.Len(t, eventBatch.Events, 1)

	blockStored, ok := eventBatch.Events[0].(*kvevents.BlockStoredEvent)
	require.True(t, ok)
	assert.Equal(t, []uint64{100, 101}, blockStored.BlockHashes)
	assert.Equal(t, uint64(99), blockStored.ParentHash)
	assert.Equal(t, []uint32{1, 2, 3}, blockStored.Tokens)
	assert.Equal(t, 16, blockStored.BlockSize)
	assert.Equal(t, "CPU", blockStored.DeviceTier)
	require.NotNil(t, blockStored.GroupIdx)
	assert.Equal(t, 0, *blockStored.GroupIdx)
}

// TestVLLMParseMessage_MapEncodedBlockRemovedAndCleared covers the remaining
// map-encoded event kinds, mixed with an array-encoded event in one batch.
func TestVLLMParseMessage_MapEncodedBlockRemovedAndCleared(t *testing.T) {
	adapter := NewVLLMAdapter()

	removed := map[string]any{
		"type":         "BlockRemoved",
		"block_hashes": []any{uint64(100)},
		"medium":       "CPU",
	}
	cleared := map[string]any{"type": "AllBlocksCleared"}
	arrayStored := []any{
		"BlockStored", []any{uint64(7)}, nil, []uint32{9}, 1, nil, "GPU", nil, nil,
	}
	payload, err := msgpack.Marshal(
		[]any{1234567890.0, []any{removed, cleared, arrayStored}, nil})
	require.NoError(t, err)

	_, _, eventBatch, err := adapter.ParseMessage(&kvevents.RawMessage{
		Topic:   "kv@pod-1@m",
		Payload: payload,
	})
	require.NoError(t, err)
	require.Len(t, eventBatch.Events, 3)

	blockRemoved, ok := eventBatch.Events[0].(*kvevents.BlockRemovedEvent)
	require.True(t, ok)
	assert.Equal(t, []uint64{100}, blockRemoved.BlockHashes)
	assert.Equal(t, "CPU", blockRemoved.DeviceTier)

	_, ok = eventBatch.Events[1].(*kvevents.AllBlocksClearedEvent)
	require.True(t, ok)

	_, ok = eventBatch.Events[2].(*kvevents.BlockStoredEvent)
	require.True(t, ok)
}

// TestVLLMParseMessage_MapEncodedErrors pins the error behavior for malformed
// map-encoded events: each failure mode reports a distinct, actionable error.
func TestVLLMParseMessage_MapEncodedErrors(t *testing.T) {
	adapter := NewVLLMAdapter()

	for name, tc := range map[string]struct {
		event   any
		wantErr string
	}{
		"missing tag": {
			event:   map[string]any{"block_hashes": []any{uint64(1)}},
			wantErr: `missing the "type" tag`,
		},
		"non-string tag": {
			event:   map[string]any{"type": 7},
			wantErr: "is not a string",
		},
	} {
		payload, err := msgpack.Marshal([]any{0.0, []any{tc.event}, nil})
		require.NoError(t, err, name)
		_, _, _, err = adapter.ParseMessage(&kvevents.RawMessage{
			Topic:   "kv@pod-1@m",
			Payload: payload,
		})
		require.ErrorContains(t, err, tc.wantErr, name)
	}
}

func TestVLLMParseMessage_SkipsUnknownEventTags(t *testing.T) {
	adapter := NewVLLMAdapter()

	stored := []any{"BlockStored", []any{uint64(7)}, nil, []uint32{9}, 1, nil, "GPU", nil, nil}
	removed := map[string]any{"type": "BlockRemoved", "block_hashes": []any{uint64(5)}, "medium": "GPU"}
	unknownMap := map[string]any{
		"type":         "SomethingNew",
		"block_hashes": []any{uint64(7)},
		"nested":       map[string]any{"a": []any{1, 2}},
	}
	unknownArray := []any{"SomethingNew", []any{uint64(7)}, map[string]any{"a": []any{1, 2}}}
	unknownTagOnly := []any{"SomethingNew"}
	unknownOther := []any{"AnotherNew"}

	for name, tc := range map[string]struct {
		events      []any
		want        []kvevents.EventType
		wantSkipped []string
	}{
		"map-encoded between known events": {
			events:      []any{stored, unknownMap, removed},
			want:        []kvevents.EventType{kvevents.EventTypeBlockStored, kvevents.EventTypeBlockRemoved},
			wantSkipped: []string{"SomethingNew"},
		},
		"array-encoded between known events": {
			events:      []any{stored, unknownArray, removed},
			want:        []kvevents.EventType{kvevents.EventTypeBlockStored, kvevents.EventTypeBlockRemoved},
			wantSkipped: []string{"SomethingNew"},
		},
		"array-encoded with tag only": {
			events:      []any{unknownTagOnly, removed},
			want:        []kvevents.EventType{kvevents.EventTypeBlockRemoved},
			wantSkipped: []string{"SomethingNew"},
		},
		"first and last": {
			events:      []any{unknownArray, stored, unknownMap},
			want:        []kvevents.EventType{kvevents.EventTypeBlockStored},
			wantSkipped: []string{"SomethingNew", "SomethingNew"},
		},
		"only unknown": {
			events:      []any{unknownMap, unknownArray},
			want:        []kvevents.EventType{},
			wantSkipped: []string{"SomethingNew", "SomethingNew"},
		},
		"distinct tags in wire order": {
			events:      []any{unknownOther, stored, unknownMap},
			want:        []kvevents.EventType{kvevents.EventTypeBlockStored},
			wantSkipped: []string{"AnotherNew", "SomethingNew"},
		},
	} {
		payload, err := msgpack.Marshal([]any{1.0, tc.events, nil})
		require.NoError(t, err, name)

		_, _, batch, err := adapter.ParseMessage(&kvevents.RawMessage{Topic: "kv@pod-1@m", Payload: payload})
		require.NoError(t, err, name)

		got := make([]kvevents.EventType, 0, len(batch.Events))
		for _, ev := range batch.Events {
			got = append(got, ev.Type())
		}
		assert.Equal(t, tc.want, got, name)
		assert.Equal(t, tc.wantSkipped, batch.SkippedTags, name)
	}
}

func TestVLLMParseMessage_TruncatedUnknownEventRejectsBatch(t *testing.T) {
	var payload bytes.Buffer
	encoder := msgpack.NewEncoder(&payload)
	require.NoError(t, encoder.EncodeArrayLen(2))
	require.NoError(t, encoder.EncodeFloat64(123.0))
	require.NoError(t, encoder.EncodeArrayLen(1))
	require.NoError(t, encoder.EncodeArrayLen(3))
	require.NoError(t, encoder.EncodeString("SomethingNew"))

	_, _, _, err := NewVLLMAdapter().ParseMessage(&kvevents.RawMessage{
		Topic:   "kv@pod-1@m",
		Payload: payload.Bytes(),
	})
	assert.Error(t, err)
}

func TestVLLMParseMessage_StreamAlignment(t *testing.T) {
	var payload bytes.Buffer
	encoder := msgpack.NewEncoder(&payload)
	require.NoError(t, encoder.EncodeArrayLen(2))
	require.NoError(t, encoder.EncodeFloat64(123.0))
	require.NoError(t, encoder.EncodeArrayLen(2))

	require.NoError(t, encoder.EncodeMapLen(6))
	require.NoError(t, encoder.EncodeString("block_hashes"))
	require.NoError(t, encoder.Encode([]uint64{10, 11}))
	require.NoError(t, encoder.EncodeString("parent_block_hash"))
	require.NoError(t, encoder.EncodeUint64(9))
	require.NoError(t, encoder.EncodeString("token_ids"))
	require.NoError(t, encoder.Encode([]uint32{1, 2}))
	require.NoError(t, encoder.EncodeString("block_size"))
	require.NoError(t, encoder.EncodeInt(2))
	require.NoError(t, encoder.EncodeString("future_field"))
	require.NoError(t, encoder.Encode(map[string]any{"nested": []any{1, 2}}))
	require.NoError(t, encoder.EncodeString("type"))
	require.NoError(t, encoder.EncodeString("BlockStored"))

	require.NoError(t, encoder.EncodeArrayLen(2))
	require.NoError(t, encoder.EncodeString("AllBlocksCleared"))
	require.NoError(t, encoder.Encode([]any{map[string]any{"future": true}}))

	_, _, batch, err := NewVLLMAdapter().ParseMessage(&kvevents.RawMessage{
		Topic:   "kv@pod-1@m",
		Payload: payload.Bytes(),
	})
	require.NoError(t, err)
	require.Len(t, batch.Events, 2)
	stored, ok := batch.Events[0].(*kvevents.BlockStoredEvent)
	require.True(t, ok)
	assert.Equal(t, []uint64{10, 11}, stored.BlockHashes)
	assert.Equal(t, []uint32{1, 2}, stored.Tokens)
	_, ok = batch.Events[1].(*kvevents.AllBlocksClearedEvent)
	assert.True(t, ok)
}

func TestVLLMParseMessage_UnknownMapFieldOrderIsEquivalent(t *testing.T) {
	futureValues := map[string]func(*testing.T, *msgpack.Encoder){
		"extension": func(t *testing.T, encoder *msgpack.Encoder) {
			t.Helper()
			require.NoError(t, encoder.EncodeExtHeader(42, 1))
			written, err := encoder.Writer().Write([]byte{7})
			require.NoError(t, err)
			require.Equal(t, 1, written)
		},
		"non-string map key": func(t *testing.T, encoder *msgpack.Encoder) {
			t.Helper()
			require.NoError(t, encoder.EncodeMapLen(1))
			require.NoError(t, encoder.EncodeInt(7))
			require.NoError(t, encoder.EncodeString("value"))
		},
	}

	for valueName, encodeValue := range futureValues {
		for _, valueFirst := range []bool{false, true} {
			name := fmt.Sprintf("%s/value-first=%t", valueName, valueFirst)
			t.Run(name, func(t *testing.T) {
				var payload bytes.Buffer
				encoder := msgpack.NewEncoder(&payload)
				require.NoError(t, encoder.EncodeArrayLen(2))
				require.NoError(t, encoder.EncodeFloat64(0))
				require.NoError(t, encoder.EncodeArrayLen(1))
				require.NoError(t, encoder.EncodeMapLen(2))
				if valueFirst {
					require.NoError(t, encoder.EncodeString("future"))
					encodeValue(t, encoder)
				}
				require.NoError(t, encoder.EncodeString("type"))
				require.NoError(t, encoder.EncodeString("AllBlocksCleared"))
				if !valueFirst {
					require.NoError(t, encoder.EncodeString("future"))
					encodeValue(t, encoder)
				}

				_, _, batch, err := NewVLLMAdapter().ParseMessage(&kvevents.RawMessage{
					Topic:   "kv@pod-1@m",
					Payload: payload.Bytes(),
				})
				require.NoError(t, err)
				require.Len(t, batch.Events, 1)
				_, ok := batch.Events[0].(*kvevents.AllBlocksClearedEvent)
				require.True(t, ok)
			})
		}
	}
}

func TestDecodeVLLMEvent_TruncatedDeferredExtensionDoesNotTrustDeclaredLength(t *testing.T) {
	var payload bytes.Buffer
	encoder := msgpack.NewEncoder(&payload)
	require.NoError(t, encoder.EncodeMapLen(2))
	require.NoError(t, encoder.EncodeString("future"))
	written, err := encoder.Writer().Write([]byte{msgpcode.Ext32, 0xff, 0xff, 0xff, 0xff, 42})
	require.NoError(t, err)
	require.Equal(t, 6, written)

	_, err = decodeVLLMEvent(payload.Bytes())
	require.ErrorIs(t, err, io.EOF)
}

func TestVLLMParseMessage_MissingRequiredFields(t *testing.T) {
	tests := map[string]struct {
		event   any
		wantErr string
	}{
		"array": {
			event:   []any{"BlockStored", []uint64{1}, nil, []uint32{1}},
			wantErr: "need at least 5 fields",
		},
		"array nil token": {
			event:   []any{"BlockStored", []uint64{1}, nil, []any{nil}, 1},
			wantErr: "token_ids[0]",
		},
		"array nil block size": {
			event:   []any{"BlockStored", []uint64{1}, nil, []uint32{1}, nil},
			wantErr: "block_size",
		},
		"map": {
			event: map[string]any{
				"type":              "BlockStored",
				"block_hashes":      []uint64{1},
				"parent_block_hash": nil,
				"block_size":        1,
			},
			wantErr: `missing required field "token_ids"`,
		},
		"map nil block size": {
			event: map[string]any{
				"type":              "BlockStored",
				"block_hashes":      []uint64{1},
				"parent_block_hash": nil,
				"token_ids":         []uint32{1},
				"block_size":        nil,
			},
			wantErr: "block_size",
		},
	}

	for name, tt := range tests {
		t.Run(name, func(t *testing.T) {
			payload, err := msgpack.Marshal([]any{0.0, []any{tt.event}})
			require.NoError(t, err)
			_, _, _, err = NewVLLMAdapter().ParseMessage(&kvevents.RawMessage{
				Topic:   "kv@pod-1@m",
				Payload: payload,
			})
			require.ErrorContains(t, err, "failed to decode vLLM event")
			require.ErrorContains(t, err, tt.wantErr)
		})
	}
}

func TestVLLMParseMessage_RejectsTruncatedLargeArrays(t *testing.T) {
	buildBatch := func(t *testing.T, encodeEvent func(*msgpack.Encoder)) []byte {
		t.Helper()
		var payload bytes.Buffer
		encoder := msgpack.NewEncoder(&payload)
		require.NoError(t, encoder.EncodeArrayLen(2))
		require.NoError(t, encoder.EncodeFloat64(0))
		encodeEvent(encoder)
		return payload.Bytes()
	}

	t.Run("event batch", func(t *testing.T) {
		payload := buildBatch(t, func(encoder *msgpack.Encoder) {
			require.NoError(t, encoder.EncodeArrayLen(1<<30))
		})
		_, _, _, err := NewVLLMAdapter().ParseMessage(&kvevents.RawMessage{
			Topic:   "kv@pod-1@m",
			Payload: payload,
		})
		require.Error(t, err)
	})

	t.Run("block hashes", func(t *testing.T) {
		payload := buildBatch(t, func(encoder *msgpack.Encoder) {
			require.NoError(t, encoder.EncodeArrayLen(1))
			require.NoError(t, encoder.EncodeArrayLen(5))
			require.NoError(t, encoder.EncodeString("BlockStored"))
			require.NoError(t, encoder.EncodeArrayLen(1<<30))
		})
		_, _, _, err := NewVLLMAdapter().ParseMessage(&kvevents.RawMessage{
			Topic:   "kv@pod-1@m",
			Payload: payload,
		})
		require.Error(t, err)
	})

	t.Run("invalid scalar field", func(t *testing.T) {
		payload := buildBatch(t, func(encoder *msgpack.Encoder) {
			require.NoError(t, encoder.EncodeArrayLen(1))
			require.NoError(t, encoder.EncodeArrayLen(5))
			require.NoError(t, encoder.EncodeString("BlockStored"))
			require.NoError(t, encoder.EncodeArrayLen(0))
			require.NoError(t, encoder.EncodeNil())
			require.NoError(t, encoder.EncodeArrayLen(0))
			require.NoError(t, encoder.EncodeArrayLen(1<<30))
		})
		_, _, _, err := NewVLLMAdapter().ParseMessage(&kvevents.RawMessage{
			Topic:   "kv@pod-1@m",
			Payload: payload,
		})
		require.ErrorContains(t, err, "block_size")
	})

	t.Run("nested extra key", func(t *testing.T) {
		payload := buildBatch(t, func(encoder *msgpack.Encoder) {
			require.NoError(t, encoder.EncodeArrayLen(1))
			require.NoError(t, encoder.EncodeArrayLen(9))
			require.NoError(t, encoder.EncodeString("BlockStored"))
			require.NoError(t, encoder.EncodeArrayLen(0))
			require.NoError(t, encoder.EncodeNil())
			require.NoError(t, encoder.EncodeArrayLen(0))
			require.NoError(t, encoder.EncodeInt(1))
			require.NoError(t, encoder.EncodeNil())
			require.NoError(t, encoder.EncodeNil())
			require.NoError(t, encoder.EncodeNil())
			require.NoError(t, encoder.EncodeArrayLen(1))
			require.NoError(t, encoder.EncodeArrayLen(1))
			require.NoError(t, encoder.EncodeArrayLen(1<<30))
		})
		_, _, _, err := NewVLLMAdapter().ParseMessage(&kvevents.RawMessage{
			Topic:   "kv@pod-1@m",
			Payload: payload,
		})
		require.Error(t, err)
	})
}

func TestDecodeVLLMEvent_RejectsScalar(t *testing.T) {
	payload, err := msgpack.Marshal("BlockStored")
	require.NoError(t, err)

	_, err = NewVLLMAdapter().decodeVLLMEvent(payload)
	require.ErrorContains(t, err, "event is neither an array nor a map")
}

func TestDecodeVLLMEvent_ByteHashes(t *testing.T) {
	tests := map[string]struct {
		hash    []byte
		want    uint64
		wantErr string
	}{
		"short": {hash: []byte{0x12, 0x34}, want: 0x1234},
		"eight bytes": {
			hash: []byte{1, 2, 3, 4, 5, 6, 7, 8},
			want: 0x0102030405060708,
		},
		"long": {
			hash: []byte{0xff, 0xee, 1, 2, 3, 4, 5, 6, 7, 8},
			want: 0x0102030405060708,
		},
		"empty": {hash: []byte{}, wantErr: "hash byte slice is empty"},
	}

	for name, tt := range tests {
		t.Run(name, func(t *testing.T) {
			payload, err := msgpack.Marshal([]any{
				"BlockStored", []any{tt.hash}, nil, []uint32{1}, 1,
			})
			require.NoError(t, err)
			event, err := NewVLLMAdapter().decodeVLLMEvent(payload)
			if tt.wantErr != "" {
				require.ErrorContains(t, err, tt.wantErr)
				return
			}
			require.NoError(t, err)
			stored, ok := event.(*kvevents.BlockStoredEvent)
			require.True(t, ok)
			assert.Equal(t, []uint64{tt.want}, stored.BlockHashes)
		})
	}
}

func TestVLLMParseMessage_OrderedMapErrors(t *testing.T) {
	for name, fields := range map[string][]any{
		"duplicate tag":             {"type", "AllBlocksCleared", "type", "AllBlocksCleared"},
		"invalid tokens before tag": {"token_ids", []any{"invalid"}, "type", "BlockStored"},
	} {
		t.Run(name, func(t *testing.T) {
			var payload bytes.Buffer
			enc := msgpack.NewEncoder(&payload)
			require.NoError(t, enc.EncodeArrayLen(2))
			require.NoError(t, enc.EncodeFloat64(0))
			require.NoError(t, enc.EncodeArrayLen(1))
			require.NoError(t, enc.EncodeMapLen(len(fields)/2))
			for _, field := range fields {
				require.NoError(t, enc.Encode(field))
			}
			_, _, _, err := NewVLLMAdapter().ParseMessage(&kvevents.RawMessage{Payload: payload.Bytes()})
			if name == "duplicate tag" {
				require.ErrorContains(t, err, "more than one")
			} else {
				require.ErrorContains(t, err, `map-encoded event field "token_ids"`)
				require.ErrorContains(t, err, "token_ids[0]")
			}
		})
	}
}

func TestDecodeVLLMEvent_NilRequiredArrays(t *testing.T) {
	for _, field := range []string{"block_hashes", "token_ids"} {
		for _, encoding := range []string{"array", "map"} {
			t.Run(field+"/"+encoding, func(t *testing.T) {
				hashes, tokens := any([]uint64{1}), any([]uint32{1})
				if field == "block_hashes" {
					hashes = nil
				} else {
					tokens = nil
				}
				var event any = []any{"BlockStored", hashes, nil, tokens, 1}
				if encoding == "map" {
					event = map[string]any{"type": "BlockStored", "block_hashes": hashes, "token_ids": tokens, "block_size": 1}
				}
				payload, err := msgpack.Marshal(event)
				require.NoError(t, err)
				_, err = decodeVLLMEvent(payload)
				require.ErrorContains(t, err, field+" is not an array: <nil>")
			})
		}
	}
}

func TestDecodeVLLMEvent_ExtraKeyValues(t *testing.T) {
	values := []any{nil, true, false, float32(1.5), float64(2.5), []byte{1, 2}, []any{"nested", int16(-7)}, map[string]any{"nested": uint64(9)}}
	for _, tagFirst := range []bool{true, false} {
		t.Run(fmt.Sprint(tagFirst), func(t *testing.T) {
			var payload bytes.Buffer
			enc := msgpack.NewEncoder(&payload)
			require.NoError(t, enc.EncodeMapLen(5))
			if tagFirst {
				require.NoError(t, enc.EncodeString("type"))
				require.NoError(t, enc.EncodeString("BlockStored"))
			}
			for _, field := range []any{"block_hashes", []uint64{1}, "token_ids", []uint32{1}, "block_size", 1, "extra_keys", [][]any{values}} {
				require.NoError(t, enc.Encode(field))
			}
			if !tagFirst {
				require.NoError(t, enc.EncodeString("type"))
				require.NoError(t, enc.EncodeString("BlockStored"))
			}
			event, err := decodeVLLMEvent(payload.Bytes())
			require.NoError(t, err)
			stored, ok := event.(*kvevents.BlockStoredEvent)
			require.True(t, ok)
			require.Equal(t, [][]any{values}, stored.ExtraKeys)
		})
	}
}

func TestDecodeVLLMEvent_NestingLimit(t *testing.T) {
	var nested any = true
	for range 64 {
		nested = []any{nested}
	}
	for name, event := range map[string]any{
		"extra keys":        []any{"BlockStored", []uint64{1}, nil, []uint32{1}, 1, nil, nil, nil, [][]any{{nested}}},
		"trailing field":    []any{"AllBlocksCleared", nested},
		"unknown map field": map[string]any{"type": "AllBlocksCleared", "future": nested},
	} {
		t.Run(name, func(t *testing.T) {
			payload, err := msgpack.Marshal(event)
			require.NoError(t, err)
			_, err = decodeVLLMEvent(payload)
			require.ErrorContains(t, err, "maximum nesting depth")
		})
	}
}

func TestDecodeVLLMEvent_HashLengthLimit(t *testing.T) {
	for _, length := range []int{64, 65} {
		t.Run(fmt.Sprint(length), func(t *testing.T) {
			payload, err := msgpack.Marshal([]any{"BlockRemoved", []any{bytes.Repeat([]byte{1}, length)}})
			require.NoError(t, err)
			event, err := decodeVLLMEvent(payload)
			if length == 65 {
				require.ErrorContains(t, err, "hash byte slice exceeds")
			} else {
				require.NoError(t, err)
				require.Equal(t, []uint64{0x0101010101010101}, event.(*kvevents.BlockRemovedEvent).BlockHashes)
			}
		})
	}
}

func TestDecodeVLLMEvent_ExtraKeyNestingOrder(t *testing.T) {
	for _, depth := range []int{61, 62, 63, 64} {
		for _, tagFirst := range []bool{true, false} {
			t.Run(fmt.Sprintf("depth=%d/tag-first=%t", depth, tagFirst), func(t *testing.T) {
				var nested any = true
				for range depth {
					nested = []any{nested}
				}
				var payload bytes.Buffer
				enc := msgpack.NewEncoder(&payload)
				require.NoError(t, enc.EncodeMapLen(5))
				if tagFirst {
					require.NoError(t, enc.EncodeString("type"))
					require.NoError(t, enc.EncodeString("BlockStored"))
				}
				for _, field := range []any{"block_hashes", []uint64{1}, "token_ids", []uint32{1}, "block_size", 1, "extra_keys", [][]any{{nested}}} {
					require.NoError(t, enc.Encode(field))
				}
				if !tagFirst {
					require.NoError(t, enc.EncodeString("type"))
					require.NoError(t, enc.EncodeString("BlockStored"))
				}
				_, err := decodeVLLMEvent(payload.Bytes())
				if depth < 64 {
					require.NoError(t, err)
				} else {
					require.ErrorContains(t, err, "maximum nesting depth")
				}
			})
		}
	}
}

func TestDecodeVLLMEvent_LargeExtraKeyOrder(t *testing.T) {
	value := bytes.Repeat([]byte{1}, (1<<20)+1)
	for _, tagFirst := range []bool{true, false} {
		t.Run(fmt.Sprint(tagFirst), func(t *testing.T) {
			var payload bytes.Buffer
			enc := msgpack.NewEncoder(&payload)
			require.NoError(t, enc.EncodeMapLen(5))
			if tagFirst {
				require.NoError(t, enc.EncodeString("type"))
				require.NoError(t, enc.EncodeString("BlockStored"))
			}
			for _, field := range []any{"block_hashes", []uint64{1}, "token_ids", []uint32{1}, "block_size", 1, "extra_keys", [][]any{{value}}} {
				require.NoError(t, enc.Encode(field))
			}
			if !tagFirst {
				require.NoError(t, enc.EncodeString("type"))
				require.NoError(t, enc.EncodeString("BlockStored"))
			}
			event, err := decodeVLLMEvent(payload.Bytes())
			require.NoError(t, err)
			require.Equal(t, [][]any{{value}}, event.(*kvevents.BlockStoredEvent).ExtraKeys)
		})
	}
}

func TestVLLMParseMessage_RejectsUnbackedBinaryAndStringLengths(t *testing.T) {
	const maxAllocBytes = 16 << 20
	bin32Claim := []byte{msgpcode.Bin32, 0xff, 0xff, 0xff, 0xff}
	str32Claim := []byte{msgpcode.Str32, 0xff, 0xff, 0xff, 0xff}

	encodeBatch := func(tail []byte, fields ...any) []byte {
		var buf bytes.Buffer
		enc := msgpack.NewEncoder(&buf)
		require.NoError(t, enc.EncodeArrayLen(2))
		require.NoError(t, enc.EncodeFloat64(0))
		require.NoError(t, enc.EncodeArrayLen(1))
		for _, f := range fields {
			switch v := f.(type) {
			case [2]int: // {kind: 0=array, 1=map, len}
				if v[0] == 0 {
					require.NoError(t, enc.EncodeArrayLen(v[1]))
				} else {
					require.NoError(t, enc.EncodeMapLen(v[1]))
				}
			default:
				require.NoError(t, enc.Encode(v))
			}
		}
		buf.Write(tail)
		return buf.Bytes()
	}
	arrLen := func(n int) [2]int { return [2]int{0, n} }
	mapLen := func(n int) [2]int { return [2]int{1, n} }

	arrExtraPrefix := []any{arrLen(9), "BlockStored", []uint64{1}, nil, []uint32{1}, 16, nil, nil, nil, arrLen(1), arrLen(1)}
	mapExtraPrefix := []any{mapLen(5), "type", "BlockStored", "block_hashes", []uint64{1}, "token_ids", []uint32{1}, "block_size", 1, "extra_keys", arrLen(1), arrLen(1)}
	optMediumPrefix := []any{arrLen(7), "BlockStored", []uint64{1}, nil, []uint32{1}, 16, nil}
	partialBin32 := append(append([]byte(nil), bin32Claim...), make([]byte, maxDecodePreallocate+500)...)

	tests := []struct {
		name       string
		payload    []byte
		iterations int
		wantErr    error
	}{
		{"extra_keys_bin32", encodeBatch(bin32Claim, arrExtraPrefix...), 1, io.EOF},
		{"extra_keys_bin32_partial", encodeBatch(partialBin32, arrExtraPrefix...), 1, io.ErrUnexpectedEOF},
		{"extra_keys_bin32_map", encodeBatch(bin32Claim, mapExtraPrefix...), 1, io.EOF},
		{"extra_keys_str32_repeated", encodeBatch(str32Claim, arrExtraPrefix...), 10, io.EOF},
		{"event_tag_str32_repeated", encodeBatch(str32Claim, arrLen(1)), 10, io.EOF},
		{"map_event_tag_str32_repeated", encodeBatch(str32Claim, mapLen(1), "type"), 10, io.EOF},
		{"optional_string_str32_repeated", encodeBatch(str32Claim, optMediumPrefix...), 10, io.EOF},
		{"map_field_name_str32_repeated", encodeBatch(str32Claim, mapLen(1)), 10, io.EOF},
		{"extra_keys_map_key_str32_repeated", encodeBatch(str32Claim, append(arrExtraPrefix, mapLen(1))...), 10, io.EOF},
	}

	adapter := NewVLLMAdapter()
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			runtime.GC()
			var before, after runtime.MemStats
			runtime.ReadMemStats(&before)
			for range tc.iterations {
				_, _, _, err := adapter.ParseMessage(&kvevents.RawMessage{Topic: "kv@pod-1@model", Payload: tc.payload})
				require.ErrorIs(t, err, tc.wantErr)
			}
			runtime.ReadMemStats(&after)
			require.Less(t, after.TotalAlloc-before.TotalAlloc, uint64(maxAllocBytes))
		})
	}
}

func TestDecodeVLLMEvent_BoundaryBinaryAndStringLengths(t *testing.T) {
	for _, length := range []int{0, 255, maxDecodePreallocate, maxDecodePreallocate + 1, maxDecodePreallocate * 2, (1 << 16) + 1} {
		t.Run(fmt.Sprintf("len_%d", length), func(t *testing.T) {
			rawBytes, text := bytes.Repeat([]byte{0xab}, length), strings.Repeat("a", length)
			eventMap := map[string]any{
				"type": "BlockStored", "block_hashes": []uint64{1}, "token_ids": []uint32{1}, "block_size": 16,
				"lora_name": text, "extra_keys": [][]any{{rawBytes, text, map[string]any{text: int8(1)}}},
			}
			if length > 255 {
				eventMap[text] = "ignored-unknown-field"
			}
			payload, err := msgpack.Marshal(eventMap)
			require.NoError(t, err)
			event, err := decodeVLLMEvent(payload)
			require.NoError(t, err)
			stored := event.(*kvevents.BlockStoredEvent)
			require.Equal(t, text, *stored.LoraName)
			require.Equal(t, [][]any{{rawBytes, text, map[string]any{text: int8(1)}}}, stored.ExtraKeys)
			require.NotNil(t, stored.ExtraKeys[0][0].([]byte))
		})
	}

	t.Run("long_unknown_event_tag", func(t *testing.T) {
		longTag := strings.Repeat("x", maxDecodePreallocate+17)
		payload, err := msgpack.Marshal([]any{1.0, []any{[]any{longTag}, map[string]any{"type": longTag}}})
		require.NoError(t, err)
		_, _, batch, err := NewVLLMAdapter().ParseMessage(&kvevents.RawMessage{Topic: "kv@pod-1@model", Payload: payload})
		require.NoError(t, err)
		require.Equal(t, []string{longTag, longTag}, batch.SkippedTags)
	})
}

func TestTypedBatchRequiresExplicitSchema(t *testing.T) {
	payload, err := msgpack.Marshal([]any{1.0, []any{}})
	require.NoError(t, err)
	var batch msgpackTypedEventBatch
	require.EqualError(t, msgpack.Unmarshal(payload, &batch), "event batch schema is required")

	batch.schema = &vllmWireSchema
	require.NoError(t, msgpack.Unmarshal(payload, &batch))
	batch.schema = &sglangWireSchema
	require.ErrorContains(t, msgpack.Unmarshal(payload, &batch), "SGLang event batch: need at least 3 fields")
}
