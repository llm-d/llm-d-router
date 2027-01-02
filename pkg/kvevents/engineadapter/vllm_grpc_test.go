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

package engineadapter

import (
	"bytes"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/vmihailenco/msgpack/v5"
	"google.golang.org/protobuf/encoding/protowire"
	"google.golang.org/protobuf/proto"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
)

// Use the adapter capability so the test also compiles without the stream decoder.
func grpcBatchParser(t *testing.T) interface {
	ParseGRPCResponse(*vllmpb.SubscribeKvEventsResponse) (uint64, kvevents.EventBatch, error)
} {
	t.Helper()
	adapter, err := NewAdapter(kvevents.EngineTypeVLLM)
	require.NoError(t, err)
	parser, ok := adapter.(interface {
		ParseGRPCResponse(*vllmpb.SubscribeKvEventsResponse) (uint64, kvevents.EventBatch, error)
	})
	require.True(t, ok, "vLLM adapter cannot decode a KV stream response")
	return parser
}

func grpcBatchResponse(events ...*vllmpb.KvCacheEvent) *vllmpb.SubscribeKvEventsResponse {
	return &vllmpb.SubscribeKvEventsResponse{Item: &vllmpb.SubscribeKvEventsResponse_Batch{
		Batch: &vllmpb.KvEventBatch{SequenceNumber: 42, Ts: 10.25, DataParallelRank: proto.Uint32(0), Events: events},
	}}
}

func grpcClearEvent() *vllmpb.KvCacheEvent {
	return &vllmpb.KvCacheEvent{Event: &vllmpb.KvCacheEvent_AllBlocksCleared{AllBlocksCleared: &vllmpb.AllBlocksCleared{}}}
}

func grpcStoredEvent(store *vllmpb.BlockStored) *vllmpb.KvCacheEvent {
	return &vllmpb.KvCacheEvent{Event: &vllmpb.KvCacheEvent_BlockStored{BlockStored: store}}
}

func grpcExtraText(text string) *vllmpb.ExtraKeyValue {
	return &vllmpb.ExtraKeyValue{Value: &vllmpb.ExtraKeyValue_Text{Text: text}}
}

func TestVLLMGRPCBatchMatchesMessagePack(t *testing.T) {
	for _, tc := range []struct {
		name      string
		sessionID *string
	}{
		{name: "present_session", sessionID: proto.String("request-42")},
		{name: "empty_session", sessionID: proto.String("")},
		{name: "absent_session"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			hashes := []*vllmpb.BlockHash{
				{Value: &vllmpb.BlockHash_UnsignedValue{UnsignedValue: 1 << 63}},
				{Value: &vllmpb.BlockHash_SignedValue{SignedValue: -2}},
				{Value: &vllmpb.BlockHash_Digest{Digest: []byte{0xff, 1, 2, 3, 4, 5, 6, 7, 8}}},
			}
			store := &vllmpb.BlockStored{
				BlockHashes: hashes, ParentBlockHash: &vllmpb.BlockHash{Value: &vllmpb.BlockHash_Digest{Digest: []byte{0x12, 0x34}}},
				TokenIds: []uint32{1, 2, 3, 4, 5, 6}, BlockSize: 2,
				LoraId: proto.Int64(0), LoraName: proto.String("adapter"), GroupIdx: proto.Uint32(0),
				Medium: proto.String("GPU"), KvCacheSpecKind: proto.String("full_attention"),
				KvCacheSpecSlidingWindow: proto.Uint32(0),
				SessionId:                tc.sessionID, Locality: proto.String("LOCAL"), Ownership: proto.String("shared"),
				ExtraKeys: []*vllmpb.BlockExtraKeys{
					{Keys: []*vllmpb.ExtraKeyValue{
						grpcExtraText("adapter"),
						{Value: &vllmpb.ExtraKeyValue_Tuple{Tuple: &vllmpb.ExtraKeyTuple{Items: []*vllmpb.ExtraKeyValue{
							grpcExtraText("image"),
							{Value: &vllmpb.ExtraKeyValue_Integer{Integer: -1}},
							{Value: &vllmpb.ExtraKeyValue_Integer{Integer: 2}},
						}}}},
						grpcExtraText("salt"),
						{Value: &vllmpb.ExtraKeyValue_Data{Data: []byte{0x10}}},
					}},
					{}, {},
				},
				LookaheadTokenIds: []*vllmpb.TokenIds{{Ids: []uint32{3}}, {Ids: []uint32{5}}, {Ids: []uint32{7}}},
			}
			remove := &vllmpb.KvCacheEvent{Event: &vllmpb.KvCacheEvent_BlockRemoved{BlockRemoved: &vllmpb.BlockRemoved{
				BlockHashes: hashes[:1], Medium: proto.String("CPU"), GroupIdx: proto.Uint32(0),
				Locality: proto.String("REMOTE"), Ownership: proto.String("shared"),
			}}}
			response := grpcBatchResponse(grpcStoredEvent(store), remove, grpcClearEvent())
			payload, err := msgpack.Marshal([]any{10.25, []any{
				[]any{"BlockStored", []any{uint64(1 << 63), int64(-2), hashes[2].GetDigest()}, []byte{0x12, 0x34},
					store.TokenIds, 2, 0, "GPU", "adapter",
					[][]any{{"adapter", []any{"image", int64(-1), int64(2)}, "salt", []byte{0x10}}, nil, nil},
					0, "full_attention", 0, "LOCAL", "shared", tc.sessionID, [][]uint32{{3}, {5}, {7}}},
				[]any{"BlockRemoved", []uint64{1 << 63}, "CPU", 0, "REMOTE", "shared"},
				[]any{"AllBlocksCleared"},
			}, 0})
			require.NoError(t, err)
			_, _, want, err := NewVLLMAdapter().ParseMessage(&kvevents.RawMessage{Payload: payload})
			require.NoError(t, err)

			wire, err := proto.Marshal(response)
			require.NoError(t, err)
			var received vllmpb.SubscribeKvEventsResponse
			require.NoError(t, proto.Unmarshal(wire, &received))
			seq, got, err := grpcBatchParser(t).ParseGRPCResponse(&received)
			require.NoError(t, err)
			require.Equal(t, uint64(42), seq)
			require.Equal(t, []uint64{1 << 63, ^uint64(1), 0x0102030405060708}, got.Events[0].(*kvevents.BlockStoredEvent).BlockHashes)
			require.Equal(t, want, got)
		})
	}
}

func TestVLLMGRPCTokenlessStore(t *testing.T) {
	response := grpcBatchResponse(grpcStoredEvent(&vllmpb.BlockStored{
		BlockHashes: []*vllmpb.BlockHash{{Value: &vllmpb.BlockHash_UnsignedValue{UnsignedValue: 9}}},
		Medium:      proto.String("CPU"),
	}))
	response.GetBatch().DataParallelRank = nil
	_, batch, err := grpcBatchParser(t).ParseGRPCResponse(response)
	require.NoError(t, err)
	require.Nil(t, batch.DataParallelRank)
	require.Equal(t, []kvevents.GenericEvent{&kvevents.BlockStoredEvent{
		BlockHashes: []uint64{9}, DeviceTier: "CPU",
	}}, batch.Events)
}

func TestVLLMGRPCPreservesSparseStore(t *testing.T) {
	response := grpcBatchResponse(grpcStoredEvent(&vllmpb.BlockStored{
		BlockHashes:     []*vllmpb.BlockHash{{Value: &vllmpb.BlockHash_UnsignedValue{UnsignedValue: 9}}},
		TokenIds:        []uint32{1, 2, 3, 4},
		BlockSize:       2,
		GroupIdx:        proto.Uint32(0),
		KvCacheSpecKind: proto.String("sliding_window"),
	}), grpcClearEvent())
	_, batch, err := grpcBatchParser(t).ParseGRPCResponse(response)
	require.NoError(t, err)
	require.Equal(t, []kvevents.GenericEvent{
		&kvevents.BlockStoredEvent{
			BlockHashes: []uint64{9}, Tokens: []uint32{1, 2, 3, 4}, BlockSize: 2,
			GroupIdx: new(0), KVCacheSpecKind: kvevents.KVCacheSpecKindSlidingWindow,
		},
		&kvevents.AllBlocksClearedEvent{},
	}, batch.Events)
}

// vLLM sends a sparse-kind store even when it kept none of the blocks. The
// batch must decode as it does over ZMQ, with the other stores in it.
func TestVLLMGRPCKeepsBatchWithEmptyWindowStore(t *testing.T) {
	for _, kind := range []string{"sliding_window", "sliding_window_mla", "mamba", "chunked_local_attention"} {
		t.Run(kind, func(t *testing.T) {
			payload, err := msgpack.Marshal([]any{10.25, []any{
				[]any{"BlockStored", []uint64{9}, nil, []uint32{1, 2}, 2, nil, "GPU", nil, nil, 0, "full_attention"},
				[]any{"BlockStored", []uint64{}, nil, []uint32{1, 2}, 2, nil, "GPU", nil, nil, 1, kind},
			}, 0})
			require.NoError(t, err)
			_, _, want, err := NewVLLMAdapter().ParseMessage(&kvevents.RawMessage{Payload: payload})
			require.NoError(t, err)

			store := func(group uint32, kind string, hashes ...*vllmpb.BlockHash) *vllmpb.KvCacheEvent {
				return grpcStoredEvent(&vllmpb.BlockStored{
					BlockHashes: hashes, TokenIds: []uint32{1, 2}, BlockSize: 2,
					Medium: proto.String("GPU"), GroupIdx: proto.Uint32(group), KvCacheSpecKind: proto.String(kind),
				})
			}
			_, got, err := grpcBatchParser(t).ParseGRPCResponse(grpcBatchResponse(
				store(0, "full_attention", &vllmpb.BlockHash{Value: &vllmpb.BlockHash_UnsignedValue{UnsignedValue: 9}}),
				store(1, kind)))
			require.NoError(t, err)
			require.Equal(t, want, got)
		})
	}
}

func TestVLLMGRPCRejectsMalformedBatch(t *testing.T) {
	for _, tc := range []struct {
		name    string
		corrupt func(*vllmpb.BlockStored)
		wantErr string
	}{
		{"missing_hash_list", func(s *vllmpb.BlockStored) { s.BlockHashes = nil }, "block_hashes"},
		{"dense_group_without_hashes", func(s *vllmpb.BlockStored) {
			s.BlockHashes = nil
			s.GroupIdx = proto.Uint32(0)
			s.KvCacheSpecKind = proto.String("full_attention")
		}, "block_hashes"},
		{"window_group_without_hashes_or_tokens", func(s *vllmpb.BlockStored) {
			s.BlockHashes, s.TokenIds = nil, nil
			s.GroupIdx = proto.Uint32(0)
			s.KvCacheSpecKind = proto.String("sliding_window")
		}, "block_hashes"},
		{"missing_hash_value", func(s *vllmpb.BlockStored) { s.BlockHashes[0] = &vllmpb.BlockHash{} }, "block_hashes[0]"},
		{"empty_digest", func(s *vllmpb.BlockStored) { s.BlockHashes[0].Value = &vllmpb.BlockHash_Digest{} }, "digest"},
		{"oversize_digest", func(s *vllmpb.BlockStored) {
			s.BlockHashes[0].Value = &vllmpb.BlockHash_Digest{Digest: make([]byte, maxDecodeHashBytes+1)}
		}, "digest"},
		{"missing_parent_value", func(s *vllmpb.BlockStored) { s.ParentBlockHash = &vllmpb.BlockHash{} }, "parent_block_hash"},
		{"wrong_wire_type_parent_hash", func(s *vllmpb.BlockStored) { setVarintField(s, 2) }, "BlockStored field 2"},
		{"wrong_wire_type_in_parent_hash", func(s *vllmpb.BlockStored) {
			s.ParentBlockHash = &vllmpb.BlockHash{Value: &vllmpb.BlockHash_UnsignedValue{UnsignedValue: 3}}
			setVarintField(s.ParentBlockHash, 3)
		}, "BlockHash field 3"},
		{"zero_block_size_with_tokens", func(s *vllmpb.BlockStored) { s.BlockSize = 0 }, "block_size"},
		{"bad_token_count", func(s *vllmpb.BlockStored) { s.BlockSize = 2 }, "token_ids"},
		{"more_hashes_than_token_blocks", func(s *vllmpb.BlockStored) {
			s.BlockHashes = append(s.BlockHashes, s.BlockHashes[0])
		}, "token_ids"},
		{"more_token_blocks_than_hashes", func(s *vllmpb.BlockStored) {
			s.TokenIds = append(s.TokenIds, 3)
		}, "token_ids"},
		{"dense_group_with_missing_hash", func(s *vllmpb.BlockStored) {
			s.TokenIds = append(s.TokenIds, 3)
			s.GroupIdx = proto.Uint32(0)
			s.KvCacheSpecKind = proto.String("full_attention")
		}, "token_ids"},
		{"bad_lookahead_count", func(s *vllmpb.BlockStored) {
			s.LookaheadTokenIds = []*vllmpb.TokenIds{{Ids: []uint32{3}}, {Ids: []uint32{4}}}
		}, "lookahead_token_ids"},
		{"bad_extra_key_count", func(s *vllmpb.BlockStored) { s.ExtraKeys = []*vllmpb.BlockExtraKeys{{}, {}} }, "extra_keys"},
		{"missing_extra_key_value", func(s *vllmpb.BlockStored) {
			s.ExtraKeys = []*vllmpb.BlockExtraKeys{{Keys: []*vllmpb.ExtraKeyValue{{}}}}
		}, "extra_keys[0]"},
		{"wrong_wire_type_extra_keys", func(s *vllmpb.BlockStored) {
			s.ExtraKeys = []*vllmpb.BlockExtraKeys{{}}
			setVarintField(s.ExtraKeys[0], 1)
		}, "BlockExtraKeys field 1"},
		{"wrong_wire_type_lookahead_ids", func(s *vllmpb.BlockStored) {
			s.LookaheadTokenIds = []*vllmpb.TokenIds{{}}
			// ids also accepts an unpacked varint, so only another wire type is malformed.
			wire := protowire.AppendTag(nil, 1, protowire.Fixed32Type)
			s.LookaheadTokenIds[0].ProtoReflect().SetUnknown(protowire.AppendFixed32(wire, 3))
		}, "TokenIds field 1"},
		{"wrong_wire_type_extra_key_value", func(s *vllmpb.BlockStored) {
			value := grpcExtraText("image")
			setVarintField(value, 2)
			s.ExtraKeys = []*vllmpb.BlockExtraKeys{{Keys: []*vllmpb.ExtraKeyValue{value}}}
		}, "ExtraKeyValue field 2"},
		{"wrong_wire_type_extra_key_tuple", func(s *vllmpb.BlockStored) {
			tuple := &vllmpb.ExtraKeyTuple{}
			setVarintField(tuple, 1)
			s.ExtraKeys = []*vllmpb.BlockExtraKeys{{Keys: []*vllmpb.ExtraKeyValue{
				{Value: &vllmpb.ExtraKeyValue_Tuple{Tuple: tuple}},
			}}}
		}, "ExtraKeyTuple field 1"},
		{"deep_extra_key", func(s *vllmpb.BlockStored) {
			value := grpcExtraText("image")
			for range maxDecodeDepth {
				value = &vllmpb.ExtraKeyValue{Value: &vllmpb.ExtraKeyValue_Tuple{
					Tuple: &vllmpb.ExtraKeyTuple{Items: []*vllmpb.ExtraKeyValue{value}},
				}}
			}
			s.ExtraKeys = []*vllmpb.BlockExtraKeys{{Keys: []*vllmpb.ExtraKeyValue{value}}}
		}, "nesting depth"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			store := &vllmpb.BlockStored{
				BlockHashes: []*vllmpb.BlockHash{{Value: &vllmpb.BlockHash_UnsignedValue{UnsignedValue: 1}}},
				TokenIds:    []uint32{2}, BlockSize: 1,
			}
			tc.corrupt(store)
			wire, err := proto.Marshal(grpcBatchResponse(grpcClearEvent(), grpcStoredEvent(store)))
			require.NoError(t, err)
			var response vllmpb.SubscribeKvEventsResponse
			require.NoError(t, proto.Unmarshal(wire, &response))
			seq, batch, err := grpcBatchParser(t).ParseGRPCResponse(&response)
			require.ErrorContains(t, err, tc.wantErr)
			require.Zero(t, seq)
			require.Zero(t, batch, "a malformed event must not expose an earlier clear")
		})
	}
}

// setVarintField preserves a known bytes field as if it arrived as a varint.
func setVarintField(message proto.Message, number protowire.Number) {
	wire := protowire.AppendTag(nil, number, protowire.VarintType)
	message.ProtoReflect().SetUnknown(protowire.AppendVarint(wire, 1))
}

func TestVLLMGRPCRejectsMissingBatchOrEvent(t *testing.T) {
	remove := &vllmpb.BlockRemoved{BlockHashes: []*vllmpb.BlockHash{{Value: &vllmpb.BlockHash_UnsignedValue{UnsignedValue: 1}}}}
	setVarintField(remove, 2)
	for _, tc := range []struct {
		name     string
		response *vllmpb.SubscribeKvEventsResponse
	}{
		{"nil_response", nil},
		{"missing_batch", &vllmpb.SubscribeKvEventsResponse{}},
		{"missing_event", grpcBatchResponse(grpcClearEvent(), &vllmpb.KvCacheEvent{})},
		{"missing_clear_payload", grpcBatchResponse(&vllmpb.KvCacheEvent{Event: &vllmpb.KvCacheEvent_AllBlocksCleared{}})},
		{"missing_remove_hash", grpcBatchResponse(&vllmpb.KvCacheEvent{Event: &vllmpb.KvCacheEvent_BlockRemoved{
			BlockRemoved: &vllmpb.BlockRemoved{BlockHashes: []*vllmpb.BlockHash{{}}},
		}})},
		{"wrong_wire_type_remove_field", grpcBatchResponse(grpcClearEvent(), &vllmpb.KvCacheEvent{
			Event: &vllmpb.KvCacheEvent_BlockRemoved{BlockRemoved: remove},
		})},
	} {
		t.Run(tc.name, func(t *testing.T) {
			seq, batch, err := grpcBatchParser(t).ParseGRPCResponse(tc.response)
			require.Error(t, err)
			require.Zero(t, seq)
			require.Zero(t, batch)
		})
	}
}

func TestVLLMGRPCSkipsUnknownVariant(t *testing.T) {
	unknown := &vllmpb.KvCacheEvent{}
	wire := protowire.AppendTag(nil, 15, protowire.BytesType)
	require.NoError(t, proto.Unmarshal(protowire.AppendBytes(wire, nil), unknown))
	seq, batch, err := grpcBatchParser(t).ParseGRPCResponse(grpcBatchResponse(grpcClearEvent(), unknown))
	require.NoError(t, err)
	require.Equal(t, uint64(42), seq)
	require.Equal(t, []kvevents.GenericEvent{&kvevents.AllBlocksClearedEvent{}}, batch.Events)
	require.Equal(t, []string{"unknown_protobuf_variant"}, batch.SkippedTags)
}

func FuzzVLLMGRPCBatch(f *testing.F) {
	valid, err := proto.Marshal(grpcBatchResponse(grpcClearEvent()))
	require.NoError(f, err)
	f.Add(valid)
	// A batch with a valid clear followed by an event without a variant.
	malformed := []byte{0x0a, 0x08, 0x08, 42, 0x22, 0x02, 0x1a, 0, 0x22, 0}
	f.Add(malformed)
	// Field 1 of the second event has the wrong wire type for BlockStored.
	malformedStore := []byte{0x0a, 0x0a, 0x08, 42, 0x22, 0x02, 0x1a, 0, 0x22, 0x02, 0x08, 0x01}
	f.Add(malformedStore)
	// The batch's repeated events field has the wrong wire type after a valid clear.
	malformedEnvelope := []byte{0x0a, 0x08, 0x08, 42, 0x22, 0x02, 0x1a, 0, 0x20, 0x01}
	f.Add(malformedEnvelope)
	f.Fuzz(func(t *testing.T, wire []byte) {
		var response vllmpb.SubscribeKvEventsResponse
		isMalformedSeed := bytes.Equal(wire, malformed) || bytes.Equal(wire, malformedStore) || bytes.Equal(wire, malformedEnvelope)
		if err := proto.Unmarshal(wire, &response); err != nil {
			require.False(t, isMalformedSeed, "the malformed seed must reach the batch decoder: %v", err)
			return
		}
		sequence, batch, err := grpcBatchParser(t).ParseGRPCResponse(&response)
		if isMalformedSeed {
			require.Error(t, err)
		}
		if err != nil {
			require.Zero(t, sequence)
			require.Zero(t, batch)
			return
		}
		require.NotNil(t, response.GetBatch())
		require.Equal(t, response.GetBatch().GetSequenceNumber(), sequence)
		require.Len(t, batch.Events, len(response.GetBatch().GetEvents())-len(batch.SkippedTags))
	})
}
