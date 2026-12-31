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
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"slices"

	"google.golang.org/protobuf/encoding/protowire"
	"google.golang.org/protobuf/proto"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
)

// ParseGRPCResponse converts one stream response in event order. On error it
// returns no batch, so callers cannot dispatch a valid prefix of a bad batch.
func (v *VLLMAdapter) ParseGRPCResponse(response *vllmpb.SubscribeKvEventsResponse) (uint64, kvevents.EventBatch, error) {
	item, ok := response.GetItem().(*vllmpb.SubscribeKvEventsResponse_Batch)
	if !ok || item == nil || item.Batch == nil {
		return 0, kvevents.EventBatch{}, errors.New("missing KV event batch")
	}
	wire := item.Batch
	// A known envelope field in the unknown bytes would drop part of the batch.
	for _, envelope := range []proto.Message{response, wire} {
		if _, err := grpcUnknownFields(envelope); err != nil {
			return 0, kvevents.EventBatch{}, err
		}
	}
	rank, err := grpcOptionalInt(wire.DataParallelRank, "data_parallel_rank")
	if err != nil {
		return 0, kvevents.EventBatch{}, err
	}
	batch := kvevents.EventBatch{
		Timestamp:        wire.Ts,
		DataParallelRank: rank,
		Events:           make([]kvevents.GenericEvent, 0, len(wire.Events)),
	}
	for i, event := range wire.Events {
		futureVariant, err := grpcUnknownFields(event)
		if err != nil {
			return 0, kvevents.EventBatch{}, fmt.Errorf("event %d: %w", i, err)
		}
		if event.GetEvent() == nil && futureVariant {
			batch.SkippedTags = append(batch.SkippedTags, "unknown_protobuf_variant")
			continue
		}
		decoded, err := grpcKVEvent(event)
		if err != nil {
			return 0, kvevents.EventBatch{}, fmt.Errorf("event %d: %w", i, err)
		}
		batch.Events = append(batch.Events, decoded)
	}
	return wire.SequenceNumber, batch, nil
}

// grpcUnknownFields reports whether the message carries an unknown message
// field, which is how a future event variant arrives. The protobuf decoder also
// preserves known fields with the wrong wire type in the unknown bytes.
func grpcUnknownFields(message proto.Message) (bool, error) {
	reflected := message.ProtoReflect()
	unknown := reflected.GetUnknown()
	fields := reflected.Descriptor().Fields()
	futureVariant := false
	for len(unknown) > 0 {
		number, wireType, n := protowire.ConsumeField(unknown)
		if n < 0 {
			return false, protowire.ParseError(n)
		}
		if fields.ByNumber(number) != nil {
			return false, fmt.Errorf("invalid wire encoding for %s field %d", reflected.Descriptor().Name(), number)
		}
		futureVariant = futureVariant || wireType == protowire.BytesType
		unknown = unknown[n:]
	}
	return futureVariant, nil
}

func grpcKVEvent(event *vllmpb.KvCacheEvent) (kvevents.GenericEvent, error) {
	switch item := event.GetEvent().(type) {
	case *vllmpb.KvCacheEvent_BlockStored:
		if item != nil && item.BlockStored != nil {
			return grpcBlockStored(item.BlockStored)
		}
	case *vllmpb.KvCacheEvent_BlockRemoved:
		if item != nil && item.BlockRemoved != nil {
			remove := item.BlockRemoved
			if _, err := grpcUnknownFields(remove); err != nil {
				return nil, err
			}
			hashes, err := grpcBlockHashes(remove.BlockHashes)
			if err != nil {
				return nil, err
			}
			groupIdx, err := grpcOptionalInt(remove.GroupIdx, "group_idx")
			if err != nil {
				return nil, err
			}
			return &kvevents.BlockRemovedEvent{
				BlockHashes: hashes,
				DeviceTier:  remove.GetMedium(),
				GroupIdx:    groupIdx,
				Locality:    remove.GetLocality(),
				Ownership:   remove.GetOwnership(),
			}, nil
		}
	case *vllmpb.KvCacheEvent_AllBlocksCleared:
		if item != nil && item.AllBlocksCleared != nil {
			if _, err := grpcUnknownFields(item.AllBlocksCleared); err != nil {
				return nil, err
			}
			return &kvevents.AllBlocksClearedEvent{}, nil
		}
	}
	return nil, errors.New("missing or unsupported KV event")
}

func grpcBlockStored(store *vllmpb.BlockStored) (kvevents.GenericEvent, error) {
	if _, err := grpcUnknownFields(store); err != nil {
		return nil, err
	}
	specKind := kvevents.KVCacheSpecKind(store.GetKvCacheSpecKind())
	// Sparse groups can include tokens for null pages without
	// hashes. Dense stores must identify every token block. A group store
	// may omit its kind; the stream checks it against the learned layout.
	sparse := store.GroupIdx != nil && (specKind == "" || specKind.MayOmitBlockHashes())
	hashes := []uint64{}
	var err error
	// vLLM sends a sparse-kind store even when all of its pages are null.
	if len(store.BlockHashes) > 0 || len(store.TokenIds) == 0 || !sparse {
		if hashes, err = grpcBlockHashes(store.BlockHashes); err != nil {
			return nil, err
		}
	}
	fields := typedEventFields{
		blockHashes: hashes,
		tokens:      slices.Clone(store.TokenIds),
		medium:      store.GetMedium(),
		locality:    store.GetLocality(),
		ownership:   store.GetOwnership(),
		specKind:    specKind,
	}
	if store.ParentBlockHash != nil {
		fields.parentHash, err = grpcBlockHash(store.ParentBlockHash)
		if err != nil {
			return nil, fmt.Errorf("parent_block_hash: %w", err)
		}
	}
	if int64(store.BlockSize) > math.MaxInt {
		return nil, fmt.Errorf("block_size: %d is outside the platform int range", store.BlockSize)
	}
	fields.blockSize = int(store.BlockSize)
	// Offload notifications can identify a block by hash without its tokens.
	if n := len(store.TokenIds); n != 0 {
		if fields.blockSize == 0 {
			return nil, errors.New("block_size is zero for a store with tokens")
		}
		blocks := n / fields.blockSize
		if n%fields.blockSize != 0 || blocks < len(hashes) || (!sparse && blocks != len(hashes)) {
			return nil, errors.New("token_ids do not match block_size and block_hashes")
		}
	}
	if fields.loraID, err = grpcOptionalInt(store.LoraId, "lora_id"); err != nil {
		return nil, err
	}
	if store.LoraName != nil {
		fields.loraName = new(*store.LoraName)
	}
	if store.SessionId != nil {
		fields.sessionID = new(*store.SessionId)
	}
	if fields.groupIdx, err = grpcOptionalInt(store.GroupIdx, "group_idx"); err != nil {
		return nil, err
	}
	if fields.slidingWindow, err = grpcOptionalInt(store.KvCacheSpecSlidingWindow, "kv_cache_spec_sliding_window"); err != nil {
		return nil, err
	}

	for _, block := range store.LookaheadTokenIds {
		if _, err := grpcUnknownFields(block); err != nil {
			return nil, err
		}
	}

	if n := len(store.ExtraKeys); n > 0 {
		if n != len(hashes) {
			return nil, errors.New("extra_keys count does not match block_hashes")
		}
		fields.extraKeys = make([][]any, n)
		for i, block := range store.ExtraKeys {
			if _, err := grpcUnknownFields(block); err != nil {
				return nil, fmt.Errorf("extra_keys[%d]: %w", i, err)
			}
			fields.extraKeys[i], err = grpcExtraKeys(block.GetKeys(), 0)
			if err != nil {
				return nil, fmt.Errorf("extra_keys[%d]: %w", i, err)
			}
		}
	}
	if n := len(store.LookaheadTokenIds); n > 0 {
		if n != len(hashes) {
			return nil, errors.New("lookahead_token_ids count does not match block_hashes")
		}
		fields.lookaheadTokenIDs = make([][]uint32, n)
		for i, block := range store.LookaheadTokenIds {
			fields.lookaheadTokenIDs[i] = block.GetIds()
		}
	}
	return fields.vllmBlockStoredEvent(), nil
}

func grpcOptionalInt[T uint32 | int64](value *T, field string) (*int, error) {
	var converted *int
	if value != nil {
		n := int64(*value)
		if n < math.MinInt || n > math.MaxInt {
			return nil, fmt.Errorf("%s: %d is outside the platform int range", field, n)
		}
		converted = new(int(n))
	}
	return converted, nil
}

func grpcBlockHashes(hashes []*vllmpb.BlockHash) ([]uint64, error) {
	if len(hashes) == 0 {
		return nil, errors.New("missing block_hashes")
	}
	result := make([]uint64, len(hashes))
	for i, hash := range hashes {
		value, err := grpcBlockHash(hash)
		if err != nil {
			return nil, fmt.Errorf("block_hashes[%d]: %w", i, err)
		}
		result[i] = value
	}
	return result, nil
}

func grpcBlockHash(hash *vllmpb.BlockHash) (uint64, error) {
	if _, err := grpcUnknownFields(hash); err != nil {
		return 0, err
	}
	switch value := hash.GetValue().(type) {
	case *vllmpb.BlockHash_UnsignedValue:
		if value != nil {
			return value.UnsignedValue, nil
		}
	case *vllmpb.BlockHash_SignedValue:
		if value != nil {
			return uint64(value.SignedValue), nil // #nosec G115 -- Preserve the signed hash bits.
		}
	case *vllmpb.BlockHash_Digest:
		if value != nil {
			n := len(value.Digest)
			if n == 0 || n > maxDecodeHashBytes {
				return 0, fmt.Errorf("block hash digest length %d is outside [1, %d]", n, maxDecodeHashBytes)
			}
			// Match MessagePack: the final eight bytes form the big-endian hash.
			var tail [8]byte
			kept := min(n, len(tail))
			copy(tail[len(tail)-kept:], value.Digest[n-kept:])
			return binary.BigEndian.Uint64(tail[:]), nil
		}
	}
	return 0, errors.New("missing or unsupported block hash value")
}

func grpcExtraKeys(keys []*vllmpb.ExtraKeyValue, depth int) ([]any, error) {
	if len(keys) == 0 {
		return nil, nil
	}
	if depth >= maxDecodeDepth {
		return nil, fmt.Errorf("extra key exceeds the maximum nesting depth of %d", maxDecodeDepth)
	}
	result := make([]any, len(keys))
	for i, key := range keys {
		value, err := grpcExtraKey(key, depth)
		if err != nil {
			return nil, fmt.Errorf("key %d: %w", i, err)
		}
		result[i] = value
	}
	return result, nil
}

func grpcExtraKey(key *vllmpb.ExtraKeyValue, depth int) (any, error) {
	if _, err := grpcUnknownFields(key); err != nil {
		return nil, err
	}
	switch value := key.GetValue().(type) {
	case *vllmpb.ExtraKeyValue_Text:
		if value != nil {
			return value.Text, nil
		}
	case *vllmpb.ExtraKeyValue_Data:
		if value != nil {
			return slices.Clone(value.Data), nil
		}
	case *vllmpb.ExtraKeyValue_Integer:
		if value != nil {
			return value.Integer, nil
		}
	case *vllmpb.ExtraKeyValue_Tuple:
		if value != nil && value.Tuple != nil {
			if _, err := grpcUnknownFields(value.Tuple); err != nil {
				return nil, err
			}
			return grpcExtraKeys(value.Tuple.Items, depth+1)
		}
	}
	return nil, errors.New("missing or unsupported extra key value")
}
