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
	"fmt"

	"github.com/vmihailenco/msgpack/v5"
	"github.com/vmihailenco/msgpack/v5/msgpcode"

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
)

var sglangWireSchema = eventWireSchema{
	name:                 "SGLang",
	minimumBatchFields:   3,
	minimumStoredFields:  7,
	minimumRemovedFields: 3,
	storedFields:         sglangBlockStoredFieldDecoders,
	removedFields:        sglangBlockRemovedFieldDecoders,
	storedEvent:          (*typedEventFields).sglangBlockStoredEvent,
	unknownTagPrefix:     "unknown event tag",
}

// SGLangAdapter parses SGLang KV events from arrays and tagged maps.
type SGLangAdapter struct{}

var sglangBlockStoredFieldDecoders = []eventFieldDecoder{
	{"block_hashes", decodeHashesField},
	{"parent_block_hash", decodeParentHashField},
	{"token_ids", decodeSGLangTokensField},
	{"block_size", decodeBlockSizeField},
	{"lora_id", decodeLoraID},
	{"medium", decodeMedium},
	{"cache_salt", decodeSGLangCacheSalt},
	{"session_id", decodeSessionID},
	{"lora_name", decodeLoraName},
}

var sglangBlockRemovedFieldDecoders = []eventFieldDecoder{
	{"block_hashes", decodeHashesField},
	{"medium", decodeMedium},
}

// NewSGLangAdapter creates a SGLang adapter.
func NewSGLangAdapter() *SGLangAdapter {
	return &SGLangAdapter{}
}

func init() {
	Register(EngineTypeSGLang, func() kvevents.EngineAdapter { return NewSGLangAdapter() })
}

// ShardingKey extracts the pod-id segment from a SGLang raw message topic.
// Expected topic format: "kv@<pod-id>@<model-name>" (same as vLLM).
func (s *SGLangAdapter) ShardingKey(msg *kvevents.RawMessage) string {
	podID, _ := parseTopic(msg.Topic)
	return podID
}

// ParseMessage parses a raw transport message into domain data.
// It extracts pod identity and model name from the topic,
// and decodes the msgpack payload into an EventBatch.
func (s *SGLangAdapter) ParseMessage(msg *kvevents.RawMessage) (string, string, kvevents.EventBatch, error) {
	podID, modelName := topicIdentity(msg)

	batch := msgpackTypedEventBatch{schema: &sglangWireSchema}
	if err := msgpack.Unmarshal(msg.Payload, &batch); err != nil {
		return "", "", kvevents.EventBatch{}, fmt.Errorf("failed to decode SGLang event batch: %w", err)
	}
	eventBatch := kvevents.EventBatch{
		Timestamp:        batch.timestamp,
		Events:           batch.events,
		DataParallelRank: batch.dataParallelRank,
	}

	return podID, modelName, eventBatch, nil
}

func decodeSGLangTokensField(dec *msgpack.Decoder, fields *typedEventFields) error {
	tokens, lookahead, err := decodeSGLangTokenIDs(dec)
	if err != nil {
		return err
	}
	fields.tokens = tokens
	fields.lookaheadToken = lookahead
	fields.hasTokens = true
	return nil
}

func decodeSGLangTokenIDs(dec *msgpack.Decoder) ([]uint32, *uint32, error) {
	count, err := dec.DecodeArrayLen()
	if err != nil {
		return nil, nil, fmt.Errorf("token_ids is not an array: %w", err)
	}
	if count < 0 {
		return nil, nil, fmt.Errorf("token_ids is not an array: <nil>")
	}
	tokens := make([]uint32, 0, min(count, maxDecodePreallocate))
	if count == 0 {
		return tokens, nil, nil
	}
	code, err := dec.PeekCode()
	if err != nil {
		return nil, nil, fmt.Errorf("token_ids[0]: %w", err)
	}
	bigrams := msgpcode.IsFixedArray(code) || code == msgpcode.Array16 || code == msgpcode.Array32
	var nextToken uint32
	for i := range count {
		if bigrams {
			pairSize, err := dec.DecodeArrayLen()
			if err != nil {
				return nil, nil, fmt.Errorf("token_ids[%d]: %w", i, err)
			}
			if pairSize != 2 {
				return nil, nil, fmt.Errorf("token_ids[%d]: expected pair of length 2, got %d", i, pairSize)
			}
		}
		token, err := decodeTokenID(dec)
		if err != nil {
			return nil, nil, fmt.Errorf("token_ids[%d]: %w", i, err)
		}
		if bigrams {
			if i > 0 && token != nextToken {
				return nil, nil, fmt.Errorf("token_ids[%d]: bigram does not overlap the preceding pair", i)
			}
			nextToken, err = decodeTokenID(dec)
			if err != nil {
				return nil, nil, fmt.Errorf("token_ids[%d]: %w", i, err)
			}
		}
		tokens = append(tokens, token)
	}
	if bigrams {
		return tokens, &nextToken, nil
	}
	return tokens, nil, nil
}

func decodeSGLangCacheSalt(dec *msgpack.Decoder, fields *typedEventFields) error {
	code, err := dec.PeekCode()
	if err != nil {
		return err
	}
	if msgpcode.IsFixedMap(code) || code == msgpcode.Map16 || code == msgpcode.Map32 {
		return skipValue(dec)
	}
	value, err := decodeOptionalString(dec)
	if err != nil {
		return fmt.Errorf("cache_salt is not a string: %w", err)
	}
	if value != nil {
		fields.cacheSalt = *value
	}
	return nil
}

func (f *typedEventFields) sglangBlockStoredEvent() *kvevents.BlockStoredEvent {
	event := f.blockStoredEvent()
	event.LookaheadToken = f.lookaheadToken
	// Child blocks inherit the salt through the parent's request key.
	if f.cacheSalt != "" && f.parentHash == 0 && len(f.blockHashes) > 0 {
		event.ExtraKeys = make([][]any, len(f.blockHashes))
		event.ExtraKeys[0] = []any{kvblock.CacheSaltKey(f.cacheSalt)}
	}
	return event
}
