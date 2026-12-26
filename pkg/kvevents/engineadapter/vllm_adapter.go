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

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
)

var vllmWireSchema = eventWireSchema{
	name:                 "vLLM",
	minimumBatchFields:   2,
	minimumStoredFields:  5,
	minimumRemovedFields: 2,
	storedFields:         vllmBlockStoredFieldDecoders,
	removedFields:        vllmBlockRemovedFieldDecoders,
	storedEvent:          (*typedEventFields).vllmBlockStoredEvent,
	skipUnknownTags:      true,
}

// VLLMAdapter parses vLLM KV-cache events.
type VLLMAdapter struct{}

// NewVLLMAdapter creates a vLLM adapter.
func NewVLLMAdapter() *VLLMAdapter {
	return &VLLMAdapter{}
}

func init() {
	Register(kvevents.EngineTypeVLLM, func() kvevents.EngineAdapter { return NewVLLMAdapter() })
}

// ShardingKey extracts the pod ID from a vLLM message topic.
func (v *VLLMAdapter) ShardingKey(msg *kvevents.RawMessage) string {
	podID, _ := parseTopic(msg.Topic)
	return podID
}

// ParseMessage decodes one vLLM event batch.
func (v *VLLMAdapter) ParseMessage(msg *kvevents.RawMessage) (string, string, kvevents.EventBatch, error) {
	podID, modelName := topicIdentity(msg)

	vllmBatch := msgpackTypedEventBatch{schema: &vllmWireSchema}
	if err := msgpack.Unmarshal(msg.Payload, &vllmBatch); err != nil {
		return "", "", kvevents.EventBatch{}, fmt.Errorf("failed to decode vLLM event batch: %w", err)
	}

	return podID, modelName, kvevents.EventBatch{
		Timestamp:        vllmBatch.timestamp,
		Events:           vllmBatch.events,
		DataParallelRank: vllmBatch.dataParallelRank,
		SkippedTags:      vllmBatch.skippedTags,
		SkippedFields:    vllmBatch.skippedFields,
	}, nil
}

// cacheSaltBlockStoredEvent types the cache salt in extra_keys. Events with group_idx (vLLM v0.20.0+) report
// multimodal items as tuples, so a bare string is the LoRA name, always first, or the cache salt.
// Older events can report multimodal items as bare strings too and are left as they are.
func (f *typedEventFields) cacheSaltBlockStoredEvent() *kvevents.BlockStoredEvent {
	event := f.blockStoredEvent()
	if event.GroupIdx == nil {
		return event
	}
	for _, blockKeys := range event.ExtraKeys {
		for i, key := range blockKeys {
			salt, ok := key.(string)
			if !ok || (i == 0 && event.LoraName != nil && salt == *event.LoraName) {
				continue
			}
			blockKeys[i] = kvblock.CacheSaltKey(salt)
		}
	}
	return event
}

func (v *VLLMAdapter) decodeVLLMEvent(payload []byte) (kvevents.GenericEvent, error) {
	event, err := decodeVLLMEvent(payload)
	if err != nil {
		return nil, fmt.Errorf("unmarshal event payload: %w", err)
	}
	return event, nil
}

// vllmBlockStoredEvent builds a BlockStored event and applies vLLM's
// lookahead hashing. With EAGLE or MTP and prefix caching, vLLM hashes each
// block over its tokens and the token after it, and reports that token in
// lookahead_token_ids. Such a block is the same window as an SGLang bigram
// page, so the event carries the token after the last block as its
// LookaheadToken and is indexed under bigram keys. Lookahead the router cannot
// model marks the event unsupported, so it is skipped instead of indexed under
// plain keys that alias blocks with different next tokens.
func (f *typedEventFields) vllmBlockStoredEvent() *kvevents.BlockStoredEvent {
	event := f.cacheSaltBlockStoredEvent()
	if f.lookaheadTokenIDs == nil {
		return event
	}
	token, ok := vllmLookaheadToken(f.lookaheadTokenIDs, event.Tokens, event.BlockSize, len(event.BlockHashes))
	switch {
	case !ok:
		event.UnsupportedLookahead = true
	case token != nil:
		event.LookaheadToken = token
		event.LookaheadHashed = true
	}
	return event
}

// vllmLookaheadToken returns the token after the last block when every block
// was hashed over exactly one lookahead token, or nil when none was. It
// reports false for lookahead it cannot represent: a list count that differs
// from the block count, more than one token per block, a mix of lengths, or,
// on a dense event, a lookahead token that is not the first token of the next
// block.
func vllmLookaheadToken(lists [][]uint32, tokens []uint32, blockSize, numBlocks int) (*uint32, bool) {
	if len(lists) != numBlocks {
		return nil, false
	}
	empty := 0
	for _, l := range lists {
		switch len(l) {
		case 0:
			empty++
		case 1:
		default:
			return nil, false
		}
	}
	if empty == len(lists) {
		return nil, true
	}
	if empty > 0 {
		return nil, false
	}
	if blockSize > 0 && len(tokens) == numBlocks*blockSize {
		for i := range numBlocks - 1 {
			if lists[i][0] != tokens[(i+1)*blockSize] {
				return nil, false
			}
		}
	}
	token := lists[numBlocks-1][0]
	return &token, true
}
