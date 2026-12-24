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
	storedEvent:          (*typedEventFields).cacheSaltBlockStoredEvent,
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
