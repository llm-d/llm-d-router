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
	"crypto/sha256"
	"fmt"
	"strings"

	"github.com/vmihailenco/msgpack/v5"
	"github.com/vmihailenco/msgpack/v5/msgpcode"

	"github.com/llm-d/llm-d-router/pkg/common/clamp"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
)

const (
	// Common event type tags shared across engine adapters.
	eventTagBlockStored      = "BlockStored"
	eventTagBlockRemoved     = "BlockRemoved"
	eventTagAllBlocksCleared = "AllBlocksCleared"
)

// parseTopic extracts pod ID and model name from the topic format "kv@<pod-id>@<model-name>".
func parseTopic(topic string) (string, string) {
	topicParts := strings.Split(topic, "@")
	if len(topicParts) == 3 {
		return topicParts[1], stripOwnerTopicSuffix(topicParts[2])
	}
	return topic, ""
}

// topicIdentity returns the pod ID and model name for a message. A subscriber
// that dialed the pod already knows it, so with per-pod subscriptions the topic
// may name the model alone ("kv@<model-name>"), which lets every replica of a
// model server publish under the same topic.
func topicIdentity(msg *kvevents.RawMessage) (string, string) {
	if msg.SourceEndpoint != "" {
		if _, model, ok := strings.Cut(msg.Topic, "@"); ok && model != "" && !strings.Contains(model, "@") {
			return msg.SourceEndpoint, stripOwnerTopicSuffix(model)
		}
	}
	return parseTopic(msg.Topic)
}

// stripOwnerTopicSuffix removes SGLang's worker identity suffix from a model name.
func stripOwnerTopicSuffix(model string) string {
	const marker = "/owner/"
	const suffixLen = len(marker) + sha256.Size*2
	if len(model) <= suffixLen {
		return model
	}
	start := len(model) - suffixLen
	if !strings.HasPrefix(model[start:], marker) {
		return model
	}
	for i := start + len(marker); i < len(model); i++ {
		c := model[i]
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return model
		}
	}
	return model[:start]
}

func decodeTokenID(dec *msgpack.Decoder) (uint32, error) {
	code, err := dec.PeekCode()
	if err != nil {
		return 0, err
	}
	if !isIntegerCode(code) {
		return 0, fmt.Errorf("unsupported numeric type: MessagePack code %#x", code)
	}
	if code >= msgpcode.NegFixedNumLow || code == msgpcode.Int8 || code == msgpcode.Int16 || code == msgpcode.Int32 || code == msgpcode.Int64 {
		value, err := dec.DecodeInt64()
		if err != nil {
			return 0, err
		}
		return clamp.Uint32(value), nil
	}
	value, err := dec.DecodeUint64()
	if err != nil {
		return 0, err
	}
	return clamp.Uint32(clamp.Int64(value)), nil
}

func isIntegerCode(code byte) bool {
	return msgpcode.IsFixedNum(code) || code == msgpcode.Uint8 || code == msgpcode.Uint16 ||
		code == msgpcode.Uint32 || code == msgpcode.Uint64 || code == msgpcode.Int8 ||
		code == msgpcode.Int16 || code == msgpcode.Int32 || code == msgpcode.Int64
}
