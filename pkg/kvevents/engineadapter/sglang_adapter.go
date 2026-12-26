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
	"strings"

	"github.com/vmihailenco/msgpack/v5"
	"github.com/vmihailenco/msgpack/v5/msgpcode"

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
)

const (
	// sglangMMCacheSaltPrefix is SGLang's prefix for whole-request multimodal
	// cache namespaces.
	sglangMMCacheSaltPrefix = "sglang-mm-v1:"
)

var sglangWireSchema = eventWireSchema{
	name:                 "SGLang",
	minimumBatchFields:   3,
	minimumStoredFields:  7,
	minimumRemovedFields: 3,
	storedFields:         sglangBlockStoredFieldDecoders,
	storedMapOnlyFields:  sglangBlockStoredMapOnlyFieldDecoders,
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

// SGLang publishes multimodal routing spans and request_cache_salt only in
// Dynamo tagged-map events, never as positional array slots.
var sglangBlockStoredMapOnlyFieldDecoders = []eventFieldDecoder{
	{"mm_routing_spans", decodeSGLangMMRoutingSpans},
	{"request_cache_salt", decodeSGLangRequestCacheSalt},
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
	Register(kvevents.EngineTypeSGLang, func() kvevents.EngineAdapter { return NewSGLangAdapter() })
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
	modelName = stripOwnerSuffix(modelName)

	batch := msgpackTypedEventBatch{schema: &sglangWireSchema}
	if err := msgpack.Unmarshal(msg.Payload, &batch); err != nil {
		return "", "", kvevents.EventBatch{}, fmt.Errorf("failed to decode SGLang event batch: %w", err)
	}
	eventBatch := kvevents.EventBatch{
		Timestamp:        batch.timestamp,
		Events:           batch.events,
		DataParallelRank: batch.dataParallelRank,
		SkippedFields:    batch.skippedFields,
	}

	return podID, modelName, eventBatch, nil
}

// SGLang appends ownerSuffix and a lowercase hex SHA-256 digest of the cache
// owner to the configured topic when a storage backend publishes under a cache
// owner. The digest changes with each engine incarnation.
const (
	ownerSuffix    = "/owner/"
	ownerDigestLen = 64 // hex length of a SHA-256 digest
)

// stripOwnerSuffix removes a trailing SGLang owner suffix from a model name.
// Only that exact shape is removed, and never down to an empty model.
func stripOwnerSuffix(model string) string {
	cut := len(model) - len(ownerSuffix) - ownerDigestLen
	if cut <= 0 || model[cut:cut+len(ownerSuffix)] != ownerSuffix {
		return model
	}
	for _, c := range model[cut+len(ownerSuffix):] {
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return model
		}
	}
	return model[:cut]
}

type sglangMMRoutingSpan struct {
	start  int
	length int
	label  string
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
	if !fields.hasTag && (msgpcode.IsFixedMap(code) || code == msgpcode.Map16 || code == msgpcode.Map32) {
		return decodeSGLangPositionalMetadata(dec, fields)
	}
	return decodeSGLangSaltString(dec, fields)
}

// SGLang v0.5.18 and v0.5.19 put cache_salt inside the positional metadata slot.
func decodeSGLangPositionalMetadata(dec *msgpack.Decoder, fields *typedEventFields) error {
	count, err := dec.DecodeMapLen()
	if err != nil {
		return err
	}
	for range count {
		name, err := decodeString(dec)
		if err != nil {
			return err
		}
		if name == "cache_salt" {
			err = decodeSGLangSaltString(dec, fields)
		} else {
			err = skipValueWithDepth(dec, maxDecodeDepth-1)
		}
		if err != nil {
			return err
		}
	}
	return nil
}

func decodeSGLangSaltString(dec *msgpack.Decoder, fields *typedEventFields) error {
	value, err := decodeOptionalString(dec)
	if err != nil {
		return fmt.Errorf("cache_salt is not a string: %w", err)
	}
	if value != nil {
		fields.cacheSalt = *value
	}
	return nil
}

// decodeSGLangRequestCacheSalt records SGLang's presence-gated request salt.
// Explicit nil marks an unsalted request and suppresses fallback to cache_salt.
func decodeSGLangRequestCacheSalt(dec *msgpack.Decoder, fields *typedEventFields) error {
	value, err := decodeOptionalString(dec)
	if err != nil {
		return fmt.Errorf("request_cache_salt is not a string: %w", err)
	}
	fields.hasRequestCacheSalt = true
	if value != nil {
		fields.requestCacheSalt = *value
	} else {
		fields.requestCacheSalt = ""
	}
	return nil
}

// decodeSGLangMMRoutingSpans decodes SGLang's BlockStored.mm_routing_spans
// field: per block (aligned with block_hashes), a list of [start, length, label]
// runs of labeled multimodal tokens.
func decodeSGLangMMRoutingSpans(dec *msgpack.Decoder, fields *typedEventFields) error {
	isNil, err := decodeNil(dec)
	if err != nil || isNil {
		if err == nil {
			fields.mmRoutingSpans = nil
		}
		return err
	}
	blockCount, err := dec.DecodeArrayLen()
	if err != nil {
		return fmt.Errorf("mm_routing_spans is not an array: %w", err)
	}
	if blockCount < 0 {
		fields.mmRoutingSpans = nil
		return nil
	}
	perBlock := make([][]sglangMMRoutingSpan, 0, min(blockCount, maxDecodePreallocate))
	var prevLabel string
	var labelScratch [256]byte
	for i := range blockCount {
		isBlockNil, err := decodeNil(dec)
		if err != nil {
			return fmt.Errorf("mm_routing_spans[%d]: %w", i, err)
		}
		if isBlockNil {
			perBlock = append(perBlock, nil)
			continue
		}
		spanCount, err := dec.DecodeArrayLen()
		if err != nil {
			return fmt.Errorf("mm_routing_spans[%d] is not an array: %w", i, err)
		}
		if spanCount <= 0 {
			perBlock = append(perBlock, nil)
			continue
		}
		blockSpans := make([]sglangMMRoutingSpan, 0, min(spanCount, maxDecodePreallocate))
		for j := range spanCount {
			span, err := decodeSGLangMMRoutingSpan(dec, &prevLabel, &labelScratch)
			if err != nil {
				return fmt.Errorf("mm_routing_spans[%d][%d]: %w", i, j, err)
			}
			if span.label != "" {
				blockSpans = append(blockSpans, span)
			}
		}
		perBlock = append(perBlock, blockSpans)
	}
	fields.mmRoutingSpans = perBlock
	return nil
}

func decodeSGLangMMRoutingSpan(dec *msgpack.Decoder, prevLabel *string, scratch *[256]byte) (sglangMMRoutingSpan, error) {
	tupleLen, err := dec.DecodeArrayLen()
	if err != nil {
		return sglangMMRoutingSpan{}, fmt.Errorf("span is not an array: %w", err)
	}
	if tupleLen != 3 {
		return sglangMMRoutingSpan{}, fmt.Errorf("expected 3-element tuple [start, length, label], got %d", tupleLen)
	}
	start, err := decodeInt(dec)
	if err != nil {
		return sglangMMRoutingSpan{}, fmt.Errorf("start: %w", err)
	}
	if start < 0 {
		return sglangMMRoutingSpan{}, fmt.Errorf("start must be non-negative, got %d", start)
	}
	length, err := decodeInt(dec)
	if err != nil {
		return sglangMMRoutingSpan{}, fmt.Errorf("length: %w", err)
	}
	if length <= 0 {
		return sglangMMRoutingSpan{}, fmt.Errorf("length must be positive, got %d", length)
	}
	label, err := decodeSGLangSpanLabel(dec, prevLabel, scratch)
	if err != nil {
		return sglangMMRoutingSpan{}, err
	}
	return sglangMMRoutingSpan{start: start, length: length, label: label}, nil
}

// decodeSGLangSpanLabel reuses prevLabel across adjacent spans carrying the
// same label, avoiding one string allocation per token at page_size=1.
func decodeSGLangSpanLabel(dec *msgpack.Decoder, prevLabel *string, scratch *[256]byte) (string, error) {
	code, err := dec.PeekCode()
	if err != nil {
		return "", fmt.Errorf("label: %w", err)
	}
	if !msgpcode.IsString(code) {
		return "", fmt.Errorf("label is not a string: MessagePack code %#x", code)
	}
	if msgpcode.IsFixedString(code) || code == msgpcode.Str8 {
		length, err := dec.DecodeBytesLen()
		if err != nil {
			return "", fmt.Errorf("label: %w", err)
		}
		buf := scratch[:length]
		if err := dec.ReadFull(buf); err != nil {
			return "", fmt.Errorf("label: %w", err)
		}
		if length == 0 {
			return "", nil
		}
		if len(*prevLabel) == length && string(buf) == *prevLabel {
			return *prevLabel, nil
		}
		label := string(buf)
		*prevLabel = label
		return label, nil
	}
	label, err := dec.DecodeString()
	if err != nil {
		return "", fmt.Errorf("label: %w", err)
	}
	if label != "" {
		*prevLabel = label
	}
	return label, nil
}

func (f *typedEventFields) effectiveSGLangCacheSalt() string {
	if strings.HasPrefix(f.cacheSalt, sglangMMCacheSaltPrefix) {
		// SGLang namespaces the entire multimodal request, including leading
		// text, under sglang-mm-v1:<digest>. Swap to request_cache_salt only
		// when the caller supplied a media-scoped salt. Otherwise keep the
		// opaque engine salt so leading text cannot alias text-only or
		// different-media branches.
		if f.hasRequestCacheSalt && kvblock.IsScopedSGLangMMCacheSalt(f.requestCacheSalt) {
			return f.requestCacheSalt
		}
		return f.cacheSalt
	}
	if f.hasRequestCacheSalt {
		return f.requestCacheSalt
	}
	return f.cacheSalt
}

func (f *typedEventFields) sglangBlockStoredEvent() *kvevents.BlockStoredEvent {
	event := f.blockStoredEvent()
	event.LookaheadToken = f.lookaheadToken
	// EAGLE/MTP bigram events omit mm_routing_spans, so masking labeled tokens
	// on a bigram pod would risk lookahead collisions without label tainting.
	event.MaskMMTokens = event.LookaheadToken == nil

	numBlocks := len(event.BlockHashes)
	if numBlocks == 0 {
		return event
	}

	var spans [][]sglangMMRoutingSpan
	if len(f.mmRoutingSpans) == numBlocks && f.blockSize > 0 {
		spans = normalizeSGLangMMRoutingSpans(f.mmRoutingSpans, f.blockSize)
	}

	// Overwrite tokens inside labeled spans with CanonicalMMToken so event
	// hashing agrees with request-side masking even when a 62-bit sentinel
	// fits within uint32.
	for i, blockSpans := range spans {
		blockStart := i * f.blockSize
		if blockStart >= len(event.Tokens) {
			break
		}
		for _, span := range blockSpans {
			tokStart := blockStart + span.start
			tokEnd := min(tokStart+span.length, len(event.Tokens))
			for p := tokStart; p < tokEnd; p++ {
				event.Tokens[p] = kvblock.CanonicalMMToken
			}
		}
	}

	event.ExtraKeys = f.sglangExtraKeys(numBlocks, spans)
	return event
}

// normalizeSGLangMMRoutingSpans drops out-of-range spans and clamps span
// lengths to the block boundary in place.
func normalizeSGLangMMRoutingSpans(perBlock [][]sglangMMRoutingSpan, blockSize int) [][]sglangMMRoutingSpan {
	for i, blockSpans := range perBlock {
		if len(blockSpans) == 0 {
			continue
		}
		kept := blockSpans[:0]
		for _, span := range blockSpans {
			if span.start >= blockSize {
				continue
			}
			if span.length > blockSize-span.start {
				span.length = blockSize - span.start
			}
			kept = append(kept, span)
		}
		perBlock[i] = kept
	}
	return perBlock
}

func (f *typedEventFields) sglangExtraKeys(numBlocks int, spans [][]sglangMMRoutingSpan) [][]any {
	// Child blocks inherit the salt through the parent's request key.
	salt := ""
	if f.parentHash == 0 {
		salt = f.effectiveSGLangCacheSalt()
	}

	var extraKeys [][]any
	for i, blockSpans := range spans {
		if len(blockSpans) == 0 {
			continue
		}
		entries := make([]any, 0, len(blockSpans))
		for _, span := range blockSpans {
			offset := span.start
			if len(entries) == 0 && span.start == 0 {
				if i == 0 && f.parentHash != 0 {
					offset = -1
				} else if i > 0 && sglangSpanContinues(spans[i-1], f.blockSize, span.label) {
					offset = -1
				}
			}
			entries = append(entries, []any{span.label, offset, span.length})
		}
		if extraKeys == nil {
			extraKeys = make([][]any, numBlocks)
		}
		extraKeys[i] = entries
	}

	if salt != "" {
		if extraKeys == nil {
			extraKeys = make([][]any, numBlocks)
		}
		extraKeys[0] = append(extraKeys[0], kvblock.CacheSaltKey(salt))
	}
	return extraKeys
}

func sglangSpanContinues(prev []sglangMMRoutingSpan, blockSize int, label string) bool {
	if len(prev) == 0 {
		return false
	}
	last := prev[len(prev)-1]
	return last.label == label && last.start+last.length == blockSize
}
