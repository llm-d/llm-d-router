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

	"github.com/llm-d/llm-d-router/pkg/common/clamp"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
)

const (
	// sglangMMCacheSaltPrefix is SGLang's prefix for whole-request multimodal
	// cache namespaces.
	sglangMMCacheSaltPrefix = "sglang-mm-v1:"

	// sglangMMPadShiftValue matches SGLang's MM_PAD_SHIFT_VALUE: SGLang shifts
	// multimodal pad sentinels above this threshold to separate them from model
	// vocabularies.
	sglangMMPadShiftValue uint64 = 1_000_000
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

type sglangDecodedTokens struct {
	tokens        []uint32
	lookahead     *uint32
	widePositions []int
	lookaheadWide bool
}

type sglangMMRoutingSpan struct {
	start  int
	length int
	label  string
}

func decodeSGLangTokensField(dec *msgpack.Decoder, fields *typedEventFields) error {
	decoded, err := decodeSGLangTokenIDs(dec)
	if err != nil {
		return err
	}
	fields.tokens = decoded.tokens
	fields.lookaheadToken = decoded.lookahead
	fields.widePadPositions = decoded.widePositions
	fields.lookaheadWide = decoded.lookaheadWide
	fields.hasTokens = true
	return nil
}

func decodeSGLangTokenIDs(dec *msgpack.Decoder) (sglangDecodedTokens, error) {
	count, err := dec.DecodeArrayLen()
	if err != nil {
		return sglangDecodedTokens{}, fmt.Errorf("token_ids is not an array: %w", err)
	}
	if count < 0 {
		return sglangDecodedTokens{}, fmt.Errorf("token_ids is not an array: <nil>")
	}
	tokens := make([]uint32, 0, min(count, maxDecodePreallocate))
	if count == 0 {
		return sglangDecodedTokens{tokens: tokens}, nil
	}
	code, err := dec.PeekCode()
	if err != nil {
		return sglangDecodedTokens{}, fmt.Errorf("token_ids[0]: %w", err)
	}
	bigrams := msgpcode.IsFixedArray(code) || code == msgpcode.Array16 || code == msgpcode.Array32
	var nextToken uint32
	var nextWide bool
	var widePositions []int
	for i := range count {
		if bigrams {
			pairSize, err := dec.DecodeArrayLen()
			if err != nil {
				return sglangDecodedTokens{}, fmt.Errorf("token_ids[%d]: %w", i, err)
			}
			if pairSize != 2 {
				return sglangDecodedTokens{}, fmt.Errorf("token_ids[%d]: expected pair of length 2, got %d", i, pairSize)
			}
		}
		token, wide, err := decodeSGLangTokenID(dec)
		if err != nil {
			return sglangDecodedTokens{}, fmt.Errorf("token_ids[%d]: %w", i, err)
		}
		if wide {
			widePositions = append(widePositions, i)
		}
		if bigrams {
			if i > 0 && token != nextToken {
				return sglangDecodedTokens{}, fmt.Errorf("token_ids[%d]: bigram does not overlap the preceding pair", i)
			}
			nextToken, nextWide, err = decodeSGLangTokenID(dec)
			if err != nil {
				return sglangDecodedTokens{}, fmt.Errorf("token_ids[%d]: %w", i, err)
			}
		}
		tokens = append(tokens, token)
	}
	if bigrams {
		return sglangDecodedTokens{
			tokens:        tokens,
			lookahead:     &nextToken,
			widePositions: widePositions,
			lookaheadWide: nextWide,
		}, nil
	}
	return sglangDecodedTokens{tokens: tokens, widePositions: widePositions}, nil
}

func decodeSGLangTokenID(dec *msgpack.Decoder) (uint32, bool, error) {
	code, err := dec.PeekCode()
	if err != nil {
		return 0, false, err
	}
	if !isIntegerCode(code) {
		return 0, false, fmt.Errorf("unsupported numeric type: MessagePack code %#x", code)
	}
	if code >= msgpcode.NegFixedNumLow || code == msgpcode.Int8 || code == msgpcode.Int16 || code == msgpcode.Int32 || code == msgpcode.Int64 {
		value, err := dec.DecodeInt64()
		if err != nil {
			return 0, false, err
		}
		return clamp.Uint32(value), value >= int64(sglangMMPadShiftValue), nil
	}
	value, err := dec.DecodeUint64()
	if err != nil {
		return 0, false, err
	}
	return clamp.Uint32(clamp.Int64(value)), value >= sglangMMPadShiftValue, nil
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
			span, err := decodeSGLangMMRoutingSpan(dec)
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

func decodeSGLangMMRoutingSpan(dec *msgpack.Decoder) (sglangMMRoutingSpan, error) {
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
	code, err := dec.PeekCode()
	if err != nil {
		return sglangMMRoutingSpan{}, fmt.Errorf("label: %w", err)
	}
	if !msgpcode.IsString(code) {
		return sglangMMRoutingSpan{}, fmt.Errorf("label is not a string: MessagePack code %#x", code)
	}
	label, err := dec.DecodeString()
	if err != nil {
		return sglangMMRoutingSpan{}, fmt.Errorf("label: %w", err)
	}
	return sglangMMRoutingSpan{start: start, length: length, label: label}, nil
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
	event.MaskMMTokens = true

	numBlocks := len(event.BlockHashes)
	if numBlocks == 0 {
		return event
	}

	var spans [][]sglangMMRoutingSpan
	if len(f.mmRoutingSpans) == numBlocks && f.blockSize > 0 {
		spans = f.mmRoutingSpans
	}

	isMultimodal := strings.HasPrefix(f.cacheSalt, sglangMMCacheSaltPrefix) || len(f.mmRoutingSpans) > 0
	if isMultimodal && (len(f.widePadPositions) > 0 || f.lookaheadWide) {
		cutBlock := sglangUnmappedWideCut(numBlocks, f.blockSize, spans, f.widePadPositions, event.LookaheadToken != nil, f.lookaheadWide)
		if cutBlock == 0 {
			event.BlockHashes = nil
			event.Tokens = nil
			event.LookaheadToken = nil
			event.ExtraKeys = nil
			return event
		}
		if cutBlock < numBlocks {
			cutTokens := min(cutBlock*f.blockSize, len(event.Tokens))
			if event.LookaheadToken != nil && cutTokens < len(event.Tokens) {
				next := event.Tokens[cutTokens]
				event.LookaheadToken = &next
			}
			event.BlockHashes = event.BlockHashes[:cutBlock]
			event.Tokens = event.Tokens[:cutTokens]
			numBlocks = cutBlock
			if spans != nil {
				spans = spans[:cutBlock]
			}
		}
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
			if span.start >= f.blockSize {
				continue
			}
			spanLen := min(span.length, f.blockSize-span.start)
			tokStart := blockStart + span.start
			tokEnd := min(tokStart+spanLen, len(event.Tokens))
			for p := tokStart; p < tokEnd; p++ {
				event.Tokens[p] = kvblock.CanonicalMMToken
			}
		}
	}

	event.ExtraKeys = f.sglangExtraKeys(numBlocks, spans)
	return event
}

func sglangUnmappedWideCut(
	numBlocks, blockSize int,
	spans [][]sglangMMRoutingSpan,
	widePositions []int,
	isBigram, lookaheadWide bool,
) int {
	if blockSize <= 0 {
		return 0
	}
	cutBlock := numBlocks
	for _, pos := range widePositions {
		blockIdx := pos / blockSize
		if blockIdx >= numBlocks {
			break
		}
		rel := pos % blockSize
		if spans != nil && sglangSpanCovers(spans[blockIdx], rel) {
			continue
		}
		cutBlock = blockIdx
		if isBigram && rel == 0 && cutBlock > 0 {
			// On bigram events, position pos is also the lookahead token of the
			// preceding block.
			cutBlock--
		}
		break
	}
	if isBigram && lookaheadWide && cutBlock == numBlocks {
		cutBlock = numBlocks - 1
	}
	return cutBlock
}

func sglangSpanCovers(blockSpans []sglangMMRoutingSpan, rel int) bool {
	for _, span := range blockSpans {
		if span.start <= rel && rel-span.start < span.length {
			return true
		}
	}
	return false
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
		var entries []any
		for _, span := range blockSpans {
			if f.blockSize > 0 && span.start >= f.blockSize {
				continue
			}
			offset := span.start
			if len(entries) == 0 && span.start == 0 {
				if i == 0 && f.parentHash != 0 {
					offset = -1
				} else if i > 0 && sglangSpanContinues(spans[i-1], f.blockSize, span.label) {
					offset = -1
				}
			}
			length := span.length
			if f.blockSize > 0 && span.length > f.blockSize-span.start {
				length = f.blockSize - span.start
			}
			entries = append(entries, []any{span.label, offset, length})
		}
		if len(entries) > 0 {
			if extraKeys == nil {
				extraKeys = make([][]any, numBlocks)
			}
			extraKeys[i] = entries
		}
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
	if len(prev) == 0 || blockSize <= 0 {
		return false
	}
	last := prev[len(prev)-1]
	return last.label == label && last.start < blockSize && last.length >= blockSize-last.start
}
