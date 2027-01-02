// Copyright 2025 The llm-d Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package kvevents

import (
	"go.opentelemetry.io/otel/trace"

	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
)

// Engine types select the inference engine adapter that decodes a batch.
// Config.EngineType carries one, and engineadapter registers its adapters
// under them. The set is closed, which is what bounds the engine_type metric
// label.
const (
	// EngineTypeVLLM selects the vLLM adapter, and is the default.
	EngineTypeVLLM = "vllm"
	// EngineTypeSGLang selects the SGLang adapter.
	EngineTypeSGLang = "sglang"
)

// KVCacheSpecKind identifies vLLM KV cache group semantics.
type KVCacheSpecKind string

// EventType represents the type of KV-cache event.
type EventType string

const (
	// EventTypeBlockStored indicates blocks were added to cache.
	EventTypeBlockStored EventType = "BlockStored"
	// EventTypeBlockRemoved indicates blocks were evicted from cache.
	EventTypeBlockRemoved EventType = "BlockRemoved"
	// EventTypeAllBlocksCleared indicates entire cache was cleared.
	EventTypeAllBlocksCleared EventType = "AllBlocksCleared"
)

const (
	KVCacheSpecKindFullAttention    KVCacheSpecKind = "full_attention"
	KVCacheSpecKindMlaAttention     KVCacheSpecKind = "mla_attention"
	KVCacheSpecKindSlidingWindow    KVCacheSpecKind = "sliding_window"
	KVCacheSpecKindSlidingWindowMla KVCacheSpecKind = "sliding_window_mla"
	KVCacheSpecKindMamba            KVCacheSpecKind = "mamba"
	KVCacheSpecKindChunkedLocal     KVCacheSpecKind = "chunked_local_attention"
	KVCacheSpecKindSinkFull         KVCacheSpecKind = "sink_full_attention"
	KVCacheSpecKindEncoder          KVCacheSpecKind = "encoder_only_attention"
	KVCacheSpecKindCross            KVCacheSpecKind = "cross_attention"
	KVCacheSpecKindUnknown          KVCacheSpecKind = "unknown"
)

// MayOmitBlockHashes reports whether vLLM can store a group of this kind with
// fewer block hashes than its token_ids cover.
func (k KVCacheSpecKind) MayOmitBlockHashes() bool {
	switch k {
	case KVCacheSpecKindSlidingWindow, KVCacheSpecKindSlidingWindowMla,
		KVCacheSpecKindMamba, KVCacheSpecKindChunkedLocal:
		return true
	}
	return false
}

// GenericEvent represents a KV-cache event containing already-parsed data.
type GenericEvent interface {
	// Type returns the event type.
	Type() EventType
}

// EventBatch represents a batch of generic events from an inference engine.
type EventBatch struct {
	Timestamp        float64
	Events           []GenericEvent
	DataParallelRank *int
	// SkippedTags holds the tag of each event the adapter dropped because it
	// does not know the tag.
	SkippedTags []string
}

// RawMessage holds the raw transport-level data from a received pub/sub message.
// The worker decodes raw frames with the EngineAdapter.
type RawMessage struct {
	// grpc carries a validated stream batch and its queue acknowledgment.
	grpc *grpcTask
	// Topic is the original transport topic string.
	Topic string
	// Sequence is the message sequence number from the transport.
	Sequence uint64
	// Payload is the raw encoded event batch bytes, not yet decoded.
	Payload []byte
	// SourceEndpoint is the serving endpoint associated with the subscriber.
	SourceEndpoint string
	// PodIdentifier is the subscriber key passed to EnsureSubscriber and CleanupSubscriber.
	PodIdentifier string
	// subscriberMetrics guards decode-error writes after the receiver exits.
	subscriberMetrics *metrics.SubscriberMetrics
	// reset clears the message's pod before later messages on the same queue.
	reset              bool
	resetOnDecodeError bool
	// resetGeometry discards cache formats and groups learned from a replaced publisher.
	resetGeometry bool
	// retire marks a final reset: the source endpoint has no subscribers left.
	retire bool
	// resync limits a reset or batch to the consumers that requested a resync.
	resync bool
	// replayed marks batches delivered from a snapshot rebuild.
	replayed bool
	// SpanContext links processing back to the span that received the message,
	// bridging the worker-queue boundary. Only the span identity crosses, never
	// the subscriber's context: a subscriber reconnect cancels that context, and
	// a queued task must not inherit the cancellation.
	//
	// A pointer keeps the 64-byte span context off messages the default
	// configuration never traces. Nil when Config.Tracing is unset.
	SpanContext *trace.SpanContext
}

// EngineAdapter defines the interface for engine-specific message parsers.
// Each inference engine has its own adapter implementation that handles
// parsing raw transport messages into domain events.
type EngineAdapter interface {
	// ParseMessage parses a raw transport message into domain data.
	// It extracts pod identity and model name from the topic,
	// and decodes the payload into an EventBatch.
	ParseMessage(msg *RawMessage) (podID, modelName string, batch EventBatch, err error)

	// ShardingKey extracts the key used to shard messages across worker queues.
	// Messages with the same sharding key are guaranteed to be processed in order.
	ShardingKey(msg *RawMessage) string
}

// BlockStoredEvent represents blocks being added to the cache.
type BlockStoredEvent struct {
	// SessionID identifies the request context that reported these blocks, which may be shared.
	SessionID   *string
	Locality    string
	Ownership   string
	BlockHashes []uint64
	Tokens      []uint32
	// LookaheadToken completes the last bigram. Tokens contains only cached positions.
	LookaheadToken *uint32
	ParentHash     uint64
	BlockSize      int
	DeviceTier     string
	LoraID         *int
	LoraName       *string
	ExtraKeys      [][]any
	// GroupIdx identifies the vLLM KV cache group that emitted this event.
	GroupIdx *int
	// KVCacheSpecKind carries vLLM's semantic cache type for the group.
	KVCacheSpecKind KVCacheSpecKind
	// KVCacheSpecSlidingWindowSize carries the SWA window size when applicable.
	KVCacheSpecSlidingWindowSize *int
	// MaskMMTokens reports that this engine replaces multimodal placeholder
	// tokens with content-derived pad sentinels in KV events, so request hashing
	// must mask labeled multimodal spans to kvblock.CanonicalMMToken.
	MaskMMTokens bool
	// LookaheadHashed reports that the engine hashed each block over its tokens
	// and the token after it (vLLM lookahead hashing with EAGLE or MTP), with
	// LookaheadToken the token after the last block. The blocks are the same
	// windows as SGLang bigram pages, but the engine can serve one more prompt
	// position from them: it caps a hit at the prompt length less one before,
	// not after, taking the lookahead.
	LookaheadHashed bool
	// UnsupportedLookahead reports that the engine hashed the blocks over
	// lookahead tokens the router cannot model, such as more than one token per
	// block. The store is skipped: plain keys would give blocks with the same
	// tokens and different next tokens one key.
	UnsupportedLookahead bool
}

// Type returns the event type.
func (e *BlockStoredEvent) Type() EventType {
	return EventTypeBlockStored
}

// BlockRemovedEvent represents blocks being evicted from the cache.
type BlockRemovedEvent struct {
	Locality    string
	Ownership   string
	BlockHashes []uint64
	DeviceTier  string
	// GroupIdx identifies the vLLM KV cache group that removed this block.
	GroupIdx *int
}

// Type returns the event type.
func (e *BlockRemovedEvent) Type() EventType {
	return EventTypeBlockRemoved
}

// AllBlocksClearedEvent represents all blocks being cleared from a pod's cache.
type AllBlocksClearedEvent struct {
	// DeviceTier limits the clear to one tier. Empty clears every tier.
	DeviceTier string
}

// Type returns the event type.
func (e *AllBlocksClearedEvent) Type() EventType {
	return EventTypeAllBlocksCleared
}
