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

package usage

import (
	"bytes"
	"context"
	"encoding/json"
	"strings"
	"sync"
	"sync/atomic"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

// SSEResponseSnapshot is a point-in-time view of an SSEResponseObserver.
type SSEResponseSnapshot struct {
	Usage             Tokens
	HasUsage          bool
	StreamedEvents    int
	StreamErrorStatus int
	FinishReason      string
	HasToolCalls      bool
}

// SSEResponseObserver shares SSE response-stream observations between an
// in-process caller that already parses SSE (such as Coordinator's
// prompt_token_parity response writer or force-stream scanner) and
// engine.Session, so the stream is scanned once instead of twice.
type SSEResponseObserver struct {
	mu                sync.Mutex
	usage             Tokens
	hasUsage          bool
	messagesInput     MessagesInput
	streamedEvents    int
	streamErrorStatus int
	finishReason      string
	hasToolCalls      bool
	flush             func()

	hasError atomic.Bool
	aborted  atomic.Bool
}

type sseResponseObserverKey struct{}

// NewSSEResponseObserver returns a fresh SSEResponseObserver for one outbound
// streaming worker call.
func NewSSEResponseObserver() *SSEResponseObserver {
	return &SSEResponseObserver{}
}

// WithSSEResponseObserver attaches obs to ctx for an in-process streaming call
// whose caller already scans the SSE response. A nil observer returns ctx
// unchanged.
//
// When the in-process EPP uses obs, it records the end of the response when the
// caller closes the response body, not when the body reaches io.EOF. Before it
// closes the body, the caller must have recorded everything it read from the
// body into obs, or called MarkAborted if it stopped scanning early. The caller
// must always close the body.
func WithSSEResponseObserver(ctx context.Context, obs *SSEResponseObserver) context.Context {
	if obs == nil {
		return ctx
	}
	return context.WithValue(ctx, sseResponseObserverKey{}, obs)
}

// SSEResponseObserverFromContext returns the SSEResponseObserver attached by
// WithSSEResponseObserver, or nil if none is present.
func SSEResponseObserverFromContext(ctx context.Context) *SSEResponseObserver {
	if ctx == nil {
		return nil
	}
	obs, _ := ctx.Value(sseResponseObserverKey{}).(*SSEResponseObserver)
	return obs
}

// SetFlush registers a callback that observes any buffered unterminated SSE
// tail before the consumer snapshots the observer at end-of-stream.
func (o *SSEResponseObserver) SetFlush(fn func()) {
	if o == nil {
		return
	}
	o.mu.Lock()
	o.flush = fn
	o.mu.Unlock()
}

// Flush runs the registered tail-observation callback, if any.
func (o *SSEResponseObserver) Flush() {
	if o == nil {
		return
	}
	o.mu.Lock()
	fn := o.flush
	o.mu.Unlock()
	if fn != nil {
		fn()
	}
}

// MarkAborted records that the caller stopped scanning before the end of the
// stream, so the bytes it read past that point are not recorded in o.
func (o *SSEResponseObserver) MarkAborted() {
	if o == nil {
		return
	}
	o.aborted.Store(true)
}

// Aborted reports whether MarkAborted was called.
func (o *SSEResponseObserver) Aborted() bool {
	return o != nil && o.aborted.Load()
}

// HasStreamError reports whether a mid-stream SSE error status has already been
// observed.
func (o *SSEResponseObserver) HasStreamError() bool {
	return o != nil && o.hasError.Load()
}

// RecordDataEvent increments the count of observed SSE data events (excluding
// the [DONE] terminator).
func (o *SSEResponseObserver) RecordDataEvent() {
	if o == nil {
		return
	}
	o.mu.Lock()
	o.streamedEvents++
	o.mu.Unlock()
}

// RecordStreamError records the HTTP status code of the first mid-stream SSE
// error event observed in the stream.
func (o *SSEResponseObserver) RecordStreamError(status int) {
	if o == nil || status == 0 {
		return
	}
	o.mu.Lock()
	if o.streamErrorStatus == 0 {
		o.streamErrorStatus = status
		o.hasError.Store(true)
	}
	o.mu.Unlock()
}

// ObserveNonUsageChunk counts non-[DONE] SSE data events, checks for a
// mid-stream error frame, and extracts finish-reason and tool-call signals in
// a chunk of newline-terminated SSE lines that carry no usage block.
func (o *SSEResponseObserver) ObserveNonUsageChunk(chunk []byte) {
	if o == nil || len(chunk) == 0 {
		return
	}
	events := reqcommon.CountSSEDataEvents(chunk)
	var errStatus int
	if !o.hasError.Load() {
		errStatus = reqcommon.SSEChunkErrorStatus(chunk)
	}
	var finishReason string
	var hasToolCalls bool
	if hasResponseSignalMarker(chunk) {
		for line := range bytes.SplitSeq(chunk, []byte("\n")) {
			payload, ok := reqcommon.SSEDataPayload(bytes.TrimSuffix(line, []byte("\r")))
			if !ok || reqcommon.SSEIsDone(payload) || !hasResponseSignalMarker(payload) {
				continue
			}
			fr, tc := extractSSESignals(payload)
			if fr != "" {
				finishReason = fr
			}
			if tc {
				hasToolCalls = true
			}
		}
	}
	if events == 0 && errStatus == 0 && finishReason == "" && !hasToolCalls {
		return
	}
	o.mu.Lock()
	o.streamedEvents += events
	if o.streamErrorStatus == 0 && errStatus != 0 {
		o.streamErrorStatus = errStatus
		o.hasError.Store(true)
	}
	if finishReason != "" {
		o.finishReason = finishReason
	}
	if hasToolCalls {
		o.hasToolCalls = true
	}
	o.mu.Unlock()
}

// ObserveDataPayloadSignals extracts finish-reason and tool-call signals from
// a single non-[DONE] SSE data payload. Payloads with no signal markers return
// without allocating.
func (o *SSEResponseObserver) ObserveDataPayloadSignals(payload []byte) {
	if o == nil || len(payload) == 0 || !hasResponseSignalMarker(payload) {
		return
	}
	finishReason, hasToolCalls := extractSSESignals(payload)
	if finishReason == "" && !hasToolCalls {
		return
	}
	o.mu.Lock()
	if finishReason != "" {
		o.finishReason = finishReason
	}
	if hasToolCalls {
		o.hasToolCalls = true
	}
	o.mu.Unlock()
}

// ObserveRawSSEFrameSignals extracts finish-reason and tool-call signals from
// a single SSE data frame whose top-level JSON keys were already decoded.
func (o *SSEResponseObserver) ObserveRawSSEFrameSignals(frame map[string]json.RawMessage, eventType string) {
	if o == nil || len(frame) == 0 {
		return
	}
	finishReason, hasToolCalls := extractRawSSESignals(
		eventType,
		frame[reqcommon.FieldChoices],
		frame[fieldItem],
		frame[reqcommon.FieldResponse],
		frame[reqcommon.FieldDelta],
		frame[reqcommon.FieldContentBlock],
	)
	if finishReason == "" && !hasToolCalls {
		return
	}
	o.mu.Lock()
	if finishReason != "" {
		o.finishReason = finishReason
	}
	if hasToolCalls {
		o.hasToolCalls = true
	}
	o.mu.Unlock()
}

// RecordUsageBlock merges a decoded usage object observed on one SSE frame into
// the accumulated usage. wrapper names the enclosing object ("response" for
// Responses API events, "message" for Messages API message_start, or "" for
// top-level usage); eventType is the frame's top-level "type" field, if any.
func (o *SSEResponseObserver) RecordUsageBlock(block map[string]any, wrapper, eventType string) {
	if o == nil || block == nil {
		return
	}
	if wrapper == reqcommon.FieldResponse && !reqcommon.IsResponsesTerminalEvent(eventType) {
		return
	}
	if wrapper == "" && strings.HasPrefix(eventType, reqcommon.SpeechAudioEventPrefix) && eventType != reqcommon.SpeechAudioEventDone {
		return
	}

	o.mu.Lock()
	defer o.mu.Unlock()

	if wrapper == reqcommon.FieldMessage || eventType == reqcommon.MessageEventStart || eventType == reqcommon.MessageEventDelta {
		// Only message_start's message.usage and message_delta's top-level
		// usage count.
		if (wrapper == reqcommon.FieldMessage && eventType == reqcommon.MessageEventStart) ||
			(wrapper == "" && eventType == reqcommon.MessageEventDelta) {
			o.recordMessagesUsageLocked(block, eventType)
		}
		return
	}
	MergeTokens(&o.usage, OpenAITokens(block))
	o.hasUsage = true
}

// Snapshot returns a consistent copy of the observations recorded so far.
func (o *SSEResponseObserver) Snapshot() SSEResponseSnapshot {
	if o == nil {
		return SSEResponseSnapshot{}
	}
	o.mu.Lock()
	defer o.mu.Unlock()
	return SSEResponseSnapshot{
		Usage:             o.usage,
		HasUsage:          o.hasUsage,
		StreamedEvents:    o.streamedEvents,
		StreamErrorStatus: o.streamErrorStatus,
		FinishReason:      o.finishReason,
		HasToolCalls:      o.hasToolCalls,
	}
}

// recordMessagesUsageLocked folds a Messages API usage block the way the
// Messages API parser and engine.Session fold a stream chunk: the block's
// counts merge into the usage, and its input counts merge into the input
// counts seen so far, whose sum is the prompt.
func (o *SSEResponseObserver) recordMessagesUsageLocked(block map[string]any, eventType string) {
	var in MessagesInput
	hasCacheRead := in.Add(block)
	src := Tokens{
		PromptTokens:    in.PromptTokens(),
		CachedTokens:    in.CacheRead,
		HasCachedTokens: hasCacheRead,
	}
	if eventType == reqcommon.MessageEventDelta {
		src.CompletionTokens, _ = Count(block[reqcommon.FieldOutputTokens])
	}
	src.TotalTokens = src.PromptTokens + src.CompletionTokens
	MergeTokens(&o.usage, src)
	o.messagesInput.Merge(in)
	if prompt := o.messagesInput.PromptTokens(); prompt > 0 {
		o.usage.PromptTokens = prompt
	}
	o.usage.TotalTokens = o.usage.PromptTokens + o.usage.CompletionTokens
	o.hasUsage = true
}
