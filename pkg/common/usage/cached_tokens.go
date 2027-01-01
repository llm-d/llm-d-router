/*
Copyright 2025 The llm-d Authors.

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

// Package usage reads and rewrites the token usage block of an OpenAI-compatible
// or Messages API inference response.
package usage

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"

	"github.com/felixge/httpsnoop"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

type cachedTokensUsageRewriter struct {
	header http.Header
	opts   Options
	// passthrough is set when no option can change a byte: the writer then
	// forwards every write as it arrives, keeps Content-Length, and only reads
	// the body on the side to report usage to the observer.
	passthrough bool
	// observeOverflow is set once a passthrough JSON body exceeds
	// maxObserveBytes; the copy is dropped and nothing is observed.
	observeOverflow bool
	wroteHeader     bool
	streaming       bool
	tailObserved    bool
	streamBuffer    []byte
	jsonBuffer      []byte
}

// maxObserveBytes caps the copy of a passthrough JSON body kept for the
// observer. A body past the cap is forwarded unchanged and not observed; the
// usage block of an inference response sits at the end, so a partial copy
// cannot be read. A variable so tests can lower it.
var maxObserveBytes = 32 << 20

// Options selects what the response writer does with the usage blocks it sees.
type Options struct {
	// CachedTokens, when set, is written into every usage block as its
	// cached-token count (see NewCachedTokensResponseWriter). In a Messages
	// block, input_tokens changes with it (see setMessagesCacheCounts).
	CachedTokens *int
	// CreatedCacheTokens, when set, is written into every usage block as its
	// cache-write count: the tokens a prefill worker wrote to the KV/prefix
	// cache (see CreatedCacheTokens for where vLLM reports them). A decode
	// worker never runs the prefill, so the coordinator or sidecar sets this
	// option with the prefiller's measurement so the client sees the writes;
	// left unset when the prefiller measured none.
	CreatedCacheTokens *int
	// OnUsage is called with each usage block the response carries, decoded,
	// before any rewrite. Streamed responses can carry more than one.
	OnUsage func(block map[string]any)
	// DropUsageOnlyFrame drops a streamed chat, completions or vLLM generate
	// chunk that carries usage and no choices, for a stream whose include_usage
	// the coordinator added itself so the client never asked for that frame.
	DropUsageOnlyFrame bool
	// SSEObserver, when set on a streaming response writer, receives observed
	// data-event counts, mid-stream SSE error statuses, and decoded usage blocks
	// (prior to any cached-token rewrite) so an in-process EPP session can reuse
	// this scan instead of rescanning the SSE body.
	SSEObserver *SSEResponseObserver
}

// usageKey is the JSON key that must be present before a frame can carry usage.
// Streamed responses send one frame per token and only the final frame has usage,
// so scanning for this is much cheaper than unmarshalling every frame to find out.
// The openai and anthropic stream parsers scan for the same word without the
// quotes; a JSON serializer always writes the key quoted, so keeping them here
// skips more content frames.
var usageKey = []byte(`"` + reqcommon.FieldUsage + `"`)

// NewCachedTokensResponseWriter wraps w so that every usage block it carries
// reports cachedTokens as its cached-token count, in the field the block's own
// schema documents (see CachedTokens). streaming selects SSE line-by-line
// rewriting over whole-document rewriting; it comes from the request, since the
// upstream content type is not yet known.
//
// The returned function must be called once the response is complete: both
// modes buffer an incomplete tail, which it flushes.
func NewCachedTokensResponseWriter(
	w http.ResponseWriter, cachedTokens int, streaming bool,
) (http.ResponseWriter, func() error) {
	return NewResponseWriter(w, Options{CachedTokens: &cachedTokens}, streaming)
}

// NewResponseWriter wraps w according to opts. See NewCachedTokensResponseWriter
// for the streaming flag and the returned flush function.
func NewResponseWriter(
	w http.ResponseWriter, opts Options, streaming bool,
) (http.ResponseWriter, func() error) {
	rewriter := &cachedTokensUsageRewriter{
		header:      w.Header(),
		opts:        opts,
		passthrough: opts.CachedTokens == nil && opts.CreatedCacheTokens == nil && !opts.DropUsageOnlyFrame,
		streaming:   streaming,
	}
	if streaming && opts.SSEObserver != nil {
		opts.SSEObserver.SetFlush(rewriter.observeStreamTail)
	}
	// httpsnoop preserves optional ResponseWriter interfaces such as
	// http.Flusher, http.Hijacker, http.Pusher, and io.ReaderFrom.
	writer := httpsnoop.Wrap(w, httpsnoop.Hooks{
		WriteHeader: func(next httpsnoop.WriteHeaderFunc) httpsnoop.WriteHeaderFunc {
			return func(statusCode int) {
				rewriter.writeHeader(next, statusCode)
			}
		},
		Write: func(next httpsnoop.WriteFunc) httpsnoop.WriteFunc {
			return func(body []byte) (int, error) {
				return rewriter.write(next, body)
			}
		},
		ReadFrom: func(_ httpsnoop.ReadFromFunc) httpsnoop.ReadFromFunc {
			return func(src io.Reader) (int64, error) {
				// ReadFrom would otherwise bypass Write and skip usage rewriting.
				return rewriter.readFrom(w.Write, src)
			}
		},
	})
	return writer, func() error {
		if rewriter.streaming {
			return rewriter.flushSSEBuffer(w.Write)
		}
		return rewriter.flushJSONBuffer(w.Write)
	}
}

func (r *cachedTokensUsageRewriter) writeHeader(next httpsnoop.WriteHeaderFunc, statusCode int) {
	// Rewriting may change the body size, so any upstream Content-Length is
	// stale. A passthrough writer forwards the body as it arrived.
	if !r.passthrough {
		r.header.Del("Content-Length")
	}
	r.wroteHeader = true
	next(statusCode)
}

func (r *cachedTokensUsageRewriter) write(next httpsnoop.WriteFunc, body []byte) (int, error) {
	if r.passthrough {
		return r.writePassthrough(next, body)
	}
	if !r.streaming {
		// ReverseProxy may split one JSON document across many Write calls; it is
		// parsed once, by flushJSONBuffer.
		r.jsonBuffer = append(r.jsonBuffer, body...)
		return len(body), nil
	}
	updated := r.rewriteSSEChunk(body)
	if !r.wroteHeader {
		r.header.Del("Content-Length")
	}
	n, err := next(updated)
	if err != nil {
		return n, err
	}
	return len(body), nil
}

func (r *cachedTokensUsageRewriter) readFrom(next httpsnoop.WriteFunc, src io.Reader) (int64, error) {
	if r.passthrough {
		// Forward as it arrives, observing on the side; the tail (an unterminated
		// SSE line, or the whole JSON document) is read by the flush.
		return io.Copy(cachedTokensStreamWriter{write: r.write, forward: next}, src)
	}
	if r.streaming {
		// SSE can be long-lived, so keep it streaming and rewrite complete lines.
		n, err := io.Copy(cachedTokensStreamWriter{
			write:   r.write,
			forward: next,
		}, src)
		if err != nil {
			return n, err
		}
		if err := r.flushSSEBuffer(next); err != nil {
			return n, err
		}
		return n, nil
	}

	// Non-streaming JSON must be complete before we can safely rewrite usage.
	body, err := io.ReadAll(src)
	if err != nil {
		return 0, err
	}
	r.jsonBuffer = append(r.jsonBuffer, body...)
	if err := r.flushJSONBuffer(next); err != nil {
		return 0, err
	}
	return int64(len(body)), nil
}

type cachedTokensStreamWriter struct {
	write   func(httpsnoop.WriteFunc, []byte) (int, error)
	forward httpsnoop.WriteFunc
}

func (w cachedTokensStreamWriter) Write(body []byte) (int, error) {
	return w.write(w.forward, body)
}

// writePassthrough forwards body unchanged and feeds a copy to the observer:
// complete SSE lines as they arrive, or the JSON document at the flush.
func (r *cachedTokensUsageRewriter) writePassthrough(next httpsnoop.WriteFunc, body []byte) (int, error) {
	if r.streaming {
		r.observeSSEChunk(body)
	} else if !r.observeOverflow {
		if len(r.jsonBuffer)+len(body) > maxObserveBytes {
			r.observeOverflow = true
			r.jsonBuffer = nil
		} else {
			r.jsonBuffer = append(r.jsonBuffer, body...)
		}
	}
	return next(body)
}

// observeSSEChunk runs the observer over the complete SSE lines in body,
// holding an unterminated tail for the next write. Nothing is rewritten.
func (r *cachedTokensUsageRewriter) observeSSEChunk(body []byte) {
	if len(body) == 0 {
		return
	}
	if len(r.streamBuffer) == 0 && sseChunkPassThrough(body) {
		if r.opts.SSEObserver != nil {
			r.opts.SSEObserver.ObserveNonUsageChunk(body)
		}
		return
	}
	r.streamBuffer = append(r.streamBuffer, body...)
	for {
		lineEnd := bytes.IndexByte(r.streamBuffer, '\n')
		if lineEnd < 0 {
			if len(r.streamBuffer) == 0 {
				r.streamBuffer = nil
			}
			return
		}
		r.processSSELine(r.streamBuffer[:lineEnd+1])
		r.streamBuffer = r.streamBuffer[lineEnd+1:]
	}
}

func (r *cachedTokensUsageRewriter) rewriteSSEChunk(body []byte) []byte {
	if len(body) == 0 {
		return body
	}
	if len(r.streamBuffer) == 0 && sseChunkPassThrough(body) {
		if r.opts.SSEObserver != nil {
			r.opts.SSEObserver.ObserveNonUsageChunk(body)
		}
		return body
	}
	r.streamBuffer = append(r.streamBuffer, body...)
	updated := make([]byte, 0, len(r.streamBuffer))
	for {
		lineEnd := bytes.IndexByte(r.streamBuffer, '\n')
		if lineEnd < 0 {
			break
		}
		// Upstream may split chunks mid-event; only rewrite complete SSE lines.
		line := r.streamBuffer[:lineEnd+1]
		replacedLine, _, drop := r.processSSELine(line)
		if !drop {
			updated = append(updated, replacedLine...)
		}
		r.streamBuffer = r.streamBuffer[lineEnd+1:]
	}
	if len(r.streamBuffer) == 0 {
		r.streamBuffer = nil
	}
	return updated
}

// sseChunkPassThrough reports whether every newline-terminated line in body
// passes processSSELine unchanged, undropped, and without invoking onUsage.
func sseChunkPassThrough(body []byte) bool {
	if len(body) == 0 || body[len(body)-1] != '\n' {
		return false
	}
	if !bytes.Contains(body, usageKey) {
		return true
	}
	for len(body) > 0 {
		lineEnd := bytes.IndexByte(body, '\n')
		line := bytes.TrimRight(body[:lineEnd], "\r")
		if data, ok := reqcommon.SSEDataPayload(line); ok && bytes.Contains(data, usageKey) {
			return false
		}
		body = body[lineEnd+1:]
	}
	return true
}

// observeStreamTail inspects any buffered unterminated SSE line into
// opts.SSEObserver without mutating or writing it. Called when the upstream
// response body closes before flushSSEBuffer runs, so the observer captures the
// final frame before EPP finalizes response metrics.
func (r *cachedTokensUsageRewriter) observeStreamTail() {
	if r.tailObserved || r.opts.SSEObserver == nil || len(r.streamBuffer) == 0 {
		return
	}
	r.tailObserved = true
	trimmedLine := bytes.TrimRight(r.streamBuffer, "\r\n")
	data, ok := reqcommon.SSEDataPayload(trimmedLine)
	if !ok || reqcommon.SSEIsDone(data) {
		return
	}
	r.decodeAndObserveSSEData(data, true)
}

// decodeAndObserveSSEData decodes the usage block of one data payload other
// than [DONE]. It returns a nil response when the payload carries no usage
// key or is not a JSON object. When observe is set, it records the payload in
// opts.SSEObserver: the event, its error status unless an earlier frame
// carried one, and its usage block with the frame's event type.
func (r *cachedTokensUsageRewriter) decodeAndObserveSSEData(data []byte, observe bool) (response map[string]json.RawMessage, block map[string]any, wrapper string) {
	obs := r.opts.SSEObserver
	if observe {
		obs.RecordDataEvent()
		if !obs.HasStreamError() {
			if status := reqcommon.SSEPayloadErrorStatus(data); status != 0 {
				obs.RecordStreamError(status)
			}
		}
	}
	if !bytes.Contains(data, usageKey) {
		return nil, nil, ""
	}
	if err := json.Unmarshal(data, &response); err != nil || response == nil {
		return nil, nil, ""
	}
	block, wrapper = decodeUsage(response)
	if observe && block != nil {
		var eventType string
		if rawType, ok := response[reqcommon.FieldType]; ok {
			_ = json.Unmarshal(rawType, &eventType)
		}
		obs.RecordUsageBlock(block, wrapper, eventType)
	}
	return response, block, wrapper
}

func (r *cachedTokensUsageRewriter) flushSSEBuffer(next httpsnoop.WriteFunc) error {
	if len(r.streamBuffer) == 0 {
		return nil
	}
	if r.passthrough {
		// Already forwarded; only the observer is left to run on the tail.
		r.processSSELine(r.streamBuffer)
		r.streamBuffer = nil
		return nil
	}
	// EOF without a final newline is malformed SSE, but forward it rather than
	// dropping bytes. If it is a data line, still try to apply the usage rewrite.
	replacedLine, _, drop := r.processSSELine(r.streamBuffer)
	r.streamBuffer = nil
	if drop {
		return nil
	}
	_, err := next(replacedLine)
	return err
}

func (r *cachedTokensUsageRewriter) flushJSONBuffer(next httpsnoop.WriteFunc) error {
	if len(r.jsonBuffer) == 0 {
		return nil
	}
	if r.passthrough {
		// Already forwarded; parse the copy once for the observer.
		if !r.observeOverflow {
			r.process(r.jsonBuffer)
		}
		r.jsonBuffer = nil
		return nil
	}
	updated := r.process(r.jsonBuffer)
	r.jsonBuffer = nil
	if !r.wroteHeader {
		r.header.Del("Content-Length")
	}
	_, err := next(updated)
	return err
}

// CachedTokens reads the cached-token count out of a response's usage block,
// which callers pass as the decoded value of the response's "usage" field. The
// count is in the block's details object (see tokenDetails), or at
// cache_read_input_tokens on the Messages route. It reports false when the
// block is absent or carries no number there. A false result means no
// measurement applies: vLLM without --enable-prompt-tokens-details sends no
// count however many tokens were cached, so a P/D response whose prefill leg
// reported none must relay the decode worker's usage unchanged rather than
// substitute zero.
func CachedTokens(block any) (int, bool) {
	return tokenCount(block, reqcommon.FieldCacheReadInputTokens, reqcommon.FieldCachedTokens)
}

// CreatedCacheTokens reads the cache-write count out of a response's usage
// block: the tokens a prefill worker wrote to the KV/prefix cache, which vLLM
// reports at prompt_tokens_details.created_cache_tokens on the chat,
// completions, and generate routes, at input_tokens_details.cache_write_tokens
// on the Responses routes, and at cache_creation_input_tokens on the Messages
// route. It follows CachedTokens' conventions: a false result means no
// measurement applies, so a P/D response whose prefill leg reported none relays
// the decode worker's usage unchanged rather than substitute zero.
func CreatedCacheTokens(block any) (int, bool) {
	return tokenCount(block, reqcommon.FieldCacheCreationInputTokens, reqcommon.FieldCreatedCacheTokens, reqcommon.FieldCacheWriteTokens)
}

// CacheCounts reads both counts a usage block measured, either nil when the
// block reports no measurement for it (see CachedTokens and
// CreatedCacheTokens for what each state means).
func CacheCounts(block any) (cachedTokens, createdCacheTokens *int) {
	if n, ok := CachedTokens(block); ok {
		cachedTokens = &n
	}
	if n, ok := CreatedCacheTokens(block); ok {
		createdCacheTokens = &n
	}
	return cachedTokens, createdCacheTokens
}

// tokenCount reads a count out of a usage block: at messagesField in a Messages
// block, otherwise in the block's details object, under the first of
// detailsFields that holds a number.
func tokenCount(block any, messagesField string, detailsFields ...string) (int, bool) {
	usage, ok := block.(map[string]any)
	if !ok {
		return 0, false
	}
	if isMessagesUsage(usage) {
		return Count(usage[messagesField])
	}
	details, ok := tokenDetails(usage)
	if !ok {
		return 0, false
	}
	for _, field := range detailsFields {
		if n, ok := Count(details[field]); ok {
			return n, true
		}
	}
	return 0, false
}

// tokenDetails returns the object a usage block carries its cached-token count
// in. Responses and Conversations report input_tokens_details, the chat,
// completions, and generate routes report prompt_tokens_details; a block
// carrying both is read as Responses, which is also how the EPP's openai parser
// resolves it. Only the documented OpenAI-compatible fields are used as the
// source of truth.
// See: https://platform.openai.com/docs/guides/prompt-caching
func tokenDetails(block map[string]any) (map[string]any, bool) {
	for _, field := range []string{reqcommon.FieldInputTokensDetails, reqcommon.FieldPromptTokensDetails} {
		if details, ok := block[field].(map[string]any); ok {
			return details, true
		}
	}
	return nil, false
}

// The replaceCachedTokens* functions are the cached-token rewrite alone, with
// no observer and no frame dropping.
func replaceCachedTokens(body []byte, cachedTokens int) []byte {
	return (&cachedTokensUsageRewriter{opts: Options{CachedTokens: &cachedTokens}}).process(body)
}

func replaceCachedTokensSSELine(line []byte, cachedTokens int) ([]byte, bool) {
	updated, isData, _ := (&cachedTokensUsageRewriter{opts: Options{CachedTokens: &cachedTokens}}).processSSELine(line)
	return updated, isData
}

// process applies the rewriter to a complete body: a JSON document first,
// otherwise SSE lines.
func (r *cachedTokensUsageRewriter) process(body []byte) []byte {
	if len(bytes.TrimSpace(body)) == 0 {
		return body
	}
	if updated, ok := r.processJSON(body); ok {
		return updated
	}
	if updated, ok := r.processSSE(body); ok {
		return updated
	}
	return body
}

// processJSON handles one JSON document. Only the usage block is decoded: the
// rest of the document is passed through as raw JSON, so values outside usage
// keep the key order and number formatting the worker sent. The options apply
// to the block (see Options.Apply). ok is false when body is not a JSON object.
func (r *cachedTokensUsageRewriter) processJSON(body []byte) ([]byte, bool) {
	var response map[string]json.RawMessage
	if err := json.Unmarshal(body, &response); err != nil || response == nil {
		return nil, false
	}
	block, wrapper := decodeUsage(response)
	if !r.opts.Apply(block) {
		return body, true
	}
	return marshalWithUsage(response, wrapper, block, body), true
}

func (r *cachedTokensUsageRewriter) processSSE(body []byte) ([]byte, bool) {
	lines := bytes.SplitAfter(body, []byte("\n"))
	updated := make([]byte, 0, len(body))
	changed := false
	processed := false

	for _, line := range lines {
		if len(line) == 0 {
			continue
		}
		replacedLine, isData, drop := r.processSSELine(line)
		if !isData {
			updated = append(updated, replacedLine...)
			continue
		}
		processed = true
		if drop {
			changed = true
			continue
		}
		if !bytes.Equal(replacedLine, line) {
			changed = true
		}
		updated = append(updated, replacedLine...)
	}

	if !processed {
		return nil, false
	}
	if !changed {
		return body, true
	}
	return updated, true
}

// processSSELine handles one SSE line. isData is true for a data: line, which
// is the only kind that can carry usage. drop is true when the line is a
// usage-only chunk the coordinator asked for itself and the client should not
// see; the returned line is then meaningless.
func (r *cachedTokensUsageRewriter) processSSELine(line []byte) (out []byte, isData bool, drop bool) {
	trimmedLine := bytes.TrimRight(line, "\r\n")
	lineEnding := line[len(trimmedLine):]
	data, ok := reqcommon.SSEDataPayload(trimmedLine)
	if !ok {
		return line, false, false
	}
	if reqcommon.SSEIsDone(data) {
		return line, true, false
	}
	response, block, wrapper := r.decodeAndObserveSSEData(data, r.opts.SSEObserver != nil && !r.tailObserved)
	if response == nil {
		// Only JSON data frames with a usage key can carry usage; other SSE
		// frames pass through.
		return line, true, false
	}
	changed := r.opts.Apply(block)
	if r.opts.DropUsageOnlyFrame && block != nil && wrapper == "" && hasEmptyChoices(response) {
		return nil, true, true
	}
	if !changed {
		return line, true, false
	}
	updated := make([]byte, 0, len(line))
	updated = append(updated, []byte(reqcommon.SSEDataPrefix)...)
	updated = append(updated, marshalWithUsage(response, wrapper, block, data)...)
	updated = append(updated, lineEnding...)
	return updated, true, false
}

// decodeUsage decodes the usage block a response carries. It is the top-level
// "usage" for chat, completions, generate and
// the final Responses and Messages objects; "response.usage" for Responses
// stream events; "message.usage" for the Messages message_start event. wrapper
// names the object that holds a nested block and is empty for a top-level one.
// A null usage, which Responses sends on its early events, counts as absent.
func decodeUsage(response map[string]json.RawMessage) (block map[string]any, wrapper string) {
	if raw, ok := response[reqcommon.FieldUsage]; ok {
		if err := json.Unmarshal(raw, &block); err != nil {
			block = nil
		}
	}
	if block == nil {
		for _, key := range WrapperFields {
			raw, ok := response[key]
			if !ok {
				continue
			}
			var inner map[string]json.RawMessage
			if err := json.Unmarshal(raw, &inner); err != nil {
				continue
			}
			var nested map[string]any
			if err := json.Unmarshal(inner[reqcommon.FieldUsage], &nested); err == nil && nested != nil {
				block, wrapper = nested, key
				break
			}
		}
	}
	return block, wrapper
}

// Apply applies the options to one usage block: it reports the block to
// OnUsage, then writes the cache counts the options carry into it, and reports
// whether the block changed. The response writer calls it on every usage block
// it reads, so a caller that encodes a reply from decoded fields gets the
// writer's result by calling Apply on the reply's block.
func (o Options) Apply(block map[string]any) bool {
	if block == nil {
		return false
	}
	if o.OnUsage != nil {
		o.OnUsage(block)
	}
	if isMessagesUsage(block) {
		return setMessagesCacheCounts(block, o.CachedTokens, o.CreatedCacheTokens)
	}
	changed := false
	if o.CachedTokens != nil {
		changed = SetCachedTokens(block, *o.CachedTokens) || changed
	}
	if o.CreatedCacheTokens != nil {
		changed = SetCreatedCacheTokens(block, *o.CreatedCacheTokens) || changed
	}
	return changed
}

// marshalWithUsage re-encodes response with block as its usage, or as the
// usage of response[wrapper] when wrapper is set, leaving every other value as
// the raw JSON it arrived as. On an encoding error the original bytes are
// returned unchanged.
func marshalWithUsage(response map[string]json.RawMessage, wrapper string, block map[string]any, original []byte) []byte {
	usage, err := json.Marshal(block)
	if err != nil {
		return original
	}
	if wrapper != "" {
		var inner map[string]json.RawMessage
		if err := json.Unmarshal(response[wrapper], &inner); err != nil {
			return original
		}
		inner[reqcommon.FieldUsage] = usage
		if usage, err = json.Marshal(inner); err != nil {
			return original
		}
		response[wrapper] = usage
	} else {
		response[reqcommon.FieldUsage] = usage
	}
	updated, err := json.Marshal(response)
	if err != nil {
		return original
	}
	return updated
}

// hasEmptyChoices reports whether a streamed chat, completions or vLLM generate
// chunk is the trailing usage frame vLLM sends for stream_options.include_usage:
// an empty choices list beside the usage block.
func hasEmptyChoices(response map[string]json.RawMessage) bool {
	raw, ok := response[reqcommon.FieldChoices]
	if !ok {
		return false
	}
	var choices []json.RawMessage
	return json.Unmarshal(raw, &choices) == nil && len(choices) == 0
}

// UsageOnlyFrame reports whether an SSE line is the trailing usage frame of a
// chat, completions or vLLM generate stream: a data line with a top-level usage
// block beside an empty choices list. A trailing line ending is ignored.
func UsageOnlyFrame(line []byte) bool {
	data, ok := reqcommon.SSEDataPayload(bytes.TrimRight(line, "\r\n"))
	if !ok || !bytes.Contains(data, usageKey) {
		return false
	}
	var response map[string]json.RawMessage
	if err := json.Unmarshal(data, &response); err != nil {
		return false
	}
	var block map[string]any
	if err := json.Unmarshal(response[reqcommon.FieldUsage], &block); err != nil || block == nil {
		return false
	}
	return hasEmptyChoices(response)
}

// SetCachedTokens writes cachedTokens into a decoded usage block as its
// cached-token count, in the details object the block's own schema documents
// (see tokenDetails), and reports whether the block changed.
func SetCachedTokens(block map[string]any, cachedTokens int) bool {
	return setTokenCount(block, reqcommon.FieldCachedTokens, reqcommon.FieldCachedTokens, cachedTokens)
}

// SetCreatedCacheTokens writes createdCacheTokens into a decoded usage block
// as its cache-write count, under the field the block's own schema documents:
// cache_write_tokens inside input_tokens_details on the Responses routes,
// created_cache_tokens inside prompt_tokens_details on the chat, completions,
// and generate routes. It reports whether the block changed.
func SetCreatedCacheTokens(block map[string]any, createdCacheTokens int) bool {
	return setTokenCount(block, reqcommon.FieldCacheWriteTokens, reqcommon.FieldCreatedCacheTokens, createdCacheTokens)
}

// setTokenCount writes count into the details object block carries, under the
// field the block's schema documents: inputField inside input_tokens_details
// on the Responses and Conversations routes, promptField inside
// prompt_tokens_details on the chat, completions, and generate routes. Some
// decoder chunks report the prompt token count with the details object
// omitted or null; the object is created then, but only on a block that
// documents one: input_tokens and total_tokens for Responses and
// Conversations, prompt_tokens for the chat routes. A block carrying neither
// details object nor a documented prompt count follows another schema and is
// left alone rather than given a field it does not define. A Messages block is
// one of these; setMessagesCacheCounts writes its counts.
func setTokenCount(block map[string]any, inputField, promptField string, count int) bool {
	if block == nil {
		return false
	}
	if details, ok := block[reqcommon.FieldInputTokensDetails].(map[string]any); ok {
		return setDetail(details, inputField, count)
	}
	if details, ok := block[reqcommon.FieldPromptTokensDetails].(map[string]any); ok {
		return setDetail(details, promptField, count)
	}
	if documentsInputTokensDetails(block) {
		block[reqcommon.FieldInputTokensDetails] = map[string]any{inputField: count}
		return true
	}
	if _, documented := block[reqcommon.FieldPromptTokens]; documented {
		block[reqcommon.FieldPromptTokensDetails] = map[string]any{promptField: count}
		return true
	}
	return false
}

// documentsInputTokensDetails reports whether block's schema carries
// input_tokens_details: Responses and Conversations report it beside
// input_tokens and total_tokens, while the Messages API reports
// cache_read_input_tokens or cache_creation_input_tokens beside input_tokens
// and never total_tokens.
func documentsInputTokensDetails(block map[string]any) bool {
	if _, ok := block[reqcommon.FieldInputTokens]; !ok {
		return false
	}
	if _, ok := block[reqcommon.FieldTotalTokens]; !ok {
		return false
	}
	if _, ok := block[reqcommon.FieldCacheReadInputTokens]; ok {
		return false
	}
	_, hasCacheCreation := block[reqcommon.FieldCacheCreationInputTokens]
	return !hasCacheCreation
}

// isMessagesUsage reports whether block follows the Messages schema, which
// counts the prompt in input_tokens and documents no details object (see
// documentsInputTokensDetails). The cache counts can be absent. A message_delta
// block that reports output_tokens alone has no prompt to split and does not
// match.
func isMessagesUsage(block map[string]any) bool {
	if _, ok := block[reqcommon.FieldInputTokens]; !ok {
		return false
	}
	if _, ok := block[reqcommon.FieldPromptTokens]; ok {
		return false
	}
	if _, ok := tokenDetails(block); ok {
		return false
	}
	return !documentsInputTokensDetails(block)
}

// setMessagesCacheCounts writes the counts that are set into a Messages usage
// block and reports whether the block changed. The Messages API splits the
// prompt into input_tokens, cache_read_input_tokens and
// cache_creation_input_tokens, so input_tokens becomes what the two cache counts
// leave of the prompt the block reports. Both counts are written in one step,
// because one of them may not fit in the prompt beside the decode worker's value
// of the other. A block whose prompt is shorter than the counts is left alone.
func setMessagesCacheCounts(block map[string]any, cachedTokens, createdCacheTokens *int) bool {
	prompt, ok := PromptTokens(block)
	if !ok {
		return false
	}
	read, _ := Count(block[reqcommon.FieldCacheReadInputTokens])
	if cachedTokens != nil {
		read = *cachedTokens
	}
	created, _ := Count(block[reqcommon.FieldCacheCreationInputTokens])
	if createdCacheTokens != nil {
		created = *createdCacheTokens
	}
	uncached := prompt - read - created
	if uncached < 0 {
		return false
	}
	changed := setDetail(block, reqcommon.FieldInputTokens, uncached)
	if cachedTokens != nil {
		changed = setDetail(block, reqcommon.FieldCacheReadInputTokens, read) || changed
	}
	if createdCacheTokens != nil {
		changed = setDetail(block, reqcommon.FieldCacheCreationInputTokens, created) || changed
	}
	return changed
}

// setDetail writes count into details under field and reports whether it
// changed.
func setDetail(details map[string]any, field string, count int) bool {
	if current, ok := Count(details[field]); !ok || current != count {
		details[field] = count
		return true
	}
	return false
}
