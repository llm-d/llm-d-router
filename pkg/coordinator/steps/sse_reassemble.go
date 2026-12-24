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

package steps

import (
	"encoding/json"
	"sort"
	"strings"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

// sseShape is the response layout a streamed completion folds back into. Chat
// completions carry generated text in a per-chunk delta.content and the
// reassembled reply in a message object; the legacy Completions API carries it
// in choices[].text. vLLM's generate API is token-level: its chunks and reply
// carry choices[].token_ids rather than text, under a request_id envelope with
// no object/id/model fields. The Responses API streams typed events keyed by a
// data-line type field (response.output_text.delta, response.completed) rather
// than choices[]; its reply is a response object with an output array. The
// Anthropic Messages API also streams typed events (message_start,
// content_block_delta, message_delta, message_stop); its reply is a message
// object with a content array.
type sseShape int

const (
	sseShapeChat sseShape = iota
	sseShapeText
	sseShapeGenerate
	sseShapeResponses
	sseShapeMessages
)

// Streaming and non-streaming object values. A chat stream tags each chunk
// chat.completion.chunk; the reassembled reply is a chat.completion. The text
// shape uses text_completion in both, so a stream that omits object still gets
// the right value.
const (
	objectChatCompletion = "chat.completion"
	objectTextCompletion = "text_completion"
)

// Responses API streaming event types (the data-line "type" value) and the
// field names a Responses reply carries that have no shared constant.
// response.output_text.delta streams the generated text; the terminal events
// (response.completed, response.incomplete, response.failed) each carry the
// final response object with its own status, usage, and (on failure) error.
const (
	responseEventOutputTextDelta = "response.output_text.delta"
	responseEventCompleted       = "response.completed"
	responseEventIncomplete      = "response.incomplete"
	responseEventFailed          = "response.failed"
	fieldResponse                = "response"
	fieldDelta                   = "delta"
)

// Anthropic Messages API streaming event types (the data-line "type" value), the
// content-block delta types, and the Messages reply field names that have no shared
// constant. message_start carries the envelope (id, model, role, initial usage)
// nested under "message"; content_block_delta carries a text_delta's text;
// message_delta carries the terminal stop_reason and the authoritative usage;
// message_stop ends the stream (there is no [DONE] marker). A non-text content
// block (tool_use, thinking) makes the reply lossy, so force-streaming falls back.
const (
	messageEventContentStart = "content_block_start"
	messageEventContentDelta = "content_block_delta"
	messageEventStop         = "message_stop"

	deltaTypeText = "text_delta"

	objectMessage     = "message"
	fieldMessage      = "message"
	fieldContentBlock = "content_block"
	fieldStopReason   = "stop_reason"
	fieldStopSequence = "stop_sequence"
)

// Choice and envelope fields of a vLLM chat, completions or generate stream. A
// choice's stop_reason is the stop string or token id that ended it, null when no
// stop matched; it is a different field from the Anthropic Messages stop_reason
// (fieldStopReason). foldedChoiceKeys and foldedFrameKeys list, per shape, the
// keys the fold reassembles into the reply; a non-null key outside them carries
// data the forced reply would drop.
const (
	fieldChoiceStopReason  = "stop_reason"
	fieldTokenIDs          = "token_ids"
	fieldID                = "id"
	fieldObject            = "object"
	fieldCreated           = "created"
	fieldSystemFingerprint = "system_fingerprint"
	fieldRequestID         = "request_id"
	// fieldOutputMode names what a generate reply's choices carry; vLLM sets it
	// on every stream chunk. fieldWeightVersions lists the weight versions a
	// generate choice was sampled with, set on the choice's last chunk.
	fieldOutputMode     = "output_mode"
	fieldWeightVersions = "weight_versions"
	// fieldMetrics is the per-request metrics object vLLM sets on the final
	// include_usage chunk, and on the non-streaming reply, when the server runs
	// with --enable-per-request-metrics or speculative decoding.
	fieldMetrics = "metrics"
)

var (
	foldedChoiceKeys = map[sseShape]map[string]bool{
		sseShapeChat:     {reqcommon.FieldIndex: true, reqcommon.FieldDelta: true, reqcommon.FieldFinishReason: true, fieldChoiceStopReason: true},
		sseShapeText:     {reqcommon.FieldIndex: true, reqcommon.FieldText: true, reqcommon.FieldFinishReason: true, fieldChoiceStopReason: true},
		sseShapeGenerate: {reqcommon.FieldIndex: true, fieldTokenIDs: true, reqcommon.FieldFinishReason: true, fieldChoiceStopReason: true, fieldWeightVersions: true},
	}
	foldedFrameKeys = map[sseShape]map[string]bool{
		sseShapeChat:     {fieldID: true, fieldObject: true, fieldCreated: true, reqcommon.FieldModel: true, fieldSystemFingerprint: true, reqcommon.FieldChoices: true, reqcommon.FieldUsage: true, fieldMetrics: true},
		sseShapeText:     {fieldID: true, fieldObject: true, fieldCreated: true, reqcommon.FieldModel: true, fieldSystemFingerprint: true, reqcommon.FieldChoices: true, reqcommon.FieldUsage: true, fieldMetrics: true},
		sseShapeGenerate: {fieldRequestID: true, fieldOutputMode: true, reqcommon.FieldChoices: true, reqcommon.FieldUsage: true, fieldMetrics: true},
	}
)

// hasUnfoldedKey reports whether m carries a non-null key outside folded. A
// null value carries no data: vLLM sends unset optional fields as null.
func hasUnfoldedKey(m map[string]any, folded map[string]bool) bool {
	for k, v := range m {
		if v != nil && !folded[k] {
			return true
		}
	}
	return false
}

// shapeForAPIType maps the API a request used to the reassembly shape its stream
// folds into. ok is false for an API the force-stream path does not handle; the
// caller then declines to force-stream rather than misparsing the stream as text.
// The decode step rejects such APIs earlier, so this guards against that gate
// loosening without this switch following.
func shapeForAPIType(apiType reqcommon.APIType) (sseShape, bool) {
	switch apiType {
	case reqcommon.APITypeChatCompletions:
		return sseShapeChat, true
	case reqcommon.APITypeCompletions:
		return sseShapeText, true
	case reqcommon.APITypeVLLMGenerate:
		return sseShapeGenerate, true
	case reqcommon.APITypeResponses:
		return sseShapeResponses, true
	case reqcommon.APITypeMessages:
		return sseShapeMessages, true
	default:
		return 0, false
	}
}

// sseChoice accumulates one choice index across the frames that mention it.
// content holds the chat and text shapes' generated text; tokenIDs holds the
// generate shape's token stream.
type sseChoice struct {
	index        int
	role         string
	content      strings.Builder
	tokenIDs     []any
	finishReason any
	hasFinish    bool
	stopReason   any
	// weightVersions is kept whole: vLLM sends it once, on the last chunk.
	weightVersions any
}

func (c *sseChoice) hasContent() bool {
	return c.content.Len() > 0 || len(c.tokenIDs) > 0
}

// sseReassembler folds the data frames of one streamed completion into the
// single non-streaming reply the client asked for. It captures the envelope
// fields once (first non-empty wins, since every chunk repeats them), appends
// each choice's generated text or tokens by index so n>1 responses stay
// separate, and merges the usage block the include_usage trailing frame carries.
//
// Only the fields a non-streaming reply needs are folded: text content or token
// ids, role, finish_reason, stop_reason, usage, and a generate reply's
// output_mode and weight_versions. Anything else a stream carries is not
// reassembled: a chat delta's tool_calls, function_call and reasoning, any
// choice's logprobs, token ids returned alongside text, and per-choice or
// per-reply extras such as routed_experts and prompt_token_ids. The decode step
// leaves force-streaming off for a request that declares such a field (see
// forceStreamLossy); one the request does not declare is caught on the frame
// instead (lossyFrame), and both take the pass-through, which preserves it.
type sseReassembler struct {
	shape sseShape
	// maxChoices caps how many choice indices fold, matching the client's declared
	// n so an upstream reporting more choices than reserved cannot grow memory past
	// the reservation; a choice past it marks the reply lossy. Zero means no cap.
	maxChoices int

	id                string
	model             string
	object            string
	systemFingerprint string
	requestID         string
	outputMode        string
	created           any
	hasCreated        bool

	choices map[int]*sseChoice
	order   []int

	usage map[string]any
	// metrics is the per-request metrics object, kept whole: vLLM sends it once,
	// on the final chunk.
	metrics map[string]any

	// responseObject is the terminal response object captured from a terminal
	// Responses event (completed, incomplete, or failed), emitted verbatim as the
	// reply so its status, usage, and error reach the client unchanged.
	responseObject map[string]any

	// lossyFrame is set when a frame carried data the fold drops: a non-null key
	// outside the folded set on a frame, a choice or a chat delta, or a choice
	// index past maxChoices. The scan treats it as a fallback so the pass-through
	// keeps the data. It catches what forceStreamLossy cannot predict from the
	// request, such as a reasoning parser or routed experts enabled server-side.
	lossyFrame bool

	// Messages-shape accumulators. The Anthropic reply is assembled from its events
	// rather than captured verbatim: the envelope role, the text folded across
	// content_block_delta events, the terminal stop_reason/stop_sequence, and whether
	// a terminal event (message_delta or message_stop) was seen.
	messageRole      string
	messageText      strings.Builder
	stopReason       any
	stopSequence     any
	messagesTerminal bool

	contentBytes int64
	// releasedBytes is the content drains have sent, so contentBytes plus it
	// is every content byte the stream has folded; the delivered-bytes ceiling
	// charges that total.
	releasedBytes int64
}

func newSSEReassembler(shape sseShape, maxChoices int) *sseReassembler {
	return &sseReassembler{shape: shape, maxChoices: maxChoices, choices: map[int]*sseChoice{}}
}

// add folds one parsed SSE data frame. Frames with no choices (the trailing
// usage frame) still contribute their usage block.
func (r *sseReassembler) add(frame map[string]any) {
	if r.shape == sseShapeResponses {
		r.addResponses(frame)
		return
	}
	if r.shape == sseShapeMessages {
		r.addMessages(frame)
		return
	}
	r.captureMeta(frame)
	if hasUnfoldedKey(frame, foldedFrameKeys[r.shape]) {
		r.lossyFrame = true
	}
	if choices, ok := frame[reqcommon.FieldChoices].([]any); ok {
		for _, c := range choices {
			if choice, ok := c.(map[string]any); ok {
				r.foldChoice(choice)
			}
		}
	}
	if usage, ok := frame[reqcommon.FieldUsage].(map[string]any); ok {
		r.mergeUsage(usage)
	}
	if m, ok := frame[fieldMetrics].(map[string]any); ok && r.metrics == nil {
		r.metrics = m
		r.contentBytes += int64(len(fieldMetrics)) + encodedSize(m)
	}
}

// addResponses folds one Responses API event, keyed by its data-line type.
// A text delta accumulates only toward the per-request ceiling (its bytes bound a
// generation that overshoots its token limit before a terminal event arrives). A
// terminal event (completed, incomplete, or failed) captures the response object
// the reply is emitted from, carrying the real status, usage, and error so a
// truncated or failed generation is not reported as completed. A stream that ends
// with no terminal event never sets responseObject, so scanForcedResponse treats it
// as truncated and falls back rather than emitting a reply with no status.
func (r *sseReassembler) addResponses(frame map[string]any) {
	switch frame[reqcommon.FieldType] {
	case responseEventOutputTextDelta:
		// A terminal event already captured the final object; a later delta is
		// redundant, so ignore it rather than regrow the buffer and risk re-tripping
		// the ceiling on a reply the pod completed.
		if r.responseObject != nil {
			return
		}
		if delta, ok := frame[fieldDelta].(string); ok {
			r.contentBytes += int64(len(delta))
		}
	case responseEventCompleted, responseEventIncomplete, responseEventFailed:
		if resp, ok := frame[fieldResponse].(map[string]any); ok {
			r.responseObject = resp
		}
	}
}

// addMessages folds one Anthropic Messages event, keyed by its data-line type.
// message_start carries the envelope (id, model, role, initial usage) nested under
// "message"; content_block_delta's text_delta accumulates the reply text (other
// delta types, and any non-text content_block_start, mark the reply lossy so it
// falls back and keeps the dropped block); message_delta carries the terminal
// stop_reason and authoritative usage; message_stop ends the stream. terminated()
// reports true once message_delta or message_stop is seen, since there is no [DONE].
//
// The fold ignores the content block index and emits one text block, so it
// assumes the reply has a single text block. vLLM opens a new text block only
// after a block of another type, which is non-text and already lossy, so the
// assumption holds for vLLM; a server that splits text across several blocks
// would get them concatenated into one.
func (r *sseReassembler) addMessages(frame map[string]any) {
	switch frame[reqcommon.FieldType] {
	case reqcommon.MessageEventStart:
		msg, ok := frame[fieldMessage].(map[string]any)
		if !ok {
			return
		}
		if id, ok := msg["id"].(string); ok && r.id == "" {
			r.id = id
		}
		if model, ok := msg[reqcommon.FieldModel].(string); ok && r.model == "" {
			r.model = model
		}
		if role, ok := msg[reqcommon.FieldRole].(string); ok && r.messageRole == "" {
			r.messageRole = role
		}
		if usage, ok := msg[reqcommon.FieldUsage].(map[string]any); ok {
			r.mergeUsage(usage)
		}
	case messageEventContentStart:
		// A non-text block (tool_use, thinking) is announced here before any delta;
		// the fold keeps only text, so flag the reply lossy.
		if block, ok := frame[fieldContentBlock].(map[string]any); ok {
			if t, ok := block[reqcommon.FieldType].(string); ok && t != reqcommon.PartTypeText {
				r.lossyFrame = true
			}
		}
	case messageEventContentDelta:
		delta, ok := frame[fieldDelta].(map[string]any)
		if !ok {
			return
		}
		if t, ok := delta[reqcommon.FieldType].(string); ok && t != deltaTypeText {
			// input_json_delta (tool_use) or thinking_delta: not folded, so lossy.
			r.lossyFrame = true
			return
		}
		if text, ok := delta[reqcommon.FieldText].(string); ok {
			r.messageText.WriteString(text)
			r.contentBytes += int64(len(text))
		}
	case reqcommon.MessageEventDelta:
		if delta, ok := frame[fieldDelta].(map[string]any); ok {
			if sr, ok := delta[fieldStopReason]; ok {
				r.stopReason = sr
			}
			if ss, ok := delta[fieldStopSequence]; ok {
				r.stopSequence = ss
			}
		}
		if usage, ok := frame[reqcommon.FieldUsage].(map[string]any); ok {
			r.mergeUsage(usage)
		}
		r.messagesTerminal = true
	case messageEventStop:
		r.messagesTerminal = true
	}
}

// captureMeta records the envelope fields the first chunk to carry each one
// provides. object is skipped: the reassembled object is fixed per shape, not
// the chunk's chat.completion.chunk. The generate shape carries none of these
// and folds a request_id and an output_mode instead.
func (r *sseReassembler) captureMeta(frame map[string]any) {
	if r.shape == sseShapeGenerate {
		if r.requestID == "" {
			if id, ok := frame[fieldRequestID].(string); ok {
				r.requestID = id
			}
		}
		if r.outputMode == "" {
			if mode, ok := frame[fieldOutputMode].(string); ok {
				r.outputMode = mode
			}
		}
		return
	}
	if r.id == "" {
		if id, ok := frame["id"].(string); ok {
			r.id = id
		}
	}
	if r.model == "" {
		if model, ok := frame[reqcommon.FieldModel].(string); ok {
			r.model = model
		}
	}
	if r.systemFingerprint == "" {
		if fp, ok := frame[fieldSystemFingerprint].(string); ok {
			r.systemFingerprint = fp
		}
	}
	if r.shape == sseShapeText && r.object == "" {
		if object, ok := frame[fieldObject].(string); ok {
			r.object = object
		}
	}
	if !r.hasCreated {
		if created, ok := frame[fieldCreated]; ok && created != nil {
			r.created = created
			r.hasCreated = true
		}
	}
}

// choice returns the accumulator for index, creating it on first use. A new
// choice is charged its envelope overhead, the share the reservation sets aside
// per choice, so an upstream streaming many empty choices trips the ceiling.
func (r *sseReassembler) choice(index int) *sseChoice {
	c, ok := r.choices[index]
	if !ok {
		c = &sseChoice{index: index}
		r.choices[index] = c
		r.order = append(r.order, index)
		r.contentBytes += forceStreamPerChoiceOverheadBytes
	}
	return c
}

// foldChoice appends one streamed choice fragment to its accumulator. An absent
// or null index defaults to 0 so a single-choice stream that omits it still folds
// into one choice. An index that is not a non-negative integer is dropped; one at
// or beyond the declared n is not stored either, so surplus choices cannot grow
// the choice map past the reservation, but it marks the reply lossy.
func (r *sseReassembler) foldChoice(choice map[string]any) {
	index := 0
	if v := choice[reqcommon.FieldIndex]; v != nil {
		n, err := reqcommon.NonNegativeInt(v)
		if err != nil {
			return
		}
		index = n
	}
	if r.maxChoices > 0 && index >= r.maxChoices {
		// A choice past the declared n is not stored, so it cannot grow memory past
		// the reservation, but it is part of the reply: vLLM numbers completions
		// choices output.index + prompt_idx*n, so a prompt list streams indices past
		// n. Dropping it would return a 200 missing a choice, so the reply is lossy.
		r.lossyFrame = true
		return
	}
	if hasUnfoldedKey(choice, foldedChoiceKeys[r.shape]) {
		r.lossyFrame = true
	}
	acc := r.choice(index)

	switch r.shape {
	case sseShapeChat:
		if delta, ok := choice[reqcommon.FieldDelta].(map[string]any); ok {
			if role, ok := delta[reqcommon.FieldRole].(string); ok && role != "" {
				acc.role = role
			}
			if content, ok := delta[reqcommon.FieldContent].(string); ok {
				acc.content.WriteString(content)
				r.contentBytes += int64(len(content))
			}
			// The fold keeps only role and content. Any other key (reasoning,
			// tool_calls, refusal, audio, annotations) would be dropped, so flag the
			// reply lossy and let the scan fall back to the pass-through, which keeps
			// it. This catches a server-side default forceStreamLossy cannot see in
			// the request.
			if deltaHasUnfoldableField(delta) {
				r.lossyFrame = true
			}
		}
	case sseShapeGenerate:
		if ids, ok := choice[fieldTokenIDs].([]any); ok {
			acc.tokenIDs = append(acc.tokenIDs, ids...)
			// Account each buffered token at the per-token byte estimate the
			// reservation uses, so an upstream that ignores max_tokens trips the
			// per-request ceiling just as the text shape does.
			r.contentBytes += int64(len(ids)) * forceStreamBytesPerToken
		}
		if v := choice[fieldWeightVersions]; v != nil {
			acc.weightVersions = v
			// Half of the choice's overhead holds vLLM's usual single span. Each
			// weight update during the generation adds a span, so a longer list is
			// charged for the rest.
			r.contentBytes += max(0, encodedSize(v)-forceStreamPerChoiceOverheadBytes/2)
		}
	case sseShapeText:
		if text, ok := choice[reqcommon.FieldText].(string); ok {
			acc.content.WriteString(text)
			r.contentBytes += int64(len(text))
		}
	}

	if fr, ok := choice[reqcommon.FieldFinishReason]; ok && fr != nil {
		acc.finishReason = fr
		acc.hasFinish = true
	}
	if sr, ok := choice[fieldChoiceStopReason]; ok && sr != nil {
		acc.stopReason = sr
	}
}

// deltaHasUnfoldableField reports whether a chat delta carries a field the fold
// drops. Only role and content are folded, so any other key with a non-null value
// is unfoldable (reasoning, tool_calls, refusal, audio, annotations). A
// null-valued key is ignored, since SDKs serialize an absent optional that way and
// it carries no data to lose.
func deltaHasUnfoldableField(delta map[string]any) bool {
	for k, v := range delta {
		if k == reqcommon.FieldRole || k == reqcommon.FieldContent {
			continue
		}
		if v != nil {
			return true
		}
	}
	return false
}

// mergeUsage copies every field a usage block reports into the accumulated
// usage, so a later block overrides an earlier one field by field. The APIs the
// coordinator routes report usage once with every field populated, in the
// trailing include_usage frame; folding per field also tolerates a server that
// reports halves separately without dropping either.
//
// The retained usage is charged to contentBytes at its encoded size, so an
// upstream streaming usage-only frames with ever new fields, or ever larger
// values, trips the per-request ceiling rather than growing the map past the
// reservation. A field is charged by the change in its size: a stream that
// reports the same counters on every chunk is charged for them once.
func (r *sseReassembler) mergeUsage(usage map[string]any) {
	if r.usage == nil {
		r.usage = map[string]any{}
	}
	for k, v := range usage {
		if v == nil {
			continue
		}
		size := encodedSize(v)
		if prev, seen := r.usage[k]; seen {
			r.contentBytes += size - encodedSize(prev)
		} else {
			r.contentBytes += int64(len(k)) + size
		}
		r.usage[k] = v
	}
}

// encodedSize returns the JSON-encoded size of a decoded value. A value that
// cannot be marshalled is charged its fixed envelope share, which keeps the
// accounting conservative without failing the fold.
func encodedSize(v any) int64 {
	b, err := json.Marshal(v)
	if err != nil {
		return forceStreamPerChoiceOverheadBytes
	}
	return int64(len(b))
}

// bufferedBytes is the running size estimate the per-request ceiling bounds: the
// decoded text held so far for the chat, text, and responses shapes, the
// per-token estimate (len(ids) * forceStreamBytesPerToken) for the generate
// shape, the per-choice envelope overhead of each choice kept (see choice), a
// long weight_versions list (see foldChoice), and the retained usage fields (see
// mergeUsage). The top-level envelope encodeReply adds is covered by the
// reservation's fixed overhead, so it is not counted here.
func (r *sseReassembler) bufferedBytes() int64 {
	return r.contentBytes
}

// relayedBytes is every content byte the stream has folded, held or already
// sent, so a ceiling checked against it bounds a reply's whole content, not
// only what is still held.
func (r *sseReassembler) relayedBytes() int64 {
	return r.contentBytes + r.releasedBytes
}

// encodeReply returns the single non-streaming reply the folded frames
// reassemble into. A Responses reply is the terminal response object, encoded
// whole: the object the pod would have returned non-streaming, with its own
// status, usage, and (on failure) error. scanForcedResponse returns
// errForceStreamTruncated unless a terminal event captured it, so by here it is
// always set. The other shapes write choices in index order and each field in
// encoding/json's sorted key order, except a choice's finish_reason and
// stop_reason, which its final frame sets: they follow the choice content.
// A choice's head depends only on the shape and its own index, and the bytes
// before a later choice's content include every earlier choice in full (see
// replyStream).
//
// It is one final drain of a replyStream, so it moves the folded content out of
// the reassembler.
func (r *sseReassembler) encodeReply() ([]byte, error) {
	s := newReplyStream(r)
	s.drain(true)
	return s.take(), s.e.err
}

// replyStream encodes a reply as its frames fold. Each drain encodes the part
// of the reply the frames folded so far determine and releases the encoded
// content from the reassembler. The bytes before a choice's content depend only
// on the shape and the choice index, and each content piece is a whole decoded
// string, which encoding/json escapes rune by rune, so a reply drained after
// every frame encodes to the same bytes as one drained once after its last.
type replyStream struct {
	r *sseReassembler
	e replyEncoder
	// started is set once the reply's opening bytes are encoded.
	started bool
	// The chunk shapes encode choices in index order: next is the index of the
	// choice being encoded, open is set once its head is encoded and tokens once
	// it has encoded a token id. written counts the choices begun.
	next    int
	open    bool
	tokens  bool
	written int
}

func newReplyStream(r *sseReassembler) *replyStream {
	return &replyStream{r: r}
}

// take returns the bytes encoded since the last take.
func (s *replyStream) take() []byte {
	b := s.e.buf
	s.e.buf = nil
	return b
}

// drain encodes what the folded frames let the reply carry so far; final
// encodes the rest after the last frame.
func (s *replyStream) drain(final bool) {
	r := s.r
	switch r.shape {
	case sseShapeResponses:
		if final {
			s.e.value(r.responseObject)
		}
	case sseShapeMessages:
		hasText := r.messageText.Len() > 0
		if !s.started && (hasText || final) {
			r.encodeMessagesHead(&s.e)
			s.started = true
		}
		if hasText {
			s.e.stringBody(r.messageText.String())
			r.releasedBytes += int64(r.messageText.Len())
			r.contentBytes -= int64(r.messageText.Len())
			r.messageText.Reset()
		}
		if final {
			r.encodeMessagesTail(&s.e)
		}
	default:
		s.drainChoices(final)
	}
}

// drainChoices encodes the chunk shapes' choices in index order. Choice 0 is
// begun once it carries content and written as it folds; every choice stays
// open until the last frame, since a later frame can still add to its content
// or set its finish_reason and stop_reason, so the choices after choice 0 are
// held until then. final encodes every remaining choice and the envelope.
func (s *replyStream) drainChoices(final bool) {
	r := s.r
	if c := r.choices[0]; c != nil && (s.open || c.hasContent()) {
		s.openChoice(c)
		s.drainContent(c)
	}
	if !final {
		return
	}
	indices := append([]int(nil), r.order...)
	sort.Ints(indices)
	for _, idx := range indices {
		if idx < s.next {
			continue
		}
		c := r.choices[idx]
		s.openChoice(c)
		s.drainContent(c)
		s.closeChoice(c)
	}
	s.start()
	s.e.raw("]")
	r.encodeEnvelope(&s.e)
	s.e.raw("}")
}

// start encodes the opening bytes of a chunk-shape reply once.
func (s *replyStream) start() {
	if s.started {
		return
	}
	s.e.openKey(reqcommon.FieldChoices)
	s.e.raw("[")
	s.started = true
}

// openChoice encodes c's head unless c is the open choice.
func (s *replyStream) openChoice(c *sseChoice) {
	if s.open {
		return
	}
	s.start()
	if s.written > 0 {
		s.e.raw(",")
	}
	s.r.encodeChoiceHead(&s.e, c.index)
	s.written++
	s.next = c.index
	s.open = true
	s.tokens = false
}

func (s *replyStream) closeChoice(c *sseChoice) {
	s.r.encodeChoiceTail(&s.e, c)
	s.open = false
	s.next = c.index + 1
}

// drainContent encodes the open choice's folded content and releases it.
func (s *replyStream) drainContent(c *sseChoice) {
	r := s.r
	if r.shape == sseShapeGenerate {
		if len(c.tokenIDs) == 0 {
			return
		}
		if s.tokens {
			s.e.raw(",")
		}
		s.e.arrayBody(c.tokenIDs)
		s.tokens = true
		r.releasedBytes += int64(len(c.tokenIDs)) * forceStreamBytesPerToken
		r.contentBytes -= int64(len(c.tokenIDs)) * forceStreamBytesPerToken
		c.tokenIDs = nil
	} else {
		if c.content.Len() == 0 {
			return
		}
		s.e.stringBody(c.content.String())
		r.releasedBytes += int64(c.content.Len())
		r.contentBytes -= int64(c.content.Len())
		c.content.Reset()
	}
}

// encodeChoiceHead opens a choice up to its content: the message content string
// for chat, the text string for completions, and the token_ids array for
// generate. logprobs is always null, since a request asking for logprobs is not
// force-streamed.
func (r *sseReassembler) encodeChoiceHead(e *replyEncoder, index int) {
	e.openKey(reqcommon.FieldIndex)
	e.value(index)
	e.field(reqcommon.FieldLogprobs, nil)
	switch r.shape {
	case sseShapeChat:
		e.nextKey(reqcommon.FieldMessage)
		e.openKey(reqcommon.FieldContent)
		e.raw(`"`)
	case sseShapeGenerate:
		e.nextKey(fieldTokenIDs)
		e.raw("[")
	default:
		e.nextKey(reqcommon.FieldText)
		e.raw(`"`)
	}
}

// encodeChoiceTail closes a choice's content and writes the fields that follow
// it. A chat choice that never carried a role defaults to assistant. finish_reason
// and stop_reason are always present, null when the stream never set them, as on
// vLLM's non-streaming choices.
func (r *sseReassembler) encodeChoiceTail(e *replyEncoder, c *sseChoice) {
	switch r.shape {
	case sseShapeChat:
		role := c.role
		if role == "" {
			role = reqcommon.RoleAssistant
		}
		e.raw(`"`)
		e.field(reqcommon.FieldRole, role)
		e.raw("}")
	case sseShapeGenerate:
		e.raw("]")
	default:
		e.raw(`"`)
	}
	e.field(reqcommon.FieldFinishReason, c.finishReason)
	e.field(fieldChoiceStopReason, c.stopReason)
	if c.weightVersions != nil {
		e.field(fieldWeightVersions, c.weightVersions)
	}
	e.raw("}")
}

// encodeMessagesHead opens the Anthropic Messages reply up to the text of its
// one content block. Reassembly runs only for a text-only reply; a non-text
// block flags lossyFrame and falls back before here.
func (r *sseReassembler) encodeMessagesHead(e *replyEncoder) {
	e.openKey(reqcommon.FieldContent)
	e.raw("[")
	e.openKey(reqcommon.FieldText)
	e.raw(`"`)
}

// encodeMessagesTail closes the content block and writes the envelope (id,
// model, role, type), the terminal stop_reason and stop_sequence, and every
// usage field merged from message_start and message_delta.
func (r *sseReassembler) encodeMessagesTail(e *replyEncoder) {
	e.raw(`"`)
	e.field(reqcommon.FieldType, reqcommon.PartTypeText)
	e.raw("}]")
	if r.id != "" {
		e.field(fieldID, r.id)
	}
	if r.model != "" {
		e.field(reqcommon.FieldModel, r.model)
	}
	role := r.messageRole
	if role == "" {
		role = reqcommon.RoleAssistant
	}
	e.field(reqcommon.FieldRole, role)
	if r.stopReason != nil {
		e.field(fieldStopReason, r.stopReason)
	}
	if r.stopSequence != nil {
		e.field(fieldStopSequence, r.stopSequence)
	}
	e.field(reqcommon.FieldType, objectMessage)
	if r.usage != nil {
		e.field(reqcommon.FieldUsage, r.usage)
	}
	e.raw("}")
}

// terminated reports whether a frame signalled the end of generation: a Responses
// terminal event (captured as responseObject), a Messages terminal event
// (message_delta or message_stop), or, for the other shapes, a finish_reason on
// every choice, with all maxChoices choices seen. The scan loop pairs it with the
// data: [DONE] marker to tell a complete stream from one cut off before its end,
// since the Responses and Messages streams close on their terminal event without
// a [DONE] line.
func (r *sseReassembler) terminated() bool {
	if r.shape == sseShapeResponses {
		return r.responseObject != nil
	}
	if r.shape == sseShapeMessages {
		return r.messagesTerminal
	}
	if len(r.choices) == 0 || len(r.choices) < r.maxChoices {
		return false
	}
	for _, c := range r.choices {
		if !c.hasFinish {
			return false
		}
	}
	return true
}

// encodeEnvelope writes the top-level fields that follow choices. The chat and
// text shapes share the OpenAI envelope (id, model, object, ...). The generate
// shape instead carries request_id, prompt_logprobs, kv_transfer_params, and the
// output_mode the stream names, and no object; kv_transfer_params is null in the
// terminal decode reply, since the remote handoff it would carry is consumed
// before the client-facing reply. vLLM's non-streaming generate reply also
// carries model and created, which its stream does not, so the forced reply
// omits them.
func (r *sseReassembler) encodeEnvelope(e *replyEncoder) {
	if r.shape == sseShapeGenerate {
		e.field(reqcommon.FieldKVTransferParams, nil)
		if r.metrics != nil {
			e.field(fieldMetrics, r.metrics)
		}
		if r.outputMode != "" {
			e.field(fieldOutputMode, r.outputMode)
		}
		e.field(reqcommon.FieldPromptLogprobs, nil)
		if r.requestID != "" {
			e.field(fieldRequestID, r.requestID)
		}
	} else {
		if r.hasCreated {
			e.field(fieldCreated, r.created)
		}
		if r.id != "" {
			e.field(fieldID, r.id)
		}
		if r.metrics != nil {
			e.field(fieldMetrics, r.metrics)
		}
		if r.model != "" {
			e.field(reqcommon.FieldModel, r.model)
		}
		e.field(fieldObject, r.resultObject())
		if r.systemFingerprint != "" {
			e.field(fieldSystemFingerprint, r.systemFingerprint)
		}
	}
	if r.usage != nil {
		e.field(reqcommon.FieldUsage, r.usage)
	}
}

func (r *sseReassembler) resultObject() string {
	if r.shape == sseShapeChat {
		return objectChatCompletion
	}
	if r.object != "" {
		return r.object
	}
	return objectTextCompletion
}

// usageBlock returns the usage block the reply carries: the folded usage, or the
// terminal response object's own for the Responses shape. It is nil when the
// reply carries none.
func (r *sseReassembler) usageBlock() map[string]any {
	if r.shape == sseShapeResponses {
		block, _ := r.responseObject[reqcommon.FieldUsage].(map[string]any)
		return block
	}
	return r.usage
}

// replyEncoder appends a forced reply's JSON to buf. Values are encoded with
// encoding/json, so they and the escaping of strings match json.Marshal. Once
// an encoding error is kept in err, buf is incomplete and is discarded.
type replyEncoder struct {
	buf []byte
	err error
}

func (e *replyEncoder) raw(s string) {
	e.buf = append(e.buf, s...)
}

func (e *replyEncoder) openKey(name string) {
	e.buf = append(e.buf, '{')
	e.appendKey(name)
}

func (e *replyEncoder) nextKey(name string) {
	e.buf = append(e.buf, ',')
	e.appendKey(name)
}

func (e *replyEncoder) appendKey(name string) {
	e.buf = append(e.buf, '"')
	e.buf = append(e.buf, name...)
	e.buf = append(e.buf, '"', ':')
}

func (e *replyEncoder) value(v any) {
	if e.err != nil {
		return
	}
	b, err := json.Marshal(v)
	if err != nil {
		e.err = err
		return
	}
	e.buf = append(e.buf, b...)
}

func (e *replyEncoder) field(name string, v any) {
	e.nextKey(name)
	e.value(v)
}

// stringBody appends s escaped as the inside of a JSON string, without the
// quotes.
func (e *replyEncoder) stringBody(s string) {
	b, _ := json.Marshal(s) // a string always encodes
	e.buf = append(e.buf, b[1:len(b)-1]...)
}

// arrayBody appends the elements of vs as the inside of a JSON array, without
// the brackets.
func (e *replyEncoder) arrayBody(vs []any) {
	if e.err != nil || len(vs) == 0 {
		return
	}
	b, err := json.Marshal(vs)
	if err != nil {
		e.err = err
		return
	}
	e.buf = append(e.buf, b[1:len(b)-1]...)
}
