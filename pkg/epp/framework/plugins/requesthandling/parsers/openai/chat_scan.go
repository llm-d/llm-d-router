/*
Copyright 2026 The Kubernetes Authors.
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

package openai

import (
	"bytes"
	"encoding/json"
	"errors"
	"unsafe"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	parserutil "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/util"
)

var (
	errInvalidChatCompletions = errors.New("invalid chat completions request: must have valid messages field")
	jsonNullBytes             = []byte("null")
	jsonEmptyStringBytes      = []byte(`""`)
)

// parseChatCompletionsBodyAndEnvelope parses a /v1/chat/completions request body
// and its routing envelope in a single pass over body. Malformed JSON, type
// mismatches, and duplicate-key cases the scanner does not model fall back to
// UnmarshalExactCase and UnmarshalEnvelope, which produce the returned errors.
func parseChatCompletionsBodyAndEnvelope(body []byte) (*request.InferenceRequestBody, request.PayloadMap, error) {
	if chat, bodyMap, ok := parseChatCompletionsFast(body); ok {
		if chat == nil {
			return nil, nil, errInvalidChatCompletions
		}
		return &request.InferenceRequestBody{ChatCompletions: chat}, bodyMap, nil
	}

	var chatCompletions request.ChatCompletionsRequest
	if err := request.UnmarshalExactCase(body, &chatCompletions); err != nil {
		return nil, nil, requestBodyDecodeError(err, "chat completions", errInvalidChatCompletions)
	}
	if err := validateChatCompletionsMessages(chatCompletions.Messages()); err != nil {
		return nil, nil, errInvalidChatCompletions
	}
	payload, err := parserutil.UnmarshalEnvelope(body, envelopeRawFields[chatCompletionsAPI]...)
	if err != nil {
		return nil, nil, err
	}
	return &request.InferenceRequestBody{ChatCompletions: &chatCompletions}, request.PayloadMap(payload), nil
}

// decodeMediaString decodes a validated JSON string token for multimodal media
// fields (image_url.url, audio_url.url, video_url.url, input_audio.data).
// Plain-ASCII tokens, such as inline base64 data URIs, are returned as views of
// the request body without copying; OpenAIParser.ParseRequest documents how
// long callers must keep the body unchanged. Tokens with escapes or non-ASCII
// bytes are decoded into a copy.
func decodeMediaString(quoted []byte, plainASCII bool) string {
	if plainASCII && len(quoted) >= 2 {
		return viewString(quoted[1 : len(quoted)-1])
	}
	var s string
	_ = json.Unmarshal(quoted, &s)
	return s
}

type chatScanner struct {
	data    []byte
	pos     int
	bodyMap request.PayloadMap
	chat    *request.ChatCompletionsRequest
	// messages becomes the value of chat.Messages.
	messages []request.Message
	// texts records message and content-part strings that still point into
	// data. The first read of chat.Messages copies them with finishTexts, so a
	// request whose messages no plugin reads is not copied.
	texts pendingTexts
}

// pendingTexts keeps its first entries inline so that a chat with one or two
// large texts records them without allocating.
type pendingTexts struct {
	inline [2]pendingText
	n      int
	more   []pendingText
}

func (p *pendingTexts) add(t pendingText) {
	if p.n < len(p.inline) {
		p.inline[p.n] = t
		p.n++
		return
	}
	p.more = append(p.more, t)
}

// pendingText locates a string token whose decoded value is still a view of
// the token's bytes. block is -1 for a message's string content.
type pendingText struct {
	message, block int
	start, end     int
	plain          bool
}

// parseChatCompletionsFast performs a single-pass, exact-case streaming parse
// of a /v1/chat/completions JSON object. It returns ok=false on any syntax
// error, type mismatch, or ambiguous duplicate+null case so the caller can fall
// back to encoding/json for identical error messages and edge-case semantics.
// A valid body without messages returns a nil request and ok=true.
func parseChatCompletionsFast(body []byte) (*request.ChatCompletionsRequest, request.PayloadMap, bool) {
	s := chatScanner{data: body, pos: reqcommon.SkipJSONSpace(body, 0)}
	if s.pos >= len(body) || body[s.pos] != '{' {
		return nil, nil, false
	}
	// A body that does not end with '}' cannot be a valid object; leave it to
	// the reference decoders instead of scanning it twice.
	if trimmed := bytes.TrimRight(body, " \t\n\r"); trimmed[len(trimmed)-1] != '}' {
		return nil, nil, false
	}
	s.chat = new(request.ChatCompletionsRequest)
	s.bodyMap = make(request.PayloadMap, 8)

	done, ok := s.openContainer('}')
	for ok && !done {
		var key []byte
		if key, ok = s.objectKey(); ok && s.parseTopLevelField(key) {
			done, ok = s.nextItem('}')
		} else {
			ok = false
		}
	}
	if !ok || reqcommon.SkipJSONSpace(body, s.pos) != len(body) {
		return nil, nil, false
	}
	if validateChatCompletionsMessages(s.messages) != nil {
		return nil, nil, true
	}
	if s.texts.n == 0 {
		s.chat.WithMessages(s.messages)
		return s.chat, s.bodyMap, true
	}
	messages, texts := s.messages, s.texts
	s.chat.WithLazyMessages(func() []request.Message {
		finishTexts(messages, body, texts.inline[:texts.n])
		finishTexts(messages, body, texts.more)
		return messages
	})
	return s.chat, s.bodyMap, true
}

// openContainer consumes the '{' or '[' at s.pos and the space after it, and
// reports whether closer follows immediately.
func (s *chatScanner) openContainer(closer byte) (done, ok bool) {
	s.pos = reqcommon.SkipJSONSpace(s.data, s.pos+1)
	if s.pos >= len(s.data) {
		return false, false
	}
	if s.data[s.pos] == closer {
		s.pos++
		return true, true
	}
	return false, true
}

// nextItem consumes the ',' or closer after an object member or array element,
// with the space around it, and reports whether the container ended.
func (s *chatScanner) nextItem(closer byte) (done, ok bool) {
	s.pos = reqcommon.SkipJSONSpace(s.data, s.pos)
	if s.pos >= len(s.data) {
		return false, false
	}
	switch s.data[s.pos] {
	case closer:
		s.pos++
		return true, true
	case ',':
		s.pos = reqcommon.SkipJSONSpace(s.data, s.pos+1)
		return false, s.pos < len(s.data)
	}
	return false, false
}

// objectKey reads an object key and the ':' after it, leaving s.pos at the
// value. The key points into data unless it contains escapes.
func (s *chatScanner) objectKey() ([]byte, bool) {
	start := s.pos
	end, plain, ok := reqcommon.ScanJSONString(s.data, start)
	if !ok {
		return nil, false
	}
	s.pos = reqcommon.SkipJSONSpace(s.data, end)
	if s.pos >= len(s.data) || s.data[s.pos] != ':' {
		return nil, false
	}
	s.pos = reqcommon.SkipJSONSpace(s.data, s.pos+1)
	if s.pos >= len(s.data) {
		return nil, false
	}
	if plain {
		return s.data[start+1 : end-1], true
	}
	return []byte(reqcommon.DecodeValidJSONString(s.data[start:end:end], false)), true
}

// largeTextLen is the token length above which scanText defers copying a text
// string until the messages are read. Shorter strings are cheaper to copy right
// away than to record.
const largeTextLen = 1 << 10

// scanText decodes the string at s.pos into *dst. A string longer than
// largeTextLen is set as a view and recorded for finishTexts instead.
func (s *chatScanner) scanText(dst *string, message, block int) bool {
	start := s.pos
	end, plain, ok := reqcommon.ScanJSONString(s.data, start)
	if !ok {
		return false
	}
	s.pos = end
	if end-start <= largeTextLen {
		*dst = reqcommon.DecodeValidJSONString(s.data[start:end:end], plain)
		return true
	}
	*dst = viewString(s.data[start+1 : end-1])
	s.texts.add(pendingText{message: message, block: block, start: start, end: end, plain: plain})
	return true
}

// finishTexts replaces the views recorded by scanText with decoded copies. A
// view that a later duplicate key or null replaced is skipped.
func finishTexts(messages []request.Message, data []byte, texts []pendingText) {
	for _, t := range texts {
		msg := &messages[t.message]
		field := &msg.Content.Raw
		if t.block >= 0 {
			if t.block >= len(msg.Content.Structured) {
				continue
			}
			field = &msg.Content.Structured[t.block].Text
		}
		inner := data[t.start+1 : t.end-1]
		//#nosec G103 -- compares addresses only, to tell whether *field is still the recorded view.
		if len(*field) != len(inner) || unsafe.StringData(*field) != unsafe.SliceData(inner) {
			continue
		}
		*field = reqcommon.DecodeValidJSONString(data[t.start:t.end:t.end], t.plain)
	}
}

// viewString returns b as a string without copying. The caller must keep b
// unchanged for as long as the string is used.
func viewString(b []byte) string {
	if len(b) == 0 {
		return ""
	}
	//#nosec G103 -- read-only view over the request body; see OpenAIParser.ParseRequest.
	return unsafe.String(unsafe.SliceData(b), len(b))
}

func (s *chatScanner) parseTopLevelField(key []byte) bool {
	body := s.data
	switch string(key) {
	case reqcommon.FieldMessages:
		if s.messages != nil {
			// Duplicate "messages" keys can reuse slice backing elements in
			// encoding/json v1; fall back for exact UnmarshalExactCase parity.
			return false
		}
		valStart := s.pos
		if body[s.pos] == '[' {
			if !s.scanMessages() {
				return false
			}
			s.bodyMap[reqcommon.FieldMessages] = json.RawMessage(body[valStart:s.pos:s.pos])
			return true
		}
		if s.consumeNull() {
			s.messages = nil
			s.bodyMap[reqcommon.FieldMessages] = nil
			return true
		}
		return false

	case reqcommon.FieldTools:
		raws, ok := s.scanRawArrayField(reqcommon.FieldTools)
		if ok {
			s.chat.Tools = raws
		}
		return ok

	case "documents":
		raws, ok := s.scanRawArrayField("documents")
		if ok {
			s.chat.Documents = raws
		}
		return ok

	case "modalities":
		if s.chat.Modalities != nil {
			// Duplicate "modalities" keys reuse the earlier elements in
			// encoding/json v1, so a later null element keeps the earlier
			// string; fall back for parity.
			return false
		}
		valStart := s.pos
		if body[s.pos] == '[' {
			strs, ok := s.scanStringArray()
			if !ok {
				return false
			}
			s.chat.Modalities = strs
			s.bodyMap["modalities"] = json.RawMessage(body[valStart:s.pos:s.pos])
			return true
		}
		if s.consumeNull() {
			s.bodyMap["modalities"] = nil
			return true
		}
		return false

	case "chat_template":
		if body[s.pos] == '"' {
			str, ok := s.scanCopiedString()
			if !ok {
				return false
			}
			s.chat.ChatTemplate = str
			s.bodyMap["chat_template"] = str
			return true
		}
		if s.consumeNull() {
			if s.chat.ChatTemplate != "" {
				return false
			}
			s.bodyMap["chat_template"] = nil
			return true
		}
		return false

	case reqcommon.FieldCacheSalt:
		if body[s.pos] == '"' {
			str, ok := s.scanCopiedString()
			if !ok {
				return false
			}
			s.chat.CacheSalt = str
			s.bodyMap[reqcommon.FieldCacheSalt] = str
			return true
		}
		if s.consumeNull() {
			if s.chat.CacheSalt != "" {
				return false
			}
			s.bodyMap[reqcommon.FieldCacheSalt] = nil
			return true
		}
		return false

	case "return_assistant_tokens_mask":
		return s.scanBoolField("return_assistant_tokens_mask", &s.chat.ReturnAssistantTokensMask)

	case reqcommon.FieldContinueFinalMessage:
		return s.scanBoolField(reqcommon.FieldContinueFinalMessage, &s.chat.ContinueFinalMessage)

	case reqcommon.FieldAddGenerationPrompt:
		return s.scanBoolField(reqcommon.FieldAddGenerationPrompt, &s.chat.AddGenerationPrompt)

	case reqcommon.FieldChatTemplateKwargs:
		if s.chat.ChatTemplateKWArgs != nil {
			// Duplicate map keys merge in encoding/json v1; fall back for parity.
			return false
		}
		valStart := s.pos
		if body[s.pos] == '{' {
			valEnd, _, ok := reqcommon.ScanJSONValue(body, s.pos, 1)
			if !ok {
				return false
			}
			raw := json.RawMessage(body[valStart:valEnd:valEnd])
			s.pos = valEnd
			var kwargs map[string]any
			if err := json.Unmarshal(raw, &kwargs); err != nil {
				return false
			}
			s.chat.ChatTemplateKWArgs = kwargs
			s.bodyMap[reqcommon.FieldChatTemplateKwargs] = raw
			return true
		}
		if s.consumeNull() {
			s.chat.ChatTemplateKWArgs = nil
			s.bodyMap[reqcommon.FieldChatTemplateKwargs] = nil
			return true
		}
		return false

	default:
		valStart := s.pos
		valEnd, valPlain, ok := reqcommon.ScanJSONValue(body, valStart, 1)
		if !ok {
			return false
		}
		s.pos = valEnd
		k := internEnvelopeKey(key)
		raw := json.RawMessage(body[valStart:valEnd:valEnd])
		if raw[0] == '{' || raw[0] == '[' || k == reqcommon.FieldPrompt {
			s.bodyMap[k] = raw
		} else {
			s.bodyMap[k] = parserutil.DecodeValidScalar(raw, valPlain)
		}
		return true
	}
}

// scanBoolField decodes a top-level boolean field into *dst and the envelope.
// A null after a true value falls back, because encoding/json v1 leaves the
// earlier value in place.
func (s *chatScanner) scanBoolField(name string, dst *bool) bool {
	b, isNull, ok := s.scanBoolOrNull()
	if !ok || (isNull && *dst) {
		return false
	}
	if isNull {
		s.bodyMap[name] = nil
		return true
	}
	*dst = b
	s.bodyMap[name] = b
	return true
}

// scanRawArrayField decodes a top-level array of raw JSON values, such as
// tools or documents, into elements that point into data, and records the
// whole array in the envelope.
func (s *chatScanner) scanRawArrayField(name string) ([]json.RawMessage, bool) {
	valStart := s.pos
	raws, ok := s.scanRawArray(2)
	if !ok {
		return nil, false
	}
	if raws == nil {
		s.bodyMap[name] = nil
	} else {
		s.bodyMap[name] = json.RawMessage(s.data[valStart:s.pos:s.pos])
	}
	return raws, true
}

// scanRawArray decodes null or a JSON array into zero-copy element slices with
// capacity capped at length. baseDepth is the count of already-open containers
// including this array.
func (s *chatScanner) scanRawArray(baseDepth int) ([]json.RawMessage, bool) {
	if s.consumeNull() {
		return nil, true
	}
	if s.data[s.pos] != '[' {
		return nil, false
	}
	done, ok := s.openContainer(']')
	if !ok {
		return nil, false
	}
	if done {
		return []json.RawMessage{}, true
	}
	raws := make([]json.RawMessage, 0, 4)
	for !done {
		elemStart := s.pos
		elemEnd, _, ok := reqcommon.ScanJSONValue(s.data, elemStart, baseDepth)
		if !ok {
			return nil, false
		}
		raws = append(raws, json.RawMessage(s.data[elemStart:elemEnd:elemEnd]))
		s.pos = elemEnd
		if done, ok = s.nextItem(']'); !ok {
			return nil, false
		}
	}
	return raws, true
}

func (s *chatScanner) scanMessages() bool {
	done, ok := s.openContainer(']')
	if !ok {
		return false
	}
	if done {
		s.messages = []request.Message{}
		return true
	}
	// Most requests carry one message; size the slice after seeing whether
	// another one follows.
	var msgs []request.Message
	for {
		var msg request.Message
		if s.data[s.pos] == '{' {
			if !s.scanMessage(&msg, len(msgs)) {
				return false
			}
		} else if !s.consumeNull() {
			return false
		}
		if done, ok = s.nextItem(']'); !ok {
			return false
		}
		if msgs == nil && done {
			s.messages = []request.Message{msg}
			return true
		}
		if msgs == nil {
			msgs = make([]request.Message, 0, 4)
		}
		msgs = append(msgs, msg)
		if done {
			s.messages = msgs
			return true
		}
	}
}

func (s *chatScanner) scanMessage(msg *request.Message, index int) bool {
	body := s.data
	done, ok := s.openContainer('}')
	for ok && !done {
		var key []byte
		if key, ok = s.objectKey(); !ok {
			return false
		}
		switch string(key) {
		case reqcommon.FieldRole:
			switch {
			case body[s.pos] == '"':
				role, ok := s.scanRoleString()
				if !ok {
					return false
				}
				msg.Role = role
			case s.consumeNull():
				if msg.Role != "" {
					return false
				}
			default:
				return false
			}

		case reqcommon.FieldContent:
			switch {
			case body[s.pos] == '"':
				if msg.Content.Structured != nil || !s.scanText(&msg.Content.Raw, index, -1) {
					return false
				}
			case body[s.pos] == '[':
				if msg.Content.Raw != "" {
					return false
				}
				blocks, ok := s.scanContentBlocks(index)
				if !ok {
					return false
				}
				msg.Content.Structured = blocks
			case s.consumeNull():
				if msg.Content.Raw != "" || msg.Content.Structured != nil {
					return false
				}
			default:
				return false
			}

		case "tool_calls":
			calls, ok := s.scanRawArray(4)
			if !ok {
				return false
			}
			msg.ToolCalls = calls

		case "reasoning_content":
			if !s.scanNonEmpty(&msg.ReasoningContent) {
				return false
			}

		case "reasoning":
			if !s.scanNonEmpty(&msg.Reasoning) {
				return false
			}

		default:
			if !s.skipValue(3) {
				return false
			}
		}
		done, ok = s.nextItem('}')
	}
	return ok
}

// scanNonEmpty records whether the value at s.pos is present, non-null, and
// not "", as NonEmptyJSON does.
func (s *chatScanner) scanNonEmpty(dst *request.NonEmptyJSON) bool {
	valStart := s.pos
	if !s.skipValue(3) {
		return false
	}
	raw := s.data[valStart:s.pos]
	*dst = request.NonEmptyJSON(len(raw) > 0 && !bytes.Equal(raw, jsonNullBytes) && !bytes.Equal(raw, jsonEmptyStringBytes))
	return true
}

// skipValue validates and skips the value at s.pos, which sits inside open
// containers.
func (s *chatScanner) skipValue(open int) bool {
	valEnd, _, ok := reqcommon.ScanJSONValue(s.data, s.pos, open)
	if !ok {
		return false
	}
	s.pos = valEnd
	return true
}

func (s *chatScanner) scanContentBlocks(message int) ([]request.ContentBlock, bool) {
	done, ok := s.openContainer(']')
	if !ok {
		return nil, false
	}
	if done {
		return []request.ContentBlock{}, true
	}
	// Size the slice after seeing whether another block follows the first,
	// as scanMessages does.
	var blocks []request.ContentBlock
	for {
		var block request.ContentBlock
		if s.data[s.pos] == '{' {
			if !s.scanContentBlock(&block, message, len(blocks)) {
				return nil, false
			}
		} else if !s.consumeNull() {
			return nil, false
		}
		if done, ok = s.nextItem(']'); !ok {
			return nil, false
		}
		if blocks == nil && done {
			return []request.ContentBlock{block}, true
		}
		if blocks == nil {
			blocks = make([]request.ContentBlock, 0, 2)
		}
		blocks = append(blocks, block)
		if done {
			return blocks, true
		}
	}
}

func (s *chatScanner) scanContentBlock(block *request.ContentBlock, message, index int) bool {
	body := s.data
	done, ok := s.openContainer('}')
	for ok && !done {
		var key []byte
		if key, ok = s.objectKey(); !ok {
			return false
		}
		switch string(key) {
		case reqcommon.FieldType:
			switch {
			case body[s.pos] == '"':
				t, ok := s.scanPartTypeString()
				if !ok {
					return false
				}
				block.Type = t
			case s.consumeNull():
				block.Type = ""
			default:
				return false
			}

		case reqcommon.FieldText:
			switch {
			case body[s.pos] == '"':
				if !s.scanText(&block.Text, message, index) {
					return false
				}
			case s.consumeNull():
				block.Text = ""
			default:
				return false
			}

		case reqcommon.PartTypeImageURL:
			if !s.scanMediaURLField(&block.ImageURL.URL) {
				return false
			}

		case reqcommon.PartTypeAudioURL:
			if !s.scanMediaURLField(&block.AudioURL.URL) {
				return false
			}

		case reqcommon.PartTypeVideoURL:
			if !s.scanMediaURLField(&block.VideoURL.URL) {
				return false
			}

		case reqcommon.PartTypeInputAudio:
			if !s.scanInputAudioField(&block.InputAudio) {
				return false
			}

		default:
			if !s.skipValue(5) {
				return false
			}
		}
		done, ok = s.nextItem('}')
	}
	if !ok {
		return false
	}

	if block.Type == "" {
		switch {
		case block.ImageURL.URL != "":
			block.Type = reqcommon.PartTypeImageURL
		case block.AudioURL.URL != "":
			block.Type = reqcommon.PartTypeAudioURL
		case block.InputAudio.Data != "":
			block.Type = reqcommon.PartTypeInputAudio
		case block.VideoURL.URL != "":
			block.Type = reqcommon.PartTypeVideoURL
		}
	}
	return true
}

// scanMediaURLField decodes an image_url, audio_url, or video_url value: a bare
// URL string, null, or an object with a "url" member.
func (s *chatScanner) scanMediaURLField(dst *string) bool {
	body := s.data
	if body[s.pos] == '"' {
		url, ok := s.scanMediaString()
		*dst = url
		return ok
	}
	if s.consumeNull() {
		*dst = ""
		return true
	}
	if body[s.pos] != '{' {
		return false
	}
	var url string
	done, ok := s.openContainer('}')
	for ok && !done {
		var key []byte
		if key, ok = s.objectKey(); !ok {
			return false
		}
		if string(key) == reqcommon.FieldURL {
			switch {
			case body[s.pos] == '"':
				if url, ok = s.scanMediaString(); !ok {
					return false
				}
			case s.consumeNull():
				url = ""
			default:
				return false
			}
		} else if !s.skipValue(6) {
			return false
		}
		done, ok = s.nextItem('}')
	}
	if !ok {
		return false
	}
	*dst = url
	return true
}

func (s *chatScanner) scanInputAudioField(audio *request.AudioBlock) bool {
	body := s.data
	if s.consumeNull() {
		*audio = request.AudioBlock{}
		return true
	}
	if body[s.pos] != '{' {
		return false
	}
	// Duplicate "input_audio" keys in one block merge fields in json/v2; fall
	// back rather than duplicating merge semantics here.
	if audio.Data != "" || audio.Format != "" {
		return false
	}
	done, ok := s.openContainer('}')
	for ok && !done {
		var key []byte
		if key, ok = s.objectKey(); !ok {
			return false
		}
		switch string(key) {
		case reqcommon.FieldData:
			switch {
			case body[s.pos] == '"':
				if audio.Data, ok = s.scanMediaString(); !ok {
					return false
				}
			case s.consumeNull():
				audio.Data = ""
			default:
				return false
			}

		case "format":
			switch {
			case body[s.pos] == '"':
				if audio.Format, ok = s.scanCopiedString(); !ok {
					return false
				}
			case s.consumeNull():
				audio.Format = ""
			default:
				return false
			}

		default:
			if !s.skipValue(6) {
				return false
			}
		}
		done, ok = s.nextItem('}')
	}
	return ok
}

func (s *chatScanner) scanStringArray() ([]string, bool) {
	done, ok := s.openContainer(']')
	if !ok {
		return nil, false
	}
	if done {
		return []string{}, true
	}
	strs := make([]string, 0, 2)
	for !done {
		switch {
		case s.data[s.pos] == '"':
			str, ok := s.scanCopiedString()
			if !ok {
				return nil, false
			}
			strs = append(strs, str)
		case s.consumeNull():
			strs = append(strs, "")
		default:
			return nil, false
		}
		if done, ok = s.nextItem(']'); !ok {
			return nil, false
		}
	}
	return strs, true
}

// scanMediaString decodes the string at s.pos with decodeMediaString.
func (s *chatScanner) scanMediaString() (string, bool) {
	end, plain, ok := reqcommon.ScanJSONString(s.data, s.pos)
	if !ok {
		return "", false
	}
	quoted := s.data[s.pos:end:end]
	s.pos = end
	return decodeMediaString(quoted, plain), true
}

func (s *chatScanner) scanCopiedString() (string, bool) {
	end, plain, ok := reqcommon.ScanJSONString(s.data, s.pos)
	if !ok {
		return "", false
	}
	quoted := s.data[s.pos:end:end]
	s.pos = end
	return reqcommon.DecodeValidJSONString(quoted, plain), true
}

func (s *chatScanner) scanRoleString() (string, bool) {
	end, plain, ok := reqcommon.ScanJSONString(s.data, s.pos)
	if !ok {
		return "", false
	}
	quoted := s.data[s.pos:end:end]
	s.pos = end
	if plain {
		switch string(quoted[1 : len(quoted)-1]) {
		case reqcommon.RoleUser:
			return reqcommon.RoleUser, true
		case reqcommon.RoleAssistant:
			return reqcommon.RoleAssistant, true
		case reqcommon.RoleSystem:
			return reqcommon.RoleSystem, true
		case "tool":
			return "tool", true
		case "developer":
			return "developer", true
		}
	}
	return reqcommon.DecodeValidJSONString(quoted, plain), true
}

func (s *chatScanner) scanPartTypeString() (string, bool) {
	end, plain, ok := reqcommon.ScanJSONString(s.data, s.pos)
	if !ok {
		return "", false
	}
	quoted := s.data[s.pos:end:end]
	s.pos = end
	if plain {
		switch string(quoted[1 : len(quoted)-1]) {
		case reqcommon.PartTypeText:
			return reqcommon.PartTypeText, true
		case reqcommon.PartTypeImageURL:
			return reqcommon.PartTypeImageURL, true
		case reqcommon.PartTypeAudioURL:
			return reqcommon.PartTypeAudioURL, true
		case reqcommon.PartTypeVideoURL:
			return reqcommon.PartTypeVideoURL, true
		case reqcommon.PartTypeInputAudio:
			return reqcommon.PartTypeInputAudio, true
		}
	}
	return reqcommon.DecodeValidJSONString(quoted, plain), true
}

func (s *chatScanner) scanBoolOrNull() (val bool, isNull bool, ok bool) {
	body := s.data
	switch body[s.pos] {
	case 't':
		if s.pos+4 <= len(body) && string(body[s.pos:s.pos+4]) == "true" {
			s.pos += 4
			return true, false, true
		}
	case 'f':
		if s.pos+5 <= len(body) && string(body[s.pos:s.pos+5]) == "false" {
			s.pos += 5
			return false, false, true
		}
	case 'n':
		if s.pos+4 <= len(body) && string(body[s.pos:s.pos+4]) == "null" {
			s.pos += 4
			return false, true, true
		}
	}
	return false, false, false
}

func (s *chatScanner) consumeNull() bool {
	if s.pos+4 <= len(s.data) && string(s.data[s.pos:s.pos+4]) == "null" {
		s.pos += 4
		return true
	}
	return false
}

func internEnvelopeKey(key []byte) string {
	switch string(key) {
	case reqcommon.FieldModel:
		return reqcommon.FieldModel
	case reqcommon.FieldStream:
		return reqcommon.FieldStream
	case reqcommon.FieldStreamOptions:
		return reqcommon.FieldStreamOptions
	case reqcommon.FieldMaxTokens:
		return reqcommon.FieldMaxTokens
	case reqcommon.FieldMaxCompletionTokens:
		return reqcommon.FieldMaxCompletionTokens
	case reqcommon.FieldTruncatePromptTokens:
		return reqcommon.FieldTruncatePromptTokens
	case reqcommon.FieldPrompt:
		return reqcommon.FieldPrompt
	case "temperature":
		return "temperature"
	case "top_p":
		return "top_p"
	case "n":
		return "n"
	case "stop":
		return "stop"
	case "seed":
		return "seed"
	case "user":
		return "user"
	case "tool_choice":
		return "tool_choice"
	case "response_format":
		return "response_format"
	case "presence_penalty":
		return "presence_penalty"
	case "frequency_penalty":
		return "frequency_penalty"
	case "logprobs":
		return "logprobs"
	case "top_logprobs":
		return "top_logprobs"
	case "parallel_tool_calls":
		return "parallel_tool_calls"
	default:
		return string(key)
	}
}
