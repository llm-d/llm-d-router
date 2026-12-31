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

package request

import (
	"bytes"
	"encoding/json"
	"math"
	"net/http"
	"strings"
)

// sseDataField is the SSE data field name. SSEDataPrefix is the wire form
// servers emit, with the one optional space the spec allows after the colon.
var sseDataField = []byte(strings.TrimSuffix(SSEDataPrefix, " "))

// IsEventStream reports whether a content-type header value is text/event-stream.
func IsEventStream(contentType string) bool {
	mediaType, _, _ := strings.Cut(contentType, ";")
	return strings.EqualFold(strings.TrimSpace(mediaType), MediaTypeEventStream)
}

// SSEDataPayload cuts the data-field prefix off one SSE line, reporting the
// payload. The spec names the field "data:" followed by one optional space, so
// both the wire form and a spaceless "data:" read; any other line, including
// another field whose name starts with data, reports false. The payload may be
// empty: a data line with nothing after the prefix is still a data line. The
// line carries no line ending; a caller that splits a stream strips it.
func SSEDataPayload(line []byte) ([]byte, bool) {
	payload, ok := bytes.CutPrefix(line, sseDataField)
	if !ok {
		return nil, false
	}
	return bytes.TrimPrefix(payload, []byte{' '}), true
}

// SSEIsDone reports whether a data payload is the [DONE] terminator that ends
// an OpenAI-compatible stream, tolerating the padding a server may emit.
func SSEIsDone(payload []byte) bool {
	return bytes.Equal(bytes.TrimSpace(payload), []byte(SSEDoneMarker))
}

// CountSSEDataEvents counts the data lines in chunk, excluding the [DONE]
// terminator. Lines end in "\n", with an optional "\r" before it. An event
// split across two chunks is counted with the half that carries the prefix; a
// split inside the prefix drops the event and a split inside the terminator
// counts it, both a one-event error.
func CountSSEDataEvents(chunk []byte) int {
	count := 0
	for line := range bytes.SplitSeq(chunk, []byte("\n")) {
		payload, ok := SSEDataPayload(bytes.TrimSuffix(line, []byte("\r")))
		if ok && !SSEIsDone(payload) {
			count++
		}
	}
	return count
}

// IsResponsesTerminalEvent reports whether a Responses API stream event ends
// the stream and carries the final response. The in-progress snapshots carry a
// usage field too, with no final counts.
func IsResponsesTerminalEvent(eventType string) bool {
	switch eventType {
	case ResponsesEventCompleted, ResponsesEventIncomplete, ResponsesEventFailed:
		return true
	default:
		return false
	}
}

// An error frame a model server streams after its 200 headers takes one of two
// forms. The vLLM and SGLang chat, completions, and generate streams send the
// OpenAI envelope, an error object holding the HTTP status as code, and then
// [DONE]. The Responses API's error event and the Anthropic Messages error
// event carry type "error" instead.
var (
	sseErrorName = []byte(`"error"`)
	sseAbortName = []byte(`"abort"`)
	sseTypeName  = []byte(`"type"`)
)

// jsonSpace is the whitespace JSON allows between tokens.
const jsonSpace = " \t\r\n"

type sseErrorFrame struct {
	Type  json.RawMessage `json:"type"`
	Error json.RawMessage `json:"error"`
}

type sseErrorObject struct {
	Type any `json:"type"`
	Code any `json:"code"`
}

// sseMayHoldErrorFrame reports whether data holds the name error as a key
// whose value is an object or as the value of a type key. Only such data is
// decoded: a generated token reads "content":"error" and a Responses lifecycle
// event reads "error":null, and neither matches.
func sseMayHoldErrorFrame(data []byte) bool {
	for off := 0; ; {
		i := bytes.Index(data[off:], sseErrorName)
		if i < 0 {
			return false
		}
		start := off + i
		off = start + len(sseErrorName)
		if rest := bytes.TrimLeft(data[off:], jsonSpace); len(rest) > 0 && rest[0] == ':' {
			if value := bytes.TrimLeft(rest[1:], jsonSpace); len(value) > 0 && value[0] == '{' {
				return true
			}
			continue
		}
		if key, ok := bytes.CutSuffix(bytes.TrimRight(data[:start], jsonSpace), []byte{':'}); ok &&
			bytes.HasSuffix(bytes.TrimRight(key, jsonSpace), sseTypeName) {
			return true
		}
	}
}

// SSEPayloadErrorStatus returns the HTTP status that a data payload naming a
// streamed error reports, and 0 for any other payload. The status is the
// OpenAI envelope's numeric code when it is a 4xx or 5xx, else the status of
// an Anthropic error type, else 500: a Responses error event's code is a
// string such as server_error.
func SSEPayloadErrorStatus(payload []byte) int {
	if !sseMayHoldErrorFrame(payload) {
		return 0
	}
	var frame sseErrorFrame
	if err := json.Unmarshal(payload, &frame); err != nil {
		return 0
	}
	if !bytes.HasPrefix(frame.Error, []byte{'{'}) {
		if bytes.Equal(frame.Type, sseErrorName) {
			return http.StatusInternalServerError
		}
		return 0
	}
	var errObj sseErrorObject
	if err := json.Unmarshal(frame.Error, &errObj); err != nil {
		return http.StatusInternalServerError
	}
	if code, ok := errObj.Code.(float64); ok && code == math.Trunc(code) &&
		code >= http.StatusBadRequest && code <= 599 {
		return int(code)
	}
	if errType, ok := errObj.Type.(string); ok {
		return AnthropicErrorStatus(errType)
	}
	return http.StatusInternalServerError
}

// SSEChunkErrorStatus returns the SSEPayloadErrorStatus of the first data line
// in a chunk of whole SSE lines that names an error, and 0 when none does.
func SSEChunkErrorStatus(chunk []byte) int {
	if !sseMayHoldErrorFrame(chunk) {
		return 0
	}
	for len(chunk) > 0 {
		line, rest, _ := bytes.Cut(chunk, []byte{'\n'})
		chunk = rest
		if payload, ok := SSEDataPayload(bytes.TrimSuffix(line, []byte{'\r'})); ok {
			if status := SSEPayloadErrorStatus(payload); status != 0 {
				return status
			}
		}
	}
	return 0
}

// SSEOpening follows the start of an event stream, chunk by chunk, until the
// stream holds content: a line that is not a comment line, a blank line, or a
// line of an opening event. A comment line starts with a colon. An opening
// event is one that sseOpeningEvents names. The zero value is at the start of a
// stream.
type SSEOpening struct {
	state sseOpeningState
	// A line in state sseOpeningInName starts with the first matched bytes of
	// sseOpeningEvents[event].
	event   uint8
	matched uint8
}

type sseOpeningState uint8

const (
	sseOpeningLineStart sseOpeningState = iota
	sseOpeningInComment
	sseOpeningInName
	sseOpeningInEvent
	sseOpeningEventLineStart
	sseOpeningEventAfterCR
	sseOpeningContent
)

// sseOpeningEvents are the lines that name an opening event. vLLM and SGLang
// open a streamed Responses API reply with response.created and
// response.in_progress when they accept the request, before it has output.
var sseOpeningEvents = [...]string{
	"event: " + ResponsesEventCreated, "event:" + ResponsesEventCreated,
	"event: " + ResponsesEventQueued, "event:" + ResponsesEventQueued,
	"event: " + ResponsesEventInProgress, "event:" + ResponsesEventInProgress,
}

// sseLineBreaks are the bytes that end an SSE line: CR, LF, or both as CRLF.
const sseLineBreaks = "\r\n"

// BeforeContent adds the next chunk of the stream, which can end at any byte,
// and reports whether the stream still holds no content. A line is classified
// by its first bytes, so the check holds for a line that the response parsing
// drops for its size.
func (o *SSEOpening) BeforeContent(chunk []byte) bool {
	for len(chunk) > 0 && o.state != sseOpeningContent {
		switch o.state {
		case sseOpeningLineStart:
			// The LF of a CRLF reads as a blank line, which changes nothing here.
			chunk = bytes.TrimLeft(chunk, sseLineBreaks)
			switch {
			case len(chunk) == 0:
			case chunk[0] == ':':
				o.state = sseOpeningInComment
			default:
				o.state, o.matched = sseOpeningInName, 0
			}
		case sseOpeningInComment:
			end := bytes.IndexAny(chunk, sseLineBreaks)
			if end < 0 {
				return true
			}
			chunk = chunk[end:]
			o.state = sseOpeningLineStart
		case sseOpeningInName:
			switch {
			case o.matchName(chunk[0]):
				chunk = chunk[1:]
			case int(o.matched) == len(sseOpeningEvents[o.event]) && strings.IndexByte(sseLineBreaks, chunk[0]) >= 0:
				o.state = sseOpeningInEvent
			default:
				o.state = sseOpeningContent
			}
		case sseOpeningInEvent:
			end := bytes.IndexAny(chunk, sseLineBreaks)
			if end < 0 {
				return true
			}
			o.state = sseOpeningEventLineStart
			if chunk[end] == '\r' {
				o.state = sseOpeningEventAfterCR
			}
			chunk = chunk[end+1:]
		case sseOpeningEventAfterCR:
			// The LF of a CRLF is not the blank line that ends the event.
			chunk = bytes.TrimPrefix(chunk, []byte{'\n'})
			o.state = sseOpeningEventLineStart
		case sseOpeningEventLineStart:
			o.state = sseOpeningInEvent
			if strings.IndexByte(sseLineBreaks, chunk[0]) >= 0 {
				o.state = sseOpeningLineStart
			}
		}
	}
	return o.state != sseOpeningContent
}

// matchName reports whether c is the next byte of a line of sseOpeningEvents
// that starts with the bytes matched so far, and adds it to them.
func (o *SSEOpening) matchName(c byte) bool {
	matched := sseOpeningEvents[o.event][:o.matched]
	for i, line := range sseOpeningEvents {
		if rest, ok := strings.CutPrefix(line, matched); ok && rest != "" && rest[0] == c {
			o.event, o.matched = uint8(i), o.matched+1 //#nosec G115 -- an index of the fixed table
			return true
		}
	}
	return false
}

// sglangGenerateChunk is how an SGLang /generate stream chunk reports the end
// of a request. Only a batched request (n > 1, a list of prompts) sets Index.
type sglangGenerateChunk struct {
	Index    *int `json:"index"`
	MetaInfo struct {
		FinishReason struct {
			Type       string `json:"type"`
			StatusCode int    `json:"status_code"`
		} `json:"finish_reason"`
	} `json:"meta_info"`
}

// SGLangGenerateAbortStatus returns the HTTP status of the first data line in a
// chunk of whole SSE lines that reports an aborted SGLang /generate request,
// and 0 when none does. SGLang's /generate stream reports a request its
// scheduler aborted in a chunk of the usual shape, whose
// meta_info.finish_reason has type "abort" and the HTTP status as status_code.
// SGLang answers the same abort without streaming with that status when it is
// a 4xx or 5xx; an abort with no such status is not an error. The chunks of a
// batched request report 0: its other samples still stream to the end.
func SGLangGenerateAbortStatus(chunk []byte) int {
	if !bytes.Contains(chunk, sseAbortName) {
		return 0
	}
	for len(chunk) > 0 {
		line, rest, _ := bytes.Cut(chunk, []byte{'\n'})
		chunk = rest
		payload, ok := SSEDataPayload(bytes.TrimSuffix(line, []byte{'\r'}))
		if !ok || !bytes.Contains(payload, sseAbortName) {
			continue
		}
		var data sglangGenerateChunk
		if err := json.Unmarshal(payload, &data); err != nil {
			continue
		}
		reason := data.MetaInfo.FinishReason
		if data.Index == nil && reason.Type == "abort" &&
			reason.StatusCode >= http.StatusBadRequest && reason.StatusCode <= 599 {
			return reason.StatusCode
		}
	}
	return 0
}
