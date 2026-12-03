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

// Fields of an error frame a model server streams after its 200 headers. The
// vLLM and SGLang chat, completions, and generate streams send the OpenAI
// envelope, an error object holding the HTTP status as code, and then [DONE].
// The Responses API's error event and the Anthropic Messages error event carry
// type "error" instead.
const (
	sseEventTypeError = "error"
	sseFieldError     = "error"
	sseFieldCode      = "code"
)

// SSEIsErrorFrame reports whether a decoded data frame is a streamed error
// rather than a piece of the reply.
func SSEIsErrorFrame(frame map[string]any) bool {
	if frame[FieldType] == sseEventTypeError {
		return true
	}
	_, ok := frame[sseFieldError].(map[string]any)
	return ok
}

// SSEErrorStatus returns the HTTP status a streamed error frame names: the
// OpenAI envelope's numeric code, or the status of an Anthropic error type. A
// frame naming neither (a Responses error event's code is a string such as
// server_error) is a server error.
func SSEErrorStatus(frame map[string]any) int {
	errObj, ok := frame[sseFieldError].(map[string]any)
	if !ok {
		return http.StatusInternalServerError
	}
	if code, ok := errObj[sseFieldCode].(float64); ok && code == math.Trunc(code) &&
		code >= http.StatusBadRequest && code <= 599 {
		return int(code)
	}
	if errType, ok := errObj[FieldType].(string); ok {
		return AnthropicErrorStatus(errType)
	}
	return http.StatusInternalServerError
}

// sseErrorKey is the quoted name every error frame carries, as the error
// object's key or the error event's type value.
var sseErrorKey = []byte(`"` + sseFieldError + `"`)

// SSEPayloadErrorStatus returns the SSEErrorStatus of a data payload that is
// an error frame, and 0 for any other payload. Every error frame holds the
// quoted word error, so only such a payload is decoded; generated text cannot
// hold it, because string values escape their quotes.
func SSEPayloadErrorStatus(payload []byte) int {
	if !bytes.Contains(payload, sseErrorKey) {
		return 0
	}
	var frame map[string]any
	if err := json.Unmarshal(payload, &frame); err != nil || !SSEIsErrorFrame(frame) {
		return 0
	}
	return SSEErrorStatus(frame)
}
