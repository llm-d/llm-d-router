/*
Copyright 2026 The Kubernetes Authors.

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

package parserutil

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"slices"
	"unicode/utf8"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
)

var ErrTrailingData = errors.New("unexpected trailing data after JSON value")

// ParseRenderRequest reads only the envelope required for model routing.
func ParseRenderRequest(data []byte) (*fwkrh.ParseResult, error) {
	payload, err := UnmarshalEnvelope(data, "prompt", "system")
	if err != nil {
		return nil, err
	}
	model, _ := payload["model"].(string)
	return &fwkrh.ParseResult{
		Body:                   &fwkrequest.InferenceRequestBody{Payload: fwkrequest.PayloadMap(payload), RawBody: data, Model: model, RenderRequest: true},
		SkipResponseProcessing: true,
	}, nil
}

// maxJSONNestingDepth matches encoding/json's nesting limit so the single-pass
// scanner rejects deeply nested inputs on the same boundary as json.Unmarshal.
const maxJSONNestingDepth = 10000

// UnmarshalEnvelope keeps objects, arrays, and rawFields opaque so routing
// metadata edits cannot round-trip content through Go values. The json.RawMessage
// values can share memory with data, so callers must not modify them in place; to
// change a value, replace it.
func UnmarshalEnvelope(data []byte, rawFields ...string) (map[string]any, error) {
	if start := skipSpace(data, 0); start < len(data) && data[start] == '{' {
		result := make(map[string]any)
		ok := scanObject(data, start, func(key string, raw []byte, plainASCII bool) {
			if raw[0] == '{' || raw[0] == '[' || slices.Contains(rawFields, key) {
				result[key] = json.RawMessage(raw)
				return
			}
			result[key] = decodeValidScalar(raw, plainASCII)
		})
		if ok {
			return result, nil
		}
	}

	var fields map[string]json.RawMessage
	if err := json.Unmarshal(data, &fields); err != nil {
		if fallbackErr := Unmarshal(data, &fields); fallbackErr != nil {
			return nil, fallbackErr
		}
	}
	fallback := make(map[string]any, len(fields))
	for key, raw := range fields {
		if raw[0] == '{' || raw[0] == '[' || slices.Contains(rawFields, key) {
			fallback[key] = raw
			continue
		}
		var value any
		decode := Unmarshal
		if raw[0] == '"' {
			decode = json.Unmarshal
		}
		if err := decode(raw, &value); err != nil {
			return nil, err
		}
		fallback[key] = value
	}
	return fallback, nil
}

// decodeValidScalar decodes a validated JSON scalar token (string, boolean,
// null, or number) without constructing a json.Decoder per field.
func decodeValidScalar(raw []byte, plainASCII bool) any {
	switch raw[0] {
	case '"':
		return decodeValidString(raw, plainASCII)
	case 't':
		return true
	case 'f':
		return false
	case 'n':
		return nil
	default:
		return json.Number(raw)
	}
}

// ObjectField returns payload[key] as a JSON object. UnmarshalEnvelope keeps
// object fields as json.RawMessage, so such a value is decoded with Unmarshal;
// a caller that edits the result must store it back under key.
func ObjectField(payload map[string]any, key string) (map[string]any, bool) {
	switch value := payload[key].(type) {
	case map[string]any:
		return value, true
	case json.RawMessage:
		var decoded map[string]any
		if err := Unmarshal(value, &decoded); err == nil && decoded != nil {
			return decoded, true
		}
	}
	return nil, false
}

// splitObject returns the members of a valid JSON object as slices of data, so the
// envelope does not copy message content. Each slice has its capacity capped at its
// length, so an append cannot write into data. It reports false for invalid JSON and
// for any top-level value that is not an object; json.Unmarshal handles those.
func splitObject(data []byte) (map[string]json.RawMessage, bool) {
	start := skipSpace(data, 0)
	if start >= len(data) || data[start] != '{' {
		return nil, false
	}
	fields := make(map[string]json.RawMessage)
	if !scanObject(data, start, func(key string, raw []byte, _ bool) {
		fields[key] = json.RawMessage(raw)
	}) {
		return nil, false
	}
	return fields, true
}

// scanObject validates data as a single RFC 8259 JSON object starting at start
// (which must point to '{') in one pass and calls visit for each top-level member
// with a capacity-capped slice of data. When data is invalid, it returns false and
// the caller must discard any partial fields visited before the failure.
func scanObject(data []byte, start int, visit func(key string, raw []byte, plainASCII bool)) bool {
	if start >= len(data) || data[start] != '{' {
		return false
	}
	i := skipSpace(data, start+1)
	if i >= len(data) {
		return false
	}
	if data[i] == '}' {
		return skipSpace(data, i+1) == len(data)
	}
	for {
		keyEnd, keyPlain, ok := scanString(data, i)
		if !ok {
			return false
		}
		key := decodeValidString(data[i:keyEnd], keyPlain)
		i = skipSpace(data, keyEnd)
		if i >= len(data) || data[i] != ':' {
			return false
		}
		i = skipSpace(data, i+1)
		valueEnd, valPlain, ok := scanValue(data, i)
		if !ok {
			return false
		}
		visit(key, data[i:valueEnd:valueEnd], valPlain)
		i = skipSpace(data, valueEnd)
		if i >= len(data) {
			return false
		}
		if data[i] == '}' {
			return skipSpace(data, i+1) == len(data)
		}
		if data[i] != ',' {
			return false
		}
		i = skipSpace(data, i+1)
	}
}

// VisitArrayElements invokes fn with each element of a JSON array as a
// zero-copy slice of data, with capacity capped at its length. Data must be a
// valid JSON array (for example, a raw field slice from UnmarshalEnvelope). It
// returns false when data does not have valid array framing; a non-nil error
// from fn stops iteration and is returned unchanged.
func VisitArrayElements(data []byte, fn func(elem json.RawMessage) error) (bool, error) {
	i := skipSpace(data, 0)
	if i >= len(data) || data[i] != '[' {
		return false, nil
	}
	i = skipSpace(data, i+1)
	if i >= len(data) {
		return false, nil
	}
	if data[i] == ']' {
		return skipSpace(data, i+1) == len(data), nil
	}
	for i < len(data) {
		end, _, ok := scanValue(data, i)
		if !ok {
			return false, nil
		}
		if err := fn(json.RawMessage(data[i:end:end])); err != nil {
			return true, err
		}
		i = skipSpace(data, end)
		if i >= len(data) {
			return false, nil
		}
		switch data[i] {
		case ']':
			return skipSpace(data, i+1) == len(data), nil
		case ',':
			i = skipSpace(data, i+1)
		default:
			return false, nil
		}
	}
	return false, nil
}

// decodeValidString decodes a validated quoted JSON string. Plain ASCII without
// escapes returns directly; any escape or non-ASCII byte goes through
// json.Unmarshal so escape decoding and invalid UTF-8 replacement match stdlib.
func decodeValidString(quoted []byte, plainASCII bool) string {
	if plainASCII {
		return string(quoted[1 : len(quoted)-1])
	}
	var s string
	_ = json.Unmarshal(quoted, &s)
	return s
}

func skipSpace(data []byte, i int) int {
	for i < len(data) {
		switch data[i] {
		case ' ', '\t', '\n', '\r':
			i++
		default:
			return i
		}
	}
	return i
}

func isHexDigit(c byte) bool {
	return ('0' <= c && c <= '9') || ('a' <= c && c <= 'f') || ('A' <= c && c <= 'F')
}

// scanString validates a JSON string starting at i and returns the index after
// its closing quote. plainASCII is true when every byte inside the quotes is
// unescaped ASCII (< utf8.RuneSelf and not '\'). Raw bytes >= 0x80 are accepted
// to match encoding/json.
func scanString(data []byte, i int) (int, bool, bool) {
	if i >= len(data) || data[i] != '"' {
		return 0, false, false
	}
	i++
	plainASCII := true
	for i < len(data) {
		c := data[i]
		if c >= 0x20 && c < utf8.RuneSelf && c != '"' && c != '\\' {
			i++
			continue
		}
		if c == '"' {
			return i + 1, plainASCII, true
		}
		if c >= utf8.RuneSelf {
			plainASCII = false
			i++
			continue
		}
		if c < 0x20 {
			return 0, false, false
		}
		// c == '\\'
		plainASCII = false
		i++
		if i >= len(data) {
			return 0, false, false
		}
		switch data[i] {
		case '"', '\\', '/', 'b', 'f', 'n', 'r', 't':
			i++
		case 'u':
			if i+4 >= len(data) ||
				!isHexDigit(data[i+1]) || !isHexDigit(data[i+2]) ||
				!isHexDigit(data[i+3]) || !isHexDigit(data[i+4]) {
				return 0, false, false
			}
			i += 5
		default:
			return 0, false, false
		}
	}
	return 0, false, false
}

// scanValue validates one RFC 8259 JSON value starting at i and returns the
// index immediately after it. For string values, plainASCII reports whether the
// string contains only unescaped ASCII bytes.
func scanValue(data []byte, i int) (int, bool, bool) {
	if i >= len(data) {
		return 0, false, false
	}
	switch data[i] {
	case '"':
		return scanString(data, i)
	case '{', '[':
		end, ok := scanContainer(data, i)
		return end, false, ok
	default:
		end, ok := scanPrimitive(data, i)
		return end, false, ok
	}
}

// scanObjectKeyColon validates a JSON object key and its trailing ':' starting
// at i, returning the index of the first non-whitespace byte of the value.
func scanObjectKeyColon(data []byte, i int) (int, bool) {
	var ok bool
	i, _, ok = scanString(data, i)
	if !ok {
		return 0, false
	}
	i = skipSpace(data, i)
	if i >= len(data) || data[i] != ':' {
		return 0, false
	}
	return skipSpace(data, i+1), true
}

// scanPrimitive validates a JSON boolean, null, or number starting at i.
func scanPrimitive(data []byte, i int) (int, bool) {
	switch data[i] {
	case 't':
		if i+4 <= len(data) && string(data[i:i+4]) == "true" {
			return i + 4, true
		}
		return 0, false
	case 'f':
		if i+5 <= len(data) && string(data[i:i+5]) == "false" {
			return i + 5, true
		}
		return 0, false
	case 'n':
		if i+4 <= len(data) && string(data[i:i+4]) == "null" {
			return i + 4, true
		}
		return 0, false
	default:
		return scanNumber(data, i)
	}
}

// scanContainer validates a nested JSON object or array starting at i using an
// explicit stack instead of recursion so deep payloads cannot grow the goroutine
// stack. The caller (scanObject) already occupies nesting depth 1.
func scanContainer(data []byte, i int) (int, bool) {
	var stackBuf [64]byte
	stack := stackBuf[:0]

	for {
		if i >= len(data) {
			return 0, false
		}
		switch data[i] {
		case '{':
			if len(stack)+2 > maxJSONNestingDepth {
				return 0, false
			}
			i = skipSpace(data, i+1)
			if i >= len(data) {
				return 0, false
			}
			if data[i] == '}' {
				i++
				break
			}
			stack = append(stack, '{')
			var ok bool
			i, ok = scanObjectKeyColon(data, i)
			if !ok {
				return 0, false
			}
			continue
		case '[':
			if len(stack)+2 > maxJSONNestingDepth {
				return 0, false
			}
			i = skipSpace(data, i+1)
			if i >= len(data) {
				return 0, false
			}
			if data[i] == ']' {
				i++
				break
			}
			stack = append(stack, '[')
			continue
		case '"':
			var ok bool
			i, _, ok = scanString(data, i)
			if !ok {
				return 0, false
			}
		default:
			var ok bool
			i, ok = scanPrimitive(data, i)
			if !ok {
				return 0, false
			}
		}

		// Close any finished containers, then advance past ',' to the next value.
		for {
			if len(stack) == 0 {
				return i, true
			}
			i = skipSpace(data, i)
			if i >= len(data) {
				return 0, false
			}
			if stack[len(stack)-1] == '{' {
				if data[i] == '}' {
					stack = stack[:len(stack)-1]
					i++
					continue
				}
				if data[i] != ',' {
					return 0, false
				}
				var ok bool
				i, ok = scanObjectKeyColon(data, skipSpace(data, i+1))
				if !ok {
					return 0, false
				}
				break
			}
			if data[i] == ']' {
				stack = stack[:len(stack)-1]
				i++
				continue
			}
			if data[i] != ',' {
				return 0, false
			}
			i = skipSpace(data, i+1)
			break
		}
	}
}

// scanNumber validates an RFC 8259 JSON number starting at i.
func scanNumber(data []byte, i int) (int, bool) {
	if i < len(data) && data[i] == '-' {
		i++
	}
	if i >= len(data) {
		return 0, false
	}
	switch {
	case data[i] == '0':
		i++
	case '1' <= data[i] && data[i] <= '9':
		i++
		for i < len(data) && '0' <= data[i] && data[i] <= '9' {
			i++
		}
	default:
		return 0, false
	}
	if i < len(data) && data[i] == '.' {
		i++
		if i >= len(data) || data[i] < '0' || data[i] > '9' {
			return 0, false
		}
		for i < len(data) && '0' <= data[i] && data[i] <= '9' {
			i++
		}
	}
	if i < len(data) && (data[i] == 'e' || data[i] == 'E') {
		i++
		if i < len(data) && (data[i] == '+' || data[i] == '-') {
			i++
		}
		if i >= len(data) || data[i] < '0' || data[i] > '9' {
			return 0, false
		}
		for i < len(data) && '0' <= data[i] && data[i] <= '9' {
			i++
		}
	}
	return i, true
}

// Unmarshal decodes one JSON value, preserves numbers as json.Number, and rejects trailing data.
func Unmarshal(data []byte, v any) error {
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.UseNumber()
	if err := decoder.Decode(v); err != nil {
		return err
	}
	switch err := decoder.Decode(&struct{}{}); {
	case errors.Is(err, io.EOF):
		return nil
	case err == nil:
		return ErrTrailingData
	default:
		return fmt.Errorf("%w: %v", ErrTrailingData, err)
	}
}

// UnmarshalMapWithRawField decodes a JSON object while preserving one field's
// original JSON representation. All other numbers are preserved as json.Number.
func UnmarshalMapWithRawField(data []byte, rawField string) (map[string]any, error) {
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(data, &fields); err != nil {
		if fallbackErr := Unmarshal(data, &fields); fallbackErr != nil {
			return nil, fallbackErr
		}
	}

	result := make(map[string]any, len(fields))
	for key, raw := range fields {
		if key == rawField {
			result[key] = raw
			continue
		}

		var value any
		if err := Unmarshal(raw, &value); err != nil {
			return nil, err
		}
		result[key] = value
	}
	return result, nil
}
