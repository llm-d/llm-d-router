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

package request

import (
	"encoding/json"
	"unicode/utf8"
)

// maxJSONNestingDepth matches encoding/json's nesting limit so the single-pass
// scanner rejects deeply nested inputs on the same boundary as json.Unmarshal.
const maxJSONNestingDepth = 10000

// VisitJSONObject validates data as a single RFC 8259 JSON object in one pass
// and invokes fn for each top-level member. Each raw value aliases data with
// capacity capped at its length, so an append cannot overwrite adjacent bytes
// in data. For string values, plainASCII reports whether every byte inside the
// quotes is unescaped ASCII, which callers can pass to DecodeValidJSONString.
//
// Because validation runs during the pass, fn may run for earlier members
// before a syntax error is encountered later in data. When data is invalid or
// not a JSON object, VisitJSONObject returns (false, nil) and the caller must
// discard any partial fields visited before the failure. A non-nil error from
// fn stops iteration immediately and returns (true, err) without validating
// the remaining bytes of data.
func VisitJSONObject(data []byte, fn func(key string, raw json.RawMessage, plainASCII bool) error) (bool, error) {
	i := skipJSONSpace(data, 0)
	if i >= len(data) || data[i] != '{' {
		return false, nil
	}
	i = skipJSONSpace(data, i+1)
	if i >= len(data) {
		return false, nil
	}
	if data[i] == '}' {
		return skipJSONSpace(data, i+1) == len(data), nil
	}
	for {
		keyEnd, keyPlain, ok := scanJSONString(data, i)
		if !ok {
			return false, nil
		}
		key := DecodeValidJSONString(data[i:keyEnd], keyPlain)
		i = skipJSONSpace(data, keyEnd)
		if i >= len(data) || data[i] != ':' {
			return false, nil
		}
		i = skipJSONSpace(data, i+1)
		valueEnd, valPlain, ok := scanJSONValue(data, i)
		if !ok {
			return false, nil
		}
		if err := fn(key, json.RawMessage(data[i:valueEnd:valueEnd]), valPlain); err != nil {
			return true, err
		}
		i = skipJSONSpace(data, valueEnd)
		if i >= len(data) {
			return false, nil
		}
		if data[i] == '}' {
			return skipJSONSpace(data, i+1) == len(data), nil
		}
		if data[i] != ',' {
			return false, nil
		}
		i = skipJSONSpace(data, i+1)
	}
}

// VisitJSONArrayElements invokes fn with each element of a JSON array as a
// zero-copy slice of data, with capacity capped at its length. Data must be a
// valid JSON array (for example, a raw field slice from DecodeRequestBody or
// VisitJSONObject). It returns (false, nil) when data is not a valid JSON
// array; a non-nil error from fn stops iteration immediately and returns
// (true, err) without validating the remaining bytes of data.
func VisitJSONArrayElements(data []byte, fn func(elem json.RawMessage) error) (bool, error) {
	i := skipJSONSpace(data, 0)
	if i >= len(data) || data[i] != '[' {
		return false, nil
	}
	i = skipJSONSpace(data, i+1)
	if i >= len(data) {
		return false, nil
	}
	if data[i] == ']' {
		return skipJSONSpace(data, i+1) == len(data), nil
	}
	for i < len(data) {
		end, _, ok := scanJSONValue(data, i)
		if !ok {
			return false, nil
		}
		if err := fn(json.RawMessage(data[i:end:end])); err != nil {
			return true, err
		}
		i = skipJSONSpace(data, end)
		if i >= len(data) {
			return false, nil
		}
		switch data[i] {
		case ']':
			return skipJSONSpace(data, i+1) == len(data), nil
		case ',':
			i = skipJSONSpace(data, i+1)
		default:
			return false, nil
		}
	}
	return false, nil
}

// CountJSONObjectKeys counts the top-level members of a JSON object without
// decoding keys or values (for example, a raw field slice from
// VisitJSONObject or UnmarshalEnvelope), mirroring VisitJSONArrayElements.
// Because it scans raw members rather than building a map, duplicate keys are
// each counted. It returns (0, false) when data is not a valid JSON object.
func CountJSONObjectKeys(data []byte) (int, bool) {
	i := skipJSONSpace(data, 0)
	if i >= len(data) || data[i] != '{' {
		return 0, false
	}
	i = skipJSONSpace(data, i+1)
	if i >= len(data) {
		return 0, false
	}
	if data[i] == '}' {
		return 0, skipJSONSpace(data, i+1) == len(data)
	}
	count := 0
	for {
		valStart, ok := scanJSONObjectKeyColon(data, i)
		if !ok {
			return 0, false
		}
		end, _, ok := scanJSONValue(data, valStart)
		if !ok {
			return 0, false
		}
		count++
		i = skipJSONSpace(data, end)
		if i >= len(data) {
			return 0, false
		}
		switch data[i] {
		case '}':
			if skipJSONSpace(data, i+1) != len(data) {
				return 0, false
			}
			return count, true
		case ',':
			i = skipJSONSpace(data, i+1)
		default:
			return 0, false
		}
	}
}

// DecodeValidJSONString decodes a validated quoted JSON string. Plain ASCII
// without escapes returns directly; any escape or non-ASCII byte goes through
// json.Unmarshal so escape decoding and invalid UTF-8 replacement match stdlib.
func DecodeValidJSONString(quoted []byte, plainASCII bool) string {
	if plainASCII && len(quoted) >= 2 {
		return string(quoted[1 : len(quoted)-1])
	}
	var s string
	_ = json.Unmarshal(quoted, &s)
	return s
}

func skipJSONSpace(data []byte, i int) int {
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

// scanJSONString validates a JSON string starting at i and returns the index
// after its closing quote. plainASCII is true when every byte inside the quotes
// is unescaped ASCII (< utf8.RuneSelf and not '\'). Raw bytes >= 0x80 are
// accepted to match encoding/json.
func scanJSONString(data []byte, i int) (int, bool, bool) {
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

// scanJSONValue validates one RFC 8259 JSON value starting at i and returns the
// index immediately after it. For string values, plainASCII reports whether the
// string contains only unescaped ASCII bytes.
func scanJSONValue(data []byte, i int) (int, bool, bool) {
	if i >= len(data) {
		return 0, false, false
	}
	switch data[i] {
	case '"':
		return scanJSONString(data, i)
	case '{', '[':
		end, ok := scanJSONContainer(data, i)
		return end, false, ok
	default:
		end, ok := scanJSONPrimitive(data, i)
		return end, false, ok
	}
}

// scanJSONObjectKeyColon validates a JSON object key and its trailing ':'
// starting at i, returning the index of the first non-whitespace byte of the
// value.
func scanJSONObjectKeyColon(data []byte, i int) (int, bool) {
	var ok bool
	i, _, ok = scanJSONString(data, i)
	if !ok {
		return 0, false
	}
	i = skipJSONSpace(data, i)
	if i >= len(data) || data[i] != ':' {
		return 0, false
	}
	return skipJSONSpace(data, i+1), true
}

// scanJSONPrimitive validates a JSON boolean, null, or number starting at i.
func scanJSONPrimitive(data []byte, i int) (int, bool) {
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
		return scanJSONNumber(data, i)
	}
}

// scanJSONContainer validates a nested JSON object or array starting at i using
// an explicit stack instead of recursion so deep payloads cannot grow the
// goroutine stack. The caller (VisitJSONObject or VisitJSONArrayElements)
// already occupies nesting depth 1.
func scanJSONContainer(data []byte, i int) (int, bool) {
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
			i = skipJSONSpace(data, i+1)
			if i >= len(data) {
				return 0, false
			}
			if data[i] == '}' {
				i++
				break
			}
			stack = append(stack, '{')
			var ok bool
			i, ok = scanJSONObjectKeyColon(data, i)
			if !ok {
				return 0, false
			}
			continue
		case '[':
			if len(stack)+2 > maxJSONNestingDepth {
				return 0, false
			}
			i = skipJSONSpace(data, i+1)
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
			i, _, ok = scanJSONString(data, i)
			if !ok {
				return 0, false
			}
		default:
			var ok bool
			i, ok = scanJSONPrimitive(data, i)
			if !ok {
				return 0, false
			}
		}

		// Close any finished containers, then advance past ',' to the next value.
		for {
			if len(stack) == 0 {
				return i, true
			}
			i = skipJSONSpace(data, i)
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
				i, ok = scanJSONObjectKeyColon(data, skipJSONSpace(data, i+1))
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
			i = skipJSONSpace(data, i+1)
			break
		}
	}
}

// scanJSONNumber validates an RFC 8259 JSON number starting at i.
func scanJSONNumber(data []byte, i int) (int, bool) {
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
