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
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math/bits"
	"strings"
	"unicode/utf16"
	"unicode/utf8"
)

const (
	jsonLowBitMask    = 0x0101010101010101
	jsonHighBitMask   = 0x8080808080808080
	jsonControlMask   = 0x6060606060606060
	jsonQuoteMask     = 0x2222222222222222
	jsonBackslashMask = 0x5c5c5c5c5c5c5c5c
)

// maxJSONNestingDepth matches encoding/json's nesting limit so the single-pass
// scanner rejects deeply nested inputs on the same boundary as json.Unmarshal.
const maxJSONNestingDepth = 10000

// maxFloat64SafeDigits bounds the integer digits of a number, counted after its
// exponent is applied, that is accepted as fitting in float64 without parsing
// it. The largest float64 has 309 integer digits, so any number within the bound
// fits.
const maxFloat64SafeDigits = 300

// InternKey returns key as a string. It does not allocate for common request
// fields.
func InternKey(key []byte) string {
	switch string(key) {
	case FieldModel:
		return FieldModel
	case FieldMessages:
		return FieldMessages
	case FieldInput:
		return FieldInput
	case FieldPrompt:
		return FieldPrompt
	case FieldTools:
		return FieldTools
	case FieldToolChoice:
		return FieldToolChoice
	case FieldResponseFormat:
		return FieldResponseFormat
	case FieldStream:
		return FieldStream
	case FieldStreamOptions:
		return FieldStreamOptions
	case FieldMaxTokens:
		return FieldMaxTokens
	case FieldMaxCompletionTokens:
		return FieldMaxCompletionTokens
	case FieldTruncatePromptTokens:
		return FieldTruncatePromptTokens
	case FieldN:
		return FieldN
	case FieldCacheSalt:
		return FieldCacheSalt
	case FieldPriority:
		return FieldPriority
	case FieldLogprobs:
		return FieldLogprobs
	case FieldTopLogprobs:
		return FieldTopLogprobs
	case FieldSamplingParams:
		return FieldSamplingParams
	case FieldKVTransferParams:
		return FieldKVTransferParams
	case "temperature":
		return "temperature"
	case "top_p":
		return "top_p"
	case "stop":
		return "stop"
	case "seed":
		return "seed"
	case "user":
		return "user"
	case "presence_penalty":
		return "presence_penalty"
	case "frequency_penalty":
		return "frequency_penalty"
	case "parallel_tool_calls":
		return "parallel_tool_calls"
	// Chat completions.
	case FieldChatTemplateKwargs:
		return FieldChatTemplateKwargs
	case FieldContinueFinalMessage:
		return FieldContinueFinalMessage
	case FieldAddGenerationPrompt:
		return FieldAddGenerationPrompt
	case "chat_template":
		return "chat_template"
	case "return_assistant_tokens_mask":
		return "return_assistant_tokens_mask"
	case "modalities":
		return "modalities"
	case "documents":
		return "documents"
	// Responses.
	case FieldInstructions:
		return FieldInstructions
	case FieldMaxOutputTokens:
		return FieldMaxOutputTokens
	case FieldPreviousResponseID:
		return FieldPreviousResponseID
	case FieldConversation:
		return FieldConversation
	case FieldBackground:
		return FieldBackground
	case FieldStore:
		return FieldStore
	case "reasoning":
		return "reasoning"
	case "truncation":
		return "truncation"
	// Anthropic messages.
	case FieldSystem:
		return FieldSystem
	case FieldThinking:
		return FieldThinking
	case "top_k":
		return "top_k"
	case "stop_sequences":
		return "stop_sequences"
	case "metadata":
		return "metadata"
	case "output_config":
		return "output_config"
	// The generate APIs of vLLM and SGLang.
	case FieldText:
		return FieldText
	case FieldInputIDs:
		return FieldInputIDs
	case "token_ids":
		return "token_ids"
	case "features":
		return "features"
	default:
		return string(key)
	}
}

// FieldScanner reads the value of an object member in place of the generic
// scan, so that a caller that checks or decodes the value reads it only once.
// The value starts at index i of the scanned data. A FieldScanner returns the
// index after the value, or i to leave the value to the generic scan. It returns
// false if the value is invalid or has the wrong type. An index before i or past
// the end of the data also makes the value invalid.
type FieldScanner func(key []byte, i int) (end int, ok bool)

// VisitJSONObjectNumbers validates data as a single RFC 8259 JSON object in one
// pass and invokes fn for each top-level member. Keys are decoded and read-only.
// Plain ASCII keys and all values alias data, the values with capacity capped at
// their length, so an append cannot overwrite adjacent bytes in data. For string
// values, plainASCII reports whether every byte inside the quotes is unescaped
// ASCII, which callers can pass to DecodeValidJSONString.
//
// Because validation runs during the pass, fn may run for earlier members
// before a syntax error is encountered later in data. When data is invalid or
// not a JSON object, ok is false and the caller must discard any partial fields
// visited before the failure. A non-nil error from fn stops iteration immediately
// and is returned with ok true, without validating the remaining bytes of data.
//
// If scan is not nil, it can read values itself; when it returns false, data
// counts as invalid. plainASCII is false for the values it reads.
//
// VisitJSONObjectNumbers also reports whether every number in data, except in
// the values scan reads, is certain to fit in float64, which json.Unmarshal
// requires when it decodes into an any. The check is conservative: it fails for
// some numbers that fit, such as those with more than maxFloat64SafeDigits
// integer digits.
func VisitJSONObjectNumbers(data []byte, scan FieldScanner,
	fn func(key []byte, raw json.RawMessage, plainASCII bool) error) (ok, float64Safe bool, err error) {
	var unsafeNumber bool
	ok, err = visitJSONObject(data, scan, &unsafeNumber, fn)
	return ok, !unsafeNumber, err
}

// VisitJSONObjectBytes is VisitJSONObjectNumbers without a FieldScanner and
// without the check of the numbers.
func VisitJSONObjectBytes(data []byte, fn func(key []byte, raw json.RawMessage) error) (bool, error) {
	return visitJSONObject(data, nil, nil, func(key []byte, raw json.RawMessage, _ bool) error {
		return fn(key, raw)
	})
}

// visitJSONObject implements the exported visitors. If unsafeNumber is not nil,
// it is set to true when data holds a number that may not fit in float64.
func visitJSONObject(data []byte, scan FieldScanner, unsafeNumber *bool,
	fn func(key []byte, raw json.RawMessage, plainASCII bool) error) (bool, error) {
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
		key := data[i+1 : keyEnd-1 : keyEnd-1]
		if !keyPlain {
			key = []byte(DecodeValidJSONString(data[i:keyEnd], false))
			key = key[:len(key):len(key)]
		}
		i = skipJSONSpace(data, keyEnd)
		if i >= len(data) || data[i] != ':' {
			return false, nil
		}
		i = skipJSONSpace(data, i+1)
		if i >= len(data) {
			return false, nil
		}
		valueEnd, valPlain := i, false
		if scan != nil {
			valueEnd, ok = scan(key, i)
		}
		if ok && valueEnd == i {
			valueEnd, valPlain, ok = scanJSONValue(data, i, 1, unsafeNumber)
		}
		if !ok || valueEnd < i || valueEnd > len(data) {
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
// VisitJSONObjectNumbers). It returns (false, nil) when data is not a valid JSON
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
		end, _, ok := scanJSONValue(data, i, 1, nil)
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

// DecodeValidJSONString decodes a quoted JSON string already validated by
// ScanJSONString. Callers must pass a validated token. It does not check for
// unescaped quotes or control bytes. Invalid UTF-8 uses json.Unmarshal so
// U+FFFD replacement matches stdlib.
func DecodeValidJSONString(quoted []byte, plainASCII bool) string {
	if plainASCII && len(quoted) >= 2 {
		return string(quoted[1 : len(quoted)-1])
	}
	return decodeNonPlainJSONString(quoted)
}

func decodeNonPlainJSONString(quoted []byte) string {
	if len(quoted) >= 2 && quoted[0] == '"' && quoted[len(quoted)-1] == '"' {
		inner := quoted[1 : len(quoted)-1]
		if utf8.Valid(inner) {
			if s, ok := unescapeValidUTF8JSON(inner); ok {
				return s
			}
		}
	}
	var s string
	_ = json.Unmarshal(quoted, &s)
	return s
}

func unescapeValidUTF8JSON(inner []byte) (string, bool) {
	slash := bytes.IndexByte(inner, '\\')
	if slash < 0 {
		return string(inner), true
	}
	var b strings.Builder
	// Every JSON escape is at least as long as its UTF-8 expansion, so one
	// reservation holds the full decoded string without reallocating. When
	// len(s) > b.Cap()/2, b.String shares this buffer for a single allocation,
	// retaining b.Cap() bytes (under 2x the decoded length).
	b.Grow(len(inner))
	i := 0
	for {
		b.Write(inner[i : i+slash])
		i += slash + 1
		if i >= len(inner) {
			return "", false
		}
		switch inner[i] {
		case '"', '\\', '/':
			b.WriteByte(inner[i])
			i++
		case 'b':
			b.WriteByte('\b')
			i++
		case 'f':
			b.WriteByte('\f')
			i++
		case 'n':
			b.WriteByte('\n')
			i++
		case 'r':
			b.WriteByte('\r')
			i++
		case 't':
			b.WriteByte('\t')
			i++
		case 'u':
			r, n, ok := decodeUnicodeEscape(inner[i+1:])
			if !ok {
				return "", false
			}
			b.WriteRune(r)
			i += 1 + n
		default:
			return "", false
		}
		slash = bytes.IndexByte(inner[i:], '\\')
		if slash < 0 {
			b.Write(inner[i:])
			s := b.String()
			// Clone escape-heavy strings (such as \uXXXX-escaped CJK or dense
			// \u00XX escapes) so they do not retain over half the buffer empty.
			if len(s) <= b.Cap()/2 {
				return strings.Clone(s), true
			}
			return s, true
		}
	}
}

// decodeUnicodeEscape decodes the four hex digits following \u at the start of
// b. It returns the decoded rune, the number of bytes consumed from b (4, or 10
// when a trailing \uYYYY completes a valid UTF-16 surrogate pair), and whether
// the first four bytes of b are valid hex digits. Lone surrogates decode to
// utf8.RuneError to match encoding/json.
func decodeUnicodeEscape(b []byte) (rune, int, bool) {
	r, ok := parseHex4(b)
	if !ok {
		return 0, 0, false
	}
	if !utf16.IsSurrogate(r) {
		return r, 4, true
	}
	if len(b) >= 10 && b[4] == '\\' && b[5] == 'u' {
		if r2, ok := parseHex4(b[6:]); ok {
			if dec := utf16.DecodeRune(r, r2); dec != utf8.RuneError {
				return dec, 10, true
			}
		}
	}
	return utf8.RuneError, 4, true
}

func parseHex4(b []byte) (rune, bool) {
	if len(b) < 4 {
		return 0, false
	}
	var r rune
	for i := range 4 {
		d, ok := hexDigitValue(b[i])
		if !ok {
			return 0, false
		}
		r = r<<4 | d
	}
	return r, true
}

func hexDigitValue(c byte) (rune, bool) {
	switch {
	case '0' <= c && c <= '9':
		return rune(c - '0'), true
	case 'a' <= c && c <= 'f':
		return rune(c-'a') + 10, true
	case 'A' <= c && c <= 'F':
		return rune(c-'A') + 10, true
	default:
		return 0, false
	}
}

// SkipJSONSpace advances past RFC 8259 JSON whitespace starting at i.
func SkipJSONSpace(data []byte, i int) int {
	return skipJSONSpace(data, i)
}

// ScanJSONString validates a JSON string starting at i and returns the index
// after its closing quote, whether the string contains only unescaped ASCII
// bytes, and whether the string is valid JSON.
func ScanJSONString(data []byte, i int) (int, bool, bool) {
	return scanJSONString(data, i)
}

// ScanJSONValue validates one RFC 8259 JSON value starting at i, enforcing the
// same nesting-depth limit as encoding/json given baseDepth already-open
// containers. For string values, plainASCII reports whether the string contains
// only unescaped ASCII bytes.
func ScanJSONValue(data []byte, i int, baseDepth int) (int, bool, bool) {
	return scanJSONValue(data, i, baseDepth, nil)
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
	_, ok := hexDigitValue(c)
	return ok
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
	// SWAR fast path over the plain-ASCII prefix: scan 8 bytes at a time,
	// stopping at the exact offset of the first '"', '\\', control byte
	// (< 0x20), or non-ASCII byte (>= 0x80). The rest of the string is scanned
	// one byte at a time, so escaped or mixed text does not restart the word
	// scan after every escape or non-ASCII run.
	for i+8 <= len(data) {
		w := binary.LittleEndian.Uint64(data[i:])
		hi := w & jsonHighBitMask
		// Mask off bit 7 before adding 0x60 so no lane can carry into the
		// next byte; lanes originally >= 0x80 are already flagged in hi.
		ctl := ^((w &^ jsonHighBitMask) + jsonControlMask) & jsonHighBitMask
		xq := w ^ jsonQuoteMask
		xb := w ^ jsonBackslashMask
		special := hi | ctl | (((xq-jsonLowBitMask) & ^xq)|((xb-jsonLowBitMask) & ^xb))&jsonHighBitMask
		if special != 0 {
			i += bits.TrailingZeros64(special) >> 3
			break
		}
		i += 8
	}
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
func scanJSONValue(data []byte, i int, baseDepth int, unsafeNumber *bool) (int, bool, bool) {
	if i >= len(data) {
		return 0, false, false
	}
	switch data[i] {
	case '"':
		return scanJSONString(data, i)
	case '{', '[':
		end, ok := scanJSONContainer(data, i, baseDepth, unsafeNumber)
		return end, false, ok
	default:
		end, ok := scanJSONPrimitive(data, i, unsafeNumber)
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
func scanJSONPrimitive(data []byte, i int, unsafeNumber *bool) (int, bool) {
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
		return scanJSONNumber(data, i, unsafeNumber)
	}
}

// scanJSONContainer validates a nested JSON object or array starting at i using
// an explicit stack instead of recursion so deep payloads cannot grow the
// goroutine stack. baseDepth is the number of already-open containers outside i.
func scanJSONContainer(data []byte, i int, baseDepth int, unsafeNumber *bool) (int, bool) {
	var stackBuf [64]byte
	stack := stackBuf[:0]

	for {
		if i >= len(data) {
			return 0, false
		}
		switch data[i] {
		case '{':
			if len(stack)+baseDepth+1 > maxJSONNestingDepth {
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
			if len(stack)+baseDepth+1 > maxJSONNestingDepth {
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
			i, ok = scanJSONPrimitive(data, i, unsafeNumber)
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
func scanJSONNumber(data []byte, i int, unsafeNumber *bool) (int, bool) {
	if i < len(data) && data[i] == '-' {
		i++
	}
	if i >= len(data) {
		return 0, false
	}
	start := i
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
	digits := i - start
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
		negative := false
		if i < len(data) && (data[i] == '+' || data[i] == '-') {
			negative = data[i] == '-'
			i++
		}
		if i >= len(data) || data[i] < '0' || data[i] > '9' {
			return 0, false
		}
		exponent := 0
		for i < len(data) && '0' <= data[i] && data[i] <= '9' {
			// Stop above the bound so that a long exponent cannot overflow.
			if exponent <= maxFloat64SafeDigits {
				exponent = exponent*10 + int(data[i]-'0')
			}
			i++
		}
		if !negative {
			digits += exponent
		}
	}
	if unsafeNumber != nil && digits > maxFloat64SafeDigits {
		*unsafeNumber = true
	}
	return i, true
}
