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
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strconv"
	"unicode/utf8"
)

const (
	hexDigits = "0123456789abcdef"

	// segmentSplitThreshold is the minimum byte length of one pre-encoded field
	// value emitted as its own segment instead of copied inline. A split body
	// uses a multi-segment reader. HTTP/1.1 then writes headers separately, so
	// smaller fields are cheaper to copy inline.
	segmentSplitThreshold = 4 * 1024
)

var jsonNull = []byte("null")

// MarshalRequestBody encodes a top-level JSON request object map into a single
// contiguous byte slice. Top-level keys are emitted in sorted ascending order.
// A nil top-level map encodes as null.
//
// Values of type json.RawMessage and *json.RawMessage are spliced verbatim
// after trimming leading and trailing RFC 8259 ASCII JSON whitespace, without
// re-validating, cloning, or reformatting their contents. Callers must pass
// valid JSON in json.RawMessage fields (as produced by DecodeRequestBody or
// json.Marshal), and must not splice unvalidated bytes from upstream
// responses. Because raw values are not reformatted, internal whitespace and
// literal '<', '>', '&', U+2028, and U+2029 inside raw payloads are preserved
// as received. Nil raw values (json.RawMessage(nil), (*json.RawMessage)(nil),
// and pointers to a nil json.RawMessage) encode as null. Non-nil empty or
// RFC 8259 ASCII whitespace-only json.RawMessage values return an error.
//
// Common scalar types and []uint32 token ID slices are encoded inline into a
// pre-sized output buffer; invalid UTF-8 bytes in Go keys and string values are
// replaced with \ufffd. Composite and custom Go types fall back to
// json.Marshal.
func MarshalRequestBody(body map[string]any) ([]byte, error) {
	if body == nil {
		return []byte("null"), nil
	}
	if len(body) == 0 {
		return []byte("{}"), nil
	}

	var stackKeys [16]string
	var stackEnc [16][]byte
	var keys []string
	var enc [][]byte
	if len(body) <= len(stackKeys) {
		keys = stackKeys[:0]
		enc = stackEnc[:len(body)]
	} else {
		keys = make([]string, 0, len(body))
		enc = make([][]byte, len(body))
	}
	for k := range body {
		keys = append(keys, k)
	}
	slices.Sort(keys)

	size, _, err := prepareRequestBodyFields(body, keys, enc, nil, 0)
	if err != nil {
		return nil, err
	}
	return appendEncodedObject(make([]byte, 0, size), body, keys, enc)
}

// MarshalRequestBodySegments encodes a top-level JSON request object map into
// ordered byte segments whose concatenation is byte-identical to
// MarshalRequestBody. Pre-encoded fields (trimmed json.RawMessage values and
// json.Marshal fallback results) of at least segmentSplitThreshold bytes are
// emitted as separate segments without copying them into a contiguous buffer.
// So is a string of that length inside a []any, []map[string]any or
// map[string]any field when JSON needs no escape for it, such as the base64
// text of an inline image.
//
// Returned segments may alias json.RawMessage and string values in body.
// Callers must not mutate the raw slices while the segments are in use, and
// must never write to a segment.
func MarshalRequestBodySegments(body map[string]any) ([][]byte, error) {
	if body == nil {
		return [][]byte{[]byte("null")}, nil
	}
	if len(body) == 0 {
		return [][]byte{[]byte("{}")}, nil
	}

	var stackKeys [16]string
	var stackEnc [16][]byte
	var stackItems [16][][]byte
	var keys []string
	var enc [][]byte
	var items [][][]byte
	if len(body) <= len(stackKeys) {
		keys = stackKeys[:0]
		enc = stackEnc[:len(body)]
		items = stackItems[:len(body)]
	} else {
		keys = make([]string, 0, len(body))
		enc = make([][]byte, len(body))
		items = make([][][]byte, len(body))
	}
	for k := range body {
		keys = append(keys, k)
	}
	slices.Sort(keys)

	inlineSize, splitCount, err := prepareRequestBodyFields(body, keys, enc, items, segmentSplitThreshold)
	if err != nil {
		return nil, err
	}

	if splitCount == 0 {
		buf, err := appendEncodedObject(make([]byte, 0, inlineSize), body, keys, enc)
		if err != nil {
			return nil, err
		}
		return [][]byte{buf}, nil
	}

	buf := make([]byte, 0, inlineSize)
	segs := make([][]byte, 0, 2*splitCount+1)
	fragStart := 0
	// add copies a short value inline and makes a long one a segment.
	add := func(value []byte) {
		if len(value) < segmentSplitThreshold {
			buf = append(buf, value...)
			return
		}
		if fragStart < len(buf) {
			segs = append(segs, buf[fragStart:len(buf):len(buf)])
			fragStart = len(buf)
		}
		segs = append(segs, value)
	}
	buf = append(buf, '{')
	for i, k := range keys {
		if i > 0 {
			buf = append(buf, ',')
		}
		buf = appendJSONString(buf, k)
		buf = append(buf, ':')
		if items[i] != nil {
			for _, part := range items[i] {
				add(part)
			}
			continue
		}
		if enc[i] != nil {
			add(enc[i])
			continue
		}
		buf, err = appendInlineValue(buf, k, body[k])
		if err != nil {
			return nil, err
		}
	}
	buf = append(buf, '}')
	segs = append(segs, buf[fragStart:len(buf):len(buf)])
	return segs, nil
}

// prepareRequestBodyFields validates values, trims raw payloads, pre-marshals
// fallback fields by key position, and computes a tight capacity for the inline
// buffer. When splitThreshold > 0, pre-encoded values at or above
// splitThreshold are counted in splitCount and excluded from inlineSize. Then
// items, one slot for each key, takes the encodeItems parts of a field that
// holds a long string, and enc keeps no entry for it.
func prepareRequestBodyFields(body map[string]any, keys []string, enc [][]byte, items [][][]byte, splitThreshold int) (inlineSize, splitCount int, err error) {
	inlineSize = 1 // '{' and '}' minus one absent trailing comma
	for i, k := range keys {
		inlineSize += stringEncodedLen(k) + 2 // quoted key + ':' + ','
		switch val := body[k].(type) {
		case nil:
			inlineSize += 4
		case bool:
			inlineSize += 5
		case string:
			inlineSize += stringEncodedLen(val)
		case int, int64, int32, uint64, uint32:
			inlineSize += 20
		case float64:
			if math.IsNaN(val) || math.IsInf(val, 0) {
				return 0, 0, fmt.Errorf("marshal field %q: unsupported float value %v", k, val)
			}
			// Negative values in [1e-6, 1e-5) with 17 significant digits take 25 bytes
			// (e.g., -0.0000012345678901234567).
			inlineSize += 25
		case float32:
			if math.IsNaN(float64(val)) || math.IsInf(float64(val), 0) {
				return 0, 0, fmt.Errorf("marshal field %q: unsupported float value %v", k, val)
			}
			inlineSize += 24
		case json.Number:
			s := string(val)
			if s == "" {
				inlineSize++
			} else {
				if !isValidJSONNumber(s) {
					return 0, 0, fmt.Errorf("marshal field %q: invalid json.Number", k)
				}
				inlineSize += len(s)
			}
		case json.RawMessage:
			if val == nil {
				enc[i] = jsonNull
				inlineSize += len(jsonNull)
			} else {
				trimmed := trimJSONSpace(val)
				if len(trimmed) == 0 {
					return 0, 0, fmt.Errorf("marshal field %q: empty json.RawMessage", k)
				}
				enc[i] = trimmed
				if splitThreshold > 0 && len(trimmed) >= splitThreshold {
					splitCount++
				} else {
					inlineSize += len(trimmed)
				}
			}
		case *json.RawMessage:
			if val == nil || *val == nil {
				enc[i] = jsonNull
				inlineSize += len(jsonNull)
			} else {
				trimmed := trimJSONSpace(*val)
				if len(trimmed) == 0 {
					return 0, 0, fmt.Errorf("marshal field %q: empty json.RawMessage", k)
				}
				enc[i] = trimmed
				if splitThreshold > 0 && len(trimmed) >= splitThreshold {
					splitCount++
				} else {
					inlineSize += len(trimmed)
				}
			}
		case []uint32:
			if val == nil {
				inlineSize += 4
			} else {
				inlineSize += uint32SliceEncodedLen(val)
			}
		default:
			encoded, parts, err := encodeComposite(val, splitThreshold > 0)
			if err != nil {
				return 0, 0, fmt.Errorf("marshal field %q: %w", k, err)
			}
			if parts != nil {
				items[i] = parts
				for _, part := range parts {
					if len(part) >= splitThreshold {
						splitCount++
					} else {
						inlineSize += len(part)
					}
				}
				continue
			}
			enc[i] = encoded
			if splitThreshold > 0 && len(encoded) >= splitThreshold {
				splitCount++
			} else {
				inlineSize += len(encoded)
			}
		}
	}
	return inlineSize, splitCount, nil
}

// encodeComposite encodes a field value that has no inline encoding. With split,
// it returns the encodeItems parts of a value that holds a long string instead.
func encodeComposite(value any, split bool) (encoded []byte, parts [][]byte, err error) {
	switch value.(type) {
	case []any, []map[string]any, map[string]any:
		if !split {
			break
		}
		parts, err = encodeItems(value)
		if err != nil || len(parts) > 1 {
			return nil, parts, err
		}
		return parts[0], nil, nil
	}
	encoded, err = json.Marshal(value)
	return encoded, nil, err
}

func appendEncodedObject(buf []byte, body map[string]any, keys []string, enc [][]byte) ([]byte, error) {
	buf = append(buf, '{')
	var err error
	for i, k := range keys {
		if i > 0 {
			buf = append(buf, ',')
		}
		buf = appendJSONString(buf, k)
		buf = append(buf, ':')
		if enc[i] != nil {
			buf = append(buf, enc[i]...)
			continue
		}
		buf, err = appendInlineValue(buf, k, body[k])
		if err != nil {
			return nil, err
		}
	}
	buf = append(buf, '}')
	return buf, nil
}

func appendInlineValue(buf []byte, key string, value any) ([]byte, error) {
	switch val := value.(type) {
	case nil:
		return append(buf, "null"...), nil
	case bool:
		return strconv.AppendBool(buf, val), nil
	case string:
		return appendJSONString(buf, val), nil
	case int:
		return strconv.AppendInt(buf, int64(val), 10), nil
	case int64:
		return strconv.AppendInt(buf, val, 10), nil
	case int32:
		return strconv.AppendInt(buf, int64(val), 10), nil
	case uint64:
		return strconv.AppendUint(buf, val, 10), nil
	case uint32:
		return strconv.AppendUint(buf, uint64(val), 10), nil
	case float64:
		return appendJSONFloat(buf, val, 64), nil
	case float32:
		return appendJSONFloat(buf, float64(val), 32), nil
	case json.Number:
		if val == "" {
			return append(buf, '0'), nil
		}
		return append(buf, val...), nil
	case []uint32:
		if val == nil {
			return append(buf, "null"...), nil
		}
		buf = append(buf, '[')
		for j, id := range val {
			if j > 0 {
				buf = append(buf, ',')
			}
			buf = strconv.AppendUint(buf, uint64(id), 10)
		}
		return append(buf, ']'), nil
	default:
		return nil, fmt.Errorf("marshal field %q: unexpected inline value type %T", key, value)
	}
}

func isJSONSpace(b byte) bool {
	return b == ' ' || b == '\t' || b == '\n' || b == '\r'
}

func uint32Digits(id uint32) int {
	switch {
	case id < 10:
		return 1
	case id < 100:
		return 2
	case id < 1_000:
		return 3
	case id < 10_000:
		return 4
	case id < 100_000:
		return 5
	case id < 1_000_000:
		return 6
	case id < 10_000_000:
		return 7
	case id < 100_000_000:
		return 8
	case id < 1_000_000_000:
		return 9
	default:
		return 10
	}
}

func uint32SliceEncodedLen(vals []uint32) int {
	if len(vals) == 0 {
		return 2
	}
	n := len(vals) + 1 // '[' + ']' + (len(vals)-1) commas
	for _, id := range vals {
		n += uint32Digits(id)
	}
	return n
}

func trimJSONSpace(raw []byte) []byte {
	start := 0
	for start < len(raw) && isJSONSpace(raw[start]) {
		start++
	}
	end := len(raw)
	for end > start && isJSONSpace(raw[end-1]) {
		end--
	}
	return raw[start:end]
}

func stringEncodedLen(s string) int {
	n := len(s) + 2
	for i := 0; i < len(s); {
		b := s[i]
		if b < utf8.RuneSelf {
			if b >= 0x20 && b != '"' && b != '\\' && b != '<' && b != '>' && b != '&' {
				i++
				continue
			}
			switch b {
			case '\\', '"', '\b', '\f', '\n', '\r', '\t':
				n++
			default:
				n += 5
			}
			i++
			continue
		}
		c, width := utf8.DecodeRuneInString(s[i:])
		if c == utf8.RuneError && width == 1 {
			n += 5
		} else if c == '\u2028' || c == '\u2029' {
			n += 3
		}
		i += width
	}
	return n
}

func appendJSONString(dst []byte, s string) []byte {
	dst = append(dst, '"')
	start := 0
	for i := 0; i < len(s); {
		b := s[i]
		if b < utf8.RuneSelf {
			if b >= 0x20 && b != '"' && b != '\\' && b != '<' && b != '>' && b != '&' {
				i++
				continue
			}
			if start < i {
				dst = append(dst, s[start:i]...)
			}
			switch b {
			case '\\', '"':
				dst = append(dst, '\\', b)
			case '\b':
				dst = append(dst, '\\', 'b')
			case '\f':
				dst = append(dst, '\\', 'f')
			case '\n':
				dst = append(dst, '\\', 'n')
			case '\r':
				dst = append(dst, '\\', 'r')
			case '\t':
				dst = append(dst, '\\', 't')
			default:
				dst = append(dst, '\\', 'u', '0', '0', hexDigits[b>>4], hexDigits[b&0x0f])
			}
			i++
			start = i
			continue
		}
		c, width := utf8.DecodeRuneInString(s[i:])
		if c == utf8.RuneError && width == 1 {
			if start < i {
				dst = append(dst, s[start:i]...)
			}
			dst = append(dst, `\ufffd`...)
			i += width
			start = i
			continue
		}
		if c == '\u2028' || c == '\u2029' {
			if start < i {
				dst = append(dst, s[start:i]...)
			}
			dst = append(dst, '\\', 'u', '2', '0', '2', hexDigits[c&0x0f])
			i += width
			start = i
			continue
		}
		i += width
	}
	if start < len(s) {
		dst = append(dst, s[start:]...)
	}
	dst = append(dst, '"')
	return dst
}

func appendJSONFloat(dst []byte, f float64, bitSize int) []byte {
	abs := math.Abs(f)
	format := byte('f')
	if abs != 0 {
		if (bitSize == 64 && (abs < 1e-6 || abs >= 1e21)) ||
			(bitSize == 32 && (float32(abs) < 1e-6 || float32(abs) >= 1e21)) {
			format = 'e'
		}
	}
	dst = strconv.AppendFloat(dst, f, format, -1, bitSize)
	if format == 'e' {
		// Strip the leading zero from single-digit negative exponents (e-07 -> e-7)
		// to match encoding/json formatting.
		n := len(dst)
		if n >= 4 && dst[n-4] == 'e' && dst[n-3] == '-' && dst[n-2] == '0' {
			dst[n-2] = dst[n-1]
			dst = dst[:n-1]
		}
	}
	return dst
}

func isValidJSONNumber(s string) bool {
	if s == "" {
		return false
	}
	if s[0] == '-' {
		s = s[1:]
		if s == "" {
			return false
		}
	}
	switch {
	case s[0] == '0':
		s = s[1:]
	case '1' <= s[0] && s[0] <= '9':
		s = s[1:]
		for len(s) > 0 && '0' <= s[0] && s[0] <= '9' {
			s = s[1:]
		}
	default:
		return false
	}
	if len(s) >= 2 && s[0] == '.' && '0' <= s[1] && s[1] <= '9' {
		s = s[2:]
		for len(s) > 0 && '0' <= s[0] && s[0] <= '9' {
			s = s[1:]
		}
	}
	if len(s) >= 2 && (s[0] == 'e' || s[0] == 'E') {
		s = s[1:]
		if s[0] == '+' || s[0] == '-' {
			s = s[1:]
			if s == "" {
				return false
			}
		}
		if s[0] < '0' || s[0] > '9' {
			return false
		}
		for len(s) > 0 && '0' <= s[0] && s[0] <= '9' {
			s = s[1:]
		}
	}
	return s == ""
}
