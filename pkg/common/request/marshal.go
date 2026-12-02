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

const hexDigits = "0123456789abcdef"

// MarshalRequestBody encodes a top-level JSON request object map into a single
// contiguous byte slice. Top-level keys are emitted in sorted ascending order.
// A nil top-level map encodes as null.
//
// Values of type json.RawMessage and *json.RawMessage are spliced verbatim
// after trimming leading and trailing RFC 8259 ASCII JSON whitespace, without
// re-validating, cloning, or reformatting their contents. Callers must pass
// valid JSON in json.RawMessage fields (as produced by DecodeRequestBody or
// json.Marshal). Because raw values are not reformatted, internal whitespace
// and literal '<', '>', '&', U+2028, and U+2029 inside raw payloads are
// preserved as received. Nil raw values (json.RawMessage(nil),
// (*json.RawMessage)(nil), and pointers to a nil json.RawMessage) encode as
// null. Non-nil empty or RFC 8259 ASCII whitespace-only json.RawMessage values
// return an error.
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
	var keys []string
	if len(body) <= len(stackKeys) {
		keys = stackKeys[:0]
	} else {
		keys = make([]string, 0, len(body))
	}
	for k := range body {
		keys = append(keys, k)
	}
	slices.Sort(keys)

	// Pass 1 validates values, pre-marshals composite fallback fields, and
	// computes a tight capacity so the output buffer allocates once.
	var stackFallbacks [4][]byte
	fallbacks := stackFallbacks[:0]
	size := 1 // '{' and '}' minus one absent trailing comma
	for _, k := range keys {
		size += stringEncodedLen(k) + 2 // quoted key + ':' + ','
		switch val := body[k].(type) {
		case nil:
			size += 4
		case bool:
			size += 5
		case string:
			size += stringEncodedLen(val)
		case int, int64, int32, uint64, uint32:
			size += 20
		case float64:
			if math.IsNaN(val) || math.IsInf(val, 0) {
				return nil, fmt.Errorf("marshal field %q: unsupported float value %v", k, val)
			}
			// Negative values in [1e-6, 1e-5) with 17 significant digits take 25 bytes
			// (e.g., -0.0000012345678901234567).
			size += 25
		case float32:
			if math.IsNaN(float64(val)) || math.IsInf(float64(val), 0) {
				return nil, fmt.Errorf("marshal field %q: unsupported float value %v", k, val)
			}
			size += 24
		case json.Number:
			s := string(val)
			if s == "" {
				size++
			} else {
				if !isValidJSONNumber(s) {
					return nil, fmt.Errorf("marshal field %q: invalid json.Number", k)
				}
				size += len(s)
			}
		case json.RawMessage:
			if val == nil {
				size += 4
			} else {
				trimmed := trimJSONSpace(val)
				if len(trimmed) == 0 {
					return nil, fmt.Errorf("marshal field %q: empty json.RawMessage", k)
				}
				size += len(trimmed)
			}
		case *json.RawMessage:
			if val == nil || *val == nil {
				size += 4
			} else {
				trimmed := trimJSONSpace(*val)
				if len(trimmed) == 0 {
					return nil, fmt.Errorf("marshal field %q: empty json.RawMessage", k)
				}
				size += len(trimmed)
			}
		case []uint32:
			if val == nil {
				size += 4
			} else if n := uint32SliceEncodedLen(val); n > 0 && size <= math.MaxInt-n {
				size += n
			}
		default:
			encoded, err := json.Marshal(val)
			if err != nil {
				return nil, fmt.Errorf("marshal field %q: %w", k, err)
			}
			fallbacks = append(fallbacks, encoded)
			size += len(encoded)
		}
	}

	if size < 0 {
		size = 0
	}
	buf := make([]byte, 0, size)
	buf = append(buf, '{')
	fbIdx := 0
	for i, k := range keys {
		if i > 0 {
			buf = append(buf, ',')
		}
		buf = appendJSONString(buf, k)
		buf = append(buf, ':')
		switch val := body[k].(type) {
		case nil:
			buf = append(buf, "null"...)
		case bool:
			buf = strconv.AppendBool(buf, val)
		case string:
			buf = appendJSONString(buf, val)
		case int:
			buf = strconv.AppendInt(buf, int64(val), 10)
		case int64:
			buf = strconv.AppendInt(buf, val, 10)
		case int32:
			buf = strconv.AppendInt(buf, int64(val), 10)
		case uint64:
			buf = strconv.AppendUint(buf, val, 10)
		case uint32:
			buf = strconv.AppendUint(buf, uint64(val), 10)
		case float64:
			buf = appendJSONFloat(buf, val, 64)
		case float32:
			buf = appendJSONFloat(buf, float64(val), 32)
		case json.Number:
			if val == "" {
				buf = append(buf, '0')
			} else {
				buf = append(buf, val...)
			}
		case json.RawMessage:
			if val == nil {
				buf = append(buf, "null"...)
			} else {
				buf = append(buf, trimJSONSpace(val)...)
			}
		case *json.RawMessage:
			if val == nil || *val == nil {
				buf = append(buf, "null"...)
			} else {
				buf = append(buf, trimJSONSpace(*val)...)
			}
		case []uint32:
			if val == nil {
				buf = append(buf, "null"...)
			} else {
				buf = append(buf, '[')
				for j, id := range val {
					if j > 0 {
						buf = append(buf, ',')
					}
					buf = strconv.AppendUint(buf, uint64(id), 10)
				}
				buf = append(buf, ']')
			}
		default:
			buf = append(buf, fallbacks[fbIdx]...)
			fbIdx++
		}
	}
	buf = append(buf, '}')
	return buf, nil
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
	// Fast path: max encoded length is len(vals)*11 + 1, which cannot overflow int.
	if len(vals) <= (math.MaxInt-1)/11 {
		n := len(vals) + 1 // '[' + ']' + (len(vals)-1) commas
		for _, id := range vals {
			n += uint32Digits(id)
		}
		return n
	}
	// Guard against signed int overflow on 32-bit architectures for huge slices.
	if len(vals) > math.MaxInt-1 {
		return -1
	}
	n := len(vals) + 1
	for _, id := range vals {
		d := uint32Digits(id)
		if n > math.MaxInt-d {
			return -1
		}
		n += d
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
