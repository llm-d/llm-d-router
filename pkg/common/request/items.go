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
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"unicode/utf8"
	"unsafe"
)

const (
	jsonAngleMask     = 0x3e3e3e3e3e3e3e3e // '<' | 0x02 and '>'
	jsonAmpersandMask = 0x2626262626262626
)

// DecodeItems decodes a JSON array into the values json.Unmarshal produces for
// a []any. A plain ASCII string of at least segmentSplitThreshold bytes is a
// view of raw instead of a copy, so an inline image is not copied, and
// MarshalRequestBodySegments forwards it without a copy too. The caller must
// not change raw while the items are in use.
func DecodeItems(raw json.RawMessage) ([]any, error) {
	if i := skipJSONSpace(raw, 0); i < len(raw) && raw[i] == '[' {
		if value, end, ok := decodeJSONValue(raw, i, 1); ok && skipJSONSpace(raw, end) == len(raw) {
			return value.([]any), nil
		}
	}
	var items []any
	err := json.Unmarshal(raw, &items)
	return items, err
}

// decodeJSONValue decodes the JSON value at data[i] and returns the index after
// it. ok is false when the value is not valid JSON or does not fit its Go type,
// and the caller then lets json.Unmarshal decide.
func decodeJSONValue(data []byte, i, depth int) (value any, end int, ok bool) {
	if i >= len(data) || depth > maxJSONNestingDepth {
		return nil, 0, false
	}
	switch data[i] {
	case '{':
		object := make(map[string]any)
		i = skipJSONSpace(data, i+1)
		if i < len(data) && data[i] == '}' {
			return object, i + 1, true
		}
		for {
			keyEnd, plain, ok := scanJSONString(data, i)
			if !ok {
				return nil, 0, false
			}
			key := DecodeValidJSONString(data[i:keyEnd], plain)
			if i = skipJSONSpace(data, keyEnd); i >= len(data) || data[i] != ':' {
				return nil, 0, false
			}
			object[key], i, ok = decodeJSONValue(data, skipJSONSpace(data, i+1), depth+1)
			if !ok {
				return nil, 0, false
			}
			if i = skipJSONSpace(data, i); i >= len(data) || data[i] != ',' && data[i] != '}' {
				return nil, 0, false
			}
			if data[i] == '}' {
				return object, i + 1, true
			}
			i = skipJSONSpace(data, i+1)
		}
	case '[':
		array := []any{}
		i = skipJSONSpace(data, i+1)
		if i < len(data) && data[i] == ']' {
			return array, i + 1, true
		}
		for {
			var element any
			element, i, ok = decodeJSONValue(data, i, depth+1)
			if !ok {
				return nil, 0, false
			}
			array = append(array, element)
			if i = skipJSONSpace(data, i); i >= len(data) || data[i] != ',' && data[i] != ']' {
				return nil, 0, false
			}
			if data[i] == ']' {
				return array, i + 1, true
			}
			i = skipJSONSpace(data, i+1)
		}
	case '"':
		end, plain, ok := scanJSONString(data, i)
		if !ok {
			return nil, 0, false
		}
		if plain && end-i >= segmentSplitThreshold {
			//#nosec G103 -- read-only view of the request body, see DecodeItems.
			return unsafe.String(&data[i+1], end-i-2), end, true
		}
		return DecodeValidJSONString(data[i:end], plain), end, true
	default:
		end, ok := scanJSONPrimitive(data, i, nil)
		if !ok {
			return nil, 0, false
		}
		switch data[i] {
		case 't', 'f':
			return data[i] == 't', end, true
		case 'n':
			return nil, end, true
		}
		number, err := strconv.ParseFloat(string(data[i:end]), 64)
		return number, end, err == nil
	}
}

// itemsEncoder encodes decoded JSON as json.Marshal does. parts holds the
// encoded text in order, with each long string as a part of its own, and the
// text after the last part starts at buf[start].
type itemsEncoder struct {
	buf   []byte
	start int
	parts [][]byte
}

// errTooDeep reports a value nested deeper than JSON decoders accept, which a
// container that holds itself always is.
var errTooDeep = errors.New("value is nested too deep")

// encodeItems returns the encoded value in parts. A long string that needs no
// escape is a part without its quotes, and a view of the string.
func encodeItems(value any) ([][]byte, error) {
	// A small field, such as kv_transfer_params, fits without growing.
	e := itemsEncoder{buf: make([]byte, 0, 256)}
	err := e.encode(value, 0)
	if errors.Is(err, errTooDeep) {
		// json.Marshal reports a cycle.
		encoded, err := json.Marshal(value)
		return [][]byte{encoded}, err
	}
	if err != nil {
		return nil, err
	}
	return append(e.parts, e.buf[e.start:len(e.buf):len(e.buf)]), nil
}

func (e *itemsEncoder) encode(value any, depth int) error {
	if depth > maxJSONNestingDepth {
		return errTooDeep
	}
	switch val := value.(type) {
	case map[string]any:
		if val != nil {
			return e.encodeObject(val, depth)
		}
	case []any:
		if val != nil {
			return encodeArray(e, val, depth)
		}
	case []map[string]any:
		if val != nil {
			return encodeArray(e, val, depth)
		}
	case string:
		return e.encodeString(val)
	case float64:
		if math.IsNaN(val) || math.IsInf(val, 0) {
			return fmt.Errorf("unsupported float value %v", val)
		}
		e.buf = appendJSONFloat(e.buf, val, 64)
		return nil
	case bool:
		e.buf = strconv.AppendBool(e.buf, val)
		return nil
	}
	return e.marshal(value)
}

func (e *itemsEncoder) encodeObject(object map[string]any, depth int) error {
	keys := make([]string, 0, len(object))
	for k := range object {
		if !utf8.ValidString(k) {
			return e.marshal(object)
		}
		keys = append(keys, k)
	}
	slices.Sort(keys)
	e.buf = append(e.buf, '{')
	for i, k := range keys {
		if i > 0 {
			e.buf = append(e.buf, ',')
		}
		e.buf = appendJSONString(e.buf, k)
		e.buf = append(e.buf, ':')
		if err := e.encode(object[k], depth+1); err != nil {
			return err
		}
	}
	e.buf = append(e.buf, '}')
	return nil
}

func encodeArray[T any](e *itemsEncoder, array []T, depth int) error {
	e.buf = append(e.buf, '[')
	for i, element := range array {
		if i > 0 {
			e.buf = append(e.buf, ',')
		}
		if err := e.encode(element, depth+1); err != nil {
			return err
		}
	}
	e.buf = append(e.buf, ']')
	return nil
}

func (e *itemsEncoder) encodeString(s string) error {
	if len(s) < segmentSplitThreshold {
		if !utf8.ValidString(s) {
			return e.marshal(s)
		}
		e.buf = appendJSONString(e.buf, s)
		return nil
	}
	//#nosec G103 -- the bytes are only read.
	text := unsafe.Slice(unsafe.StringData(s), len(s))
	if !needsNoJSONEscape(text) {
		encoded, err := json.Marshal(s)
		e.addPart(slices.Clip(encoded))
		return err
	}
	e.buf = append(e.buf, '"')
	e.addPart(text)
	e.buf = append(e.buf, '"')
	return nil
}

// addPart ends the current part of the text and adds one that is not copied.
func (e *itemsEncoder) addPart(part []byte) {
	e.parts = append(e.parts, e.buf[e.start:len(e.buf):len(e.buf)], part)
	e.start = len(e.buf)
}

// marshal appends what json.Marshal writes for a value that encode has no case
// for, or that holds invalid UTF-8.
func (e *itemsEncoder) marshal(value any) error {
	encoded, err := json.Marshal(value)
	e.buf = append(e.buf, encoded...)
	return err
}

// needsNoJSONEscape reports whether json.Marshal writes text unchanged between
// the quotes of a JSON string: ASCII without control bytes, '"', '\\', '<',
// '>' and '&'. Base64 is.
func needsNoJSONEscape(text []byte) bool {
	i := 0
	for ; i+8 <= len(text); i += 8 {
		w := binary.LittleEndian.Uint64(text[i:])
		ctl := ^((w &^ jsonHighBitMask) + jsonControlMask)
		quote := w ^ jsonQuoteMask
		backslash := w ^ jsonBackslashMask
		angle := (w | 0x0202020202020202) ^ jsonAngleMask
		ampersand := w ^ jsonAmpersandMask
		zero := (quote-jsonLowBitMask)&^quote | (backslash-jsonLowBitMask)&^backslash |
			(angle-jsonLowBitMask)&^angle | (ampersand-jsonLowBitMask)&^ampersand
		if (w|ctl|zero)&jsonHighBitMask != 0 {
			return false
		}
	}
	for ; i < len(text); i++ {
		if c := text[i]; c < 0x20 || c >= utf8.RuneSelf || c == '"' || c == '\\' || c == '<' || c == '>' || c == '&' {
			return false
		}
	}
	return true
}
