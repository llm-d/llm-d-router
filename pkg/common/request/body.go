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
	"errors"
)

// DecodeRequestBody parses a JSON object body. Only the top-level fields in
// inspected are decoded into Go values; every other field stays a
// json.RawMessage so its bytes are forwarded unchanged. encoding/json sorts
// map keys at every depth on Marshal, which would reorder free-form content
// such as tools[].function.parameters that chat templates render verbatim.
// Each caller passes the set of fields it reads. An inspected non-empty flat
// array of token IDs decodes to []uint32, and every other array to []any.
//
// Non-inspected json.RawMessage values alias raw with capacity capped at
// length. Callers must not mutate raw or any returned json.RawMessage in
// place; replace the map entry to modify a field.
func DecodeRequestBody(raw []byte, inspected map[string]struct{}) (map[string]any, error) {
	failed := false
	parsed, _, ok := DecodeFields(raw, nil, func(key string, value json.RawMessage, plainASCII bool) any {
		if _, inspect := inspected[key]; !inspect {
			return value
		}
		decoded, err := decodeInspected(value, plainASCII)
		if err != nil {
			// The error takes the place of the field, so a later value of the same
			// key replaces it.
			failed = true
			return err
		}
		return decoded
	})
	if !ok {
		var fields map[string]json.RawMessage
		if err := json.Unmarshal(raw, &fields); err != nil {
			return nil, err
		}
		return nil, errors.New("request body is not a JSON object")
	}
	if failed {
		for key := range inspected {
			if err, isErr := parsed[key].(error); isErr {
				return nil, err
			}
		}
	}
	return parsed, nil
}

// DecodeFields reads the top-level fields of a JSON object in one pass and
// stores what decode returns for each. The last value of a repeated key wins.
// decode gets valid JSON, and the plainASCII that DecodeValidJSONString takes.
//
// ok is false if data is not a valid JSON object or scan rejects a value.
// When ok is false, callers must discard fields because it can be partial. With
// a nil scan, ok is true for every JSON object that json.Unmarshal accepts.
// strict also requires that no key repeats and that every number fits in
// float64, except in values scan reads (see VisitJSONObjectNumbers).
func DecodeFields(data []byte, scan FieldScanner,
	decode func(key string, value json.RawMessage, plainASCII bool) any) (fields map[string]any, strict, ok bool) {
	fields = make(map[string]any, 8)
	keys := 0
	ok, float64Safe, _ := VisitJSONObjectNumbers(data, scan, func(keyBytes []byte, value json.RawMessage, plainASCII bool) error {
		keys++
		key := InternKey(keyBytes)
		fields[key] = decode(key, value, plainASCII)
		return nil
	})
	return fields, ok && float64Safe && keys == len(fields), ok
}

// decodeInspected decodes a validated inspected field. It tries ParseTokenIDList
// before encoding/json, which allocates a value for every array element.
func decodeInspected(v json.RawMessage, plainASCII bool) (any, error) {
	if v[0] == '"' {
		return DecodeValidJSONString(v, plainASCII), nil
	}
	if ids, ok, _ := ParseTokenIDList(v); ok {
		return ids, nil
	}
	var decoded any
	err := json.Unmarshal(v, &decoded)
	return decoded, err
}
