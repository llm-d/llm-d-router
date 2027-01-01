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
	var parsed map[string]any
	ok, _, err := VisitJSONObjectNumbers(raw, nil, func(key []byte, v json.RawMessage, plainASCII bool) error {
		if parsed == nil {
			parsed = make(map[string]any, 8)
		}
		k := InternKey(key)
		if _, inspect := inspected[k]; !inspect {
			parsed[k] = v
			return nil
		}
		decoded, err := decodeInspected(v, plainASCII)
		if err != nil {
			return err
		}
		parsed[k] = decoded
		return nil
	})
	// Fall through to json.Unmarshal on a callback error too. A later duplicate
	// key can override an inspected value that failed to decode.
	if ok && err == nil {
		if parsed == nil {
			return make(map[string]any), nil
		}
		return parsed, nil
	}

	var fields map[string]json.RawMessage
	if err := json.Unmarshal(raw, &fields); err != nil {
		return nil, err
	}
	if fields == nil {
		return nil, errors.New("request body is not a JSON object")
	}
	parsed = make(map[string]any, len(fields))
	for k, v := range fields {
		if _, ok := inspected[k]; !ok {
			parsed[k] = v
			continue
		}
		decoded, err := decodeInspected(v, false)
		if err != nil {
			return nil, err
		}
		parsed[k] = decoded
	}
	return parsed, nil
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
