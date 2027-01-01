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
// Each caller passes the set of fields it reads.
//
// Non-inspected json.RawMessage values alias raw with capacity capped at
// length. Callers must not mutate raw or any returned json.RawMessage in
// place; replace the map entry to modify a field.
func DecodeRequestBody(raw []byte, inspected map[string]struct{}) (map[string]any, error) {
	return decodeRequestBody(raw, inspected, false)
}

// DecodeRequestBodyWithTokenIDs keeps inspected, nonempty flat token arrays
// in prompt and token_ids as RawTokenIDs. Each array owns its bytes so it can
// outlive a request body replaced during sanitization.
func DecodeRequestBodyWithTokenIDs(raw []byte, inspected map[string]struct{}) (map[string]any, error) {
	return decodeRequestBody(raw, inspected, true)
}

func decodeRequestBody(raw []byte, inspected map[string]struct{}, keepTokenIDs bool) (map[string]any, error) {
	var parsed map[string]any
	storeField := func(k string, v json.RawMessage, plainASCII bool) error {
		if parsed == nil {
			parsed = make(map[string]any, 8)
		}
		if _, inspect := inspected[k]; !inspect {
			parsed[k] = v
			return nil
		}
		if keepTokenIDs && v[0] == '[' && (k == FieldPrompt || k == "token_ids") {
			if ids, ok := scanTokenIDs(v); ok {
				parsed[k] = ids
				return nil
			}
		}
		if v[0] == '"' {
			parsed[k] = DecodeValidJSONString(v, plainASCII)
			return nil
		}
		var decoded any
		if err := json.Unmarshal(v, &decoded); err != nil {
			return err
		}
		parsed[k] = decoded
		return nil
	}
	ok, _, err := VisitJSONObjectNumbers(raw, nil, func(key []byte, v json.RawMessage, plainASCII bool) error {
		return storeField(InternKey(key), v, plainASCII)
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
		if err := storeField(k, v, false); err != nil {
			return nil, err
		}
	}
	return parsed, nil
}
