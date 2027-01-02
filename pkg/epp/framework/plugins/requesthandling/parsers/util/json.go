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

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
)

var ErrTrailingData = errors.New("unexpected trailing data after JSON value")

// ParseRenderRequest reads only the envelope required for model routing.
func ParseRenderRequest(data []byte) (*fwkrh.ParseResult, error) {
	payload, err := UnmarshalEnvelope(data, "prompt", reqcommon.FieldSystem, reqcommon.FieldInput, reqcommon.FieldInstructions)
	if err != nil {
		return nil, err
	}
	model, _ := payload["model"].(string)
	return &fwkrh.ParseResult{
		Body:                   &fwkrequest.InferenceRequestBody{Payload: fwkrequest.PayloadMap(payload), RawBody: data, Model: model, RenderRequest: true},
		JSONValidated:          true,
		SkipResponseProcessing: true,
	}, nil
}

// UnmarshalEnvelope keeps objects, arrays, and rawFields opaque so routing
// metadata edits cannot round-trip content through Go values. The json.RawMessage
// values can share memory with data, so callers must not modify them in place; to
// change a value, replace it.
func UnmarshalEnvelope(data []byte, rawFields ...string) (map[string]any, error) {
	if result, _, ok := scanEnvelope(data, nil, rawFields); ok {
		return result, nil
	}

	var fields map[string]json.RawMessage
	if err := Unmarshal(data, &fields); err != nil {
		return nil, err
	}
	if fields != nil {
		return nil, errors.New("envelope scanner rejected a valid JSON object")
	}
	return map[string]any{}, nil
}

// UnmarshalStrictEnvelope is UnmarshalEnvelope for callers that decode a raw
// field with encoding/json later and need the result and error they would get
// from decoding data at once. It returns false if data is invalid, repeats a
// top-level key, or may hold a number outside the float64 range.
func UnmarshalStrictEnvelope(data []byte, rawFields ...string) (map[string]any, bool) {
	return UnmarshalStrictEnvelopeFunc(data, nil, rawFields...)
}

// UnmarshalStrictEnvelopeFunc is UnmarshalStrictEnvelope with a scanner that
// checks or decodes heavy fields while the envelope is read, so that they need
// no second scan. The result holds the same values as without scan, but numbers
// in the values that scan reads are not checked.
func UnmarshalStrictEnvelopeFunc(data []byte, scan reqcommon.FieldScanner, rawFields ...string) (map[string]any, bool) {
	result, strict, _ := scanEnvelope(data, scan, rawFields)
	return result, strict
}

// UnmarshalSegmentedEnvelope is UnmarshalStrictEnvelope for a body that
// reqcommon.MarshalRequestBodySegments split. The values that it split share
// memory with segments and are not checked.
func UnmarshalSegmentedEnvelope(segments [][]byte, rawFields ...string) (map[string]any, bool) {
	result := make(map[string]any, 8)
	ok, float64Safe, _ := reqcommon.VisitSegmentedJSONObject(segments, func(key []byte, raw json.RawMessage, plainASCII bool) error {
		k := reqcommon.InternKey(key)
		result[k] = envelopeValue(k, raw, plainASCII, rawFields)
		return nil
	})
	return result, ok && float64Safe
}

// scanEnvelope reads the envelope in one pass. ok is false if data is not a valid
// JSON object. strict is the condition of UnmarshalStrictEnvelope.
func scanEnvelope(data []byte, scan reqcommon.FieldScanner, rawFields []string) (result map[string]any, strict, ok bool) {
	return reqcommon.DecodeFields(data, scan, func(key string, raw json.RawMessage, plainASCII bool) any {
		return envelopeValue(key, raw, plainASCII, rawFields)
	})
}

// envelopeValue returns the envelope value of a top-level field: raw for
// objects, arrays and rawFields, and the decoded scalar otherwise.
func envelopeValue(key string, raw json.RawMessage, plainASCII bool, rawFields []string) any {
	if raw[0] == '{' || raw[0] == '[' || slices.Contains(rawFields, key) {
		return raw
	}
	return DecodeValidScalar(raw, plainASCII)
}

// DecodeValidScalar decodes a validated JSON scalar token (string, boolean,
// null, or number) without constructing a json.Decoder per field.
func DecodeValidScalar(raw []byte, plainASCII bool) any {
	switch raw[0] {
	case '"':
		return reqcommon.DecodeValidJSONString(raw, plainASCII)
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
