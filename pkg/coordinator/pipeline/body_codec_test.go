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

package pipeline

import (
	"encoding/json"
	"net/http"
	"testing"

	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

func TestDecodeJSONRequestBody(t *testing.T) {
	tools := `[{"type":"function","function":{"parameters":{"properties":{"b":{},"a":{}}}}}]`
	parsed, err := DecodeJSONRequestBody([]byte(`{"model":"m","stream":true,"prompt":"hi","token_ids":[1],` +
		`"sampling_params":{"max_tokens":5},"features":{},"tools":` + tools + `}`))
	require.NoError(t, err)
	require.Equal(t, map[string]any{
		"model":           "m",
		"stream":          true,
		"prompt":          "hi",
		"token_ids":       []any{1.0},
		"sampling_params": map[string]any{"max_tokens": 5.0},
		"features":        map[string]any{},
		"tools":           json.RawMessage(tools),
	}, parsed)

	for _, body := range []string{`[1,2]`, `null`, `"text"`} {
		_, err := DecodeJSONRequestBody([]byte(body))
		require.Error(t, err, "body %s", body)
	}
}

func TestDecodeJSONRequestBody_PreservesLargeIntegers(t *testing.T) {
	body := `{"model":"m","response_format":{"json_schema":{"schema":{"enum":[9007199254740993]}}},"seed":9007199254740993}`
	parsed, err := DecodeJSONRequestBody([]byte(body))
	require.NoError(t, err)
	out, err := reqcommon.MarshalRequestBody(parsed)
	require.NoError(t, err)
	require.Equal(t, body, string(out))
}

func TestJSONBodyCodecRoundTrip(t *testing.T) {
	codec, ok := LookupBodyCodec(JSONBodyCodecName)
	require.True(t, ok)
	require.Equal(t, reqcommon.ContentTypeJSON, codec.MediaType())

	raw := `{"messages":[{"role":"user","content":"hi"}],"model":"m"}`
	decoded, err := codec.Decode([]byte(raw), http.Header{})
	require.NoError(t, err)
	require.Nil(t, decoded.State)
	decoded.Body[reqcommon.FieldMaxTokens] = 1

	encoded, err := codec.Encode(decoded.Body, decoded.State)
	require.NoError(t, err)
	require.Equal(t, reqcommon.ContentTypeJSON, encoded.ContentType)
	want, err := reqcommon.MarshalRequestBodySegments(decoded.Body)
	require.NoError(t, err)
	require.Equal(t, want, encoded.Segments)
}

type stubBodyCodec struct{}

func (stubBodyCodec) MediaType() string { return "application/x-stub" }

func (stubBodyCodec) Decode([]byte, http.Header) (DecodedBody, error) { return DecodedBody{}, nil }

func (stubBodyCodec) Encode(_ map[string]any, state any) (EncodedBody, error) {
	return EncodedBody{Segments: [][]byte{state.([]byte)}, ContentType: "application/x-stub"}, nil
}

func TestRequestContextEncodeBody(t *testing.T) {
	body := map[string]any{"model": "m"}
	jsonBody, err := reqcommon.MarshalRequestBodySegments(body)
	require.NoError(t, err)

	rc := &RequestContext{}
	require.True(t, rc.HasDefaultBodyCodec())
	encoded, err := rc.EncodeBody(body)
	require.NoError(t, err)
	require.Equal(t, EncodedBody{Segments: jsonBody, ContentType: reqcommon.ContentTypeJSON}, encoded)

	rc.BodyCodec = DefaultBodyCodec()
	require.True(t, rc.HasDefaultBodyCodec())

	state := []byte("state")
	rc = &RequestContext{BodyCodec: stubBodyCodec{}, BodyCodecState: state}
	require.False(t, rc.HasDefaultBodyCodec())
	encoded, err = rc.EncodeBody(body)
	require.NoError(t, err)
	require.Equal(t, "application/x-stub", encoded.ContentType)
	require.Same(t, &state[0], &encoded.Segments[0][0], "EncodeBody must pass the decoded state through")
}

func TestRegisterBodyCodecPanics(t *testing.T) {
	cases := []struct {
		name      string
		codecName string
		codec     BodyCodec
	}{
		{name: "empty_name", codecName: "", codec: stubBodyCodec{}},
		{name: "nil_codec", codecName: "stub", codec: nil},
		{name: "duplicate_name", codecName: JSONBodyCodecName, codec: stubBodyCodec{}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			require.Panics(t, func() { RegisterBodyCodec(tc.codecName, tc.codec) })
		})
	}
	_, ok := LookupBodyCodec("stub")
	require.False(t, ok)
}
