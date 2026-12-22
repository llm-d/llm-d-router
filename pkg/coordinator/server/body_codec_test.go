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

package server

import (
	"bytes"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

const (
	suffixCodecName      = "test-suffix"
	suffixCodecMediaType = "application/x-test-suffix"
)

func init() {
	pipeline.RegisterBodyCodec(suffixCodecName, suffixCodec{})
}

// suffixCodec is a test body codec. Its wire body is a JSON request object, a
// NUL byte, which JSON text cannot contain, and an opaque suffix that Encode
// re-emits from the decoded state without copying it.
type suffixCodec struct{}

func (suffixCodec) MediaType() string { return suffixCodecMediaType }

func (suffixCodec) Decode(raw []byte, _ http.Header) (pipeline.DecodedBody, error) {
	jsonBody, suffix, ok := bytes.Cut(raw, []byte{0})
	if !ok {
		return pipeline.DecodedBody{}, errors.New("missing suffix separator")
	}
	body, err := pipeline.DecodeJSONRequestBody(jsonBody)
	if err != nil {
		return pipeline.DecodedBody{}, err
	}
	return pipeline.DecodedBody{Body: body, State: suffix}, nil
}

func (suffixCodec) Encode(body map[string]any, state any) (pipeline.EncodedBody, error) {
	segments, err := reqcommon.MarshalRequestBodySegments(body)
	if err != nil {
		return pipeline.EncodedBody{}, err
	}
	suffix, _ := state.([]byte)
	segments = append(segments, []byte{0}, suffix)
	return pipeline.EncodedBody{Segments: segments, ContentType: suffixCodecMediaType}, nil
}

func TestNewBodyCodecsErrors(t *testing.T) {
	steps := pipeline.New([]pipeline.Step{&capturingStep{}})
	cases := []struct {
		name     string
		routes   []config.BodyCodecRoute
		pipeline *pipeline.Pipeline
	}{
		{name: "json_codec", routes: []config.BodyCodecRoute{{Path: reqcommon.PathChatCompletions, Codec: pipeline.JSONBodyCodecName}}, pipeline: steps},
		{name: "unknown_codec", routes: []config.BodyCodecRoute{{Path: reqcommon.PathChatCompletions, Codec: "missing"}}, pipeline: steps},
		{name: "unserved_path", routes: []config.BodyCodecRoute{{Path: reqcommon.PathEmbeddings, Codec: suffixCodecName}}, pipeline: steps},
		{name: "generate_path", routes: []config.BodyCodecRoute{{Path: reqcommon.PathVLLMGenerate, Codec: suffixCodecName}}, pipeline: steps},
		{name: "non_canonical_path", routes: []config.BodyCodecRoute{{Path: reqcommon.PathChatCompletions + "/", Codec: suffixCodecName}}, pipeline: steps},
		{name: "duplicate_media_type", routes: []config.BodyCodecRoute{
			{Path: reqcommon.PathChatCompletions, Codec: suffixCodecName},
			{Path: reqcommon.PathChatCompletions, Codec: suffixCodecName},
		}, pipeline: steps},
		{name: "no_pipeline_steps", routes: []config.BodyCodecRoute{{Path: reqcommon.PathChatCompletions, Codec: suffixCodecName}}, pipeline: pipeline.New(nil)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := New(config.ServerConfig{BodyCodecs: tc.routes}, tc.pipeline, gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
			require.ErrorContains(t, err, "body_codecs")
		})
	}
}

func newBodyCodecServer(t *testing.T, step pipeline.Step) *Server {
	t.Helper()
	srv, err := New(config.ServerConfig{BodyCodecs: []config.BodyCodecRoute{
		{Path: reqcommon.PathChatCompletions, Codec: suffixCodecName},
	}}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
	require.NoError(t, err)
	return srv
}

func TestHandleInference_BodyCodecDecodesMatchingContentType(t *testing.T) {
	step := &capturingStep{}
	srv := newBodyCodecServer(t, step)

	suffix := bytes.Repeat([]byte{0xff, 0x00, '\n'}, 4096)
	raw := append([]byte(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`+"\x00"), suffix...)
	req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, bytes.NewReader(raw))
	req.Header.Set(reqcommon.HeaderContentType, suffixCodecMediaType+"; version=1")
	rec := httptest.NewRecorder()
	srv.handleInference(rec, req)

	require.Equal(t, http.StatusOK, rec.Code)
	rc := step.captured
	require.NotNil(t, rc)
	require.False(t, rc.HasDefaultBodyCodec())
	require.Equal(t, "m", rc.Model)
	require.Equal(t, raw, rc.OriginalBody)

	encoded, err := rc.EncodeBody(rc.Body)
	require.NoError(t, err)
	require.Equal(t, suffixCodecMediaType, encoded.ContentType)
	last := encoded.Segments[len(encoded.Segments)-1]
	require.Same(t, &rc.OriginalBody[len(rc.OriginalBody)-len(suffix)], &last[0],
		"the suffix must alias the client's body")
}

func TestHandleInference_BodyCodecFallsBackToJSON(t *testing.T) {
	cases := []struct {
		name        string
		path        string
		contentType string
	}{
		{name: "json_content_type", path: reqcommon.PathChatCompletions, contentType: reqcommon.ContentTypeJSON},
		{name: "no_content_type", path: reqcommon.PathChatCompletions},
		{name: "malformed_content_type", path: reqcommon.PathChatCompletions, contentType: suffixCodecMediaType + "; ="},
		{name: "route_without_codec", path: reqcommon.PathCompletions, contentType: suffixCodecMediaType},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			step := &capturingStep{}
			srv := newBodyCodecServer(t, step)
			req := httptest.NewRequest(http.MethodPost, tc.path, bytes.NewReader([]byte(`{"model":"m","prompt":"hi"}`)))
			if tc.contentType != "" {
				req.Header.Set(reqcommon.HeaderContentType, tc.contentType)
			}
			rec := httptest.NewRecorder()
			srv.handleInference(rec, req)

			require.Equal(t, http.StatusOK, rec.Code)
			require.NotNil(t, step.captured)
			require.True(t, step.captured.HasDefaultBodyCodec())
			require.Equal(t, "m", step.captured.Model)
		})
	}
}

func TestHandleInference_BodyCodecRejectsUndecodableBody(t *testing.T) {
	step := &capturingStep{}
	srv := newBodyCodecServer(t, step)
	req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, bytes.NewReader([]byte(`{"model":"m"}`)))
	req.Header.Set(reqcommon.HeaderContentType, suffixCodecMediaType)
	rec := httptest.NewRecorder()
	srv.handleInference(rec, req)

	require.Equal(t, http.StatusBadRequest, rec.Code)
	require.Contains(t, rec.Body.String(), "invalid request body")
	require.Nil(t, step.captured)
}

func TestHandleInference_BodyCodecSanitizesOriginalBody(t *testing.T) {
	step := &capturingStep{}
	srv := newBodyCodecServer(t, step)
	suffix := []byte("opaque-suffix")
	raw := append([]byte(`{"model":"m","messages":[],"kv_transfer_params":{"do_remote_prefill":true}}`+"\x00"), suffix...)
	req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, bytes.NewReader(raw))
	req.Header.Set(reqcommon.HeaderContentType, suffixCodecMediaType)
	rec := httptest.NewRecorder()
	srv.handleInference(rec, req)

	require.Equal(t, http.StatusOK, rec.Code)
	rc := step.captured
	require.NotNil(t, rc)
	require.NotContains(t, rc.Body, reqcommon.FieldKVTransferParams)
	jsonBody, gotSuffix, ok := bytes.Cut(rc.OriginalBody, []byte{0})
	require.True(t, ok, "OriginalBody must stay in the codec's encoding")
	require.Equal(t, suffix, gotSuffix)
	var orig map[string]any
	require.NoError(t, json.Unmarshal(jsonBody, &orig))
	require.NotContains(t, orig, reqcommon.FieldKVTransferParams)
}

func TestLoopbackSkipsBodyCodecRequests(t *testing.T) {
	frontend, capture := newCapturingUpstream(t, http.StatusCreated, "frontend")
	cfg := loopbackConfig(frontend.Listener.Addr().String())
	cfg.BodyCodecs = []config.BodyCodecRoute{{Path: reqcommon.PathChatCompletions, Codec: suffixCodecName}}
	step := &capturingStep{}
	srv := newLoopbackServer(t, cfg, step)

	raw := []byte(`{"model":"m","messages":[{"role":"user","content":"hi"}]}` + "\x00suffix")
	req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, bytes.NewReader(raw))
	req.Header.Set(reqcommon.HeaderContentType, suffixCodecMediaType)
	srv.httpServer.Handler.ServeHTTP(httptest.NewRecorder(), req)

	method, _, _, _, _ := capture.get()
	require.Empty(t, method, "the frontend decodes only JSON bodies")
	require.NotNil(t, step.captured)
	require.False(t, step.captured.HasDefaultBodyCodec())
}
