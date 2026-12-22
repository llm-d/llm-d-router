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

package steps

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

const trailerMediaType = "application/x-test-trailer"

// trailerCodec is a test body codec. Its wire body is a 4-byte big-endian
// length, a JSON request object of that length, and an opaque trailer that
// Encode re-emits from the decoded state without copying it.
type trailerCodec struct{}

func (trailerCodec) MediaType() string { return trailerMediaType }

func (trailerCodec) Decode(raw []byte, _ http.Header) (pipeline.DecodedBody, error) {
	if len(raw) < 4 {
		return pipeline.DecodedBody{}, errors.New("trailer body shorter than its length prefix")
	}
	n := int(binary.BigEndian.Uint32(raw))
	if n > len(raw)-4 {
		return pipeline.DecodedBody{}, errors.New("trailer body length prefix exceeds the body")
	}
	body, err := pipeline.DecodeJSONRequestBody(raw[4 : 4+n])
	if err != nil {
		return pipeline.DecodedBody{}, err
	}
	return pipeline.DecodedBody{Body: body, State: raw[4+n:]}, nil
}

func (trailerCodec) Encode(body map[string]any, state any) (pipeline.EncodedBody, error) {
	segments, err := reqcommon.MarshalRequestBodySegments(body)
	if err != nil {
		return pipeline.EncodedBody{}, err
	}
	prefix := binary.BigEndian.AppendUint32(nil, uint32(reqcommon.SegmentsLen(segments))) //nolint:gosec // test bodies are far below 4 GiB
	out := append([][]byte{prefix}, segments...)
	if trailer, _ := state.([]byte); len(trailer) > 0 {
		out = append(out, trailer)
	}
	return pipeline.EncodedBody{Segments: out, ContentType: trailerMediaType}, nil
}

func encodeTrailerBody(jsonBody string, trailer []byte) []byte {
	out := binary.BigEndian.AppendUint32(nil, uint32(len(jsonBody))) //nolint:gosec // test bodies are far below 4 GiB
	out = append(out, jsonBody...)
	return append(out, trailer...)
}

// splitTrailerBody returns the JSON object and the trailer of a wire body.
func splitTrailerBody(t *testing.T, raw []byte) (map[string]any, []byte) {
	t.Helper()
	require.GreaterOrEqual(t, len(raw), 4)
	n := int(binary.BigEndian.Uint32(raw))
	require.LessOrEqual(t, n, len(raw)-4)
	var body map[string]any
	require.NoError(t, json.Unmarshal(raw[4:4+n], &body))
	return body, raw[4+n:]
}

// codecRequestContext decodes raw with trailerCodec into a chat request
// context and returns the trailer, which aliases raw.
func codecRequestContext(t *testing.T, raw []byte) (*pipeline.RequestContext, []byte) {
	t.Helper()
	decoded, err := trailerCodec{}.Decode(raw, nil)
	require.NoError(t, err)
	trailer, _ := decoded.State.([]byte)
	return &pipeline.RequestContext{
		RequestID:        "req-codec",
		OriginalPath:     reqcommon.PathChatCompletions,
		OriginalBody:     raw,
		Body:             decoded.Body,
		BodyCodec:        trailerCodec{},
		BodyCodecState:   decoded.State,
		Model:            "m",
		KVTransferParams: make(map[string]any),
		ResponseWriter:   httptest.NewRecorder(),
	}, trailer
}

// sentRequest is what the gateway received for one phase.
type sentRequest struct {
	path          string
	contentType   string
	contentLength int64
	body          []byte
	// aliasesTrailer reports whether the last body segment the step handed to
	// the transport is the client's trailer itself rather than a copy.
	aliasesTrailer bool
}

func recordSent(r *http.Request, trailer []byte) sentRequest {
	sent := sentRequest{
		path:          r.URL.Path,
		contentType:   r.Header.Get(gateway.ContentTypeHeader),
		contentLength: r.ContentLength,
	}
	if segs, ok := reqcommon.SegmentedBody(r); ok && len(segs) > 0 && len(trailer) > 0 {
		last := segs[len(segs)-1]
		sent.aliasesTrailer = len(last) == len(trailer) && &last[0] == &trailer[0]
	}
	sent.body, _ = io.ReadAll(r.Body)
	return sent
}

func jsonResponse(r *http.Request, body string) *http.Response {
	return &http.Response{
		StatusCode:    http.StatusOK,
		Header:        http.Header{gateway.ContentTypeHeader: []string{reqcommon.ContentTypeJSON}},
		Body:          io.NopCloser(strings.NewReader(body)),
		ContentLength: int64(len(body)),
		Request:       r,
	}
}

func TestBodyCodec_PrefillAndDecodeKeepTheClientEncoding(t *testing.T) {
	trailer := bytes.Repeat([]byte{0x00, 0xff, 0x0d, 0x0a}, 256<<10)
	raw := encodeTrailerBody(`{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":32}`, trailer)
	reqCtx, clientTrailer := codecRequestContext(t, raw)

	sent := map[string]sentRequest{}
	gwClient := gateway.NewWithRoundTripper(roundTripperFunc(func(r *http.Request) (*http.Response, error) {
		phase := r.Header.Get(reqcommon.EPPProfileHeaderKey)
		sent[phase] = recordSent(r, clientTrailer)
		if phase == gateway.PhasePrefill {
			return jsonResponse(r, `{"kv_transfer_params":{"remote_block_ids":[7],"remote_host":"10.0.0.2"}}`), nil
		}
		return jsonResponse(r, `{"id":"c-1","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"}}]}`), nil
	}), "http://gateway")

	prefill, err := NewPrefillStep(gwClient, map[string]any{ParamKVConnector: kv.NIXL})
	require.NoError(t, err)
	require.NoError(t, prefill.Execute(context.Background(), reqCtx))
	decode, err := NewDecodeStep(gwClient, map[string]any{ParamKVConnector: kv.NIXL})
	require.NoError(t, err)
	require.NoError(t, decode.Execute(context.Background(), reqCtx))

	for _, phase := range []string{gateway.PhasePrefill, gateway.PhaseDecode} {
		got := sent[phase]
		require.Equal(t, reqcommon.PathChatCompletions, got.path, phase)
		require.Equal(t, trailerMediaType, got.contentType, phase)
		require.Equal(t, int64(len(got.body)), got.contentLength, phase)
		require.True(t, got.aliasesTrailer, "%s must send the client's trailer without copying it", phase)
		_, gotTrailer := splitTrailerBody(t, got.body)
		require.True(t, bytes.Equal(trailer, gotTrailer), "%s trailer changed", phase)
	}

	prefillBody, _ := splitTrailerBody(t, sent[gateway.PhasePrefill].body)
	require.Equal(t, float64(1), prefillBody[reqcommon.FieldMaxTokens])
	require.Equal(t, true, prefillBody[reqcommon.FieldKVTransferParams].(map[string]any)[reqcommon.FieldDoRemoteDecode])

	decodeBody, _ := splitTrailerBody(t, sent[gateway.PhaseDecode].body)
	require.Equal(t, float64(32), decodeBody[reqcommon.FieldMaxTokens])
	kvParams := decodeBody[reqcommon.FieldKVTransferParams].(map[string]any)
	require.Equal(t, "10.0.0.2", kvParams["remote_host"])
	require.Equal(t, []any{float64(7)}, kvParams["remote_block_ids"])
}

func TestBodyCodec_TokensPrefillSendsJSON(t *testing.T) {
	trailer := []byte("opaque")
	raw := encodeTrailerBody(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`, trailer)
	reqCtx, clientTrailer := codecRequestContext(t, raw)
	reqCtx.TokenIDs = []uint32{1, 2, 3}

	var got sentRequest
	gwClient := gateway.NewWithRoundTripper(roundTripperFunc(func(r *http.Request) (*http.Response, error) {
		got = recordSent(r, clientTrailer)
		return jsonResponse(r, `{"kv_transfer_params":{}}`), nil
	}), "http://gateway")

	prefill, err := NewPrefillStep(gwClient, map[string]any{
		ParamKVConnector:         kv.NIXL,
		config.ParamWorkerFormat: config.WorkerFormatTokens,
	})
	require.NoError(t, err)
	require.NoError(t, prefill.Execute(context.Background(), reqCtx))

	require.Equal(t, reqcommon.PathVLLMGenerate, got.path)
	require.Equal(t, reqcommon.ContentTypeJSON, got.contentType)
	var body map[string]any
	require.NoError(t, json.Unmarshal(got.body, &body))
	require.Equal(t, []any{float64(1), float64(2), float64(3)}, body["token_ids"])
}

func TestBodyCodec_ForceStreamKeepsTheClientEncoding(t *testing.T) {
	trailer := bytes.Repeat([]byte{0xab}, 64<<10)
	raw := encodeTrailerBody(`{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":16}`, trailer)
	reqCtx, clientTrailer := codecRequestContext(t, raw)
	recorder := httptest.NewRecorder()
	reqCtx.ResponseWriter = recorder

	frames := "data: " + `{"id":"c-1","choices":[{"index":0,"delta":{"role":"assistant","content":"ok"}}]}` + "\n\n" +
		"data: " + `{"id":"c-1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}` + "\n\n" +
		"data: [DONE]\n\n"
	var got sentRequest
	gwClient := gateway.NewWithRoundTripper(roundTripperFunc(func(r *http.Request) (*http.Response, error) {
		got = recordSent(r, clientTrailer)
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{gateway.ContentTypeHeader: []string{reqcommon.MediaTypeEventStream}},
			Body:       io.NopCloser(strings.NewReader(frames)),
			Request:    r,
		}, nil
	}), "http://gateway")

	step, err := newForcedDecodeStep(t, gwClient, "1GiB", "1GiB", map[string]any{})
	require.NoError(t, err)
	require.NoError(t, step.Execute(context.Background(), reqCtx))

	require.Equal(t, trailerMediaType, got.contentType)
	require.Equal(t, int64(len(got.body)), got.contentLength)
	require.True(t, got.aliasesTrailer, "force-stream must send the client's trailer without copying it")
	upstreamBody, gotTrailer := splitTrailerBody(t, got.body)
	require.True(t, bytes.Equal(trailer, gotTrailer))
	require.Equal(t, true, upstreamBody[reqcommon.FieldStream])

	require.Equal(t, http.StatusOK, recorder.Code)
	var reply map[string]any
	require.NoError(t, json.Unmarshal(recorder.Body.Bytes(), &reply))
	require.Equal(t, "chat.completion", reply["object"])
}
