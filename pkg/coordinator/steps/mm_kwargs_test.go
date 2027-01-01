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
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/ec"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

const (
	testImageURL = "data:image/png;base64,aW1n"
	testAudioB64 = "YXVk"
)

func mmKwargsChatBody() map[string]any {
	return map[string]any{
		"model": "m",
		"messages": []any{map[string]any{"role": "user", "content": []any{
			map[string]any{"type": "text", "text": "describe"},
			map[string]any{"type": "image_url", "image_url": map[string]any{"url": testImageURL}},
			map[string]any{"type": "input_audio", "input_audio": map[string]any{"data": testAudioB64, "format": "wav"}},
		}}},
	}
}

// renderServer answers a chat render with two items, including kwargs_data only
// when the request did not ask for mm_payload none.
func renderServer(t *testing.T, gotMMPayload *any) *httptest.Server {
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var parsed map[string]any
		require.NoError(t, json.NewDecoder(r.Body).Decode(&parsed))
		v, present := parsed["mm_payload"]
		*gotMMPayload = v
		if present {
			require.Equal(t, false, parsed["return_mm_kwargs"], "the deprecated alias must travel with mm_payload")
		} else {
			require.NotContains(t, parsed, "return_mm_kwargs", "a request without mm_payload must carry neither field")
		}
		features := map[string]any{
			"mm_hashes": map[string]any{"image": []string{"h-img"}, "audio": []string{"h-aud"}},
			"mm_placeholders": map[string]any{
				"image": []any{map[string]any{"offset": 1, "length": 3}},
				"audio": []any{map[string]any{"offset": 5, "length": 2}},
			},
		}
		if !present {
			features["kwargs_data"] = map[string]any{"image": []string{"aW1n"}, "audio": []string{"YXVk"}}
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"token_ids": []int{1, 9, 9, 9, 7, 8, 8, 2},
			"features":  features,
		})
	}))
}

func runRender(t *testing.T, params map[string]any, gotMMPayload *any) *pipeline.RequestContext {
	return runRenderBody(t, params, mmKwargsChatBody(), gotMMPayload)
}

func runRenderBody(t *testing.T, params map[string]any, body map[string]any, gotMMPayload *any) *pipeline.RequestContext {
	server := renderServer(t, gotMMPayload)
	t.Cleanup(server.Close)
	step, err := NewRenderStep(nil, params)
	require.NoError(t, err)
	step.(*RenderStep).SetServiceAddress(server.URL)
	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathChatCompletions,
		Model:        "m",
		Body:         body,
		MultimodalEntries: []pipeline.MultimodalEntry{
			{Modality: reqcommon.ModalityImage}, {Modality: reqcommon.ModalityAudio},
		},
	}
	require.NoError(t, step.Execute(context.Background(), reqCtx))
	return reqCtx
}

func TestRenderStep_MMPayload(t *testing.T) {
	var got any
	reqCtx := runRender(t, map[string]any{"mm_payload": mmPayloadNone}, &got)
	require.Equal(t, mmPayloadNone, got, "render must ask vLLM to omit tensors")
	require.Equal(t, mmPayloadNone, reqCtx.MMPayload)
	require.Empty(t, reqCtx.MultimodalEntries[0].KwargsData)
	require.Equal(t, "h-img", reqCtx.MultimodalEntries[0].Hash)
	require.NotContains(t, reqCtx.Body, "mm_payload", "the field must not leak into the client body forwarded downstream")
	require.NotContains(t, reqCtx.Body, "return_mm_kwargs")

	// An unset param keeps the tensors like an explicit tensors.
	got = any("unset")
	reqCtx = runRender(t, map[string]any{}, &got)
	require.Nil(t, got, "the default must send the render request without mm_payload")
	require.Empty(t, reqCtx.MMPayload)
	require.Equal(t, "aW1n", reqCtx.MultimodalEntries[0].KwargsData)

	got = any("unset")
	reqCtx = runRender(t, map[string]any{"mm_payload": mmPayloadTensors}, &got)
	require.Nil(t, got, "mm_payload tensors sends the render request without the field")
	require.Empty(t, reqCtx.MMPayload)
	require.Equal(t, "aW1n", reqCtx.MultimodalEntries[0].KwargsData)

	for _, bad := range []any{"pixels", true, "metadata"} {
		_, err := NewRenderStep(nil, map[string]any{"mm_payload": bad})
		require.Error(t, err, "mm_payload %v", bad)
	}
}

// A body that sets either preprocessing kwargs field is rendered with the
// tensors: the content_parts path preprocesses media at the deployment
// defaults, so the client's kwargs cannot travel with it.
func TestRenderStep_ProcessorKwargsKeepTensors(t *testing.T) {
	for _, field := range []string{reqcommon.FieldMMProcessorKwargs, reqcommon.FieldMediaIOKwargs} {
		t.Run(field, func(t *testing.T) {
			body := mmKwargsChatBody()
			body[field] = map[string]any{"max_pixels": 100000}
			var got any = "unset"
			reqCtx := runRenderBody(t, map[string]any{"mm_payload": mmPayloadNone}, body, &got)
			require.Nil(t, got, "a body setting %s must not carry mm_payload", field)
			require.Empty(t, reqCtx.MMPayload)
			require.Equal(t, "aW1n", reqCtx.MultimodalEntries[0].KwargsData)
		})
	}
}

// The server keeps both kwargs fields as json.RawMessage, so an SDK that sends
// an explicit null must not be read as setting them.
func TestBodySetsProcessorKwargs(t *testing.T) {
	for name, tc := range map[string]struct {
		value any
		want  bool
	}{
		"raw null":         {json.RawMessage("null"), false},
		"raw null spaced":  {json.RawMessage(" null "), false},
		"nil":              {nil, false},
		"raw object":       {json.RawMessage(`{"max_pixels":100000}`), true},
		"raw empty object": {json.RawMessage(`{}`), true},
		"decoded object":   {map[string]any{"max_pixels": 100000}, true},
	} {
		t.Run(name, func(t *testing.T) {
			for _, field := range []string{reqcommon.FieldMMProcessorKwargs, reqcommon.FieldMediaIOKwargs} {
				require.Equal(t, tc.want, bodySetsProcessorKwargs(map[string]any{field: tc.value}), field)
			}
		})
	}
	require.False(t, bodySetsProcessorKwargs(map[string]any{}))
}

// A body that sets a preprocessing kwargs field asks for the tensors, so a
// renderer that returns no kwargs_data anyway fails the length check instead
// of silently taking the content_parts path, which preprocesses media at the
// deployment defaults.
func TestRenderStep_ProcessorKwargsMissingKwargsFails(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"token_ids": []int{1, 9, 9, 3, 7, 8, 8, 2},
			"features": map[string]any{
				"mm_hashes": map[string]any{"image": []string{"h-img"}, "audio": []string{"h-aud"}},
				"mm_placeholders": map[string]any{
					"image": []any{map[string]any{"offset": 1, "length": 3}},
					"audio": []any{map[string]any{"offset": 5, "length": 2}},
				},
			},
		})
	}))
	t.Cleanup(server.Close)
	step, err := NewRenderStep(nil, map[string]any{"mm_payload": mmPayloadNone})
	require.NoError(t, err)
	step.(*RenderStep).SetServiceAddress(server.URL)
	body := mmKwargsChatBody()
	body[reqcommon.FieldMMProcessorKwargs] = map[string]any{"max_pixels": 100000}
	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathChatCompletions,
		Model:        "m",
		Body:         body,
		MultimodalEntries: []pipeline.MultimodalEntry{
			{Modality: reqcommon.ModalityImage}, {Modality: reqcommon.ModalityAudio},
		},
	}
	err = step.Execute(context.Background(), reqCtx)
	require.Error(t, err)
	require.Contains(t, err.Error(), "kwargs_data")
}

func TestEncodeAndPrefill_GenerateContentPartsWithMMPayloadNone(t *testing.T) {
	var got any
	reqCtx := runRender(t, map[string]any{"mm_payload": mmPayloadNone}, &got)

	auth, err := reqcommon.NewTrustedCallerAuth([][]byte{make([]byte, reqcommon.MinTrustedCallerAuthKeyLen)}, 0)
	require.NoError(t, err)
	var mu sync.Mutex
	var encodeBodies []map[string]any
	var prefillBody map[string]any
	encodeSpans := map[string]string{} // by the uuid of the media in the same body
	var prefillSpans string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		signed, _ := auth.VerifyRoutingHeaders(r.Header.Get(reqcommon.TrustedRoutingAuthHeaderKey), r.Header.Get(reqcommon.EPPProfileHeaderKey), raw)
		var body map[string]any
		require.NoError(t, json.Unmarshal(raw, &body))
		mu.Lock()
		defer mu.Unlock()
		spans := r.Header.Get(reqcommon.MMPlaceholderSpansHeaderKey)
		assert.Equal(t, spans, signed.Get(reqcommon.MMPlaceholderSpansHeaderKey), "the routing proof must cover the header")
		if r.Header.Get(reqcommon.EPPProfileHeaderKey) == gateway.PhaseEncode {
			encodeBodies = append(encodeBodies, body)
			parts := body["content_parts"].([]any)
			hash := parts[0].(map[string]any)["uuid"].(string)
			encodeSpans[hash] = spans
			_ = json.NewEncoder(w).Encode(map[string]any{"ec_transfer_params": map[string]any{hash: map[string]any{"peer_host": "10.0.0.1", "peer_port": 1}}})
			return
		}
		prefillBody, prefillSpans = body, spans
		_ = json.NewEncoder(w).Encode(map[string]any{"kv_transfer_params": map[string]any{}})
	}))
	defer server.Close()
	gwClient := gateway.New(config.GatewayConfig{Address: server.URL}, gateway.WithTrustedCallerAuth(auth))

	encode, err := NewEncodeStep(gwClient, map[string]any{config.ParamWorkerFormat: config.WorkerFormatTokens, ParamECConnector: ec.NIXL})
	require.NoError(t, err)
	require.NoError(t, encode.Execute(context.Background(), reqCtx))
	prefill, err := NewPrefillStep(gwClient, map[string]any{config.ParamWorkerFormat: config.WorkerFormatTokens, ParamECConnector: ec.NIXL})
	require.NoError(t, err)
	require.NoError(t, prefill.Execute(context.Background(), reqCtx))

	// Offsets count in the token_ids of the request that carries the header.
	require.Equal(t, map[string]string{"h-img": "1:3:image:h-img", "h-aud": "1:2:audio:h-aud"}, encodeSpans)
	require.Equal(t, "1:3:image:h-img,3:2:audio:h-aud", prefillSpans)

	imagePart := map[string]any{"type": "image_url", "url": testImageURL, "uuid": "h-img"}
	audioPart := map[string]any{"type": "audio_url", "url": "data:audio/wav;base64," + testAudioB64, "uuid": "h-aud"}

	require.Len(t, encodeBodies, 2)
	byHash := map[string]map[string]any{}
	for _, b := range encodeBodies {
		require.NotContains(t, b, "features")
		require.Equal(t, "m", b["model"])
		require.Equal(t, float64(1), b[reqcommon.FieldSamplingParams].(map[string]any)["max_tokens"])
		byHash[b["content_parts"].([]any)[0].(map[string]any)["uuid"].(string)] = b
	}
	require.Equal(t, []any{imagePart}, byHash["h-img"]["content_parts"])
	require.Equal(t, []any{float64(1), float64(9)}, byHash["h-img"]["token_ids"])
	require.Equal(t, []any{audioPart}, byHash["h-aud"]["content_parts"])
	require.Equal(t, []any{float64(1), float64(8)}, byHash["h-aud"]["token_ids"])

	require.NotContains(t, prefillBody, "features")
	require.Equal(t, []any{imagePart, audioPart}, prefillBody["content_parts"])
	require.Equal(t, []any{float64(1), float64(9), float64(7), float64(8), float64(2)}, prefillBody["token_ids"])
	require.Contains(t, prefillBody, reqcommon.FieldECTransferParams)
}

// A placeholder span that is not a uniform run of one token cannot collapse
// for the content_parts form: the encoder would cache an embedding under the
// render hash for a prompt the worker does not build.
func TestEncodeStep_ContentPartsRejectsNonUniformSpan(t *testing.T) {
	var requests int
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		requests++
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(server.Close)
	gwClient := gateway.New(config.GatewayConfig{Address: server.URL})
	encode, err := NewEncodeStep(gwClient, map[string]any{config.ParamWorkerFormat: config.WorkerFormatTokens, ParamECConnector: ec.NIXL})
	require.NoError(t, err)

	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathChatCompletions,
		Model:        "m",
		Body: map[string]any{"model": "m", "messages": []any{map[string]any{"role": "user", "content": []any{
			map[string]any{"type": "image_url", "image_url": map[string]any{"url": testImageURL}},
		}}}},
		TokenIDs:  []uint32{1, 9, 8, 9, 2},
		MMPayload: mmPayloadNone,
		MultimodalEntries: []pipeline.MultimodalEntry{{
			Modality: reqcommon.ModalityImage, Hash: "h-img",
			Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: 3},
		}},
	}
	err = encode.Execute(context.Background(), reqCtx)
	require.Error(t, err)
	require.Contains(t, err.Error(), "not a uniform run")
	require.Zero(t, requests, "the failing entry must not reach the encoder")
}

func TestCollapsePlaceholders(t *testing.T) {
	entries := []pipeline.MultimodalEntry{
		{Placeholder: pipeline.PlaceholderRange{Offset: 5, Length: 2}},
		{Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: 3}},
	}
	entries[0].Modality, entries[0].Hash = reqcommon.ModalityAudio, "h-aud"
	entries[1].Modality, entries[1].Hash = reqcommon.ModalityImage, "h-img"
	order := slices.Clone(entries)
	prompt := []uint32{1, 9, 9, 9, 7, 8, 8, 2}
	got, spans, err := collapsePlaceholders(prompt, entries)
	require.NoError(t, err)
	require.Equal(t, []uint32{1, 9, 7, 8, 2}, got)
	require.Equal(t, []reqcommon.MMPlaceholderSpan{
		{CollapsedOffset: 1, ExpandedLength: 3, Modality: reqcommon.ModalityImage, Hash: "h-img"},
		{CollapsedOffset: 3, ExpandedLength: 2, Modality: reqcommon.ModalityAudio, Hash: "h-aud"},
	}, spans)
	require.Equal(t, prompt, reqcommon.ExpandMMPlaceholderSpans(got, spans).TokenIDs)
	require.Equal(t, order, entries, "the request's entries keep their order")

	_, _, err = collapsePlaceholders([]uint32{1, 9, 9}, []pipeline.MultimodalEntry{{Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: 5}}})
	require.Error(t, err)
	_, _, err = collapsePlaceholders([]uint32{1, 9, 9, 9}, []pipeline.MultimodalEntry{
		{Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: 2}},
		{Placeholder: pipeline.PlaceholderRange{Offset: 2, Length: 2}},
	})
	require.Error(t, err)

	// A span that mixes tokens cannot be collapsed to its first token: the
	// worker would expand a different prompt than render produced.
	_, _, err = collapsePlaceholders([]uint32{1, 9, 8, 9}, []pipeline.MultimodalEntry{{Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: 3}}})
	require.Error(t, err)
}

func TestSetMMPlaceholderSpans(t *testing.T) {
	span := func(offset, length int, hash string) reqcommon.MMPlaceholderSpan {
		return reqcommon.MMPlaceholderSpan{CollapsedOffset: offset, ExpandedLength: length, Modality: reqcommon.ModalityImage, Hash: hash}
	}
	const revisionHeader = "x-revision"
	auth, err := reqcommon.NewTrustedCallerAuth([][]byte{make([]byte, reqcommon.MinTrustedCallerAuthKeyLen)}, 0)
	require.NoError(t, err)
	var received http.Header
	var signed url.Values
	server := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		received = r.Header
		signed, _ = auth.VerifyRoutingHeaders(r.Header.Get(reqcommon.TrustedRoutingAuthHeaderKey), "", raw)
	}))
	defer server.Close()

	fits := []reqcommon.MMPlaceholderSpan{span(0, 3, "a"), span(2, 2, "b+c")}
	const fitsValue = "0:3:image:a,2:2:image:b+c"
	revision := url.Values{revisionHeader: {"r1"}}
	withSpans := url.Values{revisionHeader: {"r1"}, reqcommon.MMPlaceholderSpansHeaderKey: {fitsValue}}
	// Each '+' takes one byte in the header and three in the routing proof.
	escaped := []reqcommon.MMPlaceholderSpan{span(0, 3, strings.Repeat("+", 16000))}
	for _, tc := range []struct {
		name       string
		unsigned   bool
		spans      []reqcommon.MMPlaceholderSpan
		wantHeader string
		wantSigned url.Values
	}{
		{name: "signed", spans: fits, wantHeader: fitsValue, wantSigned: withSpans},
		{name: "unsigned", unsigned: true, spans: fits, wantHeader: fitsValue},
		{name: "escaped_hash_exceeds_the_budget_with_its_proof", spans: escaped, wantSigned: revision},
		{name: "escaped_hash_fits_without_a_proof", unsigned: true, spans: escaped, wantHeader: "0:3:image:" + escaped[0].Hash},
		{name: "hash_exceeds_the_budget_alone", unsigned: true, spans: []reqcommon.MMPlaceholderSpan{span(0, 3, strings.Repeat("a", maxMMPlaceholderSpansBytes))}},
		{name: "client_uuid_with_line_break", spans: []reqcommon.MMPlaceholderSpan{span(0, 3, "a\r\nb")}, wantSigned: revision},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var opts []gateway.Option
			if !tc.unsigned {
				opts = append(opts, gateway.WithTrustedCallerAuth(auth))
			}
			client := gateway.New(config.GatewayConfig{Address: server.URL}, opts...)
			headers := map[string]string{revisionHeader: "r1", reqcommon.TrustedRoutingAuthHeaderKey: revision.Encode()}
			setMMPlaceholderSpans(logr.Discard(), client, headers, tc.spans)
			resp, err := client.Post(t.Context(), "/", []byte("{}"), headers)
			require.NoError(t, err)
			require.NoError(t, resp.Body.Close())

			require.Equal(t, tc.wantHeader, received.Get(reqcommon.MMPlaceholderSpansHeaderKey))
			require.Equal(t, tc.wantSigned, signed)
			require.Equal(t, "r1", received.Get(revisionHeader))
			size := len(tc.wantHeader) + len(received.Get(reqcommon.TrustedRoutingAuthHeaderKey))
			require.Less(t, size, maxMMPlaceholderSpansBytes+200, "the header and its proof leave room for the others")
		})
	}
}

func TestQueryEscapedLen(t *testing.T) {
	for b := range 256 {
		s := string([]byte{byte(b)})
		require.Len(t, url.QueryEscape(s), queryEscapedLen(s), "byte %#x", b)
	}
}

// A renderer without the mm_payload field returns the tensors anyway, and the
// request keeps the features path.
func TestRenderStep_RendererIgnoringMMPayloadKeepsFeatures(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"token_ids": []int{1, 9, 9, 2},
			"features": map[string]any{
				"mm_hashes":       map[string]any{"image": []string{"h-img"}},
				"mm_placeholders": map[string]any{"image": []any{map[string]any{"offset": 1, "length": 2}}},
				"kwargs_data":     map[string]any{"image": []string{"aW1n"}},
			},
		})
	}))
	defer server.Close()
	step, err := NewRenderStep(nil, map[string]any{"mm_payload": mmPayloadNone})
	require.NoError(t, err)
	step.(*RenderStep).SetServiceAddress(server.URL)
	reqCtx := &pipeline.RequestContext{
		OriginalPath:      reqcommon.PathChatCompletions,
		Body:              map[string]any{"model": "m", "messages": []any{}},
		MultimodalEntries: []pipeline.MultimodalEntry{{Modality: reqcommon.ModalityImage}},
	}
	require.NoError(t, step.Execute(context.Background(), reqCtx))
	require.Empty(t, reqCtx.MMPayload)
	require.Equal(t, "aW1n", reqCtx.MultimodalEntries[0].KwargsData)
}

// A text-only request has no entries, so there is nothing to omit.
func TestRenderStep_TextOnlyLeavesMMPayloadUnset(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{"token_ids": []int{1, 2}})
	}))
	defer server.Close()
	step, err := NewRenderStep(nil, map[string]any{"mm_payload": mmPayloadNone})
	require.NoError(t, err)
	step.(*RenderStep).SetServiceAddress(server.URL)
	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathChatCompletions,
		Body:         map[string]any{"model": "m", "messages": []any{}},
	}
	require.NoError(t, step.Execute(context.Background(), reqCtx))
	require.Empty(t, reqCtx.MMPayload)
}

// The media URL is read from wherever each API keeps it.
func TestGenerateContentParts_PerAPIShape(t *testing.T) {
	entry := pipeline.MultimodalEntry{Modality: reqcommon.ModalityImage, Hash: "h"}
	want := []map[string]any{{"type": "image_url", "url": testImageURL, "uuid": "h"}}
	for _, tc := range []struct {
		name string
		path string
		body map[string]any
	}{
		{
			name: "responses input_image",
			path: reqcommon.PathResponses,
			body: map[string]any{"input": []any{map[string]any{"role": "user", "content": []any{
				map[string]any{"type": reqcommon.PartTypeInputImage, "image_url": testImageURL},
			}}}},
		},
		{
			name: "messages base64 image block",
			path: reqcommon.PathMessages,
			body: map[string]any{"messages": []any{map[string]any{"role": "user", "content": []any{
				map[string]any{"type": "image", "source": map[string]any{"type": "base64", "media_type": "image/png", "data": "aW1n"}},
			}}}},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reqCtx := &pipeline.RequestContext{OriginalPath: tc.path, Body: tc.body, MultimodalEntries: []pipeline.MultimodalEntry{entry}}
			got, err := generateContentParts(reqCtx)
			require.NoError(t, err)
			require.Equal(t, want, got)
		})
	}
}

// Every failure means entries and parts got out of line inside the
// coordinator, so the request fails instead of sending the worker a wrong body.
func TestGenerateContentParts_Errors(t *testing.T) {
	chat := func(parts ...any) map[string]any {
		return map[string]any{"messages": []any{map[string]any{"role": "user", "content": parts}}}
	}
	for _, tc := range []struct {
		name  string
		body  map[string]any
		entry pipeline.MultimodalEntry
	}{
		{
			name:  "no part for the entry",
			body:  chat(map[string]any{"type": "text", "text": "hi"}),
			entry: pipeline.MultimodalEntry{Modality: reqcommon.ModalityImage},
		},
		{
			name:  "part without a url",
			body:  chat(map[string]any{"type": "image_url", "image_url": map[string]any{}}),
			entry: pipeline.MultimodalEntry{Modality: reqcommon.ModalityImage},
		},
		{
			name:  "unsupported input_audio format",
			body:  chat(map[string]any{"type": "input_audio", "input_audio": map[string]any{"data": testAudioB64, "format": "xyz"}}),
			entry: pipeline.MultimodalEntry{Modality: reqcommon.ModalityAudio},
		},
		{
			name:  "modality with no content_parts type",
			body:  chat(map[string]any{"type": "image_url", "image_url": map[string]any{"url": testImageURL}}),
			entry: pipeline.MultimodalEntry{Modality: "point_cloud"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reqCtx := &pipeline.RequestContext{
				OriginalPath:      reqcommon.PathChatCompletions,
				Body:              tc.body,
				MultimodalEntries: []pipeline.MultimodalEntry{tc.entry},
			}
			_, err := generateContentParts(reqCtx)
			require.Error(t, err)
		})
	}
}

// Entries of one modality pair with the client's parts of that modality in
// order, so each part's uuid is the hash of the entry it feeds.
func TestGenerateContentParts_SameModalityPairing(t *testing.T) {
	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathChatCompletions,
		Body: map[string]any{"messages": []any{map[string]any{"role": "user", "content": []any{
			map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64,AAA"}},
			map[string]any{"type": "text", "text": "and"},
			map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64,BBB"}},
		}}}},
		MultimodalEntries: []pipeline.MultimodalEntry{
			{Modality: reqcommon.ModalityImage, Hash: "h1"},
			{Modality: reqcommon.ModalityImage, Hash: "h2"},
		},
	}
	parts, err := generateContentParts(reqCtx)
	require.NoError(t, err)
	require.Equal(t, "data:image/png;base64,AAA", parts[0][reqcommon.FieldURL])
	require.Equal(t, "h1", parts[0][reqcommon.FieldUUID])
	require.Equal(t, "data:image/png;base64,BBB", parts[1][reqcommon.FieldURL])
	require.Equal(t, "h2", parts[1][reqcommon.FieldUUID])
}

// With OpenAI passthrough on, encode and prefill forward the client body and
// never build content_parts, so the flag changes nothing on that path.
func TestPrefillStep_OpenAIFormatIgnoresMMPayload(t *testing.T) {
	var prefillBody map[string]any
	var headers http.Header
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		headers = r.Header
		require.NoError(t, json.NewDecoder(r.Body).Decode(&prefillBody))
		_ = json.NewEncoder(w).Encode(map[string]any{"kv_transfer_params": map[string]any{}})
	}))
	defer server.Close()
	step, err := NewPrefillStep(gateway.New(config.GatewayConfig{Address: server.URL}), map[string]any{})
	require.NoError(t, err)
	reqCtx := &pipeline.RequestContext{
		OriginalPath:      reqcommon.PathChatCompletions,
		Model:             "m",
		Body:              mmKwargsChatBody(),
		TokenIDs:          []uint32{1, 9, 9, 9, 2},
		MultimodalEntries: []pipeline.MultimodalEntry{{Modality: reqcommon.ModalityImage, Hash: "h", Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: 3}}},
		MMPayload:         mmPayloadNone,
	}
	reqCtx.Body["content_parts"] = json.RawMessage("null") // passthrough keeps unknown fields
	require.NoError(t, step.Execute(context.Background(), reqCtx))
	require.Nil(t, prefillBody["content_parts"])
	require.Contains(t, prefillBody, "messages")
	require.NotContains(t, headers, http.CanonicalHeaderKey(reqcommon.MMPlaceholderSpansHeaderKey))
}

// Without a render step the coordinator knows no spans: a client's generate
// request that brings its own content_parts goes out without the header.
func TestPrefillStep_ClientContentPartsSendNoPlaceholderSpans(t *testing.T) {
	var prefillBody map[string]any
	var headers http.Header
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		headers = r.Header
		_ = json.NewDecoder(r.Body).Decode(&prefillBody)
		_ = json.NewEncoder(w).Encode(map[string]any{"kv_transfer_params": map[string]any{}})
	}))
	defer server.Close()
	step, err := NewPrefillStep(gateway.New(config.GatewayConfig{Address: server.URL}), map[string]any{})
	require.NoError(t, err)
	require.NoError(t, step.Execute(context.Background(), &pipeline.RequestContext{
		OriginalPath: reqcommon.PathVLLMGenerate,
		Model:        "m",
		Body: map[string]any{
			"model":         "m",
			"token_ids":     []any{1.0, 9.0, 2.0},
			"content_parts": []any{map[string]any{"type": "image_url", "url": testImageURL}},
		},
	}))
	require.Contains(t, prefillBody, "content_parts")
	require.NotContains(t, headers, http.CanonicalHeaderKey(reqcommon.MMPlaceholderSpansHeaderKey))
}

// A text-only generate request carries no multimodal input at all.
func TestPrefillStep_TextOnlyGenerateOmitsFeatures(t *testing.T) {
	var prefillBody map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		require.NoError(t, json.NewDecoder(r.Body).Decode(&prefillBody))
		_ = json.NewEncoder(w).Encode(map[string]any{"kv_transfer_params": map[string]any{}})
	}))
	defer server.Close()
	step, err := NewPrefillStep(gateway.New(config.GatewayConfig{Address: server.URL}),
		map[string]any{config.ParamWorkerFormat: config.WorkerFormatTokens, ParamECConnector: ec.NIXL})
	require.NoError(t, err)
	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathChatCompletions,
		Model:        "m",
		Body:         map[string]any{"model": "m", "messages": []any{}},
		TokenIDs:     []uint32{1, 2},
	}
	require.NoError(t, step.Execute(context.Background(), reqCtx))
	require.NotContains(t, prefillBody, "features")
	require.Contains(t, prefillBody, "token_ids")
}
