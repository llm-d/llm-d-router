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

package contextlengthaware_test

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllmhttp"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/contextlengthaware"
)

type capturedWireCall struct {
	path   string
	spans  string // x-llm-d-mm-placeholder-spans
	body   []byte
	prompt *reqcommon.PromptTokens
}

type wireCaptureRT struct {
	mu      sync.Mutex
	calls   []capturedWireCall
	respond func(*http.Request) *http.Response
}

func (rt *wireCaptureRT) RoundTrip(req *http.Request) (*http.Response, error) {
	var body []byte
	if req.Body != nil {
		var err error
		body, err = io.ReadAll(req.Body)
		if err != nil {
			return nil, err
		}
		_ = req.Body.Close()
	}
	rt.mu.Lock()
	rt.calls = append(rt.calls, capturedWireCall{
		path:   req.URL.Path,
		spans:  req.Header.Get(reqcommon.MMPlaceholderSpansHeaderKey),
		body:   body,
		prompt: reqcommon.PreTokenizedPromptFromContext(req.Context()),
	})
	rt.mu.Unlock()
	return rt.respond(req), nil
}

func makePromptTokens(placeholderLen int) []uint32 {
	out := make([]uint32, 1+placeholderLen)
	out[0] = 1
	for i := 1; i < len(out); i++ {
		out[i] = 32000
	}
	return out
}

func testEndpoint(name, ip, ctxRange string) scheduling.Endpoint {
	return scheduling.NewEndpoint(
		&fwkdl.EndpointMetadata{
			ID:      k8stypes.NamespacedName{Namespace: "default", Name: name},
			Address: ip,
			Labels:  map[string]string{contextlengthaware.DefaultContextLengthLabel: ctxRange},
		},
		nil,
		nil,
	)
}

func endpointNames(eps []scheduling.Endpoint) []string {
	names := make([]string, len(eps))
	for i, ep := range eps {
		names[i] = ep.GetMetadata().ID.Name
	}
	return names
}

func parseWireRequest(t *testing.T, path string, body []byte) *fwkrh.ParseResult {
	t.Helper()
	headers := map[string]string{":path": path}
	if strings.HasSuffix(path, reqcommon.PathVLLMGenerate) {
		res, err := vllmhttp.NewVllmHTTPParser().ParseRequest(context.Background(), body, headers)
		require.NoError(t, err)
		return res
	}
	res, err := openai.NewOpenAIParser().ParseRequest(context.Background(), body, headers)
	require.NoError(t, err)
	return res
}

// TestPreTokenizedRoutingParity verifies that Coordinator prompt sharing
// produces identical token-producer output and context-length-aware filtering
// decisions as remote-gateway mode across encode, prefill, and decode modes.
func TestPreTokenizedRoutingParity(t *testing.T) {
	t.Parallel()

	const (
		modelName      = "test-vlm"
		imgHash        = "img-hash-1"
		smallSpanLen   = 2048 // raw BOS+span = 2049, chat-templated = 2052
		largeSpanLen   = 4096 // raw BOS+span = 4097, collapsed = 2
		templateTokens = 3    // extra chat-template tokens on synthetic passthrough encode
	)

	var renderCalls atomic.Int32
	renderSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		bodyStr := string(raw)

		// Ignore startup warmup probes (text and 1x1 PNG) so render counts only
		// reflect requests carrying this test's synthetic image payload.
		if !strings.Contains(bodyStr, "data:image/jpeg;base64,AAAA") {
			w.Header().Set("Content-Type", reqcommon.ContentTypeJSON)
			_, _ = w.Write([]byte(`{"token_ids":[1,2]}`))
			return
		}
		renderCalls.Add(1)

		// Distinguish synthetic passthrough encode (single image_url, no text)
		// from full multimodal decode (contains "describe" text part).
		var resp map[string]any
		if strings.Contains(bodyStr, "describe") {
			tokens := makePromptTokens(largeSpanLen)
			resp = map[string]any{
				"token_ids": tokens,
				"features": map[string]any{
					"mm_hashes":       map[string][]string{"image": {imgHash}},
					"mm_placeholders": map[string][]map[string]int{"image": {{"offset": 1, "length": largeSpanLen}}},
				},
			}
		} else {
			// Synthetic encoder priming turn wrapped in chat template (2052 tokens).
			tokens := make([]uint32, 1+templateTokens+smallSpanLen)
			tokens[0] = 1
			for i := 1; i <= templateTokens; i++ {
				tokens[i] = uint32(10 + i)
			}
			for i := 1 + templateTokens; i < len(tokens); i++ {
				tokens[i] = 32000
			}
			resp = map[string]any{
				"token_ids": tokens,
				"features": map[string]any{
					"mm_hashes":       map[string][]string{"image": {imgHash}},
					"mm_placeholders": map[string][]map[string]int{"image": {{"offset": 1 + templateTokens, "length": smallSpanLen}}},
				},
			}
		}
		w.Header().Set("Content-Type", reqcommon.ContentTypeJSON)
		if err := json.NewEncoder(w).Encode(resp); err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
		}
	}))
	defer renderSrv.Close()

	handle := fwkplugin.NewEppHandle(t.Context(), nil)
	tokRaw, err := tokenproducer.PluginFactory(
		"tok",
		json.NewDecoder(strings.NewReader(`{"backend":"vllm","modelName":"`+modelName+`","vllm":{"url":"`+renderSrv.URL+`"}}`)),
		handle,
	)
	require.NoError(t, err)
	tokPlugin := tokRaw.(*tokenproducer.Plugin)

	filterRaw, err := contextlengthaware.Factory(
		"ctx-filter",
		json.NewDecoder(strings.NewReader(`{"enableFiltering":true}`)),
		nil,
	)
	require.NoError(t, err)
	ctxFilter := filterRaw.(*contextlengthaware.ContextLengthAware)

	endpoints := []scheduling.Endpoint{
		testEndpoint("tiny-pod", "10.0.0.1", "0-10"),
		testEndpoint("mid-pod", "10.0.0.2", "11-2050"),
		testEndpoint("large-pod", "10.0.0.3", "2051-8192"),
	}

	routeCallWith := func(t *testing.T, tok *tokenproducer.Plugin, ctx context.Context, call capturedWireCall) ([]string, *scheduling.InferenceRequest, int32) {
		t.Helper()
		before := renderCalls.Load()
		parsed := parseWireRequest(t, call.path, call.body)
		req := &scheduling.InferenceRequest{
			RequestID:   "req-parity",
			TargetModel: modelName,
			// Both modes trust the Coordinator here, so the Director keeps the header.
			Headers: map[string]string{":path": call.path, reqcommon.MMPlaceholderSpansHeaderKey: call.spans},
			Body:    parsed.Body,
		}
		require.NoError(t, tok.Produce(ctx, req, endpoints))
		filtered := ctxFilter.Filter(ctx, req, endpoints)
		return endpointNames(filtered), req, renderCalls.Load() - before
	}
	routeCall := func(t *testing.T, ctx context.Context, call capturedWireCall) ([]string, *scheduling.InferenceRequest, int32) {
		t.Helper()
		return routeCallWith(t, tokPlugin, ctx, call)
	}

	imageChatBody := func(withText bool) map[string]any {
		parts := []any{
			map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/jpeg;base64,AAAA"}},
		}
		if withText {
			parts = append(parts, map[string]any{"type": "text", "text": "describe"})
		}
		return map[string]any{
			"model": modelName,
			"messages": []any{
				map[string]any{"role": "user", "content": parts},
			},
		}
	}

	// What the token-producer returns when the wire body carries the expanded
	// token_ids and features: scorers and prefix-cache keys read nothing else.
	renderedPrompt := &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{
		TokenIDs:           makePromptTokens(largeSpanLen),
		MultiModalFeatures: []fwkrequest.MultiModalFeature{{Modality: reqcommon.ModalityImage, Hash: imgHash, Offset: 1, Length: largeSpanLen}},
	}}}

	t.Run("encode_tokens_kwargs_matches_remote_without_render", func(t *testing.T) {
		rt := &wireCaptureRT{respond: func(*http.Request) *http.Response {
			return &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": {reqcommon.ContentTypeJSON}}, Body: io.NopCloser(strings.NewReader(`{"ec_transfer_params":{}}`))}
		}}
		gwClient := gateway.NewWithRoundTripper(rt, "http://epp.local")
		step, err := steps.NewEncodeStep(gwClient, map[string]any{
			config.ParamWorkerFormat: config.WorkerFormatTokens,
			steps.ParamECConnector:   "ec-shared-storage",
		})
		require.NoError(t, err)

		reqCtx := &pipeline.RequestContext{
			RequestID:    "enc-kwargs",
			OriginalPath: reqcommon.PathChatCompletions,
			Model:        modelName,
			Body:         imageChatBody(true),
			TokenIDs:     makePromptTokens(smallSpanLen),
			MultimodalEntries: []pipeline.MultimodalEntry{{
				Modality:    reqcommon.ModalityImage,
				Hash:        imgHash,
				KwargsData:  "kw-1",
				Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: smallSpanLen},
			}},
		}
		require.NoError(t, step.Execute(context.Background(), reqCtx))
		require.Len(t, rt.calls, 1)
		require.NotNil(t, rt.calls[0].prompt)

		linkedCtx := reqcommon.WithPreTokenizedPrompt(context.Background(), rt.calls[0].prompt)
		linkedPods, linkedReq, linkedRenders := routeCall(t, linkedCtx, rt.calls[0])
		remotePods, remoteReq, remoteRenders := routeCall(t, context.Background(), rt.calls[0])

		assert.Equal(t, []string{"mid-pod"}, linkedPods)
		assert.Equal(t, remotePods, linkedPods)
		assert.Equal(t, remoteReq.Body.TokenizedRequest, linkedReq.Body.TokenizedRequest)
		assert.Zero(t, linkedRenders)
		assert.Zero(t, remoteRenders)
	})

	t.Run("encode_mm_payload_none_content_parts_matches_remote", func(t *testing.T) {
		rt := &wireCaptureRT{respond: func(*http.Request) *http.Response {
			return &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": {reqcommon.ContentTypeJSON}}, Body: io.NopCloser(strings.NewReader(`{"ec_transfer_params":{}}`))}
		}}
		gwClient := gateway.NewWithRoundTripper(rt, "http://epp.local")
		step, err := steps.NewEncodeStep(gwClient, map[string]any{
			config.ParamWorkerFormat: config.WorkerFormatTokens,
			steps.ParamECConnector:   "ec-shared-storage",
		})
		require.NoError(t, err)

		reqCtx := &pipeline.RequestContext{
			RequestID:    "enc-none",
			OriginalPath: reqcommon.PathChatCompletions,
			Model:        modelName,
			MMPayload:    "none",
			Body:         imageChatBody(true),
			TokenIDs:     makePromptTokens(largeSpanLen),
			MultimodalEntries: []pipeline.MultimodalEntry{{
				Modality:    reqcommon.ModalityImage,
				Hash:        imgHash,
				Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: largeSpanLen},
			}},
		}
		require.NoError(t, step.Execute(context.Background(), reqCtx))
		require.Len(t, rt.calls, 1)
		assert.Nil(t, rt.calls[0].prompt)

		linkedCtx := reqcommon.WithPreTokenizedPrompt(context.Background(), rt.calls[0].prompt)
		linkedPods, linkedReq, linkedRenders := routeCall(t, linkedCtx, rt.calls[0])
		remotePods, remoteReq, remoteRenders := routeCall(t, context.Background(), rt.calls[0])

		assert.Equal(t, []string{"large-pod"}, linkedPods, "the EPP must see 4097 tokens, not the 2 on the wire")
		assert.Equal(t, remotePods, linkedPods)
		assert.Equal(t, remoteReq.Body.TokenizedRequest, linkedReq.Body.TokenizedRequest)
		assert.Equal(t, renderedPrompt, remoteReq.Body.TokenizedRequest)
		assert.Zero(t, linkedRenders)
		assert.Zero(t, remoteRenders)
	})

	t.Run("encode_passthrough_matches_remote_chat_template_count", func(t *testing.T) {
		rt := &wireCaptureRT{respond: func(*http.Request) *http.Response {
			return &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": {reqcommon.ContentTypeJSON}}, Body: io.NopCloser(strings.NewReader(`{"ec_transfer_params":{}}`))}
		}}
		gwClient := gateway.NewWithRoundTripper(rt, "http://epp.local")
		step, err := steps.NewEncodeStep(gwClient, map[string]any{
			config.ParamWorkerFormat: config.WorkerFormatPassthrough,
			steps.ParamECConnector:   "ec-shared-storage",
		})
		require.NoError(t, err)

		reqCtx := &pipeline.RequestContext{
			RequestID:    "enc-pt",
			OriginalPath: reqcommon.PathChatCompletions,
			Model:        modelName,
			Body:         imageChatBody(false),
			TokenIDs:     makePromptTokens(smallSpanLen),
			MultimodalEntries: []pipeline.MultimodalEntry{{
				Modality:    reqcommon.ModalityImage,
				Hash:        imgHash,
				KwargsData:  "kw-1",
				Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: smallSpanLen},
			}},
		}
		require.NoError(t, step.Execute(context.Background(), reqCtx))
		require.Len(t, rt.calls, 1)
		assert.Nil(t, rt.calls[0].prompt)

		linkedCtx := reqcommon.WithPreTokenizedPrompt(context.Background(), rt.calls[0].prompt)
		linkedPods, linkedReq, _ := routeCall(t, linkedCtx, rt.calls[0])
		remotePods, remoteReq, _ := routeCall(t, context.Background(), rt.calls[0])

		assert.Equal(t, []string{"large-pod"}, linkedPods)
		assert.Equal(t, remotePods, linkedPods)
		assert.Equal(t, remoteReq.Body.TokenizedRequest, linkedReq.Body.TokenizedRequest)
	})

	t.Run("prefill_mm_payload_none_content_parts_fallback_matches_remote", func(t *testing.T) {
		rt := &wireCaptureRT{respond: func(*http.Request) *http.Response {
			return &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": {reqcommon.ContentTypeJSON}}, Body: io.NopCloser(strings.NewReader(`{"kv_transfer_params":{"remote_block_ids":[1]}}`))}
		}}
		gwClient := gateway.NewWithRoundTripper(rt, "http://epp.local")
		step, err := steps.NewPrefillStep(gwClient, map[string]any{
			config.ParamWorkerFormat: config.WorkerFormatTokens,
			steps.ParamKVConnector:   "kv-shared-storage",
			steps.ParamECConnector:   "ec-shared-storage",
		})
		require.NoError(t, err)

		reqCtx := &pipeline.RequestContext{
			RequestID:    "prefill-cp",
			OriginalPath: reqcommon.PathChatCompletions,
			Model:        modelName,
			MMPayload:    "none",
			Body:         imageChatBody(true),
			TokenIDs:     makePromptTokens(largeSpanLen),
			MultimodalEntries: []pipeline.MultimodalEntry{{
				Modality:    reqcommon.ModalityImage,
				Hash:        imgHash,
				Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: largeSpanLen},
			}},
		}
		require.NoError(t, step.Execute(context.Background(), reqCtx))
		require.Len(t, rt.calls, 1)
		assert.Nil(t, rt.calls[0].prompt)

		linkedCtx := reqcommon.WithPreTokenizedPrompt(context.Background(), rt.calls[0].prompt)
		linkedPods, linkedReq, linkedRenders := routeCall(t, linkedCtx, rt.calls[0])
		remotePods, remoteReq, remoteRenders := routeCall(t, context.Background(), rt.calls[0])

		assert.Equal(t, []string{"large-pod"}, linkedPods, "the EPP must see 4097 tokens, not the 2 on the wire")
		assert.Equal(t, remotePods, linkedPods)
		assert.Equal(t, remoteReq.Body.TokenizedRequest, linkedReq.Body.TokenizedRequest)
		assert.Equal(t, renderedPrompt, remoteReq.Body.TokenizedRequest)
		assert.Zero(t, linkedRenders)
		assert.Zero(t, remoteRenders)
	})

	t.Run("prefill_mm_payload_none_with_ec_metadata_matches_remote", func(t *testing.T) {
		rt := &wireCaptureRT{respond: func(*http.Request) *http.Response {
			return &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": {reqcommon.ContentTypeJSON}}, Body: io.NopCloser(strings.NewReader(`{"kv_transfer_params":{"remote_block_ids":[1]}}`))}
		}}
		gwClient := gateway.NewWithRoundTripper(rt, "http://epp.local")
		step, err := steps.NewPrefillStep(gwClient, map[string]any{
			config.ParamWorkerFormat: config.WorkerFormatTokens,
			steps.ParamKVConnector:   "kv-shared-storage",
			steps.ParamECConnector:   "ec-nixl",
		})
		require.NoError(t, err)

		reqCtx := &pipeline.RequestContext{
			RequestID:    "prefill-meta",
			OriginalPath: reqcommon.PathChatCompletions,
			Model:        modelName,
			MMPayload:    "none",
			Body:         imageChatBody(true),
			TokenIDs:     makePromptTokens(largeSpanLen),
			MultimodalEntries: []pipeline.MultimodalEntry{{
				Modality:    reqcommon.ModalityImage,
				Hash:        imgHash,
				MMMetadata:  "meta-1",
				Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: largeSpanLen},
			}},
			ECTransferParams: []map[string]any{
				{imgHash: map[string]any{"peer_host": "ec-1"}},
			},
		}
		require.NoError(t, step.Execute(context.Background(), reqCtx))
		require.Len(t, rt.calls, 1)
		require.NotNil(t, rt.calls[0].prompt)

		linkedCtx := reqcommon.WithPreTokenizedPrompt(context.Background(), rt.calls[0].prompt)
		linkedPods, linkedReq, linkedRenders := routeCall(t, linkedCtx, rt.calls[0])
		remotePods, remoteReq, remoteRenders := routeCall(t, context.Background(), rt.calls[0])

		assert.Equal(t, []string{"large-pod"}, linkedPods)
		assert.Equal(t, remotePods, linkedPods)
		assert.Equal(t, remoteReq.Body.TokenizedRequest, linkedReq.Body.TokenizedRequest)
		assert.Zero(t, linkedRenders)
		assert.Zero(t, remoteRenders)
	})

	t.Run("decode_multimodal_skips_render_and_matches_remote", func(t *testing.T) {
		rt := &wireCaptureRT{respond: func(*http.Request) *http.Response {
			return &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": {reqcommon.ContentTypeJSON}}, Body: io.NopCloser(strings.NewReader(`{"choices":[]}`))}
		}}
		gwClient := gateway.NewWithRoundTripper(rt, "http://epp.local")
		step, err := steps.NewDecodeStep(gwClient, map[string]any{
			steps.ParamKVConnector: "kv-none",
			steps.ParamECConnector: "ec-shared-storage",
		})
		require.NoError(t, err)

		reqCtx := &pipeline.RequestContext{
			RequestID:      "decode-mm",
			OriginalPath:   reqcommon.PathChatCompletions,
			Model:          modelName,
			MMPayload:      "none",
			Body:           imageChatBody(true),
			TokenIDs:       makePromptTokens(largeSpanLen),
			ResponseWriter: httptest.NewRecorder(),
			MultimodalEntries: []pipeline.MultimodalEntry{{
				Modality:    reqcommon.ModalityImage,
				Hash:        imgHash,
				Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: largeSpanLen},
			}},
		}
		require.NoError(t, step.Execute(context.Background(), reqCtx))
		require.Len(t, rt.calls, 1)
		require.NotNil(t, rt.calls[0].prompt)

		linkedCtx := reqcommon.WithPreTokenizedPrompt(context.Background(), rt.calls[0].prompt)
		linkedPods, linkedReq, linkedRenders := routeCall(t, linkedCtx, rt.calls[0])
		remotePods, remoteReq, remoteRenders := routeCall(t, context.Background(), rt.calls[0])

		assert.Equal(t, []string{"large-pod"}, linkedPods)
		assert.Equal(t, remotePods, linkedPods)
		assert.Equal(t, remoteReq.Body.TokenizedRequest, linkedReq.Body.TokenizedRequest)
		assert.Zero(t, linkedRenders, "linked decode must skip /render")
		assert.Equal(t, int32(1), remoteRenders, "remote decode must call /render")
	})

	t.Run("estimate_and_passthrough_backends_match_remote_across_steps", func(t *testing.T) {
		estRaw, err := tokenproducer.PluginFactory(
			"tok-est",
			json.NewDecoder(strings.NewReader(`{"backend":"estimate"}`)),
			handle,
		)
		require.NoError(t, err)
		ptRaw, err := tokenproducer.PluginFactory(
			"tok-pt",
			json.NewDecoder(strings.NewReader(`{"backend":"passthrough"}`)),
			handle,
		)
		require.NoError(t, err)

		// Capture a real conditional-decode, prefill (passthrough), and decode call
		// whose context carries the 4097-token rendered multimodal prompt.
		rt := &wireCaptureRT{respond: func(req *http.Request) *http.Response {
			switch {
			case req.Header.Get(reqcommon.EPPProfileHeaderKey) == gateway.PhasePrefill:
				return &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": {reqcommon.ContentTypeJSON}}, Body: io.NopCloser(strings.NewReader(`{"kv_transfer_params":{"remote_block_ids":[1]}}`))}
			case req.Header.Get("Prefer") != "":
				return &http.Response{StatusCode: http.StatusNoContent, Header: http.Header{}, Body: http.NoBody}
			default:
				return &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": {reqcommon.ContentTypeJSON}}, Body: io.NopCloser(strings.NewReader(`{"choices":[]}`))}
			}
		}}
		gwClient := gateway.NewWithRoundTripper(rt, "http://epp.local")
		condStep, err := steps.NewConditionalDecodeStep(gwClient, nil)
		require.NoError(t, err)
		prefillStep, err := steps.NewPrefillStep(gwClient, map[string]any{
			config.ParamWorkerFormat: config.WorkerFormatPassthrough,
			steps.ParamKVConnector:   "kv-shared-storage",
			steps.ParamECConnector:   "ec-shared-storage",
		})
		require.NoError(t, err)
		decodeStep, err := steps.NewDecodeStep(gwClient, map[string]any{
			steps.ParamKVConnector: "kv-shared-storage",
			steps.ParamECConnector: "ec-shared-storage",
		})
		require.NoError(t, err)

		reqCtx := &pipeline.RequestContext{
			RequestID:      "mm-backends",
			OriginalPath:   reqcommon.PathChatCompletions,
			Model:          modelName,
			Body:           imageChatBody(true),
			TokenIDs:       makePromptTokens(largeSpanLen),
			ResponseWriter: httptest.NewRecorder(),
			MultimodalEntries: []pipeline.MultimodalEntry{{
				Modality:    reqcommon.ModalityImage,
				Hash:        imgHash,
				KwargsData:  "kw-1",
				Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: largeSpanLen},
			}},
		}
		require.NoError(t, condStep.Execute(context.Background(), reqCtx))
		require.NoError(t, prefillStep.Execute(context.Background(), reqCtx))
		require.NoError(t, decodeStep.Execute(context.Background(), reqCtx))
		require.Len(t, rt.calls, 3)

		phaseNames := []string{"conditional-decode", "prefill", "decode"}
		for _, backend := range []struct {
			name     string
			plugin   *tokenproducer.Plugin
			wantPods []string
		}{
			{name: tokenproducer.BackendEstimate, plugin: estRaw.(*tokenproducer.Plugin), wantPods: []string{"mid-pod"}},
			{name: tokenproducer.BackendPassthrough, plugin: ptRaw.(*tokenproducer.Plugin), wantPods: []string{"tiny-pod"}},
		} {
			for i, call := range rt.calls {
				require.NotNil(t, call.prompt, phaseNames[i])
				linkedCtx := reqcommon.WithPreTokenizedPrompt(context.Background(), call.prompt)
				linkedPods, linkedReq, _ := routeCallWith(t, backend.plugin, linkedCtx, call)
				remotePods, remoteReq, _ := routeCallWith(t, backend.plugin, context.Background(), call)
				assert.Equal(t, backend.wantPods, linkedPods, "%s/%s", backend.name, phaseNames[i])
				assert.Equal(t, remotePods, linkedPods, "%s/%s", backend.name, phaseNames[i])
				assert.Equal(t, remoteReq.Body.TokenizedRequest, linkedReq.Body.TokenizedRequest, "%s/%s", backend.name, phaseNames[i])
			}
		}
	})
}
