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
	"compress/gzip"
	"context"
	"encoding/json"
	"io"
	"maps"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/common/usage"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/ec"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// TestECTransferParams_NotForwardedToDecodeBackend verifies that
// ec_transfer_params sent to prefill are never forwarded to the decode backend
// on HTTP E -> P -> D pipelines across KV connectors, including when prefill
// returns empty kv_transfer_params.
func TestECTransferParams_NotForwardedToDecodeBackend(t *testing.T) {
	tests := []struct {
		name            string
		kvConnector     string
		prefillResponse map[string]any
		prefillHeader   string
	}{
		{
			name:        "kv_nixl",
			kvConnector: kv.NIXL,
			prefillResponse: map[string]any{
				reqcommon.FieldKVTransferParams: map[string]any{"block_id": "blk-1", "remote_block_ids": []any{float64(1)}},
			},
		},
		{
			name:            "kv_shared_storage",
			kvConnector:     kv.SharedStorage,
			prefillResponse: map[string]any{},
		},
		{
			name:            "kv_offloading",
			kvConnector:     kv.Offloading,
			prefillResponse: map[string]any{},
			prefillHeader:   "10.0.0.7:7779",
		},
		{
			name:            "kv_nixl_empty_prefill_kv",
			kvConnector:     kv.NIXL,
			prefillResponse: map[string]any{reqcommon.FieldKVTransferParams: map[string]any{}},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var prefillBody, decodeBody map[string]any

			gwServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				raw, err := io.ReadAll(r.Body)
				if err != nil {
					t.Errorf("read request body: %v", err)
					http.Error(w, "read failed", http.StatusInternalServerError)
					return
				}
				var parsed map[string]any
				if err := json.Unmarshal(raw, &parsed); err != nil {
					t.Errorf("unmarshal request body: %v", err)
					http.Error(w, "bad json", http.StatusBadRequest)
					return
				}
				switch r.Header.Get(reqcommon.EPPProfileHeaderKey) {
				case gateway.PhasePrefill:
					prefillBody = parsed
					if tc.prefillHeader != "" {
						w.Header().Set(routing.KVCachePrefillHeader, tc.prefillHeader)
					}
					_ = json.NewEncoder(w).Encode(tc.prefillResponse)
				case gateway.PhaseDecode:
					decodeBody = parsed
					_ = json.NewEncoder(w).Encode(map[string]any{
						"choices": []map[string]any{
							{"message": map[string]any{"role": "assistant", "content": "ok"}},
						},
					})
				default:
					http.Error(w, "unexpected phase", http.StatusNotFound)
				}
			}))
			defer gwServer.Close()

			gwClient := gateway.New(config.GatewayConfig{Address: gwServer.URL})
			stepParams := map[string]any{ParamKVConnector: tc.kvConnector, ParamECConnector: ec.NIXL}
			prefillStep, err := NewPrefillStep(gwClient, stepParams)
			require.NoError(t, err)
			decodeStep, err := NewDecodeStep(gwClient, stepParams)
			require.NoError(t, err)

			wantEC := map[string]any{
				"img-hash-1": map[string]any{"peer_host": "10.0.0.5", "peer_port": float64(5500)},
			}
			reqCtx := &pipeline.RequestContext{
				RequestID:        "test-no-ec-" + tc.name,
				OriginalPath:     reqcommon.PathChatCompletions,
				Model:            "llama-3",
				Stream:           false,
				ECTransferParams: []map[string]any{wantEC},
				KVTransferParams: map[string]any{},
				Body: map[string]any{
					"model":    "llama-3",
					"messages": []any{map[string]any{"role": "user", "content": "hello"}},
				},
				ResponseWriter: httptest.NewRecorder(),
			}

			require.NoError(t, prefillStep.Execute(t.Context(), reqCtx))
			require.True(t, reqCtx.PrefillRan)
			require.Equal(t, wantEC, prefillBody[reqcommon.FieldECTransferParams])

			require.NoError(t, decodeStep.Execute(t.Context(), reqCtx))
			require.NotNil(t, decodeBody)
			_, present := decodeBody[reqcommon.FieldECTransferParams]
			require.False(t, present, "ec_transfer_params must not be forwarded to the decode backend, got %v", decodeBody[reqcommon.FieldECTransferParams])
		})
	}
}

func TestKVTransferParams_FlowFromPrefillToDecode(t *testing.T) {
	const revisionDecisionID = "decision-id"
	expectedKVParams := map[string]any{
		"block_id":         "block-999",
		"remote_block_ids": []any{float64(1)},
		"peer_host":        "10.0.0.42",
		"peer_port":        float64(7777),
	}

	var decodeReceivedKVParams map[string]any

	gwServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		phase := r.Header.Get(reqcommon.EPPProfileHeaderKey)
		if got := r.Header.Get(reqcommon.RevisionDecisionIDHeaderKey); got != revisionDecisionID {
			t.Errorf("%s revision decision ID = %q, want %q", phase, got, revisionDecisionID)
		}
		switch phase {
		case gateway.PhasePrefill:
			_ = json.NewEncoder(w).Encode(map[string]any{
				"kv_transfer_params": expectedKVParams,
			})

		case gateway.PhaseDecode:
			body, _ := io.ReadAll(r.Body)
			var parsed map[string]any
			_ = json.Unmarshal(body, &parsed)
			decodeReceivedKVParams, _ = parsed["kv_transfer_params"].(map[string]any)

			_ = json.NewEncoder(w).Encode(map[string]any{
				"choices": []map[string]any{
					{"message": map[string]any{"role": "assistant", "content": "done"}},
				},
			})

		default:
			http.Error(w, "not found", 404)
		}
	}))
	defer gwServer.Close()

	gwClient := gateway.New(config.GatewayConfig{Address: gwServer.URL})

	// Run prefill step
	prefillStep, _ := NewPrefillStep(gwClient, map[string]any{ParamKVConnector: kv.NIXL})

	reqCtx := &pipeline.RequestContext{
		RequestID:          "test-flow",
		RevisionDecisionID: revisionDecisionID,
		OriginalPath:       reqcommon.PathChatCompletions,
		Model:              "llama-3",
		Stream:             false,
		TokenIDs:           []uint32{1, 32000, 32000, 32000, 2345},
		MultimodalEntries: []pipeline.MultimodalEntry{
			{Modality: reqcommon.ModalityImage, Hash: "hash-1", Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: 3}},
		},
		ECTransferParams: []map[string]any{
			{"hash-1": map[string]any{"peer_host": "10.0.0.1", "peer_port": 5501}},
		},
		KVTransferParams: make(map[string]any),
		Body: map[string]any{
			"model":  "llama-3",
			"stream": false,
			"messages": []any{
				map[string]any{
					"role": "user",
					"content": []any{
						map[string]any{
							"type":      "image_url",
							"image_url": map[string]any{"url": "https://example.com/img.jpg"},
						},
					},
				},
			},
		},
	}

	err := prefillStep.Execute(context.Background(), reqCtx)
	if err != nil {
		t.Fatalf("prefill failed: %v", err)
	}

	if reqCtx.KVTransferParams["block_id"] != "block-999" {
		t.Fatalf("prefill did not set kv_transfer_params correctly: %v", reqCtx.KVTransferParams)
	}

	// Run decode step
	decodeStep, _ := NewDecodeStep(gwClient, map[string]any{ParamKVConnector: kv.NIXL})

	recorder := httptest.NewRecorder()
	reqCtx.ResponseWriter = recorder

	err = decodeStep.Execute(context.Background(), reqCtx)
	if err != nil {
		t.Fatalf("decode failed: %v", err)
	}

	if decodeReceivedKVParams == nil {
		t.Fatal("decode did not send kv_transfer_params to gateway")
	}
	if decodeReceivedKVParams["block_id"] != "block-999" {
		t.Fatalf("decode sent wrong block_id: %v", decodeReceivedKVParams["block_id"])
	}
	if decodeReceivedKVParams["peer_host"] != "10.0.0.42" {
		t.Fatalf("decode sent wrong peer_host: %v", decodeReceivedKVParams["peer_host"])
	}
}

// The prefill pod stores the KV under the kv_request_id its request declared,
// and the decode pod asks for that id, so the two requests must carry the
// same one. A mismatch is silent: the pull finds nothing and decode recomputes
// the prompt.
func TestOffloadingKVRequestID_FlowFromPrefillToDecode(t *testing.T) {
	const prefillP2PAddress = "10.0.0.7:7779"
	var prefillKVParams, decodeKVParams map[string]any

	gwServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var parsed map[string]any
		_ = json.Unmarshal(body, &parsed)
		kvParams, _ := parsed["kv_transfer_params"].(map[string]any)
		switch r.Header.Get(reqcommon.EPPProfileHeaderKey) {
		case gateway.PhasePrefill:
			prefillKVParams = kvParams
			w.Header().Set(routing.KVCachePrefillHeader, prefillP2PAddress)
			_ = json.NewEncoder(w).Encode(map[string]any{})
		case gateway.PhaseDecode:
			decodeKVParams = kvParams
			_ = json.NewEncoder(w).Encode(map[string]any{
				"choices": []map[string]any{
					{"message": map[string]any{"role": "assistant", "content": "done"}},
				},
			})
		default:
			http.Error(w, "not found", 404)
		}
	}))
	defer gwServer.Close()

	gwClient := gateway.New(config.GatewayConfig{Address: gwServer.URL})
	prefillStep, _ := NewPrefillStep(gwClient, map[string]any{ParamKVConnector: kv.Offloading})
	decodeStep, _ := NewDecodeStep(gwClient, map[string]any{ParamKVConnector: kv.Offloading})

	reqCtx := &pipeline.RequestContext{
		RequestID:    "test-offloading-flow",
		OriginalPath: reqcommon.PathChatCompletions,
		Model:        "llama-3",
		TokenIDs:     []uint32{1, 2345},
		Body: map[string]any{
			"model":    "llama-3",
			"messages": []any{map[string]any{"role": "user", "content": "hello"}},
		},
		ResponseWriter: httptest.NewRecorder(),
	}
	if err := prefillStep.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("prefill failed: %v", err)
	}
	if err := decodeStep.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("decode failed: %v", err)
	}

	remoteDecoder, _ := prefillKVParams[reqcommon.FieldRemoteDecoder].(map[string]any)
	prefillID, _ := remoteDecoder[reqcommon.FieldKVRequestID].(string)
	if prefillID == "" {
		t.Fatalf("prefill kv_transfer_params = %v, want a remote_decoder.kv_request_id", prefillKVParams)
	}
	want := map[string]any{
		reqcommon.FieldKVRequestID: prefillID,
		reqcommon.FieldRemoteHost:  "10.0.0.7",
		reqcommon.FieldRemotePort:  float64(7779),
	}
	if got := decodeKVParams[reqcommon.FieldRemotePrefiller]; !reflect.DeepEqual(got, want) {
		t.Fatalf("decode remote_prefiller = %v, want %v", got, want)
	}
}

// vLLM decode computes a prompt-logprob request in full and loads no connector
// KV, so the pipeline runs decode alone and decode's own cache counts reach the
// client.
func TestPromptLogprobs_RunDecodeAlone(t *testing.T) {
	chatBody := func(extra map[string]any) map[string]any {
		body := map[string]any{
			"model":    "llama-3",
			"messages": []any{map[string]any{"role": "user", "content": "hello"}},
		}
		maps.Copy(body, extra)
		return body
	}
	completionsBody := func(extra map[string]any) map[string]any {
		body := map[string]any{"model": "llama-3", "prompt": "hello"}
		maps.Copy(body, extra)
		return body
	}

	for _, tc := range []struct {
		name         string
		kvConnector  string
		path         string
		body         map[string]any
		forceStream  bool
		wantPrefills int32
		wantCached   int
		wantCreated  int
	}{
		{
			name: "chat_prompt_logprobs", kvConnector: kv.NIXL, path: reqcommon.PathChatCompletions,
			body: chatBody(map[string]any{reqcommon.FieldPromptLogprobs: 1}), wantCreated: 64,
		},
		{
			name: "chat_echo", kvConnector: kv.NIXL, path: reqcommon.PathChatCompletions,
			body: chatBody(map[string]any{reqcommon.FieldEcho: true}), wantCreated: 64,
		},
		{
			name: "chat_echo_force_stream", kvConnector: kv.NIXL, path: reqcommon.PathChatCompletions,
			body: chatBody(map[string]any{reqcommon.FieldEcho: true, "max_tokens": 16}), forceStream: true, wantCreated: 64,
		},
		{
			name: "completions_prompt_logprobs", kvConnector: kv.NIXL, path: reqcommon.PathCompletions,
			body: completionsBody(map[string]any{reqcommon.FieldPromptLogprobs: 1}), wantCreated: 64,
		},
		{
			name: "completions_echo_logprobs", kvConnector: kv.NIXL, path: reqcommon.PathCompletions,
			body: completionsBody(map[string]any{reqcommon.FieldEcho: true, reqcommon.FieldLogprobs: 1}), wantCreated: 64,
		},
		{
			name: "generate_prompt_logprobs", kvConnector: kv.NIXL, path: reqcommon.PathVLLMGenerate,
			body: map[string]any{
				"model": "llama-3", "token_ids": []any{1, 2345},
				reqcommon.FieldSamplingParams: map[string]any{reqcommon.FieldPromptLogprobs: 1},
			},
			wantCreated: 64,
		},
		{
			name: "shared_storage", kvConnector: kv.SharedStorage, path: reqcommon.PathChatCompletions,
			body: chatBody(map[string]any{reqcommon.FieldPromptLogprobs: 1}), wantCreated: 64,
		},
		{
			name: "offloading", kvConnector: kv.Offloading, path: reqcommon.PathChatCompletions,
			body: chatBody(map[string]any{reqcommon.FieldPromptLogprobs: 1}), wantCreated: 64,
		},
		{
			name: "plain_request_prefills", kvConnector: kv.NIXL, path: reqcommon.PathCompletions,
			body: completionsBody(nil), wantPrefills: 1, wantCached: 48, wantCreated: 16,
		},
		{
			name: "output_logprobs_prefill", kvConnector: kv.NIXL, path: reqcommon.PathCompletions,
			body: completionsBody(map[string]any{reqcommon.FieldLogprobs: 1}), wantPrefills: 1, wantCached: 48, wantCreated: 16,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var prefills atomic.Int32
			var decodeBody map[string]any
			gwServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				block := func(cached, created int) map[string]any {
					return map[string]any{
						reqcommon.FieldPromptTokens: 64,
						reqcommon.FieldPromptTokensDetails: map[string]any{
							reqcommon.FieldCachedTokens:       cached,
							reqcommon.FieldCreatedCacheTokens: created,
						},
					}
				}
				switch r.Header.Get(reqcommon.EPPProfileHeaderKey) {
				case gateway.PhasePrefill:
					prefills.Add(1)
					_ = json.NewEncoder(w).Encode(map[string]any{
						reqcommon.FieldKVTransferParams: map[string]any{reqcommon.FieldRemoteBlockIDs: []any{1}},
						reqcommon.FieldUsage:            block(48, 16),
					})
				case gateway.PhaseDecode:
					_ = json.NewDecoder(r.Body).Decode(&decodeBody)
					_ = json.NewEncoder(w).Encode(map[string]any{reqcommon.FieldUsage: block(0, 64)})
				}
			}))
			defer gwServer.Close()

			gwClient := gateway.New(config.GatewayConfig{Address: gwServer.URL})
			params := map[string]any{ParamKVConnector: tc.kvConnector}
			prefillStep, err := NewPrefillStep(gwClient, params)
			require.NoError(t, err)
			decodeStep, err := NewDecodeStep(gwClient, params)
			require.NoError(t, err)

			if tc.forceStream {
				require.NoError(t, EnableForceStream([]pipeline.Step{decodeStep}, "1GiB", "256KiB", "buffered"))
			}

			recorder := httptest.NewRecorder()
			reqCtx := &pipeline.RequestContext{
				RequestID:        "test-prompt-logprobs",
				OriginalPath:     tc.path,
				Model:            "llama-3",
				KVTransferParams: map[string]any{},
				Body:             tc.body,
				ResponseWriter:   recorder,
			}
			require.NoError(t, prefillStep.Execute(t.Context(), reqCtx))
			require.NoError(t, decodeStep.Execute(t.Context(), reqCtx))

			require.Equal(t, tc.wantPrefills, prefills.Load())
			require.Equal(t, tc.wantPrefills > 0, reqCtx.PrefillRan)
			require.Equal(t, tc.wantPrefills == 0, reqCtx.PrefillSkipped)
			require.Equal(t, tc.wantCached, clientCachedTokens(t, recorder.Body.String()))
			require.Equal(t, tc.wantCreated, clientUsageCount(t, recorder.Body.String(), usage.CreatedCacheTokens))
			kvParams, _ := decodeBody[reqcommon.FieldKVTransferParams].(map[string]any)
			require.Equal(t, tc.wantPrefills > 0, reqcommon.NIXLHasRemoteBlockIDs(kvParams))
			require.NotContains(t, decodeBody, reqcommon.FieldStream)
		})
	}
}

func TestResponseHeaders_FlowFromPrefillToDecode(t *testing.T) {
	var decodeHeaders http.Header

	gwServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Header.Get(reqcommon.EPPProfileHeaderKey) {
		case gateway.PhasePrefill:
			w.Header().Set("X-LLM-D-Disagg-Revision", "revision-b")
			w.Header().Set("X-Disagg-Slice", "nvl72-domain-2")
			w.Header().Set("X-Worker-Only", "must-not-be-forwarded")
			_ = json.NewEncoder(w).Encode(map[string]any{"kv_transfer_params": map[string]any{}})

		case gateway.PhaseDecode:
			decodeHeaders = r.Header.Clone()
			_ = json.NewEncoder(w).Encode(map[string]any{
				"choices": []map[string]any{
					{"message": map[string]any{"role": "assistant", "content": "done"}},
				},
			})

		default:
			http.Error(w, "not found", http.StatusNotFound)
		}
	}))
	defer gwServer.Close()

	gwClient := gateway.New(config.GatewayConfig{Address: gwServer.URL})
	prefillStep, err := NewPrefillStep(gwClient, map[string]any{})
	if err != nil {
		t.Fatalf("build prefill step: %v", err)
	}

	reqCtx := &pipeline.RequestContext{
		RequestID:    "test-header-flow",
		OriginalPath: reqcommon.PathChatCompletions,
		OriginalHeaders: http.Header{
			"X-LLM-D-Disagg-Revision": {"client-revision"},
			"X-Disagg-Slice":          {"client-slice"},
		},
		Body: map[string]any{
			"model":    "llama-3",
			"messages": []any{map[string]any{"role": "user", "content": "hello"}},
		},
	}

	decodeStep, err := NewDecodeStep(gwClient, map[string]any{})
	if err != nil {
		t.Fatalf("build decode step: %v", err)
	}
	reqCtx.ResponseWriter = httptest.NewRecorder()
	p, err := pipeline.NewWithForwardResponseHeaders(
		[]pipeline.Step{prefillStep, decodeStep},
		[]string{"X-LLM-D-Disagg-Revision", "x-disagg-slice"},
	)
	if err != nil {
		t.Fatalf("build pipeline: %v", err)
	}
	if err := p.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("pipeline failed: %v", err)
	}

	if got := decodeHeaders.Get("X-LLM-D-Disagg-Revision"); got != "revision-b" {
		t.Errorf("decode revision header = %q, want %q", got, "revision-b")
	}
	if got := decodeHeaders.Get("X-Disagg-Slice"); got != "nvl72-domain-2" {
		t.Errorf("decode slice header = %q, want %q", got, "nvl72-domain-2")
	}
	if got := decodeHeaders.Get("X-Worker-Only"); got != "" {
		t.Errorf("unconfigured response header was forwarded: %q", got)
	}
}

// A decode worker that received KV blocks from prefill counts them as its own
// prompt-cache hits, so the count the client must see is the prefill worker's.
func TestCachedTokens_FlowFromPrefillToDecode(t *testing.T) {
	const (
		prefillCachedTokens = 11
		decodeCachedTokens  = 500
	)

	tests := []struct {
		name   string
		path   string
		stream bool
	}{
		{name: "non-streaming", path: reqcommon.PathChatCompletions},
		{name: "streaming", path: reqcommon.PathChatCompletions, stream: true},
		// Responses reports its counts under input_tokens_details.
		{name: "responses", path: reqcommon.PathResponses},
		{name: "responses streaming", path: reqcommon.PathResponses, stream: true},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			responses := test.path == reqcommon.PathResponses
			gwServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.Header.Get(reqcommon.EPPProfileHeaderKey) {
				case gateway.PhasePrefill:
					_ = json.NewEncoder(w).Encode(map[string]any{
						"kv_transfer_params": map[string]any{"block_id": "block-1", "remote_block_ids": []any{1}},
						"usage":              usageBlockFor(responses, prefillCachedTokens),
					})
				case gateway.PhaseDecode:
					if test.stream {
						writeUsageSSE(t, w, usageBlockFor(responses, decodeCachedTokens))
						return
					}
					_ = json.NewEncoder(w).Encode(map[string]any{"usage": usageBlockFor(responses, decodeCachedTokens)})
				default:
					http.Error(w, "not found", http.StatusNotFound)
				}
			}))
			defer gwServer.Close()

			gwClient := gateway.New(config.GatewayConfig{Address: gwServer.URL})
			reqCtx := cachedTokensRequestContext(test.stream)
			reqCtx.OriginalPath = test.path

			prefillStep, _ := NewPrefillStep(gwClient, map[string]any{ParamKVConnector: kv.NIXL})
			if err := prefillStep.Execute(context.Background(), reqCtx); err != nil {
				t.Fatalf("prefill failed: %v", err)
			}
			switch got := reqCtx.PrefillCachedTokens; {
			case got == nil:
				t.Fatalf("prefill reported no cached-token count, want %d", prefillCachedTokens)
			case *got != prefillCachedTokens:
				t.Fatalf("prefill cached tokens = %d, want %d", *got, prefillCachedTokens)
			}

			decodeStep, _ := NewDecodeStep(gwClient, map[string]any{ParamKVConnector: kv.NIXL})
			recorder := httptest.NewRecorder()
			reqCtx.ResponseWriter = recorder
			if err := decodeStep.Execute(context.Background(), reqCtx); err != nil {
				t.Fatalf("decode failed: %v", err)
			}

			if got := clientCachedTokens(t, recorder.Body.String()); got != prefillCachedTokens {
				t.Errorf("client cached_tokens = %d, want the prefill worker's %d", got, prefillCachedTokens)
			}
			// The rewrite must stay inside the schema the route reports in.
			if responses && strings.Contains(recorder.Body.String(), reqcommon.FieldPromptTokensDetails) {
				t.Errorf("responses body carries %s: %s", reqcommon.FieldPromptTokensDetails, recorder.Body.String())
			}
			if test.stream && !strings.Contains(recorder.Body.String(), reqcommon.SSEDoneMarker) {
				t.Errorf("rewritten stream dropped the done marker: %s", recorder.Body.String())
			}
		})
	}
}

// With nothing measured on the prefill side, the decode worker's own count is
// the only one there is, and the client must see it rather than a fabricated
// zero. A prefill response carrying no usage block at all is what the tokens-in
// configuration produces: with worker_format tokens, prefill answers on
// /inference/v1/generate while decode answers on the client's own route.
func TestCachedTokens_KeepsTheWorkerCountWithoutAPrefillMeasurement(t *testing.T) {
	const decodeCachedTokens = 500

	tests := []struct {
		name        string
		prefillBody map[string]any
		connector   string
		runPrefill  bool
	}{
		{name: "no prefill step"},
		{
			name:        "prefill response without a usage block",
			prefillBody: map[string]any{"kv_transfer_params": map[string]any{"remote_block_ids": []any{1}}},
			connector:   kv.NIXL,
			runPrefill:  true,
		},
		{
			// No blocks moved, so decode recomputes the prompt and nothing
			// inflates the count it reports.
			name:        "kv-nixl handoff that produced no transfer params",
			prefillBody: map[string]any{"usage": usageBlock(11)},
			connector:   kv.NIXL,
			runPrefill:  true,
		},
		{
			name: "kv-nixl params without remote block IDs",
			prefillBody: map[string]any{
				"kv_transfer_params": map[string]any{"remote_host": "prefill"},
				"usage":              usageBlock(11),
			},
			connector:  kv.NIXL,
			runPrefill: true,
		},
		{
			// vLLM without --enable-prompt-tokens-details sends a usage block
			// with no details object however many tokens were cached.
			name: "prefill usage without prompt token details",
			prefillBody: map[string]any{
				"kv_transfer_params": map[string]any{"remote_block_ids": []any{1}},
				"usage":              map[string]any{"prompt_tokens": 64},
			},
			connector:  kv.NIXL,
			runPrefill: true,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			gwServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Header.Get(reqcommon.EPPProfileHeaderKey) == gateway.PhasePrefill {
					_ = json.NewEncoder(w).Encode(test.prefillBody)
					return
				}
				_ = json.NewEncoder(w).Encode(map[string]any{"usage": usageBlock(decodeCachedTokens)})
			}))
			defer gwServer.Close()

			gwClient := gateway.New(config.GatewayConfig{Address: gwServer.URL})
			reqCtx := cachedTokensRequestContext(false)

			if test.runPrefill {
				prefillStep, _ := NewPrefillStep(gwClient, map[string]any{ParamKVConnector: test.connector})
				if err := prefillStep.Execute(context.Background(), reqCtx); err != nil {
					t.Fatalf("prefill failed: %v", err)
				}
				if reqCtx.PrefillCachedTokens != nil {
					t.Errorf("prefill claimed a count of %d from a response that reported none", *reqCtx.PrefillCachedTokens)
				}
			}

			decodeStep, _ := NewDecodeStep(gwClient, map[string]any{ParamKVConnector: kv.NIXL})
			recorder := httptest.NewRecorder()
			reqCtx.ResponseWriter = recorder
			if err := decodeStep.Execute(context.Background(), reqCtx); err != nil {
				t.Fatalf("decode failed: %v", err)
			}

			if got := clientCachedTokens(t, recorder.Body.String()); got != decodeCachedTokens {
				t.Errorf("client cached_tokens = %d, want the decode worker's %d", got, decodeCachedTokens)
			}
		})
	}
}

// A prefill usage block without a details object measured nothing: vLLM without
// --enable-prompt-tokens-details sends one however many tokens were cached. The
// details the decode worker sent, including their absence, reach the client
// unchanged rather than being replaced with a fabricated zero.
func TestCachedTokens_AbsentDetailsStayAbsent(t *testing.T) {
	for _, stream := range []bool{false, true} {
		name := "non-streaming"
		if stream {
			name = "streaming"
		}
		t.Run(name, func(t *testing.T) {
			usageWithoutDetails := map[string]any{"prompt_tokens": 64, "completion_tokens": 1, "total_tokens": 65}
			gwServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.Header.Get(reqcommon.EPPProfileHeaderKey) {
				case gateway.PhasePrefill:
					_ = json.NewEncoder(w).Encode(map[string]any{
						"kv_transfer_params": map[string]any{"remote_block_ids": []any{1}},
						"usage":              usageWithoutDetails,
					})
				case gateway.PhaseDecode:
					if stream {
						writeUsageSSE(t, w, usageWithoutDetails)
						return
					}
					_ = json.NewEncoder(w).Encode(map[string]any{"usage": usageWithoutDetails})
				default:
					http.Error(w, "not found", http.StatusNotFound)
				}
			}))
			defer gwServer.Close()

			gwClient := gateway.New(config.GatewayConfig{Address: gwServer.URL})
			reqCtx := cachedTokensRequestContext(stream)

			prefillStep, _ := NewPrefillStep(gwClient, map[string]any{ParamKVConnector: kv.NIXL})
			if err := prefillStep.Execute(context.Background(), reqCtx); err != nil {
				t.Fatalf("prefill failed: %v", err)
			}
			if reqCtx.PrefillCachedTokens != nil {
				t.Errorf("prefill claimed a count of %d from a usage block that reported none", *reqCtx.PrefillCachedTokens)
			}

			decodeStep, _ := NewDecodeStep(gwClient, map[string]any{ParamKVConnector: kv.NIXL})
			recorder := httptest.NewRecorder()
			reqCtx.ResponseWriter = recorder
			if err := decodeStep.Execute(context.Background(), reqCtx); err != nil {
				t.Fatalf("decode failed: %v", err)
			}

			if strings.Contains(recorder.Body.String(), reqcommon.FieldPromptTokensDetails) {
				t.Errorf("client body carries %s: %s", reqcommon.FieldPromptTokensDetails, recorder.Body.String())
			}
		})
	}
}

// kv-shared-storage transfers through the filesystem and returns no wire
// fields, so empty kv_transfer_params is its normal successful handoff and the
// prefill worker's count still describes the prompt.
func TestCachedTokens_SharedStorageWithoutTransferParamsStillRewrites(t *testing.T) {
	const (
		prefillCachedTokens = 11
		decodeCachedTokens  = 500
	)

	gwServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get(reqcommon.EPPProfileHeaderKey) == gateway.PhasePrefill {
			_ = json.NewEncoder(w).Encode(map[string]any{"usage": usageBlock(prefillCachedTokens)})
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"usage": usageBlock(decodeCachedTokens)})
	}))
	defer gwServer.Close()

	gwClient := gateway.New(config.GatewayConfig{Address: gwServer.URL})
	reqCtx := cachedTokensRequestContext(false)

	prefillStep, _ := NewPrefillStep(gwClient, map[string]any{ParamKVConnector: kv.SharedStorage})
	if err := prefillStep.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("prefill failed: %v", err)
	}

	decodeStep, _ := NewDecodeStep(gwClient, map[string]any{ParamKVConnector: kv.SharedStorage})
	recorder := httptest.NewRecorder()
	reqCtx.ResponseWriter = recorder
	if err := decodeStep.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("decode failed: %v", err)
	}

	if got := clientCachedTokens(t, recorder.Body.String()); got != prefillCachedTokens {
		t.Errorf("client cached_tokens = %d, want the prefill worker's %d", got, prefillCachedTokens)
	}
}

// TestAcceptEncoding_UpstreamGzipIsDecodedByTheCoordinator runs prefill and
// decode against a gateway that gzips its responses. http.Transport decompresses
// only the gzip it negotiated itself, so the client's Accept-Encoding must stay
// off the upstream requests.
func TestAcceptEncoding_UpstreamGzipIsDecodedByTheCoordinator(t *testing.T) {
	const (
		prefillCachedTokens = 11
		decodeCachedTokens  = 500
	)

	gwServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		cachedTokens := decodeCachedTokens
		if r.Header.Get(reqcommon.EPPProfileHeaderKey) == gateway.PhasePrefill {
			cachedTokens = prefillCachedTokens
		}
		w.Header().Set("Content-Encoding", "gzip")
		gz := gzip.NewWriter(w)
		_ = json.NewEncoder(gz).Encode(map[string]any{"usage": usageBlock(cachedTokens)})
		_ = gz.Close()
	}))
	defer gwServer.Close()

	gwClient := gateway.New(config.GatewayConfig{Address: gwServer.URL})
	reqCtx := cachedTokensRequestContext(false)
	reqCtx.OriginalHeaders = http.Header{"Accept-Encoding": {"gzip, deflate, br"}}

	prefillStep, _ := NewPrefillStep(gwClient, map[string]any{ParamKVConnector: kv.SharedStorage})
	if err := prefillStep.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("prefill failed: %v", err)
	}

	decodeStep, _ := NewDecodeStep(gwClient, map[string]any{ParamKVConnector: kv.SharedStorage})
	recorder := httptest.NewRecorder()
	reqCtx.ResponseWriter = recorder
	if err := decodeStep.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("decode failed: %v", err)
	}

	if got := recorder.Header().Get("Content-Encoding"); got != "" {
		t.Errorf("client Content-Encoding = %q, want none", got)
	}
	if got := clientCachedTokens(t, recorder.Body.String()); got != prefillCachedTokens {
		t.Errorf("client cached_tokens = %d, want the prefill worker's %d", got, prefillCachedTokens)
	}
}

func cachedTokensRequestContext(stream bool) *pipeline.RequestContext {
	return &pipeline.RequestContext{
		RequestID:        "test-cached-tokens",
		OriginalPath:     reqcommon.PathChatCompletions,
		Model:            "llama-3",
		Stream:           stream,
		KVTransferParams: make(map[string]any),
		Body: map[string]any{
			"model":    "llama-3",
			"stream":   stream,
			"messages": []any{map[string]any{"role": "user", "content": "hello"}},
		},
	}
}

func usageBlock(cachedTokens int) map[string]any {
	return map[string]any{
		reqcommon.FieldPromptTokens:        64,
		reqcommon.FieldPromptTokensDetails: map[string]any{reqcommon.FieldCachedTokens: cachedTokens},
	}
}

// usageBlockFor returns the usage block the route reports in: Responses counts
// input tokens with details under input_tokens_details.
func usageBlockFor(responses bool, cachedTokens int) map[string]any {
	if !responses {
		return usageBlock(cachedTokens)
	}
	return map[string]any{
		reqcommon.FieldInputTokens:        64,
		reqcommon.FieldInputTokensDetails: map[string]any{reqcommon.FieldCachedTokens: cachedTokens},
	}
}

// writeUsageSSE sends a content frame, the usage frame, and the done marker, the
// shape vLLM streams for stream_options.include_usage.
func writeUsageSSE(t *testing.T, w http.ResponseWriter, block map[string]any) {
	t.Helper()
	w.Header().Set("Content-Type", "text/event-stream")
	frames := []map[string]any{
		{"choices": []any{map[string]any{"delta": map[string]any{"content": "hi"}}}},
		{"choices": []any{}, "usage": block},
	}
	for _, frame := range frames {
		encoded, err := json.Marshal(frame)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write([]byte(reqcommon.SSEDataPrefix + string(encoded) + "\n\n")); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := w.Write([]byte(reqcommon.SSEDataPrefix + reqcommon.SSEDoneMarker + "\n\n")); err != nil {
		t.Fatal(err)
	}
}

// clientCachedTokens reads usage.prompt_tokens_details.cached_tokens out of the
// response the client received, whether it is one JSON document or an SSE stream.
func clientCachedTokens(t *testing.T, body string) int {
	return clientUsageCount(t, body, usage.CachedTokens)
}

// clientUsageCount reads the first count read reports out of the response the
// client received, whether it is one JSON document or an SSE stream.
func clientUsageCount(t *testing.T, body string, read func(any) (int, bool)) int {
	t.Helper()
	documents := []string{body}
	if strings.HasPrefix(body, reqcommon.SSEDataPrefix) {
		documents = nil
		for line := range strings.SplitSeq(body, "\n") {
			data, ok := strings.CutPrefix(line, reqcommon.SSEDataPrefix)
			if ok && strings.TrimSpace(data) != reqcommon.SSEDoneMarker {
				documents = append(documents, data)
			}
		}
	}
	for _, document := range documents {
		var parsed map[string]any
		if err := json.Unmarshal([]byte(document), &parsed); err != nil {
			t.Fatalf("unmarshal %s: %v", document, err)
		}
		if count, ok := read(parsed[reqcommon.FieldUsage]); ok {
			return count
		}
	}
	t.Fatalf("no usage count in the response the client received: %s", body)
	return 0
}

func TestResponseHeaders_FlowFromConditionalDecodeMiss(t *testing.T) {
	for _, tc := range []struct {
		name          string
		probeRevision string
		forceStream   bool
	}{
		{name: "miss carries the revision", probeRevision: "revision-b"},
		{name: "miss without the revision", probeRevision: ""},
		{name: "forced miss carries the revision", probeRevision: "revision-b", forceStream: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			forEachMissStatus(t, func(t *testing.T, status int) {
				runConditionalDecodeMissHeaderFlow(t, status, tc.probeRevision, tc.forceStream)
			})
		})
	}
}

func runConditionalDecodeMissHeaderFlow(t *testing.T, missStatus int, probeRevision string, forceStream bool) {
	t.Helper()
	var prefillHeaders, decodeHeaders http.Header
	var probeStream any

	gwServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Header.Get(routing.PreferHeader) == routing.PreferIfAvailable:
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			probeStream = body["stream"]
			if probeRevision != "" {
				w.Header().Set("X-LLM-D-Disagg-Revision", probeRevision)
			}
			w.WriteHeader(missStatus)

		case r.Header.Get(reqcommon.EPPProfileHeaderKey) == gateway.PhasePrefill:
			prefillHeaders = r.Header.Clone()
			_ = json.NewEncoder(w).Encode(map[string]any{"kv_transfer_params": map[string]any{}})

		case r.Header.Get(reqcommon.EPPProfileHeaderKey) == gateway.PhaseDecode:
			decodeHeaders = r.Header.Clone()
			if forceStream {
				sseReply(condForcedFrames...)(w, r)
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"choices": []map[string]any{
					{"message": map[string]any{"role": "assistant", "content": "done"}},
				},
			})

		default:
			http.Error(w, "not found", http.StatusNotFound)
		}
	}))
	defer gwServer.Close()

	gwClient := gateway.New(config.GatewayConfig{Address: gwServer.URL})
	conditionalDecodeStep, err := NewConditionalDecodeStep(gwClient, nil)
	if err != nil {
		t.Fatalf("build conditional-decode step: %v", err)
	}
	prefillStep, err := NewPrefillStep(gwClient, map[string]any{})
	if err != nil {
		t.Fatalf("build prefill step: %v", err)
	}
	decodeStep, err := NewDecodeStep(gwClient, map[string]any{})
	if err != nil {
		t.Fatalf("build decode step: %v", err)
	}
	if forceStream {
		if err := EnableForceStream([]pipeline.Step{conditionalDecodeStep, prefillStep, decodeStep}, "", "", ""); err != nil {
			t.Fatalf("enable force-stream: %v", err)
		}
	}

	reqCtx := &pipeline.RequestContext{
		RequestID:    "test-conditional-decode-header-flow",
		OriginalPath: reqcommon.PathChatCompletions,
		Body: map[string]any{
			"model":    "llama-3",
			"messages": []any{map[string]any{"role": "user", "content": "hello"}},
		},
		ResponseWriter: httptest.NewRecorder(),
	}
	p, err := pipeline.NewWithForwardResponseHeaders(
		[]pipeline.Step{conditionalDecodeStep, prefillStep, decodeStep},
		[]string{"X-LLM-D-Disagg-Revision"},
	)
	if err != nil {
		t.Fatalf("build pipeline: %v", err)
	}
	if err := p.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("pipeline failed: %v", err)
	}

	if forceStream && probeStream != true {
		t.Fatalf("probe stream = %v, want the forced probe", probeStream)
	}
	if got := prefillHeaders.Get("X-LLM-D-Disagg-Revision"); got != probeRevision {
		t.Errorf("prefill revision header = %q, want %q", got, probeRevision)
	}
	if got := decodeHeaders.Get("X-LLM-D-Disagg-Revision"); got != probeRevision {
		t.Errorf("decode revision header = %q, want %q", got, probeRevision)
	}
}

// A decode worker never runs the prefill, so the count of tokens the prefill
// stage wrote to the KV/prefix cache, which vLLM reports at
// prompt_tokens_details.created_cache_tokens on the chat route and at
// input_tokens_details.cache_write_tokens on the Responses route, arrives at
// the client as the prefill worker's measurement, not the decode worker's
// zero.
func TestCreatedCacheTokens_FlowFromPrefillToDecode(t *testing.T) {
	const (
		prefillCachedTokens       = 0
		prefillCreatedCacheTokens = 4608
		decodeCachedTokens        = 500
		decodeCreatedCacheTokens  = 0
	)

	tests := []struct {
		name   string
		path   string
		stream bool
	}{
		{name: "non-streaming", path: reqcommon.PathChatCompletions},
		{name: "streaming", path: reqcommon.PathChatCompletions, stream: true},
		{name: "responses", path: reqcommon.PathResponses},
		{name: "responses streaming", path: reqcommon.PathResponses, stream: true},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			responses := test.path == reqcommon.PathResponses
			gwServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.Header.Get(reqcommon.EPPProfileHeaderKey) {
				case gateway.PhasePrefill:
					_ = json.NewEncoder(w).Encode(map[string]any{
						"kv_transfer_params": map[string]any{"block_id": "block-1", "remote_block_ids": []any{1}},
						"usage":              usageBlockForCounts(responses, prefillCachedTokens, prefillCreatedCacheTokens),
					})
				case gateway.PhaseDecode:
					if test.stream {
						writeUsageSSE(t, w, usageBlockForCounts(responses, decodeCachedTokens, decodeCreatedCacheTokens))
						return
					}
					_ = json.NewEncoder(w).Encode(map[string]any{"usage": usageBlockForCounts(responses, decodeCachedTokens, decodeCreatedCacheTokens)})
				default:
					http.Error(w, "not found", http.StatusNotFound)
				}
			}))
			defer gwServer.Close()

			gwClient := gateway.New(config.GatewayConfig{Address: gwServer.URL})
			reqCtx := cachedTokensRequestContext(test.stream)
			reqCtx.OriginalPath = test.path

			prefillStep, _ := NewPrefillStep(gwClient, map[string]any{ParamKVConnector: kv.NIXL})
			if err := prefillStep.Execute(context.Background(), reqCtx); err != nil {
				t.Fatalf("prefill failed: %v", err)
			}
			switch got := reqCtx.PrefillCreatedCacheTokens; {
			case got == nil:
				t.Fatalf("prefill reported no created-cache-token count, want %d", prefillCreatedCacheTokens)
			case *got != prefillCreatedCacheTokens:
				t.Fatalf("prefill created cache tokens = %d, want %d", *got, prefillCreatedCacheTokens)
			}

			decodeStep, _ := NewDecodeStep(gwClient, map[string]any{ParamKVConnector: kv.NIXL})
			recorder := httptest.NewRecorder()
			reqCtx.ResponseWriter = recorder
			if err := decodeStep.Execute(context.Background(), reqCtx); err != nil {
				t.Fatalf("decode failed: %v", err)
			}

			if got := clientCreatedCacheTokens(t, recorder.Body.String()); got != prefillCreatedCacheTokens {
				t.Errorf("client created_cache_tokens = %d, want the prefill worker's %d", got, prefillCreatedCacheTokens)
			}
			if test.stream && !strings.Contains(recorder.Body.String(), reqcommon.SSEDoneMarker) {
				t.Errorf("rewritten stream dropped the done marker: %s", recorder.Body.String())
			}
		})
	}
}

// A prefill response that measured no cache-write count leaves the decode
// worker's own measurement, or its absence, unchanged: vLLM reports no
// created_cache_tokens without --enable-prompt-tokens-details, and a decode
// worker that recomputes the prompt writes the cache itself.
func TestCreatedCacheTokens_KeepsTheWorkerCountWithoutAPrefillMeasurement(t *testing.T) {
	const decodeCreatedCacheTokens = 1920

	tests := []struct {
		name        string
		prefillBody map[string]any
		connector   string
		runPrefill  bool
	}{
		{name: "no prefill step"},
		{
			name:        "prefill response without a usage block",
			prefillBody: map[string]any{"kv_transfer_params": map[string]any{"remote_block_ids": []any{1}}},
			connector:   kv.NIXL,
			runPrefill:  true,
		},
		{
			// No blocks moved, so decode recomputes the prompt and writes the
			// cache itself.
			name: "kv-nixl handoff that produced no transfer params",
			prefillBody: map[string]any{
				"usage": usageBlockWithCounts(11, 4608),
			},
			connector:  kv.NIXL,
			runPrefill: true,
		},
		{
			name: "kv-nixl params without remote block IDs",
			prefillBody: map[string]any{
				"kv_transfer_params": map[string]any{"remote_host": "prefill"},
				"usage":              usageBlockWithCounts(11, 4608),
			},
			connector:  kv.NIXL,
			runPrefill: true,
		},
		{
			name: "prefill usage without prompt token details",
			prefillBody: map[string]any{
				"kv_transfer_params": map[string]any{"remote_block_ids": []any{1}},
				"usage":              map[string]any{"prompt_tokens": 64},
			},
			connector:  kv.NIXL,
			runPrefill: true,
		},
		{
			// A prefiller that measured hits only, the shape vLLM without
			// --enable-prompt-tokens-details reports.
			name: "prefill details without a cache-write count",
			prefillBody: map[string]any{
				"kv_transfer_params": map[string]any{"remote_block_ids": []any{1}},
				"usage": map[string]any{
					"prompt_tokens":         64,
					"prompt_tokens_details": map[string]any{"cached_tokens": 11},
				},
			},
			connector:  kv.NIXL,
			runPrefill: true,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			gwServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Header.Get(reqcommon.EPPProfileHeaderKey) == gateway.PhasePrefill {
					_ = json.NewEncoder(w).Encode(test.prefillBody)
					return
				}
				_ = json.NewEncoder(w).Encode(map[string]any{"usage": usageBlockWithCounts(500, decodeCreatedCacheTokens)})
			}))
			defer gwServer.Close()

			gwClient := gateway.New(config.GatewayConfig{Address: gwServer.URL})
			reqCtx := cachedTokensRequestContext(false)

			if test.runPrefill {
				prefillStep, _ := NewPrefillStep(gwClient, map[string]any{ParamKVConnector: test.connector})
				if err := prefillStep.Execute(context.Background(), reqCtx); err != nil {
					t.Fatalf("prefill failed: %v", err)
				}
				if reqCtx.PrefillCreatedCacheTokens != nil {
					t.Errorf("prefill claimed a count of %d from a response that reported none", *reqCtx.PrefillCreatedCacheTokens)
				}
			}

			decodeStep, _ := NewDecodeStep(gwClient, map[string]any{ParamKVConnector: kv.NIXL})
			recorder := httptest.NewRecorder()
			reqCtx.ResponseWriter = recorder
			if err := decodeStep.Execute(context.Background(), reqCtx); err != nil {
				t.Fatalf("decode failed: %v", err)
			}

			if got := clientCreatedCacheTokens(t, recorder.Body.String()); got != decodeCreatedCacheTokens {
				t.Errorf("client created_cache_tokens = %d, want the decode worker's %d", got, decodeCreatedCacheTokens)
			}
		})
	}
}

func usageBlockWithCounts(cachedTokens, createdCacheTokens int) map[string]any {
	return map[string]any{
		reqcommon.FieldPromptTokens: 64,
		reqcommon.FieldPromptTokensDetails: map[string]any{
			reqcommon.FieldCachedTokens:       cachedTokens,
			reqcommon.FieldCreatedCacheTokens: createdCacheTokens,
		},
	}
}

// usageBlockForCounts returns the usage block the route reports in: Responses
// counts input tokens with details under input_tokens_details and reports the
// cache-write count at cache_write_tokens.
func usageBlockForCounts(responses bool, cachedTokens, createdCacheTokens int) map[string]any {
	if !responses {
		return usageBlockWithCounts(cachedTokens, createdCacheTokens)
	}
	return map[string]any{
		reqcommon.FieldInputTokens: 64,
		reqcommon.FieldInputTokensDetails: map[string]any{
			reqcommon.FieldCachedTokens:     cachedTokens,
			reqcommon.FieldCacheWriteTokens: createdCacheTokens,
		},
	}
}

// clientCreatedCacheTokens reads the cache-write count out of the response the
// client received, under either field name the routes report.
func clientCreatedCacheTokens(t *testing.T, body string) int {
	return clientUsageCount(t, body, usage.CreatedCacheTokens)
}

func TestEncodeToDecode_ECTransferParamsFlow(t *testing.T) {
	noRemoteKV := map[string]any{
		reqcommon.FieldDoRemoteDecode:  false,
		reqcommon.FieldDoRemotePrefill: false,
	}
	wantEC := map[string]any{
		"img-hash-1": map[string]any{"peer_host": "10.0.0.1", "peer_port": float64(5501)},
		"img-hash-2": map[string]any{"peer_host": "10.0.0.2", "peer_port": float64(5502)},
	}

	tests := []struct {
		name   string
		path   string
		stream bool
		body   map[string]any
	}{
		{
			name: "chat_completions_non_streaming",
			path: reqcommon.PathChatCompletions,
			body: map[string]any{
				"model":  "llama-3",
				"stream": false,
				"messages": []any{
					map[string]any{
						"role": reqcommon.RoleUser,
						"content": []any{
							map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64,aW1nMQ=="}},
							map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64,aW1nMg=="}},
						},
					},
				},
			},
		},
		{
			name:   "chat_completions_streaming",
			path:   reqcommon.PathChatCompletions,
			stream: true,
			body: map[string]any{
				"model":  "llama-3",
				"stream": true,
				"messages": []any{
					map[string]any{
						"role": reqcommon.RoleUser,
						"content": []any{
							map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64,aW1nMQ=="}},
							map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64,aW1nMg=="}},
						},
					},
				},
			},
		},
		{
			name: "responses_non_streaming",
			path: reqcommon.PathResponses,
			body: map[string]any{
				"model": "llama-3",
				"input": []any{
					map[string]any{
						"role": reqcommon.RoleUser,
						"content": []any{
							map[string]any{"type": "input_image", "image_url": "data:image/png;base64,aW1nMQ=="},
							map[string]any{"type": "input_image", "image_url": "data:image/png;base64,aW1nMg=="},
						},
					},
				},
			},
		},
		{
			name: "messages_non_streaming",
			path: reqcommon.PathMessages,
			body: map[string]any{
				"model":      "llama-3",
				"max_tokens": 32,
				"messages": []any{
					map[string]any{
						"role": reqcommon.RoleUser,
						"content": []any{
							map[string]any{"type": "image", "source": map[string]any{"type": "base64", "media_type": "image/png", "data": "aW1nMQ=="}},
							map[string]any{"type": "image", "source": map[string]any{"type": "base64", "media_type": "image/png", "data": "aW1nMg=="}},
						},
					},
				},
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var decodeBody map[string]any
			gwServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				raw, err := io.ReadAll(r.Body)
				if err != nil {
					t.Errorf("read request body: %v", err)
					http.Error(w, "read failed", http.StatusInternalServerError)
					return
				}
				var parsed map[string]any
				if err := json.Unmarshal(raw, &parsed); err != nil {
					t.Errorf("unmarshal request body: %v", err)
					http.Error(w, "bad json", http.StatusBadRequest)
					return
				}
				switch r.Header.Get(reqcommon.EPPProfileHeaderKey) {
				case gateway.PhaseEncode:
					if strings.Contains(string(raw), "aW1nMQ==") {
						_ = json.NewEncoder(w).Encode(map[string]any{
							reqcommon.FieldECTransferParams: map[string]any{
								"img-hash-1": map[string]any{"peer_host": "10.0.0.1", "peer_port": float64(5501)},
							},
						})
						return
					}
					_ = json.NewEncoder(w).Encode(map[string]any{
						reqcommon.FieldECTransferParams: map[string]any{
							"img-hash-2": map[string]any{"peer_host": "10.0.0.2", "peer_port": float64(5502)},
						},
					})
				case gateway.PhaseDecode:
					decodeBody = parsed
					if tc.stream {
						w.Header().Set("Content-Type", "text/event-stream")
						_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n")
						return
					}
					_ = json.NewEncoder(w).Encode(map[string]any{"choices": []map[string]any{}})
				default:
					http.Error(w, "unexpected phase", http.StatusNotFound)
				}
			}))
			defer gwServer.Close()

			gwClient := gateway.New(config.GatewayConfig{Address: gwServer.URL})
			encodeStep, err := NewEncodeStep(gwClient, map[string]any{
				config.ParamWorkerFormat: config.WorkerFormatPassthrough,
				ParamECConnector:         ec.NIXL,
			})
			require.NoError(t, err)
			decodeStep, err := NewDecodeStep(gwClient, map[string]any{
				ParamKVConnector: kv.None,
				ParamECConnector: ec.NIXL,
			})
			require.NoError(t, err)

			reqCtx := &pipeline.RequestContext{
				RequestID:    "ed-flow-" + tc.name,
				OriginalPath: tc.path,
				Model:        "llama-3",
				Stream:       tc.stream,
				MultimodalEntries: []pipeline.MultimodalEntry{
					{Modality: reqcommon.ModalityImage, Hash: "img-hash-1", Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: 1}},
					{Modality: reqcommon.ModalityImage, Hash: "img-hash-2", Placeholder: pipeline.PlaceholderRange{Offset: 2, Length: 1}},
				},
				KVTransferParams: make(map[string]any),
				Body:             tc.body,
				ResponseWriter:   httptest.NewRecorder(),
			}

			require.NoError(t, encodeStep.Execute(t.Context(), reqCtx))
			require.Len(t, reqCtx.ECTransferParams, 2)
			require.NoError(t, decodeStep.Execute(t.Context(), reqCtx))
			require.NotNil(t, decodeBody)
			require.Equal(t, wantEC, decodeBody[reqcommon.FieldECTransferParams])
			require.Equal(t, noRemoteKV, decodeBody[reqcommon.FieldKVTransferParams])
		})
	}
}
