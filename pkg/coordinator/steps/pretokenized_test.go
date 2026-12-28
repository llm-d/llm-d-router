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
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

type recordedPreTokenizedCall struct {
	phase  string
	path   string
	prompt *reqcommon.PromptTokens
}

type preTokenizedCaptureTransport struct {
	mu      sync.Mutex
	calls   []recordedPreTokenizedCall
	respond func(*http.Request) *http.Response
}

func (c *preTokenizedCaptureTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.Body != nil {
		_, _ = io.Copy(io.Discard, req.Body)
		_ = req.Body.Close()
	}
	c.mu.Lock()
	c.calls = append(c.calls, recordedPreTokenizedCall{
		phase:  req.Header.Get(reqcommon.EPPProfileHeaderKey),
		path:   req.URL.Path,
		prompt: reqcommon.PreTokenizedPromptFromContext(req.Context()),
	})
	c.mu.Unlock()
	return c.respond(req), nil
}

func jsonHTTPResponse(status int, body string) *http.Response {
	return &http.Response{
		StatusCode: status,
		Header:     http.Header{"Content-Type": []string{reqcommon.ContentTypeJSON}},
		Body:       io.NopCloser(strings.NewReader(body)),
	}
}

func sseHTTPResponse(body string) *http.Response {
	return &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       io.NopCloser(strings.NewReader(body)),
	}
}

func TestPreTokenizedPrompt_BuilderEdgeCases(t *testing.T) {
	t.Parallel()

	t.Run("nil_or_empty_token_ids", func(t *testing.T) {
		t.Parallel()
		assert.Nil(t, preTokenizedPrompt(nil))
		assert.Nil(t, preTokenizedPrompt(&pipeline.RequestContext{}))
	})

	t.Run("sorts_multimodal_features_and_skips_invalid_spans", func(t *testing.T) {
		t.Parallel()
		reqCtx := &pipeline.RequestContext{
			OriginalPath: reqcommon.PathChatCompletions,
			TokenIDs:     []uint32{1, 10, 10, 20, 30, 30, 30},
			MultimodalEntries: []pipeline.MultimodalEntry{
				{
					Modality:    reqcommon.ModalityAudio,
					Hash:        "hash-audio",
					Placeholder: pipeline.PlaceholderRange{Offset: 4, Length: 3},
				},
				{
					Modality:    reqcommon.ModalityImage,
					Hash:        "hash-zero-len",
					Placeholder: pipeline.PlaceholderRange{Offset: 3, Length: 0},
				},
				{
					Modality:    reqcommon.ModalityImage,
					Hash:        "hash-neg",
					Placeholder: pipeline.PlaceholderRange{Offset: -1, Length: 2},
				},
				{
					Modality:    reqcommon.ModalityImage,
					Hash:        "hash-img",
					Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: 2},
				},
			},
		}
		got := preTokenizedPrompt(reqCtx)
		require.NotNil(t, got)
		assert.Equal(t, reqCtx.TokenIDs, got.TokenIDs)
		assert.Equal(t, []reqcommon.MultiModalFeature{
			{Modality: reqcommon.ModalityImage, Hash: "hash-img", Offset: 1, Length: 2},
			{Modality: reqcommon.ModalityAudio, Hash: "hash-audio", Offset: 4, Length: 3},
		}, got.MultiModalFeatures)
		// Repeated calls reuse the cached PromptTokens value on reqCtx.
		assert.Same(t, got, preTokenizedPrompt(reqCtx))
	})

	t.Run("nil_before_render_is_not_cached", func(t *testing.T) {
		t.Parallel()
		reqCtx := &pipeline.RequestContext{
			OriginalPath: reqcommon.PathChatCompletions,
		}
		assert.Nil(t, preTokenizedPrompt(reqCtx))
		reqCtx.TokenIDs = []uint32{1, 2, 3}
		got := preTokenizedPrompt(reqCtx)
		require.NotNil(t, got)
		assert.Equal(t, []uint32{1, 2, 3}, got.TokenIDs)
		assert.Same(t, got, preTokenizedPrompt(reqCtx))
	})

	t.Run("completions_with_truncate_prompt_tokens_returns_nil", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name string
			val  any
		}{
			{name: "decoded_float", val: float64(2)},
			{name: "raw_json_int", val: json.RawMessage("2")},
		} {
			withTruncate := &pipeline.RequestContext{
				OriginalPath: reqcommon.PathCompletions,
				TokenIDs:     []uint32{1, 2, 3, 4},
				Body: map[string]any{
					"model":                             testModelName,
					reqcommon.FieldTruncatePromptTokens: tc.val,
				},
			}
			assert.Nil(t, preTokenizedPrompt(withTruncate), tc.name)
		}

		for _, tc := range []struct {
			name string
			body map[string]any
		}{
			{name: "absent", body: map[string]any{"model": testModelName}},
			{name: "nil_value", body: map[string]any{"model": testModelName, reqcommon.FieldTruncatePromptTokens: nil}},
			{name: "raw_json_null", body: map[string]any{"model": testModelName, reqcommon.FieldTruncatePromptTokens: json.RawMessage("null")}},
			{name: "raw_json_padded_null", body: map[string]any{"model": testModelName, reqcommon.FieldTruncatePromptTokens: json.RawMessage(" null ")}},
		} {
			reqCtx := &pipeline.RequestContext{
				OriginalPath: reqcommon.PathCompletions,
				TokenIDs:     []uint32{1, 2, 3, 4},
				Body:         tc.body,
			}
			got := preTokenizedPrompt(reqCtx)
			require.NotNil(t, got, tc.name)
			assert.Equal(t, []uint32{1, 2, 3, 4}, got.TokenIDs, tc.name)
			assert.Nil(t, got.MultiModalFeatures, tc.name)
		}
	})
}

func TestWithPrefillPreTokenizedPrompt_ContentParts(t *testing.T) {
	gwClient := gateway.NewWithRoundTripper(http.DefaultTransport, "http://epp.local")
	require.True(t, gwClient.IsInProcess())

	for _, tc := range []struct {
		name       string
		body       map[string]any
		wantPrompt bool
	}{
		{name: "absent", body: map[string]any{}, wantPrompt: true},
		{name: "nil", body: map[string]any{"content_parts": nil}, wantPrompt: true},
		{name: "raw_message_null", body: map[string]any{"content_parts": json.RawMessage("null")}, wantPrompt: true},
		{name: "raw_message_empty_array", body: map[string]any{"content_parts": json.RawMessage("[]")}, wantPrompt: true},
		{name: "empty_any_slice", body: map[string]any{"content_parts": []any{}}, wantPrompt: true},
		{name: "empty_map_slice", body: map[string]any{"content_parts": []map[string]any{}}, wantPrompt: true},
		{name: "nonempty_raw_message_array", body: map[string]any{"content_parts": json.RawMessage(`[{"type":"image_url"}]`)}},
		{name: "nonempty_any_slice", body: map[string]any{"content_parts": []any{map[string]any{"type": "image_url"}}}},
		{name: "nonempty_map_slice", body: map[string]any{"content_parts": []map[string]any{{"type": "image_url"}}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tokenIDs := []uint32{1, 2, 3}
			reqCtx := &pipeline.RequestContext{TokenIDs: tokenIDs}
			inherited := &reqcommon.PromptTokens{TokenIDs: []uint32{9, 9}}
			inputCtx := reqcommon.WithPreTokenizedPrompt(t.Context(), inherited)
			ctx := withPrefillPreTokenizedPrompt(inputCtx, gwClient, reqCtx, tc.body)
			got := reqcommon.PreTokenizedPromptFromContext(ctx)
			if !tc.wantPrompt {
				assert.Nil(t, got)
				return
			}
			require.NotNil(t, got)
			require.NotNil(t, reqCtx.PreTokenized)
			assert.Same(t, reqCtx.PreTokenized, got)
			assert.NotSame(t, inherited, got)
			assert.Equal(t, tokenIDs, got.TokenIDs)
		})
	}
}

func TestSteps_AttachPreTokenizedPrompt(t *testing.T) {
	t.Parallel()

	fullTokens := []uint32{1, 100, 100, 100, 50, 200, 200, 99}
	entries := []pipeline.MultimodalEntry{
		{
			Modality:    reqcommon.ModalityImage,
			Hash:        "img-hash-1",
			KwargsData:  "kw-1",
			Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: 3},
		},
		{
			Modality:    reqcommon.ModalityImage,
			Hash:        "img-hash-2",
			KwargsData:  "kw-2",
			Placeholder: pipeline.PlaceholderRange{Offset: 5, Length: 2},
		},
	}
	wantFull := &reqcommon.PromptTokens{
		TokenIDs: fullTokens,
		MultiModalFeatures: []reqcommon.MultiModalFeature{
			{Modality: reqcommon.ModalityImage, Hash: "img-hash-1", Offset: 1, Length: 3},
			{Modality: reqcommon.ModalityImage, Hash: "img-hash-2", Offset: 5, Length: 2},
		},
	}

	t.Run("prefill_attaches_full_prompt_even_without_forward_prompt_token_ids", func(t *testing.T) {
		t.Parallel()
		rt := &preTokenizedCaptureTransport{
			respond: func(*http.Request) *http.Response {
				return jsonHTTPResponse(http.StatusOK, `{"kv_transfer_params":{"remote_block_ids":[1]}}`)
			},
		}
		gwClient := gateway.NewWithRoundTripper(rt, "http://epp.local")
		step, err := NewPrefillStep(gwClient, map[string]any{
			ParamKVConnector: "kv-shared-storage",
			ParamECConnector: "ec-shared-storage",
		})
		require.NoError(t, err)

		reqCtx := &pipeline.RequestContext{
			RequestID:         "req-prefill",
			OriginalPath:      reqcommon.PathChatCompletions,
			Model:             testModelName,
			Body:              map[string]any{"model": testModelName, "messages": []any{}},
			TokenIDs:          fullTokens,
			MultimodalEntries: entries,
		}
		require.NoError(t, step.Execute(context.Background(), reqCtx))
		require.Len(t, rt.calls, 1)
		assert.Equal(t, gateway.PhasePrefill, rt.calls[0].phase)
		assert.Equal(t, wantFull, rt.calls[0].prompt)

		// Subsequent decode reuses the cached PromptTokens pointer from reqCtx.
		decodeStep, err := NewDecodeStep(gwClient, map[string]any{
			ParamKVConnector: "kv-shared-storage",
			ParamECConnector: "ec-shared-storage",
		})
		require.NoError(t, err)
		reqCtx.ResponseWriter = httptest.NewRecorder()
		require.NoError(t, decodeStep.Execute(context.Background(), reqCtx))
		require.Len(t, rt.calls, 2)
		assert.Equal(t, gateway.PhaseDecode, rt.calls[1].phase)
		assert.Same(t, rt.calls[0].prompt, rt.calls[1].prompt)
	})

	t.Run("conditional_decode_passthrough_and_force_stream", func(t *testing.T) {
		t.Parallel()
		for _, forceStream := range []bool{false, true} {
			name := "passthrough"
			if forceStream {
				name = "force_stream"
			}
			t.Run(name, func(t *testing.T) {
				t.Parallel()
				rt := &preTokenizedCaptureTransport{
					respond: func(*http.Request) *http.Response {
						if forceStream {
							return sseHTTPResponse("data: {\"id\":\"1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
						}
						return jsonHTTPResponse(http.StatusNoContent, "")
					},
				}
				gwClient := gateway.NewWithRoundTripper(rt, "http://epp.local")
				rawStep, err := NewConditionalDecodeStep(gwClient, nil)
				require.NoError(t, err)
				step := rawStep.(*ConditionalDecodeStep)
				if forceStream {
					budget, bErr := parseForceStreamBudget("1MiB", "256KiB")
					require.NoError(t, bErr)
					step.enableForceStream(budget, forceStreamDeliveryBuffered)
				}

				reqCtx := &pipeline.RequestContext{
					RequestID:         "req-cond",
					OriginalPath:      reqcommon.PathChatCompletions,
					Model:             testModelName,
					Stream:            false,
					Body:              map[string]any{"model": testModelName, "stream": false, "messages": []any{}},
					TokenIDs:          fullTokens,
					MultimodalEntries: entries,
					ResponseWriter:    httptest.NewRecorder(),
				}
				err = step.Execute(context.Background(), reqCtx)
				if forceStream {
					require.ErrorIs(t, err, pipeline.ErrPipelineDone)
				} else {
					require.NoError(t, err)
				}
				require.Len(t, rt.calls, 1)
				assert.Equal(t, gateway.PhaseDecode, rt.calls[0].phase)
				assert.Equal(t, wantFull, rt.calls[0].prompt)
			})
		}
	})

	t.Run("decode_passthrough_and_force_stream", func(t *testing.T) {
		t.Parallel()
		for _, forceStream := range []bool{false, true} {
			name := "passthrough"
			if forceStream {
				name = "force_stream"
			}
			t.Run(name, func(t *testing.T) {
				t.Parallel()
				rt := &preTokenizedCaptureTransport{
					respond: func(*http.Request) *http.Response {
						if forceStream {
							return sseHTTPResponse("data: {\"id\":\"1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
						}
						return jsonHTTPResponse(http.StatusOK, `{"choices":[]}`)
					},
				}
				gwClient := gateway.NewWithRoundTripper(rt, "http://epp.local")
				rawStep, err := NewDecodeStep(gwClient, map[string]any{
					ParamKVConnector: "kv-none",
					ParamECConnector: "ec-shared-storage",
				})
				require.NoError(t, err)
				step := rawStep.(*DecodeStep)
				if forceStream {
					budget, bErr := parseForceStreamBudget("1MiB", "256KiB")
					require.NoError(t, bErr)
					step.enableForceStream(budget, forceStreamDeliveryBuffered)
				}

				reqCtx := &pipeline.RequestContext{
					RequestID:         "req-decode",
					OriginalPath:      reqcommon.PathChatCompletions,
					Model:             testModelName,
					Stream:            false,
					Body:              map[string]any{"model": testModelName, "stream": false, "messages": []any{}},
					TokenIDs:          fullTokens,
					MultimodalEntries: entries,
					ResponseWriter:    httptest.NewRecorder(),
				}
				require.NoError(t, step.Execute(context.Background(), reqCtx))
				require.Len(t, rt.calls, 1)
				assert.Equal(t, gateway.PhaseDecode, rt.calls[0].phase)
				assert.Equal(t, wantFull, rt.calls[0].prompt)
			})
		}
	})

	t.Run("encode_shares_only_when_wire_body_carries_matching_features", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name         string
			workerFormat string
			mmPayload    string
			wantShared   bool
		}{
			{name: "tokens_kwargs", workerFormat: config.WorkerFormatTokens, mmPayload: "", wantShared: true},
			{name: "tokens_content_parts", workerFormat: config.WorkerFormatTokens, mmPayload: "none", wantShared: false},
			{name: "passthrough", workerFormat: config.WorkerFormatPassthrough, mmPayload: "", wantShared: false},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				rt := &preTokenizedCaptureTransport{
					respond: func(*http.Request) *http.Response {
						return jsonHTTPResponse(http.StatusOK, `{"ec_transfer_params":{}}`)
					},
				}
				gwClient := gateway.NewWithRoundTripper(rt, "http://epp.local")
				step, err := NewEncodeStep(gwClient, map[string]any{
					config.ParamWorkerFormat: tc.workerFormat,
					ParamECConnector:         "ec-shared-storage",
				})
				require.NoError(t, err)

				reqCtx := &pipeline.RequestContext{
					RequestID:    "req-encode",
					OriginalPath: reqcommon.PathChatCompletions,
					Model:        testModelName,
					MMPayload:    tc.mmPayload,
					Body: map[string]any{
						"model": testModelName,
						"messages": []any{
							map[string]any{
								"role": "user",
								"content": []any{
									map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/jpeg;base64,AAAA"}},
									map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/jpeg;base64,BBBB"}},
								},
							},
						},
					},
					TokenIDs:          fullTokens,
					MultimodalEntries: entries,
				}
				// Pass a pre-populated outer context to verify non-sharing modes clear it.
				outerCtx := reqcommon.WithPreTokenizedPrompt(context.Background(), wantFull)
				require.NoError(t, step.Execute(outerCtx, reqCtx))
				require.Len(t, rt.calls, 2)

				if !tc.wantShared {
					for _, c := range rt.calls {
						assert.Equal(t, gateway.PhaseEncode, c.phase)
						assert.Nil(t, c.prompt)
					}
					return
				}

				byHash := make(map[string]*reqcommon.PromptTokens, 2)
				for _, c := range rt.calls {
					assert.Equal(t, gateway.PhaseEncode, c.phase)
					require.NotNil(t, c.prompt)
					require.Len(t, c.prompt.MultiModalFeatures, 1)
					byHash[c.prompt.MultiModalFeatures[0].Hash] = c.prompt
				}

				assert.Equal(t, &reqcommon.PromptTokens{
					TokenIDs: []uint32{1, 100, 100, 100},
					MultiModalFeatures: []reqcommon.MultiModalFeature{{
						Modality: reqcommon.ModalityImage,
						Hash:     "img-hash-1",
						Offset:   1,
						Length:   3,
					}},
				}, byHash["img-hash-1"])

				assert.Equal(t, &reqcommon.PromptTokens{
					TokenIDs: []uint32{1, 200, 200},
					MultiModalFeatures: []reqcommon.MultiModalFeature{{
						Modality: reqcommon.ModalityImage,
						Hash:     "img-hash-2",
						Offset:   1,
						Length:   2,
					}},
				}, byHash["img-hash-2"])
			})
		}
	})

	t.Run("prefill_mm_payload_none_skips_content_parts_and_shares_features", func(t *testing.T) {
		t.Parallel()
		chatBody := func() map[string]any {
			return map[string]any{
				"model": testModelName,
				"messages": []any{
					map[string]any{
						"role": "user",
						"content": []any{
							map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/jpeg;base64,AAAA"}},
							map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/jpeg;base64,BBBB"}},
						},
					},
				},
			}
		}

		t.Run("content_parts_fallback_skips_prompt", func(t *testing.T) {
			t.Parallel()
			rt := &preTokenizedCaptureTransport{
				respond: func(*http.Request) *http.Response {
					return jsonHTTPResponse(http.StatusOK, `{"kv_transfer_params":{"remote_block_ids":[1]}}`)
				},
			}
			gwClient := gateway.NewWithRoundTripper(rt, "http://epp.local")
			step, err := NewPrefillStep(gwClient, map[string]any{
				config.ParamWorkerFormat: config.WorkerFormatTokens,
				ParamKVConnector:         "kv-shared-storage",
				ParamECConnector:         "ec-shared-storage",
			})
			require.NoError(t, err)

			reqCtx := &pipeline.RequestContext{
				RequestID:         "req-prefill-cp",
				OriginalPath:      reqcommon.PathChatCompletions,
				Model:             testModelName,
				MMPayload:         mmPayloadNone,
				Body:              chatBody(),
				TokenIDs:          fullTokens,
				MultimodalEntries: entries,
			}
			outerCtx := reqcommon.WithPreTokenizedPrompt(context.Background(), wantFull)
			require.NoError(t, step.Execute(outerCtx, reqCtx))
			require.Len(t, rt.calls, 1)
			assert.Equal(t, gateway.PhasePrefill, rt.calls[0].phase)
			assert.Nil(t, rt.calls[0].prompt)
		})

		t.Run("mm_metadata_features_attaches_full_prompt", func(t *testing.T) {
			t.Parallel()
			rt := &preTokenizedCaptureTransport{
				respond: func(*http.Request) *http.Response {
					return jsonHTTPResponse(http.StatusOK, `{"kv_transfer_params":{"remote_block_ids":[1]}}`)
				},
			}
			gwClient := gateway.NewWithRoundTripper(rt, "http://epp.local")
			step, err := NewPrefillStep(gwClient, map[string]any{
				config.ParamWorkerFormat: config.WorkerFormatTokens,
				ParamKVConnector:         "kv-shared-storage",
				ParamECConnector:         "ec-nixl",
			})
			require.NoError(t, err)

			entriesWithMeta := []pipeline.MultimodalEntry{
				{
					Modality:    reqcommon.ModalityImage,
					Hash:        "img-hash-1",
					MMMetadata:  "meta-1",
					Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: 3},
				},
				{
					Modality:    reqcommon.ModalityImage,
					Hash:        "img-hash-2",
					MMMetadata:  "meta-2",
					Placeholder: pipeline.PlaceholderRange{Offset: 5, Length: 2},
				},
			}
			reqCtx := &pipeline.RequestContext{
				RequestID:         "req-prefill-meta",
				OriginalPath:      reqcommon.PathChatCompletions,
				Model:             testModelName,
				MMPayload:         mmPayloadNone,
				Body:              chatBody(),
				TokenIDs:          fullTokens,
				MultimodalEntries: entriesWithMeta,
				ECTransferParams: []map[string]any{
					{"img-hash-1": map[string]any{"addr": "ec-1"}},
					{"img-hash-2": map[string]any{"addr": "ec-2"}},
				},
			}
			require.NoError(t, step.Execute(context.Background(), reqCtx))
			require.Len(t, rt.calls, 1)
			assert.Equal(t, gateway.PhasePrefill, rt.calls[0].phase)
			assert.Equal(t, wantFull, rt.calls[0].prompt)
		})
	})

	t.Run("remote_gateway_skips_prompt_sharing", func(t *testing.T) {
		t.Parallel()
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", reqcommon.ContentTypeJSON)
			switch r.Header.Get(reqcommon.EPPProfileHeaderKey) {
			case gateway.PhaseEncode:
				_, _ = w.Write([]byte(`{"ec_transfer_params":{}}`))
			case gateway.PhasePrefill:
				_, _ = w.Write([]byte(`{"kv_transfer_params":{"remote_block_ids":[1]}}`))
			case gateway.PhaseDecode:
				if r.Header.Get("Prefer") != "" {
					w.WriteHeader(http.StatusNoContent)
					return
				}
				_, _ = w.Write([]byte(`{"choices":[]}`))
			default:
				w.WriteHeader(http.StatusOK)
			}
		}))
		defer srv.Close()

		gwClient := gateway.NewWithTransport(&http.Transport{}, srv.URL)
		require.False(t, gwClient.IsInProcess())

		condStep, err := NewConditionalDecodeStep(gwClient, nil)
		require.NoError(t, err)
		encStep, err := NewEncodeStep(gwClient, map[string]any{
			config.ParamWorkerFormat: config.WorkerFormatTokens,
			ParamECConnector:         "ec-shared-storage",
		})
		require.NoError(t, err)
		prefillStep, err := NewPrefillStep(gwClient, map[string]any{
			ParamKVConnector: "kv-shared-storage",
			ParamECConnector: "ec-shared-storage",
		})
		require.NoError(t, err)
		decodeStep, err := NewDecodeStep(gwClient, map[string]any{
			ParamKVConnector: "kv-shared-storage",
			ParamECConnector: "ec-shared-storage",
		})
		require.NoError(t, err)

		reqCtx := &pipeline.RequestContext{
			RequestID:         "req-remote",
			OriginalPath:      reqcommon.PathChatCompletions,
			Model:             testModelName,
			Body:              map[string]any{"model": testModelName, "messages": []any{}},
			TokenIDs:          fullTokens,
			MultimodalEntries: entries,
			ResponseWriter:    httptest.NewRecorder(),
		}
		require.NoError(t, condStep.Execute(context.Background(), reqCtx))
		assert.Nil(t, reqCtx.PreTokenized, "remote conditional-decode must not build or cache PromptTokens")
		require.NoError(t, encStep.Execute(context.Background(), reqCtx))
		assert.Nil(t, reqCtx.PreTokenized)
		require.NoError(t, prefillStep.Execute(context.Background(), reqCtx))
		assert.Nil(t, reqCtx.PreTokenized, "remote prefill must not build or cache PromptTokens")
		require.NoError(t, decodeStep.Execute(context.Background(), reqCtx))
		assert.Nil(t, reqCtx.PreTokenized, "remote decode must not build or cache PromptTokens")
	})

	t.Run("subsequent_render_invalidates_cached_pretokenized_prompt", func(t *testing.T) {
		t.Parallel()
		var renderCalls atomic.Int32
		renderSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", reqcommon.ContentTypeJSON)
			if renderCalls.Add(1) == 1 {
				_, _ = w.Write([]byte(`{"token_ids":[1,10,20]}`))
				return
			}
			_, _ = w.Write([]byte(`{"token_ids":[1,30,40,50]}`))
		}))
		defer renderSrv.Close()

		rt := &preTokenizedCaptureTransport{
			respond: func(req *http.Request) *http.Response {
				if req.Header.Get("Prefer") != "" {
					return jsonHTTPResponse(http.StatusNoContent, "")
				}
				return jsonHTTPResponse(http.StatusOK, `{"choices":[]}`)
			},
		}
		gwClient := gateway.NewWithRoundTripper(rt, "http://epp.local")
		renderStep, err := NewRenderStep(gwClient, map[string]any{"address": renderSrv.URL})
		require.NoError(t, err)
		condStep, err := NewConditionalDecodeStep(gwClient, nil)
		require.NoError(t, err)
		decodeStep, err := NewDecodeStep(gwClient, map[string]any{
			ParamKVConnector: "kv-none",
			ParamECConnector: "ec-shared-storage",
		})
		require.NoError(t, err)

		reqCtx := &pipeline.RequestContext{
			RequestID:    "req-rerender",
			OriginalPath: reqcommon.PathChatCompletions,
			Model:        testModelName,
			Body: map[string]any{
				"model":    testModelName,
				"messages": []any{map[string]any{"role": "user", "content": "hi"}},
			},
			ResponseWriter: httptest.NewRecorder(),
		}

		// [render, conditional-decode (204 miss), render, decode]
		require.NoError(t, renderStep.Execute(context.Background(), reqCtx))
		require.NoError(t, condStep.Execute(context.Background(), reqCtx))
		require.NotNil(t, reqCtx.PreTokenized)
		require.NoError(t, renderStep.Execute(context.Background(), reqCtx))
		assert.Nil(t, reqCtx.PreTokenized, "second render must invalidate cached PreTokenized")
		require.NoError(t, decodeStep.Execute(context.Background(), reqCtx))

		require.Len(t, rt.calls, 2)
		require.NotNil(t, rt.calls[0].prompt)
		assert.Equal(t, []uint32{1, 10, 20}, rt.calls[0].prompt.TokenIDs)
		require.NotNil(t, rt.calls[1].prompt)
		assert.Equal(t, []uint32{1, 30, 40, 50}, rt.calls[1].prompt.TokenIDs)
	})

	t.Run("render_generate_and_completions_invalidate_cached_pretokenized", func(t *testing.T) {
		t.Parallel()
		renderStep, err := NewRenderStep(nil, map[string]any{"address": "http://127.0.0.1:1"})
		require.NoError(t, err)

		stale := &reqcommon.PromptTokens{TokenIDs: []uint32{9, 9}}

		genCtx := &pipeline.RequestContext{
			OriginalPath: reqcommon.PathVLLMGenerate,
			Body:         map[string]any{"model": testModelName, "token_ids": []any{float64(1), float64(2), float64(3)}},
			PreTokenized: stale,
		}
		require.NoError(t, renderStep.Execute(context.Background(), genCtx))
		assert.Nil(t, genCtx.PreTokenized)
		assert.Equal(t, []uint32{1, 2, 3}, preTokenizedPrompt(genCtx).TokenIDs)

		compCtx := &pipeline.RequestContext{
			OriginalPath: reqcommon.PathCompletions,
			Body:         map[string]any{"model": testModelName, "prompt": []any{float64(4), float64(5)}},
			PreTokenized: stale,
		}
		require.NoError(t, renderStep.Execute(context.Background(), compCtx))
		assert.Nil(t, compCtx.PreTokenized)
		assert.Equal(t, []uint32{4, 5}, preTokenizedPrompt(compCtx).TokenIDs)
	})

	t.Run("encode_without_render_clears_inherited_prompt", func(t *testing.T) {
		t.Parallel()
		rt := &preTokenizedCaptureTransport{
			respond: func(*http.Request) *http.Response {
				return jsonHTTPResponse(http.StatusOK, `{"ec_transfer_params":{}}`)
			},
		}
		gwClient := gateway.NewWithRoundTripper(rt, "http://epp.local")
		step, err := NewEncodeStep(gwClient, map[string]any{
			config.ParamWorkerFormat: config.WorkerFormatPassthrough,
			ParamECConnector:         "ec-shared-storage",
		})
		require.NoError(t, err)

		reqCtx := &pipeline.RequestContext{
			RequestID:    "req-encode-no-render",
			OriginalPath: reqcommon.PathChatCompletions,
			Model:        testModelName,
			Body: map[string]any{
				"model": testModelName,
				"messages": []any{
					map[string]any{
						"role": "user",
						"content": []any{
							map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/jpeg;base64,AAAA"}},
						},
					},
				},
			},
			MultimodalEntries: []pipeline.MultimodalEntry{{Modality: reqcommon.ModalityImage}},
		}
		// Even if an outer context somehow carried a prompt, encode must clear it.
		outerCtx := reqcommon.WithPreTokenizedPrompt(context.Background(), wantFull)
		require.NoError(t, step.Execute(outerCtx, reqCtx))
		require.Len(t, rt.calls, 1)
		assert.Nil(t, rt.calls[0].prompt)
	})
}
