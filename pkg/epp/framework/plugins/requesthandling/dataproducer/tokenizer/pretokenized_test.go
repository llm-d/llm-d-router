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

package tokenizer

import (
	"context"
	"encoding/json"
	"errors"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/tokenization"
	tokenizerTypes "github.com/llm-d/llm-d-router/pkg/kvcache/tokenization/types"
)

func TestProduce_PreTokenizedPromptFromContext(t *testing.T) {
	shared := &reqcommon.PromptTokens{
		TokenIDs: []uint32{1, 100, 100, 20, 300, 300, 300},
		MultiModalFeatures: []reqcommon.MultiModalFeature{
			{Modality: reqcommon.ModalityImage, Hash: "img-hash", Offset: 1, Length: 2},
			{Modality: reqcommon.ModalityAudio, Hash: "aud-hash", Offset: 4, Length: 3},
		},
	}

	failingTok := &mockTokenizer{
		renderFunc: func(fwkrequest.RequestPayload) ([][]uint32, [][]tokenizerTypes.Offset, error) {
			return nil, nil, errors.New("unexpected Render call")
		},
		renderChatFunc: func(fwkrequest.RequestPayload) ([]uint32, *tokenization.MultiModalFeatures, error) {
			return nil, nil, errors.New("unexpected RenderChat call")
		},
		renderResponsesFunc: func(fwkrequest.RequestPayload) ([]uint32, *tokenization.MultiModalFeatures, error) {
			return nil, nil, errors.New("unexpected RenderResponses call")
		},
	}

	t.Run("skips_backend_client_json_decode_and_tokenize_span", func(t *testing.T) {
		recorder := setupSpanRecorder(t)
		p := newTestPlugin(failingTok)

		req := chatRequest()
		req.Body.ChatCompletions.CacheSalt = "tenant-a"
		// Put different prompt_token_ids in kv_transfer_params to prove
		// context-carried tokens win before clientPromptTokenIDs JSON decoding.
		req.Body.Payload = fwkrequest.PayloadMap{
			reqcommon.FieldKVTransferParams: json.RawMessage(
				`{"prompt_token_ids":[999,998]}`,
			),
		}
		ctx := reqcommon.WithPreTokenizedPrompt(context.Background(), shared)
		require.NoError(t, p.Produce(ctx, req, nil))

		tp := req.Body.TokenizedRequest
		require.NotNil(t, tp)
		assert.Equal(t, "tenant-a", tp.CacheSalt)
		require.Len(t, tp.Prompts, 1)
		assert.Equal(t, shared.TokenIDs, tp.Prompts[0].TokenIDs)
		assert.Same(t, &shared.TokenIDs[0], &tp.Prompts[0].TokenIDs[0], "TokenIDs backing array should be shared without copying")
		assert.Equal(t, []fwkrequest.MultiModalFeature{
			{Modality: reqcommon.ModalityImage, Hash: "img-hash", Offset: 1, Length: 2},
			{Modality: reqcommon.ModalityAudio, Hash: "aud-hash", Offset: 4, Length: 3},
		}, tp.Prompts[0].MultiModalFeatures)
		assert.Same(t, &shared.MultiModalFeatures[0], &tp.Prompts[0].MultiModalFeatures[0], "MultiModalFeatures backing array should be shared without copying")

		hashes, ranges := ConvertMMFeaturesFromUpstream(tp.Prompts[0].MultiModalFeatures)
		assert.Equal(t, map[string][]string{
			string(reqcommon.ModalityImage): {"img-hash"},
			string(reqcommon.ModalityAudio): {"aud-hash"},
		}, hashes)
		assert.Equal(t, map[string][]kvblock.PlaceholderRange{
			string(reqcommon.ModalityImage): {{Offset: 1, Length: 2}},
			string(reqcommon.ModalityAudio): {{Offset: 4, Length: 3}},
		}, ranges)

		for _, s := range recorder.Ended() {
			assert.NotEqual(t, "tokenize", s.Name(), "skip path must not open a tokenize span")
		}
	})

	t.Run("estimate_and_passthrough_ignore_context_prompt", func(t *testing.T) {
		ctx := reqcommon.WithPreTokenizedPrompt(context.Background(), shared)
		for _, tc := range []struct {
			name   string
			plugin *Plugin
		}{
			{
				name:   BackendEstimate,
				plugin: &Plugin{typedName: plugin.TypedName{Type: PluginType, Name: "est"}, backend: estimateBackend{}, backendName: BackendEstimate},
			},
			{
				name:   BackendPassthrough,
				plugin: &Plugin{typedName: plugin.TypedName{Type: PluginType, Name: "pt"}, backend: passthroughBackend{}, backendName: BackendPassthrough},
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				// Without wire prompt_token_ids, both match remote-gateway behavior.
				linkedReq := chatRequest()
				remoteReq := chatRequest()
				require.NoError(t, tc.plugin.Produce(ctx, linkedReq, nil))
				require.NoError(t, tc.plugin.Produce(context.Background(), remoteReq, nil))
				assert.Equal(t, remoteReq.Body.TokenizedRequest, linkedReq.Body.TokenizedRequest)
				if tc.name == BackendPassthrough {
					assert.Nil(t, linkedReq.Body.TokenizedRequest)
				} else {
					require.NotNil(t, linkedReq.Body.TokenizedRequest)
					assert.NotEqual(t, shared.TokenIDs, linkedReq.Body.TokenizedRequest.Prompts[0].TokenIDs)
				}

				// With wire kv_transfer_params.prompt_token_ids, clientPromptTokenIDs still applies.
				wireReq := chatRequest()
				wireReq.Body.Payload = fwkrequest.PayloadMap{
					reqcommon.FieldKVTransferParams: json.RawMessage(`{"prompt_token_ids":[999,998]}`),
				}
				require.NoError(t, tc.plugin.Produce(ctx, wireReq, nil))
				require.NotNil(t, wireReq.Body.TokenizedRequest)
				assert.Equal(t, []uint32{999, 998}, wireReq.Body.TokenizedRequest.Prompts[0].TokenIDs)
			})
		}
	})

	t.Run("concurrent_calls_isolate_cache_salt", func(t *testing.T) {
		p := newTestPlugin(failingTok)
		ctx := reqcommon.WithPreTokenizedPrompt(context.Background(), shared)

		const workers = 16
		var wg sync.WaitGroup
		wg.Add(workers)
		results := make([]*fwkrequest.TokenizedRequest, workers)
		for i := range workers {
			go func(idx int) {
				defer wg.Done()
				req := chatRequest()
				salt := "salt-even"
				if idx%2 == 1 {
					salt = "salt-odd"
				}
				req.Body.ChatCompletions.CacheSalt = salt
				require.NoError(t, p.Produce(ctx, req, nil))
				results[idx] = req.Body.TokenizedRequest
			}(i)
		}
		wg.Wait()

		for i, tp := range results {
			require.NotNil(t, tp)
			wantSalt := "salt-even"
			if i%2 == 1 {
				wantSalt = "salt-odd"
			}
			assert.Equal(t, wantSalt, tp.CacheSalt)
			assert.Equal(t, shared.TokenIDs, tp.Prompts[0].TokenIDs)
		}
	})

	t.Run("existing_tokenized_request_and_render_request_take_precedence", func(t *testing.T) {
		p := newTestPlugin(failingTok)
		ctx := reqcommon.WithPreTokenizedPrompt(context.Background(), shared)

		// RenderRequest skips completely.
		renderReq := &scheduling.InferenceRequest{
			Body: &fwkrequest.InferenceRequestBody{RenderRequest: true},
		}
		require.NoError(t, p.Produce(ctx, renderReq, nil))
		assert.Nil(t, renderReq.Body.TokenizedRequest)

		// Parser-supplied TokenizedRequest takes precedence while filling CacheSalt.
		existing := fwkrequest.NewTokenizedRequest([][]uint32{{7, 8, 9}})
		req := chatRequest()
		req.Body.TokenizedRequest = existing
		req.Body.ChatCompletions.CacheSalt = "salt-1"
		require.NoError(t, p.Produce(ctx, req, nil))
		assert.Same(t, existing, req.Body.TokenizedRequest)
		assert.Equal(t, []uint32{7, 8, 9}, req.Body.TokenizedRequest.Prompts[0].TokenIDs)
		assert.Equal(t, "salt-1", req.Body.TokenizedRequest.CacheSalt)
	})

	t.Run("absent_or_empty_context_prompt_falls_through_to_backend", func(t *testing.T) {
		called := false
		p := newTestPlugin(&mockTokenizer{
			renderChatFunc: func(fwkrequest.RequestPayload) ([]uint32, *tokenization.MultiModalFeatures, error) {
				called = true
				return []uint32{42, 43}, nil, nil
			},
		})
		req := chatRequest()
		ctx := reqcommon.WithPreTokenizedPrompt(context.Background(), &reqcommon.PromptTokens{})
		require.NoError(t, p.Produce(ctx, req, nil))
		assert.True(t, called)
		require.NotNil(t, req.Body.TokenizedRequest)
		assert.Equal(t, []uint32{42, 43}, req.Body.TokenizedRequest.Prompts[0].TokenIDs)
	})

	t.Run("envelope_only_payload_map_reads_cache_salt", func(t *testing.T) {
		p := newTestPlugin(failingTok)
		ctx := reqcommon.WithPreTokenizedPrompt(context.Background(), shared)

		for _, tc := range []struct {
			name string
			salt any
			want string
		}{
			{name: "raw_json_string", salt: json.RawMessage(`"tenant-raw"`), want: "tenant-raw"},
			{name: "decoded_string", salt: "tenant-str", want: "tenant-str"},
			{name: "raw_json_null", salt: json.RawMessage(`null`), want: ""},
		} {
			t.Run(tc.name, func(t *testing.T) {
				req := &scheduling.InferenceRequest{
					Body: &fwkrequest.InferenceRequestBody{
						Payload: fwkrequest.PayloadMap{
							"model":                  "test-model",
							reqcommon.FieldCacheSalt: tc.salt,
						},
					},
				}
				require.NoError(t, p.Produce(ctx, req, nil))
				require.NotNil(t, req.Body.TokenizedRequest)
				assert.Equal(t, tc.want, req.Body.TokenizedRequest.CacheSalt)
				assert.Equal(t, shared.TokenIDs, req.Body.TokenizedRequest.Prompts[0].TokenIDs)
			})
		}
	})
}
