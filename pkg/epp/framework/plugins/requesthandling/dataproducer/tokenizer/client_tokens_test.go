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
	"maps"
	"math"
	"strconv"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/tokenization"
	tokenizerTypes "github.com/llm-d/llm-d-router/pkg/kvcache/tokenization/types"
)

// failingTokenizer fails the test when the backend renders, for the skip paths.
func failingTokenizer(t *testing.T) *mockTokenizer {
	t.Helper()
	return &mockTokenizer{
		renderFunc: func(fwkrequest.RequestPayload) ([][]uint32, [][]tokenizerTypes.Offset, error) {
			t.Error("backend must not render a request that carries prompt token IDs")
			return nil, nil, nil
		},
		renderChatFunc: func(fwkrequest.RequestPayload) ([]uint32, *tokenization.MultiModalFeatures, error) {
			t.Error("backend must not render a request that carries prompt token IDs")
			return nil, nil, nil
		},
	}
}

func chatBodyWithPayload(payload fwkrequest.RequestPayload) *fwkrequest.InferenceRequestBody {
	return &fwkrequest.InferenceRequestBody{
		ChatCompletions: &fwkrequest.ChatCompletionsRequest{CacheSalt: "tenant-x"},
		Payload:         payload,
	}
}

func TestProduce_UsesClientPromptTokenIDs(t *testing.T) {
	tests := map[string]struct {
		params any
		want   []uint32
	}{
		"raw json envelope": {
			params: json.RawMessage(`{"prompt_token_ids":[5,6,7]}`),
			want:   []uint32{5, 6, 7},
		},
		"decoded map with json numbers": {
			params: map[string]any{"prompt_token_ids": []any{json.Number("5"), json.Number("6")}},
			want:   []uint32{5, 6},
		},
		"decoded map with float numbers": {
			params: map[string]any{"prompt_token_ids": []any{float64(9), float64(8)}},
			want:   []uint32{9, 8},
		},
		"decoded map with in-process integers": {
			params: map[string]any{"prompt_token_ids": []any{int(3), int64(6)}},
			want:   []uint32{3, 6},
		},
		"ids written by a mutation": {
			params: map[string]any{"prompt_token_ids": []uint32{4, 2}},
			want:   []uint32{4, 2},
		},
		"max uint32": {
			params: map[string]any{"prompt_token_ids": []any{json.Number("4294967295")}},
			want:   []uint32{math.MaxUint32},
		},
		"raw json outside the canonical form": {
			params: json.RawMessage(`{"prompt_token_ids":[1.0, 2e0]}`),
			want:   []uint32{1, 2},
		},
		"other kv params preserved alongside": {
			params: json.RawMessage(`{"remote_engine_id":"e","prompt_token_ids":[1]}`),
			want:   []uint32{1},
		},
	}
	for name, tc := range tests {
		t.Run(name, func(t *testing.T) {
			p := newTestPlugin(failingTokenizer(t))
			body := chatBodyWithPayload(fwkrequest.PayloadMap{reqcommon.FieldKVTransferParams: tc.params})
			req := &scheduling.InferenceRequest{Body: body}

			require.NoError(t, p.Produce(context.Background(), req, nil))

			require.NotNil(t, req.Body.TokenizedRequest)
			require.Len(t, req.Body.TokenizedRequest.Prompts, 1)
			assert.Equal(t, tc.want, req.Body.TokenizedRequest.Prompts[0].TokenIDs)
			assert.Nil(t, req.Body.TokenizedRequest.Prompts[0].MultiModalFeatures)
			assert.Equal(t, "tenant-x", req.Body.TokenizedRequest.CacheSalt)
			assert.False(t, body.Mutated)
		})
	}
}

func TestProduce_ClientPromptTokenIDsOnEveryChatShapedAPI(t *testing.T) {
	for name, body := range map[string]*fwkrequest.InferenceRequestBody{
		"messages":  {Messages: &fwkrequest.MessagesRequest{}},
		"responses": {Responses: &fwkrequest.ResponsesRequest{}},
	} {
		t.Run(name, func(t *testing.T) {
			p := newTestPlugin(failingTokenizer(t))
			body.Payload = fwkrequest.PayloadMap{
				reqcommon.FieldKVTransferParams: json.RawMessage(`{"prompt_token_ids":[3,4]}`),
			}
			req := &scheduling.InferenceRequest{Body: body}

			require.NoError(t, p.Produce(context.Background(), req, nil))

			require.NotNil(t, req.Body.TokenizedRequest)
			assert.Equal(t, []uint32{3, 4}, req.Body.TokenizedRequest.Prompts[0].TokenIDs)
		})
	}
}

// TestProduce_ClientPromptTokenIDsKeptWithoutReturnPromptText checks that a
// false return_prompt_text or its chat-completions pydantic false forms keep
// the supplied IDs, as does a null value and a Messages request, which vLLM
// converts without the field.
func TestProduce_ClientPromptTokenIDsKeptWithoutReturnPromptText(t *testing.T) {
	ids := json.RawMessage(`{"prompt_token_ids":[3,4]}`)
	for name, body := range map[string]*fwkrequest.InferenceRequestBody{
		"chat_false": chatBodyWithPayload(fwkrequest.PayloadMap{
			reqcommon.FieldReturnPromptText: false, reqcommon.FieldKVTransferParams: ids,
		}),
		"chat_raw_false": chatBodyWithPayload(fwkrequest.PayloadMap{
			reqcommon.FieldReturnPromptText: json.RawMessage(`false`), reqcommon.FieldKVTransferParams: ids,
		}),
		"chat_zero": chatBodyWithPayload(fwkrequest.PayloadMap{
			reqcommon.FieldReturnPromptText: float64(0), reqcommon.FieldKVTransferParams: ids,
		}),
		"chat_raw_zero": chatBodyWithPayload(fwkrequest.PayloadMap{
			reqcommon.FieldReturnPromptText: json.RawMessage(`0`), reqcommon.FieldKVTransferParams: ids,
		}),
		"chat_string_false": chatBodyWithPayload(fwkrequest.PayloadMap{
			reqcommon.FieldReturnPromptText: "false", reqcommon.FieldKVTransferParams: ids,
		}),
		"chat_raw_string_false": chatBodyWithPayload(fwkrequest.PayloadMap{
			reqcommon.FieldReturnPromptText: json.RawMessage(`"false"`), reqcommon.FieldKVTransferParams: ids,
		}),
		"chat_string_uppercase_false": chatBodyWithPayload(fwkrequest.PayloadMap{
			reqcommon.FieldReturnPromptText: "FALSE", reqcommon.FieldKVTransferParams: ids,
		}),
		"chat_null": chatBodyWithPayload(fwkrequest.PayloadMap{
			reqcommon.FieldReturnPromptText: nil, reqcommon.FieldKVTransferParams: ids,
		}),
		"chat_raw_null": chatBodyWithPayload(fwkrequest.PayloadMap{
			reqcommon.FieldReturnPromptText: json.RawMessage(`null`), reqcommon.FieldKVTransferParams: ids,
		}),
		"messages_true": {Messages: &fwkrequest.MessagesRequest{}, Payload: fwkrequest.PayloadMap{
			reqcommon.FieldReturnPromptText: true, reqcommon.FieldKVTransferParams: ids,
		}},
	} {
		t.Run(name, func(t *testing.T) {
			p := newTestPlugin(failingTokenizer(t))
			req := &scheduling.InferenceRequest{Body: body}

			require.NoError(t, p.Produce(context.Background(), req, nil))

			require.NotNil(t, req.Body.TokenizedRequest)
			assert.Equal(t, []uint32{3, 4}, req.Body.TokenizedRequest.Prompts[0].TokenIDs)
		})
	}
}

// TestProduce_KVPromptTokenIDsIgnoredOffChatPath checks that a request outside
// vLLM's chat path ignores kv_transfer_params.prompt_token_ids and keeps its
// own tokens and features.
func TestProduce_KVPromptTokenIDsIgnoredOffChatPath(t *testing.T) {
	kvParams := json.RawMessage(`{"prompt_token_ids":[3,4]}`)
	features := &tokenization.MultiModalFeatures{
		MMHashes:       map[string][]string{"image": {"h0"}},
		MMPlaceholders: map[string][]kvblock.PlaceholderRange{"image": {{Offset: 0, Length: 2}}},
	}
	body := &fwkrequest.InferenceRequestBody{
		Generate: &fwkrequest.GenerateRequest{TokenIDs: []uint32{1, 2}, Features: features},
		Payload:  fwkrequest.PayloadMap{reqcommon.FieldKVTransferParams: kvParams},
	}
	req := &scheduling.InferenceRequest{Body: body}

	require.NoError(t, newTestPlugin(failingTokenizer(t)).Produce(context.Background(), req, nil))

	require.NotNil(t, req.Body.TokenizedRequest)
	assert.Equal(t, []uint32{1, 2}, req.Body.TokenizedRequest.Prompts[0].TokenIDs)
	assert.Equal(t, convertMMFeaturesToUpstream(features), req.Body.TokenizedRequest.Prompts[0].MultiModalFeatures)
}

// TestProduce_KVPromptTokenIDsRenderedWithMedia checks that a chat-shaped request
// with media or an unsupported part type still renders: vLLM ignores the ids when
// content is not text, and the render supplies the multimodal features.
func TestProduce_KVPromptTokenIDsRenderedWithMedia(t *testing.T) {
	backendTokens := []uint32{42}
	render := &mockTokenizer{
		renderChatFunc: func(fwkrequest.RequestPayload) ([]uint32, *tokenization.MultiModalFeatures, error) {
			return backendTokens, nil, nil
		},
	}
	image := fwkrequest.ContentBlock{Type: reqcommon.PartTypeImageURL, ImageURL: fwkrequest.ImageBlock{URL: "http://img"}}
	untypedImage := fwkrequest.ContentBlock{ImageURL: fwkrequest.ImageBlock{URL: "http://img"}}
	tests := map[string]*fwkrequest.InferenceRequestBody{
		"chat image part":          {ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Structured: []fwkrequest.ContentBlock{image}}}})},
		"chat part without a type": {ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Structured: []fwkrequest.ContentBlock{untypedImage}}}})},
		"messages image block": {Messages: (&fwkrequest.MessagesRequest{}).WithMessages([]fwkrequest.AnthropicMessage{{Role: "user", Content: fwkrequest.AnthropicContent{
			Structured: []fwkrequest.AnthropicContentBlock{{Type: reqcommon.BlockTypeImage}},
		}}})},
		"messages image in tool result": {Messages: (&fwkrequest.MessagesRequest{}).
			WithMessages([]fwkrequest.AnthropicMessage{{Role: "user", Content: fwkrequest.AnthropicContent{
				Structured: []fwkrequest.AnthropicContentBlock{{
					Type:    reqcommon.BlockTypeToolResult,
					Content: json.RawMessage(`[{"type":"image","source":{"type":"url","url":"http://img"}}]`),
				}},
			}}})},
		"responses input image": {Responses: (&fwkrequest.ResponsesRequest{}).WithInput([]any{map[string]any{"role": "user", "content": []any{
			map[string]any{"type": reqcommon.PartTypeInputImage, "image_url": "http://img"},
		}}})},
		"responses image in function call output": {Responses: (&fwkrequest.ResponsesRequest{}).WithInput([]any{map[string]any{"type": "function_call_output", "output": []any{
			map[string]any{"type": reqcommon.PartTypeInputImage, "image_url": "http://img"},
		}}})},
		"responses_image_after_reasoning_text": {Responses: (&fwkrequest.ResponsesRequest{}).WithInput([]any{
			reasoningTextItem(),
			map[string]any{"role": "user", "content": []any{
				map[string]any{"type": reqcommon.PartTypeInputImage, "image_url": "http://img"},
			}},
		})},
		"responses_image_in_reasoning_item": {Responses: (&fwkrequest.ResponsesRequest{}).WithInput([]any{map[string]any{"type": "reasoning", "content": []any{
			map[string]any{"type": "reasoning_text", "text": "thinking"},
			map[string]any{"type": reqcommon.PartTypeInputImage, "image_url": "http://img"},
		}}})},
		"responses_reasoning_text_in_user_message": {Responses: (&fwkrequest.ResponsesRequest{}).WithInput([]any{map[string]any{"role": "user", "content": []any{
			map[string]any{"type": "reasoning_text", "text": "thinking"},
		}}})},
		"responses_reasoning_text_in_function_call_output": {Responses: (&fwkrequest.ResponsesRequest{}).WithInput([]any{map[string]any{"type": "function_call_output", "output": []any{
			map[string]any{"type": "reasoning_text", "text": "thinking"},
		}}})},
		"chat_reasoning_text_part": {ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{{Role: "assistant", Content: fwkrequest.Content{
			Structured: []fwkrequest.ContentBlock{{Type: "reasoning_text", Text: "thinking"}},
		}}})},
	}
	for name, body := range tests {
		t.Run(name, func(t *testing.T) {
			body.Payload = fwkrequest.PayloadMap{
				reqcommon.FieldKVTransferParams: json.RawMessage(`{"prompt_token_ids":[3,4]}`),
			}
			req := &scheduling.InferenceRequest{Body: body}

			require.NoError(t, newTestPlugin(render).Produce(context.Background(), req, nil))

			require.NotNil(t, req.Body.TokenizedRequest)
			assert.Equal(t, backendTokens, req.Body.TokenizedRequest.Prompts[0].TokenIDs)
		})
	}
}

// TestProduce_KVPromptTokenIDsWithTextOnlyParts checks that text-only structured
// content still uses the supplied ids.
func TestProduce_KVPromptTokenIDsWithTextOnlyParts(t *testing.T) {
	text := []fwkrequest.ContentBlock{{Type: reqcommon.PartTypeText, Text: "hi"}}
	tests := map[string]*fwkrequest.InferenceRequestBody{
		"chat text part": {ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Structured: text}}})},
		"chat refusal, output text and thinking parts": {ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{{Role: "assistant", Content: fwkrequest.Content{Structured: []fwkrequest.ContentBlock{
			{Type: reqcommon.PartTypeRefusal},
			{Type: reqcommon.PartTypeOutputText, Text: "a"},
			{Type: blockTypeThinking},
		}}}})},
		"messages text block": {Messages: (&fwkrequest.MessagesRequest{}).WithMessages([]fwkrequest.AnthropicMessage{{Role: "user", Content: fwkrequest.AnthropicContent{
			Structured: []fwkrequest.AnthropicContentBlock{{Type: reqcommon.PartTypeText, Text: "hi"}},
		}}})},
		"responses input text": {Responses: (&fwkrequest.ResponsesRequest{}).WithInput([]any{map[string]any{"role": "user", "content": []any{
			map[string]any{"type": reqcommon.PartTypeInputText, "text": "hi"},
		}}})},
		"responses_reasoning_text": {Responses: (&fwkrequest.ResponsesRequest{}).WithInput([]any{reasoningTextItem()})},
		"responses_reasoning_summary_only": {Responses: (&fwkrequest.ResponsesRequest{}).WithInput([]any{map[string]any{"type": "reasoning", "summary": []any{
			map[string]any{"type": "summary_text", "text": "brief"},
		}}})},
		"responses_reasoning_text_with_summary_and_input_text": {Responses: (&fwkrequest.ResponsesRequest{}).WithInput([]any{
			map[string]any{"type": "reasoning", "content": []any{
				map[string]any{"type": "reasoning_text", "text": "thinking"},
			}, "summary": []any{
				map[string]any{"type": "summary_text", "text": "brief"},
			}},
			map[string]any{"role": "user", "content": []any{
				map[string]any{"type": reqcommon.PartTypeInputText, "text": "hi"},
			}},
		})},
	}
	for name, body := range tests {
		t.Run(name, func(t *testing.T) {
			body.Payload = fwkrequest.PayloadMap{
				reqcommon.FieldKVTransferParams: json.RawMessage(`{"prompt_token_ids":[3,4]}`),
			}
			req := &scheduling.InferenceRequest{Body: body}

			require.NoError(t, newTestPlugin(failingTokenizer(t)).Produce(context.Background(), req, nil))

			require.NotNil(t, req.Body.TokenizedRequest)
			assert.Equal(t, []uint32{3, 4}, req.Body.TokenizedRequest.Prompts[0].TokenIDs)
		})
	}
}

// TestProduce_KVPromptTokenIDsWithReasoningTextOptions checks that a request with
// reasoning_text renders when another field makes vLLM render or reject it.
func TestProduce_KVPromptTokenIDsWithReasoningTextOptions(t *testing.T) {
	clientTokens, backendTokens := []uint32{3, 4}, []uint32{42}
	tests := map[string]struct {
		payload            fwkrequest.PayloadMap
		previousResponseID string
		encryptedContent   any
		nextItem           map[string]any
		want               []uint32
	}{
		"return prompt text": {
			payload: fwkrequest.PayloadMap{reqcommon.FieldReturnPromptText: true},
			want:    backendTokens,
		},
		"return prompt text as a string": {
			payload: fwkrequest.PayloadMap{reqcommon.FieldReturnPromptText: "true"},
			want:    backendTokens,
		},
		"return prompt text false": {
			payload: fwkrequest.PayloadMap{reqcommon.FieldReturnPromptText: false},
			want:    clientTokens,
		},
		"echo as a string": {
			payload: fwkrequest.PayloadMap{reqcommon.FieldEcho: "true"},
			want:    backendTokens,
		},
		"echo null": {
			payload: fwkrequest.PayloadMap{reqcommon.FieldEcho: nil},
			want:    clientTokens,
		},
		"previous response id": {
			previousResponseID: "resp_1",
			want:               backendTokens,
		},
		"encrypted content": {
			encryptedContent: "opaque",
			want:             backendTokens,
		},
		"encrypted content in another item": {
			nextItem: map[string]any{"type": "reasoning", "encrypted_content": "opaque"},
			want:     backendTokens,
		},
		"encrypted content empty": {
			encryptedContent: "",
			want:             clientTokens,
		},
	}
	for name, tc := range tests {
		t.Run(name, func(t *testing.T) {
			item := reasoningTextItem()
			item["encrypted_content"] = tc.encryptedContent
			payload := fwkrequest.PayloadMap{
				reqcommon.FieldKVTransferParams: json.RawMessage(`{"prompt_token_ids":[3,4]}`),
			}
			maps.Copy(payload, tc.payload)
			req := &scheduling.InferenceRequest{Body: &fwkrequest.InferenceRequestBody{
				Responses: (&fwkrequest.ResponsesRequest{PreviousResponseID: tc.previousResponseID}).WithInput([]any{item, tc.nextItem}),
				Payload:   payload,
			}}
			render := &mockTokenizer{
				renderChatFunc: func(fwkrequest.RequestPayload) ([]uint32, *tokenization.MultiModalFeatures, error) {
					return backendTokens, nil, nil
				},
			}

			require.NoError(t, newTestPlugin(render).Produce(context.Background(), req, nil))

			require.NotNil(t, req.Body.TokenizedRequest)
			assert.Equal(t, tc.want, req.Body.TokenizedRequest.Prompts[0].TokenIDs)
		})
	}
}

// reasoningTextItem returns a Responses reasoning item with one reasoning_text part.
func reasoningTextItem() map[string]any {
	return map[string]any{"type": "reasoning", "content": []any{
		map[string]any{"type": "reasoning_text", "text": "thinking"},
	}}
}

func TestProduce_ClientPromptTokenIDsWithEstimateBackend(t *testing.T) {
	p, err := NewPlugin(context.Background(), "tok", &tokenizerPluginConfig{Estimate: &estimateConfig{}})
	require.NoError(t, err)
	req := &scheduling.InferenceRequest{Body: chatBodyWithPayload(fwkrequest.PayloadMap{
		reqcommon.FieldKVTransferParams: json.RawMessage(`{"prompt_token_ids":[5,6,7]}`),
	})}

	require.NoError(t, p.Produce(context.Background(), req, nil))

	require.NotNil(t, req.Body.TokenizedRequest)
	assert.Equal(t, []uint32{5, 6, 7}, req.Body.TokenizedRequest.Prompts[0].TokenIDs)
}

func TestProduce_CompletionsTokenPromptPassthrough(t *testing.T) {
	tests := map[string]struct {
		prompt  fwkrequest.Prompt
		payload fwkrequest.PayloadMap
		want    [][]uint32
	}{
		"single array": {
			prompt: fwkrequest.Prompt{TokenIDs: [][]uint32{{1, 2, 3}}},
			want:   [][]uint32{{1, 2, 3}},
		},
		"nested arrays": {
			prompt: fwkrequest.Prompt{TokenIDs: [][]uint32{{1, 2}, {3}}},
			want:   [][]uint32{{1, 2}, {3}},
		},
		"truncate prompt tokens null": {
			prompt:  fwkrequest.Prompt{TokenIDs: [][]uint32{{1, 2, 3}}},
			payload: fwkrequest.PayloadMap{reqcommon.FieldTruncatePromptTokens: nil},
			want:    [][]uint32{{1, 2, 3}},
		},
	}
	for name, tc := range tests {
		t.Run(name, func(t *testing.T) {
			p := newTestPlugin(failingTokenizer(t))
			body := &fwkrequest.InferenceRequestBody{
				Completions: &fwkrequest.CompletionsRequest{Prompt: tc.prompt, CacheSalt: "s"},
				Payload:     tc.payload,
			}
			req := &scheduling.InferenceRequest{Body: body}

			require.NoError(t, p.Produce(context.Background(), req, nil))

			require.NotNil(t, req.Body.TokenizedRequest)
			got := make([][]uint32, len(req.Body.TokenizedRequest.Prompts))
			for i, prompt := range req.Body.TokenizedRequest.Prompts {
				got[i] = prompt.TokenIDs
			}
			assert.Equal(t, tc.want, got)
			assert.Equal(t, "s", req.Body.TokenizedRequest.CacheSalt)
		})
	}
}

func TestProduce_ClientPromptTokenIDsFallsBackToBackend(t *testing.T) {
	backendTokens := []uint32{42}
	render := &mockTokenizer{
		renderFunc: func(fwkrequest.RequestPayload) ([][]uint32, [][]tokenizerTypes.Offset, error) {
			return [][]uint32{backendTokens}, nil, nil
		},
		renderChatFunc: func(fwkrequest.RequestPayload) ([]uint32, *tokenization.MultiModalFeatures, error) {
			return backendTokens, nil, nil
		},
	}
	tests := map[string]*fwkrequest.InferenceRequestBody{
		"no kv transfer params": chatBodyWithPayload(fwkrequest.PayloadMap{"model": "m"}),
		"kv transfer params null": chatBodyWithPayload(fwkrequest.PayloadMap{
			reqcommon.FieldKVTransferParams: nil,
		}),
		"kv transfer params not an object": chatBodyWithPayload(fwkrequest.PayloadMap{
			reqcommon.FieldKVTransferParams: "x",
		}),
		"kv transfer params invalid json": chatBodyWithPayload(fwkrequest.PayloadMap{
			reqcommon.FieldKVTransferParams: json.RawMessage(`{"prompt_token_ids":[1`),
		}),
		"prompt token ids absent": chatBodyWithPayload(fwkrequest.PayloadMap{
			reqcommon.FieldKVTransferParams: json.RawMessage(`{"remote_engine_id":"e"}`),
		}),
		"prompt token ids empty": chatBodyWithPayload(fwkrequest.PayloadMap{
			reqcommon.FieldKVTransferParams: json.RawMessage(`{"prompt_token_ids":[]}`),
		}),
		"prompt token ids not a list": chatBodyWithPayload(fwkrequest.PayloadMap{
			reqcommon.FieldKVTransferParams: map[string]any{"prompt_token_ids": "x"},
		}),
		"prompt token ids mixed types": chatBodyWithPayload(fwkrequest.PayloadMap{
			reqcommon.FieldKVTransferParams: map[string]any{"prompt_token_ids": []any{json.Number("1"), "x"}},
		}),
		"prompt token ids negative": chatBodyWithPayload(fwkrequest.PayloadMap{
			reqcommon.FieldKVTransferParams: map[string]any{"prompt_token_ids": []any{json.Number("-1")}},
		}),
		"prompt token ids fractional": chatBodyWithPayload(fwkrequest.PayloadMap{
			reqcommon.FieldKVTransferParams: map[string]any{"prompt_token_ids": []any{json.Number("1.5")}},
		}),
		"prompt token ids overflow": chatBodyWithPayload(fwkrequest.PayloadMap{
			reqcommon.FieldKVTransferParams: map[string]any{"prompt_token_ids": []any{json.Number("4294967296")}},
		}),
		"raw prompt token ids not a list": chatBodyWithPayload(fwkrequest.PayloadMap{
			reqcommon.FieldKVTransferParams: json.RawMessage(`{"prompt_token_ids":"x"}`),
		}),
		"raw prompt token ids null": chatBodyWithPayload(fwkrequest.PayloadMap{
			reqcommon.FieldKVTransferParams: json.RawMessage(`{"prompt_token_ids":null}`),
		}),
		"raw prompt token ids negative": chatBodyWithPayload(fwkrequest.PayloadMap{
			reqcommon.FieldKVTransferParams: json.RawMessage(`{"prompt_token_ids":[-1]}`),
		}),
		"raw prompt token ids nested": chatBodyWithPayload(fwkrequest.PayloadMap{
			reqcommon.FieldKVTransferParams: json.RawMessage(`{"prompt_token_ids":[[1,2]]}`),
		}),
		"raw prompt token ids overflow": chatBodyWithPayload(fwkrequest.PayloadMap{
			reqcommon.FieldKVTransferParams: json.RawMessage(`{"prompt_token_ids":[4294967296]}`),
		}),
		"float prompt token id negative": chatBodyWithPayload(fwkrequest.PayloadMap{
			reqcommon.FieldKVTransferParams: map[string]any{"prompt_token_ids": []any{float64(-1)}},
		}),
		"float prompt token id fractional": chatBodyWithPayload(fwkrequest.PayloadMap{
			reqcommon.FieldKVTransferParams: map[string]any{"prompt_token_ids": []any{1.5}},
		}),
		"messages malformed ids": {
			Messages: &fwkrequest.MessagesRequest{},
			Payload:  fwkrequest.PayloadMap{reqcommon.FieldKVTransferParams: json.RawMessage(`{"prompt_token_ids":["1"]}`)},
		},
		"responses malformed ids": {
			Responses: &fwkrequest.ResponsesRequest{},
			Payload:   fwkrequest.PayloadMap{reqcommon.FieldKVTransferParams: json.RawMessage(`{"prompt_token_ids":[]}`)},
		},
		"completions token prompt with truncate prompt tokens": {
			Completions: &fwkrequest.CompletionsRequest{Prompt: fwkrequest.Prompt{TokenIDs: [][]uint32{{1, 2, 3}}}},
			Payload:     fwkrequest.PayloadMap{reqcommon.FieldTruncatePromptTokens: json.Number("2")},
		},
		"echo set": chatBodyWithPayload(fwkrequest.PayloadMap{
			reqcommon.FieldEcho:             true,
			reqcommon.FieldKVTransferParams: json.RawMessage(`{"prompt_token_ids":[7]}`),
		}),
		"return_prompt_text_true": chatBodyWithPayload(fwkrequest.PayloadMap{
			reqcommon.FieldReturnPromptText: true,
			reqcommon.FieldKVTransferParams: json.RawMessage(`{"prompt_token_ids":[7]}`),
		}),
		"return_prompt_text_string": chatBodyWithPayload(fwkrequest.PayloadMap{
			reqcommon.FieldReturnPromptText: "true",
			reqcommon.FieldKVTransferParams: json.RawMessage(`{"prompt_token_ids":[7]}`),
		}),
		"return_prompt_text_raw_number": chatBodyWithPayload(fwkrequest.PayloadMap{
			reqcommon.FieldReturnPromptText: json.RawMessage(`1`),
			reqcommon.FieldKVTransferParams: json.RawMessage(`{"prompt_token_ids":[7]}`),
		}),
		"return_prompt_text_responses": {
			Responses: &fwkrequest.ResponsesRequest{},
			Payload: fwkrequest.PayloadMap{
				reqcommon.FieldReturnPromptText: true,
				reqcommon.FieldKVTransferParams: json.RawMessage(`{"prompt_token_ids":[7]}`),
			},
		},
		"raw payload": chatBodyWithPayload(fwkrequest.RawPayload(`{}`)),
		"completions text prompt": {
			Completions: &fwkrequest.CompletionsRequest{Prompt: fwkrequest.Prompt{Raw: "hi"}},
			Payload:     fwkrequest.PayloadMap{"prompt": "hi"},
		},
		"completions text prompt with kv ids": {
			Completions: &fwkrequest.CompletionsRequest{Prompt: fwkrequest.Prompt{Raw: "hi"}},
			Payload: fwkrequest.PayloadMap{
				"prompt":                        "hi",
				reqcommon.FieldKVTransferParams: json.RawMessage(`{"prompt_token_ids":[7]}`),
			},
		},
	}
	for name, body := range tests {
		t.Run(name, func(t *testing.T) {
			p := newTestPlugin(render)
			req := &scheduling.InferenceRequest{Body: body}

			require.NoError(t, p.Produce(context.Background(), req, nil))

			require.NotNil(t, req.Body.TokenizedRequest)
			assert.Equal(t, backendTokens, req.Body.TokenizedRequest.Prompts[0].TokenIDs)
		})
	}
}

// A generate request with content_parts holds one token per media item. With
// the Coordinator's spans header every backend must return what it returns for
// the same prompt sent expanded with features.
func TestProduce_ExpandsPlaceholderSpans(t *testing.T) {
	backends := map[string]*Plugin{
		BackendVLLM:        newTestPlugin(failingTokenizer(t)),
		BackendEstimate:    {backend: estimateBackend{}, backendName: BackendEstimate},
		BackendPassthrough: {backend: passthroughBackend{}, backendName: BackendPassthrough},
	}
	features := &tokenization.MultiModalFeatures{
		MMHashes:       map[string][]string{"image": {"h-img"}, "audio": {"h-aud"}},
		MMPlaceholders: map[string][]kvblock.PlaceholderRange{"image": {{Offset: 1, Length: 3}}, "audio": {{Offset: 5, Length: 2}}},
	}
	var logs strings.Builder
	ctx := log.IntoContext(context.Background(), logging.NewTestLoggerWithWriter(&logs))
	contentParts := fwkrequest.PayloadMap{"content_parts": []any{map[string]any{"type": "image_url"}, map[string]any{"type": "audio_url"}}}
	produceWithPayload := func(t *testing.T, p *Plugin, payload fwkrequest.RequestPayload, spans string, ids []uint32, features *tokenization.MultiModalFeatures) *fwkrequest.TokenizedRequest {
		t.Helper()
		logs.Reset()
		req := &scheduling.InferenceRequest{
			Headers: map[string]string{reqcommon.MMPlaceholderSpansHeaderKey: spans},
			Body: &fwkrequest.InferenceRequestBody{Payload: payload, Generate: &fwkrequest.GenerateRequest{
				TokenIDs: ids, Features: features, CacheSalt: "tenant-a",
			}},
		}
		require.NoError(t, p.Produce(ctx, req, nil))
		require.NotNil(t, req.Body.TokenizedRequest)
		return req.Body.TokenizedRequest
	}
	produce := func(t *testing.T, p *Plugin, spans string, ids []uint32, features *tokenization.MultiModalFeatures) *fwkrequest.TokenizedRequest {
		t.Helper()
		return produceWithPayload(t, p, contentParts, spans, ids, features)
	}
	collapsed, expanded := []uint32{1, 9, 7, 8, 2}, []uint32{1, 9, 9, 9, 7, 8, 8, 2}
	for name, p := range backends {
		t.Run(name, func(t *testing.T) {
			got := produce(t, p, "1:3:image:h-img,3:2:audio:h-aud", collapsed, nil)
			assert.Equal(t, produce(t, p, "", expanded, features), got)
			assert.Len(t, got.Prompts[0].MultiModalFeatures, 2)
			assert.Equal(t, "tenant-a", got.CacheSalt)
		})
	}

	p := backends[BackendVLLM]
	for name, spans := range map[string]string{
		"malformed":         "1:3:image",
		"outside_token_ids": "5:3:image:h-img",
		"over_the_cap":      "1:" + strconv.Itoa(maxEstimatedPromptTokens) + ":image:h-img",
	} {
		t.Run(name+"_is_ignored", func(t *testing.T) {
			want := produce(t, p, "", collapsed, nil)
			assert.NotContains(t, logs.String(), reqcommon.MMPlaceholderSpansHeaderKey)
			assert.Equal(t, want, produce(t, p, spans, collapsed, nil))
			assert.Equal(t, 1, strings.Count(logs.String(), "ignoring "+reqcommon.MMPlaceholderSpansHeaderKey))
		})
	}
	// Only a body with content_parts holds collapsed spans.
	for name, payload := range map[string]fwkrequest.RequestPayload{
		"vllm_token_ids":      fwkrequest.PayloadMap{"token_ids": []any{1.0, 9.0, 7.0, 8.0, 2.0}},
		"empty_content_parts": fwkrequest.PayloadMap{"content_parts": []any{}},
		"empty_raw_parts":     fwkrequest.PayloadMap{"content_parts": json.RawMessage(`[ ]`)},
		"raw_parts_not_array": fwkrequest.PayloadMap{"content_parts": json.RawMessage(`{"type":"image_url"}`)},
		"sglang_input_ids":    fwkrequest.RawPayload(`{"input_ids":[1,9,7,8,2]}`),
	} {
		t.Run(name+"_ignores_the_header", func(t *testing.T) {
			got := produceWithPayload(t, p, payload, "1:3:image:h-img,3:2:audio:h-aud", collapsed, nil)
			assert.Equal(t, collapsed, got.Prompts[0].TokenIDs)
			assert.Empty(t, got.Prompts[0].MultiModalFeatures)
		})
	}
	t.Run("raw_content_parts", func(t *testing.T) {
		raw := fwkrequest.PayloadMap{"content_parts": json.RawMessage(` [{"type":"image_url"},{"type":"audio_url"}]`)}
		got := produceWithPayload(t, p, raw, "1:3:image:h-img,3:2:audio:h-aud", collapsed, nil)
		assert.Equal(t, produce(t, p, "", expanded, features), got)
	})
	t.Run("wire_features_win", func(t *testing.T) {
		assert.Equal(t, produce(t, p, "", expanded, features), produce(t, p, "1:3:image:other", expanded, features))
	})
	t.Run("other_apis_ignore_the_header", func(t *testing.T) {
		plain, withHeader := chatRequest(), chatRequest()
		withHeader.Headers = map[string]string{reqcommon.MMPlaceholderSpansHeaderKey: "0:3:image:h-img"}
		require.NoError(t, backends[BackendEstimate].Produce(ctx, plain, nil))
		require.NoError(t, backends[BackendEstimate].Produce(ctx, withHeader, nil))
		assert.Equal(t, plain.Body.TokenizedRequest, withHeader.Body.TokenizedRequest)
	})
}
