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
	"testing"
	"time"

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/tokenization"
	tokenizerTypes "github.com/llm-d/llm-d-router/pkg/kvcache/tokenization/types"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
	"k8s.io/utils/ptr"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllmgrpc"
	pb "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllmgrpc/api/gen"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllminference"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	"github.com/llm-d/llm-d-router/test/utils"
)

type mockTokenizer struct {
	renderFunc          func(payload fwkrequest.RequestPayload) ([][]uint32, [][]tokenizerTypes.Offset, error)
	renderChatFunc      func(payload fwkrequest.RequestPayload) ([]uint32, *tokenization.MultiModalFeatures, error)
	renderResponsesFunc func(payload fwkrequest.RequestPayload) ([]uint32, *tokenization.MultiModalFeatures, error)
}

func (m *mockTokenizer) Render(_ context.Context, payload fwkrequest.RequestPayload) ([][]uint32, [][]tokenizerTypes.Offset, error) {
	return m.renderFunc(payload)
}

func (m *mockTokenizer) RenderChat(_ context.Context, payload fwkrequest.RequestPayload) ([]uint32, *tokenization.MultiModalFeatures, error) {
	return m.renderChatFunc(payload)
}

func (m *mockTokenizer) RenderMessages(ctx context.Context, payload fwkrequest.RequestPayload) ([]uint32, *tokenization.MultiModalFeatures, error) {
	return m.RenderChat(ctx, payload)
}

func (m *mockTokenizer) RenderResponses(ctx context.Context, payload fwkrequest.RequestPayload) ([]uint32, *tokenization.MultiModalFeatures, error) {
	if m.renderResponsesFunc != nil {
		return m.renderResponsesFunc(payload)
	}
	return m.RenderChat(ctx, payload)
}

func newTestPlugin(tok tokenizer) *Plugin {
	return &Plugin{
		typedName:   plugin.TypedName{Type: PluginType, Name: "test"},
		backend:     renderBackend{tk: tok},
		backendName: BackendVLLM,
	}
}

// imageSource encodes src as the raw source of an Anthropic image block, so
// fixtures stay typed and their JSON is always valid.
func imageSource(src fwkrequest.AnthropicImageSource) json.RawMessage {
	raw, err := json.Marshal(src)
	if err != nil {
		panic(err)
	}
	return raw
}

func TestProduceTimeout(t *testing.T) {
	ctx := context.Background()

	// vLLM backend surfaces its configured render timeout (default mmTimeout).
	vp, err := NewPlugin(ctx, "tok", &tokenizerPluginConfig{ModelName: "m", VLLM: &vllmConfig{}})
	require.NoError(t, err)
	assert.Equal(t, defaultHTTPRenderMMTimeout, vp.ProduceTimeout())

	// The override value is the plugin's own configurable timeout.
	vp2, err := NewPlugin(ctx, "tok", &tokenizerPluginConfig{ModelName: "m", VLLM: &vllmConfig{MMTimeout: "45s"}})
	require.NoError(t, err)
	assert.Equal(t, 45*time.Second, vp2.ProduceTimeout())

	// Estimate backend declares none, so the director keeps its default.
	ep, err := NewPlugin(ctx, "tok", &tokenizerPluginConfig{Estimate: &estimateConfig{}})
	require.NoError(t, err)
	assert.Zero(t, ep.ProduceTimeout())

	// A render backend whose tokenizer manages no timeout keeps the default.
	assert.Zero(t, newTestPlugin(&mockTokenizer{}).ProduceTimeout())
}

func TestPluginFactory_Validation(t *testing.T) {
	ctx := utils.NewTestContext(t)
	handle := plugin.NewEppHandle(ctx, nil)

	tests := []struct {
		name       string
		params     string
		expectErr  bool
		errContain string
	}{
		{
			name:      "empty object selects estimate",
			params:    `{}`,
			expectErr: false,
		},
		{
			name:      "nil parameters select estimate",
			params:    "",
			expectErr: false,
		},
		{
			name:       "render backend requires modelName",
			params:     `{"vllm":{}}`,
			expectErr:  true,
			errContain: "'modelName' must be specified",
		},
		{
			name:      "estimate image static mode parses",
			params:    `{"estimate":{"image":{"mode":"static","static":{"staticToken":8}}}}`,
			expectErr: false,
		},
		{
			name:       "invalid estimate image mode",
			params:     `{"estimate":{"image":{"mode":"bogus"}}}`,
			expectErr:  true,
			errContain: "estimate.image.mode must be",
		},
		{
			name:       "invalid JSON",
			params:     `{invalid}`,
			expectErr:  true,
			errContain: "failed to parse",
		},
		{
			name:      "explicit estimate backend",
			params:    `{"backend":"estimate"}`,
			expectErr: false,
		},
		{
			name:      "explicit estimate backend with estimate parameters",
			params:    `{"backend":"estimate","estimate":{"image":{"mode":"static","static":{"staticToken":8}}}}`,
			expectErr: false,
		},
		{
			name:      "explicit vllm backend with modelName",
			params:    `{"backend":"vllm","modelName":"m"}`,
			expectErr: false,
		},
		{
			name:       "explicit vllm backend requires modelName",
			params:     `{"backend":"vllm"}`,
			expectErr:  true,
			errContain: "'modelName' must be specified when 'backend' is \"vllm\"",
		},
		{
			name:       "explicit vllm backend rejects estimate parameters",
			params:     `{"backend":"vllm","modelName":"m","estimate":{}}`,
			expectErr:  true,
			errContain: "'backend' is \"vllm\" but 'estimate' is set",
		},
		{
			name:       "explicit estimate backend rejects vllm parameters",
			params:     `{"backend":"estimate","vllm":{}}`,
			expectErr:  true,
			errContain: "'backend' is \"estimate\" but 'vllm' or 'modelName' is set",
		},
		{
			name:      "explicit passthrough backend",
			params:    `{"backend":"passthrough"}`,
			expectErr: false,
		},
		{
			name:       "explicit passthrough backend rejects vllm parameters",
			params:     `{"backend":"passthrough","vllm":{}}`,
			expectErr:  true,
			errContain: "'backend' is \"passthrough\" but 'vllm', 'modelName', or 'estimate' is set",
		},
		{
			name:       "explicit passthrough backend rejects modelName",
			params:     `{"backend":"passthrough","modelName":"m"}`,
			expectErr:  true,
			errContain: "'backend' is \"passthrough\" but 'vllm', 'modelName', or 'estimate' is set",
		},
		{
			name:       "explicit passthrough backend rejects estimate parameters",
			params:     `{"backend":"passthrough","estimate":{}}`,
			expectErr:  true,
			errContain: "'backend' is \"passthrough\" but 'vllm', 'modelName', or 'estimate' is set",
		},
		{
			name:       "unknown backend",
			params:     `{"backend":"uds"}`,
			expectErr:  true,
			errContain: "'backend' must be \"estimate\", \"passthrough\", or \"vllm\", got \"uds\"",
		},
		{
			name:       "estimates and vllm stay mutually exclusive without backend",
			params:     `{"modelName":"m","estimate":{}}`,
			expectErr:  true,
			errContain: "only one of 'estimate' or 'vllm' may be set",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var rawParams json.RawMessage
			if tt.params != "" {
				rawParams = json.RawMessage(tt.params)
			}

			p, err := PluginFactory("test-tokenizer", plugin.StrictDecoder(rawParams), handle)
			if tt.expectErr {
				require.Error(t, err)
				assert.Nil(t, p)
				assert.Contains(t, err.Error(), tt.errContain)
			} else {
				require.NoError(t, err)
				assert.NotNil(t, p)
			}
		})
	}
}

func TestPluginFactory_BackendSelection(t *testing.T) {
	ctx := utils.NewTestContext(t)
	handle := plugin.NewEppHandle(ctx, nil)

	tests := []struct {
		name    string
		params  string
		want    string
		wantErr string
	}{
		{name: "zero config infers estimate", params: `{}`, want: BackendEstimate},
		{name: "modelName alone infers vllm", params: `{"modelName":"m"}`, want: BackendVLLM},
		{name: "estimate block infers estimate", params: `{"estimate":{}}`, want: BackendEstimate},
		{name: "explicit estimate", params: `{"backend":"estimate"}`, want: BackendEstimate},
		{
			name:    "explicit estimate rejects modelName",
			params:  `{"backend":"estimate","modelName":"m"}`,
			wantErr: "'backend' is \"estimate\" but 'vllm' or 'modelName' is set",
		},
		{name: "explicit vllm", params: `{"backend":"vllm","modelName":"m"}`, want: BackendVLLM},
		{name: "explicit passthrough", params: `{"backend":"passthrough"}`, want: BackendPassthrough},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p, err := PluginFactory("test-tokenizer", plugin.StrictDecoder(json.RawMessage(tt.params)), handle)
			if tt.wantErr != "" {
				require.ErrorContains(t, err, tt.wantErr)
				return
			}
			require.NoError(t, err)
			tp, ok := p.(*Plugin)
			require.True(t, ok)
			assert.Equal(t, tt.want, tp.Backend())
		})
	}
}

func TestProduce_PopulatesTokenizedRequest(t *testing.T) {
	mm := &tokenization.MultiModalFeatures{
		MMHashes: map[string][]string{"image": {"hash-a", "hash-b"}},
		MMPlaceholders: map[string][]kvblock.PlaceholderRange{
			"image": {{Offset: 3, Length: 5}, {Offset: 20, Length: 7}},
		},
	}
	tok := &mockTokenizer{
		renderChatFunc: func(_ fwkrequest.RequestPayload) ([]uint32, *tokenization.MultiModalFeatures, error) {
			return []uint32{1, 2, 3, 4}, mm, nil
		},
	}
	p := newTestPlugin(tok)

	req := &scheduling.InferenceRequest{
		Body: &fwkrequest.InferenceRequestBody{
			ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Raw: "hi"}}}),
			Payload:         fwkrequest.PayloadMap{},
		},
	}
	require.NoError(t, p.Produce(context.Background(), req, nil))
	require.NotNil(t, req.Body.TokenizedRequest)
	assert.Equal(t, []uint32{1, 2, 3, 4}, req.Body.TokenizedRequest.Prompts[0].TokenIDs)
	require.Len(t, req.Body.TokenizedRequest.Prompts, 1)
	require.Len(t, req.Body.TokenizedRequest.Prompts[0].MultiModalFeatures, 2)

	assert.Equal(t, 3, req.Body.TokenizedRequest.Prompts[0].MultiModalFeatures[0].Offset)
	assert.Equal(t, "hash-a", req.Body.TokenizedRequest.Prompts[0].MultiModalFeatures[0].Hash)
	assert.Equal(t, 20, req.Body.TokenizedRequest.Prompts[0].MultiModalFeatures[1].Offset)
	assert.Equal(t, "hash-b", req.Body.TokenizedRequest.Prompts[0].MultiModalFeatures[1].Hash)
	assert.Equal(t, reqcommon.ModalityImage, req.Body.TokenizedRequest.Prompts[0].MultiModalFeatures[0].Modality)
}

func TestProduce_SkipsWhenAlreadyPopulated(t *testing.T) {
	existing := &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: []uint32{42}}}}
	p := newTestPlugin(&mockTokenizer{})
	req := &scheduling.InferenceRequest{
		Body: &fwkrequest.InferenceRequestBody{TokenizedRequest: existing},
	}
	require.NoError(t, p.Produce(context.Background(), req, nil))
	assert.Same(t, existing, req.Body.TokenizedRequest)
}

func TestProduce_SetsCacheSaltOnSkipPath(t *testing.T) {
	tok := &mockTokenizer{
		renderChatFunc: func(fwkrequest.RequestPayload) ([]uint32, *tokenization.MultiModalFeatures, error) {
			t.Fatal("backend must not run on the skip path")
			return nil, nil, nil
		},
	}
	existing := &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: []uint32{1, 2, 3}}}}
	p := newTestPlugin(tok)
	req := &scheduling.InferenceRequest{
		Body: &fwkrequest.InferenceRequestBody{
			ChatCompletions:  &fwkrequest.ChatCompletionsRequest{CacheSalt: "tenant-x"},
			Payload:          fwkrequest.RawPayload(`{"cache_salt":"tenant-x"}`),
			TokenizedRequest: existing,
		},
	}
	require.NoError(t, p.Produce(context.Background(), req, nil))
	assert.Same(t, existing, req.Body.TokenizedRequest)
	assert.Equal(t, "tenant-x", req.Body.TokenizedRequest.CacheSalt)
	assert.Equal(t, []uint32{1, 2, 3}, req.Body.TokenizedRequest.Prompts[0].TokenIDs)
}

func TestProduce_NilBody(t *testing.T) {
	p := newTestPlugin(&mockTokenizer{})
	req := &scheduling.InferenceRequest{}
	err := p.Produce(context.Background(), req, nil)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "request body is nil")
}

func TestProduce_TokenizerError(t *testing.T) {
	tok := &mockTokenizer{
		renderChatFunc: func(_ fwkrequest.RequestPayload) ([]uint32, *tokenization.MultiModalFeatures, error) {
			return nil, nil, assert.AnError
		},
	}
	p := newTestPlugin(tok)
	req := &scheduling.InferenceRequest{
		Body: &fwkrequest.InferenceRequestBody{
			ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Raw: "hi"}}}),
			Payload:         fwkrequest.PayloadMap{},
		},
	}
	err := p.Produce(context.Background(), req, nil)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "tokenization failed")
	assert.Nil(t, req.Body.TokenizedRequest)
}

// A body neither backend can read, such as the passthrough parser's raw
// payload, yields no tokenized request and no error.
func TestProduce_UnsupportedBodyType(t *testing.T) {
	for name, p := range map[string]*Plugin{
		"render":   newTestPlugin(&mockTokenizer{}),
		"estimate": {typedName: plugin.TypedName{Type: PluginType, Name: "test"}, backend: estimateBackend{}},
	} {
		t.Run(name, func(t *testing.T) {
			for bodyName, body := range map[string]*fwkrequest.InferenceRequestBody{
				"raw payload": {Payload: fwkrequest.RawPayload(`{"prompt":"hi"}`)},
				"empty map":   {Payload: fwkrequest.PayloadMap{}},
			} {
				req := &scheduling.InferenceRequest{Body: body}
				require.NoError(t, p.Produce(context.Background(), req, nil), bodyName)
				assert.Nil(t, req.Body.TokenizedRequest, bodyName)
			}
		})
	}
}

func TestProduce_GenerateUsesPreTokenizedIDs(t *testing.T) {
	// Generate requests carry pre-tokenized IDs — the tokenizer must NOT be called.
	tok := &mockTokenizer{
		renderFunc: func(_ fwkrequest.RequestPayload) ([][]uint32, [][]tokenizerTypes.Offset, error) {
			t.Error("tokenizer.Render must not be called for generate requests")
			return nil, nil, nil
		},
		renderChatFunc: func(_ fwkrequest.RequestPayload) ([]uint32, *tokenization.MultiModalFeatures, error) {
			t.Error("tokenizer.RenderChat must not be called for generate requests")
			return nil, nil, nil
		},
	}
	p := newTestPlugin(tok)

	tokenIDs := []uint32{1, 2, 3, 4, 5}
	req := &scheduling.InferenceRequest{
		Body: &fwkrequest.InferenceRequestBody{
			Generate: &fwkrequest.GenerateRequest{
				TokenIDs: tokenIDs,
			},
		},
	}

	require.NoError(t, p.Produce(context.Background(), req, nil))
	require.NotNil(t, req.Body.TokenizedRequest)
	assert.Equal(t, tokenIDs, req.Body.TokenizedRequest.Prompts[0].TokenIDs)
	assert.Nil(t, req.Body.TokenizedRequest.Prompts[0].MultiModalFeatures)
}

func TestProduce_EmptyGenerateSkipsTokenization(t *testing.T) {
	tok := &mockTokenizer{
		renderFunc: func(_ fwkrequest.RequestPayload) ([][]uint32, [][]tokenizerTypes.Offset, error) {
			t.Error("tokenizer.Render must not be called for an empty generate request")
			return nil, nil, nil
		},
	}
	p := newTestPlugin(tok)

	req := &scheduling.InferenceRequest{
		Body: &fwkrequest.InferenceRequestBody{Generate: &fwkrequest.GenerateRequest{}},
	}
	require.NoError(t, p.Produce(context.Background(), req, nil))
	assert.Nil(t, req.Body.TokenizedRequest)
}

func TestProduce_GenerateFlattensFeatures(t *testing.T) {
	// Generate requests with multimodal features must populate PromptTokens.MultiModalFeatures
	// in offset-sorted prompt order, so downstream prefix-cache scoring picks up image hashes.
	tok := &mockTokenizer{
		renderFunc: func(_ fwkrequest.RequestPayload) ([][]uint32, [][]tokenizerTypes.Offset, error) {
			t.Error("tokenizer.Render must not be called for generate requests")
			return nil, nil, nil
		},
		renderChatFunc: func(_ fwkrequest.RequestPayload) ([]uint32, *tokenization.MultiModalFeatures, error) {
			t.Error("tokenizer.RenderChat must not be called for generate requests")
			return nil, nil, nil
		},
	}
	p := newTestPlugin(tok)

	tokenIDs := []uint32{151644, 872, 198, 3838, 374, 279, 6722}
	req := &scheduling.InferenceRequest{
		Body: &fwkrequest.InferenceRequestBody{
			Generate: &fwkrequest.GenerateRequest{
				TokenIDs: tokenIDs,
				Features: &tokenization.MultiModalFeatures{
					MMHashes: map[string][]string{
						"image": {"abc123hash", "def456hash"},
					},
					MMPlaceholders: map[string][]kvblock.PlaceholderRange{
						"image": {
							{Offset: 1, Length: 3},
							{Offset: 4, Length: 3},
						},
					},
				},
			},
		},
	}

	require.NoError(t, p.Produce(context.Background(), req, nil))
	require.NotNil(t, req.Body.TokenizedRequest)
	assert.Equal(t, tokenIDs, req.Body.TokenizedRequest.Prompts[0].TokenIDs)
	assert.Equal(t,
		[]fwkrequest.MultiModalFeature{
			{Modality: reqcommon.ModalityImage, Hash: "abc123hash", Offset: 1, Length: 3},
			{Modality: reqcommon.ModalityImage, Hash: "def456hash", Offset: 4, Length: 3},
		},
		req.Body.TokenizedRequest.Prompts[0].MultiModalFeatures,
	)
}

func TestConvertMMFeaturesRoundTrip(t *testing.T) {
	src := &tokenization.MultiModalFeatures{
		MMHashes: map[string][]string{"image": {"h1", "h2"}},
		MMPlaceholders: map[string][]kvblock.PlaceholderRange{
			"image": {{Offset: 1, Length: 2}, {Offset: 10, Length: 3}},
		},
	}
	upstream := convertMMFeaturesToUpstream(src)
	require.Len(t, upstream, 2)

	hashes, ranges := ConvertMMFeaturesFromUpstream(upstream)
	assert.Equal(t, []string{"h1", "h2"}, hashes["image"])
	assert.Equal(t,
		[]kvblock.PlaceholderRange{{Offset: 1, Length: 2}, {Offset: 10, Length: 3}},
		ranges["image"],
	)
}

func TestConvertMMFeaturesNil(t *testing.T) {
	assert.Nil(t, convertMMFeaturesToUpstream(nil))
	assert.Nil(t, convertMMFeaturesToUpstream(&tokenization.MultiModalFeatures{}))
	h, r := ConvertMMFeaturesFromUpstream(nil)
	assert.Nil(t, h)
	assert.Nil(t, r)
}

func TestConvertMMFeaturesExcludesHashlessFeatures(t *testing.T) {
	// A missing hash carries no content identity; hashing it would make
	// prompts with different media collide on those blocks (issue #4155).
	// Such features stay in MultiModalFeatures for media detection and token
	// accounting, but never reach the cache-key maps.
	features := []fwkrequest.MultiModalFeature{
		{Modality: reqcommon.ModalityImage, Hash: "h1", Offset: 1, Length: 2},
		{Modality: reqcommon.ModalityImage, Hash: "", Offset: 5, Length: 3},
		{Modality: reqcommon.ModalityImage, Hash: "h2", Offset: 10, Length: 3},
	}
	hashes, ranges := ConvertMMFeaturesFromUpstream(features)
	assert.Equal(t, []string{"h1", "h2"}, hashes["image"])
	assert.Equal(t,
		[]kvblock.PlaceholderRange{{Offset: 1, Length: 2}, {Offset: 10, Length: 3}},
		ranges["image"],
		"the hashless span must not shift later items' pairing")
}

func TestProduces_PublishesBackendAttribute(t *testing.T) {
	ctx := context.Background()

	vp, err := NewPlugin(ctx, PluginType, &tokenizerPluginConfig{ModelName: "m", VLLM: &vllmConfig{}})
	require.NoError(t, err)
	assert.Equal(t, map[plugin.DataKey]any{
		TokenizedPromptDataKey: plugin.ProducedData{
			Type: fwkrequest.TokenizedRequest{},
			Attributes: map[string]string{
				AttrBackend:     BackendVLLM,
				AttrExactTokens: ExactTokensTrue,
			},
		},
	}, vp.Produces())

	pp, err := NewPlugin(ctx, PluginType, &tokenizerPluginConfig{Backend: BackendPassthrough})
	require.NoError(t, err)
	assert.Equal(t, map[plugin.DataKey]any{
		TokenizedPromptDataKey: plugin.ProducedData{
			Type: fwkrequest.TokenizedRequest{},
			Attributes: map[string]string{
				AttrBackend:     BackendPassthrough,
				AttrExactTokens: ExactTokensTrue,
			},
		},
	}, pp.Produces())

	ep, err := NewPlugin(ctx, PluginType, &tokenizerPluginConfig{Estimate: &estimateConfig{}})
	require.NoError(t, err)
	assert.Equal(t, map[plugin.DataKey]any{
		TokenizedPromptDataKey: plugin.ProducedData{
			Type: fwkrequest.TokenizedRequest{},
			Attributes: map[string]string{
				AttrBackend:     BackendEstimate,
				AttrExactTokens: ExactTokensFalse,
			},
		},
	}, ep.Produces())
}

func TestProduce_PassthroughBackend(t *testing.T) {
	ctx := context.Background()
	p, err := NewPlugin(ctx, PluginType, &tokenizerPluginConfig{Backend: BackendPassthrough})
	require.NoError(t, err)
	assert.Equal(t, time.Duration(0), p.ProduceTimeout())

	t.Run("generate token IDs with multimodal features and cache salt", func(t *testing.T) {
		req := &scheduling.InferenceRequest{
			Body: &fwkrequest.InferenceRequestBody{
				Generate: &fwkrequest.GenerateRequest{
					TokenIDs:  []uint32{10, 20, 30},
					CacheSalt: "salt-gen",
					Features: &tokenization.MultiModalFeatures{
						MMHashes: map[string][]string{"image": {"img-hash"}},
						MMPlaceholders: map[string][]kvblock.PlaceholderRange{
							"image": {{Offset: 1, Length: 2}},
						},
					},
				},
			},
		}
		require.NoError(t, p.Produce(ctx, req, nil))
		require.NotNil(t, req.Body.TokenizedRequest)
		assert.Equal(t, []uint32{10, 20, 30}, req.Body.TokenizedRequest.Prompts[0].TokenIDs)
		assert.Equal(t, "salt-gen", req.Body.TokenizedRequest.CacheSalt)
		assert.Equal(t, []fwkrequest.MultiModalFeature{{
			Modality: reqcommon.ModalityImage,
			Hash:     "img-hash",
			Offset:   1,
			Length:   2,
		}}, req.Body.TokenizedRequest.Prompts[0].MultiModalFeatures)
	})

	t.Run("embeddings token IDs", func(t *testing.T) {
		req := &scheduling.InferenceRequest{
			Body: &fwkrequest.InferenceRequestBody{
				Embeddings: &fwkrequest.EmbeddingsRequest{
					Input:     fwkrequest.EmbeddingsInput{TokenIDs: [][]uint32{{7, 8, 9}}},
					CacheSalt: "salt-emb",
				},
			},
		}
		require.NoError(t, p.Produce(ctx, req, nil))
		require.NotNil(t, req.Body.TokenizedRequest)
		assert.Equal(t, []uint32{7, 8, 9}, req.Body.TokenizedRequest.Prompts[0].TokenIDs)
		assert.Equal(t, "salt-emb", req.Body.TokenizedRequest.CacheSalt)
	})

	t.Run("completions token array prompt", func(t *testing.T) {
		req := &scheduling.InferenceRequest{
			Body: &fwkrequest.InferenceRequestBody{
				Completions: &fwkrequest.CompletionsRequest{
					Prompt:    fwkrequest.Prompt{TokenIDs: [][]uint32{{1, 2, 3}}},
					CacheSalt: "salt-comp",
				},
			},
		}
		require.NoError(t, p.Produce(ctx, req, nil))
		require.NotNil(t, req.Body.TokenizedRequest)
		assert.Equal(t, []uint32{1, 2, 3}, req.Body.TokenizedRequest.Prompts[0].TokenIDs)
		assert.Equal(t, "salt-comp", req.Body.TokenizedRequest.CacheSalt)
	})

	t.Run("pre-populated TokenizedRequest preserves tokens and fills cache salt", func(t *testing.T) {
		req := &scheduling.InferenceRequest{
			Body: &fwkrequest.InferenceRequestBody{
				Completions:      &fwkrequest.CompletionsRequest{CacheSalt: "salt-pre"},
				TokenizedRequest: fwkrequest.NewTokenizedRequest([][]uint32{{4, 5}}),
			},
		}
		require.NoError(t, p.Produce(ctx, req, nil))
		assert.Equal(t, []uint32{4, 5}, req.Body.TokenizedRequest.Prompts[0].TokenIDs)
		assert.Equal(t, "salt-pre", req.Body.TokenizedRequest.CacheSalt)
	})

	t.Run("text chat request produces no pseudo-tokens", func(t *testing.T) {
		req := &scheduling.InferenceRequest{
			Body: &fwkrequest.InferenceRequestBody{
				ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Raw: "hello"}}}),
			},
		}
		require.NoError(t, p.Produce(ctx, req, nil))
		assert.Nil(t, req.Body.TokenizedRequest)
	})

	t.Run("text generate request produces no pseudo-tokens", func(t *testing.T) {
		req := &scheduling.InferenceRequest{
			Body: &fwkrequest.InferenceRequestBody{
				Generate: &fwkrequest.GenerateRequest{Text: "hello"},
			},
		}
		require.NoError(t, p.Produce(ctx, req, nil))
		assert.Nil(t, req.Body.TokenizedRequest)
	})

	t.Run("completions token array with truncate_prompt_tokens produces no tokens", func(t *testing.T) {
		req := &scheduling.InferenceRequest{
			Body: &fwkrequest.InferenceRequestBody{
				Completions: &fwkrequest.CompletionsRequest{
					Prompt: fwkrequest.Prompt{TokenIDs: [][]uint32{{1, 2, 3}}},
				},
				Payload: fwkrequest.PayloadMap{reqcommon.FieldTruncatePromptTokens: float64(2)},
			},
		}
		require.NoError(t, p.Produce(ctx, req, nil))
		assert.Nil(t, req.Body.TokenizedRequest)
	})

	t.Run("embeddings token IDs with truncate_prompt_tokens produces no tokens", func(t *testing.T) {
		req := &scheduling.InferenceRequest{
			Body: &fwkrequest.InferenceRequestBody{
				Embeddings: &fwkrequest.EmbeddingsRequest{
					Input: fwkrequest.EmbeddingsInput{TokenIDs: [][]uint32{{7, 8, 9}}},
				},
				Payload: fwkrequest.PayloadMap{reqcommon.FieldTruncatePromptTokens: float64(2)},
			},
		}
		require.NoError(t, p.Produce(ctx, req, nil))
		assert.Nil(t, req.Body.TokenizedRequest)
	})
}

// exactTokenPlugins returns a plugin for each backend that publishes the exact
// tokens of a native generate prompt.
func exactTokenPlugins() []*Plugin {
	return []*Plugin{
		{backendName: BackendPassthrough, backend: passthroughBackend{}},
		{backendName: BackendVLLM, backend: renderBackend{tk: &mockTokenizer{
			renderFunc: func(fwkrequest.RequestPayload) ([][]uint32, [][]tokenizerTypes.Offset, error) {
				return [][]uint32{{1, 2, 3, 4, 5}}, nil, nil
			},
		}}},
	}
}

// produceGRPC parses a gRPC generate request and returns the TokenizedRequest
// that p attaches to it.
func produceGRPC(t *testing.T, p *Plugin, parser fwkrh.Parser, path string, msg proto.Message) *fwkrequest.TokenizedRequest {
	t.Helper()
	framed, err := grpcframe.MarshalProto(msg)
	require.NoError(t, err)
	parsed, err := parser.ParseRequest(t.Context(), framed, map[string]string{":path": path})
	require.NoError(t, err)

	req := &scheduling.InferenceRequest{Body: parsed.Body}
	require.NoError(t, p.Produce(t.Context(), req, nil))
	return req.Body.TokenizedRequest
}

// TestProduce_GRPCTruncatePromptTokens asserts a gRPC generate request with
// truncate_prompt_tokens yields no tokens on the vllm and passthrough backends:
// vLLM serves only the last tokens of the prompt, so neither the request's token
// IDs nor a render of its text match the prompt the engine computes.
func TestProduce_GRPCTruncatePromptTokens(t *testing.T) {
	tests := map[string]struct {
		parser fwkrh.Parser
		path   string
		req    proto.Message
	}{
		"token_ids": {
			parser: vllminference.NewVllmInferenceParser(),
			path:   vllmpb.Inference_Generate_FullMethodName,
			req: &vllmpb.GenerateRequest{
				Prompt:               &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 2, 3, 4, 5}}},
				TruncatePromptTokens: 3,
			},
		},
		"text": {
			parser: vllminference.NewVllmInferenceParser(),
			path:   vllmpb.Inference_Generate_FullMethodName,
			req: &vllmpb.GenerateRequest{
				Prompt: &vllmpb.GenerateRequest_Text{Text: "hello world"}, TruncatePromptTokens: 3,
			},
		},
		"legacy_text": {
			parser: vllmgrpc.NewVllmGRPCParser(),
			path:   "/vllm.grpc.engine.VllmEngine/Generate",
			req: &pb.GenerateRequest{
				Input:          &pb.GenerateRequest_Text{Text: "hello world"},
				SamplingParams: &pb.SamplingParams{TruncatePromptTokens: ptr.To(int32(3))},
			},
		},
	}
	for _, p := range exactTokenPlugins() {
		for name, tc := range tests {
			t.Run(p.backendName+"_"+name, func(t *testing.T) {
				assert.Nil(t, produceGRPC(t, p, tc.parser, tc.path, tc.req))
			})
		}
	}
}

// TestProduce_GRPCTruncatePromptTokensKeepsFeatures asserts the multimodal
// features of a truncated prompt are kept without its tokens.
func TestProduce_GRPCTruncatePromptTokensKeepsFeatures(t *testing.T) {
	msg := &vllmpb.GenerateRequest{
		Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 2, 3, 4, 5}}},
		Media: []*vllmpb.MediaItem{{
			Modality: vllmpb.Modality_MODALITY_IMAGE,
			Source: &vllmpb.MediaItem_Features{Features: &vllmpb.PreprocessedMediaFeatures{
				Identifier: "img-hash", Offset: 1, Length: 2,
			}},
		}},
		TruncatePromptTokens: 3,
	}
	for _, p := range exactTokenPlugins() {
		t.Run(p.backendName, func(t *testing.T) {
			tp := produceGRPC(t, p, vllminference.NewVllmInferenceParser(), vllmpb.Inference_Generate_FullMethodName, msg)
			require.NotNil(t, tp)
			assert.Zero(t, tp.TokenCount())
			require.Len(t, tp.Prompts, 1)
			assert.Len(t, tp.Prompts[0].MultiModalFeatures, 1)
		})
	}
}

// TestPluginFactory_ValidatesEstimateCaps rejects cap settings that would hide
// a configuration error at startup.
func TestPluginFactory_ValidatesEstimateCaps(t *testing.T) {
	handle := plugin.NewEppHandle(t.Context(), nil)
	tests := []struct {
		name    string
		params  string
		wantErr string
	}{
		{
			name:    "negative multimodal budget",
			params:  `{"backend":"estimate","estimate":{"maxMultimodalTokens":-1}}`,
			wantErr: "estimate.maxMultimodalTokens must be non-negative",
		},
		{
			name:    "multimodal budget above the prompt ceiling",
			params:  `{"backend":"estimate","estimate":{"maxMultimodalTokens":1048577}}`,
			wantErr: "estimate.maxMultimodalTokens must not exceed 1048576",
		},
		{
			name:    "negative video cap",
			params:  `{"backend":"estimate","estimate":{"video":{"maxVideoTokens":-1}}}`,
			wantErr: "estimate.video.maxVideoTokens must be non-negative",
		},
		{
			name:    "negative audio cap",
			params:  `{"backend":"estimate","estimate":{"audio":{"maxAudioTokens":-1}}}`,
			wantErr: "estimate.audio.maxAudioTokens must be non-negative",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := PluginFactory("test", plugin.StrictDecoder(json.RawMessage(tc.params)), handle)
			require.ErrorContains(t, err, tc.wantErr)
		})
	}
}

// TestPluginFactory_AcceptsZeroEstimateCaps checks that zero selects the
// built-in defaults rather than failing validation.
func TestPluginFactory_AcceptsZeroEstimateCaps(t *testing.T) {
	p, err := PluginFactory("test", plugin.StrictDecoder(json.RawMessage(
		`{"backend":"estimate","estimate":{"maxMultimodalTokens":0,"video":{"maxVideoTokens":0},"audio":{"maxAudioTokens":0}}}`)),
		plugin.NewEppHandle(t.Context(), nil))
	require.NoError(t, err)
	b := p.(*Plugin).backend.(estimateBackend)
	assert.Equal(t, defaultMaxMultimodalTokens, b.effectiveMaxMMTokens())
}

// TestPluginProduce_MultimodalHeadersCappedByBudget drives video and audio
// duration headers through Plugin.Produce and checks the request-wide budget
// holds across modalities.
func TestPluginProduce_MultimodalHeadersCappedByBudget(t *testing.T) {
	p, err := PluginFactory("test", plugin.StrictDecoder(json.RawMessage(`{"backend":"estimate"}`)),
		plugin.NewEppHandle(t.Context(), nil))
	require.NoError(t, err)
	req := &scheduling.InferenceRequest{
		Headers: map[string]string{
			metadata.VideoDurationHeaderKey: "100000",
			metadata.AudioDurationHeaderKey: "1000000",
		},
		Body: chatBody(
			fwkrequest.ContentBlock{Type: "video_url", VideoURL: fwkrequest.VideoBlock{URL: "https://example.com/v.mp4"}},
			fwkrequest.ContentBlock{Type: "audio_url", AudioURL: fwkrequest.AudioURLBlock{URL: "https://example.com/a.wav"}},
		),
	}
	require.NoError(t, p.(*Plugin).Produce(t.Context(), req, nil))
	require.NotNil(t, req.Body.TokenizedRequest)
	features := req.Body.TokenizedRequest.Prompts[0].MultiModalFeatures
	require.Len(t, features, 2)
	assert.Equal(t, defaultMaxMultimodalTokens, features[0].Length, "the video takes the whole budget")
	assert.Equal(t, 1, features[1].Length, "the audio keeps one placeholder past the budget")
}
