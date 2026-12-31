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

package disagg

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
)

func newPrefixBasedEncodeDecider(t *testing.T, parameters string) *PrefixBasedEncodeDecider {
	t.Helper()
	p, err := PrefixBasedEncodeDeciderPluginFactory("encode-decider", json.NewDecoder(strings.NewReader(parameters)), nil)
	require.NoError(t, err)
	return p.(*PrefixBasedEncodeDecider)
}

// mediaRequest builds a request with one prompt that holds the given media items.
func mediaRequest(items ...fwkrequest.MultiModalFeature) *scheduling.InferenceRequest {
	return &scheduling.InferenceRequest{Body: &fwkrequest.InferenceRequestBody{
		TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{MultiModalFeatures: items}}},
	}}
}

func TestPrefixBasedEncodeDecider_Factory(t *testing.T) {
	d := newPrefixBasedEncodeDecider(t, `{}`)
	assert.Equal(t, plugin.TypedName{Type: PrefixBasedEncodeDeciderPluginType, Name: "encode-decider"}, d.TypedName())
	assert.Contains(t, d.Consumes().Required, attrprefix.PrefixCacheMatchInfoDataKey)

	d = newPrefixBasedEncodeDecider(t, `{"prefixMatchInfoProducerName": "precise"}`)
	assert.Contains(t, d.Consumes().Required, attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName("precise"))

	_, err := PrefixBasedEncodeDeciderPluginFactory("encode-decider", json.NewDecoder(strings.NewReader(`{"prefixMatchInfoProducerName": 1}`)), nil)
	require.Error(t, err)
}

// A second question about the same image goes to the endpoint that has it cached, and no
// encode endpoint is picked for it. When only the first items are cached, the header names them.
func TestHandler_PrefixBasedEncodeDecider(t *testing.T) {
	first := fwkrequest.MultiModalFeature{Modality: reqcommon.ModalityImage, Offset: 16, Length: 100}
	second := fwkrequest.MultiModalFeature{Modality: reqcommon.ModalityImage, Offset: 200, Length: 100}
	audio := fwkrequest.MultiModalFeature{Modality: reqcommon.ModalityAudio, Offset: 200, Length: 100}
	withoutLength := fwkrequest.MultiModalFeature{Modality: reqcommon.ModalityImage}
	twoPrompts := mediaRequest(first)
	twoPrompts.Body.TokenizedRequest.Prompts = append(twoPrompts.Body.TokenizedRequest.Prompts, fwkrequest.PromptTokens{})
	promptLogprobs := mediaRequest(first)
	promptLogprobs.Headers = map[string]string{":path": reqcommon.PathChatCompletions}
	promptLogprobs.Body.Payload = fwkrequest.PayloadMap{reqcommon.FieldPromptLogprobs: float64(1)}
	grpc := mediaRequest(first)
	grpc.Headers = map[string]string{":path": vllmpb.Inference_GenerateStream_FullMethodName}

	tests := []struct {
		name         string
		req          *scheduling.InferenceRequest
		cachedBlocks int
		wantEncode   bool
		wantHeader   string
	}{
		{"text_only", mediaRequest(), 0, false, ""},
		{"nothing_cached", mediaRequest(first), 0, true, ""},
		{"item_partly_cached", mediaRequest(first), 7, true, ""},
		{"item_cached", mediaRequest(first), 8, false, ""},
		{"first_of_two_items_cached", mediaRequest(first, second), 8, true, "1/2"},
		{"both_items_cached", mediaRequest(first, second), 19, false, ""},
		{"first_item_without_length", mediaRequest(withoutLength, first), 19, true, ""},
		{"first_of_two_modalities_cached", mediaRequest(first, audio), 8, true, ""},
		{"both_modalities_cached", mediaRequest(first, audio), 19, false, ""},
		{"two_prompts", twoPrompts, 19, true, ""},
		{"prompt_logprobs", promptLogprobs, 19, true, ""},
		{"vllm_grpc", grpc, 19, true, ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			decode := makeProfileRunResult("decode")
			decode.TargetEndpoints[0].Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(tt.cachedBlocks, 20, 16))
			encoded, header := runEncodeStage(t, StageOrderDecodeFirst, tt.req, decode)
			assert.Equal(t, tt.wantEncode, encoded)
			assert.Equal(t, tt.wantHeader, header)
		})
	}

	for name, stageOrder := range map[string]StageOrder{"no_prefix_match": StageOrderDecodeFirst, "no_prefix_match_prefill_first": StageOrderPrefillFirst} {
		t.Run(name, func(t *testing.T) {
			encoded, header := runEncodeStage(t, stageOrder, mediaRequest(first), makeProfileRunResult("decode"))
			assert.True(t, encoded)
			assert.Empty(t, header)
		})
	}
}

// runEncodeStage runs a request through a handler with a decode and an encode profile. It reports
// whether the encode profile ran, and the header that names the cached items for the sidecar.
func runEncodeStage(t *testing.T, stageOrder StageOrder, req *scheduling.InferenceRequest, decode *scheduling.ProfileRunResult) (encoded bool, header string) {
	t.Helper()
	h := NewDisaggProfileHandler(defaultDecodeProfile, "", defaultEncodeProfile, nil, newPrefixBasedEncodeDecider(t, `{}`)).WithStageOrder(stageOrder)
	assert.Contains(t, h.Consumes().Required, attrprefix.PrefixCacheMatchInfoDataKey)
	profiles := map[string]scheduling.SchedulerProfile{
		defaultDecodeProfile: &mockProfile{},
		defaultEncodeProfile: &mockProfile{},
	}
	results := map[string]*scheduling.ProfileRunResult{}
	for next := h.Pick(t.Context(), req, profiles, results); len(next) > 0; next = h.Pick(t.Context(), req, profiles, results) {
		if name := profileNames(next)[0]; name == defaultDecodeProfile {
			results[name] = decode
		} else {
			results[name] = makeProfileRunResult(name)
		}
	}
	if req.Headers == nil {
		req.Headers = map[string]string{}
	}
	require.NoError(t, h.PreRequest(t.Context(), req, &scheduling.SchedulingResult{PrimaryProfileName: defaultDecodeProfile, ProfileResults: results}))
	return results[defaultEncodeProfile] != nil, req.Headers[routing.EncoderCachedItemsHeader]
}

// The endpoint that reads the encoder output decides which items the sidecar leaves out.
func TestHandler_PreRequest_EncoderCachedItems(t *testing.T) {
	items := []fwkrequest.MultiModalFeature{{Offset: 0, Length: 100}, {Offset: 100, Length: 100}, {Offset: 200, Length: 100}}
	endpoint := func(name string, cachedBlocks int) *scheduling.ProfileRunResult {
		result := makeProfileRunResult(name)
		result.TargetEndpoints[0].Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(cachedBlocks, 20, 16))
		return result
	}
	for _, tt := range []struct {
		name    string
		decider deciderPlugin
		results map[string]*scheduling.ProfileRunResult
		want    string
	}{
		{
			name:    "decode_endpoint_reads",
			decider: newPrefixBasedEncodeDecider(t, `{}`),
			results: map[string]*scheduling.ProfileRunResult{"decode": endpoint("d", 13), "encode": endpoint("e", 0)},
			want:    "2/3",
		},
		{
			name:    "prefill_endpoint_reads",
			decider: newPrefixBasedEncodeDecider(t, `{}`),
			results: map[string]*scheduling.ProfileRunResult{"decode": endpoint("d", 13), "prefill": endpoint("p", 7), "encode": endpoint("e", 0)},
			want:    "1/3",
		},
		{
			name:    "nothing_cached",
			decider: newPrefixBasedEncodeDecider(t, `{}`),
			results: map[string]*scheduling.ProfileRunResult{"decode": endpoint("d", 0), "encode": endpoint("e", 0)},
		},
		{
			name:    "no_encode_stage",
			decider: newPrefixBasedEncodeDecider(t, `{}`),
			results: map[string]*scheduling.ProfileRunResult{"decode": endpoint("d", 20)},
		},
		{
			name:    "other_decider",
			decider: &AlwaysDisaggMultimodalDecider{},
			results: map[string]*scheduling.ProfileRunResult{"decode": endpoint("d", 13), "encode": endpoint("e", 0)},
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			h := NewDisaggProfileHandler("decode", "prefill", "encode", nil, tt.decider)
			request := mediaRequest(items...)
			request.Headers = map[string]string{routing.EncoderCachedItemsHeader: "3/3"}
			require.NoError(t, h.PreRequest(t.Context(), request, &scheduling.SchedulingResult{PrimaryProfileName: "decode", ProfileResults: tt.results}))
			assert.Equal(t, tt.want, request.Headers[routing.EncoderCachedItemsHeader])
		})
	}
}
