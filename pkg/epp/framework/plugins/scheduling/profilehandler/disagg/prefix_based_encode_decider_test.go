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

func TestPrefixBasedEncodeDecider(t *testing.T) {
	first := fwkrequest.MultiModalFeature{Hash: "a", Offset: 16, Length: 100}
	second := fwkrequest.MultiModalFeature{Hash: "b", Offset: 200, Length: 100}
	twoPrompts := mediaRequest(first)
	twoPrompts.Body.TokenizedRequest.Prompts = append(twoPrompts.Body.TokenizedRequest.Prompts, fwkrequest.PromptTokens{})
	promptLogprobs := mediaRequest(first)
	promptLogprobs.Body.ParsedPath = reqcommon.PathChatCompletions
	promptLogprobs.Body.Payload = fwkrequest.PayloadMap{reqcommon.FieldPromptLogprobs: float64(1)}

	tests := []struct {
		name         string
		req          *scheduling.InferenceRequest
		cachedBlocks int
		want         bool
	}{
		{"text_only", mediaRequest(), 0, false},
		{"nothing_cached", mediaRequest(first), 0, true},
		{"item_partly_cached", mediaRequest(first), 7, true},
		{"item_cached", mediaRequest(first), 8, false},
		{"last_item_not_cached", mediaRequest(first, second), 8, true},
		{"all_items_cached", mediaRequest(first, second), 19, false},
		{"item_without_length", mediaRequest(fwkrequest.MultiModalFeature{Hash: "a", Offset: 16}), 19, true},
		{"two_prompts", twoPrompts, 19, true},
		{"prompt_logprobs", promptLogprobs, 19, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			d := newPrefixBasedEncodeDecider(t, `{}`)
			endpoint := makeProfileRunResult("reader").TargetEndpoints[0]
			endpoint.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(tt.cachedBlocks, 20, 16))
			assert.Equal(t, tt.want, d.disaggregate(t.Context(), tt.req, endpoint))
		})
	}

	t.Run("no_prefix_match", func(t *testing.T) {
		d := newPrefixBasedEncodeDecider(t, `{}`)
		assert.True(t, d.disaggregate(t.Context(), mediaRequest(first), makeProfileRunResult("reader").TargetEndpoints[0]))
		assert.True(t, d.disaggregate(t.Context(), mediaRequest(first), nil))
	})
}

// A second question about the same image goes to the endpoint that has it cached, and no
// encode endpoint is picked for it.
func TestHandler_PrefixBasedEncodeDecider(t *testing.T) {
	h := NewDisaggProfileHandler(defaultDecodeProfile, "", defaultEncodeProfile, nil, newPrefixBasedEncodeDecider(t, `{}`))
	assert.Contains(t, h.Consumes().Required, attrprefix.PrefixCacheMatchInfoDataKey)
	profiles := map[string]scheduling.SchedulerProfile{
		defaultDecodeProfile: &mockProfile{},
		defaultEncodeProfile: &mockProfile{},
	}
	image := fwkrequest.MultiModalFeature{Hash: "a", Offset: 0, Length: 100}
	for _, tt := range []struct {
		name         string
		cachedBlocks int
		want         []string
	}{
		{"first_question", 0, []string{defaultEncodeProfile}},
		{"second_question", 8, []string{}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			decodeResult := makeProfileRunResult("decode")
			decodeResult.TargetEndpoints[0].Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(tt.cachedBlocks, 10, 16))
			next := h.Pick(t.Context(), mediaRequest(image), profiles, map[string]*scheduling.ProfileRunResult{defaultDecodeProfile: decodeResult})
			assert.Equal(t, tt.want, profileNames(next))
		})
	}
}

func TestPrefixBasedEncodeDecider_CachedMediaItems(t *testing.T) {
	first := fwkrequest.MultiModalFeature{Modality: reqcommon.ModalityImage, Offset: 16, Length: 100}
	second := fwkrequest.MultiModalFeature{Modality: reqcommon.ModalityImage, Offset: 200, Length: 100}
	audio := fwkrequest.MultiModalFeature{Modality: reqcommon.ModalityAudio, Offset: 200, Length: 100}
	twoPrompts := mediaRequest(first)
	twoPrompts.Body.TokenizedRequest.Prompts = append(twoPrompts.Body.TokenizedRequest.Prompts, fwkrequest.PromptTokens{})

	tests := []struct {
		name         string
		req          *scheduling.InferenceRequest
		cachedBlocks int
		wantCached   int
		wantTotal    int
	}{
		{"nothing_cached", mediaRequest(first, second), 0, 0, 2},
		{"first_item_cached", mediaRequest(first, second), 8, 1, 2},
		{"all_items_cached", mediaRequest(first, second), 19, 2, 2},
		{"first_item_without_length", mediaRequest(fwkrequest.MultiModalFeature{Modality: reqcommon.ModalityImage}, first), 19, 0, 2},
		{"first_of_two_modalities_cached", mediaRequest(first, audio), 8, 0, 2},
		{"both_modalities_cached", mediaRequest(first, audio), 19, 2, 2},
		{"two_prompts", twoPrompts, 19, 0, 0},
		{"text_only", mediaRequest(), 19, 0, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			d := newPrefixBasedEncodeDecider(t, `{}`)
			endpoint := makeProfileRunResult("reader").TargetEndpoints[0]
			endpoint.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(tt.cachedBlocks, 20, 16))
			cached, total := d.cachedMediaItems(tt.req, endpoint)
			assert.Equal(t, tt.wantCached, cached)
			assert.Equal(t, tt.wantTotal, total)
		})
	}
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
