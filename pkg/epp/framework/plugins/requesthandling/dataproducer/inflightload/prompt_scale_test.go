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

package inflightload

import (
	"math"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/utils/ptr"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	outlenhdr "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/outlenbucket"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

func makeScaledTokenRequest(reqID string, rawTokens int, scale float64) *fwksched.InferenceRequest {
	return &fwksched.InferenceRequest{
		RequestID: reqID,
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{
				Prompts:          []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, rawTokens)}},
				PromptTokenScale: scale,
			},
		},
	}
}

func TestScalePromptTokens(t *testing.T) {
	cases := []struct {
		name   string
		tokens int64
		scale  float64
		want   int64
	}{
		{name: "unscaled_one", tokens: 500, scale: 1.0, want: 500},
		{name: "zero_tokens", tokens: 0, scale: 2.5, want: 0},
		{name: "negative_tokens_preserved", tokens: -5, scale: 2.5, want: -5},
		{name: "scale_up_rounds", tokens: 101, scale: 1.5, want: 152},
		{name: "scale_down_rounds", tokens: 100, scale: 0.7, want: 70},
		{name: "non_positive_scale_unscaled", tokens: 500, scale: 0, want: 500},
		{name: "nan_scale_unscaled", tokens: 500, scale: math.NaN(), want: 500},
		{name: "inf_scale_unscaled", tokens: 500, scale: math.Inf(1), want: 500},
		{name: "overflow_clamps_to_max_int64", tokens: math.MaxInt64 / 2, scale: 4.0, want: math.MaxInt64},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, scalePromptTokens(tc.tokens, tc.scale))
		})
	}
}

func TestInFlightLoadProducer_PromptTokenScale(t *testing.T) {
	t.Run("scales_without_prefix_cache_match", func(t *testing.T) {
		ctx := t.Context()
		p := newEngineLoadTestProducer(ctx, t, Config{})
		ep := newModelServerWithRole("pod-a", bylabel.RolePrefill)
		require.NoError(t, p.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventAddOrUpdate, Endpoint: ep}))

		schedEp := fwksched.NewEndpoint(ep.GetMetadata(), ep.GetMetrics(), ep.GetAttributes())
		req := makeScaledTokenRequest("req-1", 1000, 2.5)

		require.NoError(t, p.Produce(ctx, req, []fwksched.Endpoint{schedEp}))
		rawUncached, ok := schedEp.Get(p.uncachedRequestTokensDk)
		require.True(t, ok)
		assert.Equal(t, int64(2500), rawUncached.(*attrconcurrency.UncachedRequestTokens).Tokens)

		require.NoError(t, p.PreRequest(ctx, req, makePrefillSchedulingResult(ep)))
		assert.Equal(t, int64(2500), p.GetTokens(ep.GetMetadata().ID.String()))
	})

	t.Run("scales_once_after_prefix_cache_subtraction", func(t *testing.T) {
		ctx := t.Context()
		p := newEngineLoadTestProducer(ctx, t, Config{})
		ep := newModelServerWithRole("pod-a", bylabel.RolePrefill)
		require.NoError(t, p.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventAddOrUpdate, Endpoint: ep}))

		// 1024 raw pseudo-tokens = 64 blocks * 16; 48 blocks cached -> 16 uncached blocks = 256 raw pseudo-tokens.
		// Scaling by 2.5 after subtraction gives 640 (not 1024*2.5 - 768 = 1792).
		schedEp := fwksched.NewEndpoint(ep.GetMetadata(), ep.GetMetrics(), ep.GetAttributes())
		schedEp.Put(p.prefixMatchInfoDK, attrprefix.NewPrefixCacheMatchInfo(48, 64, 16))
		req := makeScaledTokenRequest("req-prefix", 1024, 2.5)

		require.NoError(t, p.Produce(ctx, req, []fwksched.Endpoint{schedEp}))
		rawUncached, ok := schedEp.Get(p.uncachedRequestTokensDk)
		require.True(t, ok)
		assert.Equal(t, int64(640), rawUncached.(*attrconcurrency.UncachedRequestTokens).Tokens)

		res := &fwksched.SchedulingResult{
			PrimaryProfileName: "prefill",
			PrefillProfileName: "prefill",
			ProfileResults: map[string]*fwksched.ProfileRunResult{
				"prefill": {TargetEndpoints: []fwksched.Endpoint{schedEp}},
			},
		}
		require.NoError(t, p.PreRequest(ctx, req, res))
		assert.Equal(t, int64(640), p.GetTokens(ep.GetMetadata().ID.String()))
	})

	t.Run("scales_full_prompt_when_skipping_prefix_cache", func(t *testing.T) {
		p := newTestProducer(t)
		p.addEstimatedOutputTokens = false
		res := makeSchedulingResult("pod")
		ep := res.ProfileResults["default"].TargetEndpoints[0]
		ep.Put(p.prefixMatchInfoDK, attrprefix.NewPrefixCacheMatchInfo(48, 64, 16))
		req := makeBodyRequest("req-skip", 1024, reqcommon.APITypeCompletions,
			fwkrequest.PayloadMap{reqcommon.FieldPromptLogprobs: 0})
		req.Body.TokenizedRequest.PromptTokenScale = 2.5

		require.NoError(t, p.Produce(t.Context(), req, []fwksched.Endpoint{ep}))
		raw, ok := ep.Get(p.uncachedRequestTokensDk)
		require.True(t, ok)
		assert.Equal(t, int64(2560), raw.(*attrconcurrency.UncachedRequestTokens).Tokens)

		require.NoError(t, p.PreRequest(t.Context(), req, res))
		assert.Equal(t, int64(2560), p.GetTokens(ep.GetMetadata().ID.String()))
	})

	t.Run("full_prefix_cache_hit_stays_zero", func(t *testing.T) {
		ctx := t.Context()
		p := newEngineLoadTestProducer(ctx, t, Config{})
		ep := newModelServerWithRole("pod-a", bylabel.RolePrefill)
		require.NoError(t, p.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventAddOrUpdate, Endpoint: ep}))

		schedEp := fwksched.NewEndpoint(ep.GetMetadata(), ep.GetMetrics(), ep.GetAttributes())
		schedEp.Put(p.prefixMatchInfoDK, attrprefix.NewPrefixCacheMatchInfo(64, 64, 16))
		req := makeScaledTokenRequest("req-full-hit", 1024, 2.5)

		require.NoError(t, p.Produce(ctx, req, []fwksched.Endpoint{schedEp}))
		rawUncached, ok := schedEp.Get(p.uncachedRequestTokensDk)
		require.True(t, ok)
		assert.Equal(t, int64(0), rawUncached.(*attrconcurrency.UncachedRequestTokens).Tokens)
	})

	t.Run("scales_uncached_indexed_plus_tail_beyond_prefix_cap", func(t *testing.T) {
		ctx := t.Context()
		p := newEngineLoadTestProducer(ctx, t, Config{})
		ep := newModelServerWithRole("pod-a", bylabel.RolePrefill)
		require.NoError(t, p.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventAddOrUpdate, Endpoint: ep}))

		// 1500 raw tokens, index capped at 64*16=1024 with 48 cached blocks (768).
		// uncachedIndexed = 256, tail = 1500 - 1024 = 476, total raw uncached = 732 -> * 2.0 = 1464.
		schedEp := fwksched.NewEndpoint(ep.GetMetadata(), ep.GetMetrics(), ep.GetAttributes())
		schedEp.Put(p.prefixMatchInfoDK, attrprefix.NewPrefixCacheMatchInfo(48, 64, 16))
		req := makeScaledTokenRequest("req-tail", 1500, 2.0)

		require.NoError(t, p.Produce(ctx, req, []fwksched.Endpoint{schedEp}))
		rawUncached, ok := schedEp.Get(p.uncachedRequestTokensDk)
		require.True(t, ok)
		assert.Equal(t, int64(1464), rawUncached.(*attrconcurrency.UncachedRequestTokens).Tokens)
	})

	t.Run("scales_prompt_only_not_estimated_output", func(t *testing.T) {
		ctx := t.Context()
		p := newEngineLoadTestProducer(ctx, t, Config{AddEstimatedOutputTokens: true})
		monoEp := newModelServerWithRole("pod-mono", bylabel.RolePrefillDecode)
		decodeEp := newModelServerWithRole("pod-decode", bylabel.RoleDecode)
		require.NoError(t, p.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventAddOrUpdate, Endpoint: monoEp}))
		require.NoError(t, p.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventAddOrUpdate, Endpoint: decodeEp}))

		req := makeScaledTokenRequest("req-out", 1000, 2.0)
		req.PutAttribute(outlenhdr.AttributeKey, outlenhdr.Short)

		monoSched := fwksched.NewEndpoint(monoEp.GetMetadata(), monoEp.GetMetrics(), monoEp.GetAttributes())
		decodeSched := fwksched.NewEndpoint(decodeEp.GetMetadata(), decodeEp.GetMetrics(), decodeEp.GetAttributes())
		require.NoError(t, p.Produce(ctx, req, []fwksched.Endpoint{monoSched, decodeSched}))

		monoUncached, ok := monoSched.Get(p.uncachedRequestTokensDk)
		require.True(t, ok)
		assert.Equal(t, int64(2000)+ShortOutputTokens, monoUncached.(*attrconcurrency.UncachedRequestTokens).Tokens)

		decodeUncached, ok := decodeSched.Get(p.uncachedRequestTokensDk)
		require.True(t, ok)
		assert.Equal(t, ShortOutputTokens, decodeUncached.(*attrconcurrency.UncachedRequestTokens).Tokens)
	})

	t.Run("aligns_post_scrape_burst_and_releases_cleanly_on_completion", func(t *testing.T) {
		ctx := t.Context()
		p := newEngineLoadTestProducer(ctx, t, Config{EngineLoadAttributeKey: testEngineLoadAttrKey})
		ep := newModelServerWithRole("pod-prefill", bylabel.RolePrefill)
		require.NoError(t, p.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventAddOrUpdate, Endpoint: ep}))

		scrapeTime := time.Now().Add(-50 * time.Millisecond)
		setEngineLoadSample(ep, testEngineLoadAttrKey, 5000, scrapeTime)

		req := makeScaledTokenRequest("req-burst", 400, 2.5)
		schedRes := makePrefillSchedulingResult(ep)
		req.SchedulingResult = schedRes
		require.NoError(t, p.PreRequest(ctx, req, schedRes))

		assert.Equal(t, int64(1000), p.GetTokens(ep.GetMetadata().ID.String()))
		assert.Equal(t, int64(5000+1000), readInFlightLoad(t, ep, p.dk).Tokens)

		// Even if the request's scale were mutated mid-flight, release decrements the
		// exact charged count recorded at PreRequest.
		req.Body.TokenizedRequest.PromptTokenScale = 1.2
		p.ResponseBody(ctx, req, &fwkrh.Response{
			StartOfStream:    true,
			EndOfStream:      true,
			TerminationCause: fwkrh.TerminationCauseNatural,
		}, ep.GetMetadata())

		assert.Equal(t, int64(0), p.GetTokens(ep.GetMetadata().ID.String()))
		assert.Equal(t, int64(5000), readInFlightLoad(t, ep, p.dk).Tokens)
	})

	t.Run("scales_kv_growth_held_prompt_tokens", func(t *testing.T) {
		ctx := t.Context()
		p := newEngineLoadTestProducer(ctx, t, Config{KVGrowthMaxOutputTokens: 1000})
		ep := newModelServerWithRole("pod-mono", bylabel.RolePrefillDecode)
		require.NoError(t, p.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventAddOrUpdate, Endpoint: ep}))

		// Short request (cap 100) holds 200 raw * 2.5 = 500 calibrated prompt tokens.
		// Long request (cap 1000) keeps decoding after the short one ends:
		//   at t=100: peak = 100*2 = 200
		//   at t=1000: 1000*1 - 500 = 500 (unscaled held=200 would give 800).
		shortReq := makeScaledTokenRequest("req-short", 200, 2.5)
		shortReq.Body.MaxOutputTokens = ptr.To(int64(100))
		longReq := makeScaledTokenRequest("req-long", 100, 1.0)
		longReq.Body.MaxOutputTokens = ptr.To(int64(1000))

		schedEp := fwksched.NewEndpoint(ep.GetMetadata(), ep.GetMetrics(), ep.GetAttributes())
		res := &fwksched.SchedulingResult{
			PrimaryProfileName: "default",
			ProfileResults: map[string]*fwksched.ProfileRunResult{
				"default": {TargetEndpoints: []fwksched.Endpoint{schedEp}},
			},
		}
		require.NoError(t, p.PreRequest(ctx, shortReq, res))
		require.NoError(t, p.PreRequest(ctx, longReq, res))

		load := readInFlightLoad(t, ep, p.dk)
		assert.Equal(t, int64(500), load.KVGrowthTokens)
	})

	t.Run("uncalibrated_zero_scale_preserves_raw_tokens", func(t *testing.T) {
		ctx := t.Context()
		p := newEngineLoadTestProducer(ctx, t, Config{})
		ep := newModelServerWithRole("pod-a", bylabel.RolePrefill)
		require.NoError(t, p.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventAddOrUpdate, Endpoint: ep}))

		schedEp := fwksched.NewEndpoint(ep.GetMetadata(), ep.GetMetrics(), ep.GetAttributes())
		req := makeScaledTokenRequest("req-raw", 777, 0)
		require.NoError(t, p.Produce(ctx, req, []fwksched.Endpoint{schedEp}))
		rawUncached, ok := schedEp.Get(p.uncachedRequestTokensDk)
		require.True(t, ok)
		assert.Equal(t, int64(777), rawUncached.(*attrconcurrency.UncachedRequestTokens).Tokens)
	})
}

func BenchmarkInFlightLoadProducer_EstimateRequestTokensScaled(b *testing.B) {
	ctx := b.Context()
	p := newEngineLoadTestProducer(ctx, b, Config{})
	ep := newModelServerWithRole("pod-prefill", bylabel.RolePrefill)
	schedEp := fwksched.NewEndpoint(ep.GetMetadata(), ep.GetMetrics(), ep.GetAttributes())
	schedEp.Put(p.prefixMatchInfoDK, attrprefix.NewPrefixCacheMatchInfo(48, 64, 16))
	req := makeScaledTokenRequest("req-bench", 1024, 2.25)

	b.ReportAllocs()
	for b.Loop() {
		if got := p.estimateRequestTokens(schedEp, req, 1024, false, false); got != 576 {
			b.Fatalf("unexpected token count: %d", got)
		}
	}
}
