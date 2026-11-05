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

package lengthadaptiveload

import (
	"context"
	"encoding/json"
	"fmt"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
)

func newEndpointWithLoad(name string, requests, tokens int64) fwksched.Endpoint {
	return newEndpointWithState(name, requests, tokens, nil, &fwkdl.Metrics{})
}

func newEndpointWithLoadAndLabels(name string, requests, tokens int64, labels map[string]string) fwksched.Endpoint {
	return newEndpointWithState(name, requests, tokens, labels, &fwkdl.Metrics{})
}

func newEndpointWithState(name string, requests, tokens int64, labels map[string]string, metrics *fwkdl.Metrics) fwksched.Endpoint {
	ep := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{
			ID:     types.NamespacedName{Namespace: "default", Name: name},
			Labels: labels,
		},
		metrics,
		nil,
	)
	ep.Put(attrconcurrency.InFlightLoadDataKey, &attrconcurrency.InFlightLoad{
		Requests: requests,
		Tokens:   tokens,
	})
	return ep
}

func newTokenizedRequest(numTokens int) *fwksched.InferenceRequest {
	return &fwksched.InferenceRequest{
		RequestID: "test-req",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{
				Prompts: []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, numTokens)}},
			},
		},
	}
}

func TestFactory(t *testing.T) {
	tests := []struct {
		name       string
		pluginName string
		jsonParams string
		expectErr  bool
		check      func(t *testing.T, s *LengthAdaptiveLoadScorer)
	}{
		{
			name:       "default parameters",
			pluginName: "default-scorer",
			jsonParams: `{}`,
			expectErr:  false,
			check: func(t *testing.T, s *LengthAdaptiveLoadScorer) {
				assert.Equal(t, "default-scorer", s.TypedName().Name)
				assert.Equal(t, LengthAdaptiveLoadScorerType, s.TypedName().Type)
				assert.InDelta(t, defaultTokenCapFactor, s.params.TokenCapFactor, 1e-9)
				assert.Equal(t, 0, s.params.MaxTokenCapacity)
				assert.Equal(t, DefaultMaxTokenCapacityLabel, s.params.MaxTokenCapacityLabel)
			},
		},
		{
			name:       "custom parameters",
			pluginName: "custom-scorer",
			jsonParams: `{"tokenCapFactor": 1.15, "maxTokenCapacity": 133116, "maxTokenCapacityLabel": "custom/max-tokens", "inFlightLoadProducerName": "custom-producer"}`,
			expectErr:  false,
			check: func(t *testing.T, s *LengthAdaptiveLoadScorer) {
				assert.InDelta(t, 1.15, s.params.TokenCapFactor, 1e-9)
				assert.Equal(t, 133116, s.params.MaxTokenCapacity)
				assert.Equal(t, "custom/max-tokens", s.params.MaxTokenCapacityLabel)
				assert.Equal(t, "custom-producer", s.params.InFlightLoadProducerName)
			},
		},
		{
			name:       "non-positive tokenCapFactor returns error",
			pluginName: "zero-cap-factor",
			jsonParams: `{"tokenCapFactor": 0}`,
			expectErr:  true,
		},
		{
			name:       "negative tokenCapFactor returns error",
			pluginName: "neg-cap-factor",
			jsonParams: `{"tokenCapFactor": -0.5}`,
			expectErr:  true,
		},
		{
			name:       "negative maxTokenCapacity returns error",
			pluginName: "neg-capacity",
			jsonParams: `{"maxTokenCapacity": -1}`,
			expectErr:  true,
		},
		{
			name:       "malformed JSON returns error",
			pluginName: "bad-json",
			jsonParams: `{"tokenCapFactor": "invalid"}`,
			expectErr:  true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			raw := json.RawMessage(tt.jsonParams)
			p, err := Factory(tt.pluginName, fwkplugin.StrictDecoder(raw), nil)
			if tt.expectErr {
				require.Error(t, err)
				assert.Nil(t, p)
				return
			}
			require.NoError(t, err)
			require.NotNil(t, p)
			scorer, ok := p.(*LengthAdaptiveLoadScorer)
			require.True(t, ok)
			if tt.check != nil {
				tt.check(t, scorer)
			}
		})
	}
}

func TestLengthAdaptiveLoadScorer_MetadataAndConsumes(t *testing.T) {
	scorer := NewLengthAdaptiveLoadScorer(&Parameters{
		InFlightLoadProducerName: "custom-inflight",
	}).WithName("decode-lb")

	assert.Equal(t, LengthAdaptiveLoadScorerType, scorer.TypedName().Type)
	assert.Equal(t, "decode-lb", scorer.TypedName().Name)
	assert.Equal(t, fwksched.Distribution, scorer.Category())

	deps := scorer.Consumes()
	require.Len(t, deps.Required, 2)
	assert.Contains(t, deps.Required, tokenizer.TokenizedPromptDataKey)
	expectedLoadKey := attrconcurrency.InFlightLoadDataKey.WithNonEmptyProducerName("custom-inflight")
	assert.Contains(t, deps.Required, expectedLoadKey)
}

func TestLengthAdaptiveLoadScorer_DualPathFourPodScenarios(t *testing.T) {
	ctx := context.Background()
	scorer := NewLengthAdaptiveLoadScorer(&Parameters{
		TokenCapFactor:   1.05,
		MaxTokenCapacity: 133116,
	})

	// Cluster total = 200,000 tokens (mean = 50,000):
	// Pod A: low concurrency, high KV (above mean)
	// Pod B: low concurrency, mean KV
	// Pod C: medium concurrency, near-mean KV
	// Pod D: high concurrency, low KV
	podA := newEndpointWithLoad("podA", 1, 62000)
	podB := newEndpointWithLoad("podB", 2, 50000)
	podC := newEndpointWithLoad("podC", 6, 48000)
	podD := newEndpointWithLoad("podD", 12, 40000)
	endpoints := []fwksched.Endpoint{podA, podB, podC, podD}

	t.Run("short request routes to lowest-concurrency pod inside Z while protecting high-KV pod", func(t *testing.T) {
		// Z = 1.05 * (2000 + 200000) / 4 = 53025
		// Pod A: 64000 > Z -> Cat 1 [0.2, 0.5]
		// Pods B, C, D: <= Z -> Cat 2 [0.6, 1.0], ranked by min seq_e (Pod B wins)
		scores := scorer.Score(ctx, newTokenizedRequest(2000), endpoints)

		assert.GreaterOrEqual(t, scores[podB], 0.6)
		assert.GreaterOrEqual(t, scores[podC], 0.6)
		assert.GreaterOrEqual(t, scores[podD], 0.6)
		assert.LessOrEqual(t, scores[podA], 0.5)

		assert.Greater(t, scores[podB], scores[podC])
		assert.Greater(t, scores[podC], scores[podD])
		assert.Greater(t, scores[podD], scores[podA])
	})

	t.Run("medium request shifts winner to sole pod remaining under Z", func(t *testing.T) {
		// Z = 1.05 * (12000 + 200000) / 4 = 55650
		// Only Pod D (40000 + 12000 = 52000 <= 55650) remains in Cat 2.
		scores := scorer.Score(ctx, newTokenizedRequest(12000), endpoints)

		assert.InDelta(t, 1.0, scores[podD], 1e-9)
		assert.LessOrEqual(t, scores[podC], 0.5)
		assert.Greater(t, scores[podC], scores[podB])
		assert.Greater(t, scores[podB], scores[podA])
	})

	t.Run("long request pushes all pods above Z and falls back to Category 1 min tokens", func(t *testing.T) {
		// Z = 1.05 * (35000 + 200000) / 4 = 61687.5; all pods exceed Z.
		scores := scorer.Score(ctx, newTokenizedRequest(35000), endpoints)

		for _, ep := range endpoints {
			assert.GreaterOrEqual(t, scores[ep], 0.2)
			assert.LessOrEqual(t, scores[ep], 0.5)
		}
		assert.Greater(t, scores[podD], scores[podC])
		assert.Greater(t, scores[podC], scores[podB])
		assert.Greater(t, scores[podB], scores[podA])
	})

	t.Run("giant request relegates over-HBM pods to fallback band below feasible pods", func(t *testing.T) {
		// Pods A (147K) and B (135K) exceed 133,116 HBM cap; Pods C (133K) and D (125K) fit in Cat 1.
		scores := scorer.Score(ctx, newTokenizedRequest(85000), endpoints)

		assert.Greater(t, scores[podD], scores[podC])
		assert.GreaterOrEqual(t, scores[podC], 0.2)
		assert.LessOrEqual(t, scores[podB], 0.1)
		assert.LessOrEqual(t, scores[podA], 0.1)
		assert.Greater(t, scores[podB], scores[podA])
	})
}

func TestLengthAdaptiveLoadScorer_StrictLexicographicOrdering(t *testing.T) {
	ctx := context.Background()
	scorer := NewLengthAdaptiveLoadScorer(&Parameters{
		TokenCapFactor:   3.0, // wide cap so all pods qualify for Cat 2 in subtest 1
		MaxTokenCapacity: 200000,
	})

	t.Run("Category 2 prefers 1 fewer active request over any token gap and breaks seq ties by tokens", func(t *testing.T) {
		podLowSeqLowTok := newEndpointWithLoad("low-seq-low-tok", 2, 40000)
		podLowSeqHighTok := newEndpointWithLoad("low-seq-high-tok", 2, 60000)
		podNextSeqTinyTok := newEndpointWithLoad("next-seq-tiny-tok", 3, 1000)
		podHighSeqTinyTok := newEndpointWithLoad("high-seq-tiny-tok", 100, 1000)

		endpoints := []fwksched.Endpoint{podLowSeqLowTok, podLowSeqHighTok, podNextSeqTinyTok, podHighSeqTinyTok}
		scores := scorer.Score(ctx, newTokenizedRequest(1000), endpoints)

		assert.Greater(t, scores[podLowSeqLowTok], scores[podLowSeqHighTok], "equal seq_e breaks ties by lower tok_e")
		assert.Greater(t, scores[podLowSeqHighTok], scores[podNextSeqTinyTok], "seq=2 with 60K tokens must outrank seq=3 with 1K tokens")
		assert.Greater(t, scores[podNextSeqTinyTok], scores[podHighSeqTinyTok])
	})

	t.Run("Category 1 prefers 1 fewer token over any seq gap and breaks token ties by seq", func(t *testing.T) {
		strictScorer := NewLengthAdaptiveLoadScorer(&Parameters{
			TokenCapFactor:   1.05,
			MaxTokenCapacity: 200000,
		})
		podLowTokLowSeq := newEndpointWithLoad("low-tok-low-seq", 5, 50000)
		podLowTokHighSeq := newEndpointWithLoad("low-tok-high-seq", 50, 50000)
		podNextTokMinSeq := newEndpointWithLoad("next-tok-min-seq", 1, 50001)

		endpoints := []fwksched.Endpoint{podLowTokLowSeq, podLowTokHighSeq, podNextTokMinSeq}
		// 40K request pushes all pods above Z (1.05 * 190001 / 3 = 66500.35).
		scores := strictScorer.Score(ctx, newTokenizedRequest(40000), endpoints)

		assert.Greater(t, scores[podLowTokLowSeq], scores[podLowTokHighSeq], "equal tok_e breaks ties by lower seq_e")
		assert.Greater(t, scores[podLowTokHighSeq], scores[podNextTokMinSeq], "50000 tokens with seq=50 must outrank 50001 tokens with seq=1")
	})
}

func TestLengthAdaptiveLoadScorer_EdgeCases(t *testing.T) {
	ctx := context.Background()
	scorer := NewLengthAdaptiveLoadScorer(nil)

	t.Run("empty endpoints returns empty map", func(t *testing.T) {
		scores := scorer.Score(ctx, newTokenizedRequest(100), nil)
		assert.Empty(t, scores)
	})

	t.Run("idle pods tie at top of their tier without division by zero", func(t *testing.T) {
		idlePod := newEndpointWithLoad("idle-pod", 0, 0)
		missingAttrPod := fwksched.NewEndpoint(
			&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "no-attr-pod"}},
			&fwkdl.Metrics{},
			nil,
		)
		typedNilPod := fwksched.NewEndpoint(
			&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "typed-nil-pod"}},
			&fwkdl.Metrics{},
			nil,
		)
		var nilLoad *attrconcurrency.InFlightLoad
		typedNilPod.Put(attrconcurrency.InFlightLoadDataKey, nilLoad)

		endpoints := []fwksched.Endpoint{idlePod, missingAttrPod, typedNilPod}
		for _, tokCount := range []int{0, 100, 32000} {
			scores := scorer.Score(ctx, newTokenizedRequest(tokCount), endpoints)
			assert.Equal(t, scores[idlePod], scores[missingAttrPod])
			assert.Equal(t, scores[idlePod], scores[typedNilPod])
			assert.Greater(t, scores[idlePod], 0.0)
			assert.LessOrEqual(t, scores[idlePod], 1.0)
		}
	})

	t.Run("fallback to RequestSizeBytes when TokenizedRequest is absent", func(t *testing.T) {
		podHighKV := newEndpointWithLoad("pod-high-kv", 1, 100000)
		podLowKV := newEndpointWithLoad("pod-low-kv", 200, 20000)
		endpoints := []fwksched.Endpoint{podHighKV, podLowKV}

		longRawReq := &fwksched.InferenceRequest{
			RequestID:        "raw-long",
			RequestSizeBytes: 32000 * fwkrequest.BytesPerToken,
		}
		scores := scorer.Score(ctx, longRawReq, endpoints)
		assert.Greater(t, scores[podLowKV], scores[podHighKV])
	})

	t.Run("all pods over HBM capacity still rank least token-loaded highest in fallback band", func(t *testing.T) {
		cappedScorer := NewLengthAdaptiveLoadScorer(&Parameters{
			MaxTokenCapacity: 100000,
		})
		podLessLoaded := newEndpointWithLoad("pod-less", 10, 70000)
		podMoreLoaded := newEndpointWithLoad("pod-more", 2, 90000)
		endpoints := []fwksched.Endpoint{podLessLoaded, podMoreLoaded}

		scores := cappedScorer.Score(ctx, newTokenizedRequest(40000), endpoints)
		assert.LessOrEqual(t, scores[podLessLoaded], overScoreMax)
		assert.Greater(t, scores[podLessLoaded], scores[podMoreLoaded])
		assert.GreaterOrEqual(t, scores[podMoreLoaded], 0.0)
	})
}

func TestLengthAdaptiveLoadScorer_ScopeInvocation(t *testing.T) {
	ctx := context.Background()
	scorer := NewLengthAdaptiveLoadScorer(nil)
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{scorer})

	req := newTokenizedRequest(1024)
	pod1 := newEndpointWithLoad("pod1", 10, 5000)
	pod2 := newEndpointWithLoad("pod2", 20, 10000)

	scopedReq, scopedEndpoints, violations := datalayer.ScopeInvocation(
		logr.Discard(),
		"Score",
		scorer,
		req,
		[]fwksched.Endpoint{pod1, pod2},
	)
	scores := scorer.Score(ctx, scopedReq, scopedEndpoints)
	require.Len(t, scores, 2)
	require.NoError(t, violations.Write())
}

func TestLengthAdaptiveLoadScorer_DecodeLifecycleRetainsTokensUntilEndOfStream(t *testing.T) {
	ctx := context.Background()
	scorer := NewLengthAdaptiveLoadScorer(&Parameters{
		MaxTokenCapacity: 150000,
	})

	// Simulate inflight-load-producer releasing tokens at StartOfStream (load.Tokens = 0)
	// while req1 (32K tokens) is still actively decoding on pod1.
	pod1 := newEndpointWithLoad("pod1", 1, 0)
	pod2 := newEndpointWithLoad("pod2", 0, 0)

	req1 := newTokenizedRequest(32000)
	req1.RequestID = "req-1"
	result := &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"decode": {TargetEndpoints: []fwksched.Endpoint{pod1}},
		},
	}

	require.NoError(t, scorer.PreRequest(ctx, req1, result))

	// After StartOfStream, pod1 still accounts for 32K tokens:
	// Z = 1.05 * (32K + 32K) / 2 = 33.6K -> pod2 (32K <= 33.6K) is Cat 2, pod1 (64K > 33.6K) is Cat 1.
	scorer.ResponseBody(ctx, req1, &fwkrh.Response{StartOfStream: true}, nil)
	scoresDuringDecode := scorer.Score(ctx, newTokenizedRequest(32000), []fwksched.Endpoint{pod1, pod2})
	assert.GreaterOrEqual(t, scoresDuringDecode[pod2], 0.6)
	assert.LessOrEqual(t, scoresDuringDecode[pod1], 0.5)

	// Once EndOfStream arrives, pod1's 32K KV tokens are released and both idle-token pods tie in tok_e.
	scorer.ResponseBody(ctx, req1, &fwkrh.Response{EndOfStream: true}, nil)
	assert.Equal(t, 0, scorer.getDecodeTokens(pod1.GetMetadata().ID.String()))
}

func TestLengthAdaptiveLoadScorer_JanitorReapsStalledStreamAfterStartOfStream(t *testing.T) {
	janitorCtx, janitorCancel := context.WithCancel(context.Background())
	t.Cleanup(janitorCancel)

	scorer := NewLengthAdaptiveLoadScorer(nil)
	scorer.pluginState = fwkplugin.NewPluginState(
		janitorCtx,
		fwkplugin.WithStalenessThreshold(50*time.Millisecond),
		fwkplugin.WithCleanupInterval(10*time.Millisecond),
	)

	reqCtx, reqCancel := context.WithCancel(context.Background())
	t.Cleanup(reqCancel)

	pod1 := newEndpointWithLoad("pod1", 1, 0)
	req := newTokenizedRequest(32000)
	req.RequestID = "stalled-req"
	result := &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"decode": {TargetEndpoints: []fwksched.Endpoint{pod1}},
		},
	}

	require.NoError(t, scorer.PreRequest(reqCtx, req, result))

	// Silent prefill wait stays protected while reqCtx is alive.
	time.Sleep(120 * time.Millisecond)
	require.Equal(t, 32000, scorer.getDecodeTokens(pod1.GetMetadata().ID.String()))

	// StartOfStream unbinds reqCtx so a mid-stream stall is reaped once Touch expires.
	scorer.ResponseBody(reqCtx, req, &fwkrh.Response{StartOfStream: true, EndOfStream: false}, nil)
	require.Eventually(t, func() bool {
		return scorer.getDecodeTokens(pod1.GetMetadata().ID.String()) == 0
	}, 2*time.Second, 10*time.Millisecond)
}

func TestLengthAdaptiveLoadScorer_CapacityResolutionTiers(t *testing.T) {
	ctx := context.Background()

	t.Run("pod label overrides plugin parameter for heterogeneous pools", func(t *testing.T) {
		scorer := NewLengthAdaptiveLoadScorer(&Parameters{
			MaxTokenCapacity: 150000,
		})
		podT4 := newEndpointWithLoadAndLabels("pod-t4", 8, 15000, map[string]string{
			DefaultMaxTokenCapacityLabel: "30000",
		})
		podA10G := newEndpointWithLoadAndLabels("pod-a10g", 16, 40000, map[string]string{
			DefaultMaxTokenCapacityLabel: "60000",
		})

		// 18K request: podT4 (33K > 30K label) is over-HBM, podA10G (58K <= 60K label) fits.
		scores := scorer.Score(ctx, newTokenizedRequest(18000), []fwksched.Endpoint{podT4, podA10G})
		assert.LessOrEqual(t, scores[podT4], 0.1)
		assert.GreaterOrEqual(t, scores[podA10G], 0.2)
	})

	t.Run("scraped engine metrics supply capacity when MaxTokenCapacity is 0", func(t *testing.T) {
		scorer := NewLengthAdaptiveLoadScorer(nil)
		podSmall := newEndpointWithState("pod-small", 2, 15000, nil, &fwkdl.Metrics{
			CacheBlockSize: 128,
			CacheNumBlocks: 200, // 25,600 tokens
		})
		podLarge := newEndpointWithState("pod-large", 8, 30000, nil, &fwkdl.Metrics{
			CacheBlockSize: 128,
			CacheNumBlocks: 1000, // 128,000 tokens
		})

		// 15K request: podSmall (30K > 25.6K) is over-HBM, podLarge (45K <= 128K) fits.
		scores := scorer.Score(ctx, newTokenizedRequest(15000), []fwksched.Endpoint{podSmall, podLarge})
		assert.LessOrEqual(t, scores[podSmall], 0.1)
		assert.GreaterOrEqual(t, scores[podLarge], 0.2)
	})

	t.Run("invalid label falls back to plugin parameter", func(t *testing.T) {
		scorer := NewLengthAdaptiveLoadScorer(&Parameters{
			MaxTokenCapacity: 100000,
		})
		badLabelPod := newEndpointWithLoadAndLabels("pod-bad-label", 1, 75000, map[string]string{
			DefaultMaxTokenCapacityLabel: "-500",
		})
		assert.Equal(t, 100000, scorer.resolveMaxTokenCapacity(badLabelPod))
	})
}

func BenchmarkLengthAdaptiveLoadScorer_Score(b *testing.B) {
	numPods := 8
	endpoints := make([]fwksched.Endpoint, numPods)
	scorer := NewLengthAdaptiveLoadScorer(&Parameters{
		MaxTokenCapacity: 133116,
	})

	for i := range numPods {
		endpoints[i] = newEndpointWithLoad(
			fmt.Sprintf("pod%d", i),
			int64(i*20),
			int64(i*15000),
		)
	}

	req := newTokenizedRequest(4096)
	ctx := context.Background()

	b.ResetTimer()
	b.ReportAllocs()
	for b.Loop() {
		_ = scorer.Score(ctx, req, endpoints)
	}
}
