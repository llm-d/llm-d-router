/*
Copyright 2025 The Kubernetes Authors.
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

package tokenload

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
)

func TestTokenLoadScorer(t *testing.T) {
	threshold := 1000.0

	scorer := &TokenLoadScorer{
		typedName:                    fwkplugin.TypedName{Type: TokenLoadScorerType, Name: TokenLoadScorerType},
		queueThresholdTokens:         threshold,
		inFlightLoadDataKey:          attrconcurrency.InFlightLoadDataKey.WithNonEmptyProducerName(""),
		uncachedRequestTokensDataKey: attrconcurrency.UncachedRequestTokensDataKey.WithNonEmptyProducerName(""),
	}

	t.Run("in-flight load only", func(t *testing.T) {
		pod1NN := types.NamespacedName{Namespace: "default", Name: "pod1"}
		pod2NN := types.NamespacedName{Namespace: "default", Name: "pod2"}
		pod3NN := types.NamespacedName{Namespace: "default", Name: "pod3"}

		endpoints := []fwksched.Endpoint{
			fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: pod1NN}, &fwkdl.Metrics{}, nil),
			fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: pod2NN}, &fwkdl.Metrics{}, nil),
			fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: pod3NN}, &fwkdl.Metrics{}, nil),
		}

		// pod1: 0 in-flight, no current-request impact. Score = 1 - 0/1000 = 1.0
		// pod2: 500 in-flight, no current-request impact. Score = 1 - 500/1000 = 0.5
		endpoints[1].Put(scorer.inFlightLoadDataKey, &attrconcurrency.InFlightLoad{Tokens: 500})
		// pod3: 1000 in-flight, no current-request impact. Score = 1 - 1000/1000 = 0.0
		endpoints[2].Put(scorer.inFlightLoadDataKey, &attrconcurrency.InFlightLoad{Tokens: 1000})

		scores := scorer.Score(context.Background(), &fwksched.InferenceRequest{}, endpoints)

		assert.InDelta(t, 1.0, scores[endpoints[0]], 0.0001, "Pod1 (0 tokens) should have score 1.0")
		assert.InDelta(t, 0.5, scores[endpoints[1]], 0.0001, "Pod2 (500 tokens) should have score 0.5")
		assert.InDelta(t, 0.0, scores[endpoints[2]], 0.0001, "Pod3 (1000 tokens) should have score 0.0")
	})

	t.Run("in-flight load plus current request impact", func(t *testing.T) {
		pod1NN := types.NamespacedName{Namespace: "default", Name: "pod1"}
		pod2NN := types.NamespacedName{Namespace: "default", Name: "pod2"}
		pod3NN := types.NamespacedName{Namespace: "default", Name: "pod3"}

		endpoints := []fwksched.Endpoint{
			fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: pod1NN}, &fwkdl.Metrics{}, nil),
			fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: pod2NN}, &fwkdl.Metrics{}, nil),
			fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: pod3NN}, &fwkdl.Metrics{}, nil),
		}

		// pod1: 0 in-flight + 250 current = 250. Score = 1 - 250/1000 = 0.75
		endpoints[0].Put(scorer.inFlightLoadDataKey, &attrconcurrency.InFlightLoad{Tokens: 0})
		endpoints[0].Put(scorer.uncachedRequestTokensDataKey, &attrconcurrency.UncachedRequestTokens{Tokens: 250})

		// pod2: 250 in-flight + 250 current = 500. Score = 1 - 500/1000 = 0.5
		endpoints[1].Put(scorer.inFlightLoadDataKey, &attrconcurrency.InFlightLoad{Tokens: 250})
		endpoints[1].Put(scorer.uncachedRequestTokensDataKey, &attrconcurrency.UncachedRequestTokens{Tokens: 250})

		// pod3: 750 in-flight + 250 current = 1000. Score = 1 - 1000/1000 = 0.0
		endpoints[2].Put(scorer.inFlightLoadDataKey, &attrconcurrency.InFlightLoad{Tokens: 750})
		endpoints[2].Put(scorer.uncachedRequestTokensDataKey, &attrconcurrency.UncachedRequestTokens{Tokens: 250})

		scores := scorer.Score(context.Background(), &fwksched.InferenceRequest{}, endpoints)

		assert.InDelta(t, 0.75, scores[endpoints[0]], 0.0001, "Pod1 (0 + 250 tokens) should have score 0.75")
		assert.InDelta(t, 0.5, scores[endpoints[1]], 0.0001, "Pod2 (250 + 250 tokens) should have score 0.5")
		assert.InDelta(t, 0.0, scores[endpoints[2]], 0.0001, "Pod3 (750 + 250 tokens) should have score 0.0")
	})

	t.Run("missing data key degrades gracefully", func(t *testing.T) {
		podNN := types.NamespacedName{Namespace: "default", Name: "pod-no-data"}
		endpoints := []fwksched.Endpoint{
			fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: podNN}, &fwkdl.Metrics{}, nil),
		}

		// No key set; should score as if 0 token load
		scores := scorer.Score(context.Background(), &fwksched.InferenceRequest{}, endpoints)
		assert.Equal(t, 1.0, scores[endpoints[0]], "Endpoint with missing key should have score 1.0 (0 load)")
	})

	t.Run("typed nil attribute handles gracefully", func(t *testing.T) {
		podNN := types.NamespacedName{Namespace: "default", Name: "pod-typed-nil"}
		endpoints := []fwksched.Endpoint{
			fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: podNN}, &fwkdl.Metrics{}, nil),
		}

		var nilLoad *attrconcurrency.InFlightLoad
		endpoints[0].Put(scorer.inFlightLoadDataKey, nilLoad)
		var nilUncached *attrconcurrency.UncachedRequestTokens
		endpoints[0].Put(scorer.uncachedRequestTokensDataKey, nilUncached)

		// Typed nil; should score as if 0 token load (no panic)
		scores := scorer.Score(context.Background(), &fwksched.InferenceRequest{}, endpoints)
		assert.Equal(t, 1.0, scores[endpoints[0]], "Endpoint with typed nil attribute should have score 1.0 (0 load)")
	})
}

func makeEndpointWithCustomSample(name, attrKey string, value float64, scrapeTime, updateTime time.Time) fwksched.Endpoint {
	m := fwkdl.NewMetrics()
	if attrKey != "" {
		update := fwkdl.NewScalarSampleUpdate(nil, "engine", scrapeTime, 1)
		update.ObserveCustom(attrKey, value)
		m.ScalarSamples = update.Result()
	}
	m.UpdateTime = updateTime
	return fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
		ID: types.NamespacedName{Namespace: "default", Name: name},
	}, m, nil)
}

func TestTokenLoadScorerFactory_EngineLoadInvalid(t *testing.T) {
	cases := []struct {
		name    string
		raw     string
		wantErr string
	}{
		{name: "max_age_without_key", raw: `{"engineLoadMaxAge":"2s"}`, wantErr: "requires engineLoadAttributeKey"},
		{name: "blank_key", raw: `{"engineLoadAttributeKey":"   "}`, wantErr: "must not be blank"},
		{name: "leading_whitespace", raw: `{"engineLoadAttributeKey":" engine_pending_tokens"}`, wantErr: "leading or trailing whitespace"},
		{name: "trailing_whitespace", raw: `{"engineLoadAttributeKey":"engine_pending_tokens "}`, wantErr: "leading or trailing whitespace"},
		{name: "reserved_custom_prefix", raw: `{"engineLoadAttributeKey":"CustomScalarSample:pending"}`, wantErr: "prefix reserved"},
		{name: "reserved_scalar_prefix", raw: `{"engineLoadAttributeKey":"ScalarSample:pending"}`, wantErr: "prefix reserved"},
		{name: "empty_duration", raw: `{"engineLoadAttributeKey":"engine_pending_tokens","engineLoadMaxAge":""}`, wantErr: "failed to unmarshal"},
		{name: "invalid_duration", raw: `{"engineLoadAttributeKey":"engine_pending_tokens","engineLoadMaxAge":"bad"}`, wantErr: "failed to unmarshal"},
		{name: "zero_duration", raw: `{"engineLoadAttributeKey":"engine_pending_tokens","engineLoadMaxAge":"0s"}`, wantErr: "must be positive"},
		{name: "negative_duration", raw: `{"engineLoadAttributeKey":"engine_pending_tokens","engineLoadMaxAge":"-1s"}`, wantErr: "must be positive"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := TokenLoadScorerFactory("tls", fwkplugin.StrictDecoder(json.RawMessage(tc.raw)), nil)
			require.ErrorContains(t, err, tc.wantErr)
		})
	}
}

func TestTokenLoadScorer_ConsumesEngineLoad(t *testing.T) {
	const attrKey = "engine_pending_tokens"

	openLoop, err := TokenLoadScorerFactory("open", fwkplugin.StrictDecoder(json.RawMessage(`{}`)), nil)
	require.NoError(t, err)
	assert.Empty(t, openLoop.(*TokenLoadScorer).Consumes().Optional)

	closedLoop, err := TokenLoadScorerFactory("closed", fwkplugin.StrictDecoder(json.RawMessage(
		`{"engineLoadAttributeKey":"`+attrKey+`"}`,
	)), nil)
	require.NoError(t, err)
	opt := closedLoop.(*TokenLoadScorer).Consumes().Optional
	assert.Equal(t, map[fwkplugin.DataKey]any{
		attrmetrics.CustomScalarSampleDataKey(attrKey): fwkdl.ScalarSample{},
	}, opt)
}

func TestTokenLoadScorer_EngineLoadAndFallback(t *testing.T) {
	const attrKey = "engine_pending_tokens"

	synctest.Test(t, func(t *testing.T) {
		p, err := TokenLoadScorerFactory("closed", fwkplugin.StrictDecoder(json.RawMessage(`{
			"queueThresholdTokens": 10000,
			"engineLoadAttributeKey": "engine_pending_tokens",
			"engineLoadMaxAge": "3s"
		}`)), nil)
		require.NoError(t, err)
		scorer := p.(*TokenLoadScorer)

		now := time.Now()
		addLoad := func(ep fwksched.Endpoint, inFlight, uncached int64) fwksched.Endpoint {
			ep.Put(scorer.inFlightLoadDataKey, &attrconcurrency.InFlightLoad{Tokens: inFlight})
			ep.Put(scorer.uncachedRequestTokensDataKey, &attrconcurrency.UncachedRequestTokens{Tokens: uncached})
			return ep
		}

		epOverloaded := addLoad(makeEndpointWithCustomSample("overloaded", attrKey, 8000, now.Add(-500*time.Millisecond), now), 500, 1000)
		epAboveCap := addLoad(makeEndpointWithCustomSample("above-cap", attrKey, 15000, now.Add(-500*time.Millisecond), now), 0, 1000)
		epLight := addLoad(makeEndpointWithCustomSample("light", attrKey, 1000, now.Add(-2500*time.Millisecond), now), 7000, 1000)
		epFreshZero := addLoad(makeEndpointWithCustomSample("fresh-zero", attrKey, 0, now.Add(-3*time.Second), now), 6000, 1000)
		// Partial-scrape case: Metrics.UpdateTime is fresh (now) while sample.ScrapeTime is stale.
		epStale := addLoad(makeEndpointWithCustomSample("stale", attrKey, 9999, now.Add(-3001*time.Millisecond), now), 3000, 1000)
		epZeroTime := addLoad(makeEndpointWithCustomSample("zero-time", attrKey, 9999, time.Time{}, now), 2000, 1000)
		epAbsent := addLoad(makeEndpointWithCustomSample("absent", "", 0, time.Time{}, now), 5000, 1000)
		epNegative := addLoad(makeEndpointWithCustomSample("negative", attrKey, -500, now.Add(-100*time.Millisecond), now), 9000, 1000)
		epNaN := addLoad(makeEndpointWithCustomSample("nan", attrKey, math.NaN(), now.Add(-100*time.Millisecond), now), 4000, 1000)
		epPosInf := addLoad(makeEndpointWithCustomSample("pos-inf", attrKey, math.Inf(1), now.Add(-100*time.Millisecond), now), 6000, 1000)
		epNegInf := addLoad(makeEndpointWithCustomSample("neg-inf", attrKey, math.Inf(-1), now.Add(-100*time.Millisecond), now), 7000, 1000)
		epNilMetrics := addLoad(fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
			ID: types.NamespacedName{Namespace: "default", Name: "nil-metrics"},
		}, nil, nil), 1000, 1000)

		scores := scorer.Score(t.Context(), &fwksched.InferenceRequest{}, []fwksched.Endpoint{
			epOverloaded, epAboveCap, epLight, epFreshZero, epStale, epZeroTime,
			epAbsent, epNegative, epNaN, epPosInf, epNegInf, epNilMetrics,
		})

		assert.InDelta(t, 0.10, scores[epOverloaded], 0.0001)
		assert.InDelta(t, 0.00, scores[epAboveCap], 0.0001)
		assert.InDelta(t, 0.80, scores[epLight], 0.0001)
		assert.InDelta(t, 0.90, scores[epFreshZero], 0.0001)
		assert.InDelta(t, 0.60, scores[epStale], 0.0001)
		assert.InDelta(t, 0.70, scores[epZeroTime], 0.0001)
		assert.InDelta(t, 0.40, scores[epAbsent], 0.0001)
		assert.InDelta(t, 0.90, scores[epNegative], 0.0001)
		assert.InDelta(t, 0.50, scores[epNaN], 0.0001)
		assert.InDelta(t, 0.30, scores[epPosInf], 0.0001)
		assert.InDelta(t, 0.20, scores[epNegInf], 0.0001)
		assert.InDelta(t, 0.80, scores[epNilMetrics], 0.0001)
	})
}

func TestTokenLoadScorer_EngineLoadDefaultMaxAgeAndDisabled(t *testing.T) {
	const attrKey = "engine_pending_tokens"

	synctest.Test(t, func(t *testing.T) {
		closed, err := TokenLoadScorerFactory("closed", fwkplugin.StrictDecoder(json.RawMessage(`{
			"queueThresholdTokens": 10000,
			"engineLoadAttributeKey": "engine_pending_tokens"
		}`)), nil)
		require.NoError(t, err)
		closedScorer := closed.(*TokenLoadScorer)

		open, err := TokenLoadScorerFactory("open", fwkplugin.StrictDecoder(json.RawMessage(`{
			"queueThresholdTokens": 10000
		}`)), nil)
		require.NoError(t, err)
		openScorer := open.(*TokenLoadScorer)

		now := time.Now()
		epAtDefault := makeEndpointWithCustomSample("at-2s", attrKey, 1000, now.Add(-2*time.Second), now)
		epAtDefault.Put(closedScorer.inFlightLoadDataKey, &attrconcurrency.InFlightLoad{Tokens: 8000})

		epPastDefault := makeEndpointWithCustomSample("past-2s", attrKey, 1000, now.Add(-2001*time.Millisecond), now)
		epPastDefault.Put(closedScorer.inFlightLoadDataKey, &attrconcurrency.InFlightLoad{Tokens: 8000})

		closedScores := closedScorer.Score(t.Context(), &fwksched.InferenceRequest{}, []fwksched.Endpoint{epAtDefault, epPastDefault})
		assert.InDelta(t, 0.90, closedScores[epAtDefault], 0.0001)
		assert.InDelta(t, 0.20, closedScores[epPastDefault], 0.0001)

		openScores := openScorer.Score(t.Context(), &fwksched.InferenceRequest{}, []fwksched.Endpoint{epAtDefault})
		assert.InDelta(t, 0.20, openScores[epAtDefault], 0.0001)
	})
}

func BenchmarkTokenLoadScorer_Score(b *testing.B) {
	numPods := 8
	endpoints := make([]fwksched.Endpoint, numPods)
	scorer := &TokenLoadScorer{
		typedName:                    fwkplugin.TypedName{Type: TokenLoadScorerType, Name: TokenLoadScorerType},
		queueThresholdTokens:         1000.0,
		inFlightLoadDataKey:          attrconcurrency.InFlightLoadDataKey.WithNonEmptyProducerName(""),
		uncachedRequestTokensDataKey: attrconcurrency.UncachedRequestTokensDataKey.WithNonEmptyProducerName(""),
	}

	for i := 0; i < numPods; i++ {
		ep := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
			ID: types.NamespacedName{Namespace: "default", Name: fmt.Sprintf("pod%d", i)},
		}, &fwkdl.Metrics{}, nil)
		ep.Put(scorer.inFlightLoadDataKey, &attrconcurrency.InFlightLoad{Tokens: int64(i * 100)})
		endpoints[i] = ep
	}

	req := &fwksched.InferenceRequest{}
	ctx := context.Background()

	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_ = scorer.Score(ctx, req, endpoints)
	}
}
