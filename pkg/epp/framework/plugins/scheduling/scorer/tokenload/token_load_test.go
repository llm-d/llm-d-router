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
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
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

func TestTokenLoadScorer_EstimatedTTFT(t *testing.T) {
	p, err := TokenLoadScorerFactory("ttft", json.NewDecoder(strings.NewReader(`{"scoreBy": "estimatedTTFT", "queueThresholdSeconds": 10}`)), nil)
	assert.NoError(t, err)
	scorer := p.(*TokenLoadScorer)
	assert.Contains(t, scorer.Consumes().Required, scorer.estimatedTTFTDataKey)

	endpoints := make([]fwksched.Endpoint, 6)
	for i := range endpoints {
		endpoints[i] = fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: fmt.Sprintf("pod%d", i)}}, &fwkdl.Metrics{}, nil)
	}
	// Token counts are ignored in estimatedTTFT mode.
	endpoints[0].Put(scorer.inFlightLoadDataKey, &attrconcurrency.InFlightLoad{Tokens: 100000})
	endpoints[0].Put(scorer.estimatedTTFTDataKey, &attrconcurrency.EstimatedTTFT{Seconds: 1})
	endpoints[1].Put(scorer.estimatedTTFTDataKey, &attrconcurrency.EstimatedTTFT{Seconds: 5})
	endpoints[2].Put(scorer.estimatedTTFTDataKey, &attrconcurrency.EstimatedTTFT{Seconds: 25})
	// endpoints[3] has no estimate.
	endpoints[4].Put(scorer.estimatedTTFTDataKey, &attrconcurrency.EstimatedTTFT{Seconds: math.NaN()})
	endpoints[5].Put(scorer.estimatedTTFTDataKey, &attrconcurrency.EstimatedTTFT{Seconds: math.Inf(1)})

	scores := scorer.Score(context.Background(), &fwksched.InferenceRequest{}, endpoints)
	assert.InDelta(t, 0.9, scores[endpoints[0]], 1e-9)
	assert.InDelta(t, 0.5, scores[endpoints[1]], 1e-9)
	assert.InDelta(t, 0.0, scores[endpoints[2]], 1e-9, "past threshold")
	assert.InDelta(t, 0.0, scores[endpoints[3]], 1e-9, "missing estimate")
	assert.False(t, math.IsNaN(scores[endpoints[4]]), "NaN estimate must not produce NaN score")
	assert.InDelta(t, 0.0, scores[endpoints[4]], 1e-9, "NaN estimate scores 0")
	assert.InDelta(t, 0.0, scores[endpoints[5]], 1e-9, "+Inf estimate scores 0")
}

func TestTokenLoadScorerFactory_ScoreByValidation(t *testing.T) {
	p, err := TokenLoadScorerFactory("default", nil, nil)
	assert.NoError(t, err)
	s := p.(*TokenLoadScorer)
	assert.False(t, s.scoreByEstimatedTTFT)
	assert.Equal(t, queueThresholdSecondsDefault, s.queueThresholdSeconds)
	assert.NotContains(t, s.Consumes().Required, s.estimatedTTFTDataKey)

	_, err = TokenLoadScorerFactory("bad-scoreby", json.NewDecoder(strings.NewReader(`{"scoreBy": "latency"}`)), nil)
	assert.ErrorContains(t, err, "scoreBy")

	_, err = TokenLoadScorerFactory("neg-threshold", json.NewDecoder(strings.NewReader(`{"scoreBy": "estimatedTTFT", "queueThresholdSeconds": -5}`)), nil)
	assert.ErrorContains(t, err, "queueThresholdSeconds")
}
