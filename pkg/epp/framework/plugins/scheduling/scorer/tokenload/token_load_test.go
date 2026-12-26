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
	"strings"
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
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

func TestTokenLoadScorer_RestoreCostFactor(t *testing.T) {
	tests := []struct {
		name          string
		params        string
		producerName  string
		inFlightA     int64
		wantA         float64
		wantRestoring float64
	}{
		{
			name:          "unset_factor_ignores_restore_tokens",
			params:        `{"queueThresholdTokens": 1000}`,
			wantA:         0.9,
			wantRestoring: 0.9,
		},
		{
			name:          "restore_tokens_break_a_tie",
			params:        `{"queueThresholdTokens": 1000, "restoreCostFactor": 0.1}`,
			wantA:         0.9,
			wantRestoring: 0.85,
		},
		{
			name:          "backlog_outweighs_restore_tokens",
			params:        `{"queueThresholdTokens": 1000, "restoreCostFactor": 0.1}`,
			inFlightA:     200,
			wantA:         0.7,
			wantRestoring: 0.85,
		},
		{
			name:          "named_producer",
			params:        `{"queueThresholdTokens": 1000, "restoreCostFactor": 0.1, "inFlightLoadProducerName": "prefill-load"}`,
			producerName:  "prefill-load",
			wantA:         0.9,
			wantRestoring: 0.85,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			plugin, err := TokenLoadScorerFactory(tt.name, json.NewDecoder(strings.NewReader(tt.params)), nil)
			require.NoError(t, err)
			scorer := plugin.(*TokenLoadScorer)
			inFlightKey := attrconcurrency.InFlightLoadDataKey.WithNonEmptyProducerName(tt.producerName)
			uncachedKey := attrconcurrency.UncachedRequestTokensDataKey.WithNonEmptyProducerName(tt.producerName)
			restoreKey := attrconcurrency.RestoreRequestTokensDataKey.WithNonEmptyProducerName(tt.producerName)

			a := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-a"}}, &fwkdl.Metrics{}, nil)
			a.Put(inFlightKey, &attrconcurrency.InFlightLoad{Tokens: tt.inFlightA})
			a.Put(uncachedKey, &attrconcurrency.UncachedRequestTokens{Tokens: 100})
			restoring := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-b"}}, &fwkdl.Metrics{}, nil)
			restoring.Put(uncachedKey, &attrconcurrency.UncachedRequestTokens{Tokens: 100})
			restoring.Put(restoreKey, &attrconcurrency.RestoreRequestTokens{Tokens: 500})
			scoped, _ := datalayer.Scope(logr.Discard(), "Scorer", scorer, []fwksched.Endpoint{a, restoring})

			scores := scorer.Score(t.Context(), &fwksched.InferenceRequest{}, scoped)

			assert.InDelta(t, tt.wantA, scores[scoped[0]], 0.0001)
			assert.InDelta(t, tt.wantRestoring, scores[scoped[1]], 0.0001)
		})
	}
}

func TestTokenLoadScorerFactory_RejectsNegativeRestoreCostFactor(t *testing.T) {
	_, err := TokenLoadScorerFactory("token-load", json.NewDecoder(strings.NewReader(`{"restoreCostFactor": -0.1}`)), nil)
	require.Error(t, err)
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
