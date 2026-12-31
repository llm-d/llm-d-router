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

package predictedlatency

import (
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	latencypredictor "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/predictedlatency/latencypredictorclient"
)

// TestProduce_SameNameInTwoNamespaces checks that endpoints that share a name
// but live in different namespaces keep their own prefix cache scores and
// stored predictions.
func TestProduce_SameNameInTwoNamespaces(t *testing.T) {
	endpoint := func(namespace string, matchedBlocks int) fwksched.Endpoint {
		ep := fwksched.NewEndpoint(
			&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: namespace, Name: "vllm-0"}},
			&fwkdl.Metrics{UpdateTime: time.Now()}, nil)
		ep.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(matchedBlocks, 10, 16))
		return ep
	}
	predictor := &mockPredictor{bulkPredictionsOverride: []latencypredictor.PredictionResponse{{TTFT: 100}, {TTFT: 200}}}
	pl := NewPredictedLatency(LatencyDataProviderPluginType, DefaultConfig, predictor)
	endpoints := []fwksched.Endpoint{endpoint("team-a", 9), endpoint("team-b", 0)}
	request := createTestInferenceRequest("req", 0, 0)

	require.NoError(t, pl.Produce(t.Context(), request, endpoints))

	require.Len(t, predictor.capturedBulkStrictRequests, 2)
	require.Equal(t, 0.9, predictor.capturedBulkStrictRequests[0].PrefixCacheScore, "team-a/vllm-0")
	require.Equal(t, 0.0, predictor.capturedBulkStrictRequests[1].PrefixCacheScore, "team-b/vllm-0")

	plCtx, err := pl.getPredictedLatencyContextForRequest(request)
	require.NoError(t, err)
	assert.Equal(t, 0.9, plCtx.prefixCacheScoresForEndpoints["team-a/vllm-0"])
	assert.Equal(t, 0.0, plCtx.prefixCacheScoresForEndpoints["team-b/vllm-0"])
	require.Contains(t, plCtx.predictionsForScheduling, "team-a/vllm-0")
	require.Contains(t, plCtx.predictionsForScheduling, "team-b/vllm-0")
	assert.Equal(t, 100.0, plCtx.predictionsForScheduling["team-a/vllm-0"].TTFT)
	assert.Equal(t, 200.0, plCtx.predictionsForScheduling["team-b/vllm-0"].TTFT)
}
