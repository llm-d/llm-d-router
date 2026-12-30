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
	"context"
	"testing"

	"github.com/stretchr/testify/require"

	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	latencypredictor "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/predictedlatency/latencypredictorclient"
)

// TestRequestAbandoned_ReleasesContext covers a request that passes Produce and
// then leaves HandleRequest before PreRequest (Admitter denial, scheduler error,
// prepareRequest failure). The director releases producer state only through
// fwkrh.RequestAbandoned, so the SLO context must be gone after that call
// instead of staying in the store until contextTTL.
func TestRequestAbandoned_ReleasesContext(t *testing.T) {
	tests := []struct {
		name             string
		predictInProduce bool
	}{
		{name: "predictions disabled in Produce", predictInProduce: false},
		{name: "predictions enabled in Produce", predictInProduce: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := DefaultConfig
			cfg.PredictInProduce = tt.predictInProduce
			pl := NewPredictedLatency(LatencyDataProviderPluginType, cfg, &mockPredictor{
				bulkPredictionsOverride: []latencypredictor.PredictionResponse{{TTFT: 50, TPOT: 5}, {TTFT: 60, TPOT: 6}},
			})
			defer pl.sloContextStore.Stop()

			endpoints := []fwksched.Endpoint{
				createTestEndpoint("pod-a", 0.1, 0, 0),
				createTestEndpoint("pod-b", 0.2, 0, 0),
			}
			abandoned := createTestInferenceRequest("abandoned", 100, 10)
			kept := createTestInferenceRequest("kept", 100, 10)
			require.NoError(t, pl.Produce(context.Background(), abandoned, endpoints))
			require.NoError(t, pl.Produce(context.Background(), kept, endpoints))
			require.Equal(t, 2, pl.sloContextStore.Len(), "Produce should store an SLO context per request")

			// What director.releaseProducerState does for a request that never reaches PreRequest.
			abandoner, ok := any(pl).(fwkrh.RequestAbandoned)
			if ok {
				abandoner.RequestAbandoned(context.Background(), abandoned)
				// It must be safe to call again and when no state exists.
				abandoner.RequestAbandoned(context.Background(), abandoned)
				abandoner.RequestAbandoned(context.Background(), nil)
			}

			require.Falsef(t, pl.sloContextStore.Has(abandoned.RequestID),
				"SLO context of an abandoned request is retained until contextTTL (%s): implements RequestAbandoned=%t",
				cfg.ContextTTL.Duration, ok)
			require.True(t, pl.sloContextStore.Has(kept.RequestID), "SLO context of another request must be kept")
		})
	}
}
