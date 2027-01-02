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

package loraaffinity

import (
	"context"
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

func TestLoraAffinityScorer(t *testing.T) {
	tests := []struct {
		name                   string
		request                *fwksched.InferenceRequest
		endpoints              []fwksched.Endpoint
		expectedScoresEndpoint map[string]float64 // Map of endpoint name to expected score
	}{
		{
			name:    "Target model is active",
			request: &fwksched.InferenceRequest{TargetModel: "active-model-1"},
			endpoints: []fwksched.Endpoint{
				fwksched.NewEndpoint(
					&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}},
					&fwkdl.Metrics{
						ActiveModels:    map[string]int{"active-model-1": 1},
						WaitingModels:   map[string]int{},
						MaxActiveModels: 5,
					}, nil),
			},
			expectedScoresEndpoint: map[string]float64{
				"pod1": 1.0,
			},
		},
		{
			name:    "Target model is waiting, adapter slots saturated",
			request: &fwksched.InferenceRequest{TargetModel: "active-model-1"},
			endpoints: []fwksched.Endpoint{
				fwksched.NewEndpoint(
					&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}},
					&fwkdl.Metrics{
						ActiveModels:    map[string]int{"active-model-2": 2},
						WaitingModels:   map[string]int{"active-model-1": 1},
						MaxActiveModels: 2,
					}, nil),
			},
			expectedScoresEndpoint: map[string]float64{
				"pod1": 0.6,
			},
		},
		{
			name:    "Target model not active or waiting: full endpoint scores 0, unreported capacity scores as free",
			request: &fwksched.InferenceRequest{TargetModel: "active-model-1"},
			endpoints: []fwksched.Endpoint{
				fwksched.NewEndpoint(
					&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}},
					&fwkdl.Metrics{
						ActiveModels:    map[string]int{"active-model-2": 2},
						WaitingModels:   map[string]int{"active-model-3": 1},
						MaxActiveModels: 2,
					}, nil),
				fwksched.NewEndpoint(
					&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod2"}},
					&fwkdl.Metrics{
						ActiveModels:    map[string]int{},
						WaitingModels:   map[string]int{},
						MaxActiveModels: 0,
					}, nil),
			},
			expectedScoresEndpoint: map[string]float64{
				"pod1": 0.0,
				"pod2": 0.8,
			},
		},
		{
			name:    "Multipleendpoints with mixed active and waiting models",
			request: &fwksched.InferenceRequest{TargetModel: "active-model-1"},
			endpoints: []fwksched.Endpoint{
				fwksched.NewEndpoint(
					&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}},
					&fwkdl.Metrics{
						ActiveModels:    map[string]int{"active-model-1": 1},
						WaitingModels:   map[string]int{},
						MaxActiveModels: 5,
					}, nil),
				fwksched.NewEndpoint(
					&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod2"}},
					&fwkdl.Metrics{
						ActiveModels:    map[string]int{"active-model-2": 4},
						WaitingModels:   map[string]int{"active-model-1": 1},
						MaxActiveModels: 5,
					}, nil),
				fwksched.NewEndpoint(
					&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod3"}},
					&fwkdl.Metrics{
						ActiveModels:    map[string]int{"active-model-2": 1},
						WaitingModels:   map[string]int{},
						MaxActiveModels: 2,
					}, nil),
				fwksched.NewEndpoint(
					&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod4"}},
					&fwkdl.Metrics{
						ActiveModels:    map[string]int{"active-model-3": 1},
						WaitingModels:   map[string]int{"active-model-1": 1},
						MaxActiveModels: 2,
					}, nil),
				fwksched.NewEndpoint(
					&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod5"}},
					&fwkdl.Metrics{
						ActiveModels:    map[string]int{"active-model-4": 1, "active-model-5": 1},
						WaitingModels:   map[string]int{},
						MaxActiveModels: 2,
					}, nil),
			},
			expectedScoresEndpoint: map[string]float64{
				"pod1": 1.0,
				"pod2": 0.8,
				"pod3": 0.8,
				"pod4": 0.6,
				"pod5": 0.0,
			},
		},
		{
			name:    "vLLM-shaped: target in both maps scores active",
			request: &fwksched.InferenceRequest{TargetModel: "adapter-a"},
			endpoints: []fwksched.Endpoint{
				fwksched.NewEndpoint(
					&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}},
					&fwkdl.Metrics{
						ActiveModels:    map[string]int{"adapter-a": 1, "adapter-b": 1},
						WaitingModels:   map[string]int{"adapter-a": 1, "adapter-b": 1},
						MaxActiveModels: 4,
					}, nil),
			},
			expectedScoresEndpoint: map[string]float64{
				"pod1": 1.0,
			},
		},
		{
			name:    "vLLM-shaped: target not in maps, capacity available vs saturated",
			request: &fwksched.InferenceRequest{TargetModel: "target-adapter"},
			endpoints: []fwksched.Endpoint{
				fwksched.NewEndpoint(
					&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}},
					&fwkdl.Metrics{
						ActiveModels:    map[string]int{"adapter-a": 1, "adapter-b": 1},
						WaitingModels:   map[string]int{"adapter-a": 1, "adapter-b": 1},
						MaxActiveModels: 4,
					}, nil),
				fwksched.NewEndpoint(
					&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod2"}},
					&fwkdl.Metrics{
						ActiveModels:    map[string]int{"adapter-a": 1, "adapter-b": 1, "adapter-c": 1, "adapter-d": 1},
						WaitingModels:   map[string]int{"adapter-a": 1, "adapter-b": 1, "adapter-c": 1, "adapter-d": 1},
						MaxActiveModels: 4,
					}, nil),
			},
			expectedScoresEndpoint: map[string]float64{
				"pod1": 0.8,
				"pod2": 0.0,
			},
		},
		{
			// vLLM reports max_lora only after its first engine step, so an
			// endpoint that has not served yet has zero-value LoRA metrics.
			name:    "Capacity not reported yet: scores as free, active still wins, full still loses",
			request: &fwksched.InferenceRequest{TargetModel: "adapter-1"},
			endpoints: []fwksched.Endpoint{
				fwksched.NewEndpoint(
					&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "never-served"}},
					&fwkdl.Metrics{}, nil),
				fwksched.NewEndpoint(
					&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "free-slot"}},
					&fwkdl.Metrics{
						ActiveModels:    map[string]int{"adapter-2": 1},
						WaitingModels:   map[string]int{},
						MaxActiveModels: 4,
					}, nil),
				fwksched.NewEndpoint(
					&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "active"}},
					&fwkdl.Metrics{
						ActiveModels:    map[string]int{"adapter-1": 1},
						WaitingModels:   map[string]int{},
						MaxActiveModels: 4,
					}, nil),
				fwksched.NewEndpoint(
					&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "full"}},
					&fwkdl.Metrics{
						ActiveModels:    map[string]int{"adapter-2": 1, "adapter-3": 1},
						WaitingModels:   map[string]int{},
						MaxActiveModels: 2,
					}, nil),
			},
			expectedScoresEndpoint: map[string]float64{
				"never-served": 0.8,
				"free-slot":    0.8,
				"active":       1.0,
				"full":         0.0,
			},
		},
		{
			name:                   "Empty pods slice",
			request:                &fwksched.InferenceRequest{TargetModel: "modelA"},
			endpoints:              []fwksched.Endpoint{},
			expectedScoresEndpoint: map[string]float64{}, // No pods, no scores
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			scorer := &LoraAffinityScorer{}
			scores := scorer.Score(context.Background(), test.request, test.endpoints)

			for _, endpoint := range test.endpoints {
				expectedScore, ok := test.expectedScoresEndpoint[endpoint.GetMetadata().ID.Name]
				if !ok {
					t.Fatalf("Expected score not found for endpoint %s in test %s", endpoint.GetMetadata().ID, test.name)
				}
				assert.InDelta(t, expectedScore, scores[endpoint], 0.0001, "Endpoint %s should have score %f", endpoint.GetMetadata().ID.Name, expectedScore)
			}
			assert.Len(t, scores, len(test.expectedScoresEndpoint), "Number of scored endpoints should match expected")
		})
	}
}

func BenchmarkLoraAffinityScorer_Score(b *testing.B) {
	const target = "target-adapter"
	// One entry per score tier, repeated across the endpoints.
	tiers := []struct {
		active, waiting map[string]int
		wantScore       float64
	}{
		{active: map[string]int{target: 1, "adapter-a": 1}, waiting: map[string]int{target: 1}, wantScore: 1.0},
		{active: map[string]int{"adapter-a": 1, "adapter-b": 1}, waiting: map[string]int{"adapter-a": 1}, wantScore: 0.8},
		{active: map[string]int{"adapter-a": 1, "adapter-b": 1, "adapter-c": 1}, waiting: map[string]int{target: 1}, wantScore: 0.6},
		{active: map[string]int{"adapter-a": 1, "adapter-b": 1, "adapter-c": 1}, waiting: map[string]int{"adapter-d": 1}, wantScore: 0.0},
	}

	for _, n := range []int{5, 25, 100} {
		b.Run(fmt.Sprintf("endpoints=%d", n), func(b *testing.B) {
			ctx := context.Background()
			scorer := NewLoraAffinityScorer()
			req := &fwksched.InferenceRequest{TargetModel: target}
			endpoints := make([]fwksched.Endpoint, n)
			for i := range endpoints {
				tier := tiers[i%len(tiers)]
				endpoints[i] = fwksched.NewEndpoint(
					&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: fmt.Sprintf("pod-%d", i)}},
					&fwkdl.Metrics{ActiveModels: tier.active, WaitingModels: tier.waiting, MaxActiveModels: 4},
					nil,
				)
			}

			scores := scorer.Score(ctx, req, endpoints)
			require.Len(b, scores, n)
			for i, tier := range tiers {
				require.InDelta(b, tier.wantScore, scores[endpoints[i]], 0.0001, "endpoint %d", i)
			}

			b.ReportAllocs()
			for b.Loop() {
				_ = scorer.Score(ctx, req, endpoints)
			}
		})
	}
}
