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

package celfilter

import (
	"context"
	"fmt"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// benchmarkEndpointCount is the number of candidate endpoints the benchmark filters.
const benchmarkEndpointCount = 100

// passThroughFilter keeps every candidate, the cost of a filter that filters nothing.
type passThroughFilter struct{}

// Filter returns the candidates unchanged.
func (passThroughFilter) Filter(_ context.Context, _ *fwksched.InferenceRequest,
	endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	return endpoints
}

// benchmarkCandidates returns the candidate endpoints the benchmark filters.
func benchmarkCandidates() []fwksched.Endpoint {
	endpoints := make([]fwksched.Endpoint, 0, benchmarkEndpointCount)
	for i := range benchmarkEndpointCount {
		endpoints = append(endpoints, newTestEndpoint(
			fmt.Sprintf("endpoint-%d", i),
			map[string]string{"track": "canary"},
			&fwkdl.Metrics{KVCacheUsagePercent: 0.5, RunningRequestsSize: 3, UpdateTime: time.Now()},
		))
	}
	return endpoints
}

// BenchmarkFilter measures the filter over a hundred candidate endpoints: the guard that keeps
// every candidate, the per-endpoint predicate, and a filter that keeps every candidate without
// evaluating anything.
func BenchmarkFilter(b *testing.B) {
	endpoints := benchmarkCandidates()
	request := newTestRequest(map[string]string{"x-team": "a"})
	ctx := log.IntoContext(b.Context(), logr.Discard())

	for _, tc := range []struct {
		name   string
		params parameters
	}{
		{
			name:   "guard_false",
			params: parameters{When: "request.priority > 100", Select: "endpoint.kvCacheUsage <= 0.7"},
		},
		{
			name:   "guard_true",
			params: parameters{When: "request.priority > 0", Select: "endpoint.kvCacheUsage <= 0.7"},
		},
		{
			// The expression scans the headers, so its cost can exceed the ceiling and
			// the program carries the runtime cost limit.
			name: "tracked_expression",
			params: parameters{
				When:   "request.priority > 0",
				Select: "request.headers.all(a, request.headers.all(b, a == b || request.headers[a] != request.headers[b]))",
			},
		},
	} {
		b.Run(tc.name, func(b *testing.B) {
			p, err := NewPlugin("cel", tc.params)
			if err != nil {
				b.Fatalf("build the filter: %v", err)
			}
			b.ReportAllocs()
			for b.Loop() {
				p.Filter(ctx, request, endpoints)
			}
		})
	}

	b.Run("pass_through", func(b *testing.B) {
		var filter passThroughFilter
		b.ReportAllocs()
		for b.Loop() {
			filter.Filter(ctx, request, endpoints)
		}
	})
}
