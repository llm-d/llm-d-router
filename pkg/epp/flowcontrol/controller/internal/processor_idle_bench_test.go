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

package internal

import (
	"context"
	"fmt"
	"testing"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
)

func benchEndpoints(n int) []fwkdl.Endpoint {
	eps := make([]fwkdl.Endpoint, n)
	for i := range eps {
		eps[i] = fwkdl.NewEndpoint(nil, nil)
	}
	return eps
}

func BenchmarkDispatchCycleIdle(b *testing.B) {
	for _, n := range []int{0, 10, 100, 1000} {
		b.Run(fmt.Sprintf("endpoints=%d", n), func(b *testing.B) {
			h := newTestHarness(b, testCleanupTick)
			h.endpointCandidates.Candidates = benchEndpoints(n)
			h.addQueue(flowcontrol.FlowKey{ID: "flow-a", Priority: 10})
			h.addQueue(flowcontrol.FlowKey{ID: "flow-b", Priority: 5})
			ctx := context.Background()

			// Confirm the cycle is in the empty-queue regime before measuring.
			if h.processor.dispatchCycle(ctx) {
				b.Fatal("expected no dispatch from empty queues")
			}

			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				h.processor.dispatchCycle(ctx)
			}
		})
	}
}
