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

package utilization

import (
	"fmt"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
)

// benchEndpointStates repeat across the pool. Their scores are set, in order, by the queue depth
// with scrape-lag credit, the measured KV cache usage, the projected KV cache usage, and a queue
// depth that passes its limit only because of the credit.
var benchEndpointStates = []struct {
	waiting, running int
	kvUsage          float64
	load             attrconcurrency.InFlightLoad
}{
	{waiting: 2, running: 8, kvUsage: 0.40, load: attrconcurrency.InFlightLoad{Requests: 12, KVGrowthTokens: 16_000}},
	{waiting: 0, running: 10, kvUsage: 0.72, load: attrconcurrency.InFlightLoad{Requests: 10, KVGrowthTokens: 16_000}},
	{waiting: 1, running: 6, kvUsage: 0.30, load: attrconcurrency.InFlightLoad{Requests: 7, KVGrowthTokens: 64_000}},
	{waiting: 4, running: 8, kvUsage: 0.50, load: attrconcurrency.InFlightLoad{Requests: 15}},
}

// newBenchEndpoints returns n endpoints with a KV cache of 160,000 tokens. Their load is a
// DynamicAttribute, the form the inflight-load-producer publishes.
func newBenchEndpoints(n int) []fwkdl.Endpoint {
	endpoints := make([]fwkdl.Endpoint, n)
	for i := range endpoints {
		state := benchEndpointStates[i%len(benchEndpointStates)]
		m := fwkdl.NewMetrics()
		m.WaitingQueueSize = state.waiting
		m.RunningRequestsSize = state.running
		m.KVCacheUsagePercent = state.kvUsage
		m.CacheBlockSize = 16
		m.CacheNumBlocks = 10_000
		m.UpdateTime = time.Now()
		e := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID: types.NamespacedName{Namespace: "default", Name: fmt.Sprintf("pod-%d", i)},
		}, m)
		e.GetAttributes().Put(attrconcurrency.InFlightLoadDataKey, &fwkdl.DynamicAttribute{
			Get: func() fwkdl.Cloneable { return state.load.Clone() },
		})
		endpoints[i] = e
	}
	return endpoints
}

// newBenchDetector sets a staleness threshold that outlasts the benchmark, so every endpoint is
// scored from its metrics.
func newBenchDetector(b *testing.B) *Detector {
	b.Helper()
	handle := fwkplugin.NewEppHandle(log.IntoContext(b.Context(), logr.Discard()), nil)
	p, err := UtilizationDetectorFactory("bench", fwkplugin.StrictDecoder([]byte(
		`{"queueDepthThreshold":5,"kvCacheUtilThreshold":0.8,"headroom":0.2,"metricsStalenessThreshold":"1h"}`)), handle)
	require.NoError(b, err)
	return p.(*Detector)
}

func BenchmarkDetector_Saturation(b *testing.B) {
	for _, n := range []int{16, 256} {
		b.Run(fmt.Sprintf("endpoints=%d", n), func(b *testing.B) {
			d := newBenchDetector(b)
			endpoints := newBenchEndpoints(n)
			ctx := b.Context()

			var got float64
			b.ReportAllocs()
			for b.Loop() {
				got = d.Saturation(ctx, endpoints)
			}
			require.InDelta(b, (0.8+0.9+0.7+1.4)/4, got, 1e-9)
		})
	}
}

func BenchmarkDetector_Filter(b *testing.B) {
	for _, n := range []int{16, 256} {
		b.Run(fmt.Sprintf("endpoints=%d", n), func(b *testing.B) {
			d := newBenchDetector(b)
			endpoints := make([]fwksched.Endpoint, n)
			for i, e := range newBenchEndpoints(n) {
				endpoints[i] = fwksched.NewEndpointFromSnapshot(e.GetMetadata(), e.GetMetrics(), e.GetAttributes())
			}
			ctx := b.Context()
			req := &fwksched.InferenceRequest{RequestID: "bench"}

			var kept []fwksched.Endpoint
			b.ReportAllocs()
			for b.Loop() {
				kept = d.Filter(ctx, req, endpoints)
			}
			require.Len(b, kept, n*3/4)
		})
	}
}
