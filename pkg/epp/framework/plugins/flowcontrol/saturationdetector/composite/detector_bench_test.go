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

package composite

import (
	"fmt"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/utilization"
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
func newBenchEndpoints(n int) []datalayer.Endpoint {
	endpoints := make([]datalayer.Endpoint, n)
	for i := range endpoints {
		state := benchEndpointStates[i%len(benchEndpointStates)]
		m := datalayer.NewMetrics()
		m.WaitingQueueSize = state.waiting
		m.RunningRequestsSize = state.running
		m.KVCacheUsagePercent = state.kvUsage
		m.CacheBlockSize = 16
		m.CacheNumBlocks = 10_000
		m.UpdateTime = time.Now()
		e := datalayer.NewEndpoint(&datalayer.EndpointMetadata{
			ID: types.NamespacedName{Namespace: "default", Name: fmt.Sprintf("pod-%d", i)},
		}, m)
		e.GetAttributes().Put(attrconcurrency.InFlightLoadDataKey, &datalayer.DynamicAttribute{
			Get: func() datalayer.Cloneable { return state.load.Clone() },
		})
		endpoints[i] = e
	}
	return endpoints
}

// BenchmarkDetector_Saturation combines a concurrency-detector and a utilization-detector, the
// children in the README example. The time includes both children.
func BenchmarkDetector_Saturation(b *testing.B) {
	ctx := log.IntoContext(b.Context(), logr.Discard())
	handle := fwkplugin.NewEppHandle(ctx, nil)
	c, err := concurrency.ConcurrencyDetectorFactory("pool-concurrency", fwkplugin.StrictDecoder([]byte(
		`{"maxConcurrency":32}`)), handle)
	require.NoError(b, err)
	handle.AddPlugin("pool-concurrency", c)
	// The staleness threshold outlasts the benchmark, so every endpoint is scored from its metrics.
	u, err := utilization.UtilizationDetectorFactory("pool-queue", fwkplugin.StrictDecoder([]byte(
		`{"queueDepthThreshold":5,"kvCacheUtilThreshold":1.0,"metricsStalenessThreshold":"1h"}`)), handle)
	require.NoError(b, err)
	handle.AddPlugin("pool-queue", u)

	const (
		concurrencySaturation = (12.0 + 10 + 7 + 15) / (4 * 32)
		utilizationSaturation = (0.8 + 0.82 + 0.7 + 1.4) / 4
	)
	cases := []struct {
		name, params, stage string
		want                float64
	}{
		{
			name:   "all_children",
			params: `{"detectors":["pool-concurrency","pool-queue"]}`,
			want:   utilizationSaturation,
		},
		{
			name:   "stage_scoped",
			params: `{"detectors":["pool-concurrency","pool-queue"],"stages":{"pool-queue":["prefill"]}}`,
			stage:  flowcontrol.SaturationStageDecode,
			want:   concurrencySaturation,
		},
	}
	for _, tc := range cases {
		for _, n := range []int{16, 256} {
			b.Run(fmt.Sprintf("%s/endpoints=%d", tc.name, n), func(b *testing.B) {
				p, err := MaxSaturationDetectorFactory("bench", fwkplugin.StrictDecoder([]byte(tc.params)), handle)
				require.NoError(b, err)
				d := p.(flowcontrol.SaturationDetector)
				endpoints := newBenchEndpoints(n)
				ctx := flowcontrol.WithSaturationStage(ctx, tc.stage)

				var got float64
				b.ReportAllocs()
				for b.Loop() {
					got = d.Saturation(ctx, endpoints)
				}
				require.InDelta(b, tc.want, got, 1e-9)
			})
		}
	}
}
