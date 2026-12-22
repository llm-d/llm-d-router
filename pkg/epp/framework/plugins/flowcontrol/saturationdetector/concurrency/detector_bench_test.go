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

package concurrency

import (
	"fmt"
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
)

// benchIncomingTokens is the uncached cost of the request being scheduled.
const benchIncomingTokens = 50_000

// benchLoads repeat across the pool. With the limits in benchModes, the third endpoint exceeds its
// token limit only once the incoming request is counted, and the fourth exceeds both limits.
var benchLoads = []attrconcurrency.InFlightLoad{
	{Requests: 8, Tokens: 100_000},
	{Requests: 16, Tokens: 200_000},
	{Requests: 24, Tokens: 410_000},
	{Requests: 48, Tokens: 500_000},
}

// benchModes give, per concurrencyMode, the results expected for any multiple of len(benchLoads)
// endpoints.
var benchModes = []struct {
	mode           concurrencyMode
	wantSaturation float64
	wantKept       float64 // Fraction of the endpoints Filter keeps.
}{
	{mode: modeRequests, wantSaturation: 0.75, wantKept: 0.75},
	{mode: modeTokens, wantSaturation: 0.6875, wantKept: 0.5},
	{mode: modeHybrid, wantSaturation: 0.8125, wantKept: 0.5},
}

func newBenchDetector(b *testing.B, mode concurrencyMode) *detector {
	b.Helper()
	params := fmt.Sprintf(
		`{"concurrencyMode":%q,"maxConcurrency":32,"maxTokenConcurrency":400000,"headroom":0.1}`, mode)
	handle := fwkplugin.NewEppHandle(log.IntoContext(b.Context(), logr.Discard()), nil)
	p, err := ConcurrencyDetectorFactory("bench", fwkplugin.StrictDecoder([]byte(params)), handle)
	require.NoError(b, err)
	return p.(*detector)
}

// newBenchEndpoints returns n endpoints whose load is a DynamicAttribute, the form the
// inflight-load-producer publishes.
func newBenchEndpoints(n int) []datalayer.Endpoint {
	endpoints := make([]datalayer.Endpoint, n)
	for i := range endpoints {
		load := benchLoads[i%len(benchLoads)]
		e := datalayer.NewEndpoint(&datalayer.EndpointMetadata{
			ID: types.NamespacedName{Namespace: "default", Name: fmt.Sprintf("pod-%d", i)},
		}, nil)
		e.GetAttributes().Put(attrconcurrency.InFlightLoadDataKey, &datalayer.DynamicAttribute{
			Get: load.Clone,
		})
		endpoints[i] = e
	}
	return endpoints
}

func BenchmarkDetector_Saturation(b *testing.B) {
	for _, m := range benchModes {
		for _, n := range []int{16, 256} {
			b.Run(fmt.Sprintf("mode=%s/endpoints=%d", m.mode, n), func(b *testing.B) {
				d := newBenchDetector(b, m.mode)
				endpoints := newBenchEndpoints(n)
				ctx := b.Context()

				var got float64
				b.ReportAllocs()
				for b.Loop() {
					got = d.Saturation(ctx, endpoints)
				}
				require.InDelta(b, m.wantSaturation, got, 1e-9)
			})
		}
	}
}

func BenchmarkDetector_Filter(b *testing.B) {
	for _, m := range benchModes {
		for _, n := range []int{16, 256} {
			b.Run(fmt.Sprintf("mode=%s/endpoints=%d", m.mode, n), func(b *testing.B) {
				d := newBenchDetector(b, m.mode)
				endpoints := make([]fwksched.Endpoint, n)
				for i, e := range newBenchEndpoints(n) {
					endpoints[i] = fwksched.NewEndpointFromSnapshot(e.GetMetadata(), e.GetMetrics(), e.GetAttributes())
					endpoints[i].Put(attrconcurrency.UncachedRequestTokensDataKey,
						&attrconcurrency.UncachedRequestTokens{Tokens: benchIncomingTokens})
				}
				ctx := b.Context()
				req := &fwksched.InferenceRequest{RequestID: "bench"}

				var kept []fwksched.Endpoint
				b.ReportAllocs()
				for b.Loop() {
					kept = d.Filter(ctx, req, endpoints)
				}
				require.Len(b, kept, int(m.wantKept*float64(n)))
			})
		}
	}
}
