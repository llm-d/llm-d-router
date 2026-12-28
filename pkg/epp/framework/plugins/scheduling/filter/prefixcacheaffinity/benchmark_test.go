/*
Copyright 2026 The Kubernetes Authors.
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

package prefixcacheaffinity

import (
	"fmt"
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"

	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
)

// BenchmarkFilter filters 100 endpoints with the default configuration.
func BenchmarkFilter(b *testing.B) {
	const numEndpoints = 100
	ctx := log.IntoContext(b.Context(), logr.Discard())
	idle := attrconcurrency.InFlightLoad{Requests: 4, Tokens: 4_000, CompletionsPerSecond: 2}
	// 200,000 tokens take 12.6 s at the default peakPrefillThroughput, more than
	// maxTTFTPenaltyMs.
	busy := attrconcurrency.InFlightLoad{Requests: 40, Tokens: 200_000, CompletionsPerSecond: 2}
	for _, tc := range []struct {
		name   string
		sticky int
		load   attrconcurrency.InFlightLoad // of the sticky endpoints
		want   int
	}{
		{name: "no_match", want: numEndpoints},
		{name: "sticky", sticky: 5, load: idle, want: 5},
		{name: "load_override", sticky: 5, load: busy, want: numEndpoints},
	} {
		b.Run(tc.name, func(b *testing.B) {
			p := newTestPlugin(DefaultConfig)
			endpoints := make([]fwksched.Endpoint, numEndpoints)
			for i := range endpoints {
				match, load := 10, idle
				if i < tc.sticky {
					match, load = 90, tc.load
				}
				endpoints[i] = makeQueuedEndpoint(fmt.Sprintf("pod-%d", i), match, load, 0, 0.5)
			}
			request := &fwksched.InferenceRequest{}
			require.Len(b, p.Filter(ctx, request, endpoints), tc.want)
			b.ReportAllocs()
			for b.Loop() {
				p.Filter(ctx, request, endpoints)
			}
		})
	}
}
