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

package loopbackbench

import (
	"context"
	"fmt"
	"slices"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	"github.com/llm-d/llm-d-router/test/profiling/internal/cputime"
)

type path struct {
	name string
	send func(*harness, context.Context) (sample, error)
}

var paths = []path{
	{name: "direct", send: (*harness).sendDirect},
	{name: "loopback", send: (*harness).sendLoopback},
}

func TestPathsReachOneWorker(t *testing.T) {
	h := startHarness(t, 16)
	var want vllmpb.GenerateRequest
	grpctest.Unmarshal(t, h.tokens, &want)
	for i, p := range paths {
		t.Run(p.name, func(t *testing.T) {
			got, err := p.send(h, t.Context())
			require.NoError(t, err)
			assert.Len(t, got.chunks, responseChunks)
			assert.Positive(t, got.request)
			assert.Positive(t, slices.Min(got.chunks))
			assert.Equal(t, int64(i), h.frontendCalls.Load(), "frontend calls")
			assert.Equal(t, int64(i+1), h.workerCalls.Load(), "worker calls")
			var forwarded vllmpb.GenerateRequest
			grpctest.Unmarshal(t, *h.workerBody.Load(), &forwarded)
			assert.Equal(t, want.GetTokenIds().GetIds(), forwarded.GetTokenIds().GetIds())
		})
	}
}

// BenchmarkLoopbackHop reports the median request and chunk latency of both
// paths, the CPU time per chunk, and what loopback adds to the direct medians.
func BenchmarkLoopbackHop(b *testing.B) {
	cases := []struct{ promptTokens, streams int }{
		{promptTokens: 1_000, streams: 1},
		{promptTokens: 1_000, streams: 64},
		{promptTokens: 32_000, streams: 1},
	}
	if testing.Short() {
		cases = cases[:1]
	}
	for _, tc := range cases {
		h := startHarness(b, tc.promptTokens)
		var direct sample
		for _, p := range paths {
			b.Run(fmt.Sprintf("prompt=%d/streams=%d/path=%s", tc.promptTokens, tc.streams, p.name), func(b *testing.B) {
				send := func(ctx context.Context) (sample, error) { return p.send(h, ctx) }
				// Open the connections before timing.
				_, err := run(b.Context(), 1, tc.streams, send)
				require.NoError(b, err)

				b.ReportAllocs()
				cpuStart, cpuOK := cputime.Process()
				b.ResetTimer()
				samples, err := run(b.Context(), b.N, tc.streams, send)
				b.StopTimer()
				cpuEnd, _ := cputime.Process()
				require.NoError(b, err)

				var requests, chunks []time.Duration
				for _, s := range samples {
					requests = append(requests, s.request)
					chunks = append(chunks, s.chunks...)
				}
				slices.Sort(requests)
				slices.Sort(chunks)
				median := sample{request: requests[len(requests)/2], chunks: chunks[len(chunks)/2 : len(chunks)/2+1]}
				b.ReportMetric(us(median.request), "request-us")
				b.ReportMetric(us(median.chunks[0]), "chunk-us")
				b.ReportMetric(us(chunks[(len(chunks)*99-1)/100]), "chunk-p99-us")
				if cpuOK {
					b.ReportMetric(us(cpuEnd-cpuStart)/float64(len(chunks)), "cpu-us/chunk")
				}
				if p.name == "direct" {
					direct = median
				} else if direct.request > 0 {
					b.ReportMetric(us(median.request-direct.request), "added-request-us")
					b.ReportMetric(us(median.chunks[0]-direct.chunks[0]), "added-chunk-us")
				}
			})
		}
	}
}

func us(d time.Duration) float64 { return float64(d.Nanoseconds()) / 1000 }
