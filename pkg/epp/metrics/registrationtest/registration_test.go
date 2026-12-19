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

// Package registrationtest holds metric checks that need a process of their
// own. Registration runs once per process through a sync.Once and lands in the
// controller-runtime registry, and the metrics package's own TestMain registers
// the defaults for its whole binary, so a custom-bucket registration can only
// be observed from a separate test binary.
package registrationtest

import (
	"context"
	"testing"
	"time"

	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/require"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	kvcachemetrics "github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
)

// TestRegisterWithOptionsReachesTheScrape fixes the composed path through the
// real entry point: RegisterWithOptions rebuilds histograms from both the
// dedicated TPOT/ITL fields and the generic HistogramBuckets map (including
// generated scheduler, opt-in gRPC stream, and KV-cache histograms), the
// recording helpers observe into the registered collectors, and a gather from
// the controller-runtime registry returns the configured edges.
func TestRegisterWithOptionsReachesTheScrape(t *testing.T) {
	tpotEdges := []float64{0.01, 0.02}
	itlEdges := []float64{0.005, 0.01}
	durationEdges := []float64{0.05, 0.25, 1.0}
	schedEdges := []float64{0.0005, 0.002}
	streamEdges := []float64{0.2, 2.0}
	kvLookupEdges := []float64{0.0002, 0.001, 0.005}

	metrics.RegisterWithOptions(metrics.RegisterOptions{
		RequestTPOTBuckets: tpotEdges,
		RequestITLBuckets:  itlEdges,
		HistogramBuckets: map[string][]float64{
			"llm_d_epp_request_duration_seconds":              durationEdges,
			"llm_d_epp_scheduler_e2e_duration_seconds":        schedEdges,
			"llm_d_epp_extproc_stream_duration_seconds":       streamEdges,
			"llm_d_epp_kv_cache_index_lookup_latency_seconds": kvLookupEdges,
		},
	})
	metrics.RegisterGRPCStreamMetrics()
	kvcachemetrics.Register()

	ctx := context.Background()
	received := time.Now()
	// (40ms - 10ms) / (3 - 1) = 15ms, which lands in (0.01, 0.02].
	require.True(t, metrics.RecordRequestTPOT(ctx, "m", "tm", reqcommon.APITypeMessages.Surface(), "f", "p", true,
		received, received.Add(10*time.Millisecond), received.Add(40*time.Millisecond), 3))
	require.True(t, metrics.RecordInterTokenLatency(ctx, "m", "tm", reqcommon.APITypeMessages.Surface(), "f", "p", 0.0075))
	itlObs := metrics.InterTokenLatencyObserver("m", "tm", reqcommon.APITypeMessages.Surface(), "f", "p")
	require.True(t, metrics.ObserveInterTokenLatency(ctx, itlObs, 0.0025))
	metrics.RecordRequestLatencies(ctx, "m", "tm", reqcommon.APITypeMessages.Surface(), "f", "p", received, received.Add(100*time.Millisecond))
	metrics.RecordSchedulerE2ELatency(ctx, time.Millisecond)
	metrics.ExtProcStreamFinished("OK", 0.5)
	kvcachemetrics.LookupLatency.Observe(0.0005)

	tpot := gatherHistogram(t, "llm_d_epp_request_streaming_tpot_seconds")
	require.Equal(t, tpotEdges, upperBounds(tpot))
	require.Equal(t, []uint64{0, 1}, cumulativeCounts(tpot))

	itl := gatherHistogram(t, "llm_d_epp_request_streaming_itl_seconds")
	require.Equal(t, itlEdges, upperBounds(itl))
	require.Equal(t, []uint64{1, 2}, cumulativeCounts(itl))

	duration := gatherHistogram(t, "llm_d_epp_request_duration_seconds")
	require.Equal(t, durationEdges, upperBounds(duration))
	require.Equal(t, []uint64{0, 1, 1}, cumulativeCounts(duration))

	sched := gatherHistogram(t, "llm_d_epp_scheduler_e2e_duration_seconds")
	require.Equal(t, schedEdges, upperBounds(sched))
	require.Equal(t, []uint64{0, 1}, cumulativeCounts(sched))

	stream := gatherHistogram(t, "llm_d_epp_extproc_stream_duration_seconds")
	require.Equal(t, streamEdges, upperBounds(stream))
	require.Equal(t, []uint64{0, 1}, cumulativeCounts(stream))

	kvLookup := gatherHistogram(t, "llm_d_epp_kv_cache_index_lookup_latency_seconds")
	require.Equal(t, kvLookupEdges, upperBounds(kvLookup))
	require.Equal(t, []uint64{0, 1, 1}, cumulativeCounts(kvLookup))
}

func gatherHistogram(t *testing.T, name string) *dto.Histogram {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	for _, family := range families {
		if family.GetName() != name {
			continue
		}
		require.Len(t, family.GetMetric(), 1)
		histogram := family.GetMetric()[0].GetHistogram()
		require.NotNil(t, histogram)
		return histogram
	}
	t.Fatalf("metric family %q not gathered", name)
	return nil
}

func upperBounds(histogram *dto.Histogram) []float64 {
	bounds := make([]float64, 0, len(histogram.GetBucket()))
	for _, bucket := range histogram.GetBucket() {
		bounds = append(bounds, bucket.GetUpperBound())
	}
	return bounds
}

func cumulativeCounts(histogram *dto.Histogram) []uint64 {
	counts := make([]uint64, 0, len(histogram.GetBucket()))
	for _, bucket := range histogram.GetBucket() {
		counts = append(counts, bucket.GetCumulativeCount())
	}
	return counts
}
