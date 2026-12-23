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

package latencyobserver

import (
	"math"
	"math/rand"
	"sort"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	attrlatency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/latency"
)

// This file is the dry run for the window rewrite: it replays one observation
// stream through both representations of the curve - the anchor scheme this PR
// replaced, reconstructed as a reference, and the buckets it replaced it with - and
// measures how far the predictions diverge. It answers the question the live run
// would otherwise have to: did routing change?

// sample is one (latency, load) observation as the observer records it.
type sample struct {
	value float64
	load  int64
}

// realisticTraffic builds a stream where latency rises with load, with noise and a
// few stalls, over a plausible load spread. convex makes latency bend upwards the
// way a saturating endpoint does; straight keeps it linear, which is the case the
// old chord extrapolates correctly.
func realisticTraffic(random *rand.Rand, n int, convex bool) []sample {
	out := make([]sample, n)
	for i := range out {
		// Loads cluster low with a long tail, as a real pool's do.
		load := int64(random.Intn(4))
		if random.Float64() < 0.3 {
			load = int64(4 + random.Intn(17))
		}
		base := 0.08 + 0.035*float64(load)
		if convex {
			base = 0.08 + 0.0012*float64(load*load) // bends upward near saturation
		}
		value := base * (0.85 + 0.3*random.Float64())
		if random.Float64() < 0.01 {
			value += 2 * random.Float64() // a stalled stream
		}
		out[i] = sample{value: value, load: load}
	}
	return out
}

// anchors is the scheme this PR replaced: floor, then two points taken at the P25
// and P50 of the latency distribution, each carrying the mean load of its band.
type anchors struct {
	floor, lowValue, typicalValue float64
	lowLoad, typicalLoad          float64
}

func referenceAnchors(observations []sample) anchors {
	sorted := append([]sample(nil), observations...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].value < sorted[j].value })

	at := func(p float64) float64 { return sorted[int(p*float64(len(sorted)-1))].value }
	bandLoad := func(p float64) float64 {
		lo := max(int((p-0.10)*float64(len(sorted)-1)), 0)
		hi := min(int((p+0.10)*float64(len(sorted)-1)), len(sorted)-1)
		var sum float64
		for i := lo; i <= hi; i++ {
			sum += float64(sorted[i].load)
		}
		return sum / float64(hi-lo+1)
	}

	return anchors{
		floor:        at(0.10),
		lowValue:     at(0.25),
		lowLoad:      bandLoad(0.25),
		typicalValue: at(0.50),
		typicalLoad:  bandLoad(0.50),
	}
}

// predictAnchors reproduces the deleted predictor: floor at zero load, a segment to
// the low anchor, then one to the typical anchor, extended past it.
func predictAnchors(a anchors, cur float64) float64 {
	useLow := a.typicalLoad-a.lowLoad >= 2.0 && a.typicalValue > a.lowValue && a.lowValue > a.floor && a.lowLoad > 0
	var pred float64
	switch {
	case useLow && cur < a.lowLoad:
		pred = a.floor + cur*(a.lowValue-a.floor)/a.lowLoad
	case useLow:
		pred = a.lowValue + (cur-a.lowLoad)*(a.typicalValue-a.lowValue)/(a.typicalLoad-a.lowLoad)
	default:
		pred = a.floor + cur*(a.typicalValue-a.floor)/a.typicalLoad
	}
	return max(pred, a.floor)
}

// predictBuckets mirrors the scorer's interpolation over the published buckets.
func predictBuckets(snapshot *attrlatency.LoadBuckets, floor, cur float64) float64 {
	if len(snapshot.Buckets) == 0 {
		return max(snapshot.Overall.P50, floor)
	}
	first := snapshot.Buckets[0]
	if cur <= first.MeanLoad {
		if first.MeanLoad <= 0 {
			return max(first.P50, floor)
		}
		return max(floor+cur*(first.P50-floor)/first.MeanLoad, floor)
	}
	if len(snapshot.Buckets) == 1 {
		return max(first.P50, floor)
	}
	for i := 0; i+1 < len(snapshot.Buckets); i++ {
		low, high := snapshot.Buckets[i], snapshot.Buckets[i+1]
		if cur <= high.MeanLoad {
			span := high.MeanLoad - low.MeanLoad
			if span <= 0 {
				return max(high.P50, floor)
			}
			return max(low.P50+(cur-low.MeanLoad)*(high.P50-low.P50)/span, floor)
		}
	}
	last := len(snapshot.Buckets) - 1
	low, high := snapshot.Buckets[last-1], snapshot.Buckets[last]
	span := high.MeanLoad - low.MeanLoad
	if span <= 0 {
		return max(high.P50, floor)
	}
	return max(low.P50+(cur-low.MeanLoad)*(high.P50-low.P50)/span, floor)
}

// TestCurveParityWithAnchors is the dry run: over one observation stream, compare
// the predictions the old anchors produced with the ones the buckets produce.
func TestCurveParityWithAnchors(t *testing.T) {
	tests := []struct {
		name   string
		convex bool
	}{
		{"linear latency, where a chord extrapolates correctly", false},
		{"convex latency, as a saturating endpoint behaves", true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			random := rand.New(rand.NewSource(7))
			observations := realisticTraffic(random, 3000, tt.convex)

			// The buckets the observer would publish for this stream.
			window := newLoadWindow(geometricEdges(1, 64), 0.01)
			for _, observation := range observations {
				require.NoError(t, window.add(observation.load, observation.value))
			}
			snapshot := window.snapshot(attrlatency.LoadAxisRequests, 10, 5, int64(len(observations)))
			require.NotEmpty(t, snapshot.Buckets)

			old := referenceAnchors(observations)
			t.Logf("anchors: floor=%.3f low=(%.2f,%.3f) typical=(%.2f,%.3f)",
				old.floor, old.lowLoad, old.lowValue, old.typicalLoad, old.typicalValue)
			for _, bucket := range snapshot.Buckets {
				t.Logf("bucket load=[%d,%d) mean=%.2f n=%.0f p50=%.3f",
					bucket.LoadMin, bucket.LoadMax, bucket.MeanLoad, bucket.Requests, bucket.P50)
			}

			// Ground truth: the median latency actually observed at each load, which
			// neither scheme sees directly. A prediction is only as good as its error
			// against this.
			truth := medianByLoad(observations)

			var oldError, newError float64
			var compared int
			for load, want := range truth {
				if want <= 0 {
					continue
				}
				cur := float64(load)
				gotOld := predictAnchors(old, cur)
				gotNew := predictBuckets(snapshot, snapshot.Floor, cur)
				oldError += math.Abs(gotOld-want) / want
				newError += math.Abs(gotNew-want) / want
				compared++
			}
			oldError /= float64(compared)
			newError /= float64(compared)
			t.Logf("mean error against ground truth: anchors=%.1f%% buckets=%.1f%% over %d loads",
				oldError*100, newError*100, compared)

			if !tt.convex {
				// Straight latency: both schemes describe the same curve, so routing
				// does not shift for a workload whose latency is linear in load.
				assert.Less(t, newError, 0.10, "new curve error on linear latency")
				assert.Less(t, math.Abs(newError-oldError), 0.05, "both schemes agree on linear latency")
				return
			}
			// Convex latency: the anchors collapse into the low-load mass and their
			// slope stops describing the endpoint, so the buckets must be the more
			// accurate of the two - that is the improvement this PR buys.
			assert.Less(t, newError, oldError, "buckets must beat the anchors where latency is convex")
		})
	}
}

// medianByLoad returns the median observed latency at each load.
func medianByLoad(observations []sample) map[int64]float64 {
	byLoad := map[int64][]float64{}
	for _, observation := range observations {
		byLoad[observation.load] = append(byLoad[observation.load], observation.value)
	}
	out := make(map[int64]float64, len(byLoad))
	for load, values := range byLoad {
		sort.Float64s(values)
		out[load] = values[len(values)/2]
	}
	return out
}
