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

package latencyobservation

import (
	"math"
	"math/rand"
	"sort"
	"testing"

	"github.com/stretchr/testify/assert"

	attrlatency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/latency"
)

// This file compares the scorer's prediction with an anchor-style predictor: a
// floor plus a P25 and a P50 latency, each carrying the mean load of the band
// around it. Both are evaluated over the newest 100 observations and each
// prediction is measured against the median latency observed at that load.

type paritySample struct {
	value float64
	load  int64
}

// parityTraffic builds a stream whose latency rises with load, with noise and a few
// stalls. convex bends it upwards the way a saturating endpoint does.
func parityTraffic(random *rand.Rand, n int, convex bool) []paritySample {
	out := make([]paritySample, n)
	for i := range out {
		load := int64(random.Intn(4))
		if random.Float64() < 0.3 {
			load = int64(4 + random.Intn(17))
		}
		base := 0.08 + 0.035*float64(load)
		if convex {
			base = 0.08 + 0.0012*float64(load*load)
		}
		value := base * (0.85 + 0.3*random.Float64())
		if random.Float64() < 0.01 {
			value += 2 * random.Float64()
		}
		out[i] = paritySample{value: value, load: load}
	}
	return out
}

// parityAnchors is the anchor-style predictor: floor, then P25 and P50 latency
// each with the mean load of the band around it.
type parityAnchors struct {
	floor, lowValue, typicalValue float64
	lowLoad, typicalLoad          float64
}

func parityReferenceAnchors(observations []paritySample) parityAnchors {
	sorted := append([]paritySample(nil), observations...)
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

	return parityAnchors{
		floor:        at(0.10),
		lowValue:     at(0.25),
		lowLoad:      bandLoad(0.25),
		typicalValue: at(0.50),
		typicalLoad:  bandLoad(0.50),
	}
}

// parityPredictAnchors is the anchor-style predictor: floor at zero load, a
// segment to the low anchor, then one to the typical anchor, extended past it.
func parityPredictAnchors(a parityAnchors, cur float64) float64 {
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

// paritySnapshot builds the bucket snapshot the observer would publish for these
// observations: P50 per load bucket, plus a merged view, both from exact values so
// the sketch's approximation does not enter the prediction comparison.
func paritySnapshot(observations []paritySample) *attrlatency.LoadBuckets {
	edges := []int64{0, 1, 2, 4, 8, 16, 32, 64}
	byBucket := make([][]paritySample, len(edges))
	for _, observation := range observations {
		index := 0
		if observation.load > 0 {
			index = sort.Search(len(edges), func(i int) bool { return edges[i] > observation.load }) - 1
		}
		byBucket[index] = append(byBucket[index], observation)
	}
	all := make([]float64, 0, len(observations))
	snapshot := &attrlatency.LoadBuckets{Axis: attrlatency.LoadAxisRequests, TotalRequests: int64(len(observations))}
	for i, samples := range byBucket {
		if len(samples) == 0 {
			continue
		}
		values := make([]float64, 0, len(samples))
		var loadSum float64
		for _, sample := range samples {
			values = append(values, sample.value)
			loadSum += float64(sample.load)
		}
		sort.Float64s(values)
		all = append(all, values...)
		summary := attrlatency.BucketPercentiles{
			LoadMin:  edges[i],
			MeanLoad: loadSum / float64(len(samples)),
			Percentiles: attrlatency.Percentiles{
				Requests: float64(len(values)),
				P10:      values[int(0.10*float64(len(values)-1))],
				P50:      values[int(0.50*float64(len(values)-1))],
				P95:      values[int(0.95*float64(len(values)-1))],
			},
		}
		if i+1 < len(edges) {
			summary.LoadMax = edges[i+1]
		}
		snapshot.Buckets = append(snapshot.Buckets, summary)
	}
	sort.Float64s(all)
	snapshot.Floor = all[int(0.10*float64(len(all)-1))]
	snapshot.Overall = attrlatency.Percentiles{
		Requests: float64(len(all)),
		P10:      snapshot.Floor,
		P50:      all[int(0.50*float64(len(all)-1))],
		P95:      all[int(0.95*float64(len(all)-1))],
	}
	return snapshot
}

// medianByLoad returns the median observed latency at each load.
func parityMedianByLoad(observations []paritySample) map[int64]float64 {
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

func TestCurveParityWithAnchors(t *testing.T) {
	tests := []struct {
		name   string
		convex bool
		// maxAnchorDelta bounds the mean relative difference from the anchor
		// predictor on linear latency, where the two describe the same curve.
		maxAnchorDelta float64
	}{
		{"linear_latency", false, 0.10},
		{"convex_latency", true, 0},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			scorer := NewScorer(DefaultConfig)
			random := rand.New(rand.NewSource(7))
			all := parityTraffic(random, 3000, tt.convex)
			// The observer kept the newest 100 observations, so both schemes see
			// that window and nothing else.
			window := all[len(all)-100:]
			snapshot := paritySnapshot(window)
			old := parityReferenceAnchors(window)
			truth := parityMedianByLoad(window)

			var deltaTotal, oldError, newError float64
			var compared int
			for load, want := range truth {
				if want <= 0 || load < 1 {
					continue
				}
				cur := float64(load)
				gotOld := parityPredictAnchors(old, cur)
				gotNew := scorer.predict(snapshot, snapshot.Floor, cur)
				deltaTotal += math.Abs(gotNew-gotOld) / gotOld
				oldError += math.Abs(gotOld-want) / want
				newError += math.Abs(gotNew-want) / want
				compared++
			}
			delta := deltaTotal / float64(compared)
			oldError /= float64(compared)
			newError /= float64(compared)
			t.Logf("mean delta vs anchors=%.1f%% | error vs ground truth: anchors=%.1f%% buckets=%.1f%% over %d loads",
				delta*100, oldError*100, newError*100, compared)

			if !tt.convex {
				assert.Less(t, delta, tt.maxAnchorDelta, "mean prediction difference from the anchors on linear latency")
				assert.Less(t, newError, 0.15, "bucket error against ground truth on linear latency")
				assert.Less(t, oldError, 0.15, "anchor error against ground truth on linear latency")
				return
			}
			assert.Less(t, newError, 0.15, "bucket error against ground truth on convex latency")
			assert.Less(t, newError, oldError, "buckets must beat the anchors where latency is convex")
		})
	}
}
