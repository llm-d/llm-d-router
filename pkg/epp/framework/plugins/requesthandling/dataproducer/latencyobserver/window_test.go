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

func TestGeometricEdges(t *testing.T) {
	tests := []struct {
		name    string
		first   int64
		ceiling int64
		want    []int64
	}{
		{"request axis doubles from one", 1, 64, []int64{0, 1, 2, 4, 8, 16, 32, 64}},
		{"token axis doubles from one thousand", 1024, 65536, []int64{0, 1024, 2048, 4096, 8192, 16384, 32768, 65536}},
		{"ceiling equal to the first step", 1, 1, []int64{0, 1}},
		{"ceiling below the first step collapses to the origin", 1024, 512, []int64{0}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, geometricEdges(tt.first, tt.ceiling))
		})
	}
}

func TestLoadWindowIndexOf(t *testing.T) {
	window := newLoadWindow(geometricEdges(1, 16), 0.01)

	tests := []struct {
		name string
		load int64
		want int
	}{
		{"zero load takes the first bucket", 0, 0},
		{"negative load takes the first bucket", -5, 0},
		{"on an edge belongs to the bucket above it", 1, 1},
		{"between edges takes the lower bucket", 3, 2},
		{"on the ceiling belongs to the last bucket", 16, 5},
		{"above the ceiling belongs to the open last bucket", 1000, 5},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, window.indexOf(tt.load))
		})
	}
}

func TestLoadWindowClampsValues(t *testing.T) {
	window := newLoadWindow(geometricEdges(1, 8), 0.01)

	require.NoError(t, window.add(0, 1e-9))       // below the floor
	require.NoError(t, window.add(0, 1e9))        // a stalled stream
	require.NoError(t, window.add(0, 0.5))        // inside the range
	require.NoError(t, window.add(0, math.NaN())) // not a rate at all

	// The clamp is applied on insertion, so the sketch describes the clamped
	// values. Its read-back carries the configured relative error, so compare
	// against the bounds with that tolerance.
	assert.Equal(t, minValueSeconds, clampValue(1e-9))
	assert.Equal(t, maxValueSeconds, clampValue(1e9))
	assert.Equal(t, minValueSeconds, clampValue(math.NaN()))

	bucket := &window.buckets[window.indexOf(0)]
	require.NotNil(t, bucket.sketch)
	low, err := bucket.sketch.GetValueAtQuantile(0)
	require.NoError(t, err)
	high, err := bucket.sketch.GetValueAtQuantile(1)
	require.NoError(t, err)
	assert.InDelta(t, minValueSeconds, low, minValueSeconds*0.05)
	assert.InDelta(t, maxValueSeconds, high, maxValueSeconds*0.05)
}

func TestLoadWindowDecayAndPrune(t *testing.T) {
	t.Run("decay halves mass and preserves the mean", func(t *testing.T) {
		window := newLoadWindow(geometricEdges(1, 8), 0.01)
		for range 100 {
			require.NoError(t, window.add(2, 0.4))
		}

		window.decay(0.5)

		require.Len(t, window.buckets, len(window.edges), "the window keeps one bucket per edge")
		bucket := window.buckets[window.indexOf(2)]
		assert.InDelta(t, 50, bucket.mass, 1e-9)
		assert.InDelta(t, 0.4, percentilesOf(bucket.sketch).P50, 0.01)
	})

	t.Run("a bucket beneath the prune floor is released", func(t *testing.T) {
		window := newLoadWindow(geometricEdges(1, 8), 0.01)
		require.NoError(t, window.add(2, 0.4)) // mass 1

		window.decay(0.25) // mass 0.25 < pruneBelow

		bucket := window.buckets[window.indexOf(2)]
		assert.Zero(t, bucket.mass)
		assert.Nil(t, bucket.sketch)
	})

	t.Run("an out-of-range factor is ignored", func(t *testing.T) {
		window := newLoadWindow(geometricEdges(1, 8), 0.01)
		require.NoError(t, window.add(2, 0.4))
		before := window.buckets[window.indexOf(2)].mass

		window.decay(1)
		window.decay(0)
		window.decay(-1)

		assert.Equal(t, before, window.buckets[window.indexOf(2)].mass)
	})
}

func TestLoadWindowSnapshotThresholds(t *testing.T) {
	// 30 observations at load 4 split across four loads: each bucket holds ~7,
	// which is below a per-bucket threshold of 10 but above the merged threshold.
	window := newLoadWindow(geometricEdges(1, 64), 0.01)
	for i := range 30 {
		require.NoError(t, window.add(int64([]int{0, 1, 2, 4}[i%4]), 0.1+float64(i)*0.01))
	}

	t.Run("buckets below their threshold are withheld while the merged view publishes", func(t *testing.T) {
		snapshot := window.snapshot(attrlatency.LoadAxisRequests, 10, 10, 30)

		assert.Empty(t, snapshot.Buckets, "no bucket holds enough mass on its own")
		assert.Greater(t, snapshot.Overall.Requests, 0.0, "the merged view keeps the endpoint calibrated")
		assert.InDelta(t, 30, snapshot.Overall.Requests, 1e-9)
		assert.Equal(t, 10.0, snapshot.CalibrationThreshold)
		assert.Equal(t, 10.0, snapshot.BucketThreshold)
	})

	t.Run("a lower bucket threshold publishes the curve", func(t *testing.T) {
		snapshot := window.snapshot(attrlatency.LoadAxisRequests, 10, 5, 30)

		require.Len(t, snapshot.Buckets, 4)
		for _, bucket := range snapshot.Buckets {
			assert.GreaterOrEqual(t, bucket.Requests, 5.0)
			assert.LessOrEqual(t, bucket.P10, bucket.P50, "percentiles must be ordered")
			assert.LessOrEqual(t, bucket.P50, bucket.P95, "percentiles must be ordered")
		}
	})
}

func TestLoadWindowFloorSurvivesIdle(t *testing.T) {
	window := newLoadWindow(geometricEdges(1, 64), 0.01)
	for range 20 {
		require.NoError(t, window.add(1, 0.2))
	}

	first := window.snapshot(attrlatency.LoadAxisTokens, 10, 5, 20)
	require.Greater(t, first.Floor, 0.0)

	// Let the window decay far below the publish threshold, as a quiet endpoint would.
	for range 20 {
		window.decay(0.5)
	}
	idle := window.snapshot(attrlatency.LoadAxisTokens, 10, 5, 20)

	assert.Empty(t, idle.Buckets)
	assert.Zero(t, idle.Overall.Requests, "the window has aged out")
	assert.Greater(t, idle.Floor, 0.0, "the floor outlives the lull, so the endpoint stays warm")
}

// TestSnapshotMatchesExactPercentiles is the parity guard for the whole rewrite:
// every published percentile must agree with an exact percentile computed from the
// same observations. A sort-based reference stands in for the histogram a bucket
// summarises, so the sketch's approximation is the only difference measured.
func TestSnapshotMatchesExactPercentiles(t *testing.T) {
	const accuracy = 0.01
	random := rand.New(rand.NewSource(20261220))
	window := newLoadWindow(geometricEdges(1, 64), accuracy)

	// load -> exact values, mirroring what the window records.
	reference := map[int64][]float64{}
	for range 4000 {
		load := int64(random.Intn(20))
		value := 0.05 + random.Float64()*7.95 // TTFT range, inside the clamp
		require.NoError(t, window.add(load, value))
		reference[load] = append(reference[load], value)
	}

	snapshot := window.snapshot(attrlatency.LoadAxisRequests, 1, 1, 4000)
	require.NotEmpty(t, snapshot.Buckets)

	for _, bucket := range snapshot.Buckets {
		exact := exactPercentiles(t, reference, bucket.LoadMin, bucket.LoadMax)
		assertWithin(t, exact[0], bucket.P10, accuracy, "P10 load=[%d,%d)", bucket.LoadMin, bucket.LoadMax)
		assertWithin(t, exact[1], bucket.P50, accuracy, "P50 load=[%d,%d)", bucket.LoadMin, bucket.LoadMax)
		assertWithin(t, exact[2], bucket.P90, accuracy, "P90 load=[%d,%d)", bucket.LoadMin, bucket.LoadMax)
		assertWithin(t, exact[3], bucket.P95, accuracy, "P95 load=[%d,%d)", bucket.LoadMin, bucket.LoadMax)
	}

	all := exactPercentiles(t, reference, 0, 0)
	assertWithin(t, all[1], snapshot.Overall.P50, accuracy, "merged P50")
	assertWithin(t, all[3], snapshot.Overall.P95, accuracy, "merged P95")
}

// exactPercentiles returns P10/P50/P90/P95 of the reference values whose load falls
// in [lo, hi); hi of zero means unbounded.
func exactPercentiles(t *testing.T, reference map[int64][]float64, lo, hi int64) []float64 {
	t.Helper()
	var values []float64
	for load, bucket := range reference {
		if load < lo || (hi != 0 && load >= hi) {
			continue
		}
		values = append(values, bucket...)
	}
	require.NotEmpty(t, values)
	sort.Float64s(values)
	at := func(p float64) float64 { return values[int(p*float64(len(values)-1))] }
	return []float64{at(0.10), at(0.50), at(0.90), at(0.95)}
}

func assertWithin(t *testing.T, want, got, accuracy float64, format string, args ...any) {
	t.Helper()
	if want == 0 {
		return
	}
	error := math.Abs(got-want) / want
	assert.LessOrEqualf(t, error, accuracy, "relative error %v: "+format, append([]any{error}, args...)...)
}
