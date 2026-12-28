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
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	attrlatency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/latency"
)

// parityAccuracy is the configured sketch accuracy the parity test asserts against.
const parityAccuracy = 0.01

func TestGeometricEdges(t *testing.T) {
	tests := []struct {
		name    string
		first   int64
		ceiling int64
		want    []int64
	}{
		{"request_axis_doubles_from_one", 1, 64, []int64{0, 1, 2, 4, 8, 16, 32, 64}},
		{"token_axis_doubles_from_one_thousand", 1024, 65536, []int64{0, 1024, 2048, 4096, 8192, 16384, 32768, 65536}},
		{"ceiling_equal_to_the_first_step", 1, 1, []int64{0, 1}},
		{"ceiling_below_the_first_step_collapses_to_the_origin", 1024, 512, []int64{0}},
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
		{"zero_load_takes_the_first_bucket", 0, 0},
		{"negative_load_takes_the_first_bucket", -5, 0},
		{"on_an_edge_belongs_to_the_bucket_above_it", 1, 1},
		{"between_edges_takes_the_lower_bucket", 3, 2},
		{"on_the_ceiling_belongs_to_the_last_bucket", 16, 5},
		{"above_the_ceiling_belongs_to_the_open_last_bucket", 1000, 5},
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
	t.Run("decay_halves_mass_and_preserves_the_mean", func(t *testing.T) {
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

	t.Run("a_bucket_beneath_the_prune_floor_is_released", func(t *testing.T) {
		window := newLoadWindow(geometricEdges(1, 8), 0.01)
		require.NoError(t, window.add(2, 0.4)) // mass 1

		window.decay(0.25) // mass 0.25 < pruneBelow

		bucket := window.buckets[window.indexOf(2)]
		assert.Zero(t, bucket.mass)
		assert.Nil(t, bucket.sketch)
	})

	t.Run("an_out_of_range_factor_is_ignored", func(t *testing.T) {
		window := newLoadWindow(geometricEdges(1, 8), 0.01)
		require.NoError(t, window.add(2, 0.4))
		before := window.buckets[window.indexOf(2)].mass

		window.decay(1)
		window.decay(-1)

		assert.Equal(t, before, window.buckets[window.indexOf(2)].mass)
	})

	t.Run("a_zero_factor_releases_every_bucket", func(t *testing.T) {
		window := newLoadWindow(geometricEdges(1, 8), 0.01)
		require.NoError(t, window.add(2, 0.4))

		window.decay(0)

		assert.Zero(t, window.mass())
		assert.Nil(t, window.buckets[window.indexOf(2)].sketch)
	})
}

func TestLoadWindowSnapshotThresholds(t *testing.T) {
	// 30 observations at load 4 split across four loads: each bucket holds ~7,
	// which is below a per-bucket threshold of 10 but above the merged threshold.
	window := newLoadWindow(geometricEdges(1, 64), 0.01)
	for i := range 30 {
		require.NoError(t, window.add(int64([]int{0, 1, 2, 4}[i%4]), 0.1+float64(i)*0.01))
	}

	t.Run("buckets_below_their_threshold_are_withheld_while_the_merged_view_publishes", func(t *testing.T) {
		snapshot := window.snapshot(attrlatency.LoadAxisRequests, 10, 10, 30, time.Now())

		assert.Empty(t, snapshot.Buckets, "no bucket holds enough mass on its own")
		assert.Greater(t, snapshot.Overall.Requests, 0.0, "the merged view keeps the endpoint calibrated")
		assert.InDelta(t, 30, snapshot.Overall.Requests, 1e-9)
		assert.Equal(t, 10.0, snapshot.CalibrationThreshold)
		assert.Equal(t, 10.0, snapshot.BucketThreshold)
	})

	t.Run("a_lower_bucket_threshold_publishes_the_curve", func(t *testing.T) {
		snapshot := window.snapshot(attrlatency.LoadAxisRequests, 10, 5, 30, time.Now())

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

	first := window.snapshot(attrlatency.LoadAxisTokens, 10, 5, 20, time.Now())
	require.Greater(t, first.Floor, 0.0)

	// Let the window decay far below the publish threshold, as a quiet endpoint would.
	for range 20 {
		window.decay(0.5)
	}
	idle := window.snapshot(attrlatency.LoadAxisTokens, 10, 5, 20, time.Now())

	assert.Empty(t, idle.Buckets)
	assert.Zero(t, idle.Overall.Requests, "the window has aged out")
	assert.Greater(t, idle.Floor, 0.0, "the floor outlives the lull, so the endpoint stays warm")
}

// TestSnapshotMatchesExactPercentiles is the parity guard for the whole rewrite:
// every published percentile must agree with an exact percentile computed from the
// same observations. A sort-based reference stands in for the histogram a bucket
// summarises, so the sketch's approximation is the only difference measured.
func TestSnapshotMatchesExactPercentiles(t *testing.T) {
	random := rand.New(rand.NewSource(20261220))
	window := newLoadWindow(geometricEdges(1, 64), parityAccuracy)

	// load -> exact values, mirroring what the window records.
	reference := map[int64][]float64{}
	for range 4000 {
		load := int64(random.Intn(20))
		value := 0.05 + random.Float64()*7.95 // TTFT range, inside the clamp
		require.NoError(t, window.add(load, value))
		reference[load] = append(reference[load], value)
	}

	snapshot := window.snapshot(attrlatency.LoadAxisRequests, 1, 1, 4000, time.Now())
	require.NotEmpty(t, snapshot.Buckets)

	for _, bucket := range snapshot.Buckets {
		exact := exactPercentiles(t, reference, bucket.LoadMin, bucket.LoadMax)
		assertWithin(t, exact[0], bucket.P10, "P10 load=[%d,%d)", bucket.LoadMin, bucket.LoadMax)
		assertWithin(t, exact[1], bucket.P50, "P50 load=[%d,%d)", bucket.LoadMin, bucket.LoadMax)
		assertWithin(t, exact[2], bucket.P90, "P90 load=[%d,%d)", bucket.LoadMin, bucket.LoadMax)
		assertWithin(t, exact[3], bucket.P95, "P95 load=[%d,%d)", bucket.LoadMin, bucket.LoadMax)
	}

	all := exactPercentiles(t, reference, 0, 0)
	assertWithin(t, all[1], snapshot.Overall.P50, "merged P50")
	assertWithin(t, all[3], snapshot.Overall.P95, "merged P95")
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
	// Same nearest-rank definition as percentilesOf: the first value whose
	// cumulative count reaches p * len, i.e. index ceil(p*n) - 1.
	at := func(p float64) float64 {
		index := int(math.Ceil(p*float64(len(values)))) - 1
		index = max(index, 0)
		index = min(index, len(values)-1)
		return values[index]
	}
	return []float64{at(0.10), at(0.50), at(0.90), at(0.95)}
}

func assertWithin(t *testing.T, want, got float64, format string, args ...any) {
	t.Helper()
	if want == 0 {
		return
	}
	error := math.Abs(got-want) / want
	assert.LessOrEqualf(t, error, parityAccuracy, "relative error %v: "+format, append([]any{error}, args...)...)
}

// TestFloorFollowsAnEndpointThatSlows guards the floor history's sampling cadence:
// sampling every flush filled the 64-entry history in about a minute, after which
// the floor froze at the best minute ever seen and could not rise.
func TestFloorFollowsAnEndpointThatSlows(t *testing.T) {
	const halfLife = 2 * time.Minute
	perSecondFactor := math.Pow(0.5, float64(time.Second)/float64(halfLife))
	window := newLoadWindow(geometricEdges(1, 64), 0.01)
	now := time.Now()

	// Two minutes at 50 ms, decaying as the observer does: one flush per second.
	for i := range 120 {
		require.NoError(t, window.add(1, 0.05))
		window.decay(perSecondFactor)
		window.snapshot(attrlatency.LoadAxisTokens, 1, 1, int64(i+1), now.Add(time.Duration(i)*time.Second))
	}
	early := window.floor()
	require.Greater(t, early, 0.0)

	// An hour at 500 ms: the endpoint has become permanently slower.
	start := now.Add(2 * time.Minute)
	for i := range 3600 {
		require.NoError(t, window.add(1, 0.5))
		window.decay(perSecondFactor)
		window.snapshot(attrlatency.LoadAxisTokens, 1, 1, int64(120+i+1), start.Add(time.Duration(i)*time.Second))
	}
	slower := window.snapshot(attrlatency.LoadAxisTokens, 1, 1, 3720, start.Add(time.Hour))

	t.Logf("floor before=%v after=%v overall p10=%v", early, slower.Floor, slower.Overall.P10)
	assert.Greater(t, slower.Floor, 0.2, "the floor must follow an endpoint that became slower")
}

// TestPercentilesUnchangedByDecayAlone is the regression test for quantiles
// taken on decayed weights. Decay lowers every weight in proportion and leaves
// the distribution unchanged, so an idle flush must not move any percentile; the
// boundary cases are a bin that ends at a quantile cutoff and one whose
// cumulative weight lands a floating-point step below it.
func TestPercentilesUnchangedByDecayAlone(t *testing.T) {
	tests := []struct {
		name    string
		values  []float64
		wantP50 float64
	}{
		{"five_100ms_six_1s", append(repeat(0.1, 5), repeat(1.0, 6)...), 1.0},
		{"ten_100ms_four_1s_six_2s", append(append(repeat(0.1, 10), repeat(1.0, 4)...), repeat(2.0, 6)...), 0.1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			window := newLoadWindow(geometricEdges(1, 64), 0.01)
			for _, value := range tt.values {
				require.NoError(t, window.add(0, value))
			}
			start := time.Now()
			first := window.snapshot(attrlatency.LoadAxisRequests, 1, 1, int64(len(tt.values)), start)
			require.Len(t, first.Buckets, 1)
			assert.InDelta(t, tt.wantP50, first.Buckets[0].P50, 0.02, "starting median")

			// One second at a time for a minute with no new samples: every
			// percentile stays where it was after the first flush.
			for i := 1; i <= 60; i++ {
				window.decay(math.Pow(0.5, 1.0/120.0)) // one second of a two-minute half-life
				next := window.snapshot(attrlatency.LoadAxisRequests, 1, 1, int64(len(tt.values)), start.Add(time.Duration(i)*time.Second))
				require.Len(t, next.Buckets, 1)
				assert.InDelta(t, first.Buckets[0].P50, next.Buckets[0].P50, 0.02, "bucket median after %d s", i)
				assert.InDelta(t, first.Overall.P50, next.Overall.P50, 0.02, "overall median after %d s", i)
			}
		})
	}
}

func repeat(value float64, n int) []float64 {
	out := make([]float64, n)
	for i := range out {
		out[i] = value
	}
	return out
}
