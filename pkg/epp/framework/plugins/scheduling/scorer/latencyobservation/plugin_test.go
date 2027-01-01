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
	"context"
	"encoding/json"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrlatency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/latency"
)

type pct = attrlatency.LoadBuckets

// bucket builds one published bucket at an exact mean load.
func bucket(meanLoad, p50 float64) attrlatency.BucketPercentiles {
	return attrlatency.BucketPercentiles{
		LoadMin: int64(meanLoad), LoadMax: int64(meanLoad) + 1, MeanLoad: meanLoad,
		Percentiles: attrlatency.Percentiles{Requests: 50, P10: p50, P50: p50, P90: p50, P95: p50, P99: p50},
	}
}

// trusted returns a snapshot with a usable curve: floor 0.20, one bucket at load 4
// predicting 0.35, another at load 9 predicting 0.55. Those are the same three
// points the anchor schema published, so the expectations below hold unchanged.
func trusted() *pct {
	return &attrlatency.LoadBuckets{
		Axis:                 attrlatency.LoadAxisRequests,
		Floor:                0.20,
		Overall:              attrlatency.Percentiles{Requests: 100, P10: 0.20, P50: 0.55, P90: 0.60, P95: 0.65, P99: 0.70},
		TotalRequests:        100,
		CalibrationThreshold: 10,
		BucketThreshold:      5,
		Buckets:              []attrlatency.BucketPercentiles{bucket(4, 0.35), bucket(9, 0.55)},
	}
}

// with applies mutations to a copy of the trusted snapshot.
func with(mutate func(*pct)) *pct {
	m := trusted()
	mutate(m)
	return m
}

func newEndpoint(percentiles *pct, inflight *int64) fwksched.Endpoint {
	attr := fwkdl.NewAttributes()
	if percentiles != nil {
		attr.Put(attrlatency.TTFTPercentilesByRequestsDataKey, percentiles)
	}
	if inflight != nil {
		attr.Put(attrconcurrency.InFlightLoadDataKey, &attrconcurrency.InFlightLoad{Requests: *inflight})
	}
	return fwksched.NewEndpoint(nil, nil, attr)
}

func inflightPtr(v int64) *int64 { return &v }

func TestScorerFactory(t *testing.T) {
	t.Run("selects_a_named_producer", func(t *testing.T) {
		params := json.NewDecoder(strings.NewReader(`{"ttftPercentilesProducerName":"obs-b"}`))
		plugin, err := ScorerFactory("scorer", params, nil)
		require.NoError(t, err)
		assert.Contains(t, plugin.(*Scorer).percentilesDataKey.String(), "obs-b")
	})

	t.Run("rejects_an_out_of_range_exploration_rate", func(t *testing.T) {
		params := json.NewDecoder(strings.NewReader(`{"explorationRate":1.5}`))
		_, err := ScorerFactory("scorer", params, nil)
		require.Error(t, err)
	})

	t.Run("declares_both_inputs_as_required", func(t *testing.T) {
		s := NewScorer(DefaultConfig)
		required := s.Consumes().Required
		assert.Contains(t, required, s.percentilesDataKey)
		assert.Contains(t, required, s.inFlightLoadDataKey)
	})
}

func TestPredict(t *testing.T) {
	s := NewScorer(DefaultConfig)

	tests := []struct {
		name            string
		percentiles     *pct
		cur             float64
		wantPred        float64
		wantHasFloor    bool
		wantHasBaseline bool
	}{
		// cold: nothing known, so the caller seeds it at the best prediction
		{"zero_value", &pct{}, 5, 0, false, false},
		{"cumulative_count_below_the_threshold", with(func(m *pct) { m.TotalRequests = 9 }), 5, 0, false, false},
		{"no_floor_recorded", with(func(m *pct) { m.Floor = 0 }), 5, 0, false, false},

		// no bucket: the merged view answers when it has enough mass, otherwise the floor does
		{"no_buckets_trusted_on_the_merged_view", with(func(m *pct) { m.Buckets = nil }), 5, 0.55, true, true},
		{"no_buckets_below_the_merged_threshold", with(func(m *pct) { m.Buckets = nil; m.Overall.Requests = 5 }), 5, 0.20, true, false},
		{"one_bucket_is_trusted_on_its_p50", with(func(m *pct) { m.Buckets = m.Buckets[:1] }), 5, 0.3875, true, true},
		{"only_an_idle_bucket_is_not_trusted", with(func(m *pct) {
			m.Floor = 0.05
			m.Buckets = []attrlatency.BucketPercentiles{bucket(0, 0.050)}
		}), 5, 0.05, true, false},

		// isotonic pooling is weighted by each bucket's Requests: a sparse warmup
		// bucket must not pull the curve up. (0.5, 0.069, n=5) and (1.5, 0.039, n=45)
		// pool to 0.042; unweighted they would pool to 0.054.
		{"unequal_weights_pool_by_request_count", with(func(m *pct) {
			m.Floor = 0.01
			m.Buckets = []attrlatency.BucketPercentiles{
				{LoadMin: 0, LoadMax: 1, MeanLoad: 0.5, Percentiles: attrlatency.Percentiles{Requests: 5, P50: 0.069}},
				{LoadMin: 1, LoadMax: 2, MeanLoad: 1.5, Percentiles: attrlatency.Percentiles{Requests: 45, P50: 0.039}},
			}
		}), 1.0, 0.042, true, true},

		// calibrated: two segments joined at the floor
		{"idle_predicts_the_floor", trusted(), 0, 0.20, true, true},
		{"below_the_first_bucket_joins_the_floor_to_it", trusted(), 2, 0.275, true, true},
		{"at_the_first_bucket_reproduces_it", trusted(), 4, 0.35, true, true},
		{"between_buckets_interpolates", trusted(), 6.5, 0.45, true, true},
		{"at_the_last_bucket_reproduces_it", trusted(), 9, 0.55, true, true},
		{"beyond_the_last_bucket_extends_the_last_slope", trusted(), 20, 0.99, true, true},

		// a curve that measures faster at higher load is flattened, so an idle
		// endpoint is never predicted slower than a loaded one
		{"decreasing_buckets_are_pooled", with(func(m *pct) {
			m.Floor = 0.01
			m.Buckets = []attrlatency.BucketPercentiles{bucket(0.5, 0.069), bucket(1.5, 0.039)}
		}), 1.0, 0.054, true, true},

		// a separation too narrow to slope falls back to the nearer bucket
		{"narrow_separation_uses_the_nearer_bucket", with(func(m *pct) {
			m.Buckets = []attrlatency.BucketPercentiles{bucket(8, 0.50), bucket(9, 0.55)}
		}), 8.7, 0.55, true, true},

		// a prediction never falls below the endpoint's own floor
		{"floor_above_the_first_bucket_clamps_the_prediction", with(func(m *pct) { m.Floor = 0.40 }), 4, 0.40, true, true},

		// a curve at or below the floor has no slope and cannot rank the endpoint
		{"floor_above_the_curve_is_not_trusted", with(func(m *pct) { m.Floor = 0.90 }), 4, 0.90, true, false},
		{"loaded_bucket_at_the_floor_is_not_trusted", with(func(m *pct) {
			m.Floor = 0.05027991
			m.Buckets = []attrlatency.BucketPercentiles{bucket(1, 0.05027991)}
		}), 5, 0.05027991, true, false},
		{"rise_within_floor_tolerance_is_not_trusted", with(func(m *pct) {
			m.Floor = 0.05
			m.Buckets = []attrlatency.BucketPercentiles{bucket(1, 0.05*(1+1e-13))}
		}), 5, 0.05, true, false},
		{"rise_above_floor_tolerance_is_trusted", with(func(m *pct) {
			m.Floor = 0.05
			m.Buckets = []attrlatency.BucketPercentiles{bucket(1, 0.05*(1+2e-12))}
		}), 5, 0.05, true, true},
		{"pooled_curve_below_the_floor_is_not_trusted", with(func(m *pct) {
			m.Floor = 0.08
			m.Buckets = []attrlatency.BucketPercentiles{bucket(1, 0.09), bucket(4, 0.05)}
		}), 5, 0.08, true, false},
		{"merged_view_at_the_floor_is_not_trusted", with(func(m *pct) {
			m.Floor = 0.05
			m.Buckets = nil
			m.Overall = attrlatency.Percentiles{Requests: 100, P10: 0.05, P50: 0.05}
		}), 5, 0.05, true, false},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			floor, hasFloor, hasBaseline := calibration(tc.percentiles)
			assert.Equal(t, tc.wantHasFloor, hasFloor, "hasFloor")
			assert.Equal(t, tc.wantHasBaseline, hasBaseline, "hasBaseline")

			// Composed exactly as Score does it.
			var pred float64
			switch {
			case hasBaseline:
				pred = s.predict(tc.percentiles, floor, tc.cur)
			case hasFloor:
				pred = floor
			}
			assert.InDelta(t, tc.wantPred, pred, 1e-9)

			// Never below the endpoint's own floor: a loaded endpoint predicted at
			// its idle latency would win every decision it appeared in.
			if hasFloor {
				assert.GreaterOrEqual(t, pred, floor)
			}
		})
	}
}

// A bucket that is not pooled must keep its published P50 bit-exact: refitting it
// as weight*P50/weight can round it up by an ulp, which turns a P50 equal to the
// floor into a spurious rise.
func TestIsotonicCurveKeepsSingleBucketP50Exact(t *testing.T) {
	p50 := 0.05027991
	curve := isotonicCurve([]attrlatency.BucketPercentiles{bucket(1, p50)}, nil, nil)
	require.Len(t, curve, 1)
	assert.Equal(t, p50, curve[0].P50)
}

// The curve must be monotone non-decreasing in load: more in-flight can never
// predict a faster response, or the most loaded endpoint wins.
func TestPredictIsMonotoneInLoad(t *testing.T) {
	s := NewScorer(DefaultConfig)
	decreasing := with(func(m *pct) {
		m.Buckets = []attrlatency.BucketPercentiles{bucket(1, 0.069), bucket(2, 0.039), bucket(4, 0.02), bucket(8, 0.5)}
	})
	closelySpaced := with(func(m *pct) {
		m.Buckets = []attrlatency.BucketPercentiles{bucket(1, 0.03), bucket(2, 0.09), bucket(3, 0.15), bucket(4, 0.30)}
	})
	singleBucket := with(func(m *pct) {
		m.Floor = 0.05
		m.Buckets = []attrlatency.BucketPercentiles{bucket(1, 0.100)}
	})
	pooledLastSegment := with(func(m *pct) {
		m.Floor = 0.05
		m.Buckets = []attrlatency.BucketPercentiles{bucket(1, 0.100), bucket(4, 0.150), bucket(8, 0.130)}
	})

	tests := []struct {
		name    string
		profile *pct
	}{
		{"rising", trusted()},
		{"decreasing_buckets", decreasing},
		{"segments_narrower_than_mininflightgap", closelySpaced},
		{"single_bucket_above_last", singleBucket},
		{"pooled_last_segment", pooledLastSegment},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			floor, _, hasBaseline := calibration(tt.profile)
			require.True(t, hasBaseline)

			prev := 0.0
			for cur := 0.0; cur <= 50; cur += 0.5 {
				pred := s.predict(tt.profile, floor, cur)
				assert.GreaterOrEqual(t, pred, prev, "prediction dropped at in-flight %v", cur)
				prev = pred
			}
		})
	}
}

func TestScore(t *testing.T) {
	ctx := context.Background()

	t.Run("all_cold_score_equally_so_the_picker_spreads_traffic", func(t *testing.T) {
		s := NewScorer(DefaultConfig).WithExplorationRate(0)
		endpoints := []fwksched.Endpoint{
			newEndpoint(nil, inflightPtr(0)),
			newEndpoint(&attrlatency.LoadBuckets{}, inflightPtr(3)),
		}

		scores := s.Score(ctx, nil, endpoints)
		require.Len(t, scores, 2)
		for _, endpoint := range endpoints {
			assert.Equal(t, 1.0, scores[endpoint])
		}
	})

	t.Run("lowest_predicted_ttft_scores_1_0", func(t *testing.T) {
		s := NewScorer(DefaultConfig).WithExplorationRate(0)

		// loaded: 20 in flight on the trusted curve -> 0.99s
		loaded := newEndpoint(trusted(), inflightPtr(20))
		// idle but intrinsically slower: floor 0.60, buckets at (2, 0.75) and (6, 0.95)
		idle := newEndpoint(&attrlatency.LoadBuckets{
			Axis:                 attrlatency.LoadAxisRequests,
			Floor:                0.60,
			Overall:              attrlatency.Percentiles{Requests: 100, P10: 0.60, P50: 0.95},
			TotalRequests:        100,
			CalibrationThreshold: 10,
			BucketThreshold:      5,
			Buckets:              []attrlatency.BucketPercentiles{bucket(2, 0.75), bucket(6, 0.95)},
		}, inflightPtr(1)) // -> 0.60 + 1*(0.75-0.60)/2 = 0.675s

		scores := s.Score(ctx, nil, []fwksched.Endpoint{loaded, idle})

		// The slower-but-idle endpoint wins: 0.675 < 0.99.
		assert.InDelta(t, 0.0, scores[loaded], 1e-9)
		assert.InDelta(t, 1.0, scores[idle], 1e-9)
	})

	t.Run("roundttftstep_makes_near_ties_actual_ties", func(t *testing.T) {
		fast := newEndpoint(trusted(), inflightPtr(19)) // 0.95s
		slow := newEndpoint(trusted(), inflightPtr(20)) // 0.99s

		unrounded := NewScorer(DefaultConfig).WithExplorationRate(0).WithRoundTTFTStep(0)
		scores := unrounded.Score(ctx, nil, []fwksched.Endpoint{fast, slow})
		assert.Equal(t, 1.0, scores[fast])
		assert.Equal(t, 0.0, scores[slow])

		// Both round to 1.0s, so neither wins on a 40ms difference.
		rounded := NewScorer(DefaultConfig).WithExplorationRate(0).WithRoundTTFTStep(0.5)
		scores = rounded.Score(ctx, nil, []fwksched.Endpoint{fast, slow})
		assert.Equal(t, 1.0, scores[fast])
		assert.Equal(t, 1.0, scores[slow])
	})

	t.Run("exploration_always_probes_an_uncalibrated_endpoint_at_rate_1", func(t *testing.T) {
		s := NewScorer(DefaultConfig).WithExplorationRate(1.0)

		calibrated := newEndpoint(trusted(), inflightPtr(20))    // pred 0.99
		fastCalibrated := newEndpoint(trusted(), inflightPtr(0)) // pred 0.20, would win
		uncalibrated := newEndpoint(with(func(m *pct) {
			m.Buckets = nil        // has a floor, but no curve
			m.Overall.Requests = 5 // and the merged view is below the threshold
		}), inflightPtr(50))

		scores := s.Score(ctx, nil, []fwksched.Endpoint{calibrated, fastCalibrated, uncalibrated})
		assert.Equal(t, 1.0, scores[uncalibrated], "probe must be forced to the top score")
	})

	t.Run("exploration_suppresses_an_uncalibrated_endpoint_when_a_calibrated_one_exists", func(t *testing.T) {
		// A rate this small makes a probe on any given call effectively
		// impossible (~1e-9 per iteration), so the suppression branch is what
		// runs. Repeated to catch an accidental inversion of the coin.
		s := NewScorer(DefaultConfig).WithExplorationRate(1e-9)

		for range 200 {
			calibrated := newEndpoint(trusted(), inflightPtr(20))
			uncalibrated := newEndpoint(with(func(m *pct) { m.Buckets = nil; m.Overall.Requests = 5 }), inflightPtr(50))

			scores := s.Score(ctx, nil, []fwksched.Endpoint{calibrated, uncalibrated})
			require.Equal(t, 0.0, scores[uncalibrated])
			require.Equal(t, 1.0, scores[calibrated], "the only trusted endpoint must take the traffic")
		}
	})

	t.Run("a_decreasing_curve_never_prefers_a_loaded_endpoint_over_an_idle_one", func(t *testing.T) {
		s := NewScorer(DefaultConfig).WithExplorationRate(0)
		// Run 6's real buckets: load 0-1 at 69 ms, load 1-2 at 39 ms.
		decreasing := with(func(m *pct) {
			m.Floor = 0.02
			m.Buckets = []attrlatency.BucketPercentiles{bucket(0.5, 0.069), bucket(1.5, 0.039)}
		})
		// Two copies of the same snapshot: one idle, one carrying one request.
		idle := newEndpoint(decreasing, inflightPtr(0))
		loaded := newEndpoint(decreasing, inflightPtr(1))

		scores := s.Score(ctx, nil, []fwksched.Endpoint{idle, loaded})

		assert.GreaterOrEqual(t, scores[idle], scores[loaded], "the idle copy must not lose to the loaded copy")
	})

	t.Run("a_missing_in_flight_reading_demotes_an_endpoint_to_uncalibrated", func(t *testing.T) {
		s := NewScorer(DefaultConfig).WithExplorationRate(1e-9)

		calibrated := newEndpoint(trusted(), inflightPtr(20))
		// A full curve, but no InFlightLoad attribute: the curve cannot be
		// evaluated at the endpoint's real load.
		noInflight := newEndpoint(trusted(), nil)

		scores := s.Score(ctx, nil, []fwksched.Endpoint{calibrated, noInflight})
		assert.Equal(t, 0.0, scores[noInflight])
		assert.Equal(t, 1.0, scores[calibrated], "the only trusted endpoint must take the traffic")
	})
}

// Guards the framing the scorer depends on: it consumes the request-count axis.
func TestConsumesRequestAxis(t *testing.T) {
	assert.Equal(t, attrlatency.LoadAxisRequests, attrlatency.LoadAxis("requests"))
	plugin, err := ScorerFactory("scorer", nil, nil)
	require.NoError(t, err)
	assert.Contains(t, plugin.(*Scorer).percentilesDataKey.String(), "TTFTPercentilesByRequests")
}

// BenchmarkScore measures the per-request scoring cost across a hundred
// candidates: the hot path a rewrite of the prediction could regress.
func BenchmarkScore(b *testing.B) {
	ctx := context.Background()
	s := NewScorer(DefaultConfig).WithExplorationRate(0)
	endpoints := make([]fwksched.Endpoint, 100)
	for i := range endpoints {
		load := int64(i % 24)
		endpoints[i] = newEndpoint(trusted(), &load)
	}
	b.ResetTimer()
	for b.Loop() {
		s.Score(ctx, nil, endpoints)
	}
}

// BenchmarkScoreEightBuckets is the same measurement with a fully populated
// curve, which is what a calibrated endpoint publishes.
func BenchmarkScoreEightBuckets(b *testing.B) {
	ctx := context.Background()
	s := NewScorer(DefaultConfig).WithExplorationRate(0)
	full := trusted()
	full.Buckets = nil
	for i := range 8 {
		full.Buckets = append(full.Buckets, bucket(float64(i*4), 0.2+float64(i)*0.05))
	}
	endpoints := make([]fwksched.Endpoint, 100)
	for i := range endpoints {
		load := int64(i % 24)
		endpoints[i] = newEndpoint(full, &load)
	}
	b.ResetTimer()
	for b.Loop() {
		s.Score(ctx, nil, endpoints)
	}
}

// TestScoreSpreadsABurstAfterLowLoad guards the extrapolation above the last
// bucket: when that segment has no rise (a single bucket, pooled buckets, or two
// closer than minInflightGap) a flat prediction lets a pod measured only at low
// load take a whole burst. The chord from the floor through the last point keeps
// the prediction rising.
func TestScoreSpreadsABurstAfterLowLoad(t *testing.T) {
	tests := []struct {
		name    string
		buckets []attrlatency.BucketPercentiles
	}{
		{"single_bucket_at_load_1", []attrlatency.BucketPercentiles{bucket(1, 0.100)}},
		{"buckets_0_to_3", []attrlatency.BucketPercentiles{bucket(0, 0.080), bucket(1, 0.100), bucket(2.5, 0.130)}},
		{"last_segment_pooled_by_isotonic_fit", []attrlatency.BucketPercentiles{bucket(1, 0.100), bucket(4, 0.150), bucket(8, 0.130)}},
		{"last_segment_rising", []attrlatency.BucketPercentiles{bucket(1, 0.100), bucket(4, 0.130), bucket(8, 0.150)}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := NewScorer(DefaultConfig)
			inflight := make([]int64, 4)
			for range 64 { // no first token comes back during the burst
				endpoints := make([]fwksched.Endpoint, len(inflight))
				for i := range endpoints {
					curve := slices.Clone(tt.buckets)
					for j := range curve {
						curve[j].P50 *= 1 + 0.01*float64(i) // each pod is 1% slower
					}
					endpoints[i] = newEndpoint(with(func(m *pct) { m.Floor, m.Buckets = 0.05, curve }), &inflight[i])
				}
				scores := s.Score(context.Background(), nil, endpoints)
				best := 0
				for i, endpoint := range endpoints {
					if scores[endpoint] > scores[endpoints[best]] {
						best = i
					}
				}
				inflight[best]++
			}
			assert.LessOrEqual(t, slices.Max(inflight), int64(20), "requests in flight per pod: %v", inflight)
		})
	}
}

// TestScoreKeepsFlatCurvePodOnExploration guards the calibration rule for an
// endpoint whose fitted curve does not rise above its floor: whether the buckets
// saw only zero load, a loaded bucket whose P50 equals the floor, a pooled curve
// below the floor, or a merged view at the floor, the prediction is the floor at
// every load and carries no ranking information. The endpoint must stay on the
// exploration path instead of winning every score on that flat line.
func TestScoreKeepsFlatCurvePodOnExploration(t *testing.T) {
	tests := []struct {
		name    string
		floor   float64
		curve   []attrlatency.BucketPercentiles
		overall attrlatency.Percentiles
	}{
		{"idle_only_bucket", 0.05, []attrlatency.BucketPercentiles{bucket(0, 0.050)}, attrlatency.Percentiles{}},
		{"loaded_bucket_at_the_floor", 0.05027991, []attrlatency.BucketPercentiles{bucket(1, 0.05027991)}, attrlatency.Percentiles{}},
		{"pooled_curve_below_the_floor", 0.08, []attrlatency.BucketPercentiles{bucket(1, 0.09), bucket(4, 0.05)}, attrlatency.Percentiles{}},
		{"merged_view_at_the_floor", 0.05, nil, attrlatency.Percentiles{Requests: 100, P10: 0.05, P50: 0.05}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// A probe rate this small makes the coin effect effectively impossible,
			// so the suppression branch is what runs: an untrusted endpoint scores 0
			// when a trusted one exists.
			s := NewScorer(DefaultConfig).WithExplorationRate(1e-9)
			inflight := make([]int64, 4)
			for range 64 { // no first token comes back during the burst
				flat := with(func(m *pct) {
					m.Floor = tt.floor
					m.Buckets = tt.curve
					if tt.overall.Requests > 0 {
						m.Overall = tt.overall
					}
				})
				loaded := with(func(m *pct) {
					m.Floor = 0.08
					m.Buckets = []attrlatency.BucketPercentiles{bucket(1, 0.100), bucket(4, 0.160)}
				})
				endpoints := make([]fwksched.Endpoint, len(inflight))
				endpoints[0] = newEndpoint(flat, &inflight[0])
				for i := 1; i < len(endpoints); i++ {
					endpoints[i] = newEndpoint(loaded, &inflight[i])
				}
				scores := s.Score(context.Background(), nil, endpoints)
				best := 0
				for i, endpoint := range endpoints {
					if scores[endpoint] > scores[endpoints[best]] {
						best = i
					}
				}
				inflight[best]++
			}
			assert.Zero(t, inflight[0], "a flat-curve pod must not take requests while a trusted pod exists: %v", inflight)
		})
	}
}
