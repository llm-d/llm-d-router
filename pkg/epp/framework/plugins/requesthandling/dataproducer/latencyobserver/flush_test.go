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
	"context"
	"math"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	attrlatency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/latency"
)

// testEndpointID is the namespaced name of the endpoint the tests observe.
const testEndpointID = "default/a"

// flushConfig is tuned for tests: a short half-life and low thresholds, so a
// handful of observations is enough to publish and decay is observable.
func flushConfig() Config {
	cfg := DefaultConfig
	cfg.DecayHalfLife = "2s"
	cfg.MinObservations = 4
	cfg.MinBucketObservations = 2
	return cfg
}

// flushAt recomputes and publishes the endpoint's snapshot.
func flushAt(p *Observer) {
	p.publish(context.Background(), testEndpointID, p.stateFor(testEndpointID), time.Now())
}

// flushAtTime publishes at a controlled instant, so elapsed-time decay can be
// asserted exactly.
func flushAtTime(p *Observer, now time.Time) {
	p.publish(context.Background(), testEndpointID, p.stateFor(testEndpointID), now)
}

func TestResolveConfig(t *testing.T) {
	resolved, err := DefaultConfig.resolve()
	require.NoError(t, err)

	assert.Equal(t, time.Second, resolved.interval)
	assert.Len(t, resolved.requestEdges, 8, "0,1,2,4,8,16,32,64")
	assert.Len(t, resolved.tokenEdges, 8, "0,1k,...,64k")
	assert.InDelta(t, 0.01, resolved.relativeAccuracy, 1e-9)
	assert.Equal(t, 2*time.Minute, resolved.halfLife)

	invalid := map[string]func(*Config){
		"zero_interval":                     func(c *Config) { c.IntervalDuration = "0s" },
		"unparsable_half_life":              func(c *Config) { c.DecayHalfLife = "soon" },
		"zero_token_ceiling":                func(c *Config) { c.TokensInFlightCeiling = 0 },
		"token_ceiling_below_step":          func(c *Config) { c.TokensInFlightCeiling = 512 },
		"request_ceiling_below_step":        func(c *Config) { c.RequestsInFlightCeiling = 0 },
		"zero_min_observations":             func(c *Config) { c.MinObservations = 0 },
		"zero_min_bucket_mass":              func(c *Config) { c.MinBucketObservations = 0 },
		"bucket_mass_below_the_prune_floor": func(c *Config) { c.MinBucketObservations = 0.1 },
		"bucket_mass_above_overall":         func(c *Config) { c.MinBucketObservations = c.MinObservations + 1 },
		"accuracy_above_one":                func(c *Config) { c.RelativeAccuracy = 1.5 },
		"accuracy_zero":                     func(c *Config) { c.RelativeAccuracy = 0 },
	}
	for name, mutate := range invalid {
		t.Run(name, func(t *testing.T) {
			cfg := DefaultConfig
			mutate(&cfg)
			_, err := cfg.resolve()
			require.Error(t, err)
		})
	}
}

func TestPublish(t *testing.T) {
	load := loadAtDispatch{tokens: 2048, requests: 3}

	t.Run("publishes_both_axes_from_the_same_observations", func(t *testing.T) {
		p := newObserverWithConfig(t, flushConfig())
		state := p.stateFor(testEndpointID)
		for i := range 10 {
			p.record(context.Background(), testEndpointID, 0.1+float64(i)*0.01, load)
		}

		flushAt(p)

		byRequests := state.publishedByRequests.Load()
		byTokens := state.publishedByTokens.Load()
		require.NotNil(t, byRequests)
		require.NotNil(t, byTokens)
		assert.Equal(t, attrlatency.LoadAxisRequests, byRequests.Axis)
		assert.Equal(t, attrlatency.LoadAxisTokens, byTokens.Axis)
		assert.Equal(t, int64(10), byRequests.TotalRequests)
		assert.Equal(t, int64(10), byTokens.TotalRequests)
		// Same observations, different coordinate: request load 3 lands in the
		// 2-4 bucket, token load 2048 in the 2k-4k bucket.
		require.Len(t, byRequests.Buckets, 1)
		require.Len(t, byTokens.Buckets, 1)
		assert.Equal(t, int64(2), byRequests.Buckets[0].LoadMin)
		assert.Equal(t, int64(2048), byTokens.Buckets[0].LoadMin)
		assert.InDelta(t, 3, byRequests.Buckets[0].MeanLoad, 1e-9)
		assert.InDelta(t, 2048, byTokens.Buckets[0].MeanLoad, 1e-9)
	})

	t.Run("percentiles_are_ordered_and_the_floor_is_set", func(t *testing.T) {
		p := newObserverWithConfig(t, flushConfig())
		p.stateFor(testEndpointID)
		for i := range 20 {
			p.record(context.Background(), testEndpointID, 0.10+float64(i)*0.05, load)
		}
		flushAt(p)

		snapshot := p.stateFor(testEndpointID).publishedByRequests.Load()
		require.NotNil(t, snapshot)
		require.NotEmpty(t, snapshot.Buckets)
		bucket := snapshot.Buckets[0]
		assert.LessOrEqual(t, bucket.P10, bucket.P50)
		assert.LessOrEqual(t, bucket.P50, bucket.P90)
		assert.LessOrEqual(t, bucket.P90, bucket.P95)
		assert.LessOrEqual(t, bucket.P95, bucket.P99)
		assert.Greater(t, snapshot.Floor, 0.0)
	})

	t.Run("a_cold_endpoint_publishes_no_curve_and_no_floor", func(t *testing.T) {
		p := newObserverWithConfig(t, flushConfig())
		p.stateFor(testEndpointID)
		p.record(context.Background(), testEndpointID, 0.4, load) // below both thresholds

		flushAt(p)

		snapshot := p.stateFor(testEndpointID).publishedByRequests.Load()
		require.NotNil(t, snapshot)
		assert.Empty(t, snapshot.Buckets)
		assert.Zero(t, snapshot.Overall.Requests)
		assert.Zero(t, snapshot.Floor)
	})

	t.Run("decay_follows_elapsed_time_not_the_flush_count", func(t *testing.T) {
		p := newObserverWithConfig(t, flushConfig()) // half-life 2s
		state := p.stateFor(testEndpointID)
		for range 100 {
			p.record(context.Background(), testEndpointID, 0.4, load)
		}

		start := time.Now()
		flushAtTime(p, start) // first flush starts the clock
		first := state.publishedByRequests.Load().Overall.Requests
		flushAtTime(p, start.Add(p.cfg.halfLife))
		half := state.publishedByRequests.Load().Overall.Requests
		flushAtTime(p, start.Add(p.cfg.halfLife+time.Second))
		later := state.publishedByRequests.Load().Overall.Requests

		// One half-life halves the mass regardless of how many flushes happened
		// in between; a second more only removes a further half-life's worth.
		require.InDelta(t, first*0.5, half, first*1e-6)
		require.InDelta(t, half*math.Pow(0.5, 0.5), later, half*1e-6)
	})
}

// record and publish contend for the same endpoint's lock: requests append while
// the datalayer recomputes. Run under -race; the assertion is that no observation
// is lost.
func TestConcurrentRecordAndPublish(t *testing.T) {
	p := newObserverWithConfig(t, flushConfig())
	p.stateFor(testEndpointID)
	const observations = 500

	done := make(chan struct{})
	go func() {
		defer close(done)
		for range observations {
			p.record(context.Background(), testEndpointID, 0.4, loadAtDispatch{requests: 3})
			p.recordTpot(context.Background(), testEndpointID, 0.02, loadAtDispatch{requests: 3})
		}
	}()

	for {
		select {
		case <-done:
			flushAt(p)
			snapshot := p.stateFor(testEndpointID).publishedByRequests.Load()
			require.NotNil(t, snapshot)
			assert.Equal(t, int64(observations), snapshot.TotalRequests)
			tpot := p.stateFor(testEndpointID).tpotPublishedByRequests.Load()
			require.NotNil(t, tpot)
			assert.Equal(t, int64(observations), tpot.TotalRequests)
			return
		default:
			flushAt(p)
		}
	}
}

func TestPublishTpot(t *testing.T) {
	load := loadAtDispatch{tokens: 2048, requests: 3}

	t.Run("publishes_both_axes_from_completed_requests", func(t *testing.T) {
		p := newObserverWithConfig(t, flushConfig())
		state := p.stateFor(testEndpointID)
		for i := range 10 {
			p.recordTpot(context.Background(), testEndpointID, 0.02+float64(i)*0.001, load)
		}

		flushAt(p)

		byRequests := state.tpotPublishedByRequests.Load()
		byTokens := state.tpotPublishedByTokens.Load()
		require.NotNil(t, byRequests)
		require.NotNil(t, byTokens)
		require.Len(t, byRequests.Buckets, 1)
		require.Len(t, byTokens.Buckets, 1)
		assert.Equal(t, int64(10), byRequests.TotalRequests)
		assert.LessOrEqual(t, byRequests.Buckets[0].P10, byRequests.Buckets[0].P50)
		assert.LessOrEqual(t, byRequests.Buckets[0].P50, byRequests.Buckets[0].P95)
		assert.InDelta(t, 0.0245, byRequests.Buckets[0].P50, 0.002)
	})

	t.Run("decays_with_the_ttft_windows", func(t *testing.T) {
		p := newObserverWithConfig(t, flushConfig())
		state := p.stateFor(testEndpointID)
		for range 20 {
			p.recordTpot(context.Background(), testEndpointID, 0.02, load)
		}
		start := time.Now()
		flushAtTime(p, start)
		first := state.tpotPublishedByRequests.Load().Overall.Requests
		flushAtTime(p, start.Add(p.cfg.halfLife))
		second := state.tpotPublishedByRequests.Load().Overall.Requests
		require.InDelta(t, first*0.5, second, first*1e-6)
	})
}
