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
	p.publish(context.Background(), testEndpointID, p.stateFor(testEndpointID))
}

func TestResolveConfig(t *testing.T) {
	resolved, err := DefaultConfig.resolve()
	require.NoError(t, err)

	assert.Equal(t, time.Second, resolved.interval)
	assert.Len(t, resolved.requestEdges, 8, "0,1,2,4,8,16,32,64")
	assert.Len(t, resolved.tokenEdges, 8, "0,1k,...,64k")
	assert.InDelta(t, 0.01, resolved.relativeAccuracy, 1e-9)
	// A 2m half-life at a 1s tick: f = 0.5^(1/120).
	assert.InDelta(t, 0.99424, resolved.decayFactor, 1e-4)

	invalid := map[string]func(*Config){
		"zero interval":                     func(c *Config) { c.IntervalDuration = "0s" },
		"unparsable half-life":              func(c *Config) { c.DecayHalfLife = "soon" },
		"zero token ceiling":                func(c *Config) { c.TokensInFlightCeiling = 0 },
		"token ceiling below step":          func(c *Config) { c.TokensInFlightCeiling = 512 },
		"request ceiling below step":        func(c *Config) { c.RequestsInFlightCeiling = 0 },
		"zero min observations":             func(c *Config) { c.MinObservations = 0 },
		"zero min bucket mass":              func(c *Config) { c.MinBucketObservations = 0 },
		"bucket mass below the prune floor": func(c *Config) { c.MinBucketObservations = 0.1 },
		"bucket mass above overall":         func(c *Config) { c.MinBucketObservations = c.MinObservations + 1 },
		"accuracy above one":                func(c *Config) { c.RelativeAccuracy = 1.5 },
		"accuracy zero":                     func(c *Config) { c.RelativeAccuracy = 0 },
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

	t.Run("publishes both axes from the same observations", func(t *testing.T) {
		p := newObserverWithConfig(t, flushConfig())
		state := p.stateFor(testEndpointID)
		for i := range 10 {
			p.record(context.Background(), testEndpointID, 0.1+float64(i)*0.01, load, time.Now())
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

	t.Run("percentiles are ordered and the floor is set", func(t *testing.T) {
		p := newObserverWithConfig(t, flushConfig())
		p.stateFor(testEndpointID)
		for i := range 20 {
			p.record(context.Background(), testEndpointID, 0.10+float64(i)*0.05, load, time.Now())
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

	t.Run("a cold endpoint publishes no curve and no floor", func(t *testing.T) {
		p := newObserverWithConfig(t, flushConfig())
		p.stateFor(testEndpointID)
		p.record(context.Background(), testEndpointID, 0.4, load, time.Now()) // below both thresholds

		flushAt(p)

		snapshot := p.stateFor(testEndpointID).publishedByRequests.Load()
		require.NotNil(t, snapshot)
		assert.Empty(t, snapshot.Buckets)
		assert.Zero(t, snapshot.Overall.Requests)
		assert.Zero(t, snapshot.Floor)
	})

	t.Run("each flush decays the window once", func(t *testing.T) {
		p := newObserverWithConfig(t, flushConfig())
		state := p.stateFor(testEndpointID)
		for range 100 {
			p.record(context.Background(), testEndpointID, 0.4, load, time.Now())
		}

		flushAt(p)
		first := state.publishedByRequests.Load().Overall.Requests
		flushAt(p)
		second := state.publishedByRequests.Load().Overall.Requests

		// Two axes, one decay each: a second flush applies the factor once more,
		// not twice more.
		require.InDelta(t, first*p.cfg.decayFactor, second, 1e-6)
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
			p.record(context.Background(), testEndpointID, 0.4, loadAtDispatch{requests: 3}, time.Now())
		}
	}()

	for {
		select {
		case <-done:
			flushAt(p)
			snapshot := p.stateFor(testEndpointID).publishedByRequests.Load()
			require.NotNil(t, snapshot)
			assert.Equal(t, int64(observations), snapshot.TotalRequests)
			return
		default:
			flushAt(p)
		}
	}
}
