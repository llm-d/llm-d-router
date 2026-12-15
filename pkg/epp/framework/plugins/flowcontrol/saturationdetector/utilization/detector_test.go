/*
Copyright 2025 The Kubernetes Authors.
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

package utilization

import (
	"context"
	"strconv"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

func makePodMetric(name string, queueDepth int, kvUsage float64, updateTime time.Time) fwkdl.Endpoint {
	meta := &fwkdl.EndpointMetadata{
		ID: types.NamespacedName{Name: name, Namespace: "ns1"},
	}
	metrics := fwkdl.NewMetrics()
	metrics.WaitingQueueSize = queueDepth
	metrics.KVCacheUsagePercent = kvUsage
	metrics.UpdateTime = updateTime
	return fwkdl.NewEndpoint(meta, metrics)
}

func makeSchedulingEndpoint(
	name string,
	queueDepth int,
	kvUsage float64,
	updateTime time.Time,
) fwksched.Endpoint {
	meta := &fwkdl.EndpointMetadata{
		ID: types.NamespacedName{Name: name, Namespace: "ns1"},
	}
	metrics := fwkdl.NewMetrics()
	metrics.WaitingQueueSize = queueDepth
	metrics.KVCacheUsagePercent = kvUsage
	metrics.UpdateTime = updateTime
	return fwksched.NewEndpoint(meta, metrics, nil)
}

// TestUtilizationDetectorFactory evaluates instantiation properties and config parsing constraints.
// It guards against improper configuration block parameters failing initialization correctly.
func TestUtilizationDetectorFactory(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name       string
		configJSON []byte
		wantError  bool
	}{
		{
			name:       "valid configuration",
			configJSON: []byte(`{"queueDepthThreshold": 5, "kvCacheUtilThreshold": 0.8}`),
			wantError:  false,
		},
		{
			name:       "invalid schema",
			configJSON: []byte(`{"queueDepthThreshold": "invalid_type"}`),
			wantError:  true,
		},
		{
			name:       "empty config applies defaults",
			configJSON: []byte(`{}`),
			wantError:  false,
		},
		{
			name:       "invalid queue depth",
			configJSON: []byte(`{"queueDepthThreshold": 0}`),
			wantError:  true,
		},
		{
			name:       "invalid kv cache high",
			configJSON: []byte(`{"kvCacheUtilThreshold": 1.5}`),
			wantError:  true,
		},
		{
			name:       "invalid kv cache low",
			configJSON: []byte(`{"kvCacheUtilThreshold": 0.0}`),
			wantError:  true,
		},
		{
			name:       "invalid metrics staleness",
			configJSON: []byte(`{"metricsStalenessThreshold": "0s"}`),
			wantError:  true,
		},
		{
			name:       "invalid headroom",
			configJSON: []byte(`{"headroom": -0.5}`),
			wantError:  true,
		},
		{
			name:       "high headroom warning",
			configJSON: []byte(`{"headroom": 2.0}`),
			wantError:  false,
		},
		{
			name:       "valid staleness policy: ignore",
			configJSON: []byte(`{"stalenessPolicy": "ignore"}`),
			wantError:  false,
		},
		{
			name:       "valid staleness policy: saturated",
			configJSON: []byte(`{"stalenessPolicy": "saturated"}`),
			wantError:  false,
		},
		{
			name:       "invalid staleness policy",
			configJSON: []byte(`{"stalenessPolicy": "bogus"}`),
			wantError:  true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			plugin, err := UtilizationDetectorFactory("test-util-detector", fwkplugin.StrictDecoder(tc.configJSON), fwkplugin.NewEppHandle(t.Context(), func() []types.NamespacedName { return nil }))
			if tc.wantError {
				require.Error(t, err, "Expected initialization to fail on invalid configuration")
				require.Nil(t, plugin, "Plugin must be nil when initialization fails")
			} else {
				require.NoError(t, err, "Expected initialization to succeed with valid configuration")
				require.NotNil(t, plugin, "Plugin must not be nil on success")
			}
		})
	}
}

func TestBuildConfigDefaultsStalenessPolicy(t *testing.T) {
	t.Parallel()

	cfg, err := buildConfig(&apiConfig{})
	require.NoError(t, err)
	require.Equal(t, StalenessSaturated, cfg.StalenessPolicy)
}

// TestDetector_TypedName provides structural assurance that initialization assigns proper types.
func TestDetector_TypedName(t *testing.T) {
	t.Parallel()
	plugin, err := UtilizationDetectorFactory("test-plugin", fwkplugin.StrictDecoder([]byte(`{}`)), fwkplugin.NewEppHandle(
		t.Context(), func() []types.NamespacedName { return nil }))
	require.NoError(t, err, "Plugin initialization should succeed")
	require.Equal(t, "test-plugin", plugin.TypedName().Name,
		"TypedName must match the name provided during initialization")
	require.Equal(t, "utilization-detector", plugin.TypedName().Type,
		"TypedName.Type must be exactly 'utilization-detector'")
}

func TestDetector_Saturation(t *testing.T) {
	t.Parallel()

	baseTime := time.Now()

	// Config: Queue=5, KV=0.9
	config := &Config{
		QueueDepthThreshold:       5,
		KVCacheUtilThreshold:      0.90,
		MetricsStalenessThreshold: time.Hour,
		StalenessPolicy:           StalenessSaturated,
	}

	tests := []struct {
		name           string
		pods           []fwkdl.Endpoint
		wantSaturation float64
	}{
		{
			name:           "No candidate pods",
			pods:           []fwkdl.Endpoint{},
			wantSaturation: 1.0, // An empty pool remains saturated.
		},
		{
			name: "Single pod with good capacity",
			pods: []fwkdl.Endpoint{
				// Q=2/5 (0.4). KV=0.5/0.9 (0.555...).
				// Max(0.4, 0.555...) = 0.555...
				makePodMetric("pod1", 2, 0.5, baseTime),
			},
			wantSaturation: 0.5 / 0.9,
		},
		{
			name: "Single pod with stale metrics",
			pods: []fwkdl.Endpoint{
				// Stale = 1.0
				makePodMetric("pod1", 1, 0.1, baseTime.Add(-2*time.Hour)),
			},
			wantSaturation: 1.0,
		},
		{
			name: "Single pod with high queue depth",
			pods: []fwkdl.Endpoint{
				// Q=10/5 (2.0). KV=0.1/0.9 (0.11).
				// Max(2.0, 0.11) = 2.0
				makePodMetric("pod1", 10, 0.1, baseTime),
			},
			wantSaturation: 2.0,
		},
		{
			name: "Single pod with high KV cache utilization",
			pods: []fwkdl.Endpoint{
				// Q=1/5 (0.2). KV=0.95/0.90 (1.055...).
				// Max(0.2, 1.055...) = 1.055...
				makePodMetric("pod1", 1, 0.95, baseTime),
			},
			wantSaturation: 0.95 / 0.90,
		},
		{
			name: "Single pod with nil metrics",
			pods: []fwkdl.Endpoint{
				fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
					ID: types.NamespacedName{Name: "pod1", Namespace: "ns1"},
				}, nil),
			},
			wantSaturation: 1.0,
		},
		{
			name: "Multiple pods, all good capacity",
			pods: []fwkdl.Endpoint{
				// Pod1: Q=1/5(0.2), KV=0.1/0.9(0.11). Max=0.2.
				makePodMetric("pod1", 1, 0.1, baseTime),
				// Pod2: Q=0/5(0.0), KV=0.2/0.9(0.22). Max=0.22...
				makePodMetric("pod2", 0, 0.2, baseTime),
			},
			// Avg(0.2, 0.222...) = 0.2111...
			wantSaturation: (0.2 + (0.2 / 0.9)) / 2.0,
		},
		{
			name: "Multiple pods, one good, one stale",
			pods: []fwkdl.Endpoint{
				// Pod1 (Good): Q=1/5(0.2), KV=0.1/0.9(0.11). Max=0.2.
				makePodMetric("pod1", 1, 0.1, baseTime),
				// Pod2 (Stale): 1.0.
				makePodMetric("pod2", 0, 0.2, baseTime.Add(-3*time.Hour)),
			},
			// Avg(0.2, 1.0) = 0.6
			wantSaturation: 0.6,
		},
		{
			name: "Multiple pods, one good, one bad (high queue)",
			pods: []fwkdl.Endpoint{
				// Pod1 (Good): Max=0.2.
				makePodMetric("pod1", 1, 0.1, baseTime),
				// Pod2 (Bad): Q=15/5(3.0). Max=3.0.
				makePodMetric("pod2", 15, 0.2, baseTime),
			},
			// Avg(0.2, 3.0) = 1.6
			wantSaturation: 1.6,
		},
		{
			name: "Multiple pods, all bad capacity",
			pods: []fwkdl.Endpoint{
				// Pod1 (Stale): 1.0
				makePodMetric("pod1", 1, 0.1, baseTime.Add(-2*time.Hour)),
				// Pod2 (High Q): 20/5 = 4.0
				makePodMetric("pod2", 20, 0.2, baseTime),
				// Pod3 (High KV): 0.99/0.90 = 1.1
				makePodMetric("pod3", 1, 0.99, baseTime),
			},
			// Avg(1.0, 4.0, 1.1) = 6.1 / 3 = 2.033...
			wantSaturation: (1.0 + 4.0 + 1.1) / 3.0,
		},
		{
			name: "Queue depth exactly at threshold",
			pods: []fwkdl.Endpoint{
				// Q=5/5(1.0). KV=Low.
				// Max=1.0
				makePodMetric("pod1", 5, 0.1, baseTime),
			},
			wantSaturation: 1.0,
		},
		{
			name: "Metrics age just over staleness threshold",
			pods: []fwkdl.Endpoint{
				makePodMetric("pod1", 1, 0.1, baseTime.Add(-time.Hour-time.Millisecond)),
			},
			wantSaturation: 1.0,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			detector := NewDetector("test-detector", *config, logr.Discard())

			got := detector.Saturation(context.Background(), tc.pods)
			require.InDelta(t, tc.wantSaturation, got, 1e-4, "Saturation mismatch")
		})
	}
}

func TestDetector_SaturationIgnorePolicy(t *testing.T) {
	t.Parallel()

	baseTime := time.Now()

	// Config: Queue=5, KV=0.9
	config := &Config{
		QueueDepthThreshold:       5,
		KVCacheUtilThreshold:      0.90,
		MetricsStalenessThreshold: time.Hour,
		StalenessPolicy:           StalenessIgnore,
	}

	tests := []struct {
		name           string
		pods           []fwkdl.Endpoint
		wantSaturation float64
	}{
		{
			name:           "No candidate pods",
			pods:           []fwkdl.Endpoint{},
			wantSaturation: 1.0, // Fail closed
		},
		{
			name: "Single pod with good capacity",
			pods: []fwkdl.Endpoint{
				makePodMetric("pod1", 2, 0.5, baseTime),
			},
			wantSaturation: 0.5 / 0.9,
		},
		{
			name: "Single stale pod excluded; all-stale pool scores 0.0",
			pods: []fwkdl.Endpoint{
				makePodMetric("pod1", 1, 0.1, baseTime.Add(-2*time.Hour)),
			},
			wantSaturation: 0.0,
		},
		{
			name: "Single pod with nil metrics scores zero",
			pods: []fwkdl.Endpoint{
				fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
					ID: types.NamespacedName{Name: "pod1", Namespace: "ns1"},
				}, nil),
			},
			wantSaturation: 0.0,
		},
		{
			name: "Multiple pods, one good, one stale",
			pods: []fwkdl.Endpoint{
				makePodMetric("pod1", 1, 0.1, baseTime),
				makePodMetric("pod2", 0, 0.2, baseTime.Add(-3*time.Hour)),
			},
			wantSaturation: 0.2,
		},
		{
			name: "All pods stale",
			pods: []fwkdl.Endpoint{
				makePodMetric("pod1", 1, 0.1, baseTime.Add(-2*time.Hour)),
				makePodMetric("pod2", 1, 0.1, baseTime.Add(-2*time.Hour)),
			},
			wantSaturation: 0.0,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			detector := NewDetector("test-detector", *config, logr.Discard())

			got := detector.Saturation(context.Background(), tc.pods)
			require.InDelta(t, tc.wantSaturation, got, 1e-4, "Saturation mismatch")
		})
	}
}

// withInFlightLoad attaches the InFlightLoad attribute an inflight-load-producer
// would inject, under the key the detector reads for a default (unnamed)
// producer.
func withInFlightLoad(e fwkdl.Endpoint, requests int64) fwkdl.Endpoint {
	e.GetAttributes().Put(attrconcurrency.InFlightLoadDataKey, &attrconcurrency.InFlightLoad{Requests: requests})
	return e
}

func TestDetector_Saturation_ScrapeLagCredit(t *testing.T) {
	t.Parallel()

	baseTime := time.Now()
	// Queue=3 so the credit maps cleanly: a credit of 3 == +1.0 qRatio.
	config := &Config{
		QueueDepthThreshold:       3,
		KVCacheUtilThreshold:      1.0,
		MetricsStalenessThreshold: 100 * time.Millisecond,
	}
	detector := NewDetector("test-detector", *config, logr.Discard())
	ctx := context.Background()

	// pod builds a single fresh endpoint with a settable scraped waiting/running
	// split and a low fixed KV term, so the queue term drives the score.
	pod := func(waiting, running int) fwkdl.Endpoint {
		meta := &fwkdl.EndpointMetadata{
			ID: types.NamespacedName{Name: "pod1", Namespace: "ns1"},
		}
		metrics := fwkdl.NewMetrics()
		metrics.WaitingQueueSize = waiting
		metrics.RunningRequestsSize = running
		metrics.KVCacheUsagePercent = 0.1
		metrics.UpdateTime = baseTime
		return fwkdl.NewEndpoint(meta, metrics)
	}

	// No InFlightLoad attribute: falls back to scraped queue depth. KV=0.1 wins.
	noAttr := []fwkdl.Endpoint{pod(0, 0)}
	require.InDelta(t, 0.1, detector.Saturation(ctx, noAttr), 1e-4,
		"no in-flight attribute -> scraped queue depth only")

	// In-flight tracks 3 requests the scrape has not reflected (waiting+running=0):
	// credit 3 -> qRatio (0+3)/3 = 1.0 > KV(0.1).
	lag := []fwkdl.Endpoint{withInFlightLoad(pod(0, 0), 3)}
	require.InDelta(t, 1.0, detector.Saturation(ctx, lag), 1e-4,
		"3 in-flight unobserved -> qRatio 1.0")

	// Scrape has caught up: waiting+running already accounts for all in-flight, so
	// the credit floors at 0 and the term is the measured queue depth (2/3).
	caughtUp := []fwkdl.Endpoint{withInFlightLoad(pod(2, 1), 3)}
	require.InDelta(t, 2.0/3.0, detector.Saturation(ctx, caughtUp), 1e-4,
		"scrape reflects all in-flight -> credit 0, measured queue depth")

	// Running requests are not double-counted: in-flight 4, scrape shows 1 waiting +
	// 2 running, so only 1 request is unobserved -> qRatio (1+1)/3.
	partial := []fwkdl.Endpoint{withInFlightLoad(pod(1, 2), 4)}
	require.InDelta(t, 2.0/3.0, detector.Saturation(ctx, partial), 1e-4,
		"only unobserved in-flight credited, running not double-counted")
}

func TestDetector_Saturation_DispatchReservation(t *testing.T) {
	t.Parallel()

	detector := NewDetector("test-detector", Config{
		QueueDepthThreshold:       4,
		KVCacheUtilThreshold:      1.0,
		MetricsStalenessThreshold: time.Minute,
	}, logr.Discard())
	ctx := context.Background()
	pod := func(name string) fwkdl.Endpoint {
		metrics := fwkdl.NewMetrics()
		metrics.UpdateTime = time.Now()
		return fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Name: name, Namespace: "ns1"}}, metrics)
	}
	pool := []fwkdl.Endpoint{pod("pod1"), pod("pod2")}
	require.False(t, detector.ReserveDispatch(""))
	require.False(t, detector.ReleaseDispatch(""))
	require.InDelta(t, 0.0, detector.Saturation(ctx, pool), 1e-4)

	require.True(t, detector.ReserveDispatch("a"))
	require.False(t, detector.ReserveDispatch("a"), "a duplicate reservation is counted once")
	require.True(t, detector.ReserveDispatch("b"))
	require.False(t, detector.ReleaseDispatch("unknown"))
	// Two released requests against two endpoints with a queue threshold of 4 each.
	require.InDelta(t, 0.25, detector.Saturation(ctx, pool), 1e-4)

	require.True(t, detector.ReleaseDispatch("a"))
	require.False(t, detector.ReleaseDispatch("a"), "a duplicate release is a no-op")
	require.InDelta(t, 0.125, detector.Saturation(ctx, pool), 1e-4)
}

func TestDetector_Saturation_DispatchReservationSteadyPlacement(t *testing.T) {
	t.Parallel()

	d := NewDetector("test-detector", Config{
		QueueDepthThreshold:       4,
		KVCacheUtilThreshold:      1,
		MetricsStalenessThreshold: time.Minute,
	}, logr.Discard())
	now := time.Now()
	pool := []fwkdl.Endpoint{makePodMetric("pod1", 0, 0, now), makePodMetric("pod2", 0, 0, now)}
	ctx := t.Context()

	for i := range 9 {
		require.True(t, d.ReserveDispatch(strconv.Itoa(i)))
	}
	require.Equal(t, 1.125, d.Saturation(ctx, pool), "nine requests released before any placement count in full")

	// Each placement leaves eight requests awaiting placement, and flow control releases one more.
	// After 64 placements their average is 8 * (1 - (15/16)^64) = 7.87, so seven of the nine no longer count.
	for i := range 64 {
		require.True(t, d.ReleaseDispatch(strconv.Itoa(i)))
		require.True(t, d.ReserveDispatch(strconv.Itoa(i+9)))
	}
	require.Equal(t, 0.25, d.Saturation(ctx, pool), "a steady stream of placements counts only above its average")

	for i := range 6 {
		require.True(t, d.ReserveDispatch("surge-"+strconv.Itoa(i)))
	}
	require.Equal(t, 1.0, d.Saturation(ctx, pool), "six more requests released at once fill both endpoints")
}

func TestDetector_Saturation_DispatchReservationAfterPause(t *testing.T) {
	t.Parallel()
	synctest.Test(t, func(t *testing.T) {
		d := NewDetector("test-detector", Config{
			QueueDepthThreshold:       4,
			KVCacheUtilThreshold:      1,
			MetricsStalenessThreshold: time.Second,
		}, logr.Discard())
		ctx := t.Context()
		pool := func() []fwkdl.Endpoint {
			now := time.Now()
			return []fwkdl.Endpoint{makePodMetric("pod1", 0, 0, now), makePodMetric("pod2", 0, 0, now)}
		}

		// A stream keeps eight requests in placement for 64 placements and then drains.
		for i := range 8 {
			require.True(t, d.ReserveDispatch(strconv.Itoa(i)))
		}
		for i := range 64 {
			require.True(t, d.ReleaseDispatch(strconv.Itoa(i)))
			require.True(t, d.ReserveDispatch(strconv.Itoa(i+8)))
		}
		for i := range 8 {
			require.True(t, d.ReleaseDispatch(strconv.Itoa(i+64)))
		}

		time.Sleep(500 * time.Millisecond)
		for i := range 8 {
			require.True(t, d.ReserveDispatch("short-"+strconv.Itoa(i)))
		}
		// The drain leaves an average of 5.39, so five of the eight do not count.
		require.Equal(t, 0.375, d.Saturation(ctx, pool()), "a pause shorter than the staleness threshold keeps the average")

		time.Sleep(1500 * time.Millisecond)
		require.True(t, d.ReserveDispatch("short-8"))
		require.Equal(t, 0.5, d.Saturation(ctx, pool()), "slow placements keep the average while requests await placement")

		for i := range 9 {
			require.True(t, d.ReleaseDispatch("short-"+strconv.Itoa(i)))
		}
		time.Sleep(1500 * time.Millisecond)
		now := time.Now()
		full := []fwkdl.Endpoint{makePodMetric("pod1", 4, 0, now), makePodMetric("pod2", 4, 0, now)}
		require.Equal(t, 1.0, d.Saturation(ctx, full), "full engine queues hold dispatch")
		for i := range 8 {
			require.True(t, d.ReserveDispatch("held-"+strconv.Itoa(i)))
		}
		// The average is now 4.59, so four of the eight do not count.
		require.Equal(t, 0.5, d.Saturation(ctx, pool()), "a pause held by the saturation gate keeps the average")

		for i := range 8 {
			require.True(t, d.ReleaseDispatch("held-"+strconv.Itoa(i)))
		}
		time.Sleep(1500 * time.Millisecond)
		for i := range 8 {
			require.True(t, d.ReserveDispatch("long-"+strconv.Itoa(i)))
		}
		require.Equal(t, 1.0, d.Saturation(ctx, pool()), "after none has been held for the staleness threshold, a burst counts in full")
	})
}

func TestDetector_Saturation_DispatchReservationAfterHoldWithoutFreshMetrics(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		name string
		// endpoints is how many endpoints, all last scraped before the pause, the pool holds during it.
		endpoints int
	}{
		{"all_metrics_stale", 2},
		{"empty_pool", 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			synctest.Test(t, func(t *testing.T) {
				d := NewDetector("test-detector", Config{
					QueueDepthThreshold:       4,
					KVCacheUtilThreshold:      1,
					MetricsStalenessThreshold: time.Second,
					StalenessPolicy:           StalenessSaturated,
				}, logr.Discard())
				ctx := t.Context()
				pool := func() []fwkdl.Endpoint {
					now := time.Now()
					return []fwkdl.Endpoint{makePodMetric("pod1", 0, 0, now), makePodMetric("pod2", 0, 0, now)}
				}

				// A stream keeps eight requests in placement for 64 placements and then drains,
				// which leaves an average of 5.39.
				for i := range 8 {
					require.True(t, d.ReserveDispatch(strconv.Itoa(i)))
				}
				for i := range 64 {
					require.True(t, d.ReleaseDispatch(strconv.Itoa(i)))
					require.True(t, d.ReserveDispatch(strconv.Itoa(i+8)))
				}
				for i := range 8 {
					require.True(t, d.ReleaseDispatch(strconv.Itoa(i+64)))
				}

				held := pool()[:tc.endpoints]
				time.Sleep(1500 * time.Millisecond)
				require.Equal(t, 1.0, d.Saturation(ctx, held), "a pool with no fresh endpoint holds dispatch")
				for i := range 8 {
					require.True(t, d.ReserveDispatch("burst-"+strconv.Itoa(i)))
				}
				require.Equal(t, 1.0, d.Saturation(ctx, pool()), "a hold that read no engine restarts the average")
			})
		})
	}
}

func TestDetector_Saturation_DispatchReservationQueueAndKV(t *testing.T) {
	t.Parallel()

	d := NewDetector("test-detector", Config{
		QueueDepthThreshold:       4,
		KVCacheUtilThreshold:      1,
		MetricsStalenessThreshold: time.Minute,
	}, logr.Discard())
	now := time.Now()
	pool := []fwkdl.Endpoint{makePodMetric("kv", 0, 0.75, now), makePodMetric("busy-queue", 4, 0, now)}
	require.True(t, d.ReserveDispatch("a"))
	require.Equal(t, 0.75, d.Saturation(t.Context(), pool[:1]), "one queue unit fits under the measured KV score")

	require.True(t, d.ReserveDispatch("b"))
	require.True(t, d.ReserveDispatch("c"))
	require.Equal(t, 0.875, d.Saturation(t.Context(), pool), "three unplaced requests can fit on the KV-limited endpoint")
	require.True(t, d.ReserveDispatch("d"))
	require.Equal(t, 1.0, d.Saturation(t.Context(), pool), "eight measured and reserved queue units fill this two-endpoint pool")
}

func TestDetector_Saturation_DispatchReservationAtQueueCapacity(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		name               string
		threshold, pending int
		queues             [4]int
		kv                 [4]float64
	}{
		{"one_waiting_and_19_pending_fill_four_endpoints", 5, 19, [4]int{0, 0, 1, 0}, [4]float64{0.72, 0.72, 0.72, 0.72}},
		{"six_pending_fill_only_eligible_endpoint", 6, 6, [4]int{5, 0, 5, 0}, [4]float64{0.8, 0.8, 0.8, 0}},
		{"ten_waiting_on_filtered_endpoints_and_two_pending_fill_the_pool", 3, 2, [4]int{3, 4, 3, 0}, [4]float64{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := NewDetector("util", Config{
				QueueDepthThreshold: tc.threshold, KVCacheUtilThreshold: 0.8, MetricsStalenessThreshold: time.Minute,
			}, logr.Discard())
			pool := make([]fwkdl.Endpoint, len(tc.queues))
			for i, queue := range tc.queues {
				pool[i] = makePodMetric(strconv.Itoa(i), queue, tc.kv[i], time.Now())
			}
			for i := range tc.pending {
				require.True(t, d.ReserveDispatch(strconv.Itoa(i)))
			}
			require.Equal(t, 1.0, d.Saturation(t.Context(), pool), "a score below the ceiling allows another dispatch")
		})
	}
}

func TestDetector_Saturation_DispatchReservationFilteredEndpoints(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		name         string
		kv, headroom float64
		otherQueue   int
		wantTargets  int
		wantScore    float64
	}{
		{"kv_at_hard_limit", 0.5, 0, 0, 1, 1},
		{"kv_within_headroom", 0.75, 1.5, 0, 2, 0.75},
		{"kv_at_physical_limit", 1, 1.5, 0, 1, 1.5},
		{"all_filtered_falls_back_to_both_endpoints", 0.5, 0, 1, 2, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := NewDetector("util", Config{
				QueueDepthThreshold: 1, KVCacheUtilThreshold: 0.5, Headroom: tc.headroom,
				MetricsStalenessThreshold: time.Minute,
			}, logr.Discard())
			now := time.Now()
			pool := []fwkdl.Endpoint{makePodMetric("kv", 0, tc.kv, now), makePodMetric("queue", tc.otherQueue, 0, now)}
			targets := []fwksched.Endpoint{
				fwksched.NewEndpoint(pool[0].GetMetadata(), pool[0].GetMetrics(), nil),
				fwksched.NewEndpoint(pool[1].GetMetadata(), pool[1].GetMetrics(), nil),
			}
			require.Len(t, d.Filter(t.Context(), nil, targets), tc.wantTargets)
			require.True(t, d.ReserveDispatch("r"))
			require.Equal(t, tc.wantScore, d.Saturation(t.Context(), pool))
		})
	}
}

func TestDetector_Saturation_DispatchReservationHandoff(t *testing.T) {
	t.Parallel()

	d := NewDetector("test-detector", Config{
		QueueDepthThreshold:       1,
		KVCacheUtilThreshold:      1,
		MetricsStalenessThreshold: time.Minute,
	}, logr.Discard())
	require.True(t, d.ReserveDispatch("a"))
	pod := makePodMetric("pod", 0, 0, time.Now())
	pool := []fwkdl.Endpoint{pod}
	// Finish PreRequest after the endpoint read has sampled the old in-flight count.
	pod.GetAttributes().Put(attrconcurrency.InFlightLoadDataKey, &fwkdl.DynamicAttribute{Get: func() fwkdl.Cloneable {
		withInFlightLoad(pod, 1)
		require.True(t, d.ReleaseDispatch("a"))
		return &attrconcurrency.InFlightLoad{}
	}})
	require.Equal(t, 1.0, d.Saturation(t.Context(), pool), "the handoff must preserve the last occupied slot")
	require.Equal(t, 1.0, d.Saturation(t.Context(), pool), "the next evaluation observes the published load")
}

func TestDetector_Saturation_DispatchReservationStaleEndpoints(t *testing.T) {
	t.Parallel()

	now := time.Now()
	stale := makePodMetric("stale", 0, 0, now.Add(-time.Hour))
	fresh := makePodMetric("fresh", 0, 0.75, now)
	for _, tc := range []struct {
		policy          StalenessPolicy
		mixed, allStale float64
	}{
		{StalenessSaturated, 0.875, 1},
		{StalenessIgnore, 0.75, 0},
	} {
		t.Run(string(tc.policy), func(t *testing.T) {
			d := NewDetector("test-detector", Config{
				QueueDepthThreshold:       4,
				KVCacheUtilThreshold:      1,
				MetricsStalenessThreshold: time.Minute,
				StalenessPolicy:           tc.policy,
			}, logr.Discard())
			require.True(t, d.ReserveDispatch("a"))
			require.Equal(t, tc.mixed, d.Saturation(t.Context(), []fwkdl.Endpoint{fresh, stale}))
			require.Equal(t, tc.allStale, d.Saturation(t.Context(), []fwkdl.Endpoint{stale}))
		})
	}
}

func TestDetector_Filter(t *testing.T) {
	t.Parallel()

	baseTime := time.Now()

	config := &Config{
		QueueDepthThreshold:       5,
		KVCacheUtilThreshold:      0.80,
		MetricsStalenessThreshold: time.Hour,
		Headroom:                  0.2, // 20% burst
	}

	// Limits: Q = 5 * 1.2 = 6.0, KV = 0.8 * 1.2 = 0.96

	tests := []struct {
		name      string
		endpoints []fwksched.Endpoint
		reserve   bool
		wantLen   int
	}{
		{
			name: "All pass - under thresholds",
			endpoints: []fwksched.Endpoint{
				makeSchedulingEndpoint("pod1", 1, 0.1, baseTime),
				makeSchedulingEndpoint("pod2", 4, 0.7, baseTime),
			},
			wantLen: 2,
		},
		{
			name: "unplaced_request_keeps_both_candidates",
			endpoints: []fwksched.Endpoint{
				makeSchedulingEndpoint("one-unit-left", 5, 0, baseTime),
				makeSchedulingEndpoint("empty", 0, 0, baseTime),
			},
			reserve: true,
			wantLen: 2,
		},
		{
			name: "Pass - at threshold but under burst",
			endpoints: []fwksched.Endpoint{
				makeSchedulingEndpoint("pod1", 5, 0.8, baseTime),
			},
			wantLen: 1,
		},
		{
			name: "Pass - in headroom burst",
			endpoints: []fwksched.Endpoint{
				// Q=5.5 (< 6.0). KV=0.9 (< 0.96).
				makeSchedulingEndpoint("pod1", 5, 0.9, baseTime),
			},
			wantLen: 1,
		},
		{
			name: "Filtered - exceeds queue burst",
			endpoints: []fwksched.Endpoint{
				// Pod1 (Over): Q=10/5=2.0.
				makeSchedulingEndpoint("pod1", 7, 0.1, baseTime),
				// Pod2 (OK): Q=1/5=0.2.
				makeSchedulingEndpoint("pod2", 1, 0.1, baseTime),
			},
			wantLen: 1,
		},
		{
			name: "Filtered - exceeds KV burst",
			endpoints: []fwksched.Endpoint{
				// Pod1 (Over): KV=0.97/0.9=1.07...
				makeSchedulingEndpoint("pod1", 1, 0.97, baseTime),
				// Pod2 (OK): KV=0.5/0.9=0.55...
				makeSchedulingEndpoint("pod2", 1, 0.5, baseTime),
			},
			wantLen: 1,
		},
		{
			name: "Filtered - in-flight credit exceeds queue burst",
			endpoints: []fwksched.Endpoint{
				// Pod1 (Over): scraped Q=1 but 10 in flight -> Q=10.
				func() fwksched.Endpoint {
					e := makeSchedulingEndpoint("pod1", 1, 0.1, baseTime)
					e.Put(attrconcurrency.InFlightLoadDataKey, &attrconcurrency.InFlightLoad{Requests: 10})
					return e
				}(),
				// Pod2 (OK): Q=1, no in-flight attribute.
				makeSchedulingEndpoint("pod2", 1, 0.1, baseTime),
			},
			wantLen: 1,
		},
		{
			name: "Pass - all stale (Fail open at pool level)",
			endpoints: []fwksched.Endpoint{
				makeSchedulingEndpoint("pod1", 1, 0.1, baseTime.Add(-2*time.Hour)),
				makeSchedulingEndpoint("pod2", 1, 0.1, baseTime.Add(-2*time.Hour)),
			},
			wantLen: 2,
		},
		{
			name: "Pass - all saturated (Fail open at pool level)",
			endpoints: []fwksched.Endpoint{
				makeSchedulingEndpoint("pod1", 10, 0.1, baseTime),
				makeSchedulingEndpoint("pod2", 1, 0.99, baseTime),
			},
			wantLen: 2,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			detector := NewDetector("test-detector", *config, logr.Discard())
			if tc.reserve {
				require.True(t, detector.ReserveDispatch("placing"))
			}
			got := detector.Filter(context.Background(), nil, tc.endpoints)
			require.Len(t, got, tc.wantLen)
		})
	}
}

func TestDetector_Filter_KVLimitCappedAtOne(t *testing.T) {
	t.Parallel()

	// Uncapped KV limit is 0.9 * 1.2 = 1.08, above any reachable usage.
	config := Config{
		QueueDepthThreshold:       5,
		KVCacheUtilThreshold:      0.9,
		MetricsStalenessThreshold: time.Hour,
		Headroom:                  0.2,
	}
	now := time.Now()
	full := makeSchedulingEndpoint("full", 1, 1.0, now)
	healthy := makeSchedulingEndpoint("healthy", 1, 0.5, now)

	detector := NewDetector("test-detector", config, logr.Discard())
	got := detector.Filter(context.Background(), nil, []fwksched.Endpoint{full, healthy})
	require.Equal(t, []fwksched.Endpoint{healthy}, got)
}

func TestDetector_Filter_QueueLimitExact(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name      string
		threshold int
		headroom  float64
		queued    int
		wantKept  bool
	}{
		{name: "at_limit_exact_product", threshold: 5, headroom: 0.2, queued: 6, wantKept: false},
		{name: "at_limit_product_rounds_up_50", threshold: 50, headroom: 0.1, queued: 55, wantKept: false},
		{name: "at_limit_product_rounds_up_100", threshold: 100, headroom: 0.1, queued: 110, wantKept: false},
		{name: "below_limit_product_rounds_up", threshold: 100, headroom: 0.1, queued: 109, wantKept: true},
		{name: "below_fractional_limit", threshold: 12, headroom: 0.2, queued: 14, wantKept: true},
		{name: "above_fractional_limit", threshold: 12, headroom: 0.2, queued: 15, wantKept: false},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			config := Config{
				QueueDepthThreshold:       tc.threshold,
				KVCacheUtilThreshold:      0.8,
				MetricsStalenessThreshold: time.Hour,
				Headroom:                  tc.headroom,
			}
			now := time.Now()
			endpoint := makeSchedulingEndpoint("endpoint", tc.queued, 0.1, now)
			idle := makeSchedulingEndpoint("idle", 0, 0.1, now)

			detector := NewDetector("test-detector", config, logr.Discard())
			got := detector.Filter(context.Background(), nil, []fwksched.Endpoint{endpoint, idle})
			want := []fwksched.Endpoint{idle}
			if tc.wantKept {
				want = []fwksched.Endpoint{endpoint, idle}
			}
			require.Equal(t, want, got)
		})
	}
}

// staleGaugeValue reads the llm_d_epp_flow_control_stale_endpoints series for the given detector
// and stage. It returns -1 when the series is absent.
func staleGaugeValue(t *testing.T, detectorName, stage string) float64 {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	for _, f := range families {
		if f.GetName() != "llm_d_epp_flow_control_stale_endpoints" {
			continue
		}
		for _, m := range f.GetMetric() {
			var gotDetector, gotStage string
			for _, l := range m.GetLabel() {
				switch l.GetName() {
				case "detector":
					gotDetector = l.GetValue()
				case "stage":
					gotStage = l.GetValue()
				}
			}
			if gotDetector == detectorName && gotStage == stage {
				return m.GetGauge().GetValue()
			}
		}
	}
	return -1 // Series absent.
}

// TestDetector_StaleEndpointObservability verifies that Saturation records the stale-endpoint
// gauge (keyed by detector name) and that the stale-metrics log is time-bounded.
func TestDetector_StaleEndpointObservability(t *testing.T) {
	t.Parallel()

	eppmetrics.Register()

	// A wide staleness threshold keeps fresh pods deterministically fresh on slow CI machines;
	// the stale pod is stamped far past the threshold.
	config := Config{
		QueueDepthThreshold:       5,
		KVCacheUtilThreshold:      0.90,
		MetricsStalenessThreshold: time.Hour,
	}
	// A unique detector name isolates this test's gauge series from parallel tests.
	detectorName := "stale-observability-test"
	detector := NewDetector(detectorName, config, logr.Discard())

	baseTime := time.Now()
	pods := []fwkdl.Endpoint{
		makePodMetric("fresh", 1, 0.1, baseTime),
		makePodMetric("stale", 1, 0.1, baseTime.Add(-2*time.Hour)),
		fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID: types.NamespacedName{Name: "nil-metrics", Namespace: "ns1"},
		}, nil),
	}

	detector.Saturation(context.Background(), pods)
	require.Equal(t, 2.0, staleGaugeValue(t, detectorName, ""), "stale and nil-metrics endpoints should both be counted")
	firstWarn := detector.lastStaleWarnNanos.Load()
	require.NotZero(t, firstWarn, "first stale observation should record a log timestamp")

	// A second observation within staleWarnInterval must not log again.
	detector.Saturation(context.Background(), pods)
	require.Equal(t, firstWarn, detector.lastStaleWarnNanos.Load(),
		"stale-metrics logging must be time-bounded, not per evaluation")

	// An empty candidate list has no stale endpoints; the gauge must not stay pinned at its last
	// value, or an empty-pool stall reads as a metrics collection failure.
	detector.Saturation(context.Background(), []fwkdl.Endpoint{})
	require.Equal(t, 0.0, staleGaugeValue(t, detectorName, ""), "gauge should read zero for an empty candidate list")

	// Re-observe staleness, then confirm fresh metrics clear it.
	detector.Saturation(context.Background(), pods)
	require.Equal(t, 2.0, staleGaugeValue(t, detectorName, ""), "staleness should be re-observed after the empty list")
	detector.Saturation(context.Background(), []fwkdl.Endpoint{makePodMetric("fresh", 1, 0.1, time.Now())})
	require.Equal(t, 0.0, staleGaugeValue(t, detectorName, ""), "gauge should return to zero when staleness clears")
}

// TestDetector_StaleEndpointObservabilityPerStage verifies that the stale-endpoints gauge is
// labeled by the pipeline stage named in ctx (flowcontrol.WithSaturationStage), so a decode
// evaluation does not clobber a prefill evaluation's reading in the same dispatch cycle.
func TestDetector_StaleEndpointObservabilityPerStage(t *testing.T) {
	t.Parallel()

	eppmetrics.Register()

	config := Config{
		QueueDepthThreshold:       5,
		KVCacheUtilThreshold:      0.90,
		MetricsStalenessThreshold: time.Hour,
	}
	detectorName := "stale-per-stage-test"
	detector := NewDetector(detectorName, config, logr.Discard())

	baseTime := time.Now()
	prefillPods := []fwkdl.Endpoint{
		makePodMetric("prefill-fresh", 1, 0.1, baseTime),
		makePodMetric("prefill-stale", 1, 0.1, baseTime.Add(-2*time.Hour)),
	}
	decodePods := []fwkdl.Endpoint{
		makePodMetric("decode-fresh", 1, 0.1, baseTime),
	}

	prefillCtx := flowcontrol.WithSaturationStage(context.Background(), flowcontrol.SaturationStagePrefill)
	decodeCtx := flowcontrol.WithSaturationStage(context.Background(), flowcontrol.SaturationStageDecode)

	detector.Saturation(prefillCtx, prefillPods)
	require.Equal(t, 1.0, staleGaugeValue(t, detectorName, flowcontrol.SaturationStagePrefill),
		"prefill stage should record its own stale count")

	// Evaluating decode (with no stale endpoints) must not clobber the prefill reading recorded
	// moments earlier in the same dispatch cycle.
	detector.Saturation(decodeCtx, decodePods)
	require.Equal(t, 0.0, staleGaugeValue(t, detectorName, flowcontrol.SaturationStageDecode),
		"decode stage should record its own stale count")
	require.Equal(t, 1.0, staleGaugeValue(t, detectorName, flowcontrol.SaturationStagePrefill),
		"decode's evaluation must not overwrite the prefill stage's series")

	// An unpartitioned evaluation (no stage in ctx) uses the empty stage label and leaves the
	// per-stage series untouched.
	detector.Saturation(context.Background(), append(append([]fwkdl.Endpoint{}, prefillPods...), decodePods...))
	require.Equal(t, 1.0, staleGaugeValue(t, detectorName, ""), "unpartitioned evaluation uses the empty stage label")
	require.Equal(t, 1.0, staleGaugeValue(t, detectorName, flowcontrol.SaturationStagePrefill),
		"unpartitioned evaluation must not overwrite the prefill stage's series")
	require.Equal(t, 0.0, staleGaugeValue(t, detectorName, flowcontrol.SaturationStageDecode),
		"unpartitioned evaluation must not overwrite the decode stage's series")
}

func TestDetector_StaleEndpointObservabilityIgnore(t *testing.T) {
	t.Parallel()

	eppmetrics.Register()
	detectorName := "stale-observability-ignore-test"
	detector := NewDetector(detectorName, Config{
		QueueDepthThreshold:       5,
		KVCacheUtilThreshold:      0.90,
		MetricsStalenessThreshold: time.Hour,
		StalenessPolicy:           StalenessIgnore,
	}, logr.Discard())

	detector.Saturation(context.Background(), []fwkdl.Endpoint{
		makePodMetric("stale", 1, 0.1, time.Now().Add(-2*time.Hour)),
	})

	require.Equal(t, 1.0, staleGaugeValue(t, detectorName, ""),
		"the stale endpoint gauge must record under the ignore policy too")
}

// warnCountingSink records how many Info messages mention the staleness warning.
type warnCountingSink struct {
	warnings int
}

func (s *warnCountingSink) Init(logr.RuntimeInfo)          {}
func (s *warnCountingSink) Enabled(int) bool               { return true }
func (s *warnCountingSink) Error(error, string, ...any)    {}
func (s *warnCountingSink) WithValues(...any) logr.LogSink { return s }
func (s *warnCountingSink) WithName(string) logr.LogSink   { return s }

func (s *warnCountingSink) Info(_ int, msg string, _ ...any) {
	if strings.Contains(msg, "refresh-metrics-interval exceeds metricsStalenessThreshold") {
		s.warnings++
	}
}

// TestUtilizationDetectorFactory_StalenessWarning verifies the factory warns
// only when the data-layer polling cadence exceeds the staleness threshold.
func TestUtilizationDetectorFactory_StalenessWarning(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name            string
		refreshInterval time.Duration
		wantWarnings    int
	}{
		{"interval exceeds threshold", DefaultMetricsStalenessThreshold + time.Second, 1},
		{"interval equals threshold", DefaultMetricsStalenessThreshold, 0},
		{"interval below threshold", DefaultMetricsStalenessThreshold - time.Millisecond, 0},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			sink := &warnCountingSink{}
			ctx := log.IntoContext(context.Background(), logr.New(sink))
			handle := fwkplugin.NewEppHandle(ctx, nil, fwkplugin.WithRefreshMetricsInterval(tc.refreshInterval))

			_, err := UtilizationDetectorFactory("test", nil, handle)
			require.NoError(t, err)
			require.Equal(t, tc.wantWarnings, sink.warnings)
		})
	}
}

func TestDetector_ConcurrentDispatchReservations(t *testing.T) {
	t.Parallel()

	d := NewDetector("test-detector", Config{
		QueueDepthThreshold:       1,
		KVCacheUtilThreshold:      1,
		MetricsStalenessThreshold: time.Minute,
	}, logr.Discard())
	pool := []fwkdl.Endpoint{makePodMetric("pod", 0, 0, time.Now())}
	ctx := t.Context()
	require.True(t, d.ReserveDispatch("stable"))

	var wg sync.WaitGroup
	start := make(chan struct{})
	for range 8 {
		wg.Go(func() {
			<-start
			for range 32 {
				d.ReserveDispatch("shared")
				if score := d.Saturation(ctx, pool); score < 1 || score > 2 {
					t.Errorf("saturation = %v, want [1, 2]", score)
					return
				}
				d.ReleaseDispatch("shared")
			}
		})
	}
	close(start)
	wg.Wait()

	require.False(t, d.ReleaseDispatch("shared"))
	require.Equal(t, 1.0, d.Saturation(ctx, pool))
	require.True(t, d.ReleaseDispatch("stable"))
	require.Zero(t, d.Saturation(ctx, pool))
}
