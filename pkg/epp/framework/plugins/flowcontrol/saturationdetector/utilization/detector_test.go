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
	"encoding/json"
	"fmt"
	"math"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr"
	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/log"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrenginecapacity "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/enginecapacity"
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
		{
			name:       "valid_staleness_policy_hold",
			configJSON: []byte(`{"stalenessPolicy": "hold", "stalenessHoldDuration": "10s"}`),
			wantError:  false,
		},
		{
			name:       "invalid_hold_duration",
			configJSON: []byte(`{"stalenessPolicy": "hold", "stalenessHoldDuration": "0s"}`),
			wantError:  true,
		},
		{
			name:       "hold_duration_without_the_hold_policy",
			configJSON: []byte(`{"stalenessPolicy": "saturated", "stalenessHoldDuration": "10s"}`),
			wantError:  true,
		},
		{
			name:       "hold_duration_with_the_default_policy",
			configJSON: []byte(`{"stalenessHoldDuration": "10s"}`),
			wantError:  false,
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
	require.Equal(t, StalenessHold, cfg.StalenessPolicy)
	require.Equal(t, 5*time.Second, cfg.StalenessHoldDuration)

	cfg, err = buildConfig(&apiConfig{StalenessPolicy: ptr.To(StalenessSaturated)})
	require.NoError(t, err)
	require.Zero(t, cfg.StalenessHoldDuration)
}

// With kvCacheUtilThreshold unset, an endpoint's KV cache term is its KV cache usage over 0.95 and
// the filter's KV cache limit is 0.95.
func TestUtilizationDetectorFactory_DefaultKVCacheUtilThreshold(t *testing.T) {
	t.Parallel()

	plugin, err := UtilizationDetectorFactory("test-util-detector",
		fwkplugin.StrictDecoder([]byte(`{"metricsStalenessThreshold": "1h"}`)),
		fwkplugin.NewEppHandle(t.Context(), func() []types.NamespacedName { return nil }))
	require.NoError(t, err)
	detector, ok := plugin.(*Detector)
	require.True(t, ok)
	now := time.Now()

	saturation := detector.Saturation(t.Context(), []fwkdl.Endpoint{makePodMetric("pod1", 0, 0.95, now)})
	require.InDelta(t, 1.0, saturation, 1e-9)

	almostFull := makeSchedulingEndpoint("almost-full", 0, 0.94, now)
	full := makeSchedulingEndpoint("full", 0, 0.95, now)
	got := detector.Filter(t.Context(), nil, []fwksched.Endpoint{almostFull, full})
	require.Equal(t, []fwksched.Endpoint{almostFull}, got)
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

func TestDetector_SaturationHoldPolicy(t *testing.T) {
	t.Parallel()

	// Config: Queue=5, KV=1.0, stale after 1h, held until 3h.
	config := Config{
		QueueDepthThreshold:       5,
		KVCacheUtilThreshold:      1.0,
		MetricsStalenessThreshold: time.Hour,
		StalenessPolicy:           StalenessHold,
		StalenessHoldDuration:     2 * time.Hour,
	}
	now := time.Now()
	fresh, held, expired := now, now.Add(-2*time.Hour), now.Add(-4*time.Hour)
	noMetrics := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Name: "pod", Namespace: "ns1"}}, nil)

	for _, tc := range []struct {
		name           string
		pods           []fwkdl.Endpoint
		wantSaturation float64
	}{
		{name: "held_with_room", pods: []fwkdl.Endpoint{makePodMetric("pod1", 2, 0.1, held)}, wantSaturation: 0.4},
		{name: "held_and_full", pods: []fwkdl.Endpoint{makePodMetric("pod1", 5, 0.1, held)}, wantSaturation: 1.0},
		{name: "held_counts_requests_sent_since", pods: []fwkdl.Endpoint{withInFlightLoad(makePodMetric("pod1", 2, 0.1, held), 5)}, wantSaturation: 1.0},
		{name: "full_held_next_to_an_idle_fresh_one", pods: []fwkdl.Endpoint{makePodMetric("pod1", 5, 0.1, held), makePodMetric("pod2", 0, 0.2, fresh)}, wantSaturation: 0.2},
		{name: "idle_held_next_to_a_full_fresh_one", pods: []fwkdl.Endpoint{makePodMetric("pod1", 0, 0, held), makePodMetric("pod2", 5, 0.1, fresh)}, wantSaturation: 1.0},
		{name: "two_held_are_averaged", pods: []fwkdl.Endpoint{makePodMetric("pod1", 5, 0.1, held), makePodMetric("pod2", 0, 0.2, held)}, wantSaturation: 0.6},
		{name: "expired_is_excluded", pods: []fwkdl.Endpoint{makePodMetric("pod1", 5, 0.1, expired), makePodMetric("pod2", 0, 0.2, fresh)}, wantSaturation: 0.2},
		{name: "all_expired", pods: []fwkdl.Endpoint{makePodMetric("pod1", 5, 0.1, expired)}, wantSaturation: 0},
		{name: "never_scraped", pods: []fwkdl.Endpoint{makePodMetric("pod1", 0, 0, time.Time{})}, wantSaturation: 0},
		{name: "no_metrics", pods: []fwkdl.Endpoint{noMetrics}, wantSaturation: 0},
		{name: "no_candidates", wantSaturation: 1.0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			detector := NewDetector("test-detector", config, logr.Discard())
			require.InDelta(t, tc.wantSaturation, detector.Saturation(t.Context(), tc.pods), 1e-9)
		})
	}
}

// saturationTermLogger returns a logger and the lines the detector logs through it about the terms
// of a saturation at or above 1.0, decoded from JSON.
func saturationTermLogger() (logr.Logger, *[]map[string]any) {
	lines := &[]map[string]any{}
	logger := funcr.NewJSON(func(obj string) {
		var line map[string]any
		if json.Unmarshal([]byte(obj), &line) == nil && line["msg"] == "Saturation is at or above 1.0" {
			*lines = append(*lines, line)
		}
	}, funcr.Options{Verbosity: logutil.DEFAULT})
	return logger, lines
}

func TestDetector_Saturation_LogsTerms(t *testing.T) {
	t.Parallel()

	now := time.Now()
	stale := now.Add(-2 * time.Hour)
	// growing returns an endpoint with a KV cache of 100 blocks of 16 tokens whose running
	// requests are projected to take growthTokens more.
	growing := func(name string, queueDepth int, kvUsage float64, growthTokens int64) fwkdl.Endpoint {
		e := makePodMetric(name, queueDepth, kvUsage, now)
		e.GetMetrics().CacheBlockSize = 16
		e.GetMetrics().CacheNumBlocks = 100
		e.GetAttributes().Put(attrconcurrency.InFlightLoadDataKey, &attrconcurrency.InFlightLoad{KVGrowthTokens: growthTokens})
		return e
	}

	tests := []struct {
		name            string
		policy          StalenessPolicy
		pods            []fwkdl.Endpoint
		pending         int
		wantSaturation  float64
		wantQueue       float64
		wantKV          float64
		wantProjected   float64
		wantStale       float64
		wantAtQueue     int
		wantAtKV        int
		wantAtProjected int
	}{
		{
			name: "kv_cache_at_threshold_with_empty_queues", policy: StalenessSaturated,
			pods:           []fwkdl.Endpoint{makePodMetric("a", 0, 0.8, now), makePodMetric("b", 0, 0.8, now)},
			wantSaturation: 1.0, wantKV: 1.0, wantAtKV: 2,
		},
		{
			name: "queue_depth_at_threshold_with_low_kv_cache", policy: StalenessSaturated,
			pods:           []fwkdl.Endpoint{makePodMetric("a", 5, 0.1, now), makePodMetric("b", 5, 0.1, now)},
			wantSaturation: 1.0, wantQueue: 1.0, wantAtQueue: 2,
		},
		{
			// This pool and the next have the same saturation and the same split between the two
			// terms. Only the queue depth reaches its threshold here and only the KV cache there.
			name: "queue_depth_at_threshold_on_one_endpoint", policy: StalenessSaturated,
			pods: []fwkdl.Endpoint{
				makePodMetric("a", 8, 0, now),
				makePodMetric("b", 4, 0.66, now),
				makePodMetric("c", 4, 0.67, now),
				makePodMetric("d", 4, 0.67, now),
			},
			wantSaturation: 1.025, wantQueue: 0.4, wantKV: 0.625, wantAtQueue: 1,
		},
		{
			name: "kv_cache_at_threshold_on_two_endpoints", policy: StalenessSaturated,
			pods: []fwkdl.Endpoint{
				makePodMetric("a", 4, 0, now),
				makePodMetric("b", 4, 0, now),
				makePodMetric("c", 0, 1.0, now),
				makePodMetric("d", 0, 1.0, now),
			},
			wantSaturation: 1.025, wantQueue: 0.4, wantKV: 0.625, wantAtKV: 2,
		},
		{
			name: "equal_terms_count_toward_queue_depth", policy: StalenessSaturated,
			pods:           []fwkdl.Endpoint{makePodMetric("a", 5, 0.8, now)},
			wantSaturation: 1.0, wantQueue: 1.0, wantAtQueue: 1, wantAtKV: 1,
		},
		{
			name: "kv_cache_larger_with_queue_depth_at_threshold", policy: StalenessSaturated,
			pods:           []fwkdl.Endpoint{makePodMetric("a", 6, 1.0, now)},
			wantSaturation: 1.25, wantKV: 1.25, wantAtQueue: 1, wantAtKV: 1,
		},
		{
			// The projected usage is 0.5 + 1000/1600 on a and 0.5 + 600/1600 on b, above the queue
			// term 4/5 on a and the KV cache term 0.5/0.8 on both. c is stale and out of the average.
			name: "projected_kv_cache_larger_than_both_terms", policy: StalenessIgnore,
			pods: []fwkdl.Endpoint{
				growing("a", 4, 0.5, 1000),
				growing("b", 0, 0.5, 600),
				makePodMetric("c", 9, 0.9, stale),
			},
			wantSaturation: 1.0, wantProjected: 1.0, wantAtProjected: 1,
		},
		{
			// The projected usage 0.8 + 320/1600 equals the KV cache term 0.8/0.8.
			name: "projected_kv_cache_equal_to_kv_cache_counts_toward_kv_cache", policy: StalenessSaturated,
			pods:           []fwkdl.Endpoint{growing("a", 0, 0.8, 320)},
			wantSaturation: 1.0, wantKV: 1.0, wantAtKV: 1, wantAtProjected: 1,
		},
		{
			name: "three_equal_terms_count_toward_queue_depth", policy: StalenessSaturated,
			pods:           []fwkdl.Endpoint{growing("a", 5, 0.8, 320)},
			wantSaturation: 1.0, wantQueue: 1.0, wantAtQueue: 1, wantAtKV: 1, wantAtProjected: 1,
		},
		{
			name: "stale_endpoints_scored_saturated", policy: StalenessSaturated,
			pods: []fwkdl.Endpoint{
				makePodMetric("a", 6, 0.1, now),
				makePodMetric("b", 8, 0.1, now),
				makePodMetric("c", 9, 0.9, stale),
				makePodMetric("d", 9, 0.9, stale),
			},
			wantSaturation: 1.2, wantQueue: 0.7, wantStale: 0.5, wantAtQueue: 2,
		},
		{
			// Filter excludes b at its KV threshold, so both pending dispatches join a's queue.
			name: "pending_dispatches_count_toward_queue_depth", policy: StalenessSaturated,
			pods:           []fwkdl.Endpoint{makePodMetric("a", 4, 0, now), makePodMetric("b", 0, 0.8, now)},
			pending:        2,
			wantSaturation: 1.1, wantQueue: 0.6, wantKV: 0.5, wantAtKV: 1,
		},
		{
			name: "stale_endpoint_ignored", policy: StalenessIgnore,
			pods: []fwkdl.Endpoint{
				makePodMetric("a", 6, 0.1, now),
				makePodMetric("b", 0, 0.88, now),
				makePodMetric("c", 9, 0.9, stale),
			},
			wantSaturation: 1.15, wantQueue: 0.6, wantKV: 0.55, wantAtQueue: 1, wantAtKV: 1,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			logger, lines := saturationTermLogger()
			detector := NewDetector("test-detector", Config{
				QueueDepthThreshold:       5,
				KVCacheUtilThreshold:      0.8,
				MetricsStalenessThreshold: time.Hour,
				StalenessPolicy:           tc.policy,
			}, logger)
			for i := range tc.pending {
				require.True(t, detector.ReserveDispatch(strconv.Itoa(i)))
			}

			require.InDelta(t, tc.wantSaturation, detector.Saturation(t.Context(), tc.pods), 1e-9)
			require.Len(t, *lines, 1)
			line := (*lines)[0]
			require.InDelta(t, tc.wantSaturation, line["saturation"], 1e-9)
			require.InDelta(t, tc.wantQueue, line["queueDepth"], 1e-9)
			require.InDelta(t, tc.wantKV, line["kvCache"], 1e-9)
			require.InDelta(t, tc.wantProjected, line["projectedKVCache"], 1e-9)
			require.InDelta(t, tc.wantStale, line["staleMetrics"], 1e-9)
			require.InDelta(t, len(tc.pods), line["endpoints"], 0)
			require.InDelta(t, tc.wantAtQueue, line["endpointsAtQueueDepthThreshold"], 0)
			require.InDelta(t, tc.wantAtKV, line["endpointsAtKVCacheThreshold"], 0)
			require.InDelta(t, tc.wantAtProjected, line["endpointsAtProjectedKVCacheCapacity"], 0)
		})
	}
}

func TestDetector_Saturation_TermsNotLogged(t *testing.T) {
	t.Parallel()

	now := time.Now()

	tests := []struct {
		name   string
		policy StalenessPolicy
		pods   []fwkdl.Endpoint
	}{
		{
			// max(0.8, 0.2) and max(0.4, 0.85) average 0.825.
			name: "below_one", policy: StalenessSaturated,
			pods: []fwkdl.Endpoint{makePodMetric("a", 4, 0.16, now), makePodMetric("b", 2, 0.68, now)},
		},
		{name: "no_candidates", policy: StalenessSaturated},
		{
			name: "all_stale_ignored", policy: StalenessIgnore,
			pods: []fwkdl.Endpoint{makePodMetric("a", 9, 0.9, now.Add(-2*time.Hour))},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			logger, lines := saturationTermLogger()
			detector := NewDetector("test-detector", Config{
				QueueDepthThreshold:       5,
				KVCacheUtilThreshold:      0.8,
				MetricsStalenessThreshold: time.Hour,
				StalenessPolicy:           tc.policy,
			}, logger)

			detector.Saturation(t.Context(), tc.pods)
			require.Empty(t, *lines)
		})
	}
}

func TestDetector_Saturation_TermLogRateLimitedPerStage(t *testing.T) {
	t.Parallel()

	synctest.Test(t, func(t *testing.T) {
		logger, lines := saturationTermLogger()
		detector := NewDetector("test-detector", Config{
			QueueDepthThreshold:       5,
			KVCacheUtilThreshold:      0.8,
			MetricsStalenessThreshold: time.Hour,
		}, logger)
		pods := []fwkdl.Endpoint{makePodMetric("a", 0, 0.88, time.Now())}
		decodeCtx := flowcontrol.WithSaturationStage(t.Context(), flowcontrol.SaturationStageDecode)
		prefillCtx := flowcontrol.WithSaturationStage(t.Context(), flowcontrol.SaturationStagePrefill)

		detector.Saturation(decodeCtx, pods)
		detector.Saturation(decodeCtx, pods)
		require.Len(t, *lines, 1, "the second decode evaluation falls inside the log interval")
		require.Equal(t, flowcontrol.SaturationStageDecode, (*lines)[0]["stage"])

		detector.Saturation(prefillCtx, pods)
		detector.Saturation(t.Context(), pods)
		require.Len(t, *lines, 3, "each stage has its own interval")
		require.Equal(t, flowcontrol.SaturationStagePrefill, (*lines)[1]["stage"])
		require.Equal(t, "", (*lines)[2]["stage"])

		time.Sleep(29 * time.Second)
		detector.Saturation(decodeCtx, pods)
		require.Len(t, *lines, 3, "the decode interval has not elapsed")

		time.Sleep(time.Second)
		detector.Saturation(decodeCtx, pods)
		require.Len(t, *lines, 4, "the decode interval has elapsed")
		require.Equal(t, flowcontrol.SaturationStageDecode, (*lines)[3]["stage"])
	})
}

func TestDetector_Saturation_TermCountsUseConfiguredThresholds(t *testing.T) {
	t.Parallel()

	logger, lines := saturationTermLogger()
	detector := NewDetector("test-detector", Config{
		QueueDepthThreshold:       10,
		KVCacheUtilThreshold:      0.9,
		MetricsStalenessThreshold: time.Hour,
	}, logger)
	now := time.Now()
	pods := []fwkdl.Endpoint{makePodMetric("a", 12, 0.85, now), makePodMetric("b", 6, 0.9, now)}

	require.InDelta(t, 1.1, detector.Saturation(t.Context(), pods), 1e-9)
	require.Len(t, *lines, 1)
	require.InDelta(t, 1, (*lines)[0]["endpointsAtQueueDepthThreshold"], 0)
	require.InDelta(t, 1, (*lines)[0]["endpointsAtKVCacheThreshold"], 0)
}

// verbositySink wraps a LogSink and enables the levels up to a verbosity the test changes.
type verbositySink struct {
	logr.LogSink
	verbosity *atomic.Int32
}

func (s verbositySink) Enabled(level int) bool { return level <= int(s.verbosity.Load()) }

func (s verbositySink) WithName(name string) logr.LogSink {
	return verbositySink{LogSink: s.LogSink.WithName(name), verbosity: s.verbosity}
}

func (s verbositySink) WithValues(keysAndValues ...any) logr.LogSink {
	return verbositySink{LogSink: s.LogSink.WithValues(keysAndValues...), verbosity: s.verbosity}
}

// An evaluation whose line is not enabled leaves the log interval open, so the first evaluation
// after the verbosity is raised logs.
func TestDetector_Saturation_TermLogDisabledKeepsInterval(t *testing.T) {
	t.Parallel()

	logger, lines := saturationTermLogger()
	var verbosity atomic.Int32
	verbosity.Store(logutil.DEFAULT - 1)
	detector := NewDetector("test-detector", Config{
		QueueDepthThreshold:       5,
		KVCacheUtilThreshold:      0.8,
		MetricsStalenessThreshold: time.Hour,
	}, logr.New(verbositySink{LogSink: logger.GetSink(), verbosity: &verbosity}))
	pods := []fwkdl.Endpoint{makePodMetric("a", 0, 0.88, time.Now())}

	require.InDelta(t, 1.1, detector.Saturation(t.Context(), pods), 1e-9)
	require.Empty(t, *lines)

	verbosity.Store(logutil.DEFAULT)
	detector.Saturation(t.Context(), pods)
	require.Len(t, *lines, 1)
}

// withInFlightLoad attaches the InFlightLoad attribute an inflight-load-producer
// would inject, under the key the detector reads for a default (unnamed)
// producer.
func withInFlightLoad(e fwkdl.Endpoint, requests int64) fwkdl.Endpoint {
	e.GetAttributes().Put(attrconcurrency.InFlightLoadDataKey, &attrconcurrency.InFlightLoad{Requests: requests})
	return e
}

// withKVGrowth gives the endpoint a KV cache of 100 blocks of 16 tokens and attaches the growth
// an inflight-load-producer would project for it.
func withKVGrowth(e fwksched.Endpoint, tokens int64) fwksched.Endpoint {
	e.GetMetrics().CacheBlockSize = 16
	e.GetMetrics().CacheNumBlocks = 100
	e.Put(attrconcurrency.InFlightLoadDataKey, &attrconcurrency.InFlightLoad{KVGrowthTokens: tokens})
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

func TestDetector_Saturation_KVGrowth(t *testing.T) {
	t.Parallel()

	baseTime := time.Now()
	detector := NewDetector("test-detector", Config{
		QueueDepthThreshold:       5,
		KVCacheUtilThreshold:      0.8,
		MetricsStalenessThreshold: time.Hour,
	}, logr.Discard())

	// Each endpoint is half full and the scrape shows both requests its InFlightLoad tracks, so
	// the queue term is zero and the measured KV term is 0.5 / 0.8.
	tests := []struct {
		name      string
		blockSize int
		numBlocks int
		load      attrconcurrency.InFlightLoad
		want      float64
	}{
		{
			name:      "no_growth_published",
			blockSize: 16, numBlocks: 100,
			load: attrconcurrency.InFlightLoad{Requests: 2, Tokens: 400},
			want: 0.625,
		},
		{
			// 0.5 + 100/1600 = 0.5625 is below the measured term.
			name:      "projection_below_measured_term",
			blockSize: 16, numBlocks: 100,
			load: attrconcurrency.InFlightLoad{Requests: 2, KVGrowthTokens: 100},
			want: 0.625,
		},
		{
			// 0.5 + 600/1600. The in-flight tokens are not added.
			name:      "projection_above_measured_term",
			blockSize: 16, numBlocks: 100,
			load: attrconcurrency.InFlightLoad{Requests: 2, Tokens: 400, KVGrowthTokens: 600},
			want: 0.875,
		},
		{
			// 0.5 + 900/1600.
			name:      "projection_above_capacity",
			blockSize: 16, numBlocks: 100,
			load: attrconcurrency.InFlightLoad{Requests: 2, KVGrowthTokens: 900},
			want: 1.0625,
		},
		{
			name:      "no_block_count",
			blockSize: 16, numBlocks: 0,
			load: attrconcurrency.InFlightLoad{Requests: 2, KVGrowthTokens: 900},
			want: 0.625,
		},
		{
			name:      "no_block_size",
			blockSize: 0, numBlocks: 100,
			load: attrconcurrency.InFlightLoad{Requests: 2, KVGrowthTokens: 900},
			want: 0.625,
		},
		{
			name:      "negative_block_size_and_count",
			blockSize: -16, numBlocks: -100,
			load: attrconcurrency.InFlightLoad{Requests: 2, KVGrowthTokens: 900},
			want: 0.625,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			metrics := fwkdl.NewMetrics()
			metrics.RunningRequestsSize = 2
			metrics.KVCacheUsagePercent = 0.5
			metrics.CacheBlockSize = tc.blockSize
			metrics.CacheNumBlocks = tc.numBlocks
			metrics.UpdateTime = baseTime
			e := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Name: "pod1", Namespace: "ns1"}}, metrics)
			e.GetAttributes().Put(attrconcurrency.InFlightLoadDataKey, &tc.load)
			require.InDelta(t, tc.want, detector.Saturation(t.Context(), []fwkdl.Endpoint{e}), 1e-9)
		})
	}
}

func TestDetector_Saturation_KVGrowthWithoutCapacityIsLogged(t *testing.T) {
	t.Parallel()

	sink := &warnCountingSink{match: "reports no KV cache capacity"}
	detector := NewDetector("test-detector", Config{
		QueueDepthThreshold:       5,
		KVCacheUtilThreshold:      0.8,
		MetricsStalenessThreshold: time.Hour,
	}, logr.New(sink))

	pod := func(numBlocks int, growth int64) []fwkdl.Endpoint {
		e := makePodMetric("pod1", 0, 0.5, time.Now())
		e.GetMetrics().CacheBlockSize = 16
		e.GetMetrics().CacheNumBlocks = numBlocks
		e.GetAttributes().Put(attrconcurrency.InFlightLoadDataKey, &attrconcurrency.InFlightLoad{KVGrowthTokens: growth})
		return []fwkdl.Endpoint{e}
	}

	detector.Saturation(t.Context(), pod(100, 900))
	require.Zero(t, sink.warnings, "no log while the projection is applied")
	detector.Saturation(t.Context(), pod(0, 0))
	require.Zero(t, sink.warnings, "no log while no growth is projected")
	for range 2 {
		detector.Saturation(t.Context(), pod(0, 900))
	}
	require.Equal(t, 1, sink.warnings, "the second evaluation falls inside the log interval")
}

func TestDetector_Saturation_DispatchReservation(t *testing.T) {
	t.Parallel()

	detector := NewDetector("test-detector", Config{
		QueueDepthThreshold:       4,
		KVCacheUtilThreshold:      1.0,
		MetricsStalenessThreshold: time.Minute,
	}, logr.Discard())
	ctx := t.Context()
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

func TestDetector_DispatchReservationsDoNotAllocate(t *testing.T) {
	d := NewDetector("test-detector", Config{
		QueueDepthThreshold:       4,
		KVCacheUtilThreshold:      1.0,
		MetricsStalenessThreshold: time.Minute,
	}, logr.Discard())
	// Each dispatched request has its own ID. AllocsPerRun calls the function once before the
	// measured runs, which allocates the map.
	const runs = 100
	ids := make([]string, runs+1)
	for i := range ids {
		ids[i] = strconv.Itoa(i)
	}
	next := 0
	require.Zero(t, testing.AllocsPerRun(runs, func() {
		d.ReserveDispatch(ids[next])
		d.ReleaseDispatch(ids[next])
		next++
	}))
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

func TestDetector_Saturation_DispatchReservationProjectedKV(t *testing.T) {
	t.Parallel()

	d := NewDetector("util", Config{
		QueueDepthThreshold: 5, KVCacheUtilThreshold: 1, MetricsStalenessThreshold: time.Minute,
	}, logr.Discard())
	now := time.Now()
	// growing uses half of its 1,600-token KV cache and its running requests are projected to take
	// 1,120 tokens more, so its projected usage is 1.2 and Filter excludes it.
	growing := makePodMetric("growing", 0, 0.5, now)
	growing.GetMetrics().CacheBlockSize = 16
	growing.GetMetrics().CacheNumBlocks = 100
	growing.GetAttributes().Put(attrconcurrency.InFlightLoadDataKey, &attrconcurrency.InFlightLoad{KVGrowthTokens: 1120})
	pool := []fwkdl.Endpoint{growing, makePodMetric("queue", 4, 0, now)}
	targets := []fwksched.Endpoint{
		fwksched.NewEndpoint(pool[0].GetMetadata(), pool[0].GetMetrics(), pool[0].GetAttributes()),
		fwksched.NewEndpoint(pool[1].GetMetadata(), pool[1].GetMetrics(), nil),
	}
	require.Len(t, d.Filter(t.Context(), nil, targets), 1)
	require.InDelta(t, 1.0, d.Saturation(t.Context(), pool), 1e-9)

	require.True(t, d.ReserveDispatch("r"))
	require.InDelta(t, 1.1, d.Saturation(t.Context(), pool), 1e-9,
		"the unplaced request joins the only queue Filter keeps")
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

			for _, id := range []string{"b", "c", "d"} {
				require.True(t, d.ReserveDispatch(id))
			}
			require.Equal(t, 1.0, d.Saturation(t.Context(), []fwkdl.Endpoint{fresh, stale}),
				"four unplaced requests fill the fresh endpoint's queue under either policy")
		})
	}
}

type fakePeers struct {
	dispatching uint64
	current     bool
}

func (f *fakePeers) QueuedRequests(int) (uint64, bool)   { return 0, f.current }
func (f *fakePeers) DispatchingRequests() (uint64, bool) { return f.dispatching, f.current }
func (f *fakePeers) SyncInterval() time.Duration         { return 20 * time.Millisecond }

var _ flowcontrol.PeerDemand = &fakePeers{}

func newDetectorWithLocalReservations(queueDepthThreshold, local int) *Detector {
	d := NewDetector("test-detector", Config{
		QueueDepthThreshold:       queueDepthThreshold,
		KVCacheUtilThreshold:      1,
		MetricsStalenessThreshold: time.Minute,
	}, logr.Discard())
	for i := range local {
		d.ReserveDispatch(strconv.Itoa(i))
	}
	return d
}

func TestDetector_Saturation_DispatchReservationHeldEndpoints(t *testing.T) {
	t.Parallel()

	now := time.Now()
	held, expired := now.Add(-2*time.Hour), now.Add(-4*time.Hour)
	for _, tc := range []struct {
		name    string
		pods    []fwkdl.Endpoint
		pending int
		want    float64
	}{
		{
			// Filter returns every endpoint, so the pending requests can join the held queue.
			name: "only_held_endpoints", pending: 2, want: 0.8,
			pods: []fwkdl.Endpoint{makePodMetric("held", 2, 0.1, held)},
		},
		{
			// Next to a fresh endpoint the held one is out of the average: three pending requests on
			// the one queue of five.
			name: "held_endpoint_next_to_a_fresh_one", pending: 3, want: 0.6,
			pods: []fwkdl.Endpoint{makePodMetric("held", 0, 0.6, held), makePodMetric("fresh", 0, 0, now)},
		},
		{
			name: "expired_endpoint_is_out_of_the_average", pending: 2, want: 0.6,
			pods: []fwkdl.Endpoint{makePodMetric("expired", 5, 0.9, expired), makePodMetric("fresh", 1, 0, now)},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			d := NewDetector("util", Config{
				QueueDepthThreshold: 5, KVCacheUtilThreshold: 1, MetricsStalenessThreshold: time.Hour,
				StalenessPolicy: StalenessHold, StalenessHoldDuration: 2 * time.Hour,
			}, logr.Discard())
			for i := range tc.pending {
				require.True(t, d.ReserveDispatch(strconv.Itoa(i)))
			}
			require.InDelta(t, tc.want, d.Saturation(t.Context(), tc.pods), 1e-9)
		})
	}
}

func TestDetector_Saturation_PeerDispatches(t *testing.T) {
	t.Parallel()

	// Two endpoints with empty queues, so the saturation is the pending requests over twice the
	// queue threshold.
	now := time.Now()
	pool := []fwkdl.Endpoint{makePodMetric("pod1", 0, 0, now), makePodMetric("pod2", 0, 0, now)}
	tests := []struct {
		name      string
		threshold int
		local     int
		peers     *fakePeers
		want      float64
	}{
		{name: "peer_dispatches_count_as_pending", threshold: 5, local: 2,
			peers: &fakePeers{dispatching: 3, current: true}, want: 0.5},
		{name: "peer_dispatches_count_without_local_reservations", threshold: 5,
			peers: &fakePeers{dispatching: 3, current: true}, want: 0.3},
		{name: "stale_peer_view_is_ignored", threshold: 5, local: 2,
			peers: &fakePeers{dispatching: 3}, want: 0.2},
		{name: "peer_count_above_the_queue_thresholds_saturates_without_overflowing", threshold: 5, local: 2,
			peers: &fakePeers{dispatching: math.MaxUint64, current: true}, want: 1.2},
		// Twice the threshold, once for each endpoint, is math.MaxInt + 1.
		{name: "queue_thresholds_that_overflow_int_keep_the_peer_count", threshold: math.MaxInt/2 + 1,
			peers: &fakePeers{dispatching: math.MaxUint64, current: true}, want: 1.0},
		// Twice the threshold is math.MaxInt - 1, and the two local reservations take the sum past
		// math.MaxInt.
		{name: "peer_count_added_to_local_reservations_does_not_overflow", threshold: math.MaxInt / 2, local: 2,
			peers: &fakePeers{dispatching: math.MaxUint64, current: true}, want: 1.0},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			d := newDetectorWithLocalReservations(tc.threshold, tc.local)
			d.SetPeerDemand(tc.peers)
			require.InDelta(t, tc.want, d.Saturation(t.Context(), pool), 1e-6)
		})
	}
}

func TestDetector_Saturation_NilPeerViewClearsThePeers(t *testing.T) {
	t.Parallel()

	now := time.Now()
	pool := []fwkdl.Endpoint{makePodMetric("pod1", 0, 0, now), makePodMetric("pod2", 0, 0, now)}
	d := newDetectorWithLocalReservations(5, 2)
	d.SetPeerDemand(&fakePeers{dispatching: 3, current: true})
	d.SetPeerDemand(nil)
	require.InDelta(t, 0.2, d.Saturation(t.Context(), pool), 1e-6)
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
			name: "projected_kv_usage_at_capacity",
			endpoints: []fwksched.Endpoint{
				// Pod1 (Over): KV=0.5 passes, but 0.5 + 800/1600 = 1.0.
				withKVGrowth(makeSchedulingEndpoint("pod1", 1, 0.5, baseTime), 800),
				// Pod2 (OK): KV=0.5, no projection.
				makeSchedulingEndpoint("pod2", 1, 0.5, baseTime),
			},
			wantLen: 1,
		},
		{
			name: "projected_kv_usage_below_capacity",
			endpoints: []fwksched.Endpoint{
				// Pod1 (OK): 0.5 + 799/1600 < 1.0. The 0.96 KV limit applies to the measured 0.5.
				withKVGrowth(makeSchedulingEndpoint("pod1", 1, 0.5, baseTime), 799),
				makeSchedulingEndpoint("pod2", 1, 0.5, baseTime),
			},
			wantLen: 2,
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
			got := detector.Filter(context.Background(), nil, tc.endpoints)
			require.Len(t, got, tc.wantLen)
		})
	}
}

func TestDetector_Filter_DoesNotCountDispatchReservations(t *testing.T) {
	t.Parallel()

	// The queue limit is 5 * 1.2 = 6, so an endpoint with five waiting requests passes only while
	// the reservation is left out of its queue depth.
	detector := NewDetector("test-detector", Config{
		QueueDepthThreshold:       5,
		KVCacheUtilThreshold:      0.80,
		MetricsStalenessThreshold: time.Hour,
		Headroom:                  0.2,
	}, logr.Discard())
	now := time.Now()
	endpoints := []fwksched.Endpoint{
		makeSchedulingEndpoint("one-unit-left", 5, 0, now),
		makeSchedulingEndpoint("empty", 0, 0, now),
	}
	require.True(t, detector.ReserveDispatch("placing"))
	require.Len(t, detector.Filter(t.Context(), nil, endpoints), 2)
}

func TestDetector_Filter_FailOpenCounter(t *testing.T) {
	t.Parallel()

	eppmetrics.Register()

	detectorName := "fail-open-counter-test"
	detector := NewDetector(detectorName, Config{
		QueueDepthThreshold:       5,
		KVCacheUtilThreshold:      0.80,
		MetricsStalenessThreshold: time.Hour,
	}, logr.Discard())

	now := time.Now()
	over := []fwksched.Endpoint{
		makeSchedulingEndpoint("queue-over", 10, 0.1, now),
		makeSchedulingEndpoint("kv-over", 1, 0.99, now),
	}
	stale := []fwksched.Endpoint{makeSchedulingEndpoint("stale", 1, 0.1, now.Add(-2*time.Hour))}
	mixed := append([]fwksched.Endpoint{makeSchedulingEndpoint("ok", 1, 0.1, now)}, over...)

	// Counters outlive a test run, so compare against the value at the start (-count=2).
	start := failOpenCount(t, detectorName)

	require.Len(t, detector.Filter(context.Background(), nil, mixed), 1)
	require.Empty(t, detector.Filter(context.Background(), nil, nil))
	require.Equal(t, start, failOpenCount(t, detectorName), "no fail-open when an endpoint passes or the input is empty")

	require.Len(t, detector.Filter(context.Background(), nil, over), 2)
	require.Len(t, detector.Filter(context.Background(), nil, stale), 1)
	require.Equal(t, start+2, failOpenCount(t, detectorName), "one count per call that returns its input unchanged")
}

// failOpenCount returns the fail-open counter of a detector, or 0 while the series is absent.
func failOpenCount(t *testing.T, detectorName string) float64 {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	for _, f := range families {
		if f.GetName() != "llm_d_epp_utilization_detector_filter_fail_open_total" {
			continue
		}
		for _, m := range f.GetMetric() {
			for _, l := range m.GetLabel() {
				if l.GetName() == "detector" && l.GetValue() == detectorName {
					return m.GetCounter().GetValue()
				}
			}
		}
	}
	return 0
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

// newQueueCapLogger returns a logger, and a function that returns the queue cap warnings logged to it
// so far as "<endpoint> <engine queue cap> <limit>".
func newQueueCapLogger() (logr.Logger, func() []string) {
	var warnings []string
	logger := funcr.NewJSON(func(obj string) {
		var line struct {
			Endpoint        string
			EngineQueueCap  *int64
			QueueDepthLimit float64
		}
		if json.Unmarshal([]byte(obj), &line) == nil && line.EngineQueueCap != nil {
			warnings = append(warnings, fmt.Sprintf("%s %d %v", line.Endpoint, *line.EngineQueueCap, line.QueueDepthLimit))
		}
	}, funcr.Options{})
	return logger, func() []string { return warnings }
}

// queueCapDetector returns a detector with a queue limit of 5 * (1 + headroom), and a function that
// returns its warnings so far as "<endpoint> <engine queue cap> <limit>".
func queueCapDetector(headroom float64) (*Detector, func() []string) {
	logger, warnings := newQueueCapLogger()
	detector := NewDetector("test-detector", Config{
		QueueDepthThreshold:       5,
		KVCacheUtilThreshold:      0.8,
		MetricsStalenessThreshold: time.Hour,
		Headroom:                  headroom,
	}, logger)
	return detector, warnings
}

// makeQueueCapEndpoint returns an idle endpoint whose engine caps its queue at queueCap, or has no
// known cap when queueCap is nil.
func makeQueueCapEndpoint(name string, queueCap *int64) fwksched.Endpoint {
	endpoint := makeSchedulingEndpoint(name, 0, 0.1, time.Now())
	endpoint.Put(attrenginecapacity.EngineCapacityAttributeKey,
		&attrenginecapacity.EngineCapacity{MaxNumSeqs: ptr.To[int64](1), MaxQueuedRequests: queueCap})
	return endpoint
}

func TestDetector_Filter_WarnsOnQueueCapBelowLimit(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name     string
		headroom float64
		// caps holds the engine queue cap of each endpoint, nil when it is unknown.
		caps []*int64
		want []string
	}{
		{name: "cap_below_threshold", caps: []*int64{ptr.To[int64](4)}, want: []string{"ns1/ep-0 4 5"}},
		{name: "cap_at_threshold", caps: []*int64{ptr.To[int64](5)}},
		{name: "headroom_lifts_limit_above_cap", headroom: 0.2, caps: []*int64{ptr.To[int64](5)}, want: []string{"ns1/ep-0 5 6"}},
		{name: "cap_unknown", caps: []*int64{nil}},
		{
			name: "logs_each_distinct_cap_once",
			caps: []*int64{ptr.To[int64](4), ptr.To[int64](4), ptr.To[int64](0), ptr.To[int64](4), ptr.To[int64](0)},
			want: []string{"ns1/ep-0 4 5", "ns1/ep-2 0 5"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			detector, warnings := queueCapDetector(tc.headroom)
			endpoints := make([]fwksched.Endpoint, 0, len(tc.caps))
			for i, queueCap := range tc.caps {
				endpoints = append(endpoints, makeQueueCapEndpoint(fmt.Sprintf("ep-%d", i), queueCap))
			}
			require.Equal(t, endpoints, detector.Filter(context.Background(), nil, endpoints))
			require.Equal(t, tc.want, warnings())
		})
	}
}

// TestDetector_Filter_QueueCapOfNamedExtractor reads the cap of an extractor with a name of its own.
func TestDetector_Filter_QueueCapOfNamedExtractor(t *testing.T) {
	t.Parallel()

	logger, warnings := newQueueCapLogger()
	handle := fwkplugin.NewEppHandle(log.IntoContext(t.Context(), logger), func() []types.NamespacedName { return nil })
	plugin, err := UtilizationDetectorFactory("test-detector", fwkplugin.StrictDecoder(
		[]byte(`{"engineCapacityExtractorName": "capacity", "metricsStalenessThreshold": "1h"}`)), handle)
	require.NoError(t, err)
	detector := plugin.(*Detector)
	key := attrenginecapacity.EngineCapacityAttributeKey.WithNonEmptyProducerName("capacity")
	require.Contains(t, detector.Consumes().Optional, key)

	endpoint := makeSchedulingEndpoint("ep-0", 0, 0.1, time.Now())
	endpoint.Put(key, &attrenginecapacity.EngineCapacity{MaxQueuedRequests: ptr.To[int64](4)})
	detector.Filter(t.Context(), nil, []fwksched.Endpoint{endpoint, makeQueueCapEndpoint("default-name", ptr.To[int64](3))})
	require.Equal(t, []string{"ns1/ep-0 4 5"}, warnings())
}

func TestDetector_Filter_QueueCapOfEndpointWithoutMetadata(t *testing.T) {
	t.Parallel()

	detector, warnings := queueCapDetector(0)
	endpoint := fwksched.NewEndpoint(nil, nil, nil)
	endpoint.Put(attrenginecapacity.EngineCapacityAttributeKey,
		&attrenginecapacity.EngineCapacity{MaxQueuedRequests: ptr.To[int64](4)})
	detector.Filter(context.Background(), nil, []fwksched.Endpoint{endpoint})
	require.Equal(t, []string{"/ 4 5"}, warnings())
}

// TestDetector_Filter_QueueCapCheckInterval filters the endpoints of the decode and the prefill
// profile in turn, as a P/D request does.
func TestDetector_Filter_QueueCapCheckInterval(t *testing.T) {
	t.Parallel()

	synctest.Test(t, func(t *testing.T) {
		detector, warnings := queueCapDetector(0)
		filterRequest := func(decodeCap, prefillCap int64) {
			detector.Filter(t.Context(), nil, []fwksched.Endpoint{makeQueueCapEndpoint("decode", &decodeCap)})
			time.Sleep(time.Millisecond)
			detector.Filter(t.Context(), nil, []fwksched.Endpoint{makeQueueCapEndpoint("prefill", &prefillCap)})
		}

		filterRequest(5, 4)
		require.Equal(t, []string{"ns1/prefill 4 5"}, warnings(), "the first check covers both profiles")

		time.Sleep(staleWarnInterval - 10*time.Millisecond)
		filterRequest(3, 3)
		require.Len(t, warnings(), 1, "no check is due before staleWarnInterval")

		time.Sleep(10 * time.Millisecond)
		filterRequest(5, 2)
		require.Equal(t, []string{"ns1/prefill 4 5", "ns1/prefill 2 5"}, warnings(), "the next check covers both profiles")
	})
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

func TestDetector_StaleEndpointObservabilityHold(t *testing.T) {
	t.Parallel()

	eppmetrics.Register()
	detectorName := "stale-observability-hold-test"
	detector := NewDetector(detectorName, Config{
		QueueDepthThreshold:       5,
		KVCacheUtilThreshold:      0.90,
		MetricsStalenessThreshold: time.Hour,
		StalenessPolicy:           StalenessHold,
		StalenessHoldDuration:     2 * time.Hour,
	}, logr.Discard())

	detector.Saturation(t.Context(), []fwkdl.Endpoint{
		makePodMetric("held", 1, 0.1, time.Now().Add(-2*time.Hour)),
		makePodMetric("expired", 1, 0.1, time.Now().Add(-4*time.Hour)),
	})

	require.Equal(t, 2.0, staleGaugeValue(t, detectorName, ""), "a held endpoint is stale too")
}

// warnCountingSink records how many Info messages contain match.
type warnCountingSink struct {
	match    string
	warnings int
}

func (s *warnCountingSink) Init(logr.RuntimeInfo)          {}
func (s *warnCountingSink) Enabled(int) bool               { return true }
func (s *warnCountingSink) Error(error, string, ...any)    {}
func (s *warnCountingSink) WithValues(...any) logr.LogSink { return s }
func (s *warnCountingSink) WithName(string) logr.LogSink   { return s }

func (s *warnCountingSink) Info(_ int, msg string, _ ...any) {
	if strings.Contains(msg, s.match) {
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

			sink := &warnCountingSink{match: "refresh-metrics-interval exceeds metricsStalenessThreshold"}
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

	const (
		numIDs      = 200
		contenders  = 8 // goroutines racing for each ID
		readers     = 4
		readsPerRun = 500
	)
	ctx := t.Context()
	// One endpoint with an empty queue and a queue threshold of numIDs, so the saturation is the
	// share of the IDs that hold a reservation.
	d := NewDetector("test-detector", Config{
		QueueDepthThreshold:       numIDs,
		KVCacheUtilThreshold:      1,
		MetricsStalenessThreshold: time.Minute,
	}, logr.Discard())
	pool := []fwkdl.Endpoint{makePodMetric("pod", 0, 0, time.Now())}
	id := func(i int) string { return fmt.Sprintf("req-%d", i) }

	// race runs op for every ID on each contender while readers call Saturation, and returns how
	// many op calls reported success and whether a read left [0, maxSaturation].
	race := func(op func(string) bool, ids func(int) bool, maxSaturation float64) (succeeded int64, outOfRange bool) {
		var wins atomic.Int64
		var badRead atomic.Bool
		var wg sync.WaitGroup
		start := make(chan struct{})
		for range contenders {
			wg.Go(func() {
				<-start
				for i := range numIDs {
					if ids(i) && op(id(i)) {
						wins.Add(1)
					}
				}
			})
		}
		for range readers {
			wg.Go(func() {
				<-start
				for range readsPerRun {
					if s := d.Saturation(ctx, pool); s < 0 || s > maxSaturation {
						badRead.Store(true)
					}
				}
			})
		}
		close(start)
		wg.Wait()
		return wins.Load(), badRead.Load()
	}

	reserved, outOfRange := race(d.ReserveDispatch, func(int) bool { return true }, 1)
	require.Equal(t, int64(numIDs), reserved, "each ID must be reserved exactly once")
	require.False(t, outOfRange, "Saturation left [0, 1] during reservations")
	require.InDelta(t, 1.0, d.Saturation(ctx, pool), 1e-9)

	released, outOfRange := race(d.ReleaseDispatch, func(i int) bool { return i%2 == 0 }, 1)
	require.Equal(t, int64(numIDs/2), released, "each ID must be released exactly once")
	require.False(t, outOfRange, "Saturation left [0, 1] during releases")
	require.InDelta(t, 0.5, d.Saturation(ctx, pool), 1e-9)

	// Releases and reserves of the reserved half race on the same IDs. A read counts at most the
	// numIDs/2 reservations that exist, and each of these IDs ends reserved.
	_, outOfRange = race(func(id string) bool {
		d.ReleaseDispatch(id)
		return d.ReserveDispatch(id)
	}, func(i int) bool { return i%2 == 1 }, 0.5)
	require.False(t, outOfRange, "Saturation counted a reservation twice while its ID was released and reserved again")
	require.InDelta(t, 0.5, d.Saturation(ctx, pool), 1e-9)
}

type peekSpyEndpoint struct {
	fwksched.Endpoint
	peeks map[fwkplugin.DataKey]int
}

func (s *peekSpyEndpoint) GetAttributes() fwkdl.AttributeMap             { return s }
func (s *peekSpyEndpoint) UpdateMetadata(*fwkdl.EndpointMetadata)        {}
func (s *peekSpyEndpoint) UpdateMetrics(*fwkdl.Metrics)                  {}
func (s *peekSpyEndpoint) Get(fwkplugin.DataKey) (fwkdl.Cloneable, bool) { panic("unexpected Get") }
func (s *peekSpyEndpoint) Peek(k fwkplugin.DataKey) (fwkdl.Cloneable, bool) {
	s.peeks[k]++
	return fwkdl.PeekAttribute[fwkdl.Cloneable](s.Endpoint, k)
}

func TestDetector_PeekAttributes(t *testing.T) {
	t.Parallel()
	pod := makePodMetric("ep", 0, 0.1, time.Now())
	for _, tc := range []struct {
		name      string
		load      *attrconcurrency.InFlightLoad
		capVal    *attrenginecapacity.EngineCapacity
		wantSat   float64
		wantKept  int
		wantWarns []string
	}{
		{"populated", &attrconcurrency.InFlightLoad{Requests: 5}, &attrenginecapacity.EngineCapacity{MaxNumSeqs: ptr.To[int64](1), MaxQueuedRequests: ptr.To[int64](4)}, 1.0, 1, []string{"ns1/ep 4 5"}},
		{"typed_nil", nil, nil, 0.1 / 0.8, 2, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			d, warnings := queueCapDetector(0)
			base := fwkdl.NewAttributes()
			base.Put(attrconcurrency.InFlightLoadDataKey, &fwkdl.DynamicAttribute{Get: func() fwkdl.Cloneable { return tc.load }})
			base.Put(attrenginecapacity.EngineCapacityAttributeKey, &fwkdl.DynamicAttribute{Get: func() fwkdl.Cloneable { return tc.capVal }})
			spy := &peekSpyEndpoint{Endpoint: fwksched.NewEndpointFromSnapshot(pod.GetMetadata(), pod.GetMetrics(), base), peeks: map[fwkplugin.DataKey]int{}}
			require.InDelta(t, tc.wantSat, d.Saturation(t.Context(), []fwkdl.Endpoint{spy}), 1e-9)
			require.Len(t, d.Filter(t.Context(), nil, []fwksched.Endpoint{spy, makeSchedulingEndpoint("idle", 0, 0.1, pod.GetMetrics().UpdateTime)}), tc.wantKept)
			require.Equal(t, tc.wantWarns, warnings())
			require.Equal(t, [2]int{2, 1}, [2]int{spy.peeks[attrconcurrency.InFlightLoadDataKey], spy.peeks[attrenginecapacity.EngineCapacityAttributeKey]})
		})
	}
	require.Nil(t, (&Detector{}).inFlightLoad(nil))
}
