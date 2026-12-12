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

package kvblock

import (
	"context"
	"runtime"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
)

func isolateResidencyGauges(t *testing.T) {
	t.Helper()
	// Keep the default registry bound to the original collectors.
	metrics.Register()
	keys, bytes := metrics.IndexResidentKeys, metrics.IndexResidentBytes
	metrics.IndexResidentKeys = prometheus.NewGauge(prometheus.GaugeOpts{Name: "llm_d_epp_kv_cache_index_resident_keys"})
	metrics.IndexResidentBytes = prometheus.NewGauge(prometheus.GaugeOpts{Name: "llm_d_epp_kv_cache_index_resident_bytes"})
	t.Cleanup(func() {
		metrics.IndexResidentKeys, metrics.IndexResidentBytes = keys, bytes
	})
}

func TestInMemoryResidencyMultipleIndexes(t *testing.T) {
	isolateResidencyGauges(t)
	a := newStatsTestIndex(t, 8, 2)
	b := newStatsTestIndex(t, 8, 2)
	entries := []PodEntry{{PodIdentifier: "pod-a", DeviceTier: "gpu"}}
	require.NoError(t, a.Add(t.Context(), []BlockHash{10, 11}, []BlockHash{1, 2}, entries))
	require.NoError(t, b.Add(t.Context(), []BlockHash{12}, []BlockHash{1}, entries))

	require.Equal(t, float64(3), testutil.ToFloat64(metrics.IndexResidentKeys))
	require.Equal(t, float64(a.Stats().ResidentBytes+b.Stats().ResidentBytes),
		testutil.ToFloat64(metrics.IndexResidentBytes))

	require.NoError(t, a.Add(t.Context(), []BlockHash{10, 11}, []BlockHash{1, 2}, entries))
	require.Equal(t, float64(3), testutil.ToFloat64(metrics.IndexResidentKeys))

	require.NoError(t, b.Clear(t.Context(), "pod-a"))
	require.Equal(t, float64(2), testutil.ToFloat64(metrics.IndexResidentKeys))
	require.Equal(t, float64(a.Stats().ResidentBytes+b.Stats().ResidentBytes),
		testutil.ToFloat64(metrics.IndexResidentBytes))
	b.StopReportingResidency()
	b.StopReportingResidency()
	require.Equal(t, float64(a.Stats().ResidentBytes), testutil.ToFloat64(metrics.IndexResidentBytes))
	require.NoError(t, b.Add(t.Context(), []BlockHash{13}, []BlockHash{3}, entries))
	require.Equal(t, float64(2), testutil.ToFloat64(metrics.IndexResidentKeys))
	require.Equal(t, float64(a.Stats().ResidentBytes), testutil.ToFloat64(metrics.IndexResidentBytes))
	a.StopReportingResidency()
	require.Zero(t, testutil.ToFloat64(metrics.IndexResidentKeys))
	require.Zero(t, testutil.ToFloat64(metrics.IndexResidentBytes))
}

func TestInMemoryResidencyFactoryLifetime(t *testing.T) {
	for _, tc := range []struct {
		name    string
		enabled bool
	}{
		{name: "metrics_disabled"},
		{name: "metrics_enabled", enabled: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			isolateResidencyGauges(t)
			synctest.Test(t, func(t *testing.T) {
				other := newStatsTestIndex(t, 8, 2)
				entries := []PodEntry{{PodIdentifier: "pod-a", DeviceTier: "gpu"}}
				require.NoError(t, other.Add(t.Context(), nil, []BlockHash{1}, entries))
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				index, err := NewIndex(ctx, &IndexConfig{
					InMemoryConfig: &InMemoryIndexConfig{Size: 8},
					EnableMetrics:  tc.enabled,
				})
				require.NoError(t, err)
				require.NoError(t, index.Add(ctx, nil, []BlockHash{1, 2}, entries))
				require.Equal(t, float64(3), testutil.ToFloat64(metrics.IndexResidentKeys))
				cancel()
				cancel()
				synctest.Wait()
				require.Equal(t, float64(1), testutil.ToFloat64(metrics.IndexResidentKeys))
				require.Equal(t, float64(other.Stats().ResidentBytes), testutil.ToFloat64(metrics.IndexResidentBytes))
				require.NoError(t, index.Add(t.Context(), nil, []BlockHash{3}, entries))
				require.Equal(t, float64(1), testutil.ToFloat64(metrics.IndexResidentKeys))
				require.Equal(t, float64(other.Stats().ResidentBytes), testutil.ToFloat64(metrics.IndexResidentBytes))
			})
		})
	}
}

func TestInMemoryResidencyConcurrentStop(t *testing.T) {
	isolateResidencyGauges(t)
	a := newStatsTestIndex(t, 8, 2)
	b := newStatsTestIndex(t, 8, 2)
	entries := []PodEntry{{PodIdentifier: "pod-a", DeviceTier: "gpu"}}
	require.NoError(t, a.Add(t.Context(), nil, []BlockHash{1, 2}, entries))
	require.NoError(t, b.Add(t.Context(), nil, []BlockHash{1}, entries))
	errCh := make(chan error, 4)
	start := make(chan struct{})
	var workers sync.WaitGroup
	for range 4 {
		workers.Go(func() {
			<-start
			for range 16 {
				if err := a.Add(t.Context(), nil, []BlockHash{1, 2}, entries); err != nil {
					errCh <- err
					return
				}
				if err := a.Clear(t.Context(), "pod-a"); err != nil {
					errCh <- err
					return
				}
			}
		})
	}
	for range 2 {
		workers.Go(func() {
			<-start
			a.StopReportingResidency()
		})
	}
	close(start)
	workers.Wait()
	close(errCh)
	for err := range errCh {
		require.NoError(t, err)
	}
	a.StopReportingResidency()
	require.Equal(t, float64(1), testutil.ToFloat64(metrics.IndexResidentKeys))
	require.Equal(t, float64(b.Stats().ResidentBytes), testutil.ToFloat64(metrics.IndexResidentBytes))
}

func TestInMemoryResidencyCanceledBeforeConstruction(t *testing.T) {
	isolateResidencyGauges(t)
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		index, err := NewIndex(ctx, &IndexConfig{InMemoryConfig: &InMemoryIndexConfig{Size: 8}})
		require.NoError(t, err)
		synctest.Wait()
		require.NoError(t, index.Add(t.Context(), nil, []BlockHash{1},
			[]PodEntry{{PodIdentifier: "pod-a", DeviceTier: "gpu"}}))
		require.Zero(t, testutil.ToFloat64(metrics.IndexResidentKeys))
		require.Zero(t, testutil.ToFloat64(metrics.IndexResidentBytes))
	})
}

func TestInMemoryResidencyUnreachableIndex(t *testing.T) {
	for _, tc := range []struct {
		name    string
		factory bool
	}{
		{name: "direct"},
		{name: "factory_with_live_context", factory: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			isolateResidencyGauges(t)
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			released := make(chan struct{})
			func() {
				var index Index
				var err error
				if tc.factory {
					index, err = NewIndex(ctx, &IndexConfig{InMemoryConfig: &InMemoryIndexConfig{Size: 8}})
				} else {
					index, err = NewInMemoryIndex(&InMemoryIndexConfig{Size: 8})
				}
				require.NoError(t, err)
				runtime.AddCleanup(index.(*InMemoryIndex).residency, func(done chan struct{}) {
					close(done)
				}, released)
				require.NoError(t, index.Add(t.Context(), nil, []BlockHash{1},
					[]PodEntry{{PodIdentifier: "pod-a", DeviceTier: "gpu"}}))
				require.Equal(t, float64(1), testutil.ToFloat64(metrics.IndexResidentKeys))
				runtime.KeepAlive(index)
			}()
			require.EventuallyWithT(t, func(c *assert.CollectT) {
				runtime.GC()
				assert.Zero(c, testutil.ToFloat64(metrics.IndexResidentKeys))
				assert.Zero(c, testutil.ToFloat64(metrics.IndexResidentBytes))
				select {
				case <-released:
				default:
					assert.Fail(c, "residency account remains reachable")
				}
			}, 5*time.Second, time.Millisecond)
		})
	}
}
