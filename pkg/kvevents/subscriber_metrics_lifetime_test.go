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

package kvevents //nolint:testpackage // controls the subscriber-to-worker handoff

import (
	"context"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
)

func TestSubscriberMetricsQueuedMessages(t *testing.T) {
	for _, scenario := range []string{"processed", "discarded_at_shutdown", "canceled_worker", "manager_shutdown"} {
		t.Run(scenario, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				cfg := DefaultConfig()
				cfg.Concurrency = 1
				pool, err := NewConsumerPool(cfg, &undecodableAdapter{}, &recordingConsumer{})
				require.NoError(t, err)
				defer pool.Shutdown(context.Background())
				manager := NewSubscriberManager(pool)
				defer manager.Shutdown(context.Background())
				ctx, cancel := context.WithCancel(t.Context())
				cancel()
				pod := t.Name()
				require.NoError(t, manager.EnsureSubscriber(ctx, pod, "", "unused", "", "", true))
				synctest.Wait()
				subscriber := manager.subscribers[pod].subscriber
				subscriber.addTask(t.Context(), "kv@", 1, []byte{1})
				subscriber.addTask(t.Context(), "kv@", 2, []byte{2})
				metrics.MessagesReceived.WithLabelValues(pod).Add(2)
				if scenario == "manager_shutdown" {
					manager.Shutdown(t.Context())
				} else {
					require.True(t, manager.RemoveSubscriber(t.Context(), pod))
				}
				synctest.Wait()
				require.Empty(t, queuedSubscriberMetrics(t, pod), "queued messages must not delay subscriber cleanup")

				if scenario != "discarded_at_shutdown" {
					workerCtx := t.Context()
					if scenario == "canceled_worker" {
						workerCtx = ctx
					}
					pool.Start(workerCtx)
					synctest.Wait()
					if scenario == "canceled_worker" {
						require.Equal(t, 1, pool.queues[0].Len(), "cancellation leaves a queued message without requiring Shutdown")
					}
				}
				require.Empty(t, queuedSubscriberMetrics(t, pod), "late decode errors must not recreate removed metrics")
				pool.Shutdown(t.Context())
				synctest.Wait()
				require.Empty(t, queuedSubscriberMetrics(t, pod), "processed or discarded messages must release their metrics")
			})
		})
	}
}

func TestSubscriberMetricsEnqueueAfterPoolShutdown(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		cfg := DefaultConfig()
		cfg.Concurrency = 1
		pool, err := NewConsumerPool(cfg, &undecodableAdapter{}, &recordingConsumer{})
		require.NoError(t, err)
		manager := NewSubscriberManager(pool)
		defer manager.Shutdown(context.Background())
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		pod := t.Name()
		require.NoError(t, manager.EnsureSubscriber(ctx, pod, "", "unused", "", "", true))
		synctest.Wait()
		subscriber := manager.subscribers[pod].subscriber
		pool.Shutdown(t.Context())
		subscriber.addTask(t.Context(), "kv@", 1, []byte{1})
		metrics.MessagesReceived.WithLabelValues(pod).Inc()
		require.True(t, manager.RemoveSubscriber(t.Context(), pod))
		synctest.Wait()
		require.Empty(t, queuedSubscriberMetrics(t, pod), "a rejected task must not retain metrics")
	})
}

func TestSubscriberMetricsLateDecodeIgnoresReplacement(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		cfg := DefaultConfig()
		cfg.Concurrency = 1
		pool, err := NewConsumerPool(cfg, &undecodableAdapter{}, &recordingConsumer{})
		require.NoError(t, err)
		defer pool.Shutdown(t.Context())
		manager := NewSubscriberManager(pool)
		defer manager.Shutdown(t.Context())
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		pod := t.Name()
		require.NoError(t, manager.EnsureSubscriber(ctx, pod, "", "old", "", "", true))
		synctest.Wait()
		manager.subscribers[pod].subscriber.addTask(t.Context(), "kv@", 1, []byte{1})
		require.True(t, manager.RemoveSubscriber(t.Context(), pod))
		synctest.Wait()
		require.NoError(t, manager.EnsureSubscriber(ctx, pod, "", "new", "", "", true))
		synctest.Wait()
		manager.subscribers[pod].subscriber.addTask(t.Context(), "kv@", 2, []byte{2})
		for _, want := range []float64{0, 1} {
			msg, shutdown := pool.queues[0].Get()
			require.False(t, shutdown)
			pool.processRawMessage(t.Context(), msg)
			pool.queues[0].Done(msg)
			value := queuedSubscriberMetrics(t, pod)["llm_d_epp_kv_cache_events_dropped_total"]
			require.Equal(t, want, value, "only the replacement's decode failure belongs to its metrics")
		}
		require.True(t, manager.RemoveSubscriber(t.Context(), pod))
		synctest.Wait()
		require.Empty(t, queuedSubscriberMetrics(t, pod))
	})
}

func TestSubscriberMetricsConcurrentPoolShutdown(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		cfg := DefaultConfig()
		cfg.Concurrency = 1
		pool, err := NewConsumerPool(cfg, &undecodableAdapter{}, &recordingConsumer{})
		require.NoError(t, err)
		manager := NewSubscriberManager(pool)
		defer manager.Shutdown(context.Background())
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		pod := t.Name()
		require.NoError(t, manager.EnsureSubscriber(ctx, pod, "", "unused", "", "", true))
		synctest.Wait()
		subscriber := manager.subscribers[pod].subscriber
		metrics.MessagesReceived.WithLabelValues(pod).Inc()
		start := make(chan struct{})
		var workers sync.WaitGroup
		workers.Go(func() {
			<-start
			for seq := range uint64(16) {
				subscriber.addTask(t.Context(), "kv@", seq, []byte{1})
			}
		})
		workers.Go(func() {
			<-start
			pool.Shutdown(t.Context())
		})
		close(start)
		workers.Wait()
		require.True(t, manager.RemoveSubscriber(t.Context(), pod))
		synctest.Wait()
		require.Empty(t, queuedSubscriberMetrics(t, pod))
	})
}

// The lag histogram is observed once the batch reaches the index, which the
// worker queue can reach after the receiver is gone. The observation goes
// through the receiver's registration for that reason, so a released one
// leaves the series deleted.
func TestSubscriberMetricsLateProcessingLagIgnored(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		cfg := DefaultConfig()
		cfg.Concurrency = 1
		// The bubble's clock is the one observeApplyLag measures against, so a
		// timestamp built outside it would read as skew and record nothing.
		adapter := &timestampAdapter{timestamp: float64(time.Now().Add(-time.Second).UnixNano()) / 1e9}
		pool, err := NewConsumerPool(cfg, adapter, &recordingConsumer{})
		require.NoError(t, err)
		defer pool.Shutdown(t.Context())
		manager := NewSubscriberManager(pool)
		defer manager.Shutdown(t.Context())
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		pod := t.Name()
		require.NoError(t, manager.EnsureSubscriber(ctx, pod, "", "unused", "", "", true))
		synctest.Wait()

		subscriber := manager.subscribers[pod].subscriber
		subscriber.addTask(t.Context(), "kv@", 1, []byte{1})
		subscriber.addTask(t.Context(), "kv@", 2, []byte{2})

		live, shutdown := pool.queues[0].Get()
		require.False(t, shutdown)
		queued, shutdown := pool.queues[0].Get()
		require.False(t, shutdown)

		pool.processRawMessage(t.Context(), live)
		pool.queues[0].Done(live)
		require.Equal(t, uint64(1), queuedProcessingLag(t, pod),
			"a batch applied while the receiver is registered observes its lag")

		require.True(t, manager.RemoveSubscriber(t.Context(), pod))
		synctest.Wait()
		require.Zero(t, queuedProcessingLag(t, pod), "release deletes the series with the receiver")

		pool.processRawMessage(t.Context(), queued)
		pool.queues[0].Done(queued)
		require.Zero(t, queuedProcessingLag(t, pod),
			"a batch the queue hands over after release must not recreate the series")
	})
}

// queuedProcessingLag counts the lag samples recorded for pod across every
// engine label, since the histogram carries the engine beside the pod.
func queuedProcessingLag(t *testing.T, pod string) uint64 {
	t.Helper()
	registry := prometheus.NewRegistry()
	registry.MustRegister(metrics.EventsProcessingLag)
	families, err := registry.Gather()
	require.NoError(t, err)
	var samples uint64
	for _, family := range families {
		for _, metric := range family.GetMetric() {
			for _, label := range metric.GetLabel() {
				if label.GetName() == "pod_identifier" && label.GetValue() == pod {
					samples += metric.GetHistogram().GetSampleCount()
				}
			}
		}
	}
	return samples
}

func queuedSubscriberMetrics(t *testing.T, pod string) map[string]float64 {
	t.Helper()
	registry := prometheus.NewRegistry()
	registry.MustRegister(metrics.MessagesReceived, metrics.EventsDropped)
	families, err := registry.Gather()
	require.NoError(t, err)
	values := make(map[string]float64)
	for _, family := range families {
		for _, metric := range family.GetMetric() {
			for _, label := range metric.GetLabel() {
				if label.GetName() == "pod_identifier" && label.GetValue() == pod {
					values[family.GetName()] += metric.GetCounter().GetValue()
				}
			}
		}
	}
	return values
}
