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

package kvevents_test

import (
	"context"
	"strings"
	"testing"
	"testing/synctest"

	"github.com/go-logr/logr/funcr"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
	"github.com/llm-d/llm-d-router/pkg/kvevents/engineadapter"
)

func TestSubscriberManagerRetiredMetrics(t *testing.T) {
	for _, scenario := range []string{"remove_and_recreate", "direct_replace", "canceled_replace_and_recreate", "another_manager", "newest_removed_first"} {
		t.Run(scenario, func(t *testing.T) {
			pool, err := kvevents.NewPool(kvevents.DefaultConfig(), nil, nil, engineadapter.NewVLLMAdapter())
			require.NoError(t, err)
			t.Cleanup(func() { pool.Shutdown(context.Background()) })

			synctest.Test(t, func(t *testing.T) {
				podID := t.Name()
				oldManager := kvevents.NewSubscriberManager(pool)
				defer oldManager.Shutdown(context.Background())
				newManager := oldManager
				if scenario == "another_manager" {
					newManager = kvevents.NewSubscriberManager(pool)
					defer newManager.Shutdown(context.Background())
				}

				// Hold the old receiver in its shutdown log, before Start returns.
				// Canceled contexts and invalid transport addresses avoid OS sockets.
				exit := make(chan struct{})
				defer close(exit)
				logger := funcr.New(func(_, msg string) {
					if strings.Contains(msg, "shutting down zmq-subscriber") {
						<-exit
					}
				}, funcr.Options{})
				oldCtx, cancelOld := context.WithCancel(log.IntoContext(t.Context(), logger))
				cancelOld()
				newCtx, cancelNew := context.WithCancel(t.Context())
				defer cancelNew()
				if scenario != "direct_replace" {
					cancelNew()
				}

				require.NoError(t, oldManager.EnsureSubscriber(oldCtx, podID, "", "old", "", "", true))
				synctest.Wait()
				if scenario == "direct_replace" {
					metrics.MessagesReceived.WithLabelValues(podID).Add(5)
					exit <- struct{}{}
					synctest.Wait()
				} else if scenario == "canceled_replace_and_recreate" {
					err := oldManager.EnsureSubscriber(newCtx, podID, "", "new", "", "", true)
					require.ErrorIs(t, err, context.Canceled)
				} else {
					require.True(t, oldManager.RemoveSubscriber(t.Context(), podID))
				}
				require.NoError(t, newManager.EnsureSubscriber(newCtx, podID, "", "new", "", "", true))
				synctest.Wait()
				cancelNew()
				synctest.Wait()
				// The new receiver has exited, but its registration still owns metrics.
				ids, _ := newManager.GetActiveSubscribers()
				require.Contains(t, ids, podID)

				metrics.SubscriberReconnections.WithLabelValues(podID).Inc()
				metrics.MessagesReceived.WithLabelValues(podID).Add(5)
				metrics.ZMQErrors.WithLabelValues(podID, "recv").Inc()
				metrics.EventsSequenceGaps.WithLabelValues(podID).Inc()
				metrics.EventsMissed.WithLabelValues(podID).Add(3)
				metrics.EventsDropped.WithLabelValues(podID, "decode_error").Inc()
				before := gatherSubscriberMetrics(t, podID)
				require.Len(t, before, 6)
				if scenario == "direct_replace" {
					require.Equal(t, 10.0, before["llm_d_epp_kv_cache_events_messages_received_total"],
						"direct replacement preserves the existing series")
				}
				if scenario == "newest_removed_first" {
					require.True(t, newManager.RemoveSubscriber(t.Context(), podID))
					synctest.Wait()
					require.Equal(t, before, gatherSubscriberMetrics(t, podID), "the older receiver can still write metrics")
					exit <- struct{}{}
					synctest.Wait()
					require.Empty(t, gatherSubscriberMetrics(t, podID))
					return
				}

				if scenario != "direct_replace" {
					exit <- struct{}{}
				}
				synctest.Wait()
				require.Equal(t, before, gatherSubscriberMetrics(t, podID), "retired receiver deleted its replacement's metrics")

				require.True(t, newManager.RemoveSubscriber(t.Context(), podID))
				synctest.Wait()
				require.Empty(t, gatherSubscriberMetrics(t, podID), "the final removal must still clean up")
			})
		})
	}
}

func gatherSubscriberMetrics(t *testing.T, podID string) map[string]float64 {
	t.Helper()
	registry := prometheus.NewRegistry()
	registry.MustRegister(metrics.SubscriberReconnections, metrics.MessagesReceived, metrics.ZMQErrors,
		metrics.EventsSequenceGaps, metrics.EventsMissed, metrics.EventsDropped)
	families, err := registry.Gather()
	require.NoError(t, err)
	values := make(map[string]float64)
	for _, family := range families {
		for _, metric := range family.GetMetric() {
			for _, label := range metric.GetLabel() {
				if label.GetName() == "pod_identifier" && label.GetValue() == podID {
					values[family.GetName()] += metric.GetCounter().GetValue()
				}
			}
		}
	}
	return values
}
