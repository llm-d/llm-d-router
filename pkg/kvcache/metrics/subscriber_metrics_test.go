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

package metrics_test

import (
	"sync"
	"testing"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
)

func TestSubscriberMetricReferences(t *testing.T) {
	for _, newestFirst := range []bool{false, true} {
		name := "oldest_first"
		if newestFirst {
			name = "newest_first"
		}
		t.Run(name, func(t *testing.T) {
			podID := t.Name()
			first := metrics.RetainSubscriberMetrics(podID)
			defer first()
			last := metrics.RetainSubscriberMetrics(podID)
			defer last()
			if newestFirst {
				first, last = last, first
			}
			metrics.MessagesReceived.WithLabelValues(podID).Add(7)

			first()
			first()
			value, exists := subscriberMessageCount(t, podID)
			require.True(t, exists, "another receiver still owns the series")
			require.Equal(t, 7.0, value)

			last()
			_, exists = subscriberMessageCount(t, podID)
			require.False(t, exists, "the final release must remove the series")

			replacement := metrics.RetainSubscriberMetrics(podID)
			defer replacement()
			metrics.MessagesReceived.WithLabelValues(podID).Add(9)
			first()
			last()
			value, exists = subscriberMessageCount(t, podID)
			require.True(t, exists, "an old release must not affect a reused identifier")
			require.Equal(t, 9.0, value)
		})
	}
}

func TestConcurrentSubscriberMetricReferences(t *testing.T) {
	podID := t.Name()
	release := metrics.RetainSubscriberMetrics(podID)
	defer release()
	metrics.MessagesReceived.WithLabelValues(podID).Add(7)

	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			other := metrics.RetainSubscriberMetrics(podID)
			other()
			other()
		})
	}
	wg.Wait()
	value, exists := subscriberMessageCount(t, podID)
	require.True(t, exists)
	require.Equal(t, 7.0, value)
}

func subscriberMessageCount(t *testing.T, podID string) (float64, bool) {
	t.Helper()
	registry := prometheus.NewRegistry()
	registry.MustRegister(metrics.MessagesReceived)
	families, err := registry.Gather()
	require.NoError(t, err)
	for _, family := range families {
		for _, metric := range family.GetMetric() {
			for _, label := range metric.GetLabel() {
				if label.GetValue() == podID {
					return metric.GetCounter().GetValue(), true
				}
			}
		}
	}
	return 0, false
}
