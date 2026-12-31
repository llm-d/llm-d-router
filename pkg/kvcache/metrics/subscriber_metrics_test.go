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
			defer first.Release()
			last := metrics.RetainSubscriberMetrics(podID)
			defer last.Release()
			if newestFirst {
				first, last = last, first
			}
			metrics.MessagesReceived.WithLabelValues(podID).Add(7)

			first.Release()
			first.Release()
			value, exists := subscriberMessageCount(t, podID)
			require.True(t, exists, "another receiver still owns the series")
			require.Equal(t, 7.0, value)

			last.Release()
			_, exists = subscriberMessageCount(t, podID)
			require.False(t, exists, "the final release must remove the series")

			replacement := metrics.RetainSubscriberMetrics(podID)
			defer replacement.Release()
			metrics.MessagesReceived.WithLabelValues(podID).Add(9)
			first.Release()
			last.Release()
			value, exists = subscriberMessageCount(t, podID)
			require.True(t, exists, "an old release must not affect a reused identifier")
			require.Equal(t, 9.0, value)
		})
	}
}

func TestConcurrentSubscriberMetricReferences(t *testing.T) {
	podID := t.Name()
	release := metrics.RetainSubscriberMetrics(podID)
	defer release.Release()
	metrics.MessagesReceived.WithLabelValues(podID).Add(7)

	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			other := metrics.RetainSubscriberMetrics(podID)
			other.Release()
			other.Release()
		})
	}
	wg.Wait()
	value, exists := subscriberMessageCount(t, podID)
	require.True(t, exists)
	require.Equal(t, 7.0, value)
}

func TestReleasedSubscriberIgnoresQueuedDrops(t *testing.T) {
	for _, scenario := range []string{"removed", "overlapping_replacement", "reused_identifier"} {
		t.Run(scenario, func(t *testing.T) {
			podID := t.Name()
			old := metrics.RetainSubscriberMetrics(podID)
			defer old.Release()
			old.RecordEventDropped("decode_error")
			var replacement *metrics.SubscriberMetrics
			if scenario == "overlapping_replacement" {
				replacement = metrics.RetainSubscriberMetrics(podID)
				defer replacement.Release()
			}
			old.Release()
			want := 0.0
			if scenario == "reused_identifier" {
				replacement = metrics.RetainSubscriberMetrics(podID)
				defer replacement.Release()
			}
			if replacement != nil {
				replacement.RecordEventDropped("decode_error")
				want = 1
				if scenario == "overlapping_replacement" {
					want = 2
				}
			}
			old.RecordEventDropped("decode_error")
			old.Release()
			value, exists := subscriberDropCount(t, podID)
			require.Equal(t, replacement != nil, exists)
			require.Equal(t, want, value)
		})
	}
}

func TestSubscriberDropRacesWithRelease(t *testing.T) {
	podID := t.Name()
	handle := metrics.RetainSubscriberMetrics(podID)
	defer handle.Release()
	start := make(chan struct{})
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			<-start
			for range 32 {
				handle.RecordEventDropped("decode_error")
			}
		})
	}
	wg.Go(func() {
		<-start
		handle.Release()
		handle.Release()
	})
	close(start)
	wg.Wait()
	_, exists := subscriberDropCount(t, podID)
	require.False(t, exists)
}

func subscriberDropCount(t *testing.T, podID string) (float64, bool) {
	t.Helper()
	registry := prometheus.NewRegistry()
	registry.MustRegister(metrics.EventsDropped)
	families, err := registry.Gather()
	require.NoError(t, err)
	for _, family := range families {
		for _, metric := range family.GetMetric() {
			for _, label := range metric.GetLabel() {
				if label.GetName() == "pod_identifier" && label.GetValue() == podID {
					return metric.GetCounter().GetValue(), true
				}
			}
		}
	}
	return 0, false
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
