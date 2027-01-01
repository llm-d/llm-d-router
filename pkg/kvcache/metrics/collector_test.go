// Copyright 2025 The llm-d Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//nolint:testpackage // testing unexported functions
package metrics

import (
	"bytes"
	"context"
	"log/slog"
	"maps"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/go-logr/logr/funcr"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"sigs.k8s.io/controller-runtime/pkg/log"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
)

func TestCollectorsIncludesAllMetrics(t *testing.T) {
	collectors := Collectors()

	// Build a set of collector pointers for lookup and ensure Collectors()
	// does not return duplicates, which would panic during MustRegister.
	collectorSet := make(map[prometheus.Collector]bool, len(collectors))
	for _, c := range collectors {
		if collectorSet[c] {
			t.Fatalf("Collectors() contains a duplicate collector: %T", c)
		}
		collectorSet[c] = true
	}

	expected := []struct {
		name      string
		collector prometheus.Collector
	}{
		{"Admissions", Admissions},
		{"Evictions", Evictions},
		{"LookupRequests", LookupRequests},
		{"LookupHits", LookupHits},
		{"LookupLatency", LookupLatency},
		{"MaxPodHitCount", MaxPodHitCount},
		{"DedupRemovedHashesSuppressed", DedupRemovedHashesSuppressed},
		{"DedupRemovedHashesForwarded", DedupRemovedHashesForwarded},
		{"KVEventStoresSkipped", KVEventStoresSkipped},
		{"KVEventRemovalsSkipped", KVEventRemovalsSkipped},
		{"KVEventUnknownTagsSkipped", KVEventUnknownTagsSkipped},
		{"SubscriberActive", SubscriberActive},
		{"SubscriberReconnections", SubscriberReconnections},
		{"MessagesReceived", MessagesReceived},
		{"ZMQErrors", ZMQErrors},
		{"LiveOnlySubscribers", LiveOnlySubscribers},
		{"SnapshotLoadDuration", SnapshotLoadDuration},
		{"PoolQueueDepth", PoolQueueDepth},
		{"PoolCapacity", PoolCapacity},
		{"EventsSequenceGaps", EventsSequenceGaps},
		{"EventsSequenceRepeats", EventsSequenceRepeats},
		{"EventsMissed", EventsMissed},
		{"EventsDropped", EventsDropped},
		{"EventsProcessingLag", EventsProcessingLag},
	}

	for _, e := range expected {
		if !collectorSet[e.collector] {
			t.Errorf("Collectors() is missing %s", e.name)
		}
	}
}

func TestKVEventsMetricNames(t *testing.T) {
	// The kvevents observability metrics must be emitted under the router EPP
	// subsystem with the kv_cache_events prefix.
	reg := prometheus.NewRegistry()
	kvevents := []prometheus.Collector{
		KVEventStoresSkipped, KVEventRemovalsSkipped, KVEventUnknownTagsSkipped,
		SubscriberActive, SubscriberReconnections, MessagesReceived,
		ZMQErrors, LiveOnlySubscribers, SnapshotLoadDuration, PoolQueueDepth, PoolCapacity,
		EventsSequenceGaps, EventsSequenceRepeats, EventsMissed, EventsDropped, EventsProcessingLag,
	}
	for _, c := range kvevents {
		reg.MustRegister(c)
	}

	// Emit a sample for each labeled metric so it appears in the gather output.
	SubscriberActive.Set(1)
	SubscriberReconnections.WithLabelValues("pod-a").Inc()
	MessagesReceived.WithLabelValues("pod-a").Inc()
	ZMQErrors.WithLabelValues("pod-a", "recv").Inc()
	LiveOnlySubscribers.Set(1)
	SnapshotLoadDuration.Observe(1)
	KVEventStoresSkipped.WithLabelValues("sliding_window", "unsupported_cache_kind").Inc()
	KVEventRemovalsSkipped.WithLabelValues("sliding_window", "unsupported_cache_kind").Inc()
	KVEventUnknownTagsSkipped.WithLabelValues("BlockInactive").Inc()
	PoolQueueDepth.Set(3)
	PoolCapacity.Set(4)
	EventsSequenceGaps.WithLabelValues("pod-a").Inc()
	EventsSequenceRepeats.WithLabelValues("pod-a").Inc()
	EventsMissed.WithLabelValues("pod-a").Add(2)
	EventsDropped.WithLabelValues("pod-a", "decode_error").Inc()
	EventsProcessingLag.WithLabelValues("vllm", "pod-a").Observe(0.05)

	mfs, err := reg.Gather()
	if err != nil {
		t.Fatalf("Gather() failed: %v", err)
	}

	got := make(map[string]bool, len(mfs))
	for _, mf := range mfs {
		got[mf.GetName()] = true
	}

	for _, name := range []string{
		"llm_d_epp_kv_cache_events_active_subscribers",
		"llm_d_epp_kv_cache_events_subscriber_reconnections_total",
		"llm_d_epp_kv_cache_events_messages_received_total",
		"llm_d_epp_kv_cache_events_zmq_errors_total",
		"llm_d_epp_kv_cache_events_live_only_subscribers",
		"llm_d_epp_kv_cache_events_snapshot_load_duration_seconds",
		"llm_d_epp_kv_cache_events_stores_skipped_total",
		"llm_d_epp_kv_cache_events_removals_skipped_total",
		"llm_d_epp_kv_cache_events_unknown_tags_skipped_total",
		"llm_d_epp_kv_cache_events_pool_queue_depth",
		"llm_d_epp_kv_cache_events_pool_capacity",
		"llm_d_epp_kv_cache_events_sequence_gaps_total",
		"llm_d_epp_kv_cache_events_sequence_repeats_total",
		"llm_d_epp_kv_cache_events_missed_total",
		"llm_d_epp_kv_cache_events_dropped_total",
		"llm_d_epp_kv_cache_events_processing_lag_seconds",
	} {
		if !got[name] {
			t.Errorf("expected metric %q to be registered, got names: %v", name, got)
		}
	}
}

func TestCleanupSubscriberDropsPerPodSeries(t *testing.T) {
	// Removing a subscriber must drop only its own series, leaving other pods'
	// series intact.
	SubscriberReconnections.WithLabelValues("pod-a").Inc()
	MessagesReceived.WithLabelValues("pod-a").Inc()
	ZMQErrors.WithLabelValues("pod-a", "recv").Inc()
	ZMQErrors.WithLabelValues("pod-a", "connect").Inc()
	EventsSequenceGaps.WithLabelValues("pod-a").Inc()
	EventsSequenceRepeats.WithLabelValues("pod-a").Inc()
	EventsMissed.WithLabelValues("pod-a").Add(3)
	EventsDropped.WithLabelValues("pod-a", "malformed_frame").Inc()
	EventsDropped.WithLabelValues("pod-a", "decode_error").Inc()
	EventsProcessingLag.WithLabelValues("vllm", "pod-a").Observe(1)
	SubscriberReconnections.WithLabelValues("pod-b").Inc()
	MessagesReceived.WithLabelValues("pod-b").Inc()
	ZMQErrors.WithLabelValues("pod-b", "recv").Inc()
	EventsSequenceGaps.WithLabelValues("pod-b").Inc()
	EventsSequenceRepeats.WithLabelValues("pod-b").Inc()
	EventsMissed.WithLabelValues("pod-b").Inc()
	EventsDropped.WithLabelValues("pod-b", "replay_cooldown").Inc()
	// A second engine type under the same pod: the lag histogram is the one
	// per-pod series with a label besides the pod, so cleanup has to reach
	// every engine's child rather than one named pair.
	EventsProcessingLag.WithLabelValues("sglang", "pod-a").Observe(2)
	EventsProcessingLag.WithLabelValues("vllm", "pod-b").Observe(3)

	CleanupSubscriber("pod-a")

	reg := prometheus.NewRegistry()
	reg.MustRegister(SubscriberReconnections, MessagesReceived, ZMQErrors, EventsSequenceGaps, EventsSequenceRepeats, EventsMissed,
		EventsDropped, EventsProcessingLag)
	mfs, err := reg.Gather()
	if err != nil {
		t.Fatalf("Gather() failed: %v", err)
	}

	for _, mf := range mfs {
		for _, m := range mf.GetMetric() {
			for _, l := range m.GetLabel() {
				if l.GetName() == podIdentifierLabel && l.GetValue() == "pod-a" {
					t.Errorf("metric %q still has a series for pod-a", mf.GetName())
				}
			}
		}
	}

	// pod-b must be untouched: eight series across the eight per-pod metrics.
	remaining := 0
	for _, mf := range mfs {
		remaining += len(mf.GetMetric())
	}
	if remaining != 8 {
		t.Errorf("expected 8 remaining pod-b series, got %d", remaining)
	}

	CleanupSubscriber("pod-b")
}

func TestRecordUnknownTagSkipped(t *testing.T) {
	skipped := func(label string) float64 {
		return testutil.ToFloat64(KVEventUnknownTagsSkipped.WithLabelValues(label))
	}

	const tag = "BlockInactive"
	before := skipped(tag)
	for range 2 {
		if got := RecordUnknownTagSkipped(tag); got != tag {
			t.Fatalf("RecordUnknownTagSkipped(%q) = %q, want the tag", tag, got)
		}
	}
	if got := skipped(tag) - before; got != 2 {
		t.Errorf("counter for %q rose by %v, want 2", tag, got)
	}

	// The cap is filled before the empty tag is recorded: an empty tag keeps
	// its own label when the limiter folds every other new tag.
	for i := range maxUnknownTagLabelValues {
		RecordUnknownTagSkipped("Tag" + strconv.Itoa(i))
	}
	if got := RecordUnknownTagSkipped("PastTheCap"); got != metricsutil.OverflowValue {
		t.Errorf("RecordUnknownTagSkipped() past the cap = %q, want %q", got, metricsutil.OverflowValue)
	}

	emptyBefore := skipped(emptyTagLabel)
	if got := RecordUnknownTagSkipped(""); got != emptyTagLabel {
		t.Errorf("RecordUnknownTagSkipped(\"\") = %q, want %q", got, emptyTagLabel)
	}
	if got := skipped(emptyTagLabel) - emptyBefore; got != 1 {
		t.Errorf("counter for %q rose by %v, want 1", emptyTagLabel, got)
	}

	// Prometheus rejects label values that are not valid UTF-8.
	overflowBefore := skipped(metricsutil.OverflowValue)
	if got := RecordUnknownTagSkipped("\xff\xfe"); got != metricsutil.OverflowValue {
		t.Errorf("RecordUnknownTagSkipped() for invalid UTF-8 = %q, want %q", got, metricsutil.OverflowValue)
	}
	if got := skipped(metricsutil.OverflowValue) - overflowBefore; got != 1 {
		t.Errorf("counter for %q rose by %v, want 1", metricsutil.OverflowValue, got)
	}
}

func TestLogMetrics(t *testing.T) {
	// Set up a buffer to capture log output
	var buf bytes.Buffer
	handler := slog.NewTextHandler(&buf, &slog.HandlerOptions{
		Level: slog.LevelInfo,
	})
	logrLogger := logr.FromSlogHandler(handler)
	log.SetLogger(logrLogger)

	ctx := context.Background()

	t.Run("no_latency", func(t *testing.T) {
		// Reset buffer
		buf.Reset()

		// Set test values for metrics
		Admissions.Inc()       // 1 admission
		Evictions.Add(2)       // 2 evictions
		LookupRequests.Add(10) // 10 lookups
		LookupHits.Add(5)      // 5 hits

		// Call logMetrics
		logMetrics(ctx)

		// Get the logged output
		output := buf.String()

		// Verify that the log contains expected key-value pairs
		expectedParts := []string{
			"admissions=1",
			"evictions=2",
			"lookups=10",
			"hits=5",
			"latency_count=0",
			"latency_sum=0",
			"latency_avg=0",
		}

		for _, part := range expectedParts {
			if !strings.Contains(output, part) {
				t.Errorf("Expected '%s' in log output, but it was not found. Full output: %s", part, output)
			}
		}
	})

	t.Run("with_latency", func(t *testing.T) {
		// Reset buffer
		buf.Reset()

		LookupLatency.Observe(0.1) // Observe latency
		LookupLatency.Observe(0.2) // Another observation

		logMetrics(ctx)
		// Get the logged output
		output := buf.String()
		// Verify that the log contains expected key-value pairs
		expectedParts := []string{
			"latency_count=2",
			"latency_sum=0.3",
			"latency_avg=0.15",
		}

		for _, part := range expectedParts {
			if !strings.Contains(output, part) {
				t.Errorf("Expected '%s' in log output, but it was not found. Full output: %s", part, output)
			}
		}
	})

	t.Run("max_pod_hit_count_logged", func(t *testing.T) {
		buf.Reset()

		MaxPodHitCount.Add(42)

		logMetrics(ctx)

		output := buf.String()
		if !strings.Contains(output, "max_pod_hit_count=42") {
			t.Errorf("Expected 'max_pod_hit_count=42' in log output, but it was not found. Full output: %s", output)
		}
	})
}

func TestStartMetricsLoggingStopsWhenContextEnds(t *testing.T) {
	var beats atomic.Int64
	logger := funcr.New(func(_, args string) {
		if strings.Contains(args, "metrics beat") {
			beats.Add(1)
		}
	}, funcr.Options{})
	ctx, cancel := context.WithCancel(log.IntoContext(context.Background(), logger))

	StartMetricsLogging(ctx, time.Millisecond)
	deadline := time.Now().Add(5 * time.Second)
	for beats.Load() == 0 {
		if time.Now().After(deadline) {
			t.Fatal("no metrics beat logged")
		}
		time.Sleep(time.Millisecond)
	}
	cancel()

	// A beat already in progress when the context ends may still finish.
	time.Sleep(20 * time.Millisecond)
	stopped := beats.Load()
	time.Sleep(50 * time.Millisecond)
	if got := beats.Load(); got != stopped {
		t.Fatalf("metrics beats kept coming after the context ended: %d, then %d", stopped, got)
	}
}

func TestIsConfigurableHistogram(t *testing.T) {
	for _, tc := range []struct {
		name   string
		metric string
		want   bool
	}{
		{name: "lookup_latency", metric: "llm_d_epp_kv_cache_index_lookup_latency_seconds", want: true},
		{name: "snapshot_load_duration", metric: "llm_d_epp_kv_cache_events_snapshot_load_duration_seconds", want: true},
		{name: "events_processing_lag", metric: "llm_d_epp_kv_cache_events_processing_lag_seconds", want: true},
		{name: "index_clear_duration", metric: "llm_d_epp_kv_cache_index_clear_duration_seconds", want: true},
		{name: "counter_metric", metric: "llm_d_epp_kv_cache_index_admissions_total", want: false},
		{name: "unknown_metric", metric: "llm_d_epp_unknown", want: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := IsConfigurableHistogram(tc.metric); got != tc.want {
				t.Fatalf("IsConfigurableHistogram(%q) = %v, want %v", tc.metric, got, tc.want)
			}
		})
	}
}

// TestConfigureHistogramBucketsCopiesEdges checks that the rebuilt histogram
// keeps its own copy of the edges, so mutating the configured slice cannot
// change a collector that is about to be registered.
func TestConfigureHistogramBucketsCopiesEdges(t *testing.T) {
	const testName = "llm_d_epp_test_copy_hist"
	t.Cleanup(func() { delete(histogramRebuilders, testName) })

	var h prometheus.Histogram
	registerHistogram(&h, prometheus.HistogramOpts{Subsystem: routerSubsystem, Name: "test_copy_hist"})
	edges := []float64{0.001, 0.01, 0.1}
	histogramRebuilders[testName](edges)
	edges[1] = 99

	reg := prometheus.NewRegistry()
	if err := reg.Register(h); err != nil {
		t.Fatalf("register histogram: %v", err)
	}
	h.Observe(0.005)
	families, err := reg.Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}
	if len(families) != 1 || len(families[0].GetMetric()) != 1 {
		t.Fatalf("unexpected families: %v", families)
	}
	buckets := families[0].GetMetric()[0].GetHistogram().GetBucket()
	got := make([]float64, 0, len(buckets))
	for _, b := range buckets {
		got = append(got, b.GetUpperBound())
	}
	want := []float64{0.001, 0.01, 0.1}
	if !slices.Equal(got, want) {
		t.Fatalf("bucket edges = %v, want %v", got, want)
	}
}

// TestConfigureHistogramBucketsRebuildsLabeledHistogram checks that a labeled
// KV-cache histogram keeps its labels when its bucket edges are overridden.
func TestConfigureHistogramBucketsRebuildsLabeledHistogram(t *testing.T) {
	const metric = "llm_d_epp_kv_cache_events_processing_lag_seconds"
	original := EventsProcessingLag
	t.Cleanup(func() { EventsProcessingLag = original })

	ConfigureHistogramBuckets(map[string][]float64{metric: {0.5, 1, 2}})

	reg := prometheus.NewRegistry()
	reg.MustRegister(EventsProcessingLag)
	EventsProcessingLag.WithLabelValues("vllm", "pod-a").Observe(0.75)

	families, err := reg.Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}
	if len(families) != 1 || len(families[0].GetMetric()) != 1 {
		t.Fatalf("unexpected families: %v", families)
	}
	series := families[0].GetMetric()[0]
	labels := map[string]string{}
	for _, l := range series.GetLabel() {
		labels[l.GetName()] = l.GetValue()
	}
	want := map[string]string{engineTypeLabel: "vllm", podIdentifierLabel: "pod-a"}
	if !maps.Equal(labels, want) {
		t.Fatalf("labels = %v, want %v", labels, want)
	}
	buckets := series.GetHistogram().GetBucket()
	got := make([]float64, 0, len(buckets))
	for _, b := range buckets {
		got = append(got, b.GetUpperBound())
	}
	wantEdges := []float64{0.5, 1, 2}
	if !slices.Equal(got, wantEdges) {
		t.Fatalf("bucket edges = %v, want %v", got, wantEdges)
	}
}
