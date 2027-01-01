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

package metrics

import (
	"context"
	"slices"
	"sync"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	dto "github.com/prometheus/client_model/go"
	compbasemetrics "k8s.io/component-base/metrics"
	"sigs.k8s.io/controller-runtime/pkg/log"
	"sigs.k8s.io/controller-runtime/pkg/metrics"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
)

// routerSubsystem is the router's standard EPP metrics subsystem.
const routerSubsystem = metricsutil.LLMDRouterEndpointPickerSubsystem

// podIdentifierLabel is the label key carried by the per-pod kvevents metrics.
// Keeping it as a constant localizes label-schema changes to this package.
const podIdentifierLabel = "pod_identifier"

// engineTypeLabel names the inference engine adapter that decoded the batch.
// The adapter registry bounds it: one value per registered engine.
const engineTypeLabel = "engine_type"

const (
	cacheKindLabel = "cache_kind"
	reasonLabel    = "reason"
	tagLabel       = "tag"
)

// maxUnknownTagLabelValues caps the distinct tag label values. Tags are read
// from the engine's wire payload, so their number is not bounded by the router.
const maxUnknownTagLabelValues = 32

var unknownTagLimiter = metricsutil.NewBoundedLabel(maxUnknownTagLabelValues)

// emptyTagLabel is the tag label value for an event whose tag is the empty
// string. Prometheus treats an empty label value as a missing label.
const emptyTagLabel = "empty"

var (
	registerMetricsMu   sync.Mutex
	metricsRegistered   bool
	histogramRebuilders = map[string]func([]float64){}
)

// registerHistogram initializes target and records how to rebuild it over other
// bucket edges. The rebuild copies the edges so later mutation of the caller's
// slice cannot change a registered collector.
func registerHistogram(target *prometheus.Histogram, opts prometheus.HistogramOpts) {
	*target = prometheus.NewHistogram(opts)
	histogramRebuilders[opts.Subsystem+"_"+opts.Name] = func(edges []float64) {
		o := opts
		o.Buckets = append([]float64(nil), edges...)
		*target = prometheus.NewHistogram(o)
	}
}

// registerHistogramVec initializes target and records how to rebuild it over
// other bucket edges.
func registerHistogramVec(target **prometheus.HistogramVec, opts prometheus.HistogramOpts, labels []string) {
	*target = prometheus.NewHistogramVec(opts, labels)
	histogramRebuilders[opts.Subsystem+"_"+opts.Name] = func(edges []float64) {
		o := opts
		o.Buckets = append([]float64(nil), edges...)
		*target = prometheus.NewHistogramVec(o, labels)
	}
}

func init() {
	registerHistogram(&LookupLatency, prometheus.HistogramOpts{
		Subsystem: routerSubsystem, Name: "kv_cache_index_lookup_latency_seconds",
		Help: metricsutil.HelpMsgWithStability(
			"Duration of Lookup and WalkKeys calls in seconds, including WalkKeys callbacks",
			compbasemetrics.ALPHA),
		Buckets: prometheus.DefBuckets,
	})
	registerHistogram(&SnapshotLoadDuration, prometheus.HistogramOpts{
		Subsystem: routerSubsystem, Name: "kv_cache_events_snapshot_load_duration_seconds",
		Help: metricsutil.HelpMsgWithStability(
			"Duration of successful snapshot loads in seconds, until the batches are queued for indexing",
			compbasemetrics.ALPHA),
		Buckets: prometheus.ExponentialBuckets(0.05, 2, 10),
	})
	registerHistogramVec(&EventsProcessingLag, prometheus.HistogramOpts{
		Subsystem: routerSubsystem, Name: "kv_cache_events_processing_lag_seconds",
		Help: metricsutil.HelpMsgWithStability(
			"Elapsed time between KV-event batch timestamp and the indexer applying it in seconds",
			compbasemetrics.ALPHA),
		Buckets: []float64{.005, .01, .025, .05, .1, .25, .5, 1, 2.5, 5, 10, 30, 60, 120},
	}, []string{engineTypeLabel, podIdentifierLabel})
	registerHistogram(&IndexClearDuration, prometheus.HistogramOpts{
		Subsystem: routerSubsystem, Name: "kv_cache_index_clear_duration_seconds",
		Help: metricsutil.HelpMsgWithStability(
			"Duration of index Clear calls in seconds",
			compbasemetrics.ALPHA),
		Buckets: prometheus.DefBuckets,
	})
}

var (
	Admissions = prometheus.NewCounter(prometheus.CounterOpts{
		Subsystem: routerSubsystem, Name: "kv_cache_index_admissions_total",
		Help: metricsutil.HelpMsgWithStability(
			"Total number of KV-block admissions",
			compbasemetrics.ALPHA),
	})
	Evictions = prometheus.NewCounter(prometheus.CounterOpts{
		Subsystem: routerSubsystem, Name: "kv_cache_index_evictions_total",
		Help: metricsutil.HelpMsgWithStability(
			"Total number of KV-block evictions",
			compbasemetrics.ALPHA),
	})

	// LookupRequests counts how many Lookup() calls have been made.
	LookupRequests = prometheus.NewCounter(prometheus.CounterOpts{
		Subsystem: routerSubsystem, Name: "kv_cache_index_lookup_requests_total",
		Help: metricsutil.HelpMsgWithStability(
			"Total number of lookup calls",
			compbasemetrics.ALPHA),
	})
	// MaxPodHitCount counts, per prefix match, the longest contiguous prefix
	// chain any single pod holds counting from the first requested block.
	MaxPodHitCount = prometheus.NewCounter(prometheus.CounterOpts{
		Subsystem: routerSubsystem, Name: "kv_cache_index_max_pod_hit_count_total",
		Help: metricsutil.HelpMsgWithStability(
			"Longest contiguous per-pod prefix chain observed per lookup",
			compbasemetrics.ALPHA),
	})
	// LookupHits accumulates the same per-match contiguous chain length as
	// MaxPodHitCount.
	LookupHits = prometheus.NewCounter(prometheus.CounterOpts{
		Subsystem: routerSubsystem, Name: "kv_cache_index_lookup_hits_total",
		Help: metricsutil.HelpMsgWithStability(
			"Contiguous prefix blocks matched by the best pod per lookup",
			compbasemetrics.ALPHA),
	})
	LookupLatency prometheus.Histogram

	// DedupRemovedHashesSuppressed counts individual block hashes whose removal
	// was suppressed by the kvevents reference-count dedup filter because another
	// announcement still references the block. This counts block hashes, not
	// BlockRemoved events.
	DedupRemovedHashesSuppressed = prometheus.NewCounter(prometheus.CounterOpts{
		Subsystem: routerSubsystem, Name: "kv_cache_events_dedup_removed_hashes_suppressed_total",
		Help: metricsutil.HelpMsgWithStability(
			"Block hashes whose removal was suppressed by the KV-event dedup filter (block hashes, not BlockRemoved events)",
			compbasemetrics.ALPHA),
	})
	// DedupRemovedHashesForwarded counts individual block hashes forwarded to the
	// index for eviction after passing the kvevents dedup filter. This counts
	// block hashes, not BlockRemoved events.
	DedupRemovedHashesForwarded = prometheus.NewCounter(prometheus.CounterOpts{
		Subsystem: routerSubsystem, Name: "kv_cache_events_dedup_removed_hashes_forwarded_total",
		Help: metricsutil.HelpMsgWithStability(
			"Block hashes forwarded for eviction after the KV-event dedup filter (block hashes, not BlockRemoved events)",
			compbasemetrics.ALPHA),
	})
	// DedupFilterEntries reports the block hash counts the kvevents dedup
	// filters hold, one per hash and pod scope, summed across filters.
	DedupFilterEntries = prometheus.NewGauge(prometheus.GaugeOpts{
		Subsystem: routerSubsystem, Name: "kv_cache_events_dedup_filter_entries",
		Help: metricsutil.HelpMsgWithStability(
			"Block hash counts held by the KV-event dedup filters (one per hash and pod scope), summed across filters",
			compbasemetrics.ALPHA),
	})
	// KVEventStoresSkipped counts group-aware stores that cannot safely
	// contribute to prefix indexing.
	KVEventStoresSkipped = prometheus.NewCounterVec(prometheus.CounterOpts{
		Subsystem: routerSubsystem, Name: "kv_cache_events_stores_skipped_total",
		Help: metricsutil.HelpMsgWithStability(
			"Total number of KV-cache store events skipped before prefix indexing",
			compbasemetrics.ALPHA),
	}, []string{cacheKindLabel, reasonLabel})
	// KVEventRemovalsSkipped counts removals for groups excluded from prefix
	// indexing.
	KVEventRemovalsSkipped = prometheus.NewCounterVec(prometheus.CounterOpts{
		Subsystem: routerSubsystem, Name: "kv_cache_events_removals_skipped_total",
		Help: metricsutil.HelpMsgWithStability(
			"Total number of KV-cache removal events skipped for groups excluded from prefix indexing",
			compbasemetrics.ALPHA),
	}, []string{cacheKindLabel, reasonLabel})
	// KVEventUnknownTagsSkipped counts events skipped because the engine
	// adapter does not know their tag.
	KVEventUnknownTagsSkipped = prometheus.NewCounterVec(prometheus.CounterOpts{
		Subsystem: routerSubsystem, Name: "kv_cache_events_unknown_tags_skipped_total",
		Help: metricsutil.HelpMsgWithStability(
			"Total number of KV-cache events skipped because the engine adapter does not know their tag",
			compbasemetrics.ALPHA),
	}, []string{tagLabel})

	// SubscriberActive tracks the number of ZMQ subscribers currently managed by
	// the SubscriberManager. A subscriber is counted from creation until it is
	// removed, so the gauge includes subscribers that are retrying a failed
	// connection; it is a measure of intent, not of live connectivity. Pair it
	// with SubscriberReconnections and ZMQErrors to spot unhealthy subscribers.
	SubscriberActive = prometheus.NewGauge(prometheus.GaugeOpts{
		Subsystem: routerSubsystem, Name: "kv_cache_events_active_subscribers",
		Help: metricsutil.HelpMsgWithStability(
			"Number of ZMQ subscribers currently managed, including those retrying a failed connection",
			compbasemetrics.ALPHA),
	})
	// SubscriberReconnections counts ZMQ subscriber reconnection attempts,
	// labeled by the pod identifier the subscriber is bound to.
	SubscriberReconnections = prometheus.NewCounterVec(prometheus.CounterOpts{
		Subsystem: routerSubsystem, Name: "kv_cache_events_subscriber_reconnections_total",
		Help: metricsutil.HelpMsgWithStability(
			"Total number of ZMQ subscriber reconnection attempts", compbasemetrics.ALPHA),
	}, []string{podIdentifierLabel})
	// MessagesReceived counts raw messages received from ZMQ subscribers. The
	// rate of message ingestion can be derived via rate() in Prometheus.
	MessagesReceived = prometheus.NewCounterVec(prometheus.CounterOpts{
		Subsystem: routerSubsystem, Name: "kv_cache_events_messages_received_total",
		Help: metricsutil.HelpMsgWithStability(
			"Total number of messages received from ZMQ subscribers", compbasemetrics.ALPHA),
	}, []string{podIdentifierLabel})
	// ZMQErrors counts errors encountered by ZMQ subscribers, labeled by the
	// pod identifier and the operation that failed (e.g. "connect", "recv").
	ZMQErrors = prometheus.NewCounterVec(prometheus.CounterOpts{
		Subsystem: routerSubsystem, Name: "kv_cache_events_zmq_errors_total",
		Help: metricsutil.HelpMsgWithStability(
			"Total number of ZMQ subscriber errors", compbasemetrics.ALPHA),
	}, []string{podIdentifierLabel, "operation"})
	// LiveOnlySubscribers counts subscribers indexing live events without a
	// snapshot base after a load failed or while one has to wait, from the first
	// such event until the subscriber follows a complete event sequence again or is removed.
	LiveOnlySubscribers = prometheus.NewGauge(prometheus.GaugeOpts{
		Subsystem: routerSubsystem, Name: "kv_cache_events_live_only_subscribers",
		Help: metricsutil.HelpMsgWithStability(
			"Number of ZMQ subscribers indexing from live events only, after a failed snapshot load or while one has to wait",
			compbasemetrics.ALPHA),
	})
	// SnapshotLoadDuration observes successful snapshot loads, from the request
	// until the snapshot's batches are queued for indexing.
	SnapshotLoadDuration prometheus.Histogram
	// PoolQueueDepth tracks the total number of messages queued across all
	// worker shards of the event processing pool.
	PoolQueueDepth = prometheus.NewGauge(prometheus.GaugeOpts{
		Subsystem: routerSubsystem, Name: "kv_cache_events_pool_queue_depth",
		Help: metricsutil.HelpMsgWithStability(
			"Total number of messages queued across all worker shards", compbasemetrics.ALPHA),
	})
	// PoolCapacity tracks the number of worker shards (capacity) configured for
	// the event processing pool.
	PoolCapacity = prometheus.NewGauge(prometheus.GaugeOpts{
		Subsystem: routerSubsystem, Name: "kv_cache_events_pool_capacity",
		Help: metricsutil.HelpMsgWithStability(
			"Number of worker shards (capacity) in the event processing pool", compbasemetrics.ALPHA),
	})
	// EventsSequenceGaps counts detected ZMQ sequence number gaps per pod.
	EventsSequenceGaps = prometheus.NewCounterVec(prometheus.CounterOpts{
		Subsystem: routerSubsystem, Name: "kv_cache_events_sequence_gaps_total",
		Help: metricsutil.HelpMsgWithStability(
			"Total number of KV-event sequence gaps detected by ZMQ subscribers", compbasemetrics.ALPHA),
	}, []string{podIdentifierLabel})
	// EventsSequenceRepeats counts repeated sequences that reset live streams.
	EventsSequenceRepeats = prometheus.NewCounterVec(prometheus.CounterOpts{
		Subsystem: routerSubsystem, Name: "kv_cache_events_sequence_repeats_total",
		Help: metricsutil.HelpMsgWithStability(
			"Total number of repeated KV-event sequence numbers on live streams with reset on loss", compbasemetrics.ALPHA),
	}, []string{podIdentifierLabel})
	// EventsMissed counts missed KV-event sequence numbers inferred from gaps.
	EventsMissed = prometheus.NewCounterVec(prometheus.CounterOpts{
		Subsystem: routerSubsystem, Name: "kv_cache_events_missed_total",
		Help: metricsutil.HelpMsgWithStability(
			"Total number of missed KV-event messages inferred from sequence gaps", compbasemetrics.ALPHA),
	}, []string{podIdentifierLabel})
	// EventsDropped counts KV-event messages dropped before indexing, labeled by
	// pod identifier and drop reason (e.g. "malformed_frame", "replay_cooldown", "decode_error",
	// "topic_pod_mismatch", "queue_full").
	EventsDropped = prometheus.NewCounterVec(prometheus.CounterOpts{
		Subsystem: routerSubsystem, Name: "kv_cache_events_dropped_total",
		Help: metricsutil.HelpMsgWithStability(
			"Total number of KV-event messages dropped before indexing", compbasemetrics.ALPHA),
	}, []string{podIdentifierLabel, reasonLabel})
	// EventsProcessingLag observes the elapsed time between the engine-emitted
	// batch timestamp and the indexer applying the batch, which is how stale the
	// index is for the pod the batch came from. Labeled by engine type and pod
	// identifier; CleanupSubscriber drops a pod's series with the subscriber.
	//
	// This is the only histogram here carrying a pod identity, so the ladder is
	// sized for that: 14 boundaries are 17 series per pod and engine, where
	// metricsutil.GeneralLatencyBuckets would be 38. It still reaches 120s,
	// which DefBuckets does not, for a backlogged engine or a ZMQ reconnect.
	// The identity comes from the fleet, so the series count follows the fleet
	// size rather than anything a client sends.
	EventsProcessingLag *prometheus.HistogramVec

	// IndexEvictions counts request keys removed by the memory backend's own
	// eviction paths, labeled by cause: "capacity" (the main-store LRU
	// bound), "clear" (a cleared pod's emptied keys), "empty"
	// (delete-on-empty after eviction).
	IndexEvictions = prometheus.NewCounterVec(prometheus.CounterOpts{
		Subsystem: routerSubsystem, Name: "kv_cache_index_evictions_by_cause_total",
		Help: metricsutil.HelpMsgWithStability(
			"Request keys removed by the backend's eviction paths, by cause",
			compbasemetrics.ALPHA),
	}, []string{reasonLabel})
	// IndexTruncatedEntries counts pods dropped by the per-key pod cap when a
	// key holds more pods than the cap allows.
	IndexTruncatedEntries = prometheus.NewCounter(prometheus.CounterOpts{
		Subsystem: routerSubsystem, Name: "kv_cache_index_truncated_entries_total",
		Help: metricsutil.HelpMsgWithStability(
			"Pods dropped by the index's per-key pod cap",
			compbasemetrics.ALPHA),
	})
	// IndexClearDuration observes the duration of index Clear calls.
	IndexClearDuration prometheus.Histogram
	// IndexResidentKeys and IndexResidentBytes report the memory backend's
	// residency, refreshed at the end of each mutating call.
	IndexResidentKeys = prometheus.NewGauge(prometheus.GaugeOpts{
		Subsystem: routerSubsystem, Name: "kv_cache_index_resident_keys",
		Help: metricsutil.HelpMsgWithStability(
			"Request keys resident in the index",
			compbasemetrics.ALPHA),
	})
	IndexResidentBytes = prometheus.NewGauge(prometheus.GaugeOpts{
		Subsystem: routerSubsystem, Name: "kv_cache_index_resident_bytes",
		Help: metricsutil.HelpMsgWithStability(
			"Estimated bytes resident in the index's structures",
			compbasemetrics.ALPHA),
	})
)

// Collectors returns a slice of all registered Prometheus collectors.
func Collectors() []prometheus.Collector {
	return []prometheus.Collector{
		Admissions, Evictions,
		LookupRequests, LookupHits, LookupLatency, MaxPodHitCount,
		DedupRemovedHashesSuppressed, DedupRemovedHashesForwarded, DedupFilterEntries,
		KVEventStoresSkipped, KVEventRemovalsSkipped, KVEventUnknownTagsSkipped,
		SubscriberActive, SubscriberReconnections, MessagesReceived, ZMQErrors,
		LiveOnlySubscribers, SnapshotLoadDuration,
		PoolQueueDepth, PoolCapacity,
		EventsSequenceGaps, EventsSequenceRepeats, EventsMissed, EventsDropped, EventsProcessingLag,
		IndexEvictions, IndexTruncatedEntries, IndexClearDuration,
		IndexResidentKeys, IndexResidentBytes,
	}
}

// RecordUnknownTagSkipped counts one event skipped for an unknown tag and
// returns the tag label value it was counted under, which differs from tag
// when the tag is empty or the limiter folds it.
func RecordUnknownTagSkipped(tag string) string {
	// An empty tag is not passed to the limiter, so a full cap cannot fold it.
	label := emptyTagLabel
	if tag != "" {
		label = unknownTagLimiter.Bound(tag)
	}
	KVEventUnknownTagsSkipped.WithLabelValues(label).Inc()
	return label
}

var subscriberMetricRefs = struct {
	sync.Mutex
	refs map[string]int
}{refs: make(map[string]int)}

// SubscriberMetrics owns one receiver's registration. Its mutable state is
// guarded by subscriberMetricRefs.
type SubscriberMetrics struct {
	podIdentifier string
	released      bool
}

// RetainSubscriberMetrics retains shared series for one registered receiver.
// Release runs after removal and receiver exit. Queued decode failures use
// the handle to avoid recreating series after release.
func RetainSubscriberMetrics(podIdentifier string) *SubscriberMetrics {
	subscriberMetricRefs.Lock()
	subscriberMetricRefs.refs[podIdentifier]++
	subscriberMetricRefs.Unlock()
	return &SubscriberMetrics{podIdentifier: podIdentifier}
}

// Release is idempotent; the final registration deletes the shared series.
func (m *SubscriberMetrics) Release() {
	subscriberMetricRefs.Lock()
	defer subscriberMetricRefs.Unlock()
	if m.released {
		return
	}
	m.released = true
	subscriberMetricRefs.refs[m.podIdentifier]--
	if subscriberMetricRefs.refs[m.podIdentifier] == 0 {
		delete(subscriberMetricRefs.refs, m.podIdentifier)
		CleanupSubscriber(m.podIdentifier)
	}
}

// RecordEventDropped ignores queued writes from a released receiver, including
// when another receiver has registered the same pod identifier.
func (m *SubscriberMetrics) RecordEventDropped(reason string) {
	subscriberMetricRefs.Lock()
	defer subscriberMetricRefs.Unlock()
	if !m.released && subscriberMetricRefs.refs[m.podIdentifier] > 0 {
		EventsDropped.WithLabelValues(m.podIdentifier, reason).Inc()
	}
}

// RecordProcessingLag observes a batch's apply lag under the receiver's pod
// identifier, on the terms RecordEventDropped applies: a batch the worker
// queue hands over after the receiver exits must not recreate a series that
// Release already deleted. The registration is read and the observation taken
// under one lock, so a release cannot land between them.
func (m *SubscriberMetrics) RecordProcessingLag(engineType string, lag float64) {
	subscriberMetricRefs.Lock()
	defer subscriberMetricRefs.Unlock()
	if !m.released && subscriberMetricRefs.refs[m.podIdentifier] > 0 {
		EventsProcessingLag.WithLabelValues(engineType, m.podIdentifier).Observe(lag)
	}
}

// CleanupSubscriber drops every per-pod kvevents series for podIdentifier so
// stale time series do not linger after a subscriber is removed. Callers must
// exclude all receivers using that identifier and wait for their metric writes
// to finish. Managed subscribers use SubscriberMetrics to coordinate this.
func CleanupSubscriber(podIdentifier string) {
	SubscriberReconnections.DeleteLabelValues(podIdentifier)
	MessagesReceived.DeleteLabelValues(podIdentifier)
	ZMQErrors.DeletePartialMatch(prometheus.Labels{podIdentifierLabel: podIdentifier})
	EventsSequenceGaps.DeleteLabelValues(podIdentifier)
	EventsSequenceRepeats.DeleteLabelValues(podIdentifier)
	EventsMissed.DeleteLabelValues(podIdentifier)
	EventsDropped.DeletePartialMatch(prometheus.Labels{podIdentifierLabel: podIdentifier})
	EventsProcessingLag.DeletePartialMatch(prometheus.Labels{podIdentifierLabel: podIdentifier})
}

// IsConfigurableHistogram reports whether name is a KV-cache histogram whose
// bucket edges can be overridden via ConfigureHistogramBuckets.
func IsConfigurableHistogram(name string) bool {
	_, ok := histogramRebuilders[name]
	return ok
}

// ConfigurableHistogramNames returns the names ConfigureHistogramBuckets
// accepts, for validation error messages.
func ConfigurableHistogramNames() []string {
	names := make([]string, 0, len(histogramRebuilders))
	for name := range histogramRebuilders {
		names = append(names, name)
	}
	slices.Sort(names)
	return names
}

// ConfigureHistogramBuckets rebuilds matching KV-cache histograms with custom
// bucket edges. It has no effect after Register, because a registered histogram
// cannot change its buckets.
func ConfigureHistogramBuckets(overrides map[string][]float64) {
	if len(overrides) == 0 {
		return
	}
	registerMetricsMu.Lock()
	defer registerMetricsMu.Unlock()
	if metricsRegistered {
		return
	}
	for name, edges := range overrides {
		if len(edges) == 0 {
			continue
		}
		if rebuild, ok := histogramRebuilders[name]; ok {
			rebuild(edges)
		}
	}
}

// Register registers all metrics with K8s registry.
func Register() {
	registerMetricsMu.Lock()
	defer registerMetricsMu.Unlock()
	if metricsRegistered {
		return
	}
	metricsRegistered = true
	metrics.Registry.MustRegister(Collectors()...)
}

// StartMetricsLogging spawns a goroutine that logs current metric values every
// interval until ctx ends.
func StartMetricsLogging(ctx context.Context, interval time.Duration) {
	go func() {
		ticker := time.NewTicker(interval)
		defer ticker.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-ticker.C:
				logMetrics(ctx)
			}
		}
	}()
}

func logMetrics(ctx context.Context) {
	var m dto.Metric

	err := Admissions.Write(&m)
	if err != nil {
		return
	}
	admissions := m.GetCounter().GetValue()

	err = Evictions.Write(&m)
	if err != nil {
		return
	}
	evictions := m.GetCounter().GetValue()

	err = LookupRequests.Write(&m)
	if err != nil {
		return
	}
	lookups := m.GetCounter().GetValue()

	var hitsMetric dto.Metric
	err = LookupHits.Write(&hitsMetric)
	if err != nil {
		return
	}
	hits := hitsMetric.GetCounter().GetValue()

	var latencyMetric dto.Metric
	err = LookupLatency.Write(&latencyMetric)
	if err != nil {
		return
	}
	latencyCount := latencyMetric.GetHistogram().GetSampleCount()
	latencySum := latencyMetric.GetHistogram().GetSampleSum()

	latencyAvg := 0.0
	if latencyCount > 0 {
		latencyAvg = latencySum / float64(latencyCount)
	}

	var maxPodHitMetric dto.Metric
	err = MaxPodHitCount.Write(&maxPodHitMetric)
	if err != nil {
		return
	}
	maxPodHitCount := maxPodHitMetric.GetCounter().GetValue()

	log.FromContext(ctx).WithName("metrics").Info("metrics beat",
		"admissions", admissions,
		"evictions", evictions,
		"lookups", lookups,
		"hits", hits,
		"max_pod_hit_count", maxPodHitCount,
		"latency_count", latencyCount,
		"latency_sum", latencySum,
		"latency_avg", latencyAvg,
	)
}
