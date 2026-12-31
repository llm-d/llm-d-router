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

package kvevents

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/fnv"
	"math"
	"net"
	"net/netip"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/cespare/xxhash/v2"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/trace"
	tracenoop "go.opentelemetry.io/otel/trace/noop"
	"golang.org/x/sync/semaphore"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
)

const (
	defaultEventSourceDeviceTier = kvcache.GPUTier
	defaultPodSelector           = ""
	defaultMaxConcurrentReplays  = 8
	defaultMaxQueueDepth         = 16384
)

// normalizeDeviceTier lowercases an event's device tier and defaults an empty
// value to the GPU source tier. Store and remove events that mean the same tier
// must normalize identically so they build equal PodEntries and dedup scopes;
// keeping this in one place prevents the two call sites from drifting apart.
func normalizeDeviceTier(deviceTier string) string {
	if deviceTier == "" {
		return defaultEventSourceDeviceTier
	}
	return strings.ToLower(deviceTier)
}

// namespacedEngineKey scopes an engine hash to the pod's model; vLLM's hash omits it.
// Uses the topic model, not the LoRA name, because removal events carry no adapter.
func namespacedEngineKey(modelSeed, hash uint64) kvblock.BlockHash {
	var b [16]byte
	binary.LittleEndian.PutUint64(b[:8], modelSeed)
	binary.LittleEndian.PutUint64(b[8:], hash)
	return kvblock.BlockHash(xxhash.Sum64(b[:]))
}

func isPrefixIndexableSpecKind(kind KVCacheSpecKind) bool {
	switch kind {
	case KVCacheSpecKindFullAttention, KVCacheSpecKindMlaAttention, KVCacheSpecKindSinkFull:
		return true
	default:
		return false
	}
}

// isWindowIndexedSpecKind reports whether a hit needs only the last blocks of a
// group of this kind: the window for a sliding-window group, and for a Mamba
// group the one block that holds the state to resume from.
func isWindowIndexedSpecKind(kind KVCacheSpecKind) bool {
	return kind == KVCacheSpecKindSlidingWindow || kind == KVCacheSpecKindMamba
}

// maxCacheKindLabelValues caps the distinct cache_kind label values beyond the
// pinned known kinds. The kind is read from the KV event payload, so it can be
// any byte string.
const maxCacheKindLabelValues = 32

var cacheKindLimiter = newCacheKindLimiter()

// newCacheKindLimiter pins the known kinds, so they keep their own label after
// bogus kinds fill the cap.
func newCacheKindLimiter() *metricsutil.BoundedLabel {
	limiter := metricsutil.NewBoundedLabel(maxCacheKindLabelValues)
	for _, kind := range []KVCacheSpecKind{
		KVCacheSpecKindFullAttention,
		KVCacheSpecKindMlaAttention,
		KVCacheSpecKindSlidingWindow,
		KVCacheSpecKindSlidingWindowMla,
		KVCacheSpecKindMamba,
		KVCacheSpecKindChunkedLocal,
		KVCacheSpecKindSinkFull,
		KVCacheSpecKindEncoder,
		KVCacheSpecKindCross,
		KVCacheSpecKindUnknown,
	} {
		limiter.Pin(string(kind))
	}
	return limiter
}

func cacheKindLabel(kind KVCacheSpecKind) string {
	if kind == "" {
		return string(KVCacheSpecKindUnknown)
	}
	return cacheKindLimiter.Bound(string(kind))
}

// engineBlockSize returns ev's declared block size. Events without one fall
// back to tokens per block hash.
func engineBlockSize(ev *BlockStoredEvent) int {
	if ev.BlockSize <= 0 && len(ev.BlockHashes) > 0 {
		return len(ev.Tokens) / len(ev.BlockHashes)
	}
	return ev.BlockSize
}

// subCanonicalStore reports whether ev's engine blocks are smaller than the
// canonical block size.
func subCanonicalStore(ev *BlockStoredEvent, canonicalBlockSize int) bool {
	size := engineBlockSize(ev)
	return size > 0 && size < canonicalBlockSize
}

// reasonUnresolvedSubCanonicalParent labels a skipped sub-canonical store whose
// parent resolves to no position on the canonical hash chain.
const reasonUnresolvedSubCanonicalParent = "unresolved_sub_canonical_parent"

// reasonUnresolvedParent labels a skipped store whose parent block the index
// does not map, so that its blocks have no position on the hash chain.
const reasonUnresolvedParent = "unresolved_parent"

// reasonUnresolvedBlocks labels a skipped store without tokens, such as the
// offload of a stored block, none of whose blocks the index maps.
const reasonUnresolvedBlocks = "unresolved_blocks"

// reasonIndexReadFailed labels a skipped store whose parent or blocks the index
// could not look up, such as during an outage of its Redis server.
const reasonIndexReadFailed = "index_read_failed"

// skipReason returns the reason for a store skipped after GetRequestKey returned
// err: unresolved when the index has no request key, and reasonIndexReadFailed when
// it could not be read.
func skipReason(err error, unresolved string) string {
	if err == nil || errors.Is(err, kvblock.ErrNoRequestKey) {
		return unresolved
	}
	return reasonIndexReadFailed
}

// anchorableStore reports whether ev's engine blocks are smaller than the
// canonical block, divide it evenly and carry their tokens, so that each one
// has a position on the canonical hash chain.
func anchorableStore(ev *BlockStoredEvent, canonicalBlockSize int) bool {
	size := engineBlockSize(ev)
	return ev.LookaheadToken == nil && subCanonicalStore(ev, canonicalBlockSize) &&
		canonicalBlockSize%size == 0 && len(ev.Tokens) > 0 && len(ev.Tokens) == size*len(ev.BlockHashes)
}

// coveredEngineKeys drops the engine keys of a sub-canonical store that start
// past its last full canonical block. Index.Add maps engine keys to request
// keys by their count ratio, which matches token positions only once those
// trailing keys are gone.
func coveredEngineKeys(ev *BlockStoredEvent, engineKeys []kvblock.BlockHash,
	numRequestKeys, canonicalBlockSize int,
) []kvblock.BlockHash {
	if !subCanonicalStore(ev, canonicalBlockSize) {
		return engineKeys
	}
	size := engineBlockSize(ev)
	covered := (numRequestKeys*canonicalBlockSize + size - 1) / size
	return engineKeys[:min(covered, len(engineKeys))]
}

func blockStoredEventDigestible(
	ev *BlockStoredEvent, specKind KVCacheSpecKind, canonicalBlockSize int, allowSubCanonical bool,
) (bool, string) {
	if ev.UnsupportedLookahead {
		return false, "unsupported_lookahead"
	}
	if ev.LookaheadToken != nil {
		if ev.BlockSize <= 0 {
			return false, "invalid_block_size"
		}
		if len(ev.Tokens)%ev.BlockSize != 0 || len(ev.Tokens)/ev.BlockSize != len(ev.BlockHashes) {
			return false, "non_dense_block_span"
		}
	}
	if ev.GroupIdx == nil {
		return true, ""
	}
	if len(ev.Tokens) > 0 {
		if ev.BlockSize <= 0 {
			return false, "invalid_block_size"
		}
		if len(ev.Tokens)%ev.BlockSize != 0 || len(ev.Tokens)/ev.BlockSize != len(ev.BlockHashes) {
			return false, "non_dense_block_span"
		}
	}
	if !isPrefixIndexableSpecKind(specKind) {
		return false, "unsupported_cache_kind"
	}
	// Bigram keys follow the engine block size, not the canonical one.
	if ev.LookaheadToken == nil && len(ev.Tokens) > 0 && len(ev.Tokens) < canonicalBlockSize && !allowSubCanonical {
		return false, "incomplete_canonical_block"
	}
	return true, ""
}

// Config holds the configuration for the event processing pool.
type Config struct {
	// ZMQEndpoint binds one SUB socket that every engine publishes to (e.g.,
	// "tcp://127.0.0.1:5557"). The socket cannot tell publishers apart, so the
	// pod identity comes from the topic and any peer that reaches the socket
	// can publish events under any pod's identity. Binding a non-loopback
	// address therefore requires AllowUntrustedPublishers. Per-pod
	// subscriptions (DiscoverPods) attribute events to the dialed pod instead.
	ZMQEndpoint string `json:"zmqEndpoint,omitempty"`
	// AllowUntrustedPublishers lets ZMQEndpoint bind a non-loopback address.
	// Set it only when network policy limits who can reach the socket.
	AllowUntrustedPublishers bool `json:"allowUntrustedPublishers,omitempty"`
	// TopicFilter is the ZMQ subscription filter (e.g., "kv@").
	TopicFilter string `json:"topicFilter"`
	// Concurrency is the number of parallel workers to run.
	Concurrency int `json:"concurrency"`
	// MaxQueueDepth is the queue length at which a worker's queue refuses live
	// events. README.md describes how the pod recovers. Default: 16384.
	MaxQueueDepth int `json:"maxQueueDepth,omitempty"`
	// EngineType selects the inference engine adapter ("vllm" or "sglang").
	// Default: "vllm".
	EngineType string `json:"engineType,omitempty"`
	// Tracing enables the receive, process and decode spans this package emits,
	// and the index spans of the writes they cause. KV events arrive at many
	// times the inference request rate, so those spans are opt-in: with a shared
	// head sampler, always-on event spans would crowd request traces out of the
	// exported volume.
	Tracing bool `json:"tracing,omitempty"`
	// IndexSlidingWindowGroups, when true, indexes the stores and removals of
	// sliding-window and Mamba KV cache groups into the Pool's WindowIndex,
	// keyed by group. A sliding-window group is indexed once its window size is
	// known. The prefix index that scoring reads never receives them.
	IndexSlidingWindowGroups bool `json:"indexSlidingWindowGroups,omitempty"`
	// WindowIndexConfig sizes the WindowIndex. Nil selects the in-memory index
	// defaults.
	WindowIndexConfig *kvblock.InMemoryIndexConfig `json:"windowIndexConfig,omitempty"`
	// DiscoverPods enables the Kubernetes pod reconciler for automatic
	// per-pod subscriber management. When enabled, the reconciler watches
	// Kubernetes pods and creates/removes ZMQ subscribers dynamically.
	DiscoverPods bool `json:"discoverPods"`
	// EventRecordingPath enables wire-event recording when set: every event
	// message the pool queues is appended to this file as a length-delimited
	// record, capturing the stream Pool.ReplayFile feeds back. Events refused at
	// MaxQueueDepth are not recorded. Records buffer and flush in batches; the final
	// buffered bytes reach the file when the pool shuts down, so a pool whose owner
	// never calls Shutdown loses the tail of its recording. Leave it unset outside
	// a capture or replay session.
	EventRecordingPath string `json:"eventRecordingPath,omitempty"`
	// PodDiscoveryConfig holds the configuration for pod discovery.
	// Only used when DiscoverPods is true.
	PodDiscoveryConfig *PodDiscoveryConfig `json:"podDiscoveryConfig,omitempty"`
}

// PodDiscoveryConfig holds configuration for the Kubernetes pod reconciler.
type PodDiscoveryConfig struct {
	// PodLabelSelector is a label selector string for filtering which pods to watch.
	// Empty matches every pod.
	// Example: "app=vllm" or "app=vllm,tier=gpu"
	PodLabelSelector string `json:"podLabelSelector"`
	// PodNamespace limits the reconciler to watch pods in a specific namespace.
	// If empty, watches all namespaces (requires appropriate RBAC).
	PodNamespace string `json:"podNamespace,omitempty"`
	// SocketPort is the port number where vLLM pods expose their ZMQ socket.
	// The reconciler will connect to tcp://<PodIP>:<SocketPort>
	// Default: 5557
	SocketPort int `json:"socketPort"`
	// Deprecated: ReplaySocketPort is ignored. Subscribers recover from the
	// snapshot served at SnapshotSocketPort.
	ReplaySocketPort int `json:"replaySocketPort,omitempty"`
	// SnapshotSocketPort is the port where vLLM or SGLang pods serve KV cache
	// snapshots, offset by rank like SocketPort. Disabled when not set (0 or
	// negative).
	SnapshotSocketPort int `json:"snapshotSocketPort,omitempty"`
	// GrpcBasePort is the base port of the engine's per-rank GetServerInfo
	// gRPC servers, offset by rank index like SocketPort. When set, the
	// KV-events subscriber asks each rank for its global DP rank and dials
	// SocketPort + that rank, so rank numbering that restarts per node still
	// reaches the right publisher. Zero keeps the rank-index behavior.
	GrpcBasePort int `json:"grpcBasePort,omitempty"`
	// MaxConcurrentReplays bounds the snapshot loads in flight across the
	// pool's subscribers. A snapshot's timeout starts once it holds a slot, so
	// a load that waits for one does not fail.
	// Default: 8.
	MaxConcurrentReplays int `json:"maxConcurrentReplays,omitempty"`
	// EvictorSocketPort is the port where a filesystem KV cache evictor on the
	// pod publishes the blocks it deleted. Every rank of the pod reads the same
	// port. Disabled when not set.
	EvictorSocketPort int `json:"evictorSocketPort,omitempty"`
	// EvictorDeviceTier is the tier that the engine's own events give the blocks
	// the evictor deletes.
	// Default: "storage", as vLLM's fs tier reports them.
	EvictorDeviceTier string `json:"evictorDeviceTier,omitempty"`
}

// DefaultPodReconcilerConfig returns a default configuration for the pod reconciler.
func DefaultPodReconcilerConfig() *PodDiscoveryConfig {
	return &PodDiscoveryConfig{
		PodLabelSelector: defaultPodSelector,
		SocketPort:       5557,
	}
}

// DefaultConfig returns a default configuration for the event processing pool.
func DefaultConfig() *Config {
	return &Config{
		TopicFilter:        "kv@",
		Concurrency:        4,
		DiscoverPods:       true,
		PodDiscoveryConfig: DefaultPodReconcilerConfig(),
	}
}

// isLocalZMQEndpoint reports whether a bound ZMQ endpoint is reachable only
// from the local host: an ipc or inproc transport, or a tcp bind on a loopback
// address. Wildcards (*, 0.0.0.0, ::) and every other address are not local.
func isLocalZMQEndpoint(endpoint string) bool {
	if strings.HasPrefix(endpoint, "ipc://") || strings.HasPrefix(endpoint, "inproc://") {
		return true
	}
	hostPort, ok := strings.CutPrefix(endpoint, "tcp://")
	if !ok {
		return false
	}
	host, _, err := net.SplitHostPort(hostPort)
	if err != nil {
		return false
	}
	if host == "localhost" {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

// Pool is a sharded worker pool that processes events from ZMQ subscribers.
// It ensures that events for the same PodIdentifier are processed in order.
// Pool keeps transient event-stream state while durable key mappings are
// delegated to the Index.
type Pool struct {
	queues         []*shardQueue
	concurrency    int // can replace use with len(queues)
	index          kvblock.Index
	tokenProcessor kvblock.TokenProcessor
	adapter        EngineAdapter
	// engineType labels the lag metric. Resolved once from the configuration so
	// the label matches the adapter NewAdapter selected.
	engineType   string
	consumer     EventConsumer
	groupCatalog *kvblock.GroupCatalog
	cacheFormats *kvblock.CacheFormatCatalog
	// windowIndex holds sliding-window group entries; nil unless
	// Config.IndexSlidingWindowGroups is set.
	windowIndex kvblock.Index
	// dedup lives in the Pool, not as an Index decorator, because its scope is
	// built from event fields absent from the Index.Evict signature (device
	// tier, KV-cache group, DP rank) and a store must be counted only after
	// Index.Add succeeds — both of which only the Pool observes.
	// On a view from kvblock.BatchWrites, Add succeeds once the write is queued.
	dedup *eventDedupFilter
	// anchors lets a sub-canonical store chain from a parent that ends mid
	// canonical block.
	anchors *partialBlockAnchors
	// tracer is resolved once: tracing.Tracer rebuilds its instrumentation
	// options on every call, which is not free on the per-message event path.
	// Nil when Config.Tracing is unset, which is what startSpan tests to skip
	// span construction on the default path.
	tracer trace.Tracer
	// eventFreshness is the indexer's view of how current each pod's blocks
	// are. Nil until SetEventFreshness wires it.
	eventFreshness *kvcache.EventFreshness
	// replayLimiter is shared by every subscriber of the pool, so a burst of
	// joining pods does not load all of their snapshots at once.
	replayLimiter   *semaphore.Weighted
	snapshotTimeout time.Duration
	// recorder is the sink of Config.EventRecordingPath, nil without one.
	recorder *eventRecorder
	wg       sync.WaitGroup
	// queueDepth mirrors the number of tasks queued across all shards. It is
	// tracked incrementally rather than by summing queue.Len() so that the
	// depth gauge stays O(1) on the enqueue/dequeue hot path.
	queueDepth atomic.Int64

	// loggedUnknownTags holds the tag label values already logged, so each
	// is logged once per pool.
	loggedUnknownTags sync.Map

	// loggedSkewedPods holds the pods whose batches arrived stamped ahead of
	// this host's clock, so that is logged once per pod rather than per batch.
	loggedSkewedPods sync.Map
}

// NewPool creates a Pool with a sharded worker setup.
// Subscribers are managed by SubscriberManager which is controlled by the pod
// reconciler.
//
// Side effect: it registers the kvcache metrics with the controller-runtime
// registry so that the kvevents metrics are scraped wherever a pool runs.
// Registration is idempotent (guarded by a sync.Once).
func NewPool(cfg *Config, index kvblock.Index, tokenProcessor kvblock.TokenProcessor,
	adapter EngineAdapter,
) (*Pool, error) {
	if cfg == nil {
		cfg = DefaultConfig()
	}
	if cfg.Concurrency <= 0 {
		return nil, fmt.Errorf("kvEventsConfig.concurrency must be positive, got %d", cfg.Concurrency)
	}
	if cfg.ZMQEndpoint != "" && !cfg.AllowUntrustedPublishers && !isLocalZMQEndpoint(cfg.ZMQEndpoint) {
		return nil, fmt.Errorf("kvEventsConfig.zmqEndpoint %q binds a non-loopback address, so any network peer can publish "+
			"KV events under any pod's identity; drop zmqEndpoint and have each engine bind its own PUB socket, "+
			"which the EPP subscribes to by default, or set kvEventsConfig.allowUntrustedPublishers", cfg.ZMQEndpoint)
	}

	if cfg.MaxQueueDepth < 0 {
		return nil, fmt.Errorf("kvEventsConfig.maxQueueDepth must not be negative, got %d", cfg.MaxQueueDepth)
	}
	maxQueueDepth := cfg.MaxQueueDepth
	if maxQueueDepth == 0 {
		maxQueueDepth = defaultMaxQueueDepth
	}
	maxConcurrentReplays := defaultMaxConcurrentReplays
	if pd := cfg.PodDiscoveryConfig; pd != nil {
		if pd.GrpcBasePort < 0 {
			return nil, fmt.Errorf(
				"podDiscoveryConfig.grpcBasePort must not be negative, got %d",
				pd.GrpcBasePort)
		}
		if pd.EvictorSocketPort < 0 {
			return nil, fmt.Errorf("kvEventsConfig.podDiscoveryConfig.evictorSocketPort must not be negative, got %d",
				pd.EvictorSocketPort)
		}
		if pd.MaxConcurrentReplays < 0 {
			return nil, fmt.Errorf("kvEventsConfig.podDiscoveryConfig.maxConcurrentReplays must not be negative, got %d",
				pd.MaxConcurrentReplays)
		}
		if pd.MaxConcurrentReplays > 0 {
			maxConcurrentReplays = pd.MaxConcurrentReplays
		}
	}

	p := &Pool{
		queues:          make([]*shardQueue, cfg.Concurrency),
		concurrency:     cfg.Concurrency,
		index:           index,
		engineType:      engineTypeOrDefault(cfg.EngineType),
		tokenProcessor:  tokenProcessor,
		adapter:         adapter,
		groupCatalog:    kvblock.NewGroupCatalog(),
		cacheFormats:    kvblock.NewCacheFormatCatalog(),
		dedup:           newEventDedupFilter(),
		anchors:         newPartialBlockAnchors(),
		tracer:          newEventTracer(cfg.Tracing),
		replayLimiter:   semaphore.NewWeighted(int64(maxConcurrentReplays)),
		snapshotTimeout: snapshotTimeout,
	}
	if cfg.EventRecordingPath != "" {
		recorder, err := newEventRecorder(cfg.EventRecordingPath)
		if err != nil {
			return nil, fmt.Errorf("failed to open event recording sink: %w", err)
		}
		p.recorder = recorder
	}

	if cfg.IndexSlidingWindowGroups {
		windowIndex, err := kvblock.NewInMemoryIndex(cfg.WindowIndexConfig)
		if err != nil {
			return nil, fmt.Errorf("failed to create the sliding-window index: %w", err)
		}
		// The residency gauges are unlabeled and describe the prefix index.
		windowIndex.LeaveResidencyGauges()
		p.windowIndex = windowIndex
	}

	for i := 0; i < p.concurrency; i++ {
		p.queues[i] = newShardQueue(maxQueueDepth)
	}

	metrics.Register()

	return p, nil
}

// Span start options are built once. Passing them variadically at each call
// site allocates a fresh slice per message.
var (
	consumerSpanOptions = []trace.SpanStartOption{trace.WithSpanKind(trace.SpanKindConsumer)}
	internalSpanOptions = []trace.SpanStartOption{trace.WithSpanKind(trace.SpanKindInternal)}
)

// disabledSpan stands in for a real span when event tracing is off. A single
// package-level value keeps the default path free of allocation while call
// sites use the span unconditionally.
var disabledSpan trace.Span = tracenoop.Span{}

// newEventTracer returns the event-pipeline tracer, or nil when event tracing
// is disabled. Resolving it once keeps the per-message path clear of
// tracing.Tracer's per-call option building.
func newEventTracer(enabled bool) trace.Tracer {
	if !enabled {
		return nil
	}
	return tracing.Tracer(TracerScope)
}

// startSpan opens a pipeline span, or leaves ctx untouched and returns a span
// that records nothing when event tracing is disabled. The default path skips
// Start rather than relying on a no-op tracer, which still builds an option
// slice and a context per call. See Config.Tracing.
func (p *Pool) startSpan(ctx context.Context, name string, opts []trace.SpanStartOption) (context.Context, trace.Span) {
	if p.tracer == nil {
		return ctx, disabledSpan
	}
	return p.tracer.Start(ctx, name, opts...)
}

// indexFor returns the index for a write made while handling a KV event. When
// ctx carries a span (event tracing is on), the traced index nests the write
// under it. Otherwise the write skips the tracing wrapper, which would start a
// trace of its own for every KV event. The check covers both a pool's own
// subscriptions and batches handed over through ProcessEvents, whose source
// decides whether event spans exist.
func (p *Pool) indexFor(ctx context.Context) kvblock.Index {
	if trace.SpanContextFromContext(ctx).IsValid() {
		return p.index
	}
	return kvblock.WithoutTracing(p.index)
}

// addQueueDepth adjusts the tracked queue depth by delta and publishes the new
// total to the depth gauge.
func (p *Pool) addQueueDepth(delta int64) {
	metrics.PoolQueueDepth.Set(float64(p.queueDepth.Add(delta)))
}

// SetEventFreshness wires the tracker the index reports from. The indexer owns
// it because it is constructed first; the pool is the only writer.
//
// Set it on whichever pool indexes. A subscribing pool that hands batches to a
// consumer indexes into the consumer's index and the consumer records there,
// so setting it on both would record one batch twice, under two spans.
func (p *Pool) SetEventFreshness(freshness *kvcache.EventFreshness) {
	p.eventFreshness = freshness
}

// GroupCatalog returns the KV cache group metadata learned from events.
func (p *Pool) GroupCatalog() *kvblock.GroupCatalog {
	return p.groupCatalog
}

// WindowIndex returns the index of sliding-window and Mamba group entries, or nil
// unless Config.IndexSlidingWindowGroups is set.
func (p *Pool) WindowIndex() kvblock.Index {
	return p.windowIndex
}

// windowStoreBlockSize is the engine block size of a window index store. A
// CPU-tier store comes as a placeholder with block_size 0 and no tokens; it
// copies GPU blocks, so it takes the size the group's GPU stores reported.
func (p *Pool) windowStoreBlockSize(podIdentifier string, ev *BlockStoredEvent) int {
	if ev.BlockSize > 0 {
		return ev.BlockSize
	}
	if ev.GroupIdx != nil {
		if meta, found := p.groupCatalog.Get(podIdentifier, kvblock.GroupID(*ev.GroupIdx)); found && meta.BlockSize > 0 {
			return meta.BlockSize
		}
	}
	return engineBlockSize(ev)
}

// windowGroup reports whether the window index can hold the pod's group: a
// sliding-window group with a known window size, or a Mamba group.
func (p *Pool) windowGroup(podIdentifier string, groupIdx *int) bool {
	if groupIdx == nil {
		return false
	}
	meta, found := p.groupCatalog.Get(podIdentifier, kvblock.GroupID(*groupIdx))
	if !found {
		return false
	}
	switch KVCacheSpecKind(meta.Kind) {
	case KVCacheSpecKindMamba:
		return true
	case KVCacheSpecKindSlidingWindow:
		return meta.SlidingWindowSize != nil && *meta.SlidingWindowSize > 0
	default:
		return false
	}
}

// CacheFormats returns per-pod cache formats learned from store events.
func (p *Pool) CacheFormats() *kvblock.CacheFormatCatalog {
	return p.cacheFormats
}

// learnCacheFormat records the cache format a store shows. Connectors such as
// LMCache publish plain stores for a pod whose engine hashes lookahead tokens,
// so a plain store does not replace a LookaheadHashed format.
func (p *Pool) learnCacheFormat(podIdentifier string, format kvblock.CacheFormat) {
	if current, ok := p.cacheFormats.Get(podIdentifier); ok && current.LookaheadHashed && !format.Bigram {
		return
	}
	p.cacheFormats.Learn(podIdentifier, format)
}

// batchIndex is the prefix index as processEventBatch writes to it.
type batchIndex struct {
	kvblock.Index
	// flush is the flush function of kvblock.BatchWrites.
	flush func(context.Context) error
	// formats are the cache formats of the queued stores. A request that finds
	// a pod's format looks its blocks up under it, so they are learned once the
	// stores are written.
	formats []kvblock.CacheFormat
}

// learnStoreFormat leaves the format of a queued store to flushIndex.
func (p *Pool) learnStoreFormat(index *batchIndex, podIdentifier string, format kvblock.CacheFormat) {
	if index.flush == nil {
		p.learnCacheFormat(podIdentifier, format)
		return
	}
	if n := len(index.formats); n == 0 || index.formats[n-1] != format {
		index.formats = append(index.formats, format)
	}
}

func (p *Pool) flushIndex(ctx context.Context, index *batchIndex, podIdentifier string) {
	if index.flush == nil {
		return
	}
	if err := index.flush(ctx); err != nil {
		log.FromContext(ctx).V(logging.DEBUG).Error(err, "Failed to write an event batch to the index",
			"podIdentifier", podIdentifier)
	}
	for _, format := range index.formats {
		p.learnCacheFormat(podIdentifier, format)
	}
	index.formats = nil
}

// Start begins the worker pool.
// It is non-blocking.
func (p *Pool) Start(ctx context.Context) {
	logger := log.FromContext(ctx)
	logger.Info("Starting sharded event processing pool", "workers", p.concurrency)

	metrics.PoolCapacity.Set(float64(p.concurrency))

	p.wg.Add(p.concurrency)
	for i := 0; i < p.concurrency; i++ {
		// Each worker is given its own dedicated queue shard.
		go p.worker(ctx, i)
	}
}

// Shutdown gracefully stops the pool and its global subscriber if present.
func (p *Pool) Shutdown(ctx context.Context) {
	logger := log.FromContext(ctx)
	logger.Info("Shutting down event processing pool...")

	for _, queue := range p.queues {
		queue.ShutDown()
	}

	p.wg.Wait()

	if p.recorder != nil {
		if err := p.recorder.Close(); err != nil {
			logger.Error(err, "Failed to flush the event recording sink")
		}
	}

	// Tasks still queued at shutdown are dropped with the queues, so reset the
	// depth rather than leaving the gauge pinned at the undrained count.
	p.queueDepth.Store(0)
	metrics.PoolQueueDepth.Set(0)

	logger.Info("event processing pool shut down.")
}

// AddTask is called by the subscriber to add a message to the processing queue.
// It records the message when event recording is configured, then dispatches
// it to a queue. Config.MaxQueueDepth does not apply to it.
func (p *Pool) AddTask(task *RawMessage) {
	if p.recorder != nil {
		p.recorder.record(task)
	}
	p.dispatch(task)
}

func (p *Pool) offerLive(task *RawMessage) bool {
	if !p.queueFor(task).offer(task) {
		return false
	}
	if p.recorder != nil {
		p.recorder.record(task)
	}
	p.addQueueDepth(1)
	return true
}

func (p *Pool) dispatch(task *RawMessage) {
	p.queueFor(task).Add(task)
	p.addQueueDepth(1)
}

// queueFor hashes the sharding key to select a queue, ensuring messages for
// the same source endpoint always go to the same worker (ordered queue).
func (p *Pool) queueFor(task *RawMessage) *shardQueue {
	key := task.SourceEndpoint
	if key == "" {
		key = p.adapter.ShardingKey(task)
	}
	// Use an FNV-1a hash to deterministically select a queue.
	h := fnv.New32a()
	_, _ = h.Write([]byte(key)) // never fails
	return p.queues[int64(h.Sum32())%int64(p.concurrency)]
}

// worker is the main processing loop for a single worker goroutine.
// It processes messages from its dedicated queue using the workqueue pattern.
func (p *Pool) worker(ctx context.Context, workerIndex int) {
	defer p.wg.Done()
	queue := p.queues[workerIndex]
	for {
		task, shutdown := queue.Get()
		if shutdown {
			return
		}

		// Use a nested func to ensure Done is always called.
		func(task *RawMessage) {
			defer queue.Done(task)
			p.processRawMessage(ctx, task)
			// Task succeeded, remove it from the queue.
			queue.Forget(task)
		}(task)
		p.addQueueDepth(-1)

		// Check if context was cancelled after processing a task.
		select {
		case <-ctx.Done():
			return
		default:
		}
	}
}

func (p *Pool) resetSource(ctx context.Context, msg *RawMessage) {
	podID := msg.SourceEndpoint
	if podID == "" {
		podID = p.adapter.ShardingKey(msg)
	}
	if msg.deviceTier != "" {
		p.resetTier(ctx, podID, msg)
		return
	}
	if msg.retire {
		// An endpoint that comes back at this address is a different pod and
		// reports its own clock. Dropping the entry also keeps the map from
		// holding every address that has ever been retired.
		p.loggedSkewedPods.Delete(podID)
	}
	if p.consumer != nil {
		source := EventSource{
			Endpoint: podID, Sequence: msg.Sequence, Retired: msg.retire,
			Resync: msg.resync,
		}
		if err := p.consumer.Reset(ctx, source); err != nil {
			log.FromContext(ctx).Error(err, "Failed to reset KV event consumer", "endpoint", podID)
		}
		return
	}
	p.clearPod(ctx, podID, msg.retire)
}

// processRawMessage decodes the raw message payload using the adapter and processes the resulting event batch.
func (p *Pool) processRawMessage(ctx context.Context, msg *RawMessage) {
	logger := log.FromContext(ctx)
	if msg.reset {
		p.resetSource(ctx, msg)
		return
	}

	// Parent to the receive span while keeping the worker's context for
	// cancellation, so index operations below land in the message's trace.
	// The queue handoff stays inside one process, so the parent is local: a
	// remote parent selects a different ParentBased sampler branch.
	if msg.SpanContext != nil {
		ctx = trace.ContextWithSpanContext(ctx, *msg.SpanContext)
	}

	ctx, span := p.startSpan(ctx, "events_process", consumerSpanOptions)
	defer span.End()
	// Guards every attribute block in this package: a span the sampler dropped
	// reports IsRecording false, so those messages skip attribute construction
	// too, not just the ones with tracing off.
	tracingActive := span.IsRecording()
	if tracingActive {
		span.SetAttributes(
			semconv.LLMDKVCacheEventsTopic(msg.Topic),
			semconv.LLMDKVCacheEventsPayloadSizeBytes(len(msg.Payload)),
		)
	}

	podID, modelName, batch, err := p.decode(ctx, msg)
	if err != nil {
		if msg.subscriberMetrics != nil {
			msg.subscriberMetrics.RecordEventDropped("decode_error")
		} else {
			metrics.EventsDropped.WithLabelValues(subscriberLabel(msg), "decode_error").Inc()
		}
		if tracingActive {
			span.SetStatus(codes.Error, err.Error())
		}
		logger.Error(err, "Failed to parse message")
		if msg.resetOnDecodeError {
			p.resetSource(ctx, msg)
		}
		return
	}

	if msg.SourceEndpoint != "" {
		if !topicNamesSource(podID, msg.SourceEndpoint) {
			if msg.subscriberMetrics != nil {
				msg.subscriberMetrics.RecordEventDropped("topic_pod_mismatch")
			} else {
				metrics.EventsDropped.WithLabelValues(subscriberLabel(msg), "topic_pod_mismatch").Inc()
			}
			if tracingActive {
				span.SetStatus(codes.Error, "topic names another pod")
			}
			logger.V(logging.DEBUG).Info("Dropping KV events whose topic names another pod",
				"topic", msg.Topic, "sourceEndpoint", msg.SourceEndpoint)
			return
		}
		podID = msg.SourceEndpoint
	}
	if tracingActive {
		span.SetAttributes(
			semconv.LLMDKVCacheEventsPodID(podID),
			semconv.LLMDKVCacheEventsEventCount(len(batch.Events)),
		)
	}

	for _, tag := range batch.SkippedTags {
		label := metrics.RecordUnknownTagSkipped(tag)
		_, inMap := p.loggedUnknownTags.LoadOrStore(label, struct{}{})
		if !inMap {
			logger.Info("Skipping KV events with an unknown tag",
				"tag", label, "podIdentifier", podID, "modelName", modelName)
		}
	}

	if msg.deviceTier != "" {
		batch.Events = tierRemovals(batch.Events, msg.deviceTier)
	}

	applied := true
	if p.consumer != nil {
		source := EventSource{
			Endpoint: podID, ModelName: modelName, Sequence: msg.Sequence,
			Resync: msg.resync, Replayed: msg.replayed, Evictor: msg.deviceTier != "",
		}
		if err := p.consumer.ProcessEvents(ctx, source, batch); err != nil {
			logger.Error(err, "Failed to consume KV events", "endpoint", podID)
			p.clearPod(ctx, podID, false)
			applied = false
		}
	} else {
		p.processEventBatch(ctx, &batch, podID, modelName)
	}

	// Lag is the age of the index for this pod, so it is measured once the
	// batch has reached the index rather than when it was decoded. A replayed
	// batch carries the original engine timestamp and would report the age of
	// the snapshot, not of live indexing.
	// An evictor's stream says nothing about how current the engine's is.
	if applied && !msg.replayed && msg.deviceTier == "" {
		if eventTime, ok := eventBatchTime(batch.Timestamp); ok {
			lag, measured := p.observeApplyLag(eventTime, msg)
			if !measured {
				// A clock ahead of this host leaves every batch from that pod
				// unobserved, so the empty lag series and the absent index
				// freshness have a cause an operator can find. Logged once per
				// pod, since the condition holds until a clock moves.
				if _, logged := p.loggedSkewedPods.LoadOrStore(podID, struct{}{}); !logged {
					logger.Info("KV event batch is stamped ahead of this host's clock, leaving its apply lag and index freshness unobserved",
						"podIdentifier", podID, "modelName", modelName, "skewSeconds", -lag)
				}
			} else if tracingActive {
				span.SetAttributes(semconv.LLMDKVCacheEventsApplyLagSeconds(lag))
			}
			// Freshness describes the index, which the matcher reports with
			// event tracing off too, so it is recorded outside the tracing
			// guard.
			// The span context is linkable only when the span is sampled,
			// which EventFreshness.Record tests for.
			p.eventFreshness.Record(podID, eventTime, span.SpanContext())
		}
	}
}

// resetTier drops what the endpoint holds in the message's tier. It is sent as
// the event that names a tier, so consumers need no second kind of reset.
func (p *Pool) resetTier(ctx context.Context, podID string, msg *RawMessage) {
	batch := EventBatch{Events: []GenericEvent{&AllBlocksClearedEvent{DeviceTier: msg.deviceTier}}}
	var modelName string
	if parts := strings.SplitN(msg.Topic, "@", 3); len(parts) == 3 {
		modelName = parts[2]
	}
	if p.consumer == nil {
		p.processEventBatch(ctx, &batch, podID, modelName)
		return
	}
	source := EventSource{Endpoint: podID, ModelName: modelName, Sequence: msg.Sequence, Evictor: true}
	if err := p.consumer.ProcessEvents(ctx, source, batch); err != nil {
		log.FromContext(ctx).Error(err, "Failed to clear a tier of the KV event consumer",
			"endpoint", podID, "deviceTier", msg.deviceTier)
		p.clearPod(ctx, podID, false)
	}
}

// tierRemovals returns the batch's removals with their medium set to tier. The
// publisher only deletes blocks, so it cannot add any.
func tierRemovals(events []GenericEvent, tier string) []GenericEvent {
	removals := make([]GenericEvent, 0, len(events))
	for _, event := range events {
		if removal, ok := event.(*BlockRemovedEvent); ok {
			removal.DeviceTier = tier
			removals = append(removals, removal)
		}
	}
	return removals
}

// removalsByGroup repeats each removal that names no group for every group of
// the pod whose stores are indexed. An evictor knows a block only by its hash,
// while the index holds the block once per group.
func (p *Pool) removalsByGroup(podIdentifier string, events []GenericEvent) []GenericEvent {
	groupless := func(event GenericEvent) bool {
		removal, ok := event.(*BlockRemovedEvent)
		return ok && removal.GroupIdx == nil
	}
	if !slices.ContainsFunc(events, groupless) {
		return events
	}
	var groups []*int
	for _, group := range p.groupCatalog.Groups(podIdentifier) {
		meta, _ := p.groupCatalog.Get(podIdentifier, group)
		if isPrefixIndexableSpecKind(KVCacheSpecKind(meta.Kind)) ||
			(p.windowIndex != nil && meta.Kind == string(KVCacheSpecKindSlidingWindow)) {
			idx := int(group)
			groups = append(groups, &idx)
		}
	}
	if len(groups) == 0 {
		return events
	}
	expanded := make([]GenericEvent, 0, len(events)+len(groups))
	for _, event := range events {
		expanded = append(expanded, event)
		if !groupless(event) {
			continue
		}
		for _, group := range groups {
			removal := *event.(*BlockRemovedEvent)
			removal.GroupIdx = group
			expanded = append(expanded, &removal)
		}
	}
	return expanded
}

// topicNamesSource reports whether the pod an adapter parsed from a topic can be
// the host a per-pod subscriber dialed. Only addresses are compared: a topic
// that names no pod, or names the pod by name (kv@vllm-0@<model>), keeps the
// dialed endpoint. Ports are ignored because an engine's data-parallel ranks
// share one topic while each rank is dialed on its own port. An unbracketed
// IPv6 topic may or may not end in a port (fd00::1:2 is that address, or
// fd00::1 on port 2), so it matches when either reading is the dialed host.
func topicNamesSource(topicPod, sourceEndpoint string) bool {
	if topicPod == "" || topicPod == sourceEndpoint {
		return true
	}
	sourceIP, ok := hostIP(sourceEndpoint)
	if !ok {
		return true
	}
	namesIP := false
	for _, s := range [2]string{topicPod, endpointHost(topicPod)} {
		if ip, ok := parseIP(s); ok {
			if ip == sourceIP {
				return true
			}
			namesIP = true
		}
	}
	return !namesIP
}

// hostIP returns the IP address of an "<address>:<port>" endpoint, falling back
// to s for bare IPv4 or single-group IPv6 addresses.
func hostIP(s string) (netip.Addr, bool) {
	if ip, ok := parseIP(endpointHost(s)); ok {
		return ip, true
	}
	return parseIP(s)
}

func parseIP(s string) (netip.Addr, bool) {
	ip, err := netip.ParseAddr(s)
	if err != nil || ip.Zone() != "" {
		return netip.Addr{}, false
	}
	return ip.Unmap(), true
}

// endpointHost returns endpoint without its ":<port>" suffix or IPv6 brackets.
// Endpoints are built as "<address>:<port>", which leaves an IPv6 address
// unbracketed, so in an unbracketed endpoint the port follows the last colon.
func endpointHost(endpoint string) string {
	if strings.HasPrefix(endpoint, "[") {
		if host, _, ok := strings.Cut(endpoint[1:], "]:"); ok {
			return host
		}
		return strings.TrimSuffix(endpoint[1:], "]")
	}
	if i := strings.LastIndexByte(endpoint, ':'); i >= 0 {
		return endpoint[:i]
	}
	return endpoint
}

// decode spans the adapter's payload decode. It wraps the call rather than the
// EngineAdapter itself so out-of-tree adapters need no signature change.
func (p *Pool) decode(ctx context.Context, msg *RawMessage) (string, string, EventBatch, error) {
	_, span := p.startSpan(ctx, "events_decode", internalSpanOptions)
	defer span.End()

	podID, modelName, batch, err := p.adapter.ParseMessage(msg)
	if err != nil {
		span.SetStatus(codes.Error, err.Error())
		return podID, modelName, batch, err
	}

	// pod_id and event_count live on events_process, which holds the effective
	// pod after the SourceEndpoint override. Repeating the pre-override pod
	// under the same key would give one attribute two meanings in one trace.
	if span.IsRecording() {
		span.SetAttributes(semconv.GenAIRequestModel(modelName))
	}

	return podID, modelName, batch, nil
}

func (p *Pool) clearPod(ctx context.Context, podIdentifier string, retire bool) {
	// The pod's blocks leave the index on both paths below, so its recorded
	// freshness goes with them: an entry left behind reports an age that only
	// grows, for blocks the index can no longer match.
	p.eventFreshness.Forget(podIdentifier)

	if p.consumer != nil {
		if err := p.consumer.Reset(ctx, EventSource{Endpoint: podIdentifier, Retired: retire}); err != nil {
			log.FromContext(ctx).Error(err, "Failed to reset KV event consumer", "endpoint", podIdentifier)
		}
		return
	}
	debugLogger := log.FromContext(ctx).V(logging.DEBUG)
	if err := p.index.Clear(ctx, podIdentifier); err != nil {
		debugLogger.Error(err, "Failed to clear pod from index",
			"podIdentifier", podIdentifier)
	}
	if p.windowIndex != nil {
		if err := p.windowIndex.Clear(ctx, podIdentifier); err != nil {
			debugLogger.Error(err, "Failed to clear pod from the sliding-window index",
				"podIdentifier", podIdentifier)
		}
	}
	p.dedup.clear(podIdentifier)
	p.anchors.clear(podIdentifier)
	if retire {
		p.groupCatalog.Clear(podIdentifier)
		p.cacheFormats.Clear(podIdentifier)
	}
}

// clearTier drops what the pod holds on one device tier. The pod's other tiers
// stay in the index, so its recorded freshness stays too.
func (p *Pool) clearTier(ctx context.Context, podIdentifier, deviceTier string, modelSeed uint64) {
	debugLogger := log.FromContext(ctx).V(logging.DEBUG)
	if err := p.index.Clear(ctx, podIdentifier, deviceTier); err != nil {
		debugLogger.Error(err, "Failed to clear device tier from index",
			"podIdentifier", podIdentifier, "deviceTier", deviceTier)
	}
	if p.windowIndex != nil {
		if err := p.windowIndex.Clear(ctx, podIdentifier, deviceTier); err != nil {
			debugLogger.Error(err, "Failed to clear device tier from the sliding-window index",
				"podIdentifier", podIdentifier, "deviceTier", deviceTier)
		}
	}
	hasAnchors := p.anchors.hasPod(podIdentifier)
	released := p.dedup.clearTier(podIdentifier, deviceTier, hasAnchors)
	if hasAnchors {
		// The index clear took the request keys that later stores completed over
		// these blocks, so there are no dependents to evict.
		p.anchors.remove(podIdentifier, modelSeed, released, nil, p.tokenProcessor.BlockSize())
	}
}

// realignExtraFeatures converts per-engine-block extra features to per-canonical-block
// granularity so that len(result) matches the canonical chunk count expected by
// TokensToKVBlockKeys.
//
// For 1:many (engine BS > canonical BS): each canonical sub-block takes the MM items
// that overlap it, located by the event offsets, and the cache salt stays on the
// first sub-block of the engine block that carries it (vLLM salts only token 0's block).
// Without usable offsets, or when the canonical BS does not divide the engine BS,
// each engine block's features are replicated to its sub-blocks.
// For many:1 (engine BS < canonical BS): features from the engine blocks whose tokens
// fall in a canonical block are merged into it, and engine blocks past the last full
// canonical block are dropped. The cache salt goes to the canonical block holding
// its engine block.
//
// When neither block size divides the other, items carrying offsets and lengths
// (SGLang) are placed by their token spans instead, since an engine block then
// straddles a canonical boundary.
//
// When all entries are nil (text-only prompts), this simply produces a nil-filled
// slice of the correct length.
func realignExtraFeatures(engineFeatures []*kvblock.BlockExtraFeatures, canonicalBlockSize, numTokens int) []*kvblock.BlockExtraFeatures {
	engineBlockCount := len(engineFeatures)
	canonicalBlockCount := numTokens / canonicalBlockSize
	if canonicalBlockCount == 0 {
		return nil
	}
	if engineBlockCount == 0 {
		return engineFeatures
	}
	if size := numTokens / engineBlockCount; size*engineBlockCount == numTokens &&
		size%canonicalBlockSize != 0 && canonicalBlockSize%size != 0 {
		if spanned, ok := realignBySpan(engineFeatures, size, canonicalBlockSize, canonicalBlockCount); ok {
			return spanned
		}
	}
	if engineBlockCount == canonicalBlockCount {
		return engineFeatures
	}

	canonical := make([]*kvblock.BlockExtraFeatures, canonicalBlockCount)

	if engineBlockCount < canonicalBlockCount {
		// 1:many -> give each canonical sub-block the part of its engine block's features it overlaps
		engineBlockSize := numTokens / engineBlockCount
		divides := numTokens%engineBlockCount == 0 && engineBlockSize%canonicalBlockSize == 0
		for i := range canonicalBlockCount {
			engineIdx := i * engineBlockCount / canonicalBlockCount
			canonical[i] = engineFeatures[engineIdx]
			if divides {
				start := i*canonicalBlockSize - engineIdx*engineBlockSize
				canonical[i] = subBlockFeatures(canonical[i], start, canonicalBlockSize, engineBlockSize)
			}
		}
	} else {
		// many:1 -> merge each engine block into the canonical block holding its tokens.
		engineBlockSize := numTokens / engineBlockCount
		var prev *kvblock.BlockExtraFeatures // engine block i-1, if in the same canonical block
		for i, ef := range engineFeatures {
			canonicalIdx := i * engineBlockSize / canonicalBlockSize
			if canonicalIdx >= canonicalBlockCount {
				break
			}
			if (i-1)*engineBlockSize/canonicalBlockSize != canonicalIdx {
				prev = nil
			}
			if ef != nil {
				if canonical[canonicalIdx] == nil {
					canonical[canonicalIdx] = &kvblock.BlockExtraFeatures{}
				}
				hashes := ef.MMHashes
				// An MM item spanning several engine blocks is tagged on each of them,
				// while ComputeBlockExtraFeatures lists it once per canonical block.
				// Placeholders don't overlap, so only the item ending engine block i-1
				// can continue into block i, where it is the first entry. Block i-1 is
				// searched whole because, with bare identifiers, block 0 ends with the
				// cache salt, if any.
				// The event offset, when present, tells a continuation from a new copy.
				if prev != nil && len(hashes) > 0 && ef.FirstContinuation != kvblock.MMContinuationNew &&
					continuesFromPrevBlock(prev, hashes[0], engineBlockSize) {
					hashes = hashes[1:]
				}
				canonical[canonicalIdx].MMHashes = append(canonical[canonicalIdx].MMHashes, hashes...)
				if ef.CacheSalt != "" {
					canonical[canonicalIdx].CacheSalt = ef.CacheSalt
				}
			}
			prev = ef
		}
	}

	return canonical
}

// realignBySpan tags each canonical block with the MM items whose token spans overlap it, once per item,
// and puts each engine block's cache salt on the canonical block holding its first token.
// ok is false unless every item has a usable offset and a length.
func realignBySpan(engineFeatures []*kvblock.BlockExtraFeatures, engineBlockSize, canonicalBlockSize, canonicalBlockCount int) ([]*kvblock.BlockExtraFeatures, bool) {
	canonical := make([]*kvblock.BlockExtraFeatures, canonicalBlockCount)
	lastItem := make([]int, canonicalBlockCount)
	for c := range lastItem {
		lastItem[c] = -1
	}
	item := -1
	for e, ef := range engineFeatures {
		if ef == nil {
			continue
		}
		if !offsetsUsable(ef, engineBlockSize) || len(ef.MMLengths) != len(ef.MMHashes) {
			return nil, false
		}
		blockStart := e * engineBlockSize
		for k, hash := range ef.MMHashes {
			if ef.MMOffsets[k] >= 0 || item < 0 {
				item++
			}
			start, end := itemSpan(ef, k, engineBlockSize)
			last := min((blockStart+end-1)/canonicalBlockSize, canonicalBlockCount-1)
			for c := (blockStart + start) / canonicalBlockSize; start < end && c <= last; c++ {
				if lastItem[c] != item {
					lastItem[c] = item
					features := featuresAt(canonical, c)
					features.MMHashes = append(features.MMHashes, hash)
				}
			}
		}
		if c := blockStart / canonicalBlockSize; ef.CacheSalt != "" && c < canonicalBlockCount {
			featuresAt(canonical, c).CacheSalt = ef.CacheSalt
		}
	}
	return canonical, true
}

// featuresAt returns canonical[c], creating it when nil.
func featuresAt(canonical []*kvblock.BlockExtraFeatures, c int) *kvblock.BlockExtraFeatures {
	if canonical[c] == nil {
		canonical[c] = &kvblock.BlockExtraFeatures{}
	}
	return canonical[c]
}

// continuesFromPrevBlock reports whether first continues the last item of prev
// across an engine block boundary. When prev carries offsets and lengths, first
// continues only if it matches prev's last item and that item reaches the end
// of prev. Without lengths, prev is searched whole because bare-identifier
// events can trail MM hashes with a cache salt.
func continuesFromPrevBlock(prev *kvblock.BlockExtraFeatures, first kvblock.MMHash, engineBlockSize int) bool {
	if len(prev.MMHashes) == 0 {
		return false
	}
	if len(prev.MMOffsets) == len(prev.MMHashes) && len(prev.MMLengths) == len(prev.MMHashes) {
		last := len(prev.MMHashes) - 1
		if prev.MMHashes[last] != first {
			return false
		}
		start := max(prev.MMOffsets[last], 0)
		return start < engineBlockSize && prev.MMLengths[last] >= engineBlockSize-start
	}
	return slices.Contains(prev.MMHashes, first)
}

// dropOffsetsUnlessDense clears the MM offsets unless ev declares its block size and has one entry per page.
// vLLM skips null pages in extra_keys but not in token_ids, so a sparse event's entries are not pages.
func dropOffsetsUnlessDense(ev *BlockStoredEvent, features []*kvblock.BlockExtraFeatures) {
	if ev.BlockSize > 0 && len(features)*ev.BlockSize == len(ev.Tokens) {
		return
	}
	for _, f := range features {
		if f != nil {
			f.MMOffsets = nil
			f.MMLengths = nil
		}
	}
}

// subBlockFeatures returns the features of engine block ef that apply to its tokens [start, start+size).
// Without usable event offsets every item is kept, since the block doesn't say where an item lies.
func subBlockFeatures(ef *kvblock.BlockExtraFeatures, start, size, engineBlockSize int) *kvblock.BlockExtraFeatures {
	if ef == nil || !offsetsUsable(ef, engineBlockSize) {
		return ef
	}
	sub := &kvblock.BlockExtraFeatures{}
	for k, hash := range ef.MMHashes {
		itemStart, itemEnd := itemSpan(ef, k, engineBlockSize)
		if itemStart < start+size && itemEnd > start {
			sub.MMHashes = append(sub.MMHashes, hash)
		}
	}
	if start == 0 {
		sub.CacheSalt = ef.CacheSalt
	}
	if len(sub.MMHashes) == 0 && sub.CacheSalt == "" {
		return nil
	}
	return sub
}

// offsetsUsable reports whether ef has one offset per item, in increasing order, all inside the block,
// with only the first allowed to be negative (an item continuing from the previous block).
func offsetsUsable(ef *kvblock.BlockExtraFeatures, engineBlockSize int) bool {
	if len(ef.MMOffsets) != len(ef.MMHashes) {
		return false
	}
	for k, offset := range ef.MMOffsets {
		if offset >= engineBlockSize || (k > 0 && offset <= max(ef.MMOffsets[k-1], -1)) {
			return false
		}
	}
	return true
}

// itemSpan bounds item k of an engine block: from its offset to the end of its
// length when present, capped by the next item's offset or the block end.
// Without lengths, an item followed by text runs to that bound.
func itemSpan(ef *kvblock.BlockExtraFeatures, k, engineBlockSize int) (int, int) {
	start := max(ef.MMOffsets[k], 0)
	end := engineBlockSize
	if k+1 < len(ef.MMOffsets) {
		end = ef.MMOffsets[k+1]
	}
	if len(ef.MMLengths) == len(ef.MMHashes) && ef.MMLengths[k] > 0 && ef.MMLengths[k] < end-start {
		end = start + ef.MMLengths[k]
	}
	return start, end
}

// handleDeviceTierUpdate handles offloading/location-only events (e.g., DeviceTier=CPU
// with no tokens). It resolves existing request keys from the engine→request mapping and
// adds the new PodEntry so the EPP tracks which device tiers hold each block.
//
// It returns true only when at least one engine key resolved and the resulting
// PodEntry was added to the index, so the caller knows the store took effect
// and can reference-count it.
func (p *Pool) handleDeviceTierUpdate(
	ctx context.Context, index kvblock.Index, tokens []uint32, engineKeys []kvblock.BlockHash,
	podEntries []kvblock.PodEntry, podIdentifier, deviceTier string, specKind KVCacheSpecKind,
) bool {
	debugLogger := log.FromContext(ctx).V(logging.DEBUG)

	// Only attempt resolution when tokens are truly absent; partial-block
	// events (tokens < blockSize) should just be skipped.
	if len(tokens) != 0 || len(engineKeys) == 0 {
		return false
	}

	// An engine key that ends inside a canonical block does not name the block.
	named := make([]kvblock.BlockHash, 0, len(engineKeys))
	var readErr error
	for _, ek := range engineKeys {
		_, err := index.GetRequestKey(ctx, ek)
		if err == nil {
			named = append(named, ek)
		} else if !errors.Is(err, kvblock.ErrNoRequestKey) {
			readErr = err
		}
	}
	groups, err := index.GetRequestKeys(ctx, named)
	if err != nil {
		readErr = err
	}
	seen := make(map[kvblock.BlockHash]struct{})
	var storedKeys, resolvedKeys []kvblock.BlockHash
	for i, requestKeys := range groups {
		for _, rk := range requestKeys {
			if _, ok := seen[rk]; !ok {
				seen[rk] = struct{}{}
				storedKeys = append(storedKeys, named[i])
				resolvedKeys = append(resolvedKeys, rk)
			}
		}
	}

	if len(resolvedKeys) == 0 {
		// An anchored block is known, although no request key maps to it. If a read
		// failed, a later block of the same store may have one.
		if readErr != nil || !p.anchors.hasAny(podIdentifier, engineKeys) {
			metrics.KVEventStoresSkipped.WithLabelValues(
				cacheKindLabel(specKind), skipReason(readErr, reasonUnresolvedBlocks)).Inc()
		}
		debugLogger.Info("no indexed engine keys found for device-tier update, skipping",
			"podIdentifier", podIdentifier, "engineKeyCount", len(engineKeys), "readError", readErr)
		return false
	}

	// The engine removes the block from the tier by the same engine keys.
	if err := index.Add(ctx, storedKeys, resolvedKeys, podEntries); err != nil {
		debugLogger.Error(err, "Failed to add device-tier update to index",
			"podIdentifier", podIdentifier, "deviceTier", deviceTier)
		return false
	}
	return true
}

// addToMappedRequestKeys adds podEntries to the request keys the index already
// maps from the engine keys of a store from another tier, and reports whether
// it handled the store. Such a store's tokens can arrive without the extra
// keys of the first store, and recomputing would remap the blocks.
func (p *Pool) addToMappedRequestKeys(
	ctx context.Context, index *batchIndex, ev *BlockStoredEvent, engineKeys []kvblock.BlockHash,
	podEntries []kvblock.PodEntry, scope blockScope, format kvblock.CacheFormat,
) bool {
	storedKeys, requestKeys := p.mappedRequestKeys(ctx, index, ev, engineKeys, format.BlockSize)
	if requestKeys == nil {
		return false
	}
	if err := index.Add(ctx, storedKeys, requestKeys, podEntries); err != nil {
		log.FromContext(ctx).V(logging.DEBUG).Error(err, "Failed to add device-tier store to index",
			"podIdentifier", scope.podIdentifier, "deviceTier", scope.deviceTier)
		return true
	}
	p.learnStoreFormat(index, scope.podIdentifier, format)
	p.dedup.trackStore(scope, ev.BlockHashes)
	return true
}

// mappedRequestKeys returns the request keys the index maps engineKeys to, for
// the canonical blocks ev holds every token of. An engine block smaller than
// the canonical block holds part of one, and its request key counts only when
// ev carries the rest of that block. storedKeys holds the engine key that
// completes each of them. The results are nil unless the request keys account
// for every whole canonical block in ev's tokens.
func (p *Pool) mappedRequestKeys(
	ctx context.Context, index kvblock.Index, ev *BlockStoredEvent, engineKeys []kvblock.BlockHash, canonicalBlockSize int,
) (storedKeys, requestKeys []kvblock.BlockHash) {
	want := len(ev.Tokens) / canonicalBlockSize
	size := engineBlockSize(ev)
	if want == 0 || size <= 0 {
		return nil, nil
	}
	groups, err := index.GetRequestKeys(ctx, engineKeys)
	if err != nil {
		log.FromContext(ctx).V(logging.DEBUG).Error(err, "Failed to resolve engine keys of device-tier store")
		return nil, nil
	}
	held := make(map[kvblock.BlockHash]int, len(engineKeys))
	for i, rks := range groups {
		for _, rk := range rks {
			before := held[rk]
			held[rk] = before + size/len(rks)
			if before < canonicalBlockSize && held[rk] >= canonicalBlockSize {
				storedKeys = append(storedKeys, engineKeys[i])
				requestKeys = append(requestKeys, rk)
			}
		}
	}
	if len(requestKeys) != want {
		return nil, nil
	}
	return storedKeys, requestKeys
}

// windowStore is a sliding-window store that processEventBatch holds for
// addWindowStores.
type windowStore struct {
	kind    KVCacheSpecKind
	hashes  []uint64
	entries []kvblock.PodEntry
	scope   blockScope
}

// addWindowStores adds sliding-window and Mamba stores to the window index. A
// sliding-window store holds only the blocks inside the window, and a Mamba
// store only the block that ends where the state was saved, so the hashes need
// not cover the token span. Each hash goes to the request key the prefix
// index maps it to, which the full-attention store of the same block sets.
// vLLM publishes that store later in the batch, so processEventBatch holds
// these stores until the batch ends or a removal from such a group comes.
// Hashes the prefix index does not map are left out.
func (p *Pool) addWindowStores(
	ctx context.Context, index kvblock.Index, stores []windowStore, podIdentifier string, modelSeed uint64,
) {
	for _, s := range stores {
		var hashes []uint64
		var engineKeys, requestKeys []kvblock.BlockHash
		var readErr error
		for _, hash := range s.hashes {
			engineKey := namespacedEngineKey(modelSeed, hash)
			rk, err := index.GetRequestKey(ctx, engineKey)
			if err != nil {
				if !errors.Is(err, kvblock.ErrNoRequestKey) {
					readErr = err
				}
				continue
			}
			hashes = append(hashes, hash)
			engineKeys = append(engineKeys, engineKey)
			requestKeys = append(requestKeys, rk)
		}
		if len(requestKeys) == 0 {
			metrics.KVEventStoresSkipped.WithLabelValues(
				cacheKindLabel(s.kind), skipReason(readErr, "unresolved_window_blocks")).Inc()
			continue
		}
		if err := p.windowIndex.Add(ctx, engineKeys, requestKeys, s.entries); err != nil {
			log.FromContext(ctx).V(logging.DEBUG).Error(err, "Failed to add sliding-window store to the window index",
				"podIdentifier", podIdentifier)
			continue
		}
		p.dedup.trackStore(s.scope, hashes)
	}
}

// engineTypeOrDefault resolves the configured engine type the way NewAdapter
// does, so the metric label names the adapter that actually decoded the batch.
func engineTypeOrDefault(engineType string) string {
	if engineType == "" {
		return EngineTypeVLLM
	}
	return engineType
}

// subscriberLabel is the pod identity every per-pod kvevents series carries:
// the subscriber key, which is the identity CleanupSubscriber deletes by. A
// message without one falls back to "unknown" rather than to the wire topic or
// the source endpoint, since cleanup reaches neither and an untrusted topic
// mints unbounded labels.
//
// The index keys blocks by the adapter's pod identifier instead, so a span
// attribute or an EventFreshness entry names that one and this label does not.
func subscriberLabel(msg *RawMessage) string {
	if msg.PodIdentifier == "" {
		return "unknown"
	}
	return msg.PodIdentifier
}

// observeApplyLag records how far behind the engine's batch timestamp the index
// now is, both as a metric and on the open events_process span so one
// measurement feeds both.
//
// A batch with no timestamp and one from a clock ahead of this host are both
// dropped rather than recorded as zero: a zero observation claims a fresh index
// and would pull a latency quantile down, which is worse than a gap in the
// series. The second result separates the two for the caller, which logs the
// skew once per pod so an empty series has a cause. The first result carries
// the negative lag with it.
//
// The observation goes through the receiver's metrics registration, which
// holds the series open for the write: the worker queue can hand a batch over
// after the receiver has exited, and a direct write would recreate a series
// the receiver's release already deleted. A message that carries no
// registration was not queued by a receiver and has none to outlive.
func (p *Pool) observeApplyLag(eventTime time.Time, msg *RawMessage) (float64, bool) {
	lag := time.Since(eventTime).Seconds()
	if lag < 0 {
		return lag, false
	}
	if msg.subscriberMetrics != nil {
		msg.subscriberMetrics.RecordProcessingLag(p.engineType, lag)
	} else {
		metrics.EventsProcessingLag.WithLabelValues(p.engineType, subscriberLabel(msg)).Observe(lag)
	}
	return lag, true
}

// eventBatchTime converts an engine batch timestamp to wall clock time. The
// second result is false when the engine did not set one, which the adapters
// leave as zero.
func eventBatchTime(timestamp float64) (time.Time, bool) {
	if timestamp <= 0 {
		return time.Time{}, false
	}
	sec, frac := math.Modf(timestamp)
	return time.Unix(int64(sec), int64(frac*float64(time.Second))), true
}

// anchoredStore indexes a store whose engine blocks are smaller than the
// canonical block and divide it evenly. The parent may end mid canonical block:
// the tokens since the last canonical boundary are prepended to the event's
// tokens, so the request keys stay aligned with the keys a request produces.
// Every engine block of the event is recorded as an anchor for later stores.
func (p *Pool) anchoredStore(
	ctx context.Context, index *batchIndex, ev *BlockStoredEvent, specKind KVCacheSpecKind, groupMeta kvblock.GroupMetadata,
	engineKeys []kvblock.BlockHash, podEntries []kvblock.PodEntry, scope blockScope, modelSeed uint64, modelName string,
) {
	debugLogger := log.FromContext(ctx).V(logging.DEBUG)
	podIdentifier := scope.podIdentifier
	canonical := p.tokenProcessor.BlockSize()
	size := engineBlockSize(ev)

	var features []*kvblock.BlockExtraFeatures
	switch {
	case ev.ExtraKeys != nil:
		var loraName string
		if ev.LoraName != nil {
			loraName = *ev.LoraName
		}
		var err error
		features, err = kvblock.ParseRawExtraKeys(ev.ExtraKeys, loraName)
		if err != nil {
			debugLogger.Error(err, "Failed to parse extra keys", "podIdentifier", podIdentifier)
			return
		}
		features = trimFeatures(features)
	case scope.deviceTier != defaultEventSourceDeviceTier:
		// A store from another tier can arrive without the extra keys of the
		// first store of its blocks. An anchored block keeps the features it
		// was first stored with.
		recovered, anchored := p.anchors.features(podIdentifier, engineKeys)
		if !anchored && p.addToMappedRequestKeys(ctx, index, ev, engineKeys, podEntries, scope,
			kvblock.CacheFormat{BlockSize: canonical, MaskMMTokens: ev.MaskMMTokens}) {
			return
		}
		features = trimFeatures(recovered)
	}

	var head residual
	tokens := ev.Tokens
	if ev.ParentHash != 0 {
		// Short auxiliary streams must not probe the backing index.
		allowIndex := ev.GroupIdx == nil || len(ev.Tokens) >= canonical ||
			(groupMeta.Kind == string(specKind) && groupMeta.BlockSize == size)
		var err error
		head, err = p.resumeParent(ctx, index, scope, namespacedEngineKey(modelSeed, ev.ParentHash), size, canonical, allowIndex)
		if err != nil {
			reason := skipReason(err, reasonUnresolvedSubCanonicalParent)
			metrics.KVEventStoresSkipped.WithLabelValues(cacheKindLabel(specKind), reason).Inc()
			log.FromContext(ctx).V(logging.TRACE).Info("Skipping KV cache store event",
				"podIdentifier", podIdentifier,
				"groupIdx", ev.GroupIdx,
				"cacheKind", specKind,
				"reason", reason,
				"parentHash", ev.ParentHash,
				"numTokens", len(ev.Tokens),
				"numBlockHashes", len(ev.BlockHashes),
				"blockSize", ev.BlockSize)
			return
		}
		if len(head.tokens) > 0 {
			tokens = slices.Concat(head.tokens, ev.Tokens)
		}
	}

	var extraFeatures []*kvblock.BlockExtraFeatures
	if engineFeatures := joinFeatures(head.features, len(head.pageHashes), features, len(engineKeys)); engineFeatures != nil {
		extraFeatures = realignExtraFeatures(engineFeatures, canonical, len(tokens))
	}
	requestKeys, err := p.tokenProcessor.TokensToKVBlockKeys(head.key, tokens, modelName, extraFeatures)
	if err != nil {
		debugLogger.Error(err, "Failed to generate request keys",
			"podIdentifier", podIdentifier, "effectiveModelName", modelName)
		return
	}

	if len(requestKeys) > 0 {
		// The request key holding the residual takes fewer of the event's
		// engine keys than the rest, so it is added on its own. Index.Add maps
		// the remaining engine keys by their count ratio.
		headKeys := 0
		rest := requestKeys
		if len(head.tokens) > 0 {
			headKeys = (canonical - len(head.tokens)) / size
			if err := index.Add(ctx, engineKeys[:headKeys], requestKeys[:1], podEntries); err != nil {
				debugLogger.Error(err, "Failed to add event to index",
					"podIdentifier", podIdentifier, "event", ev)
				return
			}
			rest = requestKeys[1:]
		}
		if len(rest) > 0 {
			covered := engineKeys[headKeys : headKeys+len(rest)*canonical/size]
			if err := index.Add(ctx, covered, rest, podEntries); err != nil {
				debugLogger.Error(err, "Failed to add event to index",
					"podIdentifier", podIdentifier, "event", ev)
				return
			}
		}
		p.learnStoreFormat(index, podIdentifier, kvblock.CacheFormat{BlockSize: canonical, MaskMMTokens: ev.MaskMMTokens})
	}
	if ev.GroupIdx != nil && (len(ev.Tokens) < canonical || ev.KVCacheSpecKind == "") {
		// Removals and continuations need the kind even before the first
		// complete block establishes the group's page size.
		meta := groupMeta
		if meta.Kind != string(specKind) {
			meta = kvblock.GroupMetadata{Kind: string(specKind), SlidingWindowSize: ev.KVCacheSpecSlidingWindowSize}
		}
		if len(requestKeys) > 0 && (meta.BlockSize == 0 || ev.KVCacheSpecKind != "") {
			meta.BlockSize = size
		}
		if meta != groupMeta {
			p.groupCatalog.Learn(podIdentifier, kvblock.GroupID(*ev.GroupIdx), meta)
		}
	}
	p.anchors.record(podIdentifier, modelSeed, engineKeys, &anchorNode{
		tokens:     ev.Tokens,
		blockSize:  size,
		pageHashes: ev.BlockHashes,
		features:   features,
		head:       head,
		keys:       requestKeys,
	}, canonical)
	p.dedup.trackStore(scope, ev.BlockHashes)
}

// resumeParent returns the residual a store of engine block size size chains
// from when its parent is parentKey. A persisted index can supply a parent
// without an anchor only at a canonical block boundary. The error wraps
// kvblock.ErrNoRequestKey unless the index could not be read.
func (p *Pool) resumeParent(
	ctx context.Context, index kvblock.Index, scope blockScope, parentKey kvblock.BlockHash,
	size, canonical int, allowIndex bool,
) (residual, error) {
	if parent, found := p.anchors.lookup(scope.podIdentifier, parentKey); found {
		if parent.node.blockSize != size {
			return residual{}, kvblock.ErrNoRequestKey
		}
		head := parent.resume(canonical)
		// Anchors are shared across groups and can outlive a page in one group.
		if scope.groupIdx != noGroupIdx && scope.deviceTier == defaultEventSourceDeviceTier &&
			len(head.pageHashes) > 0 && !p.dedup.holds(scope, head.pageHashes) {
			return residual{}, kvblock.ErrNoRequestKey
		}
		return head, nil
	}
	if !allowIndex {
		return residual{}, kvblock.ErrNoRequestKey
	}
	key, err := index.GetRequestKey(ctx, parentKey)
	if err != nil {
		return residual{}, err
	}
	return residual{key: key}, nil
}

// processEventBatch processes a batch of events using type switches.
func (p *Pool) processEventBatch(ctx context.Context, batch *EventBatch, podIdentifier, modelName string) {
	debugLogger := log.FromContext(ctx).V(logging.DEBUG)
	log.FromContext(ctx).V(logging.TRACE).Info("Processing event batch",
		"podID", podIdentifier,
		"modelName", modelName,
		"eventCount", len(batch.Events))
	modelSeed := xxhash.Sum64String(modelName)

	prefixIndex := &batchIndex{}
	prefixIndex.Index, prefixIndex.flush = kvblock.BatchWrites(p.indexFor(ctx))
	if prefixIndex.flush != nil && len(batch.Events) > 1 {
		// Reading every mapping the batch resolves up front keeps its events
		// from sending the queued writes to read one each. A single event reads
		// what it needs, which can be nothing.
		if keys := p.resolvedEngineKeys(batch, modelSeed); len(keys) > 0 {
			if _, err := prefixIndex.GetRequestKeys(ctx, keys); err != nil {
				debugLogger.Error(err, "Failed to read the engine keys of an event batch",
					"podIdentifier", podIdentifier, "keyCount", len(keys))
			}
		}
	}

	var windowStores []windowStore
	// Process each event in the batch
	for _, genericEvent := range p.removalsByGroup(podIdentifier, batch.Events) {
		switch ev := genericEvent.(type) {
		case *BlockStoredEvent:
			// The batch is shared with other consumers, so the inferred kind stays local.
			specKind := ev.KVCacheSpecKind
			deviceTier := normalizeDeviceTier(ev.DeviceTier)

			// Scope for reference-counting this store against duplicate removes.
			// Rank endpoints already include the rank in podIdentifier, so
			// dataParallelRank stays noDataParallelRank.
			storeScope := blockScope{
				podIdentifier:    podIdentifier,
				deviceTier:       deviceTier,
				groupIdx:         groupIdxOrNoGroup(ev.GroupIdx),
				dataParallelRank: noDataParallelRank,
			}

			// Use LoRA name as model identifier if available, otherwise fall back to base model name.
			effectiveModelName := modelName
			if ev.LoraName != nil && *ev.LoraName != "" {
				effectiveModelName = *ev.LoraName
			}

			// Create PodEntry for this specific event's device tier.
			podEntries := []kvblock.PodEntry{{PodIdentifier: podIdentifier, DeviceTier: deviceTier}}
			hasExplicitKind := specKind != ""
			var groupMeta kvblock.GroupMetadata
			if ev.GroupIdx != nil {
				g := kvblock.GroupID(*ev.GroupIdx)
				groupMeta, _ = p.groupCatalog.Get(podIdentifier, g)
				if specKind == "" {
					specKind = KVCacheSpecKind(groupMeta.Kind)
				}
				podEntries[0].HasGroup = true
				podEntries[0].GroupIdx = g
			}

			canonicalBlockSize := p.tokenProcessor.BlockSize()
			canAnchor := anchorableStore(ev, canonicalBlockSize)
			digestible, reason := blockStoredEventDigestible(ev, specKind, canonicalBlockSize,
				canAnchor && deviceTier == defaultEventSourceDeviceTier)
			windowed := p.windowIndex != nil && isWindowIndexedSpecKind(specKind)
			if windowed && reason == "non_dense_block_span" {
				// addWindowStores does not need a dense span.
				reason = "unsupported_cache_kind"
			}
			if ev.GroupIdx != nil && len(ev.Tokens) > 0 && specKind != "" &&
				(digestible || reason == "unsupported_cache_kind") {
				g := kvblock.GroupID(*ev.GroupIdx)
				// A dense engine stream can use a different block size than the
				// router. Prefer its larger geometry over auxiliary streams.
				if groupMeta.Kind == string(specKind) && groupMeta.BlockSize > ev.BlockSize {
					digestible, reason = false, "conflicting_block_size"
				} else if hasExplicitKind && (len(ev.Tokens) >= canonicalBlockSize || !digestible) {
					window := ev.KVCacheSpecSlidingWindowSize
					if window == nil && groupMeta.Kind == string(specKind) {
						// The window size is optional on a store; keep the one
						// already learned for this group.
						window = groupMeta.SlidingWindowSize
					}
					p.groupCatalog.Learn(podIdentifier, g, kvblock.GroupMetadata{
						Kind:              string(specKind),
						BlockSize:         ev.BlockSize,
						SlidingWindowSize: window,
					})
				}
			}
			if windowed && reason == "unsupported_cache_kind" {
				switch size := p.windowStoreBlockSize(podIdentifier, ev); {
				case !p.windowGroup(podIdentifier, ev.GroupIdx):
					reason = "unknown_sliding_window"
				case size > 0 && size < p.tokenProcessor.BlockSize():
					reason = "incomplete_canonical_block"
				case size > p.tokenProcessor.BlockSize():
					// GetRequestKey resolves an engine block to the last of the
					// canonical blocks it covers, so a larger engine block would
					// mark only that one.
					reason = "engine_block_larger_than_canonical"
				default:
					windowStores = append(windowStores, windowStore{kind: specKind, hashes: ev.BlockHashes, entries: podEntries, scope: storeScope})
					continue
				}
			}
			if !digestible {
				metrics.KVEventStoresSkipped.WithLabelValues(cacheKindLabel(specKind), reason).Inc()
				log.FromContext(ctx).V(logging.TRACE).Info("Skipping KV cache store event",
					"podIdentifier", podIdentifier,
					"groupIdx", ev.GroupIdx,
					"cacheKind", specKind,
					"reason", reason,
					"numTokens", len(ev.Tokens),
					"numBlockHashes", len(ev.BlockHashes),
					"blockSize", ev.BlockSize)
				continue
			}

			if ev.LoraID != nil && (ev.LoraName == nil || *ev.LoraName == "") {
				const reason = "unresolved_lora_adapter"
				metrics.KVEventStoresSkipped.WithLabelValues(cacheKindLabel(specKind), reason).Inc()
				log.FromContext(ctx).V(logging.TRACE).Info("Skipping KV cache store event",
					"podIdentifier", podIdentifier,
					"groupIdx", ev.GroupIdx,
					"cacheKind", specKind,
					"loraID", *ev.LoraID,
					"reason", reason,
					"numTokens", len(ev.Tokens),
					"numBlockHashes", len(ev.BlockHashes),
					"blockSize", ev.BlockSize)
				continue
			}

			engineKeys := make([]kvblock.BlockHash, len(ev.BlockHashes))
			for i, hash := range ev.BlockHashes {
				engineKeys[i] = namespacedEngineKey(modelSeed, hash)
			}

			if canAnchor {
				p.anchoredStore(ctx, prefixIndex, ev, specKind, groupMeta, engineKeys, podEntries, storeScope, modelSeed, effectiveModelName)
				continue
			}

			// Bigram keys follow engine pages; plain keys use canonical blocks.
			format := kvblock.CacheFormat{BlockSize: canonicalBlockSize, MaskMMTokens: ev.MaskMMTokens}
			if ev.LookaheadToken != nil {
				format.Bigram = true
				format.BlockSize = ev.BlockSize
				format.LookaheadHashed = ev.LookaheadHashed
			}

			if deviceTier != defaultEventSourceDeviceTier && len(ev.Tokens) > 0 &&
				p.addToMappedRequestKeys(ctx, prefixIndex, ev, engineKeys, podEntries, storeScope, format) {
				continue
			}

			parentRequestKey := kvblock.EmptyBlockHash
			if ev.ParentHash != 0 {
				parentEngineKey := namespacedEngineKey(modelSeed, ev.ParentHash)
				key, err := prefixIndex.GetRequestKey(ctx, parentEngineKey)
				if err != nil {
					// Engine blocks smaller than the canonical block that end mid
					// canonical block yield no request key, so their hashes stay
					// unmapped and a child naming one as parent cannot resolve it.
					if subCanonicalStore(ev, p.tokenProcessor.BlockSize()) {
						reason := skipReason(err, reasonUnresolvedSubCanonicalParent)
						metrics.KVEventStoresSkipped.WithLabelValues(cacheKindLabel(specKind), reason).Inc()
						log.FromContext(ctx).V(logging.TRACE).Info("Skipping KV cache store event",
							"podIdentifier", podIdentifier,
							"groupIdx", ev.GroupIdx,
							"cacheKind", specKind,
							"reason", reason,
							"parentHash", ev.ParentHash,
							"parentEngineKey", parentEngineKey,
							"numTokens", len(ev.Tokens),
							"numBlockHashes", len(ev.BlockHashes),
							"blockSize", ev.BlockSize)
						continue
					}
					metrics.KVEventStoresSkipped.WithLabelValues(
						cacheKindLabel(specKind), skipReason(err, reasonUnresolvedParent)).Inc()
					debugLogger.Error(err, "Failed to get request key for parent block",
						"parentHash", ev.ParentHash,
						"parentEngineKey", parentEngineKey,
						"effectiveModelName", effectiveModelName,
						"groupIdx", ev.GroupIdx,
						"cacheKind", specKind,
						"numTokens", len(ev.Tokens),
						"numBlockHashes", len(ev.BlockHashes),
						"blockSize", ev.BlockSize)
					continue
				}
				parentRequestKey = key
			}

			var extraFeatures []*kvblock.BlockExtraFeatures
			if ev.ExtraKeys != nil {
				var loraName string
				if ev.LoraName != nil {
					loraName = *ev.LoraName
				}
				var err error
				extraFeatures, err = kvblock.ParseRawExtraKeys(ev.ExtraKeys, loraName)
				if err != nil {
					debugLogger.Error(err, "Failed to parse extra keys",
						"podIdentifier", podIdentifier)
					continue
				}
				// A lookahead event lists an item that starts at a block boundary on the
				// block before it as well, since vLLM hashes that block over the next
				// token. The item is kept there: request-side features for
				// LookaheadHashed formats cover the same window.
				dropOffsetsUnlessDense(ev, extraFeatures)
			}

			// Realign extraFeatures from engine-block granularity to canonical-block
			// granularity. ParseRawExtraKeys returns one entry per engine block, but
			// TokensToKVBlockKeys expects one entry per canonical block.
			if extraFeatures != nil && ev.LookaheadToken == nil {
				canonicalBlockCount := len(ev.Tokens) / p.tokenProcessor.BlockSize()
				if canonicalBlockCount == 0 {
					// Tokens don't fill a complete canonical block; no realignment needed
					// since TokensToKVBlockKeys will produce zero keys anyway.
					extraFeatures = nil
				} else {
					extraFeatures = realignExtraFeatures(extraFeatures, p.tokenProcessor.BlockSize(), len(ev.Tokens))
				}
			}

			traceLogger := log.FromContext(ctx).V(logging.TRACE)
			if traceLogger.Enabled() {
				nonNil := 0
				for _, ef := range extraFeatures {
					if ef != nil {
						nonNil++
					}
				}
				traceLogger.Info("BlockStored extra_features",
					"podIdentifier", podIdentifier,
					"hasExtraKeys", ev.ExtraKeys != nil,
					"parsedBlockCount", len(extraFeatures),
					"nonNilBlocks", nonNil,
					"numTokens", len(ev.Tokens),
					"numEngineKeys", len(ev.BlockHashes))
				for bIdx, ef := range extraFeatures {
					if ef != nil {
						traceLogger.Info("BlockStored block extra",
							"podIdentifier", podIdentifier,
							"blockIdx", bIdx,
							"mmHashes", fmt.Sprintf("%+v", ef.MMHashes))
					}
				}
			}

			var requestKeys []kvblock.BlockHash
			var err error
			if ev.LookaheadToken != nil {
				rawTokens := make([]uint32, len(ev.Tokens)+1)
				copy(rawTokens, ev.Tokens)
				rawTokens[len(ev.Tokens)] = *ev.LookaheadToken
				requestKeys, err = p.tokenProcessor.TokensToBigramKVBlockKeys(
					parentRequestKey, rawTokens, ev.BlockSize, effectiveModelName, extraFeatures)
			} else {
				requestKeys, err = p.tokenProcessor.TokensToKVBlockKeys(
					parentRequestKey, ev.Tokens, effectiveModelName, extraFeatures)
			}
			if err != nil {
				debugLogger.Error(err, "Failed to generate request keys",
					"podIdentifier", podIdentifier, "effectiveModelName", effectiveModelName)
				continue
			}

			if len(requestKeys) == 0 {
				resolved := p.handleDeviceTierUpdate(ctx, prefixIndex, ev.Tokens, engineKeys, podEntries, podIdentifier, deviceTier, specKind)
				// The dedup filter counts a tier that holds an anchored block
				// whether or not the update named a request key, since an anchor
				// lives while any scope references its block.
				if resolved || (len(ev.Tokens) == 0 && p.anchors.hasAny(podIdentifier, engineKeys)) {
					p.dedup.trackStore(storeScope, ev.BlockHashes)
				}
				continue
			}

			// Index.Add infers the engine->request mapping from the ratio of
			// len(engineKeys) to len(requestKeys) (1:1, many:1, or 1:many), and
			// needs the block sizes to place the canonical block boundaries.
			engineKeys = coveredEngineKeys(ev, engineKeys, len(requestKeys), format.BlockSize)
			geometry := kvblock.EngineGeometry{
				BlockSize:          engineBlockSize(ev),
				CanonicalBlockSize: format.BlockSize,
			}
			if err := prefixIndex.Add(ctx, engineKeys, requestKeys, podEntries, geometry); err != nil {
				debugLogger.Error(err, "Failed to add event to index",
					"podIdentifier", podIdentifier, "event", ev)
				continue
			}
			if ev.GroupIdx != nil && !hasExplicitKind && groupMeta.BlockSize == 0 {
				groupMeta.BlockSize = ev.BlockSize
				p.groupCatalog.Learn(podIdentifier, kvblock.GroupID(*ev.GroupIdx), groupMeta)
			}
			p.learnStoreFormat(prefixIndex, podIdentifier, format)
			p.dedup.trackStore(storeScope, ev.BlockHashes)

		case *BlockRemovedEvent:
			deviceTier := normalizeDeviceTier(ev.DeviceTier)
			index := prefixIndex.Index
			if ev.GroupIdx != nil {
				groupIdx := kvblock.GroupID(*ev.GroupIdx)
				meta, found := p.groupCatalog.Get(podIdentifier, groupIdx)
				if p.windowIndex != nil && found && isWindowIndexedSpecKind(KVCacheSpecKind(meta.Kind)) {
					// By kind, not by a known window size: Evict of blocks the
					// window index never stored is a no-op. The batch's earlier
					// window stores go in first.
					p.addWindowStores(ctx, prefixIndex, windowStores, podIdentifier, modelSeed)
					windowStores = nil
					index = p.windowIndex
				} else if !found || !isPrefixIndexableSpecKind(KVCacheSpecKind(meta.Kind)) {
					reason := "unsupported_cache_kind"
					if !found {
						reason = "unknown_group"
					}
					metrics.KVEventRemovalsSkipped.WithLabelValues(
						cacheKindLabel(KVCacheSpecKind(meta.Kind)), reason).Inc()
					log.FromContext(ctx).V(logging.TRACE).Info("Skipping KV cache remove event",
						"podIdentifier", podIdentifier,
						"groupIdx", groupIdx,
						"cacheKind", meta.Kind,
						"groupKnown", found)
					continue
				}
			}

			// Create PodEntry for this specific event's device tier.
			podEntries := []kvblock.PodEntry{{PodIdentifier: podIdentifier, DeviceTier: deviceTier}}
			if ev.GroupIdx != nil {
				podEntries[0].HasGroup = true
				podEntries[0].GroupIdx = kvblock.GroupID(*ev.GroupIdx)
			}

			// Reference-count duplicate removes: vLLM chunk-mode offloading can
			// re-announce a shared constituent hash across overlapping chunks, so
			// only forward a hash to the index once no outstanding store still
			// references it. Unknown hashes pass through (Evict is a no-op).
			removeScope := blockScope{
				podIdentifier:    podIdentifier,
				deviceTier:       deviceTier,
				groupIdx:         groupIdxOrNoGroup(ev.GroupIdx),
				dataParallelRank: noDataParallelRank,
			}
			hasAnchors := p.anchors.hasPod(podIdentifier)
			hashesToEvict, released := p.dedup.filterRemove(removeScope, ev.BlockHashes, hasAnchors)
			var dependents []kvblock.BlockHash
			if hasAnchors {
				dependents = p.anchors.remove(podIdentifier, modelSeed, released, hashesToEvict,
					p.tokenProcessor.BlockSize())
			}

			// Observe how many constituent block hashes were forwarded vs.
			// suppressed (these count block hashes, not BlockRemoved events).
			if forwarded := len(hashesToEvict); forwarded > 0 {
				metrics.DedupRemovedHashesForwarded.Add(float64(forwarded))
			}
			if suppressed := len(ev.BlockHashes) - len(hashesToEvict); suppressed > 0 {
				metrics.DedupRemovedHashesSuppressed.Add(float64(suppressed))
				log.FromContext(ctx).V(logging.TRACE).Info("Suppressed duplicate block removals",
					"podIdentifier", podIdentifier, "deviceTier", deviceTier,
					"received", len(ev.BlockHashes), "forwarded", len(hashesToEvict), "suppressed", suppressed)
			}

			if len(hashesToEvict) == 0 {
				break
			}
			// The Index handles engine->request key resolution internally for
			// both 1:1 (legacy) and 1:many (canonical) mappings.
			engineKeys := make([]kvblock.BlockHash, len(hashesToEvict))
			for i, hash := range hashesToEvict {
				engineKeys[i] = namespacedEngineKey(modelSeed, hash)
			}
			if err := index.Evict(ctx, kvblock.EngineKey, engineKeys, podEntries); err != nil {
				debugLogger.Error(err, "Failed to evict engine keys from index",
					"podIdentifier", podIdentifier, "keyCount", len(engineKeys))
			}
			// Request keys completed over a removed engine block by a later
			// store are not mapped from that block's engine key.
			if len(dependents) > 0 {
				if err := prefixIndex.Evict(ctx, kvblock.RequestKey, dependents, podEntries); err != nil {
					debugLogger.Error(err, "Failed to evict dependent request keys from index",
						"podIdentifier", podIdentifier, "keyCount", len(dependents))
				}
			}

		case *AllBlocksClearedEvent:
			debugLogger.Info("All blocks cleared event received",
				"podIdentifier", podIdentifier,
				"deviceTier", ev.DeviceTier,
				"modelName", modelName)

			// The clear bypasses the queued writes of earlier events.
			p.flushIndex(ctx, prefixIndex, podIdentifier)

			// An event that names a tier clears that tier alone. Without one,
			// AllBlocksCleared is pod-wide: vLLM reset its entire prefix cache
			// (e.g. after an RLHF weight update), so drop every entry for this pod
			// across all tiers. vLLM and SGLang both emit it with no tier annotation.
			if ev.DeviceTier != "" {
				tier := normalizeDeviceTier(ev.DeviceTier)
				p.clearTier(ctx, podIdentifier, tier, modelSeed)
				windowStores = slices.DeleteFunc(windowStores, func(s windowStore) bool {
					return s.scope.deviceTier == tier
				})
				continue
			}
			p.clearPod(ctx, podIdentifier, false)
			windowStores = nil

		default:
			debugLogger.Info("Unknown event", "podIdentifier", podIdentifier, "event", genericEvent)
		}
	}
	p.addWindowStores(ctx, prefixIndex, windowStores, podIdentifier, modelSeed)
	p.flushIndex(ctx, prefixIndex, podIdentifier)
}

// resolvedEngineKeys returns the engine keys whose request keys
// processEventBatch looks up in the prefix index for batch.
func (p *Pool) resolvedEngineKeys(batch *EventBatch, modelSeed uint64) []kvblock.BlockHash {
	var keys []kvblock.BlockHash
	resolve := func(hashes ...uint64) {
		for _, hash := range hashes {
			keys = append(keys, namespacedEngineKey(modelSeed, hash))
		}
	}
	for _, event := range batch.Events {
		switch ev := event.(type) {
		case *BlockStoredEvent:
			if ev.ParentHash != 0 {
				resolve(ev.ParentHash)
			}
			// Stores from other tiers and window index stores look up their
			// own blocks.
			if len(ev.Tokens) == 0 || normalizeDeviceTier(ev.DeviceTier) != defaultEventSourceDeviceTier ||
				(p.windowIndex != nil && ev.GroupIdx != nil) {
				resolve(ev.BlockHashes...)
			}
		case *BlockRemovedEvent:
			resolve(ev.BlockHashes...)
		}
	}
	return keys
}
