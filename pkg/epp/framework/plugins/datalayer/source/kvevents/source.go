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
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"sort"
	"strconv"
	"sync"
	"time"

	"k8s.io/apimachinery/pkg/labels"
	"sigs.k8s.io/controller-runtime/pkg/log"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
	events "github.com/llm-d/llm-d-router/pkg/kvevents"
	"github.com/llm-d/llm-d-router/pkg/kvevents/engineadapter"
)

const PluginType = "kv-events-source"

// SubscriberLookup is the part of SubscriberManager used for rank discovery.
type SubscriberLookup interface {
	StartLookup(ctx context.Context, key string) context.Context
	FinishLookup(
		subscriberCtx, lookupCtx context.Context,
		podIdentifier, sourceEndpoint, endpoint,
		snapshotEndpoint, topicFilter string,
		publishes bool,
	) error
}

// consumer is a bound EventConsumer and the plugin that bound it.
type consumer struct {
	owner plugin.TypedName
	events.EventConsumer
}

// Source shares one ordered, decoded event stream among the consumers that
// plugins bind to it. It follows endpoint lifecycle events as an extractor of
// the endpoint-notification-source and opens one subscriber per matching
// endpoint.
type Source struct {
	typedName      plugin.TypedName
	ctx            context.Context
	config         *events.Config
	stampSessionID *bool
	selector       labels.Selector
	pool           *events.Pool
	subscribers    *events.SubscriberManager
	mu             sync.RWMutex
	started        bool
	consumers      []consumer
	// resyncMu guards resyncs and every entry's pending, active, and
	// skipThrough maps, which are read by pool workers and updated on
	// consumer-initiated resync requests.
	resyncMu sync.Mutex
	resyncs  map[string]*resyncState
}

// Option configures optional behavior on a Source.
type Option func(*Source)

// WithStampSessionID overrides whether consumers bound to the source may stamp
// a request-id session onto dispatched requests that carry no client session
// id. When omitted, vLLM sources default to true and SGLang sources default to
// false.
func WithStampSessionID(enabled bool) Option {
	return func(s *Source) {
		v := enabled
		s.stampSessionID = &v
	}
}

// sourceParams extends events.Config with kv-events-source-only parameters.
type sourceParams struct {
	events.Config
	StampSessionID *bool `json:"stampSessionID,omitempty"`
}

// resyncState tracks the consumers of one endpoint that dropped their state
// on a continuous stream.
type resyncState struct {
	// pending consumers failed and wait for the next resync.
	pending map[int]bool
	// active consumers receive the running resync's rebuilt batches.
	active map[int]bool
	// skipThrough is the last shared sequence each resynced consumer's
	// rebuild covers.
	skipThrough map[int]uint64
}

// delivers reports whether consumer i receives the batch from source.
func (r *resyncState) delivers(i int, source events.EventSource) bool {
	if r == nil {
		return !source.Resync
	}
	if source.Resync {
		return r.active[i]
	}
	if through, ok := r.skipThrough[i]; ok {
		if source.Sequence <= through {
			return false
		}
		delete(r.skipThrough, i)
	}
	return true
}

var (
	_ fwkdl.EndpointExtractor = &Source{}
	_ fwkdl.Registrant        = &Source{}
	_ plugin.StateDumper      = &Source{}
	_ events.EventConsumer    = &Source{}
)

func Factory(name string, parameters *json.Decoder, handle plugin.Handle) (plugin.Plugin, error) {
	params := sourceParams{Config: *events.DefaultConfig()}
	if parameters != nil {
		if err := parameters.Decode(&params); err != nil {
			return nil, fmt.Errorf("parse %s config: %w", PluginType, err)
		}
	}
	var opts []Option
	if params.StampSessionID != nil {
		opts = append(opts, WithStampSessionID(*params.StampSessionID))
	}
	return New(handle.Context(), name, &params.Config, opts...)
}

func New(ctx context.Context, name string, cfg *events.Config, opts ...Option) (*Source, error) {
	s := &Source{typedName: plugin.TypedName{Type: PluginType, Name: name}, ctx: ctx, config: cfg}
	for _, opt := range opts {
		if opt != nil {
			opt(s)
		}
	}
	if err := s.start(s); err != nil {
		return nil, err
	}
	return s, nil
}

func (s *Source) start(consumer events.EventConsumer, opts ...events.SubscriberOption) error {
	ctx, cfg := s.ctx, s.config
	if cfg == nil || !cfg.DiscoverPods || cfg.PodDiscoveryConfig == nil || cfg.ZMQEndpoint != "" {
		return fmt.Errorf("%s requires per-endpoint pod discovery without a global zmqEndpoint", s.typedName.Type)
	}
	if cfg.PodDiscoveryConfig.SocketPort <= 0 {
		return fmt.Errorf("%s socketPort must be positive, got %d", s.typedName.Type, cfg.PodDiscoveryConfig.SocketPort)
	}
	//nolint:staticcheck // SA1019: reading the deprecated field to warn that it is ignored.
	if port := cfg.PodDiscoveryConfig.ReplaySocketPort; port > 0 {
		log.FromContext(ctx).Info("podDiscoveryConfig.replaySocketPort is deprecated and ignored: "+
			"without snapshotSocketPort a sequence gap or engine restart is not recovered and the pod is indexed from live events only",
			"replaySocketPort", port)
	}
	selector, err := labels.Parse(cfg.PodDiscoveryConfig.PodLabelSelector)
	if err != nil {
		return fmt.Errorf("parse pod label selector: %w", err)
	}
	adapter, err := engineadapter.NewAdapter(cfg.EngineType)
	if err != nil {
		return err
	}
	s.selector = selector
	s.pool, err = events.NewConsumerPool(cfg, adapter, consumer)
	if err != nil {
		return err
	}
	s.subscribers = events.NewSubscriberManager(s.pool, opts...)
	s.pool.Start(ctx)
	go func() {
		<-ctx.Done()
		s.subscribers.Shutdown(ctx)
		s.pool.Shutdown(ctx)
	}()
	return nil
}

func (s *Source) TypedName() plugin.TypedName { return s.typedName }

// EngineType returns the engine type the source decodes events for, defaulting
// an empty configured value to vLLM to match New.
func (s *Source) EngineType() string {
	if s.config == nil || s.config.EngineType == "" {
		return events.EngineTypeVLLM
	}
	return s.config.EngineType
}

// StampSessionID reports whether consumers may stamp a request-id session onto
// dispatched requests that carry no client session id. When unset, vLLM
// defaults to true (X-Session-ID header) and SGLang defaults to false (top-level
// body session_id, which opens a radix-native session under
// --enable-session-radix-cache).
func (s *Source) StampSessionID() bool {
	if s.stampSessionID != nil {
		return *s.stampSessionID
	}
	return s.EngineType() != events.EngineTypeSGLang
}

// RegisterDependencies subscribes the source to endpoint lifecycle events.
func (s *Source) RegisterDependencies(r fwkdl.Registrar) error {
	return s.register(r, s)
}

func (s *Source) register(r fwkdl.Registrar, extractor fwkdl.EndpointExtractor) error {
	return r.Register(fwkdl.PendingRegistration{
		Owner:      s.typedName,
		SourceType: sourcenotifications.EndpointNotificationSourceType,
		Extractor:  extractor,
		DefaultSource: sourcenotifications.NewEndpointDataSource(
			sourcenotifications.EndpointNotificationSourceType, sourcenotifications.EndpointNotificationSourceType),
	})
}

// AddConsumer delivers every endpoint's decoded stream to c. Consumers bind
// before endpoint discovery starts; owner names the binding plugin in errors
// and in the state dump.
func (s *Source) AddConsumer(owner plugin.TypedName, c events.EventConsumer) error {
	if c == nil {
		return fmt.Errorf("%s bound a nil KV event consumer", owner)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.started {
		return fmt.Errorf("%s bound a KV event consumer after endpoint discovery started", owner)
	}
	s.consumers = append(s.consumers, consumer{owner: owner, EventConsumer: c})
	return nil
}

// maxDumpSubscribers bounds the DumpState payload on large deployments.
const maxDumpSubscribers = 100

type sourceState struct {
	Subscribers      []string `json:"subscribers"`
	TotalSubscribers int      `json:"totalSubscribers"`
	MaxSubscribers   int      `json:"maxSubscribers"`
	Consumers        []string `json:"consumers"`
}

// DumpState reports the endpoints with an active subscriber, sorted and
// capped, and the plugins with a bound consumer.
func (s *Source) DumpState() (json.RawMessage, error) {
	ids, _ := s.subscribers.GetActiveSubscribers()
	sort.Strings(ids)
	total := len(ids)
	if total > maxDumpSubscribers {
		ids = ids[:maxDumpSubscribers]
	}
	s.mu.RLock()
	consumers := make([]string, 0, len(s.consumers))
	for _, c := range s.consumers {
		consumers = append(consumers, c.owner.String())
	}
	s.mu.RUnlock()
	return json.Marshal(sourceState{
		Subscribers: ids, TotalSubscribers: total, MaxSubscribers: maxDumpSubscribers, Consumers: consumers,
	})
}

func (s *Source) sealConsumers() {
	// Consumers run under the read lock, so only the first event takes the
	// write lock.
	s.mu.RLock()
	started := s.started
	s.mu.RUnlock()
	if !started {
		s.mu.Lock()
		s.started = true
		s.mu.Unlock()
	}
}

// Extract opens a subscriber for an endpoint that matches the selector and
// removes it when the endpoint is deleted or stops matching.
func (s *Source) Extract(ctx context.Context, event fwkdl.EndpointEvent) error {
	s.sealConsumers()
	meta := event.Endpoint.GetMetadata()
	if meta == nil || meta.ID.Name == "" {
		return nil
	}
	key := meta.ID.String()
	if event.Type == fwkdl.EventDelete || !s.selector.Matches(labels.Set(meta.Labels)) {
		s.subscribers.RemoveSubscriber(ctx, key)
		return nil
	}
	if meta.Address == "" {
		return nil
	}
	if meta.ZMQPort == 0 && s.config.PodDiscoveryConfig.GrpcBasePort > 0 {
		ReconcileSubscriberGRPC(s.ctx, s.subscribers, meta, s.config)
		return nil
	}
	zmqEndpoint, snapshot := SubscriberEndpoints(meta, s.config.PodDiscoveryConfig)
	return s.subscribers.EnsureSubscriber(s.ctx, key, PodIdentifier(meta),
		zmqEndpoint, snapshot, s.config.TopicFilter, true)
}

// ReconcileSubscriberGRPC resolves the publisher rank without blocking Extract.
func ReconcileSubscriberGRPC(
	ctx context.Context, sm SubscriberLookup,
	meta *fwkdl.EndpointMetadata, cfg *events.Config,
) {
	key := meta.ID.String()
	lookupCtx := sm.StartLookup(ctx, key)
	meta = meta.Clone()

	go func() {
		const maxRankRetryDelay = 30 * time.Second
		delay := time.Second
		logger := log.FromContext(ctx)
		pd := cfg.PodDiscoveryConfig
		rank, publishes, err := retrievePublisherRank(lookupCtx, meta, pd.GrpcBasePort)
		for err != nil {
			if lookupCtx.Err() != nil {
				return
			}
			if errors.Is(err, errMissingDPRank) {
				logger.Error(err, "Stopping KV-events rank lookup", "endpoint", key)
				return
			}
			logger.Error(err, "GetServerInfo failed, retrying", "endpoint", key, "retryIn", delay)

			select {
			case <-lookupCtx.Done():
				return
			case <-time.After(delay):
				rank, publishes, err = retrievePublisherRank(lookupCtx, meta, pd.GrpcBasePort)
				delay = min(2*delay, maxRankRetryDelay)
			}
		}

		sourceID := PodIdentifier(meta)
		meta.RankIndex = int(rank)
		endpoint, snapshot := SubscriberEndpoints(meta, pd)
		if err := sm.FinishLookup(ctx, lookupCtx, key, sourceID,
			endpoint, snapshot, cfg.TopicFilter, publishes); err != nil {
			logger.Error(err, "Failed to ensure KV-events subscriber", "endpoint", key)
		}
	}()
}

// PodIdentifier returns the per-endpoint KV-block index key for pod-discovery
// subscriptions. Each engine publishes KV events on its own socket; when a pod
// serves several ranks behind one port, the rank suffix keeps each rank's
// blocks distinct in the index.
func PodIdentifier(meta *fwkdl.EndpointMetadata) string {
	if meta.RankByHeader {
		return meta.Address + ":" + meta.Port + "/rank-" + strconv.Itoa(meta.RankIndex)
	}
	return meta.Address + ":" + meta.Port
}

// SubscriberEndpoints returns the endpoint's KV-events and snapshot socket
// addresses; an empty snapshot address disables snapshot recovery. An
// endpoint with ZMQPort gets no snapshot address: that port follows the
// configured port plus rank offset and can belong to another engine on the
// same address.
func SubscriberEndpoints(meta *fwkdl.EndpointMetadata, cfg *events.PodDiscoveryConfig) (zmqEndpoint, snapshotEndpoint string) {
	if meta.ZMQPort > 0 {
		return "tcp://" + net.JoinHostPort(meta.Address, strconv.Itoa(meta.ZMQPort)), ""
	}
	// vLLM offsets each engine's publisher ports by its data-parallel rank,
	// which RankIndex holds (global when a data-parallel group spans pods).
	offset := meta.GetRankIndex()
	zmqEndpoint = "tcp://" + net.JoinHostPort(meta.Address, strconv.Itoa(cfg.SocketPort+offset))
	if snapshotPort := cfg.SnapshotSocketPort; snapshotPort > 0 {
		snapshotEndpoint = "tcp://" + net.JoinHostPort(meta.Address, strconv.Itoa(snapshotPort+offset))
	}
	return zmqEndpoint, snapshotEndpoint
}

// PodSelector returns the pod label selector configured on this source.
func (s *Source) PodSelector() labels.Selector {
	return s.selector
}

// RequestResync asks snapshot-capable subscribers of sourceEndpoint to rebuild
// only consumer's state from a snapshot without disturbing other consumers
// bound to this source. Returns true when a snapshot-capable subscriber
// accepted the resync request.
func (s *Source) RequestResync(consumer events.EventConsumer, sourceEndpoint string) bool {
	if consumer == nil || sourceEndpoint == "" {
		return false
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	idx := -1
	for i, c := range s.consumers {
		if c.EventConsumer == consumer {
			idx = i
			break
		}
	}
	if idx < 0 {
		return false
	}
	s.markConsumerPendingResync(idx, sourceEndpoint)
	if !s.subscribers.RequestResync(sourceEndpoint) {
		s.unmarkConsumerPendingResync(idx, sourceEndpoint)
		return false
	}
	return true
}

// ProcessEvents delivers a batch to every consumer. A resync batch reaches
// only the consumers being resynced, which skip shared batches the rebuild
// covers.
func (s *Source) ProcessEvents(ctx context.Context, source events.EventSource, batch events.EventBatch) error {
	s.mu.RLock()
	defer s.mu.RUnlock()
	for i, c := range s.consumers {
		if !s.deliversToConsumer(i, source) {
			continue
		}
		if err := invoke(func() error { return c.ProcessEvents(ctx, source, batch) }); err != nil {
			log.FromContext(ctx).Error(err, "KV event consumer failed", "consumer", c.owner, "endpoint", source.Endpoint)
			if resetErr := invoke(func() error { return c.Reset(ctx, source) }); resetErr != nil {
				log.FromContext(ctx).Error(resetErr, "KV event consumer reset failed", "consumer", c.owner, "endpoint", source.Endpoint)
			}
			// The stream is continuous, so the subscriber sees no gap; the
			// reset consumer gets its state back from a rebuild of the endpoint.
			// It leaves a running resync, whose earlier batches it dropped.
			s.markConsumerPendingResync(i, source.Endpoint)
			s.subscribers.RequestResync(source.Endpoint)
		}
	}
	return nil
}

// Reset resets every consumer of the endpoint. A resync reset resets the
// consumers that requested the resync and starts delivering the rebuild to
// them.
func (s *Source) Reset(ctx context.Context, source events.EventSource) error {
	s.mu.RLock()
	defer s.mu.RUnlock()
	var targets map[int]bool
	if source.Resync {
		targets = s.beginConsumerResync(source.Endpoint, source.Sequence)
	} else {
		s.resyncMu.Lock()
		delete(s.resyncs, source.Endpoint)
		s.resyncMu.Unlock()
	}
	var errs []error
	for i, c := range s.consumers {
		if source.Resync && !targets[i] {
			continue
		}
		if err := invoke(func() error { return c.Reset(ctx, source) }); err != nil {
			errs = append(errs, fmt.Errorf("reset %s: %w", c.owner, err))
		}
	}
	return errors.Join(errs...)
}

func (s *Source) deliversToConsumer(i int, source events.EventSource) bool {
	s.resyncMu.Lock()
	defer s.resyncMu.Unlock()
	return s.resyncs[source.Endpoint].delivers(i, source)
}

func (s *Source) markConsumerPendingResync(i int, endpoint string) {
	s.resyncMu.Lock()
	defer s.resyncMu.Unlock()
	state := s.resyncStateLocked(endpoint)
	delete(state.active, i)
	delete(state.skipThrough, i)
	state.pending[i] = true
}

func (s *Source) unmarkConsumerPendingResync(i int, endpoint string) {
	s.resyncMu.Lock()
	defer s.resyncMu.Unlock()
	state := s.resyncs[endpoint]
	if state == nil {
		return
	}
	delete(state.pending, i)
	if len(state.pending) == 0 && len(state.active) == 0 && len(state.skipThrough) == 0 {
		delete(s.resyncs, endpoint)
	}
}

func (s *Source) beginConsumerResync(endpoint string, sequence uint64) map[int]bool {
	s.resyncMu.Lock()
	defer s.resyncMu.Unlock()
	state := s.resyncStateLocked(endpoint)
	targets := make(map[int]bool, len(state.pending))
	active := make(map[int]bool, len(state.pending))
	for i := range state.pending {
		targets[i] = true
		active[i] = true
		state.skipThrough[i] = sequence
	}
	state.active = active
	state.pending = map[int]bool{}
	return targets
}

// resyncStateLocked returns the endpoint's resync state, creating it when absent.
// Caller must hold resyncMu.
func (s *Source) resyncStateLocked(endpoint string) *resyncState {
	if s.resyncs == nil {
		s.resyncs = map[string]*resyncState{}
	}
	state := s.resyncs[endpoint]
	if state == nil {
		state = &resyncState{pending: map[int]bool{}, active: map[int]bool{}, skipThrough: map[int]uint64{}}
		s.resyncs[endpoint] = state
	}
	return state
}

func invoke(fn func() error) (err error) {
	defer func() {
		if value := recover(); value != nil {
			err = fmt.Errorf("KV event consumer panicked: %v", value)
		}
	}()
	return fn()
}
