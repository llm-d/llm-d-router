/*
Copyright 2025 The llm-d Authors.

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

package kvevents

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"sync"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

// SubscriberManager manages KV event subscribers for serving endpoints.
type SubscriberManager struct {
	options     []SubscriberOption
	pool        *Pool
	subscribers map[string]*subscriberEntry
	grpcStreams map[grpcStreamKey]*subscriberEntry
	grpcOwners  map[string]*subscriberEntry
	// grpcPending holds registrations that a stream at the same address blocks.
	grpcPending  map[string]grpcRegistration
	lookups      map[string]context.CancelFunc
	replayTimers replayTimers
	mu           sync.RWMutex
}

// source includes the requested routing rank for rank-multiplexed listeners.
// Without a routing rank, discovery requires a single advertised source.
type grpcStreamKey struct {
	source, address string
}

type grpcRegistration struct {
	ctx      context.Context
	stream   grpcStreamKey
	discover DiscoverGRPCSource
}

// subscriberEntry represents a single subscriber and its cancellation.
type subscriberEntry struct {
	subscriber       *zmqSubscriber
	grpc             *grpcSubscriber
	owners           map[string]struct{}
	cancel           context.CancelFunc
	endpoint         string
	sourceEndpoint   string
	snapshotEndpoint string
	releaseMetrics   func()
	// done is closed once the subscriber's goroutine has returned.
	done chan struct{}
}

// SubscriberOption configures the receivers owned by a subscriber manager.
type SubscriberOption func(*zmqSubscriber)

// WithResetOnLoss requires a single publisher with contiguous sequence
// numbers. It resets the source's consumers on a sequence gap or repeat,
// disconnect, malformed frame, undecodable payload or queue rejection
// of a nonempty batch. It has no effect with a snapshot endpoint or
// without a source endpoint.
func WithResetOnLoss() SubscriberOption {
	return func(z *zmqSubscriber) { z.resetOnLoss = z.sourceEndpoint != "" && z.snapshotEndpoint == "" }
}

// NewSubscriberManager creates a new subscriber manager.
func NewSubscriberManager(pool *Pool, options ...SubscriberOption) *SubscriberManager {
	return &SubscriberManager{
		pool:         pool,
		options:      options,
		subscribers:  make(map[string]*subscriberEntry),
		grpcStreams:  make(map[grpcStreamKey]*subscriberEntry),
		grpcOwners:   make(map[string]*subscriberEntry),
		grpcPending:  make(map[string]grpcRegistration),
		lookups:      make(map[string]context.CancelFunc),
		replayTimers: (replayTimers{}).withDefaults(),
	}
}

func (sm *SubscriberManager) StartLookup(
	ctx context.Context, key string,
) context.Context {
	sm.mu.Lock()
	defer sm.mu.Unlock()

	sm.cancelLookupLocked(key)

	lookupCtx, cancel := context.WithCancel(ctx)
	sm.lookups[key] = cancel

	return lookupCtx
}

// FinishLookup applies a lookup result if the lookup is still valid.
func (sm *SubscriberManager) FinishLookup(
	subscriberCtx, lookupCtx context.Context,
	podIdentifier, sourceEndpoint, endpoint,
	snapshotEndpoint, topicFilter string,
	publishes bool,
) error {
	sm.mu.Lock()
	defer sm.mu.Unlock()

	if lookupCtx.Err() != nil {
		return nil
	}

	sm.cancelLookupLocked(podIdentifier)

	if !publishes {
		if owned := sm.grpcOwners[podIdentifier]; owned != nil {
			defer sm.reconcileAfterGRPCRetirementLocked(owned)
		}
		sm.removeSubscriberLocked(subscriberCtx, podIdentifier)
		return nil
	}

	return sm.ensureSubscriberLocked(subscriberCtx, podIdentifier,
		sourceEndpoint, endpoint, snapshotEndpoint, topicFilter, true)
}

// cancelLookupLocked requires sm.mu to be held.
func (sm *SubscriberManager) cancelLookupLocked(key string) {
	if cancel := sm.lookups[key]; cancel != nil {
		cancel()
		delete(sm.lookups, key)
	}
}

// EnsureSubscriber ensures a subscriber exists for the given pod.
// If the subscriber already exists with the same transport, source and
// snapshot endpoints, it's a no-op. If an endpoint changed, the old subscriber is
// removed and a new one is created.
func (sm *SubscriberManager) EnsureSubscriber(
	ctx context.Context,
	podIdentifier, sourceEndpoint, endpoint, snapshotEndpoint, topicFilter string,
	remoteSocket bool,
) error {
	sm.mu.Lock()
	defer sm.mu.Unlock()

	sm.cancelLookupLocked(podIdentifier)
	return sm.ensureSubscriberLocked(ctx, podIdentifier, sourceEndpoint,
		endpoint, snapshotEndpoint, topicFilter, remoteSocket)
}

// EnsureGRPCSubscriber shares a serving stream among endpoint IDs with the same
// source and address. ctx must be the manager's lifetime, not an endpoint's.
func (sm *SubscriberManager) EnsureGRPCSubscriber(
	ctx context.Context, key, source, address string, discover DiscoverGRPCSource,
) error {
	sm.mu.Lock()
	defer sm.mu.Unlock()

	sm.cancelLookupLocked(key)
	delete(sm.grpcPending, key)
	owned := sm.grpcOwners[key]
	if owned != nil {
		defer sm.reconcileAfterGRPCRetirementLocked(owned)
	}
	return sm.ensureGRPCSubscriberLocked(key, grpcRegistration{ctx: ctx, stream: grpcStreamKey{source, address}, discover: discover})
}

func (sm *SubscriberManager) ensureGRPCSubscriberLocked(key string, registration grpcRegistration) error {
	ctx, streamKey := registration.ctx, registration.stream
	if err := ctx.Err(); err != nil {
		return err
	}
	decoder, ok := sm.pool.adapter.(grpcBatchDecoder)
	if !ok {
		return errors.New("KV event adapter does not support protobuf streaming")
	}

	owned := sm.grpcOwners[key]
	owners := map[string]struct{}{key: {}}
	if existing := sm.grpcStreams[streamKey]; existing != nil {
		select {
		case <-existing.done:
			// Keep registrations while replacing the finished receiver.
			sm.removeGRPCStreamLocked(streamKey, existing)
			owners = existing.owners
			owners[key] = struct{}{}
		default:
			if owned != existing {
				sm.removeSubscriberLocked(ctx, key)
				existing.owners[key] = struct{}{}
				sm.grpcOwners[key] = existing
			}
			return nil
		}
	}
	for otherKey, other := range sm.grpcStreams {
		if otherKey.address != streamKey.address || (other == owned && len(other.owners) == 1) {
			continue
		}
		// PodIdentifier appends a rank suffix only for rank-routed endpoints.
		// An unranked endpoint at this address could discover that same rank.
		if strings.HasPrefix(streamKey.source, otherKey.source+"/rank-") ||
			strings.HasPrefix(otherKey.source, streamKey.source+"/rank-") {
			sm.removeSubscriberLocked(ctx, key)
			sm.grpcPending[key] = registration
			return fmt.Errorf("cannot mix ranked and unranked KV event subscriptions at %s", streamKey.address)
		}
	}

	// Keep the series alive when an endpoint moves to a new stream.
	subMetrics := metrics.RetainSubscriberMetrics(key)
	sm.removeSubscriberLocked(ctx, key)
	subCtx, cancel := context.WithCancel(ctx)
	done := make(chan struct{})
	subscriber := &grpcSubscriber{
		pool: sm.pool, decoder: decoder, discover: registration.discover, key: key,
		source: streamKey.source, address: streamKey.address, metrics: subMetrics,
	}
	entry := &subscriberEntry{
		grpc: subscriber, cancel: cancel, endpoint: streamKey.address, sourceEndpoint: streamKey.source,
		owners: owners, releaseMetrics: subMetrics.Release, done: done,
	}
	sm.grpcStreams[streamKey] = entry
	for owner := range owners {
		sm.grpcOwners[owner] = entry
	}
	sm.updateActiveLocked()
	if sm.pool.consumer != nil {
		sm.pool.dispatch(&RawMessage{SourceEndpoint: streamKey.source, reset: true})
	}
	go func() {
		subscriber.run(subCtx)
		close(done)
		sm.mu.Lock()
		defer sm.mu.Unlock()
		if sm.grpcStreams[streamKey] == entry {
			sm.removeGRPCStreamLocked(streamKey, entry)
			sm.reconcileAfterGRPCRetirementLocked(entry)
		}
	}()
	return nil
}

// reconcileAfterGRPCRetirementLocked subscribes the registrations that a retired
// stream was blocking. It requires sm.mu to be held.
func (sm *SubscriberManager) reconcileAfterGRPCRetirementLocked(old *subscriberEntry) {
	if sm.grpcStreams[grpcStreamKey{old.sourceEndpoint, old.endpoint}] == old {
		return
	}
	for _, key := range slices.Sorted(maps.Keys(sm.grpcPending)) {
		registration := sm.grpcPending[key]
		if registration.stream.address != old.endpoint {
			continue
		}
		delete(sm.grpcPending, key)
		// A registration that is still blocked returns to grpcPending.
		if err := sm.ensureGRPCSubscriberLocked(key, registration); err != nil {
			log.FromContext(registration.ctx).V(logging.DEBUG).Info("KV event subscription not started",
				"subscriber", key, "error", err.Error())
		}
	}
}

// ensureSubscriberLocked requires sm.mu to be held.
func (sm *SubscriberManager) ensureSubscriberLocked(
	ctx context.Context,
	podIdentifier, sourceEndpoint, endpoint, snapshotEndpoint, topicFilter string,
	remoteSocket bool,
) error {
	debugLogger := log.FromContext(ctx).V(logging.DEBUG)

	if owned := sm.grpcOwners[podIdentifier]; owned != nil {
		sm.removeSubscriberLocked(ctx, podIdentifier)
		defer sm.reconcileAfterGRPCRetirementLocked(owned)
	}
	delete(sm.grpcPending, podIdentifier)
	// Check if subscriber already exists
	if entry, exists := sm.subscribers[podIdentifier]; exists {
		if entry.endpoint == endpoint && entry.sourceEndpoint == sourceEndpoint &&
			entry.snapshotEndpoint == snapshotEndpoint {
			// Subscriber already exists with the same endpoint, nothing to do
			log.FromContext(ctx).V(logging.TRACE).Info("Subscriber already exists", "podIdentifier", podIdentifier, "endpoint", endpoint)
			return nil
		}
		// Endpoint changed, remove old subscriber
		debugLogger.Info("Endpoint changed, removing old subscriber",
			"podIdentifier", podIdentifier,
			"oldEndpoint", entry.endpoint,
			"newEndpoint", endpoint,
			"oldSourceEndpoint", entry.sourceEndpoint,
			"newSourceEndpoint", sourceEndpoint,
			"oldSnapshotEndpoint", entry.snapshotEndpoint,
			"newSnapshotEndpoint", snapshotEndpoint)
		sm.retireSubscriber(entry)
		delete(sm.subscribers, podIdentifier)
		// Register the replacement before releasing the retired receiver's metrics.
		defer cleanupSubscriberMetrics(entry)
		if err := ctx.Err(); err != nil {
			sm.updateActiveLocked()
			return err
		}
	}

	// Create new subscriber
	debugLogger.Info("Creating new subscriber", "podIdentifier", podIdentifier, "endpoint", endpoint)
	subscriber := newZMQSubscriber(
		sm.pool, podIdentifier, sourceEndpoint, endpoint, snapshotEndpoint, topicFilter, remoteSocket)
	subscriber.replayTimers = sm.replayTimers
	for _, opt := range sm.options {
		opt(subscriber)
	}

	// Create a context and start subscriber
	subCtx, cancel := context.WithCancel(ctx)
	done := make(chan struct{})
	subscriberMetrics := metrics.RetainSubscriberMetrics(podIdentifier)
	subscriber.subscriberMetrics = subscriberMetrics
	if sm.pool.consumer != nil && sourceEndpoint != "" {
		sm.pool.AddTask(&RawMessage{SourceEndpoint: sourceEndpoint, reset: true})
	}
	go func() {
		defer close(done)
		subscriber.Start(subCtx)
	}()

	// Update subscribers
	sm.subscribers[podIdentifier] = &subscriberEntry{
		subscriber:       subscriber,
		cancel:           cancel,
		endpoint:         endpoint,
		sourceEndpoint:   sourceEndpoint,
		snapshotEndpoint: snapshotEndpoint,
		releaseMetrics:   subscriberMetrics.Release,
		done:             done,
	}
	sm.updateActiveLocked()

	debugLogger.Info("Subscriber created and started", "podIdentifier", podIdentifier, "endpoint", endpoint)
	return nil
}

// RemoveSubscriber removes a subscriber for the given pod identifier and reports whether it existed.
func (sm *SubscriberManager) RemoveSubscriber(ctx context.Context, podIdentifier string) bool {
	sm.mu.Lock()
	defer sm.mu.Unlock()

	sm.cancelLookupLocked(podIdentifier)
	if owned := sm.grpcOwners[podIdentifier]; owned != nil {
		defer sm.reconcileAfterGRPCRetirementLocked(owned)
	}
	return sm.removeSubscriberLocked(ctx, podIdentifier)
}

// removeSubscriberLocked requires sm.mu to be held.
func (sm *SubscriberManager) removeSubscriberLocked(
	ctx context.Context, podIdentifier string,
) bool {
	_, pending := sm.grpcPending[podIdentifier]
	delete(sm.grpcPending, podIdentifier)
	if entry := sm.grpcOwners[podIdentifier]; entry != nil {
		delete(sm.grpcOwners, podIdentifier)
		delete(entry.owners, podIdentifier)
		if len(entry.owners) == 0 {
			sm.removeGRPCStreamLocked(grpcStreamKey{entry.sourceEndpoint, entry.endpoint}, entry)
		}
		return true
	}
	debugLogger := log.FromContext(ctx).V(logging.DEBUG)

	entry, exists := sm.subscribers[podIdentifier]
	if !exists {
		debugLogger.Info("Subscriber does not exist, nothing to remove", "podIdentifier", podIdentifier)
		return pending
	}

	debugLogger.Info("Removing subscriber", "podIdentifier", podIdentifier, "endpoint", entry.endpoint)
	sm.retireSubscriber(entry)
	delete(sm.subscribers, podIdentifier)
	sm.updateActiveLocked()
	cleanupSubscriberMetrics(entry)
	return true
}

func (sm *SubscriberManager) removeGRPCStreamLocked(key grpcStreamKey, entry *subscriberEntry) {
	delete(sm.grpcStreams, key)
	for id := range entry.owners {
		delete(sm.grpcOwners, id)
	}
	sm.retireSubscriber(entry)
	sm.updateActiveLocked()
	cleanupSubscriberMetrics(entry)
}

func (sm *SubscriberManager) updateActiveLocked() {
	metrics.SubscriberActive.Set(float64(len(sm.subscribers) + len(sm.grpcStreams)))
}

// RequestResync asks the subscribers of a serving endpoint to reset its
// consumers and load the publisher's state again from its snapshot. A
// subscriber without a snapshot endpoint has no state to load and keeps its
// stream as is.
func (sm *SubscriberManager) RequestResync(sourceEndpoint string) {
	sm.mu.RLock()
	defer sm.mu.RUnlock()
	for _, entry := range sm.subscribers {
		if entry.sourceEndpoint == sourceEndpoint && entry.snapshotEndpoint != "" {
			entry.subscriber.resync.Store(true)
		}
	}
}

// retireSubscriber stops a subscriber without waiting for its socket goroutine.
// A source reset is only safe when no other subscriber still represents the
// same serving endpoint.
func (sm *SubscriberManager) retireSubscriber(entry *subscriberEntry) {
	resetSource := entry.sourceEndpoint != ""
	if resetSource {
		for _, other := range sm.subscribers {
			if other != entry && other.sourceEndpoint == entry.sourceEndpoint {
				resetSource = false
				break
			}
		}
	}
	if resetSource {
		for _, other := range sm.grpcStreams {
			if other != entry && other.sourceEndpoint == entry.sourceEndpoint {
				resetSource = false
				break
			}
		}
	}
	entry.cancel()
	if entry.grpc != nil {
		entry.grpc.retire(resetSource)
	} else {
		entry.subscriber.retire(resetSource)
	}
}

// cleanupSubscriberMetrics releases a removed receiver's registration after its
// receive loop exits. Queued decode errors are guarded by the released handle.
func cleanupSubscriberMetrics(entry *subscriberEntry) {
	go func() {
		<-entry.done
		entry.releaseMetrics()
	}()
}

// Shutdown shuts down all subscribers and waits for their goroutines to exit.
func (sm *SubscriberManager) Shutdown(ctx context.Context) {
	debugLogger := log.FromContext(ctx).V(logging.DEBUG)
	debugLogger.Info("Shutting down subscriber manager")

	sm.mu.Lock()
	for key := range sm.lookups {
		sm.cancelLookupLocked(key)
	}
	dones := make([]chan struct{}, 0, len(sm.subscribers)+len(sm.grpcStreams))
	for podIdentifier, entry := range sm.subscribers {
		debugLogger.Info("Shutting down subscriber", "podIdentifier", podIdentifier)
		entry.cancel()
		cleanupSubscriberMetrics(entry)
		dones = append(dones, entry.done)
	}
	for _, entry := range sm.grpcStreams {
		entry.cancel()
		cleanupSubscriberMetrics(entry)
		dones = append(dones, entry.done)
	}

	sm.subscribers = make(map[string]*subscriberEntry)
	clear(sm.grpcStreams)
	clear(sm.grpcOwners)
	clear(sm.grpcPending)
	sm.updateActiveLocked()
	sm.mu.Unlock()

	for _, done := range dones {
		<-done
	}
	debugLogger.Info("All subscribers shut down")
}

// GetActiveSubscribers reports one endpoint ID and address per managed subscriber.
func (sm *SubscriberManager) GetActiveSubscribers() ([]string, []string) {
	sm.mu.RLock()
	defer sm.mu.RUnlock()

	n := len(sm.subscribers) + len(sm.grpcStreams)
	identifiers := make([]string, 0, n)
	endpoints := make([]string, 0, n)
	for id, entry := range sm.subscribers {
		identifiers = append(identifiers, id)
		endpoints = append(endpoints, entry.endpoint)
	}
	for _, entry := range sm.grpcStreams {
		var id string
		for owner := range entry.owners {
			if id == "" || owner < id {
				id = owner
			}
		}
		identifiers = append(identifiers, id)
		endpoints = append(endpoints, entry.endpoint)
	}
	return identifiers, endpoints
}
