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
	"sync"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

// SubscriberManager manages multiple ZMQ subscribers, one per LLM engine.
type SubscriberManager struct {
	pool         *Pool
	options      []SubscriberOption
	subscribers  map[string]*subscriberEntry
	lookups      map[string]context.CancelFunc
	replayTimers replayTimers
	mu           sync.RWMutex
}

// subscriberEntry represents a single subscriber and its cancellation.
type subscriberEntry struct {
	subscriber       *zmqSubscriber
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

// ensureSubscriberLocked requires sm.mu to be held.
func (sm *SubscriberManager) ensureSubscriberLocked(
	ctx context.Context,
	podIdentifier, sourceEndpoint, endpoint, snapshotEndpoint, topicFilter string,
	remoteSocket bool,
) error {
	debugLogger := log.FromContext(ctx).V(logging.DEBUG)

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
			metrics.SubscriberActive.Set(float64(len(sm.subscribers)))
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
	metrics.SubscriberActive.Set(float64(len(sm.subscribers)))

	debugLogger.Info("Subscriber created and started", "podIdentifier", podIdentifier, "endpoint", endpoint)
	return nil
}

// RemoveSubscriber removes a subscriber for the given pod identifier and reports whether it existed.
func (sm *SubscriberManager) RemoveSubscriber(ctx context.Context, podIdentifier string) bool {
	sm.mu.Lock()
	defer sm.mu.Unlock()

	sm.cancelLookupLocked(podIdentifier)
	return sm.removeSubscriberLocked(ctx, podIdentifier)
}

// removeSubscriberLocked requires sm.mu to be held.
func (sm *SubscriberManager) removeSubscriberLocked(
	ctx context.Context, podIdentifier string,
) bool {
	debugLogger := log.FromContext(ctx).V(logging.DEBUG)

	entry, exists := sm.subscribers[podIdentifier]
	if !exists {
		debugLogger.Info("Subscriber does not exist, nothing to remove", "podIdentifier", podIdentifier)
		return false
	}

	debugLogger.Info("Removing subscriber", "podIdentifier", podIdentifier, "endpoint", entry.endpoint)
	sm.retireSubscriber(entry)
	delete(sm.subscribers, podIdentifier)
	metrics.SubscriberActive.Set(float64(len(sm.subscribers)))
	cleanupSubscriberMetrics(entry)
	return true
}

// RequestResync asks the subscribers of a serving endpoint to reset its
// consumers and load the publisher's state again from its snapshot. A
// subscriber without a snapshot endpoint has no state to load and keeps its
// stream as is. Returns true when at least one snapshot-capable subscriber
// was flagged for resync.
func (sm *SubscriberManager) RequestResync(sourceEndpoint string) bool {
	sm.mu.RLock()
	defer sm.mu.RUnlock()
	requested := false
	for _, entry := range sm.subscribers {
		if entry.sourceEndpoint == sourceEndpoint && entry.snapshotEndpoint != "" {
			entry.subscriber.resync.Store(true)
			requested = true
		}
	}
	return requested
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
	entry.cancel()
	entry.subscriber.retire(resetSource)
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
	dones := make([]chan struct{}, 0, len(sm.subscribers))
	for podIdentifier, entry := range sm.subscribers {
		debugLogger.Info("Shutting down subscriber", "podIdentifier", podIdentifier)
		entry.cancel()
		cleanupSubscriberMetrics(entry)
		dones = append(dones, entry.done)
	}

	sm.subscribers = make(map[string]*subscriberEntry)
	metrics.SubscriberActive.Set(0)
	sm.mu.Unlock()

	for _, done := range dones {
		<-done
	}
	debugLogger.Info("All subscribers shut down")
}

// GetActiveSubscribers returns the list of active pod identifiers and their endpoints.
func (sm *SubscriberManager) GetActiveSubscribers() ([]string, []string) {
	sm.mu.RLock()
	defer sm.mu.RUnlock()

	identifiers := make([]string, 0, len(sm.subscribers))
	endpoints := make([]string, 0, len(sm.subscribers))
	for id, entry := range sm.subscribers {
		identifiers = append(identifiers, id)
		endpoints = append(endpoints, entry.endpoint)
	}
	return identifiers, endpoints
}
