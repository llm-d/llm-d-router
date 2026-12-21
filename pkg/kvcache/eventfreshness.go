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

package kvcache

import (
	"sync"
	"time"

	"go.opentelemetry.io/otel/trace"
	"k8s.io/apimachinery/pkg/util/sets"
)

// defaultEventFreshnessPods caps how many pods EventFreshness tracks. Entries
// are dropped when a subscriber goes away, so the cap only has to survive pod
// churn between those cleanups.
const defaultEventFreshnessPods = 1024

// maxFreshnessLinks caps the links one Observe call returns. Matching reads a
// filtered candidate set, so the cap bounds a span's size in configurations
// that consider most of the fleet.
const maxFreshnessLinks = 32

// EventFreshness records, per pod, the engine timestamp of the newest KV event
// batch applied to the index and the span that applied it. Matching reads it to
// report how stale the index was for the pods it was asked to match, and to
// link a request trace to the event processing that produced the blocks it
// matched; scoring reads the age of the pod that scored highest.
//
// The KV event pipeline is the only writer and the indexer the only reader.
type EventFreshness struct {
	mu    sync.RWMutex
	pods  map[string]podFreshness
	limit int
	// now is the clock, so tests do not have to sleep to age an entry.
	now func() time.Time
}

type podFreshness struct {
	// eventTime is when the engine created the batch, not when it was applied:
	// the gap between the two is what makes the index stale.
	eventTime time.Time
	spanCtx   trace.SpanContext
}

// FreshnessObservation is what matching reports for one candidate set.
type FreshnessObservation struct {
	// MaxAge is the age of the stalest pod in the set, so a single number
	// bounds how far behind the index could have been for the decision.
	MaxAge time.Duration
	// Known counts pods in the set that have applied an event, which separates
	// a fresh index from one that has never heard from the pod.
	Known int
	// Links point at the events_process spans that last updated the set.
	Links []trace.Link
}

// NewEventFreshness returns a tracker holding at most limit pods. A limit of
// zero or less selects defaultEventFreshnessPods.
func NewEventFreshness(limit int) *EventFreshness {
	if limit <= 0 {
		limit = defaultEventFreshnessPods
	}
	return &EventFreshness{
		pods:  make(map[string]podFreshness),
		limit: limit,
		now:   time.Now,
	}
}

// Record stores eventTime as the newest applied batch for podIdentifier. An
// older timestamp is ignored: batches can be applied out of order, and the
// freshest one is what describes the index. spanCtx is kept only when it can
// be linked to, so an unsampled span costs nothing at read time.
//
// A timestamp ahead of this host's clock is ignored, the same rule the lag
// metric applies. A kept one reports a negative age, which the reader clamps
// to zero and reads as a current index, and it outranks every batch behind it
// until the engine's clock catches up. Clock skew between the engine and the
// router is the usual cause.
func (f *EventFreshness) Record(podIdentifier string, eventTime time.Time, spanCtx trace.SpanContext) {
	if f == nil || podIdentifier == "" || eventTime.IsZero() {
		return
	}
	if eventTime.After(f.now()) {
		return
	}

	f.mu.Lock()
	defer f.mu.Unlock()

	if existing, ok := f.pods[podIdentifier]; ok && existing.eventTime.After(eventTime) {
		return
	}
	if _, ok := f.pods[podIdentifier]; !ok && len(f.pods) >= f.limit {
		f.evictOldestLocked()
	}

	entry := podFreshness{eventTime: eventTime}
	if spanCtx.IsValid() && spanCtx.IsSampled() {
		entry.spanCtx = spanCtx
	}
	f.pods[podIdentifier] = entry
}

// evictOldestLocked drops the pod whose newest event is oldest, which is the
// entry least likely to describe a pod still publishing.
func (f *EventFreshness) evictOldestLocked() {
	var oldestPod string
	var oldest time.Time
	for pod, entry := range f.pods {
		if oldestPod == "" || entry.eventTime.Before(oldest) {
			oldestPod, oldest = pod, entry.eventTime
		}
	}
	if oldestPod != "" {
		delete(f.pods, oldestPod)
	}
}

// Forget drops podIdentifier, so a pod that goes away stops reporting an age
// that only grows.
func (f *EventFreshness) Forget(podIdentifier string) {
	if f == nil {
		return
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	delete(f.pods, podIdentifier)
}

// Observe reports the freshness of podIdentifiers. An empty set means the
// caller did not restrict the pods, in which case the whole tracker is the set.
//
// Callers read this before opening the span the links belong to, since OTel
// takes links at span creation.
func (f *EventFreshness) Observe(podIdentifiers sets.Set[string]) FreshnessObservation {
	if f == nil {
		return FreshnessObservation{}
	}

	now := f.now()
	var obs FreshnessObservation

	f.mu.RLock()
	defer f.mu.RUnlock()

	visit := func(entry podFreshness) {
		obs.Known++
		if age := now.Sub(entry.eventTime); age > obs.MaxAge {
			obs.MaxAge = age
		}
		if entry.spanCtx.IsValid() && len(obs.Links) < maxFreshnessLinks {
			obs.Links = append(obs.Links, trace.Link{SpanContext: entry.spanCtx})
		}
	}

	if podIdentifiers.Len() == 0 {
		for _, entry := range f.pods {
			visit(entry)
		}
		return obs
	}
	for pod := range podIdentifiers {
		if entry, ok := f.pods[pod]; ok {
			visit(entry)
		}
	}
	return obs
}

// ageFor reports how old the newest applied event for podIdentifier is. The
// second result is false when the pod has not applied one, which scoring
// reports as a missing attribute rather than as an age of zero.
func (f *EventFreshness) ageFor(podIdentifier string) (time.Duration, bool) {
	if f == nil {
		return 0, false
	}
	f.mu.RLock()
	defer f.mu.RUnlock()
	entry, ok := f.pods[podIdentifier]
	if !ok {
		return 0, false
	}
	return f.now().Sub(entry.eventTime), true
}
