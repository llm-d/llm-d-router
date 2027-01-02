/*
Copyright 2026 The Kubernetes Authors.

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

package eviction

import (
	"container/heap"
	"fmt"
	"maps"
	"runtime/debug"
	"sync"

	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// Labels of the two policies in plugin_panics_total.
const (
	orderingExtensionPoint = "EvictionOrderingPolicy"
	filterExtensionPoint   = "EvictionFilterPolicy"
)

// heapEntry is the internal wrapper that pairs an EvictionItem with its heap index.
// This keeps the index as a queue implementation detail, not exposed on the domain type.
type heapEntry struct {
	item  *flowcontrol.EvictionItem
	index int
	// Track may reuse the item with a different priority.
	countedPriority int
	// failed is set on both entries of a comparison the ordering policy panicked in. A failed entry sorts
	// behind all others without another policy call until settle removes it from the heap.
	failed bool
}

// EvictionQueue tracks all in-flight requests and maintains a min-heap of evictable ones.
// The ordering and filter policies are pluggable via the EvictionOrderingPolicy and EvictionFilterPolicy interfaces.
// A request that either policy panics on stays in flight and is not evictable.
//
// All exported methods are goroutine-safe.
type EvictionQueue struct {
	mu          sync.Mutex
	h           evictionHeap
	handles     map[string]*heapEntry                // requestID → heap entry (for O(log n) removal)
	allInFlight map[string]*flowcontrol.EvictionItem // all tracked requests
	filter      flowcontrol.EvictionFilterPolicy

	// evictableByPriority counts only entries in handles, under mu.
	evictableByPriority map[int]int
}

// NewEvictionQueue creates a queue with the given ordering and filter policies.
func NewEvictionQueue(
	ordering flowcontrol.EvictionOrderingPolicy,
	filter flowcontrol.EvictionFilterPolicy,
) *EvictionQueue {
	q := &EvictionQueue{
		handles:     make(map[string]*heapEntry),
		allInFlight: make(map[string]*flowcontrol.EvictionItem),
		filter:      filter,

		evictableByPriority: make(map[int]int),
	}
	q.h = evictionHeap{
		entries: make([]*heapEntry, 0),
		policy:  ordering,
	}
	heap.Init(&q.h)
	return q
}

// Track registers an in-flight request. If the filter policy accepts it, the item enters the eviction heap.
// If a request with the same ID is already tracked, it is replaced.
func (q *EvictionQueue) Track(item *flowcontrol.EvictionItem) {
	q.mu.Lock()
	defer q.mu.Unlock()

	// Remove existing entry if re-tracked with the same ID.
	if existing, ok := q.handles[item.RequestID]; ok {
		heap.Remove(&q.h, existing.index)
		q.removeHandle(existing)
	}

	q.allInFlight[item.RequestID] = item

	if q.accept(item) {
		e := &heapEntry{item: item, countedPriority: item.Priority}
		heap.Push(&q.h, e)
		q.handles[item.RequestID] = e
		q.evictableByPriority[e.countedPriority]++
	}
	q.settle()
}

func (q *EvictionQueue) accept(item *flowcontrol.EvictionItem) bool {
	defer recoverPolicy(filterExtensionPoint, q.filter)
	return q.filter.Accept(item)
}

// Untrack removes a request from tracking. Called when a request completes.
func (q *EvictionQueue) Untrack(requestID string) {
	q.mu.Lock()
	defer q.mu.Unlock()

	if e, ok := q.handles[requestID]; ok {
		heap.Remove(&q.h, e.index)
		q.removeHandle(e)
		q.settle()
	}

	delete(q.allInFlight, requestID)
}

// PopIfBelow removes and returns the next item for eviction only if its priority is strictly below
// priorityBound. If the heap is empty or the top item has Priority >= priorityBound, it returns nil
// without modifying the queue. Only the top item is checked, so the ordering policy must place the
// lowest priority first.
func (q *EvictionQueue) PopIfBelow(priorityBound int) *flowcontrol.EvictionItem {
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.h.Len() == 0 || q.h.entries[0].item.Priority >= priorityBound {
		return nil
	}
	e := heap.Pop(&q.h).(*heapEntry)
	q.removeHandle(e)
	delete(q.allInFlight, e.item.RequestID)
	q.settle()
	return e.item
}

// removeHandle accounts for an entry leaving the heap. The caller holds mu.
func (q *EvictionQueue) removeHandle(e *heapEntry) {
	delete(q.handles, e.item.RequestID)
	priority := e.countedPriority
	if q.evictableByPriority[priority]--; q.evictableByPriority[priority] == 0 {
		delete(q.evictableByPriority, priority)
	}
}

// settle removes the failed entries from the heap and restores its order. More can fail while it does, so it
// repeats until none does. The requests stay in flight.
func (q *EvictionQueue) settle() {
	for q.h.unsettled {
		q.h.unsettled = false
		kept := 0
		for _, e := range q.h.entries {
			if e.failed {
				q.removeHandle(e)
				continue
			}
			e.index = kept
			q.h.entries[kept] = e
			kept++
		}
		clear(q.h.entries[kept:])
		q.h.entries = q.h.entries[:kept]
		heap.Init(&q.h)
	}
}

// Peek returns a shallow copy of the most-evictable item without removing it, or nil if the heap
// is empty. The returned copy is safe to read without holding any lock and modifications to it do
// not affect the heap ordering.
func (q *EvictionQueue) Peek() *flowcontrol.EvictionItem {
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.h.Len() == 0 {
		return nil
	}
	item := *q.h.entries[0].item
	return &item
}

// EvictableLen returns the number of items in the eviction heap.
func (q *EvictionQueue) EvictableLen() int {
	q.mu.Lock()
	defer q.mu.Unlock()
	return q.h.Len()
}

func (q *EvictionQueue) evictableCounts() map[int]int {
	q.mu.Lock()
	defer q.mu.Unlock()
	return maps.Clone(q.evictableByPriority)
}

// InFlightLen returns the total number of tracked in-flight requests.
func (q *EvictionQueue) InFlightLen() int {
	q.mu.Lock()
	defer q.mu.Unlock()
	return len(q.allInFlight)
}

// --- container/heap.Interface implementation ---

type evictionHeap struct {
	entries []*heapEntry
	policy  flowcontrol.EvictionOrderingPolicy
	// unsettled is set when entries fail, because their place in the heap changes.
	unsettled bool
}

func (h evictionHeap) Len() int { return len(h.entries) }

func (h *evictionHeap) Less(i, j int) bool {
	a, b := h.entries[i], h.entries[j]
	if a.failed || b.failed {
		return !a.failed
	}
	less, ok := h.policyLess(a.item, b.item)
	if !ok {
		a.failed, b.failed, h.unsettled = true, true, true
	}
	return less
}

// policyLess returns policy.Less(a, b). ok is false if the policy panicked.
func (h *evictionHeap) policyLess(a, b *flowcontrol.EvictionItem) (less, ok bool) {
	defer recoverPolicy(orderingExtensionPoint, h.policy)
	return h.policy.Less(a, b), true
}

// recoverPolicy catches a panic from an eviction policy, logs it with its stack
// trace, and increments plugin_panics_total.
func recoverPolicy(extensionPoint string, p plugin.Plugin) {
	if r := recover(); r != nil {
		name := p.TypedName()
		metrics.RecordPluginPanic(extensionPoint, name.Type, name.Name)
		log.Log.Error(fmt.Errorf("%v", r), "Plugin panicked", "extensionPoint", extensionPoint, "plugin", name,
			"stack", string(debug.Stack()))
	}
}

func (h evictionHeap) Swap(i, j int) {
	h.entries[i], h.entries[j] = h.entries[j], h.entries[i]
	h.entries[i].index = i
	h.entries[j].index = j
}

func (h *evictionHeap) Push(x any) {
	e := x.(*heapEntry)
	e.index = len(h.entries)
	h.entries = append(h.entries, e)
}

func (h *evictionHeap) Pop() any {
	old := h.entries
	n := len(old)
	e := old[n-1]
	old[n-1] = nil // avoid memory leak
	h.entries = old[:n-1]
	e.index = -1
	return e
}
