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

// Package queue provides the priority-ordered SafeQueue used by flow control.
package queue

import (
	"container/heap"
	"sync"
	"sync/atomic"

	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/internal/policyguard"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

// PriorityQueueName identifies the priority queue implementation (used for benchmark labels).
//
// This queue provides a concurrent-safe priority queue whose ordering is maintained by an internal
// container/heap. Resumed items precede fresh items, and items within each tier are ordered by the
// configured OrderingPolicy, with the highest-priority item at the head.
//
// Each item's position in the heap is tracked on its handle, enabling O(log n) targeted removal.
const PriorityQueueName = "PriorityQueue"

// orderingExtensionPoint labels the OrderingPolicy in plugin_panics_total.
const orderingExtensionPoint = "OrderingPolicy"

// New creates a SafeQueue that orders resumed items ahead of fresh items and uses policy within
// each tier. Passing a policy already wrapped by NewOrderingPolicy unwraps it so resumed status is
// evaluated once at Add time. Peek returns the highest-priority item.
func New(policy flowcontrol.OrderingPolicy) contracts.SafeQueue {
	return newPriorityQueue(policy)
}

// NewOrderingPolicy wraps policy so resumed items strictly precede fresh items before delegating
// to policy.Less within each tier. TypedName delegates to policy so cross-flow policy compatibility
// checks (such as global-strict) verify the configured policy type. Returns nil when policy is nil
// and returns policy unchanged if it is already wrapped.
func NewOrderingPolicy(policy flowcontrol.OrderingPolicy) flowcontrol.OrderingPolicy {
	if policy == nil {
		return nil
	}
	if _, ok := policy.(*resumedFirstOrderingPolicy); ok {
		return policy
	}
	return &resumedFirstOrderingPolicy{inner: policy}
}

type resumedFirstOrderingPolicy struct {
	inner flowcontrol.OrderingPolicy
}

var _ flowcontrol.OrderingPolicy = &resumedFirstOrderingPolicy{}

func (p *resumedFirstOrderingPolicy) TypedName() fwkplugin.TypedName {
	return p.inner.TypedName()
}

func (p *resumedFirstOrderingPolicy) Less(a, b flowcontrol.QueueItemAccessor) bool {
	if a == nil && b == nil {
		return false
	}
	if a == nil {
		return false
	}
	if b == nil {
		return true
	}
	ra, rb := isResumed(a), isResumed(b)
	if ra != rb {
		return ra
	}
	return p.inner.Less(a, b)
}

func isResumed(item flowcontrol.QueueItemAccessor) bool {
	if item == nil {
		return false
	}
	req := item.OriginalRequest()
	return req != nil && req.Resumed()
}

// heapItem holds a queued item together with its current position in the heap. It doubles as the
// item's flowcontrol.QueueItemHandle, allowing O(log n) removal by index without a side lookup
// table.
type heapItem struct {
	item flowcontrol.QueueItemAccessor
	// byteSize is the item's byte size as reported at Add time. Removal paths debit this booked
	// value rather than re-reading the request, so the queue's byte accounting stays exact even if
	// a caller-implemented FlowControlRequest.ByteSize() is not stable across calls.
	byteSize uint64
	index    int // position in itemHeap.items; set to -1 once removed.
	// resumed is booked at Add time alongside byteSize so a caller whose FlowControlRequest.Resumed()
	// changes after admission cannot violate the heap invariant.
	resumed bool
	// failed is set on both items of a comparison the policy panicked in. A failed item sorts behind
	// all others without another policy call. Only Cleanup and Drain remove it.
	failed        bool
	isInvalidated atomic.Bool
}

// Handle returns the heap item itself, which is used as the handle.
func (h *heapItem) Handle() any { return h }

// Invalidate marks the handle as invalid.
func (h *heapItem) Invalidate() { h.isInvalidated.Store(true) }

// IsInvalidated returns true if the handle has been invalidated.
func (h *heapItem) IsInvalidated() bool { return h.isInvalidated.Load() }

var _ flowcontrol.QueueItemHandle = &heapItem{}

// itemHeap implements container/heap.Interface. It is NOT goroutine-safe; the owning
// priorityQueue guards all access with its mutex.
type itemHeap struct {
	items  []*heapItem
	policy flowcontrol.OrderingPolicy
	// cmpI and cmpJ are the positions policy compares, which are those of the failed pair when it panics.
	cmpI, cmpJ int
	// unsettled is set when items fail, because their place in the heap changes.
	unsettled bool
}

func (h *itemHeap) Len() int { return len(h.items) }

// Less orders the heap so that resumed items precede fresh items and, within each tier, the
// highest-priority item per policy sits at the root.
func (h *itemHeap) Less(i, j int) bool {
	hi, hj := h.items[i], h.items[j]
	if hi.failed || hj.failed {
		return !hi.failed
	}
	if hi.resumed != hj.resumed {
		return hi.resumed
	}
	h.cmpI, h.cmpJ = i, j
	return h.policy.Less(hi.item, hj.item)
}

// pushGuarded, fixGuarded and initGuarded run the container/heap operation up to the first comparison the
// policy panics in. The heap swaps only between comparisons, so it then still holds every item, but out of
// order: settle or Cleanup has to follow.
func (h *itemHeap) pushGuarded(hi *heapItem) {
	defer func() {
		if r := recover(); r != nil {
			h.failCompared(r)
		}
	}()
	heap.Push(h, hi)
}

func (h *itemHeap) fixGuarded(i int) {
	defer func() {
		if r := recover(); r != nil {
			h.failCompared(r)
		}
	}()
	heap.Fix(h, i)
}

func (h *itemHeap) initGuarded() {
	defer func() {
		if r := recover(); r != nil {
			h.failCompared(r)
		}
	}()
	heap.Init(h)
}

// failCompared marks the pair the policy panicked on, whose panic value is r.
func (h *itemHeap) failCompared(r any) {
	h.items[h.cmpI].failed, h.items[h.cmpJ].failed, h.unsettled = true, true, true
	policyguard.Record(log.Log, r, orderingExtensionPoint, h.policy)
}

// settle restores the heap order after items failed. More items can fail while it does, so it repeats
// until none does.
func (h *itemHeap) settle() {
	for h.unsettled {
		h.unsettled = false
		h.initGuarded()
	}
}

func (h *itemHeap) Swap(i, j int) {
	h.items[i], h.items[j] = h.items[j], h.items[i]
	h.items[i].index = i
	h.items[j].index = j
}

func (h *itemHeap) Push(x any) {
	hi := x.(*heapItem)
	hi.index = len(h.items)
	h.items = append(h.items, hi)
}

func (h *itemHeap) Pop() any {
	old := h.items
	n := len(old)
	hi := old[n-1]
	old[n-1] = nil // Avoid retaining the removed item.
	hi.index = -1  // Mark as no longer in the heap.
	h.items = old[:n-1]
	return hi
}

// priorityQueue implements the SafeQueue interface using a container/heap.
// The heap is ordered by the provided policy, with higher priority considered closer to the head.
// This implementation is concurrent-safe.
//
// The queue owns its statistics. len and byteSize are published snapshots of the heap's state,
// assigned in the same critical section as every mutation: len is stored from len(heap.items) and
// byteSize credits/debits each item's booked size exactly once. Neither can drift from the heap's
// actual contents, so both are non-negative by construction.
type priorityQueue struct {
	heap     *itemHeap
	len      atomic.Int64
	byteSize atomic.Uint64
	mu       sync.RWMutex
}

// newPriorityQueue creates a new priority queue with the given policy.
func newPriorityQueue(policy flowcontrol.OrderingPolicy) *priorityQueue {
	if wrapped, ok := policy.(*resumedFirstOrderingPolicy); ok {
		policy = wrapped.inner
	}
	return &priorityQueue{
		heap: &itemHeap{
			items:  make([]*heapItem, 0),
			policy: policy,
		},
	}
}

// --- SafeQueue Interface Implementation ---

// Len returns the number of items in the queue.
func (pq *priorityQueue) Len() int {
	return int(pq.len.Load())
}

// ByteSize returns the total byte size of all items in the queue.
func (pq *priorityQueue) ByteSize() uint64 {
	return pq.byteSize.Load()
}

// Peek returns the highest-priority item without removing it, or nil if the queue holds none that the
// policy could order.
// Time complexity: O(1).
func (pq *priorityQueue) Peek() flowcontrol.QueueItemAccessor {
	pq.mu.RLock()
	defer pq.mu.RUnlock()

	if len(pq.heap.items) == 0 || pq.heap.items[0].failed {
		return nil
	}
	return pq.heap.items[0].item
}

// Add adds an item to the queue.
// Time complexity: O(log n).
func (pq *priorityQueue) Add(item flowcontrol.QueueItemAccessor) {
	var (
		byteSize uint64
		resumed  bool
	)
	if req := item.OriginalRequest(); req != nil {
		byteSize = req.ByteSize()
		resumed = req.Resumed()
	}
	hi := &heapItem{
		item:     item,
		byteSize: byteSize,
		index:    -1,
		resumed:  resumed,
	}

	pq.mu.Lock()
	pq.heap.pushGuarded(hi)
	pq.heap.settle()
	// Publish the handle only once the item is resident in the heap, so a non-nil handle strictly
	// implies heap membership to concurrent observers.
	item.SetHandle(hi)
	pq.len.Store(int64(len(pq.heap.items)))
	pq.byteSize.Add(hi.byteSize)
	pq.mu.Unlock()
}

// Remove removes an item from the queue.
// Time complexity: O(log n).
func (pq *priorityQueue) Remove(handle flowcontrol.QueueItemHandle) (flowcontrol.QueueItemAccessor, error) {
	if handle == nil {
		return nil, contracts.ErrInvalidQueueItemHandle
	}
	hi, ok := handle.(*heapItem)
	if !ok {
		return nil, contracts.ErrInvalidQueueItemHandle
	}

	pq.mu.Lock()
	defer pq.mu.Unlock()

	if hi.IsInvalidated() {
		return nil, contracts.ErrInvalidQueueItemHandle
	}

	// Validate membership by identity: a *heapItem is created in Add and only ever lives in a single
	// queue's slice, so a matching pointer at its tracked index proves it belongs to this queue and
	// is still present. This also guards against a stale index (e.g., the item was concurrently
	// removed) reading out of bounds or removing the wrong item.
	i := hi.index
	if i < 0 || i >= len(pq.heap.items) || pq.heap.items[i] != hi {
		return nil, contracts.ErrQueueItemNotFound
	}
	// The policy can panic on the item between a caller's Peek and Remove. Cleanup returns it then.
	if hi.failed {
		return nil, contracts.ErrQueueItemNotFound
	}

	// Like heap.Remove, but the item is out of the heap before the policy is called.
	if last := len(pq.heap.items) - 1; last != i {
		pq.heap.Swap(i, last)
		pq.heap.Pop()
		pq.heap.fixGuarded(i)
		pq.heap.settle()
	} else {
		pq.heap.Pop()
	}
	pq.len.Store(int64(len(pq.heap.items)))
	pq.byteSize.Add(^hi.byteSize + 1) // Atomic subtraction of the booked size.
	hi.Invalidate()
	return hi.item, nil
}

// Cleanup removes the items that satisfy the predicate and those the policy panicked on.
func (pq *priorityQueue) Cleanup(predicate contracts.PredicateFunc) []flowcontrol.QueueItemAccessor {
	pq.mu.Lock()
	defer pq.mu.Unlock()

	removedItems := pq.compactLocked(nil, predicate)
	if len(removedItems) == 0 {
		return nil
	}
	// Re-establish the heap property on the remaining items. Those that fail meanwhile go too.
	for len(pq.heap.items) > 0 {
		pq.heap.initGuarded()
		if !pq.heap.unsettled {
			break
		}
		pq.heap.unsettled = false
		removedItems = pq.compactLocked(removedItems, nil)
	}
	return removedItems
}

// compactLocked removes the failed items and, unless predicate is nil, those that satisfy it, and appends
// them to removedItems. It does not restore the heap order. The caller must hold pq.mu.
func (pq *priorityQueue) compactLocked(removedItems []flowcontrol.QueueItemAccessor, predicate contracts.PredicateFunc) []flowcontrol.QueueItemAccessor {
	// Compact survivors in place: the kept count never exceeds the read index, so survivors can be
	// written back into the existing backing array instead of allocating a second slice.
	items := pq.heap.items
	kept := 0
	for _, hi := range items {
		if hi.failed || (predicate != nil && predicate(hi.item)) {
			removedItems = append(removedItems, hi.item)
			hi.Invalidate()
			hi.index = -1
			pq.byteSize.Add(^hi.byteSize + 1) // Atomic subtraction of the booked size.
			continue
		}
		items[kept] = hi
		hi.index = kept
		kept++
	}

	// Clear the vacated tail so removed items aren't retained by the backing array.
	clear(items[kept:])
	pq.heap.items = items[:kept]
	pq.len.Store(int64(kept))
	return removedItems
}

// Drain removes all items from the queue.
func (pq *priorityQueue) Drain() []flowcontrol.QueueItemAccessor {
	pq.mu.Lock()
	defer pq.mu.Unlock()

	drainedItems := make([]flowcontrol.QueueItemAccessor, len(pq.heap.items))
	for i, hi := range pq.heap.items {
		drainedItems[i] = hi.item
		hi.Invalidate()
		hi.index = -1
	}

	pq.heap.items = make([]*heapItem, 0)
	pq.len.Store(0)
	pq.byteSize.Store(0)

	return drainedItems
}
