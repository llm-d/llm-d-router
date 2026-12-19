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

package registry

import (
	"sync"

	"github.com/llm-d/llm-d-router/pkg/common/clamp"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
)

// fairAdmissionQueue decorates the SafeQueue of each flow in a band that enables fair admission. It keeps the queue in
// the band's length index and its items in Add order, so the band's longest queues and a queue's last-added item are
// found in O(1). Its owning managedQueue serializes every call under mq.mu.
type fairAdmissionQueue struct {
	contracts.SafeQueue
	mq    *managedQueue
	index *queueLenIndex

	// newest is the handle of the last-added item still queued. The queued items' handles are linked in Add order, so a
	// removal from any position unlinks its item in O(1) and the queue keeps no removed item reachable.
	newest *addedHandle

	// index.mu protects the fields below. finalized counts the queued items marked finalized. byQueued lists the queue
	// in the index under its queued count, byLive under its live count: queued minus finalized.
	finalized        int
	byQueued, byLive lenBucketNode
}

// addedHandle is the handle a fairAdmissionQueue gives each item it adds. It wraps the decorated queue's handle and
// links the item to the queued items added just before and after it.
type addedHandle struct {
	flowcontrol.QueueItemHandle
	// queue is the queue the item was added to. Set once at Add, so MarkFinalized can read it without holding a lock.
	queue *fairAdmissionQueue
	// prev, next and state are protected by index.mu.
	prev, next *addedHandle
	state      addedState
}

type addedState uint8

const (
	addedLinked addedState = iota
	addedFinalized
	addedRemoved
)

var _ contracts.FinalizationMarker = (*addedHandle)(nil)

// MarkFinalized stops counting a finalized item as live while it still holds its queue slot.
func (h *addedHandle) MarkFinalized() {
	h.queue.index.mu.Lock()
	defer h.queue.index.mu.Unlock()
	h.markFinalizedLocked()
}

// markFinalizedLocked counts h once, and only while it is queued: the item can leave its queue before MarkFinalized
// takes the lock.
func (h *addedHandle) markFinalizedLocked() {
	if h.state != addedLinked {
		return
	}
	q := h.queue
	h.state = addedFinalized
	q.finalized++
	q.index.byLive.move(&q.byLive, q.byQueued.n-q.finalized)
}

func (q *fairAdmissionQueue) Add(item flowcontrol.QueueItemAccessor) {
	q.SafeQueue.Add(item)
	q.index.mu.Lock()
	defer q.index.mu.Unlock()
	h := &addedHandle{QueueItemHandle: item.Handle(), queue: q, prev: q.newest}
	if q.newest != nil {
		q.newest.next = h
	}
	q.newest = h
	q.syncLocked()
	item.SetHandle(h)
	// An item finalized before SetHandle publishes h marks the decorated queue's handle, which does not count it.
	if f, ok := item.(contracts.FinalizationReporter); ok && f.IsFinalized() {
		h.markFinalizedLocked()
	}
}

func (q *fairAdmissionQueue) Remove(handle flowcontrol.QueueItemHandle) (flowcontrol.QueueItemAccessor, error) {
	h, ok := handle.(*addedHandle)
	if !ok {
		return nil, contracts.ErrInvalidQueueItemHandle
	}
	item, err := q.SafeQueue.Remove(h.QueueItemHandle)
	if err == nil {
		q.index.mu.Lock()
		q.unlink(h)
		q.syncLocked()
		q.index.mu.Unlock()
	}
	return item, err
}

func (q *fairAdmissionQueue) Cleanup(predicate contracts.PredicateFunc) []flowcontrol.QueueItemAccessor {
	return q.removed(q.SafeQueue.Cleanup(predicate))
}

func (q *fairAdmissionQueue) Drain() []flowcontrol.QueueItemAccessor {
	return q.removed(q.SafeQueue.Drain())
}

// removed unlinks items that left the queue together and moves the queue in the index.
func (q *fairAdmissionQueue) removed(items []flowcontrol.QueueItemAccessor) []flowcontrol.QueueItemAccessor {
	if len(items) == 0 {
		return items
	}
	q.index.mu.Lock()
	defer q.index.mu.Unlock()
	for _, item := range items {
		q.unlink(item.Handle().(*addedHandle))
	}
	q.syncLocked()
	return items
}

// unlink drops h from the Add-order links and from the finalized count, with index.mu held.
func (q *fairAdmissionQueue) unlink(h *addedHandle) {
	if h.state == addedFinalized {
		q.finalized--
	}
	h.state = addedRemoved
	if h.prev != nil {
		h.prev.next = h.next
	}
	if h.next != nil {
		h.next.prev = h.prev
	} else {
		q.newest = h.prev
	}
	h.prev, h.next = nil, nil
}

// syncLocked records the queue's length and live count in the index, with index.mu held.
func (q *fairAdmissionQueue) syncLocked() {
	n := q.Len()
	q.index.queued += n - q.byQueued.n
	q.index.byQueued.move(&q.byQueued, n)
	q.index.byLive.move(&q.byLive, n-q.finalized)
}

// evictNewest is FlowRegistry.EvictNewest's commit on q, called with mq.mu held. It decides on the index under index.mu:
// room when the band holds fewer items than its limit, otherwise the removal of q's newest item when q is still the
// longest live queue, holds margin more live items than arrival does, and admit reports true. A live count only drops
// between the victim lookup and this call, so q may have stopped being the longest.
func (q *fairAdmissionQueue) evictNewest(arrival *fairAdmissionQueue, margin int, admit func() bool) (flowcontrol.QueueItemAccessor, bool) {
	x := q.index
	x.mu.Lock()
	defer x.mu.Unlock()
	if x.queued < x.limit {
		return nil, true
	}
	if q.byLive.n < x.byLive.top || q.byLive.n < arrival.byLive.n+margin || !admit() {
		return nil, false
	}
	// A positive margin means q holds a live item, so newest is queued under mq.mu and the SafeQueue removal cannot fail.
	h := q.newest
	item, _ := q.SafeQueue.Remove(h.QueueItemHandle)
	q.unlink(h)
	q.syncLocked()
	return item, false
}

// queueLenIndex orders a band's non-empty fair-admission queues twice. byLive ranks eviction victims. byQueued names
// the queue whose stale drop can free the most slots; one live order is not enough, because a queue holding only
// cancelled requests has no live rank, so it would never be scanned and a live request would be evicted while those
// requests hold slots. The index keeps its own copy of the band's queued count because the eviction commit decides
// under mu, while the band statistics change after each queue mutation releases mu.
type queueLenIndex struct {
	// mu serializes updates: the Run goroutine adds and dispatches while cleanup-sweep workers, flow deletion and
	// finalizing requests change other queues of the same band. It is taken inside a queue's critical section, after
	// mq.mu, and never held while taking an mq.mu.
	mu sync.Mutex
	// limit is the band's maxRequests.
	limit int
	// queued counts the items of every queue in the index: the band's queued requests.
	queued           int
	byQueued, byLive lenBuckets
}

func newQueueLenIndex(limit uint64) *queueLenIndex {
	return &queueLenIndex{
		limit:    clamp.Int(limit),
		byQueued: lenBuckets{heads: make([]*lenBucketNode, 1)},
		byLive:   lenBuckets{heads: make([]*lenBucketNode, 1)},
	}
}

// longestQueued returns the managed queue holding the most items, or nil if the index is nil or every queue is empty.
// Among queues of equal length it returns the one that reached that length last.
func (x *queueLenIndex) longestQueued() contracts.ManagedQueue {
	if x == nil {
		return nil
	}
	x.mu.Lock()
	defer x.mu.Unlock()
	if q := x.byQueued.longest(); q != nil {
		return q.mq
	}
	return nil
}

// victim returns the queue holding the most live items. With no live item queued, it returns nil and whether the band
// holds fewer items than its limit.
func (x *queueLenIndex) victim() (*fairAdmissionQueue, bool) {
	x.mu.Lock()
	defer x.mu.Unlock()
	if q := x.byLive.longest(); q != nil {
		return q, false
	}
	return nil, x.queued < x.limit
}

// lenBuckets lists queues by a count so the queue with the highest count is found in O(1). heads[n] heads an intrusive
// list of the queues counted n; a queue counted zero is not listed. An update moves a queue by one bucket, except a
// Cleanup or Drain, which moves it down by the items it removed. heads never shrinks: 8 bytes per slot up to the
// highest count seen.
type lenBuckets struct {
	heads []*lenBucketNode
	// top is the highest non-empty bucket, zero if none.
	top int
}

// lenBucketNode places one queue in a lenBuckets.
type lenBucketNode struct {
	q          *fairAdmissionQueue
	prev, next *lenBucketNode
	n          int
}

// move lists e under count n at the head of its bucket, so among equal counts the queue that reached it last comes
// first.
func (b *lenBuckets) move(e *lenBucketNode, n int) {
	if e.n == n {
		return
	}
	if e.prev != nil {
		e.prev.next = e.next
	} else if e.n > 0 {
		b.heads[e.n] = e.next
	}
	if e.next != nil {
		e.next.prev = e.prev
	}
	e.prev, e.next, e.n = nil, nil, n
	if n > 0 {
		for len(b.heads) <= n {
			b.heads = append(b.heads, nil)
		}
		if head := b.heads[n]; head != nil {
			head.prev = e
			e.next = head
		}
		b.heads[n] = e
		b.top = max(b.top, n)
	}
	for b.top > 0 && b.heads[b.top] == nil {
		b.top--
	}
}

func (b *lenBuckets) longest() *fairAdmissionQueue {
	if e := b.heads[b.top]; e != nil {
		return e.q
	}
	return nil
}
