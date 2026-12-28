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

package internal

import (
	"container/heap"
	"time"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
)

// stageSaturations holds what one dispatch step read about the decode stage.
type stageSaturations struct {
	// decode is the saturation of the decode stage, below zero when it has no endpoints.
	decode float64
	// decodeServable reports that the pool has endpoints that serve decode, so a request that needs only decode can
	// be dispatched whatever the prefill stage holds.
	decodeServable bool
}

// decodeOpen reports whether a band whose ceiling is ceiling may dispatch requests that need only the decode stage:
// decode endpoints exist and the decode stage is below the ceiling. A missing prefill stage does not close it.
func (s stageSaturations) decodeOpen(ceiling float64) bool {
	return s.decodeServable && s.decode >= 0 && s.decode < ceiling
}

// dispatchLane classifies a queued item by the gates it can pass. An item in a lane stays in its flow's queue, under
// its flow's key, where flow accounting, queue limits and fairness bookkeeping see it as any other item; the lane is
// an index the processor keeps next to the queues, so it can reach the item while the gate that holds the rest of its
// band does not apply to it.
type dispatchLane uint8

const (
	// laneNone is an item that needs every stage.
	laneNone dispatchLane = iota
	// lanePrefillFree is an item whose stage demand (flowcontrol.StageDemander) needs decode and not prefill.
	lanePrefillFree
)

// laneOf returns the lane of req. The lane derives from the request's own methods, which the admission controller
// sets from what it verified, never from its flow key, so a client choosing a fairness ID cannot place a request in a
// lane or hide one.
func laneOf(req flowcontrol.FlowControlRequest) dispatchLane {
	if req != nil && flowcontrol.PrefillFree(req) {
		return lanePrefillFree
	}
	return laneNone
}

// laneOfItem returns the lane the processor assigned to a queued item.
func laneOfItem(item flowcontrol.QueueItemAccessor) dispatchLane {
	if fi, ok := item.(*FlowItem); ok {
		return fi.lane
	}
	return laneNone
}

// laneIndex indexes the queued prefill-free items by priority band and flow. It is owned by the Run goroutine: only
// it reads or writes the index, and the band views handed to fairness policies are immutable snapshots of it.
//
// An entry leaves the index eagerly when the processor removes its item from the queue, whichever way it was
// dispatched. Items that leave otherwise (cancelled, expired or swept on another goroutine) are finalized first; the
// Run goroutine drops their entries when it builds a band view, and every prune interval across the whole index, so
// a finalized item is released within one interval whether or not more traffic arrives.
type laneIndex struct {
	bands map[int]*bandLane
	// n counts the entries over every band.
	n int
	// prunedAt is when the whole index was last pruned.
	prunedAt time.Time
}

// bandLane is one priority band's prefill-free items, by flow ID. n counts the entries of every flow.
type bandLane struct {
	priority int
	flows    map[string]*flowLane
	n        int
}

// flowLane is one flow's prefill-free items, as a heap ordered by the flow's OrderingPolicy, or by enqueue time when
// the flow has none. bytes sums the byte size of its entries.
type flowLane struct {
	band   *bandLane
	id     string
	policy flowcontrol.OrderingPolicy
	items  []*FlowItem
	bytes  uint64
}

func newLaneIndex() laneIndex {
	return laneIndex{bands: make(map[int]*bandLane)}
}

// add indexes item, which was just added to queue.
func (x *laneIndex) add(item *FlowItem, queue flowcontrol.FlowQueueAccessor) {
	key := item.OriginalRequest().FlowKey()
	band := x.bands[key.Priority]
	if band == nil {
		band = &bandLane{priority: key.Priority, flows: make(map[string]*flowLane)}
		x.bands[key.Priority] = band
	}
	flow := band.flows[key.ID]
	if flow == nil {
		flow = &flowLane{band: band, id: key.ID}
		band.flows[key.ID] = flow
	}
	flow.policy = queue.OrderingPolicy()
	item.laneFlow = flow
	heap.Push((*laneHeap)(flow), item)
	flow.bytes += item.OriginalRequest().ByteSize()
	band.n++
	x.n++
}

// remove drops the entry of item, if it has one.
func (x *laneIndex) remove(item *FlowItem) {
	flow := item.laneFlow
	if flow == nil {
		return
	}
	heap.Remove((*laneHeap)(flow), item.laneIdx)
	x.dropped(flow, 1)
}

// dropped accounts for n entries just taken out of flow, and drops the flow and band they leave empty.
func (x *laneIndex) dropped(flow *flowLane, n int) {
	flow.band.n -= n
	x.n -= n
	if len(flow.items) == 0 {
		delete(flow.band.flows, flow.id)
		if flow.band.n == 0 {
			delete(x.bands, flow.band.priority)
		}
	}
}

// has reports whether priority holds an entry. An entry can belong to an item finalized since the last prune, so the
// band may turn out to have nothing to dispatch.
func (x *laneIndex) has(priority int) bool {
	_, ok := x.bands[priority]
	return ok
}

// pruneFlow drops the entries of finalized items from flow.
func (x *laneIndex) pruneFlow(flow *flowLane) {
	kept := flow.items[:0]
	for _, item := range flow.items {
		if item.FinalState() == nil {
			item.laneIdx = len(kept)
			kept = append(kept, item)
			continue
		}
		item.laneFlow = nil
		flow.bytes -= item.OriginalRequest().ByteSize()
	}
	n := len(flow.items) - len(kept)
	clear(flow.items[len(kept):])
	flow.items = kept
	if n == 0 {
		return
	}
	heap.Init((*laneHeap)(flow))
	x.dropped(flow, n)
}

// maybePrune drops the entries of finalized items from every band, at most once per interval.
func (x *laneIndex) maybePrune(now time.Time, interval time.Duration) {
	if x.n == 0 || now.Sub(x.prunedAt) < interval {
		return
	}
	x.prunedAt = now
	for _, band := range x.bands {
		for _, flow := range band.flows {
			x.pruneFlow(flow)
		}
	}
}

// view returns the view of band that a fairness policy picks from while prefill alone gates it: the flows of band
// that hold live prefill-free items, each presented by its first such item. It returns nil when there are none. The
// band's entries are pruned first, so the counts in the view are of live items when it is built.
func (x *laneIndex) view(band flowcontrol.PriorityBandAccessor) flowcontrol.PriorityBandAccessor {
	lane := x.bands[band.Priority()]
	if lane == nil {
		return nil
	}
	for _, flow := range lane.flows {
		x.pruneFlow(flow)
	}
	if !x.has(band.Priority()) {
		return nil
	}
	var queues []flowcontrol.FlowQueueAccessor
	band.IterateQueues(func(queue flowcontrol.FlowQueueAccessor) bool {
		if queue == nil {
			return true
		}
		if flow := lane.flows[queue.FlowKey().ID]; flow != nil {
			queues = append(queues, &laneQueue{
				key:    queue.FlowKey(),
				policy: queue.OrderingPolicy(),
				head:   flow.items[0],
				n:      len(flow.items),
				bytes:  flow.bytes,
			})
		}
		return true
	})
	if len(queues) == 0 {
		return nil
	}
	return newFilteredBand(band, queues)
}

// servableView returns the view of an ungated band that a fairness policy picks from while no endpoint serves
// decode: the band without the flows whose head is a prefill-free item, which only decode can serve. A request that
// needs prefill behind such a head waits for the head, as it would behind any request of its flow. It returns band
// itself when no flow is hidden, and nil when every flow is.
func servableView(band flowcontrol.PriorityBandAccessor) flowcontrol.PriorityBandAccessor {
	var queues []flowcontrol.FlowQueueAccessor
	hidden := false
	band.IterateQueues(func(queue flowcontrol.FlowQueueAccessor) bool {
		if queue == nil {
			return true
		}
		if head := queue.Peek(); head != nil && laneOfItem(head) != laneNone {
			hidden = true
			return true
		}
		queues = append(queues, queue)
		return true
	})
	switch {
	case !hidden:
		return band
	case len(queues) == 0:
		return nil
	}
	return newFilteredBand(band, queues)
}

// laneQueue presents one flow of a prefill-free band view: the flow's own key, so a policy reads and charges the same
// state as for the flow's other requests, and its first prefill-free item, so a request of the flow that waits on
// prefill hides nothing behind it. It is an immutable snapshot taken by the Run goroutine: Len and ByteSize count
// the flow's live prefill-free items when the view was built, and Peek returns the item that was then first.
type laneQueue struct {
	key    flowcontrol.FlowKey
	policy flowcontrol.OrderingPolicy
	head   *FlowItem
	n      int
	bytes  uint64
}

var _ flowcontrol.FlowQueueAccessor = &laneQueue{}

func (q *laneQueue) Peek() flowcontrol.QueueItemAccessor        { return q.head }
func (q *laneQueue) Len() int                                   { return q.n }
func (q *laneQueue) ByteSize() uint64                           { return q.bytes }
func (q *laneQueue) OrderingPolicy() flowcontrol.OrderingPolicy { return q.policy }
func (q *laneQueue) FlowKey() flowcontrol.FlowKey               { return q.key }

// laneHeap adapts a flowLane to container/heap, keeping each item's laneIdx in step with its position.
type laneHeap flowLane

func (h *laneHeap) Len() int { return len(h.items) }
func (h *laneHeap) Less(i, j int) bool {
	if h.policy != nil {
		return h.policy.Less(h.items[i], h.items[j])
	}
	return h.items[i].EnqueueTime().Before(h.items[j].EnqueueTime())
}
func (h *laneHeap) Swap(i, j int) {
	h.items[i], h.items[j] = h.items[j], h.items[i]
	h.items[i].laneIdx = i
	h.items[j].laneIdx = j
}
func (h *laneHeap) Push(x any) {
	item := x.(*FlowItem)
	item.laneIdx = len(h.items)
	h.items = append(h.items, item)
}
func (h *laneHeap) Pop() any {
	last := h.items[len(h.items)-1]
	h.items[len(h.items)-1] = nil
	h.items = h.items[:len(h.items)-1]
	last.laneFlow = nil
	h.bytes -= last.OriginalRequest().ByteSize()
	return last
}

// filteredBand is the view of a priority band that offers a fairness policy only some of the band's flows, the ones
// that can dispatch this cycle, in the band's own order. It is an immutable snapshot taken by the Run goroutine, so
// its accessors are safe for concurrent use. A policy that keeps state about every backlogged flow, rather than only
// the candidates it picks from, reads that state through flowcontrol.UnfilteredBand, which this view supports.
type filteredBand struct {
	flowcontrol.PriorityBandAccessor
	queues []flowcontrol.FlowQueueAccessor
	keys   []flowcontrol.FlowKey
	byID   map[string]flowcontrol.FlowQueueAccessor
}

var _ flowcontrol.FilteredBand = &filteredBand{}

// byIDThreshold is the flow count above which a view indexes its flows by ID for Queue.
const byIDThreshold = 8

func newFilteredBand(band flowcontrol.PriorityBandAccessor, queues []flowcontrol.FlowQueueAccessor) *filteredBand {
	v := &filteredBand{PriorityBandAccessor: band, queues: queues, keys: make([]flowcontrol.FlowKey, len(queues))}
	for i, queue := range queues {
		v.keys[i] = queue.FlowKey()
	}
	if len(queues) > byIDThreshold {
		v.byID = make(map[string]flowcontrol.FlowQueueAccessor, len(queues))
		for _, queue := range queues {
			v.byID[queue.FlowKey().ID] = queue
		}
	}
	return v
}

// Unfiltered implements flowcontrol.FilteredBand.
func (b *filteredBand) Unfiltered() flowcontrol.PriorityBandAccessor { return b.PriorityBandAccessor }

func (b *filteredBand) FlowKeys() []flowcontrol.FlowKey {
	keys := make([]flowcontrol.FlowKey, len(b.keys))
	copy(keys, b.keys)
	return keys
}

func (b *filteredBand) Queue(id string) flowcontrol.FlowQueueAccessor {
	if b.byID != nil {
		return b.byID[id]
	}
	for _, queue := range b.queues {
		if queue.FlowKey().ID == id {
			return queue
		}
	}
	return nil
}

func (b *filteredBand) IterateQueues(callback func(flow flowcontrol.FlowQueueAccessor) bool) {
	for _, queue := range b.queues {
		if !callback(queue) {
			return
		}
	}
}
