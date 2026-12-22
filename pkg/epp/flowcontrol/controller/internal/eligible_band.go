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
	"reflect"
	"sync/atomic"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
)

// eligibleBandAccessor hides held flows and supports concurrent reads during
// Pick. The processor reuses the band after Pick returns. Queue views retained
// by a policy keep their identity and expose only the item that passed the check.
type eligibleBandAccessor struct {
	band    flowcontrol.PriorityBandAccessor
	allowFn func(flowcontrol.QueueItemAccessor) bool
	cb      func(flowcontrol.FlowQueueAccessor) bool
	visitFn func(flowcontrol.FlowQueueAccessor) bool
	inUse   atomic.Bool
}

var _ flowcontrol.PriorityBandAccessor = (*eligibleBandAccessor)(nil)

// pinnedQueueAccessor exposes a queue only while its head matches the item that
// passed eligibility, so a concurrent sweep cannot reveal a held replacement
// inside Pick.
type pinnedQueueAccessor struct {
	queue flowcontrol.FlowQueueAccessor
	item  flowcontrol.QueueItemAccessor
}

var _ flowcontrol.FlowQueueAccessor = (*pinnedQueueAccessor)(nil)

func isPointer(v any) bool {
	return reflect.ValueOf(v).Kind() == reflect.Pointer
}

// sameQueueItem compares stock items directly. A value wrapper can be
// non-comparable, so only a shared pointer handle can establish its identity.
func sameQueueItem(a, b flowcontrol.QueueItemAccessor) bool {
	if a == nil || b == nil {
		return a == b
	}
	af, aok := a.(*FlowItem)
	bf, bok := b.(*FlowItem)
	if aok && bok {
		return af == bf
	}
	if isPointer(a) && isPointer(b) && a == b {
		return true
	}
	ah, bh := a.Handle(), b.Handle()
	return ah != nil && bh != nil && isPointer(ah) && isPointer(bh) && ah == bh
}

func (p *pinnedQueueAccessor) Peek() flowcontrol.QueueItemAccessor {
	if p == nil || p.queue == nil || p.item == nil {
		return nil
	}
	if cur := p.queue.Peek(); sameQueueItem(cur, p.item) {
		return cur
	}
	return nil
}

// Len samples occupancy before validating the pinned head so a concurrent
// sweep mid-read cannot report a held-replacement-only count.
func (p *pinnedQueueAccessor) Len() int {
	if p == nil || p.queue == nil {
		return 0
	}
	n := p.queue.Len()
	if p.Peek() == nil {
		return 0
	}
	return n
}

// ByteSize samples occupancy before validating the pinned head so a concurrent
// sweep mid-read cannot report held-replacement-only bytes.
func (p *pinnedQueueAccessor) ByteSize() uint64 {
	if p == nil || p.queue == nil {
		return 0
	}
	b := p.queue.ByteSize()
	if p.Peek() == nil {
		return 0
	}
	return b
}

func (p *pinnedQueueAccessor) OrderingPolicy() flowcontrol.OrderingPolicy {
	if p == nil || p.queue == nil {
		return nil
	}
	return p.queue.OrderingPolicy()
}

func (p *pinnedQueueAccessor) FlowKey() flowcontrol.FlowKey {
	if p == nil || p.queue == nil {
		return flowcontrol.FlowKey{}
	}
	return p.queue.FlowKey()
}

// Bind both method values once. Passing a fresh callback through the band
// interface would allocate on every pick.
func (e *eligibleBandAccessor) init(allowFn func(flowcontrol.QueueItemAccessor) bool) {
	e.allowFn = allowFn
	e.visitFn = e.visit
}

func (e *eligibleBandAccessor) bind(band flowcontrol.PriorityBandAccessor) {
	e.band = band
}

func (e *eligibleBandAccessor) Priority() int {
	if e.band == nil {
		return 0
	}
	return e.band.Priority()
}

func (e *eligibleBandAccessor) PolicyState() any {
	if e.band == nil {
		return nil
	}
	return e.band.PolicyState()
}

func (e *eligibleBandAccessor) IterateQueues(callback func(flowcontrol.FlowQueueAccessor) bool) {
	if e.band == nil || callback == nil {
		return
	}
	if e.inUse.CompareAndSwap(false, true) {
		e.cb = callback
		defer e.releaseCallback()
		e.band.IterateQueues(e.visitFn)
		return
	}
	// Parallel and nested scans need their own callback.
	e.band.IterateQueues(func(q flowcontrol.FlowQueueAccessor) bool {
		q = e.eligibleQueue(q)
		return q == nil || callback(q)
	})
}

func (e *eligibleBandAccessor) releaseCallback() {
	e.cb = nil
	e.inUse.Store(false)
}

func (e *eligibleBandAccessor) visit(q flowcontrol.FlowQueueAccessor) bool {
	q = e.eligibleQueue(q)
	return q == nil || e.cb(q)
}

func (e *eligibleBandAccessor) Queue(id string) flowcontrol.FlowQueueAccessor {
	if e.band == nil {
		return nil
	}
	return e.eligibleQueue(e.band.Queue(id))
}

func (e *eligibleBandAccessor) eligibleQueue(q flowcontrol.FlowQueueAccessor) flowcontrol.FlowQueueAccessor {
	item, ok := e.eligibleItem(q)
	if !ok {
		return nil
	}
	// Cache by pointer identity. Value wrappers can contain non-comparable fields.
	if fi, ok := item.(*FlowItem); ok && fi != nil && isPointer(q) {
		fi.checkMu.Lock()
		defer fi.checkMu.Unlock()
		if fi.pinnedView.queue == nil {
			fi.pinnedView = pinnedQueueAccessor{queue: q, item: fi}
		}
		if fi.pinnedView.queue == q {
			return &fi.pinnedView
		}
	}
	return &pinnedQueueAccessor{queue: q, item: item}
}

// FlowKeys returns an independent slice because the wrapped band may share
// its backing array. Built-in policies use IterateQueues on the hot path.
func (e *eligibleBandAccessor) FlowKeys() []flowcontrol.FlowKey {
	if e.band == nil {
		return []flowcontrol.FlowKey{}
	}
	raw := e.band.FlowKeys()
	out := make([]flowcontrol.FlowKey, 0, len(raw))
	for _, key := range raw {
		if _, ok := e.eligibleItem(e.band.Queue(key.ID)); ok {
			out = append(out, key)
		}
	}
	return out
}

func (e *eligibleBandAccessor) eligibleItem(q flowcontrol.FlowQueueAccessor) (flowcontrol.QueueItemAccessor, bool) {
	if q == nil || q.Len() == 0 {
		return nil, false
	}
	item := q.Peek()
	if item == nil || (e.allowFn != nil && !e.allowFn(item)) {
		return nil, false
	}
	return item, true
}
