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
	"sync/atomic"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
)

// eligibleBandAccessor hides held flows from the fairness policy. All methods
// are safe for concurrent use during Pick. Like the buffers passed to
// UsageLimitPolicy.ComputeLimit and BandSelectionPolicy.Rank, this view is
// reused and must not be retained after Pick returns.
type eligibleBandAccessor struct {
	band    flowcontrol.PriorityBandAccessor
	allowFn func(flowcontrol.QueueItemAccessor) bool
	cb      func(flowcontrol.FlowQueueAccessor) bool
	visitFn func(flowcontrol.FlowQueueAccessor) bool
	inUse   atomic.Bool
}

var _ flowcontrol.PriorityBandAccessor = (*eligibleBandAccessor)(nil)

// Bind both method values once. Passing a fresh callback through the band
// interface would allocate on every pick.
func (e *eligibleBandAccessor) init(allowFn func(flowcontrol.QueueItemAccessor) bool) {
	e.allowFn = allowFn
	e.visitFn = e.visit
}

func (e *eligibleBandAccessor) bind(band flowcontrol.PriorityBandAccessor) {
	e.band = band
}

func (e *eligibleBandAccessor) reset() {
	e.band = nil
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
	// Parallel and nested scans need their own callback while visitFn is in use.
	e.band.IterateQueues(func(q flowcontrol.FlowQueueAccessor) bool {
		if !e.queueEligible(q) {
			return true
		}
		return callback(q)
	})
}

func (e *eligibleBandAccessor) releaseCallback() {
	e.cb = nil
	e.inUse.Store(false)
}

func (e *eligibleBandAccessor) visit(q flowcontrol.FlowQueueAccessor) bool {
	if !e.queueEligible(q) {
		return true
	}
	return e.cb(q)
}

func (e *eligibleBandAccessor) Queue(id string) flowcontrol.FlowQueueAccessor {
	if e.band == nil {
		return nil
	}
	q := e.band.Queue(id)
	if !e.queueEligible(q) {
		return nil
	}
	return q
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
		if e.Queue(key.ID) != nil {
			out = append(out, key)
		}
	}
	return out
}

func (e *eligibleBandAccessor) queueEligible(q flowcontrol.FlowQueueAccessor) bool {
	if q == nil || q.Len() == 0 {
		return false
	}
	item := q.Peek()
	return item != nil && (e.allowFn == nil || e.allowFn(item))
}
