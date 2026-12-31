/*
Copyright 2025 The Kubernetes Authors.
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

// Package roundrobin implements a fairness policy that selects queues from a priority band using a
// round-robin strategy, cycling through active flows one by one to guarantee that no single flow
// can starve others.
//
// For detailed documentation, see README.md.
package roundrobin

import (
	"context"
	"encoding/json"
	"fmt"
	"sync"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

// RoundRobinFairnessPolicyType is the registration type for the round-robin fairness policy.
const RoundRobinFairnessPolicyType = "round-robin-fairness-policy"

// RoundRobinFairnessPolicyFactory is the factory function for the round-robin fairness policy.
func RoundRobinFairnessPolicyFactory(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	return newRoundRobin(name), nil
}

// roundRobin implements the FairnessPolicy interface, selecting queues from a priority band
// in a round-robin fashion.
type roundRobin struct {
	name string
}

func newRoundRobin(name string) *roundRobin {
	if name == "" {
		name = RoundRobinFairnessPolicyType
	}
	return &roundRobin{name}
}

// TypedName returns the type and name tuple of this plugin instance.
func (p *roundRobin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{
		Type: RoundRobinFairnessPolicyType,
		Name: p.name,
	}
}

// roundRobinCursor holds the mutable cursor for a specific priority band.
// It is initialized via NewState and stored on the PriorityBandAccessor.
type roundRobinCursor struct {
	mu           sync.Mutex
	hasLast      bool
	lastSelected flowcontrol.FlowKey

	// scan accumulates the candidates of the Pick in progress, and visit is the callback Pick hands to
	// IterateQueues. A callback passed through the PriorityBandAccessor interface escapes to the heap together with
	// everything it captures, so the callback is bound to the cursor once and its state lives here: Pick runs on
	// every dispatch cycle and must not allocate. Both are guarded by mu.
	scan  roundRobinScan
	visit func(q flowcontrol.FlowQueueAccessor) bool
}

// roundRobinScan holds the candidates found in one pass over a band's active queues: the non-empty queue with the
// smallest FlowKey, and the non-empty queue with the smallest FlowKey greater than the cursor's lastSelected.
type roundRobinScan struct {
	minQueue, nextQueue flowcontrol.FlowQueueAccessor
	minKey, nextKey     flowcontrol.FlowKey
}

// NewState initializes the policy state for a specific priority band.
func (p *roundRobin) NewState(_ context.Context) any {
	c := &roundRobinCursor{}
	c.visit = c.scanQueue
	return c
}

// scanQueue folds q into the scan of the Pick in progress. The caller must hold c.mu.
func (c *roundRobinCursor) scanQueue(q flowcontrol.FlowQueueAccessor) bool {
	// Peek is also nil when the queue holds only items its OrderingPolicy panicked on.
	if q == nil || q.Len() == 0 || q.Peek() == nil {
		return true
	}
	s := &c.scan
	key := q.FlowKey()
	if s.minQueue == nil || key.Compare(s.minKey) < 0 {
		s.minQueue, s.minKey = q, key
	}
	if c.hasLast && key.Compare(c.lastSelected) > 0 &&
		(s.nextQueue == nil || key.Compare(s.nextKey) < 0) {
		s.nextQueue, s.nextKey = q, key
	}
	return true
}

// Pick selects the next flow queue in a round-robin fashion from the given priority band.
// It retrieves the band-specific state, locks it, and advances the cursor.
func (p *roundRobin) Pick(
	_ context.Context,
	flowGroup flowcontrol.PriorityBandAccessor,
) (flowcontrol.FlowQueueAccessor, error) {
	if flowGroup == nil {
		return nil, nil //nolint:nilnil
	}

	v := flowGroup.PolicyState()
	c, ok := v.(*roundRobinCursor)
	if !ok || c == nil {
		return nil, fmt.Errorf("invalid state type for RoundRobin policy: expected *roundRobinCursor, got %T", v)
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	flowGroup.IterateQueues(c.visit)
	scan := c.scan
	c.scan = roundRobinScan{} // The cursor outlives the pass and must not keep the queues it saw reachable.

	nextQueue, nextKey := scan.nextQueue, scan.nextKey
	if nextQueue == nil {
		nextQueue, nextKey = scan.minQueue, scan.minKey
	}
	if nextQueue == nil {
		// Keep lastSelected across empty ticks so bursts resume where the band left off.
		return nil, nil //nolint:nilnil
	}
	c.hasLast = true
	c.lastSelected = nextKey
	return nextQueue, nil
}
