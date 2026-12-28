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
	"fmt"
	"math"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

// --- Test policy implementations ---

type testOrdering struct{}

func (t *testOrdering) TypedName() plugin.TypedName {
	return plugin.TypedName{Type: "test-ordering", Name: "test"}
}

func (t *testOrdering) Less(a, b *flowcontrol.EvictionItem) bool {
	if a.Priority != b.Priority {
		return a.Priority < b.Priority
	}
	return a.DispatchTime.After(b.DispatchTime)
}

type testFilter struct {
	threshold int
}

func (t *testFilter) TypedName() plugin.TypedName {
	return plugin.TypedName{Type: "test-filter", Name: "test"}
}

func (t *testFilter) Accept(item *flowcontrol.EvictionItem) bool {
	return item.Priority < t.threshold
}

type acceptAllFilter struct{}

func (a *acceptAllFilter) TypedName() plugin.TypedName {
	return plugin.TypedName{Type: "accept-all", Name: "test"}
}

func (a *acceptAllFilter) Accept(_ *flowcontrol.EvictionItem) bool { return true }

// --- Helpers ---

func newItem(id string, priority int, dispatchOffset time.Duration) *flowcontrol.EvictionItem {
	return &flowcontrol.EvictionItem{
		RequestID:    id,
		Priority:     priority,
		DispatchTime: time.Now().Add(dispatchOffset),
	}
}

// drain pops every evictable item in eviction order.
func drain(q *EvictionQueue) []*flowcontrol.EvictionItem {
	var items []*flowcontrol.EvictionItem
	for {
		item := q.PopIfBelow(math.MaxInt)
		if item == nil {
			return items
		}
		items = append(items, item)
	}
}

// --- Tests ---

func TestEvictionQueue_TrackAndUntrack(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name                  string
		filter                flowcontrol.EvictionFilterPolicy
		trackItems            []*flowcontrol.EvictionItem
		untrackIDs            []string
		wantInFlight          int      // expected after track+untrack, before pop
		wantEvictable         int      // expected after track+untrack, before pop
		wantPopIDs            []string // if set, the queue is drained and order is verified
		wantInFlightAfterPop  int      // expected after draining (-1 to skip check)
		wantEvictableAfterPop int      // expected after draining (-1 to skip check)
	}{
		{
			name:                  "track evictable and untrack",
			filter:                &acceptAllFilter{},
			trackItems:            []*flowcontrol.EvictionItem{newItem("req-1", -1, 0)},
			untrackIDs:            []string{"req-1"},
			wantInFlight:          0,
			wantEvictable:         0,
			wantInFlightAfterPop:  -1,
			wantEvictableAfterPop: -1,
		},
		{
			name:                  "track non-evictable goes to inflight only",
			filter:                &testFilter{threshold: 0},
			trackItems:            []*flowcontrol.EvictionItem{newItem("normal", 5, 0)},
			wantInFlight:          1,
			wantEvictable:         0,
			wantInFlightAfterPop:  -1,
			wantEvictableAfterPop: -1,
		},
		{
			name:   "mixed evictable and non-evictable",
			filter: &testFilter{threshold: 0},
			trackItems: []*flowcontrol.EvictionItem{
				newItem("sheddable", -1, 0),
				newItem("normal", 5, 0),
			},
			wantInFlight:          2,
			wantEvictable:         1,
			wantPopIDs:            []string{"sheddable"},
			wantInFlightAfterPop:  1, // "normal" remains in allInFlight
			wantEvictableAfterPop: 0,
		},
		{
			name:                  "untrack non-evictable cleans inflight",
			filter:                &testFilter{threshold: 0},
			trackItems:            []*flowcontrol.EvictionItem{newItem("normal", 5, 0)},
			untrackIDs:            []string{"normal"},
			wantInFlight:          0,
			wantEvictable:         0,
			wantInFlightAfterPop:  -1,
			wantEvictableAfterPop: -1,
		},
		{
			name:                  "untrack non-existent is no-op",
			filter:                &acceptAllFilter{},
			trackItems:            []*flowcontrol.EvictionItem{newItem("req-1", -1, 0)},
			untrackIDs:            []string{"does-not-exist"},
			wantInFlight:          1,
			wantEvictable:         1,
			wantInFlightAfterPop:  -1,
			wantEvictableAfterPop: -1,
		},
		{
			name:   "untrack evictable removes from heap",
			filter: &acceptAllFilter{},
			trackItems: []*flowcontrol.EvictionItem{
				newItem("req-1", -1, 0),
				newItem("req-2", -2, 0),
				newItem("req-3", -3, 0),
			},
			untrackIDs:            []string{"req-3"},
			wantInFlight:          2,
			wantEvictable:         2,
			wantPopIDs:            []string{"req-2", "req-1"},
			wantInFlightAfterPop:  0,
			wantEvictableAfterPop: 0,
		},
		{
			name:   "duplicate track replaces not doubles",
			filter: &acceptAllFilter{},
			trackItems: []*flowcontrol.EvictionItem{
				newItem("req-1", -1, 0),
				newItem("req-1", -1, 0), // duplicate
			},
			wantInFlight:          1,
			wantEvictable:         1,
			wantPopIDs:            []string{"req-1"},
			wantInFlightAfterPop:  0,
			wantEvictableAfterPop: 0,
		},
		{
			name:   "re-track with different priority updates heap",
			filter: &acceptAllFilter{},
			trackItems: []*flowcontrol.EvictionItem{
				newItem("req-a", 5, 0),
				newItem("req-a", -10, 0), // re-track with lower priority
				newItem("req-b", -5, 0),
			},
			wantInFlight:          2,
			wantEvictable:         2,
			wantPopIDs:            []string{"req-a", "req-b"}, // req-a (-10) before req-b (-5)
			wantInFlightAfterPop:  0,
			wantEvictableAfterPop: 0,
		},
		{
			name:   "pop order across many priorities",
			filter: &acceptAllFilter{},
			trackItems: []*flowcontrol.EvictionItem{
				newItem("p5", 5, 0),
				newItem("p1", 1, 0),
				newItem("p3", 3, 0),
				newItem("p-1", -1, 0),
				newItem("p0", 0, 0),
			},
			wantInFlight:          5,
			wantEvictable:         5,
			wantPopIDs:            []string{"p-1", "p0", "p1", "p3", "p5"},
			wantInFlightAfterPop:  0,
			wantEvictableAfterPop: 0,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			q := NewEvictionQueue(&testOrdering{}, tt.filter)

			for _, item := range tt.trackItems {
				q.Track(item)
			}
			for _, id := range tt.untrackIDs {
				q.Untrack(id)
			}

			// Verify counts before popping.
			assert.Equal(t, tt.wantInFlight, q.InFlightLen(), "InFlightLen")
			assert.Equal(t, tt.wantEvictable, q.EvictableLen(), "EvictableLen")

			// Verify pop order and post-pop state if specified.
			if tt.wantPopIDs != nil {
				evicted := drain(q)
				require.Len(t, evicted, len(tt.wantPopIDs))
				for i, wantID := range tt.wantPopIDs {
					assert.Equal(t, wantID, evicted[i].RequestID, "evicted[%d]", i)
				}
				if tt.wantInFlightAfterPop >= 0 {
					assert.Equal(t, tt.wantInFlightAfterPop, q.InFlightLen(), "InFlightLen after draining")
				}
				if tt.wantEvictableAfterPop >= 0 {
					assert.Equal(t, tt.wantEvictableAfterPop, q.EvictableLen(), "EvictableLen after draining")
				}
			}
		})
	}
}

func TestEvictionQueue_TiebreakByDispatchTime(t *testing.T) {
	t.Parallel()
	q := NewEvictionQueue(&testOrdering{}, &acceptAllFilter{})

	q.Track(newItem("newer", 0, 100*time.Millisecond))
	q.Track(newItem("oldest", 0, -100*time.Millisecond))
	q.Track(newItem("middle", 0, 0))

	evicted := drain(q)
	require.Len(t, evicted, 3)

	assert.Equal(t, "newer", evicted[0].RequestID)
	assert.Equal(t, "middle", evicted[1].RequestID)
	assert.Equal(t, "oldest", evicted[2].RequestID)
}

func TestEvictionQueue_Peek(t *testing.T) {
	t.Parallel()
	q := NewEvictionQueue(&testOrdering{}, &acceptAllFilter{})

	assert.Nil(t, q.Peek(), "Peek on empty queue should return nil")

	q.Track(newItem("high", 5, 0))
	q.Track(newItem("low", -1, 0))
	q.Track(newItem("mid", 2, 0))

	peeked := q.Peek()
	require.NotNil(t, peeked)
	assert.Equal(t, "low", peeked.RequestID, "Peek should return the most-evictable item")
	assert.Equal(t, 3, q.EvictableLen(), "Peek should not change evictable count")

	// Mutating the copy should not corrupt the heap.
	peeked.Priority = 999
	peeked2 := q.Peek()
	assert.Equal(t, -1, peeked2.Priority, "Mutating Peek result should not affect the heap")
}

func TestEvictionQueue_PopIfBelow(t *testing.T) {
	t.Parallel()
	q := NewEvictionQueue(&testOrdering{}, &acceptAllFilter{})

	assert.Nil(t, q.PopIfBelow(0), "PopIfBelow on empty queue should return nil")

	q.Track(newItem("req-low", -5, 0))
	q.Track(newItem("req-mid", -1, 0))
	q.Track(newItem("req-high", 0, 0))

	// Bound at or below the top item's priority (-5) must return nil without mutating state.
	assert.Nil(t, q.PopIfBelow(-5), "PopIfBelow should return nil when top item priority == priorityBound")
	assert.Nil(t, q.PopIfBelow(-10), "PopIfBelow should return nil when top item priority > priorityBound")
	assert.Equal(t, 3, q.InFlightLen(), "InFlightLen must be unchanged when PopIfBelow returns nil")
	assert.Equal(t, 3, q.EvictableLen(), "EvictableLen must be unchanged when PopIfBelow returns nil")

	// Bound strictly above -5 pops req-low.
	popped := q.PopIfBelow(-1)
	require.NotNil(t, popped)
	assert.Equal(t, "req-low", popped.RequestID)
	assert.Equal(t, 2, q.InFlightLen())
	assert.Equal(t, 2, q.EvictableLen())

	// Next top item is req-mid (priority -1); bound -1 must return nil and leave req-mid tracked.
	assert.Nil(t, q.PopIfBelow(-1))
	assert.Equal(t, 2, q.InFlightLen())
	assert.Equal(t, 2, q.EvictableLen())

	// Untracking req-mid must remove it from both allInFlight and the heap.
	q.Untrack("req-mid")
	assert.Equal(t, 1, q.InFlightLen())
	assert.Equal(t, 1, q.EvictableLen())
}

func TestEvictionQueue_Concurrency(t *testing.T) {
	t.Parallel()
	q := NewEvictionQueue(&testOrdering{}, &acceptAllFilter{})

	const goroutines = 10
	const opsPerGoroutine = 100

	var wg sync.WaitGroup
	wg.Add(goroutines)

	for g := range goroutines {
		go func(id int) {
			defer wg.Done()
			for i := range opsPerGoroutine {
				reqID := fmt.Sprintf("req-%d-%d", id, i)
				item := newItem(reqID, id, time.Duration(i)*time.Millisecond)

				switch i % 4 {
				case 0:
					q.Track(item)
				case 1:
					q.Track(item)
					q.Untrack(reqID)
				case 2:
					// Priorities span 0..goroutines-1, so a mid-range bound exercises both the
					// pop and the at-bound return under contention.
					q.PopIfBelow(goroutines / 2)
				case 3:
					q.EvictableLen()
					q.InFlightLen()
					q.Peek()
				}
			}
		}(g)
	}

	wg.Wait()

	// Verify invariants after concurrent operations.
	inFlight := q.InFlightLen()
	evictable := q.EvictableLen()
	assert.GreaterOrEqual(t, inFlight, 0)
	assert.GreaterOrEqual(t, evictable, 0)
	assert.GreaterOrEqual(t, inFlight, evictable,
		"In-flight count should always be >= evictable count")

	// Drain remaining items and verify they come out in order.
	remaining := drain(q)
	for i := 1; i < len(remaining); i++ {
		assert.LessOrEqual(t, remaining[i-1].Priority, remaining[i].Priority,
			"Remaining items should pop in priority order")
	}
	assert.Equal(t, 0, q.EvictableLen(), "Queue should be empty after draining")
}

type panicOnIDOrdering struct {
	testOrdering
	panicID       string
	panicWhenWith string // optional partner ID; empty matches any comparison with panicID
}

func (p *panicOnIDOrdering) Less(a, b *flowcontrol.EvictionItem) bool {
	match := (a.RequestID == p.panicID && (p.panicWhenWith == "" || b.RequestID == p.panicWhenWith)) ||
		(b.RequestID == p.panicID && (p.panicWhenWith == "" || a.RequestID == p.panicWhenWith))
	if match {
		panic("ordering boom")
	}
	return p.testOrdering.Less(a, b)
}

type panicAfterNOrdering struct {
	testOrdering
	limit int
	calls int
}

func (p *panicAfterNOrdering) Less(a, b *flowcontrol.EvictionItem) bool {
	p.calls++
	if p.calls >= p.limit {
		panic("ordering stuck")
	}
	return p.testOrdering.Less(a, b)
}

type panicOnIDFilter struct {
	panicID string
}

func (p *panicOnIDFilter) TypedName() plugin.TypedName {
	return plugin.TypedName{Type: "panic-filter", Name: "test"}
}

func (p *panicOnIDFilter) Accept(item *flowcontrol.EvictionItem) bool {
	if item.RequestID == p.panicID {
		panic("filter boom")
	}
	return true
}

func assertHeapConsistent(t *testing.T, q *EvictionQueue) {
	t.Helper()
	require.Len(t, q.handles, len(q.h.entries))
	for i, e := range q.h.entries {
		assert.Equal(t, i, e.index, "entry %s index", e.item.RequestID)
		assert.Same(t, e, q.handles[e.item.RequestID], "entry %s handle", e.item.RequestID)
		assert.Contains(t, q.allInFlight, e.item.RequestID)
		if i > 0 {
			parent := (i - 1) / 2
			assert.False(t, q.h.Less(i, parent), "heap invariant violated at %d < %d", i, parent)
		}
	}
}

func TestEvictionQueue_TrackRollbackOnPolicyPanic(t *testing.T) {
	t.Parallel()

	// Seed 14 items so index 2 holds p10, index 5 holds p12, and index 6 holds p50.
	// Inserting priority 2 at index 14 swaps past 50 and 10 before comparing with 1;
	// rollback must sift 50 back down past 10 to restore the heap property.
	threeLevelSeed := []*flowcontrol.EvictionItem{
		newItem("p1", 1, 0),
		newItem("p5", 5, 0),
		newItem("p10", 10, 0),
		newItem("p20", 20, 0),
		newItem("p30", 30, 0),
		newItem("p12", 12, 0),
		newItem("p50", 50, 0),
		newItem("p70", 70, 0),
		newItem("p71", 71, 0),
		newItem("p72", 72, 0),
		newItem("p73", 73, 0),
		newItem("p74", 74, 0),
		newItem("p75", 75, 0),
		newItem("p60", 60, 0),
	}

	tests := []struct {
		name     string
		ordering flowcontrol.EvictionOrderingPolicy
		filter   flowcontrol.EvictionFilterPolicy
		seed     []*flowcontrol.EvictionItem
		poison   *flowcontrol.EvictionItem
		wantIDs  []string
	}{
		{
			name:     "ordering_panics_at_leaf",
			ordering: &panicOnIDOrdering{panicID: "poison"},
			filter:   &acceptAllFilter{},
			seed:     []*flowcontrol.EvictionItem{newItem("a", -2, 0), newItem("b", -1, 0)},
			poison:   newItem("poison", -3, 0),
			wantIDs:  []string{"a", "b"},
		},
		{
			name:     "ordering_panics_after_swaps",
			ordering: &panicOnIDOrdering{panicID: "poison", panicWhenWith: "p1"},
			filter:   &acceptAllFilter{},
			seed:     threeLevelSeed,
			poison:   newItem("poison", 2, 0),
			wantIDs:  []string{"p1", "p5", "p10", "p12", "p20", "p30", "p50", "p60", "p70", "p71", "p72", "p73", "p74", "p75"},
		},
		{
			name:     "filter_panics_on_new_item",
			ordering: &testOrdering{},
			filter:   &panicOnIDFilter{panicID: "poison"},
			seed:     []*flowcontrol.EvictionItem{newItem("a", -2, 0)},
			poison:   newItem("poison", -1, 0),
			wantIDs:  []string{"a"},
		},
		{
			name:     "retrack_panics_in_filter",
			ordering: &testOrdering{},
			filter:   &panicOnIDFilter{panicID: "poison"},
			seed:     []*flowcontrol.EvictionItem{newItem("a", -2, 0), newItem("poison", -5, 0)},
			poison:   newItem("poison", -1, 0),
			wantIDs:  []string{"a"},
		},
		{
			name:     "retrack_panics_in_ordering",
			ordering: &panicOnIDOrdering{panicID: "a"},
			filter:   &acceptAllFilter{},
			seed:     []*flowcontrol.EvictionItem{newItem("a", -2, 0), newItem("b", -1, 0)},
			poison:   newItem("a", -3, 0),
			wantIDs:  []string{"b"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			// Seed with non-panicking policies so re-track cases start populated.
			q := NewEvictionQueue(&testOrdering{}, &acceptAllFilter{})
			for _, item := range tt.seed {
				q.Track(item)
			}
			q.h.less = tt.ordering.Less
			q.filter = tt.filter

			require.Panics(t, func() { q.Track(tt.poison) })

			// Even without calling Untrack, the panicked item is absent and the heap is intact.
			assert.NotContains(t, q.handles, tt.poison.RequestID)
			assert.NotContains(t, q.allInFlight, tt.poison.RequestID)
			assert.Equal(t, len(tt.wantIDs), q.InFlightLen())
			assert.Equal(t, len(tt.wantIDs), q.EvictableLen())
			assertHeapConsistent(t, q)

			// Calling Untrack on the panicked ID stays a harmless no-op.
			q.Untrack(tt.poison.RequestID)

			// Later requests do not get compared against the rolled-back item.
			for i := range 18 {
				q.Track(newItem(fmt.Sprintf("later-%d", i), 100+i, 0))
			}
			assert.Equal(t, len(tt.wantIDs)+18, q.InFlightLen())
			assert.Equal(t, len(tt.wantIDs)+18, q.EvictableLen())

			got := drain(q)
			require.Len(t, got, len(tt.wantIDs)+18)
			for i, wantID := range tt.wantIDs {
				assert.Equal(t, wantID, got[i].RequestID)
			}
			for i := range 18 {
				assert.Equal(t, fmt.Sprintf("later-%d", i), got[len(tt.wantIDs)+i].RequestID)
			}
		})
	}
}

func TestEvictionQueue_TrackPopsEntryBeforeHeapFixPanics(t *testing.T) {
	t.Parallel()
	q := NewEvictionQueue(&testOrdering{}, &acceptAllFilter{})
	for _, p := range []int{1, 5, 10, 20, 30, 40} {
		q.Track(newItem(fmt.Sprintf("p%d", p), p, 0))
	}
	// First comparison succeeds (poison(2) swaps past p10); the second panics
	// during push and every subsequent comparison panics during heap.Fix.
	ordering := &panicAfterNOrdering{limit: 2}
	q.h.less = ordering.Less

	require.Panics(t, func() { q.Track(newItem("poison", 2, 0)) })
	assert.Equal(t, 3, ordering.calls, "expected one swap, one push panic, and one heap.Fix panic")

	assert.Equal(t, 6, q.InFlightLen())
	assert.Equal(t, 6, q.EvictableLen())
	assert.NotContains(t, q.handles, "poison")
	assert.NotContains(t, q.allInFlight, "poison")
	for _, e := range q.h.entries {
		assert.NotEqual(t, "poison", e.item.RequestID)
	}
}

func TestEvictionQueue_RemovesEntryBeforeHeapFixPanics(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name    string
		retrack bool
	}{
		{name: "untrack"},
		{name: "retrack", retrack: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			// a and b sit below first, so inserting them never compares a with b.
			// Removing first moves b to the root and heap.Fix compares a with b.
			q := NewEvictionQueue(&panicOnIDOrdering{panicID: "a", panicWhenWith: "b"}, &acceptAllFilter{})
			q.Track(newItem("first", 1, 0))
			q.Track(newItem("a", 2, 0))
			q.Track(newItem("b", 3, 0))

			require.Panics(t, func() {
				if tt.retrack {
					q.Track(newItem("first", 10, 0))
				} else {
					q.Untrack("first")
				}
			})

			assert.Equal(t, 2, q.InFlightLen())
			assert.Equal(t, 2, q.EvictableLen())
			assert.NotContains(t, q.handles, "first")
			assert.NotContains(t, q.allInFlight, "first")
			for i, e := range q.h.entries {
				assert.NotEqual(t, "first", e.item.RequestID)
				assert.Equal(t, i, e.index)
				assert.Same(t, e, q.handles[e.item.RequestID])
			}

			// Untracking the remaining entries still succeeds cleanly.
			q.Untrack("b")
			q.Untrack("a")
			assert.Equal(t, 0, q.InFlightLen())
			assert.Equal(t, 0, q.EvictableLen())
		})
	}
}
