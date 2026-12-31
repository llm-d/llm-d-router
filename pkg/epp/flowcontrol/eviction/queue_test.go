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
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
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

type panicFilter struct{ acceptAllFilter }

func (*panicFilter) Accept(*flowcontrol.EvictionItem) bool { panic("no priority") }

// panicOrdering panics on the requests in bad and records the ones it was comparing.
type panicOrdering struct {
	testOrdering
	bad      map[string]bool
	panicked []string
}

func (p *panicOrdering) Less(a, b *flowcontrol.EvictionItem) bool {
	if p.bad[a.RequestID] || p.bad[b.RequestID] {
		p.panicked = append(p.panicked, a.RequestID, b.RequestID)
		panic("no priority")
	}
	return p.testOrdering.Less(a, b)
}

// TestEvictionQueue_OrderingPanic lets the ordering policy start to panic on every subset of the evictable requests,
// then reorders the heap with each operation. Exactly the requests of the comparisons it panicked in stay in flight
// without being evictable. The others are evicted in order.
func TestEvictionQueue_OrderingPanic(t *testing.T) {
	t.Parallel()
	ids := []string{"1", "2", "3", "4", "5", "6", "7"}
	for _, op := range []string{"track", "untrack", "pop"} {
		t.Run(op, func(t *testing.T) {
			t.Parallel()
			for subset := range 1 << len(ids) {
				ordering := &panicOrdering{bad: map[string]bool{}}
				q := NewEvictionQueue(ordering, &acceptAllFilter{})
				for i, id := range ids {
					q.Track(newItem(id, i, 0))
				}
				for i, id := range ids {
					ordering.bad[id] = subset>>i&1 == 1
				}

				want := ids[1:]
				switch op {
				case "track":
					q.Track(newItem("0", -1, 0))
					want = append([]string{"0"}, ids...)
				case "untrack":
					q.Untrack("1")
				case "pop":
					require.Equal(t, "1", q.PopIfBelow(1).RequestID)
				}

				var evicted []string
				for item := q.Peek(); item != nil; item = q.Peek() {
					require.Equal(t, item, q.PopIfBelow(math.MaxInt))
					evicted = append(evicted, item.RequestID)
				}
				require.Nil(t, q.PopIfBelow(math.MaxInt))
				require.Zero(t, q.EvictableLen(), "subset %b", subset)
				require.IsIncreasing(t, evicted, "subset %b", subset)
				require.ElementsMatch(t, want, append(evicted, ordering.panicked...), "subset %b", subset)
				require.Equal(t, len(ordering.panicked), q.InFlightLen(), "subset %b", subset)
			}
		})
	}
}

// TestEvictionQueue_UntrackAfterOrderingPanic completes the requests the policy panicked on. The heap holds them no
// longer, so the evictable ones stay.
func TestEvictionQueue_UntrackAfterOrderingPanic(t *testing.T) {
	t.Parallel()
	ordering := &panicOrdering{bad: map[string]bool{}}
	q := NewEvictionQueue(ordering, &acceptAllFilter{})
	for i, id := range []string{"1", "2", "3"} {
		q.Track(newItem(id, i, 0))
	}
	ordering.bad["1"] = true
	q.Track(newItem("0", -1, 0))
	assert.Equal(t, 2, q.EvictableLen())
	assert.Equal(t, 4, q.InFlightLen())

	q.Untrack("0")
	q.Untrack("1")
	assert.Equal(t, 2, q.EvictableLen())
	assert.Equal(t, 2, q.InFlightLen())
	assert.Equal(t, "2", q.PopIfBelow(math.MaxInt).RequestID)
	assert.Equal(t, "3", q.PopIfBelow(math.MaxInt).RequestID)
}

type pairPanicOrdering struct {
	testOrdering
	a, b string
}

func (p *pairPanicOrdering) Less(x, y *flowcontrol.EvictionItem) bool {
	if (x.RequestID == p.a && y.RequestID == p.b) || (x.RequestID == p.b && y.RequestID == p.a) {
		panic("pair panic")
	}
	return p.testOrdering.Less(x, y)
}

func TestEvictionQueue_PairOnlyPanicRestoresOrder(t *testing.T) {
	t.Parallel()
	// c1 and c2 sit below r, so inserts never compare them. Removing r moves x(9)
	// to the root and compares c1 with c2; settle must drop (c1, c2) and place y(7)
	// ahead of x(9) so PopIfBelow(9) does not stay blocked behind x(9).
	q := NewEvictionQueue(&pairPanicOrdering{a: "c1", b: "c2"}, &acceptAllFilter{})
	q.Track(newItem("r", 1, 0))
	q.Track(newItem("c1", 5, 0))
	q.Track(newItem("c2", 6, 0))
	q.Track(newItem("y", 7, 0))
	q.Track(newItem("x", 9, 0))

	q.Untrack("r")

	assert.Equal(t, 2, q.EvictableLen())
	assert.Equal(t, 4, q.InFlightLen())
	require.NotNil(t, q.Peek())
	assert.Equal(t, "y", q.Peek().RequestID)
	require.Equal(t, "y", q.PopIfBelow(9).RequestID)
	require.Equal(t, "x", q.PopIfBelow(math.MaxInt).RequestID)
	assert.Zero(t, q.EvictableLen())
	assert.Equal(t, 2, q.InFlightLen())

	q.Untrack("c1")
	q.Untrack("c2")
	assert.Zero(t, q.InFlightLen())
}

// TestEvictionQueue_PanicsAreCounted covers a panic in each policy, and a request the filter policy panics on: it is in
// flight and not evictable.
func TestEvictionQueue_PanicsAreCounted(t *testing.T) {
	metrics.Register()
	metrics.Reset()
	t.Cleanup(metrics.Reset)

	q := NewEvictionQueue(&testOrdering{}, &panicFilter{})
	q.Track(newItem("req-1", -1, 0))
	assert.Equal(t, 1, q.InFlightLen())
	assert.Zero(t, q.EvictableLen())

	q = NewEvictionQueue(&panicOrdering{bad: map[string]bool{"req-1": true}}, &acceptAllFilter{})
	q.Track(newItem("req-1", -1, 0))
	q.Track(newItem("req-2", -1, 0))

	require.NoError(t, testutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(`
# HELP llm_d_epp_plugin_panics_total [ALPHA] Total number of plugin panics recovered, by extension point, plugin type and plugin name.
# TYPE llm_d_epp_plugin_panics_total counter
llm_d_epp_plugin_panics_total{extension_point="EvictionFilterPolicy",plugin_name="test",plugin_type="accept-all"} 1
llm_d_epp_plugin_panics_total{extension_point="EvictionOrderingPolicy",plugin_name="test",plugin_type="test-ordering"} 1
`), "llm_d_epp_plugin_panics_total"))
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
