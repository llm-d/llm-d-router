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

package queue

import (
	"fmt"
	"sort"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/common/clamp"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

var testFlowKey = flowcontrol.FlowKey{ID: "test-flow-1", Priority: 0}

// enqueueTimePolicy orders items by their enqueue time (earliest first).
var enqueueTimePolicy = &mocks.MockOrderingPolicy{
	TypedNameV: plugin.TypedName{Name: "enqueue_time_asc"},
	LessFunc: func(a, b flowcontrol.QueueItemAccessor) bool {
		return a.EnqueueTime().Before(b.EnqueueTime())
	},
}

// byteSizePolicy orders items by their byte size (smaller first).
var byteSizePolicy = &mocks.MockOrderingPolicy{
	TypedNameV: plugin.TypedName{Name: "byte_size_asc"},
	LessFunc: func(a, b flowcontrol.QueueItemAccessor) bool {
		return a.OriginalRequest().ByteSize() < b.OriginalRequest().ByteSize()
	},
}

// reverseEnqueueTimePolicy orders items by their enqueue time (latest first).
var reverseEnqueueTimePolicy = &mocks.MockOrderingPolicy{
	TypedNameV: plugin.TypedName{Name: "enqueue_time_desc"},
	LessFunc: func(a, b flowcontrol.QueueItemAccessor) bool {
		return a.EnqueueTime().After(b.EnqueueTime())
	},
}

// itemAt builds a mock item with the given byte size and enqueue time.
func itemAt(byteSize uint64, id string, enqueue time.Time) *mocks.MockQueueItemAccessor {
	item := mocks.NewMockQueueItemAccessor(byteSize, id, testFlowKey)
	item.EnqueueTimeV = enqueue
	return item
}

// resumedItemAt builds a resumed mock item with the given byte size and enqueue time.
func resumedItemAt(byteSize uint64, id string, enqueue time.Time) *mocks.MockQueueItemAccessor {
	item := itemAt(byteSize, id, enqueue)
	item.OriginalRequestV.(*mocks.MockFlowControlRequest).ResumedV = true
	return item
}

// TestPriorityQueue_Ordering verifies that the queue dispatches items in the order dictated by its
// configured policy, while keeping Len/ByteSize consistent across the Add/Peek/Remove lifecycle.
// itemsInOrder is the expected dispatch order (head first).
func TestPriorityQueue_Ordering(t *testing.T) {
	t.Parallel()
	now := time.Now()

	testCases := []struct {
		name         string
		policy       flowcontrol.OrderingPolicy
		itemsInOrder []*mocks.MockQueueItemAccessor
	}{
		{
			name:   "FIFO_ByEnqueueTime",
			policy: enqueueTimePolicy,
			itemsInOrder: []*mocks.MockQueueItemAccessor{
				itemAt(100, "fifo-1", now.Add(-2*time.Second)),
				itemAt(50, "fifo-2", now.Add(-1*time.Second)),
				itemAt(20, "fifo-3", now),
			},
		},
		{
			name:   "LIFO_ByEnqueueTime",
			policy: reverseEnqueueTimePolicy,
			itemsInOrder: []*mocks.MockQueueItemAccessor{
				itemAt(20, "lifo-1", now),
				itemAt(50, "lifo-2", now.Add(-1*time.Second)),
				itemAt(100, "lifo-3", now.Add(-2*time.Second)),
			},
		},
		{
			name:   "BySize",
			policy: byteSizePolicy,
			itemsInOrder: []*mocks.MockQueueItemAccessor{
				itemAt(20, "size-small", now),
				itemAt(50, "size-medium", now),
				itemAt(100, "size-large", now),
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			assertLifecycleAndOrdering(t, New(tc.policy), tc.itemsInOrder)
		})
	}
}

// assertLifecycleAndOrdering adds every item, then drains via Peek/Remove, asserting the queue
// returns them in itemsInOrder and keeps Len/ByteSize consistent throughout.
func assertLifecycleAndOrdering(t *testing.T, q contracts.SafeQueue, itemsInOrder []*mocks.MockQueueItemAccessor) {
	t.Helper()

	assert.Nil(t, q.Peek(), "Peek on an empty queue must return nil")

	var wantLen int
	var wantBytes uint64
	for _, item := range itemsInOrder {
		q.Add(item)
		require.NotNil(t, item.Handle(), "Add must assign a handle")
		require.False(t, item.Handle().IsInvalidated(), "a new handle must not be invalidated")

		wantLen++
		wantBytes += item.OriginalRequest().ByteSize()
		assert.Equal(t, wantLen, q.Len(), "Len after Add")
		assert.Equal(t, wantBytes, q.ByteSize(), "ByteSize after Add")
	}

	for i, want := range itemsInOrder {
		peeked := q.Peek()
		require.NotNil(t, peeked, "Peek (iteration %d)", i)
		assert.Equal(t, want.OriginalRequest().ID(), peeked.OriginalRequest().ID(), "Peek must return the head (iteration %d)", i)
		assert.Equal(t, wantLen, q.Len(), "Peek must not change Len (iteration %d)", i)

		removed, err := q.Remove(peeked.Handle())
		require.NoError(t, err, "Remove of the head (iteration %d)", i)
		assert.Equal(t, want.OriginalRequest().ID(), removed.OriginalRequest().ID(), "Remove must return the head (iteration %d)", i)
		assert.True(t, peeked.Handle().IsInvalidated(), "Remove must invalidate the handle (iteration %d)", i)

		wantLen--
		wantBytes -= removed.OriginalRequest().ByteSize()
		assert.Equal(t, wantLen, q.Len(), "Len after Remove (iteration %d)", i)
		assert.Equal(t, wantBytes, q.ByteSize(), "ByteSize after Remove (iteration %d)", i)
	}

	assert.Zero(t, q.Len(), "Len must be 0 once drained")
	assert.Zero(t, q.ByteSize(), "ByteSize must be 0 once drained")
	assert.Nil(t, q.Peek(), "Peek on a drained queue must return nil")
}

func TestPriorityQueue_Remove(t *testing.T) {
	t.Parallel()

	t.Run("RejectsInvalidHandles", func(t *testing.T) {
		t.Parallel()
		q := New(enqueueTimePolicy)
		q.Add(mocks.NewMockQueueItemAccessor(100, "item", testFlowKey))

		otherQ := New(enqueueTimePolicy)
		otherItem := mocks.NewMockQueueItemAccessor(10, "other", flowcontrol.FlowKey{ID: "other-flow"})
		otherQ.Add(otherItem)

		invalidated := &mocks.MockQueueItemHandle{}
		invalidated.Invalidate()

		testCases := []struct {
			name      string
			handle    flowcontrol.QueueItemHandle
			expectErr error
		}{
			{"nil", nil, contracts.ErrInvalidQueueItemHandle},
			{"invalidated", invalidated, contracts.ErrInvalidQueueItemHandle},
			{"foreign type", &mocks.MockQueueItemHandle{}, contracts.ErrInvalidQueueItemHandle},
			{"from another queue", otherItem.Handle(), contracts.ErrQueueItemNotFound},
		}
		for _, tc := range testCases {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				wantLen, wantBytes := q.Len(), q.ByteSize()
				_, err := q.Remove(tc.handle)
				assert.ErrorIs(t, err, tc.expectErr)
				assert.Equal(t, wantLen, q.Len(), "Len must be unchanged after a failed Remove")
				assert.Equal(t, wantBytes, q.ByteSize(), "ByteSize must be unchanged after a failed Remove")
			})
		}
	})

	t.Run("RemovesNonHeadItem", func(t *testing.T) {
		t.Parallel()
		q := New(enqueueTimePolicy)
		now := time.Now()
		head := itemAt(10, "head", now.Add(-3*time.Second))
		mid := itemAt(20, "mid", now.Add(-2*time.Second))
		tail := itemAt(30, "tail", now.Add(-1*time.Second))
		q.Add(head)
		q.Add(mid)
		q.Add(tail)

		removed, err := q.Remove(mid.Handle())
		require.NoError(t, err)
		assert.Equal(t, "mid", removed.OriginalRequest().ID())
		assert.True(t, mid.Handle().IsInvalidated(), "Remove must invalidate the handle")
		assert.Equal(t, 2, q.Len())
		assert.Equal(t, head.OriginalRequest().ByteSize()+tail.OriginalRequest().ByteSize(), q.ByteSize())

		_, err = q.Remove(mid.Handle())
		assert.ErrorIs(t, err, contracts.ErrInvalidQueueItemHandle, "removing with a stale handle must fail")
	})
}

func TestPriorityQueue_Cleanup(t *testing.T) {
	t.Parallel()

	// oddByteSize matches items whose byte size is odd.
	oddByteSize := func(item flowcontrol.QueueItemAccessor) bool {
		return item.OriginalRequest().ByteSize()%2 != 0
	}

	t.Run("EmptyQueue", func(t *testing.T) {
		t.Parallel()
		q := New(enqueueTimePolicy)
		assert.Empty(t, q.Cleanup(oddByteSize))
		assert.Zero(t, q.Len())
		assert.Zero(t, q.ByteSize())
	})

	t.Run("MatchesNone_KeepsAll", func(t *testing.T) {
		t.Parallel()
		q := New(enqueueTimePolicy)
		k1 := mocks.NewMockQueueItemAccessor(10, "k1", testFlowKey)
		k2 := mocks.NewMockQueueItemAccessor(12, "k2", testFlowKey)
		q.Add(k1)
		q.Add(k2)

		assert.Empty(t, q.Cleanup(func(flowcontrol.QueueItemAccessor) bool { return false }))
		assert.Equal(t, 2, q.Len())
		assert.Equal(t, uint64(22), q.ByteSize())
		assert.False(t, k1.Handle().IsInvalidated(), "kept handle must not be invalidated")
		assert.False(t, k2.Handle().IsInvalidated(), "kept handle must not be invalidated")
	})

	t.Run("MatchesAll_RemovesAll", func(t *testing.T) {
		t.Parallel()
		q := New(enqueueTimePolicy)
		r1 := mocks.NewMockQueueItemAccessor(11, "r1", testFlowKey)
		r2 := mocks.NewMockQueueItemAccessor(13, "r2", testFlowKey)
		q.Add(r1)
		q.Add(r2)

		assert.Len(t, q.Cleanup(func(flowcontrol.QueueItemAccessor) bool { return true }), 2)
		assert.Zero(t, q.Len())
		assert.Zero(t, q.ByteSize())
		assert.True(t, r1.Handle().IsInvalidated(), "removed handle must be invalidated")
		assert.True(t, r2.Handle().IsInvalidated(), "removed handle must be invalidated")
	})

	t.Run("MatchesSubset_RemovesAndReheapifies", func(t *testing.T) {
		t.Parallel()
		q := New(enqueueTimePolicy)
		keep1 := mocks.NewMockQueueItemAccessor(20, "keep1", testFlowKey)
		remove1 := mocks.NewMockQueueItemAccessor(11, "remove1", testFlowKey)
		keep2 := mocks.NewMockQueueItemAccessor(22, "keep2", testFlowKey)
		remove2 := mocks.NewMockQueueItemAccessor(33, "remove2", testFlowKey)
		q.Add(keep1)
		q.Add(remove1)
		q.Add(keep2)
		q.Add(remove2)

		removed := q.Cleanup(oddByteSize)
		assert.Len(t, removed, 2)
		assert.Equal(t, 2, q.Len())
		assert.Equal(t, uint64(42), q.ByteSize(), "ByteSize must reflect only the kept items")
		assert.True(t, remove1.Handle().IsInvalidated())
		assert.True(t, remove2.Handle().IsInvalidated())
		assert.False(t, keep1.Handle().IsInvalidated())
		assert.False(t, keep2.Handle().IsInvalidated())

		// The kept items must still drain in a valid order (heap property preserved).
		var remainingIDs []string
		for q.Len() > 0 {
			item, err := q.Remove(q.Peek().Handle())
			require.NoError(t, err)
			remainingIDs = append(remainingIDs, item.OriginalRequest().ID())
		}
		sort.Strings(remainingIDs)
		assert.Equal(t, []string{"keep1", "keep2"}, remainingIDs)
	})
}

func TestPriorityQueue_Drain(t *testing.T) {
	t.Parallel()

	t.Run("NonEmpty_ReturnsAndInvalidatesAll", func(t *testing.T) {
		t.Parallel()
		q := New(enqueueTimePolicy)
		d1 := mocks.NewMockQueueItemAccessor(10, "d1", testFlowKey)
		d2 := mocks.NewMockQueueItemAccessor(20, "d2", testFlowKey)
		q.Add(d1)
		q.Add(d2)

		drained := q.Drain()
		assert.Len(t, drained, 2)
		assert.Zero(t, q.Len())
		assert.Zero(t, q.ByteSize())
		assert.True(t, d1.Handle().IsInvalidated())
		assert.True(t, d2.Handle().IsInvalidated())
	})

	t.Run("Empty_IsIdempotent", func(t *testing.T) {
		t.Parallel()
		q := New(enqueueTimePolicy)
		assert.Empty(t, q.Drain())
		assert.Empty(t, q.Drain())
		assert.Zero(t, q.Len())
		assert.Zero(t, q.ByteSize())
	})
}

// TestPriorityQueue_Concurrency drives a mix of concurrent operations and verifies that the
// accounting stays consistent: items drained at the end must equal initial + adds - removes.
func TestPriorityQueue_Concurrency(t *testing.T) {
	t.Parallel()
	q := New(enqueueTimePolicy)

	const (
		numGoroutines   = 10
		initialItems    = 200
		opsPerGoroutine = 50
	)

	// handleChan is a concurrent-safe pool of handles goroutines pull from to test Remove.
	handleChan := make(chan flowcontrol.QueueItemHandle, initialItems+(numGoroutines*opsPerGoroutine))
	for i := range initialItems {
		item := mocks.NewMockQueueItemAccessor(1, fmt.Sprintf("init-%d", i), testFlowKey)
		q.Add(item)
		handleChan <- item.Handle()
	}

	var wg sync.WaitGroup
	var adds, removes atomic.Uint64
	for i := range numGoroutines {
		wg.Add(1)
		go func(routineID int) {
			defer wg.Done()
			for j := range opsPerGoroutine {
				switch (j + routineID) % 4 {
				case 0: // Add
					item := mocks.NewMockQueueItemAccessor(1, fmt.Sprintf("add-%d-%d", routineID, j), testFlowKey)
					q.Add(item)
					adds.Add(1)
					handleChan <- item.Handle()
				case 1: // Remove
					select {
					case handle := <-handleChan:
						if handle != nil && !handle.IsInvalidated() {
							if _, err := q.Remove(handle); err == nil {
								removes.Add(1)
							} else {
								assert.ErrorIs(t, err, contracts.ErrInvalidQueueItemHandle, "racing Remove must fail cleanly")
							}
						}
					default:
					}
				case 2: // Inspect
					_ = q.Len()
					_ = q.ByteSize()
					if peeked := q.Peek(); q.Len() == 0 {
						assert.Nil(t, peeked, "Peek on empty queue must be nil")
					}
				case 3: // Cleanup (no-op predicate)
					q.Cleanup(func(flowcontrol.QueueItemAccessor) bool { return false })
				}
			}
		}(i)
	}

	wg.Wait()
	close(handleChan)

	drained := q.Drain()
	for _, item := range drained {
		require.True(t, item.Handle().IsInvalidated(), "every drained handle must be invalidated")
	}
	assert.Equal(t, int(initialItems)+clamp.Int(adds.Load())-clamp.Int(removes.Load()), len(drained),
		"drained count must equal initial + adds - removes")
	assert.Zero(t, q.Len())
	assert.Zero(t, q.ByteSize())
}

// TestPriorityQueue_InternalProperty is a white-box test that the heap invariant holds after a
// series of Add and Remove operations.
func TestPriorityQueue_InternalProperty(t *testing.T) {
	t.Parallel()
	q := newPriorityQueue(enqueueTimePolicy)

	items := make([]*mocks.MockQueueItemAccessor, 20)
	now := time.Now()
	for i := range items {
		// Add items in a varied order of enqueue times.
		items[i] = itemAt(10, "item", now.Add(time.Duration((i%5-2)*10)*time.Second))
		q.Add(items[i])
		assertHeapProperty(t, q, "after adding item %d", i)
	}

	for _, i := range []int{15, 7, 11} {
		_, err := q.Remove(items[i].Handle())
		require.NoError(t, err, "Remove should not fail for item %d", i)
		assertHeapProperty(t, q, "after removing item %d", i)
	}

	for q.Len() > 0 {
		head := q.Peek()
		require.NotNil(t, head)
		_, err := q.Remove(head.Handle())
		require.NoError(t, err)
		assertHeapProperty(t, q, "after removing head item")
	}
}

// assertHeapProperty checks that the slice satisfies the (max-by-policy) heap property: no child may
// outrank its parent, and every item's tracked index must match its slice position.
func assertHeapProperty(t *testing.T, q *priorityQueue, msgAndArgs ...any) {
	t.Helper()
	items := q.heap.items
	for i, hi := range items {
		require.Equal(t, i, hi.index, "item's tracked index must match its slice position. %v", msgAndArgs)

		for _, child := range []int{2*i + 1, 2*i + 2} {
			if child >= len(items) {
				continue
			}
			// policy.Less(a, b) == true means 'a' has higher priority than 'b'. A child must never
			// outrank its parent.
			require.False(t, q.heap.Less(child, i),
				"child %d must not outrank parent %d. %v", child, i, msgAndArgs)
		}
	}
}

// TestPriorityQueue_RemoveFailedItem covers an Add between a caller's Peek and Remove in which the policy panics on the
// item that Peek returned. The caller must not get it to dispatch, and Cleanup returns it.
func TestPriorityQueue_RemoveFailedItem(t *testing.T) {
	t.Parallel()
	now, broken := time.Now(), false
	q := New(&mocks.MockOrderingPolicy{LessFunc: func(a, b flowcontrol.QueueItemAccessor) bool {
		if broken {
			panic("no deadline")
		}
		return enqueueTimePolicy.Less(a, b)
	}})
	q.Add(itemAt(10, "1", now))
	head := q.Peek()
	broken = true
	q.Add(itemAt(10, "2", now.Add(time.Second)))

	removed, err := q.Remove(head.Handle())
	require.ErrorIs(t, err, contracts.ErrQueueItemNotFound)
	assert.Nil(t, removed)
	assert.Equal(t, 2, q.Len())
	assert.False(t, head.Handle().IsInvalidated())

	assert.Len(t, q.Cleanup(func(flowcontrol.QueueItemAccessor) bool { return false }), 2)
	assert.True(t, head.Handle().IsInvalidated())
	assert.Zero(t, q.Len())
	assert.Zero(t, q.ByteSize())
}

// TestPriorityQueue_PolicyPanic lets the policy start to panic on every subset of the queued items, then reorders the
// heap with each operation. Exactly the items of the comparisons it panicked in fail: Peek never offers them and Cleanup
// returns them, also when they fail in that call. The others are dispatched in order.
func TestPriorityQueue_PolicyPanic(t *testing.T) {
	t.Parallel()
	ids := []string{"1", "2", "3", "4", "5", "6", "7"}
	now := time.Now()
	for _, op := range []string{"add", "remove", "cleanup"} {
		t.Run(op, func(t *testing.T) {
			t.Parallel()
			for subset := range 1 << len(ids) {
				bad, wantFailed := map[string]bool{}, []string{}
				q := New(&mocks.MockOrderingPolicy{LessFunc: func(a, b flowcontrol.QueueItemAccessor) bool {
					idA, idB := a.OriginalRequest().ID(), b.OriginalRequest().ID()
					if bad[idA] || bad[idB] {
						wantFailed = append(wantFailed, idA, idB)
						panic("no deadline")
					}
					return enqueueTimePolicy.Less(a, b)
				}})
				for i, id := range ids {
					q.Add(itemAt(10, id, now.Add(time.Duration(i)*time.Second)))
				}
				for i, id := range ids {
					bad[id] = subset>>i&1 == 1
				}

				want := ids[1:]
				failed := []string{}
				cleanup := func(predicate contracts.PredicateFunc) {
					for _, item := range q.Cleanup(predicate) {
						if id := item.OriginalRequest().ID(); id != "1" || op != "cleanup" {
							failed = append(failed, id)
						}
					}
				}
				switch op {
				case "add":
					q.Add(itemAt(10, "0", now.Add(-time.Second)))
					want = append([]string{"0"}, ids...)
				case "remove":
					_, err := q.Remove(q.Peek().Handle())
					require.NoError(t, err)
				case "cleanup":
					cleanup(func(item flowcontrol.QueueItemAccessor) bool { return item.OriginalRequest().ID() == "1" })
					require.ElementsMatch(t, wantFailed, failed, "subset %b", subset)
					require.Equal(t, len(want)-len(failed), q.Len(), "subset %b", subset)
				}

				var dispatched []string
				for head := q.Peek(); head != nil; head = q.Peek() {
					_, err := q.Remove(head.Handle())
					require.NoError(t, err)
					dispatched = append(dispatched, head.OriginalRequest().ID())
				}
				cleanup(func(flowcontrol.QueueItemAccessor) bool { return false })
				require.Zero(t, q.Len(), "subset %b", subset)
				require.Zero(t, q.ByteSize(), "subset %b", subset)
				require.IsIncreasing(t, dispatched, "subset %b", subset)
				require.ElementsMatch(t, wantFailed, failed, "subset %b", subset)
				require.ElementsMatch(t, want, append(dispatched, failed...), "subset %b", subset)
			}
		})
	}
}

// TestPriorityQueue_ByteSize_BookedAtAdd verifies that byte accounting settles against the size
// booked at Add time. A caller-implemented FlowControlRequest whose ByteSize() changes between Add
// and removal must not be able to drift the queue's byte counter.
func TestPriorityQueue_ByteSize_BookedAtAdd(t *testing.T) {
	t.Parallel()

	t.Run("Remove", func(t *testing.T) {
		t.Parallel()
		q := newPriorityQueue(enqueueTimePolicy)
		item := mocks.NewMockQueueItemAccessor(100, "req-unstable", testFlowKey)
		q.Add(item)
		require.Equal(t, uint64(100), q.ByteSize(), "Byte size must reflect the size booked at Add")

		// The request misreports its size after admission; removal must debit the booked 100.
		item.OriginalRequestV.(*mocks.MockFlowControlRequest).ByteSizeV = 5000
		_, err := q.Remove(item.Handle())
		require.NoError(t, err)
		assert.Zero(t, q.ByteSize(), "Removal must debit the booked size, not the re-read size")
		assert.Zero(t, q.Len())
	})

	t.Run("Cleanup", func(t *testing.T) {
		t.Parallel()
		q := newPriorityQueue(enqueueTimePolicy)
		itemA := mocks.NewMockQueueItemAccessor(50, "req-a", testFlowKey)
		itemB := mocks.NewMockQueueItemAccessor(75, "req-b", testFlowKey)
		q.Add(itemA)
		q.Add(itemB)
		require.Equal(t, uint64(125), q.ByteSize())

		itemA.OriginalRequestV.(*mocks.MockFlowControlRequest).ByteSizeV = 1
		removed := q.Cleanup(func(i flowcontrol.QueueItemAccessor) bool {
			return i.OriginalRequest().ID() == "req-a"
		})
		require.Len(t, removed, 1)
		assert.Equal(t, uint64(75), q.ByteSize(), "Cleanup must debit the booked size, not the re-read size")
		assert.Equal(t, 1, q.Len())
	})
}

// TestPriorityQueue_HandleInvalidation_Concurrent verifies that reading IsInvalidated outside
// the queue mutex while Remove, Cleanup, and Drain invalidate handles is race-free.
func TestPriorityQueue_HandleInvalidation_Concurrent(t *testing.T) {
	t.Parallel()
	q := New(enqueueTimePolicy)

	const numItems = 64
	items := make([]*mocks.MockQueueItemAccessor, numItems)
	for i := range items {
		items[i] = itemAt(10, fmt.Sprintf("item-%d", i), time.Now())
		q.Add(items[i])
	}

	stop := make(chan struct{})
	var readers sync.WaitGroup
	for range 4 {
		readers.Go(func() {
			for {
				select {
				case <-stop:
					return
				default:
					for _, item := range items {
						_ = item.Handle().IsInvalidated()
					}
				}
			}
		})
	}

	for i := range numItems / 2 {
		_, err := q.Remove(items[i].Handle())
		require.NoError(t, err)
	}
	q.Cleanup(func(item flowcontrol.QueueItemAccessor) bool {
		return item.OriginalRequest().ID() == fmt.Sprintf("item-%d", numItems/2)
	})
	q.Drain()

	close(stop)
	readers.Wait()

	for _, item := range items {
		assert.True(t, item.Handle().IsInvalidated())
	}
}

// nilRequestItem is a QueueItemAccessor whose OriginalRequest returns nil.
type nilRequestItem struct {
	enqueueTime time.Time
	handle      flowcontrol.QueueItemHandle
}

func (n *nilRequestItem) OriginalRequest() flowcontrol.FlowControlRequest { return nil }
func (n *nilRequestItem) EnqueueTime() time.Time                          { return n.enqueueTime }
func (n *nilRequestItem) EffectiveTTL() time.Duration                     { return 0 }
func (n *nilRequestItem) Handle() flowcontrol.QueueItemHandle             { return n.handle }
func (n *nilRequestItem) SetHandle(h flowcontrol.QueueItemHandle)         { n.handle = h }

func TestPriorityQueue_Add_NilOriginalRequest(t *testing.T) {
	t.Parallel()
	q := New(enqueueTimePolicy)
	item := &nilRequestItem{enqueueTime: time.Now()}

	q.Add(item)
	require.Equal(t, 1, q.Len())
	require.Zero(t, q.ByteSize())
	require.Same(t, item, q.Peek())

	removed, err := q.Remove(item.Handle())
	require.NoError(t, err)
	assert.Same(t, item, removed)
	assert.Zero(t, q.Len())
}

func TestPriorityQueue_ResumedOrdering(t *testing.T) {
	t.Parallel()
	now := time.Now()

	testCases := []struct {
		name         string
		policy       flowcontrol.OrderingPolicy
		enqueueOrder []*mocks.MockQueueItemAccessor
		wantOrder    []string
	}{
		{
			name:   "fifo_resumed_precedes_earlier_fresh",
			policy: enqueueTimePolicy,
			enqueueOrder: []*mocks.MockQueueItemAccessor{
				itemAt(100, "fresh-1", now.Add(-10*time.Second)),
				itemAt(100, "fresh-2", now.Add(-9*time.Second)),
				resumedItemAt(100, "resumed-2", now.Add(-1*time.Second)),
				resumedItemAt(100, "resumed-1", now.Add(-2*time.Second)),
			},
			wantOrder: []string{"resumed-1", "resumed-2", "fresh-1", "fresh-2"},
		},
		{
			name:   "lifo_resumed_precedes_newer_fresh",
			policy: reverseEnqueueTimePolicy,
			enqueueOrder: []*mocks.MockQueueItemAccessor{
				itemAt(100, "fresh-newest", now),
				resumedItemAt(100, "resumed-old", now.Add(-10*time.Second)),
				resumedItemAt(100, "resumed-new", now.Add(-5*time.Second)),
				itemAt(100, "fresh-older", now.Add(-1*time.Second)),
			},
			wantOrder: []string{"resumed-new", "resumed-old", "fresh-newest", "fresh-older"},
		},
		{
			name:   "by_size_resumed_precedes_smaller_fresh",
			policy: byteSizePolicy,
			enqueueOrder: []*mocks.MockQueueItemAccessor{
				itemAt(10, "fresh-small", now),
				resumedItemAt(500, "resumed-large", now),
				resumedItemAt(200, "resumed-mid", now),
				itemAt(50, "fresh-mid", now),
			},
			wantOrder: []string{"resumed-mid", "resumed-large", "fresh-small", "fresh-mid"},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			q := newPriorityQueue(tc.policy)
			for _, item := range tc.enqueueOrder {
				q.Add(item)
				assertHeapProperty(t, q, "after adding %s", item.OriginalRequest().ID())
			}

			got := make([]string, 0, len(tc.wantOrder))
			for q.Len() > 0 {
				head := q.Peek()
				require.NotNil(t, head)
				removed, err := q.Remove(head.Handle())
				require.NoError(t, err)
				got = append(got, removed.OriginalRequest().ID())
				assertHeapProperty(t, q, "after removing %s", removed.OriginalRequest().ID())
			}
			assert.Equal(t, tc.wantOrder, got)
			assert.Zero(t, q.ByteSize())
		})
	}
}

func TestPriorityQueue_Resumed_BookedAtAdd(t *testing.T) {
	t.Parallel()
	now := time.Now()
	q := newPriorityQueue(enqueueTimePolicy)

	fresh := itemAt(10, "fresh-early", now.Add(-10*time.Second))
	resumed := resumedItemAt(20, "resumed-late", now)
	q.Add(fresh)
	q.Add(resumed)

	// Flipping Resumed() after Add must not corrupt the heap or removal.
	resumed.OriginalRequestV.(*mocks.MockFlowControlRequest).ResumedV = false
	fresh.OriginalRequestV.(*mocks.MockFlowControlRequest).ResumedV = true

	assertHeapProperty(t, q, "after mutating ResumedV post-Add")
	assert.Equal(t, "resumed-late", q.Peek().OriginalRequest().ID())

	removed, err := q.Remove(resumed.Handle())
	require.NoError(t, err)
	assert.Equal(t, "resumed-late", removed.OriginalRequest().ID())
	assert.Equal(t, "fresh-early", q.Peek().OriginalRequest().ID())
}

func TestPriorityQueue_Resumed_CleanupAndDrain(t *testing.T) {
	t.Parallel()
	now := time.Now()
	q := newPriorityQueue(enqueueTimePolicy)

	fKeep := itemAt(20, "fresh-keep", now.Add(-10*time.Second))
	fDrop := itemAt(11, "fresh-drop", now.Add(-9*time.Second))
	rDrop := resumedItemAt(13, "resumed-drop", now.Add(-2*time.Second))
	rKeep := resumedItemAt(22, "resumed-keep", now.Add(-1*time.Second))
	for _, it := range []*mocks.MockQueueItemAccessor{fKeep, fDrop, rDrop, rKeep} {
		q.Add(it)
	}

	removed := q.Cleanup(func(item flowcontrol.QueueItemAccessor) bool {
		return item.OriginalRequest().ByteSize()%2 != 0
	})
	require.Len(t, removed, 2)
	assert.Equal(t, 2, q.Len())
	assert.Equal(t, uint64(42), q.ByteSize())
	assertHeapProperty(t, q, "after mixed Cleanup")
	assert.Equal(t, "resumed-keep", q.Peek().OriginalRequest().ID())

	drained := q.Drain()
	require.Len(t, drained, 2)
	assert.Zero(t, q.Len())
	assert.Zero(t, q.ByteSize())
	for _, it := range drained {
		assert.True(t, it.Handle().IsInvalidated())
	}
}

func TestNewOrderingPolicy(t *testing.T) {
	t.Parallel()
	now := time.Now()

	t.Run("nil_returns_nil", func(t *testing.T) {
		t.Parallel()
		assert.Nil(t, NewOrderingPolicy(nil))
	})

	t.Run("idempotent_and_preserves_typed_name", func(t *testing.T) {
		t.Parallel()
		inner := &mocks.MockOrderingPolicy{
			TypedNameV: plugin.TypedName{Type: "fcfs-ordering-policy", Name: "fcfs-1"},
			LessFunc:   enqueueTimePolicy.LessFunc,
		}
		wrapped := NewOrderingPolicy(inner)
		require.NotNil(t, wrapped)
		assert.Equal(t, inner.TypedName(), wrapped.TypedName())
		assert.Same(t, wrapped, NewOrderingPolicy(wrapped))

		// Passing a wrapped policy to New unwraps it to avoid double checking Resumed().
		pq := newPriorityQueue(wrapped)
		assert.Same(t, inner, pq.heap.policy)
	})

	t.Run("less_semantics", func(t *testing.T) {
		t.Parallel()
		// enqueueTimePolicy does not nil-check its inputs; NewOrderingPolicy must handle nil first.
		wrapped := NewOrderingPolicy(enqueueTimePolicy)
		freshEarly := itemAt(10, "fresh-early", now.Add(-10*time.Second))
		freshLate := itemAt(10, "fresh-late", now.Add(-5*time.Second))
		resumedEarly := resumedItemAt(10, "resumed-early", now.Add(-2*time.Second))
		resumedLate := resumedItemAt(10, "resumed-late", now)

		cases := []struct {
			name string
			a, b flowcontrol.QueueItemAccessor
			want bool
		}{
			{"nil_nil", nil, nil, false},
			{"nil_fresh", nil, freshEarly, false},
			{"nil_resumed", nil, resumedEarly, false},
			{"fresh_nil", freshEarly, nil, true},
			{"resumed_nil", resumedEarly, nil, true},
			{"resumed_beats_earlier_fresh", resumedLate, freshEarly, true},
			{"earlier_fresh_loses_to_resumed", freshEarly, resumedLate, false},
			{"resumed_tier_uses_inner_policy_asc", resumedEarly, resumedLate, true},
			{"resumed_tier_uses_inner_policy_desc", resumedLate, resumedEarly, false},
			{"fresh_tier_uses_inner_policy_asc", freshEarly, freshLate, true},
			{"fresh_tier_uses_inner_policy_desc", freshLate, freshEarly, false},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				assert.Equal(t, tc.want, wrapped.Less(tc.a, tc.b))
			})
		}
	})
}
