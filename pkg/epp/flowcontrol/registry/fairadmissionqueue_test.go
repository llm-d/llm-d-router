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
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	contractsmocks "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts/mocks"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
)

// --- Fair-Admission Helpers ---

// fairKey returns the key of a flow in the high band built by newFairHarness.
func fairKey(id string) flowcontrol.FlowKey {
	return flowcontrol.FlowKey{ID: id, Priority: highPriority}
}

// newFairHarness builds a registry whose high band enables fair admission with the given request limit and whose low
// band does not, and synchronizes the named flows of the high band.
func newFairHarness(t *testing.T, limit uint64, flows ...string) *testHarness {
	t.Helper()
	cfg, err := NewConfig(newTestPriorityBandPolicyDefaults(),
		WithPriorityBand(&PriorityBandConfig{Priority: highPriority, FairAdmission: true, MaxRequests: limit}),
		WithPriorityBand(&PriorityBandConfig{Priority: lowPriority}),
	)
	require.NoError(t, err, "Test setup: validating the fair-admission config should not fail")
	h := &testHarness{
		t:              t,
		registry:       NewFlowRegistry(cfg, logr.Discard()),
		lowPriorityKey: flowcontrol.FlowKey{ID: "low", Priority: lowPriority},
	}
	for _, id := range flows {
		h.synchronizeFlow(fairKey(id))
	}
	return h
}

// addItems adds n one-byte items to a flow's queue, oldest first.
func (h *testHarness) addItems(key flowcontrol.FlowKey, n int) []flowcontrol.QueueItemAccessor {
	h.t.Helper()
	items := make([]flowcontrol.QueueItemAccessor, n)
	for i := range items {
		items[i] = h.addItem(key, 1)
	}
	return items
}

// managedQueue returns the registered queue of a flow.
func (h *testHarness) managedQueue(key flowcontrol.FlowKey) contracts.ManagedQueue {
	h.t.Helper()
	mq, err := h.registry.ManagedQueue(key)
	require.NoError(h.t, err, "Helper managedQueue: flow %s must be synchronized", key)
	return mq
}

// queueLen returns the number of items queued in a flow.
func (h *testHarness) queueLen(key flowcontrol.FlowKey) int {
	h.t.Helper()
	return h.managedQueue(key).FlowQueueAccessor().Len()
}

// fairBand returns the high band built by newFairHarness.
func (h *testHarness) fairBand() *priorityBand {
	h.t.Helper()
	val, ok := h.registry.priorityBands.Load(highPriority)
	require.True(h.t, ok, "Helper fairBand: the high band must exist")
	return val.(*priorityBand)
}

// markFinalized marks a queued item finalized through its handle, as the controller does.
func markFinalized(t *testing.T, item flowcontrol.QueueItemAccessor) {
	t.Helper()
	marker, ok := item.Handle().(contracts.FinalizationMarker)
	require.True(t, ok, "a fair-admission queue must hand out handles that mark finalization")
	marker.MarkFinalized()
}

// evict calls EvictNewest with an admit that reports admit and counts its calls.
func evict(h *testHarness, arrival contracts.ManagedQueue, margin int, admit bool) (
	evicted flowcontrol.QueueItemAccessor, room bool, admitCalls int,
) {
	evicted, room = h.registry.EvictNewest(arrival, margin, func() bool {
		admitCalls++
		return admit
	})
	return evicted, room, admitCalls
}

// liveCount returns the live item count of the queue EvictNewest would evict from. It is the largest margin that
// still reaches admit when arrival holds no items; admit refuses, so nothing is evicted. The band must hold at least
// its request limit.
func liveCount(t *testing.T, h *testHarness, arrival contracts.ManagedQueue) int {
	t.Helper()
	for margin := 1; ; margin++ {
		evicted, room, calls := evict(h, arrival, margin, false)
		require.Nil(t, evicted, "a refusing admit must evict nothing")
		require.False(t, room, "liveCount needs a band at its request limit")
		if calls == 0 {
			return margin - 1
		}
	}
}

// --- Fair-Admission Tests ---

// TestRegistry_EvictNewest_IgnoresFinalizedItemsOfLongestQueue gives one flow the most queued items, nearly all of
// them finalized. FairAdmissionLongestQueue counts them, EvictNewest does not.
func TestRegistry_EvictNewest_IgnoresFinalizedItemsOfLongestQueue(t *testing.T) {
	t.Parallel()
	h := newFairHarness(t, 6, "heavy", "light", "arrival")
	heavy, light, arrival := fairKey("heavy"), fairKey("light"), h.managedQueue(fairKey("arrival"))
	for _, item := range h.addItems(heavy, 4)[1:] {
		markFinalized(t, item)
	}
	lightItems := h.addItems(light, 2)
	require.Equal(t, heavy, h.registry.FairAdmissionLongestQueue(highPriority).FlowQueueAccessor().FlowKey(), "queued length counts finalized items")
	require.Equal(t, 2, liveCount(t, h, arrival), "the victim queue is the one with the most live items")

	evicted, room, calls := evict(h, arrival, 2, true)
	require.False(t, room)
	assert.Same(t, lightItems[1], evicted, "the victim comes from light, whose live items outnumber heavy's")
	assert.Equal(t, 1, calls)
	assert.Equal(t, 4, h.queueLen(heavy))
	assert.Equal(t, 1, h.queueLen(light))

	evicted, room, calls = evict(h, arrival, 1, true)
	assert.Nil(t, evicted)
	assert.True(t, room, "the eviction freed a slot")
	assert.Zero(t, calls)
	requireLenIndexConsistent(t, h.fairBand())
}

// TestRegistry_FairAdmission_UnsupportedBandsAndQueues checks that a band without fair admission and a missing band have
// no longest queue, and that EvictNewest leaves queues it cannot commit on untouched.
func TestRegistry_FairAdmission_UnsupportedBandsAndQueues(t *testing.T) {
	t.Parallel()
	h := newFairHarness(t, 1, "a")
	h.addItems(fairKey("a"), 2)
	h.synchronizeFlow(h.lowPriorityKey)
	h.addItems(h.lowPriorityKey, 2)
	require.Nil(t, h.registry.FairAdmissionLongestQueue(lowPriority), "a band without fair admission has no length index")
	require.Nil(t, h.registry.FairAdmissionLongestQueue(nonExistentPriority), "a missing band has no longest queue")

	evicted, room, calls := evict(h, &contractsmocks.MockManagedQueue{}, 1, true)
	assert.Nil(t, evicted, "a queue from another implementation is not a registry queue")
	assert.False(t, room)
	assert.Zero(t, calls)

	evicted, room, calls = evict(h, h.managedQueue(h.lowPriorityKey), 1, true)
	assert.Nil(t, evicted, "a queue in a band without fair admission has no eviction")
	assert.False(t, room)
	assert.Zero(t, calls)
	assert.Equal(t, 2, h.queueLen(h.lowPriorityKey))
	assert.Equal(t, 2, h.queueLen(fairKey("a")))
}

// TestManagedQueue_evictNewest_RejectsQueueBelowLiveTop calls the commit on a queue that is not the longest. In
// production a cancellation can lower the victim's live count between the lookup and the commit; the commit must
// then refuse even though the stale victim meets the margin against the arrival.
func TestManagedQueue_evictNewest_RejectsQueueBelowLiveTop(t *testing.T) {
	t.Parallel()
	h := newFairHarness(t, 2, "big", "small", "arrival")
	big, small := fairKey("big"), fairKey("small")
	bigItems := h.addItems(big, 3)
	h.addItems(small, 1)
	arrival := h.managedQueue(fairKey("arrival")).(*managedQueue).queue.(*fairAdmissionQueue)

	admitted := false
	evicted, room := h.managedQueue(small).(*managedQueue).evictNewest(arrival, 1, func() bool {
		admitted = true
		return true
	})
	assert.Nil(t, evicted)
	assert.False(t, room)
	assert.False(t, admitted, "admit must not run for a queue below the live top")
	assert.Equal(t, 1, h.queueLen(small))

	evicted, room = h.managedQueue(big).(*managedQueue).evictNewest(arrival, 1, func() bool { return true })
	assert.False(t, room)
	assert.Same(t, bigItems[2], evicted, "the longest live queue accepts the same call")
	requireLenIndexConsistent(t, h.fairBand())
}

// TestRegistry_FairAdmission_FinalizedItemRemoval removes finalized and live items by Remove and by Cleanup while a
// finalized item stays queued. Only a live item's removal lowers the live count; a duplicate mark counts once, and a
// mark after removal does not count.
func TestRegistry_FairAdmission_FinalizedItemRemoval(t *testing.T) {
	t.Parallel()
	h := newFairHarness(t, 1, "a", "arrival")
	a, arrival := h.managedQueue(fairKey("a")), h.managedQueue(fairKey("arrival"))
	items := h.addItems(fairKey("a"), 6)
	markFinalized(t, items[4])
	requireLive := func(want int, msg string) {
		t.Helper()
		require.Equal(t, want, liveCount(t, h, arrival), msg)
		requireLenIndexConsistent(t, h.fairBand())
	}
	sweep := func(item flowcontrol.QueueItemAccessor) {
		t.Helper()
		require.Len(t, a.Cleanup(func(queued flowcontrol.QueueItemAccessor) bool { return queued == item }), 1)
	}
	requireLive(5, "setup: five of six queued items are live")

	markFinalized(t, items[0])
	markFinalized(t, items[0])
	requireLive(4, "a duplicate mark must count the item once")
	_, err := a.Remove(items[0].Handle())
	require.NoError(t, err)
	requireLive(4, "removing a finalized item must not lower the live count")
	markFinalized(t, items[0])
	requireLive(4, "a mark after removal must not count")

	_, err = a.Remove(items[1].Handle())
	require.NoError(t, err)
	requireLive(3, "removing a live item must lower the live count")
	markFinalized(t, items[1])
	requireLive(3, "a mark after removal must not count")

	markFinalized(t, items[2])
	requireLive(2, "a mark lowers the live count")
	sweep(items[2])
	requireLive(2, "sweeping a finalized item must not lower the live count")
	markFinalized(t, items[2])
	requireLive(2, "a mark after the sweep must not count")

	sweep(items[3])
	requireLive(1, "sweeping a live item must lower the live count")
	markFinalized(t, items[3])
	markFinalized(t, items[3])
	requireLive(1, "marks after the sweep must not count")

	evicted, room, calls := evict(h, arrival, 1, true)
	require.False(t, room)
	assert.Same(t, items[5], evicted, "the victim must be the last-added item")
	assert.Equal(t, 1, calls)
}

// requireLenIndexConsistent checks the structure of band's length index against its queues: each queue's Add-order
// links and finalized count, one bucket node per non-empty queue under its queued and live counts, the highest
// non-empty bucket, and the band's queued total.
func requireLenIndexConsistent(t *testing.T, band *priorityBand) {
	t.Helper()
	x := band.lenIndex
	x.mu.Lock()
	defer x.mu.Unlock()

	queued := 0
	wantQueued := map[*fairAdmissionQueue]int{}
	wantLive := map[*fairAdmissionQueue]int{}
	for id, mq := range band.queues {
		q := mq.queue.(*fairAdmissionQueue)
		var next *addedHandle
		linked, finalized := 0, 0
		for h := q.newest; h != nil; h = h.prev {
			require.True(t, h.next == next, "flow %s: a link must point back at its successor", id)
			require.True(t, h.queue == q, "flow %s: a queued handle must name its queue", id)
			require.NotEqual(t, addedRemoved, h.state, "flow %s: a removed handle must be unlinked", id)
			if h.state == addedFinalized {
				finalized++
			}
			next = h
			linked++
		}
		require.Equal(t, q.Len(), linked, "flow %s: the links must cover exactly the queued items", id)
		require.Equal(t, finalized, q.finalized, "flow %s: the finalized count must match the marked links", id)
		queued += q.Len()
		wantQueued[q] = q.Len()
		wantLive[q] = q.Len() - finalized
	}
	require.Equal(t, queued, x.queued, "queued must count the items of every queue")
	require.EqualValues(t, band.stats.len.Load(), x.queued, "queued must match the band's length statistic")
	requireBuckets(t, "byQueued", &x.byQueued, func(q *fairAdmissionQueue) *lenBucketNode { return &q.byQueued }, wantQueued)
	requireBuckets(t, "byLive", &x.byLive, func(q *fairAdmissionQueue) *lenBucketNode { return &q.byLive }, wantLive)
}

// requireBuckets checks that every registered queue with a positive want count sits once, in the bucket for that
// count, with matching links, and that top names the highest non-empty bucket.
func requireBuckets(t *testing.T, name string, b *lenBuckets, node func(*fairAdmissionQueue) *lenBucketNode, want map[*fairAdmissionQueue]int) {
	t.Helper()
	listed := map[*fairAdmissionQueue]int{}
	top := 0
	for n, head := range b.heads {
		var prev *lenBucketNode
		for e := head; e != nil; e = e.next {
			require.Positive(t, n, "%s: bucket 0 must stay empty", name)
			require.True(t, e.prev == prev, "%s: bucket %d has a stale back link", name, n)
			require.Equal(t, n, e.n, "%s: bucket %d lists a node counted %d", name, n, e.n)
			require.True(t, e == node(e.q), "%s: bucket %d lists a node its queue does not own", name, n)
			_, registered := want[e.q]
			require.True(t, registered, "%s: bucket %d lists %s, which is not registered", name, n, e.q.mq.key)
			_, twice := listed[e.q]
			require.False(t, twice, "%s: %s is listed twice", name, e.q.mq.key)
			listed[e.q] = n
			prev, top = e, max(top, n)
		}
	}
	require.Equal(t, top, b.top, "%s: top must name the highest non-empty bucket", name)
	for q, n := range want {
		require.Equal(t, n, listed[q], "%s: %s is listed under the wrong count", name, q.mq.key)
	}
}
