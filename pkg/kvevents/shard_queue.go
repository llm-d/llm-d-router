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

package kvevents

import (
	"sync"

	"k8s.io/client-go/util/workqueue"
)

// shardQueue is one worker's queue. maxDepth bounds it for live events only, so
// resets and snapshots always go in.
type shardQueue struct {
	workqueue.TypedRateLimitingInterface[*RawMessage]
	maxDepth int
	// mu guards rebuilding and the queueState of the shard's subscribers.
	mu sync.Mutex
	// rebuilding is the subscriber whose full-queue rebuild is under way.
	rebuilding *zmqSubscriber
}

// queueState is what a shard knows about one subscriber's queued messages.
type queueState struct {
	// generation is stamped on messages. Raising it supersedes the queued live ones.
	generation uint64
	// live counts the queued live events of the current generation.
	live int
	// snapshots counts the queued snapshots that are not fully applied.
	snapshots int
	// snapshot is the generation of the latest queued snapshot. The worker skips
	// an older one. A refused event does not supersede a queued snapshot, since
	// the request for the next one can fail.
	snapshot uint64
}

func newShardQueue(maxDepth int) *shardQueue {
	return &shardQueue{
		TypedRateLimitingInterface: workqueue.NewTypedRateLimitingQueue(workqueue.DefaultTypedControllerRateLimiter[*RawMessage]()),
		maxDepth:                   maxDepth,
	}
}

// offer queues a live event unless the shard is at its bound. A refusal with
// supersede set drops the owner's queued live events, and offer returns how many.
func (q *shardQueue) offer(m *RawMessage, supersede bool) (accepted bool, superseded int) {
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.Len() >= q.maxDepth {
		if supersede && m.owner != nil {
			superseded = q.supersedeLocked(m.owner)
		}
		return false, superseded
	}
	if m.owner != nil {
		m.generation = m.owner.queued.generation
		m.owner.queued.live++
	}
	q.Add(m)
	return true, 0
}

func (q *shardQueue) supersedeLocked(z *zmqSubscriber) int {
	n := z.queued.live
	z.queued.generation++
	z.queued.live = 0
	return n
}

// addSnapshot queues a reset and the batches that follow it, and supersedes
// everything z queued before them. It returns the number of live events superseded.
func (q *shardQueue) addSnapshot(z *zmqSubscriber, msgs []*RawMessage) int {
	q.mu.Lock()
	defer q.mu.Unlock()
	superseded := q.supersedeLocked(z)
	z.queued.snapshots++
	z.queued.snapshot = z.queued.generation
	msgs[len(msgs)-1].endsSnapshot = true
	for _, m := range msgs {
		m.owner = z
		m.generation = z.queued.generation
		q.Add(m)
	}
	return superseded
}

// take reports whether the worker applies a message it got from the queue.
func (q *shardQueue) take(m *RawMessage) bool {
	if m.owner == nil {
		return true
	}
	q.mu.Lock()
	defer q.mu.Unlock()
	if !m.live {
		return m.generation == m.owner.queued.snapshot
	}
	if m.generation != m.owner.queued.generation {
		return false
	}
	m.owner.queued.live--
	return true
}

// Done marks m processed. The last message of a snapshot ends its owner's rebuild,
// unless another snapshot of the owner is queued.
func (q *shardQueue) Done(m *RawMessage) {
	if m.endsSnapshot {
		q.mu.Lock()
		m.owner.queued.snapshots--
		q.endRebuildLocked(m.owner)
		q.mu.Unlock()
	}
	q.TypedRateLimitingInterface.Done(m)
}

// beginRebuild gives z the shard's rebuild turn unless a subscriber holds it.
func (q *shardQueue) beginRebuild(z *zmqSubscriber) bool {
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.rebuilding != nil {
		return false
	}
	q.rebuilding = z
	return true
}

// endRebuild releases z's turn, unless a snapshot of z is still queued. Then Done
// releases it.
func (q *shardQueue) endRebuild(z *zmqSubscriber) {
	q.mu.Lock()
	defer q.mu.Unlock()
	q.endRebuildLocked(z)
}

func (q *shardQueue) endRebuildLocked(z *zmqSubscriber) {
	if q.rebuilding == z && z.queued.snapshots == 0 {
		q.rebuilding = nil
	}
}

func (q *shardQueue) snapshotQueued(z *zmqSubscriber) bool {
	q.mu.Lock()
	defer q.mu.Unlock()
	return z.queued.snapshots > 0
}
