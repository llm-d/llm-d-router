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

// shardQueue is one worker's queue. maxDepth bounds it for live events.
type shardQueue struct {
	workqueue.TypedRateLimitingInterface[*RawMessage]
	maxDepth int
	// mu makes the depth check and the add in offer one step.
	mu sync.Mutex
}

func newShardQueue(maxDepth int) *shardQueue {
	return &shardQueue{
		TypedRateLimitingInterface: workqueue.NewTypedRateLimitingQueue(workqueue.DefaultTypedControllerRateLimiter[*RawMessage]()),
		maxDepth:                   maxDepth,
	}
}

func (q *shardQueue) offer(m *RawMessage) bool {
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.Len() >= q.maxDepth {
		return false
	}
	q.Add(m)
	return true
}

// belowLowWatermark reports whether the queue is short enough to load a snapshot.
// The rest of the bound is left for the live events that arrive while the worker
// applies it.
func (q *shardQueue) belowLowWatermark() bool {
	return q.Len() < max(1, q.maxDepth/4)
}
