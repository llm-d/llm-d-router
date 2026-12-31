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
	"fmt"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/require"
)

// countdownAdapter signals done when the workers have taken the expected
// number of messages.
type countdownAdapter struct {
	stubAdapter
	remaining atomic.Int64
	done      chan struct{}
}

func (a *countdownAdapter) ParseMessage(m *RawMessage) (string, string, EventBatch, error) {
	if a.remaining.Add(-1) == 0 {
		a.done <- struct{}{}
	}
	return a.stubAdapter.ParseMessage(m)
}

// BenchmarkSubscriberEnqueue_Drained measures a live event from the subscriber
// to the worker while the queue has room. One op is 1024 events.
func BenchmarkSubscriberEnqueue_Drained(b *testing.B) {
	const events = 1024
	for _, subscribers := range []int{1, 8} {
		b.Run(fmt.Sprintf("subscribers=%d", subscribers), func(b *testing.B) {
			adapter := &countdownAdapter{done: make(chan struct{}, 1)}
			cfg := DefaultConfig()
			cfg.Concurrency = 1
			pool, err := NewPool(cfg, nil, nil, adapter)
			require.NoError(b, err)
			pool.Start(b.Context())
			b.Cleanup(func() { pool.Shutdown(b.Context()) })
			zs := make([]*zmqSubscriber, subscribers)
			for i := range zs {
				zs[i] = newZMQSubscriber(pool, "bench", fmt.Sprintf("10.0.0.%d:8000", i+1), "", "", "kv@", true)
			}
			payload := make([]byte, 256)
			b.ReportAllocs()
			for b.Loop() {
				adapter.remaining.Store(events)
				var wg sync.WaitGroup
				for _, z := range zs {
					wg.Go(func() {
						for seq := range uint64(events / subscribers) {
							z.addTask(b.Context(), "kv@pod-1@model-1", seq, payload)
						}
					})
				}
				wg.Wait()
				<-adapter.done
			}
		})
	}
}

// BenchmarkSubscriberEnqueue_Full measures a live event that arrives when the
// worker is stuck and the queue is full.
func BenchmarkSubscriberEnqueue_Full(b *testing.B) {
	cfg := DefaultConfig()
	cfg.Concurrency = 1
	pool, err := NewPool(cfg, nil, nil, stubAdapter{})
	require.NoError(b, err)
	b.Cleanup(func() { pool.Shutdown(b.Context()) })
	z := newZMQSubscriber(pool, "bench", "10.0.0.1:8000", "", "", "kv@", true)
	payload := make([]byte, 256)
	for seq := range uint64(defaultMaxQueueDepth) {
		z.addTask(b.Context(), "kv@pod-1@model-1", seq, payload)
	}
	b.ReportAllocs()
	seq := uint64(defaultMaxQueueDepth)
	for b.Loop() {
		z.addTask(b.Context(), "kv@pod-1@model-1", seq, payload)
		seq++
	}
	b.ReportMetric(float64(pool.queues[0].Len()), "queued-events")
}
