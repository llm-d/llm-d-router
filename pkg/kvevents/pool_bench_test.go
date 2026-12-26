// Copyright 2026 The llm-d Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package kvevents

import (
	"fmt"
	"sync/atomic"
	"testing"

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
)

type barrierAdapter struct {
	stubAdapter
	remaining atomic.Int64
	done      chan struct{}
}

func (a *barrierAdapter) ParseMessage(msg *RawMessage) (string, string, EventBatch, error) {
	if a.remaining.Add(-1) == 0 {
		a.done <- struct{}{}
	}
	return msg.SourceEndpoint, "model-1", EventBatch{}, nil
}

// BenchmarkPool_AddTaskAndDrain measures steady-state enqueue and worker drain
// across the default four shards with no drops.
func BenchmarkPool_AddTaskAndDrain(b *testing.B) {
	const batchSize = 64

	idx, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
	if err != nil {
		b.Fatal(err)
	}
	tp, err := kvblock.NewChunkedTokenDatabase(kvblock.DefaultTokenProcessorConfig())
	if err != nil {
		b.Fatal(err)
	}
	adapter := &barrierAdapter{done: make(chan struct{}, 1)}
	pool, err := NewPool(DefaultConfig(), idx, tp, adapter)
	if err != nil {
		b.Fatal(err)
	}
	ctx := b.Context()
	pool.Start(ctx)
	b.Cleanup(func() { pool.Shutdown(ctx) })

	endpoints := make([]string, batchSize)
	for i := range endpoints {
		endpoints[i] = fmt.Sprintf("10.0.0.%d:8000", i)
	}

	var seq uint64
	for b.Loop() {
		adapter.remaining.Store(batchSize)
		for _, ep := range endpoints {
			seq++
			pool.AddTask(&RawMessage{SourceEndpoint: ep, Sequence: seq})
		}
		<-adapter.done
	}
}

// BenchmarkPool_AddTaskFull measures AddTask against a single stalled shard
// pre-filled with 4096 messages.
func BenchmarkPool_AddTaskFull(b *testing.B) {
	const (
		prefill = defaultMaxQueueDepth
		podID   = "bench-pool-full"
	)
	b.Cleanup(func() { metrics.CleanupSubscriber(podID) })

	cfg := DefaultConfig()
	cfg.Concurrency = 1
	pool, err := NewPool(cfg, nil, nil, stubAdapter{})
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { pool.Shutdown(b.Context()) })

	for i := range uint64(prefill) {
		pool.AddTask(&RawMessage{SourceEndpoint: "10.0.0.1:8000", PodIdentifier: podID, Sequence: i})
	}

	seq := uint64(prefill)
	for b.Loop() {
		seq++
		pool.AddTask(&RawMessage{SourceEndpoint: "10.0.0.1:8000", PodIdentifier: podID, Sequence: seq})
	}
	b.ReportMetric(float64(pool.queueDepth.Load()), "queued-msgs")
}

// BenchmarkPool_StalledBacklog measures retained queue depth and allocation
// cost when 20,000 4 KiB messages arrive while one shard worker is stalled.
func BenchmarkPool_StalledBacklog(b *testing.B) {
	const (
		incoming     = 20000
		payloadBytes = 4096
		podID        = "bench-pool-backlog"
	)
	b.Cleanup(func() { metrics.CleanupSubscriber(podID) })

	cfg := DefaultConfig()
	cfg.Concurrency = 1

	var lastQueued int64
	for b.Loop() {
		pool, err := NewPool(cfg, nil, nil, stubAdapter{})
		if err != nil {
			b.Fatal(err)
		}
		for i := range uint64(incoming) {
			pool.AddTask(&RawMessage{
				SourceEndpoint: "10.0.0.1:8000",
				PodIdentifier:  podID,
				Sequence:       i,
				Payload:        make([]byte, payloadBytes),
			})
		}
		lastQueued = pool.queueDepth.Load()
		pool.Shutdown(b.Context())
	}
	b.ReportMetric(float64(lastQueued), "queued-msgs/op")
	b.ReportMetric(float64(lastQueued*payloadBytes), "retained-payload-B/op")
}
