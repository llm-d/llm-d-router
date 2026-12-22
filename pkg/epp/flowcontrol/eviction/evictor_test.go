/*
Copyright 2026 The Kubernetes Authors.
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

package eviction

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
)

func TestImmediateResponseEvictor_ClosesChannel(t *testing.T) {
	t.Parallel()
	evictor := NewImmediateResponseEvictor()

	evictCh := make(chan struct{})
	item := &flowcontrol.EvictionItem{
		RequestID: "req-1",
		EvictCh:   evictCh,
	}

	err := evictor.Evict(context.Background(), item)
	require.NoError(t, err)

	select {
	case <-evictCh:
	default:
		t.Fatal("eviction channel should be closed after Evict()")
	}
}

func TestImmediateResponseEvictor_DoubleEvictSafe(t *testing.T) {
	t.Parallel()
	evictor := NewImmediateResponseEvictor()

	evictCh := make(chan struct{})
	item := &flowcontrol.EvictionItem{
		RequestID: "req-1",
		EvictCh:   evictCh,
	}

	err := evictor.Evict(context.Background(), item)
	require.NoError(t, err)

	// Second evict on same request should not panic.
	err = evictor.Evict(context.Background(), item)
	require.NoError(t, err)
}

func TestImmediateResponseEvictor_NilChannel(t *testing.T) {
	t.Parallel()
	evictor := NewImmediateResponseEvictor()

	item := &flowcontrol.EvictionItem{
		RequestID: "req-1",
		EvictCh:   nil,
	}

	err := evictor.Evict(context.Background(), item)
	assert.Error(t, err, "Evict with nil channel should return error")
}

func TestImmediateResponseEvictor_Cleanup(t *testing.T) {
	t.Parallel()
	evictor := NewImmediateResponseEvictor()

	evictCh := make(chan struct{})
	item := &flowcontrol.EvictionItem{
		RequestID: "req-1",
		EvictCh:   evictCh,
	}

	_ = evictor.Evict(context.Background(), item)

	// Cleanup should remove the sync.Once entry.
	evictor.Cleanup("req-1")

	// After cleanup, a new Evict on the same requestID with a new channel should work
	// (the old sync.Once is gone, so a new one will be created).
	evictCh2 := make(chan struct{})
	item2 := &flowcontrol.EvictionItem{
		RequestID: "req-1",
		EvictCh:   evictCh2,
	}
	err := evictor.Evict(context.Background(), item2)
	require.NoError(t, err)

	select {
	case <-evictCh2:
	default:
		t.Fatal("new channel should be closed after Evict post-Cleanup")
	}

	// Cleanup non-existent should not panic.
	evictor.Cleanup("non-existent")
}

func TestImmediateResponseEvictor_SetsReasonOnRegistry(t *testing.T) {
	t.Parallel()
	evictor := NewImmediateResponseEvictor()
	registry := NewEvictionRegistry()
	evictor.SetRegistry(registry)

	evictCh := make(chan struct{})
	registry.Register("req-1", evictCh)

	item := &flowcontrol.EvictionItem{
		RequestID: "req-1",
		EvictCh:   evictCh,
	}

	err := evictor.Evict(context.Background(), item)
	require.NoError(t, err)

	assert.Equal(t, errcommon.RequestDroppedReasonEvicted, registry.GetReason("req-1"),
		"Evict should set the removal reason on the registry")

	select {
	case <-evictCh:
	default:
		t.Fatal("eviction channel should be closed after Evict()")
	}
}

func TestNoOpEvictor(t *testing.T) {
	t.Parallel()
	evictor := &NoOpEvictor{}

	item := &flowcontrol.EvictionItem{
		RequestID: "req-1",
	}

	err := evictor.Evict(context.Background(), item)
	assert.NoError(t, err, "NoOpEvictor should always succeed")
}

func TestImmediateResponseEvictor_BindCancelRaceCallsOnce(t *testing.T) {
	t.Parallel()
	const iterations = 500

	for i := range iterations {
		evictor := NewImmediateResponseEvictor()
		registry := NewEvictionRegistry()
		evictor.SetRegistry(registry)

		reqID := fmt.Sprintf("req-%d", i)
		evictCh := make(chan struct{})
		registry.Register(reqID, evictCh)
		item := &flowcontrol.EvictionItem{
			RequestID: reqID,
			EvictCh:   evictCh,
		}

		var calls atomic.Int32
		var sawReason atomic.Value
		cancel := func() {
			calls.Add(1)
			sawReason.Store(registry.GetReason(reqID))
		}

		ctx := t.Context()
		start := make(chan struct{})
		var wg sync.WaitGroup
		wg.Add(2)
		go func() {
			defer wg.Done()
			<-start
			registry.BindCancel(reqID, cancel)
		}()
		go func() {
			defer wg.Done()
			<-start
			_ = evictor.Evict(ctx, item)
		}()
		close(start)
		wg.Wait()

		require.Equal(t, int32(1), calls.Load(), "iteration %d: cancel must run exactly once", i)
		require.Equal(t, errcommon.RequestDroppedReasonEvicted, sawReason.Load(), "iteration %d: reason must be set before cancel", i)
	}
}
