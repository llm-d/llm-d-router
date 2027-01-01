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
	"fmt"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/assert"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
)

func TestEvictionRegistry_RegisterAndGet(t *testing.T) {
	t.Parallel()
	r := NewEvictionRegistry()

	ch := make(chan struct{})
	r.Register("req-1", ch)

	got := r.Get("req-1")
	assert.Equal(t, ch, got, "Get should return the registered channel")

	assert.Nil(t, r.Get("non-existent"), "Get for unregistered ID should return nil")
}

func TestEvictionRegistry_Deregister(t *testing.T) {
	t.Parallel()
	r := NewEvictionRegistry()

	ch := make(chan struct{})
	r.Register("req-1", ch)
	r.Deregister("req-1")

	assert.Nil(t, r.Get("req-1"), "Get after Deregister should return nil")

	// Deregister non-existent should not panic.
	r.Deregister("non-existent")
}

func TestEvictionRegistry_MarkEvictedAndGetReason(t *testing.T) {
	t.Parallel()
	r := NewEvictionRegistry()

	ch := make(chan struct{})
	r.Register("req-1", ch)

	assert.Equal(t, errcommon.RequestDroppedReason(""), r.GetReason("req-1"), "reason should be empty initially")

	r.markEvicted("req-1", errcommon.RequestDroppedReasonEvicted, ch)
	assert.Equal(t, errcommon.RequestDroppedReasonEvicted, r.GetReason("req-1"))

	ch2 := make(chan struct{})
	r.Register("req-2", ch2)
	r.markEvicted("req-2", errcommon.RequestDroppedReasonEvictedPriority, ch2)
	assert.Equal(t, errcommon.RequestDroppedReasonEvictedPriority, r.GetReason("req-2"))

	assert.Equal(t, errcommon.RequestDroppedReason(""), r.GetReason("non-existent"), "GetReason for unregistered ID should return empty")

	// markEvicted on non-existent closes the channel and does not panic.
	unregisteredCh := make(chan struct{})
	assert.Nil(t, r.markEvicted("non-existent", errcommon.RequestDroppedReasonEvicted, unregisteredCh))
	<-unregisteredCh
}

func TestEvictionRegistry_Concurrency(t *testing.T) {
	t.Parallel()
	r := NewEvictionRegistry()

	const goroutines = 10
	const opsPerGoroutine = 100

	var wg sync.WaitGroup
	wg.Add(goroutines)

	for g := range goroutines {
		go func(id int) {
			defer wg.Done()
			for i := range opsPerGoroutine {
				reqID := fmt.Sprintf("req-%d-%d", id, i)
				ch := make(chan struct{})

				switch i % 5 {
				case 0:
					r.Register(reqID, ch)
				case 1:
					r.Register(reqID, ch)
					r.Get(reqID)
					r.Deregister(reqID)
				case 2:
					r.Get(reqID)
				case 3:
					r.Register(reqID, ch)
					r.markEvicted(reqID, errcommon.RequestDroppedReasonEvicted, ch)
					r.GetReason(reqID)
				case 4:
					r.GetReason(reqID)
				}
			}
		}(g)
	}

	wg.Wait()
}

func TestEvictionRegistry_BindCancel_BeforeAndAfterEvict(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name      string
		bindFirst bool
	}{
		{name: "bind_before_evict", bindFirst: true},
		{name: "bind_after_evict", bindFirst: false},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			r := NewEvictionRegistry()
			ch := make(chan struct{})
			r.Register("req-1", ch)

			var calls atomic.Int32
			var sawReason atomic.Value
			var sawClosed atomic.Bool
			cancel := func() {
				calls.Add(1)
				sawReason.Store(r.GetReason("req-1"))
				select {
				case <-ch:
					sawClosed.Store(true)
				default:
				}
				// Re-entering the entry mutex from cancel must not deadlock.
				var nestedCalls atomic.Int32
				r.BindCancel("req-1", func() { nestedCalls.Add(1) })
				assert.Equal(t, int32(1), nestedCalls.Load())
				r.Deregister("req-1")
			}

			if tc.bindFirst {
				r.BindCancel("req-1", cancel)
				assert.Equal(t, int32(0), calls.Load())
				if fn := r.markEvicted("req-1", errcommon.RequestDroppedReasonEvicted, ch); fn != nil {
					fn()
				}
			} else {
				fn := r.markEvicted("req-1", errcommon.RequestDroppedReasonEvicted, ch)
				assert.Nil(t, fn)
				r.BindCancel("req-1", cancel)
			}

			assert.Equal(t, int32(1), calls.Load())
			assert.Equal(t, errcommon.RequestDroppedReasonEvicted, sawReason.Load())
			assert.True(t, sawClosed.Load())
		})
	}
}

func TestEvictionRegistry_BindCancel_EdgeCases(t *testing.T) {
	t.Parallel()
	r := NewEvictionRegistry()

	// Missing entry and nil cancel are no-ops.
	var missingCalls int
	r.BindCancel("missing", func() { missingCalls++ })
	assert.Equal(t, 0, missingCalls)

	openCh := make(chan struct{})
	r.Register("open", openCh)
	r.BindCancel("open", nil)

	// Channel closed directly without markEvicted triggers cancel immediately.
	closedCh := make(chan struct{})
	close(closedCh)
	r.Register("closed", closedCh)
	var closedCalls int
	r.BindCancel("closed", func() { closedCalls++ })
	assert.Equal(t, 1, closedCalls)
}
