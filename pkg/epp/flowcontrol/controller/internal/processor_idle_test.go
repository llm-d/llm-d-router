/*
Copyright 2025 The Kubernetes Authors.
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

package internal

import (
	"context"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/utils/clock"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

// TestProcessor_IdleTickerCadence verifies that an empty queue is sampled at the idle cadence rather than on every
// dispatch tick. Before the idle cadence existed the saturation detector ran once per millisecond on a completely idle
// processor, which is the cost this test pins down.
func TestProcessor_IdleTickerCadence(t *testing.T) {
	t.Parallel()

	h := newTestHarness(t, testCleanupTick)
	// The fake clock only ticks when stepped, so drive the run loop from a real ticker instead.
	h.processor.clock = clock.RealClock{}
	h.addQueue(testFlow) // Registered but empty: the processor has nothing to dispatch.

	var samples atomic.Int64
	h.saturationDetector.SaturationFunc = func(context.Context, []fwkdl.Endpoint) float64 {
		samples.Add(1)
		return 0
	}

	const window = 300 * time.Millisecond

	h.Start()
	h.Go()
	time.Sleep(window)
	h.Stop()

	got := samples.Load()
	// The idle cadence samples once per 100 ms, so 300 ms yields a handful of cycles. The pre-fix
	// behaviour (one cycle per 1 ms tick) yields roughly 300, well above this bound.
	assert.LessOrEqual(t, got, int64(30),
		"an idle processor must not sample the endpoint pool once per tick")
	assert.Positive(t, got, "an idle processor must still sample periodically")
}

// TestProcessor_BusyTickerKeepsFastCadence verifies that a queue holding an item keeps the fast dispatch cadence, so
// the idle slowdown never delays a queued request.
func TestProcessor_BusyTickerKeepsFastCadence(t *testing.T) {
	t.Parallel()

	h := newTestHarness(t, testCleanupTick)
	h.processor.clock = clock.RealClock{}
	key := testFlow
	q := h.addQueue(key)

	var cycles atomic.Int64
	h.saturationDetector.SaturationFunc = func(context.Context, []fwkdl.Endpoint) float64 {
		cycles.Add(1)
		return 1.0 // Fully saturated: the band is gated, so items stay queued and the cycle keeps polling.
	}

	// Queue an item that cannot dispatch while the pool reads as fully saturated: the band stays gated,
	// the item stays queued, and the cycle must keep polling at the fast cadence.
	item := h.newTestItem("req-busy", key, testTTL)
	require.NoError(t, q.Add(item))

	h.Start()
	h.Go()
	time.Sleep(100 * time.Millisecond)
	h.Stop()

	assert.Greater(t, cycles.Load(), int64(30), "a queued item must keep the fast dispatch cadence")
}
