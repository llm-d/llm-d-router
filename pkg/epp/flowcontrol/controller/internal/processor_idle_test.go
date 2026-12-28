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
	"errors"
	"fmt"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/utils/clock"

	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/types"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

// manualDispatchTimer is an unbuffered clock.Timer driven directly by tests.
// Unbuffered delivery prevents a Run loop that skips an idle interval from
// accumulating buffered ticks.
type manualDispatchTimer struct {
	ch       chan time.Time
	resetCh  chan struct{}
	now      func() time.Time
	mu       sync.Mutex
	interval time.Duration
	stopped  bool
	resets   uint64
}

func (t *manualDispatchTimer) C() <-chan time.Time { return t.ch }

func (t *manualDispatchTimer) Stop() bool {
	t.mu.Lock()
	defer t.mu.Unlock()
	wasActive := !t.stopped
	t.stopped = true
	return wasActive
}

func (t *manualDispatchTimer) Reset(d time.Duration) bool {
	t.mu.Lock()
	wasActive := !t.stopped
	t.stopped = false
	t.interval = d
	t.resets++
	t.mu.Unlock()
	select {
	case t.resetCh <- struct{}{}:
	default:
	}
	return wasActive
}

func (t *manualDispatchTimer) intervalNow() time.Duration {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.interval
}

func (t *manualDispatchTimer) resetCount() uint64 {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.resets
}

func (t *manualDispatchTimer) tick(done <-chan struct{}) bool {
	t.mu.Lock()
	active := !t.stopped
	t.mu.Unlock()
	if !active {
		return false
	}
	select {
	case t.ch <- t.now():
		return true
	case <-done:
		return false
	}
}

// manualDispatchClock returns a controllable timer for the 1 ms dispatch
// interval and delegates every other clock method to the harness fake clock.
type manualDispatchClock struct {
	clock.WithTicker
	created chan struct{}
	once    sync.Once
	timer   *manualDispatchTimer
}

func newManualDispatchClock(delegate clock.WithTicker) *manualDispatchClock {
	return &manualDispatchClock{
		WithTicker: delegate,
		created:    make(chan struct{}),
	}
}

func (c *manualDispatchClock) NewTimer(d time.Duration) clock.Timer {
	if d != time.Millisecond {
		return c.WithTicker.NewTimer(d)
	}
	c.timer = &manualDispatchTimer{
		ch:       make(chan time.Time),
		resetCh:  make(chan struct{}, 1),
		now:      c.Now,
		interval: d,
	}
	c.once.Do(func() { close(c.created) })
	return c.timer
}

func (c *manualDispatchClock) waitTimer(tb testing.TB) *manualDispatchTimer {
	tb.Helper()
	select {
	case <-c.created:
		return c.timer
	case <-time.After(time.Second):
		tb.Fatal("dispatch timer was not created")
		return nil
	}
}

func waitForReset(tb testing.TB, t *manualDispatchTimer, before uint64, done <-chan struct{}) {
	tb.Helper()
	deadline := time.NewTimer(time.Second)
	defer deadline.Stop()
	for {
		if t.resetCount() > before {
			return
		}
		select {
		case <-t.resetCh:
		case <-deadline.C:
			tb.Fatal("timed out waiting for the dispatch timer reset")
		case <-done:
			tb.Fatal("processor stopped before the dispatch timer reset")
		}
	}
}

func tickAndWait(tb testing.TB, t *manualDispatchTimer, done <-chan struct{}) {
	tb.Helper()
	before := t.resetCount()
	require.True(tb, t.tick(done), "dispatch timer is inactive")
	waitForReset(tb, t, before, done)
}

// TestProcessor_IdleTimerCadence verifies that an empty queue switches the
// dispatch timer to the idle interval and still samples periodically.
func TestProcessor_IdleTimerCadence(t *testing.T) {
	t.Parallel()

	h := newTestHarness(t, testCleanupTick)
	mc := newManualDispatchClock(h.clock)
	h.processor.clock = mc
	h.addQueue(testFlow) // Registered but empty: the processor has nothing to dispatch.

	var samples atomic.Int64
	h.saturationDetector.SaturationFunc = func(context.Context, []fwkdl.Endpoint) float64 {
		samples.Add(1)
		return 0
	}

	h.Start()
	h.Go()
	timer := mc.waitTimer(t)

	tickAndWait(t, timer, h.ctx.Done())
	require.Equal(t, idleDispatchInterval, timer.intervalNow())
	require.EqualValues(t, 1, samples.Load())

	for range 5 {
		tickAndWait(t, timer, h.ctx.Done())
	}
	assert.EqualValues(t, 6, samples.Load(), "each idle timer interval must still sample once")
	h.Stop()
}

// TestProcessor_BusyTimerKeepsFastCadence verifies that queue occupancy, not
// the saturation reading, keeps the fast dispatch interval.
func TestProcessor_BusyTimerKeepsFastCadence(t *testing.T) {
	t.Parallel()

	h := newTestHarness(t, testCleanupTick)
	mc := newManualDispatchClock(h.clock)
	h.processor.clock = mc
	key := testFlow
	q := h.addQueue(key)

	var cycles atomic.Int64
	h.saturationDetector.SaturationFunc = func(context.Context, []fwkdl.Endpoint) float64 {
		cycles.Add(1)
		return 1.0 // Fully saturated: the band is gated, so items stay queued.
	}

	require.NoError(t, q.Add(h.newTestItem("req-busy", key, testTTL)))

	h.Start()
	h.Go()
	timer := mc.waitTimer(t)

	tickAndWait(t, timer, h.ctx.Done())
	require.Equal(t, time.Millisecond, timer.intervalNow())

	for range 20 {
		tickAndWait(t, timer, h.ctx.Done())
	}
	assert.EqualValues(t, 21, cycles.Load(), "a queued item must keep the fast dispatch cadence")
	h.Stop()
}

func TestProcessor_BusyTimerAccountsForDispatchTime(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		name      string
		burst     bool
		late      time.Duration
		stepCost  time.Duration
		wantDelay time.Duration
	}{
		{name: "paced", stepCost: time.Millisecond / 4, wantDelay: 3 * time.Millisecond / 4},
		{name: "late_tick", late: time.Millisecond / 4, stepCost: time.Millisecond / 4, wantDelay: time.Millisecond / 2},
		{name: "burst", burst: true, stepCost: burstDrainTimeBudget / 2, wantDelay: time.Millisecond - burstDrainTimeBudget},
		{name: "overrun", stepCost: 2 * time.Millisecond, wantDelay: 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			det := &mockSaturationDetector{
				ReservationsBoundSaturationFunc: func() bool { return tc.burst },
			}
			h := newTestHarness(t, time.Hour, withSaturationDetector(det))
			mc := newManualDispatchClock(h.clock)
			h.processor.clock = mc
			det.ReserveDispatchFunc = func(string) bool {
				h.clock.Step(tc.stepCost)
				return true
			}
			q := h.addQueue(testFlow)
			for i := range maxDispatchesPerTick + 1 {
				require.NoError(t, q.Add(h.newTestItem(fmt.Sprintf("req-%d", i), testFlow, testTTL)))
			}

			h.Start()
			h.Go()
			timer := mc.waitTimer(t)
			timer.now = func() time.Time { return h.clock.Now().Add(-tc.late) }
			tickAndWait(t, timer, h.ctx.Done())
			assert.Equal(t, tc.wantDelay, timer.intervalNow())
		})
	}
}

// TestProcessor_EmptyGatedQueueUsesIdleCadence covers saturation at or above a
// ceiling with no queued work: scaled-to-zero pools must still idle.
func TestProcessor_EmptyGatedQueueUsesIdleCadence(t *testing.T) {
	t.Parallel()

	h := newTestHarness(t, testCleanupTick)
	mc := newManualDispatchClock(h.clock)
	h.processor.clock = mc
	h.addQueue(testFlow)

	var samples atomic.Int64
	h.saturationDetector.SaturationFunc = func(context.Context, []fwkdl.Endpoint) float64 {
		samples.Add(1)
		return 1.0
	}

	h.Start()
	h.Go()
	timer := mc.waitTimer(t)

	tickAndWait(t, timer, h.ctx.Done())
	assert.Equal(t, idleDispatchInterval, timer.intervalNow())
	assert.EqualValues(t, 1, samples.Load())
	h.Stop()
}

// TestProcessor_SubmitTransitionsCadence covers idle -> active via Submit and
// back to idle once the item dispatches.
func TestProcessor_SubmitTransitionsCadence(t *testing.T) {
	t.Parallel()

	h := newTestHarness(t, testCleanupTick)
	mc := newManualDispatchClock(h.clock)
	h.processor.clock = mc
	key := testFlow
	q := h.addQueue(key)
	var saturation atomic.Int64
	saturation.Store(1)
	h.saturationDetector.SaturationFunc = func(context.Context, []fwkdl.Endpoint) float64 {
		return float64(saturation.Load())
	}

	h.Start()
	h.Go()
	timer := mc.waitTimer(t)
	tickAndWait(t, timer, h.ctx.Done())
	require.Equal(t, idleDispatchInterval, timer.intervalNow())

	before := timer.resetCount()
	require.NoError(t, h.processor.Submit(h.newTestItem("req-submit", key, testTTL)))
	waitForReset(t, timer, before, h.ctx.Done())
	assert.Equal(t, time.Millisecond, timer.intervalNow(), "an arrival must restore the fast cadence")
	assert.Equal(t, 1, q.Len())

	// Unblock the band; the item dispatches and queue occupancy falls back to zero.
	saturation.Store(0)
	tickAndWait(t, timer, h.ctx.Done())
	require.Zero(t, q.Len())
	assert.Equal(t, idleDispatchInterval, timer.intervalNow())
	h.Stop()
}

// TestProcessor_NilPickKeepsFastCadence covers a fairness policy that holds
// work back by returning (nil, nil) on a non-empty band.
func TestProcessor_NilPickKeepsFastCadence(t *testing.T) {
	t.Parallel()

	h := newTestHarness(t, testCleanupTick)
	mc := newManualDispatchClock(h.clock)
	h.processor.clock = mc
	key := testFlow
	q := h.addQueue(key)
	h.fairnessPolicyPick = func(context.Context, flowcontrol.PriorityBandAccessor) (flowcontrol.FlowQueueAccessor, error) {
		return nil, nil //nolint:nilnil
	}
	require.NoError(t, q.Add(h.newTestItem("req-held", key, testTTL)))

	h.Start()
	h.Go()
	timer := mc.waitTimer(t)

	tickAndWait(t, timer, h.ctx.Done())
	assert.Equal(t, time.Millisecond, timer.intervalNow(), "a non-empty band with nil Pick must not idle")
	assert.Equal(t, 1, q.Len())
	h.Stop()
}

// TestProcessor_SubmitPassThroughKeepsIdleCadence covers a Submit whose item
// dispatches immediately while the processor is idle: occupancy stays zero, so
// the idle interval must hold and the armed idle timer must not be re-armed.
func TestProcessor_SubmitPassThroughKeepsIdleCadence(t *testing.T) {
	t.Parallel()

	h := newTestHarness(t, testCleanupTick)
	mc := newManualDispatchClock(h.clock)
	h.processor.clock = mc
	key := testFlow
	q := h.addQueue(key)
	h.saturationDetector.SaturationFunc = func(context.Context, []fwkdl.Endpoint) float64 {
		return 0 // Unsaturated: the arrival dispatches immediately.
	}

	h.Start()
	h.Go()
	timer := mc.waitTimer(t)
	tickAndWait(t, timer, h.ctx.Done())
	require.Equal(t, idleDispatchInterval, timer.intervalNow())

	before := timer.resetCount()
	item := h.newTestItem("req-pass-through", key, testTTL)
	require.NoError(t, h.processor.Submit(item))
	outcome, err := h.waitForFinalization(item)
	require.NoError(t, err)
	require.Equal(t, types.QueueOutcomeDispatched, outcome)
	require.Zero(t, q.Len())

	// Drive one idle tick so the assertions run after the enqueue case has fully
	// returned to the select, then check that only that tick re-armed the timer.
	tickAndWait(t, timer, h.ctx.Done())
	assert.Equal(t, idleDispatchInterval, timer.intervalNow(), "a pass-through Submit must keep the idle cadence")
	assert.Equal(t, before+1, timer.resetCount(), "only the driven tick may re-arm the idle timer")
	h.Stop()
}

// TestProcessor_RepeatedSubmitKeepsArmedTimer covers arrivals while the fast
// cadence is already armed: re-arming on every arrival would keep the timer from
// ever firing under sub-millisecond traffic, starving bursts and the
// periodic retry of held work.
func TestProcessor_RepeatedSubmitKeepsArmedTimer(t *testing.T) {
	t.Parallel()

	h := newTestHarness(t, testCleanupTick)
	mc := newManualDispatchClock(h.clock)
	h.processor.clock = mc
	key := testFlow
	q := h.addQueue(key)
	h.saturationDetector.SaturationFunc = func(context.Context, []fwkdl.Endpoint) float64 {
		return 1.0 // Fully saturated: arrivals stay queued and the fast cadence holds.
	}
	require.NoError(t, q.Add(h.newTestItem("req-held", key, testTTL)))

	h.Start()
	h.Go()
	timer := mc.waitTimer(t)
	tickAndWait(t, timer, h.ctx.Done())
	require.Equal(t, time.Millisecond, timer.intervalNow())

	before := timer.resetCount()
	for i := range 5 {
		require.NoError(t, h.processor.Submit(h.newTestItem(fmt.Sprintf("req-arrival-%d", i), key, testTTL)))
	}
	// Wait until Run has consumed every arrival (queue occupancy is the proof)
	// so the reset-count assertion cannot race the enqueue cases.
	require.Eventually(t, func() bool { return q.Len() == 6 }, testWaitTimeout, 100*time.Microsecond)
	assert.Equal(t, before, timer.resetCount(), "arrivals at an unchanged cadence must not re-arm the timer")
	assert.Equal(t, time.Millisecond, timer.intervalNow())

	// The armed timer must still fire and keep the fast cadence.
	tickAndWait(t, timer, h.ctx.Done())
	assert.Equal(t, time.Millisecond, timer.intervalNow())
	h.Stop()
}

// TestProcessor_ScaledToZeroQueuedKeepsFastCadence covers a pool with no
// endpoints that still holds queued requests: the work waits for a backend,
// so occupancy, not the empty pool, must keep the fast cadence.
func TestProcessor_ScaledToZeroQueuedKeepsFastCadence(t *testing.T) {
	t.Parallel()

	h := newTestHarness(t, testCleanupTick)
	mc := newManualDispatchClock(h.clock)
	h.processor.clock = mc
	h.endpointCandidates.Candidates = []fwkdl.Endpoint{} // Scaled to zero.
	key := testFlow
	q := h.addQueue(key)
	h.saturationDetector.SaturationFunc = func(context.Context, []fwkdl.Endpoint) float64 {
		return 1.0 // Gated: the item stays queued against the empty pool.
	}
	require.NoError(t, q.Add(h.newTestItem("req-scale-zero", key, testTTL)))

	h.Start()
	h.Go()
	timer := mc.waitTimer(t)

	tickAndWait(t, timer, h.ctx.Done())
	assert.Equal(t, time.Millisecond, timer.intervalNow(), "queued work on a scaled-to-zero pool must not idle")
	assert.Equal(t, 1, q.Len())
	h.Stop()
}

// TestProcessor_SnapshotErrorKeepsFastCadence covers a registry that cannot
// report occupancy: the cycle cannot prove the queues idle, so the fast
// cadence must hold even after the visible item dispatches.
func TestProcessor_SnapshotErrorKeepsFastCadence(t *testing.T) {
	t.Parallel()

	h := newTestHarness(t, testCleanupTick)
	mc := newManualDispatchClock(h.clock)
	h.processor.clock = mc
	key := testFlow
	q := h.addQueue(key)
	h.CapacitySnapshotFunc = func(int) (contracts.CapacitySnapshot, error) {
		return contracts.CapacitySnapshot{}, errors.New("snapshot unavailable")
	}
	h.saturationDetector.SaturationFunc = func(context.Context, []fwkdl.Endpoint) float64 {
		return 0 // The visible item dispatches; the error must still hold the fast cadence.
	}
	require.NoError(t, q.Add(h.newTestItem("req-snap-err", key, testTTL)))

	h.Start()
	h.Go()
	timer := mc.waitTimer(t)

	tickAndWait(t, timer, h.ctx.Done())
	require.Zero(t, q.Len(), "the visible item dispatches despite the snapshot error")
	assert.Equal(t, time.Millisecond, timer.intervalNow(), "a snapshot error must keep the fast cadence")

	tickAndWait(t, timer, h.ctx.Done())
	assert.Equal(t, time.Millisecond, timer.intervalNow())
	h.Stop()
}

// TestProcessor_SubmitBusyToIdleResetsTimer covers the enqueue-path reset from
// the fast to the idle interval: a discarded arrival whose cycle dispatches the
// last queued item must re-arm the timer to the idle interval.
func TestProcessor_SubmitBusyToIdleResetsTimer(t *testing.T) {
	t.Parallel()

	h := newTestHarness(t, testCleanupTick)
	mc := newManualDispatchClock(h.clock)
	h.processor.clock = mc
	key := testFlow
	q := h.addQueue(key)
	var saturation atomic.Int64
	saturation.Store(1)
	h.saturationDetector.SaturationFunc = func(context.Context, []fwkdl.Endpoint) float64 {
		return float64(saturation.Load())
	}
	held := h.newTestItem("req-held", key, testTTL)
	require.NoError(t, q.Add(held))

	h.Start()
	h.Go()
	timer := mc.waitTimer(t)
	tickAndWait(t, timer, h.ctx.Done())
	require.Equal(t, time.Millisecond, timer.intervalNow())

	// Unblock the band, then submit an already-finalized item: enqueue discards
	// it and the same cycle dispatches the last queued item, leaving no work.
	saturation.Store(0)
	before := timer.resetCount()
	dead := h.newTestItem("req-dead", key, testTTL)
	dead.FinalizeWithError(errors.New("cancelled before admission"))
	require.NoError(t, h.processor.Submit(dead))
	outcome, err := h.waitForFinalization(held)
	require.NoError(t, err)
	require.Equal(t, types.QueueOutcomeDispatched, outcome)

	require.Eventually(t, func() bool { return timer.intervalNow() == idleDispatchInterval },
		testWaitTimeout, 100*time.Microsecond, "the enqueue path must re-arm to the idle interval")
	assert.Equal(t, before+1, timer.resetCount(), "only the enqueue-path reset may have run")

	tickAndWait(t, timer, h.ctx.Done())
	assert.Equal(t, idleDispatchInterval, timer.intervalNow())
	h.Stop()
}

// interleavedEndpoints returns n endpoints that serve both the prefill and the decode stage.
func interleavedEndpoints(n int) []fwkdl.Endpoint {
	eps := make([]fwkdl.Endpoint, n)
	for i := range eps {
		eps[i] = fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			Labels: map[string]string{bylabel.RoleLabel: bylabel.RolePrefillDecode},
		}, nil)
	}
	return eps
}

// TestProcessor_PartitionEndpointsReusesBuffers is not parallel because testing.AllocsPerRun
// panics while parallel tests run.
func TestProcessor_PartitionEndpointsReusesBuffers(t *testing.T) {
	p := new(Processor)
	pool := interleavedEndpoints(100)
	// AllocsPerRun makes one call before it counts, which sizes the buffers.
	assert.Zero(t, testing.AllocsPerRun(100, func() { p.partitionEndpoints(pool) }))
}

func TestProcessor_DispatchCycleReleasesEndpoints(t *testing.T) {
	t.Parallel()

	h := newTestHarness(t, testCleanupTick)
	h.addQueue(testFlow)
	var evaluated [][]fwkdl.Endpoint
	h.saturationDetector.SaturationFunc = func(_ context.Context, endpoints []fwkdl.Endpoint) float64 {
		evaluated = append(evaluated, slices.Clone(endpoints))
		return 0
	}

	pool := interleavedEndpoints(2)
	h.endpointCandidates.Candidates = pool
	h.processor.dispatchCycle(t.Context())
	h.endpointCandidates.Candidates = pool[:1]
	h.processor.dispatchCycle(t.Context())

	// One prefill and one decode evaluation per cycle.
	require.Equal(t, [][]fwkdl.Endpoint{pool, pool, pool[:1], pool[:1]}, evaluated)
	p := h.processor
	for _, buf := range [][]fwkdl.Endpoint{p.prefillEndpoints, p.decodeEndpoints, p.interleavedEndpoints} {
		buf = buf[:cap(buf)]
		require.NotEmpty(t, buf)
		for _, ep := range buf {
			assert.Nil(t, ep)
		}
	}
}
