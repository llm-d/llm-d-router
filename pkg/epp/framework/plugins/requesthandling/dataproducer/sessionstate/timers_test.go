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

package sessionstate

import (
	"context"
	"encoding/json"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/agentidentity"
)

func newTestProducerWithHandleAndClock(
	t *testing.T,
	handle fwkplugin.Handle,
	rawParams string,
	clock func() time.Time,
) *Producer {
	t.Helper()
	var dec *json.Decoder
	if rawParams != "" {
		dec = fwkplugin.StrictDecoder(json.RawMessage(rawParams))
	}
	p, err := newProducer(SessionStateProducerType, dec, handle, clock)
	require.NoError(t, err)
	return p
}

type fakeClock struct {
	mu  sync.Mutex
	now time.Time
}

func newFakeClock(start time.Time) *fakeClock {
	return &fakeClock{now: start}
}

func (c *fakeClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.now
}

func (c *fakeClock) Advance(d time.Duration) time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.now = c.now.Add(d)
	return c.now
}

// interceptingControlAPI wraps SessionControlAPI to inject a concurrent turn
// right between ForEachSession snapshot inspection and TransitionStatus CAS.
type interceptingControlAPI struct {
	SessionControlAPI
	beforeTransition func(identity string, expected, next LifecycleStatus, reason SessionEventReason)
	attempts         int
	succeeded        int
}

func (c *interceptingControlAPI) TransitionStatus(
	identity string,
	expectedStatus LifecycleStatus,
	newStatus LifecycleStatus,
	reason SessionEventReason,
) (SessionState, bool) {
	c.attempts++
	if c.beforeTransition != nil {
		c.beforeTransition(identity, expectedStatus, newStatus, reason)
	}
	st, ok := c.SessionControlAPI.TransitionStatus(identity, expectedStatus, newStatus, reason)
	if ok {
		c.succeeded++
	}
	return st, ok
}

func TestLifecycleTimers_ParametersValidationAndDefaults(t *testing.T) {
	t.Parallel()

	p := newTestProducerWithHandle(t, nil, "")
	assert.Zero(t, p.toolCallTimeout)
	assert.Zero(t, p.archiveAfterIdle)

	valid := newTestProducerWithHandle(t, nil, `{"evictionTtlSeconds":0,"summaryRefreshSeconds":0,"toolCallTimeoutSeconds":30,"archiveAfterIdleSeconds":120}`)
	assert.Equal(t, 30*time.Second, valid.toolCallTimeout)
	assert.Equal(t, 120*time.Second, valid.archiveAfterIdle)
	assert.Equal(t, 30*time.Second, valid.evictionSweepInterval, "omitted evictionSweepSeconds should cap to shortest lifecycle timer")

	var (
		logMu    sync.Mutex
		logLines []string
	)
	logger := funcr.New(func(prefix, args string) {
		logMu.Lock()
		logLines = append(logLines, prefix+" "+args)
		logMu.Unlock()
	}, funcr.Options{Verbosity: 0})
	logCtx, cancel := context.WithCancel(log.IntoContext(context.Background(), logger))
	defer cancel()
	explicitHandle := fwkplugin.NewEppHandle(logCtx, nil)
	explicit := newTestProducerWithHandle(t, explicitHandle, `{"evictionTtlSeconds":0,"evictionSweepSeconds":3600,"summaryRefreshSeconds":0,"toolCallTimeoutSeconds":30}`)
	assert.Equal(t, 3600*time.Second, explicit.evictionSweepInterval)
	logMu.Lock()
	assert.Contains(t, fmt.Sprint(logLines), "evictionSweepSeconds exceeds configured session lifecycle timer")
	logMu.Unlock()

	invalidConfigs := []string{
		`{"toolCallTimeoutSeconds":-1}`,
		`{"toolCallTimeoutSeconds":1e-10}`,
		`{"archiveAfterIdleSeconds":-5}`,
		`{"archiveAfterIdleSeconds":1e10}`,
		`{"evictionSweepSeconds":0,"toolCallTimeoutSeconds":30}`,
	}
	for _, raw := range invalidConfigs {
		t.Run(raw, func(t *testing.T) {
			t.Parallel()
			_, err := Factory("bad", fwkplugin.StrictDecoder(json.RawMessage(raw)), nil)
			require.Error(t, err)
		})
	}
}

func TestLifecycleTimers_OptInDisabledByDefault(t *testing.T) {
	t.Parallel()

	clock := newFakeClock(time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC))
	p := newTestProducerWithHandleAndClock(t, nil, `{"evictionTtlSeconds":0,"summaryRefreshSeconds":0}`, clock.Now)

	seedSessionInStatus(t, &p.registry, "acting", LifecycleStatusActing, "default/pod-a")
	seedSessionInStatus(t, &p.registry, "idle", LifecycleStatusIdle, "default/pod-a")

	p.evictIdle(clock.Advance(24 * time.Hour))

	acting, ok := p.Lookup("acting")
	require.True(t, ok)
	assert.Equal(t, LifecycleStatusActing, acting.Status)

	idle, ok := p.Lookup("idle")
	require.True(t, ok)
	assert.Equal(t, LifecycleStatusIdle, idle.Status)
}

func TestLifecycleTimers_ActingToIdleAndIdleToArchivedWithFakeClock(t *testing.T) {
	t.Parallel()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	clock := newFakeClock(time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC))
	handle := fwkplugin.NewEppHandle(ctx, nil)
	p := newTestProducerWithHandleAndClock(t, handle, `{"evictionTtlSeconds":0,"evictionSweepSeconds":3600,"summaryRefreshSeconds":0,"toolCallTimeoutSeconds":30,"archiveAfterIdleSeconds":90}`, clock.Now)

	sub := &recordingSubscriber{typedName: fwkplugin.TypedName{Type: "timer-sub", Name: "timer-sub"}}
	handle.AddPlugin("timer-sub", sub)

	seedSessionInStatus(t, &p.registry, "sess-acting", LifecycleStatusActing, "default/pod-a")
	seedSessionInStatus(t, &p.registry, "sess-idle", LifecycleStatusIdle, "default/pod-a")
	p.registry.RecordDispatch("sess-canceled", "req-cancel", "default/pod-a", 50, attrprefix.PromptBlockHashes{})
	p.registry.CancelInFlight("sess-canceled", "req-cancel")
	p.registry.GetState("sess-new")

	// Before toolCallTimeout (29s): no timer transitions fire.
	p.evictIdle(clock.Advance(29 * time.Second))
	st, ok := p.Lookup("sess-acting")
	require.True(t, ok)
	assert.Equal(t, LifecycleStatusActing, st.Status)
	st, ok = p.Lookup("sess-idle")
	require.True(t, ok)
	assert.Equal(t, LifecycleStatusIdle, st.Status)

	// At 30s: acting transitions to idle; idle and canceled remain idle; new stays new.
	t30 := clock.Advance(1 * time.Second)
	p.evictIdle(t30)
	st, ok = p.Lookup("sess-acting")
	require.True(t, ok)
	assert.Equal(t, LifecycleStatusIdle, st.Status)
	assert.Equal(t, t30, st.LastStateChangeAt)

	st, ok = p.Lookup("sess-idle")
	require.True(t, ok)
	assert.Equal(t, LifecycleStatusIdle, st.Status)
	st, ok = p.Lookup("sess-canceled")
	require.True(t, ok)
	assert.Equal(t, LifecycleStatusIdle, st.Status)
	st, ok = p.Lookup("sess-new")
	require.True(t, ok)
	assert.Equal(t, LifecycleStatusNew, st.Status)

	// At 90s: all idle sessions (originally idle, timed-out acting, and canceled Turn 1) archive; new stays new.
	t90 := clock.Advance(60 * time.Second)
	p.evictIdle(t90)
	for _, k := range []string{"sess-acting", "sess-idle", "sess-canceled"} {
		st, ok = p.Lookup(k)
		require.True(t, ok)
		assert.Equal(t, LifecycleStatusArchived, st.Status, "expected %+v archived", k)
		assert.Equal(t, t90, st.LastStateChangeAt)
	}
	st, ok = p.Lookup("sess-new")
	require.True(t, ok)
	assert.Equal(t, LifecycleStatusNew, st.Status)

	// Confirm the timer transitions emitted events with the expected reasons.
	require.Eventually(t, func() bool {
		var sawToolTimeout, sawArchiveActing, sawArchiveIdle, sawArchiveCanceled bool
		for _, ev := range sub.snapshot() {
			if ev.Type != EventSessionStatusChanged {
				continue
			}
			if ev.SessionID == "sess-acting" && ev.Reason == ReasonToolCallTimeout && ev.PrevStatus == LifecycleStatusActing && ev.CurrStatus == LifecycleStatusIdle {
				sawToolTimeout = true
			}
			if ev.SessionID == "sess-acting" && ev.Reason == ReasonInactivityTimeout && ev.PrevStatus == LifecycleStatusIdle && ev.CurrStatus == LifecycleStatusArchived {
				sawArchiveActing = true
			}
			if ev.SessionID == "sess-idle" && ev.Reason == ReasonInactivityTimeout && ev.PrevStatus == LifecycleStatusIdle && ev.CurrStatus == LifecycleStatusArchived {
				sawArchiveIdle = true
			}
			if ev.SessionID == "sess-canceled" && ev.Reason == ReasonInactivityTimeout && ev.PrevStatus == LifecycleStatusIdle && ev.CurrStatus == LifecycleStatusArchived {
				sawArchiveCanceled = true
			}
		}
		return sawToolTimeout && sawArchiveActing && sawArchiveIdle && sawArchiveCanceled
	}, 2*time.Second, 10*time.Millisecond)
}

func TestLifecycleTimers_ConcurrentTurnWinsCAS(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name             string
		seedStatus       LifecycleStatus
		toolCallTimeout  time.Duration
		archiveAfterIdle time.Duration
		advanceBy        time.Duration
		blockedReason    SessionEventReason
	}{
		{
			name:            "turn arriving before acting->idle CAS wins",
			seedStatus:      LifecycleStatusActing,
			toolCallTimeout: 30 * time.Second,
			advanceBy:       35 * time.Second,
			blockedReason:   ReasonToolCallTimeout,
		},
		{
			name:             "turn arriving before idle->archived CAS wins",
			seedStatus:       LifecycleStatusIdle,
			archiveAfterIdle: 60 * time.Second,
			advanceBy:        65 * time.Second,
			blockedReason:    ReasonInactivityTimeout,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			clock := newFakeClock(time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC))
			p := newTestProducerWithHandleAndClock(t, nil, `{"evictionTtlSeconds":0,"summaryRefreshSeconds":0}`, clock.Now)

			var (
				eventsMu sync.Mutex
				events   []SessionEvent
			)
			p.registry.setEventSink(func(ev SessionEvent) {
				eventsMu.Lock()
				events = append(events, ev)
				eventsMu.Unlock()
			})

			seedSessionInStatus(t, &p.registry, "sess-cas", tc.seedStatus, "default/pod-a")

			now := clock.Advance(tc.advanceBy)
			wrapped := &interceptingControlAPI{
				SessionControlAPI: p,
				beforeTransition: func(k string, _, _ LifecycleStatus, _ SessionEventReason) {
					// Simulate a new turn dispatched right after the sweep
					// inspected the quiescent snapshot and before TransitionStatus
					// acquires the registry lock.
					p.registry.RecordDispatch(k, "req-concurrent-turn", "default/pod-a", 80, attrprefix.PromptBlockHashes{})
				},
			}

			sweepLifecycleTimers(wrapped, now, tc.toolCallTimeout, tc.archiveAfterIdle)

			assert.Equal(t, 1, wrapped.attempts, "sweep should have attempted CAS transition")
			assert.Equal(t, 0, wrapped.succeeded, "CAS transition must fail when concurrent turn arrived")

			got, exists := p.Lookup("sess-cas")
			require.True(t, exists)
			assert.Equal(t, LifecycleStatusRunning, got.Status)
			assert.Equal(t, int64(1), got.InFlightRequests)
			assert.Equal(t, []string{"req-concurrent-turn"}, got.InFlightRequestIDs)

			eventsMu.Lock()
			defer eventsMu.Unlock()
			for _, ev := range events {
				assert.NotEqual(t, tc.blockedReason, ev.Reason, "failed CAS must not emit %s", tc.blockedReason)
			}
		})
	}
}

func TestLifecycleTimers_SweepLoopStartsWhenEvictionDisabled(t *testing.T) {
	t.Parallel()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	handle := fwkplugin.NewEppHandle(ctx, nil)
	p := newTestProducerWithHandle(t, handle, `{"evictionTtlSeconds":0,"evictionSweepSeconds":0.01,"summaryRefreshSeconds":0,"toolCallTimeoutSeconds":0.01}`)

	seedSessionInStatus(t, &p.registry, "auto-sweep", LifecycleStatusActing, "default/pod-a")

	require.Eventually(t, func() bool {
		st, ok := p.Lookup("auto-sweep")
		return ok && st.Status == LifecycleStatusIdle
	}, 2*time.Second, 10*time.Millisecond)
}

func TestLifecycleTimers_ConcurrentSweepAndTurnsRace(t *testing.T) {
	t.Parallel()

	clock := newFakeClock(time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC))
	p := newTestProducerWithHandleAndClock(t, nil, `{"evictionTtlSeconds":0,"summaryRefreshSeconds":0,"toolCallTimeoutSeconds":10,"archiveAfterIdleSeconds":20}`, clock.Now)

	var wg sync.WaitGroup
	wg.Add(2)

	go func() {
		defer wg.Done()
		for i := range 100 {
			reqID := fmt.Sprintf("req-%d", i)
			p.registry.RecordDispatch("race-timer", reqID, "default/pod-a", 64, attrprefix.PromptBlockHashes{})
			st, ok := p.Lookup("race-timer")
			assert.True(t, ok)
			if st.InFlightRequests > 0 {
				assert.Equal(t, LifecycleStatusRunning, st.Status)
			}
			p.registry.RecordResponse("race-timer", reqID, true, TurnUsage{TotalTokens: 100}, ResponseSignal{HasToolCalls: i%2 == 0})
		}
	}()

	go func() {
		defer wg.Done()
		for range 100 {
			p.evictIdle(clock.Advance(15 * time.Second))
		}
	}()

	wg.Wait()
}

func TestLifecycleTimers_CanceledTurn2PlusResetsTimerAnchor(t *testing.T) {
	t.Parallel()

	clock := newFakeClock(time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC))
	p := newTestProducerWithHandleAndClock(
		t,
		nil,
		`{"evictionTtlSeconds":0,"evictionSweepSeconds":3600,"summaryRefreshSeconds":0,"toolCallTimeoutSeconds":30,"archiveAfterIdleSeconds":90}`,
		clock.Now,
	)

	// Turn 1 completes at t0.
	seedSessionInStatus(t, &p.registry, "sess-cancel-t2", LifecycleStatusIdle, "default/pod-a")
	seedSessionInStatus(t, &p.registry, "sess-abandon-t2", LifecycleStatusActing, "default/pod-a")

	// Turn 2 dispatches at t0+80s.
	clock.Advance(80 * time.Second)
	p.registry.RecordDispatch("sess-cancel-t2", "req-2-cancel", "default/pod-a", 64, attrprefix.PromptBlockHashes{})
	p.registry.RecordDispatch("sess-abandon-t2", "req-2-abandon", "default/pod-a", 64, attrprefix.PromptBlockHashes{})

	// Turn 2 is canceled/abandoned at t0+95s.
	t95 := clock.Advance(15 * time.Second)
	p.registry.CancelInFlight("sess-cancel-t2", "req-2-cancel")
	p.registry.AbandonRequest("sess-abandon-t2", "req-2-abandon")

	for _, k := range []string{"sess-cancel-t2", "sess-abandon-t2"} {
		st, ok := p.Lookup(k)
		require.True(t, ok)
		assert.Equal(t, LifecycleStatusIdle, st.Status)
		assert.Equal(t, t95, st.LastResponseAt)
	}

	// At t0+96s (only 1s after Turn 2 ended, though 96s after Turn 1): neither archives.
	p.evictIdle(clock.Advance(1 * time.Second))
	for _, k := range []string{"sess-cancel-t2", "sess-abandon-t2"} {
		st, ok := p.Lookup(k)
		require.True(t, ok)
		assert.Equal(t, LifecycleStatusIdle, st.Status, "canceled Turn 2+ must not archive immediately")
	}

	// At t0+95s+89s: still idle.
	p.evictIdle(clock.Advance(88 * time.Second))
	for _, k := range []string{"sess-cancel-t2", "sess-abandon-t2"} {
		st, ok := p.Lookup(k)
		require.True(t, ok)
		assert.Equal(t, LifecycleStatusIdle, st.Status)
	}

	// At t0+95s+90s: both archive.
	p.evictIdle(clock.Advance(1 * time.Second))
	for _, k := range []string{"sess-cancel-t2", "sess-abandon-t2"} {
		st, ok := p.Lookup(k)
		require.True(t, ok)
		assert.Equal(t, LifecycleStatusArchived, st.Status)
	}
}

func TestLifecycleTimers_PendingTurnBlocksTimersAndUpdatesAnchor(t *testing.T) {
	t.Parallel()

	clock := newFakeClock(time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC))
	p := newTestProducerWithHandleAndClock(
		t,
		nil,
		`{"evictionTtlSeconds":0,"evictionSweepSeconds":3600,"summaryRefreshSeconds":0,"toolCallTimeoutSeconds":30,"archiveAfterIdleSeconds":90}`,
		clock.Now,
	)
	var (
		eventsMu sync.Mutex
		events   []SessionEvent
	)
	p.registry.setEventSink(func(ev SessionEvent) {
		eventsMu.Lock()
		events = append(events, ev)
		eventsMu.Unlock()
	})

	// Turn 1 settles at t0.
	seedSessionInStatus(t, &p.registry, "sess-queued-acting", LifecycleStatusActing, "default/pod-a")
	seedSessionInStatus(t, &p.registry, "sess-queued-idle", LifecycleStatusIdle, "default/pod-a")

	eventsMu.Lock()
	events = nil
	eventsMu.Unlock()

	// Turn 2 arrives at RequestHeader at t0+89s and waits in a flow-control queue.
	clock.Advance(89 * time.Second)
	pendingActingReq := &fwksched.InferenceRequest{RequestID: "req-q-acting"}
	pendingActingReq.PutAttribute(agentidentity.AgentIdentityKey, "sess-queued-acting")
	require.NoError(t, p.RequestHeader(context.Background(), pendingActingReq))

	pendingIdleReq := &fwksched.InferenceRequest{RequestID: "req-q-idle"}
	pendingIdleReq.PutAttribute(agentidentity.AgentIdentityKey, "sess-queued-idle")
	require.NoError(t, p.RequestHeader(context.Background(), pendingIdleReq))

	// Sweeping at t0+90s and t0+200s (past both t0+90s and t89+90s) while Turn 2
	// is queued in flow control must not fire timers.
	p.evictIdle(clock.Advance(1 * time.Second))
	p.evictIdle(clock.Advance(110 * time.Second))

	stActing, ok := p.Lookup("sess-queued-acting")
	require.True(t, ok)
	assert.Equal(t, LifecycleStatusActing, stActing.Status)
	stIdle, ok := p.Lookup("sess-queued-idle")
	require.True(t, ok)
	assert.Equal(t, LifecycleStatusIdle, stIdle.Status)

	eventsMu.Lock()
	assert.Empty(t, events, "queued turns must block timer status transitions and events")
	eventsMu.Unlock()

	// Test anchor update when a queued turn leaves flow control via RequestAbandoned.
	clock2 := newFakeClock(time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC))
	p2 := newTestProducerWithHandleAndClock(
		t,
		nil,
		`{"evictionTtlSeconds":0,"evictionSweepSeconds":3600,"summaryRefreshSeconds":0,"toolCallTimeoutSeconds":30,"archiveAfterIdleSeconds":90}`,
		clock2.Now,
	)
	seedSessionInStatus(t, &p2.registry, "sess-abandoned-q-acting", LifecycleStatusActing, "default/pod-a")
	seedSessionInStatus(t, &p2.registry, "sess-abandoned-q-idle", LifecycleStatusIdle, "default/pod-a")

	clock2.Advance(89 * time.Second) // t89
	reqA2 := &fwksched.InferenceRequest{RequestID: "req-qa-acting"}
	reqA2.PutAttribute(agentidentity.AgentIdentityKey, "sess-abandoned-q-acting")
	require.NoError(t, p2.RequestHeader(context.Background(), reqA2))
	reqI2 := &fwksched.InferenceRequest{RequestID: "req-qa-idle"}
	reqI2.PutAttribute(agentidentity.AgentIdentityKey, "sess-abandoned-q-idle")
	require.NoError(t, p2.RequestHeader(context.Background(), reqI2))

	clock2.Advance(2 * time.Second) // t89+2s
	p2.RequestAbandoned(context.Background(), reqA2)
	p2.RequestAbandoned(context.Background(), reqI2)

	// Anchor is t89 (when Turn 2 arrived at RequestHeader), not t0:
	// at t89+29s, neither transitions; at t89+30s, acting -> idle; at t89+90s, both archive.
	p2.evictIdle(clock2.Advance(27 * time.Second))
	stActing, _ = p2.Lookup("sess-abandoned-q-acting")
	assert.Equal(t, LifecycleStatusActing, stActing.Status)
	stIdle, _ = p2.Lookup("sess-abandoned-q-idle")
	assert.Equal(t, LifecycleStatusIdle, stIdle.Status)

	p2.evictIdle(clock2.Advance(1 * time.Second))
	stActing, _ = p2.Lookup("sess-abandoned-q-acting")
	assert.Equal(t, LifecycleStatusIdle, stActing.Status)
	stIdle, _ = p2.Lookup("sess-abandoned-q-idle")
	assert.Equal(t, LifecycleStatusIdle, stIdle.Status)

	p2.evictIdle(clock2.Advance(60 * time.Second))
	stActing, _ = p2.Lookup("sess-abandoned-q-acting")
	assert.Equal(t, LifecycleStatusArchived, stActing.Status)
	stIdle, _ = p2.Lookup("sess-abandoned-q-idle")
	assert.Equal(t, LifecycleStatusArchived, stIdle.Status)
}
