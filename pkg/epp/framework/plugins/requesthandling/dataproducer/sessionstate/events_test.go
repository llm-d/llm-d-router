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
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr/funcr"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
)

type recordingSubscriber struct {
	typedName fwkplugin.TypedName
	mu        sync.Mutex
	events    []SessionEvent
	onEvent   func(ctx context.Context, ev SessionEvent)
	// afterRecord runs after ev is appended, so a waiter it signals observes
	// ev in snapshot().
	afterRecord func(ev SessionEvent)
}

func (s *recordingSubscriber) TypedName() fwkplugin.TypedName {
	return s.typedName
}

func (s *recordingSubscriber) OnSessionEvent(ctx context.Context, ev SessionEvent) {
	if s.onEvent != nil {
		s.onEvent(ctx, ev)
	}
	s.mu.Lock()
	s.events = append(s.events, ev)
	s.mu.Unlock()
	if s.afterRecord != nil {
		s.afterRecord(ev)
	}
}

func (s *recordingSubscriber) snapshot() []SessionEvent {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]SessionEvent, len(s.events))
	copy(out, s.events)
	return out
}

func TestRegistryEvents_AllMutationPathsAndNoEmissionUnderLock(t *testing.T) {
	t.Parallel()

	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	reg := &SessionStateRegistry{now: func() time.Time { return now }}
	epA := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-a"}}, nil)
	epB := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-b"}}, nil)
	reg.RegisterEndpoint("default/pod-a", epA)
	reg.RegisterEndpoint("default/pod-b", epB)

	var (
		mu     sync.Mutex
		events []SessionEvent
	)
	reg.setEventSink(func(ev SessionEvent) {
		// Verify the registry lock is not held during emission.
		require.True(t, reg.mu.TryLock(), "registry mutex must not be held while emitting %s/%s", ev.Type, ev.Reason)
		reg.mu.Unlock()

		// Verify the committed state is already visible via Lookup.
		current, exists := reg.Lookup(ev.SessionID)
		require.True(t, exists)
		require.Equal(t, ev.CurrStatus, current.Status)

		mu.Lock()
		events = append(events, ev)
		mu.Unlock()
	})

	// 1. RecordDispatch: New -> Running + initial endpoint placement on pod-a.
	reg.RecordDispatch("sess-1", "req-1", "default/pod-a", 100, attrprefix.PromptBlockHashes{})
	// 2. RecordResponse (tool call): Running -> Acting.
	now = now.Add(time.Second)
	reg.RecordResponse("sess-1", "req-1", true, TurnUsage{TotalTokens: 120}, ResponseSignal{HasToolCalls: true})
	// 3. TransitionStatus: Acting -> Idle.
	now = now.Add(time.Second)
	_, ok := reg.TransitionStatus("sess-1", LifecycleStatusActing, LifecycleStatusIdle, ReasonToolCallTimeout)
	require.True(t, ok)
	// 4. Failed CAS must not emit any event.
	_, ok = reg.TransitionStatus("sess-1", LifecycleStatusActing, LifecycleStatusArchived, ReasonHarnessArchived)
	require.False(t, ok)
	// 5. TransferEndpointFootprint: pod-a -> pod-b (eager).
	now = now.Add(time.Second)
	_, ok = reg.TransferEndpointFootprint("sess-1", "default/pod-a", "default/pod-b", true, ReasonLoadRebalance)
	require.True(t, ok)
	// 6. Archive: Idle -> Archived.
	now = now.Add(time.Second)
	_, ok = reg.Archive("sess-1")
	require.True(t, ok)
	// 7. RecordDispatch unarchives: Archived -> Running (same pod-b, so no footprint transfer).
	now = now.Add(time.Second)
	reg.RecordDispatch("sess-1", "req-2", "default/pod-b", 150, attrprefix.PromptBlockHashes{})
	// 8. CancelInFlight: Running -> Idle.
	now = now.Add(time.Second)
	reg.CancelInFlight("sess-1", "req-2")
	// 9. UnregisterEndpoint: removes pod-b.
	now = now.Add(time.Second)
	require.True(t, reg.UnregisterEndpoint("default/pod-b", epB))

	require.Len(t, events, 9)

	assert.Equal(t, EventSessionStatusChanged, events[0].Type)
	assert.Equal(t, ReasonRequestDispatched, events[0].Reason)
	assert.Equal(t, LifecycleStatusNew, events[0].PrevStatus)
	assert.Equal(t, LifecycleStatusRunning, events[0].CurrStatus)
	assert.Equal(t, "sess-1", events[0].SessionID)

	assert.Equal(t, EventSessionFootprintTransferred, events[1].Type)
	assert.Equal(t, ReasonRequestDispatched, events[1].Reason)
	assert.Empty(t, events[1].SourceEndpoint)
	assert.Equal(t, "default/pod-a", events[1].TargetEndpoint)

	assert.Equal(t, EventSessionStatusChanged, events[2].Type)
	assert.Equal(t, ReasonResponseCompleted, events[2].Reason)
	assert.Equal(t, LifecycleStatusRunning, events[2].PrevStatus)
	assert.Equal(t, LifecycleStatusActing, events[2].CurrStatus)

	assert.Equal(t, EventSessionStatusChanged, events[3].Type)
	assert.Equal(t, ReasonToolCallTimeout, events[3].Reason)
	assert.Equal(t, LifecycleStatusActing, events[3].PrevStatus)
	assert.Equal(t, LifecycleStatusIdle, events[3].CurrStatus)

	assert.Equal(t, EventSessionFootprintTransferred, events[4].Type)
	assert.Equal(t, ReasonLoadRebalance, events[4].Reason)
	assert.Equal(t, "default/pod-a", events[4].SourceEndpoint)
	assert.Equal(t, "default/pod-b", events[4].TargetEndpoint)

	assert.Equal(t, EventSessionStatusChanged, events[5].Type)
	assert.Equal(t, ReasonHarnessArchived, events[5].Reason)
	assert.Equal(t, LifecycleStatusIdle, events[5].PrevStatus)
	assert.Equal(t, LifecycleStatusArchived, events[5].CurrStatus)

	assert.Equal(t, EventSessionStatusChanged, events[6].Type)
	assert.Equal(t, ReasonRequestDispatched, events[6].Reason)
	assert.Equal(t, LifecycleStatusArchived, events[6].PrevStatus)
	assert.Equal(t, LifecycleStatusRunning, events[6].CurrStatus)

	assert.Equal(t, EventSessionStatusChanged, events[7].Type)
	assert.Equal(t, ReasonRequestCanceled, events[7].Reason)
	assert.Equal(t, LifecycleStatusRunning, events[7].PrevStatus)
	assert.Equal(t, LifecycleStatusIdle, events[7].CurrStatus)

	assert.Equal(t, EventSessionFootprintTransferred, events[8].Type)
	assert.Equal(t, ReasonEndpointRemoved, events[8].Reason)
	assert.Equal(t, "default/pod-b", events[8].SourceEndpoint)
	assert.Empty(t, events[8].TargetEndpoint)
	assert.Empty(t, events[8].Snapshot.VisitedEndpoints)
}

func TestEventDispatcher_DiscoversSubscribersFromHandleAndIsolatesSnapshots(t *testing.T) {
	t.Parallel()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	promReg := prometheus.NewRegistry()
	handle := fwkplugin.NewEppHandle(ctx, nil, fwkplugin.WithMetricsRecorder(promReg))
	p := newTestProducerWithHandle(t, handle, `{"evictionTtlSeconds":0,"summaryRefreshSeconds":0}`)
	p.dispatcher.onDrop = func(string) {}

	var (
		orderMu sync.Mutex
		order   []string
	)
	subA := &recordingSubscriber{
		typedName: fwkplugin.TypedName{Type: "test-sub", Name: "alpha"},
		onEvent: func(_ context.Context, ev SessionEvent) {
			// Mutate snapshot slices to verify isolation from the registry and sibling subscribers.
			if len(ev.Snapshot.VisitedEndpoints) > 0 {
				ev.Snapshot.VisitedEndpoints[0] = "corrupted"
			}
			orderMu.Lock()
			order = append(order, "alpha")
			orderMu.Unlock()
		},
	}
	subB := &recordingSubscriber{
		typedName: fwkplugin.TypedName{Type: "test-sub", Name: "beta"},
		onEvent: func(_ context.Context, _ SessionEvent) {
			orderMu.Lock()
			order = append(order, "beta")
			orderMu.Unlock()
		},
	}
	// Register subscribers after Factory to verify dynamic discovery via handle.
	handle.AddPlugin("beta", subB)
	handle.AddPlugin("alpha", subA)

	p.registry.RecordDispatch("sess-x", "req-1", "default/pod-a", 64, attrprefix.PromptBlockHashes{})
	p.registry.RecordResponse("sess-x", "req-1", true, TurnUsage{TotalTokens: 100}, ResponseSignal{})
	_, ok := p.Archive("sess-x")
	require.True(t, ok)

	// Expect 4 events: New->Running, Footprint(pod-a), Running->Idle, Idle->Archived.
	require.Eventually(t, func() bool {
		return len(subA.snapshot()) == 4 && len(subB.snapshot()) == 4
	}, 2*time.Second, 10*time.Millisecond)

	// Subscriber B sees uncorrupted snapshots despite Subscriber A mutating its copy.
	bEvents := subB.snapshot()
	assert.Equal(t, []string{"default/pod-a"}, bEvents[3].Snapshot.VisitedEndpoints)
	assert.Equal(t, LifecycleStatusArchived, bEvents[3].CurrStatus)
	assert.Equal(t, ReasonHarnessArchived, bEvents[3].Reason)

	// Registry state is also unaffected.
	stored, exists := p.Lookup("sess-x")
	require.True(t, exists)
	assert.Equal(t, []string{"default/pod-a"}, stored.VisitedEndpoints)

	// Subscribers are invoked in deterministic sorted name order.
	orderMu.Lock()
	assert.Equal(t, []string{"alpha", "beta", "alpha", "beta", "alpha", "beta", "alpha", "beta"}, order)
	orderMu.Unlock()
}

func TestEventDispatcher_NonBlockingBackpressureIncrementsDroppedMetric(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	promReg := prometheus.NewRegistry()
	require.NoError(t, registerMetrics(promReg))
	require.NoError(t, registerMetrics(promReg))
	require.NoError(t, registerMetrics(nil))

	handle := fwkplugin.NewEppHandle(ctx, nil, fwkplugin.WithMetricsRecorder(promReg))
	entered := make(chan struct{})
	release := make(chan struct{})
	var firstOnce sync.Once
	sub := &recordingSubscriber{
		typedName: fwkplugin.TypedName{Type: "blocking-sub", Name: "slow"},
		onEvent: func(_ context.Context, _ SessionEvent) {
			firstOnce.Do(func() {
				close(entered)
				<-release
			})
		},
	}
	handle.AddPlugin("slow", sub)

	dispatcher := newEventDispatcher(ctx, handle, 2, time.Second)
	go dispatcher.run(ctx)

	beforeDropped := testutil.ToFloat64(sessionEventsDroppedTotal.WithLabelValues(dropReasonBufferFull))

	// First event enters subscriber and blocks the single dispatcher goroutine.
	dispatcher.enqueue(SessionEvent{Type: EventSessionStatusChanged, SessionID: "s0"})
	<-entered

	// Fill the 2-slot channel buffer, then enqueue 5 more events without blocking.
	for i := 1; i <= 7; i++ {
		dispatcher.enqueue(SessionEvent{
			Type:      EventSessionStatusChanged,
			SessionID: fmt.Sprintf("s%d", i),
		})
	}

	afterDropped := testutil.ToFloat64(sessionEventsDroppedTotal.WithLabelValues(dropReasonBufferFull))
	assert.Equal(t, float64(5), afterDropped-beforeDropped)

	// Verify metric is exposed under the exact expected Prometheus name.
	families, err := promReg.Gather()
	require.NoError(t, err)
	var found bool
	for _, mf := range families {
		if mf.GetName() == "llm_d_epp_session_events_dropped_total" {
			found = true
			break
		}
	}
	assert.True(t, found, "expected llm_d_epp_session_events_dropped_total metric family")

	close(release)
	require.Eventually(t, func() bool {
		return len(sub.snapshot()) == 3
	}, 2*time.Second, 10*time.Millisecond)
}

func TestEventDispatcher_PerCallSubscriberTimeout(t *testing.T) {
	t.Parallel()

	var (
		logMu    sync.Mutex
		logLines []string
	)
	logger := funcr.New(func(prefix, args string) {
		logMu.Lock()
		logLines = append(logLines, prefix+" "+args)
		logMu.Unlock()
	}, funcr.Options{Verbosity: 0})

	ctx, cancel := context.WithCancel(log.IntoContext(context.Background(), logger))
	defer cancel()

	handle := fwkplugin.NewEppHandle(ctx, nil)
	var slowErr atomic.Value
	slowSub := &recordingSubscriber{
		typedName: fwkplugin.TypedName{Type: "slow-sub", Name: "a-slow"},
		onEvent: func(callCtx context.Context, _ SessionEvent) {
			<-callCtx.Done()
			slowErr.Store(callCtx.Err())
		},
	}
	fastSub := &recordingSubscriber{
		typedName: fwkplugin.TypedName{Type: "fast-sub", Name: "b-fast"},
	}
	handle.AddPlugin("a-slow", slowSub)
	handle.AddPlugin("b-fast", fastSub)

	dispatcher := newEventDispatcher(ctx, handle, 8, 25*time.Millisecond)
	dispatcher.onDrop = func(string) {}
	go dispatcher.run(ctx)

	dispatcher.enqueue(SessionEvent{
		Type:       EventSessionStatusChanged,
		Reason:     ReasonHarnessArchived,
		SessionID:  "s1",
		PrevStatus: LifecycleStatusIdle,
		CurrStatus: LifecycleStatusArchived,
	})

	require.Eventually(t, func() bool {
		return len(fastSub.snapshot()) == 1
	}, 2*time.Second, 10*time.Millisecond)

	errVal, ok := slowErr.Load().(error)
	require.True(t, ok)
	assert.True(t, errors.Is(errVal, context.DeadlineExceeded), "expected DeadlineExceeded, got %v", errVal)

	logMu.Lock()
	joined := fmt.Sprint(logLines)
	logMu.Unlock()
	assert.Contains(t, joined, "SessionEventSubscriber call timed out")
	assert.Contains(t, joined, "deadline exceeded")
}

func TestEventDispatcher_StoppedDispatcherDropsWithoutBlocking(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	handle := fwkplugin.NewEppHandle(ctx, nil)
	dispatcher := newEventDispatcher(ctx, handle, 2, time.Second)
	cancel()

	before := testutil.ToFloat64(sessionEventsDroppedTotal.WithLabelValues(dropReasonDispatcherStopped))
	dispatcher.enqueue(SessionEvent{Type: EventSessionStatusChanged, SessionID: "after-cancel"})
	after := testutil.ToFloat64(sessionEventsDroppedTotal.WithLabelValues(dropReasonDispatcherStopped))
	assert.Equal(t, float64(1), after-before)
}

func TestRegistryEvents_ConcurrentPerSessionOrderingRace(t *testing.T) {
	t.Parallel()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	handle := fwkplugin.NewEppHandle(ctx, nil)
	sub := &recordingSubscriber{
		typedName: fwkplugin.TypedName{Type: "order-sub", Name: "order-checker"},
	}
	handle.AddPlugin("order-checker", sub)

	// Use a generous buffer so no events are dropped while checking exact per-session ordering.
	dispatcher := newEventDispatcher(ctx, handle, 8192, time.Second)
	dispatcher.onDrop = func(string) {}
	go dispatcher.run(ctx)

	reg := &SessionStateRegistry{}
	reg.setEventSink(dispatcher.enqueue)

	const (
		numSessions = 6
		turnsPerKey = 40
	)
	var wg sync.WaitGroup
	for s := range numSessions {
		identity := fmt.Sprintf("sess-%d", s)

		// Synchronous turn driver.
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range turnsPerKey {
				reqID := fmt.Sprintf("req-%s-%d", identity, i)
				reg.RecordDispatch(identity, reqID, "default/pod-a", 32, attrprefix.PromptBlockHashes{})
				reg.RecordResponse(identity, reqID, true, TurnUsage{TotalTokens: 64}, ResponseSignal{HasToolCalls: i%2 == 0})
			}
		}()

		// Concurrent async control writer racing on the same session.
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range turnsPerKey {
				reg.TransitionStatus(identity, LifecycleStatusActing, LifecycleStatusIdle, ReasonToolCallTimeout)
				reg.Archive(identity)
			}
		}()
	}
	wg.Wait()

	// Wait until the dispatcher drains all queued events.
	require.Eventually(t, func() bool {
		return len(dispatcher.ch) == 0 && len(sub.snapshot()) > 0
	}, 3*time.Second, 10*time.Millisecond)
	// Trigger a sentinel event on a separate key and wait for it so every earlier
	// event in the single-goroutine FIFO dispatcher has definitely completed.
	reg.RecordDispatch("done", "req-sentinel", "default/pod-a", 1, attrprefix.PromptBlockHashes{})
	require.Eventually(t, func() bool {
		for _, ev := range sub.snapshot() {
			if ev.SessionID == "done" {
				return true
			}
		}
		return false
	}, 3*time.Second, 10*time.Millisecond)

	// Verify per-session status transition chain continuity: every consecutive
	// status-change event for a session must start at the previous event's CurrStatus.
	lastStatus := make(map[string]LifecycleStatus)
	statusEventsPerSession := make(map[string]int)
	for _, ev := range sub.snapshot() {
		if ev.SessionID == "done" || ev.Type != EventSessionStatusChanged {
			continue
		}
		if prev, seen := lastStatus[ev.SessionID]; seen {
			require.Equal(t, prev, ev.PrevStatus, "out-of-order status event for %+v: got %s->%s after %s", ev.SessionID, ev.PrevStatus, ev.CurrStatus, prev)
		} else {
			require.Equal(t, LifecycleStatusNew, ev.PrevStatus, "first status event for %+v must leave New", ev.SessionID)
		}
		lastStatus[ev.SessionID] = ev.CurrStatus
		statusEventsPerSession[ev.SessionID]++
	}
	require.Len(t, statusEventsPerSession, numSessions)
	for identity, count := range statusEventsPerSession {
		assert.GreaterOrEqual(t, count, turnsPerKey*2, "expected at least dispatch+response events for %+v", identity)
	}
}

func TestRegistryEvents_CancelAndAbandonScopedBySession(t *testing.T) {
	t.Parallel()

	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	reg := &SessionStateRegistry{now: func() time.Time { return now }}
	var (
		mu     sync.Mutex
		events []SessionEvent
	)
	reg.setEventSink(func(ev SessionEvent) {
		require.True(t, reg.mu.TryLock(), "registry mutex must not be held while emitting %s/%s", ev.Type, ev.Reason)
		reg.mu.Unlock()
		mu.Lock()
		events = append(events, ev)
		mu.Unlock()
	})

	const sharedReqID = "shared-req-1"

	require.True(t, reg.RecordDispatch("sess-a", sharedReqID, "default/pod-a", 50, attrprefix.PromptBlockHashes{}))
	require.True(t, reg.RecordDispatch("sess-b", sharedReqID, "default/pod-a", 50, attrprefix.PromptBlockHashes{}))

	mu.Lock()
	events = nil
	mu.Unlock()

	// Canceling sharedReqID on keyA must only transition and emit for keyA.
	reg.CancelInFlight("sess-a", sharedReqID)

	mu.Lock()
	cancelEvents := slicesCloneEvents(events)
	events = nil
	mu.Unlock()

	require.Len(t, cancelEvents, 1)
	assert.Equal(t, EventSessionStatusChanged, cancelEvents[0].Type)
	assert.Equal(t, ReasonRequestCanceled, cancelEvents[0].Reason)
	assert.Equal(t, "sess-a", cancelEvents[0].SessionID)
	assert.Equal(t, LifecycleStatusRunning, cancelEvents[0].PrevStatus)
	assert.Equal(t, LifecycleStatusIdle, cancelEvents[0].CurrStatus)

	stateB, ok := reg.Lookup("sess-b")
	require.True(t, ok)
	assert.Equal(t, LifecycleStatusRunning, stateB.Status)
	assert.Equal(t, int64(1), stateB.InFlightRequests)

	// Repeating CancelInFlight or AbandonRequest on keyA must be a no-op and emit nothing.
	reg.CancelInFlight("sess-a", sharedReqID)
	reg.AbandonRequest("sess-a", sharedReqID)
	mu.Lock()
	assert.Empty(t, events)
	mu.Unlock()

	// keyB remains Running until explicitly abandoned under keyB.
	reg.AbandonRequest("sess-b", sharedReqID)
	mu.Lock()
	abandonEvents := slicesCloneEvents(events)
	mu.Unlock()

	require.Len(t, abandonEvents, 1)
	assert.Equal(t, EventSessionStatusChanged, abandonEvents[0].Type)
	assert.Equal(t, ReasonRequestCanceled, abandonEvents[0].Reason)
	assert.Equal(t, "sess-b", abandonEvents[0].SessionID)
	assert.Equal(t, LifecycleStatusRunning, abandonEvents[0].PrevStatus)
	assert.Equal(t, LifecycleStatusIdle, abandonEvents[0].CurrStatus)
}

func slicesCloneEvents(in []SessionEvent) []SessionEvent {
	out := make([]SessionEvent, len(in))
	copy(out, in)
	return out
}

type countingPluginHandle struct {
	fwkplugin.Handle
	calls atomic.Int64
}

func (h *countingPluginHandle) GetAllPluginsWithNames() map[string]fwkplugin.Plugin {
	h.calls.Add(1)
	return h.Handle.GetAllPluginsWithNames()
}

func TestEventDispatcher_PanicRecoveryIsolatesSubscribers(t *testing.T) {
	t.Parallel()

	var (
		logMu    sync.Mutex
		logLines []string
	)
	logger := funcr.New(func(prefix, args string) {
		logMu.Lock()
		logLines = append(logLines, prefix+" "+args)
		logMu.Unlock()
	}, funcr.Options{Verbosity: 0})

	ctx, cancel := context.WithCancel(log.IntoContext(context.Background(), logger))
	defer cancel()

	handle := fwkplugin.NewEppHandle(ctx, nil)
	panicSub := &recordingSubscriber{
		typedName: fwkplugin.TypedName{Type: "panic-sub", Name: "a-panic"},
		onEvent: func(context.Context, SessionEvent) {
			panic("boom in subscriber")
		},
	}
	healthySub := &recordingSubscriber{
		typedName: fwkplugin.TypedName{Type: "healthy-sub", Name: "b-healthy"},
	}
	handle.AddPlugin("a-panic", panicSub)
	handle.AddPlugin("b-healthy", healthySub)

	dispatcher := newEventDispatcher(ctx, handle, 8, time.Second)
	dispatcher.onDrop = func(string) {}
	go dispatcher.run(ctx)

	dispatcher.enqueue(SessionEvent{
		Type:       EventSessionStatusChanged,
		Reason:     ReasonRequestDispatched,
		SessionID:  "s1",
		PrevStatus: LifecycleStatusNew,
		CurrStatus: LifecycleStatusRunning,
	})
	dispatcher.enqueue(SessionEvent{
		Type:       EventSessionStatusChanged,
		Reason:     ReasonResponseCompleted,
		SessionID:  "s1",
		PrevStatus: LifecycleStatusRunning,
		CurrStatus: LifecycleStatusIdle,
	})

	require.Eventually(t, func() bool {
		return len(healthySub.snapshot()) == 2
	}, 2*time.Second, 10*time.Millisecond)

	logMu.Lock()
	joined := fmt.Sprint(logLines)
	logMu.Unlock()
	assert.Contains(t, joined, "SessionEventSubscriber panicked")
	assert.Contains(t, joined, "boom in subscriber")
}

func TestEventDispatcher_CachesSubscribersAndDisablesSinkWhenEmpty(t *testing.T) {
	t.Parallel()

	t.Run("zero subscribers clears event sink after first event", func(t *testing.T) {
		t.Parallel()

		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()

		base := fwkplugin.NewEppHandle(ctx, nil, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
		handle := &countingPluginHandle{Handle: base}
		p := newTestProducerWithHandle(t, handle, `{"evictionTtlSeconds":0,"summaryRefreshSeconds":0}`)
		p.dispatcher.onDrop = func(string) {}

		require.True(t, p.registry.hasEventSink.Load())

		p.registry.RecordDispatch("s-empty", "req-1", "default/pod-a", 64, attrprefix.PromptBlockHashes{})

		require.Eventually(t, func() bool {
			return !p.registry.hasEventSink.Load()
		}, 2*time.Second, 10*time.Millisecond)

		p.registry.RecordResponse("s-empty", "req-1", true, TurnUsage{TotalTokens: 100}, ResponseSignal{})
		_, ok := p.Archive("s-empty")
		require.True(t, ok)

		assert.Equal(t, int64(1), handle.calls.Load())
	})

	t.Run("non-empty subscribers are discovered once and cached", func(t *testing.T) {
		t.Parallel()

		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()

		base := fwkplugin.NewEppHandle(ctx, nil, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
		handle := &countingPluginHandle{Handle: base}
		p := newTestProducerWithHandle(t, handle, `{"evictionTtlSeconds":0,"summaryRefreshSeconds":0}`)
		p.dispatcher.onDrop = func(string) {}

		sub := &recordingSubscriber{
			typedName: fwkplugin.TypedName{Type: "cached-sub", Name: "cached"},
		}
		handle.AddPlugin("cached", sub)

		p.registry.RecordDispatch("s-cached", "req-1", "default/pod-a", 64, attrprefix.PromptBlockHashes{})
		p.registry.RecordResponse("s-cached", "req-1", true, TurnUsage{TotalTokens: 100}, ResponseSignal{HasToolCalls: true})
		_, ok := p.TransitionStatus("s-cached", LifecycleStatusActing, LifecycleStatusIdle, ReasonToolCallTimeout)
		require.True(t, ok)
		_, ok = p.Archive("s-cached")
		require.True(t, ok)

		require.Eventually(t, func() bool {
			return len(sub.snapshot()) == 5
		}, 2*time.Second, 10*time.Millisecond)

		assert.Equal(t, int64(1), handle.calls.Load())
		assert.True(t, p.registry.hasEventSink.Load())
	})
}

// reentrancyDeadlockTimeout bounds waits on the asynchronous dispatcher
// goroutine. It only detects deadlock, so it is far above the time delivery
// takes under parallel -race load.
const reentrancyDeadlockTimeout = 30 * time.Second

func TestEventDispatcher_SubscriberReentrancyWithControlAPI(t *testing.T) {
	t.Parallel()

	t.Run("subscriber calls Lookup and Archive without deadlocking", func(t *testing.T) {
		t.Parallel()

		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()

		handle := fwkplugin.NewEppHandle(ctx, nil, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
		p := newTestProducerWithHandle(t, handle, `{"evictionTtlSeconds":0,"summaryRefreshSeconds":0}`)
		p.dispatcher.onDrop = func(string) {}

		var archived atomic.Bool
		archivedRecorded := make(chan struct{})
		sub := &recordingSubscriber{
			typedName: fwkplugin.TypedName{Type: "reentrant-sub", Name: "reentrant"},
			onEvent: func(_ context.Context, ev SessionEvent) {
				if ev.Type == EventSessionStatusChanged && ev.CurrStatus == LifecycleStatusActing {
					st, exists := p.Lookup(ev.SessionID)
					if exists && st.Status == LifecycleStatusActing {
						if updated, ok := p.Archive(ev.SessionID); ok {
							assert.Equal(t, LifecycleStatusArchived, updated.Status)
							archived.Store(true)
						}
					}
				}
			},
			afterRecord: func(ev SessionEvent) {
				if ev.CurrStatus == LifecycleStatusArchived {
					close(archivedRecorded)
				}
			},
		}
		handle.AddPlugin("reentrant", sub)

		p.registry.RecordDispatch("s-reentrant", "req-1", "default/pod-a", 64, attrprefix.PromptBlockHashes{})
		p.registry.RecordResponse("s-reentrant", "req-1", true, TurnUsage{TotalTokens: 100}, ResponseSignal{HasToolCalls: true})

		select {
		case <-archivedRecorded:
		case <-time.After(reentrancyDeadlockTimeout):
			t.Fatal("re-entrant Archive from a subscriber deadlocked the dispatcher")
		}

		require.True(t, archived.Load())
		events := sub.snapshot()
		require.Len(t, events, 4)
		last := events[len(events)-1]
		assert.Equal(t, ReasonHarnessArchived, last.Reason)
		assert.Equal(t, LifecycleStatusArchived, last.CurrStatus)
	})

	t.Run("reentrant Archive under full buffer drops event instead of deadlocking", func(t *testing.T) {
		t.Parallel()

		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()

		handle := fwkplugin.NewEppHandle(ctx, nil)
		reg := &SessionStateRegistry{}
		var dropped atomic.Int64
		dispatcher := newEventDispatcher(ctx, handle, 1, time.Second)
		dispatcher.onDrop = func(reason string) {
			if reason == dropReasonBufferFull {
				dropped.Add(1)
			}
		}

		var (
			archiveOK atomic.Bool
			subDone   = make(chan struct{})
			once      sync.Once
		)
		sub := &recordingSubscriber{
			typedName: fwkplugin.TypedName{Type: "full-buf-sub", Name: "full-buf"},
			onEvent: func(_ context.Context, ev SessionEvent) {
				once.Do(func() {
					defer close(subDone)
					// Fill the 1-slot buffer before calling Archive re-entrantly.
					dispatcher.enqueue(SessionEvent{Type: EventSessionStatusChanged, SessionID: "filler"})
					_, ok := reg.Archive(ev.SessionID)
					archiveOK.Store(ok)
				})
			},
		}
		handle.AddPlugin("full-buf", sub)

		// Reach Acting before attaching the sink so the subscriber's Archive
		// always sees an archivable session and the only event that can hit
		// the full buffer is the Archived one.
		reg.RecordDispatch("s-full", "req-1", "default/pod-a", 64, attrprefix.PromptBlockHashes{})
		reg.RecordResponse("s-full", "req-1", true, TurnUsage{TotalTokens: 100}, ResponseSignal{HasToolCalls: true})
		reg.setEventSink(dispatcher.enqueue)
		dispatcher.enqueue(SessionEvent{Type: EventSessionStatusChanged, SessionID: "s-full"})
		go dispatcher.run(ctx)

		select {
		case <-subDone:
		case <-time.After(reentrancyDeadlockTimeout):
			t.Fatal("re-entrant Archive deadlocked on full dispatcher buffer")
		}

		assert.True(t, archiveOK.Load())
		assert.Equal(t, int64(1), dropped.Load())
		st, exists := reg.Lookup("s-full")
		require.True(t, exists)
		assert.Equal(t, LifecycleStatusArchived, st.Status)
	})
}

// Removing an endpoint with more sessions than the event buffer holds queues
// at most a buffer of events and counts the rest as dropped.
func TestRegistryEvents_EndpointRemovalIsBounded(t *testing.T) {
	const extra = 10
	r := &SessionStateRegistry{}
	for i := range defaultEventBufferSize + extra {
		id := fmt.Sprintf("s%d", i)
		require.True(t, r.RecordDispatch(id, "req-"+id, "default/pod-a", 10, attrprefix.PromptBlockHashes{}))
	}
	var delivered int
	r.setEventSink(func(ev SessionEvent) {
		assert.Equal(t, ReasonEndpointRemoved, ev.Reason)
		delivered++
	})

	before := testutil.ToFloat64(sessionEventsDroppedTotal.WithLabelValues(dropReasonBufferFull))
	require.True(t, r.UnregisterEndpoint("default/pod-a", nil))
	dropped := testutil.ToFloat64(sessionEventsDroppedTotal.WithLabelValues(dropReasonBufferFull)) - before

	assert.Equal(t, defaultEventBufferSize, delivered)
	assert.Equal(t, float64(extra), dropped)
	state, ok := r.Lookup("s0")
	require.True(t, ok)
	assert.Empty(t, state.Endpoint, "a dropped event does not skip the unbinding itself")
}
