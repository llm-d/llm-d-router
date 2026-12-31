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
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
)

func seedSessionInStatus(t *testing.T, reg *SessionStateRegistry, identity string, status LifecycleStatus, endpoint string) {
	t.Helper()
	switch status {
	case LifecycleStatusNew:
		reg.GetState(identity)
	case LifecycleStatusRunning:
		reg.RecordDispatch(identity, "req-seed-running", endpoint, 100, attrprefix.PromptBlockHashes{})
	case LifecycleStatusActing:
		reg.RecordDispatch(identity, "req-seed-acting", endpoint, 100, attrprefix.PromptBlockHashes{})
		reg.RecordResponse(identity, "req-seed-acting", true, TurnUsage{InputTokens: 100, OutputTokens: 20, TotalTokens: 120}, ResponseSignal{HasToolCalls: true})
	case LifecycleStatusIdle:
		reg.RecordDispatch(identity, "req-seed-idle", endpoint, 100, attrprefix.PromptBlockHashes{})
		reg.RecordResponse(identity, "req-seed-idle", true, TurnUsage{InputTokens: 100, OutputTokens: 20, TotalTokens: 120}, ResponseSignal{})
	case LifecycleStatusArchived:
		reg.RecordDispatch(identity, "req-seed-archived", endpoint, 100, attrprefix.PromptBlockHashes{})
		reg.RecordResponse(identity, "req-seed-archived", true, TurnUsage{InputTokens: 100, OutputTokens: 20, TotalTokens: 120}, ResponseSignal{})
		_, ok := reg.Archive(identity)
		require.True(t, ok)
	default:
		t.Fatalf("unsupported seed status %q", status)
	}
	got, ok := reg.Lookup(identity)
	require.True(t, ok)
	require.Equal(t, status, got.Status)
}

func TestTransitionStatus_StateTable(t *testing.T) {
	t.Parallel()

	allStatuses := []LifecycleStatus{
		LifecycleStatusNew,
		LifecycleStatusRunning,
		LifecycleStatusActing,
		LifecycleStatusIdle,
		LifecycleStatusArchived,
	}

	legalPairs := map[[2]LifecycleStatus]bool{
		{LifecycleStatusActing, LifecycleStatusIdle}:     true,
		{LifecycleStatusActing, LifecycleStatusArchived}: true,
		{LifecycleStatusIdle, LifecycleStatusArchived}:   true,
	}

	for _, from := range allStatuses {
		for _, to := range allStatuses {
			wantLegal := legalPairs[[2]LifecycleStatus{from, to}]
			t.Run(fmt.Sprintf("%s_to_%s", from, to), func(t *testing.T) {
				t.Parallel()

				assert.Equal(t, wantLegal, IsLegalControlTransition(from, to))

				now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
				reg := &SessionStateRegistry{now: func() time.Time { return now }}
				seedSessionInStatus(t, reg, "sess-1", from, "default/pod-a")
				before, ok := reg.Lookup("sess-1")
				require.True(t, ok)

				now = now.Add(15 * time.Second)
				got, transitioned := reg.TransitionStatus("sess-1", from, to, ReasonToolCallTimeout)
				assert.Equal(t, wantLegal, transitioned)

				if wantLegal {
					assert.Equal(t, to, got.Status)
					assert.Equal(t, now, got.LastStateChangeAt)
					stored, exists := reg.Lookup("sess-1")
					require.True(t, exists)
					assert.Equal(t, to, stored.Status)
					assert.Equal(t, now, stored.LastStateChangeAt)
				} else {
					assert.Equal(t, from, got.Status)
					assert.Equal(t, before.LastStateChangeAt, got.LastStateChangeAt)
					stored, exists := reg.Lookup("sess-1")
					require.True(t, exists)
					assert.Equal(t, from, stored.Status)
					assert.Equal(t, before.LastStateChangeAt, stored.LastStateChangeAt)
				}
			})
		}
	}
}

func TestTransitionStatus_PreconditionsAndSessionIsolation(t *testing.T) {
	t.Parallel()

	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	reg := &SessionStateRegistry{now: func() time.Time { return now }}
	seedSessionInStatus(t, reg, "session-a", LifecycleStatusActing, "default/pod-a")
	seedSessionInStatus(t, reg, "session-b", LifecycleStatusActing, "default/pod-a")

	// Empty session ID and unknown session fail cleanly.
	got, ok := reg.TransitionStatus("", LifecycleStatusActing, LifecycleStatusIdle, ReasonToolCallTimeout)
	assert.False(t, ok)
	assert.Empty(t, got.SessionID)

	got, ok = reg.TransitionStatus("missing", LifecycleStatusActing, LifecycleStatusIdle, ReasonToolCallTimeout)
	assert.False(t, ok)
	assert.Empty(t, got.SessionID)

	// Unknown target or expected status fails cleanly.
	got, ok = reg.TransitionStatus("session-a", LifecycleStatusActing, LifecycleStatus("bogus"), ReasonToolCallTimeout)
	assert.False(t, ok)
	assert.Equal(t, LifecycleStatusActing, got.Status)

	// Expected status mismatch returns current state without mutating.
	got, ok = reg.TransitionStatus("session-a", LifecycleStatusIdle, LifecycleStatusArchived, ReasonInactivityTimeout)
	assert.False(t, ok)
	assert.Equal(t, LifecycleStatusActing, got.Status)

	// Transitioning session-a leaves session-b untouched.
	now = now.Add(5 * time.Second)
	got, ok = reg.TransitionStatus("session-a", LifecycleStatusActing, LifecycleStatusIdle, ReasonToolCallTimeout)
	require.True(t, ok)
	assert.Equal(t, LifecycleStatusIdle, got.Status)

	stateB, exists := reg.Lookup("session-b")
	require.True(t, exists)
	assert.Equal(t, LifecycleStatusActing, stateB.Status)

	// Dispatching a new turn on session-a blocks subsequent CAS transitions.
	reg.RecordDispatch("session-a", "req-2", "default/pod-a", 50, attrprefix.PromptBlockHashes{})
	got, ok = reg.TransitionStatus("session-a", LifecycleStatusIdle, LifecycleStatusArchived, ReasonInactivityTimeout)
	assert.False(t, ok)
	assert.Equal(t, LifecycleStatusRunning, got.Status)
	assert.Equal(t, int64(1), got.InFlightRequests)

	// A pending turn observed at RequestHeader (waiting in flow control) also
	// blocks CAS transitions and Archive until released.
	reg.observe("session-b", "req-pending-b")
	got, ok = reg.TransitionStatus("session-b", LifecycleStatusActing, LifecycleStatusIdle, ReasonToolCallTimeout)
	assert.False(t, ok)
	assert.Equal(t, LifecycleStatusActing, got.Status)

	got, ok = reg.Archive("session-b")
	assert.False(t, ok)
	assert.Equal(t, LifecycleStatusActing, got.Status)

	got, ok = reg.TransferEndpointFootprint("session-b", "default/pod-a", "default/pod-b", true, ReasonLoadRebalance)
	assert.False(t, ok)
	assert.Equal(t, "default/pod-a", got.Endpoint)

	reg.ReleasePending("req-pending-b")
	got, ok = reg.TransitionStatus("session-b", LifecycleStatusActing, LifecycleStatusIdle, ReasonToolCallTimeout)
	require.True(t, ok)
	assert.Equal(t, LifecycleStatusIdle, got.Status)
}

func TestArchive(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name        string
		seedStatus  LifecycleStatus
		wantArchive bool
		wantStatus  LifecycleStatus
	}{
		{name: "new fails", seedStatus: LifecycleStatusNew, wantArchive: false, wantStatus: LifecycleStatusNew},
		{name: "running fails", seedStatus: LifecycleStatusRunning, wantArchive: false, wantStatus: LifecycleStatusRunning},
		{name: "acting succeeds", seedStatus: LifecycleStatusActing, wantArchive: true, wantStatus: LifecycleStatusArchived},
		{name: "idle succeeds", seedStatus: LifecycleStatusIdle, wantArchive: true, wantStatus: LifecycleStatusArchived},
		{name: "already archived fails", seedStatus: LifecycleStatusArchived, wantArchive: false, wantStatus: LifecycleStatusArchived},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
			reg := &SessionStateRegistry{now: func() time.Time { return now }}
			seedSessionInStatus(t, reg, "s1", tc.seedStatus, "default/pod-a")

			now = now.Add(10 * time.Second)
			got, ok := reg.Archive("s1")
			assert.Equal(t, tc.wantArchive, ok)
			assert.Equal(t, tc.wantStatus, got.Status)
			if tc.wantArchive {
				assert.Equal(t, now, got.LastStateChangeAt)
			}
		})
	}

	reg := &SessionStateRegistry{}
	got, ok := reg.Archive("")
	assert.False(t, ok)
	assert.Empty(t, got.SessionID)

	got, ok = reg.Archive("missing")
	assert.False(t, ok)
	assert.Empty(t, got.SessionID)
}

func TestTransferEndpointFootprint(t *testing.T) {
	t.Parallel()

	t.Run("eager move removes source, updates endpoint bucket, and remaps LastCompletionEndpoint", func(t *testing.T) {
		t.Parallel()
		reg := &SessionStateRegistry{}
		epA := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-a"}}, nil)
		epB := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-b"}}, nil)
		viewA := reg.RegisterEndpoint("default/pod-a", epA)
		viewB := reg.RegisterEndpoint("default/pod-b", epB)

		hashes := attrprefix.PromptBlockHashes{
			ProducerName:    "approx-prefix-cache-producer",
			BlockSizeTokens: 16,
			Hashes:          []uint64{101, 102},
		}
		reg.RecordDispatch("sess-1", "req-1", "default/pod-a", 100, hashes)
		reg.RecordResponse("sess-1", "req-1", true, TurnUsage{InputTokens: 100, OutputTokens: 20, TotalTokens: 120}, ResponseSignal{})
		require.Equal(t, int64(120), viewA.TotalContextTokens())
		require.Equal(t, int64(0), viewB.TotalContextTokens())

		got, ok := reg.TransferEndpointFootprint("sess-1", "default/pod-a", "default/pod-b", true, ReasonLoadRebalance)
		require.True(t, ok)
		assert.Equal(t, "default/pod-b", got.Endpoint)
		assert.Equal(t, "default/pod-b", got.LastCompletionEndpoint)
		assert.Equal(t, []string{"default/pod-b"}, got.VisitedEndpoints)

		peeker := &stubPrefixPeeker{
			blockSize: 16,
			held: map[string]map[uint64]struct{}{
				"default/pod-b": {101: {}, 102: {}},
			},
		}
		resolve := func(string) attrprefix.PrefixCachePeeker { return peeker }
		estA := EstimateSessionEndpointResidency(got, "default/pod-a", resolve)
		estB := EstimateSessionEndpointResidency(got, "default/pod-b", resolve)
		assert.Zero(t, estA.ResidentTokens)
		assert.Equal(t, int64(2*16+20), estB.ResidentTokens)

		_, onA := viewA.Session("sess-1")
		assert.False(t, onA)
		assert.Equal(t, int64(0), viewA.TotalContextTokens())

		stateOnB, onB := viewB.Session("sess-1")
		require.True(t, onB)
		assert.Equal(t, "default/pod-b", stateOnB.Endpoint)
		assert.Equal(t, "default/pod-b", stateOnB.LastCompletionEndpoint)
		assert.Equal(t, int64(120), viewB.TotalContextTokens())
	})

	t.Run("lazy migration keeps source and adds target to visited endpoints", func(t *testing.T) {
		t.Parallel()
		reg := &SessionStateRegistry{}
		seedSessionInStatus(t, reg, "sess-1", LifecycleStatusActing, "default/pod-a")

		got, ok := reg.TransferEndpointFootprint("sess-1", "default/pod-a", "default/pod-b", false, ReasonLazyMigration)
		require.True(t, ok)
		assert.Equal(t, "default/pod-a", got.Endpoint)
		assert.Equal(t, []string{"default/pod-a", "default/pod-b"}, got.VisitedEndpoints)
	})

	t.Run("transferring non-primary visited endpoint keeps primary binding", func(t *testing.T) {
		t.Parallel()
		reg := &SessionStateRegistry{}
		reg.RecordDispatch("sess-1", "r1", "default/pod-a", 100, attrprefix.PromptBlockHashes{})
		reg.RecordResponse("sess-1", "r1", true, TurnUsage{TotalTokens: 120}, ResponseSignal{})
		reg.RecordDispatch("sess-1", "r2", "default/pod-c", 150, attrprefix.PromptBlockHashes{})
		reg.RecordResponse("sess-1", "r2", true, TurnUsage{TotalTokens: 180}, ResponseSignal{})

		got, ok := reg.TransferEndpointFootprint("sess-1", "default/pod-a", "default/pod-b", true, ReasonLoadRebalance)
		require.True(t, ok)
		assert.Equal(t, "default/pod-c", got.Endpoint)
		assert.Equal(t, []string{"default/pod-b", "default/pod-c"}, got.VisitedEndpoints)
	})

	t.Run("rejects invalid inputs, running sessions, missing source, and unregistered target", func(t *testing.T) {
		t.Parallel()
		reg := &SessionStateRegistry{}
		epA := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-a"}}, nil)
		reg.RegisterEndpoint("default/pod-a", epA)

		seedSessionInStatus(t, reg, "running", LifecycleStatusRunning, "default/pod-a")

		seedSessionInStatus(t, reg, "idle", LifecycleStatusIdle, "default/pod-a")

		// Empty / identical arguments.
		_, ok := reg.TransferEndpointFootprint("", "default/pod-a", "default/pod-b", true, ReasonLoadRebalance)
		assert.False(t, ok)
		_, ok = reg.TransferEndpointFootprint("idle", "", "default/pod-b", true, ReasonLoadRebalance)
		assert.False(t, ok)
		_, ok = reg.TransferEndpointFootprint("idle", "default/pod-a", "", true, ReasonLoadRebalance)
		assert.False(t, ok)
		_, ok = reg.TransferEndpointFootprint("idle", "default/pod-a", "default/pod-a", true, ReasonLoadRebalance)
		assert.False(t, ok)
		_, ok = reg.TransferEndpointFootprint("unknown", "default/pod-a", "default/pod-b", true, ReasonLoadRebalance)
		assert.False(t, ok)

		// Running session rejected.
		got, ok := reg.TransferEndpointFootprint("running", "default/pod-a", "default/pod-b", true, ReasonLoadRebalance)
		assert.False(t, ok)
		assert.Equal(t, LifecycleStatusRunning, got.Status)

		// Source endpoint not present on session rejected.
		got, ok = reg.TransferEndpointFootprint("idle", "default/pod-other", "default/pod-a", true, ReasonLoadRebalance)
		assert.False(t, ok)
		assert.Equal(t, "default/pod-a", got.Endpoint)

		// Unregistered target endpoint rejected when endpoint tracking is enabled.
		got, ok = reg.TransferEndpointFootprint("idle", "default/pod-a", "default/pod-unregistered", true, ReasonLoadRebalance)
		assert.False(t, ok)
		assert.Equal(t, "default/pod-a", got.Endpoint)
		assert.Equal(t, []string{"default/pod-a"}, got.VisitedEndpoints)
	})
}

func TestForEachSessionAndEndpointSession_LockFreeReentrancy(t *testing.T) {
	t.Parallel()

	reg := &SessionStateRegistry{}
	seedSessionInStatus(t, reg, "s1", LifecycleStatusActing, "default/pod-a")
	seedSessionInStatus(t, reg, "s2", LifecycleStatusIdle, "default/pod-b")
	// Add pod-a to k2's visited endpoints via lazy transfer.
	_, ok := reg.TransferEndpointFootprint("s2", "default/pod-b", "default/pod-a", false, ReasonLazyMigration)
	require.True(t, ok)

	// Nil callbacks are safe no-ops.
	reg.ForEachSession(nil)
	reg.ForEachEndpointSession("default/pod-a", nil)
	reg.ForEachEndpointSession("", func(string, SessionState) bool {
		t.Fatal("empty endpoint should not invoke callback")
		return true
	})

	// Callback may call TransitionStatus and Lookup without deadlocking, and
	// mutating yielded slices does not affect stored registry state.
	seen := make(map[string]LifecycleStatus)
	reg.ForEachSession(func(identity string, state SessionState) bool {
		seen[identity] = state.Status
		if len(state.VisitedEndpoints) > 0 {
			state.VisitedEndpoints[0] = "mutated"
		}
		if state.Status == LifecycleStatusActing {
			updated, transitioned := reg.TransitionStatus(identity, LifecycleStatusActing, LifecycleStatusIdle, ReasonToolCallTimeout)
			require.True(t, transitioned)
			assert.Equal(t, LifecycleStatusIdle, updated.Status)
		}
		stored, exists := reg.Lookup(identity)
		assert.True(t, exists)
		assert.NotContains(t, stored.VisitedEndpoints, "mutated")
		return true
	})
	assert.Equal(t, map[string]LifecycleStatus{
		"s1": LifecycleStatusActing,
		"s2": LifecycleStatusIdle,
	}, seen)

	// Early stop works.
	count := 0
	reg.ForEachSession(func(string, SessionState) bool {
		count++
		return false
	})
	assert.Equal(t, 1, count)

	// ForEachEndpointSession finds both primary (k1) and visited (k2) on pod-a.
	onPodA := make(map[string]bool)
	reg.ForEachEndpointSession("default/pod-a", func(identity string, _ SessionState) bool {
		onPodA[identity] = true
		_, exists := reg.Lookup(identity)
		assert.True(t, exists)
		return true
	})
	assert.Equal(t, map[string]bool{"s1": true, "s2": true}, onPodA)
}

func TestProducer_SessionControlAPIDelegation(t *testing.T) {
	t.Parallel()

	p := newTestProducerWithHandle(t, nil, `{"evictionTtlSeconds":0,"summaryRefreshSeconds":0}`)
	seedSessionInStatus(t, &p.registry, "sess-1", LifecycleStatusActing, "default/pod-a")

	var writer SessionWriter = p
	var ctrl SessionControlAPI = p

	got, ok := writer.TransitionStatus("sess-1", LifecycleStatusActing, LifecycleStatusIdle, ReasonToolCallTimeout)
	require.True(t, ok)
	assert.Equal(t, LifecycleStatusIdle, got.Status)

	got, ok = writer.TransferEndpointFootprint("sess-1", "default/pod-a", "default/pod-b", true, ReasonLoadRebalance)
	require.True(t, ok)
	assert.Equal(t, "default/pod-b", got.Endpoint)

	got, ok = writer.Archive("sess-1")
	require.True(t, ok)
	assert.Equal(t, LifecycleStatusArchived, got.Status)

	var found bool
	ctrl.ForEachEndpointSession("default/pod-b", func(k string, state SessionState) bool {
		if k == "sess-1" && state.Status == LifecycleStatusArchived {
			found = true
		}
		return true
	})
	assert.True(t, found)
}

func TestControlWrites_ConcurrentWithDispatchAndResponse(t *testing.T) {
	t.Parallel()

	reg := &SessionStateRegistry{}
	seedSessionInStatus(t, reg, "sess-race", LifecycleStatusIdle, "default/pod-a")

	const iterations = 200
	var wg sync.WaitGroup
	wg.Add(4)

	// Synchronous request path loop.
	go func() {
		defer wg.Done()
		for i := range iterations {
			reqID := fmt.Sprintf("req-%d", i)
			reg.RecordDispatch("sess-race", reqID, "default/pod-a", 64, attrprefix.PromptBlockHashes{})
			state, ok := reg.Lookup("sess-race")
			assert.True(t, ok)
			if state.InFlightRequests > 0 {
				assert.Equal(t, LifecycleStatusRunning, state.Status)
			}
			reg.RecordResponse("sess-race", reqID, true, TurnUsage{TotalTokens: 128}, ResponseSignal{HasToolCalls: i%2 == 0})
		}
	}()

	// Async status transitions racing with request path.
	go func() {
		defer wg.Done()
		for range iterations {
			if st, ok := reg.TransitionStatus("sess-race", LifecycleStatusActing, LifecycleStatusIdle, ReasonToolCallTimeout); ok {
				assert.Zero(t, st.InFlightRequests)
				assert.Equal(t, LifecycleStatusIdle, st.Status)
			}
			if st, ok := reg.Archive("sess-race"); ok {
				assert.Zero(t, st.InFlightRequests)
				assert.Equal(t, LifecycleStatusArchived, st.Status)
			}
		}
	}()

	// Async footprint transfers racing with request path.
	go func() {
		defer wg.Done()
		for i := range iterations {
			src, dst := "default/pod-a", "default/pod-b"
			if i%2 == 1 {
				src, dst = dst, src
			}
			if st, ok := reg.TransferEndpointFootprint("sess-race", src, dst, false, ReasonLazyMigration); ok {
				assert.Zero(t, st.InFlightRequests)
			}
		}
	}()

	// Snapshot iterators racing with writers.
	go func() {
		defer wg.Done()
		for range iterations {
			reg.ForEachSession(func(_ string, state SessionState) bool {
				if state.InFlightRequests > 0 {
					assert.Equal(t, LifecycleStatusRunning, state.Status)
				}
				return true
			})
			reg.ForEachEndpointSession("default/pod-a", func(_ string, _ SessionState) bool {
				return true
			})
		}
	}()

	wg.Wait()
}
