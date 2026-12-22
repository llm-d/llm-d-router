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

package thunderagent

import (
	"context"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/sessionstate"
)

// When a paused session's pod leaves the pool, its pause clears without
// incrementing resumes, and its new reservation on a replacement pod accounts
// for its room and pins Score before PreRequest runs.
func TestPausedSessionClearedWithoutResumeWhenPodLeaves(t *testing.T) {
	l := newTestLedger(testConfig())
	podA := l.pod("pod-a", 0, 0)
	podB := l.pod("pod-b", 0, 0)
	l.seed("s1", "pod-a", 500)
	l.pause("s1")
	l.prime(podA)
	require.True(t, l.isPaused("s1"))

	l.removePod("pod-a")
	l.prime(podB)

	// s1 had TurnsTaken=1 on pod-a; now unbound, Pick treats it as new onto pod-b.
	q1 := l.makeQueue("s1", l.now(), 800)
	require.Equal(t, q1, pick(t, l.agent, q1))
	require.False(t, l.isPaused("s1"))
	require.Equal(t, float64(0), testutil.ToFloat64(l.agent.metrics.resumes))
	require.Equal(t, float64(500), l.endpointTokens("pod-b"))

	// A second newcomer requiring 600 tokens holds while s1's unbound reservation
	// holds 500 of pod-b's 1000 capacity.
	q2 := l.makeQueue("s2", l.now(), 2400)
	require.Nil(t, pick(t, l.agent, q2))

	// Score pins s1 to pod-b via the unbound reservation even with Endpoint="".
	schedB, schedC := schedEndpoint("pod-b"), schedEndpoint("pod-c")
	scores := l.agent.Score(context.Background(), l.request("s1", 800), []fwksched.Endpoint{schedB, schedC})
	require.Equal(t, 1.0, scores[schedB])
	require.Equal(t, 0.0, scores[schedC])

	// Completing the turn on pod-b advances TurnsTaken so snapshot ignores the
	// superseded reservation, and the next Saturation call prunes it from local state.
	l.runTurn("s1", "pod-b", 800, 520)
	require.Equal(t, float64(520), l.endpointTokens("pod-b"))
	l.saturate()
	l.agent.mu.Lock()
	require.Empty(t, l.agent.local)
	l.agent.mu.Unlock()
}

// Saturation prunes expired reservations, superseded pause state, and stale
// endpoint entries without counting false resumes.
func TestSaturationPrunesStaleLocalAndEndpoints(t *testing.T) {
	l := newTestLedger(testConfig())
	podA := l.pod("pod-a", 0, 0)
	l.seed("s-idle", "pod-a", 100)
	l.seed("s-paused", "pod-a", 200)
	l.pause("s-paused")
	l.prime(podA)

	// Create a reservation for s-new on pod-a.
	qNew := l.makeQueue("s-new", l.now(), 400)
	require.Equal(t, qNew, pick(t, l.agent, qNew))

	// Halfway through reservationTTL, both the pause overlay and reservation remain.
	l.step(reservationTTL / 2)
	l.saturate()
	l.agent.mu.Lock()
	require.Len(t, l.agent.local, 2)
	l.agent.mu.Unlock()

	// Past reservationTTL (while Saturation keeps pod-a fresh), s-new's
	// unconfirmed reservation drops and s-paused remains.
	l.step(reservationTTL)
	l.prime(podA)
	l.saturate()
	l.agent.mu.Lock()
	require.Len(t, l.agent.local, 1)
	_, hasPaused := l.agent.local["s-paused"]
	require.True(t, hasPaused)
	l.agent.mu.Unlock()

	// When s-paused dispatches on its live pod (advancing TurnsTaken), Saturation
	// clears the pause overlay and counts the resume once.
	l.runTurn("s-paused", "pod-a", 400, 250)
	l.saturate()
	require.Equal(t, float64(1), testutil.ToFloat64(l.agent.metrics.resumes))
	l.saturate()
	require.Equal(t, float64(1), testutil.ToFloat64(l.agent.metrics.resumes))
	l.agent.mu.Lock()
	require.Empty(t, l.agent.local)
	l.agent.mu.Unlock()

	// Past endpointStaleAfter without a refresh of its stage, a staged Saturation call drops pod-a.
	l.step(endpointStaleAfter + time.Second)
	l.expireStale()
	l.agent.mu.Lock()
	require.Empty(t, l.agent.endpoints)
	l.agent.mu.Unlock()
}

// snapshot aggregates running, idle, and paused counts plus working sets
// including active reservations.
func TestSnapshotCountsAndWorkingSet(t *testing.T) {
	l := newTestLedger(testConfig())
	podA := l.pod("pod-a", 0, 0)
	podB := l.pod("pod-b", 16, 100) // 1600 capacity

	l.startTurn("s-run", "pod-a", 800) // 200 in-flight
	l.seed("s-idle", "pod-a", 300)
	l.seed("s-paused", "pod-a", 400)
	l.pause("s-paused")
	l.seed("s-b", "pod-b", 200)
	l.prime(podA, podB)

	// Reserve a new 100-token session onto pod-b (most free room: 1400 vs 500).
	qNew := l.makeQueue("s-new", l.now(), 400)
	require.Equal(t, qNew, pick(t, l.agent, qNew))

	snap := l.agent.snapshot()
	require.Equal(t, 1, snap.running)
	require.Equal(t, 2, snap.idle)
	require.Equal(t, 1, snap.paused)
	require.Equal(t, endpointSnapshot{workingSet: 500, capacity: 1000}, snap.endpoints["default/pod-a"])
	require.Equal(t, endpointSnapshot{workingSet: 300, capacity: 1600}, snap.endpoints["default/pod-b"])
}

// reclaimableLocked skips sessions that have never finished a turn, hold no
// KV, are in-flight, pending in any queue, paused, reserved, queued in the
// evaluated band, or still inside idleGracePeriod.
func TestReclaimableGuards(t *testing.T) {
	l := newTestLedger(testConfig())
	now := l.now()
	idlePast := now.Add(-l.agent.idleGracePeriod - time.Second)
	withinGrace := now.Add(-l.agent.idleGracePeriod + time.Second)

	base := sessionstate.SessionState{
		SessionID:      "s1",
		Endpoint:       "default/pod-a",
		TurnsTaken:     1,
		ContextTokens:  100,
		LastResponseAt: idlePast,
	}
	require.True(t, l.agent.reclaimableLocked(base, nil, now, nil))
	require.False(t, l.agent.reclaimableLocked(base, nil, now, map[string]*candidate{"s1": {}}))

	zeroTurns := base
	zeroTurns.TurnsTaken = 0
	require.False(t, l.agent.reclaimableLocked(zeroTurns, nil, now, nil))

	inFlight := base
	inFlight.InFlightRequests = 1
	require.False(t, l.agent.reclaimableLocked(inFlight, nil, now, nil))

	pending := base
	pending.PendingRequests = 1
	require.False(t, l.agent.reclaimableLocked(pending, nil, now, nil))

	recent := base
	recent.LastResponseAt = withinGrace
	require.False(t, l.agent.reclaimableLocked(recent, nil, now, nil))

	pausedOverlay := &localSession{paused: true, pausedAtTurns: 1}
	require.False(t, l.agent.reclaimableLocked(base, pausedOverlay, now, nil))

	reservedOverlay := &localSession{reservedUntil: now.Add(time.Second), reservedAtTurns: 1}
	require.False(t, l.agent.reclaimableLocked(base, reservedOverlay, now, nil))

	abortedFirstTurn := sessionstate.SessionState{
		SessionID:  "s-aborted",
		Endpoint:   "default/pod-a",
		TurnsTaken: 1,
	}
	require.False(t, l.agent.reclaimableLocked(abortedFirstTurn, nil, now, nil))
}

// Saturation with a bare Endpoint (no EndpointSessions attribute attached yet)
// still enters the pool view and enforces capacity in Pick, matching snapshot().
func TestBareEndpointEnforcesCapacity(t *testing.T) {
	l := newTestLedger(testConfig())
	barePod := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID: types.NamespacedName{Namespace: "default", Name: "pod-bare"},
	}, &fwkdl.Metrics{CacheBlockSize: 16, CacheNumBlocks: 50}) // 800 token capacity
	l.prime(barePod)

	fits := l.makeQueue("s-fit", l.now(), 2000) // 500 tokens <= 800 capacity
	require.Equal(t, fits, pick(t, l.agent, fits))
	require.Equal(t, float64(500), l.endpointTokens("pod-bare"))

	secondTooBig := l.makeQueue("s-other", l.now(), 1600) // 400 tokens > 300 remaining room
	require.Nil(t, pick(t, l.agent, secondTooBig))

	secondFits := l.makeQueue("s-small", l.now(), 800) // 200 tokens <= 300 remaining room
	require.Equal(t, secondFits, pick(t, l.agent, secondFits))
	require.Equal(t, float64(700), l.endpointTokens("pod-bare"))
}

// Score (which passes nil pods) preserves a live reservation, while Saturation
// clears reservations immediately once the last pod leaves the pool.
func TestSaturationClearsReservationWhenLastPodLeaves(t *testing.T) {
	l := newTestLedger(testConfig())
	podOnly := l.pod("pod-only", 0, 0)
	l.prime(podOnly)

	qNew := l.makeQueue("s-new", l.now(), 400)
	require.Equal(t, qNew, pick(t, l.agent, qNew))

	schedOnly, schedB := schedEndpoint("pod-only"), schedEndpoint("pod-b")
	scores := l.agent.Score(context.Background(), l.request("s-new", 400), []fwksched.Endpoint{schedOnly, schedB})
	require.Equal(t, 1.0, scores[schedOnly])
	require.Equal(t, 0.0, scores[schedB])

	l.removePod("pod-only")
	l.prime()

	l.agent.mu.Lock()
	require.Empty(t, l.agent.local)
	l.agent.mu.Unlock()

	require.Nil(t, l.agent.Score(context.Background(), l.request("s-new", 400), []fwksched.Endpoint{schedOnly, schedB}))
}

// Removing an endpoint from the pool clears paused overlays in snapshot/local
// (even if a request-header state snapshot still carries the departed pod) and
// does not count a resume when the session re-enters on another pod.
func TestRemoveEndpointClearsPaused(t *testing.T) {
	l := newTestLedger(testConfig())
	podA := l.pod("pod-a", 0, 0)
	podB := l.pod("pod-b", 0, 0)
	l.seed("s1", "pod-a", 300)
	l.seed("s2", "pod-a", 300)
	l.pause("s1")
	l.pause("s2")
	l.prime(podA, podB)
	require.Equal(t, 2, l.agent.snapshot().paused)

	// Capture a stale candidate snapshot for s2 before pod-a is removed.
	staleCand := map[string]*candidate{
		"s2": {
			id:       "s2",
			hasState: true,
			state:    *l.sessions["s2"],
		},
	}

	// Even before Saturation removes pod-a from a.endpoints, unbinding s1/s2 in
	// sessionstate clears paused state and bound reservations despite stale candState.
	l.agent.mu.Lock()
	l.agent.local["s1"].reservedEndpoint = "default/pod-a"
	l.agent.local["s1"].reservedTokens = 300
	l.agent.local["s1"].reservedUntil = l.now().Add(reservationTTL)
	l.agent.local["s1"].reservedAtTurns = 1
	l.agent.mu.Unlock()
	l.sessions["s1"].Endpoint = ""
	l.sessions["s2"].Endpoint = ""

	l.agent.mu.Lock()
	require.Zero(t, l.agent.refreshLocalLocked(staleCand, l.now()))
	require.Empty(t, l.agent.local)
	l.agent.mu.Unlock()

	l.removePod("pod-a")
	l.prime(podB)

	snap := l.agent.snapshot()
	require.Equal(t, 0, snap.paused)
	require.False(t, l.isPaused("s1"))
	require.False(t, l.isPaused("s2"))

	q1 := l.makeQueue("s1", l.now(), 800)
	require.Equal(t, q1, pick(t, l.agent, q1))
	require.Equal(t, float64(0), testutil.ToFloat64(l.agent.metrics.resumes))
}

// snapshot must not mutate a.local and must preserve live bound reservations
// on bare endpoints or endpoints temporarily past endpointStaleAfter.
func TestSnapshotDoesNotMutateLocalReservations(t *testing.T) {
	l := newTestLedger(testConfig())
	barePod := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID: types.NamespacedName{Namespace: "default", Name: "pod-bare"},
	}, &fwkdl.Metrics{CacheBlockSize: 16, CacheNumBlocks: 100}) // 1600 capacity
	podB := l.pod("pod-b", 0, 0)
	l.seed("s-bound-b", "pod-b", 300)
	l.prime(barePod, podB)

	// Seed a reservation on barePod (unbound until EndpointSessions exists) and
	// a bound reservation on pod-b.
	l.agent.mu.Lock()
	l.agent.local["s-bound-bare"] = &localSession{
		reservedEndpoint: "default/pod-bare",
		reservedTokens:   450,
		reservedUntil:    l.now().Add(reservationTTL),
		reservedAtTurns:  1,
		reservedUnbound:  true,
	}
	l.agent.local["s-bound-b"] = &localSession{
		endpointHint:     "default/pod-b",
		reservedEndpoint: "default/pod-b",
		reservedTokens:   500,
		reservedUntil:    l.now().Add(reservationTTL),
		reservedAtTurns:  1,
	}
	l.agent.mu.Unlock()

	// Snapshot sees the bare pod reservation without deleting either entry.
	snap := l.agent.snapshot()
	require.Equal(t, float64(450), snap.endpoints["default/pod-bare"].workingSet)
	require.Equal(t, float64(500), snap.endpoints["default/pod-b"].workingSet)
	l.agent.mu.Lock()
	require.Len(t, l.agent.local, 2)
	l.agent.mu.Unlock()

	// When pod-b becomes transiently stale, snapshot omits it without deleting s-bound-b.
	l.step(endpointStaleAfter + time.Second)
	snap = l.agent.snapshot()
	require.NotContains(t, snap.endpoints, "default/pod-b")
	l.agent.mu.Lock()
	require.Contains(t, l.agent.local, "s-bound-b")
	l.agent.mu.Unlock()
}
