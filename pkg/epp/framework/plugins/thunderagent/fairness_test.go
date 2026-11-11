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
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// A new session is admitted only when a pod has room for its estimate.
func TestNewSessionHeldWhenNoRoom(t *testing.T) {
	a := newTestAgent(testConfig())
	seed(t, a, "s1", "pod-a", 900) // 900 of 1000 used
	primeFitView(a, dlEndpoint("pod-a"))

	big := makeQueue("s2", time.Now(), 2000) // estimate 500 > room 100
	require.Nil(t, pick(t, a, big))

	small := makeQueue("s3", time.Now(), 320) // estimate 80 <= room 100
	require.Equal(t, small, pick(t, a, small))
}

// An admitted session's next turn dispatches even when it pushes its pod
// over the ceiling and no idle session can give up room.
func TestAdmittedBypassesFit(t *testing.T) {
	a := newTestAgent(testConfig())
	seed(t, a, "s1", "pod-a", 950)
	primeFitView(a, dlEndpoint("pod-a"))

	q := makeQueue("s1", time.Now(), 8000) // estimate 2000: 1050 over the room
	require.Equal(t, q, pick(t, a, q))
	require.Equal(t, float64(2000), endpointTokens(a, "default/pod-a"))
}

// A session whose only turn the model server rejected holds no KV, so its next
// turn is new and holds on a full pod instead of bypassing the fit check.
func TestRejectedFirstTurnHeldWhenNoRoom(t *testing.T) {
	a := newTestAgent(testConfig())
	ep := schedEndpoint("pod-a", 0, 0)
	startTurn(t, a, "s1", ep, 4000) // 1000 of 1000 in flight
	req := startTurn(t, a, "s2", ep, 400)
	a.ResponseBody(context.Background(), req, &fwkrh.Response{
		EndOfStream: true,
		Headers:     map[string]string{":status": "500"},
	}, nil)
	primeFitView(a, dlEndpoint("pod-a"))

	require.Nil(t, pick(t, a, makeQueue("s2", time.Now(), 400)))
}

// A session whose only turn the model server rejected leaves the ledger: the
// scorer abstains for it, and a forced admission reserves nothing on the pod
// that rejected it.
func TestRejectedFirstTurnUnpinsSession(t *testing.T) {
	cfg := testConfig()
	cfg.ForceAdmitTimeout = metav1.Duration{Duration: time.Second}
	a := newTestAgent(cfg)
	podA := schedEndpoint("pod-a", 0, 0)
	podB := schedEndpoint("pod-b", 0, 0)
	startTurn(t, a, "s1", podA, 4000) // 1000 of 1000 in flight
	startTurn(t, a, "s2", podB, 4000) // 1000 of 1000 in flight
	req := startTurn(t, a, "s3", podA, 400)
	a.ResponseBody(context.Background(), req, &fwkrh.Response{
		EndOfStream: true,
		Headers:     map[string]string{":status": "500"},
	}, nil)
	primeFitView(a, dlEndpoint("pod-a"), dlEndpoint("pod-b"))

	_, ok := sessionOf(a, "s3")
	require.False(t, ok)
	require.Nil(t, a.Score(context.Background(), newRequest("s3", 400), []fwksched.Endpoint{podA, podB}))

	q := makeQueue("s3", time.Now().Add(-2*time.Second), 400)
	require.Equal(t, q, pick(t, a, q))
	require.Equal(t, float64(1000), endpointTokens(a, "default/pod-a"))
}

// A picked turn of an admitted session holds its room until PreRequest:
// dispatched, it is no longer queued and not yet in flight, but must not
// look idle.
func TestAdmittedPickReservesRoom(t *testing.T) {
	a := newTestAgent(testConfig())
	seed(t, a, "s1", "pod-a", 300) // room 700
	idleFor(a, "s1", time.Minute)
	primeFitView(a, dlEndpoint("pod-a"))

	q1 := makeQueue("s1", time.Now(), 1600) // estimate 400: s1 grows to 400
	require.Equal(t, q1, pick(t, a, q1))
	require.Equal(t, float64(400), endpointTokens(a, "default/pod-a"))

	// s1's turn has left the queue; a new session that would fit only by
	// reclaiming s1 holds.
	q2 := makeQueue("s2", time.Now(), 3200) // estimate 800 > room 600
	require.Nil(t, pick(t, a, q2))
	require.False(t, isPaused(a, "s1"))
}

// Admitting a new session that does not fit pauses idle sessions past
// idleGracePeriod, longest idle first, and only as many as the admission needs.
func TestAdmissionReclaimsIdlePastGracePeriodLongestFirst(t *testing.T) {
	a := newTestAgent(testConfig())
	seed(t, a, "s1", "pod-a", 300)
	seed(t, a, "s2", "pod-a", 300)
	seed(t, a, "s3", "pod-a", 300) // room 100
	idleFor(a, "s1", 2*time.Minute)
	idleFor(a, "s2", time.Minute)
	primeFitView(a, dlEndpoint("pod-a"))

	q := makeQueue("s4", time.Now(), 1400) // estimate 350: needs s1's room
	require.Equal(t, q, pick(t, a, q))
	require.True(t, isPaused(a, "s1"))
	require.False(t, isPaused(a, "s2"))
	require.False(t, isPaused(a, "s3"))
	// s2 and s3 plus the 350 reserved for s4.
	require.Equal(t, float64(950), endpointTokens(a, "default/pod-a"))
}

// An idle session within idleGracePeriod keeps its room: the admission holds.
func TestAdmissionKeepsIdleWithinGracePeriod(t *testing.T) {
	a := newTestAgent(testConfig())
	seed(t, a, "s1", "pod-a", 900) // idle for less than idleGracePeriod
	primeFitView(a, dlEndpoint("pod-a"))

	q := makeQueue("s2", time.Now(), 1600) // estimate 400 > room 100
	require.Nil(t, pick(t, a, q))
	require.False(t, isPaused(a, "s1"))
}

// A new session goes to a pod it fits without pausing anyone before a pod
// where it would fit only by reclaiming.
func TestNewSessionPrefersPodWithoutReclaim(t *testing.T) {
	a := newTestAgent(testConfig())
	seed(t, a, "s1", "pod-a", 800) // room 200, 800 reclaimable
	seed(t, a, "s2", "pod-b", 600) // room 400
	idleFor(a, "s1", time.Minute)
	primeFitView(a, dlEndpoint("pod-a"), dlEndpoint("pod-b"))

	q := makeQueue("s3", time.Now(), 1400) // estimate 350
	require.Equal(t, q, pick(t, a, q))
	require.False(t, isPaused(a, "s1"))
	s, _ := sessionOf(a, "s3")
	require.Equal(t, "default/pod-b", s.endpoint.id)
}

// An admitted session's turn that pushes its pod over the ceiling pauses
// sessions idle past idleGracePeriod, longest idle first. A session that just
// finished a turn keeps its room.
func TestAdmittedGrowthReclaimsPastGracePeriod(t *testing.T) {
	a := newTestAgent(testConfig())
	seed(t, a, "s1", "pod-a", 300)
	seed(t, a, "s2", "pod-a", 250)
	seed(t, a, "s3", "pod-a", 450) // pod full
	idleFor(a, "s1", time.Second)
	idleFor(a, "s2", time.Minute)
	primeFitView(a, dlEndpoint("pod-a"))

	// Estimate 650 grows s3 by 200: pausing s2 (250) covers the growth.
	q := makeQueue("s3", time.Now(), 2600)
	require.Equal(t, q, pick(t, a, q))
	require.True(t, isPaused(a, "s2"))
	require.False(t, isPaused(a, "s1"))
}

// When every idle session is within idleGracePeriod, an admitted session's turn
// still dispatches and pauses nobody; the pod stays over its ceiling.
func TestAdmittedGrowthKeepsSessionsWithinGracePeriod(t *testing.T) {
	a := newTestAgent(testConfig())
	seed(t, a, "s1", "pod-a", 550)
	seed(t, a, "s2", "pod-a", 450) // pod full
	idleFor(a, "s1", time.Second)
	primeFitView(a, dlEndpoint("pod-a"))

	q := makeQueue("s2", time.Now(), 2600) // grows s2 by 200
	require.Equal(t, q, pick(t, a, q))
	require.False(t, isPaused(a, "s1"))
}

// A session with a turn queued is about to be active and is never
// reclaimed, even when it is long idle.
func TestQueuedSessionNotReclaimed(t *testing.T) {
	cfg := testConfig()
	cfg.ForceAdmitTimeout = metav1.Duration{Duration: time.Second}
	a := newTestAgent(cfg)
	seed(t, a, "s1", "pod-a", 600) // room 400
	idleFor(a, "s1", time.Minute)
	primeFitView(a, dlEndpoint("pod-a"))

	q1 := makeQueue("s1", time.Now(), 400)
	q2 := makeQueue("s2", time.Now().Add(-2*time.Second), 2000) // starving, estimate 500
	require.Equal(t, q2, pick(t, a, q1, q2))
	require.False(t, isPaused(a, "s1"))
}

// A session larger than the ceiling fits once every other session on its
// pod can give up room, instead of never.
func TestOversizedSessionFitsWhenPodReclaimable(t *testing.T) {
	cfg := testConfig()
	cfg.UsableCapacityRatio = 0.5 // ceiling 500
	a := newTestAgent(cfg)
	seed(t, a, "s1", "pod-a", 600)
	seed(t, a, "s2", "pod-a", 100)
	pause(a, "s1")
	primeFitView(a, dlEndpoint("pod-a"))

	q := makeQueue("s1", time.Now(), 2400) // estimate 600 > ceiling
	require.Nil(t, pick(t, a, q), "s2 is within idleGracePeriod")

	idleFor(a, "s2", time.Minute)
	require.Equal(t, q, pick(t, a, q))
	require.True(t, isPaused(a, "s2"))
}

// By default, a paused session resumes only on its own pod, even when
// another pod has room (strict origin affinity); it goes ahead of new
// sessions once its pod has room again.
func TestPausedResumesOnlyOnItsOwnPod(t *testing.T) {
	a := newTestAgent(testConfig())
	seed(t, a, "s1", "pod-a", 600)
	seed(t, a, "s2", "pod-a", 500)
	pause(a, "s2")
	primeFitView(a, dlEndpoint("pod-a"), dlEndpoint("pod-b"))

	// pod-b is empty, but s2 waits for pod-a: room on a is 400 < 500.
	q2 := makeQueue("s2", time.Now(), 2000)
	require.Nil(t, pick(t, a, q2))

	// s1 idles past the TTL and is evicted; pod-a has room again; s2 beats
	// a fitting newcomer.
	a.mgr.mu.Lock()
	a.mgr.sessions["s1"].lastActivity = time.Now().Add(-2 * a.mgr.ttl)
	a.mgr.mu.Unlock()
	a.mgr.sweep(time.Now())
	primeFitView(a, dlEndpoint("pod-a"), dlEndpoint("pod-b"))

	qNew := makeQueue("s9", time.Now().Add(-10*time.Second), 320) // older, below the starvation deadline
	require.Equal(t, q2, pick(t, a, q2, qNew))

	// PreRequest confirms the resume.
	req := newRequest("s2", 2000)
	require.NoError(t, a.PreRequest(context.Background(), req, schedulingResultFor(schedEndpoint("pod-a", 0, 0))))
	require.False(t, isPaused(a, "s2"))
}

func resumeOnOtherPodConfig() Config {
	cfg := testConfig()
	cfg.ResumeOnOtherPod = true
	return cfg
}

// With resumeOnOtherPod, a paused session whose own pod has no room resumes
// on another pod with room: the session is rebound there, the old pod's
// working set is unchanged, and the scorer pins the new pod.
func TestPausedResumesOnOtherPodWhenOwnPodFull(t *testing.T) {
	a := newTestAgent(resumeOnOtherPodConfig())
	seed(t, a, "s1", "pod-a", 600)
	seed(t, a, "s2", "pod-a", 500)
	pause(a, "s2")
	primeFitView(a, dlEndpoint("pod-a"), dlEndpoint("pod-b"))

	q2 := makeQueue("s2", time.Now(), 2000) // estimate 500 > room 400 on pod-a
	require.Equal(t, q2, pick(t, a, q2))
	s, _ := sessionOf(a, "s2")
	require.Equal(t, "default/pod-b", s.endpoint.id)
	require.Equal(t, float64(600), endpointTokens(a, "default/pod-a"))
	require.Equal(t, float64(500), endpointTokens(a, "default/pod-b"))

	podA, podB := schedEndpoint("pod-a", 0, 0), schedEndpoint("pod-b", 0, 0)
	scores := a.Score(context.Background(), newRequest("s2", 2000), []fwksched.Endpoint{podA, podB})
	require.Equal(t, 1.0, scores[podB])
	require.Equal(t, 0.0, scores[podA])

	startTurn(t, a, "s2", podB, 2000)
	require.False(t, isPaused(a, "s2"))
	require.Equal(t, 1.0, testutil.ToFloat64(a.metrics.resumes))
}

// With resumeOnOtherPod, a paused session that fits another pod only by
// reclaiming an idle session there pauses that session, as a new session
// would.
func TestPausedResumesOnOtherPodByReclaim(t *testing.T) {
	a := newTestAgent(resumeOnOtherPodConfig())
	seed(t, a, "s1", "pod-a", 600)
	seed(t, a, "s2", "pod-a", 500)
	seed(t, a, "s3", "pod-b", 700)
	pause(a, "s2")
	idleFor(a, "s3", time.Minute)
	primeFitView(a, dlEndpoint("pod-a"), dlEndpoint("pod-b"))

	q2 := makeQueue("s2", time.Now(), 2000)
	require.Equal(t, q2, pick(t, a, q2))
	s, _ := sessionOf(a, "s2")
	require.Equal(t, "default/pod-b", s.endpoint.id)
	require.True(t, isPaused(a, "s3"))
	require.False(t, isPaused(a, "s1"))
}

// With resumeOnOtherPod, a paused session that fits its own pod by
// reclaiming idle sessions stays there.
func TestPausedPrefersOwnPodWhenItFitsByReclaim(t *testing.T) {
	a := newTestAgent(resumeOnOtherPodConfig())
	seed(t, a, "s1", "pod-a", 600)
	seed(t, a, "s2", "pod-a", 500)
	pause(a, "s2")
	idleFor(a, "s1", time.Minute)
	primeFitView(a, dlEndpoint("pod-a"), dlEndpoint("pod-b"))

	q2 := makeQueue("s2", time.Now(), 2000)
	require.Equal(t, q2, pick(t, a, q2))
	s, _ := sessionOf(a, "s2")
	require.Equal(t, "default/pod-a", s.endpoint.id)
	require.True(t, isPaused(a, "s1"))
}

// With resumeOnOtherPod, a paused session that fits no pod holds on its own
// pod.
func TestPausedHoldsWhenNoPodFits(t *testing.T) {
	a := newTestAgent(resumeOnOtherPodConfig())
	seed(t, a, "s1", "pod-a", 600)
	seed(t, a, "s2", "pod-a", 500)
	seed(t, a, "s3", "pod-b", 700) // inside its lease
	pause(a, "s2")
	primeFitView(a, dlEndpoint("pod-a"), dlEndpoint("pod-b"))

	require.Nil(t, pick(t, a, makeQueue("s2", time.Now(), 2000)))
	s, _ := sessionOf(a, "s2")
	require.Equal(t, "default/pod-a", s.endpoint.id)
}

// A second turn of a resuming session, picked before PreRequest confirms the
// first, holds: it does not move the session and drop the first turn's
// reservation, whether the first turn resumed in place or on another pod.
func TestPausedSecondTurnNotMovedBeforePreRequest(t *testing.T) {
	t.Run("resumed in place", func(t *testing.T) {
		a := newTestAgent(resumeOnOtherPodConfig())
		seed(t, a, "s1", "pod-a", 300)
		seed(t, a, "s2", "pod-a", 500)
		pause(a, "s2")
		primeFitView(a, dlEndpoint("pod-a"), dlEndpoint("pod-b"))

		q := makeQueue("s2", time.Now(), 2000)
		require.Equal(t, q, pick(t, a, q))
		require.Nil(t, pick(t, a, makeQueue("s2", time.Now(), 2000)))
		s, _ := sessionOf(a, "s2")
		require.Equal(t, "default/pod-a", s.endpoint.id)
		require.Equal(t, float64(800), endpointTokens(a, "default/pod-a"))
	})
	t.Run("resumed on another pod", func(t *testing.T) {
		a := newTestAgent(resumeOnOtherPodConfig())
		seed(t, a, "s1", "pod-a", 600)
		seed(t, a, "s2", "pod-a", 500)
		seed(t, a, "s3", "pod-b", 300)
		seed(t, a, "s4", "pod-c", 400)
		pause(a, "s2")
		primeFitView(a, dlEndpoint("pod-a"), dlEndpoint("pod-b"), dlEndpoint("pod-c"))

		q := makeQueue("s2", time.Now(), 2000)
		require.Equal(t, q, pick(t, a, q))
		require.Nil(t, pick(t, a, makeQueue("s2", time.Now(), 2000)))
		s, _ := sessionOf(a, "s2")
		require.Equal(t, "default/pod-b", s.endpoint.id)
		require.Equal(t, float64(800), endpointTokens(a, "default/pod-b"))
		require.Equal(t, float64(400), endpointTokens(a, "default/pod-c"))
	})
}

// With resumeOnOtherPod, a paused session force-admitted past the deadline
// goes to another pod with room instead of overfilling its own.
func TestStarvingPausedSessionResumesOnOtherPod(t *testing.T) {
	cfg := resumeOnOtherPodConfig()
	cfg.ForceAdmitTimeout = metav1.Duration{Duration: time.Second}
	a := newTestAgent(cfg)
	seed(t, a, "s1", "pod-a", 600)
	seed(t, a, "s2", "pod-a", 500)
	pause(a, "s2")
	primeFitView(a, dlEndpoint("pod-a"), dlEndpoint("pod-b"))

	q := makeQueue("s2", time.Now().Add(-2*time.Second), 2000)
	require.Equal(t, q, pick(t, a, q))
	s, _ := sessionOf(a, "s2")
	require.Equal(t, "default/pod-b", s.endpoint.id)
	require.Equal(t, float64(600), endpointTokens(a, "default/pod-a"))
}

// An admission reservation blocks a second admit into the same room until
// it is confirmed or expires.
func TestReservationPreventsDoubleAdmit(t *testing.T) {
	a := newTestAgent(testConfig())
	seed(t, a, "s1", "pod-a", 900) // room 100
	primeFitView(a, dlEndpoint("pod-a"))

	q2 := makeQueue("s2", time.Now(), 320) // estimate 80
	q3 := makeQueue("s3", time.Now(), 320)
	require.Equal(t, q2, pick(t, a, q2, q3))
	// 80 of the 100 are reserved for s2; s3 no longer fits.
	require.Nil(t, pick(t, a, q3))

	// A sweep before the reservation expires keeps it: the idle TTL
	// does not apply to a session that has never dispatched.
	a.mgr.sweep(time.Now())
	primeFitView(a, dlEndpoint("pod-a"))
	_, ok := sessionOf(a, "s2")
	require.True(t, ok)
	require.Nil(t, pick(t, a, q3))

	// The reservation expires unconfirmed; the room frees and s3 fits.
	a.mgr.mu.Lock()
	a.mgr.sessions["s2"].reservedUntil = time.Now().Add(-time.Second)
	a.mgr.mu.Unlock()
	require.Equal(t, q3, pick(t, a, q3))
}

// The starvation backstop force-admits a head past the deadline, fit or not.
func TestStarvationForcesAdmission(t *testing.T) {
	cfg := testConfig()
	cfg.ForceAdmitTimeout = metav1.Duration{Duration: time.Second}
	a := newTestAgent(cfg)
	seed(t, a, "s1", "pod-a", 1000)
	primeFitView(a, dlEndpoint("pod-a"))

	q := makeQueue("s2", time.Now().Add(-2*time.Second), 4000)
	require.Equal(t, q, pick(t, a, q))
}

// A zero forceAdmitTimeout disables forced admission even after long waits.
func TestForceAdmitDisabledWhenZero(t *testing.T) {
	cfg := testConfig()
	cfg.ForceAdmitTimeout = metav1.Duration{Duration: 0}
	a := newTestAgent(cfg)
	seed(t, a, "s1", "pod-a", 1000)
	primeFitView(a, dlEndpoint("pod-a"))

	q := makeQueue("s2", time.Now().Add(-10*time.Minute), 4000)
	require.Nil(t, pick(t, a, q))
}

// A sub-second forceAdmitTimeout compares against native time.Duration wait.
func TestForceAdmitSubSecondDuration(t *testing.T) {
	cfg := testConfig()
	cfg.ForceAdmitTimeout = metav1.Duration{Duration: 500 * time.Millisecond}
	a := newTestAgent(cfg)
	seed(t, a, "s1", "pod-a", 1000)
	primeFitView(a, dlEndpoint("pod-a"))

	tooFresh := makeQueue("s2", time.Now().Add(-100*time.Millisecond), 4000)
	require.Nil(t, pick(t, a, tooFresh))

	starving := makeQueue("s2", time.Now().Add(-600*time.Millisecond), 4000)
	require.Equal(t, starving, pick(t, a, starving))
}

// A zero idleGracePeriod reclaims idle sessions immediately without waiting.
func TestIdleGracePeriodZeroReclaimsImmediately(t *testing.T) {
	cfg := testConfig()
	cfg.IdleGracePeriod = metav1.Duration{Duration: 0}
	a := newTestAgent(cfg)
	seed(t, a, "s1", "pod-a", 900)
	primeFitView(a, dlEndpoint("pod-a"))

	q := makeQueue("s2", time.Now(), 1600) // estimate 400 > room 100
	require.Equal(t, q, pick(t, a, q))
	require.True(t, isPaused(a, "s1"))
}

// A force-admitted paused session still reclaims sessions on its pod past
// idleGracePeriod.
func TestStarvingPausedSessionReclaimsIdle(t *testing.T) {
	cfg := testConfig()
	cfg.ForceAdmitTimeout = metav1.Duration{Duration: time.Second}
	a := newTestAgent(cfg)
	seed(t, a, "s1", "pod-a", 600)
	seed(t, a, "s3", "pod-a", 400) // within idleGracePeriod
	seed(t, a, "s2", "pod-a", 700)
	pause(a, "s2")
	idleFor(a, "s1", time.Minute)
	primeFitView(a, dlEndpoint("pod-a"))

	// s2 needs 700; room 0 plus s1's reclaimable 600 is not enough.
	q := makeQueue("s2", time.Now().Add(-2*time.Second), 2000)
	require.Equal(t, q, pick(t, a, q))
	require.True(t, isPaused(a, "s1"))
	require.False(t, isPaused(a, "s3"))
	// s3 plus the 700 reserved for s2.
	require.Equal(t, float64(1100), endpointTokens(a, "default/pod-a"))
}

// Without a fit view (the plugin not wired as the saturation detector) the
// gate fails open and only class ordering remains.
func TestFailsOpenWithoutFitView(t *testing.T) {
	a := newTestAgent(testConfig())
	q := makeQueue("s1", time.Now(), 4000000)
	require.Equal(t, q, pick(t, a, q))
}

// A head with no session id is anonymous: it passes the gate untracked, even
// when no pod has room.
func TestAnonymousHeadPasses(t *testing.T) {
	a := newTestAgent(testConfig())
	seed(t, a, "s1", "pod-a", 1000) // pod-a full
	primeFitView(a, dlEndpoint("pod-a"))

	anon := makeFlowQueue("default-flow", "", time.Now(), 400)
	require.Equal(t, anon, pick(t, a, anon))
}

// The gate reads the session of the queue head, not the queue's fairness ID:
// an admitted session queued under a tenant fairness ID dispatches even when
// its pod is full, where an unknown session would hold.
func TestGateUsesHeadSession(t *testing.T) {
	a := newTestAgent(testConfig())
	seed(t, a, "s1", "pod-a", 1000) // pod-a full
	primeFitView(a, dlEndpoint("pod-a"))

	q := makeFlowQueue("tenant-a", "s1", time.Now(), 400)
	require.Equal(t, q, pick(t, a, q))

	unknown := makeFlowQueue("tenant-a", "s9", time.Now(), 400)
	require.Nil(t, pick(t, a, unknown))
}

// An admitted session with a turn already in flight is sized as that turn
// plus the new one, since PreRequest adds the new estimate to what is in
// flight; its room is reserved at that size.
func TestAdmittedSizeAddsTurnsInFlight(t *testing.T) {
	a := newTestAgent(testConfig())
	seed(t, a, "s1", "pod-a", 300)
	startTurn(t, a, "s1", schedEndpoint("pod-a", 0, 0), 1600) // 400 in flight
	primeFitView(a, dlEndpoint("pod-a"))

	q := makeQueue("s1", time.Now(), 1200) // estimate 300: 400 + 300 = 700
	require.Equal(t, q, pick(t, a, q))
	require.Equal(t, float64(700), endpointTokens(a, "default/pod-a"))
}

// A session with a pending turn behind another session at the front of a
// grouped fairness queue is not paused during reclamation, while an unrelated
// idle session can still be reclaimed; once the pending turn is abandoned, the
// session becomes reclaimable again.
func TestGroupedQueueQueuedSessionNotReclaimed(t *testing.T) {
	a := newTestAgent(testConfig())
	seed(t, a, "s1", "pod-a", 300)
	seed(t, a, "s2", "pod-a", 300)
	seed(t, a, "s3", "pod-a", 300) // room 100 once s1 is paused: 400
	pause(a, "s1")
	idleFor(a, "s2", 3*time.Minute) // longest idle, would be paused first if unprotected
	idleFor(a, "s3", 2*time.Minute)
	primeFitView(a, dlEndpoint("pod-a"))

	// Grouped queue tenant-a has s1 at the front (paused, needs 900 > available 700, so holds)
	// and s2 queued behind s1 (invisible to queue.Peek()).
	reqS1 := newRequestWithID("req-s1", "s1", 3600)
	reqS2 := newRequestWithID("req-s2", "s2", 400)
	observeRequestHeader(t, a, reqS1)
	observeRequestHeader(t, a, reqS2)
	grouped := makeFlowQueue("tenant-a", "s1", time.Now(), 3600)
	grouped.LenV = 2

	// s4 needs 500 > room 400: reclaiming s3 (300) gives 700, without touching s2.
	reqS4 := newRequestWithID("req-s4", "s4", 2000)
	observeRequestHeader(t, a, reqS4)
	q4 := makeFlowQueue("tenant-b", "s4", time.Now(), 2000)
	require.Equal(t, q4, pick(t, a, grouped, q4))
	require.False(t, isPaused(a, "s2"), "queued session behind front must not be paused")
	require.True(t, isPaused(a, "s3"), "unrelated idle session must still be reclaimed")
	require.NoError(t, a.PreRequest(context.Background(), reqS4, schedulingResultFor(schedEndpoint("pod-a", 0, 0))))
	a.ResponseBody(context.Background(), reqS4, endOfStream(500, 500), nil)

	// Room on pod-a is 200 (s2=300, s4=500). s5 needs 350 > room 200; s4 is within
	// idleGracePeriod and s2 still has reqS2 queued behind s1, so s5 must hold.
	reqS5 := newRequestWithID("req-s5", "s5", 1400)
	observeRequestHeader(t, a, reqS5)
	q5 := makeFlowQueue("tenant-c", "s5", time.Now(), 1400)
	require.Nil(t, pick(t, a, grouped, q5))
	require.False(t, isPaused(a, "s2"))

	// Once s2's queued request is removed, s2 becomes reclaimable and s5 dispatches.
	abandonRequest(a, reqS2)
	grouped.LenV = 1
	require.Equal(t, q5, pick(t, a, grouped, q5))
	require.True(t, isPaused(a, "s2"))
}

// A session with a turn queued in another priority band is not paused while a
// different band is evaluated, and becomes reclaimable once that turn leaves.
func TestCrossBandQueuedSessionNotReclaimed(t *testing.T) {
	cfg := testConfig()
	cfg.ForceAdmitTimeout = metav1.Duration{Duration: time.Second}
	a := newTestAgent(cfg)
	seed(t, a, "s1", "pod-a", 600)
	seed(t, a, "s2", "pod-a", 300) // room 100
	idleFor(a, "s1", 3*time.Minute)
	idleFor(a, "s2", 2*time.Minute)
	primeFitView(a, dlEndpoint("pod-a"))

	// s1 has a turn waiting in a lower priority band.
	lowBandReq := newRequestWithID("req-low-s1", "s1", 400)
	observeRequestHeader(t, a, lowBandReq)

	// High-priority band has starving s3 (estimate 350): reclaims s2 (300), skips s1.
	reqS3 := newRequestWithID("req-high-s3", "s3", 1400)
	observeRequestHeader(t, a, reqS3)
	q3 := makeQueue("s3", time.Now().Add(-2*time.Second), 1400)
	require.Equal(t, q3, pick(t, a, q3))
	require.False(t, isPaused(a, "s1"), "session queued in another priority band must not be paused")
	require.True(t, isPaused(a, "s2"), "unrelated idle session must still be reclaimed")
	require.NoError(t, a.PreRequest(context.Background(), reqS3, schedulingResultFor(schedEndpoint("pod-a", 0, 0))))
	a.ResponseBody(context.Background(), reqS3, endOfStream(350, 350), nil)

	// Room is 50 (s1=600, s3=350). Non-starving s4 (estimate 400) holds while lowBandReq waits.
	reqS4 := newRequestWithID("req-high-s4", "s4", 1600)
	observeRequestHeader(t, a, reqS4)
	q4 := makeQueue("s4", time.Now(), 1600)
	require.Nil(t, pick(t, a, q4))
	require.False(t, isPaused(a, "s1"))

	// Removing s1's low-band turn allows s4 to reclaim s1.
	abandonRequest(a, lowBandReq)
	require.Equal(t, q4, pick(t, a, q4))
	require.True(t, isPaused(a, "s1"))
}

// When a session has two queued turns and the first completes and passes
// idleGracePeriod while the second still waits in another queue, the session
// stays protected until every pending turn is settled; duplicate RequestHeader
// or RequestAbandoned calls for one RequestID count once.
func TestMultiplePendingTurnsProtectSessionUntilAllSettled(t *testing.T) {
	a := newTestAgent(testConfig())
	seed(t, a, "s1", "pod-a", 600) // room 400
	primeFitView(a, dlEndpoint("pod-a"))

	r1 := newRequestWithID("req-s1-1", "s1", 400)
	r2 := newRequestWithID("req-s1-2", "s1", 400)
	observeRequestHeader(t, a, r1)
	observeRequestHeader(t, a, r1)
	observeRequestHeader(t, a, r2)

	// First turn dispatches and finishes; redundant RequestAbandoned on r1 must not drop r2.
	require.NoError(t, a.PreRequest(context.Background(), r1, schedulingResultFor(schedEndpoint("pod-a", 0, 0))))
	abandonRequest(a, r1)
	a.ResponseBody(context.Background(), r1, endOfStream(600, 100), nil)
	idleFor(a, "s1", 2*time.Minute)

	// r2 still waits in another band; s2 needs 500 > room 400 and must hold.
	reqS2 := newRequestWithID("req-s2", "s2", 2000)
	observeRequestHeader(t, a, reqS2)
	q2 := makeQueue("s2", time.Now(), 2000)
	require.Nil(t, pick(t, a, q2))
	require.False(t, isPaused(a, "s1"))

	abandonRequest(a, r2)
	abandonRequest(a, r2)
	require.Equal(t, q2, pick(t, a, q2))
	require.True(t, isPaused(a, "s1"))
}
