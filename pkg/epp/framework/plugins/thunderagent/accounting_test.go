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
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// A turn charges its byte estimate while in flight and settles to the
// usage-reported total when it completes.
func TestTurnAccounting(t *testing.T) {
	a := newTestAgent(testConfig())
	ep := schedEndpoint("pod-a", 0, 0)

	req := startTurn(t, a, "s1", ep, 400) // 400 bytes / 4 bytes-per-token = 100 tokens
	s, ok := sessionOf(a, "s1")
	require.True(t, ok)
	require.Equal(t, int64(100), s.inflightTokens)
	require.Equal(t, float64(100), endpointTokens(a, "default/pod-a"))

	a.ResponseBody(context.Background(), req, endOfStream(250, 100), nil)
	s, _ = sessionOf(a, "s1")
	require.Equal(t, int64(0), s.inflightTokens)
	require.Equal(t, int64(250), s.committedTokens)
	require.Equal(t, float64(250), endpointTokens(a, "default/pod-a"))
}

// During a later turn the footprint is the max of the committed total and
// the in-flight estimates, not their sum: the new prefill covers the same
// history. Overlapping turns of one session add up while in flight.
func TestFootprintIsMaxNotSum(t *testing.T) {
	a := newTestAgent(testConfig())
	ep := schedEndpoint("pod-a", 0, 0)

	req := startTurn(t, a, "s1", ep, 400)
	a.ResponseBody(context.Background(), req, endOfStream(300, 100), nil)

	_ = startTurn(t, a, "s1", ep, 800) // in-flight estimate 200 < committed 300
	require.Equal(t, float64(300), endpointTokens(a, "default/pod-a"))

	_ = startTurn(t, a, "s1", ep, 2000) // overlapping turn: in-flight 200+500=700 > 300
	require.Equal(t, float64(700), endpointTokens(a, "default/pod-a"))
}

// Each overlapping turn removes only its own estimate: when a small turn ends
// first, the larger turn still in flight keeps counting, although the small
// turn's usage total becomes the committed size.
func TestOverlappingTurnsSettleIndependently(t *testing.T) {
	a := newTestAgent(testConfig())
	ep := schedEndpoint("pod-a", 0, 0)
	runTurn(t, a, "s1", ep, 400, 300)

	big := startTurn(t, a, "s1", ep, 2000)  // 500 in flight
	small := startTurn(t, a, "s1", ep, 400) // 100 more
	require.Equal(t, float64(600), endpointTokens(a, "default/pod-a"))

	a.ResponseBody(context.Background(), small, endOfStream(150, 100), nil)
	s, _ := sessionOf(a, "s1")
	require.Equal(t, int64(500), s.inflightTokens)
	require.Equal(t, float64(500), endpointTokens(a, "default/pod-a"), "the big turn still counts")

	a.ResponseBody(context.Background(), big, endOfStream(520, 500), nil)
	s, _ = sessionOf(a, "s1")
	require.Equal(t, int64(0), s.inflightTokens)
	require.Equal(t, float64(520), endpointTokens(a, "default/pod-a"))
}

// A response for a request PreRequest never charged leaves the session alone.
func TestResponseWithoutEstimateIgnored(t *testing.T) {
	a := newTestAgent(testConfig())
	ep := schedEndpoint("pod-a", 0, 0)
	runTurn(t, a, "s1", ep, 400, 300)

	a.ResponseBody(context.Background(), newRequest("s1", 400), endOfStream(900, 900), nil)
	s, _ := sessionOf(a, "s1")
	require.Equal(t, int64(300), s.committedTokens)
}

// A turn charges at least one token, so a session with an empty request in
// flight is not taken for idle.
func TestEmptyRequestStillInFlight(t *testing.T) {
	a := newTestAgent(testConfig())
	_ = startTurn(t, a, "s1", schedEndpoint("pod-a", 0, 0), 0)
	s, _ := sessionOf(a, "s1")
	require.Equal(t, int64(1), s.inflightTokens)
}

// Idle sessions past the TTL are dropped by the sweep, and a pod that then
// holds nothing is dropped too. Fresh sessions and pods stay.
func TestTTLEviction(t *testing.T) {
	cfg := testConfig()
	a := newTestAgent(cfg)
	ep := schedEndpoint("pod-a", 0, 0)
	runTurn(t, a, "s1", ep, 400, 300)

	a.mgr.mu.Lock()
	a.mgr.sessions["s1"].lastActivity = time.Now().Add(-2 * a.mgr.ttl)
	a.mgr.endpoints["default/pod-a"].updatedAt = time.Now().Add(-2 * endpointStaleAfter)
	a.mgr.mu.Unlock()
	runTurn(t, a, "s2", schedEndpoint("pod-b", 0, 0), 4, 1)

	a.mgr.sweep(time.Now())
	_, ok := sessionOf(a, "s1")
	require.False(t, ok)
	require.Equal(t, float64(-1), endpointTokens(a, "default/pod-a"))
	_, ok = sessionOf(a, "s2")
	require.True(t, ok)
	require.Equal(t, float64(1), endpointTokens(a, "default/pod-b"))
}

// A session with a turn in flight is never TTL-evicted, so the completion
// bookkeeping always finds its state.
func TestTTLKeepsInflightSessions(t *testing.T) {
	a := newTestAgent(testConfig())
	ep := schedEndpoint("pod-a", 0, 0)
	_ = startTurn(t, a, "s1", ep, 400)

	a.mgr.mu.Lock()
	a.mgr.sessions["s1"].lastActivity = time.Now().Add(-2 * a.mgr.ttl)
	a.mgr.mu.Unlock()

	a.mgr.sweep(time.Now())
	_, ok := sessionOf(a, "s1")
	require.True(t, ok)
}

// Real scraped capacity wins over the configured fallback.
func TestCapacity(t *testing.T) {
	a := newTestAgent(testConfig())
	require.Equal(t, float64(16000), a.endpointCapacity(schedEndpoint("pod-a", 16, 1000).GetMetrics()))
	require.Equal(t, float64(1000), a.endpointCapacity(schedEndpoint("pod-a", 0, 0).GetMetrics()))
}

// Anonymous requests (no session identity) are not tracked.
func TestAnonymousIgnored(t *testing.T) {
	a := newTestAgent(testConfig())
	anon := newRequest("", 400)
	require.NoError(t, a.PreRequest(context.Background(), anon, schedulingResultFor(schedEndpoint("pod-a", 0, 0))))
	a.mgr.mu.Lock()
	n := len(a.mgr.sessions)
	a.mgr.mu.Unlock()
	require.Equal(t, 0, n)
}

// The session is the agent-identity attribute, also when an explicit
// fairness header sets FairnessID to another value. FairnessID alone does not
// identify a session.
func TestSessionFollowsAgentIdentity(t *testing.T) {
	a := newTestAgent(testConfig())
	ep := schedEndpoint("pod-a", 0, 0)

	withTenant := newRequest("s1", 400)
	withTenant.FairnessID = "tenant-a"
	require.NoError(t, a.PreRequest(context.Background(), withTenant, schedulingResultFor(ep)))
	a.ResponseBody(context.Background(), withTenant, endOfStream(300, 100), nil)
	s, ok := sessionOf(a, "s1")
	require.True(t, ok)
	require.Equal(t, int64(300), s.committedTokens)

	fairnessOnly := newRequest("", 400)
	fairnessOnly.FairnessID = "tenant-a"
	require.NoError(t, a.PreRequest(context.Background(), fairnessOnly, schedulingResultFor(ep)))
	_, ok = sessionOf(a, "tenant-a")
	require.False(t, ok)
}

// Parallel subagents sharing a session id keep independent per-thread totals:
// when a smaller subagent turn finishes after larger main/subagent turns, the
// session footprint sums the active threads instead of dropping to the last
// finisher (#3371).
func TestSubagentOutOfOrderCompletion(t *testing.T) {
	a := newTestAgent(testConfig())
	ep := schedEndpoint("pod-a", 0, 0)

	mainReq := startThreadTurn(t, a, "s1", "main", ep, 40000)  // 10000 est
	subAReq := startThreadTurn(t, a, "s1", "sub-a", ep, 20000) // 5000 est
	subBReq := startThreadTurn(t, a, "s1", "sub-b", ep, 4000)  // 1000 est
	require.Equal(t, float64(16000), endpointTokens(a, "default/pod-a"))

	// Main (32K) finishes first, then sub-a (16K), and small sub-b (4K) last.
	a.ResponseBody(context.Background(), mainReq, endOfStream(32000, 30000), nil)
	require.Equal(t, float64(32000+5000+1000), endpointTokens(a, "default/pod-a"))

	a.ResponseBody(context.Background(), subAReq, endOfStream(16000, 15000), nil)
	require.Equal(t, float64(32000+16000+1000), endpointTokens(a, "default/pod-a"))

	a.ResponseBody(context.Background(), subBReq, endOfStream(4000, 3500), nil)
	s, ok := sessionOf(a, "s1")
	require.True(t, ok)
	require.Equal(t, int64(0), s.inflightTokens)
	require.Equal(t, float64(52000), endpointTokens(a, "default/pod-a"))
}

// When a parent thread sits idle waiting on a subagent turn in flight, both the
// parent's committed context and the child's in-flight estimate count toward
// the session working set, and an admission reservation never dips below it.
func TestSubagentIdleParentPlusInflightChild(t *testing.T) {
	cfg := testConfig()
	cfg.FallbackCapacityTokens = 160000
	a := newTestAgent(cfg)
	ep := schedEndpoint("pod-a", 0, 0)
	primeFitView(a, dlEndpoint("pod-a"))

	mainReq := startThreadTurn(t, a, "s1", "main", ep, 4000)
	a.ResponseBody(context.Background(), mainReq, endOfStream(32000, 30000), nil)
	require.Equal(t, float64(32000), endpointTokens(a, "default/pod-a"))

	subReq := startThreadTurn(t, a, "s1", "sub-a", ep, 16000) // 4000 in-flight
	require.Equal(t, float64(36000), endpointTokens(a, "default/pod-a"))

	// Dispatching another queued turn for s1 via Pick keeps reservedTokens >= 36000.
	q := makeQueue("s1", time.Now(), 4000)
	require.NotNil(t, pick(t, a, q))
	require.GreaterOrEqual(t, endpointTokens(a, "default/pod-a"), float64(36000))

	a.ResponseBody(context.Background(), subReq, endOfStream(16000, 14000), nil)
}

// Sequential context reduction (such as /compact) within one thread lowers that
// thread's committed tokens without clobbering sibling threads in the working set.
func TestSubagentSequentialContextShrinkWithinThread(t *testing.T) {
	a := newTestAgent(testConfig())
	ep := schedEndpoint("pod-a", 0, 0)

	main1 := startThreadTurn(t, a, "s1", "main", ep, 4000)
	a.ResponseBody(context.Background(), main1, endOfStream(32000, 30000), nil)

	sub1 := startThreadTurn(t, a, "s1", "sub-a", ep, 4000)
	a.ResponseBody(context.Background(), sub1, endOfStream(16000, 15000), nil)
	require.Equal(t, float64(48000), endpointTokens(a, "default/pod-a"))

	// Main compacts its history from 32K down to 8K.
	main2 := startThreadTurn(t, a, "s1", "main", ep, 4000)
	a.ResponseBody(context.Background(), main2, endOfStream(8000, 7000), nil)
	require.Equal(t, float64(24000), endpointTokens(a, "default/pod-a"))
}

// The working-set clock tau_s(t) freezes while no turn of the session is in
// flight (human think-time), and ages out finished subagents once other threads
// accumulate more than threadWorkingSetWindow of active execution time.
func TestSubagentWorkingSetAgesOutOnActiveClockOnly(t *testing.T) {
	cfg := testConfig()
	cfg.ForceAdmitTimeout.Duration = time.Hour // keep session TTL well above think-time
	a := newTestAgent(cfg)
	ep := schedEndpoint("pod-a", 0, 0)

	main1 := startThreadTurn(t, a, "s1", "main", ep, 4000)
	a.ResponseBody(context.Background(), main1, endOfStream(32000, 30000), nil)

	sub1 := startThreadTurn(t, a, "s1", "sub-a", ep, 4000)
	a.ResponseBody(context.Background(), sub1, endOfStream(16000, 15000), nil)
	require.Equal(t, float64(48000), endpointTokens(a, "default/pod-a"))

	// 20 minutes of wall-clock idle think-time with zero turns in flight:
	// tau_s(t) stays frozen so neither thread drops out of A_T(t).
	a.mgr.sweep(time.Now().Add(20 * time.Minute))
	require.Equal(t, float64(48000), endpointTokens(a, "default/pod-a"))

	// Main now runs an active turn spanning > threadWorkingSetWindow of active time
	// while sub-a never runs again: sub-a ages out of A_T(t).
	main2 := startThreadTurn(t, a, "s1", "main", ep, 4000)
	a.mgr.mu.Lock()
	a.mgr.sessions["s1"].activeSince = time.Now().Add(-(threadWorkingSetWindow + 10*time.Second))
	a.mgr.mu.Unlock()
	a.ResponseBody(context.Background(), main2, endOfStream(34000, 32000), nil)

	require.Equal(t, float64(34000), endpointTokens(a, "default/pod-a"))
}

// Unbounded distinct subagent ids are capped per session by evicting the oldest
// idle threads, and oversized thread ids fall back to the session id.
func TestSubagentThreadCapBoundsState(t *testing.T) {
	a := newTestAgent(testConfig())
	ep := schedEndpoint("pod-a", 0, 0)

	for i := range maxThreadsPerSession + 20 {
		req := startThreadTurn(t, a, "s1", fmt.Sprintf("sub-%d", i), ep, 400)
		a.mgr.mu.Lock()
		a.mgr.sessions["s1"].activeSince = time.Now().Add(-time.Millisecond)
		a.mgr.mu.Unlock()
		a.ResponseBody(context.Background(), req, endOfStream(100, 80), nil)
	}

	a.mgr.mu.Lock()
	nThreads := len(a.mgr.sessions["s1"].threads)
	a.mgr.mu.Unlock()
	require.LessOrEqual(t, nThreads, maxThreadsPerSession)

	// A simultaneous fan-out exceeding maxThreadsPerSession shrinks back to the
	// cap once the concurrent turns settle.
	const burst = maxThreadsPerSession + 36
	burstReqs := make([]*fwksched.InferenceRequest, burst)
	for i := range burst {
		burstReqs[i] = startThreadTurn(t, a, "s2", fmt.Sprintf("burst-%d", i), ep, 400)
	}
	for _, r := range burstReqs {
		a.ResponseBody(context.Background(), r, endOfStream(100, 80), nil)
	}
	a.mgr.mu.Lock()
	burstThreads := len(a.mgr.sessions["s2"].threads)
	a.mgr.mu.Unlock()
	require.Equal(t, maxThreadsPerSession, burstThreads)

	// Oversized thread-id falls back to session id "s1" rather than allocating a giant key.
	oversized := strings.Repeat("x", maxThreadIDBytes+10)
	req := startThreadTurn(t, a, "s1", oversized, ep, 400)
	a.ResponseBody(context.Background(), req, endOfStream(200, 150), nil)
	a.mgr.mu.Lock()
	_, hasOversized := a.mgr.sessions["s1"].threads[oversized]
	_, hasFallback := a.mgr.sessions["s1"].threads["s1"]
	a.mgr.mu.Unlock()
	require.False(t, hasOversized)
	require.True(t, hasFallback)
}

func TestSubagentConcurrentRace(t *testing.T) {
	a := newTestAgent(testConfig())
	ep := schedEndpoint("pod-a", 16, 10000)

	const workers = 12
	const steps = 25
	errs := make(chan error, workers*steps)
	var wg sync.WaitGroup
	for g := range workers {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			tid := fmt.Sprintf("sub-%d", id%6)
			sid := fmt.Sprintf("s-%d", id%2)
			for step := range steps {
				req := newThreadRequest(sid, tid, 400*(step%5+1))
				if err := a.PreRequest(context.Background(), req, schedulingResultFor(ep)); err != nil {
					errs <- err
					return
				}
				if step%7 == 0 {
					a.mgr.sweep(time.Now())
				}
				a.ResponseBody(context.Background(), req, endOfStream(1000+id*100, 800), nil)
			}
		}(g)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		require.NoError(t, err)
	}

	for _, sid := range []string{"s-0", "s-1"} {
		s, ok := sessionOf(a, sid)
		require.True(t, ok)
		require.Equal(t, int64(0), s.inflightTokens)
	}
	require.Greater(t, endpointTokens(a, "default/pod-a"), float64(1000))
}
