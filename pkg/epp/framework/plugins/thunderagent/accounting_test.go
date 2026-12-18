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
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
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

// A session with a pending turn waiting in flow control is kept by the TTL
// sweep until that turn is abandoned or dispatched.
func TestTTLKeepsPendingSessions(t *testing.T) {
	a := newTestAgent(testConfig())
	ep := schedEndpoint("pod-a", 0, 0)
	runTurn(t, a, "s1", ep, 400, 300)

	req := newRequestWithID("req-pending", "s1", 400)
	observeRequestHeader(t, a, req)
	a.mgr.mu.Lock()
	a.mgr.sessions["s1"].lastActivity = time.Now().Add(-2 * a.mgr.ttl)
	a.mgr.mu.Unlock()

	a.mgr.sweep(time.Now())
	_, ok := sessionOf(a, "s1")
	require.True(t, ok)

	abandonRequest(a, req)
	a.mgr.sweep(time.Now())
	_, ok = sessionOf(a, "s1")
	require.False(t, ok)
}

// Concurrent RequestHeader, Pick, PreRequest, ResponseBody, RequestAbandoned,
// and sweep calls leave zero leaked pending entries once all requests settle.
func TestConcurrentPendingLifecycle(t *testing.T) {
	a := newTestAgent(testConfig())
	ep := schedEndpoint("pod-a", 0, 0)
	primeFitView(a, dlEndpoint("pod-a"))

	const workers = 8
	const turnsPerWorker = 25
	var wg sync.WaitGroup
	for w := range workers {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			session := fmt.Sprintf("s-%d", worker%4)
			for i := range turnsPerWorker {
				reqID := fmt.Sprintf("req-%d-%d", worker, i)
				req := newRequestWithID(reqID, session, 400)
				_ = a.RequestHeader(context.Background(), req)
				if i%3 == 0 {
					a.RequestAbandoned(context.Background(), req)
					continue
				}
				q := makeQueue(fmt.Sprintf("flow-%d-%d", worker, i), time.Now(), 400)
				_, _ = a.Pick(context.Background(), bandOf(q))
				_ = a.PreRequest(context.Background(), req, schedulingResultFor(ep))
				a.ResponseBody(context.Background(), req, endOfStream(200, 100), nil)
				if i%5 == 0 {
					a.mgr.sweep(time.Now())
				}
			}
		}(w)
	}
	wg.Wait()

	a.mgr.mu.Lock()
	pendingReqs := len(a.mgr.pendingByReq)
	pendingSessions := len(a.mgr.pendingBySession)
	a.mgr.mu.Unlock()
	require.Zero(t, pendingReqs)
	require.Zero(t, pendingSessions)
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

// A turn the engine rejected with an error status and no usage allocated no KV,
// so it must not commit its byte estimate as the session's footprint.
func TestErrorStatusWithoutUsageCommitsNothing(t *testing.T) {
	tests := []struct {
		name          string
		headers       map[string]string
		cause         fwkrh.TerminationCause
		usage         int
		wantCommitted int64
	}{
		{"400 without usage", map[string]string{":status": "400"}, fwkrh.TerminationCauseNatural, 0, 120},
		{"503 without usage", map[string]string{":status": "503"}, fwkrh.TerminationCauseNatural, 0, 120},
		{"bare status header", map[string]string{"status": "429"}, fwkrh.TerminationCauseNatural, 0, 120},
		{"grpc_error_without_usage", map[string]string{":status": "200", "grpc-status": "13"}, fwkrh.TerminationCauseError, 0, 120},
		{"grpc_error_with_usage", map[string]string{":status": "200", "grpc-status": "13"}, fwkrh.TerminationCauseError, 80, 80},
		{"grpc_ok_without_usage", map[string]string{":status": "200", "grpc-status": "0"}, fwkrh.TerminationCauseNatural, 0, 500},
		{"400 with usage", map[string]string{":status": "400"}, fwkrh.TerminationCauseNatural, 80, 80},
		{"200 without usage", map[string]string{":status": "200"}, fwkrh.TerminationCauseNatural, 0, 500},
		{"no status header", nil, fwkrh.TerminationCauseNatural, 0, 500},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			a := newTestAgent(testConfig())
			ep := schedEndpoint("pod-a", 0, 0)
			runTurn(t, a, "s1", ep, 480, 120) // committed 120

			req := startTurn(t, a, "s1", ep, 2000) // estimate 500
			a.ResponseBody(context.Background(), req, &fwkrh.Response{
				StartOfStream:    true,
				EndOfStream:      true,
				TerminationCause: tt.cause,
				Headers:          tt.headers,
				Usage:            fwkrequest.Usage{TotalTokens: tt.usage, PromptTokens: tt.usage},
			}, nil)

			s, ok := sessionOf(a, "s1")
			require.True(t, ok)
			require.Equal(t, int64(0), s.inflightTokens)
			require.Equal(t, tt.wantCommitted, s.committedTokens)
		})
	}
}
