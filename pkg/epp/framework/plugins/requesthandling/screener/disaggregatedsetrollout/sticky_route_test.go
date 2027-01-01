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

package disaggregatedsetrollout

import (
	"fmt"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/common/trafficsplit"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/screener/disaggregatedsetrollout/stickytable"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

// newRoutedStickyScreener returns a sticky Screener over the unlisted stable
// revision s1 and the class canary, which team-a's requests are routed to.
func newRoutedStickyScreener(t *testing.T, percent map[string]float64) *Screener {
	t.Helper()
	config := stickyConfig()
	config.RevisionGating.TrafficSplit = &TrafficSplit{
		LabelKey: testClassLabel,
		Percent:  percent,
		Routes:   []trafficsplit.Route{{To: "canary", Values: []string{"team-a"}}},
	}
	screener := newStickyScreener(t, config, nil)
	seedClassPods(t, screener, "s1", "stable", 4)
	return screener
}

// seedClassPods adds count Ready Pods of each role to revision.
func seedClassPods(t *testing.T, screener *Screener, revision, class string, count int) {
	t.Helper()
	for i := range count {
		for _, role := range []string{"prefill", "decode"} {
			seedPods(t, screener, classPod(fmt.Sprintf("%s-%s-%d", revision, role, i), revision, role, class))
		}
	}
}

func routedTurn(session, n int) *fwksched.InferenceRequest {
	request := sessionTurn(session, n)
	request.Headers[metadata.FlowFairnessIDKey] = "team-a"
	return request
}

func storedEntry(t *testing.T, screener *Screener, session int) stickytable.Entry {
	t.Helper()
	entry, ok := assignment(screener.sticky, nil, mustKey(t, screener, sessionTurn(session, 0)), time.Now(), time.Hour)
	require.True(t, ok, "session %d has no assignment", session)
	return entry
}

func TestStickyAffinityKeepsRoutedSessionsThroughARolloutOfTheirClass(t *testing.T) {
	for name, percent := range map[string]map[string]float64{
		"class_only_routes_reach":    nil,
		"class_with_a_small_percent": {"canary": 5},
	} {
		t.Run(name, func(t *testing.T) {
			screener := newRoutedStickyScreener(t, percent)
			seedClassPods(t, screener, "c1", "canary", 3)
			pool := candidateRevisions("s1", "c1", "c2")
			for s := range testSessions {
				require.Equal(t, "c1", screenedRevision(t, screener, routedTurn(s, 0), pool))
			}
			// The class rolls out: its new revision c2 takes most of it.
			seedClassPods(t, screener, "c2", "canary", 9)
			for s := range testSessions {
				require.Equal(t, "c1", screenedRevision(t, screener, routedTurn(s, 1), pool), "routed session %d moved within its class", s)
			}
		})
	}
}

func TestStickyAffinityKeepsAssignmentsAcrossRouteMismatches(t *testing.T) {
	screener := newRoutedStickyScreener(t, nil)
	seedClassPods(t, screener, "c1", "canary", 4)
	pool := candidateRevisions("s1", "c1")

	// A routed session is served by default traffic for a turn that does not
	// match the route, and keeps its assignment.
	require.Equal(t, "c1", screenedRevision(t, screener, routedTurn(0, 0), pool))
	require.Equal(t, "s1", screenedRevision(t, screener, sessionTurn(0, 1), pool))
	entry := storedEntry(t, screener, 0)
	require.Equal(t, "c1", entry.Revision, "an unrouted turn reassigned the session")
	require.Zero(t, entry.Generation, "an unrouted turn re-picked the session")

	// A default session keeps its assignment through a routed turn.
	require.Equal(t, "s1", screenedRevision(t, screener, sessionTurn(1, 0), pool))
	require.Equal(t, "c1", screenedRevision(t, screener, routedTurn(1, 1), pool))
	entry = storedEntry(t, screener, 1)
	require.Equal(t, "s1", entry.Revision, "a routed turn reassigned the session")
	require.Zero(t, entry.Generation, "a routed turn re-picked the session")
}

func TestStickyAffinityMovesSessionsOffAClassNothingReaches(t *testing.T) {
	screener := newRoutedStickyScreener(t, nil)
	seedClassPods(t, screener, "c1", "canary", 4)
	pool := candidateRevisions("s1", "c1")
	require.Equal(t, "c1", screenedRevision(t, screener, routedTurn(0, 0), pool))

	// The canary is removed as the README describes: percent 0 and no route.
	screener.mu.Lock()
	screener.split = &TrafficSplit{LabelKey: testClassLabel, Percent: map[string]float64{"canary": 0}}
	screener.rebuildDistributionLocked()
	screener.mu.Unlock()
	require.Equal(t, "s1", screenedRevision(t, screener, routedTurn(0, 1), pool))
	entry := storedEntry(t, screener, 0)
	require.Equal(t, "s1", entry.Revision, "the session stays assigned to a class no traffic reaches")
	require.EqualValues(t, 1, entry.Generation)
}

func TestStickyAffinityANarrowedRoutedRequestIsNotAssignedOutsideItsRoute(t *testing.T) {
	screener := newRoutedStickyScreener(t, nil)
	seedClassPods(t, screener, "c1", "canary", 4)
	// The first turn's endpoints lack the class, so the default serves it.
	require.Equal(t, "s1", screenedRevision(t, screener, routedTurn(0, 0), candidateRevisions("s1")))
	require.Equal(t, "c1", storedEntry(t, screener, 0).Revision, "a narrowed first turn assigned the session outside its route")
}

func TestReachableRevisionsLeavesOutARouteEarlierOnesTakeOver(t *testing.T) {
	route := func(to, header string, values ...string) trafficsplit.Route {
		return trafficsplit.Route{To: to, Header: header, Values: values}
	}
	for name, tc := range map[string]struct {
		routes []trafficsplit.Route
		want   []string
	}{
		"every_value_taken":   {[]trafficsplit.Route{route("a", "x-team", "1", "2"), route("b", "X-Team", "2")}, []string{"rev-a"}},
		"one_value_left":      {[]trafficsplit.Route{route("a", "x-team", "1"), route("b", "x-team", "1", "2")}, []string{"rev-a", "rev-b"}},
		"another_header":      {[]trafficsplit.Route{route("a", "x-team", "1"), route("b", "x-user", "1")}, []string{"rev-a", "rev-b"}},
		"taken_by_two_routes": {[]trafficsplit.Route{route("a", "x-team", "1"), route("a", "x-team", "2"), route("b", "x-team", "1", "2")}, []string{"rev-a"}},
	} {
		t.Run(name, func(t *testing.T) {
			config := stickyConfig()
			config.RevisionGating.TrafficSplit = &TrafficSplit{LabelKey: testClassLabel, Routes: tc.routes}
			screener := newStickyScreener(t, config, nil)
			seedClassPods(t, screener, "rev-a", "a", 1)
			seedClassPods(t, screener, "rev-b", "b", 1)
			got := screener.distributionSnapshot().reachable
			require.Len(t, got, len(tc.want))
			for _, revision := range tc.want {
				require.Contains(t, got, revision)
			}
		})
	}
}

func TestStickyAffinityStoresNothingWhileTheMatchedRouteHasNoCoveredRevision(t *testing.T) {
	screener := newRoutedStickyScreener(t, nil)
	pool := candidateRevisions("s1", "c1", "c2")
	notLoaded := stickyCount(stickyNotLoaded)
	for s := range testSessions {
		require.Equal(t, "s1", screenedRevision(t, screener, routedTurn(s, 0), pool), "the default did not serve a route with no covered revision")
	}
	require.Zero(t, screener.sticky.Len(), "a routed session was assigned outside its route")
	require.InDelta(t, 0, stickyCount(stickyNotLoaded)-notLoaded, 0, "a loaded table counted a session as served before it loaded")

	// Once the class is covered, the sessions are assigned in it and stay
	// through its rollout.
	seedClassPods(t, screener, "c1", "canary", 3)
	for s := range testSessions {
		require.Equal(t, "c1", screenedRevision(t, screener, routedTurn(s, 1), pool))
	}
	seedClassPods(t, screener, "c2", "canary", 9)
	for s := range testSessions {
		require.Equal(t, "c1", screenedRevision(t, screener, routedTurn(s, 2), pool), "routed session %d moved within its class", s)
	}
}

func TestStickyAffinityKeepsADefaultAssignmentWhileTheMatchedRouteIsUncovered(t *testing.T) {
	screener := newRoutedStickyScreener(t, nil)
	pool := candidateRevisions("s1", "s2")
	require.Equal(t, "s1", screenedRevision(t, screener, sessionTurn(0, 0), pool))
	seedClassPods(t, screener, "s2", "stable", 40)
	require.Equal(t, "s1", screenedRevision(t, screener, routedTurn(0, 1), pool), "the held default assignment did not serve the fallback")
	require.Zero(t, storedEntry(t, screener, 0).Generation)
}
