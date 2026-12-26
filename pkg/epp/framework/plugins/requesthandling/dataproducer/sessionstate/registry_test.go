/*
Copyright 2026 The Kubernetes Authors.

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
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
)

func registrySessionCount(registry *SessionStateRegistry) int {
	registry.mu.Lock()
	defer registry.mu.Unlock()
	return len(registry.sessions)
}

func registryBucketSessions(registry *SessionStateRegistry, endpoint string) []SessionState {
	registry.mu.Lock()
	bucket := registry.byEndpoint[endpoint]
	registry.mu.Unlock()
	if bucket == nil {
		return nil
	}
	return bucket.sessions()
}

func setRegistrySessionTimes(t *testing.T, registry *SessionStateRegistry, identity string, firstSeenAt, lastSeenAt time.Time) {
	t.Helper()
	registry.mu.Lock()
	defer registry.mu.Unlock()
	record, ok := registry.sessions[identity]
	require.True(t, ok)
	record.firstSeenAt = firstSeenAt
	record.state.LastSeenAt = lastSeenAt
	registry.syncRecordLocked(identity, record)
}

func setRegistryLastResponseAt(t *testing.T, registry *SessionStateRegistry, identity string, lastResponseAt time.Time) {
	t.Helper()
	registry.mu.Lock()
	defer registry.mu.Unlock()
	record, ok := registry.sessions[identity]
	require.True(t, ok)
	record.state.LastResponseAt = lastResponseAt
	registry.syncRecordLocked(identity, record)
}

func TestRegistryGetState(t *testing.T) {
	t.Parallel()

	registry := &SessionStateRegistry{}
	beforeFirst := time.Now()
	state := registry.GetState("session-a")
	afterFirst := time.Now()
	assert.Equal(t, "session-a", state.SessionID)
	assert.Zero(t, state.TurnsTaken)
	assert.Zero(t, state.Duration)
	assert.False(t, state.LastSeenAt.Before(beforeFirst))
	assert.False(t, state.LastSeenAt.After(afterFirst))
	assert.Zero(t, state.InFlightRequests)
	assert.Zero(t, state.CompletedRequests)
	assert.Zero(t, state.TotalInputTokens)
	assert.Zero(t, state.TotalOutputTokens)
	assert.Empty(t, state.Endpoint)
	assert.Zero(t, state.ContextTokens)
	assert.Zero(t, state.InFlightTokens)
	assert.Zero(t, state.ContextSize())

	start := time.Now().Add(-2 * time.Minute)
	setRegistrySessionTimes(t, registry, "session-a", start, start)
	beforeSecond := time.Now()
	state = registry.GetState("session-a")
	afterSecond := time.Now()
	assert.GreaterOrEqual(t, state.Duration, beforeSecond.Sub(start))
	assert.LessOrEqual(t, state.Duration, afterSecond.Sub(start))
	assert.Equal(t, start, state.LastSeenAt)
}

func TestRegistryRecordsDispatchAndResponse(t *testing.T) {
	t.Parallel()

	registry := &SessionStateRegistry{}
	registry.RecordDispatch("session-a", "req-1", "default/pod-a", 10, attrprefix.PromptBlockHashes{})
	state := registry.GetState("session-a")
	assert.Equal(t, "session-a", state.SessionID)
	assert.Equal(t, "default/pod-a", state.Endpoint)
	assert.Equal(t, int64(1), state.TurnsTaken)
	assert.Equal(t, int64(1), state.InFlightRequests)
	assert.Equal(t, int64(10), state.InFlightTokens)
	assert.Equal(t, int64(10), state.ContextSize())
	assert.Zero(t, state.CompletedRequests)

	registry.RecordResponse("session-a", "req-1", true, TurnUsage{InputTokens: 12, OutputTokens: 34, TotalTokens: 46}, ResponseSignal{})
	state = registry.GetState("session-a")
	assert.Equal(t, int64(1), state.TurnsTaken)
	assert.Zero(t, state.InFlightRequests)
	assert.Zero(t, state.InFlightTokens)
	assert.Equal(t, int64(1), state.CompletedRequests)
	assert.Equal(t, int64(12), state.TotalInputTokens)
	assert.Equal(t, int64(34), state.TotalOutputTokens)
	assert.Equal(t, int64(46), state.ContextTokens)
	assert.Equal(t, int64(46), state.ContextSize())
}

func TestRegistryIgnoresEmptyIdentityOrRequestID(t *testing.T) {
	t.Parallel()

	registry := &SessionStateRegistry{}
	registry.RecordDispatch("", "req-1", "default/pod-a", 100, attrprefix.PromptBlockHashes{})
	registry.RecordDispatch("session-a", "", "default/pod-a", 100, attrprefix.PromptBlockHashes{})
	assert.Zero(t, registrySessionCount(registry))
	assert.Empty(t, registryBucketSessions(registry, "default/pod-a"))

	registry.RecordDispatch("session-a", "req-1", "default/pod-a", 100, attrprefix.PromptBlockHashes{})
	registry.RecordResponse("", "req-1", true, TurnUsage{TotalTokens: 500}, ResponseSignal{})
	registry.RecordResponse("session-a", "", true, TurnUsage{TotalTokens: 500}, ResponseSignal{})
	state := registry.GetState("session-a")
	assert.Equal(t, int64(1), state.InFlightRequests)
	assert.Equal(t, int64(100), state.InFlightTokens)
	assert.Zero(t, state.ContextTokens)
}

func TestRegistryRecordsAbnormalResponse(t *testing.T) {
	t.Parallel()

	registry := &SessionStateRegistry{}
	registry.RecordDispatch("session-a", "req-1", "default/pod-a", 150, attrprefix.PromptBlockHashes{})
	registry.RecordResponse("session-a", "req-1", false, TurnUsage{InputTokens: 12, OutputTokens: 34}, ResponseSignal{})
	state := registry.GetState("session-a")
	assert.Zero(t, state.InFlightRequests)
	assert.Zero(t, state.InFlightTokens)
	assert.Zero(t, state.CompletedRequests)
	assert.Zero(t, state.TotalInputTokens)
	assert.Zero(t, state.TotalOutputTokens)
	assert.Equal(t, int64(150), state.ContextTokens)

	registry.RecordResponse("session-a", "req-1", true, TurnUsage{InputTokens: 1, OutputTokens: 2, TotalTokens: 3}, ResponseSignal{})
	state = registry.GetState("session-a")
	assert.Zero(t, state.InFlightRequests)
	assert.Zero(t, state.InFlightTokens)
	assert.Zero(t, state.CompletedRequests)
	assert.Zero(t, state.TotalInputTokens)
	assert.Zero(t, state.TotalOutputTokens)
	assert.Equal(t, int64(150), state.ContextTokens)
}

func TestRegistrySessionsAreIsolated(t *testing.T) {
	t.Parallel()

	registry := &SessionStateRegistry{}
	registry.RecordDispatch("session-a", "req-1", "", 0, attrprefix.PromptBlockHashes{})
	other := registry.GetState("session-b")
	assert.Zero(t, other.TurnsTaken)
	assert.Zero(t, other.InFlightRequests)

	state := registry.GetState("session-a")
	assert.Equal(t, int64(1), state.TurnsTaken)
	assert.Equal(t, int64(1), state.InFlightRequests)
	assert.Equal(t, 2, registrySessionCount(registry))
}

func TestRegistryEvictsIdleSessions(t *testing.T) {
	t.Parallel()

	registry := &SessionStateRegistry{}
	registry.RecordDispatch("session-a", "req-1", "default/pod-a", 50, attrprefix.PromptBlockHashes{})
	ttl := time.Hour
	start := time.Now().Add(-2 * ttl)
	setRegistrySessionTimes(t, registry, "session-a", start, start)

	registry.EvictIdle(start.Add(ttl+time.Nanosecond), ttl)
	assert.Equal(t, 1, registrySessionCount(registry), "a session with an in-flight request must remain")

	registry.RecordResponse("session-a", "req-1", false, TurnUsage{InputTokens: 0, OutputTokens: 0}, ResponseSignal{})
	setRegistryLastResponseAt(t, registry, "session-a", start)
	registry.EvictIdle(start.Add(ttl), ttl)
	assert.Equal(t, 1, registrySessionCount(registry), "a session at the TTL boundary must remain")

	registry.EvictIdle(start.Add(ttl+time.Nanosecond), ttl)
	assert.Zero(t, registrySessionCount(registry))
	assert.Empty(t, registryBucketSessions(registry, "default/pod-a"))
	registry.mu.Lock()
	_, podStillIndexed := registry.byEndpoint["default/pod-a"]
	registry.mu.Unlock()
	assert.False(t, podStillIndexed, "evicting the last session on a pod must delete the empty inner map")

	state := registry.GetState("session-a")
	assert.Zero(t, state.TurnsTaken)
	assert.Zero(t, state.Duration)
	assert.Empty(t, state.Endpoint)
	assert.Zero(t, state.ContextTokens)
}

func TestRegistryPendingRequestIDMovesToNewerObservation(t *testing.T) {
	t.Parallel()

	registry := &SessionStateRegistry{}
	registry.observe("session-a", "request-1")
	// The same request ID observed for another session moves its pending entry.
	registry.observe("session-b", "request-1")

	ttl := time.Hour
	start := time.Now().Add(-2 * ttl)
	setRegistrySessionTimes(t, registry, "session-a", start, start)
	setRegistrySessionTimes(t, registry, "session-b", start, start)
	registry.EvictIdle(time.Now(), ttl)
	assert.Equal(t, 1, registrySessionCount(registry), "only the session holding the pending entry must remain")

	registry.ReleasePending("request-1")
	registry.EvictIdle(time.Now(), ttl)
	assert.Zero(t, registrySessionCount(registry))
}

func TestRegistryEvictionCountsResponseActivity(t *testing.T) {
	t.Parallel()

	registry := &SessionStateRegistry{}
	registry.RecordDispatch("session-a", "req-1", "", 0, attrprefix.PromptBlockHashes{})
	ttl := time.Hour
	start := time.Now().Add(-2 * ttl)
	setRegistrySessionTimes(t, registry, "session-a", start, start)
	registry.RecordResponse("session-a", "req-1", true, TurnUsage{}, ResponseSignal{})
	responseAt := start.Add(ttl)
	setRegistryLastResponseAt(t, registry, "session-a", responseAt)

	registry.EvictIdle(start.Add(ttl+time.Nanosecond), ttl)
	assert.Equal(t, 1, registrySessionCount(registry), "a response newer than the TTL must keep the session")

	registry.EvictIdle(responseAt.Add(ttl+time.Nanosecond), ttl)
	assert.Zero(t, registrySessionCount(registry))
}

func TestRegistryRecordsResponseTimeAndCachedTokens(t *testing.T) {
	t.Parallel()

	registry := &SessionStateRegistry{}
	registry.RecordDispatch("session-a", "req-1", "", 0, attrprefix.PromptBlockHashes{})
	registry.RecordDispatch("session-a", "req-2", "", 0, attrprefix.PromptBlockHashes{})

	before := time.Now()
	registry.RecordResponse("session-a", "req-1", false, TurnUsage{InputTokens: 9, CachedTokens: 9}, ResponseSignal{})
	state := registry.GetState("session-a")
	assert.False(t, state.LastResponseAt.Before(before), "an abnormal end still records the response time")
	assert.Zero(t, state.TotalCachedTokens)

	registry.RecordResponse("session-a", "req-2", true, TurnUsage{InputTokens: 10, OutputTokens: 2, CachedTokens: 8}, ResponseSignal{})
	state = registry.GetState("session-a")
	assert.Equal(t, int64(8), state.TotalCachedTokens)
	assert.Equal(t, int64(10), state.TotalInputTokens)
	assert.Equal(t, int64(12), state.ContextTokens)
}

func TestRegistryZeroTTLDisablesEviction(t *testing.T) {
	t.Parallel()

	registry := &SessionStateRegistry{}
	registry.GetState("session-a")
	registry.EvictIdle(time.Now().Add(24*time.Hour), 0)
	assert.Equal(t, 1, registrySessionCount(registry))
}

func TestRegistryConcurrentUpdates(t *testing.T) {
	t.Parallel()

	registry := &SessionStateRegistry{}
	const requests = 100

	var wg sync.WaitGroup
	for i := range requests {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			reqID := fmt.Sprintf("req-%d", idx)
			registry.RecordDispatch("session-a", reqID, "default/pod-a", 10, attrprefix.PromptBlockHashes{})
			registry.RecordResponse("session-a", reqID, true, TurnUsage{InputTokens: 2, OutputTokens: 3, TotalTokens: 5}, ResponseSignal{})
		}(i)
	}
	wg.Wait()

	state := registry.GetState("session-a")
	assert.Equal(t, int64(requests), state.TurnsTaken)
	assert.Zero(t, state.InFlightRequests)
	assert.Zero(t, state.InFlightTokens)
	assert.Equal(t, int64(requests), state.CompletedRequests)
	assert.Equal(t, int64(2*requests), state.TotalInputTokens)
	assert.Equal(t, int64(3*requests), state.TotalOutputTokens)
	assert.Equal(t, int64(5), state.ContextTokens)
}

func TestEstimatePromptTokensAndContextSize(t *testing.T) {
	t.Parallel()

	assert.Equal(t, int64(1), EstimatePromptTokens(-10))
	assert.Equal(t, int64(1), EstimatePromptTokens(0))
	assert.Equal(t, int64(1), EstimatePromptTokens(3))
	assert.Equal(t, int64(1), EstimatePromptTokens(4))
	assert.Equal(t, int64(100), EstimatePromptTokens(400))

	assert.Equal(t, int64(300), (SessionState{ContextTokens: 300, InFlightTokens: 200}).ContextSize())
	assert.Equal(t, int64(700), (SessionState{ContextTokens: 300, InFlightTokens: 700}).ContextSize())
}

func TestRegistryParallelInFlightSettlesIndependently(t *testing.T) {
	t.Parallel()

	registry := &SessionStateRegistry{}
	registry.RecordDispatch("session-a", "turn-1", "default/pod-a", 100, attrprefix.PromptBlockHashes{})
	registry.RecordResponse("session-a", "turn-1", true, TurnUsage{TotalTokens: 300}, ResponseSignal{})

	// Two parallel requests overlap on the same session and settle out of order.
	registry.RecordDispatch("session-a", "big", "default/pod-a", 500, attrprefix.PromptBlockHashes{})
	registry.RecordDispatch("session-a", "small", "default/pod-a", 100, attrprefix.PromptBlockHashes{})

	state := registry.GetState("session-a")
	assert.Equal(t, int64(2), state.InFlightRequests)
	assert.Equal(t, int64(600), state.InFlightTokens)
	assert.Equal(t, int64(600), state.ContextSize())

	registry.RecordResponse("session-a", "small", false, TurnUsage{}, ResponseSignal{})
	state = registry.GetState("session-a")
	assert.Equal(t, int64(1), state.InFlightRequests)
	assert.Equal(t, int64(500), state.InFlightTokens)
	assert.Equal(t, int64(300), state.ContextTokens, "small aborted turn must not shrink ContextTokens")
	assert.Equal(t, int64(500), state.ContextSize())

	registry.RecordResponse("session-a", "big", true, TurnUsage{TotalTokens: 520}, ResponseSignal{})
	state = registry.GetState("session-a")
	assert.Zero(t, state.InFlightRequests)
	assert.Zero(t, state.InFlightTokens)
	assert.Equal(t, int64(520), state.ContextTokens)
	assert.Equal(t, int64(520), state.ContextSize())
}

func TestRegistryDuplicateDispatchDoesNotDoubleCharge(t *testing.T) {
	t.Parallel()

	registry := &SessionStateRegistry{}
	registry.RecordDispatch("session-a", "req-1", "default/pod-a", 120, attrprefix.PromptBlockHashes{})
	// A duplicate dispatch for an already in-flight requestID must not
	// double-charge InFlightTokens or move the session's endpoint binding.
	registry.RecordDispatch("session-a", "req-1", "default/pod-b", 240, attrprefix.PromptBlockHashes{})

	state := registry.GetState("session-a")
	assert.Equal(t, int64(1), state.TurnsTaken)
	assert.Equal(t, int64(1), state.InFlightRequests)
	assert.Equal(t, int64(120), state.InFlightTokens)
	assert.Equal(t, "default/pod-a", state.Endpoint)
	assert.Empty(t, registryBucketSessions(registry, "default/pod-b"))
	require.Len(t, registryBucketSessions(registry, "default/pod-a"), 1)

	// An untracked response ID leaves the live in-flight request intact.
	registry.RecordResponse("session-a", "req-other", true, TurnUsage{TotalTokens: 999}, ResponseSignal{})
	state = registry.GetState("session-a")
	assert.Equal(t, int64(1), state.InFlightRequests)
	assert.Equal(t, int64(120), state.InFlightTokens)

	registry.RecordResponse("session-a", "req-1", true, TurnUsage{TotalTokens: 200}, ResponseSignal{})
	state = registry.GetState("session-a")
	assert.Zero(t, state.InFlightRequests)
	assert.Zero(t, state.InFlightTokens)
	assert.Equal(t, int64(200), state.ContextTokens)
}

func TestRegistryResponseDoesNotAffectOtherSession(t *testing.T) {
	t.Parallel()

	registry := &SessionStateRegistry{}
	registry.RecordDispatch("session-a", "req-from-a", "default/pod-a", 100, attrprefix.PromptBlockHashes{})
	registry.RecordDispatch("session-b", "req-from-b", "default/pod-b", 200, attrprefix.PromptBlockHashes{})

	// Settling session-b with session-a's requestID must not touch either session.
	registry.RecordResponse("session-b", "req-from-a", true, TurnUsage{TotalTokens: 999}, ResponseSignal{})
	stateA := registry.GetState("session-a")
	stateB := registry.GetState("session-b")
	assert.Equal(t, int64(1), stateA.InFlightRequests)
	assert.Equal(t, int64(100), stateA.InFlightTokens)
	assert.Zero(t, stateA.ContextTokens)
	assert.Equal(t, int64(1), stateB.InFlightRequests)
	assert.Equal(t, int64(200), stateB.InFlightTokens)
	assert.Zero(t, stateB.ContextTokens)

	// Each session's own requestID still settles normally.
	registry.RecordResponse("session-a", "req-from-a", true, TurnUsage{TotalTokens: 150}, ResponseSignal{})
	registry.RecordResponse("session-b", "req-from-b", true, TurnUsage{TotalTokens: 250}, ResponseSignal{})
	stateA = registry.GetState("session-a")
	stateB = registry.GetState("session-b")
	assert.Zero(t, stateA.InFlightRequests)
	assert.Zero(t, stateA.InFlightTokens)
	assert.Equal(t, int64(150), stateA.ContextTokens)
	assert.Zero(t, stateB.InFlightRequests)
	assert.Zero(t, stateB.InFlightTokens)
	assert.Equal(t, int64(250), stateB.ContextTokens)
}

func TestRegistryContextTokensFallbackOnEmptyUsage(t *testing.T) {
	t.Parallel()

	registry := &SessionStateRegistry{}
	registry.RecordDispatch("session-a", "req-1", "default/pod-a", 400, attrprefix.PromptBlockHashes{})
	registry.RecordResponse("session-a", "req-1", true, TurnUsage{}, ResponseSignal{})
	state := registry.GetState("session-a")
	assert.Equal(t, int64(400), state.ContextTokens)

	// A smaller estimate on a turn without usage must not shrink ContextTokens.
	registry.RecordDispatch("session-a", "req-2", "default/pod-a", 150, attrprefix.PromptBlockHashes{})
	registry.RecordResponse("session-a", "req-2", true, TurnUsage{}, ResponseSignal{})
	state = registry.GetState("session-a")
	assert.Equal(t, int64(400), state.ContextTokens)
}

func TestRegistryMovesSessionBetweenEndpointsAndUnregistersEndpoint(t *testing.T) {
	t.Parallel()

	registry := &SessionStateRegistry{}
	epA := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-a"}}, nil)
	epB := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-b"}}, nil)
	viewA := registry.RegisterEndpoint("default/pod-a", epA)
	viewB := registry.RegisterEndpoint("default/pod-b", epB)

	registry.RecordDispatch("session-a", "req-1", "default/pod-a", 100, attrprefix.PromptBlockHashes{})
	registry.RecordResponse("session-a", "req-1", true, TurnUsage{TotalTokens: 250}, ResponseSignal{})
	registry.RecordDispatch("session-b", "req-2", "default/pod-a", 80, attrprefix.PromptBlockHashes{})

	assert.Len(t, viewA.Sessions(), 2)

	// Move session-a from pod-a to pod-b.
	registry.RecordDispatch("session-a", "req-3", "default/pod-b", 300, attrprefix.PromptBlockHashes{})
	assert.Equal(t, "default/pod-b", registry.GetState("session-a").Endpoint)

	podASessions := viewA.Sessions()
	require.Len(t, podASessions, 1)
	assert.Equal(t, "session-b", podASessions[0].SessionID)

	podBSessions := viewB.Sessions()
	require.Len(t, podBSessions, 1)
	assert.Equal(t, "session-a", podBSessions[0].SessionID)
	assert.Equal(t, int64(300), podBSessions[0].ContextSize())

	// Unregistering pod-a clears session-b's Endpoint while preserving its history.
	assert.True(t, registry.UnregisterEndpoint("default/pod-a", epA))
	assert.Empty(t, viewA.Sessions())
	stateB := registry.GetState("session-b")
	assert.Empty(t, stateB.Endpoint)
	assert.Equal(t, int64(1), stateB.TurnsTaken)
	assert.Equal(t, int64(80), stateB.InFlightTokens)
	assert.Len(t, viewB.Sessions(), 1)
}

func TestRegistryAbnormalResponseIgnoresPartialTotalTokens(t *testing.T) {
	t.Parallel()

	registry := &SessionStateRegistry{}
	registry.RecordDispatch("session-a", "req-1", "default/pod-a", 200, attrprefix.PromptBlockHashes{})
	registry.RecordResponse("session-a", "req-1", true, TurnUsage{TotalTokens: 500}, ResponseSignal{})

	// An aborted stream carrying partial TotalTokens must not shrink ContextTokens.
	registry.RecordDispatch("session-a", "req-2", "default/pod-a", 150, attrprefix.PromptBlockHashes{})
	registry.RecordResponse("session-a", "req-2", false, TurnUsage{InputTokens: 10, OutputTokens: 5, TotalTokens: 15}, ResponseSignal{})
	state := registry.GetState("session-a")
	assert.Equal(t, int64(500), state.ContextTokens)
	assert.Equal(t, int64(1), state.CompletedRequests)

	// An aborted stream with a larger prompt estimate raises ContextTokens to the estimate.
	registry.RecordDispatch("session-a", "req-3", "default/pod-a", 700, attrprefix.PromptBlockHashes{})
	registry.RecordResponse("session-a", "req-3", false, TurnUsage{TotalTokens: 20}, ResponseSignal{})
	state = registry.GetState("session-a")
	assert.Equal(t, int64(700), state.ContextTokens)
}

func TestRegistryEvictIdleAndRebindUpdateRegisteredViews(t *testing.T) {
	t.Parallel()

	registry := &SessionStateRegistry{}
	epA := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-a"}}, nil)
	epB := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-b"}}, nil)
	viewA := registry.RegisterEndpoint("default/pod-a", epA)
	viewB := registry.RegisterEndpoint("default/pod-b", epB)

	registry.RecordDispatch("s1", "r1", "default/pod-a", 100, attrprefix.PromptBlockHashes{})
	registry.RecordResponse("s1", "r1", true, TurnUsage{TotalTokens: 300}, ResponseSignal{})
	registry.RecordDispatch("s2", "r2", "default/pod-a", 100, attrprefix.PromptBlockHashes{})
	registry.RecordResponse("s2", "r2", true, TurnUsage{TotalTokens: 200}, ResponseSignal{})
	registry.RecordDispatch("s3", "r3", "default/pod-a", 100, attrprefix.PromptBlockHashes{})
	registry.RecordResponse("s3", "r3", true, TurnUsage{TotalTokens: 150}, ResponseSignal{})

	now := time.Now()
	t1 := now.Add(-3 * time.Hour)
	t2 := now.Add(-2 * time.Hour)
	t3 := now.Add(-10 * time.Minute)
	setRegistrySessionTimes(t, registry, "s1", t1, t1)
	setRegistryLastResponseAt(t, registry, "s1", t1)
	setRegistrySessionTimes(t, registry, "s2", t2, t2)
	setRegistryLastResponseAt(t, registry, "s2", t2)
	setRegistrySessionTimes(t, registry, "s3", t3, t3)
	setRegistryLastResponseAt(t, registry, "s3", t3)

	assert.Equal(t, int64(650), viewA.TotalContextTokens())

	// Evicting s1 updates viewA's totals and lookup.
	registry.EvictIdle(now, 150*time.Minute)
	assert.Equal(t, int64(350), viewA.TotalContextTokens())
	assert.Len(t, viewA.Sessions(), 2)
	_, found := viewA.Session("s1")
	assert.False(t, found)

	// Rebinding s2 to pod-b updates both pod-a and pod-b views.
	registry.RecordDispatch("s2", "r2b", "default/pod-b", 250, attrprefix.PromptBlockHashes{})
	registry.RecordResponse("s2", "r2b", true, TurnUsage{TotalTokens: 260}, ResponseSignal{})
	assert.Equal(t, int64(150), viewA.TotalContextTokens())
	assert.Equal(t, int64(260), viewB.TotalContextTokens())

	// Evicting the remaining session clears viewA's aggregates while keeping the registered view.
	registry.EvictIdle(now.Add(2*time.Hour), time.Hour)
	assert.Empty(t, viewA.Sessions())
	assert.Zero(t, viewA.TotalContextTokens())
}

func TestRegistryDispatchToUnregisteredEndpointKeepsExistingBinding(t *testing.T) {
	t.Parallel()

	registry := &SessionStateRegistry{}
	epA := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-a"}}, nil)
	viewA := registry.RegisterEndpoint("default/pod-a", epA)

	registry.RecordDispatch("s1", "r1", "default/pod-a", 100, attrprefix.PromptBlockHashes{})
	registry.RecordResponse("s1", "r1", true, TurnUsage{TotalTokens: 200}, ResponseSignal{})

	registry.RecordDispatch("s1", "r2", "default/pod-unregistered", 300, attrprefix.PromptBlockHashes{})
	state := registry.GetState("s1")
	assert.Equal(t, "default/pod-a", state.Endpoint)
	require.Len(t, viewA.Sessions(), 1)
	assert.Equal(t, int64(300), viewA.TotalContextTokens())
}

func TestRegistryConcurrentReadsAndLifecycle(t *testing.T) {
	t.Parallel()

	registry := &SessionStateRegistry{}
	epA := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-a"}}, nil)
	epB := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-b"}}, nil)
	viewA := registry.RegisterEndpoint("default/pod-a", epA)
	viewB := registry.RegisterEndpoint("default/pod-b", epB)
	var curViewB atomic.Pointer[EndpointSessions]
	curViewB.Store(&viewB)

	stop := make(chan struct{})
	var writerWG, readerWG sync.WaitGroup

	for w := range 4 {
		writerWG.Add(1)
		go func(worker int) {
			defer writerWG.Done()
			for i := range 100 {
				sid := fmt.Sprintf("session-%d", (worker*17+i)%12)
				reqID := fmt.Sprintf("req-%d-%d", worker, i)
				ep := "default/pod-a"
				if i%2 == 1 {
					ep = "default/pod-b"
				}
				obs := registry.observe(sid, reqID)
				_ = obs.state()
				if i%5 == 0 {
					registry.ReleasePending(reqID)
					continue
				}
				registry.RecordDispatch(sid, reqID, ep, 100+int64(i), attrprefix.PromptBlockHashes{})
				registry.RecordResponse(sid, reqID, i%3 != 0, TurnUsage{
					InputTokens:  80,
					OutputTokens: 20,
					TotalTokens:  100 + int64(i),
				}, ResponseSignal{})
				if i%20 == 0 {
					registry.EvictIdle(time.Now().Add(2*time.Hour), time.Hour)
				}
			}
		}(w)
	}

	writerWG.Add(1)
	go func() {
		defer writerWG.Done()
		cur := epB
		for i := range 20 {
			next := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-b"}}, nil)
			v := registry.RegisterEndpoint("default/pod-b", next)
			curViewB.Store(&v)
			if i%3 == 0 {
				registry.UnregisterEndpoint("default/pod-b", cur)
			}
			cur = next
		}
	}()

	for range 4 {
		readerWG.Add(1)
		go func() {
			defer readerWG.Done()
			for {
				select {
				case <-stop:
					return
				default:
				}
				for _, v := range []EndpointSessions{viewA, viewB, *curViewB.Load()} {
					_ = v.TotalContextTokens()
					_ = v.Sessions()
					_, _ = v.Session("session-0")
				}
			}
		}()
	}

	writerWG.Wait()
	close(stop)
	readerWG.Wait()
}

// assertIdleListConsistent checks that the idle list holds exactly the tracked
// sessions without pending or in-flight requests. An unbounded registry leaves
// the list unused.
func assertIdleListConsistent(t *testing.T, registry *SessionStateRegistry) {
	t.Helper()
	registry.mu.Lock()
	defer registry.mu.Unlock()
	idle := 0
	for identity, record := range registry.sessions {
		active := record.state.PendingRequests > 0 || record.state.InFlightRequests > 0
		if active {
			assert.Nil(t, record.idleElem, "active session %q must not be on the idle list", identity)
			continue
		}
		idle++
		if registry.maxSessions > 0 {
			if assert.NotNil(t, record.idleElem, "idle session %q must be on the idle list", identity) {
				assert.Same(t, record, record.idleElem.Value)
			}
		} else {
			assert.Nil(t, record.idleElem, "idle session %q must not hold an idle-list entry in an unbounded registry", identity)
		}
	}
	if registry.maxSessions > 0 {
		assert.Equal(t, idle, registry.idle.Len())
	} else {
		assert.Zero(t, registry.idle.Len())
	}
}

func registryHasSession(registry *SessionStateRegistry, identity string) bool {
	registry.mu.Lock()
	defer registry.mu.Unlock()
	_, ok := registry.sessions[identity]
	return ok
}

func TestRegistryEvictsLeastRecentlyActiveSessionAtBound(t *testing.T) {
	t.Parallel()

	registry := &SessionStateRegistry{maxSessions: 2}
	registry.RecordDispatch("session-a", "request-1", "", 0, attrprefix.PromptBlockHashes{})
	registry.RecordResponse("session-a", "request-1", true, TurnUsage{}, ResponseSignal{})
	registry.GetState("session-b")
	// A new turn makes session-a the most recently active session.
	registry.GetState("session-a")

	registry.GetState("session-c")
	assert.Equal(t, 2, registrySessionCount(registry))
	assert.False(t, registryHasSession(registry, "session-b"), "the least recently active session is evicted")
	assert.Equal(t, int64(1), registry.GetState("session-a").TurnsTaken, "a retained session keeps its history")
	assertIdleListConsistent(t, registry)
}

func TestRegistryBoundCountsResponseActivity(t *testing.T) {
	t.Parallel()

	registry := &SessionStateRegistry{maxSessions: 2}
	registry.RecordDispatch("session-a", "request-1", "", 0, attrprefix.PromptBlockHashes{})
	registry.GetState("session-b")
	// The response of session-a ends after session-b was last seen.
	registry.RecordResponse("session-a", "request-1", true, TurnUsage{}, ResponseSignal{})

	registry.GetState("session-c")
	assert.True(t, registryHasSession(registry, "session-a"))
	assert.False(t, registryHasSession(registry, "session-b"))
	assertIdleListConsistent(t, registry)
}

func TestRegistryBoundKeepsPendingAndInFlightSessions(t *testing.T) {
	t.Parallel()

	registry := &SessionStateRegistry{maxSessions: 1}
	registry.observe("session-a", "request-1")
	registry.GetState("session-b")
	assert.Equal(t, 2, registrySessionCount(registry), "a session with a pending request is not evicted")
	assertIdleListConsistent(t, registry)

	registry.RecordDispatch("session-a", "request-1", "", 0, attrprefix.PromptBlockHashes{})
	registry.GetState("session-c")
	assert.True(t, registryHasSession(registry, "session-a"), "a session with an in-flight request is not evicted")
	assert.False(t, registryHasSession(registry, "session-b"))
	assert.Equal(t, 2, registrySessionCount(registry))
	assertIdleListConsistent(t, registry)

	registry.RecordResponse("session-a", "request-1", true, TurnUsage{}, ResponseSignal{})
	assert.Equal(t, 2, registrySessionCount(registry))
	registry.GetState("session-d")
	assert.Equal(t, 1, registrySessionCount(registry), "the next new session evicts down to the bound")
	assert.True(t, registryHasSession(registry, "session-d"))
	assertIdleListConsistent(t, registry)
}

func TestRegistryBoundKeepsSessionWhoseRequestIsReleased(t *testing.T) {
	t.Parallel()

	registry := &SessionStateRegistry{maxSessions: 2}
	registry.observe("session-a", "request-1")
	registry.GetState("session-b")
	// The rejected request of session-a leaves after session-b was seen.
	registry.ReleasePending("request-1")
	assertIdleListConsistent(t, registry)

	registry.GetState("session-c")
	assert.True(t, registryHasSession(registry, "session-a"))
	assert.False(t, registryHasSession(registry, "session-b"))
	assertIdleListConsistent(t, registry)
}

func TestRegistryBoundAfterIdleEviction(t *testing.T) {
	t.Parallel()

	registry := &SessionStateRegistry{maxSessions: 2}
	registry.GetState("session-a")
	ttl := time.Hour
	start := time.Now().Add(-2 * ttl)
	setRegistrySessionTimes(t, registry, "session-a", start, start)
	registry.EvictIdle(time.Now(), ttl)
	require.Zero(t, registrySessionCount(registry))
	assertIdleListConsistent(t, registry)

	registry.GetState("session-b")
	// session-a returns as a new session, more recently active than session-b.
	registry.GetState("session-a")
	registry.GetState("session-c")
	assert.True(t, registryHasSession(registry, "session-a"))
	assert.False(t, registryHasSession(registry, "session-b"))
	assert.Equal(t, 2, registrySessionCount(registry))
	assertIdleListConsistent(t, registry)
}

func TestRegistryRequestMovingSessionsReleasesPrior(t *testing.T) {
	t.Parallel()

	registry := &SessionStateRegistry{maxSessions: 2}
	registry.observe("session-a", "request-1")
	// The same request observed under a new session leaves session-a idle.
	registry.observe("session-b", "request-1")
	assertIdleListConsistent(t, registry)

	registry.GetState("session-c")
	assert.False(t, registryHasSession(registry, "session-a"), "the session the request left is evictable")
	assert.True(t, registryHasSession(registry, "session-b"))
	assertIdleListConsistent(t, registry)
}

func TestRegistryZeroBoundIsUnbounded(t *testing.T) {
	t.Parallel()

	registry := &SessionStateRegistry{}
	for _, identity := range []string{"session-a", "session-b", "session-c"} {
		registry.GetState(identity)
	}
	assert.Equal(t, 3, registrySessionCount(registry))
	assertIdleListConsistent(t, registry)
}

func TestRegistryBoundUnderConcurrentSessions(t *testing.T) {
	t.Parallel()

	const maxSessions = 8
	registry := &SessionStateRegistry{maxSessions: maxSessions}
	var wg sync.WaitGroup
	for i := range 200 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			identity := fmt.Sprintf("session-%d", i)
			requestID := fmt.Sprintf("request-%d", i)
			registry.observe(identity, requestID)
			registry.RecordDispatch(identity, requestID, "", 0, attrprefix.PromptBlockHashes{})
			registry.RecordResponse(identity, requestID, true, TurnUsage{}, ResponseSignal{})
		}()
	}
	wg.Wait()
	assertIdleListConsistent(t, registry)

	// Sessions added above the bound while every session had a request in
	// flight are evicted by the next new session.
	registry.GetState("session-next")
	assert.Equal(t, maxSessions, registrySessionCount(registry))
	assertIdleListConsistent(t, registry)
}

func TestRegistryLifecycleStatusTransitions(t *testing.T) {
	t.Parallel()

	registry := &SessionStateRegistry{}

	// Initial state before any dispatch is new.
	beforeCreate := time.Now()
	s := registry.GetState("session-lifecycle")
	assert.Equal(t, LifecycleStatusNew, s.Status)
	assert.False(t, s.LastStateChangeAt.Before(beforeCreate))
	assert.Empty(t, s.LastFinishReason)
	assert.False(t, s.LastTurnHadToolCall)

	// Calling GetState again does not alter Status or LastStateChangeAt.
	initialChangeAt := s.LastStateChangeAt
	s = registry.GetState("session-lifecycle")
	assert.Equal(t, LifecycleStatusNew, s.Status)
	assert.Equal(t, initialChangeAt, s.LastStateChangeAt)

	// Dispatch moves new -> running.
	registry.RecordDispatch("session-lifecycle", "req-1", "default/pod-a", 100, attrprefix.PromptBlockHashes{})
	s = registry.GetState("session-lifecycle")
	assert.Equal(t, LifecycleStatusRunning, s.Status)
	assert.False(t, s.LastStateChangeAt.Before(initialChangeAt))
	runningChangeAt := s.LastStateChangeAt

	// Natural response with tool_calls moves running -> acting.
	registry.RecordResponse("session-lifecycle", "req-1", true, TurnUsage{TotalTokens: 120}, ResponseSignal{FinishReason: "tool_calls", HasToolCalls: true})
	s = registry.GetState("session-lifecycle")
	assert.Equal(t, LifecycleStatusActing, s.Status)
	assert.Equal(t, "tool_calls", s.LastFinishReason)
	assert.True(t, s.LastTurnHadToolCall)
	assert.False(t, s.LastStateChangeAt.Before(runningChangeAt))

	// Next dispatch moves acting -> running.
	registry.RecordDispatch("session-lifecycle", "req-2", "default/pod-a", 150, attrprefix.PromptBlockHashes{})
	s = registry.GetState("session-lifecycle")
	assert.Equal(t, LifecycleStatusRunning, s.Status)

	// Natural response with Anthropic stop_reason="tool_use" (even if HasToolCalls is false) moves running -> acting.
	registry.RecordResponse("session-lifecycle", "req-2", true, TurnUsage{TotalTokens: 180}, ResponseSignal{FinishReason: "tool_use"})
	s = registry.GetState("session-lifecycle")
	assert.Equal(t, LifecycleStatusActing, s.Status)
	assert.Equal(t, "tool_use", s.LastFinishReason)
	assert.True(t, s.LastTurnHadToolCall)

	// Natural response with stop moves running -> idle.
	registry.RecordDispatch("session-lifecycle", "req-3", "default/pod-a", 200, attrprefix.PromptBlockHashes{})
	registry.RecordResponse("session-lifecycle", "req-3", true, TurnUsage{TotalTokens: 250}, ResponseSignal{FinishReason: "stop"})
	s = registry.GetState("session-lifecycle")
	assert.Equal(t, LifecycleStatusIdle, s.Status)
	assert.Equal(t, "stop", s.LastFinishReason)
	assert.False(t, s.LastTurnHadToolCall)

	// Abnormal termination moves running -> idle without overwriting LastFinishReason/LastTurnHadToolCall.
	registry.RecordDispatch("session-lifecycle", "req-4", "default/pod-a", 210, attrprefix.PromptBlockHashes{})
	registry.RecordResponse("session-lifecycle", "req-4", false, TurnUsage{}, ResponseSignal{FinishReason: "tool_calls", HasToolCalls: true})
	s = registry.GetState("session-lifecycle")
	assert.Equal(t, LifecycleStatusIdle, s.Status)
	assert.Equal(t, "stop", s.LastFinishReason)
	assert.False(t, s.LastTurnHadToolCall)

	// Archived session transitions back to running on new dispatch.
	registry.mu.Lock()
	rec := registry.sessions["session-lifecycle"]
	rec.state.Status = LifecycleStatusArchived
	rec.publishLocked()
	registry.mu.Unlock()
	assert.Equal(t, LifecycleStatusArchived, registry.GetState("session-lifecycle").Status)

	registry.RecordDispatch("session-lifecycle", "req-5", "default/pod-a", 220, attrprefix.PromptBlockHashes{})
	assert.Equal(t, LifecycleStatusRunning, registry.GetState("session-lifecycle").Status)
}

func TestRegistryLifecycleConcurrentTurnsReferenceCountedRunning(t *testing.T) {
	t.Parallel()

	registry := &SessionStateRegistry{}

	registry.RecordDispatch("session-concurrent", "req-1", "default/pod-a", 100, attrprefix.PromptBlockHashes{})
	firstRunningAt := registry.GetState("session-concurrent").LastStateChangeAt
	assert.Equal(t, LifecycleStatusRunning, registry.GetState("session-concurrent").Status)

	// Second concurrent turn keeps status running without changing LastStateChangeAt.
	registry.RecordDispatch("session-concurrent", "req-2", "default/pod-a", 120, attrprefix.PromptBlockHashes{})
	s := registry.GetState("session-concurrent")
	assert.Equal(t, LifecycleStatusRunning, s.Status)
	assert.Equal(t, int64(2), s.InFlightRequests)
	assert.Equal(t, firstRunningAt, s.LastStateChangeAt)

	// First turn completes with stop, but req-2 is still in flight -> remains running.
	registry.RecordResponse("session-concurrent", "req-1", true, TurnUsage{TotalTokens: 110}, ResponseSignal{FinishReason: "stop"})
	s = registry.GetState("session-concurrent")
	assert.Equal(t, LifecycleStatusRunning, s.Status)
	assert.Equal(t, int64(1), s.InFlightRequests)
	assert.Equal(t, firstRunningAt, s.LastStateChangeAt)

	// Second turn completes with tool_calls -> transitions running -> acting.
	registry.RecordResponse("session-concurrent", "req-2", true, TurnUsage{TotalTokens: 140}, ResponseSignal{FinishReason: "tool_calls", HasToolCalls: true})
	s = registry.GetState("session-concurrent")
	assert.Equal(t, LifecycleStatusActing, s.Status)
	assert.Zero(t, s.InFlightRequests)
	assert.Equal(t, "tool_calls", s.LastFinishReason)
	assert.True(t, s.LastTurnHadToolCall)
}

// The endpoint view reports PendingRequests as it changes, on every path that
// changes it, although the view caches its session list.
func TestEndpointView_TracksPendingRequests(t *testing.T) {
	const pod = "default/pod-a"
	tests := []struct {
		name string
		act  func(r *SessionStateRegistry)
		want int64
	}{
		{name: "observed", act: func(r *SessionStateRegistry) { r.observe("s", "r3") }, want: 2},
		{name: "released", act: func(r *SessionStateRegistry) { r.ReleasePending("r2") }},
		{name: "abandoned", act: func(r *SessionStateRegistry) { r.AbandonRequest("s", "r2") }},
		{name: "abandoned_without_identity", act: func(r *SessionStateRegistry) { r.AbandonRequest("", "r2") }},
		{name: "moved_to_another_session", act: func(r *SessionStateRegistry) { r.observe("other", "r2") }},
		{name: "duplicate_dispatch", act: func(r *SessionStateRegistry) {
			r.observe("s", "r1")
			r.RecordDispatch("s", "r1", pod, 10, attrprefix.PromptBlockHashes{})
		}, want: 1},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			r := &SessionStateRegistry{}
			require.True(t, r.RecordDispatch("s", "r1", pod, 10, attrprefix.PromptBlockHashes{}))
			r.observe("s", "r2")
			require.Equal(t, int64(1), registryBucketSessions(r, pod)[0].PendingRequests)

			tc.act(r)

			require.Equal(t, tc.want, registryBucketSessions(r, pod)[0].PendingRequests)
			live, ok := r.byEndpoint[pod].session("s")
			require.True(t, ok)
			require.Equal(t, tc.want, live.PendingRequests)
		})
	}
}
