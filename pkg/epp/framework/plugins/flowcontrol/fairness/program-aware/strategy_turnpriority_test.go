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

package programaware

import (
	"context"
	"fmt"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkfcmocks "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/sessionstate"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/agentidentity"
)

func turnInfoWithSession(id string, headEnqueue time.Time, state sessionstate.SessionState) (string, QueueInfo) {
	return sessionTurnInfo(id, headEnqueue, fixedSession(state))
}

func TestTurnPriority_Name(t *testing.T) {
	assert.Equal(t, "turn-priority", (&turnPriorityStrategy{}).Name())
}

func TestTurnPriority_PrefersDeeperSession(t *testing.T) {
	s := &turnPriorityStrategy{timeWeight: 0, sessionStateKey: sessionstate.SessionStateDataKey}
	now := time.Now()

	idA, qA := turnInfoWithSession("shallow", now, sessionstate.SessionState{TurnsTaken: 1, LastResponseAt: now})
	idB, qB := turnInfoWithSession("deep", now, sessionstate.SessionState{TurnsTaken: 20, LastResponseAt: now})

	got := s.Pick(0, map[string]QueueInfo{idA: qA, idB: qB})
	require.NotNil(t, got)
	assert.Equal(t, "deep", got.FlowKey().ID)
}

func TestTurnPriority_PrefersLongerWaitWhenTimeWeighted(t *testing.T) {
	s := &turnPriorityStrategy{timeWeight: 1.0, sessionStateKey: sessionstate.SessionStateDataKey}
	now := time.Now()

	idA, qA := turnInfoWithSession("deep", now, sessionstate.SessionState{TurnsTaken: 20, LastResponseAt: now})
	idB, qB := turnInfoWithSession("waiting", now.Add(-30*time.Second), sessionstate.SessionState{TurnsTaken: 1, LastResponseAt: now})

	got := s.Pick(0, map[string]QueueInfo{idA: qA, idB: qB})
	require.NotNil(t, got)
	assert.Equal(t, "waiting", got.FlowKey().ID)
}

// Wait overcomes depth only inside timeWeight*requestTTL, since the flow
// controller sheds the head once the TTL elapses. At the default weight that
// bound is 0.05*60 = 3 turn-equivalents.
func TestTurnPriority_WaitOvercomesShallowDepthWithinRequestTTL(t *testing.T) {
	cfg := DefaultConfig()
	s := &turnPriorityStrategy{timeWeight: cfg.TurnPriorityTimeWeight, sessionStateKey: sessionstate.SessionStateDataKey}
	now := time.Now()

	idA, qA := turnInfoWithSession("deep", now, sessionstate.SessionState{TurnsTaken: 2, LastResponseAt: now})
	idB, qB := turnInfoWithSession("starving", now.Add(-50*time.Second), sessionstate.SessionState{TurnsTaken: 1, LastResponseAt: now})

	got := s.Pick(0, map[string]QueueInfo{idA: qA, idB: qB})
	require.NotNil(t, got)
	assert.Equal(t, "starving", got.FlowKey().ID)
}

// Past that bound the deeper session keeps the slot for the whole TTL, so the
// newcomer is shed rather than dispatched.
func TestTurnPriority_DeepSessionHoldsSlotBeyondTTLBound(t *testing.T) {
	cfg := DefaultConfig()
	s := &turnPriorityStrategy{timeWeight: cfg.TurnPriorityTimeWeight, sessionStateKey: sessionstate.SessionStateDataKey}
	now := time.Now()

	idA, qA := turnInfoWithSession("deep", now, sessionstate.SessionState{TurnsTaken: 20, LastResponseAt: now})
	idB, qB := turnInfoWithSession("newcomer", now.Add(-60*time.Second), sessionstate.SessionState{TurnsTaken: 1, LastResponseAt: now})

	got := s.Pick(0, map[string]QueueInfo{idA: qA, idB: qB})
	require.NotNil(t, got)
	assert.Equal(t, "deep", got.FlowKey().ID)
}

func TestTurnPriority_SingleWaitingFlowBypassesScoring(t *testing.T) {
	s := &turnPriorityStrategy{timeWeight: 0.5, sessionStateKey: sessionstate.SessionStateDataKey}
	now := time.Now()

	id, qi := turnInfoWithSession("only", now, sessionstate.SessionState{TurnsTaken: 1, LastResponseAt: now})
	empty := QueueInfo{Queue: makeQueue("idle", 0, time.Time{}), Len: 0}

	got := s.Pick(0, map[string]QueueInfo{id: qi, "idle": empty})
	require.NotNil(t, got)
	assert.Equal(t, "only", got.FlowKey().ID)
}

func TestTurnPriority_NoWaitingFlows(t *testing.T) {
	s := &turnPriorityStrategy{timeWeight: 0.5}
	queues := map[string]QueueInfo{
		"idle": {Queue: makeQueue("idle", 0, time.Time{}), Len: 0},
	}
	assert.Nil(t, s.Pick(0, queues))
	assert.Nil(t, s.Pick(0, map[string]QueueInfo{}))
}

// A positive Len with a nil head can appear when a queue drains between
// iteration and scoring.
func TestTurnPriority_SkipsNilHead(t *testing.T) {
	s := &turnPriorityStrategy{timeWeight: 0.5, sessionStateKey: sessionstate.SessionStateDataKey}
	now := time.Now()

	drained := makeQueue("drained", 1, now)
	drained.PeekV = nil

	idA, qA := turnInfoWithSession("live", now, sessionstate.SessionState{TurnsTaken: 1, LastResponseAt: now})
	queues := map[string]QueueInfo{
		idA:       qA,
		"drained": {Queue: drained, Len: 1},
	}

	got := s.Pick(0, queues)
	require.NotNil(t, got)
	assert.Equal(t, "live", got.FlowKey().ID)
}

func TestTurnPriority_AbsentSessionStateCountsAsFirstTurn(t *testing.T) {
	s := &turnPriorityStrategy{timeWeight: 0, sessionStateKey: sessionstate.SessionStateDataKey}
	now := time.Now()

	idA, qA := turnInfoWithSession("deep", now, sessionstate.SessionState{TurnsTaken: 5, LastResponseAt: now})
	queues := map[string]QueueInfo{
		idA:      qA,
		"absent": {Queue: makeQueue("absent", 1, now), Len: 1},
	}

	got := s.Pick(0, queues)
	require.NotNil(t, got)
	assert.Equal(t, "deep", got.FlowKey().ID)
}

func TestTurnPriority_InactivityResetsTurnCount(t *testing.T) {
	s := &turnPriorityStrategy{inactivitySeconds: 60}
	now := time.Now()

	assert.Equal(t, int64(1), s.turnNumber(30, 0, now.Add(-10*time.Minute), now))
	assert.Equal(t, int64(31), s.turnNumber(30, 0, now, now))
}

// The idle gap runs from the previous completion to the head's arrival, so a head
// that has since waited past the threshold keeps its depth.
func TestTurnPriority_QueueWaitDoesNotTriggerReset(t *testing.T) {
	s := &turnPriorityStrategy{inactivitySeconds: 120}
	now := time.Now()

	lastCompletion := now.Add(-130 * time.Second)
	headEnqueue := now.Add(-129 * time.Second)

	assert.Equal(t, int64(41), s.turnNumber(40, 0, lastCompletion, headEnqueue))
}

// An in-flight request means the session is active regardless of how old its last
// completion is.
func TestTurnPriority_InFlightSuppressesReset(t *testing.T) {
	s := &turnPriorityStrategy{inactivitySeconds: 60}

	assert.Equal(t, int64(7), s.turnNumber(6, 1, time.Now().Add(-10*time.Minute), time.Now()))
}

func TestTurnPriority_ZeroInactivityDisablesReset(t *testing.T) {
	s := &turnPriorityStrategy{inactivitySeconds: 0}
	assert.Equal(t, int64(10), s.turnNumber(9, 0, time.Now().Add(-24*time.Hour), time.Now()))
}

// With depth alone, equal-depth flows fall back to arrival order rather than map
// iteration order.
func TestTurnPriority_EqualDepthBreaksTieOnHeadWait(t *testing.T) {
	s := &turnPriorityStrategy{timeWeight: 0, sessionStateKey: sessionstate.SessionStateDataKey}
	now := time.Now()

	for range 20 {
		idA, qA := turnInfoWithSession("earlier", now.Add(-10*time.Second), sessionstate.SessionState{TurnsTaken: 3, LastResponseAt: now})
		idB, qB := turnInfoWithSession("later", now.Add(-2*time.Second), sessionstate.SessionState{TurnsTaken: 3, LastResponseAt: now})

		got := s.Pick(0, map[string]QueueInfo{idA: qA, idB: qB})
		require.NotNil(t, got)
		assert.Equal(t, "earlier", got.FlowKey().ID)
	}
}

// sessionTurnInfo builds a flow whose head request carries session state the way
// session-state-producer publishes it, resolved on every read.
func sessionTurnInfo(id string, headEnqueue time.Time, state func() sessionstate.SessionState) (string, QueueInfo) {
	req := &fwksched.InferenceRequest{FairnessID: id}
	req.PutAttribute(sessionstate.SessionStateDataKey, &fwksched.DynamicRequestAttribute{Get: func() any { return state() }})
	return headTurnInfo(id, headEnqueue, req)
}

// producedTurnInfo builds a flow for one session whose head request was observed
// by producer after the session dispatched turns earlier requests.
func producedTurnInfo(t *testing.T, producer *sessionstate.Producer, session string, turns int, headEnqueue time.Time) (string, QueueInfo) {
	t.Helper()
	ctx := context.Background()
	observe := func(requestID string) *fwksched.InferenceRequest {
		req := &fwksched.InferenceRequest{RequestID: requestID, FairnessID: session}
		req.PutAttribute(agentidentity.AgentIdentityKey, session)
		require.NoError(t, producer.RequestHeader(ctx, req))
		return req
	}
	for i := range turns {
		req := observe(fmt.Sprintf("%s-%d", session, i))
		require.NoError(t, producer.PreRequest(ctx, req, nil))
		producer.ResponseBody(ctx, req, &fwkrh.Response{
			EndOfStream:      true,
			TerminationCause: fwkrh.TerminationCauseNatural,
		}, nil)
	}
	return headTurnInfo(session, headEnqueue, observe(session+"-head"))
}

func headTurnInfo(id string, headEnqueue time.Time, req *fwksched.InferenceRequest) (string, QueueInfo) {
	q := &fwkfcmocks.MockFlowQueueAccessor{
		LenV:     1,
		FlowKeyV: flowcontrol.FlowKey{ID: id},
		PeekV: &fwkfcmocks.MockQueueItemAccessor{
			EnqueueTimeV:     headEnqueue,
			OriginalRequestV: &fwkfcmocks.MockFlowControlRequest{InferenceRequestV: req},
		},
	}
	return id, QueueInfo{Queue: q, Len: 1}
}

func fixedSession(state sessionstate.SessionState) func() sessionstate.SessionState {
	return func() sessionstate.SessionState { return state }
}

func TestTurnPriority_ReadsDepthFromSessionState(t *testing.T) {
	s := &turnPriorityStrategy{sessionStateKey: sessionstate.SessionStateDataKey}
	now := time.Now()

	idA, qA := sessionTurnInfo("a", now,
		fixedSession(sessionstate.SessionState{TurnsTaken: 1, LastResponseAt: now}))
	idB, qB := sessionTurnInfo("b", now,
		fixedSession(sessionstate.SessionState{TurnsTaken: 10, LastResponseAt: now}))

	got := s.Pick(0, map[string]QueueInfo{idA: qA, idB: qB})
	require.NotNil(t, got)
	assert.Equal(t, "b", got.FlowKey().ID, "session state supplies the depth when the head carries it")
}

func TestTurnPriority_DefaultsToTurnOneWithoutSessionState(t *testing.T) {
	s := &turnPriorityStrategy{sessionStateKey: sessionstate.SessionStateDataKey}
	now := time.Now()

	idA, qA := sessionTurnInfo("session", now,
		fixedSession(sessionstate.SessionState{TurnsTaken: 5, LastResponseAt: now}))
	idB, qB := headTurnInfo("anonymous", now.Add(-time.Second), &fwksched.InferenceRequest{FairnessID: "anonymous"})

	got := s.Pick(0, map[string]QueueInfo{idA: qA, idB: qB})
	require.NotNil(t, got)
	assert.Equal(t, "session", got.FlowKey().ID)

	// A turn-0 session has depth 1, matching an anonymous head, so longer wait breaks the tie.
	idC, qC := sessionTurnInfo("turn-zero", now,
		fixedSession(sessionstate.SessionState{TurnsTaken: 0}))
	got = s.Pick(0, map[string]QueueInfo{idC: qC, idB: qB})
	require.NotNil(t, got)
	assert.Equal(t, "anonymous", got.FlowKey().ID)
}

// One flow can carry several sessions, for example sessions sharing a tenant
// fairness ID with composeFairnessIDs disabled. The head's own session is the
// prefix the next dispatch reuses, so its depth is scored rather than the
// flow's dispatched total.
func TestTurnPriority_SharedFlowScoresHeadSession(t *testing.T) {
	s := &turnPriorityStrategy{sessionStateKey: sessionstate.SessionStateDataKey}
	now := time.Now()

	idA, qA := sessionTurnInfo("tenant", now,
		fixedSession(sessionstate.SessionState{TurnsTaken: 2, LastResponseAt: now}))
	idB, qB := sessionTurnInfo("solo", now,
		fixedSession(sessionstate.SessionState{TurnsTaken: 5, LastResponseAt: now}))

	got := s.Pick(0, map[string]QueueInfo{idA: qA, idB: qB})
	require.NotNil(t, got)
	assert.Equal(t, "solo", got.FlowKey().ID)
}

func TestTurnPriority_SessionStateInactivityResetsTurnCount(t *testing.T) {
	s := &turnPriorityStrategy{inactivitySeconds: 60, sessionStateKey: sessionstate.SessionStateDataKey}
	now := time.Now()

	// The idle flow is deeper, so without the reset it would win.
	idle := sessionstate.SessionState{TurnsTaken: 30, LastResponseAt: now.Add(-10 * time.Minute)}
	idA, qA := sessionTurnInfo("idle", now.Add(-time.Second),
		func() sessionstate.SessionState { return idle })
	idB, qB := sessionTurnInfo("active", now,
		fixedSession(sessionstate.SessionState{TurnsTaken: 5, LastResponseAt: now}))
	queues := map[string]QueueInfo{idA: qA, idB: qB}

	got := s.Pick(0, queues)
	require.NotNil(t, got)
	assert.Equal(t, "active", got.FlowKey().ID, "a session idle beyond the threshold scores as turn one")

	idle.InFlightRequests = 1
	got = s.Pick(0, queues)
	require.NotNil(t, got)
	assert.Equal(t, "idle", got.FlowKey().ID, "an in-flight request keeps the session's depth")
}

// The producer publishes a getter, so a queued head observes turns its session
// records after the head was enqueued.
func TestTurnPriority_ReadsLiveSessionStateWhileQueued(t *testing.T) {
	s := &turnPriorityStrategy{sessionStateKey: sessionstate.SessionStateDataKey}
	now := time.Now()

	live := sessionstate.SessionState{TurnsTaken: 2, LastResponseAt: now}
	idA, qA := sessionTurnInfo("growing", now,
		func() sessionstate.SessionState { return live })
	idB, qB := sessionTurnInfo("steady", now,
		fixedSession(sessionstate.SessionState{TurnsTaken: 4, LastResponseAt: now}))
	queues := map[string]QueueInfo{idA: qA, idB: qB}

	got := s.Pick(0, queues)
	require.NotNil(t, got)
	assert.Equal(t, "steady", got.FlowKey().ID)

	live.TurnsTaken = 6
	got = s.Pick(0, queues)
	require.NotNil(t, got)
	assert.Equal(t, "growing", got.FlowKey().ID)
}

func turnPriorityFromConfig(t *testing.T, params string) Strategy {
	t.Helper()
	p, err := ProgramAwarePluginFactory(ProgramAwarePluginType, decoder(params), nil)
	require.NoError(t, err)
	return p.(*ProgramAwarePlugin).strategy
}

func TestTurnPriority_ReadsConfiguredSessionStateProducer(t *testing.T) {
	plg, err := sessionstate.Factory("sessions", nil, nil)
	require.NoError(t, err)
	producer := plg.(*sessionstate.Producer)
	now := time.Now()

	// The new session's head waited longer, so it wins whenever depth is not read.
	idA, qA := producedTurnInfo(t, producer, "new", 0, now.Add(-time.Second))
	idB, qB := producedTurnInfo(t, producer, "deep", 5, now)
	queues := map[string]QueueInfo{idA: qA, idB: qB}

	named := turnPriorityFromConfig(t, `{"strategy":"turn-priority","turnPriorityTimeWeight":0,"sessionStateProducerName":"sessions"}`)
	got := named.Pick(0, queues)
	require.NotNil(t, got)
	assert.Equal(t, "deep", got.FlowKey().ID, "the configured producer instance supplies the depth")

	unnamed := turnPriorityFromConfig(t, `{"strategy":"turn-priority","turnPriorityTimeWeight":0}`)
	got = unnamed.Pick(0, queues)
	require.NotNil(t, got)
	assert.Equal(t, "new", got.FlowKey().ID, "state from another producer instance is not read")
}

// TestTurnPriority_PluginParityWithSessionStateProducer verifies end-to-end
// ProgramAwarePlugin behavior with session-state-producer: Pick selects the
// deeper session via SessionState, stashes enqueue time, PreRequest records
// wait stats without a private turn ledger, and ResponseBody keeps turn-priority
// stateless.
func TestTurnPriority_PluginParityWithSessionStateProducer(t *testing.T) {
	plg, err := sessionstate.Factory(sessionstate.SessionStateProducerType, nil, nil)
	require.NoError(t, err)
	producer := plg.(*sessionstate.Producer)

	rawPolicy, err := ProgramAwarePluginFactory("tp", decoder(`{"strategy":"turn-priority","turnPriorityTimeWeight":0,"evictionTtlSeconds":0}`), nil)
	require.NoError(t, err)
	policy := rawPolicy.(*ProgramAwarePlugin)

	now := time.Now()
	_, qA := producedTurnInfo(t, producer, "shallow", 1, now.Add(-50*time.Millisecond))
	_, qB := producedTurnInfo(t, producer, "deep", 4, now.Add(-20*time.Millisecond))

	band := &fwkfcmocks.MockPriorityBandAccessor{
		IterateQueuesFunc: func(cb func(flowcontrol.FlowQueueAccessor) bool) {
			if cb(qA.Queue) {
				cb(qB.Queue)
			}
		},
	}

	got, err := policy.Pick(t.Context(), band)
	require.NoError(t, err)
	require.NotNil(t, got)
	assert.Equal(t, "deep", got.FlowKey().ID)

	req := got.Peek().OriginalRequest().InferenceRequest()
	require.NoError(t, policy.PreRequest(t.Context(), req, nil))
	w := policy.getOrCreateWaitStats("deep")
	_, waitCount, _ := w.snapshot()
	assert.Equal(t, int64(1), waitCount)

	policy.ResponseBody(t.Context(), req, &fwkrh.Response{EndOfStream: true}, nil)
	assert.Equal(t, 1.0, policy.computeFairnessIndex())
}
