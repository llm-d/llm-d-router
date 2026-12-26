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
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/sessionstate"
)

func rigPaused(r *benchRig, id string) bool {
	r.agent.mu.Lock()
	defer r.agent.mu.Unlock()
	l := r.agent.local[id]
	return l != nil && l.paused
}

// Session s0 fills the only pod. Its next turn waits in a band this Pick does
// not see, after an earlier Pick cached the pod's session list.
func TestTurnPendingInAnotherBandBlocksReclaim(t *testing.T) {
	r := newBenchRig(t, 1, 1, benchTurnTokens, 0)
	view, ok := sessionstate.PeekEndpointSessions(r.eps[0])
	require.True(t, ok)
	require.Len(t, view.Sessions(), 1)

	r.newReq("s0")

	require.Nil(t, pick(t, r.agent, r.queueOf("new")))
	require.False(t, rigPaused(r, "s0"))
}

// A turn that is abandoned before dispatch stops protecting its session.
func TestAbandonedPendingTurnAllowsReclaim(t *testing.T) {
	r := newBenchRig(t, 1, 1, benchTurnTokens, 0)
	pending := r.newReq("s0")
	q := r.queueOf("new")
	require.Nil(t, pick(t, r.agent, q))

	r.producer.RequestAbandoned(r.ctx, pending)

	require.Equal(t, q, pick(t, r.agent, q))
	require.True(t, rigPaused(r, "s0"))
}

// A turn that arrives after reclaim listed its victims keeps its session.
func TestReclaimSkipsSessionWithTurnArrivingAfterList(t *testing.T) {
	r := newBenchRig(t, 1, 1, benchTurnTokens, 0)
	now := r.agent.clock.Now()

	r.agent.mu.Lock()
	snaps := r.agent.endpointSnapshotsLocked()
	r.agent.readPodSnapshots(snaps, now, func(string) bool { return true })
	pv := r.agent.buildPoolViewsLocked(now, nil, snaps)["default/pod-0"]
	require.Len(t, pv.victims, 1)
	r.newReq("s0")
	paused := r.agent.reclaimLocked(pv, now, nil, benchTurnTokens)
	r.agent.mu.Unlock()

	require.Zero(t, paused)
	require.False(t, rigPaused(r, "s0"))
}
