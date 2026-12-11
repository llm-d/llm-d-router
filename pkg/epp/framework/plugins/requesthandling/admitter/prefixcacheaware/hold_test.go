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

package prefixcacheaware

import (
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

func holdConfig() Config {
	c := validConfig()
	c.ShedThreshold = 0.6
	c.SheddablePriorityBelow = 100
	c.HoldMaxMs = 1000
	c.CoalesceGraceMs = 50
	return c
}

func heldRequest(id string, tokens ...uint32) *fwksched.InferenceRequest {
	r := &fwksched.InferenceRequest{RequestID: id, TargetModel: "m"}
	if len(tokens) > 0 {
		r.Body = &fwkrequest.InferenceRequestBody{TokenizedRequest: &fwkrequest.TokenizedRequest{
			Prompts: []fwkrequest.PromptTokens{{TokenIDs: tokens}},
		}}
	}
	return r
}

func coldEndpoints() []fwksched.Endpoint { return []fwksched.Endpoint{makeEndpoint("a", 0, -1)} }
func warmEndpoints() []fwksched.Endpoint { return []fwksched.Endpoint{makeEndpoint("a", 90, -1)} }

// queued wraps a request as flow control hands it to the dispatch gate.
func queued(r *fwksched.InferenceRequest) *mocks.MockQueueItemAccessor {
	return &mocks.MockQueueItemAccessor{OriginalRequestV: &mocks.MockFlowControlRequest{InferenceRequestV: r}}
}

func TestRequeuePassesWarmAndUnsaturated(t *testing.T) {
	resetMetrics()
	det := &fakeDetector{saturation: 0.9}
	p := mustNew(t, holdConfig(), det)
	assert.False(t, p.Requeue(t.Context(), heldRequest("warm"), warmEndpoints()), "warm request at saturation")

	det.saturation = 0.3
	assert.False(t, p.Requeue(t.Context(), heldRequest("cold"), coldEndpoints()), "cold request below the threshold")
	assert.NoError(t, p.Admit(t.Context(), heldRequest("cold"), coldEndpoints()))
	assert.Zero(t, decisionCount(outcomeHeldSaturated))
}

func TestRequeueDisabledWithoutHoldMax(t *testing.T) {
	c := holdConfig()
	c.HoldMaxMs = 0
	p := mustNew(t, c, &fakeDetector{saturation: 0.9})
	assert.False(t, p.Requeue(t.Context(), heldRequest("cold"), coldEndpoints()))
}

func TestAdmitNeverShedsInHoldMode(t *testing.T) {
	resetMetrics()
	p := mustNew(t, holdConfig(), &fakeDetector{saturation: 0.99})
	assert.NoError(t, p.Admit(t.Context(), heldRequest("cold"), coldEndpoints()))
	assert.Zero(t, decisionCount(outcomeShedCold))
}

func TestHeldColdRequestWaitsInSiblingFlowUntilBelowThreshold(t *testing.T) {
	resetMetrics()
	det := &fakeDetector{saturation: 0.9}
	p := mustNew(t, holdConfig(), det)
	r := heldRequest("a")

	assert.Equal(t, "tenant", p.RewriteFlowID("tenant", r))
	require.True(t, p.Requeue(t.Context(), r, coldEndpoints()))
	assert.Equal(t, "tenant"+heldFlowSuffix, p.RewriteFlowID("tenant", r))
	assert.False(t, p.Allow(t.Context(), queued(r), 0.7))
	assert.True(t, p.Allow(t.Context(), queued(heldRequest("other")), 0.7), "a request that is not held is not gated")
	assert.True(t, p.Allow(t.Context(), queued(r), 0.5), "flow control below the threshold releases")

	det.saturation = 0.5
	assert.False(t, p.Requeue(t.Context(), heldRequest("b"), coldEndpoints()))
	assert.True(t, p.Allow(t.Context(), queued(r), 0.95), "the admitter's detector below the threshold releases")

	assert.False(t, p.Requeue(t.Context(), r, coldEndpoints()))
	assert.Equal(t, "tenant", p.RewriteFlowID("tenant", r))
	assert.Equal(t, 1.0, decisionCount(outcomeHeldSaturated))
	assert.Equal(t, 1.0, decisionCount(outcomeReleasedSaturation))
}

func TestHeldRequestTurningWarmContinues(t *testing.T) {
	resetMetrics()
	p := mustNew(t, holdConfig(), &fakeDetector{saturation: 0.9})
	r := heldRequest("a")
	require.True(t, p.Requeue(t.Context(), r, coldEndpoints()))
	assert.False(t, p.Requeue(t.Context(), r, warmEndpoints()))
	assert.Equal(t, "tenant", p.RewriteFlowID("tenant", r))
}

func TestHeldRequestContinuesAtHoldMax(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		resetMetrics()
		p := mustNew(t, holdConfig(), &fakeDetector{saturation: 0.9})
		r := heldRequest("a")
		require.True(t, p.Requeue(t.Context(), r, coldEndpoints()))
		time.Sleep(500 * time.Millisecond)
		require.True(t, p.Requeue(t.Context(), r, coldEndpoints()), "the deadline counts from the first hold")
		assert.False(t, p.Allow(t.Context(), queued(r), 0.9))

		time.Sleep(500 * time.Millisecond)
		assert.True(t, p.Allow(t.Context(), queued(r), 0.9))
		assert.False(t, p.Requeue(t.Context(), r, coldEndpoints()))
		assert.Equal(t, 1.0, decisionCount(outcomeHeldSaturated))
		assert.Equal(t, 1.0, decisionCount(outcomeReleasedTimeout))
	})
}

func TestDoneForgetsHeldRequest(t *testing.T) {
	p := mustNew(t, holdConfig(), &fakeDetector{saturation: 0.9})
	r := heldRequest("a")
	require.True(t, p.Requeue(t.Context(), r, coldEndpoints()))
	p.Done("a")
	assert.True(t, p.Allow(t.Context(), queued(r), 0.9))
	assert.Empty(t, p.hold.held)
}

func TestColdRequestsOnOnePrefixWaitForTheLeader(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		resetMetrics()
		c := holdConfig()
		c.CoalesceTokens = 4
		det := &fakeDetector{saturation: 0.3}
		p := mustNew(t, c, det)
		ctx := t.Context()

		leader := heldRequest("leader", 1, 2, 3, 4, 5)
		require.False(t, p.Requeue(ctx, leader, coldEndpoints()), "the first cold request on a prefix leads")
		follower := heldRequest("follower", 1, 2, 3, 4, 9)
		require.True(t, p.Requeue(ctx, follower, coldEndpoints()))
		other := heldRequest("other", 7, 7, 7, 7)
		require.False(t, p.Requeue(ctx, other, coldEndpoints()), "another prefix is not held below the threshold")
		assert.False(t, p.Allow(ctx, queued(follower), 0.1), "a follower waits for its leader at any saturation")
		assert.Contains(t, p.RewriteFlowID("tenant", follower), "tenant"+coalescedFlowSuffix)

		p.ResponseBody(ctx, leader, &fwkrh.Response{}, nil)
		assert.False(t, p.Allow(ctx, queued(follower), 0.1), "the grace has not passed")
		time.Sleep(50 * time.Millisecond)
		assert.True(t, p.Allow(ctx, queued(follower), 0.1))

		require.False(t, p.Requeue(ctx, follower, warmEndpoints()))
		assert.Equal(t, 1.0, decisionCount(outcomeHeldCoalesced))
		assert.Equal(t, 1.0, decisionCount(outcomeReleasedCoalesced))
	})
}

func TestFollowerContinuesWhenTheLeaderNeverAnswers(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		c := holdConfig()
		c.CoalesceTokens = 4
		p := mustNew(t, c, &fakeDetector{saturation: 0.3})
		require.False(t, p.Requeue(t.Context(), heldRequest("leader", 1, 2, 3, 4), coldEndpoints()))
		follower := heldRequest("follower", 1, 2, 3, 4)
		require.True(t, p.Requeue(t.Context(), follower, coldEndpoints()))
		time.Sleep(1001 * time.Millisecond)
		assert.True(t, p.Allow(t.Context(), queued(follower), 0.9))
		assert.False(t, p.Requeue(t.Context(), follower, coldEndpoints()))
	})
}

func TestHoldConfigValidation(t *testing.T) {
	c := holdConfig()
	c.CoalesceTokens = 8
	c.HoldMaxMs = 0
	_, err := New("test", c, &fakeDetector{})
	require.Error(t, err, "coalesceTokens requires holdMaxMs")

	c = holdConfig()
	c.HoldMaxMs = -1
	_, err = New("test", c, &fakeDetector{})
	require.Error(t, err)

	c = holdConfig()
	c.CoalesceGraceMs = -1
	_, err = New("test", c, &fakeDetector{})
	require.Error(t, err)
}
