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
	"context"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

func holdConfig() Config {
	c := validConfig()
	c.ShedThreshold = 0.6
	c.SheddablePriorityBelow = 100
	c.HoldMaxMs = 1000
	c.HoldProbeIntervalMs = 20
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

func released(ch <-chan struct{}) bool {
	select {
	case <-ch:
		return true
	default:
		return false
	}
}

func TestHoldPassesWarmAndUnsaturated(t *testing.T) {
	resetMetrics()
	det := &fakeDetector{saturation: 0.9}
	p := mustNew(t, holdConfig(), det)
	assert.Nil(t, p.Hold(t.Context(), heldRequest("warm"), warmEndpoints()), "warm request at saturation")

	det.saturation = 0.3
	assert.Nil(t, p.Hold(t.Context(), heldRequest("cold"), coldEndpoints()), "cold request below the threshold")
	assert.NoError(t, p.Admit(t.Context(), heldRequest("cold"), coldEndpoints()))
}

func TestHoldDisabledWithoutHoldMax(t *testing.T) {
	det := &fakeDetector{saturation: 0.9}
	c := holdConfig()
	c.HoldMaxMs = 0
	p := mustNew(t, c, det)
	assert.Nil(t, p.Hold(t.Context(), heldRequest("cold"), coldEndpoints()))
}

func TestAdmitNeverShedsInHoldMode(t *testing.T) {
	resetMetrics()
	p := mustNew(t, holdConfig(), &fakeDetector{saturation: 0.99})
	assert.NoError(t, p.Admit(t.Context(), heldRequest("cold"), coldEndpoints()))
	assert.Zero(t, decisionCount(outcomeShedCold))
}

func TestHoldQueuesColdUntilBelowThreshold(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		resetMetrics()
		det := &fakeDetector{saturation: 0.9}
		p := mustNew(t, holdConfig(), det)
		ctx := context.Background()

		ch := p.Hold(ctx, heldRequest("a"), coldEndpoints())
		require.NotNil(t, ch)
		time.Sleep(25 * time.Millisecond)
		synctest.Wait()
		require.True(t, released(ch), "the queue head is released as a probe")

		ch = p.Hold(ctx, heldRequest("a"), coldEndpoints())
		require.NotNil(t, ch, "a probe still at the threshold waits again")

		det.saturation = 0.3
		time.Sleep(25 * time.Millisecond)
		synctest.Wait()
		require.True(t, released(ch))
		assert.Nil(t, p.Hold(ctx, heldRequest("a"), coldEndpoints()))
		assert.Equal(t, 1.0, decisionCount(outcomeHeldSaturated))
		assert.Equal(t, 1.0, decisionCount(outcomeReleasedSaturation))
	})
}

func TestHoldIsFIFO(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		det := &fakeDetector{saturation: 0.9}
		p := mustNew(t, holdConfig(), det)
		ctx := context.Background()

		first := p.Hold(ctx, heldRequest("first"), coldEndpoints())
		second := p.Hold(ctx, heldRequest("second"), coldEndpoints())
		require.NotNil(t, first)
		require.NotNil(t, second)

		det.saturation = 0.3
		late := p.Hold(ctx, heldRequest("late"), coldEndpoints())
		require.NotNil(t, late, "a new cold request waits behind held ones even below the threshold")

		time.Sleep(25 * time.Millisecond)
		synctest.Wait()
		require.True(t, released(first))
		require.False(t, released(second))
		assert.Nil(t, p.Hold(ctx, heldRequest("first"), coldEndpoints()))
		synctest.Wait()
		require.True(t, released(second), "a probe that passes releases the next head at once")
		assert.Nil(t, p.Hold(ctx, heldRequest("second"), coldEndpoints()))
		synctest.Wait()
		require.True(t, released(late))
		assert.Nil(t, p.Hold(ctx, heldRequest("late"), coldEndpoints()))
	})
}

func TestHoldAdmitsAtHoldMax(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		resetMetrics()
		p := mustNew(t, holdConfig(), &fakeDetector{saturation: 0.9})
		ctx := context.Background()
		start := time.Now()
		var ch <-chan struct{}
		for ch = p.Hold(ctx, heldRequest("a"), coldEndpoints()); ch != nil; ch = p.Hold(ctx, heldRequest("a"), coldEndpoints()) {
			<-ch
		}
		assert.GreaterOrEqual(t, time.Since(start), time.Second)
		assert.Equal(t, 1.0, decisionCount(outcomeReleasedTimeout))
		assert.Equal(t, 1.0, decisionCount(outcomeHeldSaturated))
	})
}

func TestHoldDropsCancelledRequests(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		det := &fakeDetector{saturation: 0.9}
		p := mustNew(t, holdConfig(), det)
		gone, cancel := context.WithCancel(context.Background())
		require.NotNil(t, p.Hold(gone, heldRequest("gone"), coldEndpoints()))
		next := p.Hold(context.Background(), heldRequest("next"), coldEndpoints())
		require.NotNil(t, next)
		cancel()
		time.Sleep(25 * time.Millisecond)
		synctest.Wait()
		assert.True(t, released(next), "the cancelled request is dropped and the next one probes")
		det.saturation = 0.3
		assert.Nil(t, p.Hold(context.Background(), heldRequest("next"), coldEndpoints()))
	})
}

func TestHoldCoalescesColdRequestsOnOnePrefix(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		resetMetrics()
		c := holdConfig()
		c.CoalesceTokens = 4
		p := mustNew(t, c, &fakeDetector{saturation: 0.3})
		ctx := context.Background()

		leader := heldRequest("leader", 1, 2, 3, 4, 5)
		require.Nil(t, p.Hold(ctx, leader, coldEndpoints()), "the first cold request on a prefix leads")
		follower := p.Hold(ctx, heldRequest("follower", 1, 2, 3, 4, 9), coldEndpoints())
		require.NotNil(t, follower)
		other := p.Hold(ctx, heldRequest("other", 7, 2, 3, 4, 5), coldEndpoints())
		assert.Nil(t, other, "a different prefix leads its own group")

		time.Sleep(200 * time.Millisecond)
		synctest.Wait()
		require.False(t, released(follower), "followers wait for the leader's response")

		p.ResponseBody(ctx, leader, &fwkrh.Response{EndOfStream: true}, nil)
		time.Sleep(25 * time.Millisecond)
		synctest.Wait()
		require.False(t, released(follower), "followers wait out the grace for KV events")
		time.Sleep(50 * time.Millisecond)
		synctest.Wait()
		require.True(t, released(follower))

		assert.Nil(t, p.Hold(ctx, heldRequest("follower", 1, 2, 3, 4, 9), warmEndpoints()))
		assert.Equal(t, 1.0, decisionCount(outcomeHeldCoalesced))
		assert.Equal(t, 1.0, decisionCount(outcomeReleasedCoalesced))
		p.ResponseBody(ctx, heldRequest("other"), &fwkrh.Response{EndOfStream: true}, nil)
		time.Sleep(25 * time.Millisecond) // the ticker exits once no leader or held request is left
	})
}

func TestHoldConfigValidation(t *testing.T) {
	c := holdConfig()
	c.CoalesceTokens = 8
	c.HoldMaxMs = 0
	_, err := New("test", c, &fakeDetector{})
	require.Error(t, err)

	c = holdConfig()
	c.HoldProbeIntervalMs = 0
	_, err = New("test", c, &fakeDetector{})
	require.Error(t, err)
}
