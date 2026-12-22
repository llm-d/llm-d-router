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

package sessionstate

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/agentidentity"
)

func newClockedRegistry(start time.Time) (*SessionStateRegistry, *time.Time) {
	now := start
	r := &SessionStateRegistry{
		now: func() time.Time { return now },
	}
	return r, &now
}

func testEndpoint() fwksched.Endpoint {
	return fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-a"}},
		fwkdl.NewMetrics(),
		fwkdl.NewAttributes(),
	)
}

func testDLEndpoint(ep fwksched.Endpoint) fwkdl.Endpoint {
	return &scopedDLEndpoint{ep}
}

func TestPerThreadOutOfOrderCompletion(t *testing.T) {
	t.Parallel()

	r, _ := newClockedRegistry(time.Unix(1000, 0))
	ep := testEndpoint()
	view := r.RegisterEndpoint("default/pod-a", testDLEndpoint(ep))

	require.True(t, r.RecordThreadDispatch("s1", "main", "r-main", "default/pod-a", 10000, attrprefix.PromptBlockHashes{}))
	require.True(t, r.RecordThreadDispatch("s1", "sub-a", "r-suba", "default/pod-a", 5000, attrprefix.PromptBlockHashes{}))
	require.True(t, r.RecordThreadDispatch("s1", "sub-b", "r-subb", "default/pod-a", 1000, attrprefix.PromptBlockHashes{}))

	state, ok := r.Lookup("s1")
	require.True(t, ok)
	assert.Equal(t, int64(16000), state.ContextSize())
	assert.Equal(t, int64(16000), view.TotalContextTokens())

	// Main (32K) finishes first, then sub-a (16K), then small sub-b (4K) last.
	r.RecordResponse("s1", "r-main", true, TurnUsage{TotalTokens: 32000}, ResponseSignal{})
	state, _ = r.Lookup("s1")
	assert.Equal(t, int64(32000+5000+1000), state.ContextSize())
	assert.Equal(t, int64(32000+5000+1000), view.TotalContextTokens())

	r.RecordResponse("s1", "r-suba", true, TurnUsage{TotalTokens: 16000}, ResponseSignal{})
	state, _ = r.Lookup("s1")
	assert.Equal(t, int64(32000+16000+1000), state.ContextSize())
	assert.Equal(t, int64(32000+16000+1000), view.TotalContextTokens())

	r.RecordResponse("s1", "r-subb", true, TurnUsage{TotalTokens: 4000}, ResponseSignal{})
	state, _ = r.Lookup("s1")
	assert.Equal(t, int64(0), state.InFlightTokens)
	assert.Equal(t, int64(52000), state.ContextTokens)
	assert.Equal(t, int64(52000), state.WorkingSetTokens)
	assert.Equal(t, int64(52000), state.ContextSize())
	assert.Equal(t, int64(52000), view.TotalContextTokens())
	assert.Equal(t, int64(32000), state.Threads["main"].CommittedTokens)
	assert.Equal(t, int64(16000), state.Threads["sub-a"].CommittedTokens)
	assert.Equal(t, int64(4000), state.Threads["sub-b"].CommittedTokens)
}

func TestPerThreadIdleParentPlusInflightChild(t *testing.T) {
	t.Parallel()

	r, now := newClockedRegistry(time.Unix(1000, 0))
	ep := testEndpoint()
	view := r.RegisterEndpoint("default/pod-a", testDLEndpoint(ep))

	require.True(t, r.RecordThreadDispatch("s1", "main", "r-main", "default/pod-a", 1000, attrprefix.PromptBlockHashes{}))
	r.RecordResponse("s1", "r-main", true, TurnUsage{TotalTokens: 32000}, ResponseSignal{})

	require.True(t, r.RecordThreadDispatch("s1", "sub-a", "r-suba", "default/pod-a", 4000, attrprefix.PromptBlockHashes{}))
	state, ok := r.Lookup("s1")
	require.True(t, ok)
	assert.Equal(t, int64(32000), state.ContextTokens)
	assert.Equal(t, int64(4000), state.InFlightTokens)
	assert.Equal(t, int64(36000), state.WorkingSetTokens)
	assert.Equal(t, int64(36000), state.ContextSize())
	assert.Equal(t, int64(36000), view.TotalContextTokens())

	// Adding a turn to an existing thread overlaps its own committed history;
	// adding a turn to a new thread adds on top of the active working set.
	assert.Equal(t, int64(35000+4000), state.WorkingSetSizeAfterCharge("main", 35000, *now))
	assert.Equal(t, int64(32000+4000+2000), state.WorkingSetSizeAfterCharge("sub-b", 2000, *now))
	assert.Equal(t, int64(32000+6000), state.WorkingSetSizeAfterCharge("sub-a", 2000, *now))
}

func TestPerThreadSequentialContextShrinkWithinThread(t *testing.T) {
	t.Parallel()

	r, _ := newClockedRegistry(time.Unix(1000, 0))
	ep := testEndpoint()
	view := r.RegisterEndpoint("default/pod-a", testDLEndpoint(ep))

	require.True(t, r.RecordThreadDispatch("s1", "main", "m1", "default/pod-a", 1000, attrprefix.PromptBlockHashes{}))
	r.RecordResponse("s1", "m1", true, TurnUsage{TotalTokens: 32000}, ResponseSignal{})

	require.True(t, r.RecordThreadDispatch("s1", "sub-a", "s1", "default/pod-a", 1000, attrprefix.PromptBlockHashes{}))
	r.RecordResponse("s1", "s1", true, TurnUsage{TotalTokens: 16000}, ResponseSignal{})
	assert.Equal(t, int64(48000), view.TotalContextTokens())

	// Main compacts its history from 32K down to 8K without affecting sub-a.
	require.True(t, r.RecordThreadDispatch("s1", "main", "m2", "default/pod-a", 1000, attrprefix.PromptBlockHashes{}))
	r.RecordResponse("s1", "m2", true, TurnUsage{TotalTokens: 8000}, ResponseSignal{})

	state, _ := r.Lookup("s1")
	assert.Equal(t, int64(24000), state.ContextTokens)
	assert.Equal(t, int64(24000), state.ContextSize())
	assert.Equal(t, int64(24000), view.TotalContextTokens())
}

func TestPerThreadAbnormalTerminationAndCancel(t *testing.T) {
	t.Parallel()

	r, _ := newClockedRegistry(time.Unix(1000, 0))
	ep := testEndpoint()
	view := r.RegisterEndpoint("default/pod-a", testDLEndpoint(ep))

	require.True(t, r.RecordThreadDispatch("s1", "main", "m1", "default/pod-a", 1000, attrprefix.PromptBlockHashes{}))
	r.RecordResponse("s1", "m1", true, TurnUsage{TotalTokens: 32000}, ResponseSignal{})

	require.True(t, r.RecordThreadDispatch("s1", "sub-a", "s1", "default/pod-a", 1000, attrprefix.PromptBlockHashes{}))
	r.RecordResponse("s1", "s1", true, TurnUsage{TotalTokens: 16000}, ResponseSignal{})

	// Aborted response with partial TotalTokens must not shrink sub-a's committed footprint.
	require.True(t, r.RecordThreadDispatch("s1", "sub-a", "s2", "default/pod-a", 2000, attrprefix.PromptBlockHashes{}))
	r.RecordResponse("s1", "s2", false, TurnUsage{TotalTokens: 500}, ResponseSignal{})
	state, _ := r.Lookup("s1")
	assert.Equal(t, int64(16000), state.Threads["sub-a"].CommittedTokens)
	assert.Equal(t, int64(48000), view.TotalContextTokens())

	// Canceling an in-flight subagent turn rolls back in-flight tokens without losing committed totals.
	require.True(t, r.RecordThreadDispatch("s1", "sub-a", "s3", "default/pod-a", 5000, attrprefix.PromptBlockHashes{}))
	state, _ = r.Lookup("s1")
	assert.Equal(t, int64(5000), state.InFlightTokens)
	r.CancelInFlight("s1", "s3")
	state, _ = r.Lookup("s1")
	assert.Equal(t, int64(0), state.InFlightTokens)
	assert.Equal(t, int64(16000), state.Threads["sub-a"].CommittedTokens)
	assert.Equal(t, int64(48000), view.TotalContextTokens())
}

func TestPerThreadWorkingSetAgesOutOnActiveClockOnly(t *testing.T) {
	t.Parallel()

	r, now := newClockedRegistry(time.Unix(1000, 0))
	ep := testEndpoint()
	view := r.RegisterEndpoint("default/pod-a", testDLEndpoint(ep))

	require.True(t, r.RecordThreadDispatch("s1", "main", "m1", "default/pod-a", 1000, attrprefix.PromptBlockHashes{}))
	r.RecordResponse("s1", "m1", true, TurnUsage{TotalTokens: 32000}, ResponseSignal{})

	require.True(t, r.RecordThreadDispatch("s1", "sub-a", "s1", "default/pod-a", 1000, attrprefix.PromptBlockHashes{}))
	r.RecordResponse("s1", "s1", true, TurnUsage{TotalTokens: 16000}, ResponseSignal{})
	assert.Equal(t, int64(48000), view.TotalContextTokens())

	// 20 minutes of wall-clock idle think-time: active clock freezes, so sub-a stays in A_T(t).
	*now = now.Add(20 * time.Minute)
	r.AdvanceActiveClocks(*now)
	assert.Equal(t, int64(48000), view.TotalContextTokens())

	// Main runs a turn spanning longer than DefaultThreadWorkingSetWindow: active clock advances and ages out sub-a.
	require.True(t, r.RecordThreadDispatch("s1", "main", "m2", "default/pod-a", 1000, attrprefix.PromptBlockHashes{}))
	*now = now.Add(DefaultThreadWorkingSetWindow + 10*time.Second)
	r.AdvanceActiveClocks(*now)
	assert.Equal(t, int64(32000), view.TotalContextTokens())

	r.RecordResponse("s1", "m2", true, TurnUsage{TotalTokens: 34000}, ResponseSignal{})
	state, _ := r.Lookup("s1")
	assert.Equal(t, int64(34000), state.ContextSize())
	assert.Equal(t, int64(34000), view.TotalContextTokens())
	_, subStillTracked := state.Threads["sub-a"]
	assert.False(t, subStillTracked)
}

func TestPerThreadCapAndOversizedFallback(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	plg, err := Factory(SessionStateProducerType, nil, nil)
	require.NoError(t, err)
	producer := plg.(*Producer)

	ep := testEndpoint()
	sched := &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{ep}},
		},
	}

	dispatchAndFinish := func(session, thread, reqID string, bytes, total int) {
		req := &fwksched.InferenceRequest{RequestID: reqID, RequestSizeBytes: bytes}
		req.PutAttribute(agentidentity.AgentIdentityKey, session)
		if thread != "" {
			req.PutAttribute(agentidentity.ThreadIDKey, thread)
		}
		require.NoError(t, producer.RequestHeader(ctx, req))
		require.NoError(t, producer.PreRequest(ctx, req, sched))
		producer.ResponseBody(ctx, req, &fwkrh.Response{
			EndOfStream:      true,
			TerminationCause: fwkrh.TerminationCauseNatural,
			Usage:            fwkrequest.Usage{TotalTokens: total},
		}, ep.GetMetadata())
	}

	for i := range MaxThreadsPerSession + 20 {
		dispatchAndFinish("s1", fmt.Sprintf("sub-%d", i), fmt.Sprintf("r-%d", i), 400, 100)
	}
	state, ok := producer.Lookup("s1")
	require.True(t, ok)
	assert.LessOrEqual(t, len(state.Threads), MaxThreadsPerSession)

	// Simultaneous burst exceeding MaxThreadsPerSession shrinks back to the cap once settled.
	const burst = MaxThreadsPerSession + 20
	burstReqs := make([]*fwksched.InferenceRequest, burst)
	for i := range burst {
		req := &fwksched.InferenceRequest{RequestID: fmt.Sprintf("b-%d", i), RequestSizeBytes: 400}
		req.PutAttribute(agentidentity.AgentIdentityKey, "s2")
		req.PutAttribute(agentidentity.ThreadIDKey, fmt.Sprintf("burst-%d", i))
		require.NoError(t, producer.RequestHeader(ctx, req))
		require.NoError(t, producer.PreRequest(ctx, req, sched))
		burstReqs[i] = req
	}
	for _, r := range burstReqs {
		producer.ResponseBody(ctx, r, finalResponse(fwkrh.TerminationCauseNatural, 100, 0), ep.GetMetadata())
	}
	state2, ok := producer.Lookup("s2")
	require.True(t, ok)
	assert.Equal(t, MaxThreadsPerSession, len(state2.Threads))

	// Oversized thread-id falls back to the session id.
	oversized := strings.Repeat("x", MaxThreadIDBytes+10)
	dispatchAndFinish("s1", oversized, "r-oversized", 400, 200)
	state, _ = producer.Lookup("s1")
	_, hasOversized := state.Threads[oversized]
	_, hasFallback := state.Threads["s1"]
	assert.False(t, hasOversized)
	assert.True(t, hasFallback)
}

func TestPerThreadConcurrentRace(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	plg, err := Factory(SessionStateProducerType, nil, nil)
	require.NoError(t, err)
	producer := plg.(*Producer)
	ep := testEndpoint()
	view := producer.registry.RegisterEndpoint("default/pod-a", testDLEndpoint(ep))
	sched := &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{ep}},
		},
	}

	const workers = 12
	const steps = 25
	var wg sync.WaitGroup
	for g := range workers {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			sid := fmt.Sprintf("s-%d", id%2)
			tid := fmt.Sprintf("sub-%d", id%6)
			for step := range steps {
				req := &fwksched.InferenceRequest{
					RequestID:        fmt.Sprintf("req-%d-%d", id, step),
					RequestSizeBytes: 400 * (step%5 + 1),
				}
				req.PutAttribute(agentidentity.AgentIdentityKey, sid)
				req.PutAttribute(agentidentity.ThreadIDKey, tid)
				assert.NoError(t, producer.RequestHeader(ctx, req))
				assert.NoError(t, producer.PreRequest(ctx, req, sched))
				if step%7 == 0 {
					producer.evictIdle(time.Now())
					_ = view.TotalContextTokens()
				}
				producer.ResponseBody(ctx, req, &fwkrh.Response{
					EndOfStream:      true,
					TerminationCause: fwkrh.TerminationCauseNatural,
					Usage:            fwkrequest.Usage{TotalTokens: 1000 + id*100},
				}, ep.GetMetadata())
			}
		}(g)
	}
	wg.Wait()

	for _, sid := range []string{"s-0", "s-1"} {
		state, ok := producer.Lookup(sid)
		require.True(t, ok)
		assert.Equal(t, int64(0), state.InFlightTokens)
	}
	assert.Greater(t, view.TotalContextTokens(), int64(1000))
}

// A thread that aged out of the working set while a sibling ran must restart
// from its new turn rather than keep its stale committed footprint.
func TestPerThreadDispatchPrunesExpiredThreadBeforeReuse(t *testing.T) {
	t.Parallel()

	r, now := newClockedRegistry(time.Unix(1000, 0))
	r.RegisterEndpoint("default/pod-a", testDLEndpoint(testEndpoint()))

	require.True(t, r.RecordThreadDispatch("s1", "main", "m1", "default/pod-a", 1000, attrprefix.PromptBlockHashes{}))
	r.RecordResponse("s1", "m1", true, TurnUsage{TotalTokens: 32000}, ResponseSignal{})

	require.True(t, r.RecordThreadDispatch("s1", "sub-a", "s1", "default/pod-a", 4000, attrprefix.PromptBlockHashes{}))
	*now = now.Add(DefaultThreadWorkingSetWindow + time.Second)

	require.True(t, r.RecordThreadDispatch("s1", "main", "m2", "default/pod-a", 1000, attrprefix.PromptBlockHashes{}))
	state, ok := r.Lookup("s1")
	require.True(t, ok)
	assert.Equal(t, int64(0), state.Threads["main"].CommittedTokens)
	assert.Equal(t, int64(4000+1000), state.ContextSize())
}

// Single-thread sessions keyed by the session ID publish no thread map, and
// the projection still distinguishes a same-thread turn from a new thread.
func TestPerThreadSingleRootThreadPublishesNoThreadMap(t *testing.T) {
	t.Parallel()

	r, now := newClockedRegistry(time.Unix(1000, 0))
	r.RegisterEndpoint("default/pod-a", testDLEndpoint(testEndpoint()))

	require.True(t, r.RecordDispatch("s1", "m1", "default/pod-a", 1000, attrprefix.PromptBlockHashes{}))
	r.RecordResponse("s1", "m1", true, TurnUsage{TotalTokens: 32000}, ResponseSignal{})
	state, ok := r.Lookup("s1")
	require.True(t, ok)
	assert.Nil(t, state.Threads)
	assert.Equal(t, int64(32000), state.ContextSize())
	assert.Equal(t, int64(33000), state.WorkingSetSizeAfterCharge("", 33000, *now))
	assert.Equal(t, int64(32000+8000), state.WorkingSetSizeAfterCharge("sub-a", 8000, *now))
}

// A clock step backwards must not rewind the active clock anchor.
func TestPerThreadActiveClockIgnoresBackwardSteps(t *testing.T) {
	t.Parallel()

	r, now := newClockedRegistry(time.Unix(1000, 0))
	require.True(t, r.RecordThreadDispatch("s1", "main", "m1", "", 1000, attrprefix.PromptBlockHashes{}))

	*now = now.Add(-10 * time.Second)
	r.AdvanceActiveClocks(*now)
	*now = now.Add(20 * time.Second)
	r.AdvanceActiveClocks(*now)

	state, ok := r.Lookup("s1")
	require.True(t, ok)
	assert.Equal(t, 10*time.Second, state.ActiveClock)
}

// A small sibling thread must not replace the larger thread's prompt hashes,
// and residency credits sibling threads on the bound endpoint.
func TestPerThreadSiblingKeepsMainPromptHashesForResidency(t *testing.T) {
	t.Parallel()

	r, _ := newClockedRegistry(time.Unix(1000, 0))
	r.RegisterEndpoint("default/pod-a", testDLEndpoint(testEndpoint()))
	mainHashes := attrprefix.PromptBlockHashes{ProducerName: "prefix", BlockSizeTokens: 1000, Hashes: make([]uint64, 32)}
	for i := range mainHashes.Hashes {
		mainHashes.Hashes[i] = uint64(i + 1)
	}
	subHashes := attrprefix.PromptBlockHashes{ProducerName: "prefix", BlockSizeTokens: 1000, Hashes: []uint64{100, 101, 102, 103}}
	peeker := &stubPrefixPeeker{blockSize: 1000, held: map[string]map[uint64]struct{}{"default/pod-a": {}}}
	for _, h := range append(slices.Clone(mainHashes.Hashes), subHashes.Hashes...) {
		peeker.held["default/pod-a"][h] = struct{}{}
	}
	resolve := func(string) attrprefix.PrefixCachePeeker { return peeker }

	require.True(t, r.RecordThreadDispatch("s1", "main", "m1", "default/pod-a", 32000, mainHashes))
	r.RecordResponse("s1", "m1", true, TurnUsage{TotalTokens: 32000}, ResponseSignal{})
	require.True(t, r.RecordThreadDispatch("s1", "sub-b", "b1", "default/pod-a", 4000, subHashes))
	r.RecordResponse("s1", "b1", true, TurnUsage{InputTokens: 3500, OutputTokens: 500}, ResponseSignal{})

	state, ok := r.Lookup("s1")
	require.True(t, ok)
	assert.Equal(t, "main", state.PromptHashesThread)
	assert.Equal(t, mainHashes.Hashes, state.PromptBlockHashes.Hashes)
	assert.Equal(t, int64(36000), EstimateSessionEndpointResidency(state, "default/pod-a", resolve).ResidentTokens)
	assert.Equal(t, int64(36000), DeduplicatedEndpointTokens([]SessionState{state}, "default/pod-a", resolve))
	state.Status = LifecycleStatusIdle
	summary := ComputeEndpointSessionSummary("default/pod-a", []SessionState{state}, resolve, time.Unix(1000, 0))
	assert.Equal(t, int64(36000), summary.IdleTokens)

	// With main's first block evicted, the sibling thread stays accounted for.
	delete(peeker.held["default/pod-a"], 1)
	assert.Equal(t, int64(4000), EstimateSessionEndpointResidency(state, "default/pod-a", resolve).ResidentTokens)
	assert.Equal(t, int64(4000), DeduplicatedEndpointTokens([]SessionState{state}, "default/pod-a", resolve))
	evictedSummary := ComputeEndpointSessionSummary("default/pod-a", []SessionState{state}, resolve, time.Unix(1000, 0))
	assert.Equal(t, int64(4000), evictedSummary.IdleTokens)
}

// When the thread owning PromptBlockHashes ages out, its stale hashes are cleared.
func TestPerThreadClearsPromptHashesWhenOwnerPruned(t *testing.T) {
	t.Parallel()

	r, now := newClockedRegistry(time.Unix(1000, 0))
	r.RegisterEndpoint("default/pod-a", testDLEndpoint(testEndpoint()))
	mainHashes := attrprefix.PromptBlockHashes{ProducerName: "prefix", BlockSizeTokens: 64, Hashes: []uint64{1, 2, 3}}

	require.True(t, r.RecordThreadDispatch("s1", "main", "m1", "default/pod-a", 192, mainHashes))
	r.RecordResponse("s1", "m1", true, TurnUsage{TotalTokens: 1000}, ResponseSignal{})

	require.True(t, r.RecordThreadDispatch("s1", "sub-a", "s1", "default/pod-a", 500, attrprefix.PromptBlockHashes{}))
	*now = now.Add(DefaultThreadWorkingSetWindow + time.Second)
	r.AdvanceActiveClocks(*now)

	state, ok := r.Lookup("s1")
	require.True(t, ok)
	assert.Empty(t, state.PromptHashesThread)
	assert.Empty(t, state.PromptBlockHashes.Hashes)
}

// Archived and evicted rollups are maintained incrementally per endpoint
// across archive, wake-up, credit, state change, move, and eviction.
func TestEndpointArchivedAndEvictedRollups(t *testing.T) {
	t.Parallel()

	r, now := newClockedRegistry(time.Unix(1000, 0))
	viewA := r.RegisterEndpoint("default/pod-a", testDLEndpoint(testEndpoint()))

	require.True(t, r.RecordDispatch("s1", "a1", "default/pod-a", 100, attrprefix.PromptBlockHashes{}))
	r.RecordResponse("s1", "a1", true, TurnUsage{TotalTokens: 700}, ResponseSignal{})
	require.True(t, r.RecordDispatch("s2", "b1", "default/pod-a", 100, attrprefix.PromptBlockHashes{}))
	r.RecordResponse("s2", "b1", true, TurnUsage{TotalTokens: 400}, ResponseSignal{})
	assert.Equal(t, int64(1100), viewA.TotalContextTokens())
	assert.Zero(t, viewA.ArchivedTokens())

	_, ok := r.Archive("s1")
	require.True(t, ok)
	assert.Equal(t, int64(700), viewA.ArchivedTokens())

	// Waking s1 moves its tokens back into the active set.
	require.True(t, r.RecordDispatch("s1", "a2", "default/pod-a", 100, attrprefix.PromptBlockHashes{}))
	assert.Zero(t, viewA.ArchivedTokens())
	r.RecordResponse("s1", "a2", true, TurnUsage{TotalTokens: 750}, ResponseSignal{})

	// A credit from a current snapshot applies; one from a stale snapshot does not.
	sessions, versions, _ := r.snapshotForSummary()
	var credits []evictionCredit
	for i, s := range sessions {
		if s.SessionID == "s2" {
			credits = append(credits, evictionCredit{identity: "s2", version: versions[i], tokens: 300})
		}
	}
	stale := []evictionCredit{{identity: "s1", version: 0, tokens: 500}}
	r.applyEvictionCredits(append(credits, stale...))
	assert.Equal(t, int64(300), viewA.EvictedTokens())
	state, _ := r.Lookup("s2")
	assert.Equal(t, int64(300), state.EvictedTokens)

	// Any change to s2 clears its credit.
	require.True(t, r.RecordDispatch("s2", "b2", "default/pod-a", 100, attrprefix.PromptBlockHashes{}))
	assert.Zero(t, viewA.EvictedTokens())

	// Eviction removes everything s1 contributed.
	_, ok = r.Archive("s1")
	require.True(t, ok)
	*now = now.Add(2 * time.Hour)
	r.EvictIdle(*now, time.Hour)
	assert.Zero(t, viewA.ArchivedTokens())
	assert.Equal(t, int64(400), viewA.TotalContextTokens())
}
