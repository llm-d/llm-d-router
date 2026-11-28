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

package inflightload

import (
	"fmt"
	"math/rand"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const ms = time.Millisecond

// testStep is the engine step used by the ledger tests.
const testStep = 200 * ms

// A 3 s prefill drains as time passes; a request dispatched behind it waits for
// what is left of it.
func TestTTFTLedger_Drains(t *testing.T) {
	t0 := time.Unix(1_000_000, 0)
	l := newScoreboardLedger(testStep, nil)
	assert.Equal(t, time.Duration(0), l.backlog(t0), "empty")

	assert.Equal(t, time.Duration(0), l.add("long", t0, 3000*ms), "nothing ahead of the first request")
	assert.Equal(t, 3000*ms, l.backlog(t0))
	assert.Equal(t, 2000*ms, l.backlog(t0.Add(1000*ms)), "1 s of the prefill is done")

	assert.Equal(t, 2000*ms, l.add("short", t0.Add(1000*ms), 100*ms), "waits for the rest of the long prefill")
	assert.Equal(t, 2100*ms, l.backlog(t0.Add(1000*ms)))
	assert.Equal(t, 2, l.len())
}

// A 3 s prefill that is 2.9 s along leaves 0.1 s, not 3 s.
func TestTTFTLedger_NearlyDonePrefill(t *testing.T) {
	t0 := time.Unix(1_000_000, 0)
	l := newScoreboardLedger(testStep, nil)
	l.add("long", t0, 3000*ms)
	assert.Equal(t, 100*ms, l.backlog(t0.Add(2900*ms)))
}

// A first chunk early, on time, or late starts the request behind it then.
func TestTTFTLedger_FirstTokenReanchors(t *testing.T) {
	t0 := time.Unix(1_000_000, 0)
	for _, done := range []time.Duration{2000 * ms, 3000 * ms, 4000 * ms} {
		t.Run(done.String(), func(t *testing.T) {
			l := newScoreboardLedger(testStep, nil)
			l.add("long", t0, 3000*ms)
			l.add("short", t0, 100*ms)
			at := t0.Add(done)
			l.firstToken("long", at)
			assert.Equal(t, 100*ms, l.backlog(at))
			assert.Equal(t, 50*ms, l.backlog(at.Add(50*ms)))
			l.firstToken("short", at.Add(100*ms))
			assert.Equal(t, 0, l.len())
		})
	}
}

// A request dispatched in an idle gap after a long request's predicted finish
// starts at the long request's late first chunk rather than shifting further by
// the lateness error.
func TestTTFTLedger_LateFirstTokenAfterIdleGap(t *testing.T) {
	t0 := time.Unix(1_000_000, 0)
	l := newScoreboardLedger(testStep, nil)
	l.add("long", t0, 1000*ms)              // predicted done at t0+1 s
	l.add("short", t0.Add(1200*ms), 100*ms) // dispatched after that
	l.firstToken("long", t0.Add(2000*ms))   // 1 s late
	assert.Equal(t, 100*ms, l.backlog(t0.Add(2000*ms)), "starts at the first chunk, not at t0+2.2 s")
}

// Requests ahead of a first chunk are batched with it: at most one step is left.
func TestTTFTLedger_AheadCappedAtOneStep(t *testing.T) {
	t0 := time.Unix(1_000_000, 0)
	l := newScoreboardLedger(testStep, nil)
	l.add("a", t0, 1000*ms)
	l.add("b", t0, 100*ms)
	at := t0.Add(300 * ms)
	l.firstToken("b", at)
	assert.Equal(t, testStep, l.backlog(at))
}

// A request past its predicted finish without a first chunk is held one step
// (or its whole work, if shorter) from done, and so are requests behind it.
func TestTTFTLedger_OverdueFloor(t *testing.T) {
	t0 := time.Unix(1_000_000, 0)
	l := newScoreboardLedger(testStep, nil)
	l.add("a", t0, 1000*ms)
	assert.Equal(t, testStep, l.backlog(t0.Add(5000*ms)))
	l.add("b", t0.Add(5000*ms), 100*ms)
	assert.Equal(t, testStep+100*ms, l.backlog(t0.Add(5000*ms)))

	short := newScoreboardLedger(testStep, nil)
	short.add("s", t0, 50*ms)
	assert.Equal(t, 50*ms, short.backlog(t0.Add(time.Second)))
}

// A request that ends without a streamed first chunk leaves; entries behind it
// move up without shifting before their own dispatch floor.
func TestTTFTLedger_Remove(t *testing.T) {
	t0 := time.Unix(1_000_000, 0)
	l := newScoreboardLedger(testStep, nil)
	l.add("long", t0, 3000*ms)
	l.add("short", t0.Add(500*ms), 100*ms)
	l.remove("long")
	assert.Equal(t, 100*ms, l.backlog(t0.Add(100*ms)), "short has not been dispatched by its own clock yet")
	assert.Equal(t, 50*ms, l.backlog(t0.Add(550*ms)))
	l.remove("missing")
	l.firstToken("missing", t0)
	l.remove("short")
	assert.Equal(t, 0, l.len())
}

// engineQueue: a request seen waiting at a scrape does not drain before the
// scrape regardless of its dispatch time.
func TestTTFTLedger_QueuedStartsNoEarlierThanScrape(t *testing.T) {
	t0 := time.Unix(1_000_000, 0)
	l := newScoreboardLedger(testStep, nil)
	l.add("a", t0, 500*ms)
	require.True(t, l.reconcile(t0.Add(400*ms), 2, 1, 1, 0, t0.Add(400*ms)))
	assert.Equal(t, 500*ms, l.backlog(t0.Add(400*ms)), "a's full 0.5 s: it has not started")
	assert.Equal(t, 1, l.queueState().external)
	assert.False(t, l.reconcile(t0.Add(400*ms), 0, 0, 0, 0, t0.Add(400*ms)), "same scrape twice")
}

// engineQueue: a queued request starts at the first chunk of the request ahead
// of it rather than at its dispatch.
func TestTTFTLedger_QueuedStartsAtFirstChunkAhead(t *testing.T) {
	t0 := time.Unix(1_000_000, 0)
	l := newScoreboardLedger(testStep, nil)
	l.add("a", t0, 300*ms)
	l.add("b", t0.Add(10*ms), 100*ms)
	require.True(t, l.reconcile(t0.Add(50*ms), 1, 1, 0, 0, t0.Add(50*ms)))
	_, admitted, queued := l.stateCounts()
	assert.Equal(t, []int{1, 1}, []int{admitted, queued})
	l.firstToken("a", t0.Add(800*ms))
	assert.Equal(t, 100*ms, l.backlog(t0.Add(800*ms)))
	assert.Equal(t, 40*ms, l.backlog(t0.Add(860*ms)))
}

// engineQueue: when two pending requests are running, the older is capped to
// one step past the scrape and the newer keeps its progress since the scrape
// when the older streams its first chunk.
func TestTTFTLedger_AdmittedKeepsProgress(t *testing.T) {
	t0 := time.Unix(1_000_000, 0)
	build := func() *ttftLedger {
		l := newScoreboardLedger(testStep, nil)
		l.add("a", t0, 1000*ms)
		l.add("b", t0, 1000*ms)
		l.add("c", t0, 100*ms)
		return l
	}

	queue := build()
	require.True(t, queue.reconcile(t0.Add(100*ms), 1, 2, 0, 0, t0.Add(100*ms)))
	unknown, admitted, queued := queue.stateCounts()
	assert.Equal(t, []int{0, 2, 1}, []int{unknown, admitted, queued})
	assert.Equal(t, 200*ms+1000*ms+100*ms, queue.backlog(t0.Add(100*ms)))
	at := t0.Add(250 * ms)
	queue.firstToken("a", at)
	assert.Equal(t, 850*ms+100*ms, queue.backlog(at))

	dispatch := build()
	dispatch.firstToken("a", at)
	assert.Equal(t, 1000*ms+100*ms, dispatch.backlog(at), "b restarts at a's first chunk")
}

// engineQueue: running counts include decoding requests, recent completions
// after the scrape count as pending at the scrape, and requests within
// transitDelay of the scrape remain unclassified.
func TestTTFTLedger_ReconcileCounting(t *testing.T) {
	t0 := time.Unix(1_000_000, 0)
	l := newScoreboardLedger(testStep, nil)
	l.add("a", t0, 300*ms)
	l.add("b", t0.Add(10*ms), 300*ms)
	l.add("c", t0.Add(95*ms), 300*ms)
	l.firstToken("a", t0.Add(120*ms))
	require.True(t, l.reconcile(t0.Add(100*ms), 0, 3, 1, 10*ms, t0.Add(130*ms)))
	q := l.queueState()
	assert.Equal(t, 2, q.pending, "a (left since) and b; c is within transitDelay")
	assert.Equal(t, 2, q.admitted)
	assert.Equal(t, 0, q.queued)
	unknown, admitted, queued := l.stateCounts()
	assert.Equal(t, []int{1, 1, 0}, []int{unknown, admitted, queued})
}

// Under random dispatches, first chunks, removals, and scrapes, no entry starts
// before its dispatch time and backlog stays non-negative and bounded.
func TestTTFTLedger_NeverStartsBeforeDispatch(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	t0 := time.Unix(1_000_000, 0)
	for trial := 0; trial < 200; trial++ {
		l := newScoreboardLedger(testStep, nil)
		now := t0
		var ids []string
		next := 0
		for step := 0; step < 60; step++ {
			now = now.Add(time.Duration(rng.Intn(300)) * ms)
			switch r := rng.Intn(10); {
			case r < 4 || len(ids) == 0:
				id := fmt.Sprintf("r%d", next)
				next++
				l.add(id, now, time.Duration(1+rng.Intn(2000))*ms)
				ids = append(ids, id)
			case r < 7:
				i := rng.Intn(len(ids))
				l.firstToken(ids[i], now)
				ids = append(ids[:i], ids[i+1:]...)
			case r < 8:
				i := rng.Intn(len(ids))
				l.remove(ids[i])
				ids = append(ids[:i], ids[i+1:]...)
			default:
				l.reconcile(now.Add(-time.Duration(rng.Intn(50))*ms), rng.Intn(4), rng.Intn(4), rng.Intn(2), 0, now)
			}
			l.mu.Lock()
			spans := l.scheduleLocked(now)
			var total time.Duration
			for i, s := range spans {
				e := l.entries[i]
				require.False(t, s.start.Before(e.dispatched), "trial %d: %s starts %v before its dispatch", trial, e.requestID, e.dispatched.Sub(s.start))
				require.False(t, s.finish.Before(s.start))
				total += e.work
			}
			b := l.backlogLocked(now)
			l.mu.Unlock()
			require.GreaterOrEqual(t, b, time.Duration(0))
			require.LessOrEqual(t, b, total+time.Duration(len(spans))*testStep)
		}
	}
}

func TestTTFTLedgers(t *testing.T) {
	ls := ttftLedgers{step: testStep}
	assert.Nil(t, ls.peek("ep"))
	l := ls.get("ep")
	assert.Same(t, l, ls.get("ep"))
	assert.Same(t, l, ls.peek("ep"))
	assert.Equal(t, testStep, l.step)
	ls.delete("ep")
	assert.Nil(t, ls.peek("ep"))
}
