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

package registry

import (
	"sync"
	"time"

	"k8s.io/utils/clock"

	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
)

// standingState tracks whether one scope is standing: a request of it waited out the long budget, or as many
// callers gave up on its queue as it ever held queued, and it has shown backlog since without a break as long
// as the short budget.
type standingState struct {
	longBudget, shortBudget time.Duration

	mu          sync.Mutex
	standingAt  time.Time
	lastBacklog time.Time
	// callersLeft counts the callers that gave up since the scope last showed no backlog for a short budget, and
	// peakHeld is the most requests the scope held at once over the same time.
	callersLeft int64
	peakHeld    int64
}

// observe records whether the scope showed backlog at now, while it holds held queued requests. A standing
// scope stops standing once it has shown none for a short budget: with a few dispatches per short budget, a
// queue held at that budget still dispatches an occasional short wait. Only a band passes held; a flow counts
// no callers.
func (st *standingState) observe(backlogged bool, held int64, now time.Time) {
	st.mu.Lock()
	defer st.mu.Unlock()
	if backlogged {
		st.lastBacklog = now
	} else if now.Sub(st.lastBacklog) >= st.shortBudget {
		st.standingAt = time.Time{}
		st.callersLeft = 0
		st.peakHeld = 0
	}
	st.peakHeld = max(st.peakHeld, held)
}

// enter makes the scope stand at now, unless it already does: a request of it waited out the long budget, or
// as many callers gave up on its queue as its band ever held. It stands until it shows no backlog for a short
// budget.
func (st *standingState) enter(now time.Time) {
	st.mu.Lock()
	defer st.mu.Unlock()
	st.enterLocked(now)
}

func (st *standingState) enterLocked(now time.Time) {
	if st.standingAt.IsZero() {
		st.standingAt = now
	}
	st.lastBacklog = now
}

// callerLeft counts a caller of the scope that gave up at now, while the scope holds held queued requests. It
// reports whether the scope stands: it holds requests, and as many callers have given up during its current
// backlog as it held at its fullest. Until then its queue has taken in more requests than their callers gave
// up, as it does while only a few callers are short of patience. The callers of one burst cannot reach that
// number, because some of the burst is served, and the fullest queue does not shrink when its tail leaves at
// once. Comparing two counts keeps the rule independent of the pool's rate.
func (st *standingState) callerLeft(now time.Time, held int64) bool {
	st.mu.Lock()
	defer st.mu.Unlock()
	st.callersLeft++
	st.peakHeld = max(st.peakHeld, held)
	if held == 0 || st.callersLeft < st.peakHeld {
		return false
	}
	st.enterLocked(now)
	return true
}

// cutoff returns the latest enqueue time that has exhausted the standing budget, or zero until the scope
// has stood for a short budget with endpoints present. A scope that started standing before the current
// period with endpoints began stops standing: the pool lost its endpoints in between.
func (st *standingState) cutoff(now, regimeSince time.Time) time.Time {
	st.mu.Lock()
	defer st.mu.Unlock()
	if !st.standingAt.IsZero() && regimeSince.After(st.standingAt) {
		st.standingAt = time.Time{}
		st.callersLeft = 0
		st.peakHeld = 0
	}
	cutoff := now.Add(-st.shortBudget)
	if st.standingAt.IsZero() || st.standingAt.After(cutoff) {
		return time.Time{}
	}
	return cutoff
}

// standingBand tracks the standing state across the flow queues of one priority band.
type standingBand struct {
	state   standingState
	clock   clock.PassiveClock
	backlog func() int64

	mu         sync.Mutex
	lastBucket int64
	dispatched [8]int64
}

// newStandingBand creates backlog tracking for a band. backlog reports the requests queued in it.
func newStandingBand(longBudget, shortBudget time.Duration, clk clock.PassiveClock, backlog func() int64) *standingBand {
	return &standingBand{
		state:   standingState{longBudget: longBudget, shortBudget: shortBudget},
		clock:   clk,
		backlog: backlog,
	}
}

// newQueue creates the tracker for one of the band's flow queues.
func (b *standingBand) newQueue() *standingQueue {
	q := newStandingQueue(b.state.longBudget, b.state.shortBudget, b.clock)
	q.band = b
	return q
}

// recordDispatch counts a dispatch. The band shows backlog while it holds at least as many requests
// as it dispatched during the last half short budget. The order of service within a band depends on
// its fairness policy, so one request's wait says little about the others.
func (b *standingBand) recordDispatch(now time.Time) {
	width := max(int64(b.state.shortBudget/2)/int64(len(b.dispatched)), 1)
	bucket := now.UnixNano() / width
	b.mu.Lock()
	if bucket-b.lastBucket >= int64(len(b.dispatched)) {
		b.dispatched = [8]int64{}
	} else {
		for i := b.lastBucket + 1; i <= bucket; i++ {
			b.dispatched[i%int64(len(b.dispatched))] = 0
		}
	}
	b.lastBucket = bucket
	b.dispatched[bucket%int64(len(b.dispatched))]++
	var recent int64
	for _, n := range b.dispatched {
		recent += n
	}
	b.mu.Unlock()
	held := b.backlog()
	b.state.observe(held >= recent, held, now)
}

// standingQueue implements `contracts.StandingQueue`. It tracks the standing state of one flow with a
// configured short wait budget.
type standingQueue struct {
	state standingState
	clock clock.PassiveClock
	band  *standingBand
}

var _ contracts.StandingQueue = &standingQueue{}

// NewStandingQueue returns backlog tracking for a single flow that does not share a band's tracking.
// A priority band creates the tracking of its own flow queues; this serves a `contracts.ManagedQueue`
// assembled outside the registry.
func NewStandingQueue(longBudget, shortBudget time.Duration, clk clock.PassiveClock) contracts.StandingQueue {
	return newStandingQueue(longBudget, shortBudget, clk)
}

// newStandingQueue creates delay tracking for a single flow.
func newStandingQueue(longBudget, shortBudget time.Duration, clk clock.PassiveClock) *standingQueue {
	return &standingQueue{state: standingState{longBudget: longBudget, shortBudget: shortBudget}, clock: clk}
}

// Start records that the first item entered an empty queue, which ends a standing state after a short budget
// without backlog. The caller has not yet added the item to the band's count, so a zero band backlog means the
// band was empty too.
func (s *standingQueue) Start() {
	now := s.clock.Now()
	s.state.observe(false, 0, now)
	if s.band != nil && s.band.backlog() == 0 {
		s.band.state.observe(false, 0, now)
	}
}

// RecordDispatch records a dispatch. The flow shows backlog when the request waited at least half
// the short budget.
func (s *standingQueue) RecordDispatch(enqueued, now time.Time) {
	s.state.observe(now.Sub(enqueued) >= s.state.shortBudget-s.state.shortBudget/2, 0, now)
	if s.band != nil {
		s.band.recordDispatch(now)
	}
}

// LongBudgetExpired records that a request of the flow enqueued at enqueued waited out the long budget at now.
// The flow and its band then stand.
func (s *standingQueue) LongBudgetExpired(enqueued, now time.Time) {
	if now.Sub(enqueued) < s.state.longBudget {
		return
	}
	s.state.enter(now)
	if s.band != nil {
		s.band.state.enter(now)
	}
}

// CallerLeft records that at now the caller of a request of the flow gave up: it cancelled the request in the
// queue, with sinceDispatch zero, or left sinceDispatch after its dispatch and before any response body. It
// counts a request that queued for at least the short budget and for at least as long as sinceDispatch: its
// caller ran out of patience over the queue wait. The band, and with it the flow, stands once as many such
// callers have given up during the band's backlog as the band held queued at its fullest. A queue outside a
// band has no such count.
func (s *standingQueue) CallerLeft(queued, sinceDispatch time.Duration, now time.Time) {
	if queued < s.state.shortBudget || queued < sinceDispatch || s.band == nil {
		return
	}
	if s.band.state.callerLeft(now, s.band.backlog()) {
		s.state.enter(now)
	}
}

// ExpiryCutoff returns the latest enqueue time that has exhausted the standing budget of the flow
// or of its band, or zero while neither is standing.
func (s *standingQueue) ExpiryCutoff(now, regimeSince time.Time) time.Time {
	cutoff := s.state.cutoff(now, regimeSince)
	if cutoff.IsZero() && s.band != nil {
		cutoff = s.band.state.cutoff(now, regimeSince)
	}
	return cutoff
}
