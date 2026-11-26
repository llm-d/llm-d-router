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

// standingState tracks whether one scope is standing: a request of it waited out the long budget, and it has
// shown backlog since without a break as long as the short budget.
type standingState struct {
	interval, ttl time.Duration

	mu          sync.Mutex
	standingAt  time.Time
	lastBacklog time.Time
}

// observe records whether the scope showed backlog at now. A standing scope stops standing once it has shown
// none for a short budget: with a few dispatches per short budget, a queue held at that budget still
// dispatches an occasional short wait.
func (w *standingState) observe(backlogged bool, now time.Time) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if backlogged {
		w.lastBacklog = now
	} else if !w.standingAt.IsZero() && now.Sub(w.lastBacklog) >= w.ttl {
		w.standingAt = time.Time{}
	}
}

// enter records that a request of the scope waited out the long budget at now. The scope stands from the
// first such request until it shows no backlog for a short budget.
func (w *standingState) enter(now time.Time) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.standingAt.IsZero() {
		w.standingAt = now
	}
	w.lastBacklog = now
}

// cutoff returns the latest enqueue time that has exhausted the standing budget, or zero until the scope
// has stood for a short budget with endpoints present.
func (w *standingState) cutoff(now, regimeSince time.Time) time.Time {
	w.mu.Lock()
	defer w.mu.Unlock()
	if !w.standingAt.IsZero() && regimeSince.After(w.standingAt) {
		w.standingAt = time.Time{}
	}
	cutoff := now.Add(-w.ttl)
	if w.standingAt.IsZero() || w.standingAt.After(cutoff) {
		return time.Time{}
	}
	return cutoff
}

// standingBand tracks the standing state across the flow queues of one priority band.
type standingBand struct {
	window  standingState
	clock   clock.PassiveClock
	backlog func() int64

	mu         sync.Mutex
	lastBucket int64
	dispatched [8]int64
}

// newStandingBand creates backlog tracking for a band. backlog reports the requests queued in it.
func newStandingBand(interval, ttl time.Duration, clk clock.PassiveClock, backlog func() int64) *standingBand {
	return &standingBand{window: standingState{interval: interval, ttl: ttl}, clock: clk, backlog: backlog}
}

// newQueue creates the tracker for one of the band's flow queues.
func (b *standingBand) newQueue() *standingQueue {
	q := newStandingQueue(b.window.interval, b.window.ttl, b.clock)
	q.band = b
	return q
}

// recordDispatch counts a dispatch. The band shows backlog while it holds at least as many requests
// as it dispatched during the last half short budget. The order of service within a band depends on
// its fairness policy, so one request's wait says little about the others.
func (b *standingBand) recordDispatch(now time.Time) {
	width := max(int64(b.window.ttl/2)/int64(len(b.dispatched)), 1)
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
	b.window.observe(b.backlog() >= recent, now)
}

// standingQueue implements `contracts.StandingQueue`. It tracks the standing state of one flow with a
// configured short wait budget.
type standingQueue struct {
	window standingState
	clock  clock.PassiveClock
	band   *standingBand
}

var _ contracts.StandingQueue = &standingQueue{}

// NewStandingQueue returns backlog tracking for a single flow that does not share a band's tracking.
// A priority band creates the tracking of its own flow queues; this serves a `contracts.ManagedQueue`
// assembled outside the registry.
func NewStandingQueue(interval, ttl time.Duration, clk clock.PassiveClock) contracts.StandingQueue {
	return newStandingQueue(interval, ttl, clk)
}

// newStandingQueue creates delay tracking for a single flow.
func newStandingQueue(interval, ttl time.Duration, clk clock.PassiveClock) *standingQueue {
	return &standingQueue{window: standingState{interval: interval, ttl: ttl}, clock: clk}
}

// Start records that the first item entered an empty queue, which ends a standing state after a short budget
// without backlog. The caller has not yet added the item to the band's count, so a zero band backlog means the
// band was empty too.
func (s *standingQueue) Start() {
	now := s.clock.Now()
	s.window.observe(false, now)
	if s.band != nil && s.band.backlog() == 0 {
		s.band.window.observe(false, now)
	}
}

// RecordDispatch records a dispatch. The flow shows backlog when the request waited at least half
// the short budget.
func (s *standingQueue) RecordDispatch(enqueued, now time.Time) {
	s.window.observe(now.Sub(enqueued) >= s.window.ttl-s.window.ttl/2, now)
	if s.band != nil {
		s.band.recordDispatch(now)
	}
}

// LongBudgetExpired records that a request of the flow enqueued at enqueued waited out the long budget at now.
// The flow and its band then stand.
func (s *standingQueue) LongBudgetExpired(enqueued, now time.Time) {
	if now.Sub(enqueued) < s.window.interval {
		return
	}
	s.window.enter(now)
	if s.band != nil {
		s.band.window.enter(now)
	}
}

// ExpiryCutoff returns the latest enqueue time that has exhausted the standing budget of the flow
// or of its band, or zero while neither is standing.
func (s *standingQueue) ExpiryCutoff(now, regimeSince time.Time) time.Time {
	cutoff := s.window.cutoff(now, regimeSince)
	if cutoff.IsZero() && s.band != nil {
		cutoff = s.band.window.cutoff(now, regimeSince)
	}
	return cutoff
}
