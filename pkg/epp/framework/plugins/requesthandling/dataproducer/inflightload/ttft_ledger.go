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
	"sort"
	"sync"
	"time"
)

// ttftLedger holds per-endpoint TTFT estimator state: prefills dispatched to
// the endpoint that have not streamed a first chunk, in dispatch order, each
// with its predicted prefill time w = tau(u, c) from the cost curve and the
// earliest time it can have started. The estimate for a new request is the
// remaining prefill time of all entries in the ledger plus its own tau.
//
// Pending prefills run first come, first served under a per-step token budget:
//
//	start(i)  = max(floor(i), finish(i-1))
//	finish(i) = min(start(i) + w(i), cap(i))
//
// floor(i) starts at dispatch time and cap(i) is unbounded; both tighten from
// later observations:
//
//   - A first chunk of request k at t ends k's prefill. Requests behind k
//     cannot have started before t, so their floor becomes t (unless a scrape
//     saw an entry running earlier). Requests ahead of k without a first chunk
//     are batched with k and are capped at t + step.
//   - With startTime engineQueue, scraped engine queue counts at scrape time s
//     classify pending requests into running and waiting (see reconcile). A
//     waiting request's floor becomes s. Running requests ahead of the newest
//     running request are capped at s + step, while the newest running request
//     retains progress since s across an earlier request's first chunk.
type ttftLedger struct {
	mu      sync.Mutex
	entries []*ledgerEntry
	// step is one engine step's prefill time: the cap on requests ahead of a
	// first chunk and the overdue floor.
	step time.Duration
	// recent holds requests that streamed a first chunk within recentWindow so
	// scrapes taken before their first chunk still count them as pending.
	recent []recentEntry
	// lastScrape is the UpdateTime of the last scrape reconciled.
	lastScrape time.Time
	// queue records the last reconciled scrape state.
	queue engineQueueState
	// lastFirstToken records the latest streaming first-chunk timestamp.
	lastFirstToken time.Time
	// sb, when set, extends the ledger into a sequence-slot scoreboard.
	sb                  *scoreboard
	decoding            map[string]decodeEntry
	runningSamples      []int
	waitSince           time.Time
	stallRunning        int
	episodeRecorded     bool
	postStallMaxRunning int
	maxRunningEver      int
	kvUsage             float64
	kvRunning           int
}

type entryState uint8

const (
	// stateUnknown: no scrape has classified the request yet.
	stateUnknown entryState = iota
	// stateAdmitted: the engine was running the request at a scrape.
	stateAdmitted
	// stateQueued: the engine had the request in its waiting queue at a scrape.
	stateQueued
)

func (s entryState) String() string {
	switch s {
	case stateUnknown:
		return "unknown"
	case stateAdmitted:
		return "admitted"
	case stateQueued:
		return "queued"
	default:
		return "unknown"
	}
}

type ledgerEntry struct {
	requestID  string
	dispatched time.Time
	work       time.Duration
	// floor is the earliest time this prefill can have started.
	floor time.Time
	// cap, when set, bounds its finish: one step past a later request's first
	// chunk or past a scrape that saw a later request running.
	cap time.Time
	// admittedAt is the first scrape that saw this entry running.
	admittedAt time.Time
	state      entryState
	// out is predicted output tokens for scoreboard slot hold modeling.
	out float64
	// maxOut, when > 0, is the client's explicit max_tokens cap.
	maxOut float64
}

// capAt bounds the entry's finish at end.
func (e *ledgerEntry) capAt(end time.Time) {
	if e.cap.IsZero() || e.cap.After(end) {
		e.cap = end
	}
}

type recentEntry struct {
	dispatched time.Time
	left       time.Time
}

// recentWindow is how long a request that streamed its first chunk is retained
// for scrape reconciliation.
const recentWindow = time.Second

// engineQueueState summarizes one reconciled queue scrape.
type engineQueueState struct {
	scrapeTime time.Time
	waiting    int
	running    int
	decoding   int
	pending    int
	admitted   int
	queued     int
	external   int
}

// newScoreboardLedger builds a ledger with optional sequence-slot modeling.
func newScoreboardLedger(step time.Duration, sb *scoreboard) *ttftLedger {
	l := &ttftLedger{step: step, sb: sb}
	if sb != nil {
		l.decoding = map[string]decodeEntry{}
	}
	return l
}

// add appends a request dispatched at now with predicted prefill time work and
// returns the remaining prefill time of requests ahead of it.
func (l *ttftLedger) add(requestID string, now time.Time, work time.Duration) time.Duration {
	return l.addWithOutput(requestID, now, work, 1)
}

// addWithOutput is add with out predicted output tokens.
func (l *ttftLedger) addWithOutput(requestID string, now time.Time, work time.Duration, out float64) time.Duration {
	return l.addWithOutputCap(requestID, now, work, out, 0)
}

// addWithOutputCap is addWithOutput with the client's explicit max_tokens cap
// (maxOut <= 0 when unset).
func (l *ttftLedger) addWithOutputCap(requestID string, now time.Time, work time.Duration, out, maxOut float64) time.Duration {
	l.mu.Lock()
	defer l.mu.Unlock()
	ahead := l.backlogLocked(now)
	l.entries = append(l.entries, &ledgerEntry{requestID: requestID, dispatched: now, work: work, floor: now, out: out, maxOut: maxOut})
	return ahead
}

// backlog returns the remaining prefill time of every request in the ledger at now.
func (l *ttftLedger) backlog(now time.Time) time.Duration {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.backlogLocked(now)
}

func (l *ttftLedger) backlogLocked(now time.Time) time.Duration {
	var total time.Duration
	for _, s := range l.scheduleLocked(now) {
		total += s.remaining(now)
	}
	return total
}

// span is one entry's modeled prefill interval.
type span struct {
	start, finish time.Time
}

// remaining returns the portion of span after now.
func (s span) remaining(now time.Time) time.Duration {
	from := s.start
	if now.After(from) {
		from = now
	}
	if d := s.finish.Sub(from); d > 0 {
		return d
	}
	return 0
}

// scheduleLocked runs entries serially from their floors and returns each
// entry's modeled prefill interval at now.
func (l *ttftLedger) scheduleLocked(now time.Time) []span {
	spans := make([]span, len(l.entries))
	var prev time.Time
	for i, e := range l.entries {
		start := e.floor
		if prev.After(start) {
			start = prev
		}
		finish := start.Add(e.work)
		if !e.cap.IsZero() && finish.After(e.cap) {
			finish = e.cap
		}
		if finish.Before(start) {
			start = finish
		}
		// Overdue: predicted done without a first chunk yet. Hold one step
		// (or its whole work, if shorter) from done.
		if !finish.After(now) && e.work > 0 {
			start, finish = now, now.Add(min(l.step, e.work))
		}
		spans[i] = span{start: start, finish: finish}
		if finish.After(prev) {
			prev = finish
		}
	}
	return spans
}

// firstToken records the first streamed chunk of requestID at now: it removes
// the entry, caps earlier entries at one step from now, and re-anchors later
// entries to now (or their admittedAt scrape time if earlier).
func (l *ttftLedger) firstToken(requestID string, now time.Time) {
	l.mu.Lock()
	defer l.mu.Unlock()
	idx := l.indexOf(requestID)
	if idx < 0 {
		return
	}
	if now.After(l.lastFirstToken) {
		l.lastFirstToken = now
	}
	for _, e := range l.entries[:idx] {
		e.capAt(now.Add(l.step))
	}
	l.recent = append(l.recent, recentEntry{dispatched: l.entries[idx].dispatched, left: now})
	if l.decoding != nil {
		l.decoding[requestID] = decodeEntry{firstChunk: now, out: l.entries[idx].out, maxOut: l.entries[idx].maxOut}
	}
	l.removeAt(idx)
	for _, e := range l.entries[idx:] {
		anchor := now
		if e.state == stateAdmitted && e.admittedAt.Before(now) {
			anchor = e.admittedAt
		}
		if anchor.After(e.floor) {
			e.floor = anchor
		}
	}
	l.pruneRecentLocked(now)
}

// remove drops a request that ended without a streamed first chunk (non-streaming
// completion, error, disconnect, or janitor reap). Entries behind it move up
// without shifting their floors or advancing lastFirstToken.
func (l *ttftLedger) remove(requestID string) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if idx := l.indexOf(requestID); idx >= 0 {
		l.removeAt(idx)
	}
}

// reconcile applies one scrape of the endpoint's engine queue counts taken at
// scrapeTime:
//
//   - pending: requests dispatched at least transitDelay before scrapeTime with
//     no first chunk by scrapeTime, including entries that finished since;
//   - admitted = clamp(running - decoding, 0, len(pending)): oldest pending
//     entries currently prefilling; all but the newest are capped at
//     scrapeTime + step;
//   - the remaining pending entries are marked queued with floor >= scrapeTime;
//   - external = max(0, waiting - queued): waiting requests not tracked by this
//     router replica.
//
// Returns false without mutating state for a scrape no newer than lastScrape.
func (l *ttftLedger) reconcile(scrapeTime time.Time, waiting, running, decoding int, transitDelay time.Duration, now time.Time) bool {
	return l.reconcileWithKV(scrapeTime, waiting, running, decoding, 0, transitDelay, now)
}

// reconcileWithKV applies one queue and KV-cache scrape to the ledger. When
// decoding < 0 and scoreboard tracking is active, decoding is read atomically
// from len(l.decoding) under l.mu.
func (l *ttftLedger) reconcileWithKV(scrapeTime time.Time, waiting, running, decoding int, kvUsage float64, transitDelay time.Duration, now time.Time) bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	if !scrapeTime.After(l.lastScrape) {
		return false
	}
	l.lastScrape = scrapeTime
	if kvUsage < 0 {
		kvUsage = 0
	}
	l.kvUsage = kvUsage
	l.kvRunning = running
	if decoding < 0 && l.decoding != nil {
		decoding = len(l.decoding)
	}
	if decoding < 0 {
		decoding = 0
	}
	l.pruneRecentLocked(now)
	cutoff := scrapeTime.Add(-transitDelay)

	type pend struct {
		dispatched time.Time
		entry      *ledgerEntry // nil for a request that left since the scrape
	}
	var pending []pend
	for _, r := range l.recent {
		if !r.dispatched.After(cutoff) && r.left.After(scrapeTime) {
			pending = append(pending, pend{dispatched: r.dispatched})
		}
	}
	for _, e := range l.entries {
		if !e.dispatched.After(cutoff) {
			pending = append(pending, pend{dispatched: e.dispatched, entry: e})
		}
	}
	sort.SliceStable(pending, func(i, j int) bool { return pending[i].dispatched.Before(pending[j].dispatched) })

	admitted := min(max(running-decoding, 0), len(pending))
	lastStep := scrapeTime.Add(l.step)
	queued := 0
	for i, p := range pending {
		e := p.entry
		switch {
		case e == nil:
			if i >= admitted {
				queued++
			}
		case i < admitted || e.state == stateAdmitted:
			if e.state != stateAdmitted {
				e.state = stateAdmitted
				e.admittedAt = scrapeTime
				if e.floor.After(scrapeTime) {
					e.floor = scrapeTime
				}
			}
			if i < admitted-1 {
				e.capAt(lastStep)
			}
		default:
			queued++
			e.state = stateQueued
			if scrapeTime.After(e.floor) {
				e.floor = scrapeTime
			}
		}
	}
	l.queue = engineQueueState{
		scrapeTime: scrapeTime,
		waiting:    waiting,
		running:    running,
		decoding:   decoding,
		pending:    len(pending),
		admitted:   len(pending) - queued,
		queued:     queued,
		external:   max(waiting-queued, 0),
	}
	if l.sb != nil {
		l.observeScrapeLocked(scrapeTime, waiting, running, admitted)
	}
	return true
}

// queueState returns the last reconciled scrape state.
func (l *ttftLedger) queueState() engineQueueState {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.queue
}

// stateCounts returns how many entries are in each classification state.
func (l *ttftLedger) stateCounts() (unknown, admitted, queued int) {
	l.mu.Lock()
	defer l.mu.Unlock()
	for _, e := range l.entries {
		switch e.state {
		case stateUnknown:
			unknown++
		case stateAdmitted:
			admitted++
		case stateQueued:
			queued++
		}
	}
	return unknown, admitted, queued
}

func (l *ttftLedger) len() int {
	l.mu.Lock()
	defer l.mu.Unlock()
	return len(l.entries)
}

func (l *ttftLedger) pruneRecentLocked(now time.Time) {
	keep := l.recent[:0]
	for _, r := range l.recent {
		if now.Sub(r.left) <= recentWindow {
			keep = append(keep, r)
		}
	}
	for i := len(keep); i < len(l.recent); i++ {
		l.recent[i] = recentEntry{}
	}
	l.recent = keep
}

func (l *ttftLedger) indexOf(requestID string) int {
	for i, e := range l.entries {
		if e.requestID == requestID {
			return i
		}
	}
	return -1
}

func (l *ttftLedger) removeAt(idx int) {
	copy(l.entries[idx:], l.entries[idx+1:])
	l.entries[len(l.entries)-1] = nil
	l.entries = l.entries[:len(l.entries)-1]
}

// ttftLedgers holds one ttftLedger per endpoint.
type ttftLedgers struct {
	step time.Duration
	sb   *scoreboard
	m    sync.Map // endpoint ID -> *ttftLedger
}

func (p *ttftLedgers) get(endpointID string) *ttftLedger {
	if l, ok := p.m.Load(endpointID); ok {
		return l.(*ttftLedger)
	}
	l, _ := p.m.LoadOrStore(endpointID, newScoreboardLedger(p.step, p.sb))
	return l.(*ttftLedger)
}

// peek returns the endpoint's ledger without creating one.
func (p *ttftLedgers) peek(endpointID string) *ttftLedger {
	if l, ok := p.m.Load(endpointID); ok {
		return l.(*ttftLedger)
	}
	return nil
}

func (p *ttftLedgers) delete(endpointID string) {
	p.m.Delete(endpointID)
}
