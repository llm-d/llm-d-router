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
	"container/heap"
	"fmt"
	"math"
	"sync/atomic"
	"time"
)

// ScoreboardConfig extends the per-endpoint prefill ledger (ttftLedger) with
// sequence-slot concurrency modeling. Serving engines admit a waiting request
// only while fewer than C requests are running (max_num_seqs), and each request
// holds its slot from admission until its final generated token. A request
// queued behind full slots therefore starts at the earliest decode completion
// rather than at a first chunk.
type ScoreboardConfig struct {
	// Slots is each endpoint's sequence slot limit C (vLLM max_num_seqs).
	// 0 means unlimited unless ObserveSlots infers a cap.
	Slots int `json:"slots,omitempty"`
	// ObserveSlots infers C from scraped engine queue counts (requires
	// startTime: engineQueue): the largest running count seen across confirmed
	// admission-stall episodes (waiting > 0, running > 0, no router prefill
	// admitted, kvUsage < 0.75, and no first chunk completing across scrapes
	// spanning at least one engine step, over the last 64 episodes), raised by
	// any higher post-stall running count and shared to sibling endpoints with
	// no local stall yet. When Slots is also set, the smaller value wins.
	ObserveSlots bool `json:"observeSlots,omitempty"`
	// TPOTMs is the initial time per output token in ms (default 15). It then
	// tracks an EMA of each completed request's
	// (last chunk - first chunk) / (completion tokens - 1).
	TPOTMs float64 `json:"tpotMs,omitempty"`
	// OverdueHoldFraction keeps a decoding request whose output is not capped
	// at or below its predicted output length by client max_tokens from
	// collapsing to a single TPOT once its predicted completion passes: its
	// remaining slot hold is floored at max(tpot, overdueHoldFraction*hold(out)),
	// capped at client max_tokens completion time when max_tokens > out.
	// Must be in [0, 1]; 0 (default) holds an overdue decode one TPOT from now.
	OverdueHoldFraction float64 `json:"overdueHoldFraction,omitempty"`
	// DecodeContentionFactor scales below-cap decode-batch interference on TTFT
	// when busy > 0. Letting steps = decodeContentionFactor * min(busy, C) and
	// epTPOT = tpotForActive(min(busy, C)) (linearly interpolated from initTPOT
	// through the pool-wide (poolActive, poolTPOT) EMA and capped at 3*poolTPOT):
	//   steps <= 1.0: (0.5 + steps) * epTPOT
	//   steps >  1.0: 1.5 * epTPOT + (steps - 1.0) * baseTPOT
	// Computing epTPOT from pool-wide parameters keeps contention strictly
	// monotonic in active concurrency while reflecting real per-endpoint batch
	// step times across concurrency skew without quadratic growth.
	// Must be finite and >= 0; 0 (default) disables it.
	DecodeContentionFactor float64 `json:"decodeContentionFactor,omitempty"`
	// KVHighWater, when in (0, 1), adds a smooth bounded KV-pressure TTFT
	// penalty whenever the latest fresh engine scrape reports
	// KVCacheUsagePercent >= kvHighWater and running > 0:
	//   excess    = min((kvUsage - kvHighWater) / (1 - kvHighWater), 1)
	//   kvPenalty = excess * max(2*poolTPOT, 2*step)
	// Requires startTime: engineQueue. 0 (default) disables it.
	KVHighWater float64 `json:"kvHighWater,omitempty"`
}

const (
	defaultScoreboardTPOT = 15 * time.Millisecond
	// scoreboardTPOTEMA is the EMA weight for each pool-wide TPOT and active
	// concurrency observation.
	scoreboardTPOTEMA = 0.05
	// initialStreamingTPOTSampleEvents and minStreamingTPOTElapsed gate
	// in-progress streaming TPOT updates (at geometric event watermarks 16, 32,
	// 64, ...) so poolTPOT converges rapidly on cold long-decode surges without
	// adding hot-path contention or noisy short-window samples.
	initialStreamingTPOTSampleEvents = 16
	minStreamingTPOTElapsed          = 500 * time.Millisecond
	// kvHighWaterMaxAge bounds how long a scraped KV-cache reading keeps the
	// KV-pressure penalty active without a newer scrape.
	kvHighWaterMaxAge = 5 * time.Second
	// observeSlotsMaxKVUsage skips recording an ObserveSlots stall episode once
	// KV-cache usage reaches this fraction so KV-memory stalls are not
	// misclassified as a fixed max_num_seqs slot limit.
	observeSlotsMaxKVUsage = 0.75
	// observedSlotsWindow and observedSlotsMin bound per-episode slot-cap
	// samples inferred from engine queue scrapes.
	observedSlotsWindow = 64
	observedSlotsMin    = 1
)

func (c *ScoreboardConfig) validate() error {
	if c == nil {
		return nil
	}
	if c.Slots < 0 {
		return fmt.Errorf("scoreboard.slots must be >= 0, got %d", c.Slots)
	}
	if c.TPOTMs < 0 || math.IsInf(c.TPOTMs, 0) || math.IsNaN(c.TPOTMs) {
		return fmt.Errorf("scoreboard.tpotMs must be finite and >= 0, got %v", c.TPOTMs)
	}
	if c.OverdueHoldFraction < 0 || c.OverdueHoldFraction > 1 || math.IsNaN(c.OverdueHoldFraction) {
		return fmt.Errorf("scoreboard.overdueHoldFraction must be in [0, 1], got %v", c.OverdueHoldFraction)
	}
	if c.DecodeContentionFactor < 0 || math.IsInf(c.DecodeContentionFactor, 0) || math.IsNaN(c.DecodeContentionFactor) {
		return fmt.Errorf("scoreboard.decodeContentionFactor must be finite and >= 0, got %v", c.DecodeContentionFactor)
	}
	if c.KVHighWater < 0 || c.KVHighWater >= 1 || math.IsNaN(c.KVHighWater) {
		return fmt.Errorf("scoreboard.kvHighWater must be in [0, 1), got %v", c.KVHighWater)
	}
	return nil
}

// scoreboard holds the pool-wide sequence-slot model shared across endpoints.
type scoreboard struct {
	slots                  int
	observe                bool
	overdueHoldFraction    float64
	decodeContentionFactor float64
	kvHighWater            float64
	initTPOT               time.Duration
	tpotNanos              atomic.Int64
	poolActiveBits         atomic.Uint64
	observedSlots          atomic.Int64
}

func newScoreboard(c *ScoreboardConfig) *scoreboard {
	if c == nil {
		return nil
	}
	s := &scoreboard{
		slots:                  c.Slots,
		observe:                c.ObserveSlots,
		overdueHoldFraction:    c.OverdueHoldFraction,
		decodeContentionFactor: c.DecodeContentionFactor,
		kvHighWater:            c.KVHighWater,
	}
	tpot := defaultScoreboardTPOT
	if c.TPOTMs > 0 {
		tpot = time.Duration(c.TPOTMs * float64(time.Millisecond))
	}
	s.initTPOT = tpot
	s.tpotNanos.Store(max(int64(tpot), 1))
	return s
}

func (s *scoreboard) tpot() time.Duration { return time.Duration(s.tpotNanos.Load()) }

// tpotForActive returns the pool-calibrated linear step time estimate for an
// endpoint with active concurrent decoding requests:
//
//	m_tpot = max(poolTPOT - initTPOT, 0) / max(poolActive, 1)
//	est    = min(initTPOT + m_tpot * active, 3 * poolTPOT)
//
// When poolTPOT <= initTPOT or no active-concurrency observations exist yet,
// returns poolTPOT unchanged.
func (s *scoreboard) tpotForActive(active int) time.Duration {
	poolTPOT := s.tpot()
	if poolTPOT <= s.initTPOT {
		return poolTPOT
	}
	poolActive := math.Float64frombits(s.poolActiveBits.Load())
	if poolActive <= 0 {
		return poolTPOT
	}
	slope := float64(poolTPOT-s.initTPOT) / math.Max(poolActive, 1.0)
	est := float64(s.initTPOT) + slope*float64(max(active, 0))
	if capTPOT := 3.0 * float64(poolTPOT); est > capTPOT {
		est = capTPOT
	}
	return max(time.Duration(est), time.Nanosecond)
}

// observeTPOT updates the pool-wide TPOT EMA from a completed request with
// completionTokens generated between firstChunk and lastChunk.
func (s *scoreboard) observeTPOT(firstChunk, lastChunk time.Time, completionTokens int) {
	s.observeTPOTWithActive(firstChunk, lastChunk, completionTokens, 0)
}

// observeTPOTWithActive updates the pool-wide TPOT EMA and, when active > 0,
// the pool-wide active-decode concurrency EMA used by tpotForActive.
func (s *scoreboard) observeTPOTWithActive(firstChunk, lastChunk time.Time, completionTokens, active int) {
	if completionTokens < 2 || !lastChunk.After(firstChunk) {
		return
	}
	sample := float64(lastChunk.Sub(firstChunk)) / float64(completionTokens-1)
	for {
		old := s.tpotNanos.Load()
		next := max(int64(float64(old)+scoreboardTPOTEMA*(sample-float64(old))), 1)
		if s.tpotNanos.CompareAndSwap(old, next) {
			break
		}
	}
	if active <= 0 {
		return
	}
	act := float64(active)
	for {
		oldBits := s.poolActiveBits.Load()
		old := math.Float64frombits(oldBits)
		var next float64
		if old <= 0 {
			next = act
		} else {
			next = old + scoreboardTPOTEMA*(act-old)
		}
		if s.poolActiveBits.CompareAndSwap(oldBits, math.Float64bits(next)) {
			return
		}
	}
}

// holdWithTPOT returns how long a request with out predicted output tokens
// holds its slot after its first chunk at the given TPOT.
func holdWithTPOT(out float64, tpot time.Duration) time.Duration {
	if out <= 1 {
		return 0
	}
	return time.Duration((out - 1) * float64(tpot))
}

// decodeEntry tracks a request past its first chunk that still holds a slot.
type decodeEntry struct {
	firstChunk time.Time
	out        float64
	// maxOut, when > 0, is the client's explicit max_tokens cap.
	maxOut float64
}

// decodeFree returns when d is predicted to release its sequence slot at now.
func (s *scoreboard) decodeFree(d decodeEntry, now time.Time, tpot time.Duration) time.Time {
	holdOut := holdWithTPOT(d.out, tpot)
	free := d.firstChunk.Add(holdOut)
	floor := now.Add(tpot)
	if s.overdueHoldFraction > 0 && (d.maxOut <= 0 || d.maxOut > d.out) {
		rem := time.Duration(s.overdueHoldFraction * float64(holdOut))
		if d.maxOut > d.out {
			if capRem := d.firstChunk.Add(holdWithTPOT(d.maxOut, tpot)).Sub(now); capRem < rem {
				rem = capRem
			}
		}
		if candidate := now.Add(rem); candidate.After(floor) {
			floor = candidate
		}
	}
	if free.Before(floor) {
		free = floor
	}
	return free
}

// timeHeap is a min-heap of slot release timestamps: Pop returns the earliest.
type timeHeap []time.Time

func (h timeHeap) Len() int           { return len(h) }
func (h timeHeap) Less(i, j int) bool { return h[i].Before(h[j]) }
func (h timeHeap) Swap(i, j int)      { h[i], h[j] = h[j], h[i] }
func (h *timeHeap) Push(x any)        { *h = append(*h, x.(time.Time)) }
func (h *timeHeap) Pop() any {
	old := *h
	t := old[len(old)-1]
	*h = old[:len(old)-1]
	return t
}

// projection holds the scoreboard's forecast for a new request on an endpoint.
type projection struct {
	// ttft is predicted first-chunk delay from now; admit is predicted slot
	// admission delay from now; idle is time until any slot frees (0 if free).
	ttft, admit, idle time.Duration
	// busy is slots currently held (decoding plus admitted prefills); decoding
	// is active decoding requests; slots is the effective slot cap C (-1 when
	// unlimited).
	busy, decoding, slots int
}

func (l *ttftLedger) localObservedSlotsLocked() int {
	observed := max(l.postStallMaxRunning, 1)
	for _, r := range l.runningSamples {
		observed = max(observed, r)
	}
	return observed
}

// observeScrapeLocked updates observed-slot state from one reconciled scrape.
// A confirmed slot-cap stall requires waiting > 0, running > 0, admitted == 0
// (no tracked prefill spending step budget), kvUsage < observeSlotsMaxKVUsage
// (not a KV-memory stall), non-decreasing running, and no first chunk since
// waitSince across scrapes spanning at least one engine step.
func (l *ttftLedger) observeScrapeLocked(scrapeTime time.Time, waiting, running, admitted int) {
	if running > l.maxRunningEver {
		l.maxRunningEver = running
	}
	if len(l.runningSamples) > 0 && running > l.postStallMaxRunning {
		l.postStallMaxRunning = running
	}
	if waiting > 0 && running > 0 && admitted == 0 && l.kvUsage < observeSlotsMaxKVUsage {
		if l.waitSince.IsZero() || l.lastFirstToken.After(l.waitSince) ||
			(!l.episodeRecorded && running != l.stallRunning) ||
			(l.episodeRecorded && running < l.stallRunning) {
			l.waitSince = scrapeTime
			l.stallRunning = running
			l.episodeRecorded = false
		}
		if l.episodeRecorded {
			if running > l.stallRunning {
				l.stallRunning = running
				if len(l.runningSamples) > 0 {
					l.runningSamples[len(l.runningSamples)-1] = running
				}
				if running > l.postStallMaxRunning {
					l.postStallMaxRunning = running
				}
			}
		} else if !l.lastFirstToken.After(l.waitSince) &&
			scrapeTime.After(l.waitSince) && scrapeTime.Sub(l.waitSince) >= l.step {
			l.episodeRecorded = true
			l.runningSamples = append(l.runningSamples, running)
			if n := len(l.runningSamples); n > observedSlotsWindow {
				l.runningSamples = append(l.runningSamples[:0], l.runningSamples[n-observedSlotsWindow:]...)
			}
			l.postStallMaxRunning = running
		}
	} else {
		l.waitSince = time.Time{}
		l.stallRunning = 0
		l.episodeRecorded = false
	}
	if l.sb.observe && len(l.runningSamples) >= observedSlotsMin {
		l.sb.observedSlots.Store(int64(l.localObservedSlotsLocked()))
	}
}

// slotsLocked returns the effective slot cap C: min(config, observed), or -1
// when unlimited.
func (l *ttftLedger) slotsLocked() int {
	c := -1
	if l.sb == nil {
		return c
	}
	if l.sb.slots > 0 {
		c = l.sb.slots
	}
	if l.sb.observe {
		observed := 0
		if len(l.runningSamples) >= observedSlotsMin {
			observed = l.localObservedSlotsLocked()
		} else if pool := int(l.sb.observedSlots.Load()); pool > 0 {
			observed = max(pool, l.maxRunningEver)
		}
		if observed > 0 && (c < 0 || observed < c) {
			c = observed
		}
	}
	return c
}

// kvPressureLocked returns a smooth, bounded TTFT penalty whenever the latest
// fresh scrape meets or exceeds kvHighWater. Keeping sequence slots at
// slotsLocked avoids fabricating multi-second admission waits or thrashing
// prefix-cache affinity when all endpoints are KV-saturated.
func (l *ttftLedger) kvPressureLocked(now time.Time, busy int, tpot time.Duration) time.Duration {
	if l.sb == nil || l.sb.kvHighWater <= 0 || busy <= 0 || l.kvRunning <= 0 || !(l.kvUsage >= l.sb.kvHighWater) {
		return 0
	}
	if l.lastScrape.IsZero() || now.Sub(l.lastScrape) > kvHighWaterMaxAge {
		return 0
	}
	excess := min((l.kvUsage-l.sb.kvHighWater)/(1-l.sb.kvHighWater), 1.0)
	if !(excess > 0) {
		return 0
	}
	scale := max(2*tpot, 2*l.step)
	return time.Duration(excess * float64(scale))
}

// project forecasts TTFT for a request with prefill time work dispatched to
// this endpoint at now:
//
//	heap   = slot free times of decoding requests: t_ft + (out - 1) * TPOT
//	stream = now
//	for k in pending + [new], in dispatch order:
//	  slot   = now if a slot is free or k is admitted, else heap.pop()
//	  start  = max(slot, stream)
//	  ft_k   = start + remaining_k     (remaining_k from scheduleLocked)
//	  stream = ft_k
//	  heap.push(ft_k + hold(out_k))
//	ttft = ft_new - now + decodeContention + kvPenalty
//
// With unlimited slots, decodeContentionFactor == 0, and kvHighWater == 0 (or
// every out <= 1 with decodeContentionFactor == 0 and kvHighWater == 0), the
// forecast equals the ledger's backlog + work.
func (l *ttftLedger) project(now time.Time, work time.Duration) projection {
	l.mu.Lock()
	defer l.mu.Unlock()
	spans := l.scheduleLocked(now)
	if l.sb == nil {
		var backlog time.Duration
		for _, s := range spans {
			backlog += s.remaining(now)
		}
		return projection{ttft: backlog + work, slots: -1}
	}
	poolTPOT := l.sb.tpot()
	h := make(timeHeap, 0, len(l.decoding)+len(l.entries)+1)
	for _, d := range l.decoding {
		h = append(h, l.sb.decodeFree(d, now, poolTPOT))
	}
	heap.Init(&h)
	busy := len(h)
	for i, e := range l.entries {
		if e.state == stateAdmitted || (!e.cap.IsZero() && !spans[i].start.After(now)) {
			busy++
		}
	}
	c := l.slotsLocked()
	var idle time.Duration
	if c >= 0 && busy >= c && h.Len() > 0 {
		idle = max(h[0].Sub(now), 0)
	}
	stream := now
	next := func(rem time.Duration, admitted bool) (slot, ft time.Time) {
		slot = now
		if !admitted && c >= 1 {
			for h.Len() >= c {
				slot = heap.Pop(&h).(time.Time)
			}
		}
		start := slot
		if stream.After(start) {
			start = stream
		}
		ft = start.Add(rem)
		if ft.After(stream) {
			stream = ft
		}
		return slot, ft
	}
	for i, e := range l.entries {
		_, ft := next(spans[i].remaining(now), e.state == stateAdmitted)
		heap.Push(&h, ft.Add(holdWithTPOT(e.out, poolTPOT)))
	}
	slot, ft := next(work, false)
	var contention time.Duration
	if l.sb.decodeContentionFactor > 0 && busy > 0 {
		active := busy
		if c >= 1 && c < active {
			active = c
		}
		epTPOT := l.sb.tpotForActive(active)
		steps := l.sb.decodeContentionFactor * float64(active)
		if steps <= 1.0 {
			contention = time.Duration((0.5 + steps) * float64(epTPOT))
		} else {
			contention = time.Duration(1.5*float64(epTPOT) + (steps-1.0)*float64(l.sb.initTPOT))
		}
	}
	kvPenalty := l.kvPressureLocked(now, busy, poolTPOT)
	return projection{ttft: ft.Sub(now) + contention + kvPenalty, admit: slot.Sub(now), idle: idle, busy: busy, decoding: len(l.decoding), slots: c}
}

// decodeInfo returns when a decoding request streamed its first chunk along
// with the endpoint's current active decoding count (at least 1 when found).
func (l *ttftLedger) decodeInfo(requestID string) (time.Time, int, bool) {
	l.mu.Lock()
	defer l.mu.Unlock()
	d, ok := l.decoding[requestID]
	if !ok {
		return time.Time{}, 0, false
	}
	return d.firstChunk, max(len(l.decoding), 1), true
}

// endDecode releases a decoding request's sequence slot.
func (l *ttftLedger) endDecode(requestID string) {
	l.mu.Lock()
	defer l.mu.Unlock()
	delete(l.decoding, requestID)
}

func (l *ttftLedger) decodingLen() int {
	l.mu.Lock()
	defer l.mu.Unlock()
	return len(l.decoding)
}
