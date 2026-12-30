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

package datalayer

import (
	"context"
	"fmt"
	"math"
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

// intervalDispatcher wraps a PollingDispatcher and only forwards Dispatch
// every `period` ticks. On non-firing ticks Dispatch returns nil immediately.
type intervalDispatcher struct {
	fwkdl.PollingDispatcher
	period    int // number of base ticks between dispatches (e.g. 20 = once per second at 50ms base)
	remaining int // countdown: decremented each tick, fires and resets to period when it hits 0
}

// alignedDispatcher is the dispatcher of an endpoint that polls on the ticks of
// the hosts and ports its sources scrape. At most one tick of the grid of clock
// counts for period.
type alignedDispatcher struct {
	intervalDispatcher

	clock *alignedDispatcher // the sharing dispatcher whose grid counts
	next  time.Time          // ticks before next do not count

	// Set only for sharing sources.
	peers    *scrapePeers
	group    *peerGroup       // the group of peer
	host     func() string    // host and port the source scrapes for the endpoint
	peer     scrapePeer       // what peers counts the endpoint as
	grid     tickGrid         // base ticks of the endpoints in group
	ticks    int64            // base ticks in a scrape interval
	slot     fwkdl.ScrapeSlot // the interval of the last poll, numbered by its first base tick
	seen     int64            // base tick of the last tick
	unshared time.Time        // when the next poll is due without sharing
	overran  bool             // the last poll ended after the next one was due
	shared   bool             // another endpoint can read the scrape of this poll
}

// start joins the endpoints polled on the same host and port. The dispatcher that
// is the clock of others starts first.
func (d *alignedDispatcher) start(now time.Time) {
	if d.peers != nil {
		d.join(now)
	}
	tick := d.clock.grid.at(now)
	d.seen, d.next, d.unshared = tick.Index, tick.End, tick.End // not on a tick of another grid
}

func (d *alignedDispatcher) join(now time.Time) {
	d.peer = scrapePeer{source: d.TypedName(), host: d.host()}
	d.group = d.peers.join(d.peer, d.grid, now)
	d.grid = d.group.ticks
}

func (d *alignedDispatcher) leave() {
	if d.peers != nil {
		d.peers.leave(d.peer)
	}
}

// polled records when a poll ended.
func (d *alignedDispatcher) polled(end time.Time) {
	d.overran = d.peers != nil && !end.Before(d.next)
}

// newIntervalDispatcher wraps d so that its Dispatch fires once every period
// base ticks. period <= 1 returns d unwrapped (every-tick is the default).
func newIntervalDispatcher(d fwkdl.PollingDispatcher, period int) fwkdl.PollingDispatcher {
	if period <= 1 {
		return d
	}
	return &intervalDispatcher{
		PollingDispatcher: d,
		period:            period,
		remaining:         1,
	}
}

func (d *intervalDispatcher) Dispatch(ctx context.Context, ep fwkdl.Endpoint) error {
	if !d.due() {
		return nil
	}
	return d.PollingDispatcher.Dispatch(ctx, ep)
}

// due advances the countdown by one base tick and reports whether the wrapped
// dispatcher fires on this tick.
func (d *intervalDispatcher) due() bool {
	d.remaining--
	if d.remaining > 0 {
		return false
	}
	d.remaining = d.period
	return true
}

func (d *alignedDispatcher) Dispatch(ctx context.Context, ep fwkdl.Endpoint) error {
	if !d.due(time.Now()) {
		return nil
	}
	return d.PollingDispatcher.Dispatch(ctx, ep)
}

// due records the base tick that came at now and reports whether the wrapped
// dispatcher fires on it.
func (d *alignedDispatcher) due(now time.Time) bool {
	if d.peers != nil {
		now = time.Now() // the slot is that of the poll, which a slow source can delay
		if d.host() != d.peer.host {
			d.leave()
			d.join(now)
		}
	}
	tick := d.clock.grid.at(now)
	if d.peers != nil {
		// Without sharing, ticks missed during any source's poll delay the
		// next poll. This poll waits as long.
		if missed := tick.Index - d.seen - 1; missed > 0 {
			d.unshared = d.unshared.Add(time.Duration(missed) * d.grid.base)
			d.next = d.unshared
		}
		d.seen = tick.Index
	}
	if now.Before(d.next) {
		return false
	}
	d.next = tick.End
	if d.peers != nil {
		d.unshared = tick.End.Add(time.Duration(d.ticks-1) * d.grid.base)
		first := d.slot.End.IsZero()
		// A lone endpoint fetches in its own poll, which costs less than a
		// shared fetch, and needs no slots.
		d.slot.Index, d.shared = d.group.intervalStart(tick.Index, d.ticks)
		d.slot.End = d.unshared.Add(time.Duration(d.slot.Index-tick.Index) * d.grid.base)
		d.next = d.slot.End
		// A first poll reads only scrapes of its own base tick: earlier ones
		// can be from before the endpoint existed, when another server had
		// the address.
		if first {
			d.slot.Index = tick.Index
		}
	}
	if !d.intervalDispatcher.due() {
		return false
	}
	d.slot.Fresh = d.overran
	d.overran = false
	return true
}

// periodTicks converts a configured scrape interval into a positive number of
// base ticks. interval <= 0 means every base tick (backward-compatible default).
// Non-exact multiples are rounded to the nearest base-tick multiple (minimum 1).
func periodTicks(interval, base time.Duration) (int, error) {
	if base <= 0 {
		return 0, fmt.Errorf("base tick must be positive, got %s", base)
	}
	if interval <= 0 {
		return 1, nil
	}
	ticks := int(math.Round(float64(interval) / float64(base)))
	if ticks < 1 {
		ticks = 1
	}
	return ticks, nil
}
