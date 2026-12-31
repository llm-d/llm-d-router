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
	"sync"
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

// scrapePeers holds the endpoints that each source polls on each host and port.
type scrapePeers struct {
	epoch  time.Time
	mu     sync.Mutex
	groups map[scrapePeer]*peerGroup
	made   int64 // groups made so far
}

type scrapePeer struct {
	source fwkplugin.TypedName
	host   string
}

// peerGroup is the schedule of the endpoints one source polls on one host and
// port. They tick together, so a poll that is on time reads a shared scrape as
// fresh as one of its own. A late poll can read a scrape that is older by as much
// as the poll is late, except that the first poll after one that outlasted its
// slot does not read an earlier scrape.
type peerGroup struct {
	mu        sync.Mutex
	endpoints int
	ticks     tickGrid
	joined    int64 // base tick in which the last endpoint joined
	polled    bool
	start     int64 // a base tick in which a scrape interval starts
	home      int64 // where in an interval the group's intervals start in the end
}

// tickGrid divides time into base ticks of length base.
type tickGrid struct {
	zero time.Time
	base time.Duration
}

// at returns the base tick that contains now, which is not before zero.
func (g tickGrid) at(now time.Time) fwkdl.ScrapeSlot {
	elapsed := now.Sub(g.zero)
	return fwkdl.ScrapeSlot{Index: int64(elapsed / g.base), End: now.Add(g.base - elapsed%g.base)}
}

// gridFrom returns the grid in which a base tick starts now. Ticks are numbered
// from the epoch, so that those of a later grid never have lower numbers.
func (p *scrapePeers) gridFrom(now time.Time, base time.Duration) tickGrid {
	return tickGrid{zero: p.epoch.Add(now.Sub(p.epoch) % base), base: base}
}

// join adds an endpoint to the group of peer and returns the group. The group
// ticks on the grid of the endpoint that came first, which is own if the group
// is new.
func (p *scrapePeers) join(peer scrapePeer, own tickGrid, now time.Time) *peerGroup {
	p.mu.Lock()
	defer p.mu.Unlock()
	g := p.groups[peer]
	if g == nil {
		g = &peerGroup{ticks: own, home: p.made}
		p.groups[peer] = g
		p.made++
	}
	g.mu.Lock()
	g.endpoints++
	g.joined = g.ticks.at(now).Index
	g.mu.Unlock()
	return g
}

func (p *scrapePeers) leave(peer scrapePeer) {
	p.mu.Lock()
	defer p.mu.Unlock()
	g := p.groups[peer]
	g.mu.Lock()
	g.endpoints--
	if g.endpoints == 0 {
		delete(p.groups, peer)
	}
	g.mu.Unlock()
}

// intervalStart returns the base tick in which the scrape interval of a poll in
// tick starts, and whether other endpoints share the interval.
//
// Intervals follow the polls of the endpoint that came first, so the ones that
// join it add only their first poll. Groups made together would then scrape in
// step for good, so an interval after the last join is cut short to end at the
// group's home. A lone endpoint is not moved: it polls as it does without sharing.
func (g *peerGroup) intervalStart(tick, ticks int64) (start int64, shared bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	shared = g.endpoints > 1
	switch {
	case !shared || !g.polled:
		g.polled, g.start = true, tick
	case tick-g.joined > ticks:
		g.start = g.home % ticks
	}
	return tick - (tick-g.start)%ticks, shared
}

// alignDispatchers returns the dispatchers and ticker that poll ep on the ticks
// of the hosts and ports its sources scrape, or nil when no source shares scrapes
// automatically. registered is a snapshot of the runtime's polling dispatchers.
// Sharing sources come first, so that a slow source does not make one endpoint
// read a shared scrape later than the others.
func (r *Runtime) alignDispatchers(ep fwkdl.Endpoint, registered map[string]fwkdl.PollingDispatcher) ([]fwkdl.PollingDispatcher, Ticker) {
	provider := func(d fwkdl.PollingDispatcher) (fwkdl.ScrapeHostProvider, bool) {
		if id, ok := d.(*intervalDispatcher); ok {
			d = id.PollingDispatcher
		}
		sharer, ok := d.(fwkdl.ScrapeHostProvider)
		if !ok {
			return nil, false
		}
		_, ok = sharer.ScrapeHost(ep.GetMetadata())
		return sharer, ok
	}
	shares := false
	for _, d := range registered {
		if _, ok := provider(d); ok {
			shares = true
			break
		}
	}
	if !shares {
		return nil, nil
	}
	grid := r.peers.gridFrom(time.Now(), r.pollingInterval)
	sharing := make([]*alignedDispatcher, 0, len(registered))
	others := make([]*alignedDispatcher, 0, len(registered))
	for _, d := range registered {
		aligned := &alignedDispatcher{intervalDispatcher: intervalDispatcher{PollingDispatcher: d, period: 1, remaining: 1}}
		if id, ok := d.(*intervalDispatcher); ok {
			aligned.PollingDispatcher, aligned.period = id.PollingDispatcher, id.period
		}
		sharer, ok := provider(d)
		if !ok {
			others = append(others, aligned)
			continue
		}
		// Read on each tick, because an endpoint's metadata can change. A change
		// replaces the metadata, so the host is kept as long as the pointer is.
		var meta *fwkdl.EndpointMetadata
		var metaHost string
		aligned.host = func() string {
			if m := ep.GetMetadata(); m != meta {
				meta = m
				metaHost, _ = sharer.ScrapeHost(m)
			}
			return metaHost
		}
		aligned.peers, aligned.grid, aligned.clock = &r.peers, grid, aligned
		aligned.ticks, aligned.period = int64(aligned.period), 1 // peers set the interval
		sharing = append(sharing, aligned)
	}
	dispatchers := make([]fwkdl.PollingDispatcher, 0, len(sharing)+len(others))
	for _, d := range sharing {
		dispatchers = append(dispatchers, d)
	}
	for _, d := range others {
		// Counts base ticks, so that a poll that overruns is not due again at once.
		d.clock = sharing[0]
		dispatchers = append(dispatchers, d)
	}
	return dispatchers, &alignedTicker{next: func(now time.Time) time.Time {
		// Sources that scrape different hosts and ports can have different ticks.
		next := sharing[0].grid.at(now).End
		for _, d := range sharing[1:] {
			if end := d.grid.at(now).End; end.Before(next) {
				next = end
			}
		}
		return next
	}}
}

// alignedTicker ticks at the times next returns. Like time.Ticker, it ticks
// once, at once, for all the ticks that passed while the collector was busy.
//
// Channel arms the next tick, so call it once per tick, from one goroutine.
type alignedTicker struct {
	next  func(after time.Time) time.Time
	last  time.Time
	timer *time.Timer
}

func (t *alignedTicker) Channel() <-chan time.Time {
	now := time.Now()
	if t.timer == nil {
		t.last = t.next(now)
		t.timer = time.NewTimer(t.last.Sub(now))
		return t.timer.C
	}
	t.last = t.next(t.last)
	if t.last.Before(now) {
		t.last = now
	}
	t.timer.Reset(t.last.Sub(now))
	return t.timer.C
}

func (t *alignedTicker) Stop() {
	if t.timer != nil {
		t.timer.Stop()
	}
}
