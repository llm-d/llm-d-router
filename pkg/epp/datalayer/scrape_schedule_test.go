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
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

func TestTickGrid(t *testing.T) {
	const base = 100 * time.Millisecond
	peers := scrapePeers{epoch: time.Now()}
	created := peers.epoch.Add(3*base + 30*time.Millisecond)
	grid := peers.gridFrom(created, base)
	tests := []struct {
		name      string
		now       time.Time
		wantIndex int64
		wantEnd   time.Time
	}{
		{name: "start", now: created, wantIndex: 3, wantEnd: created.Add(base)},
		{name: "last_instant", now: created.Add(base - 1), wantIndex: 3, wantEnd: created.Add(base)},
		{name: "next_start", now: created.Add(base), wantIndex: 4, wantEnd: created.Add(2 * base)},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := grid.at(tc.now)
			assert.Equal(t, tc.wantIndex, got.Index)
			assert.Equal(t, tc.wantEnd, got.End)
		})
	}
}

func TestAlignedTicker(t *testing.T) {
	const interval = 100 * time.Millisecond
	tests := []struct {
		name string
		busy int   // milliseconds the collector works on its second tick
		want []int // milliseconds since the first tick
	}{
		{name: "on_time", want: []int{0, 100, 200, 300, 400}},
		{name: "busy_within_the_interval", busy: 60, want: []int{0, 100, 200, 300, 400}},
		{name: "one_tick_missed", busy: 130, want: []int{0, 100, 230, 300, 400}},
		{name: "several_ticks_missed", busy: 350, want: []int{0, 100, 450, 500, 600}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				grid := tickGrid{zero: time.Now(), base: interval}
				ticker := &alignedTicker{next: func(now time.Time) time.Time { return grid.at(now).End }}
				ticker.Stop() // before the first tick
				defer ticker.Stop()

				first := grid.at(time.Now()).End
				var got []int
				for i := range tc.want {
					<-ticker.Channel()
					got = append(got, int(time.Since(first).Milliseconds()))
					if i == 1 {
						time.Sleep(time.Duration(tc.busy) * time.Millisecond)
					}
				}
				assert.Equal(t, tc.want, got)
			})
		})
	}
}

type hostSource struct {
	dataSource
	host string
}

func (s *hostSource) ScrapeHost(*fwkdl.EndpointMetadata) (string, bool) { return s.host, true }

// The collector must tick when the endpoints that came first on each host do.
func TestAlignDispatchers_TicksWithEachHost(t *testing.T) {
	const interval = 100 * time.Millisecond
	synctest.Test(t, func(t *testing.T) {
		r := NewRuntime(interval)
		start := time.Now()
		hosts := []string{"10.0.0.1", "10.0.0.2", "10.0.0.3"}
		want := make([]time.Time, 0, len(hosts))
		for i, host := range hosts {
			src := &hostSource{dataSource: dataSource{kind: host}, host: host}
			require.NoError(t, r.dispatchers.Register(src))
			first := time.Duration(i) * 30 * time.Millisecond
			r.peers.join(scrapePeer{source: src.TypedName(), host: host}, r.peers.gridFrom(start.Add(first), interval), time.Now())
			want = append(want, start.Add(interval+first))
		}
		time.Sleep(interval - 1)
		registered := r.dispatchers.Dispatchers()
		dispatchers, ticker := r.alignDispatchers(defaultEndpoint(), registered)
		for _, d := range dispatchers {
			d.(*alignedDispatcher).start(time.Now())
		}

		got := make([]time.Time, 0, len(want))
		next := time.Now()
		for range want {
			next = ticker.(*alignedTicker).next(next)
			got = append(got, next)
		}
		assert.Equal(t, want, got)
	})
}

type recordedPoll struct {
	name    string
	slot    bool
	fresh   bool
	skipped bool
}

type slotSource struct {
	mu    sync.Mutex
	skip  map[string]bool
	takes time.Duration
	calls chan recordedPoll
}

func newSlotSource() *slotSource {
	return &slotSource{skip: map[string]bool{}, calls: make(chan recordedPoll, 512)}
}

func (s *slotSource) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "slot-source", Name: "slot-source"}
}
func (s *slotSource) Interval() time.Duration                { return 100 * time.Millisecond }
func (s *slotSource) AppendExtractor(fwkplugin.Plugin) error { return nil }
func (s *slotSource) ScrapeHost(meta *fwkdl.EndpointMetadata) (string, bool) {
	return meta.GetMetricsHost(), true
}
func (s *slotSource) skipPoll(name string, on bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if on {
		s.skip[name] = true
	} else {
		delete(s.skip, name)
	}
}
func (s *slotSource) setSkipTakes(d time.Duration) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.takes = d
}
func (s *slotSource) Dispatch(ctx context.Context, ep fwkdl.Endpoint) error {
	name := ep.GetMetadata().GetID().Name
	slot, ok := fwkdl.ScrapeSlotFrom(ctx)
	s.mu.Lock()
	skipped, takes := s.skip[name], s.takes
	s.mu.Unlock()
	if skipped && takes > 0 {
		time.Sleep(takes)
	}
	s.calls <- recordedPoll{name: name, slot: ok, fresh: slot.Fresh, skipped: skipped}
	if skipped {
		return fwkdl.ErrPollSkipped
	}
	return nil
}

func slotMeta(host string, rank int) *fwkdl.EndpointMetadata {
	return &fwkdl.EndpointMetadata{
		ID:           fwkdl.ID{Namespace: "default", Name: fmt.Sprintf("%s-rank-%d", host, rank)},
		Address:      host,
		Port:         "8000",
		MetricsHost:  host + ":8000",
		RankIndex:    rank,
		RankByHeader: true,
	}
}

func startSlotRuntime(t *testing.T, src *slotSource, metas ...*fwkdl.EndpointMetadata) ([]fwkdl.Endpoint, func()) {
	t.Helper()
	rt := NewRuntime(50 * time.Millisecond)
	require.NoError(t, rt.Configure(&Config{Sources: []DataSourceConfig{{Plugin: src}}}, logr.Discard()))
	eps := make([]fwkdl.Endpoint, 0, len(metas))
	for _, meta := range metas {
		ep := rt.NewEndpoint(t.Context(), meta)
		require.NotNil(t, ep)
		eps = append(eps, ep)
	}
	return eps, func() {
		for _, ep := range eps {
			rt.ReleaseEndpoint(ep)
		}
	}
}

func waitCall(t *testing.T, src *slotSource, match func(recordedPoll) bool) recordedPoll {
	t.Helper()
	timer := time.NewTimer(5 * time.Second)
	defer timer.Stop()
	for {
		select {
		case c := <-src.calls:
			if match(c) {
				return c
			}
		case <-timer.C:
			t.Fatal("timed out waiting for a poll")
			return recordedPoll{}
		}
	}
}

// A skipped poll on a new address must not count as having polled it, so the
// first real poll there does not receive a ScrapeSlot.
func TestCollectorSkippedPollDoesNotUpdateAddress(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		src := newSlotSource()
		movedMeta := slotMeta("10.0.0.1", 0)
		target := slotMeta("10.0.0.2", 0)
		other := slotMeta("10.0.0.2", 1)
		eps, stop := startSlotRuntime(t, src, movedMeta, target, other)
		defer stop()

		seen := map[string]int{}
		for seen[movedMeta.GetID().Name] < 2 || seen[target.GetID().Name] < 2 || seen[other.GetID().Name] < 2 {
			c := waitCall(t, src, func(recordedPoll) bool { return true })
			seen[c.name]++
		}

		// Move the first endpoint to the target host, and skip the poll on
		// which it arrives.
		src.skipPoll(movedMeta.GetID().Name, true)
		moved := movedMeta.Clone()
		moved.MetricsHost = target.MetricsHost
		moved.Address = target.Address
		eps[0].UpdateMetadata(moved)
		skipped := waitCall(t, src, func(c recordedPoll) bool {
			return c.name == movedMeta.GetID().Name && c.skipped
		})
		assert.False(t, skipped.slot, "first poll on a new address does not share")

		src.skipPoll(movedMeta.GetID().Name, false)
		first := waitCall(t, src, func(c recordedPoll) bool {
			return c.name == movedMeta.GetID().Name && !c.skipped
		})
		assert.False(t, first.slot, "first real poll after a skipped move does not share")
		second := waitCall(t, src, func(c recordedPoll) bool {
			return c.name == movedMeta.GetID().Name
		})
		assert.True(t, second.slot, "polls share again after the first real poll")
	})
}

// A skipped poll does not overrun its slot, so the next real poll is not Fresh.
func TestCollectorSkippedPollDoesNotMarkOverrun(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		src := newSlotSource()
		first := slotMeta("10.0.0.1", 0)
		second := slotMeta("10.0.0.1", 1)
		_, stop := startSlotRuntime(t, src, first, second)
		defer stop()

		seen := map[string]int{}
		for seen[first.GetID().Name] < 2 || seen[second.GetID().Name] < 2 {
			c := waitCall(t, src, func(recordedPoll) bool { return true })
			seen[c.name]++
		}

		src.skipPoll(first.GetID().Name, true)
		src.setSkipTakes(150 * time.Millisecond)
		waitCall(t, src, func(c recordedPoll) bool {
			return c.name == first.GetID().Name && c.skipped
		})
		src.skipPoll(first.GetID().Name, false)
		src.setSkipTakes(0)
		next := waitCall(t, src, func(c recordedPoll) bool {
			return c.name == first.GetID().Name && !c.skipped
		})
		assert.True(t, next.slot, "shared poll after a skipped tick")
		assert.False(t, next.fresh, "a skipped poll does not mark the interval overrun")
	})
}

// Endpoints that join and leave hosts while others on those hosts poll do not
// race.
func TestScrapePeers_JoinLeaveAndPollConcurrently(t *testing.T) {
	p := &scrapePeers{epoch: time.Now(), groups: map[scrapePeer]*peerGroup{}}
	grid := p.gridFrom(time.Now(), 50*time.Millisecond)
	hosts := []scrapePeer{{host: "a"}, {host: "b"}}
	var wg sync.WaitGroup
	for i := range 8 {
		wg.Go(func() {
			peer := hosts[i%2]
			g := p.join(peer, grid, time.Now())
			for tick := range int64(200) {
				g.intervalStart(tick, 4)
				if tick%10 == 0 { // move to the other host
					p.leave(peer)
					peer = hosts[(i+int(tick/10))%2]
					g = p.join(peer, grid, time.Now())
				}
			}
			p.leave(peer)
		})
	}
	wg.Wait()
	assert.Empty(t, p.groups)
}
