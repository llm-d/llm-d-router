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
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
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
		dispatchers, ticker := r.alignDispatchers(defaultEndpoint())
		for _, d := range dispatchers {
			d.(*intervalDispatcher).start(time.Now())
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
