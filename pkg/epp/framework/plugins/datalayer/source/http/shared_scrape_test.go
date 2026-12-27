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

package http_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	extractormetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/http"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
)

const sharingDefault = `{}`

type fetch struct {
	host string
	at   time.Time
}

// modelServers answers every scrape after latency. By default the payload's
// only value is the time it was made, in nanoseconds since start.
type modelServers struct {
	start time.Time

	mu      sync.Mutex
	latency time.Duration
	body    string
	err     error
	fetches []fetch
	aborted int // fetches cancelled before the server answered
}

func (m *modelServers) Get(ctx context.Context, target *url.URL, _ http.Addressable,
	parser func(io.Reader) (any, error)) (any, error) {
	m.mu.Lock()
	m.fetches = append(m.fetches, fetch{host: target.Host, at: time.Now()})
	latency, body, err := m.latency, m.body, m.err
	m.mu.Unlock()
	select {
	case <-time.After(latency):
	case <-ctx.Done():
		m.mu.Lock()
		m.aborted++
		m.mu.Unlock()
		return nil, ctx.Err()
	}
	if err != nil {
		return nil, err
	}
	if body == "" {
		body = fmt.Sprintf("# TYPE made gauge\nmade %d\n", time.Since(m.start).Nanoseconds())
	}
	return parser(strings.NewReader(body))
}

// answer sets the answer to the next scrapes, which takes no time.
func (m *modelServers) answer(body string, err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.latency, m.body, m.err = 0, body, err
}

// setLatency makes the next scrapes take latency.
func (m *modelServers) setLatency(latency time.Duration) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.latency = latency
}

func (m *modelServers) abortedCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.aborted
}

func (m *modelServers) between(from, to time.Time) []fetch {
	m.mu.Lock()
	defer m.mu.Unlock()
	var out []fetch
	for _, f := range m.fetches {
		if !f.at.Before(from) && f.at.Before(to) {
			out = append(out, f)
		}
	}
	return out
}

// update is one payload that reached an endpoint.
type update struct {
	at         time.Time
	made       time.Time
	scrapeTime time.Time
}

type updateRecorder struct {
	start time.Time

	mu      sync.Mutex
	updates map[string][]update
}

func (r *updateRecorder) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "update-recorder", Name: "update-recorder"}
}

func (r *updateRecorder) Extract(_ context.Context, in fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]) error {
	made := time.Duration(in.Payload["made"].GetMetric()[0].GetGauge().GetValue())
	r.mu.Lock()
	defer r.mu.Unlock()
	name := in.Endpoint.GetMetadata().GetID().Name
	r.updates[name] = append(r.updates[name], update{at: time.Now(), made: r.start.Add(made), scrapeTime: in.ScrapeTime})
	return nil
}

// ages returns how old each endpoint's data was just before each update.
func (r *updateRecorder) ages() map[string][]time.Duration {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := map[string][]time.Duration{}
	for name, updates := range r.updates {
		for i := 1; i < len(updates); i++ {
			out[name] = append(out[name], updates[i].at.Sub(updates[i-1].made))
		}
	}
	return out
}

// requireFreshReads checks that all 8 ranks read each scrape since from when it
// was made. The servers must have no latency.
func (r *updateRecorder) requireFreshReads(t *testing.T, from time.Time) {
	t.Helper()
	r.mu.Lock()
	defer r.mu.Unlock()
	require.Len(t, r.updates, 8)
	for name, updates := range r.updates {
		last := updates[len(updates)-1]
		require.False(t, last.at.Before(from), "%s was not updated", name)
		for _, u := range updates {
			if !u.at.Before(from) {
				require.Equal(t, u.made, u.at, "%s read a scrape after it was made", name)
			}
		}
	}
}

func worst(ages map[string][]time.Duration) time.Duration {
	var w time.Duration
	for _, endpoint := range ages {
		for _, age := range endpoint {
			w = max(w, age)
		}
	}
	return w
}

type metricsSource = http.HTTPDataSource[sourcemetrics.PrometheusMetricMap]

// newMetricsSource names the source after its params, because the runtime refuses
// two sources with one name.
func newMetricsSource(t *testing.T, params string, servers *modelServers) *metricsSource {
	t.Helper()
	p, err := sourcemetrics.MetricsDataSourceFactory("metrics"+params, fwkplugin.StrictDecoder(json.RawMessage(params)), nil)
	require.NoError(t, err)
	src := p.(*metricsSource)
	src.SetClient(servers)
	return src
}

func rankMetadata(host string, rank int) *fwkdl.EndpointMetadata {
	return &fwkdl.EndpointMetadata{
		ID:           fwkdl.ID{Namespace: "ns", Name: fmt.Sprintf("%s-rank-%d", host, rank)},
		Address:      host,
		Port:         "8000",
		MetricsHost:  host + ":8000",
		RankIndex:    rank,
		RankByHeader: true,
	}
}

func startRuntime(t *testing.T, base time.Duration, sources ...datalayer.DataSourceConfig) *datalayer.Runtime {
	t.Helper()
	rt := datalayer.NewRuntime(base)
	require.NoError(t, rt.Configure(&datalayer.Config{Sources: sources}, logr.Discard()))
	return rt
}

// poll starts polling the endpoints of metas, each stagger after the last, and
// returns them with a function that stops them all.
func poll(t *testing.T, rt *datalayer.Runtime, stagger time.Duration, metas ...*fwkdl.EndpointMetadata) ([]fwkdl.Endpoint, func()) {
	t.Helper()
	eps := make([]fwkdl.Endpoint, 0, len(metas))
	for _, meta := range metas {
		ep := rt.NewEndpoint(t.Context(), meta)
		require.NotNil(t, ep)
		eps = append(eps, ep)
		time.Sleep(stagger)
	}
	return eps, func() {
		for _, ep := range eps {
			rt.ReleaseEndpoint(ep)
		}
		time.Sleep(2 * time.Second) // a shared fetch outlives the polls it serves by up to its timeout
	}
}

func ranksOf(host string, n int) []*fwkdl.EndpointMetadata {
	metas := make([]*fwkdl.EndpointMetadata, n)
	for i := range metas {
		metas[i] = rankMetadata(host, i)
	}
	return metas
}

// slowSource is another polling source of the same endpoints. It takes longer
// for each next rank.
type slowSource struct {
	interval     time.Duration
	takes        time.Duration
	takesPerRank time.Duration
	polls        *atomic.Int32
}

func (s slowSource) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "slow-source", Name: "slow-source"}
}
func (s slowSource) Interval() time.Duration { return s.interval }
func (s slowSource) Dispatch(_ context.Context, ep fwkdl.Endpoint) error {
	if s.polls != nil {
		s.polls.Add(1)
	}
	time.Sleep(s.takes + time.Duration(ep.GetMetadata().RankIndex)*s.takesPerRank)
	return nil
}
func (s slowSource) AppendExtractor(fwkplugin.Plugin) error { return nil }

func TestMetricsSource_FetchesPerInterval(t *testing.T) {
	const intervals = 3
	onePortPerRank := ranksOf("10.0.0.1", 8)
	for i, meta := range onePortPerRank {
		meta.Port = strconv.Itoa(8000 + i)
		meta.MetricsHost = "10.0.0.1:" + meta.Port
	}
	tests := []struct {
		name     string
		params   string
		base     time.Duration
		ranks    []*fwkdl.EndpointMetadata
		other    *slowSource
		latency  time.Duration
		interval time.Duration // effective
		want     int
		distinct bool // each rank polls on its own schedule, so every fetch has its own timestamp
		released int  // abort count when the first rank is released during a fetch
	}{
		{name: "missing_interval", params: `{}`, ranks: ranksOf("10.0.0.1", 8), interval: 50 * time.Millisecond, want: 3},
		{name: "missing_interval_slower_base_tick", params: `{}`, base: 200 * time.Millisecond, ranks: ranksOf("10.0.0.1", 8), interval: 200 * time.Millisecond, want: 3},
		{name: "explicit_interval", params: `{"interval":"200ms"}`, ranks: ranksOf("10.0.0.1", 8), interval: 200 * time.Millisecond, want: 3},
		{name: "rounded_interval", params: `{"interval":"120ms"}`, ranks: ranksOf("10.0.0.1", 8), interval: 100 * time.Millisecond, want: 3},
		{name: "explicit_auto", params: `{"sharedScrapeTTL":"auto"}`, ranks: ranksOf("10.0.0.1", 8), interval: 50 * time.Millisecond, want: 3},
		{name: "null_keeps_the_default", params: `{"sharedScrapeTTL":null}`, ranks: ranksOf("10.0.0.1", 8), interval: 50 * time.Millisecond, want: 3},
		{name: "sixteen_ranks", params: `{}`, ranks: ranksOf("10.0.0.1", 16), interval: 50 * time.Millisecond, want: 3},
		{name: "lone_rank", params: `{}`, ranks: ranksOf("10.0.0.1", 1), interval: 50 * time.Millisecond, want: 3},
		{name: "off_with_zero", params: `{"sharedScrapeTTL":"0s"}`, ranks: ranksOf("10.0.0.1", 8), interval: 50 * time.Millisecond, want: 24},
		{name: "off_with_empty", params: `{"sharedScrapeTTL":""}`, ranks: ranksOf("10.0.0.1", 8), interval: 50 * time.Millisecond, want: 24},
		{name: "one_port_per_rank_is_not_shared", params: `{}`, ranks: onePortPerRank, interval: 50 * time.Millisecond, want: 24, distinct: true, released: 1},
		{name: "one_port_per_rank_scraped_on_one_port", params: `{"port":9000}`, ranks: onePortPerRank, interval: 50 * time.Millisecond, want: 3},
		{name: "two_servers", params: `{}`, ranks: append(ranksOf("10.0.0.1", 4), ranksOf("10.0.0.2", 4)...), interval: 50 * time.Millisecond, want: 6},
		{name: "slow_source_before_metrics", params: `{}`, ranks: ranksOf("10.0.0.1", 8), other: &slowSource{takes: 30 * time.Millisecond}, interval: 50 * time.Millisecond, want: 3},
		{name: "base_tick_lowered_by_another_source", params: `{"interval":"200ms"}`, base: 200 * time.Millisecond, ranks: ranksOf("10.0.0.1", 8), other: &slowSource{interval: 50 * time.Millisecond}, interval: 200 * time.Millisecond, want: 3},
		{name: "fetch_longer_than_half_the_interval", params: `{}`, ranks: ranksOf("10.0.0.1", 8), latency: 40 * time.Millisecond, interval: 50 * time.Millisecond, want: 3},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				servers := &modelServers{start: time.Now(), latency: tc.latency}
				sources := []datalayer.DataSourceConfig{{Plugin: newMetricsSource(t, tc.params, servers)}}
				if tc.other != nil {
					sources = append([]datalayer.DataSourceConfig{{Plugin: *tc.other}}, sources...)
				}
				rt := startRuntime(t, tc.base, sources...)
				eps, stop := poll(t, rt, 7*time.Millisecond, tc.ranks...)
				defer stop()

				time.Sleep(2 * tc.interval)
				from := time.Now()
				time.Sleep(intervals * tc.interval)
				fetches := servers.between(from, time.Now())
				assert.Len(t, fetches, tc.want)
				if tc.distinct {
					at := make(map[time.Time]struct{}, len(fetches))
					for _, f := range fetches {
						at[f.at] = struct{}{}
					}
					assert.Len(t, at, len(fetches), "one-port ranks poll on their own schedules")
				}
				if tc.released > 0 {
					servers.setLatency(20 * time.Millisecond)
					host := tc.ranks[0].MetricsHost
					var last time.Time
					for _, f := range servers.between(servers.start, time.Now()) {
						if f.host == host && f.at.After(last) {
							last = f.at
						}
					}
					require.False(t, last.IsZero())
					time.Sleep(time.Until(last.Add(tc.interval + 10*time.Millisecond)))
					rt.ReleaseEndpoint(eps[0])
					synctest.Wait()
					assert.Equal(t, tc.released, servers.abortedCount())
				}
			})
		})
	}
}

// A pod costs no more scrapes when it joins than it does without sharing, and
// has data as early, also when its ranks are found one after the other.
func TestMetricsSource_FirstInterval(t *testing.T) {
	const base = 50 * time.Millisecond
	tests := []struct {
		name     string
		interval time.Duration
		ranks    int
		stagger  time.Duration
		want     int // most scrapes in the interval after the first one
	}{
		{name: "lone_rank_every_tick", interval: base, ranks: 1, want: 1},
		{name: "lone_rank", interval: 500 * time.Millisecond, ranks: 1, want: 1},
		{name: "eight_ranks_every_tick", interval: base, ranks: 8, want: 1},
		{name: "eight_ranks", interval: 500 * time.Millisecond, ranks: 8, want: 1},
		// Without sharing, each rank that starts in the interval scrapes once.
		{name: "two_ranks_7ms_apart", interval: 500 * time.Millisecond, ranks: 2, stagger: 7 * time.Millisecond, want: 2},
		{name: "two_ranks_one_tick_apart", interval: 500 * time.Millisecond, ranks: 2, stagger: base, want: 2},
		{name: "two_ranks_two_ticks_apart", interval: 500 * time.Millisecond, ranks: 2, stagger: 2 * base, want: 2},
		{name: "eight_ranks_one_tick_apart", interval: 500 * time.Millisecond, ranks: 8, stagger: base, want: 8},
		{name: "eight_ranks_two_ticks_apart", interval: 500 * time.Millisecond, ranks: 8, stagger: 2 * base, want: 5},
		{name: "sixteen_ranks_one_tick_apart", interval: 500 * time.Millisecond, ranks: 16, stagger: base, want: 10},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				for i := range 20 { // hosts start their intervals at different times
					servers := &modelServers{start: time.Now()}
					rec := &updateRecorder{start: servers.start, updates: map[string][]update{}}
					rt := startRuntime(t, 0, datalayer.DataSourceConfig{
						Plugin:     newMetricsSource(t, fmt.Sprintf(`{"interval":%q}`, tc.interval), servers),
						Extractors: []fwkplugin.Plugin{rec},
					})
					metas := ranksOf(fmt.Sprintf("10.0.0.%d", i), tc.ranks)
					_, stop := poll(t, rt, tc.stagger, metas...)
					time.Sleep(4 * tc.interval)
					stop()
					fetches := servers.between(servers.start, time.Now())
					first := fetches[0].at
					assert.LessOrEqual(t, len(servers.between(first, first.Add(tc.interval))), tc.want)
					for rank, meta := range metas {
						name := meta.GetID().Name
						updates := rec.updates[name]
						require.NotEmpty(t, updates, name)
						created := servers.start.Add(time.Duration(rank) * tc.stagger)
						assert.LessOrEqual(t, updates[0].at.Sub(created), base, "%s has its first data later than one tick", name)
						for j, u := range updates[1:] {
							assert.LessOrEqual(t, u.at.Sub(updates[j].made), tc.interval, "%s reads data older than the interval", name)
						}
					}
				}
			})
		})
	}
}

// lateSource makes polls late: a poll starts up to delay after its tick, and a
// long poll makes the collector miss the next ticks. Each endpoint draws the
// same delays whether scrapes are shared or not.
type lateSource struct {
	*metricsSource
	delays func(r *rand.Rand) (before, after time.Duration)

	mu   sync.Mutex
	rand map[string]*rand.Rand
}

func (s *lateSource) Dispatch(ctx context.Context, ep fwkdl.Endpoint) error {
	name := ep.GetMetadata().GetID().Name
	s.mu.Lock()
	r := s.rand[name]
	if r == nil {
		r = rand.New(rand.NewPCG(1, uint64(ep.GetMetadata().RankIndex)))
		s.rand[name] = r
	}
	before, after := s.delays(r)
	s.mu.Unlock()
	time.Sleep(before)
	err := s.metricsSource.Dispatch(ctx, ep)
	time.Sleep(after)
	return err
}

func TestMetricsSource_DataAgeWithLatePolls(t *testing.T) {
	const (
		stalenessThreshold = 200 * time.Millisecond // default of the utilization detector
		baseTick           = 50 * time.Millisecond
		latency            = 3 * time.Millisecond
		polls              = 200
	)
	upTo := func(r *rand.Rand, d time.Duration) time.Duration { return time.Duration(r.Int64N(int64(d))) }
	lateness := []struct {
		name   string
		max    time.Duration // how much older than the interval data may get
		delays func(r *rand.Rand) (before, after time.Duration)
	}{
		{name: "on_time", delays: func(*rand.Rand) (time.Duration, time.Duration) { return 0, 0 }},
		{name: "timer_noise", max: 5 * time.Millisecond, delays: func(r *rand.Rand) (time.Duration, time.Duration) {
			return upTo(r, 5*time.Millisecond), 0
		}},
		{name: "late_past_the_next_tick", max: 120 * time.Millisecond, delays: func(r *rand.Rand) (time.Duration, time.Duration) {
			if r.IntN(10) > 0 {
				return upTo(r, 5*time.Millisecond), 0
			}
			return upTo(r, 120*time.Millisecond), 0
		}},
		{name: "collector_misses_ticks", max: 455 * time.Millisecond, delays: func(r *rand.Rand) (time.Duration, time.Duration) {
			if r.IntN(10) > 0 {
				return upTo(r, 5*time.Millisecond), 0
			}
			return 0, upTo(r, 450*time.Millisecond)
		}},
	}
	run := func(t *testing.T, params string, ranks int, delays func(*rand.Rand) (time.Duration, time.Duration), interval time.Duration) *updateRecorder {
		var rec *updateRecorder
		synctest.Test(t, func(t *testing.T) {
			servers := &modelServers{start: time.Now(), latency: latency}
			rec = &updateRecorder{start: servers.start, updates: map[string][]update{}}
			src := &lateSource{metricsSource: newMetricsSource(t, params, servers), delays: delays, rand: map[string]*rand.Rand{}}
			rt := startRuntime(t, 0, datalayer.DataSourceConfig{Plugin: src, Extractors: []fwkplugin.Plugin{rec}})
			_, stop := poll(t, rt, 7*time.Millisecond, ranksOf("10.0.0.1", ranks)...)
			time.Sleep(polls * interval)
			stop()
		})
		return rec
	}
	for _, interval := range []time.Duration{50 * time.Millisecond, 100 * time.Millisecond, 150 * time.Millisecond, 200 * time.Millisecond} {
		for _, late := range lateness {
			for _, ranks := range []int{1, 8} {
				t.Run(fmt.Sprintf("%s_%s_%d_ranks", interval, late.name, ranks), func(t *testing.T) {
					shared := run(t, fmt.Sprintf(`{"interval":%q}`, interval), ranks, late.delays, interval)
					alone := run(t, fmt.Sprintf(`{"interval":%q,"sharedScrapeTTL":"0s"}`, interval), ranks, late.delays, interval)
					sharedAges, aloneAges := shared.ages(), alone.ages()
					require.Len(t, sharedAges, ranks)
					t.Logf("worst age: shared %s, not shared %s", worst(sharedAges), worst(aloneAges))

					if ranks == 1 {
						assert.LessOrEqual(t, worst(sharedAges), worst(aloneAges), "a lone rank reads older data than without sharing")
						for name, ages := range sharedAges {
							n := min(len(ages), len(aloneAges[name]))
							if interval == 50*time.Millisecond {
								assert.Equal(t, aloneAges[name][:n], ages[:n], "a lone rank is polled as without sharing")
							}
						}
					}
					if late.max == 0 {
						assert.Equal(t, interval, worst(sharedAges))
						assert.LessOrEqual(t, worst(sharedAges), stalenessThreshold)
					}
					assert.LessOrEqual(t, worst(sharedAges), interval+late.max+baseTick+latency)
					// After an overrun, polls return to the base ticks of the host, not
					// to the rank's own. That moves them by up to one base tick, shared
					// or not, and the fetch can be that much older.
					assert.LessOrEqual(t, worst(sharedAges), worst(aloneAges)+baseTick+latency)
					first := rankMetadata("10.0.0.1", 0).ID.Name
					for name, updates := range shared.updates {
						for i, u := range updates {
							switch {
							case ranks == 1:
								require.Zero(t, u.scrapeTime, "a lone rank fetches for itself")
							case name == first && i == 0 && u.scrapeTime.IsZero():
								// Polled before the second rank was added.
							default:
								require.Equal(t, u.made, u.scrapeTime, "the sample time is the time of the fetch")
							}
							require.False(t, u.made.Before(updates[max(i-1, 0)].made), "a rank read an older result than it had")
						}
					}
				})
			}
		}
	}
}

// Ranks that move to a server read each scrape together with the ranks already
// there.
func TestMetricsSource_SharesAfterAddressChange(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const interval = 50 * time.Millisecond
		servers := &modelServers{start: time.Now()}
		rec := &updateRecorder{start: servers.start, updates: map[string][]update{}}
		rt := startRuntime(t, 0, datalayer.DataSourceConfig{
			Plugin:     newMetricsSource(t, sharingDefault, servers),
			Extractors: []fwkplugin.Plugin{rec},
		})
		eps, stop := poll(t, rt, 7*time.Millisecond, append(ranksOf("10.0.0.1", 4), ranksOf("10.0.0.2", 4)...)...)
		defer stop()
		for i, ep := range eps[:4] {
			meta := rankMetadata("10.0.0.2", i)
			meta.ID = ep.GetMetadata().ID
			ep.UpdateMetadata(meta)
		}
		time.Sleep(2 * interval)
		from := time.Now()
		time.Sleep(3 * interval)
		synctest.Wait()
		fetches := servers.between(from, time.Now())
		assert.Len(t, fetches, 3)
		assert.Equal(t, "10.0.0.2:8000", fetches[0].host)
		rec.requireFreshReads(t, from)
	})
}

// Two sources of one endpoint can scrape different hosts, whose intervals start
// at different times.
func TestMetricsSource_TwoSourcesOnDifferentHosts(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const interval, stagger = 50 * time.Millisecond, 7 * time.Millisecond
		servers := &modelServers{start: time.Now()}
		recs := make([]*updateRecorder, 0, 2)
		sources := make([]datalayer.DataSourceConfig, 0, 3)
		for _, params := range []string{sharingDefault, `{"port":9000}`} {
			rec := &updateRecorder{start: servers.start, updates: map[string][]update{}}
			recs = append(recs, rec)
			sources = append(sources, datalayer.DataSourceConfig{
				Plugin:     newMetricsSource(t, params, servers),
				Extractors: []fwkplugin.Plugin{rec},
			})
		}
		var others atomic.Int32
		sources = append(sources, datalayer.DataSourceConfig{Plugin: slowSource{polls: &others}})
		rt := startRuntime(t, 0, sources...)
		metas := ranksOf("10.0.0.1", 8)
		for _, meta := range metas {
			meta.MetricsHost = "10.0.0.2:8000"
		}
		_, stop := poll(t, rt, stagger, metas...)
		defer stop()
		time.Sleep(2 * interval)
		from := time.Now()
		others.Store(0)
		time.Sleep(3 * interval)
		synctest.Wait()
		perHost := map[string]int{}
		for _, f := range servers.between(from, time.Now()) {
			perHost[f.host]++
		}
		assert.Equal(t, map[string]int{"10.0.0.2:8000": 3, "10.0.0.1:9000": 3}, perHost)
		for _, rec := range recs {
			for i, meta := range metas {
				name, created := meta.GetID().Name, servers.start.Add(time.Duration(i)*stagger)
				require.NotEmpty(t, rec.updates[name], name)
				first := rec.updates[name][0]
				assert.LessOrEqual(t, first.at.Sub(created), interval, "%s has its first data later than one tick", name)
				assert.False(t, first.made.Before(created), "%s has data from before it was created", name)
			}
			rec.requireFreshReads(t, from)
			require.Len(t, rec.updates, len(metas))
		}
		assert.EqualValues(t, 3*8, others.Load(), "another source keeps its interval")
	})
}

func TestMetricsSource_SlowOtherSourceDoesNotAgeSharedData(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		servers := &modelServers{start: time.Now()}
		rec := &updateRecorder{start: servers.start, updates: map[string][]update{}}
		rt := startRuntime(t, 0,
			datalayer.DataSourceConfig{Plugin: slowSource{takesPerRank: 5 * time.Millisecond}},
			datalayer.DataSourceConfig{Plugin: newMetricsSource(t, sharingDefault, servers), Extractors: []fwkplugin.Plugin{rec}})
		_, stop := poll(t, rt, 0, ranksOf("10.0.0.1", 8)...)
		defer stop()
		time.Sleep(time.Second)
		synctest.Wait()
		rec.requireFreshReads(t, servers.start)
	})
}

func TestMetricsSource_OffKeepsEachRankOnItsOwnSchedule(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		servers := &modelServers{start: time.Now()}
		rt := startRuntime(t, 0, datalayer.DataSourceConfig{Plugin: newMetricsSource(t, `{"sharedScrapeTTL":"0s"}`, servers)})
		_, stop := poll(t, rt, 5*time.Millisecond, ranksOf("10.0.0.1", 8)...)
		defer stop()
		from := time.Now()
		time.Sleep(50 * time.Millisecond)
		times := map[time.Time]bool{}
		for _, f := range servers.between(from, time.Now()) {
			times[f.at] = true
		}
		assert.Len(t, times, 8)
	})
}

// Endpoints created together would otherwise all poll at the same instant.
// A lone rank keeps its schedule, also after a slow server made it miss ticks.
func TestMetricsSource_LoneRankPollsAsWithoutSharing(t *testing.T) {
	const interval = 500 * time.Millisecond
	fetchedAt := func(ttl string) (at []time.Duration) {
		synctest.Test(t, func(t *testing.T) {
			servers := &modelServers{start: time.Now(), latency: 130 * time.Millisecond}
			params := fmt.Sprintf(`{"interval":%q,"sharedScrapeTTL":%q}`, interval, ttl)
			rt := startRuntime(t, 0, datalayer.DataSourceConfig{Plugin: newMetricsSource(t, params, servers)})
			_, stop := poll(t, rt, 0, ranksOf("10.0.0.1", 1)...)
			defer stop()
			time.Sleep(interval)
			servers.answer("", nil)
			time.Sleep(4*interval + 1)
			for _, f := range servers.between(servers.start, time.Now()) {
				at = append(at, f.at.Sub(servers.start))
			}
		})
		return at
	}
	assert.Equal(t, fetchedAt("0s"), fetchedAt("auto"))
}

// The schedule of ranks that are gone must not hold for the next ones.
func TestMetricsSource_RanksReturnToHost(t *testing.T) {
	const base, interval = 50 * time.Millisecond, 500 * time.Millisecond
	synctest.Test(t, func(t *testing.T) {
		servers := &modelServers{start: time.Now()}
		rt := startRuntime(t, 0, datalayer.DataSourceConfig{Plugin: newMetricsSource(t, `{"interval":"500ms"}`, servers)})
		_, stop := poll(t, rt, 0, ranksOf("10.0.0.1", 2)...)
		time.Sleep(interval)
		stop()
		time.Sleep(130 * time.Millisecond)

		created := time.Now()
		_, stop = poll(t, rt, 0, ranksOf("10.0.0.1", 2)...)
		defer stop()
		time.Sleep(base + interval)
		fetches := servers.between(created, time.Now())
		require.Len(t, fetches, 1, "scrapes in the first interval")
		assert.Equal(t, base, fetches[0].at.Sub(created))
	})
}

// Sharing must not make hosts scrape in step more than they do without it.
func TestMetricsSource_PeakScrapeRate(t *testing.T) {
	const (
		hosts  = 40
		window = 50 * time.Millisecond
	)
	tests := []struct {
		name     string
		interval time.Duration
		ranks    int
		evenly   bool // hosts are found evenly over one interval, not together
		settled  int  // most scrapes in a window once hosts are spread; 0: as without sharing
	}{
		{name: "1s_lone_ranks_together", interval: time.Second, ranks: 1},
		{name: "1s_lone_ranks_evenly", interval: time.Second, ranks: 1, evenly: true},
		{name: "1s_eight_ranks_together", interval: time.Second, ranks: 8, settled: 4},
		{name: "1s_eight_ranks_evenly", interval: time.Second, ranks: 8, evenly: true, settled: 4},
		{name: "5s_lone_ranks_together", interval: 5 * time.Second, ranks: 1},
		{name: "5s_lone_ranks_evenly", interval: 5 * time.Second, ranks: 1, evenly: true},
		{name: "5s_eight_ranks_together", interval: 5 * time.Second, ranks: 8, settled: 2},
		{name: "5s_eight_ranks_evenly", interval: 5 * time.Second, ranks: 8, evenly: true, settled: 2},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			// peaks returns the most scrapes in any window, from the start and
			// from two intervals after the last host.
			peaks := func(ttl string) (all, settled int) {
				synctest.Test(t, func(t *testing.T) {
					servers := &modelServers{start: time.Now()}
					params := fmt.Sprintf(`{"interval":%q,"sharedScrapeTTL":%q}`, tc.interval, ttl)
					rt := startRuntime(t, 0, datalayer.DataSourceConfig{Plugin: newMetricsSource(t, params, servers)})
					for i := range hosts {
						_, stop := poll(t, rt, 0, ranksOf(fmt.Sprintf("10.0.0.%d", i), tc.ranks)...)
						defer stop()
						if tc.evenly {
							time.Sleep(tc.interval / hosts)
						}
					}
					time.Sleep(time.Until(servers.start.Add(5 * tc.interval)))
					synctest.Wait()
					peak := func(from time.Time) (most int) {
						fetches := servers.between(from, time.Now())
						for i, first := 0, 0; i < len(fetches); i++ {
							for fetches[i].at.Sub(fetches[first].at) >= window {
								first++
							}
							most = max(most, i-first+1)
						}
						return most
					}
					all, settled = peak(servers.start), peak(servers.start.Add(3*tc.interval))
				})
				return all, settled
			}
			offAll, offSettled := peaks("0s")
			all, settled := peaks("auto")
			t.Logf("most scrapes per %v: %d, settled %d; without sharing %d, settled %d", window, all, settled, offAll, offSettled)
			assert.LessOrEqual(t, all, offAll)
			assert.LessOrEqual(t, settled, offSettled)
			if tc.settled > 0 {
				assert.LessOrEqual(t, settled, tc.settled)
			}
		})
	}
}

func TestMetricsSource_RanksReadTheirOwnSeriesFromOneFetch(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const ranks = 8
		body := func(first int) string {
			var b strings.Builder
			b.WriteString("# TYPE sglang:num_queue_reqs gauge\n")
			for i := range ranks {
				fmt.Fprintf(&b, "sglang:num_queue_reqs{dp_rank=\"%d\"} %d\n", i, first+i)
			}
			return b.String()
		}
		servers := &modelServers{start: time.Now(), body: body(10)}
		ext, err := extractormetrics.CoreMetricsExtractorFactory("core", json.NewDecoder(strings.NewReader(`{"defaultEngine":"sglang","filterByRank":true}`)), nil)
		require.NoError(t, err)
		rt := startRuntime(t, 0, datalayer.DataSourceConfig{
			Plugin:     newMetricsSource(t, `{"filterByQueryParam":false}`, servers),
			Extractors: []fwkplugin.Plugin{ext},
		})
		metas := ranksOf("10.0.0.1", ranks)
		for _, meta := range metas {
			meta.RankByHeader = false
		}
		eps, stop := poll(t, rt, 0, metas...)
		defer stop()
		time.Sleep(50 * time.Millisecond)
		synctest.Wait()
		servers.answer(body(20), nil)
		from := time.Now().Add(1)
		time.Sleep(50 * time.Millisecond)
		synctest.Wait()

		assert.Len(t, servers.between(from, time.Now().Add(1)), 1)
		for i, ep := range eps {
			assert.Equal(t, 20+i, ep.GetMetrics().WaitingQueueSize)
		}
	})
}

// A rank that is released during a fetch stops waiting at once. The fetch stops
// with it only when no other rank can be waiting for the result.
func TestMetricsSource_RankReleasedDuringFetch(t *testing.T) {
	const (
		interval = 50 * time.Millisecond
		latency  = 30 * time.Millisecond
	)
	tests := []struct {
		name        string
		ranks       int
		addAfter    time.Duration // when one more rank is added, from the start of a fetch; 0: never
		releasePoll int           // the poll during which rank 0 is released, from that fetch
		wantAborted int
	}{
		{name: "lone_rank", ranks: 1, wantAborted: 1},
		{name: "all_ranks_wait_for_one_fetch", ranks: 8},
		{name: "rank_added_during_the_fetch", ranks: 1, addAfter: 10 * time.Millisecond, wantAborted: 1},
		{name: "rank_added_one_fetch_earlier", ranks: 1, addAfter: 10 * time.Millisecond, releasePoll: 1},
		{name: "rank_added_two_fetches_earlier", ranks: 1, addAfter: 10 * time.Millisecond, releasePoll: 2},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				servers := &modelServers{start: time.Now(), latency: latency}
				rec := &updateRecorder{start: servers.start, updates: map[string][]update{}}
				rt := startRuntime(t, 0, datalayer.DataSourceConfig{
					Plugin:     newMetricsSource(t, sharingDefault, servers),
					Extractors: []fwkplugin.Plugin{rec},
				})
				metas := ranksOf("10.0.0.1", tc.ranks+1)
				eps, _ := poll(t, rt, 0, metas[:tc.ranks]...)
				time.Sleep(4 * interval)
				synctest.Wait()
				fetches := servers.between(servers.start, time.Now())
				last := fetches[len(fetches)-1].at
				time.Sleep(time.Until(last.Add(interval))) // the start of the next fetch
				if tc.addAfter > 0 {
					time.Sleep(tc.addAfter)
					eps = append(eps, rt.NewEndpoint(t.Context(), metas[tc.ranks]))
				}
				time.Sleep(time.Until(last.Add(time.Duration(tc.releasePoll+1)*interval + 20*time.Millisecond)))
				released := time.Now()
				rt.ReleaseEndpoint(eps[0])
				assert.Zero(t, time.Since(released), "the released rank waited for the fetch")

				time.Sleep(2 * interval)
				synctest.Wait()
				assert.Equal(t, tc.wantAborted, servers.aborted)
				for _, ep := range eps[1:] {
					updates := rec.updates[ep.GetMetadata().GetID().Name]
					require.NotEmpty(t, updates)
					for i, u := range updates[1:] {
						assert.Equal(t, interval, u.at.Sub(updates[i].at), "a rank missed a poll")
					}
					rt.ReleaseEndpoint(ep)
				}
				time.Sleep(2 * time.Second)
			})
		})
	}
}

// A rank that is left alone on its host fetches in its own poll again, so its
// release ends the fetch.
func TestMetricsSource_LastRankOnHostReleasedDuringFetch(t *testing.T) {
	const interval = 50 * time.Millisecond
	tests := []struct {
		name  string
		leave func(rt *datalayer.Runtime, other fwkdl.Endpoint)
		// ranks that are alone on their host afterwards
		lone int
	}{
		{name: "other_rank_released", lone: 1, leave: func(rt *datalayer.Runtime, other fwkdl.Endpoint) {
			rt.ReleaseEndpoint(other)
		}},
		{name: "other_rank_moved", lone: 2, leave: func(_ *datalayer.Runtime, other fwkdl.Endpoint) {
			moved := other.GetMetadata().Clone()
			moved.MetricsHost = "10.0.0.2:8000"
			other.UpdateMetadata(moved)
		}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				servers := &modelServers{start: time.Now(), latency: interval - time.Nanosecond} // a fetch is always running
				rt := startRuntime(t, 0, datalayer.DataSourceConfig{Plugin: newMetricsSource(t, sharingDefault, servers)})
				eps, _ := poll(t, rt, 0, ranksOf("10.0.0.1", 2)...)
				time.Sleep(4 * interval)
				tc.leave(rt, eps[1])
				time.Sleep(4 * interval)
				synctest.Wait()
				servers.aborted = 0
				for _, ep := range eps[:tc.lone] {
					rt.ReleaseEndpoint(ep)
				}
				time.Sleep(2 * time.Second)
				assert.Equal(t, tc.lone, servers.aborted)
			})
		})
	}
}

// Between polls an endpoint costs a router no memory, and a poll of a shared
// scrape no more than one of its own.
func TestMetricsSource_AllocationsPerTick(t *testing.T) {
	const base = 50 * time.Millisecond
	perTick := func(t *testing.T, params string, ranks int) (allocs float64) {
		t.Helper()
		synctest.Test(t, func(t *testing.T) {
			servers := &modelServers{start: time.Now()}
			servers.answer("# TYPE made gauge\nmade 1\n", nil)
			rt := startRuntime(t, base, datalayer.DataSourceConfig{Plugin: newMetricsSource(t, params, servers)})
			_, stop := poll(t, rt, 0, ranksOf("10.0.0.1", ranks)...)
			defer stop()
			time.Sleep(3 * time.Second)
			allocs = testing.AllocsPerRun(500, func() { time.Sleep(base) }) / float64(ranks)
		})
		return allocs
	}
	for _, ranks := range []int{1, 8} {
		t.Run(fmt.Sprintf("%d_ranks", ranks), func(t *testing.T) {
			assert.Zero(t, perTick(t, `{"interval":"1000s"}`, ranks), "between polls")
			// AllocsPerRun can round one allocation up or down.
			assert.LessOrEqual(t, perTick(t, sharingDefault, ranks), perTick(t, `{"sharedScrapeTTL":"0s"}`, ranks)+1, "at a poll")
		})
	}
}

// A slow or failing server is fetched as often for 8 ranks as for one.
func TestMetricsSource_SlowOrFailingServerIsFetchedAsForOneRank(t *testing.T) {
	tests := []struct {
		name    string
		latency time.Duration
		err     error
	}{
		{name: "failing", err: errors.New("503")},
		{name: "failing_slowly", latency: 30 * time.Millisecond, err: errors.New("503")},
		{name: "slower_than_the_interval", latency: 130 * time.Millisecond},
		{name: "slower_than_the_poll_timeout", latency: 5 * time.Second},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			count := func(ranks int) (n int) {
				synctest.Test(t, func(t *testing.T) {
					servers := &modelServers{start: time.Now(), latency: tc.latency, err: tc.err}
					rt := startRuntime(t, 0, datalayer.DataSourceConfig{Plugin: newMetricsSource(t, sharingDefault, servers)})
					_, stop := poll(t, rt, 0, ranksOf("10.0.0.1", ranks)...)
					time.Sleep(10 * time.Second)
					stop()
					n = len(servers.between(servers.start, time.Now()))
				})
				return n
			}
			one := count(1)
			assert.Positive(t, one)
			assert.InDelta(t, one, count(8), 1)
		})
	}
}

func TestMetricsSource_RanksRecoverAfterSharedFailure(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		servers := &modelServers{start: time.Now(), err: errors.New("503")}
		rec := &updateRecorder{start: servers.start, updates: map[string][]update{}}
		rt := startRuntime(t, 0, datalayer.DataSourceConfig{
			Plugin:     newMetricsSource(t, sharingDefault, servers),
			Extractors: []fwkplugin.Plugin{rec},
		})
		_, stop := poll(t, rt, 0, ranksOf("10.0.0.1", 8)...)
		time.Sleep(time.Second + time.Millisecond) // between ticks
		assert.Empty(t, rec.ages())
		servers.answer("", nil)
		time.Sleep(50 * time.Millisecond)
		stop()
		assert.Len(t, rec.updates, 8, "every rank reads the first good scrape")
	})
}

// Ranks of a server that is slower than the interval read data as old as
// without sharing, and share again once the server is fast.
func TestMetricsSource_ServerSlowerThanItsInterval(t *testing.T) {
	const ranks = 8
	tests := []struct {
		interval, latency time.Duration
	}{
		{interval: 50 * time.Millisecond, latency: 75 * time.Millisecond},
		{interval: 200 * time.Millisecond, latency: 300 * time.Millisecond},
		{interval: 300 * time.Millisecond, latency: 900 * time.Millisecond},
	}
	for _, tc := range tests {
		t.Run(fmt.Sprintf("%s_every_%s", tc.latency, tc.interval), func(t *testing.T) {
			run := func(params string) (age time.Duration, fetchesOnceFast int) {
				synctest.Test(t, func(t *testing.T) {
					servers := &modelServers{start: time.Now(), latency: tc.latency}
					rec := &updateRecorder{start: servers.start, updates: map[string][]update{}}
					rt := startRuntime(t, 0, datalayer.DataSourceConfig{
						Plugin:     newMetricsSource(t, fmt.Sprintf(params, tc.interval), servers),
						Extractors: []fwkplugin.Plugin{rec},
					})
					_, stop := poll(t, rt, 7*time.Millisecond, ranksOf("10.0.0.1", ranks)...)
					defer stop()
					time.Sleep(60 * tc.interval)
					synctest.Wait()
					ages := rec.ages()
					require.Len(t, ages, ranks)
					age = worst(ages)

					servers.answer("", nil)
					time.Sleep(10 * tc.interval)
					from := time.Now()
					time.Sleep(3 * tc.interval)
					synctest.Wait()
					rec.requireFreshReads(t, from)
					fetchesOnceFast = len(servers.between(from, time.Now()))
				})
				return age, fetchesOnceFast
			}
			shared, sharedFetches := run(`{"interval":%q}`)
			alone, aloneFetches := run(`{"interval":%q,"sharedScrapeTTL":"0s"}`)
			assert.LessOrEqual(t, shared, alone)
			assert.Equal(t, 3, sharedFetches)
			assert.Equal(t, 3*ranks, aloneFetches)
		})
	}
}

// overrunSource makes the third poll of rank 7 end takes after it started.
type overrunSource struct {
	*metricsSource
	takes time.Duration
	polls atomic.Int32
}

func (s *overrunSource) Dispatch(ctx context.Context, ep fwkdl.Endpoint) error {
	err := s.metricsSource.Dispatch(ctx, ep)
	if ep.GetMetadata().RankIndex == 7 && s.polls.Add(1) == 3 {
		time.Sleep(s.takes)
	}
	return err
}

// A rank whose poll outlasted its slot does not read the result the other ranks
// fetched meanwhile, and shares again after that.
func TestMetricsSource_FreshReadAfterOverrun(t *testing.T) {
	tests := []struct {
		name                 string
		takes, interval, gap time.Duration
		secondHost           bool // another source of the same ranks scrapes another host
	}{
		{name: "just_over_a_tick", takes: 51 * time.Millisecond, interval: 50 * time.Millisecond, gap: 51 * time.Millisecond},
		{name: "one_and_a_half_ticks", takes: 75 * time.Millisecond, interval: 50 * time.Millisecond, gap: 75 * time.Millisecond},
		{name: "just_over_the_interval", takes: 201 * time.Millisecond, interval: 200 * time.Millisecond, gap: 350 * time.Millisecond},
		{name: "one_and_a_half_intervals", takes: 300 * time.Millisecond, interval: 200 * time.Millisecond, gap: 450 * time.Millisecond},
		{name: "ticks_of_a_second_host", takes: 201 * time.Millisecond, interval: 200 * time.Millisecond, gap: 350 * time.Millisecond, secondHost: true},
	}
	for _, tc := range tests {
		interval := tc.interval
		t.Run(tc.name, func(t *testing.T) {
			for range 10 { // each runtime starts the intervals of a host at another time
				synctest.Test(t, func(t *testing.T) {
					servers := &modelServers{start: time.Now()}
					rec := &updateRecorder{start: servers.start, updates: map[string][]update{}}
					src := &overrunSource{
						metricsSource: newMetricsSource(t, fmt.Sprintf(`{"interval":%q}`, interval), servers),
						takes:         tc.takes,
					}
					sources := []datalayer.DataSourceConfig{{Plugin: src, Extractors: []fwkplugin.Plugin{rec}}}
					ranks := ranksOf("10.0.0.1", 8)
					if tc.secondHost {
						other := newMetricsSource(t, `{"port":9000}`, &modelServers{start: servers.start})
						sources = append(sources, datalayer.DataSourceConfig{Plugin: other})
						for _, meta := range ranks {
							meta.MetricsHost = "10.0.0.2:8000"
						}
					}
					rt := startRuntime(t, 0, sources...)
					_, stop := poll(t, rt, 0, ranks...)
					defer stop()
					time.Sleep(10 * interval)
					from := time.Now()
					time.Sleep(3 * interval)
					synctest.Wait()

					reads := rec.updates[ranks[7].GetID().Name]
					require.Greater(t, len(reads), 3)
					// Ticks are 50ms apart, and one is due when the long poll ends.
					assert.Equal(t, tc.gap, reads[3].at.Sub(reads[2].at),
						"the source waits out the interval, as without sharing")
					assert.True(t, reads[3].at.Equal(reads[3].made), "the poll after an overrun reads a new scrape")
					assert.Len(t, servers.between(from, time.Now()), 3, "later polls share again")
				})
			}
		})
	}
}

// Another source that needs about a second for each poll must leave time to
// refresh the metrics.
func TestMetricsSource_RefreshedNextToSlowSource(t *testing.T) {
	const ticks = 400
	tests := []struct {
		name   string
		others []fwkplugin.Plugin
		hosts  int
		want   int // least updates in ticks: about 20 between two rounds of the slow sources
	}{
		{name: "probe", others: []fwkplugin.Plugin{slowSource{interval: time.Second, takes: time.Second}}, hosts: 10, want: ticks / 2},
		{name: "metrics_source_that_times_out", others: []fwkplugin.Plugin{
			newMetricsSource(t, `{"port":9000,"interval":"1s"}`, &modelServers{latency: time.Hour}),
		}, hosts: 10, want: ticks / 2},
		{name: "metrics_source_almost_as_slow_as_its_interval", others: []fwkplugin.Plugin{
			newMetricsSource(t, `{"port":9000,"interval":"1s"}`, &modelServers{latency: 990 * time.Millisecond}),
		}, hosts: 10, want: ticks / 2},
		// Only some interval starts bring the two together, so this needs more hosts.
		{name: "two_slow_metrics_sources", others: []fwkplugin.Plugin{
			newMetricsSource(t, `{"port":9000,"interval":"1s"}`, &modelServers{latency: 990 * time.Millisecond}),
			newMetricsSource(t, `{"port":9001,"interval":"1s"}`, &modelServers{latency: 990 * time.Millisecond}),
		}, hosts: 50, want: ticks / 3},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				servers := &modelServers{start: time.Now()}
				rec := &updateRecorder{start: servers.start, updates: map[string][]update{}}
				sources := []datalayer.DataSourceConfig{{
					Plugin:     newMetricsSource(t, sharingDefault, servers),
					Extractors: []fwkplugin.Plugin{rec},
				}}
				for _, other := range tc.others {
					sources = append(sources, datalayer.DataSourceConfig{Plugin: other})
				}
				rt := startRuntime(t, 0, sources...)
				var metas []*fwkdl.EndpointMetadata
				for i := range tc.hosts { // hosts start their intervals at different times
					metas = append(metas, ranksOf(fmt.Sprintf("10.0.0.%d", i), 4)...)
				}
				_, stop := poll(t, rt, 29*time.Millisecond, metas...)
				defer stop()
				from := time.Now()
				time.Sleep(ticks * 50 * time.Millisecond)
				synctest.Wait()
				rec.mu.Lock()
				defer rec.mu.Unlock()
				require.Len(t, rec.updates, len(metas))
				for name, updates := range rec.updates {
					first := slices.IndexFunc(updates, func(u update) bool { return !u.at.Before(from) })
					require.NotEqual(t, -1, first, name)
					assert.GreaterOrEqual(t, len(updates)-first, tc.want-ticks/20, name)
				}
			})
		})
	}
}

// A source that does not share automatically is polled once per interval from
// its first poll on, so one failure is not counted twice.
func TestMetricsSource_OtherSourceKeepsItsInterval(t *testing.T) {
	tests := []struct {
		name, ttl  string
		secondHost bool // two sharing sources, whose hosts start their intervals at different times
	}{
		{name: "ttl_0s", ttl: "0s"},
		{name: "ttl_500ms", ttl: "500ms"},
		{name: "ttl_close_to_the_interval_and_two_sharing_hosts", ttl: "990ms", secondHost: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				const interval = time.Second
				metrics := &modelServers{start: time.Now()}
				failing := &modelServers{start: time.Now(), err: errors.New("503")}
				other := newMetricsSource(t, fmt.Sprintf(`{"interval":%q,"sharedScrapeTTL":%q}`, interval, tc.ttl), failing)
				sources := []datalayer.DataSourceConfig{
					{Plugin: newMetricsSource(t, sharingDefault, metrics)},
					{Plugin: other},
				}
				if tc.secondHost {
					sources = append(sources, datalayer.DataSourceConfig{Plugin: newMetricsSource(t, `{"port":9000}`, metrics)})
				}
				rt := startRuntime(t, 0, sources...)
				metas := make([]*fwkdl.EndpointMetadata, 0, 40)
				for i := range cap(metas) {
					meta := rankMetadata(fmt.Sprintf("10.0.0.%d", i), 0)
					if tc.secondHost {
						meta.MetricsHost = fmt.Sprintf("10.0.1.%d:8000", i)
					}
					metas = append(metas, meta)
				}
				eps, stop := poll(t, rt, 7*time.Millisecond, metas...)
				defer stop()
				time.Sleep(3 * interval)
				synctest.Wait()

				polls := map[string][]time.Time{}
				for _, f := range failing.between(failing.start, time.Now().Add(1)) {
					polls[f.host] = append(polls[f.host], f.at)
				}
				for _, ep := range eps {
					host := ep.GetMetadata().MetricsHost
					at := polls[host]
					require.GreaterOrEqual(t, len(at), 3)
					for i := 1; i < len(at); i++ {
						assert.Equal(t, interval, at[i].Sub(at[i-1]), "gap %d of %s", i, host)
					}
					status, ok := fwkdl.ReadAttribute[*fwkdl.PollStatus](ep.GetAttributes(), fwkdl.PollStatusDataKey(other.TypedName().Name))
					require.True(t, ok)
					assert.Equal(t, len(at), status.ConsecutiveFailures, host)
				}
			})
		})
	}
}

// A new server can get the address of a removed one within the same interval.
func TestMetricsSource_NewServerOnReusedAddress(t *testing.T) {
	tests := []struct {
		name    string
		params  string
		oldErr  error
		overlap bool // the ranks of the old server are removed after the new endpoint has data
	}{
		{name: "old_data", params: `{"interval":"200ms"}`},
		{name: "old_data_long_interval", params: `{"interval":"1s"}`},
		{name: "old_error", params: `{"interval":"200ms"}`, oldErr: errors.New("503")},
		{name: "old_error_long_interval", params: `{"interval":"1s"}`, oldErr: errors.New("503")},
		{name: "old_data_shared_by_ranks_not_yet_removed", params: `{"interval":"1s"}`, overlap: true},
		{name: "old_error_shared_by_ranks_not_yet_removed", params: `{"interval":"1s"}`, oldErr: errors.New("503"), overlap: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				servers := &modelServers{start: time.Now()}
				rec := &updateRecorder{start: servers.start, updates: map[string][]update{}}
				rt := startRuntime(t, 0, datalayer.DataSourceConfig{
					Plugin:     newMetricsSource(t, tc.params, servers),
					Extractors: []fwkplugin.Plugin{rec},
				})
				for i := range 40 { // hosts start their intervals at different times
					host := fmt.Sprintf("10.0.0.%d", i)
					servers.answer("", tc.oldErr)
					old, removeOld := poll(t, rt, 0, ranksOf(host, 2)...)
					time.Sleep(time.Duration(120+7*i) * time.Millisecond)
					if !tc.overlap {
						for _, ep := range old {
							rt.ReleaseEndpoint(ep)
						}
					}

					servers.answer("", nil)
					created := time.Now()
					meta := rankMetadata(host, 2)
					ep := rt.NewEndpoint(t.Context(), meta)
					time.Sleep(100 * time.Millisecond)
					rt.ReleaseEndpoint(ep)
					if tc.overlap {
						removeOld()
					}
					synctest.Wait()
					reads := rec.updates[meta.GetID().Name]
					if assert.NotEmpty(t, reads, "%s has no data after two ticks", host) {
						assert.False(t, reads[0].made.Before(created), "%s has data of the removed server", host)
					}
				}
				time.Sleep(2 * time.Second)
			})
		})
	}
}

// An endpoint can move to an address that another endpoint just gave up while
// one rank still polls there.
func TestMetricsSource_MovedToReusedAddress(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		servers := &modelServers{start: time.Now()}
		rec := &updateRecorder{start: servers.start, updates: map[string][]update{}}
		rt := startRuntime(t, 0, datalayer.DataSourceConfig{
			Plugin:     newMetricsSource(t, `{"interval":"200ms"}`, servers),
			Extractors: []fwkplugin.Plugin{rec},
		})
		for i := range 40 { // hosts start their intervals at different times
			target := fmt.Sprintf("10.0.0.%d", i)
			old0, old1 := rankMetadata(target, 0), rankMetadata(target, 1)
			meta := rankMetadata(fmt.Sprintf("10.0.1.%d", i), 0)
			eps, stop := poll(t, rt, 7*time.Millisecond, old0, old1, meta)
			time.Sleep(time.Second)
			synctest.Wait()

			// Wait for the target host to fetch. While that scrape is still
			// cached, release one of its ranks and move the staggered endpoint
			// in, so its first poll at the new address falls mid-slot. The
			// other target rank keeps polling there.
			host := old0.MetricsHost
			var last time.Time
			for _, f := range servers.between(servers.start, time.Now()) {
				if f.host == host && f.at.After(last) {
					last = f.at
				}
			}
			require.False(t, last.IsZero())
			time.Sleep(time.Until(last.Add(210 * time.Millisecond)))
			rt.ReleaseEndpoint(eps[0])
			rec.mu.Lock()
			before := len(rec.updates[meta.GetID().Name])
			rec.mu.Unlock()
			moved := meta.Clone()
			moved.MetricsHost = host
			movedAt := time.Now()
			eps[2].UpdateMetadata(moved)
			time.Sleep(500 * time.Millisecond)
			synctest.Wait()
			rec.mu.Lock()
			reads := slices.Clone(rec.updates[meta.GetID().Name])
			rec.mu.Unlock()
			if assert.Greater(t, len(reads), before, "%s has no data after the move", meta.MetricsHost) {
				for _, u := range reads[before:] {
					assert.False(t, u.made.Before(movedAt), "%s has data of the removed server", meta.MetricsHost)
				}
			}
			stop()
		}
	})
}

// movingSource gives an endpoint new metadata while it is being polled.
type movingSource struct {
	*metricsSource
	moves sync.Map // endpoint name to its new metadata
}

func (s *movingSource) Dispatch(ctx context.Context, ep fwkdl.Endpoint) error {
	if meta, ok := s.moves.LoadAndDelete(ep.GetMetadata().GetID().Name); ok {
		ep.UpdateMetadata(meta.(*fwkdl.EndpointMetadata))
	}
	return s.metricsSource.Dispatch(ctx, ep)
}

// The address of an endpoint can also change once its poll has started. The last
// scrape of the new address can be from a server that is gone by then.
func TestMetricsSource_MovedDuringPoll(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		servers := &modelServers{start: time.Now()}
		rec := &updateRecorder{start: servers.start, updates: map[string][]update{}}
		src := &movingSource{metricsSource: newMetricsSource(t, sharingDefault, servers)}
		rt := startRuntime(t, 0, datalayer.DataSourceConfig{Plugin: src, Extractors: []fwkplugin.Plugin{rec}})
		_, stopOld := poll(t, rt, 0, ranksOf("10.0.0.1", 2)...)
		defer stopOld()
		time.Sleep(20 * time.Millisecond) // the endpoint that moves polls 20ms after the old ones
		eps, stop := poll(t, rt, 0, ranksOf("10.0.0.2", 2)...)
		defer stop()
		time.Sleep(time.Second + time.Millisecond) // between ticks

		from := time.Now()
		moved := eps[0].GetMetadata().Clone()
		moved.MetricsHost = "10.0.0.1:8000"
		src.moves.Store(moved.GetID().Name, moved)
		time.Sleep(200 * time.Millisecond)
		synctest.Wait()
		rec.mu.Lock()
		defer rec.mu.Unlock()
		reads := rec.updates[moved.GetID().Name]
		first := slices.IndexFunc(reads, func(u update) bool { return !u.at.Before(from) })
		require.NotEqual(t, -1, first)
		assert.Equal(t, reads[first].at, reads[first].made, "the poll reads a scrape from before the move")
	})
}

// Next to a slow scrape, another source of a lone rank polls as often as without sharing.
func TestMetricsSource_OtherSourceNextToSlowScrape(t *testing.T) {
	for _, latency := range []time.Duration{0, 60 * time.Millisecond, 130 * time.Millisecond} {
		t.Run(latency.String(), func(t *testing.T) {
			polls := func(params string) (n int32) {
				synctest.Test(t, func(t *testing.T) {
					other := slowSource{interval: 100 * time.Millisecond, polls: &atomic.Int32{}}
					metrics := newMetricsSource(t, params, &modelServers{start: time.Now(), latency: latency})
					rt := startRuntime(t, 0, datalayer.DataSourceConfig{Plugin: metrics}, datalayer.DataSourceConfig{Plugin: other})
					_, stop := poll(t, rt, 0, rankMetadata("10.0.0.1", 0))
					time.Sleep(10 * time.Second)
					n = other.polls.Load()
					stop()
				})
				return n
			}
			alone := polls(`{"interval":"200ms","sharedScrapeTTL":"0s"}`)
			assert.InDelta(t, alone, polls(`{"interval":"200ms"}`), 2)
		})
	}
}

// skippingSource is the source of an EPP replica that leaves some polls of
// endpoint to another replica. Its first real poll of endpoint ends takes after
// it started.
type skippingSource struct {
	*metricsSource
	endpoint    string
	from, skips int // polls from+1 to from+skips are skipped
	takes       time.Duration

	mu    sync.Mutex
	polls int
}

func (s *skippingSource) Dispatch(ctx context.Context, ep fwkdl.Endpoint) error {
	if ep.GetMetadata().GetID().Name != s.endpoint {
		return s.metricsSource.Dispatch(ctx, ep)
	}
	s.mu.Lock()
	s.polls++
	n := s.polls
	skip := n > s.from && n <= s.from+s.skips
	s.mu.Unlock()
	if skip {
		return fwkdl.ErrPollSkipped
	}
	err := s.metricsSource.Dispatch(ctx, ep)
	if n == s.from {
		time.Sleep(s.takes)
	}
	return err
}

// After skipped polls, an endpoint reads a scrape made at its own poll, so none
// from before the skips or before an overrun ended.
func TestMetricsSource_ReadAfterSkippedPolls(t *testing.T) {
	const interval = 200 * time.Millisecond
	tests := []struct {
		name        string
		from, skips int
		takes       time.Duration
	}{
		{name: "one_skip", from: 3, skips: 1},
		{name: "many_skips", from: 3, skips: 20},
		{name: "overrun_then_skip", from: 3, skips: 1, takes: 201 * time.Millisecond},
		{name: "long_overrun_then_skip", from: 3, skips: 1, takes: 3 * interval},
		{name: "overrun_then_many_skips", from: 3, skips: 20, takes: 300 * time.Millisecond},
		{name: "first_poll_skipped", from: 0, skips: 1},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			for i := range 10 { // each runtime starts the intervals of a host at another time
				synctest.Test(t, func(t *testing.T) {
					servers := &modelServers{start: time.Now()}
					rec := &updateRecorder{start: servers.start, updates: map[string][]update{}}
					target := rankMetadata("10.0.0.1", 7)
					src := &skippingSource{
						metricsSource: newMetricsSource(t, `{"interval":"200ms"}`, servers),
						endpoint:      target.GetID().Name,
						from:          tc.from, skips: tc.skips, takes: tc.takes,
					}
					rt := startRuntime(t, 0, datalayer.DataSourceConfig{Plugin: src, Extractors: []fwkplugin.Plugin{rec}})
					_, stop := poll(t, rt, 0, ranksOf("10.0.0.1", 7)...)
					defer stop()
					time.Sleep(time.Duration(120+17*i) * time.Millisecond)
					_, stopTarget := poll(t, rt, 0, target)
					defer stopTarget()
					time.Sleep(time.Duration(tc.from+tc.skips+6) * interval)
					synctest.Wait()

					rec.mu.Lock()
					defer rec.mu.Unlock()
					reads := rec.updates[target.GetID().Name]
					require.Greater(t, len(reads), tc.from)
					first := reads[tc.from] // the first read after the skips
					assert.Less(t, first.at.Sub(first.made), interval/2, "read a scrape of an earlier interval")
				})
			}
		})
	}
}
