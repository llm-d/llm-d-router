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

package http

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/url"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

// countingClient counts requests per URL. When gate is set, each request waits
// on it after recording itself in entered.
type countingClient struct {
	mu      sync.Mutex
	calls   map[string]int
	err     error
	gate    chan struct{}
	entered chan struct{}
}

func newCountingClient() *countingClient {
	return &countingClient{calls: map[string]int{}}
}

func (c *countingClient) Get(ctx context.Context, target *url.URL, _ Addressable,
	parser func(io.Reader) (any, error)) (any, error) {
	c.mu.Lock()
	c.calls[target.String()]++
	n := c.calls[target.String()]
	gate, entered, err := c.gate, c.entered, c.err
	c.mu.Unlock()
	if entered != nil {
		entered <- struct{}{}
	}
	if gate != nil {
		select {
		case <-gate:
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
	if err != nil {
		return nil, err
	}
	return n, nil
}

func (c *countingClient) count(u string) int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.calls[u]
}

func (c *countingClient) total() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	n := 0
	for _, v := range c.calls {
		n += v
	}
	return n
}

type fakeClock struct {
	mu  sync.Mutex
	now time.Time
}

func (c *fakeClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.now
}

func (c *fakeClock) Advance(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.now = c.now.Add(d)
}

// useFakeClock makes s read clock. At the end of the test it stops the sweep
// timer and empties the cache, so a sweep that is already running cannot start
// another timer.
func useFakeClock(t *testing.T, s *sharedScrape, clock *fakeClock) {
	s.now = clock.Now
	t.Cleanup(func() {
		s.mu.Lock()
		defer s.mu.Unlock()
		clear(s.entries)
		if s.sweepTimer != nil {
			s.sweepTimer.Stop()
		}
	})
}

func newSharedDS(t *testing.T, cl Client, ttl time.Duration) (*HTTPDataSource[int], *fakeClock) {
	clock := &fakeClock{now: time.Unix(1_000_000, 0)}
	ds := &HTTPDataSource[int]{
		typedName: fwkplugin.TypedName{Type: "shared-test", Name: "shared-test"},
		scheme:    "http",
		path:      "/v1/loads",
		rawQuery:  "format=prometheus",
		client:    cl,
		parser:    func(io.Reader) (int, error) { return 0, nil },
	}
	if ttl > 0 {
		ds.shared = newSharedScrape(ttl)
		useFakeClock(t, ds.shared, clock)
	}
	return ds, clock
}

// rankEndpoints returns n rank endpoints of one model server: distinct IDs,
// one address and port.
func rankEndpoints(host string, n int) []fwkdl.Endpoint {
	eps := make([]fwkdl.Endpoint, n)
	for i := range eps {
		eps[i] = fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID:           types.NamespacedName{Namespace: "ns", Name: fmt.Sprintf("server-rank-%d", i)},
			Name:         "server",
			MetricsHost:  host,
			RankIndex:    i,
			RankByHeader: true,
		}, fwkdl.NewMetrics())
	}
	return eps
}

const sharedTestURL = "http://10.0.0.1:9080/v1/loads?format=prometheus"

func TestSharedScrape_DisabledFetchesEveryEndpoint(t *testing.T) {
	cl := newCountingClient()
	ds, _ := newSharedDS(t, cl, 0)
	for _, ep := range rankEndpoints("10.0.0.1:9080", 8) {
		_, err := ds.Poll(context.Background(), ep)
		require.NoError(t, err)
	}
	assert.Equal(t, 8, cl.count(sharedTestURL))
}

func TestSharedScrape_ReusesResultWithinTTL(t *testing.T) {
	cl := newCountingClient()
	ds, clock := newSharedDS(t, cl, 500*time.Millisecond)

	for _, ep := range rankEndpoints("10.0.0.1:9080", 8) {
		got, err := ds.Poll(context.Background(), ep)
		require.NoError(t, err)
		assert.Equal(t, 1, got, "every rank reads the first fetch")
		clock.Advance(40 * time.Millisecond) // ranks tick at different times
	}
	assert.Equal(t, 1, cl.count(sharedTestURL))

	// A different server is not shared.
	_, err := ds.Poll(context.Background(), rankEndpoints("10.0.0.2:9080", 1)[0])
	require.NoError(t, err)
	assert.Equal(t, 1, cl.count("http://10.0.0.2:9080/v1/loads?format=prometheus"))
	assert.Equal(t, 2, cl.total())
}

func TestSharedScrape_RefetchesAfterTTL(t *testing.T) {
	cl := newCountingClient()
	ds, clock := newSharedDS(t, cl, 500*time.Millisecond)
	ep := rankEndpoints("10.0.0.1:9080", 1)[0]

	got, err := ds.Poll(context.Background(), ep)
	require.NoError(t, err)
	assert.Equal(t, 1, got)

	clock.Advance(500 * time.Millisecond)
	got, err = ds.Poll(context.Background(), ep)
	require.NoError(t, err)
	assert.Equal(t, 2, got)
	assert.Equal(t, 2, cl.count(sharedTestURL))
}

// inputRecorder is an extractor that keeps the last input Dispatch gave it.
type inputRecorder[T any] struct {
	last fwkdl.PollInput[T]
}

func (r *inputRecorder[T]) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "input-recorder", Name: "input-recorder"}
}

func (r *inputRecorder[T]) Extract(_ context.Context, in fwkdl.PollInput[T]) error {
	r.last = in
	return nil
}

// clockedClient advances clock before each request, so every fetch a shared
// scrape stores gets its own time.
type clockedClient struct {
	Client
	clock *fakeClock
	step  time.Duration
}

func (c clockedClient) Get(ctx context.Context, target *url.URL, ep Addressable,
	parser func(io.Reader) (any, error)) (any, error) {
	c.clock.Advance(c.step)
	return c.Client.Get(ctx, target, ep, parser)
}

func TestSharedScrape_KeepsFetchTime(t *testing.T) {
	cl := newCountingClient()
	ds, clock := newSharedDS(t, cl, 500*time.Millisecond)
	rec := &inputRecorder[int]{}
	require.NoError(t, ds.AppendExtractor(rec))
	eps := rankEndpoints("10.0.0.1:9080", 2)
	fetched := clock.Now()

	require.NoError(t, ds.Dispatch(t.Context(), eps[0]))
	got := rec.last.ScrapeTime
	assert.True(t, got.Equal(fetched), "ScrapeTime %v, want %v", got, fetched)

	clock.Advance(40 * time.Millisecond)
	require.NoError(t, ds.Dispatch(t.Context(), eps[1]))
	assert.Equal(t, 1, cl.count(sharedTestURL), "the second rank reads the cached scrape")
	got = rec.last.ScrapeTime
	assert.True(t, got.Equal(fetched), "a cached result keeps its fetch time: ScrapeTime %v, want %v", got, fetched)

	clock.Advance(500 * time.Millisecond)
	require.NoError(t, ds.Dispatch(t.Context(), eps[1]))
	assert.Equal(t, 2, cl.count(sharedTestURL))
	got = rec.last.ScrapeTime
	assert.True(t, got.Equal(clock.Now()), "a refetch after the TTL has its own time: ScrapeTime %v, want %v", got, clock.Now())
}

func TestSharedScrape_KeepsEarliestFetchTimeOfPaths(t *testing.T) {
	cl := newCountingClient()
	ds, clock := newSharedDS(t, cl, 500*time.Millisecond)
	ds.pathsLabel = "metricsPaths"
	ds.merge = func(parts []any, _ []string) any { return parts[0] }
	rec := &inputRecorder[int]{}
	require.NoError(t, ds.AppendExtractor(rec))
	endpoint := func(name, paths string) fwkdl.Endpoint {
		return fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID:          types.NamespacedName{Namespace: "ns", Name: name},
			MetricsHost: "10.0.0.1:9080",
			Labels:      map[string]string{"metricsPaths": paths},
		}, fwkdl.NewMetrics())
	}
	fetchedA := clock.Now()
	require.NoError(t, ds.Dispatch(t.Context(), endpoint("a", "/a")))

	// /a comes from the cache and /b is fetched now, so the merged payload is as old as /a.
	clock.Advance(40 * time.Millisecond)
	require.NoError(t, ds.Dispatch(t.Context(), endpoint("a-and-b", "/a,/b")))
	assert.Equal(t, 1, cl.count("http://10.0.0.1:9080/a"))
	assert.Equal(t, 1, cl.count("http://10.0.0.1:9080/b"))
	got := rec.last.ScrapeTime
	assert.True(t, got.Equal(fetchedA), "ScrapeTime %v, want the /a fetch at %v", got, fetchedA)
}

func TestSharedScrape_FilterFallbackKeepsFetchTime(t *testing.T) {
	const step = 40 * time.Millisecond // each request advances the clock: filtered fetch at step, retry at 2*step
	boom := errors.New("500")
	tests := []struct {
		name       string
		unfiltered map[string]int
		retryErr   error
		wantAt     time.Duration // ScrapeTime as an offset from the clock's start
	}{
		{name: "partial_answer_kept_when_retry_fails", retryErr: boom, wantAt: step},
		{name: "partial_answer_kept_when_retry_is_empty", unfiltered: map[string]int{}, wantAt: step},
		{name: "partial_answer_replaced_when_retry_is_complete", unfiltered: map[string]int{"need": 1, "also": 1}, wantAt: 2 * step},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			clock := &fakeClock{now: time.Unix(1_000_000, 0)}
			start := clock.Now()
			cl := clockedClient{
				Client: scriptedClient{filtered: map[string]int{"need": 1}, unfiltered: tc.unfiltered, unfilteredErr: tc.retryErr},
				clock:  clock,
				step:   step,
			}
			ds := newFilterTestDS(cl,
				WithSharedScrape(500*time.Millisecond),
				WithRawQueryProvider(func(*fwkdl.EndpointMetadata) string { return "name%5B%5D=m" }),
				WithRetryUnfilteredOnEmpty(requiredOf("need", "also")),
			)
			useFakeClock(t, ds.shared, clock)
			rec := &inputRecorder[map[string]int]{}
			require.NoError(t, ds.AppendExtractor(rec))
			ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: "10.0.0.1:30000"}, fwkdl.NewMetrics())

			require.NoError(t, ds.Dispatch(t.Context(), ep))
			want := start.Add(tc.wantAt)
			got := rec.last.ScrapeTime
			assert.True(t, got.Equal(want), "ScrapeTime %v, want %v", got, want)
		})
	}
}

func TestSharedScrape_SharesErrorsAndRecovers(t *testing.T) {
	cl := newCountingClient()
	ds, clock := newSharedDS(t, cl, 500*time.Millisecond)
	eps := rankEndpoints("10.0.0.1:9080", 8)

	_, err := ds.Poll(context.Background(), eps[0])
	require.NoError(t, err)
	cl.err = errors.New("unexpected status code: 503")
	clock.Advance(500 * time.Millisecond)
	for i, ep := range eps {
		_, err := ds.Poll(context.Background(), ep)
		require.ErrorContains(t, err, "503")
		// Each rank names itself, not the rank whose poll fetched the error.
		require.ErrorContains(t, err, ep.GetMetadata().GetID().String())
		if i > 0 {
			assert.NotContains(t, err.Error(), eps[0].GetMetadata().GetID().String())
		}
	}
	assert.Equal(t, 2, cl.count(sharedTestURL), "a failing server is not fetched once per rank")

	cl.mu.Lock()
	cl.err = nil
	cl.mu.Unlock()
	clock.Advance(500 * time.Millisecond)
	for _, ep := range eps {
		_, err := ds.Poll(context.Background(), ep)
		require.NoError(t, err)
	}
	assert.Equal(t, 3, cl.count(sharedTestURL))
}

func TestSharedScrape_CoalescesConcurrentMisses(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		cl := newCountingClient()
		cl.gate = make(chan struct{})
		cl.entered = make(chan struct{}, 8)
		ds, _ := newSharedDS(t, cl, 500*time.Millisecond)
		eps := rankEndpoints("10.0.0.1:9080", 8)

		var wg sync.WaitGroup
		errs := make([]error, len(eps))
		vals := make([]int, len(eps))
		for i, ep := range eps {
			wg.Add(1)
			go func() {
				defer wg.Done()
				vals[i], errs[i] = ds.Poll(t.Context(), ep)
			}()
		}
		<-cl.entered
		// Every other goroutine blocks on the in-flight request before it is released.
		synctest.Wait()
		close(cl.gate)
		wg.Wait()

		for i := range eps {
			require.NoError(t, errs[i])
			assert.Equal(t, 1, vals[i])
		}
		assert.Equal(t, 1, cl.count(sharedTestURL))
	})
}

func TestSharedScrape_CancelledLeaderDoesNotFailWaiters(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		cl := newCountingClient()
		cl.gate = make(chan struct{})
		cl.entered = make(chan struct{}, 1)
		ds, _ := newSharedDS(t, cl, 500*time.Millisecond)
		eps := rankEndpoints("10.0.0.1:9080", 2)

		leaderCtx, cancelLeader := context.WithCancel(t.Context())
		leaderErr := make(chan error, 1)
		go func() {
			_, err := ds.Poll(leaderCtx, eps[0])
			leaderErr <- err
		}()
		<-cl.entered

		waiter := make(chan error, 1)
		var waiterVal int
		go func() {
			var err error
			waiterVal, err = ds.Poll(t.Context(), eps[1])
			waiter <- err
		}()
		// The waiter joins the in-flight request before the leader is cancelled.
		synctest.Wait()
		cancelLeader()
		require.ErrorIs(t, <-leaderErr, context.Canceled)

		close(cl.gate)
		require.NoError(t, <-waiter)
		assert.Equal(t, 1, waiterVal)
		assert.Equal(t, 1, cl.count(sharedTestURL))
	})
}

// A caller whose context is already cancelled gets its context error: it does
// not read a cached result or start a fetch.
func TestSharedScrape_CancelledCallerSkipsCacheAndFetch(t *testing.T) {
	cl := newCountingClient()
	ds, _ := newSharedDS(t, cl, 500*time.Millisecond)
	eps := rankEndpoints("10.0.0.1:9080", 2)

	_, err := ds.Poll(t.Context(), eps[0])
	require.NoError(t, err)

	cancelled, cancel := context.WithCancel(t.Context())
	cancel()
	_, err = ds.Poll(cancelled, eps[1])
	require.ErrorIs(t, err, context.Canceled, "cache hit")
	_, err = ds.Poll(cancelled, rankEndpoints("10.0.0.2:9080", 1)[0])
	require.ErrorIs(t, err, context.Canceled, "cache miss")
	assert.Equal(t, 1, cl.total(), "the cancelled calls do not fetch")
}

// After the sweep period, storing another URL drops the expired entry of a
// server that is no longer polled.
func TestSharedScrape_SweepsExpiredEntries(t *testing.T) {
	cl := newCountingClient()
	ds, clock := newSharedDS(t, cl, 100*time.Millisecond)

	_, err := ds.Poll(context.Background(), rankEndpoints("10.0.0.1:9080", 1)[0])
	require.NoError(t, err)
	assert.Equal(t, 1, ds.shared.len())

	// After the sweep period, storing another URL drops the expired entry of a
	// server that is no longer polled.
	clock.Advance(ds.shared.sweepEvery())
	_, err = ds.Poll(context.Background(), rankEndpoints("10.0.0.2:9080", 1)[0])
	require.NoError(t, err)
	assert.Equal(t, 1, ds.shared.len())
}

// With no further stores, the sweep timer drops expired entries and stops.
func TestSharedScrape_SweepTimerDropsExpiredEntries(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		cl := newCountingClient()
		ds, _ := newSharedDS(t, cl, 100*time.Millisecond)
		ds.shared.now = time.Now

		_, err := ds.Poll(t.Context(), rankEndpoints("10.0.0.1:9080", 1)[0])
		require.NoError(t, err)
		require.Equal(t, 1, ds.shared.len())

		time.Sleep(ds.shared.sweepEvery() + time.Millisecond)
		assert.Zero(t, ds.shared.len(), "expired entries are dropped without another store")
		ds.shared.mu.Lock()
		timer := ds.shared.sweepTimer
		ds.shared.mu.Unlock()
		assert.Nil(t, timer, "the sweep timer stops when entries are gone")
	})
}

// A result stored soon after the sweep that emptied the cache is dropped too.
func TestSharedScrape_DropsEntryStoredRightAfterSweep(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ds, _ := newSharedDS(t, newCountingClient(), 100*time.Millisecond)
		ds.shared.now = time.Now
		ep := rankEndpoints("10.0.0.1:9080", 1)[0]
		for range 2 {
			_, err := ds.Poll(t.Context(), ep)
			require.NoError(t, err)
			time.Sleep(ds.shared.sweepEvery() + time.Millisecond)
		}
		time.Sleep(time.Minute)
		assert.Zero(t, ds.shared.len())
	})
}

// The sweep timer reschedules while entries remain and drops them once expired.
func TestSlotSharedScrape_SweepTimerReschedulesWhileEntriesRemain(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		cl := newCountingClient()
		ds, _ := newSlotDS(t, cl)
		ds.shared.now = time.Now

		slot := fwkdl.ScrapeSlot{Index: 0, End: time.Now().Add(2 * time.Second)}
		_, err := ds.Poll(fwkdl.WithScrapeSlot(t.Context(), slot), rankEndpoints("10.0.0.1:9080", 1)[0])
		require.NoError(t, err)
		require.Equal(t, 1, ds.shared.len())

		time.Sleep(1100 * time.Millisecond)
		assert.Equal(t, 1, ds.shared.len(), "an unexpired entry stays")
		time.Sleep(time.Second + 100*time.Millisecond)
		assert.Zero(t, ds.shared.len(), "the timer rescheduled and dropped the expired entry")
		ds.shared.mu.Lock()
		timer := ds.shared.sweepTimer
		ds.shared.mu.Unlock()
		assert.Nil(t, timer)
	})
}

// A fetch whose caller was released still stores its result, and the sweep timer
// drops it.
func TestSharedScrape_SweepTimerDropsResultOfDetachedFetch(t *testing.T) {
	tests := []struct {
		name string
		ttl  time.Duration
		slot time.Duration // length of the poll's slot, with a zero ttl
	}{
		{name: "ttl", ttl: 100 * time.Millisecond},
		{name: "slot", slot: 100 * time.Millisecond},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				cl := newCountingClient()
				cl.gate = make(chan struct{})
				ds, _ := newSharedDS(t, cl, tc.ttl)
				if tc.ttl == 0 {
					ds, _ = newSlotDS(t, cl)
				}
				ds.shared.now = time.Now

				ctx, cancel := context.WithCancel(t.Context())
				if tc.slot > 0 {
					ctx = fwkdl.WithScrapeSlot(ctx, fwkdl.ScrapeSlot{End: time.Now().Add(tc.slot)})
				}
				done := make(chan error, 1)
				go func() {
					_, err := ds.Poll(ctx, rankEndpoints("10.0.0.1:9080", 1)[0])
					done <- err
				}()
				synctest.Wait()
				cancel()
				require.ErrorIs(t, <-done, context.Canceled)
				close(cl.gate)
				synctest.Wait()
				require.Equal(t, 1, ds.shared.len())

				time.Sleep(ds.shared.sweepEvery() + time.Millisecond)
				assert.Zero(t, ds.shared.len())
			})
		})
	}
}

// A store that finds the sweep due, while the timer callback waits to run,
// leaves one timer.
func TestSlotSharedScrape_OneSweepTimer(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ds, _ := newSlotDS(t, newCountingClient())
		var hold atomic.Bool
		var clockReads atomic.Int32
		release := make(chan struct{})
		ds.shared.now = func() time.Time {
			clockReads.Add(1)
			if hold.CompareAndSwap(true, false) {
				<-release
			}
			return time.Now()
		}
		store := func(key string, length time.Duration) {
			ds.shared.store(key, fwkdl.ScrapeSlot{End: time.Now().Add(length)}, 0, nil)
		}

		store("a", 500*time.Millisecond)
		hold.Store(true)
		time.Sleep(ds.shared.sweepEvery())
		synctest.Wait() // the sweep is held before it takes the lock
		store("b", 0)   // expired at once, so this leaves the cache empty
		store("c", time.Minute)
		close(release)
		synctest.Wait()

		clockReads.Store(0)
		time.Sleep(ds.shared.sweepEvery())
		synctest.Wait()
		assert.Equal(t, int32(1), clockReads.Load(), "one sweep per period")
	})
}

// A cache hit in a slot allocates nothing, and a Fresh poll does not look in the
// cache.
func TestSlotSharedScrape_CacheReads(t *testing.T) {
	ds, clock := newSlotDS(t, newCountingClient())
	var clockReads atomic.Int32
	ds.shared.now = func() time.Time {
		clockReads.Add(1)
		return clock.Now()
	}
	slot := fwkdl.ScrapeSlot{Index: 1, End: clock.Now().Add(time.Hour)}
	fetch := func(context.Context) (any, error) { return 1, nil }
	get := func(ctx context.Context) {
		_, _, err := ds.shared.get(ctx, sharedTestURL, fetch)
		require.NoError(t, err)
	}
	ctx := fwkdl.WithScrapeSlot(t.Context(), slot)
	get(ctx)
	assert.Zero(t, testing.AllocsPerRun(100, func() { get(ctx) }), "allocations of a cache hit")

	slot.Fresh = true
	clockReads.Store(0)
	get(fwkdl.WithScrapeSlot(t.Context(), slot))
	assert.Equal(t, int32(1), clockReads.Load(), "the clock is read to store the result only")
}

// newSlotDS returns a source that shares scrapes per slot.
func newSlotDS(t *testing.T, cl Client) (*HTTPDataSource[int], *fakeClock) {
	ds, clock := newSharedDS(t, cl, 0)
	ds.shared = newSharedScrape(0)
	useFakeClock(t, ds.shared, clock)
	return ds, clock
}

func TestSlotSharedScrape_SharesWithinSlot(t *testing.T) {
	const slotLen = 100 * time.Millisecond
	type poll struct {
		at   int // milliseconds since the epoch
		slot int64
		host string
		want int // number of the fetch to its host that the poll reads; 0 for an error
	}
	const a, b = "10.0.0.1:9080", "10.0.0.2:9080"
	tests := []struct {
		name  string
		polls []poll
		fresh int   // index of a poll that follows an overrun; 0 for none
		down  []int // indexes of the polls during which the servers fail
	}{
		{name: "polls_of_one_slot", polls: []poll{{0, 0, a, 1}, {40, 0, a, 1}, {99, 0, a, 1}}},
		{name: "next_slot_fetches_again", polls: []poll{{90, 0, a, 1}, {100, 1, a, 2}, {110, 1, a, 2}}},
		{name: "early_poll_of_the_next_slot_fetches_again", polls: []poll{{0, 0, a, 1}, {99, 1, a, 2}}},
		{name: "late_poll_reads_the_newer_result", polls: []poll{{0, 0, a, 1}, {100, 1, a, 2}, {110, 0, a, 2}}},
		{name: "late_poll_after_its_slot_fetches_again", polls: []poll{{0, 0, a, 1}, {100, 0, a, 2}}},
		{name: "poll_after_an_overrun_fetches_again_for_the_rest_of_the_slot", polls: []poll{{0, 0, a, 1}, {40, 0, a, 2}, {99, 0, a, 2}}, fresh: 1},
		{
			name:  "failed_poll_after_an_overrun_keeps_the_result_of_the_slot",
			polls: []poll{{0, 0, a, 1}, {40, 0, a, 0}, {60, 0, a, 1}, {100, 1, a, 0}, {110, 1, a, 0}, {200, 2, a, 4}},
			fresh: 1, down: []int{1, 3},
		},
		{
			name:  "failed_poll_after_an_overrun_is_shared_without_a_result_of_the_slot",
			polls: []poll{{0, 0, a, 1}, {100, 1, a, 0}, {110, 1, a, 0}, {200, 2, a, 3}},
			fresh: 1, down: []int{1},
		},
		{name: "slots_before_the_epoch", polls: []poll{{-200, -2, a, 1}, {-150, -2, a, 1}, {-100, -1, a, 2}}},
		{name: "two_servers", polls: []poll{{0, 0, a, 1}, {0, 0, b, 1}, {10, 0, a, 1}, {10, 0, b, 1}}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cl := newCountingClient()
			ds, clock := newSlotDS(t, cl)
			epoch := clock.Now()
			for i, p := range tc.polls {
				cl.err = nil
				if slices.Contains(tc.down, i) {
					cl.err = errors.New("503")
				}
				clock.Advance(epoch.Add(time.Duration(p.at) * time.Millisecond).Sub(clock.Now()))
				slot := fwkdl.ScrapeSlot{Index: p.slot, End: epoch.Add(time.Duration(p.slot+1) * slotLen), Fresh: i > 0 && i == tc.fresh}
				got, err := ds.Poll(fwkdl.WithScrapeSlot(t.Context(), slot), rankEndpoints(p.host, 1)[0])
				assert.Equal(t, p.want == 0, err != nil, "poll %d: %v", i, err)
				assert.Equal(t, p.want, got, "poll %d", i)
			}
		})
	}
}

func TestSlotSharedScrape_PollWithoutSlotIsNotShared(t *testing.T) {
	cl := newCountingClient()
	ds, _ := newSlotDS(t, cl)
	for i, ep := range rankEndpoints("10.0.0.1:9080", 3) {
		got, at, err := ds.poll(t.Context(), ep)
		require.NoError(t, err)
		assert.Equal(t, i+1, got)
		assert.Zero(t, at)
	}
}

// slotGateClient answers its nth request when gates[n-1] is closed.
type slotGateClient struct {
	mu    sync.Mutex
	calls int
	gates []chan struct{}
}

func (c *slotGateClient) Get(ctx context.Context, _ *url.URL, _ Addressable, _ func(io.Reader) (any, error)) (any, error) {
	c.mu.Lock()
	c.calls++
	n := c.calls
	c.mu.Unlock()
	select {
	case <-c.gates[n-1]:
		return n, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

func TestSlotSharedScrape_SlowFetch(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		cl := &slotGateClient{gates: []chan struct{}{make(chan struct{}), make(chan struct{}), make(chan struct{})}}
		close(cl.gates[2])
		ds, clock := newSlotDS(t, cl)
		slots := []fwkdl.ScrapeSlot{
			{Index: 0, End: clock.Now().Add(100 * time.Millisecond)},
			{Index: 1, End: clock.Now().Add(200 * time.Millisecond)},
			{Index: 1, End: clock.Now().Add(200 * time.Millisecond), Fresh: true},
		}
		eps := rankEndpoints("10.0.0.1:9080", 3)
		type result struct {
			val int
			err error
		}
		start := func(ctx context.Context, slot int, ep fwkdl.Endpoint) chan result {
			done := make(chan result, 1)
			go func() {
				v, err := ds.Poll(fwkdl.WithScrapeSlot(ctx, slots[slot]), ep)
				done <- result{v, err}
			}()
			synctest.Wait()
			return done
		}

		cancelled, cancel := context.WithCancel(t.Context())
		leader := start(cancelled, 0, eps[0])
		waiter := start(t.Context(), 0, eps[1])
		cancel()
		assert.ErrorIs(t, (<-leader).err, context.Canceled)
		assert.Equal(t, 1, cl.calls, "ranks of one slot wait for one fetch")

		// The next slot starts while the first fetch is still in flight.
		clock.Advance(100 * time.Millisecond)
		next := start(t.Context(), 1, eps[0])
		assert.Equal(t, 2, cl.calls, "a poll does not wait for an earlier slot's fetch")
		afterOverrun := start(t.Context(), 2, eps[2])
		close(cl.gates[1])
		assert.Equal(t, result{val: 2}, <-next)
		assert.Equal(t, result{val: 2}, <-afterOverrun, "a poll after an overrun joins the fetch of its slot")

		close(cl.gates[0])
		assert.Equal(t, result{val: 1}, <-waiter, "a cancelled poll does not fail the others")
		assert.Equal(t, result{val: 2}, <-start(t.Context(), 1, eps[2]), "a late result does not replace a newer one")
	})
}

func TestNewHTTPDataSource_SharedScrapeValidation(t *testing.T) {
	parser := func(io.Reader) (int, error) { return 0, nil }
	newDS := func(opts ...Option) error {
		_, err := NewHTTPDataSource("http", "/metrics", TLSOptions{}, "t", "t", parser, opts...)
		return err
	}
	require.NoError(t, newDS(WithInterval(time.Second), WithSharedScrape(500*time.Millisecond)))
	require.ErrorContains(t, newDS(WithSharedScrape(500*time.Millisecond)), "requires an explicit interval")
	require.Error(t, newDS(WithInterval(time.Second), WithSharedScrape(time.Second)))
	require.Error(t, newDS(WithInterval(time.Second), WithSharedScrape(2*time.Second)))
	require.Error(t, newDS(WithSharedScrape(-time.Second)))
	require.NoError(t, newDS(WithAutoSharedScrape()), "automatic sharing needs no interval")
	require.NoError(t, newDS(WithSharedScrape(500*time.Millisecond), WithAutoSharedScrape()), "automatic sharing ignores the ttl")
	require.NoError(t, newDS(WithAutoSharedScrape(), WithSharedScrape(500*time.Millisecond)), "automatic sharing ignores the ttl")

	_, err := ParseSharedScrapeOption("bogus")
	require.Error(t, err)
	opt, err := ParseSharedScrapeOption("")
	require.NoError(t, err)
	require.NoError(t, newDS(opt))
}
