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
	"sync"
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

func newSharedDS(cl Client, ttl time.Duration) (*HTTPDataSource[int], *fakeClock) {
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
		ds.shared.now = clock.Now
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
	ds, _ := newSharedDS(cl, 0)
	for _, ep := range rankEndpoints("10.0.0.1:9080", 8) {
		_, err := ds.Poll(context.Background(), ep)
		require.NoError(t, err)
	}
	assert.Equal(t, 8, cl.count(sharedTestURL))
}

func TestSharedScrape_ReusesResultWithinTTL(t *testing.T) {
	cl := newCountingClient()
	ds, clock := newSharedDS(cl, 500*time.Millisecond)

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
	ds, clock := newSharedDS(cl, 500*time.Millisecond)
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
	ds, clock := newSharedDS(cl, 500*time.Millisecond)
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
	ds, clock := newSharedDS(cl, 500*time.Millisecond)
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
			ds.shared.now = clock.Now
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
	cl.err = errors.New("unexpected status code: 503")
	ds, clock := newSharedDS(cl, 500*time.Millisecond)
	eps := rankEndpoints("10.0.0.1:9080", 8)

	for i, ep := range eps {
		_, err := ds.Poll(context.Background(), ep)
		require.ErrorContains(t, err, "503")
		// Each rank names itself, not the rank whose poll fetched the error.
		require.ErrorContains(t, err, ep.GetMetadata().GetID().String())
		if i > 0 {
			assert.NotContains(t, err.Error(), eps[0].GetMetadata().GetID().String())
		}
	}
	assert.Equal(t, 1, cl.count(sharedTestURL), "a failing server is not fetched once per rank")

	cl.mu.Lock()
	cl.err = nil
	cl.mu.Unlock()
	clock.Advance(500 * time.Millisecond)
	for _, ep := range eps {
		_, err := ds.Poll(context.Background(), ep)
		require.NoError(t, err)
	}
	assert.Equal(t, 2, cl.count(sharedTestURL))
}

func TestSharedScrape_CoalescesConcurrentMisses(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		cl := newCountingClient()
		cl.gate = make(chan struct{})
		cl.entered = make(chan struct{}, 8)
		ds, _ := newSharedDS(cl, 500*time.Millisecond)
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
		ds, _ := newSharedDS(cl, 500*time.Millisecond)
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
	ds, _ := newSharedDS(cl, 500*time.Millisecond)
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

func TestSharedScrape_SweepsExpiredEntries(t *testing.T) {
	cl := newCountingClient()
	ds, clock := newSharedDS(cl, 100*time.Millisecond)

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

	_, err := ParseSharedScrapeOption("bogus")
	require.Error(t, err)
	opt, err := ParseSharedScrapeOption("")
	require.NoError(t, err)
	require.NoError(t, newDS(opt))
}
