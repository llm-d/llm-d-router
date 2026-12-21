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
	"io"
	"net/url"
	"strings"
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

type filterTestClient struct {
	mu                sync.Mutex
	seen              []string
	emptyWhenFiltered map[string]bool // keyed by URL path
	errWhenFiltered   map[string]error
}

func (c *filterTestClient) Get(_ context.Context, target *url.URL, _ Addressable, _ func(io.Reader) (any, error)) (any, error) {
	c.mu.Lock()
	c.seen = append(c.seen, target.String())
	hasFilter := len(target.Query()["name[]"]) > 0
	isEmpty := hasFilter && c.emptyWhenFiltered[target.Path]
	err := c.errWhenFiltered[target.Path]
	c.mu.Unlock()
	if hasFilter && err != nil {
		return nil, err
	}
	if isEmpty {
		return map[string]int{}, nil
	}
	return map[string]int{target.Path: 1}, nil
}

func (c *filterTestClient) setEmptyWhenFiltered(path string, empty bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.emptyWhenFiltered == nil {
		c.emptyWhenFiltered = map[string]bool{}
	}
	c.emptyWhenFiltered[path] = empty
}

func (c *filterTestClient) snapshot() []string {
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([]string(nil), c.seen...)
}

func newFilterTestDS(cl Client, opts ...Option) *HTTPDataSource[map[string]int] {
	cfg := options{}
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	return &HTTPDataSource[map[string]int]{
		typedName:              fwkplugin.TypedName{Type: "filter-test", Name: "filter-test"},
		scheme:                 "http",
		path:                   "/metrics",
		rawQueryProvider:       cfg.rawQueryProvider,
		retryUnfilteredOnEmpty: cfg.retryUnfilteredOnEmpty,
		filterIgnoredParser:    cfg.filterIgnoredParser,
		pathsLabel:             cfg.pathsLabel,
		merge:                  cfg.merge,
		shared:                 newSharedScrapeOrNil(cfg.sharedScrapeTTL),
		client:                 cl,
		parser:                 func(io.Reader) (map[string]int, error) { return nil, nil },
	}
}

func TestFilterFallback_ExpiryReprobeAndSweep(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		cl := &filterTestClient{emptyWhenFiltered: map[string]bool{"/metrics": true}}
		ds := newFilterTestDS(cl,
			WithRawQueryProvider(func(*fwkdl.EndpointMetadata) string { return "name%5B%5D=m" }),
			WithRetryUnfilteredOnEmpty(requiredOf()),
		)
		ep1 := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID:          types.NamespacedName{Namespace: "ns", Name: "pod-1"},
			MetricsHost: "10.0.0.1:30000",
		}, fwkdl.NewMetrics())
		ep2 := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID:          types.NamespacedName{Namespace: "ns", Name: "pod-2"},
			MetricsHost: "10.0.0.2:30000",
		}, fwkdl.NewMetrics())

		// Poll 1 on ep1 & ep2: each probes with name[], gets empty, falls back unfiltered.
		got, err := ds.Poll(t.Context(), ep1)
		require.NoError(t, err)
		assert.Equal(t, map[string]int{"/metrics": 1}, got)
		_, err = ds.Poll(t.Context(), ep2)
		require.NoError(t, err)
		assert.Len(t, cl.snapshot(), 4)

		// Just before expiry: ep1 stays on memoized unfiltered fallback (1 GET, no name[]).
		time.Sleep(filterFallbackReprobeInterval - time.Second)
		_, err = ds.Poll(t.Context(), ep1)
		require.NoError(t, err)
		seen := cl.snapshot()
		require.Len(t, seen, 5)
		assert.Equal(t, "http://10.0.0.1:30000/metrics", seen[4])

		// Past 5m expiry: ep1 re-probes with name[]; server still returns empty -> refreshes fallback
		// AND periodic sweep evicts expired ep2 entry (which was never polled again).
		time.Sleep(2 * time.Second)
		_, err = ds.Poll(t.Context(), ep1)
		require.NoError(t, err)
		seen = cl.snapshot()
		require.Len(t, seen, 7)
		assert.Equal(t, "http://10.0.0.1:30000/metrics?name%5B%5D=m", seen[5])
		assert.Equal(t, "http://10.0.0.1:30000/metrics", seen[6])

		ds.filterFallbackMu.RLock()
		_, ep2StillPresent := ds.filterFallbackUntil["http://10.0.0.2:30000/metrics"]
		_, ep1StillPresent := ds.filterFallbackUntil["http://10.0.0.1:30000/metrics"]
		ds.filterFallbackMu.RUnlock()
		assert.False(t, ep2StillPresent, "expired entry from deleted/idle pod must be swept")
		assert.True(t, ep1StillPresent, "refreshed entry must remain active")

		// Past next 5m expiry after server upgrades to support name[]: re-probe succeeds in 1 GET
		// and deletes the expired fallback entry.
		cl.setEmptyWhenFiltered("/metrics", false)
		time.Sleep(filterFallbackReprobeInterval + time.Second)
		got, err = ds.Poll(t.Context(), ep1)
		require.NoError(t, err)
		assert.Equal(t, map[string]int{"/metrics": 1}, got)
		seen = cl.snapshot()
		require.Len(t, seen, 8)
		assert.Equal(t, "http://10.0.0.1:30000/metrics?name%5B%5D=m", seen[7])

		ds.filterFallbackMu.RLock()
		assert.Empty(t, ds.filterFallbackUntil)
		ds.filterFallbackMu.RUnlock()
	})
}

func TestFilterFallback_SharedScrapeDPRanks(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		cl := &filterTestClient{emptyWhenFiltered: map[string]bool{"/metrics": true}}
		ds := newFilterTestDS(cl,
			WithSharedScrape(500*time.Millisecond),
			WithRawQueryProvider(func(*fwkdl.EndpointMetadata) string { return "name%5B%5D=m" }),
			WithRetryUnfilteredOnEmpty(requiredOf()),
		)

		ranks := rankEndpoints("10.0.0.1:30000", 8)

		// First TTL window: rank 0 probes once + falls back; ranks 1..7 reuse both the URL-keyed
		// fallback and the shared unfiltered scrape result.
		for _, ep := range ranks {
			got, err := ds.Poll(t.Context(), ep)
			require.NoError(t, err)
			assert.Equal(t, map[string]int{"/metrics": 1}, got)
		}
		seen := cl.snapshot()
		require.Len(t, seen, 2, "8 DP ranks within sharedScrapeTTL should issue only 1 filtered probe + 1 unfiltered fetch")
		assert.Equal(t, "http://10.0.0.1:30000/metrics?name%5B%5D=m", seen[0])
		assert.Equal(t, "http://10.0.0.1:30000/metrics", seen[1])

		// After sharedScrapeTTL expires (but within 5m fallback): rank 3 scrapes directly unfiltered
		// because fallback is keyed by base URL rather than per-rank endpoint ID.
		time.Sleep(time.Second)
		got, err := ds.Poll(t.Context(), ranks[3])
		require.NoError(t, err)
		assert.Equal(t, map[string]int{"/metrics": 1}, got)
		seen = cl.snapshot()
		require.Len(t, seen, 3)
		assert.Equal(t, "http://10.0.0.1:30000/metrics", seen[2])

		ds.filterFallbackMu.RLock()
		assert.Len(t, ds.filterFallbackUntil, 1, "all 8 DP ranks must share a single base-URL fallback entry")
		ds.filterFallbackMu.RUnlock()
	})
}

// parsingTestClient hands the request URL to the parser as the response body.
type parsingTestClient struct {
	mu   sync.Mutex
	seen []string
}

func (c *parsingTestClient) Get(_ context.Context, target *url.URL, _ Addressable, parse func(io.Reader) (any, error)) (any, error) {
	c.mu.Lock()
	c.seen = append(c.seen, target.String())
	c.mu.Unlock()
	return parse(strings.NewReader(target.String()))
}

// An answer parsed for one engine's query must not reach an endpoint of another engine that
// shares the scrape URL, even when the server ignored the query.
func TestFilterFallback_IgnoredFilterAnswerStaysWithItsEngine(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		cl := &parsingTestClient{}
		ds := newFilterTestDS(cl,
			WithSharedScrape(500*time.Millisecond),
			WithRawQueryProvider(func(m *fwkdl.EndpointMetadata) string { return "name%5B%5D=" + m.Labels["engine"] }),
			WithRetryUnfilteredOnEmpty(requiredOf()),
			// The answer is keyed by the request URL, standing in for a map filtered for that
			// request's families; one sent with name[] reports the filter ignored.
			WithFilterIgnoredParser(func(r io.Reader) (any, bool, error) {
				body, err := io.ReadAll(r)
				return map[string]int{string(body): 1}, strings.Contains(string(body), "name"), err
			}),
		)
		// Unfiltered fetches use the plain parser, which in production parses alike.
		ds.parser = func(r io.Reader) (map[string]int, error) {
			body, err := io.ReadAll(r)
			return map[string]int{string(body): 1}, err
		}
		endpoint := func(name, engine string) fwkdl.Endpoint {
			return fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
				ID:          types.NamespacedName{Namespace: "ns", Name: name},
				MetricsHost: "10.0.0.1:30000",
				Labels:      map[string]string{"engine": engine},
			}, fwkdl.NewMetrics())
		}

		got, err := ds.Poll(t.Context(), endpoint("vllm-pod", "vllm"))
		require.NoError(t, err)
		assert.Equal(t, map[string]int{"http://10.0.0.1:30000/metrics?name%5B%5D=vllm": 1}, got)

		got, err = ds.Poll(t.Context(), endpoint("sglang-pod", "sglang"))
		require.NoError(t, err)
		assert.Equal(t, map[string]int{"http://10.0.0.1:30000/metrics": 1}, got,
			"the SGLang endpoint scrapes the base URL itself under the memo")
	})
}

// A server that ignores name[] already sent its full response, so an answer missing a
// required family is kept and memoized without an unfiltered retry.
func TestFilterFallback_IgnoredFilterAnswerMissingAFamilyIsNotRetried(t *testing.T) {
	cl := &parsingTestClient{}
	ds := newFilterTestDS(cl,
		WithRawQueryProvider(func(*fwkdl.EndpointMetadata) string { return "name%5B%5D=need" }),
		WithRetryUnfilteredOnEmpty(requiredOf("need", "also")),
		WithFilterIgnoredParser(func(r io.Reader) (any, bool, error) {
			body, err := io.ReadAll(r)
			return map[string]int{"need": 1}, strings.Contains(string(body), "name"), err
		}),
	)
	ds.parser = func(io.Reader) (map[string]int, error) { return map[string]int{"need": 1}, nil }
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: "10.0.0.1:30000"}, fwkdl.NewMetrics())
	for poll := range 2 {
		got, err := ds.Poll(t.Context(), ep)
		require.NoError(t, err)
		assert.Equal(t, map[string]int{"need": 1}, got)
		cl.mu.Lock()
		assert.Len(t, cl.seen, 1, "requests on poll %d", poll+1)
		cl.seen = nil
		cl.mu.Unlock()
	}
}

func TestFilterFallback_EndpointPathsIndependent(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		cl := &filterTestClient{emptyWhenFiltered: map[string]bool{
			"/metrics/legacy": true,
			"/metrics/modern": false,
		}}
		merge := func(parts []any, _ []string) any {
			out := map[string]int{}
			for _, part := range parts {
				for k, v := range part.(map[string]int) {
					out[k] = v
				}
			}
			return out
		}
		ds := newFilterTestDS(cl,
			WithEndpointPaths("metricsPaths", merge),
			WithRawQueryProvider(func(*fwkdl.EndpointMetadata) string { return "name%5B%5D=m" }),
			WithRetryUnfilteredOnEmpty(requiredOf()),
		)

		ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID:          types.NamespacedName{Namespace: "ns", Name: "multi-path-pod"},
			MetricsHost: "10.0.0.9:30000",
			Labels:      map[string]string{"metricsPaths": "/metrics/legacy?x=1,/metrics/modern?y=2"},
		}, fwkdl.NewMetrics())

		// Poll 1: /metrics/legacy probes + falls back unfiltered; /metrics/modern succeeds filtered.
		got, err := ds.Poll(t.Context(), ep)
		require.NoError(t, err)
		assert.Equal(t, map[string]int{"/metrics/legacy": 1, "/metrics/modern": 1}, got)

		// Poll 2: /metrics/legacy stays unfiltered (memoized); /metrics/modern MUST still send name[].
		got, err = ds.Poll(t.Context(), ep)
		require.NoError(t, err)
		assert.Equal(t, map[string]int{"/metrics/legacy": 1, "/metrics/modern": 1}, got)

		seen := cl.snapshot()
		require.Len(t, seen, 5, "poll 1 (3 GETs: legacy probe+fallback + modern filtered) + poll 2 (2 GETs: legacy unfiltered + modern filtered)")
		var legacyFiltered, legacyUnfiltered, modernFiltered, modernUnfiltered int
		for _, u := range seen {
			switch {
			case strings.Contains(u, "/metrics/legacy?x=1&name"):
				legacyFiltered++
			case strings.HasSuffix(u, "/metrics/legacy?x=1"):
				legacyUnfiltered++
			case strings.Contains(u, "/metrics/modern?y=2&name"):
				modernFiltered++
			case strings.HasSuffix(u, "/metrics/modern?y=2"):
				modernUnfiltered++
			}
		}
		assert.Equal(t, 1, legacyFiltered, "legacy path should probe with name[] only once while preserving ?x=1")
		assert.Equal(t, 2, legacyUnfiltered, "legacy path should fall back unfiltered preserving ?x=1 on both polls")
		assert.Equal(t, 2, modernFiltered, "modern path must remain filtered with ?y=2 even when sibling path falls back")
		assert.Equal(t, 0, modernUnfiltered, "modern path must never fall back unfiltered")
	})
}

func TestFilterFallback_DoesNotTriggerOnFetchError(t *testing.T) {
	cl := &filterTestClient{
		errWhenFiltered: map[string]error{"/metrics": io.ErrUnexpectedEOF},
	}
	ds := newFilterTestDS(cl,
		WithRawQueryProvider(func(*fwkdl.EndpointMetadata) string { return "name%5B%5D=m" }),
		WithRetryUnfilteredOnEmpty(requiredOf()),
	)
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:          types.NamespacedName{Namespace: "ns", Name: "err-pod"},
		MetricsHost: "10.0.0.5:30000",
	}, fwkdl.NewMetrics())

	_, err := ds.Poll(t.Context(), ep)
	require.ErrorIs(t, err, io.ErrUnexpectedEOF)
	assert.Len(t, cl.snapshot(), 1, "fetch errors must not trigger unfiltered retry")
	ds.filterFallbackMu.RLock()
	assert.Empty(t, ds.filterFallbackUntil, "fetch errors must not record a fallback entry")
	ds.filterFallbackMu.RUnlock()
}

// The error of a failing path names the path without its query, which may carry credentials.
func TestPollErrorOmitsPathQuery(t *testing.T) {
	cl := &filterTestClient{errWhenFiltered: map[string]error{"/metrics/prefill": errors.New("connection refused")}}
	ds := newFilterTestDS(cl,
		WithEndpointPaths("metricsPaths", func(parts []any, _ []string) any { return parts[0] }),
		WithRawQueryProvider(func(*fwkdl.EndpointMetadata) string { return "name%5B%5D=m" }),
	)
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		MetricsHost: "10.0.0.9:30000",
		Labels:      map[string]string{"metricsPaths": "/metrics/prefill?token=s3cret,/metrics/decode"},
	}, fwkdl.NewMetrics())

	_, err := ds.Poll(t.Context(), ep)
	require.ErrorContains(t, err, "/metrics/prefill: connection refused")
	assert.NotContains(t, err.Error(), "s3cret")
}

// Only a filtered fetch whose answer the retry check reads goes through the ignored-filter parser.
func TestFilterFallback_IgnoredFilterParserRunsOnlyOnCheckedFilteredFetches(t *testing.T) {
	tests := []struct {
		name         string
		opts         []Option
		want         []string
		wantRequests int
	}{
		{
			name:         "without_retry_option_the_plain_parser_runs",
			wantRequests: 1,
		},
		{
			name:         "unfiltered_retry_uses_the_plain_parser",
			opts:         []Option{WithRetryUnfilteredOnEmpty(requiredOf("need"))},
			want:         []string{"http://10.0.0.1:30000/metrics?name%5B%5D=need"},
			wantRequests: 2,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var parsed []string
			opts := append([]Option{
				WithRawQueryProvider(func(*fwkdl.EndpointMetadata) string { return "name%5B%5D=need" }),
				WithFilterIgnoredParser(func(r io.Reader) (any, bool, error) {
					body, err := io.ReadAll(r)
					parsed = append(parsed, string(body))
					return map[string]int{}, false, err
				}),
			}, tc.opts...)
			cl := &parsingTestClient{}
			ds := newFilterTestDS(cl, opts...)
			_, _ = ds.Poll(t.Context(), fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: "10.0.0.1:30000"}, fwkdl.NewMetrics()))
			assert.Equal(t, tc.want, parsed)
			assert.Len(t, cl.seen, tc.wantRequests)
		})
	}
}

// Wiring the ignored-filter parser must not add allocations to a poll that sends no filter
// or whose filter the server honors.
func TestPollAllocsIgnoreFilterParser(t *testing.T) {
	parsed := map[string]int{"/metrics": 1}
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: "10.0.0.1:30000"}, fwkdl.NewMetrics())
	tests := []struct {
		name    string
		query   string
		ignored bool
	}{
		{name: "unfiltered_poll", ignored: true},
		{name: "filtered_poll_server_honors_filter", query: "name%5B%5D=m"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			allocs := func(opts ...Option) float64 {
				opts = append(opts,
					WithRetryUnfilteredOnEmpty(requiredOf()),
					WithRawQueryProvider(func(*fwkdl.EndpointMetadata) string { return tc.query }))
				ds := newFilterTestDS(&fakeClient{}, opts...)
				ds.parser = func(io.Reader) (map[string]int, error) { return parsed, nil }
				return testing.AllocsPerRun(100, func() { _, _ = ds.Poll(t.Context(), ep) })
			}
			plain := allocs()
			wired := allocs(WithFilterIgnoredParser(func(io.Reader) (any, bool, error) { return parsed, tc.ignored, nil }))
			assert.Equal(t, plain, wired)
		})
	}
}
