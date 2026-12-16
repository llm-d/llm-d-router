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
			WithRawQueryProvider(func() string { return "name%5B%5D=m" }),
			WithRetryUnfilteredOnEmpty(func(v any) bool {
				m, ok := v.(map[string]int)
				return ok && len(m) == 0
			}),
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
			WithRawQueryProvider(func() string { return "name%5B%5D=m" }),
			WithRetryUnfilteredOnEmpty(func(v any) bool {
				m, ok := v.(map[string]int)
				return ok && len(m) == 0
			}),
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
			WithRawQueryProvider(func() string { return "name%5B%5D=m" }),
			WithRetryUnfilteredOnEmpty(func(v any) bool {
				m, ok := v.(map[string]int)
				return ok && len(m) == 0
			}),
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
		WithRawQueryProvider(func() string { return "name%5B%5D=m" }),
		WithRetryUnfilteredOnEmpty(func(v any) bool {
			m, ok := v.(map[string]int)
			return ok && len(m) == 0
		}),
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
