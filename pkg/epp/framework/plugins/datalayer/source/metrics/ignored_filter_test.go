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

package metrics

import (
	"context"
	"encoding/json"
	"maps"
	"net/http"
	"net/http/httptest"
	"net/url"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promhttp"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	sourcehttp "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/http"
)

const (
	runningBlock = "# TYPE vllm:num_requests_running gauge\nvllm:num_requests_running 3\n"
	unusedBlock  = "# TYPE vllm:unused_gauge gauge\nvllm:unused_gauge 9\n"
	// A client_golang histogram: name[] matches the family name, samples carry suffixes.
	histogramBlock = `# HELP vllm:e2e_latency_seconds latency
# TYPE vllm:e2e_latency_seconds histogram
vllm:e2e_latency_seconds_bucket{le="1"} 1
vllm:e2e_latency_seconds_bucket{le="+Inf"} 2
vllm:e2e_latency_seconds_sum 3
vllm:e2e_latency_seconds_count 2
`
	// prometheus_client's restricted registry answering name[]=sglang:prompt_tokens_created: it
	// sends only the requested sample but keeps the metadata of the counter it belongs to.
	pythonCreatedBlock = `# HELP sglang:prompt_tokens_total tokens
# TYPE sglang:prompt_tokens_total counter
# HELP sglang:prompt_tokens_created tokens
# TYPE sglang:prompt_tokens_created gauge
sglang:prompt_tokens_created 1.7e+09
`
	// A family selected by a name[] in the configured path, not by any declared family.
	pathBlock = "# TYPE vllm:path_gauge gauge\nvllm:path_gauge 4\n"
)

// nameServer serves blocks keyed by the name[] value that selects them, plus unusedBlock when
// unfiltered. mode "honour" answers name[] with the selected blocks, "ignore" with the full
// body, and "empty" with an empty 200. It records the name[] values of each request.
type nameServer struct {
	mode   string
	blocks map[string]string
	mu     sync.Mutex
	names  [][]string
}

func (s *nameServer) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	names := r.URL.Query()["name[]"]
	s.mu.Lock()
	s.names = append(s.names, names)
	s.mu.Unlock()
	switch {
	case len(names) > 0 && s.mode == "empty":
		return
	case len(names) > 0 && s.mode == "honour":
		for key, block := range s.blocks {
			if slices.Contains(names, key) {
				_, _ = w.Write([]byte(block))
			}
		}
		return
	}
	for _, block := range s.blocks {
		_, _ = w.Write([]byte(block))
	}
	_, _ = w.Write([]byte(unusedBlock))
}

// take returns the name[] values of each request since the last call.
func (s *nameServer) take() [][]string {
	s.mu.Lock()
	defer s.mu.Unlock()
	names := s.names
	s.names = nil
	return names
}

// takeSent returns, per request since the last call, whether it sent name[].
func (s *nameServer) takeSent() []bool {
	requests := s.take()
	sent := make([]bool, 0, len(requests))
	for _, names := range requests {
		sent = append(sent, len(names) > 0)
	}
	return sent
}

func TestMetricsDataSourceIgnoredNameFilter(t *testing.T) {
	running := map[string]string{"vllm:num_requests_running": runningBlock}
	tests := []struct {
		name     string
		params   string
		mode     string
		blocks   map[string]string
		families []string
		// wantName lists, per poll, whether each request it made sent name[].
		wantName [][]bool
	}{
		{
			name:     "server_honouring_names_is_scraped_filtered_every_poll",
			params:   `{}`,
			mode:     "honour",
			blocks:   running,
			families: []string{"vllm:num_requests_running"},
			wantName: [][]bool{{true}, {true}},
		},
		{
			name:     "server_ignoring_names_costs_one_fetch_then_scrapes_unfiltered",
			params:   `{}`,
			mode:     "ignore",
			blocks:   running,
			families: []string{"vllm:num_requests_running"},
			wantName: [][]bool{{true}, {false}},
		},
		{
			name:     "empty_filtered_answer_retries_then_scrapes_unfiltered",
			params:   `{}`,
			mode:     "empty",
			blocks:   running,
			families: []string{"vllm:num_requests_running"},
			wantName: [][]bool{{true, false}, {false}},
		},
		{
			name:     "histogram_sum_and_count_of_a_declared_bucket_are_not_ignored",
			params:   `{}`,
			mode:     "honour",
			blocks:   map[string]string{"vllm:e2e_latency_seconds": histogramBlock},
			families: []string{"vllm:e2e_latency_seconds_bucket"},
			wantName: [][]bool{{true}, {true}},
		},
		{
			name:     "parent_counter_metadata_of_a_created_sample_is_not_ignored",
			params:   `{}`,
			mode:     "honour",
			blocks:   map[string]string{"sglang:prompt_tokens_created": pythonCreatedBlock},
			families: []string{"sglang:prompt_tokens_created"},
			wantName: [][]bool{{true}, {true}},
		},
		{
			name:     "explicit_filter_false_never_sends_names",
			params:   `{"filterByQueryParam":false}`,
			mode:     "ignore",
			blocks:   running,
			families: []string{"vllm:num_requests_running"},
			wantName: [][]bool{{false}, {false}},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ns := &nameServer{mode: tc.mode, blocks: tc.blocks}
			srv := httptest.NewServer(ns)
			defer srv.Close()
			u, err := url.Parse(srv.URL)
			require.NoError(t, err)
			ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: u.Host}, nil)
			newSource := func(params string) *sourcehttp.HTTPDataSource[PrometheusMetricMap] {
				p, err := MetricsDataSourceFactory("metrics", json.NewDecoder(strings.NewReader(params)), nil)
				require.NoError(t, err)
				src := p.(*sourcehttp.HTTPDataSource[PrometheusMetricMap])
				require.NoError(t, src.AppendExtractor(familyExtractor{name: "ext", families: tc.families}))
				return src
			}

			src := newSource(tc.params)
			var got []PrometheusMetricMap
			for poll, want := range tc.wantName {
				m, err := src.Poll(context.Background(), ep)
				require.NoError(t, err)
				assert.Equal(t, want, ns.takeSent(), "poll %d", poll+1)
				got = append(got, m)
			}

			unfiltered, err := newSource(`{"filterByQueryParam":false}`).Poll(context.Background(), ep)
			require.NoError(t, err)
			for poll, m := range got {
				assert.Equal(t, unfiltered, m, "poll %d", poll+1)
			}
		})
	}
}

// client_golang answers a name[] in the configured path with the histogram's suffixed samples;
// they are requested, so both polls stay filtered and still carry the scheduling gauges.
func TestMetricsDataSourcePathHistogramIsNotAnIgnoredFilter(t *testing.T) {
	reg := prometheus.NewRegistry()
	latency := prometheus.NewHistogram(prometheus.HistogramOpts{Name: "latency", Help: "latency"})
	latency.Observe(0.5)
	gauges := map[string]float64{"vllm:num_requests_waiting": 2, "vllm:num_requests_running": 3, "vllm:kv_cache_usage_perc": 0.25}
	reg.MustRegister(latency)
	for name, v := range gauges {
		g := prometheus.NewGauge(prometheus.GaugeOpts{Name: name, Help: name})
		g.Set(v)
		reg.MustRegister(g)
	}
	var (
		mu      sync.Mutex
		queries [][]string
	)
	handler := promhttp.HandlerFor(reg, promhttp.HandlerOpts{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		queries = append(queries, r.URL.Query()["name[]"])
		mu.Unlock()
		handler.ServeHTTP(w, r)
	}))
	defer srv.Close()
	u, err := url.Parse(srv.URL)
	require.NoError(t, err)
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: u.Host}, nil)
	p, err := MetricsDataSourceFactory("metrics", json.NewDecoder(strings.NewReader(`{"path":"/metrics?name[]=latency"}`)), nil)
	require.NoError(t, err)
	src := p.(*sourcehttp.HTTPDataSource[PrometheusMetricMap])
	require.NoError(t, src.AppendExtractor(familyExtractor{name: "ext", families: slices.Sorted(maps.Keys(gauges))}))

	for poll := range 2 {
		m, err := src.Poll(context.Background(), ep)
		require.NoError(t, err)
		for name, v := range gauges {
			require.Contains(t, m, name, "poll %d", poll+1)
			assert.InDelta(t, v, m[name].GetMetric()[0].GetGauge().GetValue(), 0, "poll %d", poll+1)
		}
	}
	mu.Lock()
	defer mu.Unlock()
	require.Len(t, queries, 2, "one request per poll, no unfiltered retry")
	for i, q := range queries {
		assert.Contains(t, q, "latency", "poll %d", i+1)
		assert.Contains(t, q, "vllm:num_requests_running", "poll %d", i+1)
	}
}

// A name[] in the configured path is not an ignored filter: both polls send it with the
// generated selectors and stay filtered. Explicit false drops only the generated selectors.
func TestMetricsDataSourceConfiguredPathNameIsNotAnIgnoredFilter(t *testing.T) {
	ns := &nameServer{mode: "honour", blocks: map[string]string{"vllm:num_requests_running": runningBlock, "vllm:path_gauge": pathBlock}}
	srv := httptest.NewServer(ns)
	defer srv.Close()
	u, err := url.Parse(srv.URL)
	require.NoError(t, err)
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: u.Host}, nil)
	newSource := func(params string) *sourcehttp.HTTPDataSource[PrometheusMetricMap] {
		p, err := MetricsDataSourceFactory("metrics", json.NewDecoder(strings.NewReader(params)), nil)
		require.NoError(t, err)
		src := p.(*sourcehttp.HTTPDataSource[PrometheusMetricMap])
		require.NoError(t, src.AppendExtractor(familyExtractor{name: "ext", families: []string{"vllm:num_requests_running"}}))
		return src
	}

	src := newSource(`{"path":"/metrics?name[]=vllm:path_gauge"}`)
	wantNames := []string{
		"vllm:path_gauge",
		"vllm:num_requests_running", "vllm:num_requests_running_bucket", "vllm:num_requests_running_count",
		"vllm:num_requests_running_sum", "vllm:num_requests_running_total",
	}
	for poll := range 2 {
		m, err := src.Poll(context.Background(), ep)
		require.NoError(t, err)
		assert.Equal(t, [][]string{wantNames}, ns.take(), "poll %d", poll+1)
		require.Contains(t, m, "vllm:num_requests_running", "poll %d", poll+1)
	}

	_, err = newSource(`{"path":"/metrics?name[]=vllm:path_gauge","filterByQueryParam":false}`).Poll(context.Background(), ep)
	require.NoError(t, err)
	assert.Equal(t, [][]string{{"vllm:path_gauge"}}, ns.take())
}
