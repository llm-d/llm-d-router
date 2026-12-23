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
	"net/http"
	"net/http/httptest"
	"net/url"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	sourcehttp "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/http"
)

func TestMetricsDataSourceFactory_FilterByQueryParamConfig(t *testing.T) {
	valid := []string{
		`{"filterByQueryParam":false}`,
		`{"filterByQueryParam":true}`,
		`{"families":["sglang:num_queue_reqs"],"filterByQueryParam":true}`,
	}
	for _, params := range valid {
		ds, err := MetricsDataSourceFactory("m", fwkplugin.StrictDecoder(json.RawMessage(params)), nil)
		assert.NoError(t, err, params)
		assert.NotNil(t, ds, params)
	}
}

func TestMetricsDataSourcePrometheusNameQueryFiltering(t *testing.T) {
	fullMetrics := map[string]string{
		"sglang:num_queue_reqs":                 "# TYPE sglang:num_queue_reqs gauge\nsglang:num_queue_reqs 4\n",
		"sglang:num_running_reqs":               "# TYPE sglang:num_running_reqs gauge\nsglang:num_running_reqs 7\n",
		"sglang:token_usage":                    "# TYPE sglang:token_usage gauge\nsglang:token_usage 0.5\n",
		"sglang:num_decode_prealloc_queue_reqs": "# TYPE sglang:num_decode_prealloc_queue_reqs gauge\nsglang:num_decode_prealloc_queue_reqs 2\n",
		"sglang:unused_extra_gauge":             "# TYPE sglang:unused_extra_gauge gauge\nsglang:unused_extra_gauge 999\n",
	}

	var (
		mu       sync.Mutex
		gotQuery url.Values
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		query := r.URL.Query()
		mu.Lock()
		gotQuery = query
		mu.Unlock()
		requested := query["name[]"]
		if len(requested) == 0 {
			for _, block := range fullMetrics {
				_, _ = w.Write([]byte(block))
			}
			return
		}
		for _, name := range requested {
			if block, ok := fullMetrics[name]; ok {
				_, _ = w.Write([]byte(block))
			}
		}
	}))
	defer srv.Close()

	u, err := url.Parse(srv.URL)
	require.NoError(t, err)
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: u.Host}, nil)

	tests := []struct {
		name            string
		params          string
		extractors      []fwkplugin.Plugin
		wantNameParams  []string
		wantExtraParam  map[string]string
		wantParsedNames []string
	}{
		{
			name:   "filterByQueryParam with families sends deduplicated sorted name[] query params",
			params: `{"path":"/metrics?format=prom","families":["sglang:token_usage","sglang:num_queue_reqs","sglang:token_usage"],"filterByQueryParam":true}`,
			wantNameParams: []string{
				"sglang:num_queue_reqs",
				"sglang:num_queue_reqs_bucket",
				"sglang:num_queue_reqs_count",
				"sglang:num_queue_reqs_sum",
				"sglang:num_queue_reqs_total",
				"sglang:token_usage",
				"sglang:token_usage_bucket",
				"sglang:token_usage_count",
				"sglang:token_usage_sum",
				"sglang:token_usage_total",
			},
			wantExtraParam: map[string]string{"format": "prom"},
			wantParsedNames: []string{
				"sglang:num_queue_reqs",
				"sglang:token_usage",
			},
		},
		{
			name:   "filterByQueryParam derives name[] from bound FamilyReader extractors",
			params: `{"filterByQueryParam":true}`,
			extractors: []fwkplugin.Plugin{
				familyExtractor{name: "ext1", families: []string{"sglang:num_running_reqs", "sglang:num_queue_reqs"}},
				familyExtractor{name: "ext2", families: []string{"sglang:num_decode_prealloc_queue_reqs", "sglang:num_queue_reqs"}},
			},
			wantNameParams: []string{
				"sglang:num_decode_prealloc_queue_reqs",
				"sglang:num_decode_prealloc_queue_reqs_bucket",
				"sglang:num_decode_prealloc_queue_reqs_count",
				"sglang:num_decode_prealloc_queue_reqs_sum",
				"sglang:num_decode_prealloc_queue_reqs_total",
				"sglang:num_queue_reqs",
				"sglang:num_queue_reqs_bucket",
				"sglang:num_queue_reqs_count",
				"sglang:num_queue_reqs_sum",
				"sglang:num_queue_reqs_total",
				"sglang:num_running_reqs",
				"sglang:num_running_reqs_bucket",
				"sglang:num_running_reqs_count",
				"sglang:num_running_reqs_sum",
				"sglang:num_running_reqs_total",
			},
			wantParsedNames: []string{
				"sglang:num_decode_prealloc_queue_reqs",
				"sglang:num_queue_reqs",
				"sglang:num_running_reqs",
			},
		},
		{
			name:   "filterByQueryParam falls back to unfiltered when opaque extractor is bound without families",
			params: `{"filterByQueryParam":true}`,
			extractors: []fwkplugin.Plugin{
				familyExtractor{name: "ext1", families: []string{"sglang:num_queue_reqs"}},
				noopExtractor{},
			},
			wantNameParams: nil,
			wantParsedNames: []string{
				"sglang:num_decode_prealloc_queue_reqs",
				"sglang:num_queue_reqs",
				"sglang:num_running_reqs",
				"sglang:token_usage",
				"sglang:unused_extra_gauge",
			},
		},
		{
			name:   "filterByQueryParam stays unfiltered when opaque extractor binds before FamilyReader",
			params: `{"filterByQueryParam":true}`,
			extractors: []fwkplugin.Plugin{
				noopExtractor{},
				familyExtractor{name: "ext1", families: []string{"sglang:num_queue_reqs"}},
			},
			wantNameParams: nil,
			wantParsedNames: []string{
				"sglang:num_decode_prealloc_queue_reqs",
				"sglang:num_queue_reqs",
				"sglang:num_running_reqs",
				"sglang:token_usage",
				"sglang:unused_extra_gauge",
			},
		},
		{
			name:   "filterByQueryParam with families covers opaque extractor and unions with FamilyReader",
			params: `{"families":["sglang:token_usage"],"filterByQueryParam":true}`,
			extractors: []fwkplugin.Plugin{
				familyExtractor{name: "ext1", families: []string{"sglang:num_queue_reqs"}},
				noopExtractor{},
			},
			wantNameParams: []string{
				"sglang:num_queue_reqs",
				"sglang:num_queue_reqs_bucket",
				"sglang:num_queue_reqs_count",
				"sglang:num_queue_reqs_sum",
				"sglang:num_queue_reqs_total",
				"sglang:token_usage",
				"sglang:token_usage_bucket",
				"sglang:token_usage_count",
				"sglang:token_usage_sum",
				"sglang:token_usage_total",
			},
			wantParsedNames: []string{
				"sglang:num_queue_reqs",
				"sglang:token_usage",
			},
		},
		{
			name:   "families alone with filterByQueryParam false sends no name[] query params",
			params: `{"families":["sglang:token_usage"],"filterByQueryParam":false}`,
			extractors: []fwkplugin.Plugin{
				familyExtractor{name: "ext1", families: []string{"sglang:num_queue_reqs"}},
			},
			wantNameParams: nil,
			wantParsedNames: []string{
				"sglang:num_queue_reqs",
				"sglang:token_usage",
			},
		},
		{
			name:       "default config sends name[] query params",
			params:     `{}`,
			extractors: []fwkplugin.Plugin{familyExtractor{name: "ext1", families: []string{"sglang:num_queue_reqs"}}},
			wantNameParams: []string{
				"sglang:num_queue_reqs",
				"sglang:num_queue_reqs_bucket",
				"sglang:num_queue_reqs_count",
				"sglang:num_queue_reqs_sum",
				"sglang:num_queue_reqs_total",
			},
			wantParsedNames: []string{
				"sglang:num_queue_reqs",
			},
		},
		{
			name:            "explicit_filter_false_sends_no_name_query_params",
			params:          `{"filterByQueryParam":false}`,
			extractors:      []fwkplugin.Plugin{familyExtractor{name: "ext1", families: []string{"sglang:num_queue_reqs"}}},
			wantNameParams:  nil,
			wantParsedNames: []string{"sglang:num_queue_reqs"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			mu.Lock()
			gotQuery = nil
			mu.Unlock()
			p, err := MetricsDataSourceFactory("metrics", json.NewDecoder(strings.NewReader(tc.params)), nil)
			require.NoError(t, err)
			src := p.(*sourcehttp.HTTPDataSource[PrometheusMetricMap])
			for _, ext := range tc.extractors {
				require.NoError(t, src.AppendExtractor(ext))
			}

			got, err := src.Poll(context.Background(), ep)
			require.NoError(t, err)

			mu.Lock()
			defer mu.Unlock()
			assert.Equal(t, tc.wantNameParams, gotQuery["name[]"])
			for k, v := range tc.wantExtraParam {
				assert.Equal(t, v, gotQuery.Get(k))
			}

			gotNames := sortedKeys(got)
			slices.Sort(tc.wantParsedNames)
			assert.Equal(t, tc.wantParsedNames, gotNames)
		})
	}
}

func TestMetricsDataSourceEmptyFilteredFallbackAndUnion(t *testing.T) {
	var (
		mu          sync.Mutex
		seenQueries []string
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		seenQueries = append(seenQueries, r.URL.RawQuery)
		mu.Unlock()
		// Simulate legacy multiprocess SGLang / vLLM returning empty 200 on ?name[]=.
		if len(r.URL.Query()["name[]"]) > 0 {
			w.WriteHeader(http.StatusOK)
			return
		}
		_, _ = w.Write([]byte(`
# TYPE sglang:num_queue_reqs gauge
sglang:num_queue_reqs 5
# TYPE sglang:num_decode_prealloc_queue_reqs gauge
sglang:num_decode_prealloc_queue_reqs{priority=""} 2
`))
	}))
	defer srv.Close()

	u, err := url.Parse(srv.URL)
	require.NoError(t, err)
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: u.Host}, nil)

	// filterByQueryParam unions configured families with bound FamilyReader extractors and preserves path query verbatim.
	p, err := MetricsDataSourceFactory("metrics", json.NewDecoder(strings.NewReader(
		`{"path":"/metrics?z=1&a=x%20y","families":["sglang:num_decode_prealloc_queue_reqs"],"filterByQueryParam":true}`,
	)), nil)
	require.NoError(t, err)
	src := p.(*sourcehttp.HTTPDataSource[PrometheusMetricMap])
	require.NoError(t, src.AppendExtractor(familyExtractor{
		name:     "core",
		families: []string{"sglang:num_queue_reqs"},
	}))

	got, err := src.Poll(context.Background(), ep)
	require.NoError(t, err)
	mu.Lock()
	first := slices.Clone(seenQueries)
	mu.Unlock()
	require.Len(t, first, 2, "expected filtered attempt followed by unfiltered fallback")
	assert.True(t, strings.HasPrefix(first[0], "z=1&a=x%20y&"), "existing path query must be preserved verbatim: %q", first[0])
	assert.Contains(t, first[0], "sglang%3Anum_queue_reqs", "bound extractor families must be unioned with families")
	assert.Contains(t, first[0], "sglang%3Anum_decode_prealloc_queue_reqs")
	assert.Equal(t, "z=1&a=x%20y", first[1], "fallback request must drop name[] while keeping original query")
	assert.Equal(t, []string{"sglang:num_decode_prealloc_queue_reqs", "sglang:num_queue_reqs"}, sortedKeys(got))

	// Subsequent polls memoize the per-URL fallback and send only 1 unfiltered GET each.
	for range 4 {
		got, err = src.Poll(context.Background(), ep)
		require.NoError(t, err)
		assert.Equal(t, []string{"sglang:num_decode_prealloc_queue_reqs", "sglang:num_queue_reqs"}, sortedKeys(got))
	}
	mu.Lock()
	defer mu.Unlock()
	assert.Len(t, seenQueries, 6, "5 polls should issue 1 filtered probe + 5 unfiltered GETs, not 10")
}
