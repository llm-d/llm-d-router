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
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	sourcehttp "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/http"
)

func TestMetricsDataSourceFactory_QueryFilterValidation(t *testing.T) {
	valid := []string{
		`{"metricNames":["sglang:num_queue_reqs","sglang:token_usage"]}`,
		`{"filterByQueryParam":true}`,
		`{"metricNames":["sglang:num_queue_reqs"],"filterByQueryParam":true}`,
	}
	for _, params := range valid {
		ds, err := MetricsDataSourceFactory("m", fwkplugin.StrictDecoder(json.RawMessage(params)), nil)
		assert.NoError(t, err, params)
		assert.NotNil(t, ds, params)
	}

	invalid := []string{
		`{"metricNames":[""]}`,
		`{"metricNames":["   "]}`,
	}
	for _, params := range invalid {
		_, err := MetricsDataSourceFactory("m", fwkplugin.StrictDecoder(json.RawMessage(params)), nil)
		assert.Error(t, err, params)
	}
}

func TestMetricsDataSourcePrometheusNameQueryFiltering(t *testing.T) {
	fullMetrics := map[string]string{
		"sglang:num_queue_reqs":                 "# TYPE sglang:num_queue_reqs gauge\nsglang:num_queue_reqs 4\n",
		"sglang:num_running_reqs":               "# TYPE sglang:num_running_reqs gauge\nsglang:num_running_reqs 7\n",
		"sglang:token_usage":                    "# TYPE sglang:token_usage gauge\nsglang:token_usage 0.5\n",
		"sglang:num_decode_prealloc_queue_reqs": "# TYPE sglang:num_decode_prealloc_queue_reqs gauge\nsglang:num_decode_prealloc_queue_reqs 2\n",
		"sglang:unused_heavy_histogram":         "# TYPE sglang:unused_heavy_histogram gauge\nsglang:unused_heavy_histogram 999\n",
	}

	var gotQuery url.Values
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotQuery = r.URL.Query()
		requested := gotQuery["name[]"]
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
			name:   "explicit metricNames sends deduplicated sorted name[] query params",
			params: `{"path":"/metrics?format=prom","metricNames":["sglang:token_usage","sglang:num_queue_reqs","sglang:token_usage"]}`,
			wantNameParams: []string{
				"sglang:num_queue_reqs",
				"sglang:token_usage",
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
				"sglang:num_queue_reqs",
				"sglang:num_running_reqs",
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
				"sglang:unused_heavy_histogram",
			},
		},
		{
			name:           "default config sends no name[] query params",
			params:         `{}`,
			extractors:     []fwkplugin.Plugin{familyExtractor{name: "ext1", families: []string{"sglang:num_queue_reqs"}}},
			wantNameParams: nil,
			wantParsedNames: []string{
				"sglang:num_queue_reqs",
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			gotQuery = nil
			p, err := MetricsDataSourceFactory("metrics", json.NewDecoder(strings.NewReader(tc.params)), nil)
			require.NoError(t, err)
			src := p.(*sourcehttp.HTTPDataSource[PrometheusMetricMap])
			for _, ext := range tc.extractors {
				require.NoError(t, src.AppendExtractor(ext))
			}

			got, err := src.Poll(context.Background(), ep)
			require.NoError(t, err)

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
	var seenQueries []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seenQueries = append(seenQueries, r.URL.RawQuery)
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

	// metricNames unions with bound FamilyReader extractor families and preserves existing path query verbatim.
	p, err := MetricsDataSourceFactory("metrics", json.NewDecoder(strings.NewReader(
		`{"path":"/metrics?z=1&a=x%20y","metricNames":["sglang:num_decode_prealloc_queue_reqs"]}`,
	)), nil)
	require.NoError(t, err)
	src := p.(*sourcehttp.HTTPDataSource[PrometheusMetricMap])
	require.NoError(t, src.AppendExtractor(familyExtractor{
		name:     "core",
		families: []string{"sglang:num_queue_reqs"},
	}))

	got, err := src.Poll(context.Background(), ep)
	require.NoError(t, err)
	require.Len(t, seenQueries, 2, "expected filtered attempt followed by unfiltered fallback")
	assert.True(t, strings.HasPrefix(seenQueries[0], "z=1&a=x%20y&"), "existing path query must be preserved verbatim: %q", seenQueries[0])
	assert.Contains(t, seenQueries[0], "sglang%3Anum_queue_reqs", "bound extractor families must be unioned with metricNames")
	assert.Contains(t, seenQueries[0], "sglang%3Anum_decode_prealloc_queue_reqs")
	assert.Equal(t, "z=1&a=x%20y", seenQueries[1], "fallback request must drop name[] while keeping original query")
	assert.Equal(t, []string{"sglang:num_decode_prealloc_queue_reqs", "sglang:num_queue_reqs"}, sortedKeys(got))

	// Subsequent polls memoize the per-endpoint fallback and send only 1 unfiltered GET each.
	for range 4 {
		got, err = src.Poll(context.Background(), ep)
		require.NoError(t, err)
		assert.Equal(t, []string{"sglang:num_decode_prealloc_queue_reqs", "sglang:num_queue_reqs"}, sortedKeys(got))
	}
	assert.Len(t, seenQueries, 6, "5 polls should issue 1 filtered probe + 5 unfiltered GETs, not 10")
}
