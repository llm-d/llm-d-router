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

package metrics_test

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/metrics"
	sourcehttp "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/http"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
)

// opaqueExtractor declares no families.
type opaqueExtractor struct{}

func (opaqueExtractor) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "opaque", Name: "opaque"}
}

func (opaqueExtractor) Extract(context.Context, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]) error {
	return nil
}

// familyOnlyExtractor declares families without engine scoping.
type familyOnlyExtractor struct{}

func (familyOnlyExtractor) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "family-only", Name: "family-only"}
}

func (familyOnlyExtractor) Extract(context.Context, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]) error {
	return nil
}

func (familyOnlyExtractor) MetricFamilies() []string { return []string{"custom:fr"} }

var familyOnlyNames = []string{"custom:fr", "custom:fr_total", "custom:fr_bucket", "custom:fr_sum", "custom:fr_count"}

// family is one metric family of an exposition.
type family struct {
	name, metricType string
	samples          []string
}

// keepFunc reports whether a sample of a family is served.
type keepFunc func(fam, sample string) bool

// render writes an exposition. With keep, only the samples keep accepts are written, and a
// family without kept samples is left out.
func render(fams []family, keep keepFunc) string {
	var b strings.Builder
	for _, f := range fams {
		var kept []string
		for _, line := range f.samples {
			if keep == nil || keep(f.name, line[:strings.IndexAny(line, "{ ")]) {
				kept = append(kept, line)
			}
		}
		if len(kept) == 0 {
			continue
		}
		b.WriteString("# TYPE " + f.name + " " + f.metricType + "\n" + strings.Join(kept, "\n") + "\n")
	}
	return b.String()
}

// filterBySampleName is prometheus_client's restricted_registry: a sample is served only when
// its exact sample name is requested.
func filterBySampleName(requested []string) keepFunc {
	return func(_, sample string) bool { return slices.Contains(requested, sample) }
}

// filterByFamilyName is client_golang's promhttp: a whole family is served when its family name
// is requested. Go names a counter family with its _total suffix.
func filterByFamilyName(requested []string) keepFunc {
	return func(fam, _ string) bool { return slices.Contains(requested, fam) }
}

// vllmExposition is a vLLM /metrics response with scheduling gauges, an info gauge, counters
// and two real histograms, one of them named with _total.
var vllmExposition = []family{
	{"vllm:num_requests_waiting", "gauge", []string{`vllm:num_requests_waiting{engine="0",model_name="m"} 3.0`}},
	{"vllm:num_requests_running", "gauge", []string{`vllm:num_requests_running{engine="0",model_name="m"} 5.0`}},
	{"vllm:kv_cache_usage_perc", "gauge", []string{`vllm:kv_cache_usage_perc{engine="0",model_name="m"} 0.25`}},
	{"vllm:cache_config_info", "gauge", []string{`vllm:cache_config_info{block_size="16",num_gpu_blocks="1024"} 1.0`}},
	{"vllm:kv_offload_total_bytes_total", "counter", []string{`vllm:kv_offload_total_bytes_total{engine="0",model_name="m"} 0.0`}},
	{"vllm:iteration_tokens_total", "histogram", []string{
		`vllm:iteration_tokens_total_bucket{engine="0",le="1.0",model_name="m"} 2.0`,
		`vllm:iteration_tokens_total_bucket{engine="0",le="+Inf",model_name="m"} 4.0`,
		`vllm:iteration_tokens_total_sum{engine="0",model_name="m"} 9.0`,
		`vllm:iteration_tokens_total_count{engine="0",model_name="m"} 4.0`,
	}},
	{"vllm:e2e_request_latency_seconds", "histogram", []string{
		`vllm:e2e_request_latency_seconds_bucket{engine="0",le="0.5",model_name="m"} 1.0`,
		`vllm:e2e_request_latency_seconds_bucket{engine="0",le="+Inf",model_name="m"} 2.0`,
		`vllm:e2e_request_latency_seconds_sum{engine="0",model_name="m"} 1.5`,
		`vllm:e2e_request_latency_seconds_count{engine="0",model_name="m"} 2.0`,
	}},
	{"vllm:prompt_tokens_total", "counter", []string{`vllm:prompt_tokens_total{engine="0",model_name="m"} 100.0`}},
}

// sglangExposition is an SGLang /metrics response with scheduling gauges and a histogram.
var sglangExposition = []family{
	{"sglang:num_queue_reqs", "gauge", []string{`sglang:num_queue_reqs{model_name="m"} 4.0`}},
	{"sglang:num_running_reqs", "gauge", []string{`sglang:num_running_reqs{model_name="m"} 7.0`}},
	{"sglang:token_usage", "gauge", []string{`sglang:token_usage{model_name="m"} 0.5`}},
	{"sglang:page_size", "gauge", []string{`sglang:page_size{model_name="m"} 1.0`}},
	{"sglang:num_pages", "gauge", []string{`sglang:num_pages{model_name="m"} 200000.0`}},
	{"sglang:e2e_request_latency_seconds", "histogram", []string{
		`sglang:e2e_request_latency_seconds_bucket{le="1.0",model_name="m"} 1.0`,
		`sglang:e2e_request_latency_seconds_bucket{le="+Inf",model_name="m"} 3.0`,
		`sglang:e2e_request_latency_seconds_sum{model_name="m"} 2.5`,
		`sglang:e2e_request_latency_seconds_count{model_name="m"} 3.0`,
	}},
}

// customExposition holds the families tests declare outside the engine mappings.
var customExposition = []family{
	{"custom:extra", "gauge", []string{`custom:extra 1.0`}},
	{"custom:fr", "gauge", []string{`custom:fr 1.0`}},
}

// newFilteringServer serves exposition, keeping only what name[] requests through filter, and
// passes each request's query to record.
func newFilteringServer(t *testing.T, exposition []family, filter func([]string) keepFunc, record func(url.Values)) *url.URL {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		q := r.URL.Query()
		if record != nil {
			record(q)
		}
		var keep keepFunc
		if requested := q["name[]"]; len(requested) > 0 {
			keep = filter(requested)
		}
		_, _ = w.Write([]byte(render(exposition, keep)))
	}))
	t.Cleanup(srv.Close)
	u, err := url.Parse(srv.URL)
	require.NoError(t, err)
	return u
}

// newPipeline binds a core extractor, configured by extractorParams, and extras to a metrics
// source configured by sourceParams.
func newPipeline(t testing.TB, sourceParams, extractorParams string, extras ...fwkplugin.Plugin) (*sourcehttp.HTTPDataSource[sourcemetrics.PrometheusMetricMap], *metrics.Extractor) {
	t.Helper()
	p, err := sourcemetrics.MetricsDataSourceFactory("metrics", json.NewDecoder(strings.NewReader(sourceParams)), nil)
	require.NoError(t, err)
	src := p.(*sourcehttp.HTTPDataSource[sourcemetrics.PrometheusMetricMap])
	var extDec *json.Decoder
	if extractorParams != "" {
		extDec = json.NewDecoder(strings.NewReader(extractorParams))
	}
	ext, err := metrics.CoreMetricsExtractorFactory("core", extDec, nil)
	require.NoError(t, err)
	require.NoError(t, src.AppendExtractor(ext))
	for _, extra := range extras {
		require.NoError(t, src.AppendExtractor(extra))
	}
	return src, ext.(*metrics.Extractor)
}

// blankDefaultEngine configures a default engine whose specs are all disabled.
const blankDefaultEngine = `{"defaultEngine":"blank","engineConfigs":[{"name":"blank","queuedRequestsSpec":"","runningRequestsSpec":"","kvUsageSpec":"","loraSpec":"","cacheInfoSpec":""}]}`

func TestSharedScrapePreservesSampleTime(t *testing.T) {
	var requests atomic.Int32
	u := newFilteringServer(t, vllmExposition, filterBySampleName, func(url.Values) { requests.Add(1) })
	src, _ := newPipeline(t, `{"interval":"2m","sharedScrapeTTL":"1m"}`, "")
	first := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: u.Host}, fwkdl.NewMetrics())
	second := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: u.Host}, fwkdl.NewMetrics())
	require.NoError(t, src.Dispatch(t.Context(), first))
	require.NoError(t, src.Dispatch(t.Context(), second))
	require.EqualValues(t, 1, requests.Load())
	want, ok := first.GetMetrics().ScalarSample(fwkdl.ScalarFieldWaitingQueueSize)
	require.True(t, ok)
	got, ok := second.GetMetrics().ScalarSample(fwkdl.ScalarFieldWaitingQueueSize)
	require.True(t, ok)
	assert.True(t, got.ScrapeTime.Equal(want.ScrapeTime), "cache hit: got %v, want %v", got.ScrapeTime, want.ScrapeTime)
	assert.True(t, second.GetMetrics().UpdateTime.Equal(want.ScrapeTime))
}

func TestMetricsDataSourceScopesNameQueryToEndpointEngine(t *testing.T) {
	var (
		mu      sync.Mutex
		queries []url.Values
	)
	// The server holds every family any case requests, so a correctly scoped query is answered
	// in full and never retried unfiltered.
	all := slices.Concat(vllmExposition, sglangExposition, customExposition)
	u := newFilteringServer(t, all, filterBySampleName, func(q url.Values) {
		mu.Lock()
		queries = append(queries, q)
		mu.Unlock()
	})
	customExtraNames := []string{"custom:extra", "custom:extra_bucket", "custom:extra_count", "custom:extra_sum", "custom:extra_total"}

	vllmNames := []string{
		"vllm:num_requests_waiting", "vllm:num_requests_waiting_total", "vllm:num_requests_waiting_bucket",
		"vllm:num_requests_waiting_sum", "vllm:num_requests_waiting_count",
		"vllm:num_requests_running", "vllm:kv_cache_usage_perc", "vllm:lora_requests_info",
		"vllm:cache_config_info", "vllm:kv_offload_config_info", "vllm:kv_offload_total_bytes_total",
	}
	sglangNames := []string{
		"sglang:num_queue_reqs", "sglang:num_queue_reqs_total", "sglang:num_running_reqs",
		"sglang:token_usage", "sglang:page_size", "sglang:num_pages",
	}
	notVLLM := []string{"sglang:", "trtllm", "nv_", "tokenspeed:", "atom:", "vllm_omni:"}
	notSGLang := []string{"vllm:", "trtllm", "nv_", "tokenspeed:", "atom:", "vllm_omni:"}

	tests := []struct {
		name            string
		sourceParams    string
		extractorParams string
		extraExtractors []fwkplugin.Plugin
		labels          map[string]string
		wantNames       []string
		wantExactNames  []string
		wantNoPrefixes  []string
		wantNoNameQuery bool
	}{
		{
			name:           "vllm_endpoint_gets_only_vllm_names_with_suffix_variants",
			sourceParams:   `{"filterByQueryParam":true}`,
			labels:         map[string]string{metrics.DefaultEngineTypeLabelKey: "vllm"},
			wantNames:      vllmNames,
			wantNoPrefixes: notVLLM,
		},
		{
			name:           "sglang_endpoint_gets_only_sglang_names",
			sourceParams:   `{"filterByQueryParam":true}`,
			labels:         map[string]string{metrics.DefaultEngineTypeLabelKey: "sglang"},
			wantNames:      sglangNames,
			wantNoPrefixes: notSGLang,
		},
		{
			name:            "unlabeled_endpoint_gets_configured_default_engine_names",
			sourceParams:    `{"filterByQueryParam":true}`,
			extractorParams: `{"defaultEngine":"sglang"}`,
			wantNames:       sglangNames,
			wantNoPrefixes:  notSGLang,
		},
		{
			name:            "custom_engine_label_key_selects_the_engine",
			sourceParams:    `{"filterByQueryParam":true}`,
			extractorParams: `{"engineLabelKey":"example.com/engine"}`,
			labels: map[string]string{
				"example.com/engine":              "sglang",
				metrics.DefaultEngineTypeLabelKey: "vllm",
			},
			wantNames:      sglangNames,
			wantNoPrefixes: notSGLang,
		},
		{
			name:           "unknown_engine_label_gets_default_mapping_names",
			sourceParams:   `{"filterByQueryParam":true}`,
			labels:         map[string]string{metrics.DefaultEngineTypeLabelKey: "mystery-engine"},
			wantNames:      vllmNames,
			wantNoPrefixes: notVLLM,
		},
		{
			name:           "configured_families_are_sent_for_vllm",
			sourceParams:   `{"families":["custom:extra"],"filterByQueryParam":true}`,
			labels:         map[string]string{metrics.DefaultEngineTypeLabelKey: "vllm"},
			wantNames:      append([]string{"custom:extra", "custom:extra_total"}, vllmNames...),
			wantNoPrefixes: notVLLM,
		},
		{
			name:           "configured_families_are_sent_for_sglang",
			sourceParams:   `{"families":["custom:extra"],"filterByQueryParam":true}`,
			labels:         map[string]string{metrics.DefaultEngineTypeLabelKey: "sglang"},
			wantNames:      append([]string{"custom:extra", "custom:extra_total"}, sglangNames...),
			wantNoPrefixes: notSGLang,
		},
		{
			name:            "family_only_extractor_names_are_sent_for_vllm",
			sourceParams:    `{"filterByQueryParam":true}`,
			extraExtractors: []fwkplugin.Plugin{familyOnlyExtractor{}},
			labels:          map[string]string{metrics.DefaultEngineTypeLabelKey: "vllm"},
			wantNames:       append(append([]string{}, familyOnlyNames...), vllmNames...),
			wantNoPrefixes:  notVLLM,
		},
		{
			name:            "family_only_extractor_names_are_sent_for_sglang",
			sourceParams:    `{"filterByQueryParam":true}`,
			extraExtractors: []fwkplugin.Plugin{familyOnlyExtractor{}},
			labels:          map[string]string{metrics.DefaultEngineTypeLabelKey: "sglang"},
			wantNames:       append(append([]string{}, familyOnlyNames...), sglangNames...),
			wantNoPrefixes:  notSGLang,
		},
		{
			name:            "blank_default_engine_label_default_gets_only_configured_families",
			sourceParams:    `{"families":["custom:extra"],"filterByQueryParam":true}`,
			extractorParams: blankDefaultEngine,
			labels:          map[string]string{metrics.DefaultEngineTypeLabelKey: metrics.DefaultEngineType},
			wantExactNames:  customExtraNames,
		},
		{
			name:            "blank_default_engine_missing_label_gets_only_configured_families",
			sourceParams:    `{"families":["custom:extra"],"filterByQueryParam":true}`,
			extractorParams: blankDefaultEngine,
			wantExactNames:  customExtraNames,
		},
		{
			name:            "blank_default_engine_empty_label_gets_only_configured_families",
			sourceParams:    `{"families":["custom:extra"],"filterByQueryParam":true}`,
			extractorParams: blankDefaultEngine,
			labels:          map[string]string{metrics.DefaultEngineTypeLabelKey: ""},
			wantExactNames:  customExtraNames,
		},
		{
			name:            "blank_default_engine_unknown_label_gets_only_configured_families",
			sourceParams:    `{"families":["custom:extra"],"filterByQueryParam":true}`,
			extractorParams: blankDefaultEngine,
			labels:          map[string]string{metrics.DefaultEngineTypeLabelKey: "mystery-engine"},
			wantExactNames:  customExtraNames,
		},
		{
			name:            "filter_by_query_param_false_sends_no_names",
			sourceParams:    `{"filterByQueryParam":false}`,
			labels:          map[string]string{metrics.DefaultEngineTypeLabelKey: "vllm"},
			wantNoNameQuery: true,
		},
		{
			name:            "opaque_extractor_without_families_sends_no_names",
			sourceParams:    `{"filterByQueryParam":true}`,
			extraExtractors: []fwkplugin.Plugin{opaqueExtractor{}},
			labels:          map[string]string{metrics.DefaultEngineTypeLabelKey: "vllm"},
			wantNoNameQuery: true,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			src, _ := newPipeline(t, tc.sourceParams, tc.extractorParams, tc.extraExtractors...)

			mu.Lock()
			queries = nil
			mu.Unlock()
			ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: u.Host, Labels: tc.labels}, nil)
			_, err := src.Poll(context.Background(), ep)
			require.NoError(t, err)

			mu.Lock()
			defer mu.Unlock()
			require.Len(t, queries, 1, "one filtered request per poll")
			got := queries[0]["name[]"]
			if tc.wantNoNameQuery {
				assert.Empty(t, got)
				return
			}
			if tc.wantExactNames != nil {
				assert.Equal(t, tc.wantExactNames, got)
			}
			for _, want := range tc.wantNames {
				assert.Contains(t, got, want)
			}
			for _, name := range got {
				for _, prefix := range tc.wantNoPrefixes {
					assert.False(t, strings.HasPrefix(name, prefix), "name %q belongs to another engine", name)
				}
			}
		})
	}
}

func TestMetricsDataSourceScopesNameQueryPerEndpointOnOneSource(t *testing.T) {
	var (
		mu      sync.Mutex
		queries []url.Values
	)
	u := newFilteringServer(t, slices.Concat(vllmExposition, sglangExposition), filterBySampleName, func(q url.Values) {
		mu.Lock()
		queries = append(queries, q)
		mu.Unlock()
	})
	src, _ := newPipeline(t, `{"filterByQueryParam":true}`, "")

	for _, engine := range []string{"vllm", "sglang"} {
		ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			MetricsHost: u.Host,
			Labels:      map[string]string{metrics.DefaultEngineTypeLabelKey: engine},
		}, nil)
		_, err := src.Poll(context.Background(), ep)
		require.NoError(t, err)
	}

	mu.Lock()
	defer mu.Unlock()
	require.Len(t, queries, 2, "one filtered request per poll")
	vllmGot, sglangGot := queries[0]["name[]"], queries[1]["name[]"]
	assert.Contains(t, vllmGot, "vllm:kv_cache_usage_perc")
	assert.NotContains(t, vllmGot, "sglang:token_usage")
	assert.Contains(t, sglangGot, "sglang:token_usage")
	assert.NotContains(t, sglangGot, "vllm:kv_cache_usage_perc")
	assert.NotEqual(t, vllmGot, sglangGot)
}

// scheduling holds the scheduling values an Extract call must write to an endpoint.
type scheduling struct {
	waiting, running int
	kv               float64
}

// extractScheduling runs the extractor on a polled payload and returns the endpoint's values.
func extractScheduling(t *testing.T, ext *metrics.Extractor, ep fwkdl.Endpoint, payload sourcemetrics.PrometheusMetricMap) scheduling {
	t.Helper()
	require.NoError(t, ext.Extract(context.Background(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: payload, Endpoint: ep}))
	m := ep.GetMetrics()
	return scheduling{waiting: m.WaitingQueueSize, running: m.RunningRequestsSize, kv: m.KVCacheUsagePercent}
}

// histogramFamilies are declared through the source's families list, so the parse keeps them.
const histogramSourceParams = `{"families":["vllm:iteration_tokens_total","vllm:e2e_request_latency_seconds","sglang:e2e_request_latency_seconds"],"filterByQueryParam":true}`

// A filtered scrape of either kind of Prometheus server returns every family the endpoint's
// engine reads, histograms included, and Extract fills the scheduling values from it.
func TestMetricsDataSourceFilteredScrapeFeedsExtractPerServerKind(t *testing.T) {
	servers := []struct {
		name   string
		filter func([]string) keepFunc
	}{
		{name: "prometheus_client_filters_by_sample_name", filter: filterBySampleName},
		{name: "client_golang_filters_by_family_name", filter: filterByFamilyName},
	}
	engines := []struct {
		engine       string
		exposition   []family
		wantFamilies []string
		want         scheduling
	}{
		{
			engine:     "vllm",
			exposition: vllmExposition,
			wantFamilies: []string{
				"vllm:cache_config_info", "vllm:e2e_request_latency_seconds", "vllm:iteration_tokens_total",
				"vllm:kv_cache_usage_perc", "vllm:kv_offload_total_bytes_total",
				"vllm:num_requests_running", "vllm:num_requests_waiting",
			},
			want: scheduling{waiting: 3, running: 5, kv: 0.25},
		},
		{
			engine:     "sglang",
			exposition: sglangExposition,
			wantFamilies: []string{
				"sglang:e2e_request_latency_seconds", "sglang:num_pages", "sglang:num_queue_reqs",
				"sglang:num_running_reqs", "sglang:page_size", "sglang:token_usage",
			},
			want: scheduling{waiting: 4, running: 7, kv: 0.5},
		},
	}
	for _, server := range servers {
		for _, e := range engines {
			t.Run(server.name+"_"+e.engine, func(t *testing.T) {
				var (
					mu       sync.Mutex
					requests []url.Values
				)
				u := newFilteringServer(t, e.exposition, server.filter, func(q url.Values) {
					mu.Lock()
					requests = append(requests, q)
					mu.Unlock()
				})
				src, ext := newPipeline(t, histogramSourceParams, "")
				ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
					MetricsHost: u.Host,
					Labels:      map[string]string{metrics.DefaultEngineTypeLabelKey: e.engine},
				}, nil)

				payload, err := src.Poll(context.Background(), ep)
				require.NoError(t, err)

				mu.Lock()
				require.Len(t, requests, 1, "the filtered answer is complete, so no unfiltered retry runs")
				assert.NotEmpty(t, requests[0]["name[]"])
				mu.Unlock()
				got := make([]string, 0, len(payload))
				for name := range payload {
					got = append(got, name)
				}
				slices.Sort(got)
				assert.Equal(t, e.wantFamilies, got)
				assert.Equal(t, e.want, extractScheduling(t, ext, ep, payload))
			})
		}
	}
}

// A filtered answer that lacks a scheduling family of the endpoint's engine is retried once
// unfiltered, and the base URL then stays unfiltered within the re-probe window.
func TestMetricsDataSourceRetriesUnfilteredWhenRequiredFamiliesMissing(t *testing.T) {
	byName := func(fams []family, names ...string) []family {
		var out []family
		for _, f := range fams {
			if slices.Contains(names, f.name) {
				out = append(out, f)
			}
		}
		return out
	}
	without := func(fams []family, name string) []family {
		return slices.DeleteFunc(slices.Clone(fams), func(f family) bool { return f.name == name })
	}
	vllmRequired := byName(vllmExposition, "vllm:num_requests_waiting", "vllm:num_requests_running", "vllm:kv_cache_usage_perc")
	// vllmComplete holds every family whose absence fails Extract.
	vllmComplete := byName(vllmExposition, "vllm:num_requests_waiting", "vllm:num_requests_running", "vllm:kv_cache_usage_perc", "vllm:cache_config_info")
	vllmLabels := map[string]string{metrics.DefaultEngineTypeLabelKey: "vllm"}
	sglangLabels := map[string]string{metrics.DefaultEngineTypeLabelKey: "sglang"}
	vllmWant := scheduling{waiting: 3, running: 5, kv: 0.25}
	sglangWant := scheduling{waiting: 4, running: 7, kv: 0.5}
	customPromptTokens := func(optional bool) string {
		return fmt.Sprintf(`{"engineConfigs":[{"name":"vllm","queuedRequestsSpec":"vllm:num_requests_waiting","runningRequestsSpec":"vllm:num_requests_running","kvUsageSpec":"vllm:kv_cache_usage_perc","customMetrics":[{"attributeKey":"custom.prompt_tokens","metricSpec":"vllm:prompt_tokens_total","optional":%t}]}]}`, optional)
	}
	tests := []struct {
		name      string
		extractor string
		labels    map[string]string
		filtered  []family
		full      []family
		wantRetry bool
		want      scheduling
	}{
		{
			name:      "vllm_answer_with_only_an_unrelated_histogram_is_retried_unfiltered",
			labels:    map[string]string{metrics.DefaultEngineTypeLabelKey: "vllm"},
			filtered:  byName(vllmExposition, "vllm:e2e_request_latency_seconds"),
			full:      vllmExposition,
			wantRetry: true,
			want:      scheduling{waiting: 3, running: 5, kv: 0.25},
		},
		{
			name:      "sglang_answer_holding_only_vllm_scheduling_families_is_retried_unfiltered",
			labels:    map[string]string{metrics.DefaultEngineTypeLabelKey: "sglang"},
			filtered:  slices.Concat(vllmRequired, byName(sglangExposition, "sglang:e2e_request_latency_seconds")),
			full:      sglangExposition,
			wantRetry: true,
			want:      scheduling{waiting: 4, running: 7, kv: 0.5},
		},
		{
			name:     "vllm_answer_with_every_scheduling_family_is_not_retried",
			labels:   map[string]string{metrics.DefaultEngineTypeLabelKey: "vllm"},
			filtered: vllmComplete,
			full:     vllmExposition,
			want:     scheduling{waiting: 3, running: 5, kv: 0.25},
		},
		{
			name:      "vllm_answer_missing_a_required_custom_metric_is_retried_unfiltered",
			extractor: customPromptTokens(false),
			labels:    map[string]string{metrics.DefaultEngineTypeLabelKey: "vllm"},
			filtered:  vllmRequired,
			full:      vllmExposition,
			wantRetry: true,
			want:      scheduling{waiting: 3, running: 5, kv: 0.25},
		},
		{
			name:      "vllm_answer_missing_an_optional_custom_metric_is_not_retried",
			extractor: customPromptTokens(true),
			labels:    map[string]string{metrics.DefaultEngineTypeLabelKey: "vllm"},
			filtered:  vllmRequired,
			full:      vllmExposition,
			want:      scheduling{waiting: 3, running: 5, kv: 0.25},
		},
		{
			name:     "unlabeled_endpoint_checks_the_default_engine_families",
			filtered: vllmComplete,
			full:     vllmExposition,
			want:     scheduling{waiting: 3, running: 5, kv: 0.25},
		},
		{name: "vllm_answer_missing_the_queue_alone_is_retried", labels: vllmLabels, filtered: without(vllmComplete, "vllm:num_requests_waiting"), full: vllmExposition, wantRetry: true, want: vllmWant},
		{name: "vllm_answer_missing_running_alone_is_retried", labels: vllmLabels, filtered: without(vllmComplete, "vllm:num_requests_running"), full: vllmExposition, wantRetry: true, want: vllmWant},
		{name: "vllm_answer_missing_kv_usage_alone_is_retried", labels: vllmLabels, filtered: without(vllmComplete, "vllm:kv_cache_usage_perc"), full: vllmExposition, wantRetry: true, want: vllmWant},
		{name: "vllm_answer_missing_cache_config_info_is_retried", labels: vllmLabels, filtered: without(vllmComplete, "vllm:cache_config_info"), full: vllmExposition, wantRetry: true, want: vllmWant},
		{name: "sglang_answer_missing_the_queue_alone_is_retried", labels: sglangLabels, filtered: without(sglangExposition, "sglang:num_queue_reqs"), full: sglangExposition, wantRetry: true, want: sglangWant},
		{name: "sglang_answer_missing_running_alone_is_retried", labels: sglangLabels, filtered: without(sglangExposition, "sglang:num_running_reqs"), full: sglangExposition, wantRetry: true, want: sglangWant},
		{name: "sglang_answer_missing_kv_usage_alone_is_retried", labels: sglangLabels, filtered: without(sglangExposition, "sglang:token_usage"), full: sglangExposition, wantRetry: true, want: sglangWant},
		{name: "sglang_answer_missing_page_size_is_retried", labels: sglangLabels, filtered: without(sglangExposition, "sglang:page_size"), full: sglangExposition, wantRetry: true, want: sglangWant},
		{name: "sglang_answer_missing_num_pages_is_retried", labels: sglangLabels, filtered: without(sglangExposition, "sglang:num_pages"), full: sglangExposition, wantRetry: true, want: sglangWant},
		{name: "sglang_answer_without_its_histogram_is_not_retried", labels: sglangLabels, filtered: without(sglangExposition, "sglang:e2e_request_latency_seconds"), full: sglangExposition, want: sglangWant},
		{name: "unlabeled_endpoint_missing_one_default_engine_family_is_retried", filtered: without(vllmComplete, "vllm:cache_config_info"), full: vllmExposition, wantRetry: true, want: vllmWant},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var (
				mu       sync.Mutex
				filtered []bool
			)
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				isFiltered := len(r.URL.Query()["name[]"]) > 0
				mu.Lock()
				filtered = append(filtered, isFiltered)
				mu.Unlock()
				body := tc.full
				if isFiltered {
					body = tc.filtered
				}
				_, _ = w.Write([]byte(render(body, nil)))
			}))
			defer srv.Close()
			u, err := url.Parse(srv.URL)
			require.NoError(t, err)
			src, ext := newPipeline(t, histogramSourceParams, tc.extractor)
			ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: u.Host, Labels: tc.labels}, nil)
			requests := func() []bool {
				mu.Lock()
				defer mu.Unlock()
				out := filtered
				filtered = nil
				return out
			}

			payload, err := src.Poll(context.Background(), ep)
			require.NoError(t, err)
			if tc.wantRetry {
				assert.Equal(t, []bool{true, false}, requests(), "filtered GET, then one unfiltered retry")
			} else {
				assert.Equal(t, []bool{true}, requests(), "the filtered answer is used")
			}
			assert.Equal(t, tc.want, extractScheduling(t, ext, ep, payload))

			_, err = src.Poll(context.Background(), ep)
			require.NoError(t, err)
			assert.Equal(t, []bool{!tc.wantRetry}, requests(), "next poll: one GET, unfiltered while the fallback is remembered")
		})
	}
}
