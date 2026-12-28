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
	"sort"
	"strings"
	"testing"

	dto "github.com/prometheus/client_model/go"
	"google.golang.org/protobuf/proto"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	sourcehttp "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/http"
)

const familyFilterPage = `# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="m"} 3.0
vllm:num_requests_running{engine="1",model_name="m"} 0.0
# HELP vllm:num_requests_waiting Number of requests waiting to be processed.
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{engine="0",model_name="m"} 1.0
# HELP vllm:num_requests_waiting_by_reason Requests waiting, by reason.
# TYPE vllm:num_requests_waiting_by_reason gauge
vllm:num_requests_waiting_by_reason{engine="0",model_name="m",reason="capacity"} 1.0
# a free-form comment

# HELP vllm:prompt_tokens_total Number of prefill tokens processed.
# TYPE vllm:prompt_tokens_total counter
vllm:prompt_tokens_total{engine="0",model_name="m"} 1234.0
# HELP vllm:prompt_tokens_created Number of prefill tokens processed.
# TYPE vllm:prompt_tokens_created gauge
vllm:prompt_tokens_created{engine="0",model_name="m"} 1.7e+09
# HELP vllm:e2e_request_latency_seconds Histogram of e2e request latency in seconds.
# TYPE vllm:e2e_request_latency_seconds histogram
vllm:e2e_request_latency_seconds_bucket{engine="0",le="1.0",model_name="m"} 2.0
vllm:e2e_request_latency_seconds_bucket{engine="0",le="+Inf",model_name="m"} 5.0
vllm:e2e_request_latency_seconds_count{engine="0",model_name="m"} 5.0
vllm:e2e_request_latency_seconds_sum{engine="0",model_name="m"} 9.5
# HELP vllm:e2e_request_latency_seconds_created Histogram of e2e request latency in seconds.
# TYPE vllm:e2e_request_latency_seconds_created gauge
vllm:e2e_request_latency_seconds_created{engine="0",model_name="m"} 1.7e+09
# HELP vllm:cache_config_info Information of the LLMEngine CacheConfig
# TYPE vllm:cache_config_info gauge
vllm:cache_config_info{block_size="64",engine="0",num_gpu_blocks="5330"} 1.0`

func sortedKeys(m PrometheusMetricMap) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

func TestFamilyFilterParsesOnlyListedFamilies(t *testing.T) {
	// The page ends without a newline; the filter completes the last line, the plain parser needs it.
	full, err := parseMetrics(strings.NewReader(familyFilterPage + "\n"))
	if err != nil {
		t.Fatalf("parse full page: %v", err)
	}
	listed := []string{
		"vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:prompt_tokens_total",
		"vllm:e2e_request_latency_seconds", "vllm:cache_config_info", "vllm:not_exposed",
	}
	got, _, err := newFamilyFilter(listed).parse(strings.NewReader(familyFilterPage), false)
	if err != nil {
		t.Fatalf("parse filtered page: %v", err)
	}

	want := []string{
		"vllm:cache_config_info", "vllm:e2e_request_latency_seconds", "vllm:num_requests_running",
		"vllm:num_requests_waiting", "vllm:prompt_tokens_total",
	}
	if keys := sortedKeys(got); strings.Join(keys, ",") != strings.Join(want, ",") {
		t.Fatalf("families = %v, want %v", keys, want)
	}
	for _, name := range want {
		if !proto.Equal(got[name], full[name]) {
			t.Errorf("family %s differs from the unfiltered parse:\n got  %v\n want %v", name, got[name], full[name])
		}
	}
}

func TestFamilyFilterNamesCountersByTheirTotalFamily(t *testing.T) {
	page := "# HELP requests_total Requests served.\n# TYPE requests_total counter\nrequests_total 7\n" +
		"# HELP requests_created Requests served.\n# TYPE requests_created gauge\nrequests_created 1.7e+09\n"

	byBase, _, err := newFamilyFilter([]string{"requests"}).parse(strings.NewReader(page), false)
	if err != nil {
		t.Fatalf("parse by base name: %v", err)
	}
	if len(byBase) != 0 {
		t.Fatalf("base name kept %v, want nothing", sortedKeys(byBase))
	}

	byTotal, _, err := newFamilyFilter([]string{"requests_total"}).parse(strings.NewReader(page), false)
	if err != nil {
		t.Fatalf("parse by _total name: %v", err)
	}
	if keys := sortedKeys(byTotal); len(keys) != 1 || keys[0] != "requests_total" {
		t.Fatalf("families = %v, want [requests_total]", keys)
	}
	family := byTotal["requests_total"]
	if family.GetType() != dto.MetricType_COUNTER || family.GetMetric()[0].GetCounter().GetValue() != 7 {
		t.Fatalf("requests_total = %v, want counter 7", family)
	}
}

func TestFamilyFilterKeepsLinesLongerThanTheReadBuffer(t *testing.T) {
	long := strings.Repeat("x", 200*1024)
	page := "# TYPE vllm:cache_config_info gauge\n" +
		`vllm:cache_config_info{engine="0",note="` + long + `"} 1.0` + "\n" +
		"# TYPE vllm:other gauge\n" +
		`vllm:other{note="` + long + `"} 2.0` + "\n"

	got, _, err := newFamilyFilter([]string{"vllm:cache_config_info"}).parse(strings.NewReader(page), false)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if keys := sortedKeys(got); len(keys) != 1 || keys[0] != "vllm:cache_config_info" {
		t.Fatalf("families = %v, want [vllm:cache_config_info]", keys)
	}
	if v := got["vllm:cache_config_info"].GetMetric()[0].GetLabel()[1].GetValue(); v != long {
		t.Fatalf("long label value truncated to %d bytes", len(v))
	}
}

func TestFamilyFilterKeepsTabSeparatedMetadata(t *testing.T) {
	page := "# HELP\tselected\tSelected gauge\n# TYPE\tselected\tgauge\nselected 3\n"
	full, err := parseMetrics(strings.NewReader(page))
	if err != nil {
		t.Fatalf("parse full page: %v", err)
	}
	filtered, _, err := newFamilyFilter([]string{"selected"}).parse(strings.NewReader(page), false)
	if err != nil {
		t.Fatalf("parse filtered page: %v", err)
	}
	if !proto.Equal(full["selected"], filtered["selected"]) {
		t.Fatalf("selected family differs: full %v, filtered %v", full["selected"], filtered["selected"])
	}
}

func TestFamilyFilterDropsSeparateSuffixFamily(t *testing.T) {
	page := "# TYPE selected gauge\nselected 1\n# TYPE selected_total gauge\nselected_total 2\n"
	filtered, _, err := newFamilyFilter([]string{"selected"}).parse(strings.NewReader(page), false)
	if err != nil {
		t.Fatalf("parse filtered page: %v", err)
	}
	if keys := sortedKeys(filtered); len(keys) != 1 || keys[0] != "selected" {
		t.Fatalf("families = %v, want [selected]", keys)
	}
}

func TestMetricsDataSourceFactoryAcceptsFamilies(t *testing.T) {
	raw, err := json.Marshal(map[string]any{"families": []string{"vllm:num_requests_running"}})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := MetricsDataSourceFactory("metrics", json.NewDecoder(strings.NewReader(string(raw))), nil); err != nil {
		t.Fatalf("factory with families: %v", err)
	}
}

type familyExtractor struct {
	name     string
	families []string
}

func (e familyExtractor) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: e.name, Name: e.name}
}

func (familyExtractor) Extract(context.Context, fwkdl.PollInput[PrometheusMetricMap]) error {
	return nil
}

func (e familyExtractor) MetricFamilies() []string { return e.families }

const boundFamiliesPage = "# TYPE a gauge\na 1\n# TYPE b gauge\nb 2\n# TYPE c gauge\nc 3\n"

func TestMetricsDataSourceParsesFamiliesOfBoundExtractors(t *testing.T) {
	tests := []struct {
		name       string
		params     string
		extractors []fwkplugin.Plugin
		want       string
	}{
		{name: "no extractor", want: "a,b,c"},
		{name: "declared families are joined", extractors: []fwkplugin.Plugin{
			familyExtractor{"x", []string{"a"}}, familyExtractor{"y", []string{"b"}}}, want: "a,b"},
		{name: "an extractor without families keeps the whole response", extractors: []fwkplugin.Plugin{
			familyExtractor{"x", []string{"a"}}, noopExtractor{}, familyExtractor{"y", []string{"b"}}}, want: "a,b,c"},
		{name: "configured families join the declared ones", params: `{"families":["c"]}`, extractors: []fwkplugin.Plugin{
			familyExtractor{"x", []string{"a"}}}, want: "a,c"},
		{name: "configured families cover an extractor without families", params: `{"families":["c"]}`,
			extractors: []fwkplugin.Plugin{familyExtractor{"x", []string{"a"}}, noopExtractor{}}, want: "a,c"},
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(boundFamiliesPage))
	}))
	defer srv.Close()
	u, err := url.Parse(srv.URL)
	if err != nil {
		t.Fatal(err)
	}
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: u.Host}, nil)

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var params *json.Decoder
			if tc.params != "" {
				params = json.NewDecoder(strings.NewReader(tc.params))
			}
			p, err := MetricsDataSourceFactory("metrics", params, nil)
			if err != nil {
				t.Fatalf("factory: %v", err)
			}
			src := p.(*sourcehttp.HTTPDataSource[PrometheusMetricMap])
			for _, ext := range tc.extractors {
				if err := src.AppendExtractor(ext); err != nil {
					t.Fatalf("append %s: %v", ext.TypedName(), err)
				}
			}
			got, err := src.Poll(context.Background(), ep)
			if err != nil {
				t.Fatalf("poll: %v", err)
			}
			if keys := strings.Join(sortedKeys(got), ","); keys != tc.want {
				t.Fatalf("families = %s, want %s", keys, tc.want)
			}
		})
	}
}

func TestFamilyFilterReportsIgnoredNamesOnlyWhenChecked(t *testing.T) {
	page := "# TYPE kept gauge\nkept 1\n# TYPE extra gauge\nextra 2\n"
	tests := []struct {
		name         string
		checkIgnored bool
		want         bool
	}{
		{name: "checked_flags_an_unrequested_sample", checkIgnored: true, want: true},
		{name: "unchecked_skips_the_lookup", checkIgnored: false, want: false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			f := newFamilyFilter([]string{"kept"})
			f.requested = map[string]struct{}{"kept": {}}
			got, ignored, err := f.parse(strings.NewReader(page), tc.checkIgnored)
			if err != nil {
				t.Fatalf("parse: %v", err)
			}
			if ignored != tc.want {
				t.Errorf("ignored = %v, want %v", ignored, tc.want)
			}
			if keys := sortedKeys(got); strings.Join(keys, ",") != "kept" {
				t.Errorf("families = %v, want [kept]", keys)
			}
		})
	}
}
