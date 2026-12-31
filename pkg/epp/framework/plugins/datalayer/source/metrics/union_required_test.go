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
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	sourcehttp "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/http"
)

// engineExtractor is an EngineFamilyReader keyed by labelKey that requires reqByEngine[engine].
type engineExtractor struct {
	familyExtractor
	labelKey    string
	reqDefaults []string
	reqByEngine map[string][]string
}

func (e engineExtractor) EngineFamilies() (string, []string, map[string][]string) {
	return e.labelKey, e.families, nil
}

func (e engineExtractor) EngineRequiredFamilies() ([]string, map[string][]string) {
	return e.reqDefaults, e.reqByEngine
}

// Readers keyed by different labels share one union query, but a filtered answer that lacks a
// family the endpoint's engines require is still retried unfiltered.
func TestUnionModeRetriesPartialAnswerMissingRequiredFamily(t *testing.T) {
	readerA := engineExtractor{
		familyExtractor: familyExtractor{name: "a", families: []string{"a_queue", "a_other", "a_default"}},
		labelKey:        "key-a", reqDefaults: []string{"a_default"}, reqByEngine: map[string][]string{"vllm": {"a_queue"}},
	}
	readerB := engineExtractor{
		familyExtractor: familyExtractor{name: "b", families: []string{"b_queue", "b_default"}},
		labelKey:        "key-b", reqDefaults: []string{"b_default"}, reqByEngine: map[string][]string{"sglang": {"b_queue"}},
	}
	tests := []struct {
		name         string
		labels       map[string]string
		served       []string
		wantFiltered []bool
	}{
		{name: "missing_required_of_reader_a", labels: map[string]string{"key-a": "vllm"}, served: []string{"b_default", "b_queue", "a_other", "a_default"}, wantFiltered: []bool{true, false}},
		{name: "missing_required_of_reader_b", labels: map[string]string{"key-a": "vllm", "key-b": "sglang"}, served: []string{"a_queue", "a_default", "b_default"}, wantFiltered: []bool{true, false}},
		{name: "unresolved_label_requires_defaults", labels: nil, served: []string{"a_other", "b_default"}, wantFiltered: []bool{true, false}},
		{name: "all_required_present", labels: map[string]string{"key-a": "vllm", "key-b": "sglang"}, served: []string{"a_queue", "b_queue"}, wantFiltered: []bool{true}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			full := []string{"a_queue", "a_other", "a_default", "b_queue", "b_default"}
			assert.Equal(t, tc.wantFiltered, pollNameQueryPresence(t, tc.labels, tc.served, full, readerA, readerB), "name[] presence per request, in order")
		})
	}
}

// A reader that requests the same families for every engine can still require different
// families per engine; an endpoint's answer is checked against its own engine's requirement.
func TestRetriesAgainstPerEngineRequirementWithCommonFamilies(t *testing.T) {
	reader := engineExtractor{
		familyExtractor: familyExtractor{name: "r", families: []string{"vllm_queue", "sglang_queue"}},
		labelKey:        "engine", reqDefaults: []string{"vllm_queue"}, reqByEngine: map[string][]string{"sglang": {"sglang_queue"}},
	}
	tests := []struct {
		name         string
		labels       map[string]string
		served       []string
		wantFiltered []bool
	}{
		{name: "sglang_answer_missing_its_requirement", labels: map[string]string{"engine": "sglang"}, served: []string{"vllm_queue"}, wantFiltered: []bool{true, false}},
		{name: "sglang_answer_with_its_requirement", labels: map[string]string{"engine": "sglang"}, served: []string{"sglang_queue"}, wantFiltered: []bool{true}},
		{name: "default_answer_missing_its_requirement", labels: nil, served: []string{"sglang_queue"}, wantFiltered: []bool{true, false}},
		{name: "default_answer_with_its_requirement", labels: nil, served: []string{"vllm_queue"}, wantFiltered: []bool{true}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			full := []string{"vllm_queue", "sglang_queue"}
			assert.Equal(t, tc.wantFiltered, pollNameQueryPresence(t, tc.labels, tc.served, full, reader), "name[] presence per request, in order")
		})
	}
}

// pollNameQueryPresence polls once through a filtering source bound to readers and reports, per
// request, whether it carried a name[] query. Filtered requests get served, unfiltered ones full.
func pollNameQueryPresence(t *testing.T, labels map[string]string, served, full []string, readers ...fwkplugin.Plugin) []bool {
	t.Helper()
	var (
		mu       sync.Mutex
		filtered []bool
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hasNameQuery := len(r.URL.Query()["name[]"]) > 0
		mu.Lock()
		filtered = append(filtered, hasNameQuery)
		mu.Unlock()
		names := served
		if !hasNameQuery {
			names = full
		}
		for _, n := range names {
			_, _ = w.Write([]byte("# TYPE " + n + " gauge\n" + n + " 1\n"))
		}
	}))
	defer srv.Close()
	u, err := url.Parse(srv.URL)
	require.NoError(t, err)

	p, err := MetricsDataSourceFactory("m", fwkplugin.StrictDecoder(json.RawMessage(`{"filterByQueryParam":true}`)), nil)
	require.NoError(t, err)
	src := p.(*sourcehttp.HTTPDataSource[PrometheusMetricMap])
	for _, r := range readers {
		require.NoError(t, src.AppendExtractor(r))
	}

	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: u.Host, Labels: labels}, nil)
	_, err = src.Poll(context.Background(), ep)
	require.NoError(t, err)
	mu.Lock()
	defer mu.Unlock()
	return slices.Clone(filtered)
}

// A family required more than once, by one reader or by several, counts once, and counting
// allocates nothing.
func TestRequiredFamiliesCountedOnce(t *testing.T) {
	reader := func(labelKey string, required ...string) engineReader {
		return engineReader{labelKey: labelKey, all: []string{"x", "y"}, requiredDefaults: required}
	}
	tests := []struct {
		name      string
		readers   []engineReader
		labels    map[string]string
		served    []string
		wantFound int
		wantTotal int
	}{
		{name: "repeated_within_reader", readers: []engineReader{reader("k", "x", "x", "x", "y", "y")}, served: []string{"x"}, wantFound: 1, wantTotal: 2},
		{name: "repeated_across_readers", readers: []engineReader{reader("k", "x"), reader("k", "x")}, served: []string{"x"}, wantFound: 1, wantTotal: 1},
		{name: "union_repeated_across_readers", readers: []engineReader{reader("a", "x", "y"), reader("b", "x")}, served: []string{"x"}, wantFound: 1, wantTotal: 2},
		{name: "union_repeated_across_engines", readers: []engineReader{
			{labelKey: "a", requiredByEngine: map[string][]string{"vllm": {"x"}}},
			{labelKey: "b", requiredByEngine: map[string][]string{"sglang": {"x"}}},
		}, labels: map[string]string{"a": "vllm", "b": "sglang"}, served: []string{"x"}, wantFound: 1, wantTotal: 1},
		{name: "union_repeated_within_reader", readers: []engineReader{reader("a", "x", "x"), reader("b", "y")}, served: []string{"x", "y"}, wantFound: 2, wantTotal: 2},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			q := buildEngineQueries([]string{"x", "y"}, nil, tc.readers, 0)
			require.NotNil(t, q)
			m := PrometheusMetricMap{}
			for _, name := range tc.served {
				m[name] = nil
			}
			meta := &fwkdl.EndpointMetadata{Labels: tc.labels}
			found, total := q.requiredFound(meta, m)
			assert.Equal(t, tc.wantFound, found, "found")
			assert.Equal(t, tc.wantTotal, total, "total")
			assert.Zero(t, testing.AllocsPerRun(10, func() { q.requiredFound(meta, m) }), "allocations per count")
		})
	}
}
