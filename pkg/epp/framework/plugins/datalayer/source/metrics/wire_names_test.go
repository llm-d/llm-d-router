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
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// prometheus_client's restricted registry matches name[] against exact sample names and
// client_golang against family names, so every declared name is sent with each sample suffix,
// and a name ending in a histogram/summary suffix also sends its parent family and every sample
// name of that parent.
func TestBuildNameQueryValuesExpandsSampleSuffixes(t *testing.T) {
	tests := []struct {
		name  string
		names []string
		want  []string
	}{
		{
			name:  "gauge_name_is_sent_as_is_plus_every_sample_suffix",
			names: []string{"g"},
			want:  []string{"g", "g_bucket", "g_count", "g_sum", "g_total"},
		},
		{
			name:  "total_named_histogram_gets_its_sample_names_and_total_is_never_stripped",
			names: []string{"vllm:iteration_tokens_total"},
			want: []string{
				"vllm:iteration_tokens_total", "vllm:iteration_tokens_total_bucket", "vllm:iteration_tokens_total_count",
				"vllm:iteration_tokens_total_sum", "vllm:iteration_tokens_total_total",
			},
		},
		{
			name:  "count_named_family_is_expanded_and_also_sends_its_parent_histogram_samples",
			names: []string{"batch_count"},
			want: []string{
				"batch", "batch_bucket", "batch_count", "batch_count_bucket", "batch_count_count", "batch_count_sum",
				"batch_count_total", "batch_sum",
			},
		},
		{
			name:  "sum_named_family_is_expanded_and_also_sends_its_parent_histogram_samples",
			names: []string{"total_sum"},
			want: []string{
				"total", "total_bucket", "total_count", "total_sum", "total_sum_bucket", "total_sum_count", "total_sum_sum",
				"total_sum_total",
			},
		},
		{
			name:  "sum_sample_name_sends_the_whole_histogram",
			names: []string{"request_latency_seconds_sum"},
			want: []string{
				"request_latency_seconds", "request_latency_seconds_bucket", "request_latency_seconds_count",
				"request_latency_seconds_sum", "request_latency_seconds_sum_bucket", "request_latency_seconds_sum_count",
				"request_latency_seconds_sum_sum", "request_latency_seconds_sum_total",
			},
		},
		{
			name:  "bucket_sample_name_sends_the_whole_histogram",
			names: []string{"h_bucket"},
			want:  []string{"h", "h_bucket", "h_bucket_bucket", "h_bucket_count", "h_bucket_sum", "h_bucket_total", "h_count", "h_sum"},
		},
		{
			name:  "duplicates_blanks_and_whitespace_collapse_to_one_sorted_set",
			names: []string{" b:x ", "", "  ", "b:x", "b:x"},
			want:  []string{"b:x", "b:x_bucket", "b:x_count", "b:x_sum", "b:x_total"},
		},
		{
			name:  "a_suffix_variant_also_declared_on_its_own_is_not_duplicated",
			names: []string{"g", "g_sum"},
			want:  []string{"g", "g_bucket", "g_count", "g_sum", "g_sum_bucket", "g_sum_count", "g_sum_sum", "g_sum_total", "g_total"},
		},
		{
			name:  "empty_input_yields_nil",
			names: nil,
			want:  nil,
		},
		{
			name:  "only_blank_input_yields_nil",
			names: []string{"", " "},
			want:  nil,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := buildNameQueryValues(tc.names)
			if tc.want == nil {
				assert.Nil(t, got)
				return
			}
			assert.Equal(t, tc.want, got["name[]"])
		})
	}
}

// namesWithEncodedLen returns distinct letter-only names, each starting with prefix, whose
// expanded name[] query encodes to exactly n bytes.
func namesWithEncodedLen(t *testing.T, prefix string, n int) []string {
	t.Helper()
	encLen := func(names []string) int { return len(buildNameQueryValues(names).Encode()) }
	for k := 1; k <= 10; k++ {
		names := make([]string, k)
		for i := range names {
			names[i] = prefix + string(rune('a'+i))
		}
		base := encLen(names)
		// Each extra letter on one name adds exactly 5 bytes, one per expanded sample name.
		if n < base || (n-base)%5 != 0 {
			continue
		}
		names[0] += strings.Repeat("x", (n-base)/5)
		require.Equal(t, n, encLen(names))
		return names
	}
	t.Fatalf("no name set encodes to %d bytes", n)
	return nil
}

// A request target larger than maxRequestTargetBytes risks an HTTP 431/414 from proxies, so that
// query is dropped and the endpoint is scraped unfiltered; queries within budget are kept.
func TestBuildEngineQueriesNameQuerySizeBudget(t *testing.T) {
	target := requestTargetBytes("/metrics", "http", "")
	budget := maxRequestTargetBytes - target
	small := []string{"small:gauge"}
	smallEnc := buildNameQueryValues(small).Encode()
	tests := []struct {
		name         string
		size         int
		engineReader bool
		wantFiltered bool
	}{
		{name: "defaults_query_at_budget_is_kept", size: budget, wantFiltered: true},
		{name: "defaults_query_over_budget_scrapes_unfiltered", size: budget + 1},
		{name: "engine_query_at_budget_is_kept", size: budget, engineReader: true, wantFiltered: true},
		{name: "engine_query_over_budget_scrapes_unfiltered", size: budget + 1, engineReader: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			big := namesWithEncodedLen(t, "big", tc.size)
			wantBig := ""
			if tc.wantFiltered {
				wantBig = buildNameQueryValues(big).Encode()
				require.Len(t, wantBig, tc.size)
			}
			if !tc.engineReader {
				q := buildEngineQueries(big, big, nil, target)
				require.NotNil(t, q)
				assert.Equal(t, wantBig, q.defaults.encoded)
				return
			}
			reader := engineReader{
				labelKey: "engine",
				all:      append(slices.Clone(big), small...),
				defaults: small,
				byEngine: map[string][]string{"big": big, "small": small},
			}
			q := buildEngineQueries(reader.all, nil, []engineReader{reader}, target)
			require.NotNil(t, q)
			assert.Equal(t, wantBig, q.byEngine["big"].encoded)
			assert.Equal(t, smallEnc, q.byEngine["small"].encoded, "an engine under budget stays filtered")
			assert.Equal(t, smallEnc, q.defaults.encoded)
		})
	}
}

// restrictLikePrometheusClient mimics prometheus_client's restricted registry: it keeps the
// sample lines whose exact sample name is in names, and the metadata of a family only when one
// of its samples is kept.
func restrictLikePrometheusClient(page string, names []string) string {
	keep := make(map[string]bool, len(names))
	for _, n := range names {
		keep[n] = true
	}
	var out, meta strings.Builder
	for _, line := range strings.SplitAfter(page, "\n") {
		if line == "" {
			continue
		}
		if strings.HasPrefix(line, "#") {
			meta.WriteString(line)
			continue
		}
		if name, _, _ := strings.Cut(strings.Fields(line)[0], "{"); keep[name] {
			out.WriteString(meta.String())
			meta.Reset()
			out.WriteString(line)
		}
	}
	return out.String()
}

// restrictLikeClientGolang mimics client_golang's promhttp: it keeps the families, metadata and
// samples, whose family name is in names.
func restrictLikeClientGolang(page string, names []string) string {
	var out strings.Builder
	keep := false
	for _, line := range strings.SplitAfter(page, "\n") {
		if fields := strings.Fields(line); len(fields) > 2 && fields[0] == "#" {
			keep = slices.Contains(names, fields[2])
		}
		if keep {
			out.WriteString(line)
		}
	}
	return out.String()
}

// A family declared by one histogram sample name must come back from servers that filter by
// exact sample name and by family name. The parser, built from the declared name as in
// production, keeps those samples as an untyped family of that name.
func TestNameQueryKeepsDeclaredHistogramSample(t *testing.T) {
	const page = "# HELP h latency\n# TYPE h histogram\n" +
		"h_bucket{le=\"1\"} 2\nh_bucket{le=\"+Inf\"} 3\nh_sum 4.5\nh_count 3\n"
	tests := []struct {
		selector string
		want     []float64
	}{
		{selector: "h_bucket", want: []float64{2, 3}},
		{selector: "h_sum", want: []float64{4.5}},
		{selector: "h_count", want: []float64{3}},
	}
	servers := []struct {
		name     string
		restrict func(page string, names []string) string
	}{
		{name: "prometheus_client", restrict: restrictLikePrometheusClient},
		{name: "client_golang", restrict: restrictLikeClientGolang},
	}
	for _, server := range servers {
		for _, tc := range tests {
			t.Run(server.name+"_"+tc.selector, func(t *testing.T) {
				body := server.restrict(page, buildNameQueryValues([]string{tc.selector})["name[]"])
				got, _, err := newFamilyFilter([]string{tc.selector}).parse(strings.NewReader(body), false)
				require.NoError(t, err)
				require.Contains(t, got, tc.selector, "served body:\n%s", body)
				var values []float64
				for _, m := range got[tc.selector].GetMetric() {
					values = append(values, m.GetUntyped().GetValue())
				}
				assert.Equal(t, tc.want, values, "served body:\n%s", body)
			})
		}
	}
}
