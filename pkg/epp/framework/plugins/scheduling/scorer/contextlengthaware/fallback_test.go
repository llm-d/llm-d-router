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

package contextlengthaware

import (
	"encoding/json"
	"math"
	"testing"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
)

func fallbackPlugin(t *testing.T) *ContextLengthAware {
	t.Helper()
	plugin, err := Factory("fallback", fwkplugin.StrictDecoder(json.RawMessage(`{"enableFiltering":true,"escapeProbability":1}`)), nil)
	require.NoError(t, err)
	return plugin.(*ContextLengthAware)
}

func rangeEndpoint(name, rangeValue string) scheduling.Endpoint {
	var labels map[string]string
	if rangeValue != "" {
		labels = map[string]string{DefaultContextLengthLabel: rangeValue}
	}
	return createEndpoint(types.NamespacedName{Name: name}, "", labels)
}

func TestFallbackOnNoMatchSelection(t *testing.T) {
	for _, tc := range []struct {
		name   string
		ranges []string
		want   []int
	}{
		{"matching_range_preferred", []string{"0-128", "129-256", "257-512"}, []int{0}},
		{"only_longer_ranges", []string{"0-64", "129-256", "257-512"}, []int{1, 2}},
		{"no_downward_fallback", []string{"0-64", "65-99"}, nil},
		{"overlapping_matches_retained", []string{"0-128", "64-256", "257-512"}, []int{0, 1}},
		{"inclusive_upper_boundary", []string{"0-100", "101-200"}, []int{0}},
		{"inclusive_lower_boundary", []string{"0-99", "100-200"}, []int{1}},
		{"range_gap_uses_upward_fallback", []string{"0-99", "101-200"}, []int{1}},
		{"invalid_range_excluded_from_fallback", []string{"broken", "129-256"}, []int{1}},
		{"unlabeled_retained_with_match", []string{"", "0-128", "129-256"}, []int{0, 1}},
		{"unlabeled_generic_fallback", []string{"", "0-64", "129-256"}, []int{0, 2}},
		{"invalid_range_excluded_when_matched", []string{"broken", "0-128"}, []int{1}},
		{"single_point_range_match", []string{"100-100", "101-200"}, []int{0}},
		{"empty_candidates", nil, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			plugin := fallbackPlugin(t)
			endpoints := make([]scheduling.Endpoint, 0, len(tc.ranges))
			for i, value := range tc.ranges {
				endpoints = append(endpoints, rangeEndpoint(string(rune('a'+i)), value))
			}
			want := make([]scheduling.Endpoint, 0, len(tc.want))
			for _, i := range tc.want {
				want = append(want, endpoints[i])
			}
			got := plugin.Filter(t.Context(), createHundredTokenRequest(), endpoints)
			require.ElementsMatch(t, want, got)
		})
	}
}

func TestUpwardFallbackLabelVariants(t *testing.T) {
	for _, tc := range []struct {
		name     string
		metadata *fwkdl.EndpointMetadata
		generic  bool
	}{
		{"nil_metadata", nil, true},
		{"nil_labels", &fwkdl.EndpointMetadata{}, true},
		{"empty_labels", &fwkdl.EndpointMetadata{Labels: map[string]string{}}, true},
		{"unrelated_label", &fwkdl.EndpointMetadata{Labels: map[string]string{"example.com/other": "0-128"}}, true},
		{"empty_value", &fwkdl.EndpointMetadata{Labels: map[string]string{DefaultContextLengthLabel: ""}}, false},
		{"invalid_format", &fwkdl.EndpointMetadata{Labels: map[string]string{DefaultContextLengthLabel: "broken"}}, false},
		{"inverted_bounds", &fwkdl.EndpointMetadata{Labels: map[string]string{DefaultContextLengthLabel: "4096-0"}}, false},
		{"negative_bound", &fwkdl.EndpointMetadata{Labels: map[string]string{DefaultContextLengthLabel: "-1-4096"}}, false},
		{"non_integer", &fwkdl.EndpointMetadata{Labels: map[string]string{DefaultContextLengthLabel: "1.5-4096"}}, false},
		{"extra_separator", &fwkdl.EndpointMetadata{Labels: map[string]string{DefaultContextLengthLabel: "0-128-4096"}}, false},
		{"overflow", &fwkdl.EndpointMetadata{Labels: map[string]string{DefaultContextLengthLabel: "0-9223372036854775808"}}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			plugin := fallbackPlugin(t)
			candidate := scheduling.NewEndpoint(tc.metadata, nil, nil)
			longer := rangeEndpoint("longer", "129-256")
			want := []scheduling.Endpoint{longer}
			if tc.generic {
				want = append(want, candidate)
			}
			require.ElementsMatch(t, want, plugin.Filter(t.Context(), createPromptsRequest(100), []scheduling.Endpoint{candidate, longer}))
			matching := rangeEndpoint("matching", "0-128")
			wantMatch := []scheduling.Endpoint{matching}
			if tc.generic {
				wantMatch = append(wantMatch, candidate)
			}
			require.ElementsMatch(t, wantMatch, plugin.Filter(t.Context(), createPromptsRequest(100), []scheduling.Endpoint{candidate, longer, matching}))
		})
	}
}

func TestUpwardFallbackCustomLabel(t *testing.T) {
	const customLabel = "example.com/input-range"
	plugin, err := Factory("custom-range", fwkplugin.StrictDecoder(json.RawMessage(`{"enableFiltering":true,"escapeProbability":1,"label":"example.com/input-range"}`)), nil)
	require.NoError(t, err)
	first := createEndpoint(types.NamespacedName{Name: "first"}, "", map[string]string{customLabel: "129-256", DefaultContextLengthLabel: "0-128"})
	second := createEndpoint(types.NamespacedName{Name: "second"}, "", map[string]string{customLabel: "0-128", DefaultContextLengthLabel: "129-256"})
	filter := plugin.(*ContextLengthAware)
	require.Equal(t, []scheduling.Endpoint{second}, filter.Filter(t.Context(), createPromptsRequest(100), []scheduling.Endpoint{first, second}))
	require.Equal(t, []scheduling.Endpoint{first}, filter.Filter(t.Context(), createPromptsRequest(100), []scheduling.Endpoint{first}))
}

func TestUpwardFallbackWithReusableTokens(t *testing.T) {
	plugin, err := Factory("work-fallback", fwkplugin.StrictDecoder(json.RawMessage(`{"enableFiltering":true,"escapeProbability":1,"label":"llm-d.ai/prefill-work-range","reusableTokensProducerName":"p2p-source"}`)), nil)
	require.NoError(t, err)
	filter := plugin.(*ContextLengthAware)
	request := createPromptsRequest(10000)
	request.PutAttribute(attrprefix.ReusablePrefixTokensDataKey.WithNonEmptyProducerName(testReusableTokensProducerName), attrprefix.ReusablePrefixTokens(8000))
	short := createEndpoint(types.NamespacedName{Name: "short"}, "", map[string]string{testPrefillWorkRangeLabel: "0-2048"})
	longer := createEndpoint(types.NamespacedName{Name: "longer"}, "", map[string]string{testPrefillWorkRangeLabel: "2049-8192"})
	require.Equal(t, []scheduling.Endpoint{short}, filter.Filter(t.Context(), request, []scheduling.Endpoint{short, longer}))
	require.Greater(t, filter.Score(t.Context(), request, []scheduling.Endpoint{short})[short], 0.3)
	require.Equal(t, []scheduling.Endpoint{longer}, filter.Filter(t.Context(), request, []scheduling.Endpoint{longer}))
}

func TestEscapeProbability(t *testing.T) {
	endpoints := []scheduling.Endpoint{rangeEndpoint("longer", "129-256"), rangeEndpoint("longest", "257-512")}
	plugin, err := Factory("probability", fwkplugin.StrictDecoder(json.RawMessage(`{"enableFiltering":true,"escapeProbability":0}`)), nil)
	require.NoError(t, err)
	require.Empty(t, plugin.(*ContextLengthAware).Filter(t.Context(), createHundredTokenRequest(), endpoints))
}

func TestFractionalEscapeProbability(t *testing.T) {
	plugin, err := Factory("fractional", fwkplugin.StrictDecoder(json.RawMessage(`{"enableFiltering":true,"escapeProbability":0.25}`)), nil)
	require.NoError(t, err)
	filter := plugin.(*ContextLengthAware)
	request := createHundredTokenRequest()
	const n, p = 1000, 0.25
	generic := createEndpoint(types.NamespacedName{Name: "generic"}, "", nil)
	candidates := []scheduling.Endpoint{generic, rangeEndpoint("medium", "129-256"), rangeEndpoint("long", "257-512")}
	escaped := 0
	for range n {
		got := filter.Filter(t.Context(), request, candidates)
		require.Contains(t, got, generic)
		// A single draw per Filter call admits both longer endpoints together, so the
		// only possible lengths are 1 (not escaped) and 3 (escaped). Per-endpoint draws
		// could produce len 2.
		require.Contains(t, []int{1, 3}, len(got))
		if len(got) == 3 {
			escaped++
		}
	}
	require.InDelta(t, n*p, float64(escaped), 6*math.Sqrt(n*p*(1-p))+1)
}

func TestEscapeIncludesOutputCap(t *testing.T) {
	plugin, err := Factory("output-cap", fwkplugin.StrictDecoder(json.RawMessage(`{"enableFiltering":true,"escapeProbability":1,"includeMaxOutputTokens":true}`)), nil)
	require.NoError(t, err)
	request := createHundredTokenRequest()
	outputCap := int64(100)
	request.Body.MaxOutputTokens = &outputCap
	short := rangeEndpoint("short", "0-128")
	match := rangeEndpoint("match", "129-256")
	longer := rangeEndpoint("longer", "257-512")
	filter := plugin.(*ContextLengthAware)
	require.Equal(t, []scheduling.Endpoint{match}, filter.Filter(t.Context(), request, []scheduling.Endpoint{short, match, longer}))
	require.Equal(t, []scheduling.Endpoint{longer}, filter.Filter(t.Context(), request, []scheduling.Endpoint{short, longer}))
}
