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

package endpointpin

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

const pinHeader = "x-llm-d-pin-decode"

func newFilter(t *testing.T) fwksched.Filter {
	t.Helper()
	plugin, err := Factory("pin-decode", json.NewDecoder(strings.NewReader(`{"headerName": "`+pinHeader+`"}`)), nil)
	require.NoError(t, err)
	filter, ok := plugin.(fwksched.Filter)
	require.True(t, ok)
	return filter
}

func withPin(value string) *fwksched.InferenceRequest {
	return &fwksched.InferenceRequest{Headers: map[string]string{pinHeader: value}}
}

func endpoint(metadata *fwkdl.EndpointMetadata) fwksched.Endpoint {
	return fwksched.NewEndpoint(metadata, nil, nil)
}

func TestFilter(t *testing.T) {
	// Pod a serves a rank on each of two ports, pod b two ranks behind one port.
	a0 := endpoint(&fwkdl.EndpointMetadata{Name: "a-rank-0", Address: "10.0.0.1", Port: "8000"})
	a1 := endpoint(&fwkdl.EndpointMetadata{Name: "a-rank-1", Address: "10.0.0.1", Port: "8001", RankIndex: 1})
	b0 := endpoint(&fwkdl.EndpointMetadata{Name: "b-rank-0", Address: "10.0.0.2", Port: "8000", RankByHeader: true})
	b1 := endpoint(&fwkdl.EndpointMetadata{Name: "b-rank-1", Address: "10.0.0.2", Port: "8000", RankIndex: 1, RankByHeader: true})
	c := endpoint(&fwkdl.EndpointMetadata{Name: "c", Address: "10.0.0.3", Port: "8000"})
	v6a := endpoint(&fwkdl.EndpointMetadata{Name: "v6-a", Address: "fd00::1", Port: "8000"})
	v6b := endpoint(&fwkdl.EndpointMetadata{Name: "v6-b", Address: "fd00::1", Port: "8002"})
	noMetadata := endpoint(nil)
	all := []fwksched.Endpoint{a0, a1, b0, b1, c, v6a, v6b, noMetadata}

	tests := []struct {
		name    string
		request *fwksched.InferenceRequest
		want    []fwksched.Endpoint
	}{
		{name: "nil_request_keeps_every_candidate", request: nil, want: all},
		{name: "absent_header_keeps_every_candidate", request: &fwksched.InferenceRequest{Headers: map[string]string{}}, want: all},
		{name: "header_of_another_profile_keeps_every_candidate", request: &fwksched.InferenceRequest{Headers: map[string]string{"x-llm-d-pin-prefill": "10.0.0.3:8000"}}, want: all},
		{name: "empty_header_keeps_every_candidate", request: withPin(""), want: all},
		{name: "header_of_blank_entries_keeps_every_candidate", request: withPin(" , ,"), want: all},
		{name: "ip_keeps_every_endpoint_at_the_address", request: withPin("10.0.0.1"), want: []fwksched.Endpoint{a0, a1}},
		{name: "ip_port_keeps_the_endpoint_on_that_port", request: withPin("10.0.0.1:8001"), want: []fwksched.Endpoint{a1}},
		{name: "ip_port_keeps_every_rank_behind_the_port", request: withPin("10.0.0.2:8000"), want: []fwksched.Endpoint{b0, b1}},
		{name: "rank_keeps_one_rank_behind_the_port", request: withPin("10.0.0.2:8000/rank-1"), want: []fwksched.Endpoint{b1}},
		{name: "rank_does_not_name_an_endpoint_with_its_own_port", request: withPin("10.0.0.1:8001/rank-1"), want: []fwksched.Endpoint{}},
		{name: "bracketed_ipv6_with_port", request: withPin("[fd00::1]:8002"), want: []fwksched.Endpoint{v6b}},
		{name: "bracketed_ipv6_without_port", request: withPin("[fd00::1]"), want: []fwksched.Endpoint{v6a, v6b}},
		{name: "bare_ipv6_without_port", request: withPin("fd00::1"), want: []fwksched.Endpoint{v6a, v6b}},
		{name: "expanded_ipv6_spelling_matches", request: withPin("[FD00:0:0:0:0:0:0:1]:8000"), want: []fwksched.Endpoint{v6a}},
		{name: "several_entries_keep_candidate_order", request: withPin("10.0.0.3:8000, 10.0.0.2:8000/rank-0"), want: []fwksched.Endpoint{b0, c}},
		{name: "endpoint_named_by_several_entries_is_kept_once", request: withPin("10.0.0.2,10.0.0.2:8000,10.0.0.2:8000/rank-1"), want: []fwksched.Endpoint{b0, b1}},
		{name: "no_candidate_matches", request: withPin("10.0.0.9:8000"), want: []fwksched.Endpoint{}},
	}
	filter := newFilter(t)
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, filter.Filter(t.Context(), tt.request, all))
		})
	}
}

func TestFilterKeepsNoCandidateForAnInvalidEntry(t *testing.T) {
	candidates := []fwksched.Endpoint{
		endpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.2", Port: "8000", RankIndex: 1, RankByHeader: true}),
		endpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.3", Port: "8000"}),
	}
	tests := []struct {
		name  string
		value string
	}{
		{name: "not_an_address", value: "10.0.0.3:8000,pod-c"},
		{name: "port_out_of_range", value: "10.0.0.3:8000,10.0.0.2:80000"},
		{name: "rank_without_port", value: "10.0.0.3:8000,10.0.0.2/rank-1"},
		{name: "rank_not_a_number", value: "10.0.0.3:8000,10.0.0.2:8000/rank-one"},
		{name: "negative_rank", value: "10.0.0.3:8000,10.0.0.2:8000/rank--1"},
		{name: "empty_rank", value: "10.0.0.3:8000,10.0.0.2:8000/rank-"},
		{name: "unknown_suffix", value: "10.0.0.3:8000,10.0.0.2:8000/1"},
	}
	filter := newFilter(t)
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Empty(t, filter.Filter(t.Context(), withPin(tt.value), candidates))
		})
	}
}

func TestFactory(t *testing.T) {
	plugin, err := Factory("pin-decode", json.NewDecoder(strings.NewReader(`{"headerName": "X-LLM-D-Pin-Decode"}`)), nil)
	require.NoError(t, err)
	assert.Equal(t, FilterType, plugin.TypedName().Type)
	assert.Equal(t, "pin-decode", plugin.TypedName().Name)

	// EPP lowercases request header names, so the configured name matches in any case.
	filter, ok := plugin.(fwksched.Filter)
	require.True(t, ok)
	c := endpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.3", Port: "8000"})
	d := endpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.4", Port: "8000"})
	assert.Equal(t, []fwksched.Endpoint{d}, filter.Filter(t.Context(), withPin("10.0.0.4:8000"), []fwksched.Endpoint{c, d}))
}

func TestFactoryErrors(t *testing.T) {
	tests := []struct {
		name       string
		parameters *json.Decoder
		wantErr    string
	}{
		{name: "no_parameters", parameters: nil, wantErr: `headerName "" must start with "x-llm-d-pin-"`},
		{name: "no_header_name", parameters: json.NewDecoder(strings.NewReader(`{}`)), wantErr: `headerName "" must start with "x-llm-d-pin-"`},
		{name: "blank_header_name", parameters: json.NewDecoder(strings.NewReader(`{"headerName": " "}`)), wantErr: `headerName " " must start with "x-llm-d-pin-"`},
		{name: "header_without_the_prefix", parameters: json.NewDecoder(strings.NewReader(`{"headerName": "x-pin-decode"}`)), wantErr: `headerName "x-pin-decode" must start with "x-llm-d-pin-"`},
		{name: "prefix_alone", parameters: json.NewDecoder(strings.NewReader(`{"headerName": "x-llm-d-pin-"}`)), wantErr: `headerName "x-llm-d-pin-" must start with "x-llm-d-pin-" and name the pin after it`},
		{name: "malformed_parameters", parameters: json.NewDecoder(strings.NewReader(`{"headerName": 1}`)), wantErr: "failed to parse the parameters"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := Factory("pin", tt.parameters, nil)
			assert.ErrorContains(t, err, tt.wantErr)
		})
	}
}
