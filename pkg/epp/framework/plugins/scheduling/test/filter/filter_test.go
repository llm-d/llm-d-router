/*
Copyright 2025 The Kubernetes Authors.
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

package filter

import (
	"context"
	"testing"

	"github.com/google/go-cmp/cmp"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/test"
)

func TestFilter(t *testing.T) {
	selection := func(v string) *fwksched.InferenceRequest {
		return &fwksched.InferenceRequest{Headers: map[string]string{test.HeaderTestEppEndPointSelectionKey: v}}
	}
	// Pod a serves a data-parallel rank on each of two ports, pod b two ranks behind one port.
	a0 := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: fwkdl.ID{Name: "a-rank-0"}, Address: "10.0.0.1", Port: "8000"}, nil, nil)
	a1 := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: fwkdl.ID{Name: "a-rank-1"}, Address: "10.0.0.1", Port: "8001", RankIndex: 1}, nil, nil)
	b0 := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: fwkdl.ID{Name: "b-rank-0"}, Address: "10.0.0.2", Port: "8000", RankByHeader: true}, nil, nil)
	b1 := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: fwkdl.ID{Name: "b-rank-1"}, Address: "10.0.0.2", Port: "8000", RankIndex: 1, RankByHeader: true}, nil, nil)
	ranks := []fwksched.Endpoint{a0, a1, b0, b1}
	v6a := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "fd00::1", Port: "3000"}, nil, nil)
	v6b := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "fd00::1", Port: "3002"}, nil, nil)

	tests := []struct {
		name   string
		req    *fwksched.InferenceRequest
		input  []fwksched.Endpoint
		output []fwksched.Endpoint
	}{
		{
			name: "header unset in request",
			req:  &fwksched.InferenceRequest{}, // Deliberately unset
			input: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "3000"}, nil, nil),
			},
			output: []fwksched.Endpoint{},
		},
		{
			name: "header set but no IP match",
			req:  &fwksched.InferenceRequest{Headers: map[string]string{test.HeaderTestEppEndPointSelectionKey: "10.0.0.99"}},
			input: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "3000"}, nil, nil),
			},
			output: []fwksched.Endpoint{},
		},
		{
			name: "IP-only header matches pod (port-agnostic)",
			req:  &fwksched.InferenceRequest{Headers: map[string]string{test.HeaderTestEppEndPointSelectionKey: "10.0.0.1"}},
			input: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "3002"}, nil, nil),
			},
			output: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "3002"}, nil, nil),
			},
		},
		{
			name: "IP:port header matches exact port",
			req:  &fwksched.InferenceRequest{Headers: map[string]string{test.HeaderTestEppEndPointSelectionKey: "10.0.0.1:3002"}},
			input: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "3000"}, nil, nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "3002"}, nil, nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.2", Port: "3002"}, nil, nil),
			},
			output: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "3002"}, nil, nil),
			},
		},
		{
			name: "IP:port header with non-matching port produces no match",
			req:  &fwksched.InferenceRequest{Headers: map[string]string{test.HeaderTestEppEndPointSelectionKey: "10.0.0.1:9999"}},
			input: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "3002"}, nil, nil),
			},
			output: []fwksched.Endpoint{},
		},
		{
			name: "multiple header values (IP and IP:port) produce multiple matches in order and deduped",
			req:  &fwksched.InferenceRequest{Headers: map[string]string{test.HeaderTestEppEndPointSelectionKey: "10.0.0.3:3004, 10.0.0.2, 10.0.0.3"}},
			input: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "3000"}, nil, nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.2", Port: "3002"}, nil, nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.3", Port: "3004"}, nil, nil),
			},
			output: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.3", Port: "3004"}, nil, nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.2", Port: "3002"}, nil, nil),
			},
		},
		{
			name: "ip_only_header_selects_every_endpoint_on_that_ip",
			req:  &fwksched.InferenceRequest{Headers: map[string]string{test.HeaderTestEppEndPointSelectionKey: "10.0.0.1"}},
			input: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "3000"}, nil, nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.2", Port: "3000"}, nil, nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "3001"}, nil, nil),
			},
			output: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "3000"}, nil, nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "3001"}, nil, nil),
			},
		},
		{
			name: "ip_port_values_for_two_ports_on_one_ip_select_both",
			req:  &fwksched.InferenceRequest{Headers: map[string]string{test.HeaderTestEppEndPointSelectionKey: "10.0.0.1:3001,10.0.0.1:3000"}},
			input: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "3000"}, nil, nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "3001"}, nil, nil),
			},
			output: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "3001"}, nil, nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "3000"}, nil, nil),
			},
		},
		{
			name: "ip_port_header_selects_every_rank_on_that_port",
			req:  &fwksched.InferenceRequest{Headers: map[string]string{test.HeaderTestEppEndPointSelectionKey: "10.0.0.1:3000"}},
			input: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "3000", RankIndex: 0, RankByHeader: true}, nil, nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "3000", RankIndex: 1, RankByHeader: true}, nil, nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "3001", RankIndex: 2, RankByHeader: true}, nil, nil),
			},
			output: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "3000", RankIndex: 0, RankByHeader: true}, nil, nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "3000", RankIndex: 1, RankByHeader: true}, nil, nil),
			},
		},
		{
			name: "IPv6 with brackets and port",
			req:  &fwksched.InferenceRequest{Headers: map[string]string{test.HeaderTestEppEndPointSelectionKey: "[fd00::1]:3002"}},
			input: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "fd00::1", Port: "3002"}, nil, nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "fd00::2", Port: "3002"}, nil, nil),
			},
			output: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "fd00::1", Port: "3002"}, nil, nil),
			},
		},
		{
			name: "IPv6 bare address (no port)",
			req:  &fwksched.InferenceRequest{Headers: map[string]string{test.HeaderTestEppEndPointSelectionKey: "fd00::2"}},
			input: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "fd00::1", Port: "3002"}, nil, nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "fd00::2", Port: "3004"}, nil, nil),
			},
			output: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "fd00::2", Port: "3004"}, nil, nil),
			},
		},
		{
			name:   "IP-only header selects every endpoint at the IP",
			req:    selection("10.0.0.1"),
			input:  ranks,
			output: []fwksched.Endpoint{a0, a1},
		},
		{
			name:   "IP:port entries for two ports of one IP select both",
			req:    selection("10.0.0.1:8001,10.0.0.1:8000"),
			input:  ranks,
			output: []fwksched.Endpoint{a1, a0},
		},
		{
			name:   "IP:port header selects every rank behind the port",
			req:    selection("10.0.0.2:8000"),
			input:  ranks,
			output: []fwksched.Endpoint{b0, b1},
		},
		{
			name:   "endpoint selected by several entries is returned once",
			req:    selection("10.0.0.2:8000, 10.0.0.1:8000, 10.0.0.2"),
			input:  ranks,
			output: []fwksched.Endpoint{b0, b1, a0},
		},
		{
			name:   "bracketed IPv6 without port selects every endpoint at the IP",
			req:    selection("[fd00::1]"),
			input:  []fwksched.Endpoint{v6a, v6b},
			output: []fwksched.Endpoint{v6a, v6b},
		},
		{
			name:   "header of blank entries selects none",
			req:    selection(" , "),
			input:  ranks,
			output: []fwksched.Endpoint{},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := NewHeaderBasedTestingFilter().Filter(context.Background(), tc.req, tc.input)
			if diff := cmp.Diff(tc.output, got, cmp.Comparer(fwksched.EndpointComparer)); diff != "" {
				t.Fatalf("Unexpected output (-want +got): %s", diff)
			}
		})
	}
}
