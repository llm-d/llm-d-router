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
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

func endpoint(ip, port string) fwksched.Endpoint {
	return fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: ip, Port: port}, nil, nil)
}

func TestScreen(t *testing.T) {
	p1 := endpoint("10.0.3.7", "8000")
	p1Rank1 := endpoint("10.0.3.7", "8001")
	p2 := endpoint("10.0.3.8", "8000")
	v6 := endpoint("fd00::7", "8000")
	mapped := endpoint("::ffff:10.0.3.7", "8000")
	mappedHex := endpoint("::FFFF:a00:307", "8000")
	expandedV6 := endpoint("FD00:0:0:0:0:0:0:7", "8000")
	dpRank0 := endpoint("10.0.3.9", "8000")
	dpRank1 := endpoint("10.0.3.9", "8000")
	noMetadata := fwksched.NewEndpoint(nil, nil, nil)
	all := []fwksched.Endpoint{p1, p1Rank1, p2, v6, noMetadata}

	tests := []struct {
		name      string
		request   *fwksched.InferenceRequest
		endpoints []fwksched.Endpoint
		want      []fwksched.Endpoint
	}{
		{name: "nil request keeps every endpoint", endpoints: all, want: all},
		{name: "no pin keeps every endpoint", request: &fwksched.InferenceRequest{Headers: map[string]string{}}, endpoints: all, want: all},
		{name: "pin keeps only the matching endpoint", request: pinned("10.0.3.7:8000"), endpoints: all, want: []fwksched.Endpoint{p1}},
		{name: "pin matches the port as well as the address", request: pinned("10.0.3.7:8001"), endpoints: all, want: []fwksched.Endpoint{p1Rank1}},
		{name: "pin matches a bracketed IPv6 address", request: pinned("[fd00::7]:8000"), endpoints: all, want: []fwksched.Endpoint{v6}},
		{name: "pin matches an upper-case IPv6 address", request: pinned("[FD00::7]:8000"), endpoints: all, want: []fwksched.Endpoint{v6}},
		{name: "pin matches an expanded IPv6 address", request: pinned("[fd00:0:0:0:0:0:0:7]:8000"), endpoints: all, want: []fwksched.Endpoint{v6}},
		{name: "mapped_pin_matches_ipv4_endpoint", request: pinned("[::ffff:10.0.3.7]:8000"), endpoints: all, want: []fwksched.Endpoint{p1}},
		{name: "hex_mapped_pin_matches_ipv4_endpoint", request: pinned("[::FFFF:a00:307]:8000"), endpoints: all, want: []fwksched.Endpoint{p1}},
		{name: "ipv4_pin_matches_mapped_endpoint", request: pinned("10.0.3.7:8000"), endpoints: []fwksched.Endpoint{mapped, p2}, want: []fwksched.Endpoint{mapped}},
		{name: "mapped_pin_matches_hex_mapped_endpoint", request: pinned("[::ffff:10.0.3.7]:8000"), endpoints: []fwksched.Endpoint{mappedHex, p2}, want: []fwksched.Endpoint{mappedHex}},
		{name: "mapped_pin_matches_both_endpoint_forms", request: pinned("[::ffff:10.0.3.7]:8000"), endpoints: []fwksched.Endpoint{p1, mapped, p2}, want: []fwksched.Endpoint{p1, mapped}},
		{name: "zoned_mapped_pin_keeps_nothing", request: pinned("[::ffff:10.0.3.7%eth0]:8000"), endpoints: all, want: nil},
		{name: "ipv6_pin_matches_expanded_endpoint", request: pinned("[fd00::7]:8000"), endpoints: []fwksched.Endpoint{expandedV6, p2}, want: []fwksched.Endpoint{expandedV6}},
		{name: "ipv4_compatible_pin_keeps_nothing", request: pinned("[::10.0.3.7]:8000"), endpoints: all, want: nil},
		{name: "endpoint without metadata is skipped", request: pinned("10.0.3.8:8000"), endpoints: []fwksched.Endpoint{noMetadata, p2}, want: []fwksched.Endpoint{p2}},
		{name: "pin to a missing endpoint keeps nothing", request: pinned("10.0.9.9:8000"), endpoints: all, want: nil},
		{name: "pin with no candidates keeps nothing", request: pinned("10.0.3.7:8000"), endpoints: nil, want: nil},
		{name: "pin keeps every data-parallel rank behind the address", request: pinned("10.0.3.9:8000"), endpoints: []fwksched.Endpoint{p1, dpRank0, dpRank1}, want: []fwksched.Endpoint{dpRank0, dpRank1}},
		{name: "address without port does not match", request: pinned("10.0.3.7"), endpoints: all, want: nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := New().Screen(context.Background(), tt.request, tt.endpoints)
			assert.Equal(t, tt.want, got)
		})
	}
}

func pinned(pin string) *fwksched.InferenceRequest {
	return &fwksched.InferenceRequest{Headers: map[string]string{routing.EndpointPinHeader: pin}}
}

func TestFactory(t *testing.T) {
	p, err := Factory("my-pin", nil, nil)
	require.NoError(t, err)
	assert.Equal(t, PluginType, p.TypedName().Type)
	assert.Equal(t, "my-pin", p.TypedName().Name)
}
