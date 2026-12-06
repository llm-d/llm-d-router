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
	"encoding/json"
	"net"
	"strings"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/test"
)

const (
	// HeaderBasedTestingFilterType is the filter type that is used in plugins registry.
	HeaderBasedTestingFilterType = "header-based-testing-filter"
)

// compile-time type assertion
var _ fwksched.Filter = &HeaderBasedTestingFilter{}

// HeaderBasedTestingFilterFactory defines the factory function for HeaderBasedTestingFilter.
func HeaderBasedTestingFilterFactory(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	return NewHeaderBasedTestingFilter().WithName(name), nil
}

// NewHeaderBasedTestingFilter initializes a new HeaderBasedTestingFilter.
// This should only be used for testing purposes.
func NewHeaderBasedTestingFilter() *HeaderBasedTestingFilter {
	return &HeaderBasedTestingFilter{
		typedName: fwkplugin.TypedName{Type: HeaderBasedTestingFilterType, Name: HeaderBasedTestingFilterType},
	}
}

// HeaderBasedTestingFilter filters Endpoints based on an address specified in the "test-epp-endpoint-selection" request header.
type HeaderBasedTestingFilter struct {
	typedName fwkplugin.TypedName
}

// TypedName returns the type and name tuple of this plugin instance.
func (f *HeaderBasedTestingFilter) TypedName() fwkplugin.TypedName {
	return f.typedName
}

// WithName sets the name of the filter.
func (f *HeaderBasedTestingFilter) WithName(name string) *HeaderBasedTestingFilter {
	f.typedName.Name = name
	return f
}

// Filter selects the endpoints that the "test-epp-endpoint-selection" header
// names. An "IP" entry selects every endpoint at that IP, and an "IP:port"
// entry every endpoint at that IP and port, which includes every
// data-parallel rank served behind the port. Endpoints come back in the
// header's order, those of one entry in candidate order, and an endpoint that
// several entries select is returned once.
func (f *HeaderBasedTestingFilter) Filter(_ context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	hv, ok := request.Headers[test.HeaderTestEppEndPointSelectionKey]
	if !ok || strings.TrimSpace(hv) == "" {
		return []fwksched.Endpoint{}
	}

	normalizeIP := func(s string) string { return strings.Trim(s, "[]") }

	// Index the candidates by ip and by ip:port (the latter only when the
	// endpoint has a port). Several endpoints can share either key.
	byIP := make(map[string][]int, len(endpoints))
	byHostPort := make(map[string][]int, len(endpoints))
	for i, e := range endpoints {
		if e == nil || e.GetMetadata() == nil {
			continue
		}
		ip := normalizeIP(strings.TrimSpace(e.GetMetadata().GetIPAddress()))
		if ip == "" {
			continue
		}
		byIP[ip] = append(byIP[ip], i)
		if port := strings.TrimSpace(e.GetMetadata().GetPort()); port != "" {
			byHostPort[ip+":"+port] = append(byHostPort[ip+":"+port], i)
		}
	}

	filteredEndpoints := []fwksched.Endpoint{}
	selected := make([]bool, len(endpoints)) // de-dupe by endpoint
	for _, raw := range strings.Split(hv, ",") {
		item := strings.TrimSpace(raw)
		if item == "" {
			continue
		}

		host, port := item, ""
		if h, pt, err := net.SplitHostPort(item); err == nil {
			host, port = h, pt
		}
		host = normalizeIP(host) // bare IP, possibly bracketed IPv6

		matches := byIP[host]
		if port != "" {
			// Require an exact ip:port match
			matches = byHostPort[host+":"+port]
		}
		for _, i := range matches {
			if !selected[i] {
				selected[i] = true
				filteredEndpoints = append(filteredEndpoints, endpoints[i])
			}
		}
	}
	return filteredEndpoints
}
