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

// Filter selects endpoints whose IP or IP:port matches any value in the
// "test-epp-endpoint-selection" header. Values may be "IP" or "IP:port".
// If a port is provided, only an exact IP:port match is accepted.
func (f *HeaderBasedTestingFilter) Filter(_ context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	hv, ok := request.Headers[test.HeaderTestEppEndPointSelectionKey]
	if !ok || strings.TrimSpace(hv) == "" {
		return []fwksched.Endpoint{}
	}

	normalizeIP := func(s string) string { return strings.Trim(s, "[]") }

	// Build lookup maps:
	//   ip -> endpoints on that IP, in input order
	//   ip:port -> endpoints on that ip:port, in input order (only when endpoint GetPort() is non-empty)
	ipToEndpoints := make(map[string][]fwksched.Endpoint, len(endpoints))
	hpToEndpoints := make(map[string][]fwksched.Endpoint, len(endpoints))
	for _, e := range endpoints {
		if e == nil || e.GetMetadata() == nil {
			continue
		}
		ip := normalizeIP(strings.TrimSpace(e.GetMetadata().GetIPAddress()))
		if ip == "" {
			continue
		}
		ipToEndpoints[ip] = append(ipToEndpoints[ip], e)
		if port := strings.TrimSpace(e.GetMetadata().GetPort()); port != "" {
			hpToEndpoints[ip+":"+port] = append(hpToEndpoints[ip+":"+port], e)
		}
	}

	headerVals := strings.Split(hv, ",")
	filteredEndpoints := make([]fwksched.Endpoint, 0, len(headerVals))
	seen := make(map[fwksched.Endpoint]struct{}, len(headerVals))

	for _, raw := range headerVals {
		item := strings.TrimSpace(raw)
		if item == "" {
			continue
		}

		host := item
		port := ""
		if h, pt, err := net.SplitHostPort(item); err == nil {
			host, port = h, pt
		} else {
			host = normalizeIP(host) // bare IP, possibly bracketed IPv6
		}
		host = normalizeIP(host)

		var matched []fwksched.Endpoint
		if port != "" {
			// Require an exact ip:port match
			matched = hpToEndpoints[host+":"+port]
		} else {
			// IP-only selection
			matched = ipToEndpoints[host]
		}

		for _, endpoint := range matched {
			if _, dup := seen[endpoint]; !dup {
				seen[endpoint] = struct{}{}
				filteredEndpoints = append(filteredEndpoints, endpoint)
			}
		}
	}
	return filteredEndpoints
}
