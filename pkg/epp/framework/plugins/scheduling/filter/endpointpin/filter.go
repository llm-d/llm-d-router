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

// Package endpointpin provides a filter that keeps the candidate endpoints a
// request header names, so that one scheduling profile can be pinned to known
// endpoints.
package endpointpin

import (
	"context"
	"encoding/json"
	"fmt"
	"net/netip"
	"strconv"
	"strings"

	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// FilterType is the type of the endpoint pin filter.
const FilterType = "endpoint-pin-filter"

// rankSeparator joins an address and a data-parallel rank in a header entry,
// in the form the KV-event index uses for a rank endpoint.
const rankSeparator = "/rank-"

type parameters struct {
	// HeaderName is the request header that names the endpoints to keep. It must
	// start with routing.EndpointPinHeaderPrefix.
	HeaderName string `json:"headerName"`
}

var _ fwksched.Filter = &Filter{}

// Factory creates an endpoint pin filter.
func Factory(name string, rawParameters *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	params := parameters{}
	if rawParameters != nil {
		if err := rawParameters.Decode(&params); err != nil {
			return nil, fmt.Errorf("failed to parse the parameters of the '%s' filter - %w", FilterType, err)
		}
	}
	headerName := strings.ToLower(strings.TrimSpace(params.HeaderName))
	if suffix, ok := strings.CutPrefix(headerName, routing.EndpointPinHeaderPrefix); !ok || suffix == "" {
		return nil, fmt.Errorf("invalid configuration for '%s' filter: headerName %q must start with %q and name the pin after it",
			FilterType, params.HeaderName, routing.EndpointPinHeaderPrefix)
	}
	if name == "" {
		name = FilterType
	}
	return &Filter{
		typedName:  fwkplugin.TypedName{Type: FilterType, Name: name},
		headerName: headerName,
	}, nil
}

// Filter keeps the candidate endpoints that its request header names.
type Filter struct {
	typedName  fwkplugin.TypedName
	headerName string
}

func (f *Filter) TypedName() fwkplugin.TypedName {
	return f.typedName
}

// Filter keeps every candidate when the header is absent or lists no entry.
// Otherwise it keeps the candidates that any entry names, in candidate order.
// An entry that does not parse keeps no candidate, so a mistyped pin fails the
// request instead of leaving it to the other entries.
func (f *Filter) Filter(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	if request == nil {
		return endpoints
	}
	value := request.Headers[f.headerName]
	if value == "" {
		return endpoints
	}
	pins, err := parsePins(value)
	if err != nil {
		log.FromContext(ctx).V(logutil.DEFAULT).Info("pin header does not parse, no candidate kept", "header", f.headerName, "error", err)
		return []fwksched.Endpoint{}
	}
	if len(pins) == 0 {
		return endpoints
	}
	kept := make([]fwksched.Endpoint, 0, len(pins))
	for _, endpoint := range endpoints {
		if metadata := endpoint.GetMetadata(); metadata != nil && pinned(pins, metadata) {
			kept = append(kept, endpoint)
		}
	}
	if len(kept) == 0 {
		log.FromContext(ctx).V(logutil.DEFAULT).Info("no candidate matches the pin", "header", f.headerName, "pin", value)
	}
	return kept
}

// pin is one header entry. An empty port matches every port, and a negative
// rank every rank.
type pin struct {
	addr netip.Addr
	port string
	rank int
}

func parsePins(value string) ([]pin, error) {
	entries := strings.Split(value, ",")
	pins := make([]pin, 0, len(entries))
	for _, entry := range entries {
		entry = strings.TrimSpace(entry)
		if entry == "" {
			continue
		}
		p, err := parsePin(entry)
		if err != nil {
			return nil, err
		}
		pins = append(pins, p)
	}
	return pins, nil
}

// parsePin parses "IP", "IP:port" or "IP:port/rank-N". IPv6 addresses are in
// brackets when a port follows, and may be in brackets without one.
func parsePin(entry string) (pin, error) {
	address, rankText, hasRank := strings.Cut(entry, rankSeparator)
	if addrPort, err := netip.ParseAddrPort(address); err == nil {
		p := pin{addr: addrPort.Addr(), port: strconv.Itoa(int(addrPort.Port())), rank: -1}
		if hasRank {
			rank, ok := routing.ParseDataParallelRank(rankText)
			if !ok {
				return pin{}, fmt.Errorf("entry %q has no valid rank after %q", entry, rankSeparator)
			}
			p.rank = rank
		}
		return p, nil
	}
	if hasRank {
		return pin{}, fmt.Errorf("entry %q names a rank without a port", entry)
	}
	if strings.HasPrefix(address, "[") && strings.HasSuffix(address, "]") {
		address = address[1 : len(address)-1]
	}
	addr, err := netip.ParseAddr(address)
	if err != nil {
		return pin{}, fmt.Errorf("entry %q is not an IP, IP:port or IP:port%sN", entry, rankSeparator)
	}
	return pin{addr: addr, rank: -1}, nil
}

// pinned reports whether an entry names the endpoint. A rank names one of the
// data-parallel ranks served behind a shared port; an endpoint with a port of
// its own is named by that port.
func pinned(pins []pin, metadata *fwkdl.EndpointMetadata) bool {
	addr, err := netip.ParseAddr(metadata.GetIPAddress())
	if err != nil {
		return false
	}
	for _, p := range pins {
		if p.addr != addr || (p.port != "" && p.port != metadata.GetPort()) {
			continue
		}
		if p.rank >= 0 && (!metadata.RankByHeader || metadata.RankIndex != p.rank) {
			continue
		}
		return true
	}
	return false
}
