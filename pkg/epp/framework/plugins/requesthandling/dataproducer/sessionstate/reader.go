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

package sessionstate

import (
	"maps"
	"slices"

	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
)

// SessionReader exposes read-only joined views of session state across the
// session registry, the in-flight request ledger, and the prefix cache index.
type SessionReader interface {
	// Lookup returns a cloned snapshot of the session's SessionState without mutating
	// LastSeenAt or creating an entry.
	Lookup(identity string) (SessionState, bool)
	// InFlight joins the session's InFlightRequestIDs against the in-flight load
	// ledger to report live per-request, per-profile targets.
	InFlight(identity string) (SessionInFlightView, bool)
	// Residency joins the session's PromptBlockHashes against each endpoint in
	// VisitedEndpoints via the issuing prefix producer's non-promoting peek.
	Residency(identity string) (SessionResidencyView, bool)
}

// SessionInFlightRequest pairs one in-flight request ID with its currently
// live targets from the in-flight load ledger.
type SessionInFlightRequest struct {
	RequestID string
	Targets   []inflightload.RequestTargetLoad
}

// SessionInFlightView is the joined in-flight compute view for one session.
// TotalPromptTokens sums PromptTokens across live targets when FromLoadReader
// is true, and falls back to SessionState.InFlightTokens when no
// RequestLoadReader is registered on the plugin handle.
type SessionInFlightView struct {
	SessionID         string
	Requests          []SessionInFlightRequest
	TotalPromptTokens int64
	FromLoadReader    bool
}

// SessionResidencyView is the joined KV-cache residency view for one session
// across all endpoints it has visited.
type SessionResidencyView struct {
	SessionID           string
	Endpoints           []EndpointResidencyEstimate
	TotalResidentTokens int64
	FromPrefixPeeker    bool
}

// Lookup returns a cloned snapshot of the session's SessionState without creating a
// session or updating LastSeenAt.
func (p *Producer) Lookup(identity string) (SessionState, bool) {
	return p.registry.Lookup(identity)
}

// InFlight joins the session's tracked InFlightRequestIDs against the
// registered inflightload.RequestLoadReader. When no RequestLoadReader is
// present on the handle, it falls back to SessionState.InFlightTokens and
// returns the tracked request IDs with empty targets.
func (p *Producer) InFlight(identity string) (SessionInFlightView, bool) {
	state, ok := p.registry.Lookup(identity)
	if !ok {
		return SessionInFlightView{}, false
	}

	view := SessionInFlightView{SessionID: identity}
	loadReader := p.resolveLoadReader()
	if loadReader == nil {
		view.TotalPromptTokens = state.InFlightTokens
		if len(state.InFlightRequestIDs) > 0 {
			view.Requests = make([]SessionInFlightRequest, len(state.InFlightRequestIDs))
			for i, reqID := range state.InFlightRequestIDs {
				view.Requests[i] = SessionInFlightRequest{RequestID: reqID}
			}
		}
		return view, true
	}

	view.FromLoadReader = true
	if len(state.InFlightRequestIDs) == 0 {
		return view, true
	}
	view.Requests = make([]SessionInFlightRequest, 0, len(state.InFlightRequestIDs))
	for _, reqID := range state.InFlightRequestIDs {
		targets, live := loadReader.LookupRequest(reqID)
		if !live || len(targets) == 0 {
			continue
		}
		for i := range targets {
			view.TotalPromptTokens += targets[i].PromptTokens
		}
		view.Requests = append(view.Requests, SessionInFlightRequest{
			RequestID: reqID,
			Targets:   targets,
		})
	}
	return view, true
}

// Residency joins the session's opaque PromptBlockHashes against every endpoint
// in VisitedEndpoints using the issuing prefix producer's PrefixCachePeeker.
// When the issuing producer is absent, EstimateSessionEndpointResidency falls
// back to SessionState.ContextTokens on the session's bound endpoint.
func (p *Producer) Residency(identity string) (SessionResidencyView, bool) {
	state, ok := p.registry.Lookup(identity)
	if !ok {
		return SessionResidencyView{}, false
	}

	endpoints := state.VisitedEndpoints
	if len(endpoints) == 0 && state.Endpoint != "" {
		endpoints = []string{state.Endpoint}
	}

	view := SessionResidencyView{
		SessionID: identity,
		Endpoints: make([]EndpointResidencyEstimate, 0, len(endpoints)),
	}
	for _, epID := range endpoints {
		est := EstimateSessionEndpointResidency(state, epID, p.resolvePrefixPeeker)
		if est.FromPrefixPeeker {
			view.FromPrefixPeeker = true
		}
		view.TotalResidentTokens += est.ResidentTokens
		view.Endpoints = append(view.Endpoints, est)
	}
	return view, true
}

func (p *Producer) resolveLoadReader() inflightload.RequestLoadReader {
	if p.handle == nil {
		return nil
	}
	if plg := p.handle.Plugin(inflightload.InFlightLoadProducerType); plg != nil {
		if reader, ok := plg.(inflightload.RequestLoadReader); ok {
			return reader
		}
	}
	// Plugin iteration order is random, so several custom-named producers are
	// tried in name order.
	all := p.handle.GetAllPluginsWithNames()
	for _, name := range slices.Sorted(maps.Keys(all)) {
		if reader, ok := all[name].(inflightload.RequestLoadReader); ok {
			return reader
		}
	}
	return nil
}

func (p *Producer) resolvePrefixPeeker(producerName string) attrprefix.PrefixCachePeeker {
	if p.handle == nil || producerName == "" {
		return nil
	}
	plg := p.handle.Plugin(producerName)
	if plg == nil {
		return nil
	}
	peeker, _ := plg.(attrprefix.PrefixCachePeeker)
	return peeker
}
