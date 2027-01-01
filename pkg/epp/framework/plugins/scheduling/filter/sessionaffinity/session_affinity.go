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

package sessionaffinity

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	sessionutil "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/util/sessionaffinity"
)

const (
	// SessionAffinityType is the type of the SessionAffinity filter.
	SessionAffinityType = "session-affinity-filter"

	// StrategyEncodedEndpointHeader echoes the picked pod back to the client,
	// which resends it on subsequent requests.
	StrategyEncodedEndpointHeader = "encoded_endpoint_header"

	// StrategySessionID maps an opaque client-supplied session identifier,
	// sourced from a header or request attribute, to a pod.
	StrategySessionID = "session_id"
)

// parameters configures the SessionAffinity filter.
type parameters struct {
	// Strategy is StrategyEncodedEndpointHeader (the default) or
	// StrategySessionID. Only the config matching Strategy is used.
	Strategy                    string                                  `json:"strategy"`
	EncodedEndpointHeaderConfig sessionutil.EncodedEndpointHeaderConfig `json:"encodedEndpointHeaderConfig"`
	SessionIDConfig             sessionutil.SessionIDConfig             `json:"sessionIdConfig"`
	// ProfileName selects which pod of the SchedulingResult this instance pins.
	// When empty, the primary (decode) pod is used.
	ProfileName string `json:"profileName"`
}

func defaultParameters() parameters {
	return parameters{Strategy: StrategyEncodedEndpointHeader}
}

// applyDefaults fills the selected strategy's config with its defaults. Run
// after decode, before validate.
func (p *parameters) applyDefaults() {
	switch p.Strategy {
	case StrategyEncodedEndpointHeader:
		p.EncodedEndpointHeaderConfig.ApplyDefaults()
	case StrategySessionID:
		p.SessionIDConfig.ApplyDefaults()
	}
}

// validate dispatches to the selected strategy's config validator.
func (p *parameters) validate() error {
	switch p.Strategy {
	case StrategyEncodedEndpointHeader:
		return nil
	case StrategySessionID:
		return p.SessionIDConfig.Validate()
	default:
		return fmt.Errorf("strategy must be %q or %q, got %q", StrategyEncodedEndpointHeader, StrategySessionID, p.Strategy)
	}
}

// compile-time type assertion
var _ scheduling.Filter = &SessionAffinity{}
var _ fwkrh.ResponseHeaderProcessor = &SessionAffinity{}
var _ fwkrh.PreRequest = &SessionAffinity{}
var _ datalayer.Registrant = &SessionAffinity{}

// Factory defines the factory function for the SessionAffinity filter.
func Factory(name string, rawParameters *json.Decoder, handle plugin.Handle) (plugin.Plugin, error) {
	params := defaultParameters()
	if rawParameters != nil {
		if err := rawParameters.Decode(&params); err != nil {
			return nil, fmt.Errorf("failed to parse the parameters of the '%s' filter - %w", SessionAffinityType, err)
		}
	}
	params.applyDefaults()
	if err := params.validate(); err != nil {
		return nil, fmt.Errorf("invalid parameters of the '%s' filter - %w", SessionAffinityType, err)
	}
	if err := plugin.ValidateProfileName(handle, params.ProfileName); err != nil {
		return nil, fmt.Errorf("invalid profileName of the '%s' filter - %w", SessionAffinityType, err)
	}
	s, err := newStrategy(params, name, handle)
	if err != nil {
		return nil, fmt.Errorf("invalid parameters of the '%s' filter - %w", SessionAffinityType, err)
	}

	return &SessionAffinity{
		typedName: plugin.TypedName{Type: SessionAffinityType, Name: name},
		strategy:  s,
	}, nil
}

// NewSessionAffinity returns a filter using the encoded_endpoint_header algorithm.
// When sessionHeader is empty the default x-session-token header is used.
func NewSessionAffinity(name, sessionHeader, profileName string) *SessionAffinity {
	return &SessionAffinity{
		typedName: plugin.TypedName{Type: SessionAffinityType, Name: name},
		strategy: &encodedEndpointHeaderStrategy{
			sessionHeader: sessionutil.NormalizeHeader(sessionHeader),
			profileName:   profileName,
		},
	}
}

// strategy is the algorithm-specific behavior for session affinity: how a
// session's candidate set is filtered, how a fresh pick is recorded, and what
// (if anything) is written back to the client.
type strategy interface {
	// Consumes reports the request attributes the strategy reads, so the
	// plugin's declaration follows its configuration.
	Consumes() plugin.DataDependencies
	filter(ctx context.Context, request *scheduling.InferenceRequest, endpoints []scheduling.Endpoint) []scheduling.Endpoint
	preRequest(ctx context.Context, request *scheduling.InferenceRequest, schedulingResult *scheduling.SchedulingResult)
	responseHeader(ctx context.Context, request *scheduling.InferenceRequest, response *fwkrh.Response, targetPod *datalayer.EndpointMetadata)
}

func newStrategy(params parameters, name string, handle plugin.Handle) (strategy, error) {
	if params.Strategy == StrategySessionID {
		return newSessionIDHeaderStrategy(params, name, handle)
	}
	return newEncodedEndpointHeaderStrategy(params), nil
}

// SessionAffinity is a routing filter that pins subsequent requests in a
// session to the same pod the first request in the session was sent to, per
// whichever algorithm strategy implements.
type SessionAffinity struct {
	typedName plugin.TypedName
	strategy  strategy
}

// TypedName returns the typed name of the plugin.
func (s *SessionAffinity) TypedName() plugin.TypedName {
	return s.typedName
}

// Consumes reports the request attributes the configured strategy reads.
func (s *SessionAffinity) Consumes() plugin.DataDependencies {
	return s.strategy.Consumes()
}

// Filter returns the endpoint running the session when it is among the
// candidates, otherwise all candidate endpoints.
func (s *SessionAffinity) Filter(ctx context.Context, request *scheduling.InferenceRequest, endpoints []scheduling.Endpoint) []scheduling.Endpoint {
	return s.strategy.filter(ctx, request, endpoints)
}

// PreRequest records the picked pod for the session.
func (s *SessionAffinity) PreRequest(ctx context.Context, request *scheduling.InferenceRequest, schedulingResult *scheduling.SchedulingResult) error {
	s.strategy.preRequest(ctx, request, schedulingResult)
	return nil
}

// ResponseHeader sets the session header on the response sent to the client.
func (s *SessionAffinity) ResponseHeader(ctx context.Context, request *scheduling.InferenceRequest, response *fwkrh.Response, targetPod *datalayer.EndpointMetadata) {
	s.strategy.responseHeader(ctx, request, response, targetPod)
}

// RegisterDependencies registers the data layer dependencies of the configured
// strategy: the session_id strategy shares its bindings across EPP replicas.
func (s *SessionAffinity) RegisterDependencies(r datalayer.Registrar) error {
	if registrant, ok := s.strategy.(datalayer.Registrant); ok {
		return registrant.RegisterDependencies(r)
	}
	return nil
}
