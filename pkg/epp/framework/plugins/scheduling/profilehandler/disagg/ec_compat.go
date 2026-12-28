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

package disagg

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrcompat "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/compat"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	extcompat "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/compat"
)

// ECCompatFilterPluginType is the type of the filter that keeps candidates which can exchange
// encoder cache with the endpoints picked earlier in the cycle.
const ECCompatFilterPluginType = "ec-compat-filter"

// DefaultECCompatAttributeKey is the default name of the Compat attribute that holds the
// encoder-cache compatibility of an endpoint.
const DefaultECCompatAttributeKey = "ec-compat"

// ECCompatFilterParameters configures the ec-compat-filter.
type ECCompatFilterParameters struct {
	// CompatAttributeKey names the Compat attribute that holds the encoder-cache compatibility
	// of the endpoints. Defaults to ec-compat.
	CompatAttributeKey string `json:"compatAttributeKey,omitempty"`
	// CompatProducerName names the compat-extractor instance that writes the attribute and
	// tracks the endpoints that carry a key. Defaults to the instance named compat-extractor.
	CompatProducerName string `json:"compatProducerName,omitempty" pluginRef:""`
}

// withDefaults returns the parameters with the default attribute and extractor instance.
func (p ECCompatFilterParameters) withDefaults() ECCompatFilterParameters {
	if p.CompatAttributeKey == "" {
		p.CompatAttributeKey = DefaultECCompatAttributeKey
	}
	if p.CompatProducerName == "" {
		p.CompatProducerName = attrcompat.CompatExtractorType
	}
	return p
}

// ECCompatFilter keeps the candidates that can exchange encoder cache with the endpoints the
// disagg profile handler published for the profile: the candidates that can read the encoder
// cache of every encode pick, or the encode candidates whose encoder cache the published reader
// can read. Without published endpoints, as in a cycle without an encode stage, it keeps every
// candidate. When no endpoint in the pool carries a key it also keeps every candidate, so
// deployments without keys are not affected. Once any endpoint carries a key, an endpoint
// without one is incompatible with every other endpoint, and an empty result means no candidate
// can exchange encoder cache with the published endpoints.
type ECCompatFilter struct {
	typedName plugin.TypedName
	// dataKey is the Compat endpoint attribute the filter compares.
	dataKey plugin.DataKey
	// extractor tracks the endpoints of the pool that carry a key.
	extractor *extcompat.Extractor
}

var (
	_ scheduling.Filter     = &ECCompatFilter{}
	_ plugin.ConsumerPlugin = &ECCompatFilter{}
)

// ECCompatFilterConfigParser parses the parameters, so the loader can resolve the extractor
// reference before the factory runs.
func ECCompatFilterConfigParser(rawParameters *json.Decoder, _ plugin.Handle) (any, error) {
	params := ECCompatFilterParameters{}
	if rawParameters != nil {
		if err := rawParameters.Decode(&params); err != nil {
			return nil, fmt.Errorf("failed to parse %s plugin config: %w", ECCompatFilterPluginType, err)
		}
	}
	return params.withDefaults(), nil
}

// ECCompatFilterPluginFactory creates an ec-compat-filter.
func ECCompatFilterPluginFactory(name string, rawParameters *json.Decoder, handle plugin.Handle) (plugin.Plugin, error) {
	if handle == nil {
		return nil, errors.New("plugin handle is required")
	}
	parsed, err := ECCompatFilterConfigParser(rawParameters, handle)
	if err != nil {
		return nil, err
	}
	params := parsed.(ECCompatFilterParameters)
	extractor, ok := handle.Plugin(params.CompatProducerName).(*extcompat.Extractor)
	if !ok {
		return nil, fmt.Errorf("%s: plugin %s is not a %s", ECCompatFilterPluginType, params.CompatProducerName, attrcompat.CompatExtractorType)
	}
	return NewECCompatFilter(name, params, extractor), nil
}

// NewECCompatFilter returns an ec-compat-filter that reads the attribute and the keys in use
// from extractor. An empty name selects the plugin type.
func NewECCompatFilter(name string, params ECCompatFilterParameters, extractor *extcompat.Extractor) *ECCompatFilter {
	if name == "" {
		name = ECCompatFilterPluginType
	}
	params = params.withDefaults()
	return &ECCompatFilter{
		typedName: plugin.TypedName{Type: ECCompatFilterPluginType, Name: name},
		dataKey:   attrcompat.DataKey(params.CompatAttributeKey, params.CompatProducerName),
		extractor: extractor,
	}
}

// TypedName returns the typed name of the plugin.
func (f *ECCompatFilter) TypedName() plugin.TypedName {
	return f.typedName
}

// Consumes declares the Compat endpoint attribute as required, so a configuration without a
// compat-extractor that writes the attribute the filter reads is rejected. The endpoints published by the disagg
// profile handler are optional: they are absent in cycles without an encode stage.
func (f *ECCompatFilter) Consumes() plugin.DataDependencies {
	return plugin.DataDependencies{
		Required: map[plugin.DataKey]any{f.dataKey: attrcompat.Compat{}},
		Optional: map[plugin.DataKey]any{ECPeerAttributeKey: ECPeer{}},
	}
}

// Filter keeps the candidates that can exchange encoder cache with every published endpoint.
func (f *ECCompatFilter) Filter(_ context.Context, request *scheduling.InferenceRequest, endpoints []scheduling.Endpoint) []scheduling.Endpoint {
	if request == nil {
		return endpoints
	}
	peer, ok := scheduling.ReadRequestAttribute[ECPeer](request, ECPeerAttributeKey)
	if !ok || len(peer.Endpoints) == 0 || !f.extractor.KeysInUse(f.dataKey) {
		return endpoints
	}
	peers, candidates := f.compatOf(peer.Endpoints), f.compatOf(endpoints)
	kept := make([]scheduling.Endpoint, 0, len(endpoints))
	for i, ep := range endpoints {
		if compatible(candidates[i], peers, peer.Encoder) {
			kept = append(kept, ep)
		}
	}
	return kept
}

// compatOf returns the Compat attribute of each endpoint, nil for an endpoint without one.
func (f *ECCompatFilter) compatOf(endpoints []scheduling.Endpoint) []*attrcompat.Compat {
	compats := make([]*attrcompat.Compat, len(endpoints))
	for i, ep := range endpoints {
		// The filter only reads the attribute, so it does not need a clone.
		if value, ok := attrprefix.PeekAttribute(ep, f.dataKey); ok {
			compats[i], _ = value.(*attrcompat.Compat)
		}
	}
	return compats
}

// compatible reports whether a candidate can exchange encoder cache with every peer. The peers
// are the encode endpoints when peersEncode is true, and the reading endpoints otherwise.
func compatible(candidate *attrcompat.Compat, peers []*attrcompat.Compat, peersEncode bool) bool {
	for _, peer := range peers {
		reader, encoder := peer, candidate
		if peersEncode {
			reader, encoder = candidate, peer
		}
		if !reader.CanRead(encoder) {
			return false
		}
	}
	return true
}
