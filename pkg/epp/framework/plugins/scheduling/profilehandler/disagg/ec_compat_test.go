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
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrcompat "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/compat"
	extcompat "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/compat"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	"github.com/llm-d/llm-d-router/test/utils"
)

const ecKeyLabel = "llm-d.ai/ec-compat-key"

// defaultECKey is the Compat attribute the filter reads without parameters.
var defaultECKey = attrcompat.DataKey(DefaultECCompatAttributeKey, "")

// ecExtractor returns the compat-extractor instance name that writes attribute. With keyInPool,
// an endpoint of the pool carries the key label.
func ecExtractor(t *testing.T, name, attribute string, keyInPool bool) *extcompat.Extractor {
	t.Helper()
	p, err := extcompat.Factory(name, plugin.StrictDecoder(json.RawMessage(`{"keys":[{"attributeKey":"`+attribute+`","keyLabel":"`+ecKeyLabel+`"}]}`)), nil)
	require.NoError(t, err)
	extractor := p.(*extcompat.Extractor)
	if keyInPool {
		keyed := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID:     k8stypes.NamespacedName{Name: "keyed"},
			Labels: map[string]string{ecKeyLabel: "k1"},
		}, nil)
		require.NoError(t, extractor.Extract(context.Background(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: keyed}))
	}
	return extractor
}

// ecEndpoint returns an endpoint that carries the Compat attribute under key, with the given
// compatibility key and accepted keys.
func ecEndpoint(key plugin.DataKey, name, role, compatKey string, accepts ...string) scheduling.Endpoint {
	ep := kvEndpoint(name, role, "", nil)
	ep.Put(key, &attrcompat.Compat{Key: compatKey, Accepts: accepts})
	return ep
}

func TestECCompatFilter(t *testing.T) {
	encodeK1 := ecEndpoint(defaultECKey, "e-k1", bylabel.RoleEncode, "k1")
	encodeK2 := ecEndpoint(defaultECKey, "e-k2", bylabel.RoleEncode, "k2")
	encodeK3 := ecEndpoint(defaultECKey, "e-k3", bylabel.RoleEncode, "k3")
	encodeUnkeyed := ecEndpoint(defaultECKey, "e-unkeyed", bylabel.RoleEncode, "")
	encodeNoAttribute := kvEndpoint("e-no-attribute", bylabel.RoleEncode, "", nil)
	prefillK1 := ecEndpoint(defaultECKey, "p-k1", bylabel.RolePrefill, "k1")
	prefillK2 := ecEndpoint(defaultECKey, "p-k2", bylabel.RolePrefill, "k2")
	prefillK3AcceptsK1 := ecEndpoint(defaultECKey, "p-k3", bylabel.RolePrefill, "k3", "k1")
	prefillK1AcceptsK2 := ecEndpoint(defaultECKey, "p-k1-k2", bylabel.RolePrefill, "k1", "k2")
	prefillUnkeyed := ecEndpoint(defaultECKey, "p-unkeyed", bylabel.RolePrefill, "")
	prefillNoAttribute := kvEndpoint("p-no-attribute", bylabel.RolePrefill, "", nil)
	decodeK1AcceptsK3 := ecEndpoint(defaultECKey, "d-k1", bylabel.RoleDecode, "k1", "k3")

	tests := []struct {
		name       string
		keyInPool  bool
		peer       ECPeer
		candidates []scheduling.Endpoint
		want       []scheduling.Endpoint
	}{
		{
			name:       "readers_against_the_encode_pick",
			keyInPool:  true,
			peer:       ECPeer{Endpoints: []scheduling.Endpoint{encodeK1}, Encoder: true},
			candidates: []scheduling.Endpoint{prefillK1, prefillK2, prefillK3AcceptsK1, prefillUnkeyed, prefillNoAttribute},
			want:       []scheduling.Endpoint{prefillK1, prefillK3AcceptsK1},
		},
		{
			name:       "encoders_against_the_reader",
			keyInPool:  true,
			peer:       ECPeer{Endpoints: []scheduling.Endpoint{decodeK1AcceptsK3}},
			candidates: []scheduling.Endpoint{encodeK1, encodeK2, encodeK3, encodeUnkeyed, encodeNoAttribute},
			want:       []scheduling.Endpoint{encodeK1, encodeK3},
		},
		{
			name:       "accepted_key_of_the_encode_endpoint_is_not_an_approval",
			keyInPool:  true,
			peer:       ECPeer{Endpoints: []scheduling.Endpoint{ecEndpoint(defaultECKey, "e-k1-k2", bylabel.RoleEncode, "k1", "k2")}, Encoder: true},
			candidates: []scheduling.Endpoint{prefillK2},
			want:       []scheduling.Endpoint{},
		},
		{
			name:       "every_encode_pick_must_be_readable",
			keyInPool:  true,
			peer:       ECPeer{Endpoints: []scheduling.Endpoint{encodeK1, encodeK2}, Encoder: true},
			candidates: []scheduling.Endpoint{prefillK1, prefillK1AcceptsK2},
			want:       []scheduling.Endpoint{prefillK1AcceptsK2},
		},
		{
			name:       "unkeyed_peer_with_keyed_candidates",
			keyInPool:  true,
			peer:       ECPeer{Endpoints: []scheduling.Endpoint{encodeUnkeyed}, Encoder: true},
			candidates: []scheduling.Endpoint{prefillK1},
			want:       []scheduling.Endpoint{},
		},
		{
			name:       "peer_without_the_attribute_with_keyed_candidates",
			keyInPool:  true,
			peer:       ECPeer{Endpoints: []scheduling.Endpoint{encodeNoAttribute}, Encoder: true},
			candidates: []scheduling.Endpoint{prefillK1},
			want:       []scheduling.Endpoint{},
		},
		{
			name:       "unkeyed_endpoints_with_a_key_in_the_pool",
			keyInPool:  true,
			peer:       ECPeer{Endpoints: []scheduling.Endpoint{encodeUnkeyed}, Encoder: true},
			candidates: []scheduling.Endpoint{prefillUnkeyed, prefillNoAttribute},
			want:       []scheduling.Endpoint{},
		},
		{
			name:       "no_key_in_the_pool",
			peer:       ECPeer{Endpoints: []scheduling.Endpoint{encodeUnkeyed}, Encoder: true},
			candidates: []scheduling.Endpoint{prefillUnkeyed, prefillNoAttribute},
			want:       []scheduling.Endpoint{prefillUnkeyed, prefillNoAttribute},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := NewECCompatFilter("", ECCompatFilterParameters{}, ecExtractor(t, "", DefaultECCompatAttributeKey, tt.keyInPool))
			request := &scheduling.InferenceRequest{}
			request.PutAttribute(ECPeerAttributeKey, tt.peer)
			assert.Equal(t, tt.want, f.Filter(context.Background(), request, tt.candidates))
		})
	}
}

func TestECCompatFilterReadsTheNamedAttribute(t *testing.T) {
	const (
		attribute = "encoder"
		producer  = "labels"
	)
	named := attrcompat.DataKey(attribute, producer)
	f := NewECCompatFilter("", ECCompatFilterParameters{CompatAttributeKey: attribute, CompatProducerName: producer},
		ecExtractor(t, producer, attribute, true))
	request := &scheduling.InferenceRequest{}
	request.PutAttribute(ECPeerAttributeKey, ECPeer{
		Endpoints: []scheduling.Endpoint{ecEndpoint(named, "e-k1", bylabel.RoleEncode, "k1")},
		Encoder:   true,
	})
	sameKey := ecEndpoint(named, "p-k1", bylabel.RolePrefill, "k1")
	otherProducer := ecEndpoint(attrcompat.DataKey(attribute, ""), "p-other-producer", bylabel.RolePrefill, "k1")
	otherAttribute := ecEndpoint(attrcompat.DataKey(DefaultECCompatAttributeKey, producer), "p-other-attribute", bylabel.RolePrefill, "k1")

	got := f.Filter(context.Background(), request, []scheduling.Endpoint{sameKey, otherProducer, otherAttribute})

	assert.Equal(t, []scheduling.Endpoint{sameKey}, got)
}

func TestECCompatFilterWithoutPublishedEndpoints(t *testing.T) {
	f := NewECCompatFilter("", ECCompatFilterParameters{}, ecExtractor(t, "", DefaultECCompatAttributeKey, true))
	candidates := []scheduling.Endpoint{
		ecEndpoint(defaultECKey, "p-k1", bylabel.RolePrefill, "k1"),
		ecEndpoint(defaultECKey, "p-unkeyed", bylabel.RolePrefill, ""),
	}
	ctx := context.Background()

	assert.Equal(t, candidates, f.Filter(ctx, nil, candidates))
	request := &scheduling.InferenceRequest{}
	assert.Equal(t, candidates, f.Filter(ctx, request, candidates), "no encode stage in the cycle")
	request.PutAttribute(ECPeerAttributeKey, ECPeer{})
	assert.Equal(t, candidates, f.Filter(ctx, request, candidates), "the profile exchanges no encoder cache")
}

func TestECCompatFilterFactory(t *testing.T) {
	handle := utils.NewTestHandle(context.Background())
	handle.AddPlugin(attrcompat.CompatExtractorType, ecExtractor(t, "", DefaultECCompatAttributeKey, false))
	handle.AddPlugin("labels", ecExtractor(t, "labels", "encoder", false))
	handle.AddPlugin("not-an-extractor", &KVCompatFilter{})
	decode := func(raw string) *json.Decoder { return plugin.StrictDecoder(json.RawMessage(raw)) }

	p, err := ECCompatFilterPluginFactory("", nil, handle)
	require.NoError(t, err)
	f := p.(*ECCompatFilter)
	assert.Equal(t, plugin.TypedName{Type: ECCompatFilterPluginType, Name: ECCompatFilterPluginType}, f.TypedName())
	assert.Equal(t, map[plugin.DataKey]any{defaultECKey: attrcompat.Compat{}}, f.Consumes().Required)
	assert.Equal(t, map[plugin.DataKey]any{ECPeerAttributeKey: ECPeer{}}, f.Consumes().Optional)
	assert.Same(t, handle.Plugin(attrcompat.CompatExtractorType), f.extractor)

	p, err = ECCompatFilterPluginFactory("ec", decode(`{"compatAttributeKey":"encoder","compatProducerName":"labels"}`), handle)
	require.NoError(t, err)
	f = p.(*ECCompatFilter)
	assert.Equal(t, plugin.TypedName{Type: ECCompatFilterPluginType, Name: "ec"}, f.TypedName())
	assert.Equal(t, map[plugin.DataKey]any{attrcompat.DataKey("encoder", "labels"): attrcompat.Compat{}}, f.Consumes().Required)
	assert.Same(t, handle.Plugin("labels"), f.extractor)

	for name, raw := range map[string]string{
		"unknown_extractor": `{"compatProducerName":"nope"}`,
		"not_an_extractor":  `{"compatProducerName":"not-an-extractor"}`,
		"invalid_json":      `{"compatProducerName":`,
	} {
		t.Run(name, func(t *testing.T) {
			_, err := ECCompatFilterPluginFactory("ec", decode(raw), handle)
			assert.Error(t, err)
		})
	}
	_, err = ECCompatFilterPluginFactory("ec", nil, nil)
	assert.Error(t, err, "no handle")
}

// TestECCompatFilterConfigParser checks the extractor reference the loader reads to create the
// extractor before the filter.
func TestECCompatFilterConfigParser(t *testing.T) {
	parsed, err := ECCompatFilterConfigParser(nil, nil)
	require.NoError(t, err)
	assert.Equal(t, ECCompatFilterParameters{
		CompatAttributeKey: DefaultECCompatAttributeKey,
		CompatProducerName: attrcompat.CompatExtractorType,
	}, parsed)

	parsed, err = ECCompatFilterConfigParser(plugin.StrictDecoder(json.RawMessage(`{"compatAttributeKey":"encoder","compatProducerName":"labels"}`)), nil)
	require.NoError(t, err)
	assert.Equal(t, ECCompatFilterParameters{CompatAttributeKey: "encoder", CompatProducerName: "labels"}, parsed)
}
