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

package compat

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrcompat "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/compat"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
)

// captureRegistrar collects PendingRegistrations for test inspection.
type captureRegistrar struct {
	regs []fwkdl.PendingRegistration
}

func (r *captureRegistrar) Register(reg fwkdl.PendingRegistration) error {
	r.regs = append(r.regs, reg)
	return nil
}

const (
	ecAttribute    = "ec-compat"
	ecKeyLabel     = "llm-d.ai/ec-compat-key"
	ecAcceptPrefix = "accept.ec-compat.llm-d.ai/"
	kvAttribute    = "kv-compat"
	kvKeyLabel     = "llm-d.ai/kv-compat-key"
	kvAcceptPrefix = "accept.kv-compat.llm-d.ai/"

	ecKey = `{"attributeKey":"` + ecAttribute + `","keyLabel":"` + ecKeyLabel + `","acceptLabelPrefix":"` + ecAcceptPrefix + `"}`
	kvKey = `{"attributeKey":"` + kvAttribute + `","keyLabel":"` + kvKeyLabel + `","acceptLabelPrefix":"` + kvAcceptPrefix + `"}`
	// ecParameters configures the encoder-cache key only.
	ecParameters = `{"keys":[` + ecKey + `]}`
	// ecAndKVParameters configures the encoder-cache key and the KV-cache key.
	ecAndKVParameters = `{"keys":[` + ecKey + `,` + kvKey + `]}`
)

func newExtractor(t *testing.T, name, rawParameters string) *Extractor {
	t.Helper()
	p, err := Factory(name, fwkplugin.StrictDecoder(json.RawMessage(rawParameters)), nil)
	require.NoError(t, err)
	return p.(*Extractor)
}

func newEndpoint(labels map[string]string) fwkdl.Endpoint {
	return newNamedEndpoint("pod", labels)
}

func newNamedEndpoint(name string, labels map[string]string) fwkdl.Endpoint {
	return fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:     types.NamespacedName{Name: name, Namespace: "default"},
		Labels: labels,
	}, nil)
}

// extracted returns the Compat attributes of ep by attribute key, after e handled an add or
// update event for it.
func extracted(t *testing.T, e *Extractor, ep fwkdl.Endpoint) map[string]*attrcompat.Compat {
	t.Helper()
	require.NoError(t, e.Extract(context.Background(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
	return readCompats(e, ep)
}

func readCompats(e *Extractor, ep fwkdl.Endpoint) map[string]*attrcompat.Compat {
	got := map[string]*attrcompat.Compat{}
	for _, attribute := range []string{ecAttribute, kvAttribute} {
		key := attrcompat.DataKey(attribute, e.TypedName().Name)
		if c, ok := fwkdl.ReadAttribute[*attrcompat.Compat](ep.GetAttributes(), key); ok {
			got[attribute] = c
		}
	}
	return got
}

func TestExtract(t *testing.T) {
	tests := []struct {
		name       string
		parameters string
		labels     map[string]string
		want       map[string]*attrcompat.Compat
	}{
		{
			name:       "key_from_the_key_label",
			parameters: ecParameters,
			labels:     map[string]string{ecKeyLabel: "k1"},
			want:       map[string]*attrcompat.Compat{ecAttribute: {Key: "k1"}},
		},
		{
			name:       "accepted_keys_are_sorted",
			parameters: ecParameters,
			labels: map[string]string{
				ecKeyLabel:            "k1",
				ecAcceptPrefix + "k5": "true",
				ecAcceptPrefix + "k3": "true",
				ecAcceptPrefix + "k6": "true",
				ecAcceptPrefix + "k2": "true",
				ecAcceptPrefix + "k4": "true",
			},
			want: map[string]*attrcompat.Compat{ecAttribute: {Key: "k1", Accepts: []string{"k2", "k3", "k4", "k5", "k6"}}},
		},
		{
			name:       "accept_label_with_another_value_is_ignored",
			parameters: ecParameters,
			labels:     map[string]string{ecKeyLabel: "k1", ecAcceptPrefix + "k2": "false"},
			want:       map[string]*attrcompat.Compat{ecAttribute: {Key: "k1"}},
		},
		{
			name:       "accept_label_without_a_key_is_ignored",
			parameters: ecParameters,
			labels:     map[string]string{ecKeyLabel: "k1", ecAcceptPrefix: "true"},
			want:       map[string]*attrcompat.Compat{ecAttribute: {Key: "k1"}},
		},
		{
			name:       "no_accept_label_prefix",
			parameters: `{"keys":[{"attributeKey":"` + ecAttribute + `","keyLabel":"` + ecKeyLabel + `"}]}`,
			labels:     map[string]string{ecKeyLabel: "k1", ecAcceptPrefix + "k2": "true"},
			want:       map[string]*attrcompat.Compat{ecAttribute: {Key: "k1"}},
		},
		{
			name:       "two_keys_each_from_its_own_labels",
			parameters: ecAndKVParameters,
			labels: map[string]string{
				ecKeyLabel:            "e1",
				ecAcceptPrefix + "e2": "true",
				kvKeyLabel:            "v1",
				kvAcceptPrefix + "v2": "true",
			},
			want: map[string]*attrcompat.Compat{
				ecAttribute: {Key: "e1", Accepts: []string{"e2"}},
				kvAttribute: {Key: "v1", Accepts: []string{"v2"}},
			},
		},
		{
			name:       "two_keys_one_label_absent",
			parameters: ecAndKVParameters,
			labels:     map[string]string{kvKeyLabel: "v1"},
			want:       map[string]*attrcompat.Compat{ecAttribute: {}, kvAttribute: {Key: "v1"}},
		},
		{
			name:       "endpoint_without_labels",
			parameters: ecParameters,
			labels:     nil,
			want:       map[string]*attrcompat.Compat{ecAttribute: {}},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			e := newExtractor(t, "", tt.parameters)

			assert.Equal(t, tt.want, extracted(t, e, newEndpoint(tt.labels)))
		})
	}
}

func TestExtractUpdateReplacesTheAttribute(t *testing.T) {
	e := newExtractor(t, "", ecParameters)
	ep := newEndpoint(map[string]string{ecKeyLabel: "k1", ecAcceptPrefix + "k2": "true"})
	require.Equal(t, map[string]*attrcompat.Compat{ecAttribute: {Key: "k1", Accepts: []string{"k2"}}}, extracted(t, e, ep))

	ep.UpdateMetadata(&fwkdl.EndpointMetadata{ID: ep.GetMetadata().ID})

	assert.Equal(t, map[string]*attrcompat.Compat{ecAttribute: {}}, extracted(t, e, ep),
		"removed labels clear the key and the accepted keys")
}

func TestExtractWritesNothing(t *testing.T) {
	e := newExtractor(t, "", ecParameters)
	ctx := context.Background()

	ep := newEndpoint(map[string]string{ecKeyLabel: "k1"})
	require.NoError(t, e.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: ep}))
	assert.Empty(t, readCompats(e, ep), "delete event")

	require.NoError(t, e.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate}), "event without an endpoint")
}

// TestKeysInUse sends a sequence of endpoint events to one extractor and checks, after each
// event, whether a key of each attribute is in use.
func TestKeysInUse(t *testing.T) {
	e := newExtractor(t, "", ecAndKVParameters)
	ecData, kvData := attrcompat.DataKey(ecAttribute, ""), attrcompat.DataKey(kvAttribute, "")
	require.False(t, e.KeysInUse(ecData), "no endpoint")

	steps := []struct {
		name      string
		eventType fwkdl.EventType
		pod       string
		labels    map[string]string
		wantEC    bool
		wantKV    bool
	}{
		{name: "pod without a key", pod: "a"},
		{name: "pod with the encoder-cache key", pod: "b", labels: map[string]string{ecKeyLabel: "k1"}, wantEC: true},
		{name: "update of the same pod", pod: "b", labels: map[string]string{ecKeyLabel: "k1"}, wantEC: true},
		{name: "second pod with the encoder-cache key", pod: "c", labels: map[string]string{ecKeyLabel: "k2"}, wantEC: true},
		{name: "first pod loses the label", pod: "b", wantEC: true},
		{name: "second pod is deleted", eventType: fwkdl.EventDelete, pod: "c", labels: map[string]string{ecKeyLabel: "k2"}},
		{name: "pod with the KV-cache key", pod: "a", labels: map[string]string{kvKeyLabel: "v1"}, wantKV: true},
		{name: "delete of a pod without a key", eventType: fwkdl.EventDelete, pod: "b", wantKV: true},
		{name: "last pod with a key is deleted", eventType: fwkdl.EventDelete, pod: "a", labels: map[string]string{kvKeyLabel: "v1"}},
	}
	for _, step := range steps {
		require.NoError(t, e.Extract(context.Background(), fwkdl.EndpointEvent{Type: step.eventType, Endpoint: newNamedEndpoint(step.pod, step.labels)}))
		assert.Equal(t, step.wantEC, e.KeysInUse(ecData), step.name)
		assert.Equal(t, step.wantKV, e.KeysInUse(kvData), step.name)
	}
}

func TestKeysInUseOfAnotherAttribute(t *testing.T) {
	e := newExtractor(t, "", ecParameters)
	extracted(t, e, newEndpoint(map[string]string{ecKeyLabel: "k1", kvKeyLabel: "v1"}))

	assert.True(t, e.KeysInUse(attrcompat.DataKey(ecAttribute, "")))
	assert.False(t, e.KeysInUse(attrcompat.DataKey(kvAttribute, "")), "attribute the extractor does not write")
	assert.False(t, e.KeysInUse(attrcompat.DataKey(ecAttribute, "other")), "attribute of another instance")
}

func TestFactory(t *testing.T) {
	e := newExtractor(t, "", ecAndKVParameters)
	assert.Equal(t, fwkplugin.TypedName{Type: attrcompat.CompatExtractorType, Name: attrcompat.CompatExtractorType}, e.TypedName())
	assert.Equal(t, map[fwkplugin.DataKey]any{
		attrcompat.DataKey(ecAttribute, ""): attrcompat.Compat{},
		attrcompat.DataKey(kvAttribute, ""): attrcompat.Compat{},
	}, e.Produces())

	named := newExtractor(t, "labels", ecParameters)
	assert.Equal(t, fwkplugin.TypedName{Type: attrcompat.CompatExtractorType, Name: "labels"}, named.TypedName())
	assert.Equal(t, map[fwkplugin.DataKey]any{attrcompat.DataKey(ecAttribute, "labels"): attrcompat.Compat{}}, named.Produces())
}

func TestFactoryRejects(t *testing.T) {
	tests := []struct {
		name       string
		parameters string
	}{
		{name: "no_parameters"},
		{name: "empty_keys", parameters: `{"keys":[]}`},
		{name: "empty_attribute_key", parameters: `{"keys":[{"attributeKey":"","keyLabel":"example.com/key"}]}`},
		{name: "empty_key_label", parameters: `{"keys":[{"attributeKey":"ec-compat","keyLabel":""}]}`},
		{name: "duplicate_attribute_key", parameters: `{"keys":[` + ecKey + `,` + ecKey + `]}`},
		{name: "unknown_field", parameters: `{"keys":[{"attributeKey":"ec-compat","keyLabel":"example.com/key","other":"x"}]}`},
		{name: "malformed_parameters", parameters: `{"keys":`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := Factory("labels", fwkplugin.StrictDecoder(json.RawMessage(tt.parameters)), nil)
			assert.Error(t, err)
		})
	}
}

func TestRegisterDependencies(t *testing.T) {
	e := newExtractor(t, "", ecParameters)
	r := &captureRegistrar{}

	require.NoError(t, e.RegisterDependencies(r))

	require.Len(t, r.regs, 1)
	assert.Equal(t, e.TypedName(), r.regs[0].Owner)
	assert.Equal(t, sourcenotifications.EndpointNotificationSourceType, r.regs[0].SourceType)
	assert.Same(t, e, r.regs[0].Extractor)
	assert.NotNil(t, r.regs[0].DefaultSource)
}
