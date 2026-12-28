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

// Package compat provides a datalayer plugin that stamps each endpoint with Compat attributes,
// each holding its compatibility key and the keys it accepts for one kind of transferred data.
//
// Both are read from the labels of the endpoint's pod metadata at endpoint event time.
package compat

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"sync"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrcompat "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/compat"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
)

var (
	_ fwkplugin.ProducerPlugin = (*Extractor)(nil)
	_ fwkdl.Registrant         = (*Extractor)(nil)
	_ fwkdl.EndpointExtractor  = (*Extractor)(nil)
)

const acceptLabelValue = "true"

// params holds the user-facing configuration for the compatibility extractor.
type params struct {
	// Keys lists the compatibility keys to publish, one Compat attribute for each. Required.
	Keys []keyParams `json:"keys"`
}

// keyParams maps the labels of one compatibility key to a Compat attribute.
type keyParams struct {
	// AttributeKey is the name of the Compat attribute. Required, unique in the instance.
	AttributeKey string `json:"attributeKey"`
	// KeyLabel is the pod label holding the compatibility key. Required.
	KeyLabel string `json:"keyLabel"`
	// AcceptLabelPrefix marks the accepted keys: a pod labelled <prefix><key>=true reads the
	// data of endpoints with that key. Empty means no label lists accepted keys.
	AcceptLabelPrefix string `json:"acceptLabelPrefix,omitempty"`
}

// compatSource is the labels and the attribute slot of one compatibility key.
type compatSource struct {
	keyLabel string
	// acceptPrefix is empty when no label lists accepted keys.
	acceptPrefix string
	slot         *fwkdl.Slot[*attrcompat.Compat]
	// keyed holds the endpoints that carry the key label.
	keyed map[fwkdl.ID]struct{}
}

// Extractor stamps each endpoint with one Compat attribute for each configured key on endpoint
// lifecycle events, and tracks the endpoints that carry each key.
type Extractor struct {
	typedName fwkplugin.TypedName
	sources   []compatSource
	// mu guards the keyed set of each source.
	mu sync.RWMutex
}

// Factory is the plugin factory for compat-extractor.
func Factory(name string, parameters *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	p := params{}
	if parameters != nil {
		if err := parameters.Decode(&p); err != nil {
			return nil, fmt.Errorf("failed to parse the parameters of the %q plugin: %w", attrcompat.CompatExtractorType, err)
		}
	}
	if len(p.Keys) == 0 {
		return nil, fmt.Errorf("%q requires non-empty 'keys'", attrcompat.CompatExtractorType)
	}
	if name == "" {
		name = attrcompat.CompatExtractorType
	}
	sources := make([]compatSource, 0, len(p.Keys))
	seen := make(map[string]struct{}, len(p.Keys))
	for _, k := range p.Keys {
		if k.AttributeKey == "" || k.KeyLabel == "" {
			return nil, fmt.Errorf("%q requires non-empty 'attributeKey' and 'keyLabel' in each key", attrcompat.CompatExtractorType)
		}
		if _, exists := seen[k.AttributeKey]; exists {
			return nil, fmt.Errorf("%q has duplicate attributeKey %q", attrcompat.CompatExtractorType, k.AttributeKey)
		}
		seen[k.AttributeKey] = struct{}{}
		sources = append(sources, compatSource{
			keyLabel:     k.KeyLabel,
			acceptPrefix: k.AcceptLabelPrefix,
			slot:         fwkdl.NewSlot[*attrcompat.Compat](attrcompat.DataKey(k.AttributeKey, name)),
			keyed:        map[fwkdl.ID]struct{}{},
		})
	}
	return &Extractor{
		typedName: fwkplugin.TypedName{Type: attrcompat.CompatExtractorType, Name: name},
		sources:   sources,
	}, nil
}

// TypedName returns the plugin type and name.
func (e *Extractor) TypedName() fwkplugin.TypedName {
	return e.typedName
}

// Produces declares the Compat attributes this extractor publishes.
func (e *Extractor) Produces() map[fwkplugin.DataKey]any {
	produced := make(map[fwkplugin.DataKey]any, len(e.sources))
	for _, s := range e.sources {
		produced[s.slot.DataKey()] = attrcompat.Compat{}
	}
	return produced
}

// RegisterDependencies wires this extractor to an endpoint source, which is auto-created if
// absent from user config.
func (e *Extractor) RegisterDependencies(r fwkdl.Registrar) error {
	return r.Register(fwkdl.PendingRegistration{
		Owner:      e.typedName,
		SourceType: sourcenotifications.EndpointNotificationSourceType,
		Extractor:  e,
		DefaultSource: sourcenotifications.NewEndpointDataSource(
			sourcenotifications.EndpointNotificationSourceType,
			sourcenotifications.EndpointNotificationSourceType,
		),
	})
}

// Extract writes the Compat attributes of an added or updated endpoint and records whether the
// endpoint carries each key. It writes an attribute for an endpoint without the key label as
// well, so a removed label replaces the earlier value. A deleted endpoint carries no key.
func (e *Extractor) Extract(_ context.Context, event fwkdl.EndpointEvent) error {
	if event.Endpoint == nil {
		return nil
	}
	meta := event.Endpoint.GetMetadata()
	if meta == nil {
		return nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	for _, s := range e.sources {
		if event.Type == fwkdl.EventDelete {
			delete(s.keyed, meta.ID)
			continue
		}
		compat := &attrcompat.Compat{
			Key:     meta.Labels[s.keyLabel],
			Accepts: acceptedKeys(meta.Labels, s.acceptPrefix),
		}
		s.slot.Put(event.Endpoint.GetAttributes(), compat)
		if compat.Key == "" {
			delete(s.keyed, meta.ID)
		} else {
			s.keyed[meta.ID] = struct{}{}
		}
	}
	return nil
}

// KeysInUse reports whether any endpoint carries the compatibility key of the Compat attribute
// stored at key. It reports false for an attribute the extractor does not write.
func (e *Extractor) KeysInUse(key fwkplugin.DataKey) bool {
	e.mu.RLock()
	defer e.mu.RUnlock()
	for _, s := range e.sources {
		if s.slot.DataKey() == key {
			return len(s.keyed) > 0
		}
	}
	return false
}

// acceptedKeys returns the keys that the labels with the prefix list, sorted. An empty prefix
// lists no keys.
func acceptedKeys(labels map[string]string, prefix string) []string {
	if prefix == "" {
		return nil
	}
	var keys []string
	for label, value := range labels {
		if key, ok := strings.CutPrefix(label, prefix); ok && key != "" && value == acceptLabelValue {
			keys = append(keys, key)
		}
	}
	slices.Sort(keys)
	return keys
}
