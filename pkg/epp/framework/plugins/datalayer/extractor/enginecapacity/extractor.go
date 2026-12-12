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

// Package enginecapacity provides a datalayer plugin that stamps each endpoint
// with an EngineCapacity attribute carrying the concurrency limits the serving
// engine was configured with.
//
// The limits are parsed from the pod's serving container command line
// (--max-num-seqs, --max-num-batched-tokens) at Pod notification time and
// cached per pod. An engine whose command line sets neither limit yields no
// attribute, and consumers keep their configured capacity.
package enginecapacity

import (
	"context"
	"encoding/json"
	"strconv"
	"strings"
	"sync"

	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrenginecapacity "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/enginecapacity"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
)

var (
	_ fwkplugin.Plugin            = (*EngineCapacityExtractor)(nil)
	_ fwkplugin.ProducerPlugin    = (*EngineCapacityExtractor)(nil)
	_ fwkdl.Registrant            = (*EngineCapacityExtractor)(nil)
	_ fwkdl.EndpointExtractor     = (*endpointHandler)(nil)
	_ fwkdl.NotificationExtractor = (*podNotificationHandler)(nil)
)

// podGVK is the core/v1 Pod GVK watched by the pod notification handler.
var podGVK = schema.GroupVersionKind{Group: "", Version: "v1", Kind: "Pod"}

const (
	maxNumSeqsFlag = "--max-num-seqs"
	//#nosec G101 -- engine flag name, not a credential
	maxNumBatchedTokensFlag = "--max-num-batched-tokens"
)

// EngineCapacityExtractor stamps each endpoint with an EngineCapacity attribute.
// It registers for both endpoint lifecycle events and Pod k8s notifications.
type EngineCapacityExtractor struct {
	typedName fwkplugin.TypedName
	dk        fwkplugin.DataKey
	// slot pins the EngineCapacity value type at construction so a future change
	// to the declared type surfaces at the assignment boundary, not in
	// downstream readers.
	slot *fwkdl.Slot[*attrenginecapacity.EngineCapacity]

	// mu guards endpoints and capacities.
	mu sync.Mutex
	// endpoints maps pod identity to all live Endpoints for that pod.
	// Outer key: {Name, Namespace}; inner key: endpoint NamespacedName.
	// One pod may have N rank endpoints, each with a distinct inner key.
	endpoints map[types.NamespacedName]map[types.NamespacedName]fwkdl.Endpoint
	// capacities caches the limits parsed from each pod's command line
	// (ready pods only). Populated by Pod notifications; cleared on pod
	// delete. A pod whose command line sets neither limit has no entry.
	capacities map[types.NamespacedName]*attrenginecapacity.EngineCapacity
}

// Factory is the plugin factory for engine-capacity-extractor.
func Factory(name string, parameters *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	if name == "" {
		name = attrenginecapacity.EngineCapacityExtractorType
	}
	return &EngineCapacityExtractor{
		typedName:  fwkplugin.TypedName{Type: attrenginecapacity.EngineCapacityExtractorType, Name: name},
		dk:         attrenginecapacity.EngineCapacityAttributeKey.WithNonEmptyProducerName(name),
		slot:       fwkdl.NewSlot[*attrenginecapacity.EngineCapacity](attrenginecapacity.EngineCapacityAttributeKey.WithNonEmptyProducerName(name)),
		endpoints:  make(map[types.NamespacedName]map[types.NamespacedName]fwkdl.Endpoint),
		capacities: make(map[types.NamespacedName]*attrenginecapacity.EngineCapacity),
	}, nil
}

// TypedName returns the plugin type and name.
func (e *EngineCapacityExtractor) TypedName() fwkplugin.TypedName {
	return e.typedName
}

// Produces declares the EngineCapacity attribute both of this extractor's
// handlers publish.
func (e *EngineCapacityExtractor) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{e.dk: attrenginecapacity.EngineCapacity{}}
}

// RegisterDependencies wires this extractor to both an endpoint source and a Pod
// notification source. Both sources are auto-created if absent from user config.
func (e *EngineCapacityExtractor) RegisterDependencies(r fwkdl.Registrar) error {
	if err := r.Register(fwkdl.PendingRegistration{
		Owner:      e.typedName,
		SourceType: sourcenotifications.EndpointNotificationSourceType,
		Extractor:  &endpointHandler{ext: e},
		DefaultSource: sourcenotifications.NewEndpointDataSource(
			sourcenotifications.EndpointNotificationSourceType,
			sourcenotifications.EndpointNotificationSourceType,
		),
	}); err != nil {
		return err
	}
	return r.Register(fwkdl.PendingRegistration{
		Owner:      e.typedName,
		SourceType: sourcenotifications.NotificationSourceType,
		Extractor:  &podNotificationHandler{ext: e},
		DefaultSource: sourcenotifications.NewK8sNotificationSource(
			sourcenotifications.NotificationSourceType,
			e.typedName.Name+"/pod",
			podGVK,
		),
	})
}

// podKey returns the pod identity key from endpoint metadata.
// One pod may produce multiple endpoints (one per rank), all sharing the same key.
func podKey(meta *fwkdl.EndpointMetadata) types.NamespacedName {
	return types.NamespacedName{Name: meta.Name, Namespace: meta.ID.Namespace}
}

// endpointHandler handles endpoint lifecycle events, stamping the cached
// engine capacity of the endpoint's pod onto the endpoint.
type endpointHandler struct {
	ext *EngineCapacityExtractor
}

func (h *endpointHandler) TypedName() fwkplugin.TypedName {
	tn := h.ext.typedName
	tn.Name += "/endpoint"
	return tn
}

func (h *endpointHandler) Extract(_ context.Context, event fwkdl.EndpointEvent) error {
	meta := event.Endpoint.GetMetadata()
	if meta == nil {
		return nil
	}

	key := podKey(meta)
	epKey := meta.GetID()

	h.ext.mu.Lock()
	defer h.ext.mu.Unlock()

	if event.Type == fwkdl.EventDelete {
		eps := h.ext.endpoints[key]
		delete(eps, epKey)
		if len(eps) == 0 {
			delete(h.ext.endpoints, key)
		}
		return nil
	}

	if h.ext.endpoints[key] == nil {
		h.ext.endpoints[key] = make(map[types.NamespacedName]fwkdl.Endpoint)
	}
	h.ext.endpoints[key][epKey] = event.Endpoint

	if capacity, ok := h.ext.capacities[key]; ok {
		h.ext.slot.Put(event.Endpoint.GetAttributes(), capacity)
	}
	return nil
}

// podNotificationHandler handles Pod k8s notification events: it parses the
// serving container's command line, caches the parsed limits for ready pods,
// and stamps all current endpoints of the pod. The cache entry is evicted when
// the pod is deleted or becomes not-ready.
type podNotificationHandler struct {
	ext *EngineCapacityExtractor
}

func (h *podNotificationHandler) TypedName() fwkplugin.TypedName {
	tn := h.ext.typedName
	tn.Name += "/pod"
	return tn
}

func (h *podNotificationHandler) GVK() schema.GroupVersionKind {
	return podGVK
}

func (h *podNotificationHandler) Extract(_ context.Context, event fwkdl.NotificationEvent) error {
	obj := event.Object
	key := types.NamespacedName{Name: obj.GetName(), Namespace: obj.GetNamespace()}

	if event.Type == fwkdl.EventDelete || !isPodReady(obj) {
		h.ext.mu.Lock()
		delete(h.ext.capacities, key)
		h.ext.mu.Unlock()
		return nil
	}

	capacity := parsePodEngineCapacity(obj)
	if capacity == nil {
		return nil
	}

	h.ext.mu.Lock()
	h.ext.capacities[key] = capacity
	eps := make([]fwkdl.Endpoint, 0, len(h.ext.endpoints[key]))
	for _, ep := range h.ext.endpoints[key] {
		eps = append(eps, ep)
	}
	h.ext.mu.Unlock()

	for _, ep := range eps {
		h.ext.slot.Put(ep.GetAttributes(), capacity)
	}
	return nil
}

// parsePodEngineCapacity extracts the engine's concurrency limits from the
// pod's containers. The first container whose command line sets at least one
// of the recognized limits supplies the values; limits it does not set stay
// nil. Returns nil when no container sets any limit.
func parsePodEngineCapacity(obj *unstructured.Unstructured) *attrenginecapacity.EngineCapacity {
	containers, _, _ := unstructured.NestedSlice(obj.Object, "spec", "containers")
	for _, c := range containers {
		container, ok := c.(map[string]any)
		if !ok {
			continue
		}
		var tokens []string
		for _, field := range []string{"command", "args"} {
			raw, _, _ := unstructured.NestedStringSlice(container, field)
			for _, entry := range raw {
				tokens = append(tokens, strings.Fields(entry)...)
			}
		}
		maxNumSeqs, maxNumBatchedTokens := parseEngineLimits(tokens)
		if maxNumSeqs != nil || maxNumBatchedTokens != nil {
			return &attrenginecapacity.EngineCapacity{
				MaxNumSeqs:          maxNumSeqs,
				MaxNumBatchedTokens: maxNumBatchedTokens,
			}
		}
	}
	return nil
}

// parseEngineLimits scans a command line for --max-num-seqs and
// --max-num-batched-tokens. Both "--flag value" and "--flag=value" forms are
// accepted; a value must be a strictly positive integer, and a flag whose
// value is missing or not a positive integer is ignored.
func parseEngineLimits(tokens []string) (maxNumSeqs, maxNumBatchedTokens *int64) {
	for i := 0; i < len(tokens); i++ {
		flag, value, hasInline := strings.Cut(tokens[i], "=")
		switch flag {
		case maxNumSeqsFlag:
			maxNumSeqs = flagValue(value, hasInline, func() string {
				return nextToken(tokens, i)
			})
		case maxNumBatchedTokensFlag:
			maxNumBatchedTokens = flagValue(value, hasInline, func() string {
				return nextToken(tokens, i)
			})
		}
	}
	return maxNumSeqs, maxNumBatchedTokens
}

// flagValue resolves the value of one flag occurrence: the inline value after
// '=', or the following token. It returns nil when the value is absent or not
// a strictly positive integer.
func flagValue(inline string, hasInline bool, next func() string) *int64 {
	value := inline
	if !hasInline {
		value = next()
	}
	if value == "" || strings.HasPrefix(value, "-") {
		return nil
	}
	parsed, err := strconv.ParseInt(value, 10, 64)
	if err != nil || parsed <= 0 {
		return nil
	}
	return &parsed
}

// nextToken returns the token following index i when one exists and is not
// itself a flag, otherwise the empty string.
func nextToken(tokens []string, i int) string {
	if i+1 >= len(tokens) || strings.HasPrefix(tokens[i+1], "-") {
		return ""
	}
	return tokens[i+1]
}

// isPodReady returns true if the pod's Ready condition is True.
func isPodReady(obj *unstructured.Unstructured) bool {
	conditions, _, _ := unstructured.NestedSlice(obj.Object, "status", "conditions")
	for _, c := range conditions {
		cond, ok := c.(map[string]any)
		if !ok {
			continue
		}
		t, _, _ := unstructured.NestedString(cond, "type")
		if t != "Ready" {
			continue
		}
		s, _, _ := unstructured.NestedString(cond, "status")
		return s == "True"
	}
	return false
}
