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

package scheduling

import (
	"context"
	"fmt"
	"reflect"
	"sync"
	"time"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

const nilString = "<nil>"

// RequestObjectives represents the scheduling objectives parsed from the InferenceObjectiveSpec, to be used in scheduling decisions.
type RequestObjectives struct {
	Priority int
}

// InferenceRequest is a structured representation of the fields we parse out of the InferenceRequest body.
type InferenceRequest struct {
	// RequestID is assigned by the EPP and unique per request. Use it to key per-request state.
	RequestID string
	// TargetModel is the final target model after traffic split.
	TargetModel string
	// Data contains the request-body fields that we parse out as user input.
	Body *fwkrequest.InferenceRequestBody
	// Headers is a map of the request headers. Edits made before the request is
	// forwarded apply to it, except to EPP-owned headers: a header set in the
	// map is forwarded with its value, and a client header deleted from the map
	// is removed. Envoy never removes a pseudo-header or host, so deleting one
	// forwards the client's value.
	Headers map[string]string
	// Request Objective
	Objectives RequestObjectives
	// FairnessID is the identity used by the flow control system to group requests into fairness queues.
	FairnessID string
	// RequestSizeBytes is the size of the raw request body in bytes when available.
	RequestSizeBytes int
	// ReceivedTimestamp is when the EPP received the request.
	ReceivedTimestamp time.Time
	// SchedulingResult captures the scheduling decisions made during the cycle.
	SchedulingResult *SchedulingResult

	// servedPriority holds the flow-control priority band that dispatched the
	// request when it differs from Objectives.Priority (for example, priority 0
	// after a missing-band fallback). Nil means Objectives.Priority applies.
	servedPriority *int

	// attributes holds per-request data produced and consumed across plugins.
	// Access via PutAttribute, GetAttribute, AttributeKeys, and ReadRequestAttribute.
	// A nil pointer is valid; the store is lazily allocated on first write.
	attributes *sync.Map

	// scope confines attribute access to the keys one plugin declares. Nil on
	// the request the framework owns, which reaches the store unconfined; set
	// on the shallow copy WithAttributeScope hands to a plugin.
	scope AttributeScope
}

func (r *InferenceRequest) String() string {
	if r == nil {
		return nilString
	}

	return fmt.Sprintf("RequestID: %s, TargetModel: %s, Body: %v, Headers: %v",
		r.RequestID, r.TargetModel, r.Body, r.Headers)
}

// SetServedPriority records the flow-control priority band that dispatched the
// request when it differs from Objectives.Priority.
func (r *InferenceRequest) SetServedPriority(priority int) {
	if r == nil {
		return
	}
	r.servedPriority = &priority
}

// ServedPriority returns the served-priority override when present, or
// (0, false) when unset and Objectives.Priority applies.
func (r *InferenceRequest) ServedPriority() (int, bool) {
	if r == nil || r.servedPriority == nil {
		return 0, false
	}
	return *r.servedPriority, true
}

type Endpoint interface {
	// GetMetadata and GetMetrics return snapshots that may be shared with the
	// datastore and with concurrent requests. Callers must treat them as
	// read-only and Clone before modifying.
	GetMetadata() *fwkdl.EndpointMetadata
	GetMetrics() *fwkdl.Metrics
	String() string
	Get(fwkplugin.DataKey) (fwkdl.Cloneable, bool)
	Put(fwkplugin.DataKey, fwkdl.Cloneable)
	Keys() []fwkplugin.DataKey
	Clone() fwkdl.AttributeMap
}

func (ep *endpoint) String() string {
	if ep == nil {
		return nilString
	}

	return fmt.Sprintf("%+v", *ep)
}

func (ep *endpoint) GetMetadata() *fwkdl.EndpointMetadata {
	return ep.EndpointMetadata
}

func (ep *endpoint) GetMetrics() *fwkdl.Metrics {
	return ep.Metrics
}

func (ep *endpoint) Clone() fwkdl.AttributeMap {
	return ep.AttributeMap.Clone()
}

// Peek returns an uncloned attribute view when the embedded map supports it.
// Callers must not mutate the result. Falls back to Get otherwise.
func (ep *endpoint) Peek(key fwkplugin.DataKey) (fwkdl.Cloneable, bool) {
	type peeker interface {
		Peek(fwkplugin.DataKey) (fwkdl.Cloneable, bool)
	}
	if p, ok := ep.AttributeMap.(peeker); ok {
		return p.Peek(key)
	}
	return ep.Get(key)
}

type endpoint struct {
	*fwkdl.EndpointMetadata
	*fwkdl.Metrics
	fwkdl.AttributeMap
}

// NewEndpoint builds a scheduling endpoint that copies its inputs, so later
// mutations of meta, metrics, or attr do not affect the endpoint.
func NewEndpoint(meta *fwkdl.EndpointMetadata, metrics *fwkdl.Metrics, attr fwkdl.AttributeMap) Endpoint {
	var cloned fwkdl.AttributeMap
	if attr != nil {
		cloned = attr.Clone()
	} else {
		cloned = fwkdl.NewAttributes()
	}

	return &endpoint{
		EndpointMetadata: meta.Clone(),
		Metrics:          metrics.Clone(),
		AttributeMap:     cloned,
	}
}

// NewEndpointFromSnapshot builds a scheduling endpoint that shares meta and
// metrics with the caller. The caller must pass immutable snapshots and must
// not mutate them after the call. The datastore replaces both wholesale, so
// request-path callers use this to avoid a per-request copy.
//
// Attributes are wrapped in a copy-on-write overlay backed by attr, so reads
// fall through without cloning the map and per-request Put writes stay local
// to this scheduling endpoint. attr must be goroutine-safe when shared with
// concurrent writers such as datalayer extractors.
func NewEndpointFromSnapshot(meta *fwkdl.EndpointMetadata, metrics *fwkdl.Metrics, attr fwkdl.AttributeMap) Endpoint {
	return &endpoint{
		EndpointMetadata: meta,
		Metrics:          metrics,
		AttributeMap:     fwkdl.NewOverlayAttributes(attr),
	}
}

func EndpointComparer(a, b Endpoint) bool {
	aEp := a.(*endpoint)
	bEp := b.(*endpoint)

	if !reflect.DeepEqual(aEp.EndpointMetadata, bEp.EndpointMetadata) {
		return false
	}
	if !reflect.DeepEqual(aEp.Metrics, bEp.Metrics) {
		return false
	}

	// Compare keys and values in AttributeMap for both endpoints. DeepEqual is not used here because the order of keys may differ.
	aKeys := aEp.Keys()
	bKeys := bEp.Keys()
	if len(aKeys) != len(bKeys) {
		return false
	}

	for _, k := range aKeys {
		v1, ok1 := aEp.Get(k)
		v2, ok2 := bEp.Get(k)
		if !ok1 || !ok2 || !reflect.DeepEqual(v1, v2) {
			return false
		}
	}

	return true
}

func ScoredEndpointComparer(a, b ScoredEndpoint) bool {
	return a.Score == b.Score && EndpointComparer(a.Endpoint, b.Endpoint)
}

type ScoredEndpoint struct {
	Endpoint
	Score float64
}

// EndpointScores implements logr.Marshaler to render scored endpoints as a map
// of namespaced name to score. The map is built only when the log line is
// actually written.
type EndpointScores []*ScoredEndpoint

func (s EndpointScores) MarshalLog() interface{} {
	scores := make(map[string]float64, len(s))
	for _, ep := range s {
		scores[ep.GetMetadata().GetNamespacedName().String()] = ep.Score
	}
	return scores
}

// FilterResultsKey carries the profile's filter results in execution order.
func FilterResultsKey(profile string) fwkplugin.DataKey {
	return fwkplugin.NewDataKey("filter-results", profile)
}

// FilterResult identifies the endpoints a profile filter removed.
type FilterResult struct {
	Name    string
	Removed []fwkdl.ID
}

// ProfileRunResult captures the profile run result.
type ProfileRunResult struct {
	TargetEndpoints []Endpoint
	// ScoredCandidates carries the weighted score of every endpoint the profile
	// scored, including candidates the picker did not select. TargetEndpoints is
	// a subset of these, so the two are not parallel. Ordering is unspecified;
	// consumers key by endpoint.
	ScoredCandidates []ScoredEndpoint
}

// DefaultPrefillProfile is the prefill profile name a profile handler runs when
// it does not name one.
const DefaultPrefillProfile = "prefill"

// SchedulingResult captures the result of the scheduling cycle.
type SchedulingResult struct {
	ProfileResults     map[string]*ProfileRunResult
	PrimaryProfileName string
	// PrefillProfileName names the profile that picked the prefill stage, when
	// the profile handler ran one. The prefill profile name is configurable, so
	// consumers read it here instead of looking up a fixed name.
	PrefillProfileName string
	// PrefillDeclined reports that the profile handler could have used a prefill
	// endpoint for this request and chose not to, so the primary endpoint
	// computes the prompt.
	PrefillDeclined bool
}

// PrimaryEndpoint returns the first endpoint the primary profile picked, as
// stored, or nil when the result is nil, has no primary profile name, or the
// primary profile picked none.
func (r *SchedulingResult) PrimaryEndpoint() Endpoint {
	if r == nil || r.PrimaryProfileName == "" {
		return nil
	}
	return r.ProfileResults[r.PrimaryProfileName].FirstEndpoint()
}

// PrefillProfile returns the profile result that picked the prefill stage, or
// nil when the result is nil, has no prefill profile name, or that profile
// picked none.
func (r *SchedulingResult) PrefillProfile() *ProfileRunResult {
	if r == nil || r.PrefillProfileName == "" {
		return nil
	}
	return r.ProfileResults[r.PrefillProfileName]
}

// FirstEndpoint returns the first endpoint the profile picked, as stored, or
// nil when the result is nil or the profile picked none.
func (r *ProfileRunResult) FirstEndpoint() Endpoint {
	if r == nil || len(r.TargetEndpoints) == 0 {
		return nil
	}
	return r.TargetEndpoints[0]
}

type SchedulerProfile interface {
	Run(ctx context.Context, request *InferenceRequest, candidateEndpoints []Endpoint) (*ProfileRunResult, error)
}
