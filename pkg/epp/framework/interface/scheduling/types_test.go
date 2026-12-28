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
	"testing"

	"github.com/stretchr/testify/assert"
	"k8s.io/apimachinery/pkg/types"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

var (
	testKeyK     = fwkplugin.NewDataKey("k", "test-producer")
	testKeyK1    = fwkplugin.NewDataKey("k1", "test-producer")
	testKeyExtra = fwkplugin.NewDataKey("extra", "test-producer")
)

type cloneableString string

func (s cloneableString) Clone() fwkdl.Cloneable { return s }

func newTestMetadata(name string) *fwkdl.EndpointMetadata {
	return &fwkdl.EndpointMetadata{
		ID:          types.NamespacedName{Namespace: "ns", Name: name},
		Name:        name,
		Address:     "10.0.0.1",
		Port:        "8000",
		MetricsHost: "10.0.0.1:9100",
		Labels:      map[string]string{"app": "inference"},
	}
}

func newTestMetrics() *fwkdl.Metrics {
	m := fwkdl.NewMetrics()
	m.RunningRequestsSize = 3
	m.WaitingQueueSize = 1
	m.KVCacheUsagePercent = 0.42
	return m
}

func TestInferenceRequest_String_Nil(t *testing.T) {
	var r *InferenceRequest
	assert.Equal(t, nilString, r.String())
}

func TestInferenceRequest_String_HasFields(t *testing.T) {
	r := &InferenceRequest{
		RequestID:   "req-1",
		TargetModel: "llama-7b",
		Body:        &fwkrequest.InferenceRequestBody{},
		Headers:     map[string]string{"x-trace": "abc"},
	}
	s := r.String()
	assert.Contains(t, s, "req-1")
	assert.Contains(t, s, "llama-7b")
	assert.Contains(t, s, "x-trace")
}

func TestInferenceRequest_ServedPriority(t *testing.T) {
	var nilReq *InferenceRequest
	nilReq.SetServedPriority(0)
	got, ok := nilReq.ServedPriority()
	assert.False(t, ok)
	assert.Zero(t, got)

	req := &InferenceRequest{Objectives: RequestObjectives{Priority: 10}}
	got, ok = req.ServedPriority()
	assert.False(t, ok)
	assert.Zero(t, got)

	req.SetServedPriority(0)
	got, ok = req.ServedPriority()
	assert.True(t, ok)
	assert.Zero(t, got)
	assert.Equal(t, 10, req.Objectives.Priority)

	scoped := req.WithAttributeScope(denyAllScope{})
	got, ok = scoped.ServedPriority()
	assert.True(t, ok)
	assert.Zero(t, got)

	req.SetServedPriority(5)
	got, ok = req.ServedPriority()
	assert.True(t, ok)
	assert.Equal(t, 5, got)
	assert.Equal(t, 10, req.Objectives.Priority)

	scopedNonZero := req.WithAttributeScope(denyAllScope{})
	got, ok = scopedNonZero.ServedPriority()
	assert.True(t, ok)
	assert.Equal(t, 5, got)
}

func TestNewEndpoint_CopiesInputs(t *testing.T) {
	meta := newTestMetadata("pod-a")
	metrics := newTestMetrics()
	attr := fwkdl.NewAttributes()
	attr.Put(testKeyK, cloneableString("value"))

	ep := NewEndpoint(meta, metrics, attr)
	assert.NotNil(t, ep)

	// mutating original metadata must not affect endpoint
	meta.Labels["app"] = "mutated"
	assert.Equal(t, "inference", ep.GetMetadata().Labels["app"])

	// mutating original metrics must not affect endpoint
	metrics.RunningRequestsSize = 999
	assert.Equal(t, 3, ep.GetMetrics().RunningRequestsSize)

	// values from attribute map should be retrievable
	v, ok := ep.Get(testKeyK)
	assert.True(t, ok)
	assert.Equal(t, cloneableString("value"), v)

	// mutating original attributes must not affect endpoint created via NewEndpoint
	attr.Put(testKeyK, cloneableString("mutated"))
	v, ok = ep.Get(testKeyK)
	assert.True(t, ok)
	assert.Equal(t, cloneableString("value"), v)
}

func TestNewEndpointFromSnapshot_CopyOnWriteAttributes(t *testing.T) {
	base := fwkdl.NewAttributes()
	base.Put(testKeyK, cloneableString("shared"))

	ep1 := NewEndpointFromSnapshot(newTestMetadata("pod-1"), newTestMetrics(), base)
	ep2 := NewEndpointFromSnapshot(newTestMetadata("pod-1"), newTestMetrics(), base)

	// Both snapshots read through to the shared base attributes.
	v, ok := ep1.Get(testKeyK)
	assert.True(t, ok)
	assert.Equal(t, cloneableString("shared"), v)

	// Per-request Put stays local to ep1 and does not affect base or ep2.
	ep1.Put(testKeyK, cloneableString("ep1-override"))
	ep1.Put(testKeyExtra, cloneableString("ep1-only"))

	v, ok = ep1.Get(testKeyK)
	assert.True(t, ok)
	assert.Equal(t, cloneableString("ep1-override"), v)

	v, ok = base.Get(testKeyK)
	assert.True(t, ok)
	assert.Equal(t, cloneableString("shared"), v)
	_, ok = base.Get(testKeyExtra)
	assert.False(t, ok)

	v, ok = ep2.Get(testKeyK)
	assert.True(t, ok)
	assert.Equal(t, cloneableString("shared"), v)
	_, ok = ep2.Get(testKeyExtra)
	assert.False(t, ok)

	// Peek reads through to base for untouched snapshots and sees local overlay writes.
	peek1, ok := ep1.(*endpoint).Peek(testKeyK)
	assert.True(t, ok)
	assert.Equal(t, cloneableString("ep1-override"), peek1)

	peek2, ok := ep2.(*endpoint).Peek(testKeyK)
	assert.True(t, ok)
	assert.Equal(t, cloneableString("shared"), peek2)

	// Nil base is safe to read and write.
	nilEp := NewEndpointFromSnapshot(newTestMetadata("pod-nil"), newTestMetrics(), nil)
	assert.Empty(t, nilEp.Keys())
	nilEp.Put(testKeyK, cloneableString("v"))
	v, ok = nilEp.Get(testKeyK)
	assert.True(t, ok)
	assert.Equal(t, cloneableString("v"), v)
}

func TestNewEndpoint_NilAttributeUsesDefault(t *testing.T) {
	ep := NewEndpoint(newTestMetadata("pod-b"), newTestMetrics(), nil)
	assert.NotNil(t, ep)
	assert.Empty(t, ep.Keys())

	// Should still be safe to write into the default-allocated attribute map
	ep.Put(testKeyK, cloneableString("v"))
	v, ok := ep.Get(testKeyK)
	assert.True(t, ok)
	assert.Equal(t, cloneableString("v"), v)
}

func TestEndpoint_StringNil(t *testing.T) {
	var ep *endpoint
	assert.Equal(t, nilString, ep.String())
}

func TestEndpoint_StringContainsFields(t *testing.T) {
	ep := NewEndpoint(newTestMetadata("pod-c"), newTestMetrics(), nil)
	s := ep.String()
	assert.Contains(t, s, "pod-c")
}

func TestEndpoint_Clone(t *testing.T) {
	attr := fwkdl.NewAttributes()
	attr.Put(testKeyK, cloneableString("v"))
	ep := NewEndpoint(newTestMetadata("pod-d"), newTestMetrics(), attr)

	cloned := ep.Clone()
	v, ok := cloned.Get(testKeyK)
	assert.True(t, ok)
	assert.Equal(t, cloneableString("v"), v)
}

func TestEndpointComparer_Equal(t *testing.T) {
	attrA := fwkdl.NewAttributes()
	attrA.Put(testKeyK, cloneableString("v"))
	attrB := fwkdl.NewAttributes()
	attrB.Put(testKeyK, cloneableString("v"))

	a := NewEndpoint(newTestMetadata("pod"), newTestMetrics(), attrA)
	b := NewEndpoint(newTestMetadata("pod"), newTestMetrics(), attrB)

	assert.True(t, EndpointComparer(a, b))
}

func TestEndpointComparer_DifferByMetadata(t *testing.T) {
	a := NewEndpoint(newTestMetadata("pod-a"), newTestMetrics(), nil)
	b := NewEndpoint(newTestMetadata("pod-b"), newTestMetrics(), nil)
	assert.False(t, EndpointComparer(a, b))
}

func TestEndpointComparer_DifferByMetrics(t *testing.T) {
	mA := newTestMetrics()
	mB := newTestMetrics()
	mB.WaitingQueueSize = 99
	a := NewEndpoint(newTestMetadata("pod"), mA, nil)
	b := NewEndpoint(newTestMetadata("pod"), mB, nil)
	assert.False(t, EndpointComparer(a, b))
}

func TestEndpointComparer_DifferByAttributeKeys(t *testing.T) {
	attrA := fwkdl.NewAttributes()
	attrA.Put(testKeyK1, cloneableString("v"))
	attrB := fwkdl.NewAttributes()
	attrB.Put(testKeyK1, cloneableString("v"))
	attrB.Put(testKeyExtra, cloneableString("x"))

	a := NewEndpoint(newTestMetadata("pod"), newTestMetrics(), attrA)
	b := NewEndpoint(newTestMetadata("pod"), newTestMetrics(), attrB)

	assert.False(t, EndpointComparer(a, b))
}

func TestEndpointComparer_DifferByAttributeValues(t *testing.T) {
	attrA := fwkdl.NewAttributes()
	attrA.Put(testKeyK, cloneableString("v1"))
	attrB := fwkdl.NewAttributes()
	attrB.Put(testKeyK, cloneableString("v2"))

	a := NewEndpoint(newTestMetadata("pod"), newTestMetrics(), attrA)
	b := NewEndpoint(newTestMetadata("pod"), newTestMetrics(), attrB)

	assert.False(t, EndpointComparer(a, b))
}

func TestScoredEndpointComparer(t *testing.T) {
	a := NewEndpoint(newTestMetadata("pod"), newTestMetrics(), nil)
	b := NewEndpoint(newTestMetadata("pod"), newTestMetrics(), nil)

	assert.True(t, ScoredEndpointComparer(ScoredEndpoint{Endpoint: a, Score: 0.5}, ScoredEndpoint{Endpoint: b, Score: 0.5}))
	assert.False(t, ScoredEndpointComparer(ScoredEndpoint{Endpoint: a, Score: 0.5}, ScoredEndpoint{Endpoint: b, Score: 0.6}))

	other := NewEndpoint(newTestMetadata("pod-other"), newTestMetrics(), nil)
	assert.False(t, ScoredEndpointComparer(ScoredEndpoint{Endpoint: a, Score: 1}, ScoredEndpoint{Endpoint: other, Score: 1}))
}

func TestEndpointScores(t *testing.T) {
	scored := []*ScoredEndpoint{
		{Endpoint: NewEndpoint(newTestMetadata("pod1"), newTestMetrics(), nil), Score: 2},
		{Endpoint: NewEndpoint(newTestMetadata("pod2"), newTestMetrics(), nil), Score: 0.5},
	}

	assert.Equal(t, map[string]float64{"ns/pod1": 2, "ns/pod2": 0.5}, EndpointScores(scored).MarshalLog())
}

func TestProfileRunResult_FirstEndpoint(t *testing.T) {
	first := NewEndpoint(newTestMetadata("first"), newTestMetrics(), nil)
	second := NewEndpoint(newTestMetadata("second"), newTestMetrics(), nil)

	tests := []struct {
		name   string
		result *ProfileRunResult
		want   Endpoint
	}{
		{name: "nil result"},
		{name: "no targets", result: &ProfileRunResult{}},
		{name: "nil first target is returned as stored", result: &ProfileRunResult{TargetEndpoints: []Endpoint{nil, first}}},
		{name: "first of several", result: &ProfileRunResult{TargetEndpoints: []Endpoint{first, second}}, want: first},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, tt.result.FirstEndpoint())
		})
	}
}

func TestSchedulingResult_PrimaryEndpoint(t *testing.T) {
	first := NewEndpoint(newTestMetadata("first"), newTestMetrics(), nil)
	second := NewEndpoint(newTestMetadata("second"), newTestMetrics(), nil)

	tests := []struct {
		name   string
		result *SchedulingResult
		want   Endpoint
	}{
		{name: "nil result"},
		{name: "no profile results", result: &SchedulingResult{PrimaryProfileName: "p"}},
		{name: "empty primary profile name", result: &SchedulingResult{ProfileResults: map[string]*ProfileRunResult{"": {TargetEndpoints: []Endpoint{first}}}}},
		{name: "primary profile absent", result: &SchedulingResult{PrimaryProfileName: "p", ProfileResults: map[string]*ProfileRunResult{"other": {TargetEndpoints: []Endpoint{first}}}}},
		{name: "primary profile nil", result: &SchedulingResult{PrimaryProfileName: "p", ProfileResults: map[string]*ProfileRunResult{"p": nil}}},
		{name: "primary profile picked none", result: &SchedulingResult{PrimaryProfileName: "p", ProfileResults: map[string]*ProfileRunResult{"p": {}}}},
		{name: "first target of the primary profile", result: &SchedulingResult{PrimaryProfileName: "p", ProfileResults: map[string]*ProfileRunResult{"p": {TargetEndpoints: []Endpoint{first, second}}, "other": {TargetEndpoints: []Endpoint{second}}}}, want: first},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, tt.result.PrimaryEndpoint())
		})
	}
}
