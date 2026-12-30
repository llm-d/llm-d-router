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

package endpointslice

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	discoveryv1 "k8s.io/api/discovery/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"

	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
	podutil "github.com/llm-d/llm-d-router/pkg/epp/util/pod"
)

const (
	testNamespace = "default"
	testService   = "model-server"
)

type recordingNotifier struct {
	mu      sync.Mutex
	state   map[types.NamespacedName]*fwkdl.EndpointMetadata
	upserts int
	events  []string
	dups    []int
}

func newRecordingNotifier() *recordingNotifier {
	return &recordingNotifier{state: make(map[types.NamespacedName]*fwkdl.EndpointMetadata)}
}

func (r *recordingNotifier) Upsert(m *fwkdl.EndpointMetadata) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.upserts++
	r.state[m.ID] = m
	r.events = append(r.events, "upsert:"+m.ID.Name)
	group := podutil.DataParallelGroupKey(m.Labels)
	if group != "" && m.RankSpace == routing.DataParallelRankSpaceGlobal {
		for id, ep := range r.state {
			if id != m.ID && ep.RankIndex == m.RankIndex && ep.RankSpace == m.RankSpace && group == podutil.DataParallelGroupKey(ep.Labels) {
				r.dups = append(r.dups, m.RankIndex)
			}
		}
	}
}

func (r *recordingNotifier) Delete(id types.NamespacedName) {
	r.mu.Lock()
	defer r.mu.Unlock()
	delete(r.state, id)
	r.events = append(r.events, "delete:"+id.Name)
}

func (r *recordingNotifier) get(id types.NamespacedName) *fwkdl.EndpointMetadata {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.state[id]
}

func (r *recordingNotifier) len() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return len(r.state)
}

func (r *recordingNotifier) upsertCount() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.upserts
}

// slice builds an EndpointSlice of a selector-less headless Service with one
// externally managed IPv6 endpoint and no targetRef.
func slice(name, hostname, addr string, ready bool, extraLabels map[string]string) *discoveryv1.EndpointSlice {
	l := map[string]string{discoveryv1.LabelServiceName: testService}
	for k, v := range extraLabels {
		l[k] = v
	}
	return &discoveryv1.EndpointSlice{
		TypeMeta: metav1.TypeMeta{APIVersion: "discovery.k8s.io/v1", Kind: "EndpointSlice"},
		ObjectMeta: metav1.ObjectMeta{
			Name:      name,
			Namespace: testNamespace,
			Labels:    l,
		},
		AddressType: discoveryv1.AddressTypeIPv6,
		Ports:       []discoveryv1.EndpointPort{{Name: ptr.To("http"), Port: ptr.To[int32](9080), Protocol: ptr.To(corev1.ProtocolTCP)}},
		Endpoints: []discoveryv1.Endpoint{{
			Addresses:  []string{addr},
			Hostname:   ptr.To(hostname),
			Conditions: discoveryv1.EndpointConditions{Ready: ptr.To(ready), Serving: ptr.To(ready)},
		}},
	}
}

var testParams = params{
	Namespace: testNamespace,
	Selector:  discoveryv1.LabelServiceName + "=" + testService,
	PortName:  "http",
}

var d0ID = types.NamespacedName{Namespace: testNamespace, Name: testService + ".d0"}

// harness runs a plugin's Start and feeds notifications to its extractor, as
// the datalayer runtime does.
type harness struct {
	t         *testing.T
	d         *EndpointSliceDiscovery
	extractor fwkdl.NotificationExtractor
	n         *recordingNotifier
	cancel    context.CancelFunc
}

func start(t *testing.T, p params) *harness {
	t.Helper()
	d, err := newEndpointSliceDiscovery("test", p)
	if err != nil {
		t.Fatalf("newEndpointSliceDiscovery: %v", err)
	}
	reg := &recordingRegistrar{}
	if err := d.RegisterDependencies(reg); err != nil {
		t.Fatalf("RegisterDependencies: %v", err)
	}
	extractor, ok := reg.registrations[0].Extractor.(fwkdl.NotificationExtractor)
	if !ok {
		t.Fatalf("registered extractor %T is not a NotificationExtractor", reg.registrations[0].Extractor)
	}
	n := newRecordingNotifier()
	ctx, cancel := context.WithCancel(t.Context())
	t.Cleanup(cancel)
	errCh := make(chan error, 1)
	go func() { errCh <- d.Start(ctx, n) }()
	select {
	case <-d.started:
	case err := <-errCh:
		t.Fatalf("Start returned before it started: %v", err)
	case <-time.After(10 * time.Second):
		t.Fatal("plugin did not start")
	}
	return &harness{t: t, d: d, extractor: extractor, n: n, cancel: cancel}
}

func (h *harness) notify(kind fwkdl.EventType, s *discoveryv1.EndpointSlice) {
	h.t.Helper()
	obj, err := runtime.DefaultUnstructuredConverter.ToUnstructured(s)
	if err != nil {
		h.t.Fatalf("ToUnstructured: %v", err)
	}
	if err := h.extractor.Extract(context.Background(), fwkdl.NotificationEvent{Type: kind, Object: &unstructured.Unstructured{Object: obj}}); err != nil {
		h.t.Fatalf("Extract: %v", err)
	}
}

func (h *harness) apply(slices ...*discoveryv1.EndpointSlice) {
	h.t.Helper()
	for _, s := range slices {
		h.notify(fwkdl.EventAddOrUpdate, s)
	}
}

type recordingRegistrar struct {
	registrations []fwkdl.PendingRegistration
}

func (r *recordingRegistrar) Register(p fwkdl.PendingRegistration) error {
	r.registrations = append(r.registrations, p)
	return nil
}

func TestNewRequiresNamespace(t *testing.T) {
	if _, err := newEndpointSliceDiscovery("", params{}); err == nil {
		t.Fatal("expected error for missing namespace")
	}
}

func TestNewRejectsInvalidSelector(t *testing.T) {
	if _, err := newEndpointSliceDiscovery("", params{Namespace: testNamespace, Selector: "a in ("}); err == nil {
		t.Fatal("expected error for invalid selector")
	}
}

func TestNewRejectsInvalidAddressType(t *testing.T) {
	for _, bad := range []string{"FQDN", "ipv4", "IPv5"} {
		if _, err := newEndpointSliceDiscovery("", params{Namespace: testNamespace, AddressType: bad}); err == nil {
			t.Errorf("addressType %q: expected error, got nil", bad)
		}
	}
}

func TestNewRejectsInvalidDataParallelStartRankLabel(t *testing.T) {
	for _, bad := range []string{"has space", "bad/prefix/extra", "-leading-dash", "UPPER/key"} {
		if _, err := newEndpointSliceDiscovery("", params{Namespace: testNamespace, DataParallelStartRankLabel: bad}); err == nil {
			t.Errorf("dataParallelStartRankLabel %q: expected error, got nil", bad)
		}
	}
	if _, err := newEndpointSliceDiscovery("", params{
		Namespace:                  testNamespace,
		DataParallelStartRankLabel: "leaderworkerset.sigs.k8s.io/worker-index",
	}); err != nil {
		t.Errorf("valid dataParallelStartRankLabel rejected: %v", err)
	}
}

func TestAddressTypeFilterAndDualStackOrder(t *testing.T) {
	// Name the IPv6 slice before the IPv4 slice so alphabetical name order
	// alone would pick IPv6.
	v6 := slice("model-server-a-v6", "d0", "2001:db8::20", true, nil)
	v4 := slice("model-server-z-v4", "d0", "10.0.0.20", true, nil)
	v4.AddressType = discoveryv1.AddressTypeIPv4

	// Unset addressType deterministically prefers IPv4 over IPv6 on ID
	// collision instead of depending on random slice suffixes.
	h := start(t, testParams)
	h.apply(v6, v4)
	if m := h.n.get(d0ID); m == nil || m.Address != "10.0.0.20" {
		t.Fatalf("unset addressType: endpoint = %+v, want 10.0.0.20", m)
	}

	// Explicit IPv6 selects only the IPv6 slice.
	pV6 := testParams
	pV6.AddressType = "IPv6"
	h = start(t, pV6)
	h.apply(v6, v4)
	if m := h.n.get(d0ID); m == nil || m.Address != "2001:db8::20" {
		t.Fatalf("addressType=IPv6: endpoint = %+v, want 2001:db8::20", m)
	}

	// Explicit IPv4 ignores IPv6-only endpoints (even without hostnames).
	v6NoHost := slice("model-server-b-v6", "", "2001:db8::21", true, nil)
	v6NoHost.Endpoints[0].Hostname = nil
	pV4 := testParams
	pV4.AddressType = "IPv4"
	h = start(t, pV4)
	h.apply(v6NoHost, v4)
	if got := h.n.len(); got != 1 {
		t.Fatalf("addressType=IPv4: endpoints = %d, want 1", got)
	}
	if m := h.n.get(d0ID); m == nil || m.Address != "10.0.0.20" {
		t.Fatalf("addressType=IPv4: endpoint = %+v, want 10.0.0.20", m)
	}
}

func TestRegistersScopedEndpointSliceSource(t *testing.T) {
	d, err := newEndpointSliceDiscovery("slices", testParams)
	if err != nil {
		t.Fatal(err)
	}
	reg := &recordingRegistrar{}
	if err := d.RegisterDependencies(reg); err != nil {
		t.Fatal(err)
	}
	if len(reg.registrations) != 1 {
		t.Fatalf("registrations = %d, want 1", len(reg.registrations))
	}
	got := reg.registrations[0]
	if got.SourceType != notifications.NotificationSourceType {
		t.Errorf("SourceType = %q", got.SourceType)
	}
	src, ok := got.DefaultSource.(fwkdl.NotificationSource)
	if !ok {
		t.Fatalf("DefaultSource %T is not a NotificationSource", got.DefaultSource)
	}
	scopable, ok := src.(fwkdl.ScopableNotificationSource)
	if !ok {
		t.Fatalf("DefaultSource %T does not implement ScopableNotificationSource", got.DefaultSource)
	}
	scope := scopable.WatchScope()
	if scope == nil {
		t.Fatalf("source %v has no watch scope", src.GVK())
	}
	if src.GVK() != endpointSliceGVK || scope.Namespace != testNamespace ||
		scope.LabelSelector.String() != testParams.Selector {
		t.Errorf("source = gvk %v namespace %q selector %q", src.GVK(), scope.Namespace, scope.LabelSelector)
	}
	if ext, ok := got.Extractor.(fwkdl.NotificationExtractor); !ok || ext.GVK() != endpointSliceGVK {
		t.Errorf("extractor = %T", got.Extractor)
	}
}

func TestInitialSync(t *testing.T) {
	h := start(t, testParams)
	h.apply(
		slice("model-server-p0", "p0", "2001:db8::10", true, map[string]string{"llm-d.ai/role": "prefill"}),
		slice("model-server-d0", "d0", "2001:db8::20", true, map[string]string{"llm-d.ai/role": "decode"}),
	)

	if got := h.n.len(); got != 2 {
		t.Fatalf("endpoints = %d, want 2", got)
	}
	d0 := h.n.get(d0ID)
	if d0 == nil {
		t.Fatal("d0 endpoint missing")
	}
	if d0.Address != "2001:db8::20" || d0.Port != "9080" || d0.MetricsHost != "[2001:db8::20]:9080" {
		t.Errorf("d0 = %+v", d0)
	}
	wantLabels := map[string]string{discoveryv1.LabelServiceName: testService, "llm-d.ai/role": "decode"}
	if !maps.Equal(d0.Labels, wantLabels) {
		t.Errorf("d0 labels = %v, want %v", d0.Labels, wantLabels)
	}
}

func TestIgnoresSlicesOutsideScope(t *testing.T) {
	h := start(t, testParams)
	other := slice("other-abc", "other", "2001:db8::99", true, nil)
	other.Labels[discoveryv1.LabelServiceName] = "other"
	elsewhere := slice("model-server-x0", "x0", "2001:db8::98", true, nil)
	elsewhere.Namespace = "elsewhere"
	h.apply(other, elsewhere)
	if got := h.n.len(); got != 0 {
		t.Fatalf("endpoints = %d, want 0", got)
	}
}

func TestSliceLeavingSelectorIsRemoved(t *testing.T) {
	h := start(t, testParams)
	h.apply(slice("model-server-d0", "d0", "2001:db8::20", true, nil))
	moved := slice("model-server-d0", "d0", "2001:db8::20", true, nil)
	moved.Labels[discoveryv1.LabelServiceName] = "other"
	h.apply(moved)
	if h.n.get(d0ID) != nil {
		t.Fatal("endpoint of a slice that left the selector is still reported")
	}
}

func TestReadinessAddressChangeAndDeletion(t *testing.T) {
	h := start(t, testParams)
	h.apply(slice("model-server-d0", "d0", "2001:db8::20", true, nil))

	h.apply(slice("model-server-d0", "d0", "2001:db8::20", false, nil))
	if h.n.get(d0ID) != nil {
		t.Fatal("not-ready endpoint still reported")
	}

	h.apply(slice("model-server-d0", "d0", "2001:db8::21", true, nil))
	if m := h.n.get(d0ID); m == nil || m.Address != "2001:db8::21" {
		t.Fatalf("endpoint after address change = %+v", m)
	}

	h.notify(fwkdl.EventDelete, slice("model-server-d0", "d0", "2001:db8::21", true, nil))
	if got := h.n.len(); got != 0 {
		t.Fatalf("endpoints after slice deletion = %d, want 0", got)
	}
}

func TestUnsetReadyCountsAsReady(t *testing.T) {
	h := start(t, testParams)
	s := slice("model-server-d0", "d0", "2001:db8::20", true, nil)
	s.Endpoints[0].Conditions = discoveryv1.EndpointConditions{}
	h.apply(s)
	if h.n.get(d0ID) == nil {
		t.Fatal("endpoint with unset ready condition missing")
	}
}

func TestTerminatingSkipped(t *testing.T) {
	h := start(t, testParams)
	s := slice("model-server-d0", "d0", "2001:db8::20", true, nil)
	s.Endpoints[0].Conditions.Terminating = ptr.To(true)
	h.apply(s)
	if h.n.len() != 0 {
		t.Fatal("terminating endpoint reported")
	}
}

func TestEndpointInTwoSlicesReportedOnce(t *testing.T) {
	h := start(t, testParams)
	h.apply(
		slice("model-server-a", "d0", "2001:db8::20", true, nil),
		slice("model-server-b", "d0", "2001:db8::20", true, nil),
	)
	if got := h.n.len(); got != 1 {
		t.Fatalf("endpoints = %d, want 1", got)
	}
	// The endpoint stays while one of its slices remains.
	h.notify(fwkdl.EventDelete, slice("model-server-a", "d0", "2001:db8::20", true, nil))
	if h.n.get(d0ID) == nil {
		t.Fatal("endpoint removed although another slice still lists it")
	}
}

func TestPortSelection(t *testing.T) {
	multi := slice("model-server-d0", "d0", "2001:db8::20", true, nil)
	multi.Ports = append(multi.Ports, discoveryv1.EndpointPort{Name: ptr.To("metrics"), Port: ptr.To[int32](9090)})

	p := testParams
	p.PortName = ""
	h := start(t, p)
	h.apply(multi)
	if h.n.len() != 0 {
		t.Error("slice with two ports reported without portName")
	}

	p.PortName = "metrics"
	h = start(t, p)
	h.apply(multi)
	if m := h.n.get(d0ID); m == nil || m.Port != "9090" {
		t.Errorf("portName=metrics: endpoint = %+v", m)
	}
}

func TestUnchangedSliceNotUpsertedAgain(t *testing.T) {
	h := start(t, testParams)
	h.apply(slice("model-server-d0", "d0", "2001:db8::20", true, nil))
	s := slice("model-server-d0", "d0", "2001:db8::20", true, nil)
	s.ResourceVersion = "2"
	// Extract returns after Start applied the event, so no wait is needed.
	h.apply(s)
	if got := h.n.upsertCount(); got != 1 {
		t.Errorf("upserts = %d, want 1", got)
	}
}

func TestEndpointIDFallsBackToAddress(t *testing.T) {
	h := start(t, testParams)
	s := slice("model-server-d0", "", "2001:db8::20", true, nil)
	s.Endpoints[0].Hostname = nil
	h.apply(s)
	id := types.NamespacedName{Namespace: testNamespace, Name: testService + ".2001:db8::20"}
	m := h.n.get(id)
	if m == nil {
		t.Fatalf("endpoint %s missing", id)
	}
	if m.Address != "2001:db8::20" || m.Port != "9080" {
		t.Errorf("endpoint = %+v", m)
	}
}

func TestExtractFailsAfterStop(t *testing.T) {
	d, err := newEndpointSliceDiscovery("test", testParams)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- d.Start(ctx, newRecordingNotifier()) }()
	<-d.started
	cancel()
	if err := <-done; err != nil {
		t.Fatalf("Start: %v", err)
	}
	ext := &sliceExtractor{plugin: d}
	obj, err := runtime.DefaultUnstructuredConverter.ToUnstructured(slice("model-server-d0", "d0", "2001:db8::20", true, nil))
	if err != nil {
		t.Fatal(err)
	}
	err = ext.Extract(context.Background(), fwkdl.NotificationEvent{Type: fwkdl.EventAddOrUpdate, Object: &unstructured.Unstructured{Object: obj}})
	if err == nil {
		t.Fatal("Extract after Start returned: got nil error, want an error")
	}
}

// A plugin listed under plugins: but not selected as the endpoint discovery
// still registers its source, and its Start is never called. Extract must
// fail instead of blocking the notification controller's worker.
func TestExtractFailsBeforeStart(t *testing.T) {
	d, err := newEndpointSliceDiscovery("test", testParams)
	if err != nil {
		t.Fatal(err)
	}
	ext := &sliceExtractor{plugin: d}
	obj, err := runtime.DefaultUnstructuredConverter.ToUnstructured(slice("model-server-d0", "d0", "2001:db8::20", true, nil))
	if err != nil {
		t.Fatal(err)
	}
	errCh := make(chan error, 1)
	go func() {
		errCh <- ext.Extract(context.Background(), fwkdl.NotificationEvent{Type: fwkdl.EventAddOrUpdate, Object: &unstructured.Unstructured{Object: obj}})
	}()
	select {
	case err := <-errCh:
		if err == nil {
			t.Fatal("Extract before Start: got nil error, want an error")
		}
	case <-time.After(10 * time.Second):
		t.Fatal("Extract before Start blocked")
	}
}

// Ready closes only once the runtime reports the initial list applied, not
// when Start begins.
func TestReadyClosesAfterInitialSync(t *testing.T) {
	h := start(t, testParams)
	h.apply(slice("model-server-d0", "d0", "2001:db8::20", true, nil))
	select {
	case <-h.d.Ready():
		t.Fatal("Ready closed before the initial sync")
	default:
	}
	observer, ok := h.extractor.(fwkdl.InitialSyncNotificationExtractor)
	if !ok {
		t.Fatalf("extractor %T does not implement InitialSyncNotificationExtractor", h.extractor)
	}
	observer.InitialSyncDone()
	select {
	case <-h.d.Ready():
	default:
		t.Fatal("Ready not closed after InitialSyncDone")
	}
	if h.n.get(d0ID) == nil {
		t.Fatal("initial endpoint missing when Ready closed")
	}
}

func TestDumpStateOmitsAddresses(t *testing.T) {
	h := start(t, testParams)
	h.apply(slice("model-server-d0", "d0", "2001:db8::20", true, nil))
	raw, err := h.d.DumpState()
	if err != nil {
		t.Fatal(err)
	}
	var st fwkplugin.EndpointIdentitiesDump
	if err := json.Unmarshal(raw, &st); err != nil {
		t.Fatal(err)
	}
	if st.TotalEndpoints != 1 || len(st.Endpoints) != 1 || st.Endpoints[0] != d0ID.String() {
		t.Errorf("state = %+v", st)
	}
	if strings.Contains(string(raw), "2001:db8::20") {
		t.Errorf("state leaks address: %s", raw)
	}
}

func TestDataParallelRanks(t *testing.T) {
	h := start(t, testParams)
	s := slice("model-server-d0", "d0", "2001:db8::20", true, map[string]string{"llm-d.ai/role": "decode"})
	s.Annotations = map[string]string{fwkdl.DataParallelSizeLocalAnnotation: "4"}
	h.apply(s)

	if got := h.n.len(); got != 4 {
		t.Fatalf("endpoints = %d, want 4", got)
	}
	for rank := range 4 {
		id := types.NamespacedName{Namespace: testNamespace, Name: fmt.Sprintf("%s.d0-rank-%d", testService, rank)}
		m := h.n.get(id)
		if m == nil {
			t.Fatalf("rank endpoint %s missing", id)
		}
		if m.Name != testService+".d0" {
			t.Errorf("rank %d: Name = %q, want %q", rank, m.Name, testService+".d0")
		}
		if m.Address != "2001:db8::20" || m.Port != "9080" || m.MetricsHost != "[2001:db8::20]:9080" {
			t.Errorf("rank %d: unexpected address/port/metricsHost: %+v", rank, m)
		}
		if m.RankIndex != rank || !m.RankByHeader || m.RankSpace != routing.DataParallelRankSpaceLocal {
			t.Errorf("rank %d: got RankIndex=%d RankByHeader=%v RankSpace=%q, want %d/true/%q", rank, m.RankIndex, m.RankByHeader, m.RankSpace, rank, routing.DataParallelRankSpaceLocal)
		}
		if m.Labels["llm-d.ai/role"] != "decode" {
			t.Errorf("rank %d: labels = %v", rank, m.Labels)
		}
	}

	// Re-applying an unchanged slice must not upsert again.
	before := h.n.upsertCount()
	h.apply(s.DeepCopy())
	if got := h.n.upsertCount(); got != before {
		t.Errorf("unchanged rank slice caused %d extra upserts", got-before)
	}
}

func TestDataParallelRanksSizeOne(t *testing.T) {
	h := start(t, testParams)
	s := slice("model-server-d0", "d0", "2001:db8::20", true, nil)
	s.Annotations = map[string]string{fwkdl.DataParallelSizeLocalAnnotation: " 1 "}
	h.apply(s)

	if got := h.n.len(); got != 1 {
		t.Fatalf("endpoints = %d, want 1", got)
	}
	m := h.n.get(d0ID)
	if m == nil {
		t.Fatalf("endpoint %s missing", d0ID)
	}
	if m.RankIndex != 0 || m.RankByHeader {
		t.Errorf("got RankIndex=%d RankByHeader=%v, want 0/false", m.RankIndex, m.RankByHeader)
	}
}

func TestDataParallelRanksInvalidAnnotationSkipsSlice(t *testing.T) {
	for _, tc := range []struct {
		name  string
		value string
	}{
		{name: "empty", value: ""},
		{name: "zero", value: "0"},
		{name: "negative", value: "-1"},
		{name: "above_max", value: "65"},
		{name: "non_int", value: "abc"},
	} {
		bad := tc.value
		t.Run(tc.name, func(t *testing.T) {
			h := start(t, testParams)
			// Start with a valid slice so we also verify an invalid update removes it.
			good := slice("model-server-d0", "d0", "2001:db8::20", true, nil)
			h.apply(good)
			if got := h.n.len(); got != 1 {
				t.Fatalf("initial endpoints = %d, want 1", got)
			}

			updated := good.DeepCopy()
			updated.Annotations = map[string]string{fwkdl.DataParallelSizeLocalAnnotation: bad}
			h.apply(updated)
			if got := h.n.len(); got != 0 {
				t.Fatalf("annotation %q: endpoints = %d, want 0", bad, got)
			}
		})
	}
}

func TestDataParallelRanksLiveTransitions(t *testing.T) {
	h := start(t, testParams)
	s := slice("model-server-d0", "d0", "2001:db8::20", true, nil)
	h.apply(s)
	if h.n.len() != 1 || h.n.get(d0ID) == nil {
		t.Fatalf("initial state: len=%d d0=%+v", h.n.len(), h.n.get(d0ID))
	}

	// Expand 1 -> 4 ranks: original unranked ID is deleted, 4 rank IDs added.
	s4 := s.DeepCopy()
	s4.Annotations = map[string]string{fwkdl.DataParallelSizeLocalAnnotation: "4"}
	h.apply(s4)
	if h.n.len() != 4 || h.n.get(d0ID) != nil {
		t.Fatalf("after 1->4: len=%d d0=%+v", h.n.len(), h.n.get(d0ID))
	}

	// Shrink 4 -> 2 ranks: ranks 2 and 3 are deleted, ranks 0 and 1 remain.
	s2 := s.DeepCopy()
	s2.Annotations = map[string]string{fwkdl.DataParallelSizeLocalAnnotation: "2"}
	h.apply(s2)
	if h.n.len() != 2 {
		t.Fatalf("after 4->2: len=%d, want 2", h.n.len())
	}
	for _, rank := range []int{0, 1} {
		id := types.NamespacedName{Namespace: testNamespace, Name: fmt.Sprintf("%s.d0-rank-%d", testService, rank)}
		if h.n.get(id) == nil {
			t.Errorf("after 4->2: missing rank %d", rank)
		}
	}
	for _, rank := range []int{2, 3} {
		id := types.NamespacedName{Namespace: testNamespace, Name: fmt.Sprintf("%s.d0-rank-%d", testService, rank)}
		if h.n.get(id) != nil {
			t.Errorf("after 4->2: stale rank %d still present", rank)
		}
	}

	// Collapse 2 -> 1: rank IDs deleted, original unranked ID restored.
	s1 := s.DeepCopy()
	s1.Annotations = map[string]string{fwkdl.DataParallelSizeLocalAnnotation: "1"}
	h.apply(s1)
	if h.n.len() != 1 || h.n.get(d0ID) == nil || h.n.get(d0ID).RankByHeader {
		t.Fatalf("after 2->1: len=%d d0=%+v", h.n.len(), h.n.get(d0ID))
	}
}

func TestDataParallelStartRankLabel(t *testing.T) {
	p := testParams
	p.DataParallelStartRankLabel = "leaderworkerset.sigs.k8s.io/worker-index"
	h := start(t, p)

	s := slice("model-server-d1", "d1", "2001:db8::21", true, map[string]string{
		"leaderworkerset.sigs.k8s.io/worker-index": "1",
	})
	s.Annotations = map[string]string{fwkdl.DataParallelSizeLocalAnnotation: "4"}
	h.apply(s)

	if got := h.n.len(); got != 4 {
		t.Fatalf("endpoints = %d, want 4", got)
	}
	// Endpoint IDs use the local rank index (0..N-1), matching Pod discovery,
	// while RankIndex holds the global rank (startRank + localRank).
	for localRank := range 4 {
		id := types.NamespacedName{Namespace: testNamespace, Name: fmt.Sprintf("%s.d1-rank-%d", testService, localRank)}
		m := h.n.get(id)
		if m == nil {
			t.Fatalf("rank endpoint %s missing", id)
		}
		if m.Name != testService+".d1" {
			t.Errorf("localRank %d: Name = %q, want %q", localRank, m.Name, testService+".d1")
		}
		wantRank := 4 + localRank
		if m.RankIndex != wantRank || !m.RankByHeader || m.RankSpace != routing.DataParallelRankSpaceGlobal {
			t.Errorf("localRank %d: got RankIndex=%d RankByHeader=%v RankSpace=%q, want %d/true/%q", localRank, m.RankIndex, m.RankByHeader, m.RankSpace, wantRank, routing.DataParallelRankSpaceGlobal)
		}
	}

	// Updating the start-rank label updates RankIndex in place on the same IDs.
	before := h.n.upsertCount()
	sMoved := s.DeepCopy()
	sMoved.Labels["leaderworkerset.sigs.k8s.io/worker-index"] = "2"
	h.apply(sMoved)
	if got := h.n.upsertCount(); got != before+4 {
		t.Fatalf("start-rank change caused %d upserts, want 4", got-before)
	}
	for localRank := range 4 {
		id := types.NamespacedName{Namespace: testNamespace, Name: fmt.Sprintf("%s.d1-rank-%d", testService, localRank)}
		if m := h.n.get(id); m == nil || m.RankIndex != 8+localRank {
			t.Errorf("after label change localRank %d: endpoint = %+v, want RankIndex=%d", localRank, m, 8+localRank)
		}
	}

	// A slice with size 1 does not require the start-rank label.
	s1 := slice("model-server-d0", "d0", "2001:db8::20", true, nil)
	s1.Annotations = map[string]string{fwkdl.DataParallelSizeLocalAnnotation: "1"}
	h.apply(s1)
	if h.n.get(d0ID) == nil {
		t.Fatal("size-1 slice without start-rank label was skipped")
	}

	// Missing, negative, non-integer, or overflowing start-rank labels skip the slice.
	for _, tc := range []struct {
		name   string
		labels map[string]string
	}{
		{name: "missing", labels: nil},
		{name: "negative", labels: map[string]string{"leaderworkerset.sigs.k8s.io/worker-index": "-1"}},
		{name: "non_int", labels: map[string]string{"leaderworkerset.sigs.k8s.io/worker-index": "two"}},
		{name: "overflow", labels: map[string]string{"leaderworkerset.sigs.k8s.io/worker-index": "9223372036854775807"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			hb := start(t, p)
			sb := slice("model-server-bad", "bad", "2001:db8::99", true, tc.labels)
			sb.Annotations = map[string]string{fwkdl.DataParallelSizeLocalAnnotation: "4"}
			hb.apply(sb)
			if got := hb.n.len(); got != 0 {
				t.Fatalf("%s: endpoints = %d, want 0", tc.name, got)
			}
		})
	}
}

func TestDataParallelStartRankLabelSkipsMultiEndpointSlice(t *testing.T) {
	p := testParams
	p.DataParallelStartRankLabel = "leaderworkerset.sigs.k8s.io/worker-index"
	h := start(t, p)

	s := slice("model-server-multi", "d0", "2001:db8::20", true, map[string]string{
		"leaderworkerset.sigs.k8s.io/worker-index": "1",
	})
	s.Annotations = map[string]string{fwkdl.DataParallelSizeLocalAnnotation: "4"}
	s.Endpoints = append(s.Endpoints, discoveryv1.Endpoint{
		Addresses:  []string{"2001:db8::21"},
		Hostname:   ptr.To("d1"),
		Conditions: discoveryv1.EndpointConditions{Ready: ptr.To(true)},
	})
	h.apply(s)
	if got := h.n.len(); got != 0 {
		t.Fatalf("multi-endpoint slice with dataParallelStartRankLabel: endpoints = %d, want 0", got)
	}

	// If the extra endpoint becomes unready, only one usable endpoint remains and
	// the slice is accepted.
	sOneUsable := s.DeepCopy()
	sOneUsable.Endpoints[1].Conditions.Ready = ptr.To(false)
	h.apply(sOneUsable)
	if got := h.n.len(); got != 4 {
		t.Fatalf("single usable endpoint remaining: endpoints = %d, want 4", got)
	}
}

func dpSlice(name, host, addr, size, worker, group string) *discoveryv1.EndpointSlice {
	labels := map[string]string{"dp-index": worker}
	if group != "" {
		labels = map[string]string{podutil.LWSNameLabel: "prefill", podutil.LWSGroupIndexLabel: group, podutil.LWSWorkerIndexLabel: worker}
	}
	s := slice(name, host, addr, true, labels)
	s.Annotations = map[string]string{fwkdl.DataParallelSizeLocalAnnotation: size}
	return s
}

func (h *harness) checkGlobalRanks(want map[string][]int) {
	t, n := h.t, h.n
	t.Helper()
	count := 0
	for host, ranks := range want {
		for i, rank := range ranks {
			count++
			id := types.NamespacedName{Namespace: testNamespace, Name: fmt.Sprintf("%s.%s-rank-%d", testService, host, i)}
			if m := n.get(id); m == nil || !m.RankByHeader || m.RankSpace != routing.DataParallelRankSpaceGlobal || m.RankIndex != rank {
				t.Errorf("endpoint %s = %+v, want global rank %d", id, m, rank)
			}
		}
	}
	// Extract waits for reconciliation, so all notifications have been recorded.
	if got := n.len(); got != count || len(n.dups) != 0 {
		t.Errorf("got %d endpoints, want %d, duplicate ranks %v during %v", got, count, n.dups, n.events)
	}
}

func TestDataParallelStartRankOverlap(t *testing.T) {
	first := dpSlice("a", "d0", "2001:db8::20", "4", "0", "0")
	four := []int{0, 1, 2, 3}
	for _, tc := range []struct {
		name, label string
		a, b        *discoveryv1.EndpointSlice
		want        map[string][]int
	}{
		{"same_group_overlap", podutil.LWSWorkerIndexLabel, first,
			dpSlice("b", "d1", "2001:db8::21", "2", "1", "0"), map[string][]int{"d0": four}},
		{"independent_lws_groups", podutil.LWSWorkerIndexLabel, first,
			dpSlice("b", "d1", "2001:db8::21", "4", "0", "1"), map[string][]int{"d0": four, "d1": four}},
		{"non_lws_same_start_rank", "dp-index", dpSlice("a", "d0", "2001:db8::20", "2", "1", ""),
			dpSlice("b", "d1", "2001:db8::21", "2", "1", ""), map[string][]int{"d0": {2, 3}, "d1": {2, 3}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := testParams
			p.DataParallelStartRankLabel = tc.label
			h := start(t, p)
			h.apply(tc.a, tc.b)
			h.checkGlobalRanks(tc.want)
		})
	}
}

func TestDataParallelStartRankHandoffAndSwap(t *testing.T) {
	p := testParams
	p.DataParallelStartRankLabel = podutil.LWSWorkerIndexLabel
	for name, kind := range map[string]fwkdl.EventType{
		"event_delete":       fwkdl.EventDelete,
		"terminating_update": fwkdl.EventAddOrUpdate,
	} {
		t.Run(name, func(t *testing.T) {
			h := start(t, p)
			old := dpSlice("m-old", "m-old", "2001:db8::20", "2", "1", "0")
			h.apply(old, dpSlice("z-new", "z-new", "2001:db8::21", "2", "1", "0"))
			h.checkGlobalRanks(map[string][]int{"m-old": {2, 3}})
			h.n.events = nil
			old.Endpoints[0].Conditions.Terminating = ptr.To(kind == fwkdl.EventAddOrUpdate)
			h.notify(kind, old)
			want := []string{"delete:" + testService + ".m-old-rank-0", "delete:" + testService + ".m-old-rank-1",
				"upsert:" + testService + ".z-new-rank-0", "upsert:" + testService + ".z-new-rank-1"}
			if !slices.Equal(h.n.events, want) {
				t.Errorf("got %v, want %v", h.n.events, want)
			}
			h.checkGlobalRanks(map[string][]int{"z-new": {2, 3}})
		})
	}

	for _, tc := range []struct {
		name, secondWorker string
		atomic             bool
	}{
		{"shift_slice_order_opposite_endpoint_id", "1", false},
		{"cyclic_two_way_swap", "2", true},
		{"sequential_two_way_swap", "2", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := start(t, p)
			a := dpSlice("m-old", "m-old", "2001:db8::20", "2", "1", "0")
			b := dpSlice("z-new", "a-new", "2001:db8::21", "2", tc.secondWorker, "0")
			h.apply(a, b)
			a.Labels[podutil.LWSWorkerIndexLabel], b.Labels[podutil.LWSWorkerIndexLabel] = "2", "1"
			switch {
			case tc.atomic:
				// Apply both changes in one reconciliation with the event loop stopped.
				h.cancel()
				<-h.d.stopped
				for _, s := range []*discoveryv1.EndpointSlice{a, b} {
					h.d.slices[types.NamespacedName{Namespace: testNamespace, Name: s.Name}] = s
				}
				h.d.reconcile(t.Context(), h.n)
			case tc.secondWorker == "2":
				h.apply(a, b)
			default:
				h.apply(a)
			}
			h.checkGlobalRanks(map[string][]int{"a-new": {2, 3}, "m-old": {4, 5}})
		})
	}
}

func TestSameEndpoint_DetectsRankSpaceChange(t *testing.T) {
	a := &fwkdl.EndpointMetadata{RankByHeader: true, RankSpace: routing.DataParallelRankSpaceLocal}
	b := a.Clone()
	b.RankSpace = routing.DataParallelRankSpaceGlobal
	if !sameEndpoint(a, a.Clone()) || sameEndpoint(a, b) {
		t.Fatal("only the equal rank spaces should match")
	}
}

func TestDataParallelRanksDuplicateEndpointDifferentSizes(t *testing.T) {
	for _, tc := range []struct {
		name      string
		sizeA     string
		sizeB     string
		wantCount int
		wantRank0 bool
	}{
		{name: "unranked_wins_over_ranked", sizeA: "", sizeB: "4", wantCount: 1, wantRank0: false},
		{name: "ranked_wins_over_unranked", sizeA: "4", sizeB: "", wantCount: 4, wantRank0: true},
		{name: "smaller_ranked_wins_over_larger_ranked", sizeA: "2", sizeB: "4", wantCount: 2, wantRank0: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := start(t, testParams)
			sA := slice("model-server-a", "d0", "2001:db8::20", true, nil)
			if tc.sizeA != "" {
				sA.Annotations = map[string]string{fwkdl.DataParallelSizeLocalAnnotation: tc.sizeA}
			}
			sB := slice("model-server-b", "d0", "2001:db8::20", true, nil)
			if tc.sizeB != "" {
				sB.Annotations = map[string]string{fwkdl.DataParallelSizeLocalAnnotation: tc.sizeB}
			}
			// Apply in reverse order to confirm deterministic sort-order precedence.
			h.apply(sB, sA)
			if got := h.n.len(); got != tc.wantCount {
				t.Fatalf("endpoints = %d, want %d", got, tc.wantCount)
			}
			rank0ID := types.NamespacedName{Namespace: testNamespace, Name: testService + ".d0-rank-0"}
			if tc.wantRank0 {
				if h.n.get(rank0ID) == nil || h.n.get(d0ID) != nil {
					t.Fatalf("expected ranked endpoints only; d0=%+v rank0=%+v", h.n.get(d0ID), h.n.get(rank0ID))
				}
			} else {
				if h.n.get(d0ID) == nil || h.n.get(rank0ID) != nil {
					t.Fatalf("expected unranked endpoint only; d0=%+v rank0=%+v", h.n.get(d0ID), h.n.get(rank0ID))
				}
			}
		})
	}
}
