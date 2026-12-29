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

package k8speer

import (
	"context"
	"encoding/json"
	"os"
	"testing"
	"testing/synctest"
	"time"

	"github.com/google/go-cmp/cmp"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/statesync"
)

type testRegistrar struct {
	registration fwkdl.PendingRegistration
}

func (r *testRegistrar) Register(reg fwkdl.PendingRegistration) error {
	r.registration = reg
	return nil
}

func TestFactoryUsesHostnameWhenPodIPUnset(t *testing.T) {
	t.Setenv("NAMESPACE", "ns")
	t.Setenv("POD_IP", "")
	t.Setenv("POD_NAME", "")

	plugin, err := Factory("peer-disc", fwkplugin.StrictDecoder(
		json.RawMessage(`{"selector":"app=epp","port":"9002","namespace":"ns"}`)), nil)
	if err != nil {
		t.Fatalf("Factory: %v", err)
	}
	peerPlugin := plugin.(*Plugin)
	if peerPlugin.selfName == "" {
		t.Fatal("selfName is empty")
	}
	if peerPlugin.acceptsPod(makePod(peerPlugin.selfName, "ns", "10.0.0.1", map[string]string{"app": "epp"}, true)) {
		t.Fatal("plugin accepts self Pod when POD_IP is unset")
	}
}

func TestFactoryReportsOwnPodAsSelfID(t *testing.T) {
	t.Setenv("NAMESPACE", "ns")
	t.Setenv("POD_IP", "10.0.0.1")
	hostname, err := os.Hostname()
	if err != nil {
		t.Fatalf("Hostname: %v", err)
	}

	tests := []struct {
		name    string
		podName string
		want    string
	}{
		{name: "pod_name_env", podName: "epp-0", want: "epp-0"},
		{name: "hostname_without_pod_name", podName: "", want: hostname},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("POD_NAME", tc.podName)
			plugin, err := Factory("peer-disc", fwkplugin.StrictDecoder(
				json.RawMessage(`{"selector":"app=epp","port":"9002","namespace":"ns"}`)), nil)
			if err != nil {
				t.Fatalf("Factory: %v", err)
			}
			want := types.NamespacedName{Namespace: "ns", Name: tc.want}
			if got := plugin.(*Plugin).SelfID(); got != want {
				t.Fatalf("SelfID() = %v, want %v", got, want)
			}
		})
	}
}

func TestFactoryRejectsInvalidPort(t *testing.T) {
	t.Setenv("NAMESPACE", "ns")
	t.Setenv("POD_IP", "10.0.0.1")

	for _, port := range []string{"0", "65536", "invalid"} {
		t.Run(port, func(t *testing.T) {
			_, err := Factory("peer-disc", fwkplugin.StrictDecoder(json.RawMessage(
				`{"selector":"app=epp","port":"`+port+`","namespace":"ns"}`)), nil)
			if err == nil {
				t.Fatal("Factory error = nil, want invalid port error")
			}
		})
	}
}

func TestFactoryRejectsNamespaceMismatch(t *testing.T) {
	t.Setenv("NAMESPACE", "actual-ns")
	t.Setenv("POD_IP", "10.0.0.1")

	_, err := Factory("peer-disc", fwkplugin.StrictDecoder(
		json.RawMessage(`{"selector":"app=epp","port":"9002","namespace":"configured-ns"}`)), nil)
	if err == nil {
		t.Fatal("Factory error = nil, want namespace mismatch error")
	}
}

func TestPodExtractorFiltersAndTracksPeers(t *testing.T) {
	t.Setenv("NAMESPACE", "ns")
	t.Setenv("POD_IP", "10.0.0.1")
	plugin, err := Factory("peer-disc", fwkplugin.StrictDecoder(
		json.RawMessage(`{"selector":"app=epp","port":"9002","namespace":"ns"}`)), nil)
	if err != nil {
		t.Fatalf("Factory: %v", err)
	}
	peerPlugin := plugin.(*Plugin)

	var registrar testRegistrar
	if err := peerPlugin.RegisterDependencies(&registrar); err != nil {
		t.Fatalf("RegisterDependencies: %v", err)
	}
	extractor := registrar.registration.Extractor.(fwkdl.NotificationExtractor)

	ctx := t.Context()

	// Extract blocks on the unbuffered events channel until Start receives,
	// so run it in a goroutine and read the event it emits.
	extract := func(event fwkdl.NotificationEvent) peerEvent {
		errCh := make(chan error, 1)
		go func() { errCh <- extractor.Extract(ctx, event) }()
		ev := <-peerPlugin.events
		if err := <-errCh; err != nil {
			t.Fatalf("Extract: %v", err)
		}
		return ev
	}

	peer := makePod("peer", "ns", "10.0.0.2", map[string]string{"app": "epp"}, true)
	ev := extract(fwkdl.NotificationEvent{Type: fwkdl.EventAddOrUpdate, Object: toUnstructured(t, peer)})
	if ev.kind != fwkdl.EventAddOrUpdate || ev.peer == nil || ev.peer.Address != "10.0.0.2" {
		t.Fatalf("event = %+v, want upsert of 10.0.0.2", ev)
	}

	notReady := makePod("not-ready", "ns", "10.0.0.3", map[string]string{"app": "epp"}, false)
	ev = extract(fwkdl.NotificationEvent{Type: fwkdl.EventAddOrUpdate, Object: toUnstructured(t, notReady)})
	if ev.kind != fwkdl.EventDelete || ev.id.Name != "not-ready" {
		t.Fatalf("event = %+v, want delete of not-ready", ev)
	}

	ev = extract(fwkdl.NotificationEvent{Type: fwkdl.EventDelete, Object: toUnstructured(t, peer)})
	if ev.kind != fwkdl.EventDelete || ev.id.Name != "peer" {
		t.Fatalf("event = %+v, want delete of peer", ev)
	}

	unknown := fwkdl.NotificationEvent{Type: fwkdl.EventType(99), Object: toUnstructured(t, peer)}
	if err := extractor.Extract(ctx, unknown); err == nil {
		t.Fatal("Extract unknown event type: want error")
	}

	// Pods in other namespaces return without a handoff. Nothing reads the
	// events channel here, so a handoff would block until the deadline.
	shortCtx, cancel := context.WithTimeout(ctx, 100*time.Millisecond)
	defer cancel()
	other := makePod("other", "other-ns", "10.0.0.4", map[string]string{"app": "epp"}, true)
	for _, eventType := range []fwkdl.EventType{fwkdl.EventAddOrUpdate, fwkdl.EventDelete} {
		event := fwkdl.NotificationEvent{Type: eventType, Object: toUnstructured(t, other)}
		if err := extractor.Extract(shortCtx, event); err != nil {
			t.Fatalf("Extract pod in other namespace (type %v): %v", eventType, err)
		}
	}
}

func TestApplyPeerEvent(t *testing.T) {
	store := statesync.NewMemoryPeerStore()
	notifier := fwkdl.NewPeerNotifier(store)
	id := types.NamespacedName{Name: "epp-1", Namespace: "ns"}

	upsert := peerEvent{kind: fwkdl.EventAddOrUpdate, peer: &fwkdl.PeerMetadata{ID: id, Address: "10.0.0.2"}}
	if err := apply(notifier, upsert); err != nil {
		t.Fatalf("apply upsert: %v", err)
	}
	if got := store.Peers(); len(got) != 1 || got[0].Address != "10.0.0.2" {
		t.Fatalf("peers = %+v, want peer 10.0.0.2", got)
	}

	if err := apply(notifier, peerEvent{kind: fwkdl.EventDelete, id: id}); err != nil {
		t.Fatalf("apply delete: %v", err)
	}
	if got := store.Peers(); len(got) != 0 {
		t.Fatalf("peers after delete = %+v, want none", got)
	}

	if err := apply(notifier, peerEvent{kind: fwkdl.EventType(99)}); err == nil {
		t.Fatal("apply unknown kind: want error")
	}
}

// blockingPeerStore holds PeerUpsert of the named peer until release is closed.
type blockingPeerStore struct {
	*statesync.MemoryPeerStore
	name    string
	release chan struct{}
}

func (s *blockingPeerStore) PeerUpsert(ctx context.Context, meta *fwkdl.PeerMetadata) {
	if meta.ID.Name == s.name {
		<-s.release
	}
	s.MemoryPeerStore.PeerUpsert(ctx, meta)
}

func newSyncTestPlugin(t *testing.T) (*Plugin, fwkdl.NotificationExtractor) {
	t.Helper()
	plugin, err := Factory("peer-disc", fwkplugin.StrictDecoder(
		json.RawMessage(`{"selector":"app=epp","port":"9002","namespace":"ns"}`)), nil)
	if err != nil {
		t.Fatalf("Factory: %v", err)
	}
	peerPlugin := plugin.(*Plugin)
	var registrar testRegistrar
	if err := peerPlugin.RegisterDependencies(&registrar); err != nil {
		t.Fatalf("RegisterDependencies: %v", err)
	}
	return peerPlugin, registrar.registration.Extractor.(fwkdl.NotificationExtractor)
}

func isReady(p *Plugin) bool {
	select {
	case <-p.Ready():
		return true
	default:
		return false
	}
}

func initialSyncDone(t *testing.T, extractor fwkdl.NotificationExtractor) {
	t.Helper()
	observer, ok := extractor.(fwkdl.InitialSyncNotificationExtractor)
	if !ok {
		t.Fatal("extractor does not implement InitialSyncNotificationExtractor")
	}
	observer.InitialSyncDone()
}

func TestReadyClosesAfterInitialPeersAreStored(t *testing.T) {
	t.Setenv("NAMESPACE", "ns")
	t.Setenv("POD_IP", "10.0.0.1")

	synctest.Test(t, func(t *testing.T) {
		peerPlugin, extractor := newSyncTestPlugin(t)
		store := &blockingPeerStore{
			MemoryPeerStore: statesync.NewMemoryPeerStore(),
			name:            "peer-c",
			release:         make(chan struct{}),
		}
		go func() { _ = peerPlugin.Start(t.Context(), fwkdl.NewPeerNotifier(store)) }()

		synctest.Wait()
		if isReady(peerPlugin) {
			t.Fatal("Ready closed after Start, before the initial sync")
		}

		extract := func(name, ip string) {
			pod := makePod(name, "ns", ip, map[string]string{"app": "epp"}, true)
			event := fwkdl.NotificationEvent{Type: fwkdl.EventAddOrUpdate, Object: toUnstructured(t, pod)}
			if err := extractor.Extract(t.Context(), event); err != nil {
				t.Fatalf("Extract %s: %v", name, err)
			}
		}
		extract("peer-a", "10.0.0.2")
		extract("peer-b", "10.0.0.3")
		synctest.Wait()
		if isReady(peerPlugin) {
			t.Error("Ready closed before the initial sync was done")
		}
		// Extract returns while the store is still blocked on peer-c.
		extract("peer-c", "10.0.0.4")
		initialSyncDone(t, extractor)

		synctest.Wait()
		if isReady(peerPlugin) {
			t.Error("Ready closed before the last initial peer was stored")
		}

		close(store.release)
		<-peerPlugin.Ready()
		want := []fwkdl.PeerMetadata{
			{ID: types.NamespacedName{Namespace: "ns", Name: "peer-a"}, Address: "10.0.0.2", Port: "9002"},
			{ID: types.NamespacedName{Namespace: "ns", Name: "peer-b"}, Address: "10.0.0.3", Port: "9002"},
			{ID: types.NamespacedName{Namespace: "ns", Name: "peer-c"}, Address: "10.0.0.4", Port: "9002"},
		}
		if diff := cmp.Diff(want, store.Peers()); diff != "" {
			t.Errorf("peers when Ready closes (-want +got):\n%s", diff)
		}

		extract("peer-d", "10.0.0.5")
		synctest.Wait()
		if got := len(store.Peers()); got != 4 {
			t.Errorf("peers after a Pod is added once Ready is closed = %d, want 4", got)
		}
	})
}

// The runtime reports an empty initial list during controller start-up, which
// can run before Start.
func TestReadyClosesWhenEmptyInitialSyncPrecedesStart(t *testing.T) {
	t.Setenv("NAMESPACE", "ns")
	t.Setenv("POD_IP", "10.0.0.1")

	synctest.Test(t, func(t *testing.T) {
		peerPlugin, extractor := newSyncTestPlugin(t)
		initialSyncDone(t, extractor)
		synctest.Wait()
		if isReady(peerPlugin) {
			t.Error("Ready closed before Start")
		}

		ctx, cancel := context.WithCancel(t.Context())
		errCh := make(chan error, 1)
		go func() { errCh <- peerPlugin.Start(ctx, nil) }()
		<-peerPlugin.Ready()

		cancel()
		if err := <-errCh; err != nil {
			t.Errorf("Start: %v", err)
		}
	})
}

// synctest fails the test if InitialSyncDone leaves a goroutine behind.
func TestInitialSyncDoneWithoutStartLeaksNoGoroutine(t *testing.T) {
	t.Setenv("NAMESPACE", "ns")
	t.Setenv("POD_IP", "10.0.0.1")

	synctest.Test(t, func(t *testing.T) {
		_, extractor := newSyncTestPlugin(t)
		initialSyncDone(t, extractor)
	})
}

// synctest.Wait returns only if Start blocks instead of spinning on the closed
// sync channel.
func TestSecondStartAndInitialSyncDoneDoNotPanic(t *testing.T) {
	t.Setenv("NAMESPACE", "ns")
	t.Setenv("POD_IP", "10.0.0.1")

	synctest.Test(t, func(t *testing.T) {
		peerPlugin, extractor := newSyncTestPlugin(t)
		for range 2 {
			initialSyncDone(t, extractor)
			ctx, cancel := context.WithCancel(t.Context())
			errCh := make(chan error, 1)
			go func() { errCh <- peerPlugin.Start(ctx, nil) }()
			synctest.Wait()
			if !isReady(peerPlugin) {
				t.Error("Ready is open while Start runs after the initial sync")
			}
			cancel()
			if err := <-errCh; err != nil {
				t.Errorf("Start: %v", err)
			}
		}
	})
}

func makePod(name, namespace, ip string, labels map[string]string, ready bool) *corev1.Pod {
	status := corev1.ConditionFalse
	if ready {
		status = corev1.ConditionTrue
	}
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: namespace, Labels: labels},
		Status: corev1.PodStatus{
			PodIP:      ip,
			Conditions: []corev1.PodCondition{{Type: corev1.PodReady, Status: status}},
		},
	}
}

func TestAcceptsPod(t *testing.T) {
	now := metav1.Now()
	matchingLabels := map[string]string{"app": "epp"}
	otherLabels := map[string]string{"app": "other"}

	podWith := func(name, ip string, labels map[string]string, phase corev1.PodPhase, ready bool, deleting bool) *corev1.Pod {
		p := makePod(name, "ns", ip, labels, ready)
		p.Status.Phase = phase
		if deleting {
			p.DeletionTimestamp = &now
		}
		return p
	}

	tests := []struct {
		name            string
		includeNotReady bool
		pod             *corev1.Pod
		want            bool
	}{
		{
			name:            "default_ready_pod_accepted",
			includeNotReady: false,
			pod:             podWith("peer", "10.0.0.2", matchingLabels, corev1.PodRunning, true, false),
			want:            true,
		},
		{
			name:            "default_not_ready_pod_rejected",
			includeNotReady: false,
			pod:             podWith("standby", "10.0.0.2", matchingLabels, corev1.PodRunning, false, false),
			want:            false,
		},
		{
			name:            "default_terminating_pod_rejected",
			includeNotReady: false,
			pod:             podWith("draining", "10.0.0.2", matchingLabels, corev1.PodRunning, true, true),
			want:            false,
		},
		{
			name:            "include_not_ready_running_standby_accepted",
			includeNotReady: true,
			pod:             podWith("standby", "10.0.0.2", matchingLabels, corev1.PodRunning, false, false),
			want:            true,
		},
		{
			name:            "include_not_ready_running_ready_accepted",
			includeNotReady: true,
			pod:             podWith("leader", "10.0.0.2", matchingLabels, corev1.PodRunning, true, false),
			want:            true,
		},
		{
			name:            "include_not_ready_terminating_rejected",
			includeNotReady: true,
			pod:             podWith("terminating", "10.0.0.2", matchingLabels, corev1.PodRunning, false, true),
			want:            false,
		},
		{
			name:            "include_not_ready_pending_rejected",
			includeNotReady: true,
			pod:             podWith("pending", "10.0.0.2", matchingLabels, corev1.PodPending, false, false),
			want:            false,
		},
		{
			name:            "include_not_ready_failed_rejected",
			includeNotReady: true,
			pod:             podWith("failed", "10.0.0.2", matchingLabels, corev1.PodFailed, false, false),
			want:            false,
		},
		{
			name:            "include_not_ready_succeeded_rejected",
			includeNotReady: true,
			pod:             podWith("succeeded", "10.0.0.2", matchingLabels, corev1.PodSucceeded, false, false),
			want:            false,
		},
		{
			name:            "include_not_ready_empty_ip_rejected",
			includeNotReady: true,
			pod:             podWith("no-ip", "", matchingLabels, corev1.PodRunning, false, false),
			want:            false,
		},
		{
			name:            "include_not_ready_self_ip_rejected",
			includeNotReady: true,
			pod:             podWith("self", "10.0.0.1", matchingLabels, corev1.PodRunning, false, false),
			want:            false,
		},
		{
			name:            "default_self_name_rejected",
			includeNotReady: false,
			pod:             podWith("epp-self", "10.0.0.9", matchingLabels, corev1.PodRunning, true, false),
			want:            false,
		},
		{
			name:            "include_not_ready_label_mismatch_rejected",
			includeNotReady: true,
			pod:             podWith("other", "10.0.0.2", otherLabels, corev1.PodRunning, false, false),
			want:            false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("NAMESPACE", "ns")
			t.Setenv("POD_IP", "10.0.0.1")
			t.Setenv("POD_NAME", "epp-self")
			raw, err := json.Marshal(params{
				Selector:        "app=epp",
				Port:            "9002",
				Namespace:       "ns",
				IncludeNotReady: tc.includeNotReady,
			})
			if err != nil {
				t.Fatalf("marshal params: %v", err)
			}
			plugin, err := Factory("peer-disc", fwkplugin.StrictDecoder(raw), nil)
			if err != nil {
				t.Fatalf("Factory: %v", err)
			}
			peerPlugin := plugin.(*Plugin)
			if got := peerPlugin.acceptsPod(tc.pod); got != tc.want {
				t.Fatalf("acceptsPod(%s) = %v, want %v", tc.pod.Name, got, tc.want)
			}
		})
	}
}

func TestPodExtractorIncludeNotReady(t *testing.T) {
	t.Setenv("NAMESPACE", "ns")
	t.Setenv("POD_IP", "10.0.0.1")
	plugin, err := Factory("peer-disc", fwkplugin.StrictDecoder(
		json.RawMessage(`{"selector":"app=epp","port":"9002","namespace":"ns","includeNotReady":true}`)), nil)
	if err != nil {
		t.Fatalf("Factory: %v", err)
	}
	peerPlugin := plugin.(*Plugin)

	var registrar testRegistrar
	if err := peerPlugin.RegisterDependencies(&registrar); err != nil {
		t.Fatalf("RegisterDependencies: %v", err)
	}
	extractor := registrar.registration.Extractor.(fwkdl.NotificationExtractor)
	ctx := t.Context()

	extract := func(event fwkdl.NotificationEvent) peerEvent {
		errCh := make(chan error, 1)
		go func() { errCh <- extractor.Extract(ctx, event) }()
		ev := <-peerPlugin.events
		if err := <-errCh; err != nil {
			t.Fatalf("Extract: %v", err)
		}
		return ev
	}

	standby := makePod("standby", "ns", "10.0.0.3", map[string]string{"app": "epp"}, false)
	standby.Status.Phase = corev1.PodRunning
	ev := extract(fwkdl.NotificationEvent{Type: fwkdl.EventAddOrUpdate, Object: toUnstructured(t, standby)})
	if ev.kind != fwkdl.EventAddOrUpdate || ev.peer == nil || ev.peer.Address != "10.0.0.3" {
		t.Fatalf("event = %+v, want upsert of standby 10.0.0.3", ev)
	}

	now := metav1.Now()
	standby.DeletionTimestamp = &now
	ev = extract(fwkdl.NotificationEvent{Type: fwkdl.EventAddOrUpdate, Object: toUnstructured(t, standby)})
	if ev.kind != fwkdl.EventDelete || ev.id.Name != "standby" {
		t.Fatalf("event = %+v, want delete of terminating standby", ev)
	}
}

func toUnstructured(t *testing.T, pod *corev1.Pod) *unstructured.Unstructured {
	t.Helper()
	obj, err := runtime.DefaultUnstructuredConverter.ToUnstructured(pod)
	if err != nil {
		t.Fatalf("convert pod: %v", err)
	}
	return &unstructured.Unstructured{Object: obj}
}
