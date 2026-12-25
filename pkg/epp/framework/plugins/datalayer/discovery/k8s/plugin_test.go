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

package k8s

import (
	"context"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	v1 "sigs.k8s.io/gateway-api-inference-extension/api/v1"

	"github.com/llm-d/llm-d-router/pkg/common"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
	podutil "github.com/llm-d/llm-d-router/pkg/epp/util/pod"
	poolutil "github.com/llm-d/llm-d-router/pkg/epp/util/pool"
	fwkgaie "github.com/llm-d/llm-d-router/test/framework/gaie"
	fwkk8s "github.com/llm-d/llm-d-router/test/framework/k8s"
)

const testNamespace = "pool-ns"

var (
	matchingLabels = map[string]string{"app": "vllm_v1"}

	poolGKNN = common.GKNN{
		NamespacedName: types.NamespacedName{Name: "pool1", Namespace: testNamespace},
		GroupKind:      schema.GroupKind{Group: v1.GroupVersion.Group, Kind: "InferencePool"},
	}

	basePod1  = fwkk8s.MakePod("pod1").Namespace(testNamespace).IP("address-1").ObjRef()
	basePod2  = fwkk8s.MakePod("pod2").Namespace(testNamespace).IP("address-2").ObjRef()
	basePod3  = fwkk8s.MakePod("pod3").Namespace(testNamespace).IP("address-3").ObjRef()
	basePod11 = fwkk8s.MakePod("pod1").Namespace(testNamespace).IP("address-11").ObjRef()
)

func newScheme(t *testing.T) *runtime.Scheme {
	t.Helper()
	scheme := runtime.NewScheme()
	require.NoError(t, clientgoscheme.AddToScheme(scheme))
	require.NoError(t, v1.Install(scheme))
	return scheme
}

func addOrUpdateNotification(t *testing.T, obj runtime.Object) fwkdl.NotificationEvent {
	t.Helper()
	content, err := runtime.DefaultUnstructuredConverter.ToUnstructured(obj)
	require.NoError(t, err)
	return fwkdl.NotificationEvent{Type: fwkdl.EventAddOrUpdate, Object: &unstructured.Unstructured{Object: content}}
}

// deleteNotification mirrors the notification controller, which reports a
// deleted object by name only.
func deleteNotification(gvk schema.GroupVersionKind, namespace, name string) fwkdl.NotificationEvent {
	u := &unstructured.Unstructured{}
	u.SetGroupVersionKind(gvk)
	u.SetNamespace(namespace)
	u.SetName(name)
	return fwkdl.NotificationEvent{Type: fwkdl.EventDelete, Object: u}
}

func endpointNames(ds datastore.Datastore) []string {
	endpoints := ds.PodList(datastore.AllPodsPredicate)
	names := make([]string, 0, len(endpoints))
	for _, ep := range endpoints {
		names = append(names, ep.GetMetadata().ID.Name)
	}
	return names
}

func podAddresses(ds datastore.Datastore) map[string]string {
	addresses := map[string]string{}
	for _, ep := range ds.PodList(datastore.AllPodsPredicate) {
		addresses[ep.GetMetadata().Name] = ep.GetMetadata().GetIPAddress()
	}
	return addresses
}

func newStaticSelectorPool() *datalayer.EndpointPool {
	pool := datalayer.NewEndpointPool(testNamespace, "pool1")
	pool.Selector = labels.SelectorFromSet(matchingLabels)
	pool.TargetPorts = []int{8000}
	return pool
}

func TestPodExtractor(t *testing.T) {
	tests := []struct {
		name          string
		existingPods  []*corev1.Pod
		event         func(t *testing.T) fwkdl.NotificationEvent
		wantAddresses map[string]string
	}{
		{
			name:         "add_new_pod",
			existingPods: []*corev1.Pod{basePod1, basePod2},
			event: func(t *testing.T) fwkdl.NotificationEvent {
				return addOrUpdateNotification(t, fwkk8s.FromBase(basePod3).Labels(matchingLabels).ReadyCondition().ObjRef())
			},
			wantAddresses: map[string]string{"pod1": "address-1", "pod2": "address-2", "pod3": "address-3"},
		},
		{
			name:         "update_pod_address",
			existingPods: []*corev1.Pod{basePod1, basePod2},
			event: func(t *testing.T) fwkdl.NotificationEvent {
				return addOrUpdateNotification(t, fwkk8s.FromBase(basePod11).Labels(matchingLabels).ReadyCondition().ObjRef())
			},
			wantAddresses: map[string]string{"pod1": "address-11", "pod2": "address-2"},
		},
		{
			name:         "remove_pod_with_deletion_timestamp",
			existingPods: []*corev1.Pod{basePod1, basePod2},
			event: func(t *testing.T) fwkdl.NotificationEvent {
				return addOrUpdateNotification(t, fwkk8s.FromBase(basePod1).Labels(matchingLabels).DeletionTimestamp().ReadyCondition().ObjRef())
			},
			wantAddresses: map[string]string{"pod2": "address-2"},
		},
		{
			name:         "remove_deleted_pod",
			existingPods: []*corev1.Pod{basePod1, basePod2},
			event: func(*testing.T) fwkdl.NotificationEvent {
				return deleteNotification(podGVK, testNamespace, "pod1")
			},
			wantAddresses: map[string]string{"pod2": "address-2"},
		},
		{
			name:         "skip_new_pod_that_is_not_ready",
			existingPods: []*corev1.Pod{basePod1, basePod2},
			event: func(t *testing.T) fwkdl.NotificationEvent {
				return addOrUpdateNotification(t, fwkk8s.FromBase(basePod3).Labels(matchingLabels).ObjRef())
			},
			wantAddresses: map[string]string{"pod1": "address-1", "pod2": "address-2"},
		},
		{
			name:         "remove_pod_that_does_not_match_selector",
			existingPods: []*corev1.Pod{basePod1, basePod2},
			event: func(t *testing.T) fwkdl.NotificationEvent {
				return addOrUpdateNotification(t, fwkk8s.FromBase(basePod1).Labels(map[string]string{"app": "other"}).ReadyCondition().ObjRef())
			},
			wantAddresses: map[string]string{"pod2": "address-2"},
		},
		{
			name:         "remove_pod_that_is_not_ready",
			existingPods: []*corev1.Pod{basePod1, basePod2},
			event: func(t *testing.T) fwkdl.NotificationEvent {
				return addOrUpdateNotification(t, fwkk8s.FromBase(basePod1).Labels(matchingLabels).ObjRef())
			},
			wantAddresses: map[string]string{"pod2": "address-2"},
		},
		{
			name:         "ignore_pod_in_other_namespace",
			existingPods: []*corev1.Pod{basePod1, basePod2},
			event: func(t *testing.T) fwkdl.NotificationEvent {
				return addOrUpdateNotification(t, fwkk8s.FromBase(basePod3).Namespace("other-ns").Labels(matchingLabels).ReadyCondition().ObjRef())
			},
			wantAddresses: map[string]string{"pod1": "address-1", "pod2": "address-2"},
		},
		{
			name:         "ignore_delete_in_other_namespace",
			existingPods: []*corev1.Pod{basePod1, basePod2},
			event: func(*testing.T) fwkdl.NotificationEvent {
				return deleteNotification(podGVK, "other-ns", "pod1")
			},
			wantAddresses: map[string]string{"pod1": "address-1", "pod2": "address-2"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			reader := fake.NewClientBuilder().WithScheme(newScheme(t)).Build()
			ds := datastore.NewDatastore(t.Context(), datalayer.NewTestRuntime(t, time.Second))
			require.NoError(t, ds.PoolSet(t.Context(), reader, newStaticSelectorPool()))
			for _, pod := range tt.existingPods {
				require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), pod))
			}
			p := NewStaticSelectorDiscovery(StaticSelectorPluginType, poolGKNN)
			p.Bind(ds, reader)

			ext := &podExtractor{discovery: &p.discovery}
			require.NoError(t, ext.Extract(t.Context(), tt.event(t)))
			assert.Equal(t, tt.wantAddresses, podAddresses(ds))
		})
	}
}

func TestPodExtractor_SkipsEventsBeforePoolSynced(t *testing.T) {
	ds := datastore.NewDatastore(t.Context(), datalayer.NewTestRuntime(t, time.Second))
	p := NewInferencePoolDiscovery(InferencePoolPluginType, poolGKNN)
	p.Bind(ds, fake.NewClientBuilder().WithScheme(newScheme(t)).Build())

	ext := &podExtractor{discovery: &p.discovery}
	event := addOrUpdateNotification(t, fwkk8s.FromBase(basePod1).Labels(matchingLabels).ReadyCondition().ObjRef())
	require.NoError(t, ext.Extract(t.Context(), event))
	assert.Empty(t, endpointNames(ds))
}

// TestPodExtractor_ErrorsOnRegistrationDrop verifies that a dropped endpoint
// registration surfaces as an error, so the notification controller retries
// the event (#2060).
func TestPodExtractor_ErrorsOnRegistrationDrop(t *testing.T) {
	reader := fake.NewClientBuilder().WithScheme(newScheme(t)).Build()
	// The factory stands in for a collector that is still registered for the
	// endpoint (upsert overlapping an in-flight delete) or fails to start.
	ds := datastore.NewDatastore(t.Context(), &datalayer.FakeEndpointFactory{
		NewEndpointFn: func(context.Context, *fwkdl.EndpointMetadata) fwkdl.Endpoint { return nil },
	})
	require.NoError(t, ds.PoolSet(t.Context(), reader, newStaticSelectorPool()))
	p := NewStaticSelectorDiscovery(StaticSelectorPluginType, poolGKNN)
	p.Bind(ds, reader)

	ext := &podExtractor{discovery: &p.discovery}
	event := addOrUpdateNotification(t, fwkk8s.FromBase(basePod1).Labels(matchingLabels).ReadyCondition().ObjRef())
	require.Error(t, ext.Extract(t.Context(), event))
	assert.Empty(t, endpointNames(ds))
}

func TestPodExtractor_DataParallelReplacementOrders(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name               string
		lws                bool
		newBeforeOld       bool
		useEventDelete     bool
		wantDuringOverlap  map[string]string
		wantFinalAddresses map[string]string
	}{
		{
			name:               "lws_new_before_old_deletion_timestamp",
			lws:                true,
			newBeforeOld:       true,
			wantDuringOverlap:  map[string]string{"old-w1": "10.0.0.1"},
			wantFinalAddresses: map[string]string{"new-w1": "10.0.0.2"},
		},
		{
			name:               "lws_new_before_old_event_delete",
			lws:                true,
			newBeforeOld:       true,
			useEventDelete:     true,
			wantDuringOverlap:  map[string]string{"old-w1": "10.0.0.1"},
			wantFinalAddresses: map[string]string{"new-w1": "10.0.0.2"},
		},
		{
			name:               "lws_old_deletion_timestamp_before_new",
			lws:                true,
			newBeforeOld:       false,
			wantDuringOverlap:  map[string]string{},
			wantFinalAddresses: map[string]string{"new-w1": "10.0.0.2"},
		},
		{
			name:               "non_lws_new_before_old_deletion_timestamp",
			lws:                false,
			newBeforeOld:       true,
			wantDuringOverlap:  map[string]string{"old-w1": "10.0.0.1", "new-w1": "10.0.0.2"},
			wantFinalAddresses: map[string]string{"new-w1": "10.0.0.2"},
		},
		{
			name:               "non_lws_old_deletion_timestamp_before_new",
			lws:                false,
			newBeforeOld:       false,
			wantDuringOverlap:  map[string]string{},
			wantFinalAddresses: map[string]string{"new-w1": "10.0.0.2"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			reader := fake.NewClientBuilder().WithScheme(newScheme(t)).Build()
			ds := datastore.NewDatastore(t.Context(), datalayer.NewTestRuntime(t, time.Second)).
				WithDataParallelStartRankLabel(podutil.LWSWorkerIndexLabel)
			require.NoError(t, ds.PoolSet(t.Context(), reader, newStaticSelectorPool()))

			p := NewStaticSelectorDiscovery(StaticSelectorPluginType, poolGKNN)
			p.Bind(ds, reader)
			ext := &podExtractor{discovery: &p.discovery}

			lbls := map[string]string{
				"app":                       "vllm_v1",
				podutil.LWSWorkerIndexLabel: "1",
			}
			if tc.lws {
				lbls[podutil.LWSNameLabel] = "prefill"
				lbls[podutil.LWSGroupIndexLabel] = "0"
			}
			makeDPPod := func(name, ip string) *corev1.Pod {
				pod := fwkk8s.MakePod(name).Namespace(testNamespace).IP(ip).Labels(lbls).ReadyCondition().ObjRef()
				pod.Annotations = map[string]string{fwkdl.DataParallelSizeLocalAnnotation: "2"}
				return pod
			}
			oldPod := makeDPPod("old-w1", "10.0.0.1")
			newPod := makeDPPod("new-w1", "10.0.0.2")

			require.NoError(t, ext.Extract(t.Context(), addOrUpdateNotification(t, oldPod)))
			require.Len(t, ds.PodList(datastore.AllPodsPredicate), 2)

			removeOld := func() {
				if tc.useEventDelete {
					require.NoError(t, ext.Extract(t.Context(), deleteNotification(podGVK, testNamespace, oldPod.Name)))
					return
				}
				termOld := fwkk8s.FromBase(oldPod).DeletionTimestamp().ReadyCondition().ObjRef()
				require.NoError(t, ext.Extract(t.Context(), addOrUpdateNotification(t, termOld)))
			}

			if tc.newBeforeOld {
				require.NoError(t, ext.Extract(t.Context(), addOrUpdateNotification(t, newPod)))
				assert.Equal(t, tc.wantDuringOverlap, podAddresses(ds))
				removeOld()
			} else {
				removeOld()
				assert.Equal(t, tc.wantDuringOverlap, podAddresses(ds))
				require.NoError(t, ext.Extract(t.Context(), addOrUpdateNotification(t, newPod)))
			}

			eps := ds.PodList(datastore.AllPodsPredicate)
			assert.Len(t, eps, 2)
			assert.Equal(t, tc.wantFinalAddresses, podAddresses(ds))
			for _, ep := range eps {
				assert.Equal(t, routing.DataParallelRankSpaceGlobal, ep.GetMetadata().RankSpace)
			}
		})
	}
}

func TestPoolExtractor(t *testing.T) {
	// The steps depend on each other, so they run in sequence rather than as a table.
	selectorV2 := map[string]string{"app": "vllm_v2"}
	pool1 := fwkgaie.MakeInferencePool("pool1").Namespace(testNamespace).Selector(matchingLabels).
		TargetPorts(8080).EndpointPickerRef("epp-service").ObjRef()
	otherPool := fwkgaie.MakeInferencePool("pool2").Namespace(testNamespace).Selector(matchingLabels).
		TargetPorts(8080).EndpointPickerRef("epp-service").ObjRef()
	reader := fake.NewClientBuilder().WithScheme(newScheme(t)).WithObjects(
		// Two ready Pods matching pool1.
		fwkk8s.MakePod("pod1").Namespace(testNamespace).Labels(matchingLabels).ReadyCondition().ObjRef(),
		fwkk8s.MakePod("pod2").Namespace(testNamespace).Labels(matchingLabels).ReadyCondition().ObjRef(),
		// A Pod matching pool1 that is not ready.
		fwkk8s.MakePod("pod3").Namespace(testNamespace).Labels(matchingLabels).ObjRef(),
		// A ready Pod matching pool1 outside its namespace.
		fwkk8s.MakePod("pod4").Namespace("other-ns").Labels(matchingLabels).ReadyCondition().ObjRef(),
		// A ready Pod matching the updated selector.
		fwkk8s.MakePod("pod5").Namespace(testNamespace).Labels(selectorV2).ReadyCondition().ObjRef(),
	).Build()

	ds := datastore.NewDatastore(t.Context(), datalayer.NewTestRuntime(t, time.Second))
	p := NewInferencePoolDiscovery(InferencePoolPluginType, poolGKNN)
	p.Bind(ds, reader)
	ext := &poolExtractor{plugin: p}

	// Another pool's events are ignored.
	require.NoError(t, ext.Extract(t.Context(), addOrUpdateNotification(t, otherPool)))
	assert.False(t, ds.PoolHasSynced())
	select {
	case <-p.Ready():
		t.Fatal("Ready closed before the pool was stored")
	default:
	}

	// Storing the pool adds its ready Pods and closes Ready.
	require.NoError(t, ext.Extract(t.Context(), addOrUpdateNotification(t, pool1)))
	gotPool, err := ds.PoolGet()
	require.NoError(t, err)
	assert.Equal(t, poolutil.InferencePoolToEndpointPool(pool1).Selector.String(), gotPool.Selector.String())
	assert.ElementsMatch(t, []string{"pod1-rank-0", "pod2-rank-0"}, endpointNames(ds))
	select {
	case <-p.Ready():
	default:
		t.Fatal("Ready not closed after the pool was stored")
	}

	// A selector change resyncs the Pods.
	pool1.Spec.Selector = v1.LabelSelector{MatchLabels: map[v1.LabelKey]v1.LabelValue{"app": "vllm_v2"}}
	require.NoError(t, ext.Extract(t.Context(), addOrUpdateNotification(t, pool1)))
	assert.ElementsMatch(t, []string{"pod5-rank-0"}, endpointNames(ds))

	// A target port change keeps the matching Pods.
	pool1.Spec.TargetPorts = []v1.Port{{Number: 9090}}
	require.NoError(t, ext.Extract(t.Context(), addOrUpdateNotification(t, pool1)))
	gotPool, err = ds.PoolGet()
	require.NoError(t, err)
	assert.Equal(t, []int{9090}, gotPool.TargetPorts)
	assert.ElementsMatch(t, []string{"pod5-rank-0"}, endpointNames(ds))

	// Deleting the pool clears the datastore.
	require.NoError(t, ext.Extract(t.Context(), deleteNotification(inferencePoolGVK, testNamespace, "pool1")))
	assert.False(t, ds.PoolHasSynced())
	assert.Empty(t, endpointNames(ds))
}

func TestPoolExtractor_DeletionTimestampClearsDatastore(t *testing.T) {
	pool1 := fwkgaie.MakeInferencePool("pool1").Namespace(testNamespace).Selector(matchingLabels).
		TargetPorts(8080).EndpointPickerRef("epp-service").ObjRef()
	reader := fake.NewClientBuilder().WithScheme(newScheme(t)).WithObjects(
		fwkk8s.MakePod("pod1").Namespace(testNamespace).Labels(matchingLabels).ReadyCondition().ObjRef(),
	).Build()
	ds := datastore.NewDatastore(t.Context(), datalayer.NewTestRuntime(t, time.Second))
	p := NewInferencePoolDiscovery(InferencePoolPluginType, poolGKNN)
	p.Bind(ds, reader)
	ext := &poolExtractor{plugin: p}
	require.NoError(t, ext.Extract(t.Context(), addOrUpdateNotification(t, pool1)))
	require.ElementsMatch(t, []string{"pod1-rank-0"}, endpointNames(ds))

	now := metav1.Now()
	pool1.DeletionTimestamp = &now
	pool1.Finalizers = []string{"test"}
	require.NoError(t, ext.Extract(t.Context(), addOrUpdateNotification(t, pool1)))
	assert.False(t, ds.PoolHasSynced())
	assert.Empty(t, endpointNames(ds))
}

// capturingRegistrar records the registrations a plugin declares.
type capturingRegistrar struct {
	registrations []fwkdl.PendingRegistration
}

func (r *capturingRegistrar) Register(reg fwkdl.PendingRegistration) error {
	r.registrations = append(r.registrations, reg)
	return nil
}

func registeredGVKs(t *testing.T, regs []fwkdl.PendingRegistration) []schema.GroupVersionKind {
	t.Helper()
	gvks := make([]schema.GroupVersionKind, 0, len(regs))
	for _, reg := range regs {
		assert.Equal(t, notifications.NotificationSourceType, reg.SourceType)
		src, ok := reg.DefaultSource.(fwkdl.NotificationSource)
		require.True(t, ok, "default source of %s is not a NotificationSource", reg.Extractor.TypedName())
		ext, ok := reg.Extractor.(fwkdl.NotificationExtractor)
		require.True(t, ok, "extractor %s is not a NotificationExtractor", reg.Extractor.TypedName())
		assert.Equal(t, src.GVK(), ext.GVK())
		gvks = append(gvks, src.GVK())
	}
	return gvks
}

func TestRegisterDependencies(t *testing.T) {
	r := &capturingRegistrar{}
	require.NoError(t, NewInferencePoolDiscovery(InferencePoolPluginType, poolGKNN).RegisterDependencies(r))
	assert.ElementsMatch(t, []schema.GroupVersionKind{inferencePoolGVK, podGVK}, registeredGVKs(t, r.registrations))

	r = &capturingRegistrar{}
	require.NoError(t, NewStaticSelectorDiscovery(StaticSelectorPluginType, poolGKNN).RegisterDependencies(r))
	assert.ElementsMatch(t, []schema.GroupVersionKind{podGVK}, registeredGVKs(t, r.registrations))
}

// podInitialSyncObserver returns the Pod extractor a plugin registers, as the
// runtime sees it.
func podInitialSyncObserver(t *testing.T, p fwkdl.Registrant) fwkdl.InitialSyncNotificationExtractor {
	t.Helper()
	r := &capturingRegistrar{}
	require.NoError(t, p.RegisterDependencies(r))
	for _, reg := range r.registrations {
		ext, ok := reg.Extractor.(fwkdl.NotificationExtractor)
		if ok && ext.GVK() == podGVK {
			observer, ok := ext.(fwkdl.InitialSyncNotificationExtractor)
			require.True(t, ok, "Pod extractor %s does not observe the initial sync", ext.TypedName())
			return observer
		}
	}
	t.Fatal("no Pod extractor registered")
	return nil
}

func isClosed(ch <-chan struct{}) bool {
	select {
	case <-ch:
		return true
	default:
		return false
	}
}

// Ready closes once the Pod source has dispatched its initial list, not when
// Start begins: the EndpointDiscovery contract requires a successful initial
// sync first.
func TestStaticSelectorDiscovery_ReadyAfterInitialPodSync(t *testing.T) {
	p := NewStaticSelectorDiscovery(StaticSelectorPluginType, poolGKNN)
	observer := podInitialSyncObserver(t, p)
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	go func() { done <- p.Start(ctx, nil) }()

	require.Never(t, func() bool { return isClosed(p.Ready()) }, 100*time.Millisecond, 10*time.Millisecond,
		"Ready closed before the initial Pod sync")
	observer.InitialSyncDone()
	assert.True(t, isClosed(p.Ready()), "Ready not closed after the initial Pod sync")

	cancel()
	require.NoError(t, <-done)
}

// InferencePoolDiscovery closes Ready once the InferencePool is stored, so the
// initial Pod sync alone does not close it.
func TestInferencePoolDiscovery_InitialPodSyncDoesNotCloseReady(t *testing.T) {
	p := NewInferencePoolDiscovery(InferencePoolPluginType, poolGKNN)
	podInitialSyncObserver(t, p).InitialSyncDone()
	assert.False(t, isClosed(p.Ready()), "Ready closed before the InferencePool was stored")
}
