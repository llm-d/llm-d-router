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

package datastore

import (
	"context"
	"errors"
	"math"
	"net"
	"reflect"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/go-logr/logr/funcr"
	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/log"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"
	v1 "sigs.k8s.io/gateway-api-inference-extension/api/v1"

	apixv1 "github.com/llm-d/llm-d-router/apix/v1"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/mocks"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	podutil "github.com/llm-d/llm-d-router/pkg/epp/util/pod"
	poolutil "github.com/llm-d/llm-d-router/pkg/epp/util/pool"
	fwkapix "github.com/llm-d/llm-d-router/test/framework/apix"
	fwkgaie "github.com/llm-d/llm-d-router/test/framework/gaie"
	fwkk8s "github.com/llm-d/llm-d-router/test/framework/k8s"
)

var endpointPoolCmpOpts = []cmp.Option{
	cmp.Comparer(func(a, b labels.Selector) bool {
		if a == nil && b == nil {
			return true
		}
		if a == nil || b == nil {
			return false
		}
		return a.String() == b.String()
	}),
}

// mockEndpointFactory is a minimal EndpointFactory for EndpointUpsert/Delete tests.
// When returnNil is true, NewEndpoint returns nil (simulating a duplicate-start race).
type mockEndpointFactory struct {
	returnNil bool
	mu        sync.Mutex
	updates   []fwkdl.Endpoint
}

func (f *mockEndpointFactory) NewEndpoint(_ context.Context, meta *fwkdl.EndpointMetadata) fwkdl.Endpoint {
	if f.returnNil {
		return nil
	}
	return fwkdl.NewEndpoint(meta, fwkdl.NewMetrics())
}

func (f *mockEndpointFactory) ReleaseEndpoint(_ fwkdl.Endpoint) {}

func (f *mockEndpointFactory) UpdateEndpoint(_ context.Context, ep fwkdl.Endpoint) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.updates = append(f.updates, ep)
}

func (f *mockEndpointFactory) updateEvents() []fwkdl.Endpoint {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]fwkdl.Endpoint(nil), f.updates...)
}

func TestPoolGet_NoDeadlockWithConcurrentWrite(t *testing.T) {
	pool := &datalayer.EndpointPool{
		Namespace:   "default",
		Selector:    labels.SelectorFromSet(labels.Set{"app": "vllm"}),
		TargetPorts: []int{8000},
	}
	ds := &datastore{pool: pool}

	done := make(chan struct{})
	go func() {
		defer close(done)
		for range 1000 {
			ds.mu.Lock()
			ds.pool = pool
			ds.mu.Unlock()
		}
	}()

	for range 1000 {
		_, _ = ds.PoolGet()
	}

	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("deadlock detected: PoolGet and concurrent writer did not complete within timeout")
	}
}

func TestPool(t *testing.T) {
	pool1Selector := map[string]string{"app": "vllm_v1"}
	pool1 := fwkgaie.MakeInferencePool("pool1").
		Namespace("default").
		Selector(pool1Selector).ObjRef()
	tests := []struct {
		name            string
		inferencePool   *v1.InferencePool
		labels          map[string]string
		wantSynced      bool
		wantPool        *v1.InferencePool
		wantErr         error
		wantLabelsMatch bool
	}{
		{
			name:            "Ready when InferencePool exists in data store",
			inferencePool:   pool1,
			labels:          pool1Selector,
			wantSynced:      true,
			wantPool:        pool1,
			wantLabelsMatch: true,
		},
		{
			name:            "Labels not matched",
			inferencePool:   pool1,
			labels:          map[string]string{"app": "vllm_v2"},
			wantSynced:      true,
			wantPool:        pool1,
			wantLabelsMatch: false,
		},
		{
			name:       "Not ready when InferencePool is nil in data store",
			wantErr:    errPoolNotSynced,
			wantSynced: false,
		},
	}

	for _, tt := range tests {
		period := time.Second
		factories := []datalayer.EndpointFactory{
			datalayer.NewTestRuntime(t, period),
		}
		for _, epf := range factories {
			t.Run(tt.name, func(t *testing.T) {
				// Set up the scheme.
				scheme := runtime.NewScheme()
				_ = clientgoscheme.AddToScheme(scheme)
				fakeClient := fake.NewClientBuilder().
					WithScheme(scheme).
					Build()

				ds := NewDatastore(context.Background(), epf)
				_ = ds.PoolSet(context.Background(), fakeClient, poolutil.InferencePoolToEndpointPool(tt.inferencePool))
				gotPool, gotErr := ds.PoolGet()
				if diff := cmp.Diff(tt.wantErr, gotErr, cmpopts.EquateErrors()); diff != "" {
					t.Errorf("Unexpected error diff (+got/-want): %s", diff)
				}
				if diff := cmp.Diff(poolutil.InferencePoolToEndpointPool(tt.wantPool), gotPool, endpointPoolCmpOpts...); diff != "" {
					t.Errorf("Unexpected pool diff (+got/-want): %s", diff)
				}
				gotSynced := ds.PoolHasSynced()
				if diff := cmp.Diff(tt.wantSynced, gotSynced); diff != "" {
					t.Errorf("Unexpected synced diff (+got/-want): %s", diff)
				}
				if tt.labels != nil {
					gotLabelsMatch := ds.PoolLabelsMatch(tt.labels)
					if diff := cmp.Diff(tt.wantLabelsMatch, gotLabelsMatch); diff != "" {
						t.Errorf("Unexpected labels match diff (+got/-want): %s", diff)
					}
				}
			})
		}
	}
}

func TestObjective(t *testing.T) {
	chatModel := "chat"
	tsModel := "food-review"
	model1ts := fwkapix.MakeV1InferenceObjective("model1").ObjRef()
	// Same model name as model1ts, different object name.
	model2ts := fwkapix.MakeV1InferenceObjective("model2").ObjRef()
	// Same model name as model1ts, newer timestamp
	model1tsCritical := fwkapix.MakeV1InferenceObjective("model1").
		Priority(2).ObjRef()
	// Same object name as model2ts, different model name.
	model2chat := fwkapix.MakeV1InferenceObjective(model2ts.Name).ObjRef()

	tests := []struct {
		name           string
		existingModels []*apixv1.InferenceObjective
		op             func(ds Datastore) bool
		wantOpResult   bool
		wantModels     []*apixv1.InferenceObjective
	}{
		{
			name: "Add model1 with food-review as modelName",
			op: func(ds Datastore) bool {
				ds.ObjectiveSet(model1ts)
				return cmp.Diff(ds.ObjectiveGet(model1ts.Name), model1ts) == ""
			},
			wantModels:   []*apixv1.InferenceObjective{model1ts},
			wantOpResult: true,
		},
		{
			name:           "Set model1 with the same modelName, but with diff priority, should update.",
			existingModels: []*apixv1.InferenceObjective{model1ts},
			op: func(ds Datastore) bool {
				ds.ObjectiveSet(model1tsCritical)
				return cmp.Diff(ds.ObjectiveGet(model1tsCritical.Name), model1tsCritical) == ""
			},
			wantOpResult: true,
			wantModels:   []*apixv1.InferenceObjective{model1tsCritical},
		},
		{
			name:           "Set model1 with the food-review modelName, both models should exist",
			existingModels: []*apixv1.InferenceObjective{model2chat},
			op: func(ds Datastore) bool {
				ds.ObjectiveSet(model1ts)
				return cmp.Diff(ds.ObjectiveGet(model1ts.Name), model1ts) == ""
			},
			wantOpResult: true,
			wantModels:   []*apixv1.InferenceObjective{model2chat, model1ts},
		},
		{
			name:           "Set model1 with the food-review modelName, both models should exist",
			existingModels: []*apixv1.InferenceObjective{model2chat, model1ts},
			op: func(ds Datastore) bool {
				ds.ObjectiveSet(model1ts)
				return cmp.Diff(ds.ObjectiveGet(model1ts.Name), model1ts) == ""
			},
			wantOpResult: true,
			wantModels:   []*apixv1.InferenceObjective{model2chat, model1ts},
		},
		{
			name:           "Getting by model name, chat -> model2",
			existingModels: []*apixv1.InferenceObjective{model2chat, model1ts},
			op: func(ds Datastore) bool {
				gotChat := ds.ObjectiveGet(chatModel)
				return gotChat != nil && cmp.Diff(model2chat, gotChat) == ""
			},
			wantOpResult: false,
			wantModels:   []*apixv1.InferenceObjective{model2chat, model1ts},
		},
		{
			name:           "Delete the model",
			existingModels: []*apixv1.InferenceObjective{model2chat, model1ts},
			op: func(ds Datastore) bool {
				ds.ObjectiveDelete(types.NamespacedName{Name: model1ts.Name, Namespace: model1ts.Namespace})
				got := ds.ObjectiveGet(tsModel)
				return got == nil

			},
			wantOpResult: true,
			wantModels:   []*apixv1.InferenceObjective{model2chat},
		},
	}
	for _, test := range tests {
		period := time.Second
		factories := []datalayer.EndpointFactory{
			datalayer.NewTestRuntime(t, period),
		}
		for _, epf := range factories {
			t.Run(test.name, func(t *testing.T) {
				ds := NewDatastore(t.Context(), epf)
				for _, m := range test.existingModels {
					ds.ObjectiveSet(m)
				}

				gotOpResult := test.op(ds)
				if gotOpResult != test.wantOpResult {
					t.Errorf("Unexpected operation result, want: %v, got: %v", test.wantOpResult, gotOpResult)
				}

				if diff := cmp.Diff(test.wantModels, ds.ObjectiveGetAll(), cmpopts.SortSlices(func(a, b *apixv1.InferenceObjective) bool {
					return a.Name < b.Name
				})); diff != "" {
					t.Errorf("Unexpected models diff: %s", diff)
				}
			})
		}
	}
}

var (
	pod1 = &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name: "pod1",
		},
		Status: corev1.PodStatus{
			PodIP:  "10.0.0.1",
			HostIP: "192.168.1.10",
		},
	}
	pod1Metrics = &fwkdl.Metrics{
		WaitingQueueSize:    0,
		KVCacheUsagePercent: 0.2,
		MaxActiveModels:     2,
		ActiveModels: map[string]int{
			"foo": 1,
			"bar": 1,
		},
		WaitingModels: map[string]int{},
	}
	pod2 = &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name: "pod2",
		},
		Status: corev1.PodStatus{
			PodIP:  "10.0.0.2",
			HostIP: "192.168.1.10",
		},
	}
	pod2Metrics = &fwkdl.Metrics{
		WaitingQueueSize:    1,
		KVCacheUsagePercent: 0.2,
		MaxActiveModels:     2,
		ActiveModels: map[string]int{
			"foo1": 1,
			"bar1": 1,
		},
		WaitingModels: map[string]int{},
	}

	pod1NamespacedName = types.NamespacedName{Name: pod1.Name + "-rank-0", Namespace: pod1.Namespace}
	pod2NamespacedName = types.NamespacedName{Name: pod2.Name + "-rank-0", Namespace: pod2.Namespace}
	inferencePool      = &v1.InferencePool{
		Spec: v1.InferencePoolSpec{
			TargetPorts: []v1.Port{{Number: v1.PortNumber(int32(8000))}},
		},
	}
	inferencePoolMultiTarget = &v1.InferencePool{
		Spec: v1.InferencePoolSpec{
			TargetPorts: []v1.Port{{Number: v1.PortNumber(int32(8000))}, {Number: v1.PortNumber(int32(8001))}},
		},
	}

	inferencePoolTargetPort       = strconv.Itoa(int(inferencePool.Spec.TargetPorts[0].Number))
	inferencePoolMultiTargetPort0 = strconv.Itoa(int(inferencePoolMultiTarget.Spec.TargetPorts[0].Number))
	inferencePoolMultiTargetPort1 = strconv.Itoa(int(inferencePoolMultiTarget.Spec.TargetPorts[1].Number))
)

func TestMetrics(t *testing.T) {
	tests := []struct {
		name      string
		metrics   map[types.NamespacedName]*fwkdl.Metrics
		err       map[types.NamespacedName]error
		storePods []*corev1.Pod
		want      []*fwkdl.Metrics
		predict   func(fwkdl.Endpoint) bool
	}{
		{
			name: "Probing metrics success",
			metrics: map[types.NamespacedName]*fwkdl.Metrics{
				pod1NamespacedName: pod1Metrics,
				pod2NamespacedName: pod2Metrics,
			},
			storePods: []*corev1.Pod{pod1, pod2},
			want:      []*fwkdl.Metrics{pod1Metrics, pod2Metrics},
		},
		{
			name: "Only pods in are probed",
			metrics: map[types.NamespacedName]*fwkdl.Metrics{
				pod1NamespacedName: pod1Metrics,
				pod2NamespacedName: pod2Metrics,
			},
			storePods: []*corev1.Pod{pod1},
			want:      []*fwkdl.Metrics{pod1Metrics},
		},
		{
			name: "Probing metrics error",
			err: map[types.NamespacedName]error{
				pod2NamespacedName: errors.New("injected error"),
			},
			metrics: map[types.NamespacedName]*fwkdl.Metrics{
				pod1NamespacedName: pod1Metrics,
				pod2NamespacedName: pod2Metrics,
			},
			storePods: []*corev1.Pod{pod1, pod2},
			want: []*fwkdl.Metrics{pod1Metrics,
				// Failed to fetch pod2 metrics so it remains the default values.
				{
					ActiveModels:        map[string]int{},
					WaitingModels:       map[string]int{},
					WaitingQueueSize:    0,
					KVCacheUsagePercent: 0,
					MaxActiveModels:     0,
				},
			},
		},
	}

	for _, test := range tests {
		period := time.Millisecond
		t.Run(test.name, func(t *testing.T) {
			mockDS := &mocks.MetricsDataSource{}
			mockDS.SetMetrics(test.metrics)
			mockDS.SetErrors(test.err)
			epf := datalayer.NewTestRuntimeWithConfig(t, period, &datalayer.Config{
				Sources: []datalayer.DataSourceConfig{
					{Plugin: mockDS},
				},
			})

			ctx := t.Context()
			// Set up the scheme.
			scheme := runtime.NewScheme()
			_ = clientgoscheme.AddToScheme(scheme)
			fakeClient := fake.NewClientBuilder().
				WithScheme(scheme).
				Build()
			ds := NewDatastore(ctx, epf)
			_ = ds.PoolSet(ctx, fakeClient, poolutil.InferencePoolToEndpointPool(inferencePool))
			for _, pod := range test.storePods {
				_ = ds.PodUpdateOrAddIfNotExist(ctx, pod)
			}
			time.Sleep(1 * time.Second) // Give some time for the metrics to be fetched.
			if test.predict == nil {
				test.predict = AllPodsPredicate
			}
			assert.EventuallyWithT(t, func(t *assert.CollectT) {
				got := ds.PodList(test.predict)
				metrics := make([]*fwkdl.Metrics, len(got))
				for idx, one := range got {
					metrics[idx] = one.GetMetrics()
				}
				diff := cmp.Diff(test.want, metrics, cmpopts.IgnoreFields(fwkdl.Metrics{}, "UpdateTime", "ScalarSamples"), cmpopts.SortSlices(func(a, b *fwkdl.Metrics) bool {
					return a.String() < b.String()
				}))
				assert.Equal(t, "", diff, "Unexpected diff (+got/-want)")
			}, 5*time.Second, time.Millisecond)
		})
	}
}

func TestPods(t *testing.T) {
	tests := []struct {
		name         string
		op           func(ctx context.Context, ds Datastore)
		existingPods []*corev1.Pod
		wantPods     []*corev1.Pod
	}{
		{
			name:         "Add new pod, no existing pods, should add",
			existingPods: []*corev1.Pod{},
			wantPods:     []*corev1.Pod{pod1},
			op: func(ctx context.Context, ds Datastore) {
				_ = ds.PodUpdateOrAddIfNotExist(ctx, pod1)
			},
		},
		{
			name:         "Add new pod, with existing pods, should add",
			existingPods: []*corev1.Pod{pod1},
			wantPods:     []*corev1.Pod{pod1, pod2},
			op: func(ctx context.Context, ds Datastore) {
				_ = ds.PodUpdateOrAddIfNotExist(ctx, pod2)
			},
		},
		{
			name:         "Delete the pod",
			existingPods: []*corev1.Pod{pod1, pod2},
			wantPods:     []*corev1.Pod{pod1},
			op: func(ctx context.Context, ds Datastore) {
				ds.PodDelete(pod2.Name)
			},
		},
		{
			name:         "Delete the pod that doesn't exist",
			existingPods: []*corev1.Pod{pod1},
			wantPods:     []*corev1.Pod{pod1},
			op: func(ctx context.Context, ds Datastore) {
				ds.PodDelete(pod2.Name)
			},
		},
	}
	for _, test := range tests {
		period := time.Second
		factories := []datalayer.EndpointFactory{
			datalayer.NewTestRuntime(t, period),
		}
		for _, epf := range factories {
			t.Run(test.name, func(t *testing.T) {
				ctx := context.Background()
				ds := NewDatastore(t.Context(), epf)
				fakeClient := fake.NewFakeClient()
				if err := ds.PoolSet(ctx, fakeClient, poolutil.InferencePoolToEndpointPool(inferencePool)); err != nil {
					t.Error(err)
				}
				for _, pod := range test.existingPods {
					_ = ds.PodUpdateOrAddIfNotExist(ctx, pod)
				}

				test.op(ctx, ds)
				podList := ds.PodList(AllPodsPredicate)
				gotPods := make([]*corev1.Pod, len(podList))
				for idx, pm := range podList {
					gotPods[idx] = &corev1.Pod{
						ObjectMeta: metav1.ObjectMeta{Name: pm.GetMetadata().Name, Namespace: pm.GetMetadata().ID.Namespace},
						Status: corev1.PodStatus{
							PodIP:  pm.GetMetadata().GetIPAddress(),
							HostIP: pm.GetMetadata().GetNodeAddress(),
						},
					}
				}
				if !cmp.Equal(gotPods, test.wantPods, cmpopts.SortSlices(func(a, b *corev1.Pod) bool { return a.Name < b.Name })) {
					t.Errorf("got (%v) != want (%v);", gotPods, test.wantPods)
				}
			})
		}
	}
}

func TestTargetPortsChange(t *testing.T) {
	// Create pods that are ready
	readyPod1 := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "pod1",
			Namespace: "default",
			Labels:    map[string]string{"app": "vllm"},
		},
		Status: corev1.PodStatus{
			Phase: corev1.PodRunning,
			Conditions: []corev1.PodCondition{
				{Type: corev1.PodReady, Status: corev1.ConditionTrue},
			},
			PodIP: "10.0.0.1",
		},
	}

	tests := []struct {
		name                   string
		initialTargetPorts     []v1.Port
		updatedTargetPorts     []v1.Port
		wantEndpointCountAfter int
		wantEndpointNames      []string
	}{
		{
			name:                   "Shrink from 2 ports to 1 port removes orphaned rank",
			initialTargetPorts:     []v1.Port{{Number: 8000}, {Number: 8001}},
			updatedTargetPorts:     []v1.Port{{Number: 8000}},
			wantEndpointCountAfter: 1,
			wantEndpointNames:      []string{"pod1-rank-0"},
		},
		{
			name:                   "Shrink from 3 ports to 1 port removes multiple orphaned ranks",
			initialTargetPorts:     []v1.Port{{Number: 8000}, {Number: 8001}, {Number: 8002}},
			updatedTargetPorts:     []v1.Port{{Number: 8000}},
			wantEndpointCountAfter: 1,
			wantEndpointNames:      []string{"pod1-rank-0"},
		},
		{
			name:                   "Expand from 1 port to 2 ports adds new rank",
			initialTargetPorts:     []v1.Port{{Number: 8000}},
			updatedTargetPorts:     []v1.Port{{Number: 8000}, {Number: 8001}},
			wantEndpointCountAfter: 2,
			wantEndpointNames:      []string{"pod1-rank-0", "pod1-rank-1"},
		},
	}

	for _, test := range tests {
		period := time.Second
		factories := []datalayer.EndpointFactory{
			datalayer.NewTestRuntime(t, period),
		}
		for _, epf := range factories {
			t.Run(test.name, func(t *testing.T) {
				ctx := context.Background()
				scheme := runtime.NewScheme()
				_ = clientgoscheme.AddToScheme(scheme)
				_ = corev1.AddToScheme(scheme)

				// Create fake client with the pod
				fakeClient := fake.NewClientBuilder().
					WithScheme(scheme).
					WithObjects(readyPod1).
					Build()

				ds := NewDatastore(ctx, epf)

				// Set initial pool with multiple target ports
				initialPool := fwkgaie.MakeInferencePool("test-pool").
					Namespace("default").
					Selector(map[string]string{"app": "vllm"}).ObjRef()
				initialPool.Spec.TargetPorts = test.initialTargetPorts

				if err := ds.PoolSet(ctx, fakeClient, poolutil.InferencePoolToEndpointPool(initialPool)); err != nil {
					t.Fatalf("Failed to set initial pool: %v", err)
				}

				// Verify initial endpoint count
				initialEndpoints := ds.PodList(AllPodsPredicate)
				if len(initialEndpoints) != len(test.initialTargetPorts) {
					t.Errorf("Initial endpoint count: got %d, want %d", len(initialEndpoints), len(test.initialTargetPorts))
				}

				// Update pool with different target ports
				updatedPool := fwkgaie.MakeInferencePool("test-pool").
					Namespace("default").
					Selector(map[string]string{"app": "vllm"}).ObjRef()
				updatedPool.Spec.TargetPorts = test.updatedTargetPorts

				if err := ds.PoolSet(ctx, fakeClient, poolutil.InferencePoolToEndpointPool(updatedPool)); err != nil {
					t.Fatalf("Failed to set updated pool: %v", err)
				}

				// Verify orphaned ranks are removed
				finalEndpoints := ds.PodList(AllPodsPredicate)
				if len(finalEndpoints) != test.wantEndpointCountAfter {
					t.Errorf("Final endpoint count: got %d, want %d", len(finalEndpoints), test.wantEndpointCountAfter)
				}

				// Verify endpoint names
				gotNames := make([]string, 0, len(finalEndpoints))
				for _, ep := range finalEndpoints {
					gotNames = append(gotNames, ep.GetMetadata().ID.Name)
				}
				if diff := cmp.Diff(test.wantEndpointNames, gotNames, cmpopts.SortSlices(func(a, b string) bool { return a < b })); diff != "" {
					t.Errorf("Endpoint names mismatch (-want +got):\n%s", diff)
				}
			})
		}
	}
}

func TestEndpointMetadata(t *testing.T) {
	tests := []struct {
		name              string
		op                func(ctx context.Context, ds Datastore)
		pool              *v1.InferencePool
		existingPods      []*corev1.Pod
		wantEndpointMetas []*fwkdl.EndpointMetadata
	}{
		{
			name:         "Add new pod, no existing pods, should add",
			existingPods: []*corev1.Pod{},
			wantEndpointMetas: []*fwkdl.EndpointMetadata{
				{
					ID: types.NamespacedName{
						Name:      pod1.Name + "-rank-0",
						Namespace: pod1.Namespace,
					},

					Name:        pod1.Name,
					Address:     pod1.Status.PodIP,
					NodeAddress: pod1.Status.HostIP,
					Port:        inferencePoolTargetPort,
					MetricsHost: net.JoinHostPort(pod1.Status.PodIP, inferencePoolTargetPort),
					Labels:      map[string]string{},
				},
			},
			op: func(ctx context.Context, ds Datastore) {
				_ = ds.PodUpdateOrAddIfNotExist(ctx, pod1)
			},
			pool: inferencePool,
		},
		{
			name:         "Add new pod, no existing pods, should add, multiple target ports",
			existingPods: []*corev1.Pod{},
			wantEndpointMetas: []*fwkdl.EndpointMetadata{
				{
					ID: types.NamespacedName{
						Name:      pod1.Name + "-rank-0",
						Namespace: pod1.Namespace,
					},

					Name:        pod1.Name,
					Address:     pod1.Status.PodIP,
					NodeAddress: pod1.Status.HostIP,
					Port:        inferencePoolMultiTargetPort0,
					MetricsHost: net.JoinHostPort(pod1.Status.PodIP, inferencePoolMultiTargetPort0),
					Labels:      map[string]string{},
				},
				{
					ID: types.NamespacedName{
						Name:      pod1.Name + "-rank-1",
						Namespace: pod1.Namespace,
					},

					Name:        pod1.Name,
					Address:     pod1.Status.PodIP,
					NodeAddress: pod1.Status.HostIP,
					Port:        inferencePoolMultiTargetPort1,
					MetricsHost: net.JoinHostPort(pod1.Status.PodIP, inferencePoolMultiTargetPort1),
					Labels:      map[string]string{},
					RankIndex:   1,
				},
			},
			op: func(ctx context.Context, ds Datastore) {
				_ = ds.PodUpdateOrAddIfNotExist(ctx, pod1)
			},
			pool: inferencePoolMultiTarget,
		},
		{
			name:         "Add new pod, with existing pods, should add, multiple target ports",
			existingPods: []*corev1.Pod{pod1},
			wantEndpointMetas: []*fwkdl.EndpointMetadata{
				{
					ID: types.NamespacedName{
						Name:      pod1.Name + "-rank-0",
						Namespace: pod1.Namespace,
					},

					Name:        pod1.Name,
					Address:     pod1.Status.PodIP,
					NodeAddress: pod1.Status.HostIP,
					Port:        inferencePoolMultiTargetPort0,
					MetricsHost: net.JoinHostPort(pod1.Status.PodIP, inferencePoolMultiTargetPort0),
					Labels:      map[string]string{},
				},
				{
					ID: types.NamespacedName{
						Name:      pod1.Name + "-rank-1",
						Namespace: pod1.Namespace,
					},

					Name:        pod1.Name,
					Address:     pod1.Status.PodIP,
					NodeAddress: pod1.Status.HostIP,
					Port:        inferencePoolMultiTargetPort1,
					MetricsHost: net.JoinHostPort(pod1.Status.PodIP, inferencePoolMultiTargetPort1),
					Labels:      map[string]string{},
					RankIndex:   1,
				},
				{
					ID: types.NamespacedName{
						Name:      pod2.Name + "-rank-0",
						Namespace: pod2.Namespace,
					},

					Name:        pod2.Name,
					Address:     pod2.Status.PodIP,
					NodeAddress: pod2.Status.HostIP,
					Port:        inferencePoolMultiTargetPort0,
					MetricsHost: net.JoinHostPort(pod2.Status.PodIP, inferencePoolMultiTargetPort0),
					Labels:      map[string]string{},
				},
				{
					ID: types.NamespacedName{
						Name:      pod2.Name + "-rank-1",
						Namespace: pod2.Namespace,
					},

					Name:        pod2.Name,
					Address:     pod2.Status.PodIP,
					NodeAddress: pod2.Status.HostIP,
					Port:        inferencePoolMultiTargetPort1,
					MetricsHost: net.JoinHostPort(pod2.Status.PodIP, inferencePoolMultiTargetPort1),
					Labels:      map[string]string{},
					RankIndex:   1,
				},
			},
			op: func(ctx context.Context, ds Datastore) {
				_ = ds.PodUpdateOrAddIfNotExist(ctx, pod2)
			},
			pool: inferencePoolMultiTarget,
		},
		{
			name:         "Delete the pod, multiple target ports",
			existingPods: []*corev1.Pod{pod1, pod2},
			wantEndpointMetas: []*fwkdl.EndpointMetadata{
				{
					ID: types.NamespacedName{
						Name:      pod1.Name + "-rank-0",
						Namespace: pod1.Namespace,
					},

					Name:        pod1.Name,
					Address:     pod1.Status.PodIP,
					NodeAddress: pod1.Status.HostIP,
					Port:        inferencePoolMultiTargetPort0,
					MetricsHost: net.JoinHostPort(pod1.Status.PodIP, inferencePoolMultiTargetPort0),
					Labels:      map[string]string{},
				},
				{
					ID: types.NamespacedName{
						Name:      pod1.Name + "-rank-1",
						Namespace: pod1.Namespace,
					},

					Name:        pod1.Name,
					Address:     pod1.Status.PodIP,
					NodeAddress: pod1.Status.HostIP,
					Port:        inferencePoolMultiTargetPort1,
					MetricsHost: net.JoinHostPort(pod1.Status.PodIP, inferencePoolMultiTargetPort1),
					Labels:      map[string]string{},
					RankIndex:   1,
				},
			},
			op: func(ctx context.Context, ds Datastore) {
				ds.PodDelete(pod2.Name)
			},
			pool: inferencePoolMultiTarget,
		},
	}

	for _, test := range tests {
		period := time.Second
		factories := []datalayer.EndpointFactory{
			datalayer.NewTestRuntime(t, period),
		}
		for _, epf := range factories {
			t.Run(test.name, func(t *testing.T) {
				ctx := context.Background()
				ds := NewDatastore(t.Context(), epf)
				fakeClient := fake.NewFakeClient()
				if err := ds.PoolSet(ctx, fakeClient, poolutil.InferencePoolToEndpointPool(test.pool)); err != nil {
					t.Error(err)
				}
				for _, pod := range test.existingPods {
					_ = ds.PodUpdateOrAddIfNotExist(ctx, pod)
				}

				test.op(ctx, ds)
				podList := ds.PodList(AllPodsPredicate)
				gotMetadata := make([]*fwkdl.EndpointMetadata, len(podList))
				for idx, pm := range podList {
					gotMetadata[idx] = pm.GetMetadata()
				}
				if diff := cmp.Diff(test.wantEndpointMetas, gotMetadata, cmpopts.SortSlices(func(a, b *fwkdl.EndpointMetadata) bool { return a.ID.Name < b.ID.Name })); diff != "" {
					t.Errorf("ConvertTo() mismatch (-want +got):\n%s", diff)
				}
			})
		}
	}
}

func TestDataParallelSizeLocal(t *testing.T) {
	readyPod := func(annotations map[string]string) *corev1.Pod {
		return &corev1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:        "pod1",
				Namespace:   "default",
				Labels:      map[string]string{"app": "vllm"},
				Annotations: annotations,
			},
			Status: corev1.PodStatus{
				Phase:      corev1.PodRunning,
				Conditions: []corev1.PodCondition{{Type: corev1.PodReady, Status: corev1.ConditionTrue}},
				PodIP:      "10.0.0.1",
				HostIP:     "192.168.1.10",
			},
		}
	}
	rankEndpoint := func(name string, port string, rank int) *fwkdl.EndpointMetadata {
		return &fwkdl.EndpointMetadata{
			ID:           types.NamespacedName{Name: name, Namespace: "default"},
			Name:         "pod1",
			Address:      "10.0.0.1",
			NodeAddress:  "192.168.1.10",
			Port:         port,
			MetricsHost:  net.JoinHostPort("10.0.0.1", port),
			Labels:       map[string]string{"app": "vllm"},
			RankIndex:    rank,
			RankByHeader: true,
			RankSpace:    routing.DataParallelRankSpaceLocal,
		}
	}
	sortByName := cmpopts.SortSlices(func(a, b *fwkdl.EndpointMetadata) bool { return a.ID.Name < b.ID.Name })

	tests := []struct {
		name        string
		targetPorts []v1.Port
		pod         *corev1.Pod
		want        []*fwkdl.EndpointMetadata
	}{
		{
			name:        "one port expands into one endpoint per rank on that port",
			targetPorts: []v1.Port{{Number: 8000}},
			pod:         readyPod(map[string]string{fwkdl.DataParallelSizeLocalAnnotation: "2"}),
			want: []*fwkdl.EndpointMetadata{
				rankEndpoint("pod1-rank-0", "8000", 0),
				rankEndpoint("pod1-rank-1", "8000", 1),
			},
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			ctx := context.Background()
			fakeClient := fake.NewClientBuilder().WithObjects(test.pod).Build()
			ds := NewDatastore(ctx, datalayer.NewTestRuntime(t, time.Second))
			pool := fwkgaie.MakeInferencePool("test-pool").Namespace("default").
				Selector(map[string]string{"app": "vllm"}).ObjRef()
			pool.Spec.TargetPorts = test.targetPorts

			// PoolSet resyncs the pod; the resync must keep every rank endpoint.
			require.NoError(t, ds.PoolSet(ctx, fakeClient, poolutil.InferencePoolToEndpointPool(pool)))
			require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, test.pod))

			endpoints := ds.PodList(AllPodsPredicate)
			got := make([]*fwkdl.EndpointMetadata, 0, len(endpoints))
			for _, ep := range endpoints {
				got = append(got, ep.GetMetadata())
			}
			if diff := cmp.Diff(test.want, got, sortByName); diff != "" {
				t.Errorf("endpoints mismatch (-want +got):\n%s", diff)
			}

			ds.PodDelete(test.pod.Name)
			assert.Empty(t, ds.PodList(AllPodsPredicate), "deleting the pod removes every rank endpoint")
		})
	}
}

// The llm-d.ai/data-parallel-size-local pod annotation sets a pod's rank count,
// so prefill and decode pods in one pool can run different DP sizes.
func TestDataParallelSizeLocalAnnotation(t *testing.T) {
	// rank is the RankIndex of an endpoint and its RankByHeader marker.
	type rank struct {
		rankIndex int
		byHeader  bool
	}
	pod := func(name string, annotations map[string]string, labels map[string]string) *corev1.Pod {
		return &corev1.Pod{
			ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: "default", Annotations: annotations, Labels: labels},
			Status:     corev1.PodStatus{PodIP: "10.0.0.1"},
		}
	}
	endpoints := func(ds Datastore) map[string]rank {
		got := map[string]rank{}
		for _, ep := range ds.PodList(AllPodsPredicate) {
			md := ep.GetMetadata()
			got[md.ID.Name] = rank{md.RankIndex, md.RankByHeader}
		}
		return got
	}
	newDatastore := func(t *testing.T, startLabel string, ports ...int32) Datastore {
		ctx := context.Background()
		ds := NewDatastore(ctx, datalayer.NewTestRuntime(t, time.Second)).
			WithDataParallelStartRankLabel(startLabel)
		pool := fwkgaie.MakeInferencePool("test-pool").Namespace("default").ObjRef()
		pool.Spec.TargetPorts = nil
		for _, p := range ports {
			pool.Spec.TargetPorts = append(pool.Spec.TargetPorts, v1.Port{Number: v1.PortNumber(p)})
		}
		require.NoError(t, ds.PoolSet(ctx, fake.NewFakeClient(), poolutil.InferencePoolToEndpointPool(pool)))
		return ds
	}
	ctx := context.Background()

	t.Run("pods with different rank counts in one pool", func(t *testing.T) {
		ds := newDatastore(t, "", 8000)
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, pod("prefill", map[string]string{fwkdl.DataParallelSizeLocalAnnotation: "2"}, nil)))
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, pod("decode", map[string]string{fwkdl.DataParallelSizeLocalAnnotation: "4"}, nil)))
		assert.Equal(t, map[string]rank{
			"prefill-rank-0": {0, true}, "prefill-rank-1": {1, true},
			"decode-rank-0": {0, true}, "decode-rank-1": {1, true}, "decode-rank-2": {2, true}, "decode-rank-3": {3, true},
		}, endpoints(ds))
	})

	t.Run("a pod with one rank or no annotation is one endpoint without a rank", func(t *testing.T) {
		ds := newDatastore(t, "", 8000)
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, pod("one", map[string]string{fwkdl.DataParallelSizeLocalAnnotation: "1"}, nil)))
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, pod("plain", nil, nil)))
		assert.Equal(t, map[string]rank{"one-rank-0": {0, false}, "plain-rank-0": {0, false}}, endpoints(ds))
	})

	t.Run("start rank uses the pod's own rank count", func(t *testing.T) {
		const indexLabel = "leaderworkerset.sigs.k8s.io/worker-index"
		ds := newDatastore(t, indexLabel, 8000)
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx,
			pod("w1", map[string]string{fwkdl.DataParallelSizeLocalAnnotation: "2"}, map[string]string{indexLabel: "1"})))
		assert.Equal(t, map[string]rank{"w1-rank-0": {2, true}, "w1-rank-1": {3, true}}, endpoints(ds))
	})

	aboveMax := strconv.Itoa(fwkdl.MaxDataParallelSizeLocal + 1)
	for _, value := range []string{"0", "-1", "two", aboveMax, "4000000000000000000"} {
		t.Run("malformed annotation "+value+" gets no endpoints", func(t *testing.T) {
			ds := newDatastore(t, "", 8000)
			require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, pod("bad", map[string]string{fwkdl.DataParallelSizeLocalAnnotation: value}, nil)))
			assert.Empty(t, endpoints(ds))
		})
	}

	t.Run("several ranks need exactly one target port", func(t *testing.T) {
		ds := newDatastore(t, "", 8000, 8001)
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, pod("multi", map[string]string{fwkdl.DataParallelSizeLocalAnnotation: "2"}, nil)))
		assert.Empty(t, endpoints(ds))
	})

	t.Run("the largest rank count is accepted", func(t *testing.T) {
		ds := newDatastore(t, "", 8000)
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, pod("max", map[string]string{fwkdl.DataParallelSizeLocalAnnotation: strconv.Itoa(fwkdl.MaxDataParallelSizeLocal)}, nil)))
		assert.Len(t, endpoints(ds), fwkdl.MaxDataParallelSizeLocal)
	})

	t.Run("raising the rank count adds rank endpoints", func(t *testing.T) {
		ds := newDatastore(t, "", 8000)
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, pod("p", map[string]string{fwkdl.DataParallelSizeLocalAnnotation: "2"}, nil)))
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, pod("p", map[string]string{fwkdl.DataParallelSizeLocalAnnotation: "3"}, nil)))
		assert.Equal(t, map[string]rank{"p-rank-0": {0, true}, "p-rank-1": {1, true}, "p-rank-2": {2, true}}, endpoints(ds))
	})

	t.Run("lowering the largest rank count removes every extra rank endpoint", func(t *testing.T) {
		ds := newDatastore(t, "", 8000)
		largest := strconv.Itoa(fwkdl.MaxDataParallelSizeLocal)
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, pod("p", map[string]string{fwkdl.DataParallelSizeLocalAnnotation: largest}, nil)))
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, pod("other", map[string]string{fwkdl.DataParallelSizeLocalAnnotation: "2"}, nil)))
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, pod("p", nil, nil)))
		assert.Equal(t, map[string]rank{
			"p-rank-0":     {0, false},
			"other-rank-0": {0, true}, "other-rank-1": {1, true},
		}, endpoints(ds), "the cleanup of one pod leaves the endpoints of the other pods")
	})

	t.Run("lowering the rank count removes the extra rank endpoints", func(t *testing.T) {
		ds := newDatastore(t, "", 8000)
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, pod("p", map[string]string{fwkdl.DataParallelSizeLocalAnnotation: "4"}, nil)))
		require.Len(t, endpoints(ds), 4)
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, pod("p", map[string]string{fwkdl.DataParallelSizeLocalAnnotation: "2"}, nil)))
		assert.Equal(t, map[string]rank{"p-rank-0": {0, true}, "p-rank-1": {1, true}}, endpoints(ds))
	})
}

// A data-parallel group spanning pods (for example an LWS group with one
// frontend per pod) numbers ranks globally: pod k serves k*N..k*N+N-1.
func TestDataParallelStartRankLabel(t *testing.T) {
	const indexLabel = "leaderworkerset.sigs.k8s.io/worker-index"
	type rank struct {
		rankIndex int
		byHeader  bool
	}
	podWithLabels := func(labels map[string]string) *corev1.Pod {
		return &corev1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:        "pod1",
				Namespace:   "default",
				Annotations: map[string]string{fwkdl.DataParallelSizeLocalAnnotation: "2"},
				Labels:      labels,
			},
			Status: corev1.PodStatus{PodIP: "10.0.0.1"},
		}
	}
	ranks := func(ds Datastore) map[string]rank {
		got := map[string]rank{}
		for _, ep := range ds.PodList(AllPodsPredicate) {
			md := ep.GetMetadata()
			got[md.ID.Name] = rank{md.RankIndex, md.RankByHeader}
		}
		return got
	}

	tests := []struct {
		name   string
		labels map[string]string
		want   map[string]rank
	}{
		{
			name:   "pod index 1 serves global ranks 2 and 3",
			labels: map[string]string{"app": "vllm", indexLabel: "1"},
			want:   map[string]rank{"pod1-rank-0": {2, true}, "pod1-rank-1": {3, true}},
		},
		{
			name:   "pod index 0 serves global ranks 0 and 1",
			labels: map[string]string{"app": "vllm", indexLabel: "0"},
			want:   map[string]rank{"pod1-rank-0": {0, true}, "pod1-rank-1": {1, true}},
		},
		{
			name:   "a pod without the label gets no endpoints",
			labels: map[string]string{"app": "vllm"},
			want:   map[string]rank{},
		},
		{
			name:   "a pod with a malformed label gets no endpoints",
			labels: map[string]string{"app": "vllm", indexLabel: "-1"},
			want:   map[string]rank{},
		},
		{
			name:   "pod index at the max int rank boundary succeeds",
			labels: map[string]string{"app": "vllm", indexLabel: strconv.Itoa((math.MaxInt - 1) / 2)},
			want: map[string]rank{
				"pod1-rank-0": {((math.MaxInt - 1) / 2) * 2, true},
				"pod1-rank-1": {((math.MaxInt-1)/2)*2 + 1, true},
			},
		},
		{
			name:   "a pod with an overflowing label gets no endpoints",
			labels: map[string]string{"app": "vllm", indexLabel: strconv.Itoa((math.MaxInt-1)/2 + 1)},
			want:   map[string]rank{},
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			ctx := context.Background()
			ds := NewDatastore(ctx, datalayer.NewTestRuntime(t, time.Second)).
				WithDataParallelStartRankLabel(indexLabel)
			pool := fwkgaie.MakeInferencePool("test-pool").Namespace("default").ObjRef()
			pool.Spec.TargetPorts = []v1.Port{{Number: 8000}}
			require.NoError(t, ds.PoolSet(ctx, fake.NewFakeClient(), poolutil.InferencePoolToEndpointPool(pool)))

			require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, podWithLabels(test.labels)))
			assert.Equal(t, test.want, ranks(ds))
		})
	}

	t.Run("losing the label removes the pod's endpoints", func(t *testing.T) {
		ctx := context.Background()
		ds := NewDatastore(ctx, datalayer.NewTestRuntime(t, time.Second)).
			WithDataParallelStartRankLabel(indexLabel)
		pool := fwkgaie.MakeInferencePool("test-pool").Namespace("default").ObjRef()
		pool.Spec.TargetPorts = []v1.Port{{Number: 8000}}
		require.NoError(t, ds.PoolSet(ctx, fake.NewFakeClient(), poolutil.InferencePoolToEndpointPool(pool)))

		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, podWithLabels(map[string]string{indexLabel: "1"})))
		require.Len(t, ds.PodList(AllPodsPredicate), 2)
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, podWithLabels(map[string]string{})))
		assert.Empty(t, ds.PodList(AllPodsPredicate))
	})
}

func TestDataParallelRankSpace_Derivation(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name           string
		startRankLabel string
		annotations    map[string]string
		labels         map[string]string
		wantCount      int
		wantByHeader   bool
		wantRankSpace  routing.DataParallelRankSpace
	}{
		{
			name:          "no_start_rank_label_sets_local",
			annotations:   map[string]string{fwkdl.DataParallelSizeLocalAnnotation: "2"},
			wantCount:     2,
			wantByHeader:  true,
			wantRankSpace: routing.DataParallelRankSpaceLocal,
		},
		{
			name:           "start_rank_label_sets_global",
			startRankLabel: podutil.LWSWorkerIndexLabel,
			annotations:    map[string]string{fwkdl.DataParallelSizeLocalAnnotation: "2"},
			labels:         map[string]string{podutil.LWSWorkerIndexLabel: "1"},
			wantCount:      2,
			wantByHeader:   true,
			wantRankSpace:  routing.DataParallelRankSpaceGlobal,
		},
		{
			name:          "single_rank_leaves_rank_space_empty",
			annotations:   map[string]string{fwkdl.DataParallelSizeLocalAnnotation: "1"},
			wantCount:     1,
			wantByHeader:  false,
			wantRankSpace: "",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			ctx := t.Context()
			ds := NewDatastore(ctx, datalayer.NewTestRuntime(t, time.Second)).
				WithDataParallelStartRankLabel(tc.startRankLabel)
			pool := fwkgaie.MakeInferencePool("test-pool").Namespace("default").ObjRef()
			pool.Spec.TargetPorts = []v1.Port{{Number: 8000}}
			require.NoError(t, ds.PoolSet(ctx, fake.NewFakeClient(), poolutil.InferencePoolToEndpointPool(pool)))

			p := &corev1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name:        "worker-0",
					Namespace:   "default",
					Annotations: tc.annotations,
					Labels:      tc.labels,
				},
				Status: corev1.PodStatus{PodIP: "10.0.0.1"},
			}
			require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, p))
			eps := ds.PodList(AllPodsPredicate)
			require.Len(t, eps, tc.wantCount)
			for _, ep := range eps {
				assert.Equal(t, tc.wantByHeader, ep.GetMetadata().RankByHeader)
				assert.Equal(t, tc.wantRankSpace, ep.GetMetadata().RankSpace)
			}
		})
	}
}

func TestDataParallelStartRankGuard(t *testing.T) {
	t.Parallel()

	newPoolDS := func(t *testing.T, startLabel string) *datastore {
		t.Helper()
		ctx := t.Context()
		ds := NewDatastore(ctx, datalayer.NewTestRuntime(t, time.Second)).
			WithDataParallelStartRankLabel(startLabel)
		pool := fwkgaie.MakeInferencePool("test-pool").Namespace("default").ObjRef()
		pool.Spec.TargetPorts = []v1.Port{{Number: 8000}}
		require.NoError(t, ds.PoolSet(ctx, fake.NewFakeClient(), poolutil.InferencePoolToEndpointPool(pool)))
		return ds.(*datastore)
	}

	makePod := func(name, ip, dpSize string, lbls map[string]string, args ...string) *corev1.Pod {
		var containers []corev1.Container
		if len(args) > 0 {
			containers = []corev1.Container{{Name: "vllm", Args: args}}
		}
		return &corev1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:        name,
				Namespace:   "default",
				Annotations: map[string]string{fwkdl.DataParallelSizeLocalAnnotation: dpSize},
				Labels:      lbls,
			},
			Spec: corev1.PodSpec{Containers: containers},
			Status: corev1.PodStatus{
				Phase:      corev1.PodRunning,
				Conditions: []corev1.PodCondition{{Type: corev1.PodReady, Status: corev1.ConditionTrue}},
				PodIP:      ip,
			},
		}
	}

	t.Run("container_nonzero_start_rank_without_label_dropped", func(t *testing.T) {
		t.Parallel()
		ds := newPoolDS(t, "")
		bad := makePod("prefill-1", "10.0.0.1", "6", nil, "--data-parallel-size", "8", "--data-parallel-start-rank", "2")
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), bad))
		assert.Empty(t, ds.PodList(AllPodsPredicate))

		good := makePod("prefill-0", "10.0.0.2", "6", nil, "--data-parallel-start-rank=0")
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), good))
		assert.Len(t, ds.PodList(AllPodsPredicate), 6)
	})

	t.Run("container_start_rank_disagrees_with_label_dropped", func(t *testing.T) {
		t.Parallel()
		ds := newPoolDS(t, podutil.LWSWorkerIndexLabel)
		// worker-index=1 * 6 = 6, but container passes --data-parallel-start-rank=2.
		bad := makePod("prefill-1", "10.0.0.1", "6", map[string]string{podutil.LWSWorkerIndexLabel: "1"}, "-dpr", "2")
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), bad))
		assert.Empty(t, ds.PodList(AllPodsPredicate))

		good := makePod("prefill-2", "10.0.0.2", "6", map[string]string{podutil.LWSWorkerIndexLabel: "1"}, "--data-parallel-start-rank=6")
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), good))
		assert.Len(t, ds.PodList(AllPodsPredicate), 6)
	})

	t.Run("conflicting_container_start_ranks_dropped", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name       string
			startLabel string
			lbls       map[string]string
		}{
			{name: "local_mode", startLabel: ""},
			{name: "global_mode", startLabel: podutil.LWSWorkerIndexLabel, lbls: map[string]string{podutil.LWSWorkerIndexLabel: "0"}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				ds := newPoolDS(t, tc.startLabel)
				conflict := makePod("conflict-pod", "10.0.0.1", "2", tc.lbls)
				conflict.Spec.Containers = []corev1.Container{
					{Name: "sidecar", Args: []string{"-dpr=0"}},
					{Name: "vllm", Args: []string{"--data-parallel-start-rank=2"}},
				}
				require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), conflict))
				assert.Empty(t, ds.PodList(AllPodsPredicate))
			})
		}

		// A later dynamic override clears an earlier literal value instead of
		// failing validation against a stale flag value.
		ds := newPoolDS(t, podutil.LWSWorkerIndexLabel)
		dynamic := makePod("dynamic-pod", "10.0.0.2", "2", map[string]string{podutil.LWSWorkerIndexLabel: "1"})
		dynamic.Spec.Containers = []corev1.Container{{
			Name:    "vllm",
			Command: []string{"vllm serve --data-parallel-start-rank=0"},
			Args:    []string{"--data-parallel-start-rank=$START_RANK"},
		}}
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), dynamic))
		assert.Len(t, ds.PodList(AllPodsPredicate), 2)
	})

	t.Run("same_lws_group_overlapping_ranks_dropped", func(t *testing.T) {
		t.Parallel()
		ds := newPoolDS(t, podutil.LWSWorkerIndexLabel)
		group0 := func(workerIdx string) map[string]string {
			return map[string]string{
				podutil.LWSNameLabel:        "prefill",
				podutil.LWSGroupIndexLabel:  "0",
				podutil.LWSWorkerIndexLabel: workerIdx,
			}
		}
		// worker-index=0 with N=4 claims global [0,1,2,3].
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), makePod("p0", "10.0.0.1", "4", group0("0"))))
		require.Len(t, ds.PodList(AllPodsPredicate), 4)

		// worker-index=1 with N=2 claims global [2,3], overlaps p0, and is deferred.
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), makePod("p1", "10.0.0.2", "2", group0("1"))))
		assert.Len(t, ds.PodList(AllPodsPredicate), 4)

		// Shrinking p0 to [0,1] immediately admits deferred p1 on [2,3] without re-sending p1.
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), makePod("p0", "10.0.0.1", "2", group0("0"))))
		eps := ds.PodList(AllPodsPredicate)
		require.Len(t, eps, 4)
		gotRanks := make(map[string][]int)
		for _, ep := range eps {
			md := ep.GetMetadata()
			gotRanks[md.Name] = append(gotRanks[md.Name], md.RankIndex)
		}
		assert.ElementsMatch(t, []int{0, 1}, gotRanks["p0"])
		assert.ElementsMatch(t, []int{2, 3}, gotRanks["p1"])
	})

	t.Run("different_name_replacement_promoted_on_delete_and_shrink", func(t *testing.T) {
		t.Parallel()
		lbls := map[string]string{
			podutil.LWSNameLabel:        "prefill",
			podutil.LWSGroupIndexLabel:  "0",
			podutil.LWSWorkerIndexLabel: "1",
		}
		podNames := func(ds Datastore) []string {
			eps := ds.PodList(AllPodsPredicate)
			names := make([]string, 0, len(eps))
			for _, ep := range eps {
				names = append(names, ep.GetMetadata().Name)
			}
			return names
		}

		// New Ready before old deleted: deferred pod is promoted immediately on PodDelete(old).
		ds := newPoolDS(t, podutil.LWSWorkerIndexLabel)
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), makePod("old-w1", "10.0.0.1", "2", lbls)))
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), makePod("b-new-w1", "10.0.0.2", "2", lbls)))
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), makePod("a-new-w1", "10.0.0.3", "2", lbls)))
		assert.ElementsMatch(t, []string{"old-w1", "old-w1"}, podNames(ds))

		ds.PodDelete("old-w1")
		assert.ElementsMatch(t, []string{"a-new-w1", "a-new-w1"}, podNames(ds))

		// Deleting a-new-w1 promotes the next deferred pod in sorted Namespace/Name order.
		ds.PodDelete("a-new-w1")
		assert.ElementsMatch(t, []string{"b-new-w1", "b-new-w1"}, podNames(ds))

		// Deleting a deferred pod removes it so it is never resurrected.
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), makePod("c-new-w1", "10.0.0.4", "2", lbls)))
		ds.PodDelete("c-new-w1")
		ds.PodDelete("b-new-w1")
		assert.Empty(t, ds.PodList(AllPodsPredicate))

		// Non-overlap error on a deferred pod clears its deferral.
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), makePod("old-w1", "10.0.0.1", "2", lbls)))
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), makePod("bad-deferred", "10.0.0.5", "2", lbls)))
		badUpdate := makePod("bad-deferred", "10.0.0.5", "2", lbls, "--data-parallel-start-rank=9")
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), badUpdate))
		ds.PodDelete("old-w1")
		assert.Empty(t, ds.PodList(AllPodsPredicate))

		// Old deleted before new Ready admits new immediately.
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), makePod("old-w1", "10.0.0.1", "2", lbls)))
		ds.PodDelete("old-w1")
		assert.Empty(t, ds.PodList(AllPodsPredicate))
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), makePod("new-w1", "10.0.0.6", "2", lbls)))
		assert.ElementsMatch(t, []string{"new-w1", "new-w1"}, podNames(ds))

		// Clear empties deferred pods.
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), makePod("waiting-w1", "10.0.0.7", "2", lbls)))
		assert.True(t, ds.hasDeferredPods.Load())
		ds.Clear()
		assert.False(t, ds.hasDeferredPods.Load())
		ds.dpRankMu.Lock()
		deferredLen := len(ds.dpDeferredPods)
		ds.dpRankMu.Unlock()
		assert.Zero(t, deferredLen)

		// Deferral map respects maxDeferredOverlapPods.
		dsCap := newPoolDS(t, podutil.LWSWorkerIndexLabel)
		require.NoError(t, dsCap.PodUpdateOrAddIfNotExist(t.Context(), makePod("holder", "10.0.0.1", "2", lbls)))
		for i := range maxDeferredOverlapPods + 5 {
			p := makePod("defer-"+strconv.Itoa(i), "10.0.1.1", "2", lbls)
			require.NoError(t, dsCap.PodUpdateOrAddIfNotExist(t.Context(), p))
		}
		dsCap.dpRankMu.Lock()
		assert.Len(t, dsCap.dpDeferredPods, maxDeferredOverlapPods)
		dsCap.dpRankMu.Unlock()
	})

	t.Run("distinct_lws_groups_admitted_without_false_positive", func(t *testing.T) {
		t.Parallel()
		ds := newPoolDS(t, podutil.LWSWorkerIndexLabel)
		podA := makePod("lws-0-0", "10.0.0.1", "4", map[string]string{
			podutil.LWSNameLabel:        "prefill",
			podutil.LWSGroupIndexLabel:  "0",
			podutil.LWSWorkerIndexLabel: "0",
		})
		podB := makePod("lws-1-0", "10.0.0.2", "4", map[string]string{
			podutil.LWSNameLabel:        "prefill",
			podutil.LWSGroupIndexLabel:  "1",
			podutil.LWSWorkerIndexLabel: "0",
		})
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), podA))
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), podB))
		assert.Len(t, ds.PodList(AllPodsPredicate), 8)
	})

	t.Run("non_lws_multi_replica_same_start_rank_both_admitted", func(t *testing.T) {
		t.Parallel()
		ds := newPoolDS(t, "dp-index")
		podA := makePod("rep-a", "10.0.0.1", "2", map[string]string{"dp-index": "1"})
		podB := makePod("rep-b", "10.0.0.2", "2", map[string]string{"dp-index": "1"})
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), podA))
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), podB))
		eps := ds.PodList(AllPodsPredicate)
		require.Len(t, eps, 4)
		for _, ep := range eps {
			assert.Equal(t, routing.DataParallelRankSpaceGlobal, ep.GetMetadata().RankSpace)
		}
	})

	t.Run("max_int_boundary_same_lws_group_overlap_dropped", func(t *testing.T) {
		t.Parallel()
		ds := newPoolDS(t, podutil.LWSWorkerIndexLabel)
		lbls := map[string]string{
			podutil.LWSNameLabel:        "prefill",
			podutil.LWSGroupIndexLabel:  "0",
			podutil.LWSWorkerIndexLabel: strconv.Itoa((math.MaxInt - 1) / 2),
		}
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), makePod("p-a", "10.0.0.1", "2", lbls)))
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), makePod("p-b", "10.0.0.2", "2", lbls)))
		eps := ds.PodList(AllPodsPredicate)
		require.Len(t, eps, 2)
		gotRanks := []int{eps[0].GetMetadata().RankIndex, eps[1].GetMetadata().RankIndex}
		assert.ElementsMatch(t, []int{math.MaxInt - 1, math.MaxInt}, gotRanks)
		assert.Equal(t, "p-a", eps[0].GetMetadata().Name)
		assert.Equal(t, "p-a", eps[1].GetMetadata().Name)
	})

	t.Run("concurrent_conflicting_pods_admits_only_one", func(t *testing.T) {
		t.Parallel()
		ds := newPoolDS(t, podutil.LWSWorkerIndexLabel)
		lbls := map[string]string{
			podutil.LWSNameLabel:        "prefill",
			podutil.LWSGroupIndexLabel:  "0",
			podutil.LWSWorkerIndexLabel: "0",
		}
		podA := makePod("p-a", "10.0.0.1", "2", lbls)
		podB := makePod("p-b", "10.0.0.2", "2", lbls)

		var wg sync.WaitGroup
		wg.Add(2)
		go func() {
			defer wg.Done()
			_ = ds.PodUpdateOrAddIfNotExist(t.Context(), podA)
		}()
		go func() {
			defer wg.Done()
			_ = ds.PodUpdateOrAddIfNotExist(t.Context(), podB)
		}()
		wg.Wait()
		assert.Len(t, ds.PodList(AllPodsPredicate), 2)
	})

	t.Run("endpoint_upsert_rejects_mixed_rank_space", func(t *testing.T) {
		t.Parallel()
		ds := newPoolDS(t, "")
		ctx := t.Context()
		ds.EndpointUpsert(ctx, &fwkdl.EndpointMetadata{
			ID:           types.NamespacedName{Namespace: "default", Name: "a-rank-0"},
			Name:         "a",
			Address:      "10.0.0.1",
			Port:         "8000",
			RankIndex:    0,
			RankByHeader: true,
			RankSpace:    routing.DataParallelRankSpaceLocal,
		})
		ds.EndpointUpsert(ctx, &fwkdl.EndpointMetadata{
			ID:           types.NamespacedName{Namespace: "default", Name: "b-rank-0"},
			Name:         "b",
			Address:      "10.0.0.2",
			Port:         "8000",
			RankIndex:    2,
			RankByHeader: true,
			RankSpace:    routing.DataParallelRankSpaceGlobal,
		})
		eps := ds.PodList(AllPodsPredicate)
		require.Len(t, eps, 1)
		assert.Equal(t, "a", eps[0].GetMetadata().Name)
	})

	t.Run("endpoint_upsert_same_name_sibling_blocks_rank_space_change", func(t *testing.T) {
		t.Parallel()
		ds := newPoolDS(t, "")
		ctx := t.Context()
		a0 := &fwkdl.EndpointMetadata{
			ID:           types.NamespacedName{Namespace: "default", Name: "a-0"},
			Name:         "a",
			Address:      "10.0.0.1",
			Port:         "8000",
			RankIndex:    0,
			RankByHeader: true,
			RankSpace:    routing.DataParallelRankSpaceLocal,
		}
		a1 := &fwkdl.EndpointMetadata{
			ID:           types.NamespacedName{Namespace: "default", Name: "a-1"},
			Name:         "a",
			Address:      "10.0.0.1",
			Port:         "8000",
			RankIndex:    1,
			RankByHeader: true,
			RankSpace:    routing.DataParallelRankSpaceLocal,
		}
		ds.EndpointUpsert(ctx, a0)
		ds.EndpointUpsert(ctx, a1)

		a0Global := a0.Clone()
		a0Global.RankSpace = routing.DataParallelRankSpaceGlobal
		ds.EndpointUpsert(ctx, a0Global)

		byID := make(map[string]routing.DataParallelRankSpace)
		for _, ep := range ds.PodList(AllPodsPredicate) {
			md := ep.GetMetadata()
			byID[md.ID.Name] = md.RankSpace
		}
		assert.Equal(t, map[string]routing.DataParallelRankSpace{
			"a-0": routing.DataParallelRankSpaceLocal,
			"a-1": routing.DataParallelRankSpaceLocal,
		}, byID)

		// Once sibling a-1 is removed, updating a-0 alone to global succeeds.
		ds.EndpointDelete(a1.ID)
		ds.EndpointUpsert(ctx, a0Global)
		eps := ds.PodList(AllPodsPredicate)
		require.Len(t, eps, 1)
		assert.Equal(t, routing.DataParallelRankSpaceGlobal, eps[0].GetMetadata().RankSpace)
	})

	t.Run("unconfigured_start_rank_warning_deduplicates_and_cleans_up", func(t *testing.T) {
		t.Parallel()
		ds := newPoolDS(t, "")
		var (
			logMu    sync.Mutex
			warnings int
		)
		logger := funcr.New(func(_, args string) {
			if strings.Contains(args, "non-zero LWS worker index without --data-parallel-start-rank-label") {
				logMu.Lock()
				warnings++
				logMu.Unlock()
			}
		}, funcr.Options{})
		warningCount := func() int {
			logMu.Lock()
			defer logMu.Unlock()
			return warnings
		}
		ctx := log.IntoContext(t.Context(), logger)
		pool := fwkgaie.MakeInferencePool("test-pool").Namespace("default").
			Selector(map[string]string{"app": "vllm"}).ObjRef()
		pool.Spec.TargetPorts = []v1.Port{{Number: 8000}}
		epPool := poolutil.InferencePoolToEndpointPool(pool)
		require.NoError(t, ds.PoolSet(ctx, fake.NewFakeClient(), epPool))

		p := makePod("lws-w1", "10.0.0.1", "2", map[string]string{"app": "vllm", podutil.LWSWorkerIndexLabel: "1"})
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, p))
		assert.Equal(t, 1, warningCount())

		// Duplicate update does not emit a second warning.
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, p))
		assert.Equal(t, 1, warningCount())

		// PodDelete clears warning state so re-add warns again.
		ds.PodDelete(p.Name)
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, p))
		assert.Equal(t, 2, warningCount())

		// Resolving the warning condition via worker-index=0 clears state.
		resolved := makePod("lws-w1", "10.0.0.1", "2", map[string]string{"app": "vllm", podutil.LWSWorkerIndexLabel: "0"})
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, resolved))
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, p))
		assert.Equal(t, 3, warningCount())

		// Resync pruning an absent pod clears warning state.
		emptyClient := fake.NewClientBuilder().WithLists(&corev1.PodList{}).Build()
		ds.mu.Lock()
		require.NoError(t, ds.podResyncAll(ctx, emptyClient, &staleSeries{}))
		ds.mu.Unlock()
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, p))
		assert.Equal(t, 4, warningCount())

		// Clear resets warning state.
		ds.Clear()
		require.NoError(t, ds.PoolSet(ctx, fake.NewFakeClient(), epPool))
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, p))
		assert.Equal(t, 5, warningCount())
	})

	t.Run("resync_handles_shrink_swap_and_deterministic_order", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		ds := newPoolDS(t, podutil.LWSWorkerIndexLabel)
		pool := fwkgaie.MakeInferencePool("test-pool").Namespace("default").
			Selector(map[string]string{"app": "vllm"}).ObjRef()
		pool.Spec.TargetPorts = []v1.Port{{Number: 8000}}
		epPool := poolutil.InferencePoolToEndpointPool(pool)
		group0 := func(workerIdx string) map[string]string {
			return map[string]string{
				"app":                       "vllm",
				podutil.LWSNameLabel:        "prefill",
				podutil.LWSGroupIndexLabel:  "0",
				podutil.LWSWorkerIndexLabel: workerIdx,
			}
		}

		// Start with z-pod holding [0..3].
		require.NoError(t, ds.PoolSet(ctx, fake.NewFakeClient(), epPool))
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, makePod("z-pod", "10.0.0.1", "4", group0("0"))))

		// Shrink z-pod to [0..1] while a-pod claims [2..3] in the same resync.
		zShrunk := makePod("z-pod", "10.0.0.1", "2", group0("0"))
		aPod := makePod("a-pod", "10.0.0.2", "2", group0("1"))
		shrinkClient := fake.NewClientBuilder().WithLists(&corev1.PodList{Items: []corev1.Pod{*zShrunk, *aPod}}).Build()
		ds.mu.Lock()
		require.NoError(t, ds.podResyncAll(ctx, shrinkClient, &staleSeries{}))
		ds.mu.Unlock()
		assert.Len(t, ds.PodList(AllPodsPredicate), 4)

		// Swap worker indices between a-pod and z-pod.
		aSwapped := makePod("a-pod", "10.0.0.2", "2", group0("0"))
		zSwapped := makePod("z-pod", "10.0.0.1", "2", group0("1"))
		swapClient := fake.NewClientBuilder().WithLists(&corev1.PodList{Items: []corev1.Pod{*zSwapped, *aSwapped}}).Build()
		ds.mu.Lock()
		require.NoError(t, ds.podResyncAll(ctx, swapClient, &staleSeries{}))
		ds.mu.Unlock()
		gotRanks := make(map[string][]int)
		for _, ep := range ds.PodList(AllPodsPredicate) {
			md := ep.GetMetadata()
			gotRanks[md.Name] = append(gotRanks[md.Name], md.RankIndex)
		}
		assert.ElementsMatch(t, []int{0, 1}, gotRanks["a-pod"])
		assert.ElementsMatch(t, []int{2, 3}, gotRanks["z-pod"])

		// Overlapping list [b-pod, a-pod] deterministically admits a-pod and defers b-pod.
		bOverlap := makePod("b-pod", "10.0.0.3", "2", group0("0"))
		overlapClient := fake.NewClientBuilder().WithLists(&corev1.PodList{Items: []corev1.Pod{*bOverlap, *aSwapped}}).Build()
		ds.mu.Lock()
		require.NoError(t, ds.podResyncAll(ctx, overlapClient, &staleSeries{}))
		ds.mu.Unlock()
		eps := ds.PodList(AllPodsPredicate)
		require.Len(t, eps, 2)
		for _, ep := range eps {
			assert.Equal(t, "a-pod", ep.GetMetadata().Name)
		}
		ds.dpRankMu.Lock()
		_, hasB := ds.dpDeferredPods["default/b-pod"]
		ds.dpRankMu.Unlock()
		assert.True(t, hasB)

		// Resync without b-pod prunes it from dpDeferredPods.
		pruneClient := fake.NewClientBuilder().WithLists(&corev1.PodList{Items: []corev1.Pod{*aSwapped}}).Build()
		ds.mu.Lock()
		require.NoError(t, ds.podResyncAll(ctx, pruneClient, &staleSeries{}))
		ds.mu.Unlock()
		assert.False(t, ds.hasDeferredPods.Load())
	})

	t.Run("resync_swap_never_exposes_duplicate_global_ranks", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		var (
			ds    *datastore
			obsMu sync.Mutex
			dups  []int
		)
		checkNoDuplicateRanks := func() {
			if ds == nil {
				return
			}
			seen := make(map[int]string)
			for _, ep := range ds.PodList(AllPodsPredicate) {
				md := ep.GetMetadata()
				if !md.RankByHeader || md.RankSpace != routing.DataParallelRankSpaceGlobal {
					continue
				}
				if podutil.DataParallelGroupKey(md.Labels) != "prefill/0" {
					continue
				}
				if prev, exists := seen[md.RankIndex]; exists && prev != md.Name {
					obsMu.Lock()
					dups = append(dups, md.RankIndex)
					obsMu.Unlock()
				}
				seen[md.RankIndex] = md.Name
			}
		}
		factory := &datalayer.FakeEndpointFactory{
			NewEndpointFn: func(_ context.Context, meta *fwkdl.EndpointMetadata) fwkdl.Endpoint {
				checkNoDuplicateRanks()
				return fwkdl.NewEndpoint(meta, fwkdl.NewMetrics())
			},
			UpdateEndpointFn: func(_ context.Context, _ fwkdl.Endpoint) {
				checkNoDuplicateRanks()
			},
			ReleaseEndpointFn: func(_ fwkdl.Endpoint) {
				checkNoDuplicateRanks()
			},
		}
		ds = NewDatastore(ctx, factory).WithDataParallelStartRankLabel(podutil.LWSWorkerIndexLabel).(*datastore)
		pool := fwkgaie.MakeInferencePool("test-pool").Namespace("default").
			Selector(map[string]string{"app": "vllm"}).ObjRef()
		pool.Spec.TargetPorts = []v1.Port{{Number: 8000}}
		epPool := poolutil.InferencePoolToEndpointPool(pool)
		require.NoError(t, ds.PoolSet(ctx, fake.NewFakeClient(), epPool))

		group0 := func(workerIdx string) map[string]string {
			return map[string]string{
				"app":                       "vllm",
				podutil.LWSNameLabel:        "prefill",
				podutil.LWSGroupIndexLabel:  "0",
				podutil.LWSWorkerIndexLabel: workerIdx,
			}
		}
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, makePod("a", "10.0.0.1", "2", group0("0"))))
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, makePod("b", "10.0.0.2", "2", group0("1"))))

		aSwapped := makePod("a", "10.0.0.1", "2", group0("1"))
		bSwapped := makePod("b", "10.0.0.2", "2", group0("0"))
		swapClient := fake.NewClientBuilder().WithLists(&corev1.PodList{Items: []corev1.Pod{*aSwapped, *bSwapped}}).Build()
		ds.mu.Lock()
		require.NoError(t, ds.podResyncAll(ctx, swapClient, &staleSeries{}))
		ds.mu.Unlock()
		checkNoDuplicateRanks()

		obsMu.Lock()
		assert.Empty(t, dups, "observed duplicate global ranks during swap")
		obsMu.Unlock()

		gotRanks := make(map[string][]int)
		for _, ep := range ds.PodList(AllPodsPredicate) {
			md := ep.GetMetadata()
			gotRanks[md.Name] = append(gotRanks[md.Name], md.RankIndex)
		}
		assert.ElementsMatch(t, []int{2, 3}, gotRanks["a"])
		assert.ElementsMatch(t, []int{0, 1}, gotRanks["b"])
	})

	t.Run("deferred_promotion_rolls_back_partial_ranks_and_recovers_on_pool_set", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		var (
			mu        sync.Mutex
			failOnce  = true
			releasedB []int
		)
		factory := &datalayer.FakeEndpointFactory{
			NewEndpointFn: func(_ context.Context, meta *fwkdl.EndpointMetadata) fwkdl.Endpoint {
				if meta.Name == "b" && meta.ID.Name == "b-rank-0" {
					mu.Lock()
					shouldFail := failOnce
					failOnce = false
					mu.Unlock()
					if shouldFail {
						return nil
					}
				}
				return fwkdl.NewEndpoint(meta, fwkdl.NewMetrics())
			},
			ReleaseEndpointFn: func(ep fwkdl.Endpoint) {
				md := ep.GetMetadata()
				if md.Name == "b" {
					mu.Lock()
					releasedB = append(releasedB, md.RankIndex)
					mu.Unlock()
				}
			},
		}
		ds := NewDatastore(ctx, factory).WithDataParallelStartRankLabel(podutil.LWSWorkerIndexLabel).(*datastore)
		pool := fwkgaie.MakeInferencePool("test-pool").Namespace("default").
			Selector(map[string]string{"app": "vllm"}).ObjRef()
		pool.Spec.TargetPorts = []v1.Port{{Number: 8000}}
		epPool := poolutil.InferencePoolToEndpointPool(pool)
		require.NoError(t, ds.PoolSet(ctx, fake.NewFakeClient(), epPool))

		lbls := map[string]string{
			"app":                       "vllm",
			podutil.LWSNameLabel:        "prefill",
			podutil.LWSGroupIndexLabel:  "0",
			podutil.LWSWorkerIndexLabel: "1",
		}
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, makePod("a", "10.0.0.1", "2", lbls)))
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, makePod("b", "10.0.0.2", "2", lbls)))
		require.True(t, ds.hasDeferredPods.Load())

		// PodDelete(a) triggers promotion of b; rank 0 drops, rank 1 must roll back.
		ds.PodDelete("a")
		assert.Empty(t, ds.PodList(AllPodsPredicate))
		assert.True(t, ds.hasDeferredPods.Load())
		mu.Lock()
		assert.Equal(t, []int{3}, releasedB)
		mu.Unlock()

		// An unchanged PoolSet retries deferred pods and admits both ranks of b.
		require.NoError(t, ds.PoolSet(ctx, fake.NewFakeClient(), epPool))
		eps := ds.PodList(AllPodsPredicate)
		require.Len(t, eps, 2)
		assert.False(t, ds.hasDeferredPods.Load())
		gotRanks := []int{eps[0].GetMetadata().RankIndex, eps[1].GetMetadata().RankIndex}
		assert.ElementsMatch(t, []int{2, 3}, gotRanks)
		assert.Equal(t, "b", eps[0].GetMetadata().Name)
		assert.Equal(t, "b", eps[1].GetMetadata().Name)
	})

	t.Run("partial_multi_rank_downgrade_injected_nil", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		var (
			mu       sync.Mutex
			failOnce = true
		)
		factory := &datalayer.FakeEndpointFactory{
			NewEndpointFn: func(_ context.Context, meta *fwkdl.EndpointMetadata) fwkdl.Endpoint {
				if meta.ID.Name == "a-rank-0" {
					mu.Lock()
					shouldFail := failOnce
					failOnce = false
					mu.Unlock()
					if shouldFail {
						return nil
					}
				}
				return fwkdl.NewEndpoint(meta, fwkdl.NewMetrics())
			},
		}
		ds := NewDatastore(ctx, factory).WithDataParallelStartRankLabel(podutil.LWSWorkerIndexLabel).(*datastore)
		pool := fwkgaie.MakeInferencePool("test-pool").Namespace("default").
			Selector(map[string]string{"app": "vllm"}).ObjRef()
		pool.Spec.TargetPorts = []v1.Port{{Number: 8000}}
		require.NoError(t, ds.PoolSet(ctx, fake.NewFakeClient(), poolutil.InferencePoolToEndpointPool(pool)))

		lbls := map[string]string{
			"app":                       "vllm",
			podutil.LWSNameLabel:        "prefill",
			podutil.LWSGroupIndexLabel:  "0",
			podutil.LWSWorkerIndexLabel: "0",
		}
		err := ds.PodUpdateOrAddIfNotExist(ctx, makePod("a", "10.0.0.1", "2", lbls))
		require.ErrorIs(t, err, errRegistrationDropped)
		partial := ds.PodList(AllPodsPredicate)
		require.Len(t, partial, 1)
		assert.Equal(t, "a-rank-1", partial[0].GetMetadata().ID.Name)
		assert.True(t, partial[0].GetMetadata().RankByHeader)

		// Downgrade to single-rank must remove stale rank 1 and admit rank 0.
		single := makePod("a", "10.0.0.2", "", map[string]string{"app": "vllm"})
		delete(single.Annotations, fwkdl.DataParallelSizeLocalAnnotation)
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, single))
		eps := ds.PodList(AllPodsPredicate)
		require.Len(t, eps, 1)
		md := eps[0].GetMetadata()
		assert.Equal(t, "a-rank-0", md.ID.Name)
		assert.Equal(t, "10.0.0.2", md.Address)
		assert.Equal(t, "8000", md.Port)
		assert.Zero(t, md.RankIndex)
		assert.False(t, md.RankByHeader)
		assert.Empty(t, md.RankSpace)
	})

	t.Run("partial_multi_rank_downgrade_runtime_collision", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		rt := datalayer.NewTestRuntime(t, time.Second)
		var (
			mu       sync.Mutex
			created  int
			released int
			once     sync.Once
		)
		entered := make(chan struct{})
		resume := make(chan struct{})
		factory := &datalayer.FakeEndpointFactory{
			NewEndpointFn: func(ctx context.Context, meta *fwkdl.EndpointMetadata) fwkdl.Endpoint {
				ep := rt.NewEndpoint(ctx, meta)
				if ep != nil {
					mu.Lock()
					created++
					mu.Unlock()
					if meta.Name == "a" && meta.Address == "10.0.0.9" {
						once.Do(func() {
							close(entered)
							<-resume
						})
					}
				}
				return ep
			},
			ReleaseEndpointFn: func(ep fwkdl.Endpoint) {
				rt.ReleaseEndpoint(ep)
				mu.Lock()
				released++
				mu.Unlock()
			},
		}
		ds := NewDatastore(ctx, factory).WithDataParallelStartRankLabel(podutil.LWSWorkerIndexLabel).(*datastore)
		pool := fwkgaie.MakeInferencePool("test-pool").Namespace("default").
			Selector(map[string]string{"app": "vllm"}).ObjRef()
		pool.Spec.TargetPorts = []v1.Port{{Number: 8000}}
		require.NoError(t, ds.PoolSet(ctx, fake.NewFakeClient(), poolutil.InferencePoolToEndpointPool(pool)))

		inFlight := makePod("a", "10.0.0.9", "", map[string]string{"app": "vllm"})
		delete(inFlight.Annotations, fwkdl.DataParallelSizeLocalAnnotation)
		done := make(chan error, 1)
		go func() { done <- ds.PodUpdateOrAddIfNotExist(ctx, inFlight) }()
		<-entered

		lbls := map[string]string{
			"app":                       "vllm",
			podutil.LWSNameLabel:        "prefill",
			podutil.LWSGroupIndexLabel:  "0",
			podutil.LWSWorkerIndexLabel: "0",
		}
		err := ds.PodUpdateOrAddIfNotExist(ctx, makePod("a", "10.0.0.1", "2", lbls))
		require.ErrorIs(t, err, errRegistrationDropped)
		partial := ds.PodList(AllPodsPredicate)
		require.Len(t, partial, 1)
		assert.Equal(t, "a-rank-1", partial[0].GetMetadata().ID.Name)

		close(resume)
		require.NoError(t, <-done)

		single := makePod("a", "10.0.0.2", "", map[string]string{"app": "vllm"})
		delete(single.Annotations, fwkdl.DataParallelSizeLocalAnnotation)
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, single))
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, single))

		eps := ds.PodList(AllPodsPredicate)
		require.Len(t, eps, 1)
		md := eps[0].GetMetadata()
		assert.Equal(t, "a-rank-0", md.ID.Name)
		assert.Equal(t, "10.0.0.2", md.Address)
		assert.Equal(t, "8000", md.Port)
		assert.Zero(t, md.RankIndex)
		assert.False(t, md.RankByHeader)
		assert.Empty(t, md.RankSpace)

		mu.Lock()
		assert.Equal(t, 1, created-released)
		mu.Unlock()
		ds.Clear()
		mu.Lock()
		assert.Equal(t, created, released)
		mu.Unlock()
	})

	t.Run("pod_delete_and_clear_do_not_split_multi_rank_upsert", func(t *testing.T) {
		t.Parallel()
		for _, mode := range []string{"pod_delete", "clear"} {
			t.Run(mode, func(t *testing.T) {
				t.Parallel()
				ctx := t.Context()
				rank0Stored := make(chan struct{})
				releaseRank1 := make(chan struct{})
				rank0Released := make(chan struct{}, 1)
				var once sync.Once
				factory := &datalayer.FakeEndpointFactory{
					NewEndpointFn: func(_ context.Context, meta *fwkdl.EndpointMetadata) fwkdl.Endpoint {
						if meta.RankIndex == 1 {
							once.Do(func() {
								close(rank0Stored)
								<-releaseRank1
							})
						}
						return fwkdl.NewEndpoint(meta, fwkdl.NewMetrics())
					},
					ReleaseEndpointFn: func(ep fwkdl.Endpoint) {
						if ep.GetMetadata().RankIndex == 0 {
							select {
							case rank0Released <- struct{}{}:
							default:
							}
						}
					},
				}
				ds := NewDatastore(ctx, factory).(*datastore)
				pool := fwkgaie.MakeInferencePool("test-pool").Namespace("default").ObjRef()
				pool.Spec.TargetPorts = []v1.Port{{Number: 8000}}
				require.NoError(t, ds.PoolSet(ctx, fake.NewFakeClient(), poolutil.InferencePoolToEndpointPool(pool)))

				p := makePod("w1", "10.0.0.1", "2", map[string]string{podutil.LWSWorkerIndexLabel: "1"})
				upsertDone := make(chan error, 1)
				go func() {
					upsertDone <- ds.PodUpdateOrAddIfNotExist(ctx, p)
				}()
				<-rank0Stored

				opStarted := make(chan struct{})
				opDone := make(chan struct{})
				go func() {
					defer close(opDone)
					close(opStarted)
					if mode == "pod_delete" {
						ds.PodDelete(p.Name)
					} else {
						ds.Clear()
					}
				}()
				<-opStarted
				// Confirm the competing removal cannot release rank 0 while upsert holds dpRankMu.
				require.Never(t, func() bool {
					select {
					case <-rank0Released:
						return true
					default:
						return false
					}
				}, 30*time.Millisecond, 2*time.Millisecond, "removal released rank 0 before multi-rank upsert finished")
				close(releaseRank1)
				require.NoError(t, <-upsertDone)
				<-opDone

				if mode == "clear" {
					assert.False(t, ds.PoolHasSynced())
				} else {
					assert.True(t, ds.PoolHasSynced())
				}
				// Either removal ran after upsert (0 left, warning cleared) or before
				// upsert (all 2 ranks present, never a split single rank).
				remaining := len(ds.PodList(AllPodsPredicate))
				assert.Contains(t, []int{0, 2}, remaining)
				if remaining == 0 {
					_, warned := ds.startRankWarned.Load(p.Name)
					assert.False(t, warned)
				}
			})
		}
	})

	t.Run("resync_replacement_pod_replaces_stale_ranks", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		ds := newPoolDS(t, podutil.LWSWorkerIndexLabel)
		lbls := map[string]string{
			"app":                       "vllm",
			podutil.LWSNameLabel:        "prefill",
			podutil.LWSGroupIndexLabel:  "0",
			podutil.LWSWorkerIndexLabel: "0",
		}
		oldPod := makePod("old-w0", "10.0.0.1", "2", lbls)
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, oldPod))
		require.Len(t, ds.PodList(AllPodsPredicate), 2)

		newPod := makePod("new-w0", "10.0.0.2", "2", lbls)
		badPod := makePod("bad-w1", "10.0.0.3", "2", map[string]string{
			"app":                       "vllm",
			podutil.LWSWorkerIndexLabel: "1",
		}, "--data-parallel-start-rank=9")

		pool := fwkgaie.MakeInferencePool("test-pool").Namespace("default").ObjRef()
		pool.Spec.Selector.MatchLabels = map[v1.LabelKey]v1.LabelValue{"app": "vllm"}
		pool.Spec.TargetPorts = []v1.Port{{Number: 8000}}
		client := fake.NewClientBuilder().WithLists(&corev1.PodList{Items: []corev1.Pod{*newPod, *badPod}}).Build()
		require.NoError(t, ds.PoolSet(ctx, client, poolutil.InferencePoolToEndpointPool(pool)))

		eps := ds.PodList(AllPodsPredicate)
		require.Len(t, eps, 2)
		for _, ep := range eps {
			assert.Equal(t, "new-w0", ep.GetMetadata().Name)
		}
	})
}

func TestDataParallel_ConcurrentOperationsStress(t *testing.T) {
	t.Parallel()

	for _, startLabel := range []string{"", podutil.LWSWorkerIndexLabel} {
		mode := "local"
		if startLabel != "" {
			mode = "global"
		}
		t.Run(mode, func(t *testing.T) {
			t.Parallel()
			ctx := t.Context()
			ds := NewDatastore(ctx, &mockEndpointFactory{}).WithDataParallelStartRankLabel(startLabel).(*datastore)
			pool := fwkgaie.MakeInferencePool("test-pool").Namespace("default").
				Selector(map[string]string{"app": "vllm"}).ObjRef()
			pool.Spec.TargetPorts = []v1.Port{{Number: 8000}}
			epPool := poolutil.InferencePoolToEndpointPool(pool)
			require.NoError(t, ds.PoolSet(ctx, fake.NewFakeClient(), epPool))

			lbls := map[string]string{
				"app":                       "vllm",
				podutil.LWSNameLabel:        "prefill",
				podutil.LWSGroupIndexLabel:  "0",
				podutil.LWSWorkerIndexLabel: "1",
			}
			podA := &corev1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name:        "stress-a",
					Namespace:   "default",
					Labels:      lbls,
					Annotations: map[string]string{fwkdl.DataParallelSizeLocalAnnotation: "2"},
				},
				Status: corev1.PodStatus{
					Phase:      corev1.PodRunning,
					Conditions: []corev1.PodCondition{{Type: corev1.PodReady, Status: corev1.ConditionTrue}},
					PodIP:      "10.0.0.1",
				},
			}
			podB := podA.DeepCopy()
			podB.Name = "stress-b"
			podB.Status.PodIP = "10.0.0.2"
			resyncClient := fake.NewClientBuilder().WithLists(&corev1.PodList{Items: []corev1.Pod{*podA, *podB}}).Build()

			rankSpace := routing.DataParallelRankSpaceLocal
			if startLabel != "" {
				rankSpace = routing.DataParallelRankSpaceGlobal
			}
			epMeta := &fwkdl.EndpointMetadata{
				ID:           types.NamespacedName{Namespace: "default", Name: "ext-rank-0"},
				Name:         "ext",
				Address:      "10.0.0.9",
				Port:         "8000",
				RankIndex:    0,
				RankByHeader: true,
				RankSpace:    rankSpace,
			}

			const iters = 80
			var wg sync.WaitGroup
			wg.Add(7)
			go func() {
				defer wg.Done()
				for range iters {
					_ = ds.PodUpdateOrAddIfNotExist(ctx, podA)
					_ = ds.PodUpdateOrAddIfNotExist(ctx, podB)
				}
			}()
			go func() {
				defer wg.Done()
				for range iters {
					ds.PodDelete(podA.Name)
					ds.PodDelete(podB.Name)
				}
			}()
			go func() {
				defer wg.Done()
				for range iters {
					ds.EndpointUpsert(ctx, epMeta)
				}
			}()
			go func() {
				defer wg.Done()
				for range iters {
					ds.EndpointDelete(epMeta.ID)
				}
			}()
			go func() {
				defer wg.Done()
				for range iters {
					_ = ds.PodList(AllPodsPredicate)
				}
			}()
			go func() {
				defer wg.Done()
				for range iters {
					ds.Clear()
					_ = ds.PoolSet(ctx, resyncClient, epPool)
				}
			}()
			go func() {
				defer wg.Done()
				for range iters {
					ds.mu.Lock()
					if ds.pool != nil {
						_ = ds.podResyncAll(ctx, resyncClient, &staleSeries{})
					}
					ds.mu.Unlock()
				}
			}()
			wg.Wait()

			ds.Clear()
			assert.Empty(t, ds.PodList(AllPodsPredicate))
			assert.False(t, ds.hasDeferredPods.Load())
			_, warnedA := ds.startRankWarned.Load(podA.Name)
			assert.False(t, warnedA)
		})
	}
}

func TestDataParallel_SingleRankFastPathFencing(t *testing.T) {
	t.Parallel()

	makePool := func(port int32) *datalayer.EndpointPool {
		pool := fwkgaie.MakeInferencePool("test-pool").Namespace("default").
			Selector(map[string]string{"app": "vllm"}).ObjRef()
		pool.Spec.TargetPorts = []v1.Port{{Number: v1.PortNumber(port)}}
		return poolutil.InferencePoolToEndpointPool(pool)
	}
	makeSinglePod := func(name, ip string) *corev1.Pod {
		return &corev1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:      name,
				Namespace: "default",
				Labels:    map[string]string{"app": "vllm"},
			},
			Status: corev1.PodStatus{
				Phase:      corev1.PodRunning,
				Conditions: []corev1.PodCondition{{Type: corev1.PodReady, Status: corev1.ConditionTrue}},
				PodIP:      ip,
			},
		}
	}
	makeRankedPod := func(name, ip string) *corev1.Pod {
		return &corev1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:      name,
				Namespace: "default",
				Labels: map[string]string{
					"app":                       "vllm",
					podutil.LWSNameLabel:        "prefill",
					podutil.LWSGroupIndexLabel:  "0",
					podutil.LWSWorkerIndexLabel: "1",
				},
				Annotations: map[string]string{fwkdl.DataParallelSizeLocalAnnotation: "2"},
			},
			Status: corev1.PodStatus{
				Phase:      corev1.PodRunning,
				Conditions: []corev1.PodCondition{{Type: corev1.PodReady, Status: corev1.ConditionTrue}},
				PodIP:      ip,
			},
		}
	}

	t.Run("empty", func(t *testing.T) {
		t.Parallel()
		rt := datalayer.NewTestRuntime(t, time.Second)
		var (
			mu       sync.Mutex
			created  int
			released int
			once     sync.Once
		)
		entered := make(chan struct{})
		resume := make(chan struct{})
		factory := &datalayer.FakeEndpointFactory{
			NewEndpointFn: func(ctx context.Context, meta *fwkdl.EndpointMetadata) fwkdl.Endpoint {
				if meta.Name == "late" {
					once.Do(func() {
						close(entered)
						<-resume
					})
				}
				ep := rt.NewEndpoint(ctx, meta)
				if ep != nil {
					mu.Lock()
					created++
					mu.Unlock()
				}
				return ep
			},
			ReleaseEndpointFn: func(ep fwkdl.Endpoint) {
				rt.ReleaseEndpoint(ep)
				mu.Lock()
				released++
				mu.Unlock()
			},
		}
		ds := NewDatastore(t.Context(), factory).WithDataParallelStartRankLabel(podutil.LWSWorkerIndexLabel).(*datastore)
		require.NoError(t, ds.PoolSet(t.Context(), fake.NewFakeClient(), makePool(8000)))

		done := make(chan error, 1)
		go func() { done <- ds.PodUpdateOrAddIfNotExist(t.Context(), makeSinglePod("late", "10.0.0.1")) }()
		<-entered
		ds.Clear()
		close(resume)
		require.NoError(t, <-done)

		assert.False(t, ds.PoolHasSynced())
		assert.Empty(t, ds.PodList(AllPodsPredicate))
		mu.Lock()
		assert.Equal(t, created, released)
		mu.Unlock()
	})

	t.Run("recreated", func(t *testing.T) {
		t.Parallel()
		rt := datalayer.NewTestRuntime(t, time.Second)
		var (
			mu       sync.Mutex
			created  int
			released int
			once     sync.Once
		)
		entered := make(chan struct{})
		resume := make(chan struct{})
		factory := &datalayer.FakeEndpointFactory{
			NewEndpointFn: func(ctx context.Context, meta *fwkdl.EndpointMetadata) fwkdl.Endpoint {
				if meta.Name == "a" && meta.Port == "8000" {
					once.Do(func() {
						close(entered)
						<-resume
					})
				}
				ep := rt.NewEndpoint(ctx, meta)
				if ep != nil {
					mu.Lock()
					created++
					mu.Unlock()
				}
				return ep
			},
			ReleaseEndpointFn: func(ep fwkdl.Endpoint) {
				rt.ReleaseEndpoint(ep)
				mu.Lock()
				released++
				mu.Unlock()
			},
		}
		ds := NewDatastore(t.Context(), factory).WithDataParallelStartRankLabel(podutil.LWSWorkerIndexLabel).(*datastore)
		require.NoError(t, ds.PoolSet(t.Context(), fake.NewFakeClient(), makePool(8000)))

		done := make(chan error, 1)
		go func() { done <- ds.PodUpdateOrAddIfNotExist(t.Context(), makeSinglePod("a", "10.0.0.1")) }()
		<-entered

		ds.Clear()
		newA := makeRankedPod("a", "10.0.0.2")
		newB := makeRankedPod("b", "10.0.0.3")
		client := fake.NewClientBuilder().WithLists(&corev1.PodList{Items: []corev1.Pod{*newA, *newB}}).Build()
		require.NoError(t, ds.PoolSet(t.Context(), client, makePool(9000)))
		require.Len(t, ds.PodList(AllPodsPredicate), 2)
		require.True(t, ds.hasDeferredPods.Load())

		close(resume)
		require.NoError(t, <-done)

		eps := ds.PodList(AllPodsPredicate)
		require.Len(t, eps, 2)
		ranks := make([]int, 0, len(eps))
		for _, ep := range eps {
			md := ep.GetMetadata()
			assert.Equal(t, "a", md.Name)
			assert.Equal(t, "10.0.0.2", md.Address)
			assert.Equal(t, "9000", md.Port)
			assert.Equal(t, routing.DataParallelRankSpaceGlobal, md.RankSpace)
			ranks = append(ranks, md.RankIndex)
		}
		assert.ElementsMatch(t, []int{2, 3}, ranks)
		ds.dpRankMu.Lock()
		assert.Len(t, ds.dpDeferredPods, 1)
		ds.dpRankMu.Unlock()

		// Also verify recreated empty pool releases the stale single-rank endpoint.
		var (
			emptyMu       sync.Mutex
			emptyCreated  int
			emptyReleased int
			emptyOnce     sync.Once
		)
		emptyEntered := make(chan struct{})
		emptyResume := make(chan struct{})
		emptyRT := datalayer.NewTestRuntime(t, time.Second)
		emptyDS := NewDatastore(t.Context(), &datalayer.FakeEndpointFactory{
			NewEndpointFn: func(ctx context.Context, meta *fwkdl.EndpointMetadata) fwkdl.Endpoint {
				emptyOnce.Do(func() {
					close(emptyEntered)
					<-emptyResume
				})
				ep := emptyRT.NewEndpoint(ctx, meta)
				if ep != nil {
					emptyMu.Lock()
					emptyCreated++
					emptyMu.Unlock()
				}
				return ep
			},
			ReleaseEndpointFn: func(ep fwkdl.Endpoint) {
				emptyRT.ReleaseEndpoint(ep)
				emptyMu.Lock()
				emptyReleased++
				emptyMu.Unlock()
			},
		})
		require.NoError(t, emptyDS.PoolSet(t.Context(), fake.NewFakeClient(), makePool(8000)))
		emptyDone := make(chan error, 1)
		go func() { emptyDone <- emptyDS.PodUpdateOrAddIfNotExist(t.Context(), makeSinglePod("late", "10.0.0.4")) }()
		<-emptyEntered
		emptyDS.Clear()
		require.NoError(t, emptyDS.PoolSet(t.Context(), fake.NewFakeClient(), makePool(9000)))
		close(emptyResume)
		require.NoError(t, <-emptyDone)
		assert.True(t, emptyDS.PoolHasSynced())
		assert.Empty(t, emptyDS.PodList(AllPodsPredicate))
		emptyMu.Lock()
		assert.Equal(t, emptyCreated, emptyReleased)
		emptyMu.Unlock()

		mu.Lock()
		assert.Equal(t, created-released, 2)
		mu.Unlock()
	})

	t.Run("midclear", func(t *testing.T) {
		t.Parallel()
		rt := datalayer.NewTestRuntime(t, time.Second)
		var (
			mu          sync.Mutex
			created     int
			released    int
			lateOnce    sync.Once
			releaseOnce sync.Once
		)
		lateEntered := make(chan struct{})
		lateResume := make(chan struct{})
		clearEntered := make(chan struct{})
		lateFinished := make(chan struct{})
		lateDone := make(chan error, 1)
		factory := &datalayer.FakeEndpointFactory{
			NewEndpointFn: func(ctx context.Context, meta *fwkdl.EndpointMetadata) fwkdl.Endpoint {
				if meta.Name == "late" {
					lateOnce.Do(func() {
						close(lateEntered)
						<-lateResume
					})
				}
				ep := rt.NewEndpoint(ctx, meta)
				if ep != nil {
					mu.Lock()
					created++
					mu.Unlock()
				}
				return ep
			},
			ReleaseEndpointFn: func(ep fwkdl.Endpoint) {
				rt.ReleaseEndpoint(ep)
				mu.Lock()
				released++
				mu.Unlock()
				if ep.GetMetadata().Name == "existing" {
					releaseOnce.Do(func() {
						close(clearEntered)
						<-lateFinished
					})
				}
			},
		}
		ds := NewDatastore(t.Context(), factory)
		require.NoError(t, ds.PoolSet(t.Context(), fake.NewFakeClient(), makePool(8000)))
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), makeSinglePod("existing", "10.0.0.1")))

		go func() {
			defer close(lateFinished)
			lateDone <- ds.PodUpdateOrAddIfNotExist(t.Context(), makeSinglePod("late", "10.0.0.2"))
		}()
		<-lateEntered

		clearDone := make(chan struct{})
		go func() {
			defer close(clearDone)
			ds.Clear()
		}()
		<-clearEntered
		close(lateResume)
		require.NoError(t, <-lateDone)
		<-clearDone

		assert.False(t, ds.PoolHasSynced())
		assert.Empty(t, ds.PodList(AllPodsPredicate))
		mu.Lock()
		assert.Equal(t, created, released)
		mu.Unlock()
	})

	t.Run("same_key_single_vs_multi", func(t *testing.T) {
		t.Parallel()
		rt := datalayer.NewTestRuntime(t, time.Second)
		var once sync.Once
		entered := make(chan struct{})
		resume := make(chan struct{})
		factory := &datalayer.FakeEndpointFactory{
			NewEndpointFn: func(ctx context.Context, meta *fwkdl.EndpointMetadata) fwkdl.Endpoint {
				if meta.Name == "a" && meta.Address == "10.0.0.1" {
					once.Do(func() {
						close(entered)
						<-resume
					})
				}
				return rt.NewEndpoint(ctx, meta)
			},
			ReleaseEndpointFn: rt.ReleaseEndpoint,
		}
		ds := NewDatastore(t.Context(), factory).WithDataParallelStartRankLabel(podutil.LWSWorkerIndexLabel).(*datastore)
		require.NoError(t, ds.PoolSet(t.Context(), fake.NewFakeClient(), makePool(8000)))

		done := make(chan error, 1)
		go func() { done <- ds.PodUpdateOrAddIfNotExist(t.Context(), makeSinglePod("a", "10.0.0.1")) }()
		<-entered

		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), makeRankedPod("a", "10.0.0.2")))
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), makeRankedPod("b", "10.0.0.3")))
		require.Len(t, ds.PodList(AllPodsPredicate), 2)
		require.True(t, ds.hasDeferredPods.Load())

		close(resume)
		require.NoError(t, <-done)

		eps := ds.PodList(AllPodsPredicate)
		require.Len(t, eps, 2)
		ranks := make([]int, 0, len(eps))
		for _, ep := range eps {
			md := ep.GetMetadata()
			assert.Equal(t, "a", md.Name)
			assert.Equal(t, "10.0.0.2", md.Address)
			assert.Equal(t, "8000", md.Port)
			assert.Equal(t, routing.DataParallelRankSpaceGlobal, md.RankSpace)
			ranks = append(ranks, md.RankIndex)
		}
		assert.ElementsMatch(t, []int{2, 3}, ranks)
		ds.dpRankMu.Lock()
		assert.Len(t, ds.dpDeferredPods, 1)
		ds.dpRankMu.Unlock()
	})

	t.Run("port_change_after_list_error", func(t *testing.T) {
		t.Parallel()
		rt := datalayer.NewTestRuntime(t, time.Second)
		var (
			mu       sync.Mutex
			created  int
			released int
			once     sync.Once
		)
		entered := make(chan struct{})
		resume := make(chan struct{})
		factory := &datalayer.FakeEndpointFactory{
			NewEndpointFn: func(ctx context.Context, meta *fwkdl.EndpointMetadata) fwkdl.Endpoint {
				if meta.Name == "a" && meta.Port == "8000" {
					once.Do(func() {
						close(entered)
						<-resume
					})
				}
				ep := rt.NewEndpoint(ctx, meta)
				if ep != nil {
					mu.Lock()
					created++
					mu.Unlock()
				}
				return ep
			},
			ReleaseEndpointFn: func(ep fwkdl.Endpoint) {
				rt.ReleaseEndpoint(ep)
				mu.Lock()
				released++
				mu.Unlock()
			},
		}
		ds := NewDatastore(t.Context(), factory).WithDataParallelStartRankLabel(podutil.LWSWorkerIndexLabel).(*datastore)
		require.NoError(t, ds.PoolSet(t.Context(), fake.NewFakeClient(), makePool(8000)))

		done := make(chan error, 1)
		go func() { done <- ds.PodUpdateOrAddIfNotExist(t.Context(), makeSinglePod("a", "10.0.0.1")) }()
		<-entered

		listErr := errors.New("transient list error")
		reader := &errOnceListReader{Reader: fake.NewFakeClient(), err: listErr}
		pool9000 := makePool(9000)
		require.ErrorIs(t, ds.PoolSet(t.Context(), reader, pool9000), listErr)
		require.NoError(t, ds.PoolSet(t.Context(), reader, pool9000))
		require.True(t, ds.PoolHasSynced())
		require.Empty(t, ds.PodList(AllPodsPredicate))

		close(resume)
		require.NoError(t, <-done)

		assert.Empty(t, ds.PodList(AllPodsPredicate))
		mu.Lock()
		assert.Equal(t, created, released)
		mu.Unlock()
	})

	t.Run("retry_after_list_error_empty_list", func(t *testing.T) {
		t.Parallel()
		rt := datalayer.NewTestRuntime(t, time.Second)
		var (
			mu       sync.Mutex
			created  int
			released int
			once     sync.Once
		)
		entered := make(chan struct{})
		resume := make(chan struct{})
		factory := &datalayer.FakeEndpointFactory{
			NewEndpointFn: func(ctx context.Context, meta *fwkdl.EndpointMetadata) fwkdl.Endpoint {
				if meta.Name == "a" && meta.Address == "10.0.0.9" {
					once.Do(func() {
						close(entered)
						<-resume
					})
				}
				ep := rt.NewEndpoint(ctx, meta)
				if ep != nil {
					mu.Lock()
					created++
					mu.Unlock()
				}
				return ep
			},
			ReleaseEndpointFn: func(ep fwkdl.Endpoint) {
				rt.ReleaseEndpoint(ep)
				mu.Lock()
				released++
				mu.Unlock()
			},
		}
		ds := NewDatastore(t.Context(), factory).WithDataParallelStartRankLabel(podutil.LWSWorkerIndexLabel).(*datastore)
		require.NoError(t, ds.PoolSet(t.Context(), fake.NewFakeClient(), makePool(8000)))

		listErr := errors.New("transient list error")
		reader := &errOnceListReader{Reader: fake.NewFakeClient(), err: listErr}
		pool9000 := makePool(9000)
		require.ErrorIs(t, ds.PoolSet(t.Context(), reader, pool9000), listErr)

		done := make(chan error, 1)
		go func() { done <- ds.PodUpdateOrAddIfNotExist(t.Context(), makeSinglePod("a", "10.0.0.9")) }()
		<-entered

		require.NoError(t, ds.PoolSet(t.Context(), reader, pool9000))
		require.True(t, ds.PoolHasSynced())
		require.Empty(t, ds.PodList(AllPodsPredicate))

		close(resume)
		require.NoError(t, <-done)

		assert.Empty(t, ds.PodList(AllPodsPredicate))
		mu.Lock()
		assert.Equal(t, created, released)
		mu.Unlock()
	})

	t.Run("retry_after_list_error_preserves_resynced_pod", func(t *testing.T) {
		t.Parallel()
		rt := datalayer.NewTestRuntime(t, time.Second)
		var (
			mu       sync.Mutex
			created  int
			released int
			once     sync.Once
		)
		entered := make(chan struct{})
		resume := make(chan struct{})
		factory := &datalayer.FakeEndpointFactory{
			NewEndpointFn: func(ctx context.Context, meta *fwkdl.EndpointMetadata) fwkdl.Endpoint {
				if meta.Name == "a" && meta.Address == "10.0.0.9" {
					once.Do(func() {
						close(entered)
						<-resume
					})
				}
				ep := rt.NewEndpoint(ctx, meta)
				if ep != nil {
					mu.Lock()
					created++
					mu.Unlock()
				}
				return ep
			},
			ReleaseEndpointFn: func(ep fwkdl.Endpoint) {
				rt.ReleaseEndpoint(ep)
				mu.Lock()
				released++
				mu.Unlock()
			},
		}
		ds := NewDatastore(t.Context(), factory).WithDataParallelStartRankLabel(podutil.LWSWorkerIndexLabel).(*datastore)
		require.NoError(t, ds.PoolSet(t.Context(), fake.NewFakeClient(), makePool(8000)))

		listErr := errors.New("transient list error")
		fakeClient := fake.NewClientBuilder().WithObjects(makeSinglePod("a", "10.0.0.5")).Build()
		reader := &errOnceListReader{Reader: fakeClient, err: listErr}
		pool9000 := makePool(9000)
		require.ErrorIs(t, ds.PoolSet(t.Context(), reader, pool9000), listErr)

		done := make(chan error, 1)
		go func() { done <- ds.PodUpdateOrAddIfNotExist(t.Context(), makeSinglePod("a", "10.0.0.9")) }()
		<-entered

		require.NoError(t, ds.PoolSet(t.Context(), reader, pool9000))
		eps := ds.PodList(AllPodsPredicate)
		require.Len(t, eps, 1)
		require.Equal(t, "10.0.0.5", eps[0].GetMetadata().Address)
		require.Equal(t, "9000", eps[0].GetMetadata().Port)

		close(resume)
		require.NoError(t, <-done)

		eps = ds.PodList(AllPodsPredicate)
		require.Len(t, eps, 1)
		assert.Equal(t, "a", eps[0].GetMetadata().Name)
		assert.Equal(t, "10.0.0.5", eps[0].GetMetadata().Address)
		assert.Equal(t, "9000", eps[0].GetMetadata().Port)

		ds.Clear()
		mu.Lock()
		assert.GreaterOrEqual(t, created, 1)
		assert.Equal(t, created, released)
		mu.Unlock()
	})

	t.Run("same_key_single_vs_deferred_multi", func(t *testing.T) {
		t.Parallel()
		rt := datalayer.NewTestRuntime(t, time.Second)
		var (
			mu        sync.Mutex
			bCreated  int
			bReleased int
			once      sync.Once
		)
		entered := make(chan struct{})
		resume := make(chan struct{})
		factory := &datalayer.FakeEndpointFactory{
			NewEndpointFn: func(ctx context.Context, meta *fwkdl.EndpointMetadata) fwkdl.Endpoint {
				if meta.Name == "b" && meta.Address == "10.0.0.9" {
					once.Do(func() {
						close(entered)
						<-resume
					})
				}
				ep := rt.NewEndpoint(ctx, meta)
				if ep != nil && meta.Name == "b" {
					mu.Lock()
					bCreated++
					mu.Unlock()
				}
				return ep
			},
			ReleaseEndpointFn: func(ep fwkdl.Endpoint) {
				rt.ReleaseEndpoint(ep)
				if ep.GetMetadata().Name == "b" {
					mu.Lock()
					bReleased++
					mu.Unlock()
				}
			},
		}
		ds := NewDatastore(t.Context(), factory).WithDataParallelStartRankLabel(podutil.LWSWorkerIndexLabel).(*datastore)
		require.NoError(t, ds.PoolSet(t.Context(), fake.NewFakeClient(), makePool(8000)))

		makeWorker0 := func(name, ip string) *corev1.Pod {
			p := makeRankedPod(name, ip)
			p.Labels[podutil.LWSWorkerIndexLabel] = "0"
			return p
		}
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), makeWorker0("a", "10.0.0.1")))
		require.Len(t, ds.PodList(AllPodsPredicate), 2)

		done := make(chan error, 1)
		go func() { done <- ds.PodUpdateOrAddIfNotExist(t.Context(), makeSinglePod("b", "10.0.0.9")) }()
		<-entered

		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), makeWorker0("b", "10.0.0.2")))
		ds.dpRankMu.Lock()
		_, bDeferred := ds.dpDeferredPods["default/b"]
		ds.dpRankMu.Unlock()
		require.True(t, bDeferred)

		close(resume)
		require.NoError(t, <-done)

		eps := ds.PodList(AllPodsPredicate)
		require.Len(t, eps, 2)
		ranks := make([]int, 0, len(eps))
		for _, ep := range eps {
			md := ep.GetMetadata()
			assert.Equal(t, "a", md.Name)
			assert.Equal(t, "10.0.0.1", md.Address)
			assert.Equal(t, routing.DataParallelRankSpaceGlobal, md.RankSpace)
			ranks = append(ranks, md.RankIndex)
		}
		assert.ElementsMatch(t, []int{0, 1}, ranks)
		ds.dpRankMu.Lock()
		assert.Len(t, ds.dpDeferredPods, 1)
		_, stillDeferred := ds.dpDeferredPods["default/b"]
		ds.dpRankMu.Unlock()
		assert.True(t, stillDeferred)
		mu.Lock()
		assert.Equal(t, bCreated, bReleased)
		mu.Unlock()
	})
}

type errOnceListReader struct {
	client.Reader
	err    error
	failed bool
}

func (r *errOnceListReader) List(ctx context.Context, list client.ObjectList, opts ...client.ListOption) error {
	if !r.failed {
		r.failed = true
		return r.err
	}
	return r.Reader.List(ctx, list, opts...)
}

func TestDataParallel_FailedSelectorChangeEvictsDeferredPods(t *testing.T) {
	t.Parallel()

	makeSelectorPool := func(selector map[string]string, port int32) *datalayer.EndpointPool {
		pool := fwkgaie.MakeInferencePool("test-pool").Namespace("default").
			Selector(selector).ObjRef()
		pool.Spec.TargetPorts = []v1.Port{{Number: v1.PortNumber(port)}}
		return poolutil.InferencePoolToEndpointPool(pool)
	}
	makeRankedPod := func(name, app, ip string) *corev1.Pod {
		return &corev1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:      name,
				Namespace: "default",
				Labels: map[string]string{
					"app":                       app,
					podutil.LWSNameLabel:        "prefill",
					podutil.LWSGroupIndexLabel:  "0",
					podutil.LWSWorkerIndexLabel: "0",
				},
				Annotations: map[string]string{fwkdl.DataParallelSizeLocalAnnotation: "2"},
			},
			Status: corev1.PodStatus{
				Phase:      corev1.PodRunning,
				Conditions: []corev1.PodCondition{{Type: corev1.PodReady, Status: corev1.ConditionTrue}},
				PodIP:      ip,
			},
		}
	}

	t.Run("pruned_on_failed_selector_change", func(t *testing.T) {
		t.Parallel()
		ds := NewDatastore(t.Context(), datalayer.NewTestRuntime(t, time.Second)).
			WithDataParallelStartRankLabel(podutil.LWSWorkerIndexLabel).(*datastore)
		require.NoError(t, ds.PoolSet(t.Context(), fake.NewFakeClient(), makeSelectorPool(map[string]string{"app": "vllm"}, 8000)))

		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), makeRankedPod("a", "vllm", "10.0.0.1")))
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), makeRankedPod("b", "vllm", "10.0.0.2")))
		require.Len(t, ds.PodList(AllPodsPredicate), 2)
		ds.dpRankMu.Lock()
		_, bDeferred := ds.dpDeferredPods["default/b"]
		ds.dpRankMu.Unlock()
		require.True(t, bDeferred)

		listErr := errors.New("transient list error")
		reader := &errOnceListReader{Reader: fake.NewFakeClient(), err: listErr}
		require.ErrorIs(t, ds.PoolSet(t.Context(), reader, makeSelectorPool(map[string]string{"app": "alt"}, 9000)), listErr)

		ds.dpRankMu.Lock()
		_, bStillDeferred := ds.dpDeferredPods["default/b"]
		ds.dpRankMu.Unlock()
		assert.False(t, bStillDeferred)
		assert.False(t, ds.hasDeferredPods.Load())

		ds.PodDelete("a")
		assert.Empty(t, ds.PodList(AllPodsPredicate))
		ds.dpRankMu.Lock()
		assert.Empty(t, ds.dpDeferredPods)
		ds.dpRankMu.Unlock()
	})

	t.Run("reevaluate_skips_non_matching_deferred_pod", func(t *testing.T) {
		t.Parallel()
		ds := NewDatastore(t.Context(), datalayer.NewTestRuntime(t, time.Second)).
			WithDataParallelStartRankLabel(podutil.LWSWorkerIndexLabel).(*datastore)
		require.NoError(t, ds.PoolSet(t.Context(), fake.NewFakeClient(), makeSelectorPool(map[string]string{"app": "alt"}, 9000)))

		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), makeRankedPod("a", "alt", "10.0.0.1")))
		require.Len(t, ds.PodList(AllPodsPredicate), 2)

		ds.dpRankMu.Lock()
		require.True(t, ds.deferOverlapPodLocked(makeRankedPod("b", "vllm", "10.0.0.2")))
		ds.dpRankMu.Unlock()

		ds.PodDelete("a")
		assert.Empty(t, ds.PodList(AllPodsPredicate))
		ds.dpRankMu.Lock()
		assert.Empty(t, ds.dpDeferredPods)
		ds.dpRankMu.Unlock()
		assert.False(t, ds.hasDeferredPods.Load())
	})
}

func TestPodResyncAll_ConcurrentEndpointUpsertSingleRelease(t *testing.T) {
	t.Parallel()
	rt := datalayer.NewTestRuntime(t, time.Second)
	var (
		mu       sync.Mutex
		created  []fwkdl.Endpoint
		releases = make(map[fwkdl.Endpoint]int)
	)
	factory := &datalayer.FakeEndpointFactory{
		NewEndpointFn: func(ctx context.Context, meta *fwkdl.EndpointMetadata) fwkdl.Endpoint {
			ep := rt.NewEndpoint(ctx, meta)
			if ep != nil {
				mu.Lock()
				created = append(created, ep)
				mu.Unlock()
			}
			return ep
		},
		ReleaseEndpointFn: func(ep fwkdl.Endpoint) {
			rt.ReleaseEndpoint(ep)
			mu.Lock()
			releases[ep]++
			mu.Unlock()
		},
	}
	makePool := func(port int32) *datalayer.EndpointPool {
		pool := fwkgaie.MakeInferencePool("test-pool").Namespace("default").
			Selector(map[string]string{"app": "vllm"}).ObjRef()
		pool.Spec.TargetPorts = []v1.Port{{Number: v1.PortNumber(port)}}
		return poolutil.InferencePoolToEndpointPool(pool)
	}

	ds := NewDatastore(t.Context(), factory)
	require.NoError(t, ds.PoolSet(t.Context(), fake.NewFakeClient(), makePool(8000)))

	extID := types.NamespacedName{Namespace: "default", Name: "ext"}
	ds.EndpointUpsert(t.Context(), &fwkdl.EndpointMetadata{ID: extID, Name: "ext", Address: "10.0.0.7", Port: "8000"})
	require.Len(t, ds.PodList(AllPodsPredicate), 1)

	removingCh := make(chan struct{})
	replacedCh := make(chan struct{})
	var once sync.Once
	resyncLogger := funcr.New(func(_, args string) {
		if strings.Contains(args, "Removing endpoint") {
			once.Do(func() {
				close(removingCh)
				<-replacedCh
			})
		}
	}, funcr.Options{Verbosity: logutil.VERBOSE})

	upsertDone := make(chan struct{})
	go func() {
		defer close(upsertDone)
		defer close(replacedCh)
		<-removingCh
		ds.EndpointUpsert(t.Context(), &fwkdl.EndpointMetadata{ID: extID, Name: "ext", Address: "10.0.0.8", Port: "8000"})
	}()

	require.NoError(t, ds.PoolSet(log.IntoContext(t.Context(), resyncLogger), fake.NewFakeClient(), makePool(9000)))
	<-upsertDone

	assert.Empty(t, ds.PodList(AllPodsPredicate))
	mu.Lock()
	require.Len(t, created, 2)
	assert.Len(t, releases, 2)
	for i, ep := range created {
		assert.Equal(t, 1, releases[ep], "endpoint %d release count before Clear", i)
	}
	mu.Unlock()

	ds.Clear()
	mu.Lock()
	for i, ep := range created {
		assert.Equal(t, 1, releases[ep], "endpoint %d release count after Clear", i)
	}
	mu.Unlock()
}

func TestPodDelete_ConcurrentReplacementPromotesDeferredPod(t *testing.T) {
	t.Parallel()

	makePool := func() *datalayer.EndpointPool {
		pool := fwkgaie.MakeInferencePool("test-pool").Namespace("default").
			Selector(map[string]string{"app": "vllm"}).ObjRef()
		pool.Spec.TargetPorts = []v1.Port{{Number: 8000}}
		return poolutil.InferencePoolToEndpointPool(pool)
	}
	makePodB := func() *corev1.Pod {
		return &corev1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:      "b",
				Namespace: "default",
				Labels: map[string]string{
					"app":                       "vllm",
					podutil.LWSNameLabel:        "prefill",
					podutil.LWSGroupIndexLabel:  "0",
					podutil.LWSWorkerIndexLabel: "2",
				},
				Annotations: map[string]string{fwkdl.DataParallelSizeLocalAnnotation: "2"},
			},
			Status: corev1.PodStatus{
				Phase:      corev1.PodRunning,
				Conditions: []corev1.PodCondition{{Type: corev1.PodReady, Status: corev1.ConditionTrue}},
				PodIP:      "10.0.0.2",
			},
		}
	}
	aID := types.NamespacedName{Namespace: "default", Name: "a-rank-0"}
	aInitialMeta := func() *fwkdl.EndpointMetadata {
		return &fwkdl.EndpointMetadata{
			ID:      aID,
			Name:    "a",
			Address: "10.0.0.1",
			Port:    "8000",
			Labels: map[string]string{
				"app":                       "vllm",
				podutil.LWSNameLabel:        "prefill",
				podutil.LWSGroupIndexLabel:  "0",
				podutil.LWSWorkerIndexLabel: "2",
			},
			RankIndex:    4,
			RankByHeader: true,
			RankSpace:    routing.DataParallelRankSpaceGlobal,
		}
	}
	aReplacementMeta := func() *fwkdl.EndpointMetadata {
		return &fwkdl.EndpointMetadata{
			ID:      aID,
			Name:    "a",
			Address: "10.0.0.8",
			Port:    "8000",
			Labels:  map[string]string{"app": "vllm"},
		}
	}
	assertPodBPromoted := func(t *testing.T, ds *datastore, eps []fwkdl.Endpoint) {
		t.Helper()
		var ranks []int
		for _, ep := range eps {
			md := ep.GetMetadata()
			if md.Name != "b" {
				continue
			}
			assert.Equal(t, "10.0.0.2", md.Address)
			assert.Equal(t, "8000", md.Port)
			assert.True(t, md.RankByHeader)
			assert.Equal(t, routing.DataParallelRankSpaceGlobal, md.RankSpace)
			ranks = append(ranks, md.RankIndex)
		}
		assert.ElementsMatch(t, []int{4, 5}, ranks)
		ds.dpRankMu.Lock()
		assert.Empty(t, ds.dpDeferredPods)
		ds.dpRankMu.Unlock()
		assert.False(t, ds.hasDeferredPods.Load())
	}

	t.Run("in_flight_replacement", func(t *testing.T) {
		t.Parallel()
		rt := datalayer.NewTestRuntime(t, time.Second)
		var (
			mu       sync.Mutex
			created  []fwkdl.Endpoint
			releases = make(map[fwkdl.Endpoint]int)
			first    *hookedEndpoint
			once     sync.Once
		)
		inFlightEntered := make(chan struct{})
		resumeReplacement := make(chan struct{})
		factory := &datalayer.FakeEndpointFactory{
			NewEndpointFn: func(ctx context.Context, meta *fwkdl.EndpointMetadata) fwkdl.Endpoint {
				if meta.ID == aID && meta.Address == "10.0.0.8" {
					once.Do(func() {
						close(inFlightEntered)
						<-resumeReplacement
					})
				}
				ep := rt.NewEndpoint(ctx, meta)
				if ep == nil {
					return nil
				}
				if meta.ID == aID && meta.Address == "10.0.0.1" {
					wrapped := &hookedEndpoint{Endpoint: ep}
					first = wrapped
					ep = wrapped
				}
				mu.Lock()
				created = append(created, ep)
				mu.Unlock()
				return ep
			},
			ReleaseEndpointFn: func(ep fwkdl.Endpoint) {
				rt.ReleaseEndpoint(ep)
				mu.Lock()
				releases[ep]++
				mu.Unlock()
			},
		}

		ds := NewDatastore(t.Context(), factory).WithDataParallelStartRankLabel(podutil.LWSWorkerIndexLabel).(*datastore)
		require.NoError(t, ds.PoolSet(t.Context(), fake.NewFakeClient(), makePool()))
		ds.EndpointUpsert(t.Context(), aInitialMeta())
		require.NotNil(t, first)
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), makePodB()))
		require.Len(t, ds.PodList(AllPodsPredicate), 1)
		ds.dpRankMu.Lock()
		_, bDeferred := ds.dpDeferredPods["default/b"]
		ds.dpRankMu.Unlock()
		require.True(t, bDeferred)
		require.True(t, ds.hasDeferredPods.Load())

		upsertDone := make(chan struct{})
		first.onGetMetadata = func() {
			go func() {
				defer close(upsertDone)
				ds.EndpointUpsert(t.Context(), aReplacementMeta())
			}()
			<-inFlightEntered
		}

		ds.PodDelete("a")
		close(resumeReplacement)
		<-upsertDone

		eps := ds.PodList(AllPodsPredicate)
		assertPodBPromoted(t, ds, eps)

		live := make(map[fwkdl.Endpoint]struct{}, len(eps))
		for _, ep := range eps {
			live[ep] = struct{}{}
		}
		mu.Lock()
		require.Len(t, created, 4)
		assert.Len(t, live, 3)
		assert.Equal(t, 1, releases[first])
		for ep := range live {
			assert.Equal(t, 0, releases[ep])
		}
		mu.Unlock()

		ds.Clear()
		assert.Empty(t, ds.PodList(AllPodsPredicate))
		mu.Lock()
		assert.Len(t, releases, 4)
		for i, ep := range created {
			assert.Equal(t, 1, releases[ep], "endpoint %d release count after Clear", i)
		}
		mu.Unlock()
	})

	t.Run("published_replacement", func(t *testing.T) {
		t.Parallel()
		rt := datalayer.NewTestRuntime(t, time.Second)
		var (
			mu       sync.Mutex
			created  []fwkdl.Endpoint
			releases = make(map[fwkdl.Endpoint]int)
			first    *hookedEndpoint
		)
		factory := &datalayer.FakeEndpointFactory{
			NewEndpointFn: func(ctx context.Context, meta *fwkdl.EndpointMetadata) fwkdl.Endpoint {
				ep := rt.NewEndpoint(ctx, meta)
				if ep == nil {
					return nil
				}
				if meta.ID == aID && meta.Address == "10.0.0.1" {
					wrapped := &hookedEndpoint{Endpoint: ep}
					first = wrapped
					ep = wrapped
				}
				mu.Lock()
				created = append(created, ep)
				mu.Unlock()
				return ep
			},
			ReleaseEndpointFn: func(ep fwkdl.Endpoint) {
				rt.ReleaseEndpoint(ep)
				mu.Lock()
				releases[ep]++
				mu.Unlock()
			},
		}

		ds := NewDatastore(t.Context(), factory).WithDataParallelStartRankLabel(podutil.LWSWorkerIndexLabel).(*datastore)
		require.NoError(t, ds.PoolSet(t.Context(), fake.NewFakeClient(), makePool()))
		ds.EndpointUpsert(t.Context(), aInitialMeta())
		require.NotNil(t, first)
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(t.Context(), makePodB()))
		require.Len(t, ds.PodList(AllPodsPredicate), 1)
		ds.dpRankMu.Lock()
		_, bDeferred := ds.dpDeferredPods["default/b"]
		ds.dpRankMu.Unlock()
		require.True(t, bDeferred)
		require.True(t, ds.hasDeferredPods.Load())

		upsertDone := make(chan struct{})
		first.onGetMetadata = func() {
			go func() {
				defer close(upsertDone)
				ds.EndpointUpsert(t.Context(), aReplacementMeta())
			}()
			<-upsertDone
		}

		ds.PodDelete("a")

		eps := ds.PodList(AllPodsPredicate)
		require.Len(t, eps, 2)
		assertPodBPromoted(t, ds, eps)

		live := make(map[fwkdl.Endpoint]struct{}, len(eps))
		for _, ep := range eps {
			live[ep] = struct{}{}
		}
		mu.Lock()
		require.Len(t, created, 4)
		for i, ep := range created {
			if _, isLive := live[ep]; isLive {
				assert.Equal(t, 0, releases[ep], "live endpoint %d release count before Clear", i)
			} else {
				assert.Equal(t, 1, releases[ep], "removed endpoint %d release count before Clear", i)
			}
		}
		mu.Unlock()

		ds.Clear()
		assert.Empty(t, ds.PodList(AllPodsPredicate))
		mu.Lock()
		assert.Len(t, releases, 4)
		for i, ep := range created {
			assert.Equal(t, 1, releases[ep], "endpoint %d release count after Clear", i)
		}
		mu.Unlock()
	})
}

// A resync runs at startup and after each pool change. It must drop a pod whose
// rank count cannot be read, and keep the rank endpoints of the other pods.
func TestDataParallelSizeLocal_ResyncDropsPodWithMalformedAnnotation(t *testing.T) {
	ctx := context.Background()
	readyPod := func(name, ip, ranks string) *corev1.Pod {
		return &corev1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:        name,
				Namespace:   "default",
				Labels:      map[string]string{"app": "vllm"},
				Annotations: map[string]string{fwkdl.DataParallelSizeLocalAnnotation: ranks},
			},
			Status: corev1.PodStatus{
				Phase:      corev1.PodRunning,
				Conditions: []corev1.PodCondition{{Type: corev1.PodReady, Status: corev1.ConditionTrue}},
				PodIP:      ip,
			},
		}
	}
	names := func(ds Datastore) []string {
		endpoints := ds.PodList(AllPodsPredicate)
		got := make([]string, 0, len(endpoints))
		for _, ep := range endpoints {
			got = append(got, ep.GetMetadata().ID.Name)
		}
		return got
	}
	newPool := func(port int32) *datalayer.EndpointPool {
		pool := fwkgaie.MakeInferencePool("test-pool").Namespace("default").
			Selector(map[string]string{"app": "vllm"}).ObjRef()
		pool.Spec.TargetPorts = []v1.Port{{Number: v1.PortNumber(port)}}
		return poolutil.InferencePoolToEndpointPool(pool)
	}

	good := readyPod("good", "10.0.0.1", "2")
	bad := readyPod("bad", "10.0.0.2", "2")
	fakeClient := fake.NewClientBuilder().WithObjects(good, bad).Build()
	ds := NewDatastore(ctx, datalayer.NewTestRuntime(t, time.Second))
	require.NoError(t, ds.PoolSet(ctx, fakeClient, newPool(8000)))
	require.ElementsMatch(t, []string{"good-rank-0", "good-rank-1", "bad-rank-0", "bad-rank-1"}, names(ds))

	bad.Annotations[fwkdl.DataParallelSizeLocalAnnotation] = "two"
	require.NoError(t, fakeClient.Update(ctx, bad))
	// A changed target port makes PoolSet resync every pod.
	require.NoError(t, ds.PoolSet(ctx, fakeClient, newPool(8001)))

	assert.ElementsMatch(t, []string{"good-rank-0", "good-rank-1"}, names(ds))
}

func TestDataParallelSizeLocal_PortDeactivationRemovesRanks(t *testing.T) {
	ctx := context.Background()
	ds := NewDatastore(ctx, datalayer.NewTestRuntime(t, time.Second))
	pool := fwkgaie.MakeInferencePool("test-pool").Namespace("default").ObjRef()
	pool.Spec.TargetPorts = []v1.Port{{Number: 8000}}
	require.NoError(t, ds.PoolSet(ctx, fake.NewFakeClient(), poolutil.InferencePoolToEndpointPool(pool)))

	pod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name: "pod1", Namespace: "default",
			Annotations: map[string]string{fwkdl.DataParallelSizeLocalAnnotation: "2"},
		},
		Status: corev1.PodStatus{PodIP: "10.0.0.1"},
	}
	require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, pod))
	require.Len(t, ds.PodList(AllPodsPredicate), 2)

	pod.Annotations[activePortsAnnotation] = "9000"
	require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, pod))
	assert.Empty(t, ds.PodList(AllPodsPredicate))
}

func TestActivePortFiltering(t *testing.T) {
	// Create pods that are ready
	readyPod1 := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "pod1",
			Namespace: "default",
			Labels:    map[string]string{"app": "vllm"},
			Annotations: map[string]string{
				activePortsAnnotation: "8000,8002",
			},
		},
		Status: corev1.PodStatus{
			Phase: corev1.PodRunning,
			Conditions: []corev1.PodCondition{
				{Type: corev1.PodReady, Status: corev1.ConditionTrue},
			},
			PodIP: "10.0.0.1",
		},
	}

	// Pod without active ports annotation - should use all ports
	readyPod2 := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "pod2",
			Namespace: "default",
			Labels:    map[string]string{"app": "vllm"},
		},
		Status: corev1.PodStatus{
			Phase: corev1.PodRunning,
			Conditions: []corev1.PodCondition{
				{Type: corev1.PodReady, Status: corev1.ConditionTrue},
			},
			PodIP: "10.0.0.2",
		},
	}

	// Pod with empty active ports annotation
	readyPod3 := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "pod3",
			Namespace: "default",
			Labels:    map[string]string{"app": "vllm"},
			Annotations: map[string]string{
				activePortsAnnotation: "",
			},
		},
		Status: corev1.PodStatus{
			Phase: corev1.PodRunning,
			Conditions: []corev1.PodCondition{
				{Type: corev1.PodReady, Status: corev1.ConditionTrue},
			},
			PodIP: "10.0.0.3",
		},
	}

	tests := []struct {
		name              string
		pools             []v1.InferencePool
		pods              []*corev1.Pod
		wantEndpointCount int
		wantEndpointNames []string
	}{
		{
			name: "Pod with active ports annotation filters endpoints",
			pools: []v1.InferencePool{
				{
					Spec: v1.InferencePoolSpec{
						TargetPorts: []v1.Port{{Number: 8000}, {Number: 8001}, {Number: 8002}, {Number: 8003}},
					},
				},
			},
			pods:              []*corev1.Pod{readyPod1},
			wantEndpointCount: 2,                                      // Only ports 8000 and 8002 should be active
			wantEndpointNames: []string{"pod1-rank-0", "pod1-rank-2"}, // ranks 1 and 3 (for ports 8001 and 8003) should be skipped
		},
		{
			name: "Pod without active ports annotation uses all ports",
			pools: []v1.InferencePool{
				{
					Spec: v1.InferencePoolSpec{
						TargetPorts: []v1.Port{{Number: 8000}, {Number: 8001}},
					},
				},
			},
			pods:              []*corev1.Pod{readyPod2},
			wantEndpointCount: 2, // Both ports should be active
		},
		{
			name: "Pod with empty active ports annotation uses no ports",
			pools: []v1.InferencePool{
				{
					Spec: v1.InferencePoolSpec{
						TargetPorts: []v1.Port{{Number: 8000}, {Number: 8001}},
					},
				},
			},
			pods:              []*corev1.Pod{readyPod3},
			wantEndpointCount: 0, // No ports should be active
		},
		{
			name: "Multiple pods with different active port annotations",
			pools: []v1.InferencePool{
				{
					Spec: v1.InferencePoolSpec{
						TargetPorts: []v1.Port{{Number: 8000}, {Number: 8001}, {Number: 8002}},
					},
				},
			},
			pods:              []*corev1.Pod{readyPod1, readyPod2}, // pod1 has ports 8000,8002 active; pod2 has all ports active
			wantEndpointCount: 5,                                   // pod1: 2 endpoints (8000, 8002); pod2: 3 endpoints (8000, 8001, 8002)
		},
	}

	for _, test := range tests {
		period := time.Second
		factories := []datalayer.EndpointFactory{
			datalayer.NewTestRuntime(t, period),
		}
		for _, epf := range factories {
			t.Run(test.name, func(t *testing.T) {
				ctx := context.Background()
				scheme := runtime.NewScheme()
				_ = clientgoscheme.AddToScheme(scheme)
				_ = corev1.AddToScheme(scheme)

				// Create fake client
				fakeClient := fake.NewClientBuilder().
					WithScheme(scheme).
					Build()

				ds := NewDatastore(ctx, epf)

				// Use the first pool in the test
				if len(test.pools) > 0 {
					pool := test.pools[0]
					if err := ds.PoolSet(ctx, fakeClient, poolutil.InferencePoolToEndpointPool(&pool)); err != nil {
						t.Fatalf("Failed to set pool: %v", err)
					}
				}

				// Add all pods
				for _, pod := range test.pods {
					_ = ds.PodUpdateOrAddIfNotExist(ctx, pod)
				}

				// Check final endpoint count
				finalEndpoints := ds.PodList(AllPodsPredicate)
				if len(finalEndpoints) != test.wantEndpointCount {
					t.Errorf("Final endpoint count: got %d, want %d", len(finalEndpoints), test.wantEndpointCount)
				}

				// Check endpoint names if specified
				if test.wantEndpointNames != nil {
					gotNames := make([]string, 0, len(finalEndpoints))
					for _, ep := range finalEndpoints {
						gotNames = append(gotNames, ep.GetMetadata().ID.Name)
					}
					if diff := cmp.Diff(test.wantEndpointNames, gotNames, cmpopts.SortSlices(func(a, b string) bool { return a < b })); diff != "" {
						t.Errorf("Endpoint names mismatch (-want +got):\n%s", diff)
					}
				}
			})
		}
	}
}

func TestActivePortEndpointRemoval(t *testing.T) {
	// Create a pod initially with all ports active
	readyPod1 := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "pod1",
			Namespace: "default",
			Labels:    map[string]string{"app": "vllm"},
			Annotations: map[string]string{
				activePortsAnnotation: "8000,8001,8002",
			},
		},
		Status: corev1.PodStatus{
			Phase: corev1.PodRunning,
			Conditions: []corev1.PodCondition{
				{Type: corev1.PodReady, Status: corev1.ConditionTrue},
			},
			PodIP: "10.0.0.1",
		},
	}

	// Updated pod with fewer active ports
	updatedPod1 := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "pod1",
			Namespace: "default",
			Labels:    map[string]string{"app": "vllm"},
			Annotations: map[string]string{
				activePortsAnnotation: "8000",
			},
		},
		Status: corev1.PodStatus{
			Phase: corev1.PodRunning,
			Conditions: []corev1.PodCondition{
				{Type: corev1.PodReady, Status: corev1.ConditionTrue},
			},
			PodIP: "10.0.0.1",
		},
	}

	// Pod with no active ports
	inactivePod1 := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "pod1",
			Namespace: "default",
			Labels:    map[string]string{"app": "vllm"},
			Annotations: map[string]string{
				activePortsAnnotation: "",
			},
		},
		Status: corev1.PodStatus{
			Phase: corev1.PodRunning,
			Conditions: []corev1.PodCondition{
				{Type: corev1.PodReady, Status: corev1.ConditionTrue},
			},
			PodIP: "10.0.0.1",
		},
	}

	tests := []struct {
		name              string
		pool              *v1.InferencePool
		operations        []func(Datastore)
		initialPod        *corev1.Pod
		wantEndpointCount int
	}{
		{
			name: "Remove endpoints when active ports are reduced",
			pool: &v1.InferencePool{
				Spec: v1.InferencePoolSpec{
					TargetPorts: []v1.Port{{Number: 8000}, {Number: 8001}, {Number: 8002}},
				},
			},
			initialPod: readyPod1,
			operations: []func(Datastore){
				// Update the pod to reduce active ports from 3 to 1
				func(ds Datastore) {
					_ = ds.PodUpdateOrAddIfNotExist(context.Background(), updatedPod1)
				},
			},
			wantEndpointCount: 1, // Only port 8000 should remain active
		},
		{
			name: "Remove all endpoints when no active ports are specified",
			pool: &v1.InferencePool{
				Spec: v1.InferencePoolSpec{
					TargetPorts: []v1.Port{{Number: 8000}, {Number: 8001}},
				},
			},
			initialPod: readyPod1,
			operations: []func(Datastore){
				// Update the pod to have no active ports
				func(ds Datastore) {
					_ = ds.PodUpdateOrAddIfNotExist(context.Background(), inactivePod1)
				},
			},
			wantEndpointCount: 0, // No ports should remain active
		},
	}

	for _, test := range tests {
		period := time.Second
		factories := []datalayer.EndpointFactory{
			datalayer.NewTestRuntime(t, period),
		}
		for _, epf := range factories {
			t.Run(test.name, func(t *testing.T) {
				ctx := context.Background()
				scheme := runtime.NewScheme()
				_ = clientgoscheme.AddToScheme(scheme)
				_ = corev1.AddToScheme(scheme)

				// Create fake client
				fakeClient := fake.NewClientBuilder().
					WithScheme(scheme).
					Build()

				ds := NewDatastore(ctx, epf)

				// Set up the pool
				if err := ds.PoolSet(ctx, fakeClient, poolutil.InferencePoolToEndpointPool(test.pool)); err != nil {
					t.Fatalf("Failed to set pool: %v", err)
				}

				// Add the initial pod
				_ = ds.PodUpdateOrAddIfNotExist(ctx, test.initialPod)

				// Wait a bit for the datastore to process the pod
				time.Sleep(100 * time.Millisecond)

				// Check initial endpoint count (should be 3 since all 3 ports are active)
				initialEndpoints := ds.PodList(AllPodsPredicate)
				expectedInitialCount := len(test.pool.Spec.TargetPorts) // Expected based on target ports in pool
				if len(initialEndpoints) != expectedInitialCount {
					t.Logf("Initial endpoint count: got %d, want %d", len(initialEndpoints), expectedInitialCount)
					// Don't fail here, just log - we'll continue to test the reduction
				}

				// Execute operations that change active ports
				for _, op := range test.operations {
					op(ds)
				}

				// Check final endpoint count
				finalEndpoints := ds.PodList(AllPodsPredicate)
				if len(finalEndpoints) != test.wantEndpointCount {
					t.Errorf("Final endpoint count: got %d, want %d", len(finalEndpoints), test.wantEndpointCount)
				}
			})
		}
	}
}

// TestPodUpdateOrAddIfNotExist_ConcurrentPoolSet verifies that PodUpdateOrAddIfNotExist
// does not race with PoolSet. Before the fix, PodUpdateOrAddIfNotExist read ds.pool
// without holding ds.mu, which could panic or corrupt data when PoolSet concurrently
// replaces ds.pool under the write lock.
// Run with: go test -race -run TestPodUpdateOrAddIfNotExist_ConcurrentPoolSet
func TestPodUpdateOrAddIfNotExist_ConcurrentPoolSet(t *testing.T) {
	period := time.Second
	factories := map[string]datalayer.EndpointFactory{
		"Datalayer Runtime": datalayer.NewTestRuntime(t, period),
	}

	for name, epf := range factories {
		t.Run(name, func(t *testing.T) {
			scheme := runtime.NewScheme()
			_ = clientgoscheme.AddToScheme(scheme)
			fakeClient := fake.NewClientBuilder().WithScheme(scheme).Build()

			ctx := context.Background()
			ds := NewDatastore(ctx, epf)

			pool := poolutil.InferencePoolToEndpointPool(
				fwkgaie.MakeInferencePool("pool1").
					Namespace("default").
					Selector(map[string]string{"app": "vllm"}).
					TargetPorts(8000).ObjRef(),
			)
			_ = ds.PoolSet(ctx, fakeClient, pool)

			pod := &corev1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name:      "pod1",
					Namespace: "default",
					Labels:    map[string]string{"app": "vllm"},
				},
				Status: corev1.PodStatus{
					PodIP: "10.0.0.1",
					Conditions: []corev1.PodCondition{
						{Type: corev1.PodReady, Status: corev1.ConditionTrue},
					},
				},
			}

			var wg sync.WaitGroup
			wg.Add(2)

			// Goroutine 1: repeatedly call PoolSet (including nil to simulate reset).
			go func() {
				defer wg.Done()
				for range 500 {
					_ = ds.PoolSet(ctx, fakeClient, pool)
					_ = ds.PoolSet(ctx, fakeClient, nil)
					_ = ds.PoolSet(ctx, fakeClient, pool)
				}
			}()

			// Goroutine 2: repeatedly call PodUpdateOrAddIfNotExist.
			go func() {
				defer wg.Done()
				for range 1000 {
					_ = ds.PodUpdateOrAddIfNotExist(ctx, pod)
				}
			}()

			wg.Wait()
		})
	}
}

func TestExtractActivePorts(t *testing.T) {
	tests := []struct {
		name          string
		pod           *corev1.Pod
		validPorts    []int
		expectedPorts sets.Set[int]
	}{
		{
			name: "Pod without active ports annotation",
			pod: &corev1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name:        "test-pod",
					Namespace:   "default",
					Annotations: map[string]string{},
				},
			},
			validPorts:    []int{8000, 8001, 8002},
			expectedPorts: sets.New(8000, 8001, 8002),
		},
		{
			name: "Pod with empty active ports annotation",
			pod: &corev1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name:        "test-pod",
					Namespace:   "default",
					Annotations: map[string]string{activePortsAnnotation: ""},
				},
			},
			validPorts:    []int{8000, 8001, 8002},
			expectedPorts: sets.New[int](),
		},
		{
			name: "Pod with single port in annotation",
			pod: &corev1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name:        "test-pod",
					Namespace:   "default",
					Annotations: map[string]string{activePortsAnnotation: "8000"},
				},
			},
			validPorts:    []int{8000, 8001, 8002},
			expectedPorts: sets.New(8000),
		},
		{
			name: "Pod with multiple ports in annotation",
			pod: &corev1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name:        "test-pod",
					Namespace:   "default",
					Annotations: map[string]string{activePortsAnnotation: "8000,8001,8002"},
				},
			},
			validPorts:    []int{8000, 8001, 8002},
			expectedPorts: sets.New(8000, 8001, 8002),
		},
		{
			name: "Pod with multiple ports with spaces in annotation",
			pod: &corev1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name:        "test-pod",
					Namespace:   "default",
					Annotations: map[string]string{activePortsAnnotation: "8000, 8001 , 8002"},
				},
			},
			validPorts:    []int{8000, 8001, 8002},
			expectedPorts: sets.New(8000, 8001, 8002),
		},
		{
			name: "Pod with invalid port in annotation (non-numeric)",
			pod: &corev1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name:        "test-pod",
					Namespace:   "default",
					Annotations: map[string]string{activePortsAnnotation: "8000,invalid,8002"},
				},
			},
			validPorts:    []int{8000, 8001, 8002},
			expectedPorts: sets.New(8000, 8002),
		},
		{
			name: "Pod with invalid port in annotation (negative number)",
			pod: &corev1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name:        "test-pod",
					Namespace:   "default",
					Annotations: map[string]string{activePortsAnnotation: "8000,-1,8002"},
				},
			},
			validPorts:    []int{8000, 8001, 8002},
			expectedPorts: sets.New(8000, 8002),
		},
		{
			name: "Pod with duplicate ports in annotation",
			pod: &corev1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name:        "test-pod",
					Namespace:   "default",
					Annotations: map[string]string{activePortsAnnotation: "8000,8001,8000"},
				},
			},
			validPorts:    []int{8000, 8001, 8002},
			expectedPorts: sets.New(8000, 8001),
		},
		{
			name: "Pod with port not in validPorts",
			pod: &corev1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name:        "test-pod",
					Namespace:   "default",
					Annotations: map[string]string{activePortsAnnotation: "8000,9000"},
				},
			},
			validPorts:    []int{8000, 8001, 8002},
			expectedPorts: sets.New(8000),
		},
		{
			name: "Legacy GAIE annotation key is ignored",
			pod: &corev1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name:        "test-pod",
					Namespace:   "default",
					Annotations: map[string]string{"inference.networking.k8s.io/active-ports": "8000"},
				},
			},
			validPorts:    []int{8000, 8001, 8002},
			expectedPorts: sets.New(8000, 8001, 8002),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			activePorts := extractActivePorts(tt.pod, tt.validPorts)
			if !reflect.DeepEqual(activePorts, tt.expectedPorts) {
				t.Errorf("ExtractActivePorts() ports = %v, want %v", activePorts, tt.expectedPorts)
			}
		})
	}
}

// ---- EndpointUpsert / EndpointDelete tests -----------------------------------

func TestEndpointUpsert_NewEndpoint(t *testing.T) {
	const addr, port = "10.0.0.1", "8000"
	ctx := context.Background()
	ds := NewDatastore(ctx, &mockEndpointFactory{})
	id := types.NamespacedName{Name: "ep1", Namespace: "default"}

	ds.EndpointUpsert(ctx, &fwkdl.EndpointMetadata{ID: id, Address: addr, Port: port})

	eps := ds.PodList(AllPodsPredicate)
	assert.Len(t, eps, 1)
	assert.Equal(t, addr, eps[0].GetMetadata().Address)
}

func TestEndpointUpsert_UpdateExisting(t *testing.T) {
	const addr1, addr2 = "10.0.0.1", "10.0.0.2"
	ctx := context.Background()
	ds := NewDatastore(ctx, &mockEndpointFactory{})
	id := types.NamespacedName{Name: "ep1", Namespace: "default"}

	ds.EndpointUpsert(ctx, &fwkdl.EndpointMetadata{ID: id, Address: addr1})
	ds.EndpointUpsert(ctx, &fwkdl.EndpointMetadata{ID: id, Address: addr2})

	eps := ds.PodList(AllPodsPredicate)
	assert.Len(t, eps, 1)
	assert.Equal(t, addr2, eps[0].GetMetadata().Address)
}

func TestEndpointUpsert_UpdateExistingNotifiesEndpointFactory(t *testing.T) {
	const addr = "10.0.0.1"
	labels1 := map[string]string{"role": "a"}
	labels2 := map[string]string{"role": "b"}
	ctx := context.Background()
	factory := &mockEndpointFactory{}
	ds := NewDatastore(ctx, factory)
	id := types.NamespacedName{Name: "ep1", Namespace: "default"}

	ds.EndpointUpsert(ctx, &fwkdl.EndpointMetadata{ID: id, Address: addr, Labels: labels1})
	assert.Empty(t, factory.updateEvents())

	ds.EndpointUpsert(ctx, &fwkdl.EndpointMetadata{ID: id, Address: addr, Labels: labels2})

	updates := factory.updateEvents()
	assert.Len(t, updates, 1)
	assert.Equal(t, labels2, updates[0].GetMetadata().Labels)

	ds.EndpointUpsert(ctx, &fwkdl.EndpointMetadata{ID: id, Address: addr, Labels: labels2})
	assert.Len(t, factory.updateEvents(), 1)
}

func TestEndpointUpsert_AddressChangeReleasesThenRecreates(t *testing.T) {
	const addr1, addr2 = "10.0.0.1", "10.0.0.2"
	ctx := context.Background()

	var calls []string
	factory := &datalayer.FakeEndpointFactory{
		NewEndpointFn: func(_ context.Context, meta *fwkdl.EndpointMetadata) fwkdl.Endpoint {
			calls = append(calls, "new "+meta.Address)
			return fwkdl.NewEndpoint(meta, fwkdl.NewMetrics())
		},
		UpdateEndpointFn: func(_ context.Context, ep fwkdl.Endpoint) {
			calls = append(calls, "update "+ep.GetMetadata().Address)
		},
		ReleaseEndpointFn: func(ep fwkdl.Endpoint) {
			calls = append(calls, "release "+ep.GetMetadata().Address)
		},
	}
	ds := NewDatastore(ctx, factory)
	id := types.NamespacedName{Name: "ep1", Namespace: "default"}

	ds.EndpointUpsert(ctx, &fwkdl.EndpointMetadata{ID: id, Address: addr1})
	ds.EndpointUpsert(ctx, &fwkdl.EndpointMetadata{ID: id, Address: addr2})

	assert.Equal(t, []string{"new 10.0.0.1", "release 10.0.0.1", "new 10.0.0.2"}, calls)

	eps := ds.PodList(AllPodsPredicate)
	assert.Len(t, eps, 1)
	assert.Equal(t, addr2, eps[0].GetMetadata().Address)
}

func TestEndpointUpsert_PortChangeReleasesThenRecreates(t *testing.T) {
	const addr = "10.0.0.1"
	ctx := context.Background()

	var calls []string
	factory := &datalayer.FakeEndpointFactory{
		NewEndpointFn: func(_ context.Context, meta *fwkdl.EndpointMetadata) fwkdl.Endpoint {
			calls = append(calls, "new "+meta.Port)
			return fwkdl.NewEndpoint(meta, fwkdl.NewMetrics())
		},
		UpdateEndpointFn: func(_ context.Context, ep fwkdl.Endpoint) {
			calls = append(calls, "update "+ep.GetMetadata().Port)
		},
		ReleaseEndpointFn: func(ep fwkdl.Endpoint) {
			calls = append(calls, "release "+ep.GetMetadata().Port)
		},
	}
	ds := NewDatastore(ctx, factory)
	id := types.NamespacedName{Name: "ep1", Namespace: "default"}

	ds.EndpointUpsert(ctx, &fwkdl.EndpointMetadata{ID: id, Address: addr, Port: "8000"})
	ds.EndpointUpsert(ctx, &fwkdl.EndpointMetadata{ID: id, Address: addr, Port: "8001"})

	assert.Equal(t, []string{"new 8000", "release 8000", "new 8001"}, calls)

	eps := ds.PodList(AllPodsPredicate)
	assert.Len(t, eps, 1)
	assert.Equal(t, "8001", eps[0].GetMetadata().Port)
}

// hookedEndpoint runs onGetMetadata once, the next time its metadata is read.
type hookedEndpoint struct {
	fwkdl.Endpoint
	onGetMetadata func()
}

func (e *hookedEndpoint) GetMetadata() *fwkdl.EndpointMetadata {
	if hook := e.onGetMetadata; hook != nil {
		e.onGetMetadata = nil
		hook()
	}
	return e.Endpoint.GetMetadata()
}

func TestEndpointUpsert_LosingAddressRaceStillReleases(t *testing.T) {
	ctx := context.Background()
	id := types.NamespacedName{Name: "ep1", Namespace: "default"}

	var calls []string
	var first *hookedEndpoint
	factory := &datalayer.FakeEndpointFactory{
		NewEndpointFn: func(_ context.Context, meta *fwkdl.EndpointMetadata) fwkdl.Endpoint {
			calls = append(calls, "new "+meta.Address)
			ep := &hookedEndpoint{Endpoint: fwkdl.NewEndpoint(meta, fwkdl.NewMetrics())}
			if first == nil {
				first = ep
			}
			return ep
		},
		UpdateEndpointFn: func(_ context.Context, ep fwkdl.Endpoint) {
			calls = append(calls, "update "+ep.GetMetadata().Address)
		},
		ReleaseEndpointFn: func(ep fwkdl.Endpoint) {
			calls = append(calls, "release "+ep.GetMetadata().Address)
		},
	}
	ds := NewDatastore(ctx, factory)
	ds.EndpointUpsert(ctx, &fwkdl.EndpointMetadata{ID: id, Address: "10.0.0.1"})

	// While the upsert to 10.0.0.3 is between its Load and CompareAndDelete, another
	// upsert moves the endpoint to 10.0.0.2.
	first.onGetMetadata = func() {
		ds.EndpointUpsert(ctx, &fwkdl.EndpointMetadata{ID: id, Address: "10.0.0.2"})
	}
	ds.EndpointUpsert(ctx, &fwkdl.EndpointMetadata{ID: id, Address: "10.0.0.3"})

	assert.Equal(t, []string{
		"new 10.0.0.1",
		"release 10.0.0.1", "new 10.0.0.2",
		"release 10.0.0.2", "new 10.0.0.3",
	}, calls)
}

func TestEndpointUpsert_SemanticallyEqualMetadataDoesNotNotify(t *testing.T) {
	const addr = "10.0.0.1"
	ctx := context.Background()
	factory := &mockEndpointFactory{}
	ds := NewDatastore(ctx, factory)
	id := types.NamespacedName{Name: "ep1", Namespace: "default"}

	ds.EndpointUpsert(ctx, &fwkdl.EndpointMetadata{ID: id, Address: addr, Labels: nil})
	ds.EndpointUpsert(ctx, &fwkdl.EndpointMetadata{ID: id, Address: addr, Labels: map[string]string{}})

	assert.Empty(t, factory.updateEvents())
}

func TestEndpointUpsert_NewEndpointFactoryReturnsNil(t *testing.T) {
	ctx := context.Background()
	ds := NewDatastore(ctx, &mockEndpointFactory{returnNil: true})
	meta := &fwkdl.EndpointMetadata{ID: types.NamespacedName{Name: "ep1", Namespace: "default"}}

	assert.NotPanics(t, func() { ds.EndpointUpsert(ctx, meta) })
	assert.Empty(t, ds.PodList(AllPodsPredicate))
}

func TestEndpointDelete_Existing(t *testing.T) {
	ctx := context.Background()
	ds := NewDatastore(ctx, &mockEndpointFactory{})
	id := types.NamespacedName{Name: "ep1", Namespace: "default"}

	ds.EndpointUpsert(ctx, &fwkdl.EndpointMetadata{ID: id})
	assert.Len(t, ds.PodList(AllPodsPredicate), 1)

	ds.EndpointDelete(id)
	assert.Empty(t, ds.PodList(AllPodsPredicate))
}

// TestPodsSnapshotCurrent_CachedBetweenMutations verifies that the pods snapshot backing
// PodList is reused across calls that fall between mutations, and rebuilt once a mutation
// (EndpointUpsert/EndpointDelete) changes the pods map (#3078).
func TestPodsSnapshotCurrent_CachedBetweenMutations(t *testing.T) {
	ctx := context.Background()
	ds := NewDatastore(ctx, &mockEndpointFactory{}).(*datastore)
	id1 := types.NamespacedName{Name: "ep1", Namespace: "default"}
	id2 := types.NamespacedName{Name: "ep2", Namespace: "default"}

	ds.EndpointUpsert(ctx, &fwkdl.EndpointMetadata{ID: id1})

	first := ds.podsSnapshotCurrent()
	second := ds.podsSnapshotCurrent()
	require.Len(t, first, 1)
	assert.Same(t, &first[0], &second[0], "snapshot should be reused when the pods map has not changed")

	ds.EndpointUpsert(ctx, &fwkdl.EndpointMetadata{ID: id2})

	third := ds.podsSnapshotCurrent()
	require.Len(t, third, 2, "snapshot should be rebuilt after a mutation")
}

func TestEndpointDelete_Missing(t *testing.T) {
	ctx := context.Background()
	ds := NewDatastore(ctx, &mockEndpointFactory{})

	assert.NotPanics(t, func() {
		ds.EndpointDelete(types.NamespacedName{Name: "nonexistent", Namespace: "default"})
	})
}

// schedulerAttemptEndpoints returns the endpoint_name label of every exported
// llm_d_epp_scheduler_attempts_total series.
func schedulerAttemptEndpoints(t *testing.T) []string {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	var names []string
	for _, mf := range families {
		if mf.GetName() != "llm_d_epp_scheduler_attempts_total" {
			continue
		}
		for _, m := range mf.GetMetric() {
			for _, lp := range m.GetLabel() {
				if lp.GetName() == "endpoint_name" {
					names = append(names, lp.GetValue())
				}
			}
		}
	}
	return names
}

// schedulerAttemptSeries returns every exported llm_d_epp_scheduler_attempts_total series as
// "model/endpoint_name/port"; failures and endpoint-less successes read "model//".
func schedulerAttemptSeries(t *testing.T) []string {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	var series []string
	for _, mf := range families {
		if mf.GetName() != "llm_d_epp_scheduler_attempts_total" {
			continue
		}
		for _, m := range mf.GetMetric() {
			labels := map[string]string{}
			for _, lp := range m.GetLabel() {
				labels[lp.GetName()] = lp.GetValue()
			}
			series = append(series, labels["target_model_name"]+"/"+labels["endpoint_name"]+"/"+labels["port"])
		}
	}
	return series
}

// recordSchedulerAttempts records one successful scheduling attempt for every stored endpoint,
// once per model (modelA when none is given).
func recordSchedulerAttempts(ds Datastore, models ...string) {
	if len(models) == 0 {
		models = []string{"modelA"}
	}
	for _, model := range models {
		for _, ep := range ds.PodList(AllPodsPredicate) {
			metrics.RecordSchedulerAttempt(nil, model, &fwksched.SchedulingResult{
				PrimaryProfileName: "primary",
				ProfileResults: map[string]*fwksched.ProfileRunResult{
					"primary": {TargetEndpoints: []fwksched.Endpoint{fwksched.NewEndpoint(ep.GetMetadata(), nil, nil)}},
				},
			})
		}
	}
}

func TestClear_DeletesSchedulerAttemptSeries(t *testing.T) {
	metrics.Register()
	metrics.Reset()
	ctx := context.Background()
	ds := NewDatastore(ctx, &mockEndpointFactory{})
	for _, pod := range []string{"decode-a", "decode-b"} {
		ds.EndpointUpsert(ctx, &fwkdl.EndpointMetadata{
			ID:   types.NamespacedName{Name: pod + "-rank-0", Namespace: "default"},
			Name: pod,
			Port: "8000",
		})
	}
	recordSchedulerAttempts(ds, "modelA", "modelB")
	metrics.RecordSchedulerAttempt(errors.New("no endpoints"), "modelA", nil)
	require.Len(t, schedulerAttemptSeries(t), 5)

	ds.Clear()

	// The failure series has no endpoint labels and stays.
	assert.ElementsMatch(t, []string{"modelA//"}, schedulerAttemptSeries(t))
}

// readyVLLMPod returns a ready pod labelled app=vllm and pod=<name>.
func readyVLLMPod(name, ip string) *corev1.Pod {
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: "default", Labels: map[string]string{"app": "vllm", "pod": name}},
		Status: corev1.PodStatus{
			Phase:      corev1.PodRunning,
			Conditions: []corev1.PodCondition{{Type: corev1.PodReady, Status: corev1.ConditionTrue}},
			PodIP:      ip,
		},
	}
}

func vllmPool(selector map[string]string, ports ...int32) *datalayer.EndpointPool {
	pool := fwkgaie.MakeInferencePool("test-pool").Namespace("default").Selector(selector).ObjRef()
	for _, port := range ports {
		pool.Spec.TargetPorts = append(pool.Spec.TargetPorts, v1.Port{Number: v1.PortNumber(port)})
	}
	return poolutil.InferencePoolToEndpointPool(pool)
}

func TestPoolSet_ResyncDeletesSchedulerAttemptSeries(t *testing.T) {
	metrics.Register()
	metrics.Reset()
	ctx := context.Background()
	fakeClient := fake.NewClientBuilder().WithObjects(readyVLLMPod("pod1", "10.0.0.1"), readyVLLMPod("pod2", "10.0.0.2")).Build()
	ds := NewDatastore(ctx, &mockEndpointFactory{})
	all := map[string]string{"app": "vllm"}
	require.NoError(t, ds.PoolSet(ctx, fakeClient, vllmPool(all, 8000, 8001)))
	recordSchedulerAttempts(ds, "modelA", "modelB")
	require.Len(t, schedulerAttemptSeries(t), 8)

	// Dropping port 8001 removes the second endpoint of each pod.
	require.NoError(t, ds.PoolSet(ctx, fakeClient, vllmPool(all, 8000)))
	assert.ElementsMatch(t, []string{"modelA/pod1/8000", "modelB/pod1/8000", "modelA/pod2/8000", "modelB/pod2/8000"},
		schedulerAttemptSeries(t))

	// A selector that no longer matches pod2 removes it.
	require.NoError(t, ds.PoolSet(ctx, fakeClient, vllmPool(map[string]string{"app": "vllm", "pod": "pod1"}, 8000)))
	assert.ElementsMatch(t, []string{"modelA/pod1/8000", "modelB/pod1/8000"}, schedulerAttemptSeries(t))
}

func TestPodUpdateOrAddIfNotExist_InactivePortDeletesSchedulerAttemptSeries(t *testing.T) {
	metrics.Register()
	metrics.Reset()
	ctx := context.Background()
	ds := NewDatastore(ctx, &mockEndpointFactory{})
	require.NoError(t, ds.PoolSet(ctx, fake.NewFakeClient(), vllmPool(map[string]string{"app": "vllm"}, 8000, 8001)))
	pod := readyVLLMPod("pod1", "10.0.0.1")
	require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, pod))
	recordSchedulerAttempts(ds)
	require.ElementsMatch(t, []string{"modelA/pod1/8000", "modelA/pod1/8001"}, schedulerAttemptSeries(t))

	pod.Annotations = map[string]string{activePortsAnnotation: "8000"}
	require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, pod))

	assert.ElementsMatch(t, []string{"modelA/pod1/8000"}, schedulerAttemptSeries(t))
}

func TestEndpointUpsert_PortChangeDeletesSchedulerAttemptSeries(t *testing.T) {
	metrics.Register()
	metrics.Reset()
	ctx := context.Background()
	ds := NewDatastore(ctx, &mockEndpointFactory{})
	id := types.NamespacedName{Name: "decode-a-rank-0", Namespace: "default"}
	ds.EndpointUpsert(ctx, &fwkdl.EndpointMetadata{ID: id, Name: "decode-a", Port: "8000"})
	recordSchedulerAttempts(ds)

	ds.EndpointUpsert(ctx, &fwkdl.EndpointMetadata{ID: id, Name: "decode-a", Port: "9000"})
	recordSchedulerAttempts(ds)

	assert.ElementsMatch(t, []string{"modelA/decode-a/9000"}, schedulerAttemptSeries(t))
}

func TestPodDelete_DeletesSchedulerAttemptSeries(t *testing.T) {
	metrics.Register()
	metrics.Reset()
	ctx := context.Background()
	ds := NewDatastore(ctx, &mockEndpointFactory{})
	for _, pod := range []string{"decode-a", "decode-b"} {
		ds.EndpointUpsert(ctx, &fwkdl.EndpointMetadata{
			ID:   types.NamespacedName{Name: pod + "-rank-0", Namespace: "default"},
			Name: pod,
			Port: "8000",
		})
	}
	recordSchedulerAttempts(ds)
	require.ElementsMatch(t, []string{"decode-a", "decode-b"}, schedulerAttemptEndpoints(t))

	ds.PodDelete("decode-a")

	assert.ElementsMatch(t, []string{"decode-b"}, schedulerAttemptEndpoints(t))
}

func TestEndpointDelete_SchedulerAttemptSeries(t *testing.T) {
	metrics.Register()
	rankA0 := types.NamespacedName{Name: "decode-a-rank-0", Namespace: "default"}
	rankA1 := types.NamespacedName{Name: "decode-a-rank-1", Namespace: "default"}
	rankB0 := types.NamespacedName{Name: "decode-b-rank-0", Namespace: "default"}

	tests := []struct {
		name      string
		endpoints []fwkdl.EndpointMetadata
		deleted   types.NamespacedName
		want      []string
	}{
		{
			name: "last_endpoint_of_pod_port",
			endpoints: []fwkdl.EndpointMetadata{
				{ID: rankA0, Name: "decode-a", Port: "8000"},
				{ID: rankB0, Name: "decode-b", Port: "8000"},
			},
			deleted: rankA0,
			want:    []string{"decode-b"},
		},
		{
			name: "rank_on_same_pod_port_remains",
			endpoints: []fwkdl.EndpointMetadata{
				{ID: rankA0, Name: "decode-a", Port: "8000", RankIndex: 0},
				{ID: rankA1, Name: "decode-a", Port: "8000", RankIndex: 1},
				{ID: rankB0, Name: "decode-b", Port: "8000"},
			},
			deleted: rankA1,
			want:    []string{"decode-a", "decode-b"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			metrics.Reset()
			ctx := context.Background()
			ds := NewDatastore(ctx, &mockEndpointFactory{})
			for i := range tt.endpoints {
				ds.EndpointUpsert(ctx, &tt.endpoints[i])
			}
			recordSchedulerAttempts(ds)

			ds.EndpointDelete(tt.deleted)

			assert.ElementsMatch(t, tt.want, schedulerAttemptEndpoints(t))
		})
	}
}

// TestPodUpdateOrAddIfNotExist_RegistrationDropReturnsError verifies that a dropped endpoint
// registration (NewEndpoint returns nil with no surviving pods-map entry) is reported to the
// caller instead of leaving the pod silently untracked, and that a retry succeeds once the
// collector can start again (#2060).
func TestPodUpdateOrAddIfNotExist_RegistrationDropReturnsError(t *testing.T) {
	ctx := context.Background()
	factory := &mockEndpointFactory{returnNil: true}
	ds := NewDatastore(ctx, factory)
	require.NoError(t, ds.PoolSet(ctx, fake.NewFakeClient(), poolutil.InferencePoolToEndpointPool(inferencePool)))

	err := ds.PodUpdateOrAddIfNotExist(ctx, pod1)
	require.ErrorIs(t, err, errRegistrationDropped)
	assert.Empty(t, ds.PodList(AllPodsPredicate))

	// The retry (the reconciler's requeue) succeeds once the collector can start.
	factory.returnNil = false
	require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, pod1))
	assert.Len(t, ds.PodList(AllPodsPredicate), 1)
}

// TestPoolSet_ResyncRetriedAfterDropError verifies that a PoolSet retried with an identical pool
// after a failed resync runs the resync again rather than skipping it because the pool compares
// equal to the one already stored (#2060).
func TestPoolSet_ResyncRetriedAfterDropError(t *testing.T) {
	ctx := context.Background()
	readyPod := fwkk8s.FromBase(pod1).ReadyCondition().ObjRef()
	fakeClient := fake.NewClientBuilder().WithObjects(readyPod).Build()

	fail := true
	factory := &datalayer.FakeEndpointFactory{
		NewEndpointFn: func(_ context.Context, meta *fwkdl.EndpointMetadata) fwkdl.Endpoint {
			if fail {
				return nil
			}
			return fwkdl.NewEndpoint(meta, fwkdl.NewMetrics())
		},
	}
	ds := NewDatastore(ctx, factory)

	err := ds.PoolSet(ctx, fakeClient, poolutil.InferencePoolToEndpointPool(inferencePool))
	require.ErrorIs(t, err, errRegistrationDropped)
	assert.Empty(t, ds.PodList(AllPodsPredicate))

	fail = false
	require.NoError(t, ds.PoolSet(ctx, fakeClient, poolutil.InferencePoolToEndpointPool(inferencePool)))
	assert.Len(t, ds.PodList(AllPodsPredicate), 1)
}

// TestUpsertEndpoint_ConcurrentStoreDuringNilAppliesMetadata verifies the duplicate-start race
// is not reported as an error and does not lose this call's metadata: when a concurrent upsert
// has stored an entry by the time NewEndpoint returns nil, the upsert applies its metadata to
// that entry through the update path.
func TestUpsertEndpoint_ConcurrentStoreDuringNilAppliesMetadata(t *testing.T) {
	ctx := context.Background()
	id := types.NamespacedName{Name: "ep1", Namespace: "default"}

	var ds *datastore
	factory := &datalayer.FakeEndpointFactory{
		NewEndpointFn: func(_ context.Context, _ *fwkdl.EndpointMetadata) fwkdl.Endpoint {
			staleMeta := &fwkdl.EndpointMetadata{ID: id, Address: "10.0.0.1"}
			ds.pods.Store(id, fwkdl.NewEndpoint(staleMeta, fwkdl.NewMetrics()))
			ds.podsVersion.Add(1)
			return nil
		},
	}
	ds = NewDatastore(ctx, factory).(*datastore)

	created, err := ds.upsertEndpoint(ctx, &fwkdl.EndpointMetadata{ID: id, Address: "10.0.0.2"}, &staleSeries{})

	require.NoError(t, err)
	assert.False(t, created)
	eps := ds.PodList(AllPodsPredicate)
	require.Len(t, eps, 1)
	assert.Equal(t, "10.0.0.2", eps[0].GetMetadata().Address)
}

// TestDatastore_ConcurrentAddRemoveCompleteness hammers concurrent delete/upsert of the same pod
// and asserts the completeness invariant: an upsert either stores the pod or returns an error
// the caller can retry on (#2060). The fake mirrors Runtime's collector registry: NewEndpoint
// fails while a collector is registered for the endpoint, and ReleaseEndpoint deregisters only
// after a delay, so an upsert can observe a pods-map miss while the collector is still
// registered.
func TestDatastore_ConcurrentAddRemoveCompleteness(t *testing.T) {
	ctx := context.Background()

	var mu sync.Mutex
	registered := map[types.NamespacedName]bool{}
	factory := &datalayer.FakeEndpointFactory{
		NewEndpointFn: func(_ context.Context, meta *fwkdl.EndpointMetadata) fwkdl.Endpoint {
			mu.Lock()
			defer mu.Unlock()
			if registered[meta.ID] {
				return nil
			}
			registered[meta.ID] = true
			return fwkdl.NewEndpoint(meta, fwkdl.NewMetrics())
		},
		ReleaseEndpointFn: func(ep fwkdl.Endpoint) {
			time.Sleep(50 * time.Microsecond)
			mu.Lock()
			defer mu.Unlock()
			delete(registered, ep.GetMetadata().ID)
		},
	}
	ds := NewDatastore(ctx, factory)
	require.NoError(t, ds.PoolSet(ctx, fake.NewFakeClient(), poolutil.InferencePoolToEndpointPool(inferencePool)))

	for i := 0; i < 200; i++ {
		var wg sync.WaitGroup
		wg.Add(2)
		go func() {
			defer wg.Done()
			ds.PodDelete(pod1.Name)
		}()
		go func() {
			defer wg.Done()
			// The racing upsert may observe the dropped-registration error; the retry below is
			// what must converge.
			_ = ds.PodUpdateOrAddIfNotExist(ctx, pod1)
		}()
		wg.Wait()

		// The reconciler's requeue loop: retry until the registration lands.
		require.Eventually(t, func() bool {
			return ds.PodUpdateOrAddIfNotExist(ctx, pod1) == nil
		}, 5*time.Second, time.Millisecond, "iteration %d: upsert never converged", i)
		require.Len(t, ds.PodList(AllPodsPredicate), 1, "iteration %d: pod missing after successful upsert", i)
	}
}

// TestClear_ReleasesOrKeepsEndpointStoredDuringClear verifies that an endpoint stored while
// Clear is releasing the others is either released or kept by Clear, so its pod is tracked
// again when the pool returns. The upsert read the pool before Clear and stores without ds.mu.
// The factory wraps a Runtime, whose collector registry refuses an endpoint until its earlier
// registration is released.
func TestClear_ReleasesOrKeepsEndpointStoredDuringClear(t *testing.T) {
	const existingPods = 31
	// Every run starts from a new map with a random hash seed. The late endpoint is stored in a
	// part of the map that Clear has already passed in about 31 of 32 runs.
	const runs = 8
	pool := poolutil.InferencePoolToEndpointPool(inferencePool)

	for run := range runs {
		pods := make([]corev1.Pod, existingPods)
		for i := range pods {
			pods[i] = *fwkk8s.MakePod("pod-" + strconv.Itoa(i)).Namespace("default").IP("10.0.0." + strconv.Itoa(i+1)).ReadyCondition().ObjRef()
		}
		late := fwkk8s.MakePod("late").Namespace("default").IP("10.0.1.1").ReadyCondition().ObjRef()

		rt := datalayer.NewTestRuntime(t, time.Second)
		var mu sync.Mutex
		created, released := 0, 0
		var lateOnce sync.Once
		lateReadPool := make(chan struct{})
		storeLate := make(chan struct{})
		lateStored := make(chan struct{})
		factory := &datalayer.FakeEndpointFactory{
			NewEndpointFn: func(ctx context.Context, meta *fwkdl.EndpointMetadata) fwkdl.Endpoint {
				if meta.Name == late.Name {
					lateOnce.Do(func() {
						close(lateReadPool)
						<-storeLate
					})
				}
				ep := rt.NewEndpoint(ctx, meta)
				if ep != nil {
					mu.Lock()
					created++
					mu.Unlock()
				}
				return ep
			},
			ReleaseEndpointFn: func(ep fwkdl.Endpoint) {
				rt.ReleaseEndpoint(ep)
				mu.Lock()
				released++
				lastExisting := released == existingPods
				mu.Unlock()
				if lastExisting {
					close(storeLate)
					<-lateStored
				}
			},
		}
		ds := NewDatastore(t.Context(), factory)
		require.NoError(t, ds.PoolSet(t.Context(), fake.NewClientBuilder().WithLists(&corev1.PodList{Items: pods}).Build(), pool))

		var lateErr error
		go func() {
			defer close(lateStored)
			lateErr = ds.PodUpdateOrAddIfNotExist(t.Context(), late)
		}()
		<-lateReadPool
		ds.Clear()
		<-lateStored
		require.NoError(t, lateErr)
		mu.Lock()
		untracked := created - released - len(ds.PodList(AllPodsPredicate))
		mu.Unlock()
		assert.Zero(t, untracked, "run %d: endpoints neither released nor kept by Clear", run)

		// The pool is created again with the same pods.
		withLate := fake.NewClientBuilder().WithLists(&corev1.PodList{Items: pods}).WithObjects(late).Build()
		require.NoError(t, ds.PoolSet(t.Context(), withLate, pool), "run %d", run)
		assert.Len(t, ds.PodList(AllPodsPredicate), existingPods+1, "run %d", run)
	}
}

func TestDiscoveryNotifier_WorksAlongsideDirectUpsert(t *testing.T) {
	ctx := context.Background()
	ds := NewDatastore(ctx, &mockEndpointFactory{})

	// Populate one endpoint directly (simulates the K8s reconciler path).
	directID := types.NamespacedName{Name: "direct-ep", Namespace: "default"}
	ds.EndpointUpsert(ctx, &fwkdl.EndpointMetadata{ID: directID, Address: "10.0.0.1"})

	// Add a second endpoint via DiscoveryNotifier (the file-discovery path).
	notifier := fwkdl.NewDiscoveryNotifier(ds)
	notifID := types.NamespacedName{Name: "notif-ep", Namespace: "default"}
	notifier.Upsert(&fwkdl.EndpointMetadata{ID: notifID, Address: "10.0.0.2"})

	// Both endpoints must coexist.
	assert.Len(t, ds.PodList(AllPodsPredicate), 2)

	// Deleting via the notifier must only remove the notifier-added endpoint.
	notifier.Delete(notifID)
	eps := ds.PodList(AllPodsPredicate)
	assert.Len(t, eps, 1)
	assert.Equal(t, "10.0.0.1", eps[0].GetMetadata().Address)
}
