/*
Copyright 2026 The Kubernetes Authors.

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

package datalayer

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/go-logr/logr"
	promtestutil "github.com/prometheus/client_golang/prometheus/testutil"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/util/workqueue"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/cache"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/config"
	"sigs.k8s.io/controller-runtime/pkg/manager"
	"sigs.k8s.io/controller-runtime/pkg/reconcile"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	extractormocks "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/mocks"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

type testSyncingSource struct {
	waitErr error
}

func (*testSyncingSource) Start(context.Context, workqueue.TypedRateLimitingInterface[reconcile.Request]) error {
	return nil
}

func (s *testSyncingSource) WaitForSync(context.Context) error {
	return s.waitErr
}

func TestNotificationInitialSync(t *testing.T) {
	initialSync := newNotificationInitialSync("pods")
	first := types.NamespacedName{Namespace: "default", Name: "first"}
	second := types.NamespacedName{Namespace: "default", Name: "second"}
	initialSync.tracker.Start(first)
	initialSync.tracker.Start(second)

	wrapped := &notificationInitialSyncSource{
		SyncingSource: &testSyncingSource{},
		initialSync:   initialSync,
	}
	if err := wrapped.WaitForSync(context.Background()); err != nil {
		t.Fatalf("WaitForSync: %v", err)
	}
	if initialSync.hasSynced() {
		t.Fatal("initial sync completed before queued keys were processed")
	}

	initialSync.tracker.Finished(first)
	if initialSync.hasSynced() {
		t.Fatal("initial sync completed before every queued key was processed")
	}

	initialSync.tracker.Finished(second)
	if !initialSync.hasSynced() {
		t.Fatal("initial sync did not complete after every queued key was processed")
	}
}

func TestNotificationInitialSyncWaitError(t *testing.T) {
	wantErr := errors.New("sync failed")
	initialSync := newNotificationInitialSync("pods")
	wrapped := &notificationInitialSyncSource{
		SyncingSource: &testSyncingSource{waitErr: wantErr},
		initialSync:   initialSync,
	}
	if err := wrapped.WaitForSync(context.Background()); !errors.Is(err, wantErr) {
		t.Fatalf("WaitForSync() error = %v, want %v", err, wantErr)
	}
	if initialSync.hasSynced() {
		t.Fatal("initial sync completed after the upstream source failed to sync")
	}
}

func TestRuntimeNotificationReadiness(t *testing.T) {
	runtime := NewRuntime(time.Second)
	if err := runtime.CheckReady(); err == nil {
		t.Fatal("CheckReady() before Start returned nil")
	}

	if err := runtime.Start(context.Background(), nil); err != nil {
		t.Fatalf("Start() without notification sources: %v", err)
	}
	if err := runtime.CheckReady(); err != nil {
		t.Fatalf("CheckReady() without notification sources: %v", err)
	}

	initialSync := newNotificationInitialSync("pods")
	runtime.notificationSyncs = []*notificationInitialSync{initialSync}
	if err := runtime.CheckReady(); err == nil || !strings.Contains(err.Error(), "pods") {
		t.Fatalf("CheckReady() error = %v, want pending source name", err)
	}

	initialSync.tracker.UpstreamHasSynced()
	if err := runtime.CheckReady(); err != nil {
		t.Fatalf("CheckReady() after an empty initial list: %v", err)
	}
}

func TestNotificationDispatchReturnsExtractorErrors(t *testing.T) {
	wantErr := errors.New("extract failed")
	gvk := schema.GroupVersionKind{Group: "", Version: "v1", Kind: "Pod"}
	failing := extractormocks.NewNotificationExtractor("failing").WithExtractError(wantErr)
	working := extractormocks.NewNotificationExtractor("working")
	reconciler := &notificationReconciler{
		src: sourcenotifications.NewK8sNotificationSource(
			sourcenotifications.NotificationSourceType,
			"pods",
			gvk,
		),
		extractors: []fwkdl.NotificationExtractor{failing, working},
		log:        logr.Discard(),
	}
	event := &fwkdl.NotificationEvent{Object: &unstructured.Unstructured{}}

	if err := reconciler.dispatch(context.Background(), logr.Discard(), event); !errors.Is(err, wantErr) {
		t.Fatalf("dispatch() error = %v, want %v", err, wantErr)
	}
	if got := len(working.GetEvents()); got != 1 {
		t.Fatalf("working extractor received %d events, want 1", got)
	}
}

// TestNotificationDispatchRecordsExtractErrorMetric verifies that a failing
// notification extractor increments datalayer_extract_errors_total with the
// source and extractor type labels, mirroring the http polling path's recording contract.
func TestNotificationDispatchRecordsExtractErrorMetric(t *testing.T) {
	metrics.Reset()
	wantErr := errors.New("extract failed")
	gvk := schema.GroupVersionKind{Group: "", Version: "v1", Kind: "Pod"}
	failing := extractormocks.NewNotificationExtractor("failing").WithExtractError(wantErr)
	src := sourcenotifications.NewK8sNotificationSource(sourcenotifications.NotificationSourceType, "pods", gvk)
	reconciler := &notificationReconciler{
		src:        src,
		extractors: []fwkdl.NotificationExtractor{failing},
		log:        logr.Discard(),
	}
	event := &fwkdl.NotificationEvent{Object: &unstructured.Unstructured{}}

	if err := reconciler.dispatch(context.Background(), logr.Discard(), event); !errors.Is(err, wantErr) {
		t.Fatalf("dispatch() error = %v, want %v", err, wantErr)
	}

	if got := promtestutil.ToFloat64(
		metrics.LlmdDataLayerExtractErrorsTotal.WithLabelValues(src.TypedName().Type, failing.TypedName().Type)); got != 1.0 {
		t.Fatalf("datalayer_extract_errors_total = %v, want 1", got)
	}
}

// TestNotificationDispatchRecoversPanickingExtractor verifies that a panicking
// notification extractor is recovered, recorded in datalayer_extract_errors_total,
// and does not stop the dispatch loop.
func TestNotificationDispatchRecoversPanickingExtractor(t *testing.T) {
	metrics.Reset()
	gvk := schema.GroupVersionKind{Group: "", Version: "v1", Kind: "Pod"}
	panicking := extractormocks.NewNotificationExtractor("panicking").WithExtractPanic("boom")
	working := extractormocks.NewNotificationExtractor("working")
	src := sourcenotifications.NewK8sNotificationSource(sourcenotifications.NotificationSourceType, "pods", gvk)
	reconciler := &notificationReconciler{
		src:        src,
		extractors: []fwkdl.NotificationExtractor{panicking, working},
		log:        logr.Discard(),
	}
	event := &fwkdl.NotificationEvent{Object: &unstructured.Unstructured{}}

	var panicked any
	var dispatchErr error
	func() {
		defer func() { panicked = recover() }()
		dispatchErr = reconciler.dispatch(context.Background(), logr.Discard(), event)
	}()
	if panicked != nil {
		t.Fatalf("dispatch panicked: %v", panicked)
	}
	if dispatchErr == nil {
		t.Fatalf("dispatch() = nil, want an error so the reconcile is retried after a panicking extractor")
	}

	if got := promtestutil.ToFloat64(
		metrics.LlmdDataLayerExtractErrorsTotal.WithLabelValues(src.TypedName().Type, panicking.TypedName().Type)); got != 1.0 {
		t.Fatalf("datalayer_extract_errors_total = %v, want 1", got)
	}
	if got := len(working.GetEvents()); got != 1 {
		t.Fatalf("working extractor received %d events, want 1", got)
	}
}

type stubNotificationCache struct {
	cache.Cache
	objects map[client.ObjectKey]*unstructured.Unstructured
	gets    int
}

func (c *stubNotificationCache) Get(_ context.Context, key client.ObjectKey, obj client.Object, _ ...client.GetOption) error {
	c.gets++
	stored, ok := c.objects[key]
	if !ok {
		return apierrors.NewNotFound(schema.GroupResource{Resource: "pods"}, key.Name)
	}
	u := obj.(*unstructured.Unstructured)
	stored.DeepCopyInto(u)
	return nil
}

type stubNotificationManager struct {
	ctrl.Manager
	t            *testing.T
	cache        cache.Cache
	clientCalled bool
	reconciler   reconcile.Reconciler
}

func (m *stubNotificationManager) GetLogger() logr.Logger {
	return logr.Discard()
}

func (m *stubNotificationManager) GetCache() cache.Cache {
	return m.cache
}

func (m *stubNotificationManager) GetClient() client.Client {
	m.clientCalled = true
	m.t.Errorf("bindNotificationSource must read from mgr.GetCache(), not mgr.GetClient()")
	return nil
}

func (m *stubNotificationManager) GetControllerOptions() config.Controller {
	skip := true
	return config.Controller{SkipNameValidation: &skip}
}

func (m *stubNotificationManager) Add(r manager.Runnable) error {
	if rec, ok := r.(reconcile.Reconciler); ok {
		m.reconciler = rec
	}
	return nil
}

// TestBindNotificationSourceReadsFromCache verifies that the notification
// reconciler reads unstructured objects from mgr.GetCache() instead of calling
// mgr.GetClient(), which bypasses the cache for unstructured objects by default.
func TestBindNotificationSourceReadsFromCache(t *testing.T) {
	gvk := schema.GroupVersionKind{Group: "", Version: "v1", Kind: "Pod"}
	presentKey := types.NamespacedName{Namespace: "default", Name: "pod-1"}
	deletedKey := types.NamespacedName{Namespace: "default", Name: "pod-deleted"}

	pod := &unstructured.Unstructured{}
	pod.SetGroupVersionKind(gvk)
	pod.SetNamespace(presentKey.Namespace)
	pod.SetName(presentKey.Name)

	stubCache := &stubNotificationCache{
		objects: map[client.ObjectKey]*unstructured.Unstructured{
			presentKey: pod,
		},
	}
	mgr := &stubNotificationManager{t: t, cache: stubCache}
	ext := extractormocks.NewNotificationExtractor("test-ext")
	src := sourcenotifications.NewK8sNotificationSource(sourcenotifications.NotificationSourceType, "cache-test", gvk)

	if err := BindNotificationSource(src, []fwkdl.NotificationExtractor{ext}, mgr); err != nil {
		t.Fatalf("BindNotificationSource() error = %v", err)
	}
	if mgr.clientCalled {
		t.Fatal("BindNotificationSource called mgr.GetClient()")
	}
	if mgr.reconciler == nil {
		t.Fatal("BindNotificationSource did not register a reconciler")
	}

	if _, err := mgr.reconciler.Reconcile(t.Context(), ctrl.Request{NamespacedName: presentKey}); err != nil {
		t.Fatalf("Reconcile(present) error = %v", err)
	}
	if _, err := mgr.reconciler.Reconcile(t.Context(), ctrl.Request{NamespacedName: deletedKey}); err != nil {
		t.Fatalf("Reconcile(deleted) error = %v", err)
	}
	if stubCache.gets != 2 {
		t.Fatalf("cache.Get called %d times, want 2", stubCache.gets)
	}
	events := ext.GetEvents()
	if len(events) != 2 {
		t.Fatalf("extractor received %d events, want 2", len(events))
	}
	if events[0].Type != fwkdl.EventAddOrUpdate || events[0].Object.GetName() != presentKey.Name {
		t.Errorf("event[0] = (%v, %q), want (%v, %q)", events[0].Type, events[0].Object.GetName(), fwkdl.EventAddOrUpdate, presentKey.Name)
	}
	if events[1].Type != fwkdl.EventDelete || events[1].Object.GetName() != deletedKey.Name {
		t.Errorf("event[1] = (%v, %q), want (%v, %q)", events[1].Type, events[1].Object.GetName(), fwkdl.EventDelete, deletedKey.Name)
	}
}
