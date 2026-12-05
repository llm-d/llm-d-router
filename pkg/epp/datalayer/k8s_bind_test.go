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
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	"k8s.io/client-go/rest"
	"k8s.io/client-go/util/workqueue"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/config"
	"sigs.k8s.io/controller-runtime/pkg/manager"
	metricsserver "sigs.k8s.io/controller-runtime/pkg/metrics/server"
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

type capturingManager struct {
	manager.Manager
	added []manager.Runnable
}

func (m *capturingManager) Add(r manager.Runnable) error {
	m.added = append(m.added, r)
	return nil
}

func TestBindNotificationSourceDoesNotRequireLeaderElection(t *testing.T) {
	scheme := runtime.NewScheme()
	if err := clientgoscheme.AddToScheme(scheme); err != nil {
		t.Fatalf("add clientgo scheme: %v", err)
	}
	baseMgr, err := manager.New(&rest.Config{Host: "http://127.0.0.1:1"}, manager.Options{
		Scheme:     scheme,
		Metrics:    metricsserver.Options{BindAddress: "0"},
		Controller: config.Controller{SkipNameValidation: ptr.To(true)},
	})
	if err != nil {
		t.Fatalf("manager.New: %v", err)
	}
	mgr := &capturingManager{Manager: baseMgr}

	gvk := schema.GroupVersionKind{Group: "", Version: "v1", Kind: "Pod"}
	src := sourcenotifications.NewK8sNotificationSource(sourcenotifications.NotificationSourceType, "peers", gvk)
	if err := BindNotificationSource(src, nil, mgr); err != nil {
		t.Fatalf("BindNotificationSource: %v", err)
	}
	if len(mgr.added) != 1 {
		t.Fatalf("expected 1 runnable registered, got %d", len(mgr.added))
	}
	ler, ok := mgr.added[0].(manager.LeaderElectionRunnable)
	if !ok {
		t.Fatalf("registered runnable does not implement LeaderElectionRunnable")
	}
	if ler.NeedLeaderElection() {
		t.Fatal("NeedLeaderElection() = true, want false so notification sources run on standby replicas")
	}
}
