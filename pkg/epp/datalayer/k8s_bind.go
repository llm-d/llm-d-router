/*
Copyright 2026 The Kubernetes Authors.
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

package datalayer

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"

	"github.com/go-logr/logr"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/tools/cache/synctrack"
	"k8s.io/client-go/util/workqueue"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/cache"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/controller"
	"sigs.k8s.io/controller-runtime/pkg/event"
	"sigs.k8s.io/controller-runtime/pkg/handler"
	"sigs.k8s.io/controller-runtime/pkg/predicate"
	"sigs.k8s.io/controller-runtime/pkg/reconcile"
	"sigs.k8s.io/controller-runtime/pkg/source"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// NotificationCacheByObject returns manager cache options that scope the
// watch of every configured NotificationSource that implements ScopableNotificationSource and
// has a WatchScope to its namespace and
// label selector. Sources that are not scoped are left out and watch their
// GVK cluster-wide, as before. Call it after Configure and pass the result to
// the manager that BindNotificationSources binds to.
func (r *Runtime) NotificationCacheByObject() map[client.Object]cache.ByObject {
	byObject := make(map[client.Object]cache.ByObject)
	_ = r.notification.ForEach(func(_ string, src fwkdl.NotificationSource) error {
		scopable, ok := src.(fwkdl.ScopableNotificationSource)
		if !ok {
			return nil
		}
		scope := scopable.WatchScope()
		if scope == nil {
			return nil
		}
		namespace, selector := scope.Namespace, scope.LabelSelector
		if namespace == "" && (selector == nil || selector.Empty()) {
			return nil
		}
		obj := &unstructured.Unstructured{}
		obj.SetGroupVersionKind(src.GVK())
		cfg := cache.Config{}
		if selector != nil && !selector.Empty() {
			cfg.LabelSelector = selector
		}
		if namespace == "" {
			byObject[obj] = cache.ByObject{Label: cfg.LabelSelector}
		} else {
			byObject[obj] = cache.ByObject{Namespaces: map[string]cache.Config{namespace: cfg}}
		}
		return nil
	})
	return byObject
}

// BindNotificationSource registers a watcher/reconciler for the source's GVK.
// The framework core owns the cache and reconciliation; the source only receives
// deep-copied events via Notify. The controller runs only on the elected leader.
func BindNotificationSource(src fwkdl.NotificationSource, extractors []fwkdl.NotificationExtractor, mgr ctrl.Manager) error {
	_, err := bindNotificationSource(src, extractors, mgr, true)
	return err
}

func bindNotificationSource(src fwkdl.NotificationSource, extractors []fwkdl.NotificationExtractor, mgr ctrl.Manager,
	needLeaderElection bool) (*notificationInitialSync, error) {
	gvk := src.GVK()
	log := mgr.GetLogger().WithName("notification-controller").WithValues("gvk", gvk.Kind)
	initialSync := newNotificationInitialSync(src.TypedName().String())
	for _, ext := range extractors {
		if observer, ok := ext.(fwkdl.InitialSyncNotificationExtractor); ok {
			initialSync.observers = append(initialSync.observers, observer)
		}
	}

	reconciler := &notificationReconciler{
		// Read from the manager cache, which serves the informer the Kind
		// source below starts. The manager client reads unstructured objects
		// live from the API server (client.CacheOptions.Unstructured is false),
		// which would cost one GET per event.
		reader:      mgr.GetCache(),
		src:         src,
		extractors:  extractors,
		initialSync: initialSync,
		gvk:         gvk,
		log:         log,
	}

	obj := &unstructured.Unstructured{}
	obj.SetGroupVersionKind(gvk)
	// Kind.WaitForSync completes after its handler has enqueued the initial
	// list. Track those keys through successful notification dispatch.
	enqueue := &handler.TypedEnqueueRequestForObject[*unstructured.Unstructured]{}
	eventHandler := handler.TypedFuncs[*unstructured.Unstructured, reconcile.Request]{
		CreateFunc: func(ctx context.Context, event event.TypedCreateEvent[*unstructured.Unstructured], queue workqueue.TypedRateLimitingInterface[reconcile.Request]) {
			if event.IsInInitialList && event.Object != nil {
				// Keep the initial-list key pending until Reconcile successfully
				// dispatches its notification and extractors.
				initialSync.tracker.Start(client.ObjectKeyFromObject(event.Object))
			}
			enqueue.Create(ctx, event, queue)
		},
		UpdateFunc:  enqueue.Update,
		DeleteFunc:  enqueue.Delete,
		GenericFunc: enqueue.Generic,
	}
	kindSource := source.Kind(
		mgr.GetCache(),
		obj,
		eventHandler,
		predicate.TypedResourceVersionChangedPredicate[*unstructured.Unstructured]{},
	)

	// use the source's name to make the controller name unique
	// This allows multiple notification sources for the same GVK
	// (needed in tests, Configure() sources still imposes
	// one source per GVK).
	controllerName := "notify_" + strings.ToLower(gvk.Kind) + "_" + src.TypedName().Name

	err := ctrl.NewControllerManagedBy(mgr).
		// Naming the controller allows you to see specific metrics/logs for this watch
		Named(controllerName).
		WithOptions(controller.Options{NeedLeaderElection: &needLeaderElection}).
		WatchesRawSource(&notificationInitialSyncSource{
			SyncingSource: kindSource,
			initialSync:   initialSync,
		}).
		Complete(reconciler)
	if err != nil {
		return nil, err
	}
	return initialSync, nil
}

// Reconciler for notifications. This is a generic reconciler that can be used for any GVK.
type notificationReconciler struct {
	reader      client.Reader
	src         fwkdl.NotificationSource
	extractors  []fwkdl.NotificationExtractor
	initialSync *notificationInitialSync
	gvk         schema.GroupVersionKind
	log         logr.Logger
}

type notificationInitialSync struct {
	tracker *synctrack.AsyncTracker[types.NamespacedName]

	// observers are told once that the initial list has been dispatched.
	observers  []fwkdl.InitialSyncNotificationExtractor
	notifyOnce sync.Once
}

func newNotificationInitialSync(sourceName string) *notificationInitialSync {
	return &notificationInitialSync{
		tracker: synctrack.NewAsyncTracker[types.NamespacedName](sourceName),
	}
}

// hasSynced reports whether the Kind source delivered its complete initial list
// and Reconcile successfully dispatched every key from an IsInInitialList event.
func (s *notificationInitialSync) hasSynced() bool {
	return s.tracker.HasSynced()
}

// notifyIfSynced calls InitialSyncDone on the observers the first time the
// initial sync is complete. WaitForSync calls it for an empty initial list and
// Reconcile after each successful dispatch.
func (s *notificationInitialSync) notifyIfSynced() {
	if len(s.observers) == 0 || !s.hasSynced() {
		return
	}
	s.notifyOnce.Do(func() {
		for _, observer := range s.observers {
			observer.InitialSyncDone()
		}
	})
}

type notificationInitialSyncSource struct {
	source.SyncingSource
	initialSync *notificationInitialSync
}

// WaitForSync is called by controller-runtime after starting the source and
// before starting reconciliation workers. The wrapped Kind source returns only
// after its cache has synced and its handler has received every initial-list
// event, so all initial keys have been registered with the tracker at this
// point. UpstreamHasSynced allows the tracker to become ready once reconciliation
// has successfully dispatched every registered key.
func (s *notificationInitialSyncSource) WaitForSync(ctx context.Context) error {
	if err := s.SyncingSource.WaitForSync(ctx); err != nil {
		return err
	}
	s.initialSync.tracker.UpstreamHasSynced()
	s.initialSync.notifyIfSynced()
	return nil
}

// Reconciler carries out the actual notification logic.
func (rn *notificationReconciler) Reconcile(ctx context.Context, req ctrl.Request) (ctrl.Result, error) {
	log := rn.log.WithValues("resource", req.NamespacedName, "gvk", rn.gvk.String())

	u := &unstructured.Unstructured{}
	u.SetGroupVersionKind(rn.gvk)

	event := &fwkdl.NotificationEvent{
		Type:   fwkdl.EventAddOrUpdate,
		Object: u,
	}

	err := rn.reader.Get(ctx, req.NamespacedName, u)
	if err != nil {
		if apierrors.IsNotFound(err) {
			u.SetName(req.Name)
			u.SetNamespace(req.Namespace)
			event.Type = fwkdl.EventDelete
		} else {
			log.Error(err, "failed to fetch resource from cache")
			return ctrl.Result{}, err
		}
	}

	err = rn.dispatch(ctx, log, event)
	if err == nil {
		// Failed dispatches are retried and remain pending for readiness.
		rn.initialSync.tracker.Finished(req.NamespacedName)
		rn.initialSync.notifyIfSynced()
	}
	return ctrl.Result{}, err
}

func (rn *notificationReconciler) dispatch(ctx context.Context, log logr.Logger, event *fwkdl.NotificationEvent) error {
	log.V(logging.TRACE).Info("processing notification", "eventType", event.Type)

	processed, err := rn.src.Notify(ctx, *event)
	if err != nil {
		log.Error(err, "notifier failed to process event")
		return err
	}
	if processed == nil {
		return nil
	}

	var extractErrors []error
	for _, ext := range rn.extractors {
		if err := runRecoveredExtractor(log, rn.src.TypedName().Type, ext.TypedName().Type, func() error {
			return ext.Extract(ctx, *processed)
		}); err != nil {
			metrics.RecordDataLayerExtractError(rn.src.TypedName().Type, ext.TypedName().Type)
			log.Error(err, "extractor failed", "extractor", ext.TypedName())
			extractErrors = append(extractErrors, fmt.Errorf("extractor %s failed: %w", ext.TypedName(), err))
		}
	}

	return errors.Join(extractErrors...)
}
