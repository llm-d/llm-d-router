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
	"fmt"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"sigs.k8s.io/controller-runtime/pkg/log"
	v1 "sigs.k8s.io/gateway-api-inference-extension/api/v1"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	podutil "github.com/llm-d/llm-d-router/pkg/epp/util/pod"
	poolutil "github.com/llm-d/llm-d-router/pkg/epp/util/pool"
)

// podExtractor applies Pod events to the datastore: a ready Pod that matches
// the pool selector is stored, and any other Pod is removed.
type podExtractor struct {
	discovery *discovery
	// readyOnInitialSync closes the plugin's Ready once the Pod source has
	// dispatched its initial list. InferencePoolDiscovery leaves it false and
	// closes Ready once the InferencePool is stored.
	readyOnInitialSync bool
}

var _ fwkdl.InitialSyncNotificationExtractor = (*podExtractor)(nil)

func (e *podExtractor) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: e.discovery.typedName.Type + "-pod-extractor", Name: e.discovery.typedName.Name + "/pod"}
}

func (e *podExtractor) GVK() schema.GroupVersionKind { return podGVK }

// InitialSyncDone closes Ready when the plugin is ready once its Pods are
// synced.
func (e *podExtractor) InitialSyncDone() {
	if e.readyOnInitialSync {
		e.discovery.markReady()
	}
}

// Extract returns an error when a Pod endpoint registration was dropped, so
// the notification controller retries the event.
func (e *podExtractor) Extract(ctx context.Context, event fwkdl.NotificationEvent) error {
	if event.Object == nil {
		return nil
	}
	if event.Object.GetNamespace() != e.discovery.gknn.Namespace {
		return nil
	}
	store := e.discovery.store
	logger := log.FromContext(ctx)
	if !store.PoolHasSynced() {
		// Storing the pool resyncs every Pod, so the event needs no retry.
		logger.V(logutil.TRACE).Info("Skipping Pod event because the pool is not available yet")
		return nil
	}

	name := event.Object.GetName()
	if event.Type == fwkdl.EventDelete {
		store.PodDelete(name)
		return nil
	}

	// The source delivers every Pod in the namespace. Check the labels on the
	// unstructured object first, so Pods outside the pool skip the conversion;
	// PodDelete still removes a Pod whose labels stopped matching.
	if !store.PoolLabelsMatch(event.Object.GetLabels()) {
		logger.V(logutil.DEBUG).Info("Pod removed or not added", "pod", name)
		store.PodDelete(name)
		return nil
	}
	pod := &corev1.Pod{}
	if err := runtime.DefaultUnstructuredConverter.FromUnstructured(event.Object.Object, pod); err != nil {
		return fmt.Errorf("convert Pod notification %s/%s: %w", event.Object.GetNamespace(), name, err)
	}
	if !podutil.IsPodReady(pod) {
		logger.V(logutil.DEBUG).Info("Pod removed or not added", "pod", name)
		store.PodDelete(name)
		return nil
	}
	if err := store.PodUpdateOrAddIfNotExist(ctx, pod); err != nil {
		return fmt.Errorf("failed to update datastore for pod %s/%s: %w", pod.Namespace, name, err)
	}
	return nil
}

// poolExtractor applies events of the plugin's InferencePool to the
// datastore: the pool is stored, and cleared when it is deleted.
type poolExtractor struct {
	plugin *InferencePoolDiscovery
}

var _ fwkdl.NotificationExtractor = (*poolExtractor)(nil)

func (e *poolExtractor) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: InferencePoolPluginType + "-pool-extractor", Name: e.plugin.typedName.Name + "/inferencepool"}
}

func (e *poolExtractor) GVK() schema.GroupVersionKind { return inferencePoolGVK }

func (e *poolExtractor) Extract(ctx context.Context, event fwkdl.NotificationEvent) error {
	if event.Object == nil {
		return nil
	}
	gknn := e.plugin.gknn
	if event.Object.GetName() != gknn.Name || event.Object.GetNamespace() != gknn.Namespace {
		return nil
	}
	store := e.plugin.store
	logger := log.FromContext(ctx).V(logutil.DEFAULT)

	if event.Type == fwkdl.EventDelete {
		logger.Info("InferencePool not found. Clearing the datastore")
		store.Clear()
		return nil
	}
	pool := &v1.InferencePool{}
	if err := runtime.DefaultUnstructuredConverter.FromUnstructured(event.Object.Object, pool); err != nil {
		return fmt.Errorf("convert InferencePool notification %s: %w", gknn.NamespacedName, err)
	}
	if !pool.GetDeletionTimestamp().IsZero() {
		logger.Info("InferencePool is marked for deletion. Clearing the datastore")
		store.Clear()
		return nil
	}

	logger.Info("Reconciling InferencePool")
	if err := store.PoolSet(ctx, e.plugin.reader, poolutil.InferencePoolToEndpointPool(pool)); err != nil {
		return fmt.Errorf("failed to update datastore - %w", err)
	}
	e.plugin.markReady()
	return nil
}
