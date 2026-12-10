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

// Package k8s provides EndpointDiscovery plugins that build the endpoint set
// from Kubernetes Pods. The datalayer notification runtime owns the
// Kubernetes watches; the plugins register a notification source per kind and
// apply its events to the datastore.
package k8s

import (
	"context"
	"sync"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"sigs.k8s.io/controller-runtime/pkg/client"
	v1 "sigs.k8s.io/gateway-api-inference-extension/api/v1"

	"github.com/llm-d/llm-d-router/pkg/common"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
)

const (
	// InferencePoolPluginType discovers the Pods selected by an InferencePool.
	InferencePoolPluginType = "inference-pool-discovery"
	// StaticSelectorPluginType discovers the Pods matching a fixed label
	// selector.
	StaticSelectorPluginType = "static-selector-discovery"
)

var (
	podGVK           = corev1.SchemeGroupVersion.WithKind("Pod")
	inferencePoolGVK = schema.GroupVersionKind{Group: v1.GroupVersion.Group, Version: v1.GroupVersion.Version, Kind: "InferencePool"}
)

// Store is the datastore state the plugins maintain. The datastore maps each
// Pod to one endpoint per target port and data-parallel rank of the pool, so
// the plugins write Pods and the pool rather than endpoints.
type Store interface {
	// PoolSet stores the pool and, when its selector or target ports change,
	// resyncs the Pods listed through reader.
	PoolSet(ctx context.Context, reader client.Reader, pool *datalayer.EndpointPool) error
	PoolHasSynced() bool
	PoolLabelsMatch(podLabels map[string]string) bool
	PodUpdateOrAddIfNotExist(ctx context.Context, pod *corev1.Pod) error
	PodDelete(podName string)
	// Clear removes the pool and its endpoints.
	Clear()
}

// discovery holds the state shared by both plugins.
type discovery struct {
	typedName fwkplugin.TypedName
	gknn      common.GKNN

	// store and reader are set by Bind before the controller manager starts,
	// and read by the extractors, which run only after it starts.
	store  Store
	reader client.Reader

	ready     chan struct{}
	readyOnce sync.Once
}

func newDiscovery(pluginType, name string, gknn common.GKNN) discovery {
	if name == "" {
		name = pluginType
	}
	return discovery{
		typedName: fwkplugin.TypedName{Type: pluginType, Name: name},
		gknn:      gknn,
		ready:     make(chan struct{}),
	}
}

func (d *discovery) TypedName() fwkplugin.TypedName { return d.typedName }

// PoolGKNN identifies the pool the EPP serves.
func (d *discovery) PoolGKNN() common.GKNN { return d.gknn }

// Bind sets the datastore the plugin maintains and the reader it lists Pods
// with, which should be the controller manager's cache: the plugin lists Pods
// from it as unstructured objects, which reuses the Pod notification source's
// informer. A manager client would read unstructured objects from the API
// server instead. It must be called before the controller manager starts.
func (d *discovery) Bind(store Store, reader client.Reader) {
	d.store = store
	d.reader = podListFromUnstructured{Reader: reader}
}

func (d *discovery) Ready() <-chan struct{} { return d.ready }

func (d *discovery) markReady() { d.readyOnce.Do(func() { close(d.ready) }) }

// registerPodSource registers the Pod notification source and the extractor
// that applies its events to the datastore. readyOnInitialSync closes Ready
// once the source has dispatched its initial list.
func (d *discovery) registerPodSource(r fwkdl.Registrar, readyOnInitialSync bool) error {
	return r.Register(fwkdl.PendingRegistration{
		Owner:      d.typedName,
		SourceType: notifications.NotificationSourceType,
		Extractor:  &podExtractor{discovery: d, readyOnInitialSync: readyOnInitialSync},
		DefaultSource: notifications.NewK8sNotificationSource(
			notifications.NotificationSourceType, d.typedName.Name+"/pod", podGVK),
	})
}

// InferencePoolDiscovery discovers the ready Pods selected by an
// InferencePool and keeps the pool in the datastore.
type InferencePoolDiscovery struct {
	discovery
}

var _ fwkdl.EndpointDiscovery = (*InferencePoolDiscovery)(nil)
var _ fwkdl.Registrant = (*InferencePoolDiscovery)(nil)

// NewInferencePoolDiscovery returns a plugin for the InferencePool identified
// by gknn.
func NewInferencePoolDiscovery(name string, gknn common.GKNN) *InferencePoolDiscovery {
	return &InferencePoolDiscovery{discovery: newDiscovery(InferencePoolPluginType, name, gknn)}
}

// RegisterDependencies registers the InferencePool and Pod notification
// sources.
func (p *InferencePoolDiscovery) RegisterDependencies(r fwkdl.Registrar) error {
	if err := r.Register(fwkdl.PendingRegistration{
		Owner:      p.typedName,
		SourceType: notifications.NotificationSourceType,
		Extractor:  &poolExtractor{plugin: p},
		DefaultSource: notifications.NewK8sNotificationSource(
			notifications.NotificationSourceType, p.typedName.Name+"/inferencepool", inferencePoolGVK),
	}); err != nil {
		return err
	}
	return p.registerPodSource(r, false)
}

// Start blocks until ctx is done. The extractors write to the Store set by
// Bind, so notifier is unused. Ready closes once the InferencePool has been
// stored.
func (p *InferencePoolDiscovery) Start(ctx context.Context, _ fwkdl.DiscoveryNotifier) error {
	<-ctx.Done()
	return nil
}

// StaticSelectorDiscovery discovers the ready Pods matching the selector of
// a pool that is stored in the datastore at startup.
type StaticSelectorDiscovery struct {
	discovery
}

var _ fwkdl.EndpointDiscovery = (*StaticSelectorDiscovery)(nil)
var _ fwkdl.Registrant = (*StaticSelectorDiscovery)(nil)

// NewStaticSelectorDiscovery returns a plugin for the EPP identified by gknn.
func NewStaticSelectorDiscovery(name string, gknn common.GKNN) *StaticSelectorDiscovery {
	return &StaticSelectorDiscovery{discovery: newDiscovery(StaticSelectorPluginType, name, gknn)}
}

// RegisterDependencies registers the Pod notification source.
func (p *StaticSelectorDiscovery) RegisterDependencies(r fwkdl.Registrar) error {
	return p.registerPodSource(r, true)
}

// Start blocks until ctx is done. The extractor writes to the Store set by
// Bind, so notifier is unused. Ready closes once the Pod source has
// dispatched its initial list.
func (p *StaticSelectorDiscovery) Start(ctx context.Context, _ fwkdl.DiscoveryNotifier) error {
	<-ctx.Done()
	return nil
}
