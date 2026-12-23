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

package plugin

import (
	"context"
	"fmt"
	"time"

	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

// Handle provides plugins a set of standard data and tools to work with
type Handle interface {
	// Context returns a context the plugins can use, if they need one
	Context() context.Context

	HandlePlugins

	// PodList lists pods. Returns nil if no pod source was configured on the handle.
	PodList() []types.NamespacedName

	// Metrics returns a recorder plugins can use to register metrics. It may return
	// nil when no recorder is configured.
	Metrics() MetricsRecorder

	// CrossReplicaSyncer returns the configured cross-replica syncer plugin. It
	// returns nil when cross-replica synchronization is not configured.
	CrossReplicaSyncer() Plugin

	// SetCrossReplicaSyncer makes the configured cross-replica syncer available
	// to plugins through the handle.
	SetCrossReplicaSyncer(Plugin)

	// RefreshMetricsInterval returns the base polling tick configured by
	// --refresh-metrics-interval, after the minimum-interval clamp. Data sources
	// that set their own interval may poll less often than this. Zero when unset.
	RefreshMetricsInterval() time.Duration

	// SchedulingProfileNames returns the names of the configured scheduling
	// profiles, so plugin factories can validate parameters that name a
	// profile. It is empty when the profiles are not known.
	SchedulingProfileNames() sets.Set[string]

	// DefaultProducerName returns the name of the producer that consumers of key
	// read when their configuration names none. It is empty when they read key's
	// own default producer.
	DefaultProducerName(key DataKey) string
}

// HandlePlugins defines a set of APIs to work with instantiated plugins
type HandlePlugins interface {
	// Plugin returns the named plugin instance
	Plugin(name string) Plugin

	// AddPlugin adds a plugin to the set of known plugin instances
	AddPlugin(name string, plugin Plugin)

	// GetAllPlugins returns all of the known plugins
	GetAllPlugins() []Plugin

	// GetAllPluginsWithNames returns all of the known plugins with their names
	GetAllPluginsWithNames() map[string]Plugin
}

// PodListFunc is a function type that filters and returns a list of pod metrics
type PodListFunc func() []types.NamespacedName

// eppHandle is an implementation of the interface plugins.Handle
type eppHandle struct {
	ctx context.Context
	HandlePlugins
	podList                PodListFunc
	metricsRecorder        MetricsRecorder
	crossReplicaSyncer     Plugin
	refreshMetricsInterval time.Duration
	schedulingProfileNames sets.Set[string]
	defaultProducerNames   map[DataKey]string
}

// Context returns a context the plugins can use, if they need one
func (h *eppHandle) Context() context.Context {
	return h.ctx
}

// eppHandlePlugins implements the set of APIs to work with instantiated plugins
type eppHandlePlugins struct {
	plugins map[string]Plugin
}

// Plugin returns the named plugin instance
func (h *eppHandlePlugins) Plugin(name string) Plugin {
	return h.plugins[name]
}

// AddPlugin adds a plugin to the set of known plugin instances
func (h *eppHandlePlugins) AddPlugin(name string, plugin Plugin) {
	h.plugins[name] = plugin
}

// GetAllPlugins returns all of the known plugins
func (h *eppHandlePlugins) GetAllPlugins() []Plugin {
	result := make([]Plugin, 0, len(h.plugins))
	for _, plugin := range h.plugins {
		result = append(result, plugin)
	}
	return result
}

// GetAllPluginsWithNames returns al of the known plugins with their names
func (h *eppHandlePlugins) GetAllPluginsWithNames() map[string]Plugin {
	return h.plugins
}

// PodList lists pods.
func (h *eppHandle) PodList() []types.NamespacedName {
	if h.podList == nil {
		return nil
	}
	return h.podList()
}

// Metrics returns the MetricsRecorder.
func (h *eppHandle) Metrics() MetricsRecorder {
	return h.metricsRecorder
}

// CrossReplicaSyncer returns the configured cross-replica syncer plugin.
func (h *eppHandle) CrossReplicaSyncer() Plugin {
	return h.crossReplicaSyncer
}

// SetCrossReplicaSyncer sets the configured cross-replica syncer plugin.
func (h *eppHandle) SetCrossReplicaSyncer(syncer Plugin) {
	h.crossReplicaSyncer = syncer
}

// RefreshMetricsInterval returns the data-layer polling cadence.
func (h *eppHandle) RefreshMetricsInterval() time.Duration {
	return h.refreshMetricsInterval
}

// SchedulingProfileNames returns the configured scheduling profile names.
func (h *eppHandle) SchedulingProfileNames() sets.Set[string] {
	return h.schedulingProfileNames
}

// DefaultProducerName returns the producer set for key with WithDefaultProducerName.
func (h *eppHandle) DefaultProducerName(key DataKey) string {
	return h.defaultProducerNames[key]
}

// HandleOption configures an eppHandle constructed via NewEppHandle.
type HandleOption func(*eppHandle)

// WithMetricsRecorder sets the MetricsRecorder used by the handle. A nil recorder
// is ignored.
func WithMetricsRecorder(recorder MetricsRecorder) HandleOption {
	return func(h *eppHandle) {
		if recorder != nil {
			h.metricsRecorder = recorder
		}
	}
}

// WithRefreshMetricsInterval sets the base polling tick advertised to plugins
// via Handle.RefreshMetricsInterval.
func WithRefreshMetricsInterval(interval time.Duration) HandleOption {
	return func(h *eppHandle) {
		h.refreshMetricsInterval = interval
	}
}

// WithSchedulingProfileNames sets the scheduling profile names advertised to
// plugins via Handle.SchedulingProfileNames.
func WithSchedulingProfileNames(names sets.Set[string]) HandleOption {
	return func(h *eppHandle) {
		h.schedulingProfileNames = names
	}
}

// WithDefaultProducerName sets the producer name advertised to consumers of key
// via Handle.DefaultProducerName.
func WithDefaultProducerName(key DataKey, name string) HandleOption {
	return func(h *eppHandle) {
		if h.defaultProducerNames == nil {
			h.defaultProducerNames = map[DataKey]string{}
		}
		h.defaultProducerNames[key] = name
	}
}

func NewEppHandle(ctx context.Context, podList PodListFunc, opts ...HandleOption) Handle {
	h := &eppHandle{
		ctx: ctx,
		HandlePlugins: &eppHandlePlugins{
			plugins: map[string]Plugin{},
		},
		podList: podList,
	}
	for _, opt := range opts {
		opt(h)
	}
	return h
}

// PluginByType retrieves the specified plugin by name and verifies its type
func PluginByType[P Plugin](handlePlugins HandlePlugins, name string) (P, error) {
	var zero P

	rawPlugin := handlePlugins.Plugin(name)
	if rawPlugin == nil {
		return zero, fmt.Errorf("there is no plugin with the name '%s' defined", name)
	}
	plugin, ok := rawPlugin.(P)
	if !ok {
		return zero, fmt.Errorf("the plugin with the name '%s' is not an instance of %T", name, zero)
	}
	return plugin, nil
}

// ValidateProfileName returns an error when name is set and the handle knows
// the configured scheduling profiles but none of them is named name.
func ValidateProfileName(handle Handle, name string) error {
	profiles := handle.SchedulingProfileNames()
	if name == "" || profiles.Len() == 0 || profiles.Has(name) {
		return nil
	}
	return fmt.Errorf("scheduling profile '%s' is not defined", name)
}

// ResolveDataKey returns the key the named consumer reads for key. producerName
// is the producer its configuration names. When that is empty, the key names the
// handle's DefaultProducerName, or stays key when the handle has none.
func ResolveDataKey(handle Handle, consumer string, key DataKey, producerName string) DataKey {
	if producerName == "" && handle != nil {
		producerName = handle.DefaultProducerName(key)
		if producerName != "" {
			log.FromContext(handle.Context()).Info("Consumer names no producer, reading the configured one",
				"plugin", consumer, "dataKey", key.WithNonEmptyProducerName(producerName).String())
		}
	}
	return key.WithNonEmptyProducerName(producerName)
}
