/*
Copyright 2024 The Kubernetes Authors.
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

package utils

import (
	"context"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

// testHandle is an implementation of plugin.Handle for test purposes
type testHandle struct {
	ctx context.Context
	plugin.HandlePlugins
	metricsRecorder        plugin.MetricsRecorder
	crossReplicaSyncer     plugin.Plugin
	schedulingProfileNames sets.Set[string]
}

// Context returns a context the plugins can use, if they need one
func (h *testHandle) Context() context.Context {
	return h.ctx
}

func (h *testHandle) PodList() []types.NamespacedName {
	return []types.NamespacedName{}
}

func (h *testHandle) Metrics() plugin.MetricsRecorder {
	return h.metricsRecorder
}

func (h *testHandle) CrossReplicaSyncer() plugin.Plugin {
	return h.crossReplicaSyncer
}

func (h *testHandle) SetCrossReplicaSyncer(syncer plugin.Plugin) {
	h.crossReplicaSyncer = syncer
}

func (h *testHandle) RefreshMetricsInterval() time.Duration {
	return 0
}

type testHandlePlugins struct {
	plugins map[string]plugin.Plugin
}

func (h *testHandlePlugins) Plugin(name string) plugin.Plugin {
	return h.plugins[name]
}

func (h *testHandlePlugins) AddPlugin(name string, plugin plugin.Plugin) {
	h.plugins[name] = plugin
}

func (h *testHandlePlugins) GetAllPlugins() []plugin.Plugin {
	result := make([]plugin.Plugin, 0, len(h.plugins))
	for _, plugin := range h.plugins {
		result = append(result, plugin)
	}
	return result
}

func (h *testHandlePlugins) GetAllPluginsWithNames() map[string]plugin.Plugin {
	return h.plugins
}

// NewTestHandleWithSchedulingProfiles returns a test handle that reports names
// from SchedulingProfileNames.
func NewTestHandleWithSchedulingProfiles(ctx context.Context, names sets.Set[string]) plugin.Handle {
	h := NewTestHandle(ctx).(*testHandle)
	h.schedulingProfileNames = names
	return h
}

func NewTestHandle(ctx context.Context) plugin.Handle {
	return &testHandle{
		ctx: ctx,
		HandlePlugins: &testHandlePlugins{
			plugins: map[string]plugin.Plugin{},
		},
		metricsRecorder: prometheus.NewRegistry(),
	}
}

func (h *testHandle) SchedulingProfileNames() sets.Set[string] {
	return h.schedulingProfileNames
}

func (h *testHandle) DefaultProducerName(plugin.DataKey) string {
	return ""
}
