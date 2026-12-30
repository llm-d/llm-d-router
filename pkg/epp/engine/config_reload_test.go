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

package engine

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
)

func gatherGauge(t *testing.T, name string) float64 {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	for _, family := range families {
		if family.GetName() == name {
			require.Len(t, family.GetMetric(), 1)
			return family.GetMetric()[0].GetGauge().GetValue()
		}
	}
	t.Fatalf("metric %q not found", name)
	return 0
}

func TestNewRuntimeScheduler(t *testing.T) {
	metrics.Register()
	metrics.RecordConfigGeneration(0)

	initial := scheduling.NewSchedulerWithConfig(scheduling.NewSchedulerConfig(nil, nil))
	sched, reloadable := NewRuntimeScheduler(false, initial)
	assert.Same(t, initial, sched)
	assert.Nil(t, reloadable)
	assert.Zero(t, gatherGauge(t, "llm_d_epp_config_active_generation"))

	sched, reloadable = NewRuntimeScheduler(true, initial)
	require.NotNil(t, reloadable)
	assert.Same(t, reloadable, sched)
	assert.Equal(t, uint64(1), reloadable.Generation())
	assert.Equal(t, float64(1), gatherGauge(t, "llm_d_epp_config_active_generation"))
}

func TestRunConfigWatcher(t *testing.T) {
	const initialYAML = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - name: picker-a
    type: random-picker
  - name: picker-b
    type: max-score-picker
  - name: handler
    type: single-profile-handler
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: picker-a
`
	ctx := t.Context()
	cfgPath := filepath.Join(t.TempDir(), "config.yaml")
	require.NoError(t, os.WriteFile(cfgPath, []byte(initialYAML), 0o600))

	loaded, err := LoadRawConfig(ctx, &Config{ConfigFile: cfgPath, WatchConfigFile: true})
	require.NoError(t, err)
	dlRuntime := datalayer.NewRuntime(50 * time.Millisecond)
	ds := datastore.NewDatastore(ctx, dlRuntime)
	eppCfg, handle, _, err := InstantiateConfig(ctx, loaded.RawConfig, ds, dlRuntime, 50*time.Millisecond, nil, nil)
	require.NoError(t, err)

	_, reloadable := NewRuntimeScheduler(true, scheduling.NewSchedulerWithConfig(eppCfg.SchedulerConfig))
	reloaderCfg := ConfigReloaderConfig{
		ConfigFile:          cfgPath,
		StartupSourceConfig: loaded.StartupSourceConfig,
		StartupConfigBytes:  loaded.StartupConfigBytes,
		Profiles:            loaded.RawConfig.SchedulingProfiles,
		PluginHandle:        handle,
		Scheduler:           reloadable,
	}

	// Already-canceled context returns immediately for a valid config, and
	// still surfaces missing dependencies without starting a watcher.
	canceledCtx, cancelNow := context.WithCancel(ctx)
	cancelNow()
	for _, tc := range []struct {
		name   string
		mutate func(*ConfigReloaderConfig)
		want   string
	}{
		{
			name:   "missing_config_file",
			mutate: func(c *ConfigReloaderConfig) { c.ConfigFile = "" },
			want:   "ConfigFile",
		},
		{
			name:   "missing_scheduler",
			mutate: func(c *ConfigReloaderConfig) { c.Scheduler = nil },
			want:   "Scheduler",
		},
		{
			name:   "missing_startup_source_config",
			mutate: func(c *ConfigReloaderConfig) { c.StartupSourceConfig = nil },
			want:   "StartupSourceConfig",
		},
		{
			name:   "missing_plugin_handle",
			mutate: func(c *ConfigReloaderConfig) { c.PluginHandle = nil },
			want:   "PluginHandle",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			invalid := reloaderCfg
			tc.mutate(&invalid)
			require.ErrorContains(t, RunConfigWatcher(canceledCtx, invalid), tc.want)
		})
	}
	require.NoError(t, RunConfigWatcher(canceledCtx, reloaderCfg))

	var applied []configapiv1.SchedulingProfile
	reloaderCfg.OnReload = func(profiles []configapiv1.SchedulingProfile) { applied = profiles }
	watchCtx, cancel := context.WithCancel(ctx)
	done := make(chan error, 1)
	go func() { done <- RunConfigWatcher(watchCtx, reloaderCfg) }()

	updatedYAML := strings.Replace(initialYAML, "pluginRef: picker-a", "pluginRef: picker-b", 1)
	require.NoError(t, os.WriteFile(cfgPath, []byte(updatedYAML), 0o600))
	require.Eventually(t, func() bool {
		return reloadable.Generation() == 2
	}, 5*time.Second, 10*time.Millisecond)

	cancel()
	require.NoError(t, <-done)
	// Defaulting adds the saturation detector to the profile.
	require.Equal(t, []configapiv1.SchedulingProfile{{
		Name:    "default",
		Plugins: []configapiv1.SchedulingPlugin{{PluginRef: "picker-b"}, {PluginRef: "utilization-detector"}},
	}}, applied)
}

// countingReserver counts ReserveProfileResult calls.
type countingReserver struct{ calls atomic.Int64 }

func (r *countingReserver) ReserveProfileResult(context.Context, string, string, *fwksched.ProfileRunResult) {
	r.calls.Add(1)
}

// TestRunConfigWatcherKeepsReservers checks that a reloaded scheduler still
// reserves its picks: without ConfigReloaderConfig.Reservers, a reload would
// silently turn reserve-at-pick off.
func TestRunConfigWatcherKeepsReservers(t *testing.T) {
	const initialYAML = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - name: picker-a
    type: random-picker
  - name: picker-b
    type: max-score-picker
  - name: handler
    type: single-profile-handler
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: picker-a
`
	ctx := t.Context()
	cfgPath := filepath.Join(t.TempDir(), "config.yaml")
	require.NoError(t, os.WriteFile(cfgPath, []byte(initialYAML), 0o600))

	loaded, err := LoadRawConfig(ctx, &Config{ConfigFile: cfgPath, WatchConfigFile: true})
	require.NoError(t, err)
	dlRuntime := datalayer.NewRuntime(50 * time.Millisecond)
	ds := datastore.NewDatastore(ctx, dlRuntime)
	eppCfg, handle, _, err := InstantiateConfig(ctx, loaded.RawConfig, ds, dlRuntime, 50*time.Millisecond, nil, nil)
	require.NoError(t, err)

	reserver := &countingReserver{}
	reservers := []fwksched.EndpointReserver{reserver}
	_, reloadable := NewRuntimeScheduler(true,
		scheduling.NewSchedulerWithConfig(eppCfg.SchedulerConfig.WithReservers(reservers)))

	watchCtx, cancel := context.WithCancel(ctx)
	done := make(chan error, 1)
	go func() {
		done <- RunConfigWatcher(watchCtx, ConfigReloaderConfig{
			ConfigFile:          cfgPath,
			StartupSourceConfig: loaded.StartupSourceConfig,
			StartupConfigBytes:  loaded.StartupConfigBytes,
			Profiles:            loaded.RawConfig.SchedulingProfiles,
			PluginHandle:        handle,
			Scheduler:           reloadable,
			Reservers:           reservers,
		})
	}()

	updatedYAML := strings.Replace(initialYAML, "pluginRef: picker-a", "pluginRef: picker-b", 1)
	require.NoError(t, os.WriteFile(cfgPath, []byte(updatedYAML), 0o600))
	require.Eventually(t, func() bool {
		return reloadable.Generation() == 2
	}, 5*time.Second, 10*time.Millisecond)
	cancel()
	require.NoError(t, <-done)

	endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
		ID: k8stypes.NamespacedName{Namespace: "default", Name: "pod-a"},
	}, &fwkdl.Metrics{}, fwkdl.NewAttributes())
	_, err = reloadable.Schedule(ctx, &fwksched.InferenceRequest{RequestID: "after-reload"}, []fwksched.Endpoint{endpoint})
	require.NoError(t, err)
	require.Equal(t, int64(1), reserver.calls.Load(), "the reloaded scheduler must reserve through the startup reservers")
}
