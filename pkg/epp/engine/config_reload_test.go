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
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
)

func TestNewRuntimeScheduler(t *testing.T) {
	t.Parallel()

	initial := scheduling.NewSchedulerWithConfig(scheduling.NewSchedulerConfig(nil, nil))
	sched, reloadable := NewRuntimeScheduler(false, initial)
	assert.Same(t, initial, sched)
	assert.Nil(t, reloadable)

	sched, reloadable = NewRuntimeScheduler(true, initial)
	require.NotNil(t, reloadable)
	assert.Same(t, reloadable, sched)
	assert.Equal(t, uint64(1), reloadable.Generation())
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
	eppCfg, handle, _, err := InstantiateConfig(ctx, loaded.RawConfig, ds, dlRuntime, 50*time.Millisecond, nil)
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

	// Already-canceled context returns immediately.
	canceledCtx, cancelNow := context.WithCancel(ctx)
	cancelNow()
	require.NoError(t, RunConfigWatcher(canceledCtx, reloaderCfg))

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
}
