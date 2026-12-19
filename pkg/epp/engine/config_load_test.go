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
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/controller"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

const minimalConfigYAML = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - name: random-picker
    type: random-picker
  - name: single-profile-handler
    type: single-profile-handler
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: random-picker
`

func TestLoadRawConfig(t *testing.T) {
	ctx := t.Context()

	loaded, err := LoadRawConfig(ctx, &Config{
		ConfigText:   minimalConfigYAML,
		FeatureGates: []string{flowcontrol.FeatureGate},
	})
	require.NoError(t, err)
	require.NotNil(t, loaded.RawConfig)
	require.NotNil(t, loaded.StartupSourceConfig)
	assert.Equal(t, []byte(minimalConfigYAML), loaded.StartupConfigBytes)
	assert.True(t, loaded.FeatureGates[flowcontrol.FeatureGate])
	assert.True(t, loaded.FeatureGates[controller.HAPopulateNonLeaderDatastoreFeatureGate])
	assert.NotSame(t, loaded.RawConfig, loaded.StartupSourceConfig)

	cfgPath := filepath.Join(t.TempDir(), "config.yaml")
	require.NoError(t, os.WriteFile(cfgPath, []byte(minimalConfigYAML), 0o644))
	fromFile, err := LoadRawConfig(ctx, &Config{ConfigFile: cfgPath})
	require.NoError(t, err)
	assert.Equal(t, []byte(minimalConfigYAML), fromFile.StartupConfigBytes)
	assert.False(t, fromFile.FeatureGates[flowcontrol.FeatureGate])

	_, err = LoadRawConfig(ctx, &Config{ConfigFile: filepath.Join(t.TempDir(), "missing.yaml")})
	require.ErrorIs(t, err, os.ErrNotExist)
}

func TestInstantiateConfig(t *testing.T) {
	ctx := t.Context()

	loaded, err := LoadRawConfig(ctx, &Config{ConfigText: minimalConfigYAML})
	require.NoError(t, err)

	dlRuntime := datalayer.NewRuntime(50 * time.Millisecond)
	ds := datastore.NewDatastore(ctx, dlRuntime)
	extra := &notDiscoveryPlugin{}

	cfg, handle, rcCfg, err := InstantiateConfig(ctx, loaded.RawConfig, ds, dlRuntime, 50*time.Millisecond, nil, extra)
	require.NoError(t, err)
	require.NotNil(t, cfg)
	require.NotNil(t, cfg.SchedulerConfig)
	require.NotNil(t, cfg.ParserRegistry)
	require.NotNil(t, handle)
	require.NotNil(t, rcCfg)
	assert.Same(t, extra, handle.Plugin(extra.TypedName().Name))
	assert.NotNil(t, handle.Plugin("random-picker"))
	assert.NotNil(t, handle.Plugin(datalayer.NewPollStatusProducer(nil).TypedName().Name))

	var foundExtra bool
	for _, p := range handle.GetAllPlugins() {
		if p == fwkplugin.Plugin(extra) {
			foundExtra = true
			break
		}
	}
	assert.True(t, foundExtra)
}
