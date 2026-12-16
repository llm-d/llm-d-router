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

package runner

import (
	"encoding/json"
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/labels"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	discoveryfile "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/discovery/file"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

func TestSelectDiscovery(t *testing.T) {
	tests := []struct {
		name             string
		poolName         string
		endpointSelector labels.Selector
		objectivesFile   string
		rawConfig        *configapiv1.EndpointPickerConfig
		wantSource       discoverySource
		wantMode         runMode
	}{
		{
			name:       "pool_name_selects_inference_pool",
			poolName:   "pool",
			rawConfig:  &configapiv1.EndpointPickerConfig{},
			wantSource: discoverySourcePoolName,
			wantMode:   runModeK8s,
		},
		{
			name:       "nil_config_selects_flag_source",
			poolName:   "pool",
			wantSource: discoverySourcePoolName,
			wantMode:   runModeK8s,
		},
		{
			name:             "endpoint_selector_selects_endpoint_selector",
			endpointSelector: labels.Everything(),
			rawConfig:        &configapiv1.EndpointPickerConfig{},
			wantSource:       discoverySourceEndpointSelector,
			wantMode:         runModeK8s,
		},
		{
			name:       "configured_plugin_runs_without_k8s",
			rawConfig:  discoveryConfigRef("my-disc"),
			wantSource: discoverySourceConfig,
			wantMode:   runModeNonK8s,
		},
		{
			name:             "configured_plugin_ignores_kubernetes_flags",
			poolName:         "pool",
			endpointSelector: labels.Everything(),
			objectivesFile:   "/etc/epp/objectives.yaml",
			rawConfig:        discoveryConfigRef("my-disc"),
			wantSource:       discoverySourceConfig,
			wantMode:         runModeNonK8s,
		},
		{
			name:     "peers_only_discovery_selects_flag_source",
			poolName: "pool",
			rawConfig: &configapiv1.EndpointPickerConfig{
				DataLayer: &configapiv1.DataLayerConfig{
					Discovery: &configapiv1.DiscoveryConfig{
						Peers: &configapiv1.PeerDiscoveryConfig{PluginRef: "peers"},
					},
				},
			},
			wantSource: discoverySourcePoolName,
			wantMode:   runModeK8s,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			opts := runserver.NewOptions()
			opts.PoolName = tt.poolName
			opts.EndpointSelector = tt.endpointSelector
			opts.ObjectivesFile = tt.objectivesFile

			source, mode, err := selectDiscovery(opts, tt.rawConfig)
			require.NoError(t, err)
			assert.Equal(t, tt.wantSource, source)
			assert.Equal(t, tt.wantMode, mode)
		})
	}
}

func TestSelectDiscovery_InvalidKubernetesFlags(t *testing.T) {
	opts := runserver.NewOptions()
	opts.PoolName = "pool"
	opts.EndpointSelector = labels.Everything()

	source, mode, err := selectDiscovery(opts, &configapiv1.EndpointPickerConfig{})
	require.ErrorContains(t, err, "cannot both be set")
	assert.Equal(t, discoverySourceUnknown, source)
	assert.Equal(t, runModeUnknown, mode)
}

// testKubernetesDiscoveryType is a plugin type registered with
// RegisterKubernetesDiscovery for the duration of a test.
const testKubernetesDiscoveryType = "test-kubernetes-discovery"

func registerTestKubernetesDiscovery(t *testing.T) {
	t.Helper()
	fwkplugin.RegisterKubernetesDiscovery(testKubernetesDiscoveryType, fwkplugin.StabilityAlpha,
		func(string, *json.Decoder, fwkplugin.Handle) (fwkplugin.Plugin, error) {
			return nil, errors.New("not instantiated in tests")
		})
	t.Cleanup(func() {
		delete(fwkplugin.Registry, testKubernetesDiscoveryType)
		delete(fwkplugin.RegistryMetadata, testKubernetesDiscoveryType)
	})
}

func discoveryConfigWithPlugin(ref string, plugins ...configapiv1.PluginSpec) *configapiv1.EndpointPickerConfig {
	cfg := discoveryConfigRef(ref)
	cfg.Plugins = plugins
	return cfg
}

func TestKubernetesDiscoveryPlugin(t *testing.T) {
	registerTestKubernetesDiscovery(t)

	tests := []struct {
		name string
		cfg  *configapiv1.EndpointPickerConfig
		want bool
	}{
		{name: "nil_config", cfg: nil, want: false},
		{name: "no_discovery", cfg: &configapiv1.EndpointPickerConfig{}, want: false},
		{
			name: "kubernetes_backed_by_name",
			cfg:  discoveryConfigWithPlugin("disc", configapiv1.PluginSpec{Name: "disc", Type: testKubernetesDiscoveryType}),
			want: true,
		},
		{
			name: "kubernetes_backed_by_type_when_unnamed",
			cfg:  discoveryConfigWithPlugin(testKubernetesDiscoveryType, configapiv1.PluginSpec{Type: testKubernetesDiscoveryType}),
			want: true,
		},
		{
			name: "file_discovery",
			cfg:  discoveryConfigWithPlugin("files", configapiv1.PluginSpec{Name: "files", Type: discoveryfile.PluginType}),
			want: false,
		},
		{
			name: "dangling_ref",
			cfg:  discoveryConfigWithPlugin("missing", configapiv1.PluginSpec{Name: "disc", Type: testKubernetesDiscoveryType}),
			want: false,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, kubernetesDiscoveryPlugin(tt.cfg))
		})
	}
}

func TestSelectDiscovery_KubernetesBackedPlugin(t *testing.T) {
	registerTestKubernetesDiscovery(t)
	cfg := discoveryConfigWithPlugin("disc", configapiv1.PluginSpec{Name: "disc", Type: testKubernetesDiscoveryType})

	source, mode, err := selectDiscovery(runserver.NewOptions(), cfg)
	require.NoError(t, err)
	assert.Equal(t, discoverySourceConfig, source)
	assert.Equal(t, runModeK8s, mode)

	// --pool-name is a logical name here; it does not select Pod discovery.
	opts := runserver.NewOptions()
	opts.PoolName = "pool"
	source, mode, err = selectDiscovery(opts, cfg)
	require.NoError(t, err)
	assert.Equal(t, discoverySourceConfig, source)
	assert.Equal(t, runModeK8s, mode)
}

func TestSelectDiscovery_RejectsUnselectedKubernetesBackedPlugin(t *testing.T) {
	registerTestKubernetesDiscovery(t)
	unselected := configapiv1.PluginSpec{Name: "unselected", Type: testKubernetesDiscoveryType}

	// Listed next to the selected plugin.
	cfg := discoveryConfigWithPlugin("disc", configapiv1.PluginSpec{Name: "disc", Type: testKubernetesDiscoveryType})
	cfg.Plugins = append(cfg.Plugins, unselected)
	source, mode, err := selectDiscovery(runserver.NewOptions(), cfg)
	require.ErrorContains(t, err, `plugin "unselected"`)
	assert.Equal(t, discoverySourceUnknown, source)
	assert.Equal(t, runModeUnknown, mode)

	// Listed with no discovery configured, so the flags select the built-in
	// discovery.
	opts := runserver.NewOptions()
	opts.PoolName = "pool"
	_, _, err = selectDiscovery(opts, &configapiv1.EndpointPickerConfig{Plugins: []configapiv1.PluginSpec{unselected}})
	require.ErrorContains(t, err, `plugin "unselected"`)
}

func TestValidateKubernetesDiscoveryPluginFlags(t *testing.T) {
	require.NoError(t, validateKubernetesDiscoveryPluginFlags(runserver.NewOptions()))

	opts := runserver.NewOptions()
	opts.EnableLeaderElection = true
	require.NoError(t, validateKubernetesDiscoveryPluginFlags(opts), "leader election needs no pool-name")

	opts = runserver.NewOptions()
	opts.PoolName = "pool"
	require.NoError(t, validateKubernetesDiscoveryPluginFlags(opts), "pool-name is a logical name")

	selector, err := labels.Parse("app=vllm")
	require.NoError(t, err)
	opts = runserver.NewOptions()
	opts.EndpointSelector = selector
	require.ErrorContains(t, validateKubernetesDiscoveryPluginFlags(opts), "endpoint-selector cannot be set")

	opts = runserver.NewOptions()
	opts.ObjectivesFile = "/etc/epp/objectives.yaml"
	require.ErrorIs(t, validateKubernetesDiscoveryPluginFlags(opts), errObjectivesFileRequiresFileDiscovery)

	opts = runserver.NewOptions()
	opts.DataParallelStartRankLabel = "leaderworkerset.sigs.k8s.io/group-index"
	require.ErrorContains(t, validateKubernetesDiscoveryPluginFlags(opts), "dataParallelStartRankLabel",
		"the plugin ignores the Pod discovery flag, so a leftover flag must not start every rank at 0")
}
