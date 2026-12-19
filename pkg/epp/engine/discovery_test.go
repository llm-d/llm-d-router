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
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"os"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	discoveryendpointslice "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/discovery/endpointslice"
	discoveryfile "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/discovery/file"
)

func discoveryConfigRef(ref string) *configapiv1.EndpointPickerConfig {
	return &configapiv1.EndpointPickerConfig{
		DataLayer: &configapiv1.DataLayerConfig{
			Discovery: &configapiv1.DiscoveryConfig{
				Endpoints: &configapiv1.EndpointDiscoveryConfig{PluginRef: ref},
			},
		},
	}
}

func discoveryConfigWithPlugin(ref string, plugins ...configapiv1.PluginSpec) *configapiv1.EndpointPickerConfig {
	cfg := discoveryConfigRef(ref)
	cfg.Plugins = plugins
	return cfg
}

func TestSelectDiscovery(t *testing.T) {
	tests := []struct {
		name             string
		poolName         string
		endpointSelector labels.Selector
		objectivesFile   string
		rawConfig        *configapiv1.EndpointPickerConfig
		wantSource       DiscoverySource
		wantMode         RunMode
	}{
		{
			name:       "pool_name_selects_inference_pool",
			poolName:   "pool",
			rawConfig:  &configapiv1.EndpointPickerConfig{},
			wantSource: DiscoverySourcePoolName,
			wantMode:   RunModeK8s,
		},
		{
			name:       "nil_config_selects_flag_source",
			poolName:   "pool",
			wantSource: DiscoverySourcePoolName,
			wantMode:   RunModeK8s,
		},
		{
			name:             "endpoint_selector_selects_endpoint_selector",
			endpointSelector: labels.Everything(),
			rawConfig:        &configapiv1.EndpointPickerConfig{},
			wantSource:       DiscoverySourceEndpointSelector,
			wantMode:         RunModeK8s,
		},
		{
			name:       "configured_plugin_runs_without_k8s",
			rawConfig:  discoveryConfigRef("my-disc"),
			wantSource: DiscoverySourceConfig,
			wantMode:   RunModeNonK8s,
		},
		{
			name:             "configured_plugin_ignores_kubernetes_flags",
			poolName:         "pool",
			endpointSelector: labels.Everything(),
			objectivesFile:   "/etc/epp/objectives.yaml",
			rawConfig:        discoveryConfigRef("my-disc"),
			wantSource:       DiscoverySourceConfig,
			wantMode:         RunModeNonK8s,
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
			wantSource: DiscoverySourcePoolName,
			wantMode:   RunModeK8s,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := &Config{
				PoolName:         tt.poolName,
				EndpointSelector: tt.endpointSelector,
				ObjectivesFile:   tt.objectivesFile,
			}

			source, mode, err := SelectDiscovery(cfg, tt.rawConfig)
			require.NoError(t, err)
			assert.Equal(t, tt.wantSource, source)
			assert.Equal(t, tt.wantMode, mode)
		})
	}
}

func TestSelectDiscovery_InvalidKubernetesFlags(t *testing.T) {
	cfg := &Config{
		PoolName:         "pool",
		EndpointSelector: labels.Everything(),
	}

	source, mode, err := SelectDiscovery(cfg, &configapiv1.EndpointPickerConfig{})
	require.ErrorContains(t, err, "cannot both be set")
	assert.Equal(t, DiscoverySourceUnknown, source)
	assert.Equal(t, RunModeUnknown, mode)
}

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
			assert.Equal(t, tt.want, KubernetesDiscoveryPlugin(tt.cfg))
		})
	}
}

func TestKubernetesDiscoveryPlugin_InTreeTypes(t *testing.T) {
	RegisterInTreePlugins()

	tests := []struct {
		name string
		cfg  *configapiv1.EndpointPickerConfig
		want bool
	}{
		{name: "nil_config", cfg: nil, want: false},
		{name: "no_discovery", cfg: &configapiv1.EndpointPickerConfig{}, want: false},
		{
			name: "endpointslice_by_name",
			cfg:  discoveryConfigWithPlugin("slices", configapiv1.PluginSpec{Name: "slices", Type: discoveryendpointslice.PluginType}),
			want: true,
		},
		{
			name: "endpointslice_by_type_when_unnamed",
			cfg:  discoveryConfigWithPlugin(discoveryendpointslice.PluginType, configapiv1.PluginSpec{Type: discoveryendpointslice.PluginType}),
			want: true,
		},
		{
			name: "file_discovery",
			cfg:  discoveryConfigWithPlugin("files", configapiv1.PluginSpec{Name: "files", Type: discoveryfile.PluginType}),
			want: false,
		},
		{
			name: "dangling_ref",
			cfg:  discoveryConfigWithPlugin("missing", configapiv1.PluginSpec{Name: "slices", Type: discoveryendpointslice.PluginType}),
			want: false,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			require.Equal(t, tt.want, KubernetesDiscoveryPlugin(tt.cfg))
		})
	}
}

func TestSelectDiscovery_KubernetesBackedPlugin(t *testing.T) {
	registerTestKubernetesDiscovery(t)
	cfg := discoveryConfigWithPlugin("disc", configapiv1.PluginSpec{Name: "disc", Type: testKubernetesDiscoveryType})

	source, mode, err := SelectDiscovery(&Config{}, cfg)
	require.NoError(t, err)
	assert.Equal(t, DiscoverySourceConfig, source)
	assert.Equal(t, RunModeK8s, mode)

	// PoolName is a logical name here; it does not select Pod discovery.
	source, mode, err = SelectDiscovery(&Config{PoolName: "pool"}, cfg)
	require.NoError(t, err)
	assert.Equal(t, DiscoverySourceConfig, source)
	assert.Equal(t, RunModeK8s, mode)
}

func TestSelectDiscovery_RejectsUnselectedKubernetesBackedPlugin(t *testing.T) {
	registerTestKubernetesDiscovery(t)
	unselected := configapiv1.PluginSpec{Name: "unselected", Type: testKubernetesDiscoveryType}

	// Listed next to the selected plugin.
	cfg := discoveryConfigWithPlugin("disc", configapiv1.PluginSpec{Name: "disc", Type: testKubernetesDiscoveryType})
	cfg.Plugins = append(cfg.Plugins, unselected)
	source, mode, err := SelectDiscovery(&Config{}, cfg)
	require.ErrorContains(t, err, `plugin "unselected"`)
	assert.Equal(t, DiscoverySourceUnknown, source)
	assert.Equal(t, RunModeUnknown, mode)

	// Listed with no discovery configured, so the flags select the built-in discovery.
	_, _, err = SelectDiscovery(&Config{PoolName: "pool"}, &configapiv1.EndpointPickerConfig{Plugins: []configapiv1.PluginSpec{unselected}})
	require.ErrorContains(t, err, `plugin "unselected"`)
}

func TestValidateKubernetesDiscoveryPluginFlags(t *testing.T) {
	require.NoError(t, validateKubernetesDiscoveryPluginFlags(&Config{}))
	require.NoError(t, validateKubernetesDiscoveryPluginFlags(&Config{PoolName: "pool"}), "pool-name is a logical name")

	selector, err := labels.Parse("app=vllm")
	require.NoError(t, err)
	require.ErrorContains(t, validateKubernetesDiscoveryPluginFlags(&Config{EndpointSelector: selector}), "endpoint-selector cannot be set")

	require.ErrorIs(t, validateKubernetesDiscoveryPluginFlags(&Config{ObjectivesFile: "/etc/epp/objectives.yaml"}), errObjectivesFileRequiresFileDiscovery)

	require.ErrorContains(t, validateKubernetesDiscoveryPluginFlags(&Config{DataParallelStartRankLabel: "leaderworkerset.sigs.k8s.io/group-index"}), "dataParallelStartRankLabel",
		"the plugin ignores the Pod discovery flag, so a leftover flag must not start every rank at 0")
}

func TestValidateKubernetesDiscoveryFlags(t *testing.T) {
	require.ErrorContains(t, validateKubernetesDiscoveryFlags(&Config{}), "either pool-name or endpoint-selector must be set")
	require.NoError(t, validateKubernetesDiscoveryFlags(&Config{PoolName: "pool"}))

	selector, err := labels.Parse("app=vllm")
	require.NoError(t, err)
	require.NoError(t, validateKubernetesDiscoveryFlags(&Config{EndpointSelector: selector}))
	require.ErrorContains(t, validateKubernetesDiscoveryFlags(&Config{PoolName: "pool", EndpointSelector: selector}), "cannot both be set")
	require.ErrorIs(t, validateKubernetesDiscoveryFlags(&Config{PoolName: "pool", ObjectivesFile: "/etc/epp/objectives.yaml"}), errObjectivesFileRequiresFileDiscovery)
}

func TestEppWorkloadGKNN(t *testing.T) {
	deployment := schema.GroupKind{Group: "apps", Kind: "Deployment"}
	statefulSet := schema.GroupKind{Group: "apps", Kind: "StatefulSet"}
	tests := []struct {
		name     string
		podName  string
		wantName string
		wantKind schema.GroupKind
		wantErr  string
	}{
		{name: "deployment", podName: "my-router-epp-7d9f8b6c5-x2k4p", wantName: "my-router-epp", wantKind: deployment},
		// A Pod suffix of digits only is still a Deployment Pod.
		{name: "deployment_digit_suffix", podName: "my-router-epp-7d9f8b6c5-24567", wantName: "my-router-epp", wantKind: deployment},
		// Not truncated to "igw" as a Deployment name would be.
		{name: "statefulset", podName: "igw-epp-0", wantName: "igw-epp", wantKind: statefulSet},
		{name: "statefulset_ordinal_12", podName: "igw-epp-12", wantName: "igw-epp", wantKind: statefulSet},
		{name: "unparsable", podName: "epp", wantErr: "failed to parse"},
		{name: "no_pod_name", podName: "", wantErr: "pod name is required"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Verify engine discovery does not read POD_NAME or NAMESPACE from the environment.
			t.Setenv("NAMESPACE", "env-ns")
			t.Setenv("POD_NAME", "env-pod-7d9f8b6c5-x2k4p")
			gknn, err := eppWorkloadGKNN(tt.podName, "models")
			if tt.wantErr != "" {
				require.ErrorContains(t, err, tt.wantErr)
				return
			}
			require.NoError(t, err)
			require.Equal(t, "models", gknn.Namespace)
			require.Equal(t, tt.wantName, gknn.Name)
			require.Equal(t, tt.wantKind, gknn.GroupKind)
		})
	}
}

func TestResolvePoolNamespace_IgnoresEnv(t *testing.T) {
	t.Setenv("NAMESPACE", "env-ns")
	require.Equal(t, DefaultPoolNamespace, ResolvePoolNamespace(""))
	require.Equal(t, "explicit-ns", ResolvePoolNamespace("explicit-ns"))
}

// PoolName names the EPP when a discovery plugin supplies the endpoints, so
// replicas of different workloads can share one name; otherwise the name of the
// EPP workload is used.
func TestPluginDiscoveryGKNN(t *testing.T) {
	const podName = "igw-epp-blue-7d9f8b6c5-x2k4p"
	t.Setenv("NAMESPACE", "env-ns")
	t.Setenv("POD_NAME", "env-pod-7d9f8b6c5-x2k4p")

	gknn, err := PluginDiscoveryGKNN("igw-epp", "models", podName)
	require.NoError(t, err)
	require.Equal(t, types.NamespacedName{Namespace: "models", Name: "igw-epp"}, gknn.NamespacedName)

	gknn, err = PluginDiscoveryGKNN("", "models", podName)
	require.NoError(t, err)
	require.Equal(t, types.NamespacedName{Namespace: "models", Name: "igw-epp-blue"}, gknn.NamespacedName)

	gknn, err = PluginDiscoveryGKNN("igw-epp", "models", "")
	require.NoError(t, err, "explicit pool-name needs no pod name")
	require.Equal(t, "igw-epp", gknn.Name)

	_, err = PluginDiscoveryGKNN("", "models", "")
	require.ErrorContains(t, err, "pod name is required")
	require.ErrorContains(t, err, "set pool-name", "a discovery plugin accepts pool-name as the EPP name")
}

// With endpoint-selector, pool-name is rejected, so a pod-name error must not
// suggest it.
func TestEndpointSelectorGKNNErrorHint(t *testing.T) {
	selector := labels.SelectorFromSet(labels.Set{"app": "vllm"})
	for _, tc := range []struct {
		name    string
		podName string
	}{
		{name: "empty_pod_name", podName: ""},
		{name: "unparsable_pod_name", podName: "epp"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := extractGKNN("", "", "models", tc.podName, selector)
			require.ErrorContains(t, err, "Downward API")
			require.ErrorContains(t, err, "POD_NAME")
			require.NotContains(t, err.Error(), "pool-name")
		})
	}
}

func newHandleWithPlugin(ctx context.Context, name string, p fwkplugin.Plugin) fwkplugin.Handle {
	h := fwkplugin.NewEppHandle(ctx, nil)
	h.AddPlugin(name, p)
	return h
}

func TestResolveEndpointDiscovery_FileDiscovery(t *testing.T) {
	f, err := os.CreateTemp(t.TempDir(), "endpoints-*.yaml")
	require.NoError(t, err)
	_, _ = f.WriteString("endpoints: []\n")
	require.NoError(t, f.Close())

	params, _ := json.Marshal(map[string]any{"path": f.Name()})
	p, err := discoveryfile.Factory("my-disc", json.NewDecoder(bytes.NewReader(params)), nil)
	require.NoError(t, err)

	disc, err := ResolveEndpointDiscovery(newHandleWithPlugin(t.Context(), "my-disc", p), discoveryConfigRef("my-disc"))
	require.NoError(t, err)
	assert.IsType(t, &discoveryfile.FileDiscovery{}, disc)
	assert.Equal(t, discoveryfile.PluginType, disc.TypedName().Type)
	assert.Equal(t, "my-disc", disc.TypedName().Name)
}

func TestResolveEndpointDiscovery_NotConfigured(t *testing.T) {
	handle := fwkplugin.NewEppHandle(t.Context(), nil)
	_, err := ResolveEndpointDiscovery(handle, nil)
	assert.ErrorContains(t, err, "no endpoint discovery plugin configured")

	_, err = ResolveEndpointDiscovery(handle, &configapiv1.EndpointPickerConfig{})
	assert.ErrorContains(t, err, "no endpoint discovery plugin configured")
}

func TestResolveEndpointDiscovery_PluginRefNotFound(t *testing.T) {
	_, err := ResolveEndpointDiscovery(fwkplugin.NewEppHandle(t.Context(), nil), discoveryConfigRef("nonexistent"))
	assert.ErrorContains(t, err, "nonexistent")
}

func TestResolveEndpointDiscovery_NotEndpointDiscovery(t *testing.T) {
	_, err := ResolveEndpointDiscovery(newHandleWithPlugin(t.Context(), "not-disc", &notDiscoveryPlugin{}), discoveryConfigRef("not-disc"))
	assert.ErrorContains(t, err, "not-disc")
	assert.ErrorContains(t, err, "EndpointDiscovery")
}

type notDiscoveryPlugin struct{}

func (p *notDiscoveryPlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "not-a-discovery", Name: "not-a-discovery"}
}

var _ fwkplugin.Plugin = (*notDiscoveryPlugin)(nil)
