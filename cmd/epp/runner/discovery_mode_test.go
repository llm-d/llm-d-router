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
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/labels"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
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
