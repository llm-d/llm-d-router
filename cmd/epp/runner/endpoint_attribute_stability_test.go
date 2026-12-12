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

	"github.com/stretchr/testify/require"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	filterendpointattribute "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/endpointattribute"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/endpointattribute"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

// endpointAttributeConfig uses the two endpoint-attribute-scorer instances of
// test/perf/config/router-configs/endpoint-attribute-parity.yaml and an
// endpoint-attribute-filter.
const endpointAttributeConfig = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: endpoint-attribute-filter
  name: kv-cache-below-90
  parameters:
    attributeKey: KVCacheUsagePercent
    algorithm:
      type: threshold
      threshold:
        operator: LessThan
        value: 0.9
- type: endpoint-attribute-scorer
  name: ea-queue-scorer
  parameters:
    attributeKey: WaitingQueueSize
    algorithm:
      type: linear_lower_is_better
      normalization:
        adaptiveRange: {}
- type: endpoint-attribute-scorer
  name: ea-kv-cache-scorer
  parameters:
    attributeKey: KVCacheUsagePercent
    algorithm:
      type: linear_lower_is_better
      normalization:
        fixedRange:
          min: 0.0
          max: 1.0
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: kv-cache-below-90
  - pluginRef: ea-queue-scorer
    weight: 2
  - pluginRef: ea-kv-cache-scorer
    weight: 2
`

func TestEndpointAttributePluginsLoadWithoutExperimentalFlag(t *testing.T) {
	opts := runserver.NewOptions()
	opts.ConfigText = endpointAttributeConfig
	opts.PoolName = "epp"
	opts.ValidateConfig = true
	opts.AllowExperimentalPlugins = false

	r := NewRunner()
	rawConfig, err := r.parseConfigurationPhaseOne(t.Context(), opts)
	require.NoError(t, err)
	require.NoError(t, r.validateConfig(t.Context(), opts, rawConfig))

	for _, pluginType := range []string{
		endpointattribute.EndpointAttributeScorerType,
		filterendpointattribute.EndpointAttributeFilterType,
	} {
		meta, ok := fwkplugin.RegistryMetadata[pluginType]
		require.True(t, ok, "%s must be registered", pluginType)
		require.Equal(t, fwkplugin.StabilityBeta, meta.Stability, pluginType)
	}
}
