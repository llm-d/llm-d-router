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
	"fmt"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	approxprefixconstants "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/approximateprefix/constants"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

// TestDefaultPrefixProducer checks which plugin publishes the PrefixCacheMatchInfo that
// consumers read when they leave prefixMatchInfoProducerName out. The configs do not list
// the inflight-load-producer, so the EPP creates it without parameters.
func TestDefaultPrefixProducer(t *testing.T) {
	const config = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: token-producer
  parameters:
    modelName: test-model
    vllm:
      url: http://localhost:9999
%s
- type: prefix-cache-scorer
- type: prefix-cache-affinity-filter
- type: token-load-scorer
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: prefix-cache-affinity-filter
  - pluginRef: prefix-cache-scorer
  - pluginRef: token-load-scorer
`
	const approx = approxprefixconstants.ApproxPrefixCachePluginType
	tests := []struct {
		name      string
		producers string
		want      string
	}{
		{name: "lone_precise", producers: "- {type: precise-prefix-cache-producer, name: kv-index}", want: "kv-index"},
		{name: "lone_precise_with_lifecycle_release", producers: `- type: precise-prefix-cache-producer
  name: kv-index
  parameters: {speculativeIndexing: true, speculativeLifecycleRelease: true}`, want: "kv-index"},
		{name: "precise_beside_approx", producers: "- {type: precise-prefix-cache-producer}\n- {type: approx-prefix-cache-producer}", want: approx},
		{name: "precise_beside_renamed_approx", producers: "- {type: precise-prefix-cache-producer}\n- {type: approx-prefix-cache-producer, name: cpu-tier}", want: approx},
		{name: "two_precise", producers: "- {type: precise-prefix-cache-producer, name: prefill-index}\n- {type: precise-prefix-cache-producer, name: decode-index}", want: approx},
		{name: "renamed_approx", producers: "- {type: approx-prefix-cache-producer, name: cpu-tier}", want: approx},
		{name: "lone_burst", producers: "- {type: burst-prefix-cache-producer}", want: approx},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			text := fmt.Sprintf(config, tt.producers)
			validateConfigText(t, text)

			opts := runserver.NewOptions()
			opts.ConfigText = text
			opts.PoolName = "epp"
			opts.AllowExperimentalPlugins = true
			eng, err := engine.New(t.Context(), opts.Config)
			require.NoError(t, err)

			handle := eng.PluginHandle()
			var producers []string
			for _, p := range handle.GetAllPlugins() {
				if producer, ok := p.(fwkplugin.ProducerPlugin); ok {
					if _, ok := producer.Produces()[attrprefix.PrefixCacheMatchInfoDataKey]; ok {
						producers = append(producers, p.TypedName().Name)
					}
				}
			}
			require.Equal(t, []string{tt.want}, producers)
			require.Equal(t, tt.want == approx, handle.Plugin(approx) != nil, "approximate producer")

			require.Contains(t, handle.Plugin("prefix-cache-scorer").(fwkplugin.ConsumerPlugin).Consumes().Required, attrprefix.PrefixCacheMatchInfoDataKey)
			require.Contains(t, handle.Plugin("prefix-cache-affinity-filter").(fwkplugin.ConsumerPlugin).Consumes().Required, attrprefix.PrefixCacheMatchInfoDataKey)
			require.Contains(t, handle.Plugin("inflight-load-producer").(fwkplugin.ConsumerPlugin).Consumes().Optional, attrprefix.PrefixCacheMatchInfoDataKey)
		})
	}
}
