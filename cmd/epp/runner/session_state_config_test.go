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

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	approxprefixconstants "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/approximateprefix/constants"
)

// TestSessionStateWithPrefixProducerStarts checks that the EPP starts with a
// session-state-producer beside each prefix producer it can read
// PromptBlockHashes from, and which plugin publishes the key it reads.
func TestSessionStateWithPrefixProducerStarts(t *testing.T) {
	const config = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: token-producer
  parameters:
    modelName: test-model
    vllm:
      url: http://localhost:9999
- type: agent-identity
%s
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: prefix-cache-scorer
`
	const approx = approxprefixconstants.ApproxPrefixCachePluginType
	for _, tt := range []struct {
		name         string
		plugins      string
		hashesKey    fwkplugin.DataKey
		wantProducer string
	}{
		{
			name: "auto_created_approx",
			plugins: `- type: session-state-producer
- type: prefix-cache-scorer`,
			hashesKey:    attrprefix.PromptBlockHashesDataKey,
			wantProducer: approx,
		},
		{
			name: "lone_precise_read_by_default_key",
			plugins: `- type: session-state-producer
- {type: precise-prefix-cache-producer, name: kv-index}
- type: prefix-cache-scorer`,
			hashesKey:    attrprefix.PromptBlockHashesDataKey,
			wantProducer: "kv-index",
		},
		{
			name: "lone_precise_without_default_match_info_consumer",
			plugins: `- type: session-state-producer
- {type: precise-prefix-cache-producer, name: kv-index}
- type: prefix-cache-scorer
  parameters: {prefixMatchInfoProducerName: kv-index}`,
			hashesKey:    attrprefix.PromptBlockHashesDataKey,
			wantProducer: "kv-index",
		},
		{
			name: "explicit_prefix_producer_name",
			plugins: `- type: session-state-producer
  parameters: {prefixProducerName: kv-index}
- {type: precise-prefix-cache-producer, name: kv-index}
- type: approx-prefix-cache-producer
- type: prefix-cache-scorer`,
			hashesKey:    attrprefix.PromptBlockHashesDataKey.WithNonEmptyProducerName("kv-index"),
			wantProducer: "kv-index",
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			handle, _ := defaultPrefixProducers(t, fmt.Sprintf(config, tt.plugins))
			require.Equal(t, []string{tt.wantProducer}, producersOf(handle, tt.hashesKey))
		})
	}
}

// producersOf returns the names of the plugins that publish key.
func producersOf(handle fwkplugin.Handle, key fwkplugin.DataKey) []string {
	var producers []string
	for _, p := range handle.GetAllPlugins() {
		if producer, ok := p.(fwkplugin.ProducerPlugin); ok {
			if _, ok := producer.Produces()[key]; ok {
				producers = append(producers, p.TypedName().Name)
			}
		}
	}
	return producers
}
