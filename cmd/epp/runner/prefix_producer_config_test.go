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
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

// TestOmittedPrefixProducerName checks which producer supplies PrefixCacheMatchInfo when a
// consumer leaves prefixMatchInfoProducerName out. The configs do not list the
// inflight-load-producer, so the EPP creates it without parameters.
func TestOmittedPrefixProducerName(t *testing.T) {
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
  parameters: {%s}
- type: prefix-cache-affinity-filter
- type: token-load-scorer
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: prefix-cache-affinity-filter
  - pluginRef: prefix-cache-scorer
  - pluginRef: token-load-scorer
`
	const approx = "approx-prefix-cache-producer"
	tests := []struct {
		name         string
		producers    string
		scorerParams string
		wantScorer   string
		wantOthers   string
	}{
		{name: "lone_precise", producers: "- {type: precise-prefix-cache-producer, name: kv-index}", wantScorer: "kv-index", wantOthers: "kv-index"},
		{name: "explicit_approx_beside_precise", producers: "- {type: precise-prefix-cache-producer, name: kv-index}",
			scorerParams: "prefixMatchInfoProducerName: " + approx, wantScorer: approx, wantOthers: "kv-index"},
		{name: "two_precise", producers: "- {type: precise-prefix-cache-producer, name: prefill-index}\n- {type: precise-prefix-cache-producer, name: decode-index}",
			wantScorer: approx, wantOthers: approx},
		{name: "precise_and_renamed_approx", producers: "- {type: precise-prefix-cache-producer}\n- {type: approx-prefix-cache-producer, name: cpu-tier}",
			wantScorer: approx, wantOthers: approx},
		{name: "renamed_approx", producers: "- {type: approx-prefix-cache-producer, name: cpu-tier}", wantScorer: approx, wantOthers: approx},
		{name: "lone_burst", producers: "- {type: burst-prefix-cache-producer}", wantScorer: approx, wantOthers: approx},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			text := fmt.Sprintf(config, tt.producers, tt.scorerParams)
			validateConfigText(t, text)

			opts := runserver.NewOptions()
			opts.ConfigText = text
			opts.PoolName = "epp"
			opts.AllowExperimentalPlugins = true
			eng, err := engine.New(t.Context(), opts.Config)
			require.NoError(t, err)

			handle := eng.PluginHandle()
			require.Equal(t, []string{tt.wantScorer}, prefixProducersRead(handle.Plugin("prefix-cache-scorer")))
			require.Equal(t, []string{tt.wantOthers}, prefixProducersRead(handle.Plugin("prefix-cache-affinity-filter")))
			require.Equal(t, []string{tt.wantOthers}, prefixProducersRead(handle.Plugin("inflight-load-producer")))
			require.Equal(t, tt.wantScorer == approx, handle.Plugin(approx) != nil, "auto-created approximate producer")
		})
	}
}

// prefixProducersRead returns the names of the producers p consumes PrefixCacheMatchInfo from.
func prefixProducersRead(p fwkplugin.Plugin) []string {
	deps := p.(fwkplugin.ConsumerPlugin).Consumes()
	var names []string
	for _, keys := range []map[fwkplugin.DataKey]any{deps.Required, deps.Optional} {
		for key, witness := range keys {
			if _, ok := witness.(attrprefix.PrefixCacheMatchInfo); ok {
				_, name, _ := strings.Cut(key.String(), "/")
				names = append(names, name)
			}
		}
	}
	return names
}
