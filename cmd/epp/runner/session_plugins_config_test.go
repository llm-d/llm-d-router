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

	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/require"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	approxprefixconstants "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/approximateprefix/constants"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/sessionstate"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

// TestSessionPluginCombinationsStart starts the EPP with the plugins that read
// session state beside the prefix and load producers that session-state-producer
// joins with.
func TestSessionPluginCombinationsStart(t *testing.T) {
	const header = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
- flowControl
plugins:
- type: token-producer
  parameters:
    modelName: test-model
    vllm:
      url: http://localhost:9999
- type: agent-identity
`
	const (
		approx         = approxprefixconstants.ApproxPrefixCachePluginType
		defaultProfile = `
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: prefix-cache-scorer
`
		thunderProfile = defaultProfile + `  - pluginRef: thunder-agent
`
		thunderFlowControl = `flowControl:
  saturationDetector:
    pluginRef: thunder-agent
  defaultPriorityBand:
    fairnessPolicyRef: thunder-agent
`
	)
	for _, tt := range []struct {
		name         string
		config       string
		wantProducer string
	}{
		{
			name: "turn_priority_with_auto_created_prefix_producer",
			config: `- type: session-state-producer
- type: program-aware-fairness
  parameters: {strategy: turn-priority}
- type: prefix-cache-scorer` + defaultProfile + `flowControl:
  defaultPriorityBand:
    fairnessPolicyRef: program-aware-fairness
`,
			wantProducer: approx,
		},
		{
			name: "thunder_agent_with_auto_created_producers",
			config: `- type: thunder-agent
- type: prefix-cache-scorer` + thunderProfile + thunderFlowControl,
			wantProducer: approx,
		},
		{
			name: "thunder_agent_with_lone_precise",
			config: `- type: thunder-agent
- {type: precise-prefix-cache-producer, name: kv-index}
- type: prefix-cache-scorer
  parameters: {prefixMatchInfoProducerName: kv-index}` + thunderProfile + thunderFlowControl,
			wantProducer: "kv-index",
		},
		{
			name: "all_session_plugins_with_approx_and_precise",
			config: `- type: session-state-producer
  parameters: {prefixProducerName: kv-index}
- type: thunder-agent
- type: program-aware-fairness
  parameters: {strategy: turn-priority}
- type: inflight-load-producer
- type: approx-prefix-cache-producer
- {type: precise-prefix-cache-producer, name: kv-index}
- type: prefix-cache-scorer
- type: token-load-scorer` + thunderProfile + `  - pluginRef: token-load-scorer
` + thunderFlowControl + `  priorityBands:
  - priority: 10
    fairnessPolicyRef: program-aware-fairness
`,
			wantProducer: "kv-index",
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			// The plugins reject a second registration of their metrics.
			registry := ctrlmetrics.Registry
			ctrlmetrics.Registry = prometheus.NewRegistry()
			t.Cleanup(func() { ctrlmetrics.Registry = registry })

			opts := runserver.NewOptions()
			opts.ConfigText = header + tt.config
			opts.PoolName = "epp"
			opts.AllowExperimentalPlugins = true
			eng, err := engine.New(t.Context(), opts.Config)
			require.NoError(t, err)

			handle := eng.PluginHandle()
			sessions := handle.Plugin(sessionstate.SessionStateProducerType)
			require.NotNil(t, sessions)

			keys := sessions.(fwkplugin.ConsumerPlugin).Consumes().OptionalInPreRequest
			require.Len(t, keys, 1)
			for key := range keys {
				require.Equal(t, []string{tt.wantProducer}, producersOf(handle, key))
			}
		})
	}
}
