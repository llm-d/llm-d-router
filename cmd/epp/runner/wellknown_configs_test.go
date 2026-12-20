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

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

// validateConfigText runs the in-process EPP runner config validation path
// (phase-one parse, plugin instantiation, auto-created producers, dependency
// ordering, and data-layer wiring) without starting envtest or any network servers.
func validateConfigText(t *testing.T, configText string) {
	t.Helper()

	ctx := t.Context()
	opts := runserver.NewOptions()
	opts.ConfigText = configText
	opts.PoolName = "epp"
	opts.ValidateConfig = true
	opts.AllowExperimentalPlugins = true

	r := NewRunner()
	rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
	require.NoError(t, err)
	require.NoError(t, r.validateConfig(ctx, opts, rawConfig))
}

// wellKnownConfigs are configs in the llm-d well-lit path guides.
// precise-prefix-cache-aware config is not included because it requires a tokenizer.
// Failed tests indicate EPP regression, or that the config needs to be updated.
var wellKnownConfigs = []struct {
	name            string
	yaml            string
	expectedPlugins []configapiv1.PluginSpec
}{
	{
		name: "optimized_baseline",
		yaml: `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: queue-scorer
- type: kv-cache-utilization-scorer
- type: prefix-cache-scorer
- type: no-hit-lru-scorer
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: queue-scorer
    weight: 2
  - pluginRef: kv-cache-utilization-scorer
    weight: 2
  - pluginRef: prefix-cache-scorer
    weight: 3
  - pluginRef: no-hit-lru-scorer
    weight: 2
`,
		expectedPlugins: []configapiv1.PluginSpec{
			{Name: "queue-scorer", Type: "queue-scorer"},
			{Name: "kv-cache-utilization-scorer", Type: "kv-cache-utilization-scorer"},
			{Name: "no-hit-lru-scorer", Type: "no-hit-lru-scorer"},
			{Name: "prefix-cache-scorer", Type: "prefix-cache-scorer"},
			// The producer is auto created because the prefix-cache-scorer consumes its data.
			{Name: "approx-prefix-cache-producer", Type: "approx-prefix-cache-producer"},
			// Auto created transitively: the approx producer consumes TokenizedPrompt.
			{Name: "token-producer", Type: "token-producer"},
		},
	},
	{
		name: "tiered_prefix_cache_cpu",
		yaml: `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: token-producer
- type: approx-prefix-cache-producer
  name: cpu-prefix-cache-producer
  parameters:
    autoTune: false
    lruCapacityPerServer: 1000
- type: queue-scorer
- type: kv-cache-utilization-scorer
- type: prefix-cache-scorer
  name: gpu-prefix-cache-scorer
- type: prefix-cache-scorer
  name: cpu-prefix-cache-scorer
  parameters:
    prefixMatchInfoProducerName: cpu-prefix-cache-producer
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: queue-scorer
    weight: 2
  - pluginRef: kv-cache-utilization-scorer
    weight: 2.0
  - pluginRef: gpu-prefix-cache-scorer
    weight: 1.0
  - pluginRef: cpu-prefix-cache-scorer
    weight: 1.0
`,
		expectedPlugins: []configapiv1.PluginSpec{
			{Name: "token-producer", Type: "token-producer"},
			{Name: "approx-prefix-cache-producer", Type: "approx-prefix-cache-producer"}, // this one is auto configured.
			{Name: "cpu-prefix-cache-producer", Type: "approx-prefix-cache-producer"},    // this one is configured manually.
			{Name: "queue-scorer", Type: "queue-scorer"},
			{Name: "kv-cache-utilization-scorer", Type: "kv-cache-utilization-scorer"},
			{Name: "gpu-prefix-cache-scorer", Type: "prefix-cache-scorer"},
			{Name: "cpu-prefix-cache-scorer", Type: "prefix-cache-scorer"},
		},
	},
	{
		name: "pd_disaggregation",
		yaml: `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: disagg-profile-handler
  parameters:
    deciders:
      prefill: always-disagg-pd-decider
- type: always-disagg-pd-decider
- type: prefill-filter
- type: decode-filter
- type: prefix-cache-scorer
- type: queue-scorer
- type: kv-cache-utilization-scorer
- type: active-request-scorer
- type: max-score-picker
schedulingProfiles:
- name: prefill
  plugins:
  - pluginRef: prefill-filter
  - pluginRef: prefix-cache-scorer
    weight: 3
  - pluginRef: queue-scorer
    weight: 2
  - pluginRef: kv-cache-utilization-scorer
    weight: 2
  - pluginRef: max-score-picker
- name: decode
  plugins:
  - pluginRef: decode-filter
  - pluginRef: active-request-scorer
    weight: 2
  - pluginRef: prefix-cache-scorer
    weight: 3
  - pluginRef: max-score-picker
`,
		expectedPlugins: []configapiv1.PluginSpec{
			{Name: "always-disagg-pd-decider", Type: "always-disagg-pd-decider"},
			{Name: "disagg-profile-handler", Type: "disagg-profile-handler"},
			{Name: "prefill-filter", Type: "prefill-filter"},
			{Name: "decode-filter", Type: "decode-filter"},
			{Name: "prefix-cache-scorer", Type: "prefix-cache-scorer"},
			// The producer is auto created because the prefix-cache-scorer consumes its data.
			{Name: "approx-prefix-cache-producer", Type: "approx-prefix-cache-producer"},
			// Auto created transitively: the approx producer consumes TokenizedPrompt.
			{Name: "token-producer", Type: "token-producer"},
			{Name: "queue-scorer", Type: "queue-scorer"},
			{Name: "kv-cache-utilization-scorer", Type: "kv-cache-utilization-scorer"},
			{Name: "active-request-scorer", Type: "active-request-scorer"},
			{Name: "max-score-picker", Type: "max-score-picker"},
		},
	},
	{
		name: "wide_ep_lws",
		yaml: `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: disagg-profile-handler
  parameters:
    deciders:
      prefill: always-disagg-pd-decider
- type: always-disagg-pd-decider
- type: prefill-filter
- type: decode-filter
- type: prefix-cache-scorer
- type: queue-scorer
- type: kv-cache-utilization-scorer
- type: active-request-scorer
- type: max-score-picker
schedulingProfiles:
- name: prefill
  plugins:
  - pluginRef: prefill-filter
  - pluginRef: prefix-cache-scorer
    weight: 3
  - pluginRef: queue-scorer
    weight: 2
  - pluginRef: kv-cache-utilization-scorer
    weight: 2
  - pluginRef: max-score-picker
- name: decode
  plugins:
  - pluginRef: decode-filter
  - pluginRef: active-request-scorer
    weight: 2
  - pluginRef: prefix-cache-scorer
  - pluginRef: max-score-picker
`,
		expectedPlugins: []configapiv1.PluginSpec{
			{Name: "always-disagg-pd-decider", Type: "always-disagg-pd-decider"},
			{Name: "disagg-profile-handler", Type: "disagg-profile-handler"},
			{Name: "prefill-filter", Type: "prefill-filter"},
			{Name: "decode-filter", Type: "decode-filter"},
			{Name: "prefix-cache-scorer", Type: "prefix-cache-scorer"},
			// The producer is auto created because the prefix-cache-scorer consumes its data.
			{Name: "approx-prefix-cache-producer", Type: "approx-prefix-cache-producer"},
			// Auto created transitively: the approx producer consumes TokenizedPrompt.
			{Name: "token-producer", Type: "token-producer"},
			{Name: "queue-scorer", Type: "queue-scorer"},
			{Name: "kv-cache-utilization-scorer", Type: "kv-cache-utilization-scorer"},
			{Name: "active-request-scorer", Type: "active-request-scorer"},
			{Name: "max-score-picker", Type: "max-score-picker"},
		},
	},
	{
		name: "wide_ep_lws_experimental_dp_aware",
		yaml: `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: token-producer
- type: prefix-based-pd-decider
- type: prefill-filter
- type: decode-filter
- type: prefix-cache-scorer
- type: active-request-scorer
- type: queue-scorer
- type: disagg-profile-handler
  parameters:
    deciders:
      prefill: prefix-based-pd-decider
schedulingProfiles:
- name: prefill
  plugins:
  - pluginRef: prefill-filter
  - pluginRef: prefix-cache-scorer
    weight: 3
  - pluginRef: active-request-scorer
    weight: 2
  - pluginRef: queue-scorer
    weight: 2
- name: decode
  plugins:
  - pluginRef: decode-filter
  - pluginRef: active-request-scorer
    weight: 1
  - pluginRef: queue-scorer
    weight: 1
`,
		expectedPlugins: []configapiv1.PluginSpec{
			{Name: "token-producer", Type: "token-producer"},
			{Name: "prefill-filter", Type: "prefill-filter"},
			{Name: "decode-filter", Type: "decode-filter"},
			{Name: "prefix-cache-scorer", Type: "prefix-cache-scorer"},
			// The producer is auto created because the prefix-cache-scorer consumes its data.
			{Name: "approx-prefix-cache-producer", Type: "approx-prefix-cache-producer"},
			{Name: "active-request-scorer", Type: "active-request-scorer"},
			{Name: "queue-scorer", Type: "queue-scorer"},
			{Name: "disagg-profile-handler", Type: "disagg-profile-handler"},
		},
	},
	{
		name: "flow_control",
		yaml: `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
- flowControl
plugins:
- type: queue-scorer
- type: kv-cache-utilization-scorer
- type: prefix-cache-scorer
- type: round-robin-fairness-policy
- type: fcfs-ordering-policy
- type: concurrency-detector
  parameters:
    maxConcurrency: 132
    concurrencyMode: requests
    headroom: 0.0
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: queue-scorer
    weight: 2
  - pluginRef: kv-cache-utilization-scorer
    weight: 2
  - pluginRef: prefix-cache-scorer
    weight: 3
flowControl:
  saturationDetector:
    pluginRef: concurrency-detector
  maxBytes: "10Gi"
  maxRequests: "1k"
  defaultRequestTTL: "60s"
  priorityBands:
  - priority: 100
    maxRequests: "500"
    fairnessPolicyRef: round-robin-fairness-policy
    orderingPolicyRef: fcfs-ordering-policy
  - priority: 0
    maxRequests: "200"
    fairnessPolicyRef: round-robin-fairness-policy
    orderingPolicyRef: fcfs-ordering-policy
  - priority: -10
    maxRequests: "50"
    fairnessPolicyRef: round-robin-fairness-policy
    orderingPolicyRef: fcfs-ordering-policy
`,
		expectedPlugins: []configapiv1.PluginSpec{
			{Name: "queue-scorer", Type: "queue-scorer"},
			{Name: "kv-cache-utilization-scorer", Type: "kv-cache-utilization-scorer"},
			{Name: "prefix-cache-scorer", Type: "prefix-cache-scorer"},
			// The producer is auto created because the prefix-cache-scorer consumes its data.
			{Name: "approx-prefix-cache-producer", Type: "approx-prefix-cache-producer"},
			// Auto created transitively: the approx producer consumes TokenizedPrompt.
			{Name: "token-producer", Type: "token-producer"},
			{Name: "round-robin-fairness-policy", Type: "round-robin-fairness-policy"},
			{Name: "fcfs-ordering-policy", Type: "fcfs-ordering-policy"},
			{Name: "concurrency-detector", Type: "concurrency-detector"},
		},
	},
	{
		name: "predicted_latency_slo",
		yaml: `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: queue-scorer
- type: kv-cache-utilization-scorer
- type: prefix-cache-scorer
- type: metrics-data-source
  parameters:
    insecureSkipVerify: true
    path: /metrics
    scheme: http
- type: core-metrics-extractor
- type: predicted-latency-producer
  parameters:
    streamingMode: true
- type: prefix-cache-affinity-filter
  name: strict-affinity-filter
  parameters:
    affinityThreshold: 0.99
- type: prefix-cache-affinity-filter
  name: loose-affinity-filter
  parameters:
    affinityThreshold: 0.8
- type: latency-scorer
- type: weighted-random-picker
- type: slo-headroom-tier-filter
- type: latency-slo-admitter
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: strict-affinity-filter
  - pluginRef: slo-headroom-tier-filter
  - pluginRef: loose-affinity-filter
  - pluginRef: latency-scorer
  - pluginRef: weighted-random-picker
`,
		expectedPlugins: []configapiv1.PluginSpec{
			{Name: "queue-scorer", Type: "queue-scorer"},
			{Name: "kv-cache-utilization-scorer", Type: "kv-cache-utilization-scorer"},
			{Name: "prefix-cache-scorer", Type: "prefix-cache-scorer"},
			// The producer is auto created because the prefix-cache-scorer consumes its data.
			{Name: "approx-prefix-cache-producer", Type: "approx-prefix-cache-producer"},
			// Auto created transitively: the approx producer consumes TokenizedPrompt.
			{Name: "token-producer", Type: "token-producer"},
			{Name: "metrics-data-source", Type: "metrics-data-source"},
			{Name: "core-metrics-extractor", Type: "core-metrics-extractor"},
			{Name: "predicted-latency-producer", Type: "predicted-latency-producer"},
			{Name: "strict-affinity-filter", Type: "prefix-cache-affinity-filter"},
			{Name: "loose-affinity-filter", Type: "prefix-cache-affinity-filter"},
			{Name: "latency-scorer", Type: "latency-scorer"},
			{Name: "weighted-random-picker", Type: "weighted-random-picker"},
			{Name: "slo-headroom-tier-filter", Type: "slo-headroom-tier-filter"},
			{Name: "latency-slo-admitter", Type: "latency-slo-admitter"},
		},
	},
	{
		name: "payload_agnostic",
		yaml: `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: passthrough-parser
- type: active-request-scorer
- type: session-affinity-scorer
requestHandler:
  parsers:
  - pluginRef: passthrough-parser
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: active-request-scorer
    weight: 1
  - pluginRef: session-affinity-scorer
    weight: 1
`,
		expectedPlugins: []configapiv1.PluginSpec{
			{Name: "passthrough-parser", Type: "passthrough-parser"},
			{Name: "active-request-scorer", Type: "active-request-scorer"},
			{Name: "session-affinity-scorer", Type: "session-affinity-scorer"},
		},
	},
}

func TestWellKnownConfigs(t *testing.T) {
	for _, tc := range wellKnownConfigs {
		t.Run(tc.name, func(t *testing.T) {
			validateConfigText(t, tc.yaml)

			opts := runserver.NewOptions()
			opts.ConfigText = tc.yaml
			opts.PoolName = "epp"
			opts.AllowExperimentalPlugins = true
			eng, err := engine.New(t.Context(), opts.Config)
			require.NoError(t, err)

			handle := eng.PluginHandle()
			t.Logf("All plugins: %v", handle.GetAllPluginsWithNames())
			// Validate that the expected plugins exist in handle.
			for _, expectedPlugin := range tc.expectedPlugins {
				p := handle.Plugin(expectedPlugin.Name)
				if p == nil {
					t.Errorf("Expected plugin %q of type %q was not instantiated", expectedPlugin.Name, expectedPlugin.Type)
					continue
				}
				if p.TypedName().Name != expectedPlugin.Name {
					t.Errorf("Plugin %q has unexpected name: got %q, want %q", expectedPlugin.Name, p.TypedName().Name, expectedPlugin.Name)
					continue
				}
				if p.TypedName().Type != expectedPlugin.Type {
					t.Errorf("Plugin %q has unexpected type: got %q, want %q", expectedPlugin.Name, p.TypedName().Type, expectedPlugin.Type)
					continue
				}
			}
		})
	}
}
