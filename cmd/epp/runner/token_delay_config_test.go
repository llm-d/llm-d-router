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
	"time"

	"github.com/stretchr/testify/require"

	reqdataprodprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/approximateprefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/tokendelay"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

// TestTokenDelayScorerConfigLoads verifies that every EndpointPickerConfig
// documented in tokendelay/README.md passes full validateConfig checks under
// strict YAML decoding, configures the data layer and required producers
// including prefix-cache matching, leaves the scheduling profile without an
// auto-injected saturation filter, sets flowControl.defaultRequestTTL, and
// enforces --allow-experimental-plugins.
func TestTokenDelayScorerConfigLoads(t *testing.T) {
	tests := []struct {
		name       string
		configText string
	}{
		{
			name: "quick_start_homogeneous",
			configText: `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
  - flowControl
plugins:
  - type: approx-prefix-cache-producer
  - type: token-delay-scorer
    name: token-delay
  - type: utilization-detector
    name: pool-utilization
  # Single-child wrapper keeps flowControl active without auto-injecting a scheduling Filter.
  - type: max-saturation-detector
    name: pool-saturation
    parameters:
      detectors: [pool-utilization]
flowControl:
  defaultRequestTTL: 20s
  saturationDetector:
    pluginRef: pool-saturation
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: token-delay
        weight: 1
`,
		},
		{
			name: "heterogeneous_and_tight_slot",
			configText: `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
  - flowControl
plugins:
  - type: approx-prefix-cache-producer
  - type: token-delay-scorer
    name: token-delay
    parameters:
      maxNumSeqs: 16
      peakPrefillThroughputLabel: cloud.google.com/gke-accelerator
      # Example prefill tokens/s; only the relative ratio matters.
      peakPrefillThroughputByLabel:
        nvidia-tesla-a100: 13031
        nvidia-h100-80gb: 37832
  - type: utilization-detector
    name: pool-utilization
  # Single-child wrapper keeps flowControl active without auto-injecting a scheduling Filter.
  - type: max-saturation-detector
    name: pool-saturation
    parameters:
      detectors: [pool-utilization]
flowControl:
  defaultRequestTTL: 20s
  saturationDetector:
    pluginRef: pool-saturation
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: token-delay
        weight: 1
`,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()

			opts := runserver.NewOptions()
			opts.ConfigText = tc.configText
			opts.PoolName = "token-delay-config-pool"
			opts.ValidateConfig = true
			opts.AllowExperimentalPlugins = true

			r := NewRunner()
			rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
			require.NoError(t, err)
			require.NotNil(t, rawConfig.FlowControl)
			require.NotNil(t, rawConfig.FlowControl.DefaultRequestTTL)
			require.Equal(t, 20*time.Second, rawConfig.FlowControl.DefaultRequestTTL.Duration)

			require.NoError(t, r.validateConfig(ctx, opts, rawConfig))
			require.NotNil(t, r.schedulerConfig)
			require.Contains(t, r.schedulerConfig.String(), "Filters: []")

			p := r.PluginHandle.Plugin("token-delay")
			require.NotNil(t, p)
			require.Equal(t, tokendelay.TokenDelayScorerType, p.TypedName().Type)

			for _, producerType := range []string{
				reqdataprodprefix.ApproxPrefixCachePluginType,
				inflightload.InFlightLoadProducerType,
				tokenizer.PluginType,
			} {
				var count int
				for _, plugin := range r.PluginHandle.GetAllPlugins() {
					if plugin.TypedName().Type == producerType {
						count++
					}
				}
				require.Equal(t, 1, count, "expected exactly one producer plugin of type %q", producerType)
			}

			optsDisabled := runserver.NewOptions()
			optsDisabled.ConfigText = tc.configText
			optsDisabled.PoolName = "token-delay-config-pool"
			optsDisabled.ValidateConfig = true
			optsDisabled.AllowExperimentalPlugins = false

			rDisabled := NewRunner()
			rawDisabled, err := rDisabled.parseConfigurationPhaseOne(ctx, optsDisabled)
			require.NoError(t, err)
			err = rDisabled.validateConfig(ctx, optsDisabled, rawDisabled)
			require.Error(t, err)
			require.Contains(t, err.Error(), tokendelay.TokenDelayScorerType)
		})
	}
}
