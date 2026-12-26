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

	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

func TestPredictiveAutoscaleConfigRequiresExperimentalFlag(t *testing.T) {
	const cfgYAML = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
- flowControl
plugins:
- type: approx-prefix-cache-producer
- type: inflight-load-producer
- type: predictive-autoscaler-producer
  parameters:
    poolName: test-autoscale-pool
    mode: colocated
    evaluationInterval: 5s
    demandWindow: 20s
    persistenceDuration: 65s
    minReplicas: 1
    maxReplicas: 8
    targetTTFTSeconds: 2.0
    targetTPOTSeconds: 0.08
    initialEta: 0.80
    peakPrefillThroughput: 12000
    maxNumSeqs: 64
    kvCacheTokenBudget: 65536
- type: prefix-cache-affinity-filter
  parameters:
    peakPrefillThroughput: 12000
    maxTTFTPenaltyMs: 14000
- type: token-load-scorer
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: prefix-cache-affinity-filter
  - pluginRef: token-load-scorer
`
	for _, tc := range []struct {
		name                     string
		allowExperimentalPlugins bool
		wantErr                  bool
	}{
		{
			name:                     "rejected_without_experimental_flag",
			allowExperimentalPlugins: false,
			wantErr:                  true,
		},
		{
			name:                     "allowed_with_experimental_flag",
			allowExperimentalPlugins: true,
			wantErr:                  false,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()

			opts := runserver.NewOptions()
			opts.ConfigText = cfgYAML
			opts.PoolName = "test-autoscale-pool"
			opts.AllowExperimentalPlugins = tc.allowExperimentalPlugins

			r := NewRunner()
			rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
			require.NoError(t, err)

			ds := datastore.NewDatastore(ctx, r.setupMetricsCollection(opts))
			eppConfig, err := r.parseConfigurationPhaseTwo(ctx, rawConfig, ds, opts.RefreshMetricsInterval)
			require.NoError(t, err)
			require.NotNil(t, eppConfig)

			err = fwkplugin.ValidatePluginStability(r.PluginHandle, opts.AllowExperimentalPlugins)
			if tc.wantErr {
				require.Error(t, err)
				require.ErrorContains(t, err, "predictive-autoscaler-producer")
			} else {
				require.NoError(t, err)
			}
		})
	}
}
