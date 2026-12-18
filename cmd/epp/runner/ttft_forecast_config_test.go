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
	"context"
	"fmt"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

// TestTTFTForecastConfigLoad drives the wiring documented in the
// ttft-forecast-scorer README through both config phases. Without the
// extractor the scorer's required forecast attribute has no producer.
func TestTTFTForecastConfigLoad(t *testing.T) {
	tests := []struct {
		name          string
		withExtractor bool
		wantErr       error
	}{
		{name: "full config loads", withExtractor: true},
		{name: "missing forecast extractor fails at load", withExtractor: false, wantErr: datalayer.ErrNoDefaultProducer},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			opts := runserver.NewOptions()
			opts.ConfigText = ttftForecastConfig(tt.withExtractor)
			opts.PoolName = "forecast-config-pool"
			opts.PoolNamespace = "forecast-config-ns"
			opts.AllowExperimentalPlugins = true

			r := NewRunner()
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
			require.NoError(t, err)

			ds := datastore.NewDatastore(ctx, r.setupMetricsCollection(opts))
			_, err = r.parseConfigurationPhaseTwo(ctx, rawConfig, ds, opts.RefreshMetricsInterval)
			if tt.wantErr != nil {
				require.ErrorIs(t, err, tt.wantErr)
				return
			}
			require.NoError(t, err)

			for name, wantType := range map[string]string{
				"ttft-forecast":        "ttft-forecast-extractor",
				"ttft-forecast-scorer": "ttft-forecast-scorer",
			} {
				p := r.PluginHandle.Plugin(name)
				require.NotNil(t, p, "plugin %q must resolve", name)
				require.Equal(t, wantType, p.TypedName().Type, "plugin %q resolved to the wrong type", name)
			}
		})
	}
}

func ttftForecastConfig(withExtractor bool) string {
	var extractorPlugin, extractorBinding string
	if withExtractor {
		extractorPlugin = "  - type: ttft-forecast-extractor\n    name: ttft-forecast\n"
		extractorBinding = "        - pluginRef: ttft-forecast\n"
	}
	return fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - type: metrics-data-source
    name: metrics-source
  - type: core-metrics-extractor
    name: core-metrics
%s  - type: approx-prefix-cache-producer
    name: prefix-producer
  - type: ttft-forecast-scorer
    name: ttft-forecast-scorer
    parameters:
      prefixMatchInfoProducerName: prefix-producer
  - type: max-score-picker
    name: max-score
  - type: single-profile-handler
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: ttft-forecast-scorer
        weight: 1
      - pluginRef: max-score
dataLayer:
  sources:
    - pluginRef: metrics-source
      extractors:
        - pluginRef: core-metrics
%s`, extractorPlugin, extractorBinding)
}
