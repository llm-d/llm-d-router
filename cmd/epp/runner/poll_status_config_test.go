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
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

// TestPollStatusDeclaredForConfiguredSources verifies the production config
// path declares the PollStatus of the polling sources in the data layer
// configuration, here the default metrics data source.
func TestPollStatusDeclaredForConfiguredSources(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	opts := runserver.NewOptions()
	opts.ConfigText = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
`
	opts.PoolName = "poll-status-test-pool"

	r := NewRunner()
	rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
	require.NoError(t, err)

	ds := datastore.NewDatastore(ctx, r.setupMetricsCollection(opts))
	_, err = r.parseConfigurationPhaseTwo(ctx, rawConfig, ds, opts.RefreshMetricsInterval)
	require.NoError(t, err)

	want := datalayer.NewPollStatusProducer(nil).TypedName().Name
	producer, ok := r.PluginHandle.Plugin(want).(fwkplugin.ProducerPlugin)
	require.True(t, ok, "the poll status producer is registered on the plugin handle")
	assert.Equal(t, map[fwkplugin.DataKey]any{fwkdl.PollStatusDataKey(sourcemetrics.MetricsDataSourceType): &fwkdl.PollStatus{}},
		producer.Produces())
}

// TestHealthDataSourceConfigLoad loads the documented health-data-source and
// endpoint-health-filter configuration through the production config path.
func TestHealthDataSourceConfigLoad(t *testing.T) {
	const plugins = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: health-data-source
  name: health
  parameters:
    path: /health
    interval: 2s
- type: endpoint-health-filter
  parameters:
    pollSource: health
- type: max-score-picker
- type: single-profile-handler
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: endpoint-health-filter
  - pluginRef: max-score-picker
`
	const withSource = plugins + `dataLayer:
  sources:
  - pluginRef: health
`
	// The source alone, so the stability error names it.
	const sourceOnly = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: health-data-source
  name: health
- type: max-score-picker
- type: single-profile-handler
dataLayer:
  sources:
  - pluginRef: health
`
	// The filter alone on the default metrics data source. It is Beta, so it
	// loads without --allow-experimental-plugins.
	const filterOnly = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: endpoint-health-filter
- type: max-score-picker
- type: single-profile-handler
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: endpoint-health-filter
  - pluginRef: max-score-picker
`
	for name, tc := range map[string]struct {
		config            string
		allowExperimental bool
		wantPollSource    string
		wantErr           string
	}{
		"loads":                  {config: withSource, allowExperimental: true, wantPollSource: "health"},
		"beta filter loads":      {config: filterOnly, wantPollSource: sourcemetrics.MetricsDataSourceType},
		"alpha plugins disabled": {config: sourceOnly, wantErr: "(type: 'health-data-source') has Alpha stability"},
		"source not listed": {config: plugins, allowExperimental: true,
			wantErr: "no default producer found for missing data key poll-status/health"},
	} {
		t.Run(name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			opts := runserver.NewOptions()
			opts.ConfigText = tc.config
			opts.PoolName = "poll-status-test-pool"
			opts.AllowExperimentalPlugins = tc.allowExperimental

			r := NewRunner()
			rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
			if err == nil {
				ds := datastore.NewDatastore(ctx, r.setupMetricsCollection(opts))
				_, err = r.parseConfigurationPhaseTwo(ctx, rawConfig, ds, opts.RefreshMetricsInterval)
			}
			if err == nil {
				err = fwkplugin.ValidatePluginStability(r.PluginHandle, opts.AllowExperimentalPlugins)
			}
			if tc.wantErr != "" {
				require.ErrorContains(t, err, tc.wantErr)
				return
			}
			require.NoError(t, err)

			want := datalayer.NewPollStatusProducer(nil).TypedName().Name
			producer, ok := r.PluginHandle.Plugin(want).(fwkplugin.ProducerPlugin)
			require.True(t, ok, "the poll status producer is registered on the plugin handle")
			assert.Contains(t, producer.Produces(), fwkdl.PollStatusDataKey(tc.wantPollSource))
		})
	}
}
