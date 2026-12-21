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

package engine

import (
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/labels"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

func TestDefaultConfigAndValidate(t *testing.T) {
	cfg := DefaultConfig()
	require.NoError(t, cfg.Validate())
	assert.Equal(t, routing.InferencePoolAPIGroup, cfg.PoolGroup)
	assert.Equal(t, MinRefreshMetricsInterval, cfg.RefreshMetricsInterval)
	assert.Equal(t, 5*time.Second, cfg.RefreshPrometheusMetricsInterval)
	assert.Equal(t, 2*time.Second, cfg.MetricsStalenessThreshold)
	assert.Equal(t, fwkplugin.DefaultStalenessThreshold, cfg.PluginStateStalenessThreshold)
	assert.Equal(t, metricsutil.DefaultFairnessIDLabelLimit, cfg.FairnessIDMetricLabelLimit)
	assert.True(t, cfg.EnableRequestIDResponseHeader, "the resolved request ID returns to the client by default")
	assert.False(t, cfg.EnableTraceparentResponseHeader, "trace IDs stay inside the cluster by default")
	assert.Positive(t, cfg.RequestBodyMemoryLimit)
	assert.LessOrEqual(t, int64(cfg.MaxRequestBodySize), cfg.RequestBodyMemoryLimit)

	t.Run("clamps_low_refresh_metrics_interval", func(t *testing.T) {
		c := DefaultConfig()
		c.RefreshMetricsInterval = time.Millisecond
		require.NoError(t, c.Validate())
		assert.Equal(t, MinRefreshMetricsInterval, c.RefreshMetricsInterval)
	})

	for _, tc := range []struct {
		name   string
		mutate func(*Config)
		want   string
	}{
		{
			name: "conflicting_config_sources",
			mutate: func(c *Config) {
				c.ConfigFile = "/tmp/a.yaml"
				c.ConfigText = "apiVersion: llm-d.ai/v1"
			},
			want: "config-file",
		},
		{
			name:   "watch_without_config_file",
			mutate: func(c *Config) { c.WatchConfigFile = true },
			want:   "watch-config-file",
		},
		{
			name: "endpoint_selector_invalid_port",
			mutate: func(c *Config) {
				c.EndpointSelector = labels.Everything()
				c.EndpointTargetPorts = []int{0}
			},
			want: "invalid port number 0",
		},
		{
			name:   "non_positive_prometheus_refresh",
			mutate: func(c *Config) { c.RefreshPrometheusMetricsInterval = 0 },
			want:   "refresh-prometheus-metrics-interval",
		},
		{
			name:   "negative_max_request_body_size",
			mutate: func(c *Config) { c.MaxRequestBodySize = -1 },
			want:   "max-request-body-size",
		},
		{
			name:   "non_positive_body_memory_limit",
			mutate: func(c *Config) { c.RequestBodyMemoryLimit = 0 },
			want:   "request-body-memory-limit",
		},
		{
			name: "max_body_exceeds_memory_limit",
			mutate: func(c *Config) {
				c.RequestBodyMemoryLimit = 1024
				c.MaxRequestBodySize = 2048
			},
			want: "must not exceed request-body-memory-limit",
		},
		{
			name:   "negative_fairness_id_limit",
			mutate: func(c *Config) { c.FairnessIDMetricLabelLimit = -1 },
			want:   "fairness-id-metric-label-limit",
		},
		{
			name:   "non_positive_plugin_state_staleness",
			mutate: func(c *Config) { c.PluginStateStalenessThreshold = 0 },
			want:   "plugin-state-staleness-threshold",
		},
		{
			name:   "unsupported_pool_group",
			mutate: func(c *Config) { c.PoolGroup = "example.com" },
			want:   "pool-group",
		},
		{
			name:   "non_positive_metrics_staleness",
			mutate: func(c *Config) { c.MetricsStalenessThreshold = 0 },
			want:   "metrics-staleness-threshold",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := DefaultConfig()
			tc.mutate(&c)
			require.ErrorContains(t, c.Validate(), tc.want)
		})
	}
}

type testPluginStateData struct{}

func (testPluginStateData) Clone() fwkplugin.StateData { return testPluginStateData{} }

func TestNew_AppliesProcessSettings(t *testing.T) {
	t.Cleanup(func() {
		fwkplugin.SetDefaultStalenessThreshold(fwkplugin.DefaultStalenessThreshold)
		metricsutil.SetFairnessIDLabelLimit(metricsutil.DefaultFairnessIDLabelLimit)
	})

	ctx := t.Context()
	cfg := DefaultConfig()
	cfg.ConfigText = minimalConfigYAML
	cfg.PoolName = "epp"
	cfg.PluginStateStalenessThreshold = 15 * time.Millisecond
	cfg.FairnessIDMetricLabelLimit = 1

	_, err := New(ctx, cfg, WithLogger(logr.Discard()))
	require.NoError(t, err)

	// FairnessIDMetricLabelLimit=1 admits one non-default ID and overflows the second.
	assert.Equal(t, "tenant-a", metricsutil.BoundFairnessID("tenant-a"))
	assert.Equal(t, metricsutil.OverflowValue, metricsutil.BoundFairnessID("tenant-b"))

	// PluginStateStalenessThreshold=15ms reaps inactive PluginState entries.
	// Poll slower than the threshold because Read refreshes the entry's last-access time.
	ps := fwkplugin.NewPluginState(ctx, fwkplugin.WithCleanupInterval(5*time.Millisecond))
	ps.Write("req-1", "k", testPluginStateData{})
	require.Eventually(t, func() bool {
		_, readErr := ps.Read("req-1", "k")
		return readErr != nil
	}, time.Second, 40*time.Millisecond)

	// FairnessIDMetricLabelLimit=0 collapses even the first ID to overflow.
	cfg.FairnessIDMetricLabelLimit = 0
	_, err = New(ctx, cfg, WithLogger(logr.Discard()))
	require.NoError(t, err)
	assert.Equal(t, metricsutil.OverflowValue, metricsutil.BoundFairnessID("tenant-a"))

	// Negative process settings are rejected even if caller skipped Config.Validate.
	cfgNegFairness := DefaultConfig()
	cfgNegFairness.ConfigText = minimalConfigYAML
	cfgNegFairness.PoolName = "epp"
	cfgNegFairness.FairnessIDMetricLabelLimit = -1
	_, err = New(ctx, cfgNegFairness, WithLogger(logr.Discard()))
	require.ErrorContains(t, err, "fairness-id-metric-label-limit")

	cfgNegStaleness := DefaultConfig()
	cfgNegStaleness.ConfigText = minimalConfigYAML
	cfgNegStaleness.PoolName = "epp"
	cfgNegStaleness.PluginStateStalenessThreshold = -time.Second
	_, err = New(ctx, cfgNegStaleness, WithLogger(logr.Discard()))
	require.ErrorContains(t, err, "plugin-state-staleness-threshold")

	// Partial Config literals without DefaultConfig are rejected before mutating process globals.
	metricsutil.SetFairnessIDLabelLimit(1)
	_, err = New(ctx, Config{ConfigText: minimalConfigYAML, PoolName: "epp"}, WithLogger(logr.Discard()))
	require.Error(t, err)
	assert.Equal(t, "tenant-a", metricsutil.BoundFairnessID("tenant-a"))
}
