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

package main

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/engine"
)

const mib = 1 << 20

// eppBlock is an epp block that passes engine.Config validation.
const eppBlock = `
epp:
  pool_name: pool
  config_text: "{}"
`

func writeConfig(t *testing.T, body string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "router.yaml")
	require.NoError(t, os.WriteFile(path, []byte(body), 0o600))
	return path
}

func TestLoadConfig_Defaults(t *testing.T) {
	cfg, err := loadConfig(writeConfig(t, eppBlock))
	require.NoError(t, err)

	assert.Equal(t, backendConfig{
		Scheme:              "http",
		Timeout:             60 * time.Second,
		MaxIdleConns:        1000,
		MaxIdleConnsPerHost: 16,
		IdleConnTimeout:     90 * time.Second,
		InsecureSkipVerify:  true,
	}, cfg.backend)
	assert.Equal(t, routerServerConfig{MetricsEndpointAuth: true}, cfg.server)
	assert.Equal(t, 0, cfg.decisionsHistory)
	assert.Equal(t, 5, cfg.decisionsTopEndpoints)

	def := engine.DefaultConfig()
	assert.Equal(t, "pool", cfg.engine.PoolName)
	assert.Equal(t, def.RequestBodyMemoryLimit, cfg.engine.RequestBodyMemoryLimit)
	assert.Equal(t, def.RefreshMetricsInterval, cfg.engine.RefreshMetricsInterval)
	assert.Equal(t, def.FairnessIDMetricLabelLimit, cfg.engine.FairnessIDMetricLabelLimit)
	assert.True(t, cfg.engine.EnableRequestIDResponseHeader)
	wantBody := min(64*mib, def.RequestBodyMemoryLimit/2)
	assert.Equal(t, int(wantBody), cfg.engine.MaxRequestBodySize)
	assert.Equal(t, max(1, wantBody/mib), cfg.coordinator.Server.MaxRequestBodySize)
}

func TestLoadConfig_BodyLimits(t *testing.T) {
	for _, tc := range []struct {
		name          string
		body          string
		wantBudget    int64
		wantEngine    int
		wantServerMiB int64
	}{
		{
			name:          "quantity_clamps_default_to_half_the_budget",
			body:          "epp:\n  request_body_memory_limit: 100Mi\n",
			wantBudget:    100 * mib,
			wantEngine:    50 * mib,
			wantServerMiB: 50,
		},
		{
			name:          "byte_count",
			body:          "epp:\n  request_body_memory_limit: 1073741824\n",
			wantBudget:    1 << 30,
			wantEngine:    64 * mib,
			wantServerMiB: 64,
		},
		{
			name:          "explicit_server_limit_applies_to_both_layers",
			body:          "server:\n  max_request_body_size: 8\nepp:\n  request_body_memory_limit: 1Gi\n",
			wantBudget:    1 << 30,
			wantEngine:    8 * mib,
			wantServerMiB: 8,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg, err := loadConfig(writeConfig(t, tc.body+"  pool_name: pool\n  config_text: \"{}\"\n"))
			require.NoError(t, err)
			assert.Equal(t, tc.wantBudget, cfg.engine.RequestBodyMemoryLimit)
			assert.Equal(t, tc.wantEngine, cfg.engine.MaxRequestBodySize)
			assert.Equal(t, tc.wantServerMiB, cfg.coordinator.Server.MaxRequestBodySize)
		})
	}
}

func TestLoadConfig_Errors(t *testing.T) {
	for _, tc := range []struct {
		name string
		body string
		want string
	}{
		{
			name: "gateway_block",
			body: "gateway:\n  address: http://envoy\n" + eppBlock,
			want: "gateway is not supported",
		},
		{
			name: "bad_quantity",
			body: eppBlock + "  request_body_memory_limit: lots\n",
			want: "epp.request_body_memory_limit",
		},
		{
			name: "server_limit_above_budget",
			body: "server:\n  max_request_body_size: 64\n" + eppBlock + "  request_body_memory_limit: 32Mi\n",
			want: "must not exceed request-body-memory-limit",
		},
		{
			name: "bad_scheme",
			body: "backend:\n  scheme: ftp\n" + eppBlock,
			want: "backend.scheme",
		},
		{
			name: "bad_endpoint_selector",
			body: eppBlock + "  endpoint_selector: \"a in (\"\n",
			want: "epp.endpoint_selector",
		},
		{
			name: "decision_history_without_endpoints",
			body: eppBlock + "  scheduling_decisions_history: 10\n  scheduling_decisions_top_endpoints: 0\n",
			want: "epp.scheduling_decisions_top_endpoints",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := loadConfig(writeConfig(t, tc.body))
			require.ErrorContains(t, err, tc.want)
		})
	}
}
