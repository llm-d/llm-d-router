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
	"net"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	evictfiltering "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/eviction/filtering"
	evictordering "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/eviction/ordering"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
	fwknet "github.com/llm-d/llm-d-router/test/framework/net"
)

func TestEvictionPluginsLoadWithoutExperimentalFlag(t *testing.T) {
	data, err := os.ReadFile("../../../test/e2e/artifacts/config/flow-control-eviction-epp-config.yaml")
	require.NoError(t, err)

	opts := runserver.NewOptions()
	opts.ConfigText = string(data)
	opts.PoolName = "epp"
	opts.ValidateConfig = true
	opts.AllowExperimentalPlugins = false

	r := NewRunner()
	rawConfig, err := r.parseConfigurationPhaseOne(t.Context(), opts)
	require.NoError(t, err)
	require.NoError(t, r.validateConfig(t.Context(), opts, rawConfig))

	for _, pluginType := range []string{
		evictfiltering.SheddableFilterType,
		evictordering.PriorityThenTimeOrderingType,
	} {
		meta, ok := fwkplugin.RegistryMetadata[pluginType]
		require.True(t, ok, "%s must be registered", pluginType)
		require.Equal(t, fwkplugin.StabilityBeta, meta.Stability, pluginType)
	}
}

func TestRunWithFileDiscovery_EvictionAllowedWithoutExperimentalFlag(t *testing.T) {
	dir := t.TempDir()
	endpointsPath := filepath.Join(dir, "endpoints.yaml")
	require.NoError(t, os.WriteFile(endpointsPath, []byte("endpoints: []\n"), 0o600))

	grpcListener, err := fwknet.ReserveListener()
	require.NoError(t, err)
	t.Cleanup(func() { _ = grpcListener.Close() })
	grpcPort := uint16(grpcListener.Addr().(*net.TCPAddr).Port) //#nosec -- port is an OS-assigned ephemeral TCP port, always <= 65535

	healthListener, err := fwknet.ReserveListener()
	require.NoError(t, err)
	t.Cleanup(func() { _ = healthListener.Close() })
	healthPort := uint16(healthListener.Addr().(*net.TCPAddr).Port) //#nosec -- port is an OS-assigned ephemeral TCP port, always <= 65535

	opts := runserver.NewOptions()
	opts.GRPCPort = grpcPort
	opts.GRPCHealthPort = healthPort
	opts.MetricsPort = 0
	opts.SecureServing = false
	opts.HealthChecking = true
	opts.EnablePprof = false
	opts.AllowExperimentalPlugins = false
	opts.ConfigText = fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
- flowControl
plugins:
  - name: file-discovery
    type: file-discovery
    parameters:
      path: %q
      watchFile: false
  - name: metrics-source
    type: metrics-data-source
  - name: metrics-extractor
    type: core-metrics-extractor
dataLayer:
  injectDefaults: false
  discovery:
    endpoints:
      pluginRef: file-discovery
  sources:
    - pluginRef: metrics-source
      extractors:
        - pluginRef: metrics-extractor
flowControl:
  enableEviction: true
`, endpointsPath)

	r := NewRunner()
	r.grpcListener = grpcListener
	r.healthListener = healthListener
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
	require.NoError(t, err)

	runErr := make(chan error, 1)
	go func() { runErr <- r.runWithFileDiscovery(ctx, opts, rawConfig) }()

	healthAddr := fmt.Sprintf("127.0.0.1:%d", healthPort)
	var earlyErr error
	returnedEarly := false
	require.Eventually(t, func() bool {
		select {
		case earlyErr = <-runErr:
			returnedEarly = true
			return true
		default:
		}
		return checkHealthServing(healthAddr)
	}, 10*time.Second, 50*time.Millisecond, "file-discovery health server never reported SERVING")
	require.False(t, returnedEarly, "runWithFileDiscovery returned before serving: %v", earlyErr)

	cancel()
	select {
	case err := <-runErr:
		if err != nil {
			require.ErrorIs(t, err, context.Canceled)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("runWithFileDiscovery did not return after the context was canceled")
	}
}
