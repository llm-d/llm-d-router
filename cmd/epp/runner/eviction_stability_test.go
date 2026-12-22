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
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"

	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

func TestRunWithFileDiscovery_EvictionRequiresExperimentalFlag(t *testing.T) {
	dir := t.TempDir()
	endpointsPath := filepath.Join(dir, "endpoints.yaml")
	require.NoError(t, os.WriteFile(endpointsPath, []byte("endpoints: []\n"), 0o600))

	opts := runserver.NewOptions()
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
dataLayer:
  injectDefaults: false
  discovery:
    endpoints:
      pluginRef: file-discovery
flowControl:
  enableEviction: true
`, endpointsPath)

	r := NewRunner()
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
	require.NoError(t, err)

	err = r.runWithFileDiscovery(ctx, opts, rawConfig)
	require.ErrorContains(t, err, "has Alpha stability level, but command line flag --allow-experimental-plugins is not set")
	require.NotNil(t, r.servingCtx)
	require.ErrorIs(t, r.servingCtx.Err(), context.Canceled)
}
