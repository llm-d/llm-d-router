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
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"

	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

// TestRunWithFileDiscovery_RejectsSchedulingCapture checks that
// --enable-scheduling-capture stops startup on the file-discovery path, whose
// metrics server has no authentication, instead of serving the endpoints.
func TestRunWithFileDiscovery_RejectsSchedulingCapture(t *testing.T) {
	endpointsPath := filepath.Join(t.TempDir(), "endpoints.yaml")
	require.NoError(t, os.WriteFile(endpointsPath, []byte("endpoints: []\n"), 0o600))

	opts := runserver.NewOptions()
	opts.EnableSchedulingCapture = true
	opts.ConfigText = fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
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
`, endpointsPath)

	r := NewRunner()
	rawConfig, err := r.parseConfigurationPhaseOne(t.Context(), opts)
	require.NoError(t, err)

	err = r.runWithFileDiscovery(t.Context(), opts, rawConfig)
	require.ErrorContains(t, err, `flag "enable-scheduling-capture" is not supported in file-discovery mode`)
}
