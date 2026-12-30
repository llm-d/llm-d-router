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

package loader

import (
	"context"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/celfilter"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

// celFilterConfigText is a valid cel-filter configuration.
const celFilterConfigText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: cel
  type: cel-filter
  parameters:
    expression: endpoint.kvCacheUsage <= 0.7
    fallbackOnEmpty: true
`

// celFilterInvalidExpressionText is a cel-filter configuration whose expression does not compile.
const celFilterInvalidExpressionText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: cel
  type: cel-filter
  parameters:
    expression: endpoint.metricsAgeSecond <= 0.7
`

func TestCelFilterConfig(t *testing.T) {
	// Not parallel because it modifies global plugin registry.
	registerTestPlugins(t)
	fwkplugin.Register(celfilter.PluginType, fwkplugin.StabilityAlpha, celfilter.Factory)

	t.Run("a valid expression loads", func(t *testing.T) {
		logger := logging.NewTestLogger()
		rawConfig, _, err := LoadRawConfig([]byte(celFilterConfigText), logger)
		require.NoError(t, err)

		handle := testutils.NewTestHandle(context.Background())
		require.NoError(t, instantiatePlugins(rawConfig.Plugins, handle, logger))
	})

	t.Run("an invalid expression fails the load", func(t *testing.T) {
		logger := logging.NewTestLogger()
		rawConfig, _, err := LoadRawConfig([]byte(celFilterInvalidExpressionText), logger)
		require.NoError(t, err)

		handle := testutils.NewTestHandle(context.Background())
		err = instantiatePlugins(rawConfig.Plugins, handle, logger)
		require.ErrorContains(t, err, `unknown variable "endpoint.metricsAgeSecond"`)
	})
}
