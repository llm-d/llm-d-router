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
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/config/loader"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/endpointattribute"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/kvcacheutilization"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/queuedepth"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/runningrequests"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

func TestLegacyLoadScorersDeprecatedRegistration(t *testing.T) {
	engine.RegisterInTreePlugins()

	for _, pluginType := range []string{
		queuedepth.QueueScorerType,
		kvcacheutilization.KvCacheUtilizationScorerType,
		runningrequests.RunningRequestsSizeScorerType,
	} {
		meta, ok := fwkplugin.RegistryMetadata[pluginType]
		require.True(t, ok, "%s must be registered", pluginType)
		require.True(t, meta.Deprecated, pluginType)
		require.Equal(t, fwkplugin.StabilityBeta, meta.Stability, pluginType)
		require.Equal(t, "v1.2.0", meta.DeprecatedIn, pluginType)
		require.Equal(t, "v1.4.0", meta.ScheduledRemovalIn, pluginType)
		require.Equal(t, endpointattribute.EndpointAttributeScorerType, meta.ReplacementType, pluginType)
	}

	writer := &strings.Builder{}
	logger := logging.NewTestLoggerWithWriter(writer)
	rawCfg, _, err := loader.LoadRawConfig([]byte(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: queue-scorer
- type: max-score-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: queue-scorer
  - pluginRef: max-score-picker
`), logger)
	require.NoError(t, err)

	handle := testutils.NewTestHandle(t.Context())
	_, err = loader.InstantiateAndConfigure(rawCfg, handle, logger)
	require.NoError(t, err)

	logged := writer.String()
	require.Contains(t, logged, "DEPRECATION warning: plugin is deprecated")
	require.Contains(t, logged, queuedepth.QueueScorerType)
	require.Contains(t, logged, endpointattribute.EndpointAttributeScorerType)
	require.Contains(t, logged, "v1.2.0")
	require.Contains(t, logged, "v1.4.0")
}
