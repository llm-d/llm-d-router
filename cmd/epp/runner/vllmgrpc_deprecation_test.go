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
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllmgrpc"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllminference"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

func TestVllmGRPCParserDeprecatedRegistration(t *testing.T) {
	engine.RegisterInTreePlugins()

	meta, ok := fwkplugin.RegistryMetadata[vllmgrpc.VllmGRPCParserType] //nolint:staticcheck // verifying deprecation metadata (#4800)
	require.True(t, ok, "vllmgrpc-parser must be registered")
	require.True(t, meta.Deprecated)
	require.Equal(t, fwkplugin.StabilityBeta, meta.Stability)
	require.Equal(t, "v1.1.0", meta.DeprecatedIn)
	require.Equal(t, "v1.3.0", meta.ScheduledRemovalIn)
	require.Equal(t, vllminference.VllmInferenceParserType, meta.ReplacementType)

	writer := &strings.Builder{}
	logger := logging.NewTestLoggerWithWriter(writer)
	rawCfg, _, err := loader.LoadRawConfig([]byte(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: vllmgrpcParser
  type: vllmgrpc-parser
- name: maxScore
  type: max-score-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
requestHandler:
  parsers:
  - pluginRef: vllmgrpcParser
`), logger)
	require.NoError(t, err)

	handle := testutils.NewTestHandle(t.Context())
	_, err = loader.InstantiateAndConfigure(rawCfg, handle, logger)
	require.NoError(t, err)

	logged := writer.String()
	require.Contains(t, logged, "DEPRECATION warning: plugin is deprecated")
	require.Contains(t, logged, "vllmgrpc-parser")
	require.Contains(t, logged, vllminference.VllmInferenceParserType)
	require.Contains(t, logged, "v1.1.0")
	require.Contains(t, logged, "v1.3.0")
}
