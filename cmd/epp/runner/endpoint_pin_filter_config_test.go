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
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	endpointpinfilter "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/endpointpin"
)

// TestEndpointPinFilterPinsEachProfile loads a P/D config in which each profile
// has its own endpoint-pin-filter instance and header.
func TestEndpointPinFilterPinsEachProfile(t *testing.T) {
	r := validateConfigText(t, `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: disagg-profile-handler
  parameters:
    deciders:
      prefill: always-disagg-pd-decider
- type: always-disagg-pd-decider
- type: prefill-filter
- type: decode-filter
- type: endpoint-pin-filter
  name: pin-prefill
  parameters:
    headerName: x-pin-prefill
- type: endpoint-pin-filter
  name: pin-decode
  parameters:
    headerName: x-pin-decode
- type: max-score-picker
schedulingProfiles:
- name: prefill
  plugins:
  - pluginRef: prefill-filter
  - pluginRef: pin-prefill
  - pluginRef: max-score-picker
- name: decode
  plugins:
  - pluginRef: decode-filter
  - pluginRef: pin-decode
  - pluginRef: max-score-picker
`)

	metadata, ok := fwkplugin.RegistryMetadata[endpointpinfilter.FilterType]
	require.True(t, ok, "endpoint-pin-filter must be registered")
	assert.Equal(t, fwkplugin.StabilityAlpha, metadata.Stability)

	pinPrefill, ok := r.PluginHandle.Plugin("pin-prefill").(fwksched.Filter)
	require.True(t, ok)
	pinDecode, ok := r.PluginHandle.Plugin("pin-decode").(fwksched.Filter)
	require.True(t, ok)

	prefill := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Name: "prefill-0", Address: "10.0.0.5", Port: "8000"}, nil, nil)
	decode := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Name: "decode-0", Address: "10.0.0.2", Port: "8000"}, nil, nil)
	candidates := []fwksched.Endpoint{prefill, decode}
	request := &fwksched.InferenceRequest{Headers: map[string]string{"x-pin-decode": "10.0.0.2:8000"}}
	assert.Equal(t, candidates, pinPrefill.Filter(t.Context(), request, candidates))
	assert.Equal(t, []fwksched.Endpoint{decode}, pinDecode.Filter(t.Context(), request, candidates))
}
