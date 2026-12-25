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

import "testing"

func TestLoadSnapshotSourceConfigValidation(t *testing.T) {
	tests := []struct {
		name string
		yaml string
	}{
		{
			name: "default_name_with_selector",
			yaml: `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - type: load-snapshot-source
    parameters:
      socketPort: 5561
      topic: load
      stalenessTTL: 3s
      podLabelSelector: llm-d.ai/engine-type=sglang
  - type: queue-scorer
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: queue-scorer
        weight: 1
`,
		},
		{
			name: "custom_name_minimal",
			yaml: `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - name: sglang-load-push
    type: load-snapshot-source
    parameters:
      socketPort: 5561
  - type: queue-scorer
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: queue-scorer
        weight: 1
`,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			validateConfigText(t, tc.yaml)
		})
	}
}
