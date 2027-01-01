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

func TestORCALoadSourceConfigValidation(t *testing.T) {
	for name, parameters := range map[string]string{
		"defaults": "",
		"all_parameters": `
    name: vllm-load
    parameters:
      stalenessTTL: 2s
      podLabelSelector: llm-d.ai/engine-type=vllm
      syncCrossReplicaState: false`,
	} {
		t.Run(name, func(t *testing.T) {
			validateConfigText(t, `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - type: orca-load-source`+parameters+`
  - type: queue-scorer
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: queue-scorer
        weight: 1
`)
		})
	}
}
