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
	"testing"

	"github.com/stretchr/testify/require"

	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

// TestTurnPriorityStartsWithoutSessionState checks that the EPP starts with the
// Beta turn-priority policy when the Alpha session-state-producer and
// agent-identity plugins are absent, on a default command line.
func TestTurnPriorityStartsWithoutSessionState(t *testing.T) {
	// Metrics register on a process-wide registry, so each case names its policy.
	const config = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates: [flowControl]
plugins:
- {type: program-aware-fairness, name: %[1]s, parameters: {strategy: turn-priority}}
%[2]s
flowControl:
  defaultPriorityBand: {fairnessPolicyRef: %[1]s}
`
	for _, tc := range []struct {
		name       string
		plugins    string
		allowAlpha bool
	}{
		{name: "policy_only"},
		{name: "with_agent_identity", plugins: "- type: agent-identity", allowAlpha: true},
		{name: "with_session_state", plugins: "- type: agent-identity\n- type: session-state-producer", allowAlpha: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts := runserver.NewOptions()
			opts.ConfigText = fmt.Sprintf(config, "turn-priority-"+tc.name, tc.plugins)
			opts.PoolName = "turn-priority-pool"
			opts.AllowExperimentalPlugins = tc.allowAlpha
			opts.ValidateConfig = true

			r := NewRunner()
			rawConfig, err := r.parseConfigurationPhaseOne(t.Context(), opts)
			require.NoError(t, err)
			require.NoError(t, r.validateConfig(t.Context(), opts, rawConfig))
		})
	}
}
