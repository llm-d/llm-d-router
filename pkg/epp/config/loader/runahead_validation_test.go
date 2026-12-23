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
	"fmt"
	"strings"
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

func TestRunAheadValidation(t *testing.T) {
	registerTestPlugins(t)
	RegisterFeatureGate(flowcontrol.FeatureGate, false)
	for _, tc := range []struct {
		name, det, mode, stages string
		limit                   int64
		disabled, valid         bool
	}{
		{name: "negative", det: "conc", mode: "requests", limit: -1},
		{name: "overflow", det: "conc", mode: "requests", limit: 2147483648},
		{name: "disabled_gate", det: "conc", mode: "requests", disabled: true},
		{name: "tokens", det: "conc", mode: "tokens", valid: true},
		{name: "explicit_utilization", det: "util", mode: "requests"},
		{name: "default_utilization", mode: "requests"},
		{name: "requests_zero", det: "conc", mode: "requests", valid: true},
		{name: "hybrid", det: "conc", mode: "hybrid", valid: true, limit: 2},
		{name: "composite_requests", det: "both", mode: "requests", stages: "util: [prefill], conc: [decode]", valid: true},
		{name: "composite_hybrid", det: "both", mode: "hybrid", stages: "util: [prefill]", valid: true},
		{name: "composite_tokens", det: "both", mode: "tokens", stages: "util: [prefill]", valid: true},
		{name: "composite_unscoped_utilization", det: "both", mode: "requests", stages: "conc: [decode]", valid: true},
		{name: "composite_no_decode", det: "both", mode: "requests", stages: "util: [prefill], conc: [prefill]", valid: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			text := strings.Replace(successFlowControlConfigText, "plugins:", fmt.Sprintf(`plugins:
- name: conc
  type: concurrency-detector
  parameters: {concurrencyMode: %s, maxConcurrency: 8, maxTokenConcurrency: 100}
- name: util
  type: utilization-detector
- name: both
  type: max-saturation-detector
  parameters: {detectors: [conc, util], stages: {%s}}`, tc.mode, tc.stages), 1)
			text += fmt.Sprintf("  runAheadLimit: %d\n", tc.limit)
			if tc.det != "" {
				text += "  saturationDetector: {pluginRef: " + tc.det + "}\n"
			}
			if tc.disabled {
				text = strings.Replace(text, "- flowControl", "- flowControl=false", 1)
			}
			raw, _, err := LoadRawConfig([]byte(text), logr.Discard())
			require.NoError(t, err)
			cfg, err := InstantiateAndConfigure(raw, fwkplugin.NewEppHandle(t.Context(), nil), logr.Discard())
			if !tc.valid {
				require.ErrorContains(t, err, "runAheadLimit")
				return
			}
			require.NoError(t, err)
			require.Equal(t, tc.limit, *cfg.FlowControlConfig.RunAheadLimit)
		})
	}
}
