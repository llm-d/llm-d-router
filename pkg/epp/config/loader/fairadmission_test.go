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
	"fmt"
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/registry"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkfcmocks "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

// TestFairAdmissionLoad checks that fairAdmission reaches the bands it is set on in both API versions, including bands
// the registry later creates from a template, and no others.
func TestFairAdmissionLoad(t *testing.T) {
	for _, version := range []string{"v1", "v1alpha1"} {
		t.Run(version, func(t *testing.T) {
			raw := fmt.Sprintf(`apiVersion: llm-d.ai/%s
kind: EndpointPickerConfig
flowControl:
  defaultPriorityBand: {fairAdmission: true}
  defaultNegativePriorityBand: {}
  priorityBands:
  - {priority: 10, fairAdmission: true}
  - {priority: 20}
`, version)
			api, _, err := LoadRawConfig([]byte(raw), logr.Discard())
			require.NoError(t, err)
			handle := newFlowControlTestHandle(t)
			defaults, err := buildPriorityBandPolicyDefaults(handle)
			require.NoError(t, err)
			cfg, err := buildRegistryConfig(api.FlowControl, defaults, handle)
			require.NoError(t, err)
			require.True(t, cfg.PriorityBands[10].FairAdmission)
			require.False(t, cfg.PriorityBands[20].FairAdmission)
			require.True(t, cfg.DefaultPriorityBand.FairAdmission)
			require.False(t, cfg.DefaultNegativePriorityBand.FairAdmission)

			reg := registry.NewFlowRegistry(cfg, logr.Discard())
			reg.ApplyDesiredPriorities(map[int]struct{}{7: {}, -7: {}})
			for priority, want := range map[int]bool{7: true, -7: false} {
				key := fwkfc.FlowKey{ID: "flow", Priority: priority}
				require.NoError(t, reg.WithConnection(key, func(contracts.ActiveFlowConnection) error {
					mq, err := reg.ManagedQueue(key)
					require.NoError(t, err)
					return mq.Add(fwkfcmocks.NewMockQueueItemAccessor(1, "req", key))
				}))
				require.Equal(t, want, reg.FairAdmissionLongestQueue(priority) != nil, "template-created priority %d", priority)
			}
		})
	}
}

// instantiateFairAdmissionConfig loads and instantiates a config of the given API version with the flowControl feature
// gate, requestHandler.composeFairnessIDs and flowControl section, and returns the instantiation error.
func instantiateFairAdmissionConfig(t *testing.T, version string, gate, compose bool, flowControl string) error {
	t.Helper()
	raw := fmt.Sprintf(`apiVersion: llm-d.ai/%s
kind: EndpointPickerConfig
featureGates: [flowControl=%t]
requestHandler: {composeFairnessIDs: %t}
flowControl: %s
plugins:
- name: maxScore
  type: max-score-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
`, version, gate, compose, flowControl)
	api, _, err := LoadRawConfig([]byte(raw), logr.Discard())
	require.NoError(t, err)
	_, err = InstantiateAndConfigure(api, testutils.NewTestHandle(context.Background()), logr.Discard())
	return err
}

// TestFairAdmissionRejectsComposedFairnessIDs checks that the loader refuses fairAdmission on a priority band or band
// template while requestHandler.composeFairnessIDs and the flowControl feature gate are on, in both API versions.
func TestFairAdmissionRejectsComposedFairnessIDs(t *testing.T) {
	// Not parallel because it modifies the global plugin registry.
	registerTestPlugins(t)
	RegisterFeatureGate(flowcontrol.FeatureGate, false)

	for _, version := range []string{"v1", "v1alpha1"} {
		t.Run(version, func(t *testing.T) {
			for _, tc := range []struct {
				name, flowControl, wantField string
			}{
				{"priority_band", "{priorityBands: [{priority: 10}, {priority: 20, fairAdmission: true}]}", "flowControl.priorityBands[1]"},
				{"default_template", "{defaultPriorityBand: {fairAdmission: true}}", "flowControl.defaultPriorityBand"},
				{"negative_template", "{defaultNegativePriorityBand: {fairAdmission: true}}", "flowControl.defaultNegativePriorityBand"},
			} {
				t.Run(tc.name, func(t *testing.T) {
					err := instantiateFairAdmissionConfig(t, version, true, true, tc.flowControl)
					require.ErrorIs(t, err, errFairAdmissionComposedIDs)
					require.EqualError(t, err, "flow control validation failed: "+tc.wantField+".fairAdmission cannot be combined with requestHandler.composeFairnessIDs")
				})
			}
		})
	}
}

// TestFairAdmissionAcceptsUncomposedFairnessIDs checks that the loader accepts fairAdmission or
// requestHandler.composeFairnessIDs alone, and both with the flowControl feature gate off, where the flowControl
// section is ignored, in both API versions.
func TestFairAdmissionAcceptsUncomposedFairnessIDs(t *testing.T) {
	// Not parallel because it modifies the global plugin registry.
	registerTestPlugins(t)
	RegisterFeatureGate(flowcontrol.FeatureGate, false)

	for _, version := range []string{"v1", "v1alpha1"} {
		t.Run(version, func(t *testing.T) {
			for _, tc := range []struct {
				name          string
				gate, compose bool
				flowControl   string
			}{
				{name: "fair_admission_alone", gate: true, flowControl: "{defaultPriorityBand: {fairAdmission: true}, priorityBands: [{priority: 10, fairAdmission: true}]}"},
				{name: "composed_ids_alone", gate: true, compose: true, flowControl: "{defaultPriorityBand: {}, priorityBands: [{priority: 10}]}"},
				{name: "both_on_with_gate_off", compose: true, flowControl: "{defaultPriorityBand: {fairAdmission: true}}"},
			} {
				t.Run(tc.name, func(t *testing.T) {
					require.NoError(t, instantiateFairAdmissionConfig(t, version, tc.gate, tc.compose, tc.flowControl))
				})
			}
		})
	}
}
