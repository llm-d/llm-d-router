/*
Copyright 2025 The llm-d Authors.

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

package engine

import (
	"context"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	fcregistry "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/registry"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
)

// TestFlowControlFeatureGateAdmissionControlWiring exercises the flowControl feature gate through
// the production config path (LoadRawConfig -> InstantiateConfig -> initAdmissionControl) in both
// directions:
//   - gate on:  the FlowControlAdmissionController is wired, the loader emits a non-nil
//     FlowControlConfig, and the flow registry is exposed as the priority band control plane;
//   - gate off: the LegacyAdmissionController is wired and no flow control config is built.
//
// The "no featureGates stanza" case pins the registered default: flow control is an explicit
// opt-in, so changing the default is a deliberate act that must edit this test.
func TestFlowControlFeatureGateAdmissionControlWiring(t *testing.T) {
	boolPtr := func(b bool) *bool { return &b }
	testCases := []struct {
		name       string
		configText string
		extraGates []string
		// wantEnabled nil means "expect whatever default the loader registered for the gate",
		// read programmatically from the feature gates parsed out of the stanza-less config.
		wantEnabled *bool
	}{
		{
			name: "no featureGates stanza follows the registered default",
			configText: `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
`,
			wantEnabled: nil,
		},
		{
			name: "flowControl gate enabled wires the flow control admission controller",
			configText: `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
- flowControl
`,
			wantEnabled: boolPtr(true),
		},
		{
			name: "flowControl=false restores the legacy admission controller",
			configText: `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
- flowControl=false
`,
			wantEnabled: boolPtr(false),
		},
		{
			name: "flowControl gate enabled via flag without a featureGates stanza",
			configText: `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
`,
			extraGates:  []string{flowcontrol.FeatureGate},
			wantEnabled: boolPtr(true),
		},
		{
			name: "flag overrides the config's featureGates stanza",
			configText: `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
- flowControl=false
`,
			extraGates:  []string{flowcontrol.FeatureGate + "=true"},
			wantEnabled: boolPtr(true),
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()

			cfg := Config{
				ConfigText:                tc.configText,
				FeatureGates:              tc.extraGates,
				PoolName:                  "test-pool",
				RefreshMetricsInterval:    50 * time.Millisecond,
				MetricsStalenessThreshold: time.Second,
			}
			loaded, err := LoadRawConfig(ctx, &cfg)
			require.NoError(t, err)

			wantEnabled := loaded.FeatureGates[flowcontrol.FeatureGate] // Registered default.
			if tc.wantEnabled != nil {
				wantEnabled = *tc.wantEnabled
				require.Equal(t, wantEnabled, loaded.FeatureGates[flowcontrol.FeatureGate],
					"the loader should honor the explicit featureGates stanza")
			} else {
				require.False(t, wantEnabled, "the flowControl gate is registered as disabled by default")
			}

			dlRuntime := datalayer.NewRuntime(cfg.RefreshMetricsInterval)
			ds := datastore.NewDatastore(ctx, dlRuntime)
			eppConfig, handle, _, err := InstantiateConfig(ctx, loaded.RawConfig, ds, dlRuntime, cfg.RefreshMetricsInterval, nil, nil)
			require.NoError(t, err)

			endpointCandidates := contracts.EndpointCandidates(
				requestcontrol.NewDatastoreEndpointCandidates(ds))
			admissionController, controlPlane, _, startPublisher, err := initAdmissionControl(
				ctx, cfg.RefreshMetricsInterval, cfg.MetricsStalenessThreshold, cfg.RequestBodyMemoryLimit, eppConfig, handle, cfg.AllowExperimentalPlugins, endpointCandidates, "", "", logr.Discard())
			require.NoError(t, err)

			if wantEnabled {
				require.IsType(t, &requestcontrol.FlowControlAdmissionController{}, admissionController)
				require.NotNil(t, eppConfig.FlowControlConfig,
					"the loader should build a flow control config when the gate is on")
				require.NotNil(t, controlPlane,
					"the flow registry should be exposed as the priority band control plane")
				registry, ok := controlPlane.(interface {
					CapacitySnapshot(int) (contracts.CapacitySnapshot, error)
				})
				require.True(t, ok)
				_, err = registry.CapacitySnapshot(metadata.SheddableAdmissionPriority)
				require.NoError(t, err, "the sheddable band must exist before serving starts")
				require.NotNil(t, startPublisher)
			} else {
				require.IsType(t, &requestcontrol.LegacyAdmissionController{}, admissionController)
				require.Nil(t, eppConfig.FlowControlConfig,
					"the loader should not build a flow control config when the gate is off")
				require.Nil(t, controlPlane,
					"no priority band control plane should exist when the gate is off")
				require.Nil(t, startPublisher)
			}
		})
	}
}

func TestFlowControlMaxBytesDefaultsToHalfTheRequestBodyBudget(t *testing.T) {
	const bodyLimit = 64 << 20
	testCases := []struct {
		name         string
		bodyLimit    int64
		flowControl  string
		wantMaxBytes uint64
	}{
		{name: "unset", bodyLimit: bodyLimit, wantMaxBytes: bodyLimit / 2},
		{name: "zero", bodyLimit: bodyLimit, flowControl: "flowControl:\n  maxBytes: \"0\"\n", wantMaxBytes: bodyLimit / 2},
		{name: "explicit_value", bodyLimit: bodyLimit, flowControl: "flowControl:\n  maxBytes: \"1Gi\"\n", wantMaxBytes: 1 << 30},
		{name: "one_byte_budget", bodyLimit: 1, wantMaxBytes: 1},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			eng, err := New(t.Context(), testConfig(func(c *Config) {
				c.ConfigText = minimalConfigYAML + tc.flowControl
				c.FeatureGates = []string{flowcontrol.FeatureGate}
				c.RequestBodyMemoryLimit = tc.bodyLimit
				c.MaxRequestBodySize = DefaultMaxRequestBodySizeForLimit(tc.bodyLimit)
			}), WithEndpointDiscovery(&stubDiscovery{
				name:  fwkplugin.TypedName{Type: "stub", Name: "stub-disc"},
				ready: make(chan struct{}),
			}), WithLogger(logr.Discard()))
			require.NoError(t, err)

			flowRegistry, ok := eng.priorityBandControlPlane.(*fcregistry.FlowRegistry)
			require.True(t, ok, "the flow registry is the priority band control plane")
			require.Equal(t, tc.wantMaxBytes, flowRegistry.Stats().Global.CapacityBytes)
		})
	}
}
