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

package runner

import (
	"context"
	"strconv"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	testclock "k8s.io/utils/clock/testing"

	"github.com/llm-d/llm-d-router/pkg/common/hosting"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

// TestHAPopulateNonLeaderDatastoreFeatureGate verifies the gate is enabled by
// default and can be turned off through the featureGates config section.
func TestHAPopulateNonLeaderDatastoreFeatureGate(t *testing.T) {
	ctx := context.Background()

	t.Run("enabled by default", func(t *testing.T) {
		r := NewRunner()
		_, err := r.parseConfigurationPhaseOne(ctx, runserver.NewOptions())
		require.NoError(t, err)
		require.True(t, r.featureGates[runserver.HAPopulateNonLeaderDatastoreFeatureGate])
	})

	t.Run("disabled via config", func(t *testing.T) {
		opts := runserver.NewOptions()
		opts.ConfigText = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
- haPopulateNonLeaderDatastore=false
`
		r := NewRunner()
		_, err := r.parseConfigurationPhaseOne(ctx, opts)
		require.NoError(t, err)
		require.False(t, r.featureGates[runserver.HAPopulateNonLeaderDatastoreFeatureGate])
	})
}

// TestFlowControlFeatureGateAdmissionControlWiring exercises the flowControl feature gate through
// the production config path (parseConfigurationPhaseOne -> parseConfigurationPhaseTwo ->
// initAdmissionControl) in both directions:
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
		// wantEnabled nil means "expect whatever default the runner registered for the gate",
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
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			opts := runserver.NewOptions()
			opts.ConfigText = tc.configText
			opts.FeatureGates = tc.extraGates
			opts.PoolName = testPoolName

			r := NewRunner()
			r.servingCtx, r.cancelServing = context.WithCancel(context.WithoutCancel(ctx))
			t.Cleanup(r.stopServing)
			rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
			require.NoError(t, err)

			wantEnabled := r.featureGates[flowcontrol.FeatureGate] // Registered default.
			if tc.wantEnabled != nil {
				wantEnabled = *tc.wantEnabled
				require.Equal(t, wantEnabled, r.featureGates[flowcontrol.FeatureGate],
					"the loader should honor the explicit featureGates stanza")
			} else {
				require.False(t, wantEnabled, "the flowControl gate is registered as disabled by default")
			}

			ds := datastore.NewDatastore(ctx, r.setupMetricsCollection(opts))
			eppConfig, err := r.parseConfigurationPhaseTwo(ctx, rawConfig, ds, opts.RefreshMetricsInterval)
			require.NoError(t, err)

			endpointCandidates := contracts.EndpointCandidates(
				requestcontrol.NewDatastoreEndpointCandidates(ds))
			_, admissionController, controlPlane, _ :=
				r.initAdmissionControl(r.servingCtx, opts, eppConfig, endpointCandidates, "")

			if wantEnabled {
				require.IsType(t, &requestcontrol.FlowControlAdmissionController{}, admissionController)
				require.NotNil(t, eppConfig.FlowControlConfig,
					"the loader should build a flow control config when the gate is on")
				require.NotNil(t, controlPlane,
					"the flow registry should be exposed as the priority band control plane")
			} else {
				require.IsType(t, &requestcontrol.LegacyAdmissionController{}, admissionController)
				require.Nil(t, eppConfig.FlowControlConfig,
					"the loader should not build a flow control config when the gate is off")
				require.Nil(t, controlPlane,
					"no priority band control plane should exist when the gate is off")
			}
		})
	}
}

// TestFlowControlClock checks the clock of flow control: the processor's tickers wait on the clock of WithClock, or
// without it on the clock of the host in the context.
func TestFlowControlClock(t *testing.T) {
	epoch := time.Date(2000, 1, 1, 0, 0, 0, 0, time.UTC)
	withClock := testclock.NewFakeClock(epoch)
	hostClock := testclock.NewFakeClock(epoch)
	tests := []struct {
		name   string
		runner *Runner
		host   hosting.Host
		want   *testclock.FakeClock
	}{
		{name: "with_clock", runner: NewRunner().WithClock(withClock), host: hosting.Real(), want: withClock},
		{name: "host_in_context", runner: NewRunner(), host: hosting.OnClock(hostClock), want: hostClock},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(hosting.Into(context.Background(), tc.host))
			defer cancel()

			opts := runserver.NewOptions()
			opts.ConfigText = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
- flowControl
`
			opts.PoolName = testPoolName

			r := tc.runner
			r.servingCtx, r.cancelServing = context.WithCancel(context.WithoutCancel(ctx))
			t.Cleanup(r.stopServing)
			rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
			require.NoError(t, err)
			ds := datastore.NewDatastore(ctx, r.setupMetricsCollection(opts))
			eppConfig, err := r.parseConfigurationPhaseTwo(ctx, rawConfig, ds, opts.RefreshMetricsInterval)
			require.NoError(t, err)

			endpointCandidates := contracts.EndpointCandidates(requestcontrol.NewDatastoreEndpointCandidates(ds))
			_, admissionController, _, _ := r.initAdmissionControl(r.servingCtx, opts, eppConfig, endpointCandidates, "")

			require.IsType(t, &requestcontrol.FlowControlAdmissionController{}, admissionController)
			require.Eventually(t, tc.want.HasWaiters, time.Second, time.Millisecond,
				"flow control's processor should make its tickers on the expected clock")
		})
	}
}

// TestFeatureGatesFlagNotDuplicatedAcrossCalls pins the r.rawConfig cache against the flag path:
// Run calls parseConfigurationPhaseOne to choose the K8s vs file-discovery route and setup calls it
// again, so an uncached append would grow the gate list on every call.
func TestFeatureGatesFlagNotDuplicatedAcrossCalls(t *testing.T) {
	ctx := context.Background()

	opts := runserver.NewOptions()
	opts.FeatureGates = []string{flowcontrol.FeatureGate}

	r := NewRunner()
	first, err := r.parseConfigurationPhaseOne(ctx, opts)
	require.NoError(t, err)
	require.Contains(t, first.FeatureGates, flowcontrol.FeatureGate,
		"the flag gate must land in rawConfig, not only in the returned map")

	second, err := r.parseConfigurationPhaseOne(ctx, opts)
	require.NoError(t, err)
	require.Same(t, first, second, "the cached config should be returned")
	require.Len(t, second.FeatureGates, 1, "the flag gate must not be appended twice")
}

func TestServingContext(t *testing.T) {
	for _, enabled := range []bool{false, true} {
		t.Run(strconv.FormatBool(enabled), func(t *testing.T) {
			r := NewRunner()
			t.Cleanup(r.stopServing)
			opts := runserver.NewOptions()
			opts.FeatureGates = []string{flowcontrol.FeatureGate + "=" + strconv.FormatBool(enabled)}
			type lifecycleKey struct{}
			key := lifecycleKey{}
			ctx, cancel := context.WithCancel(context.WithValue(t.Context(), key, "request-serving"))
			defer cancel()
			r.servingCtx, r.cancelServing = context.WithCancel(context.WithoutCancel(ctx))
			rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
			require.NoError(t, err)
			ds := datastore.NewDatastore(r.servingCtx, r.setupMetricsCollection(opts))
			_, err = r.parseConfigurationPhaseTwo(r.servingCtx, rawConfig, ds, opts.RefreshMetricsInterval)
			require.NoError(t, err)
			require.Same(t, r.servingCtx, r.PluginHandle.Context(), "serving dependencies must share their lifecycle")
			require.Equal(t, "request-serving", r.PluginHandle.Context().Value(key))

			cancel()
			require.NoError(t, r.PluginHandle.Context().Err(), "serving dependencies must remain running during drain")
			r.stopServing()
			require.ErrorIs(t, r.PluginHandle.Context().Err(), context.Canceled)
		})
	}
}
